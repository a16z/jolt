use core::fmt::Display;
use std::io::Error as IoError;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::thread::{Builder, JoinHandle};

use jolt_akita::AkitaField;
use jolt_field::{One, Zero};
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};
use rayon::prelude::*;

use super::bytecode_read_raf::DeferredBytecodeColumns;
use super::instruction_ra_virtualization::{
    InstructionRaLookupRows, InstructionRaVirtualizationMetalConfig, Stage5InstructionRa,
};
use super::pushforward::{EarlyMasses, CHUNK_BITS};
use super::solinas::{
    address_phase_invariant_table_mask, address_phase_upper_sub_bucket,
    instruction_read_raf_claim_and_count_rank, AddressPhasePlanes, AddressPhaseSequence,
    AddressPhaseSequenceConfig, AddressPhaseSums, DeviceKeepAlive, Fp128, GatherClaimBytes,
    GatheredProductInput, MetalError, PrefaultedProductTables, ProductSequence,
    ProductSequenceConfig, ProductTablesPool, ResidentLookupIndexPlane, SolinasMetal, SpareBuffer,
    SpareFieldBuffers, SpareProductTables, ADDRESS_PHASE_SUB_BUCKETS, ADDRESS_PHASE_SUB_SEGMENTS,
    ADDRESS_RAF_BINS, ADDRESS_SUFFIX_TABLES,
};
use super::spartan_outer::{try_checkout_column_pool, ColumnPool};
use super::MetalBackend;
use crate::optimized::booleanity::metal::DeferredBooleanityRows;
use crate::optimized::bytecode_read_raf::{
    BytecodePushforwardSeed, ColumnsPoll, EarlyPushforwards,
};
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::{
    InstructionCycleRow, InstructionReadRafSeed, MetalAddressPhaseSums,
    OptimizedInstructionReadRafKernel, SharedInstructionRows,
};
use crate::optimized::support::{
    run_in_background_pool, run_in_head_start_pool_with_threads, HeadStartQos, PrefixCycleWeights,
};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionReadRafMetalConfig {
    pub trace_cutoff_elements: usize,
    pub cutoff_elements: usize,
    pub dispatch: ProductSequenceConfig,
    pub address_trace_cutoff_elements: usize,
    pub address_dispatch: AddressPhaseSequenceConfig,
    pub head_start: bool,
}

/// Start later-stage scans once device address rounds free the host lane.
const BACKGROUND_START_ROUND: usize = 8;
const EARLY_PUSHFORWARD_CUTOFF_ELEMENTS: usize = 1 << 18;
const EARLY_BOOLEANITY_ROWS_MIN_CYCLES: usize = 1 << 22;
const EARLY_PUSHFORWARD_CHUNKS: (usize, usize, usize) = (128 / CHUNK_BITS, 6, 8);
const CYCLE_FACTORS: usize = 9;

impl Default for InstructionReadRafMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 14,
            cutoff_elements: 1 << 10,
            dispatch: ProductSequenceConfig {
                message_threads_per_threadgroup: Some(256),
                transition_threads_per_threadgroup: Some(256),
            },
            address_trace_cutoff_elements: 1 << 16,
            address_dispatch: AddressPhaseSequenceConfig::default(),
            head_start: true,
        }
    }
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal
        .context
        .prewarm_gathered_product_pipelines()
        .and_then(|()| metal.context.prewarm_touch_pages())
    {
        tracing::warn!(%error, "Metal read-RAF pipeline prewarm failed");
    }
    backend.instruction_read_raf = Box::new(MetalInstructionReadRaf {
        context: Arc::clone(&metal.context),
        config: metal.config.instruction_read_raf,
        instruction_ra: metal.config.instruction_ra_virtualization,
        product_tables_pool: metal.product_tables_pool.clone(),
        outer_workspace: Arc::clone(&metal.outer_workspace),
        // Started at backend install so the GPU stays warm during guest tracing.
        _keep_alive: DeviceKeepAlive::start(&metal.context).map(Arc::new),
    });
}

struct MetalInstructionReadRaf {
    context: Arc<SolinasMetal>,
    config: InstructionReadRafMetalConfig,
    instruction_ra: InstructionRaVirtualizationMetalConfig,
    product_tables_pool: ProductTablesPool,
    outer_workspace: ColumnPool,
    _keep_alive: Option<Arc<DeviceKeepAlive>>,
}

struct EarlyAddressPhases {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    plane: Option<ResidentLookupIndexPlane>,
    address: DeviceAddressPhases,
    first: (usize, AddressPhaseSums),
    claim_columns: Option<Arc<ConstantSuffix<u8>>>,
    claim_bytes: Option<GatherClaimBytes>,
    present_tables: Option<u64>,
}

fn is_address_capacity_error(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(
            error,
            MetalError::AddressSuffixThreadgroupMemory { .. }
                | MetalError::UnsupportedAddressRafExecutionWidth { .. }
                | MetalError::InvalidThreadgroupWidth { .. }
        )
}

fn is_product_capacity_error(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(
            error,
            MetalError::UnsupportedProductSequenceExecutionWidth { .. }
                | MetalError::InvalidThreadgroupWidth { .. }
        )
}

pub(super) fn join_propagating_panic<T>(handle: JoinHandle<T>) -> T {
    handle
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
}

pub(super) fn join_on_drop<T>(handle: JoinHandle<T>) {
    if let Err(payload) = handle.join() {
        if !std::thread::panicking() {
            std::panic::resume_unwind(payload);
        }
    }
}

fn spawn_error(name: &str, error: IoError) -> KernelError<AkitaField> {
    KernelError::SumcheckKernel(metal_error(&format!(
        "failed to spawn {name} thread: {error}"
    )))
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum EarlyCycleTables {
    Ready(PrefaultedProductTables),
    Failed(#[cfg_attr(feature = "allocative", allocative(skip))] MetalError),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct UnstartedPushforwardSeed(BytecodePushforwardSeed<AkitaField>);

enum EarlyReadRafState {
    Running(JoinHandle<Result<Option<EarlyAddressPhases>, KernelError<AkitaField>>>),
    SpawnFailed(IoError),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct EarlyInstructionReadRaf {
    reduction_point: Option<Vec<AkitaField>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    point: Mutex<Option<Sender<Vec<AkitaField>>>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    state: Mutex<Option<EarlyReadRafState>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    rows: Arc<OnceLock<Arc<ConstantSuffix<InstructionCycleRow>>>>,
    log_t: usize,
}

impl EarlyInstructionReadRaf {
    pub(super) fn begin(
        metal: &MetalBackend,
        session: &mut ProofSession,
        access: Option<RandomAccessRows>,
    ) {
        if let Some(early) = access.and_then(|access| {
            Self::spawn(
                access,
                Arc::clone(&metal.context),
                metal.config.instruction_read_raf,
                metal.config.instruction_ra_virtualization,
            )
        }) {
            session.park(early);
        }
    }

    fn spawn(
        access: RandomAccessRows,
        context: Arc<SolinasMetal>,
        config: InstructionReadRafMetalConfig,
        instruction_ra: InstructionRaVirtualizationMetalConfig,
    ) -> Option<Self> {
        let slot = MetalInstructionReadRaf {
            context,
            config,
            instruction_ra,
            product_tables_pool: ProductTablesPool::default(),
            outer_workspace: ColumnPool::default(),
            _keep_alive: None,
        };
        let trace_elements = access.cycles();
        if !config.head_start
            || !slot.admits(trace_elements)
            || trace_elements < config.address_trace_cutoff_elements
        {
            return None;
        }
        let (point, reduction_point) = mpsc::channel();
        let rows = Arc::new(OnceLock::new());
        let collected = Arc::clone(&rows);
        let state = match Builder::new()
            .name("read-raf-head-start".to_owned())
            .spawn(move || {
                let _span = tracing::info_span!("MetalInstructionReadRaf::head_start").entered();
                // Wait for the reduction point outside Rayon to avoid blocking a pool thread.
                let Some(scanned) =
                    run_in_background_pool(|| slot.scan_early_rows(&access, &collected))?
                else {
                    return Ok(None);
                };
                let Ok(point): Result<Vec<AkitaField>, _> = reduction_point.recv() else {
                    return Ok(None);
                };
                let weigh_threads = (rayon::current_num_threads() * 2 / 3).max(1);
                run_in_head_start_pool_with_threads(weigh_threads, HeadStartQos::Default, || {
                    slot.weigh_early_rows(scanned, &point)
                })
            }) {
            Ok(handle) => EarlyReadRafState::Running(handle),
            Err(error) => EarlyReadRafState::SpawnFailed(error),
        };
        Some(Self {
            reduction_point: None,
            point: Mutex::new(Some(point)),
            state: Mutex::new(Some(state)),
            rows,
            log_t: trace_elements.trailing_zeros() as usize,
        })
    }

    pub(super) fn begin_cycle_table_fill(metal: &MetalBackend, session: &mut ProofSession) {
        let Some(trace_elements) = session
            .state::<Self>()
            .and_then(|early| 1usize.checked_shl(early.log_t as u32))
        else {
            return;
        };
        match metal
            .context
            .prefault_pooled_product_tables_on_prefault_queue(
                &metal.product_tables_pool,
                CYCLE_FACTORS,
                trace_elements / 2,
            ) {
            Ok(tables) => session.park(EarlyCycleTables::Ready(tables)),
            Err(error) if is_product_capacity_error(&error) => {}
            Err(error) => session.park(EarlyCycleTables::Failed(error)),
        }
        if trace_elements >= EARLY_BOOLEANITY_ROWS_MIN_CYCLES {
            if let Some(deferred) = session
                .state::<Self>()
                .and_then(|early| early.rows.get())
                .and_then(|rows| DeferredBooleanityRows::new(&metal.context, Arc::clone(rows)))
            {
                deferred.start();
                session.park(Arc::new(deferred));
            }
        }
    }

    pub(super) fn begin_bytecode_pushforwards(session: &mut ProofSession) {
        if let Some(seed) = session.take::<BytecodePushforwardSeed<AkitaField>>() {
            session.park(UnstartedPushforwardSeed(seed));
        }
    }

    pub(super) fn start(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        context: &Arc<SolinasMetal>,
        config: InstructionReadRafMetalConfig,
        instruction_ra: InstructionRaVirtualizationMetalConfig,
    ) {
        let Some(seed) = session.take::<InstructionReadRafSeed<AkitaField>>() else {
            return;
        };
        let Some(mut early) = session.take::<Self>().or_else(|| {
            Self::spawn(
                witness.random_access()?,
                Arc::clone(context),
                config,
                instruction_ra,
            )
        }) else {
            return;
        };
        let point = early
            .point
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if seed.reduction_point.len() == early.log_t {
            if let Some(point) = point {
                if point.send(seed.reduction_point.clone()).is_ok() {
                    early.reduction_point = Some(seed.reduction_point);
                }
            }
        }
        session.park(early);
    }

    fn take_state(&mut self) -> Option<EarlyReadRafState> {
        // Drop the sender before joining so a thread waiting on `recv` exits instead of deadlocking.
        drop(
            self.point
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    fn finish(
        mut self,
        reduction_point: &[AkitaField],
    ) -> Result<Option<EarlyAddressPhases>, KernelError<AkitaField>> {
        let prepared = match self.take_state() {
            Some(EarlyReadRafState::Running(handle)) => join_propagating_panic(handle)?,
            Some(EarlyReadRafState::SpawnFailed(error)) => {
                return Err(spawn_error("read-raf-head-start", error));
            }
            None => None,
        };
        Ok((self.reduction_point.as_deref() == Some(reduction_point))
            .then_some(prepared)
            .flatten())
    }
}

impl Drop for EarlyInstructionReadRaf {
    fn drop(&mut self) {
        if let Some(EarlyReadRafState::Running(handle)) = self.take_state() {
            join_on_drop(handle);
        }
    }
}

struct EarlyPlaneAndClaims {
    plane: Option<ResidentLookupIndexPlane>,
    claim_columns: Arc<ConstantSuffix<u8>>,
    claim_bytes: Option<GatherClaimBytes>,
}

struct EarlyPlaneState(Option<JoinHandle<Result<EarlyPlaneAndClaims, MetalError>>>);

impl EarlyPlaneState {
    fn finish(mut self) -> Result<Option<EarlyPlaneAndClaims>, MetalError> {
        self.0.take().map(join_propagating_panic).transpose()
    }
}

impl Drop for EarlyPlaneState {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            join_on_drop(handle);
        }
    }
}

struct EarlyScannedRows {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    trace_elements: usize,
    plane_state: EarlyPlaneState,
    merged: MergedScanRows,
    present_tables: u64,
}

struct MergedScanRows {
    slots: Vec<u16>,
    block_starts: Vec<usize>,
    planes: AddressPhasePlanes,
    selected_tables: Vec<bool>,
}

struct DeviceAddressPhases {
    sequence: AddressPhaseSequence,
    selected_tables: Vec<bool>,
}

impl MetalInstructionReadRaf {
    fn admits(&self, trace_elements: usize) -> bool {
        trace_elements >= self.config.trace_cutoff_elements
            && trace_elements > 4 * self.config.cutoff_elements
    }

    fn upload_plane_and_claims(
        context: &SolinasMetal,
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Result<EarlyPlaneAndClaims, MetalError> {
        let _span =
            tracing::info_span!("MetalInstructionReadRaf::early_plane_and_claims").entered();
        let plane = match context.upload_instruction_ra_lookups(rows) {
            Ok(plane) => Some(plane),
            Err(error) if error.is_capacity_error() => None,
            Err(error) => return Err(error),
        };
        let claim_columns =
            OptimizedInstructionReadRafKernel::<AkitaField>::metal_claim_columns_of(rows);
        let claim_bytes = match context
            .upload_gather_claim_bytes(claim_columns.len(), |cycle| claim_columns[cycle])
        {
            Ok(claim_bytes) => Some(claim_bytes),
            Err(error) if error.is_capacity_error() => None,
            Err(error) => return Err(error),
        };
        Ok(EarlyPlaneAndClaims {
            plane,
            claim_columns,
            claim_bytes,
        })
    }

    fn scan_early_rows(
        &self,
        access: &RandomAccessRows,
        collected: &OnceLock<Arc<ConstantSuffix<InstructionCycleRow>>>,
    ) -> Result<Option<EarlyScannedRows>, KernelError<AkitaField>> {
        let trace_elements = access.cycles();
        let rows = Arc::new(InstructionCycleRow::collect_resident::<AkitaField>(
            access,
            trace_elements,
        )?);
        let _ = collected.set(Arc::clone(&rows));
        let plane_context = Arc::clone(&self.context);
        let plane_rows = Arc::clone(&rows);
        let plane_handle = Builder::new()
            .name("read-raf-early-plane".to_owned())
            .spawn(move || {
                run_in_background_pool(|| {
                    Self::upload_plane_and_claims(&plane_context, &plane_rows)
                })
            })
            .map_err(|error| spawn_error("read-raf-early-plane", error))?;
        let plane_state = EarlyPlaneState(Some(plane_handle));
        let merged = match self.merge_scan_rows(&rows, trace_elements) {
            Ok(merged) => merged,
            Err(error) if is_address_capacity_error(&error) => return Ok(None),
            Err(error) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
        };
        let present_tables = merged
            .selected_tables
            .iter()
            .enumerate()
            .filter(|(_, &selected)| selected)
            .fold(0u64, |mask, (table, _)| mask | (1u64 << table));
        Ok(Some(EarlyScannedRows {
            rows,
            trace_elements,
            plane_state,
            merged,
            present_tables,
        }))
    }

    fn weigh_early_rows(
        &self,
        scanned: EarlyScannedRows,
        reduction_point: &[AkitaField],
    ) -> Result<Option<EarlyAddressPhases>, KernelError<AkitaField>> {
        let EarlyScannedRows {
            rows,
            trace_elements,
            plane_state,
            merged,
            present_tables,
        } = scanned;
        let _span = tracing::info_span!("MetalInstructionReadRaf::head_start_weigh").entered();
        let mut address = match self.weigh_scan_rows(merged, &rows, trace_elements, reduction_point)
        {
            Ok(address) => address,
            Err(error) if is_address_capacity_error(&error) => return Ok(None),
            Err(error) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
        };
        let suffix_len =
            OptimizedInstructionReadRafKernel::<AkitaField>::metal_first_phase_suffix_len();
        let sums = address
            .sequence
            .phase(suffix_len as u32, None)
            .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?;
        let Some(EarlyPlaneAndClaims {
            plane,
            claim_columns,
            claim_bytes,
        }) = plane_state
            .finish()
            .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?
        else {
            return Ok(None);
        };
        Ok(Some(EarlyAddressPhases {
            rows,
            plane,
            address,
            first: (suffix_len, sums),
            claim_columns: Some(claim_columns),
            claim_bytes,
            present_tables: Some(present_tables),
        }))
    }

    const MERGE_BLOCK: usize = 1 << 16;

    fn device_address_phases(
        &self,
        rows: &ConstantSuffix<InstructionCycleRow>,
        trace_elements: usize,
        reduction_point: &[AkitaField],
    ) -> Result<DeviceAddressPhases, MetalError> {
        let merged = self.merge_scan_rows(rows, trace_elements)?;
        self.weigh_scan_rows(merged, rows, trace_elements, reduction_point)
    }

    fn merge_scan_rows(
        &self,
        rows: &ConstantSuffix<InstructionCycleRow>,
        trace_elements: usize,
    ) -> Result<MergedScanRows, MetalError> {
        const SLOTS: usize = 1 << 14;
        #[derive(Clone, Copy)]
        struct MergeCacheEntry {
            lookup_lo: u64,
            lookup_hi: u64,
            stamp: u32,
            slot: u16,
            packed: u8,
        }
        const EMPTY: MergeCacheEntry = MergeCacheEntry {
            lookup_lo: 0,
            lookup_hi: 0,
            stamp: 0,
            slot: 0,
            packed: 0,
        };
        let rows = rows.representatives();
        let rows = &rows[..rows.len().min(trace_elements)];
        if u32::try_from(rows.len()).is_err() {
            return Err(MetalError::InputTooLong(rows.len()));
        }
        let classify = |row: &InstructionCycleRow| -> Result<(u128, u8, usize), MetalError> {
            let table_plus_one = row.table_index().map_or(0, |table| table + 1);
            let (packed, rank) = u8::try_from(table_plus_one)
                .ok()
                .and_then(|value| instruction_read_raf_claim_and_count_rank(value, row.raf_flag()))
                .ok_or(MetalError::InputTooLong(table_plus_one))?;
            Ok((row.lookup_index(), packed, rank))
        };
        let invariant_mask = address_phase_invariant_table_mask();
        let mut slots: Vec<u16> = Vec::with_capacity(rows.len());
        let merged: Vec<(Vec<u32>, [u32; ADDRESS_PHASE_SUB_SEGMENTS])> = rows
            .par_chunks(Self::MERGE_BLOCK)
            .zip(slots.spare_capacity_mut()[..rows.len()].par_chunks_mut(Self::MERGE_BLOCK))
            .enumerate()
            .map_init(
                || vec![EMPTY; SLOTS],
                |cache, (block, (block_rows, block_slots))| {
                    let first = block * Self::MERGE_BLOCK;
                    let stamp = (block + 1) as u32;
                    let mut counts = [0u32; ADDRESS_PHASE_SUB_SEGMENTS];
                    let mut firsts = Vec::with_capacity(block_rows.len());
                    for (offset, (row, slot)) in block_rows.iter().zip(block_slots).enumerate() {
                        let (lookup, packed, rank) = classify(row)?;
                        let lookup_lo = lookup as u64;
                        let lookup_hi = (lookup >> 64) as u64;
                        let hash = (lookup_lo ^ lookup_hi.rotate_left(29))
                            .wrapping_add(u64::from(packed))
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let entry = &mut cache[(hash >> 50) as usize];
                        if entry.stamp != stamp
                            || entry.lookup_lo != lookup_lo
                            || entry.lookup_hi != lookup_hi
                            || entry.packed != packed
                        {
                            let merged_slot = firsts.len() as u16;
                            *entry = MergeCacheEntry {
                                lookup_lo,
                                lookup_hi,
                                stamp,
                                slot: merged_slot,
                                packed,
                            };
                            let sub = address_phase_upper_sub_bucket(lookup, rank, invariant_mask);
                            counts[rank * ADDRESS_PHASE_SUB_BUCKETS + sub] += 1;
                            firsts.push((first + offset) as u32);
                        }
                        let _ = slot.write(entry.slot);
                    }
                    Ok((firsts, counts))
                },
            )
            .collect::<Result<Vec<_>, MetalError>>()?;
        // SAFETY: `slots` has capacity for every row, and the successful parallel merge initialized each slot.
        unsafe { slots.set_len(rows.len()) };
        let mut block_starts = Vec::with_capacity(merged.len() + 1);
        let mut merged_rows = 0;
        for (firsts, _) in &merged {
            block_starts.push(merged_rows);
            merged_rows += firsts.len();
        }
        block_starts.push(merged_rows);
        let planes = self.context.prepare_address_phase_planes_from_blocks(
            &merged,
            |(_, counts)| counts,
            |(firsts, _)| firsts.as_slice(),
            |index| classify(&rows[index as usize]),
        )?;
        let selected_tables = (0..ADDRESS_SUFFIX_TABLES)
            .map(|table| planes.selects_table(table))
            .collect();
        Ok(MergedScanRows {
            slots,
            block_starts,
            planes,
            selected_tables,
        })
    }

    fn weigh_scan_rows(
        &self,
        merged: MergedScanRows,
        rows: &ConstantSuffix<InstructionCycleRow>,
        trace_elements: usize,
        reduction_point: &[AkitaField],
    ) -> Result<DeviceAddressPhases, MetalError> {
        let weights = PrefixCycleWeights::new_with_min_inner_bits(
            reduction_point,
            rows.prefix_len(),
            Self::MERGE_BLOCK.trailing_zeros() as usize,
        );
        let scanned_rows = rows.representatives().len().min(trace_elements);
        let MergedScanRows {
            slots,
            block_starts,
            planes,
            selected_tables,
        } = merged;
        if weights.rows() != scanned_rows || slots.len() != scanned_rows {
            return Err(MetalError::InputTooLong(weights.rows()));
        }
        let slot_blocks: Vec<&[u16]> = slots.chunks(Self::MERGE_BLOCK).collect();
        let sequence = self
            .context
            .prepare_address_phase_sequence_from_scaled_block_weights(
                planes,
                self.config.address_dispatch,
                &block_starts,
                &slot_blocks,
                |block, block_slots, sums| {
                    let first = block * Self::MERGE_BLOCK;
                    if let Some((inner, outer)) =
                        weights.single_outer_slice(first, block_slots.len())
                    {
                        for (&slot, &weight) in block_slots.iter().zip(inner.iter()) {
                            sums[usize::from(slot)] += weight;
                        }
                        outer
                    } else {
                        weights.for_each_in_range(first, block_slots.len(), |offset, weight| {
                            sums[usize::from(block_slots[offset])] += weight;
                        });
                        AkitaField::one()
                    }
                },
            )?;
        Ok(DeviceAddressPhases {
            sequence,
            selected_tables,
        })
    }
}

impl PrepareKernel<AkitaField, InstructionReadRaf<AkitaField>> for MetalInstructionReadRaf {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, InstructionReadRaf<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = InstructionReadRaf<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let dimensions = inputs.relation.dimensions();
        let trace_elements = 1usize << dimensions.log_t();
        let mut early = match session.take::<EarlyInstructionReadRaf>() {
            Some(early) => early.finish(&inputs.points.lookup_output)?,
            None => None,
        }
        .filter(|early| early.rows.len() == trace_elements);
        let rows: Arc<ConstantSuffix<InstructionCycleRow>> = match &early {
            Some(early) => Arc::clone(&early.rows),
            None => Arc::new(InstructionCycleRow::collect(witness, trace_elements)?),
        };
        session.park(SharedInstructionRows(Arc::clone(&rows)));
        crate::reference::akita::attach_committed_trace_cycle_rows(session, &rows);
        let (early_claim_columns, early_claim_bytes) =
            early.as_mut().map_or((None, None), |early| {
                (early.claim_columns.take(), early.claim_bytes.take())
            });
        let early_present_tables = early.as_ref().and_then(|early| early.present_tables);
        let new_cpu = |host_scans: bool| -> Result<_, KernelError<AkitaField>> {
            let mut cpu = if host_scans {
                OptimizedInstructionReadRafKernel::new(
                    dimensions,
                    &inputs.points.lookup_output,
                    Arc::clone(&rows),
                    inputs.challenges.gamma,
                )
            } else {
                OptimizedInstructionReadRafKernel::new_with_external_address_phases(
                    dimensions,
                    &inputs.points.lookup_output,
                    Arc::clone(&rows),
                    inputs.challenges.gamma,
                    0,
                    early_present_tables,
                )
            }?;
            let adopted = early_claim_columns
                .as_ref()
                .is_some_and(|columns| cpu.metal_adopt_claim_columns(Arc::clone(columns)));
            if !adopted {
                cpu.metal_snap_claim_columns();
            }
            Ok(cpu)
        };
        if !self.admits(trace_elements) {
            return Ok(Box::new(new_cpu(true)?));
        }
        let cycle_factors = 1 + dimensions.num_virtual_ra_polys();
        let prefaulted = if cycle_factors == CYCLE_FACTORS {
            match session.take::<EarlyCycleTables>() {
                Some(EarlyCycleTables::Ready(tables)) => Some(tables),
                Some(EarlyCycleTables::Failed(error)) => {
                    return Err(KernelError::SumcheckKernel(metal_error(&error)));
                }
                None => match self.context.prefault_pooled_product_tables(
                    &self.product_tables_pool,
                    CYCLE_FACTORS,
                    trace_elements / 2,
                ) {
                    Ok(tables) => Some(tables),
                    Err(error) if is_product_capacity_error(&error) => None,
                    Err(error) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
                },
            }
        } else {
            None
        };
        let (cpu, plane, address, first) = if let Some(early) = early {
            (
                new_cpu(false)?,
                early.plane,
                Some(early.address),
                Some(early.first),
            )
        } else {
            let span = tracing::info_span!("MetalInstructionReadRaf::upload_lookups");
            let address_span = tracing::info_span!("MetalInstructionReadRaf::address_prepare");
            let device_address = trace_elements >= self.config.address_trace_cutoff_elements;
            let (cpu, (plane, address)) = rayon::join(
                || new_cpu(!device_address),
                || {
                    rayon::join(
                        || span.in_scope(|| self.context.upload_instruction_ra_lookups(&rows)),
                        || {
                            device_address.then(|| {
                                address_span.in_scope(|| {
                                    self.device_address_phases(
                                        &rows,
                                        trace_elements,
                                        &inputs.points.lookup_output,
                                    )
                                })
                            })
                        },
                    )
                },
            );
            let mut cpu = cpu?;
            let plane = match plane {
                Ok(plane) => Some(plane),
                Err(error) if error.is_capacity_error() => None,
                Err(error) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
            };
            let address = match address {
                Some(Ok(address)) => Some(address),
                Some(Err(error)) if is_address_capacity_error(&error) => None,
                Some(Err(error)) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
                None => None,
            };
            if device_address && address.is_none() {
                cpu = new_cpu(true)?;
            }
            (cpu, plane, address, None)
        };
        if plane.is_some() {
            let log_t = trace_elements.ilog2() as usize;
            let mut spare = session.take::<SpareFieldBuffers>().or_else(|| {
                let (dense_a_bytes, dense_b_bytes) =
                    self.instruction_ra.dense_table_bytes(log_t)?;
                let (stage1, stage2, lease) =
                    try_checkout_column_pool(&self.outer_workspace, |buffers| {
                        let (l1, l2) = (buffers.stage1.length(), buffers.stage2.length());
                        l1.max(l2) >= dense_a_bytes && l1.min(l2) >= dense_b_bytes
                    })?;
                Some(SpareFieldBuffers::new(vec![
                    SpareBuffer::new(stage1, Some(Arc::clone(&lease))),
                    SpareBuffer::new(stage2, Some(lease)),
                ]))
            });
            match self
                .instruction_ra
                .prefaulted_storage(&self.context, log_t, spare.as_mut())
            {
                Ok(Some(storage)) => session.park(storage),
                Ok(None) => {}
                Err(error) => return Err(KernelError::SumcheckKernel(metal_error(&error))),
            }
        } else {
            // Release the unused spares before preparing the cycle phase to limit peak memory.
            drop(session.take::<SpareFieldBuffers>());
        }
        let entry_on_lane = plane.is_some() && cpu.metal_factor_count() == 9;
        let late_seed = session.take::<BytecodePushforwardSeed<AkitaField>>();
        let early_pushforwards =
            if let Some(early) = session.take::<Arc<EarlyPushforwards<AkitaField>>>() {
                if let Some(seed) = late_seed {
                    early.metal_start_more(seed, &self.context);
                }
                Some(early)
            } else {
                let seed = match (session.take::<UnstartedPushforwardSeed>(), late_seed) {
                    (Some(UnstartedPushforwardSeed(mut seed)), late) => {
                        if let Some(late) = late {
                            seed.base.extend(late.base);
                            seed.weighted.extend(late.weighted);
                        }
                        Some(seed)
                    }
                    (None, late) => late,
                };
                seed.map(|seed| Arc::new(EarlyPushforwards::new(seed, Arc::clone(&rows))))
            };
        if let Some(early) = &early_pushforwards {
            session.park(Arc::clone(early));
        }
        let bytecode_columns = Arc::new(DeferredBytecodeColumns::new(
            Arc::clone(&self.context),
            Arc::clone(&rows),
        ));
        session.park(Arc::clone(&bytecode_columns));
        let booleanity_rows = session
            .take::<Arc<DeferredBooleanityRows>>()
            .filter(|deferred| Arc::ptr_eq(deferred.source(), &rows))
            .or_else(|| {
                DeferredBooleanityRows::new(&self.context, Arc::clone(&rows)).map(Arc::new)
            });
        if let Some(booleanity_rows) = &booleanity_rows {
            session.park(Arc::clone(booleanity_rows));
            session.park(InstructionRaLookupRows(Arc::clone(booleanity_rows)));
        }
        let claim_bytes = early_claim_bytes;
        let constant_suffix = (rows.prefix_len() < trace_elements)
            .then(|| (rows.prefix_len(), rows[rows.prefix_len()].lookup_index()));
        let early_ra_address = (booleanity_rows.is_some()
            && Stage5InstructionRa::enabled(trace_elements, self.instruction_ra))
        .then(Vec::new);
        let mut kernel = MetalInstructionReadRafKernel {
            cpu,
            claim_bytes,
            context: Arc::clone(&self.context),
            config: self.config,
            trace_elements,
            constant_suffix,
            entry_on_lane,
            early_pushforwards,
            bytecode_columns: Some(bytecode_columns),
            booleanity_rows,
            cycle_point: Vec::new(),
            early_ra_address,
            early_ra: None,
            early_masses: None,
            prefaulted: prefaulted.filter(|_| entry_on_lane),
            plane,
            address,
            sequence: None,
            spare: None,
        };
        if kernel.address.is_some() {
            kernel.install_device_address_phase(first)?;
        }
        Ok(Box::new(kernel))
    }
}

pub(super) fn metal_error(error: &dyn Display) -> SumcheckKernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: error.to_string(),
    }
}

// Defer the `MTLBuffer` unmaps until the first cycle command is scheduled to avoid commit contention.
fn spawn_address_drop(address: DeviceAddressPhases) {
    crate::mem::track_background_thread(
        Builder::new()
            .name("read-raf-address-drop".to_owned())
            .spawn(move || drop(address)),
    );
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalInstructionReadRafKernel {
    cpu: OptimizedInstructionReadRafKernel<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    context: Arc<SolinasMetal>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    config: InstructionReadRafMetalConfig,
    trace_elements: usize,
    constant_suffix: Option<(usize, u128)>,
    entry_on_lane: bool,
    early_pushforwards: Option<Arc<EarlyPushforwards<AkitaField>>>,
    booleanity_rows: Option<Arc<DeferredBooleanityRows>>,
    cycle_point: Vec<AkitaField>,
    early_ra_address: Option<Vec<AkitaField>>,
    early_ra: Option<Stage5InstructionRa>,
    early_masses: Option<EarlyMasses>,
    bytecode_columns: Option<Arc<DeferredBytecodeColumns>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    prefaulted: Option<PrefaultedProductTables>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    plane: Option<ResidentLookupIndexPlane>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    claim_bytes: Option<GatherClaimBytes>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    address: Option<DeviceAddressPhases>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<ProductSequence>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    spare: Option<SpareProductTables>,
}

impl MetalInstructionReadRafKernel {
    fn install_device_address_phase(
        &mut self,
        ready: Option<(usize, AddressPhaseSums)>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let Some(address) = self.address.as_mut() else {
            return Ok(());
        };
        let Some((phase, suffix_len, previous)) = self.cpu.metal_address_phase_request() else {
            return Ok(());
        };
        let _span = tracing::info_span!("MetalInstructionReadRaf::address_phase", phase).entered();
        let previous_table = previous
            .map(|previous| -> Result<_, SumcheckKernelError<AkitaField>> {
                let slice: &[AkitaField; ADDRESS_RAF_BINS] = previous
                    .try_into()
                    .map_err(|_| metal_error(&"read-RAF phase eq table is not one chunk wide"))?;
                Ok(std::array::from_fn(|i| Fp128::from_jolt_field(&slice[i])))
            })
            .transpose()?;
        let ready = ready
            .filter(|(ready_suffix_len, _)| phase == 0 && *ready_suffix_len == suffix_len)
            .map(|(_, sums)| sums);
        // Dispatch directly from this thread (avoiding Rayon queue delay).
        let sums = match ready {
            Some(sums) => sums,
            None => address
                .sequence
                .phase(suffix_len as u32, previous_table.as_ref())
                .map_err(|error| metal_error(&error))?,
        };
        let host_sums = self.cpu.metal_host_phase_scan(phase)?;
        let host = |values: &[Fp128]| -> Vec<AkitaField> {
            values.iter().map(|value| value.into_jolt_field()).collect()
        };
        let raf = sums.raf();
        let suffixes = address
            .selected_tables
            .iter()
            .enumerate()
            .map(|(table, selected)| {
                selected
                    .then(|| sums.suffix().table(table).map(host))
                    .flatten()
            })
            .collect();
        self.cpu.metal_install_address_phase(
            phase,
            host_sums,
            MetalAddressPhaseSums {
                shift_half: host(raf.shift_half()),
                left: host(raf.left()),
                right: host(raf.right()),
                shift_full: host(raf.shift_full()),
                identity: host(raf.identity()),
                upper_all_ones: host(raf.upper_all_ones()),
                suffixes,
            },
        );
        Ok(())
    }

    fn offload_cycle(
        &mut self,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        let factors = self.cpu.metal_factor_count();
        let (e_in, e_out) = self.cpu.metal_cycle_weights()?;
        let plane = self.plane.take();
        let claim_bytes = self.claim_bytes.take();
        let fallback_columns = claim_bytes
            .is_none()
            .then(|| self.cpu.metal_claim_columns(self.trace_elements))
            .flatten();
        let sequence = match (self.cpu.metal_cycle_gather(), plane) {
            (Some(gather), Some(plane)) if factors == CYCLE_FACTORS => {
                let _span =
                    tracing::info_span!("MetalInstructionReadRaf::gather_prepare").entered();
                Some(
                    claim_bytes
                        .map_or_else(
                            || {
                                let cols =
                                    fallback_columns.as_deref().unwrap_or(gather.claim_bytes);
                                self.context
                                    .upload_gather_claim_bytes(self.trace_elements, |cycle| {
                                        cols[cycle]
                                    })
                            },
                            Ok,
                        )
                        .and_then(|claim_bytes| {
                            let constant_suffix =
                                self.constant_suffix.map(|(prefix_len, tail_lookup)| {
                                    (prefix_len, gather.claim_bytes[prefix_len], tail_lookup)
                                });
                            self.context.prepare_gathered_product_sequence(
                                self.prefaulted.take(),
                                GatheredProductInput {
                                    plane: &plane,
                                    claim_bytes,
                                    e_in,
                                    e_out,
                                    constant_suffix,
                                },
                                |index| match index.checked_sub(256) {
                                    None => gather.val[index],
                                    Some(index) => gather.columns[index >> 16][index & 0xffff],
                                },
                                self.config.dispatch,
                            )
                        }),
                )
            }
            _ => None,
        };
        let Some(sequence) = sequence else {
            self.drop_address_off_thread();
            return Ok(self.cpu.metal_host_cycle_message(round, previous_claim)?);
        };
        self.start_background();
        let mut sequence = match sequence {
            Ok(sequence) => sequence,
            Err(error) if is_product_capacity_error(&error) => {
                // Capacity fallback is valid here because the CPU still owns the cycle factors.
                self.drop_address_off_thread();
                return Ok(self.cpu.metal_host_cycle_message(round, previous_claim)?);
            }
            Err(error) => {
                self.drop_address_off_thread();
                return Err(metal_error(&error));
            }
        };
        self.cpu.metal_release_cycle_factors()?;
        let _span = tracing::info_span!("MetalInstructionReadRaf::first_message").entered();
        let (e_in, e_out) = self.cpu.metal_cycle_weights()?;
        let mut pending_address = self.address.take();
        let q_evals = sequence
            .message_with_on_scheduled(e_in, e_out, || {
                if let Some(address) = pending_address.take() {
                    spawn_address_drop(address);
                }
            })
            .map_err(|error| metal_error(&error))?;
        self.sequence = Some(sequence);
        Ok(self.cpu.metal_cycle_message(&q_evals, previous_claim)?)
    }

    fn drop_address_off_thread(&mut self) {
        if let Some(address) = self.address.take() {
            spawn_address_drop(address);
        }
    }

    fn restore_cpu_tail(
        &mut self,
        sequence: ProductSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let _span = tracing::info_span!("MetalInstructionReadRaf::readback").entered();
        let mut tables = vec![
            vec![AkitaField::zero(); sequence.current_elements()];
            self.cpu.metal_factor_count()
        ];
        sequence
            .read_current_factor_tables(&mut tables)
            .map_err(|error| metal_error(&error))?;
        self.spare = sequence.into_spare_tables();
        Ok(self.cpu.metal_restore_dense(tables)?)
    }

    fn start_background(&self) {
        if let Some(columns) = &self.bytecode_columns {
            if let Some(early) = &self.early_pushforwards {
                let notify = Arc::clone(early);
                columns.start_with_notify(move || notify.notify_columns_changed());
            } else {
                columns.start_with_notify(|| {});
            }
        }
        if let Some(early) = &self.early_pushforwards {
            let columns_weak = self.bytecode_columns.as_ref().map(Arc::downgrade);
            early.metal_start_when_ready(&self.context, move || {
                let Some(deferred) = columns_weak.as_ref().and_then(Weak::upgrade) else {
                    return ColumnsPoll::Unavailable;
                };
                deferred.poll_columns()
            });
        }
        if let Some(rows) = &self.booleanity_rows {
            rows.start();
        }
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalInstructionReadRafKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self
            .sequence
            .as_ref()
            .is_some_and(|sequence| sequence.current_elements() > self.config.cutoff_elements)
            || (self.sequence.is_none() && self.entry_on_lane && self.cpu.metal_at_cycle_entry())
        {
            RoundExecutionDomain::Accelerator
        } else {
            RoundExecutionDomain::Host
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        if let Some(challenge) = bind.filter(|_| round > self.cpu.metal_address_rounds()) {
            self.cycle_point.push(challenge);
            if let Some(early) = &mut self.early_ra {
                early.try_dispatch(&self.cycle_point);
            }
        } else if let (Some(challenge), Some(address)) = (bind, &mut self.early_ra_address) {
            address.push(challenge);
            if round == self.cpu.metal_address_rounds() {
                if let (Some(address), Some(rows)) =
                    (self.early_ra_address.take(), self.booleanity_rows.as_ref())
                {
                    self.early_ra = Stage5InstructionRa::start(
                        Arc::clone(&self.context),
                        Arc::clone(rows),
                        address,
                        self.trace_elements,
                    )?;
                }
            }
        }
        if let Some(mut sequence) = self.sequence.take() {
            if sequence.current_elements() <= self.config.cutoff_elements {
                self.restore_cpu_tail(sequence)?;
                return self.cpu.prove_round(bind, round, previous_claim);
            }
            let challenge =
                bind.ok_or_else(|| metal_error(&"device cycle round without its challenge"))?;
            let _span = tracing::info_span!(
                "MetalInstructionReadRaf::round",
                elements = sequence.current_elements()
            )
            .entered();
            self.cpu.metal_bind_offloaded(challenge)?;
            let (e_in, e_out) = self.cpu.metal_cycle_weights()?;
            let q_evals = sequence
                .bind_and_message(challenge, e_in, e_out)
                .map_err(|error| metal_error(&error))?;
            self.sequence = Some(sequence);
            return Ok(self.cpu.metal_cycle_message(&q_evals, previous_claim)?);
        }
        if self.address.is_some() && round < self.cpu.metal_address_rounds() {
            if let Some(challenge) = bind {
                self.cpu.metal_bind_address(challenge)?;
            }
            if round == BACKGROUND_START_ROUND {
                self.start_background();
            }
            self.install_device_address_phase(None)?;
            return Ok(self.cpu.metal_address_message(previous_claim));
        }
        match bind {
            Some(challenge) if round == self.cpu.metal_address_rounds() => {
                {
                    let _span =
                        tracing::info_span!("MetalInstructionReadRaf::enter_cycle").entered();
                    self.cpu.metal_enter_cycle(challenge)?;
                }
                self.offload_cycle(round, previous_claim)
            }
            _ => {
                self.drop_address_off_thread();
                self.cpu.prove_round(bind, round, previous_claim)
            }
        }
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_cpu_tail(sequence)?;
        }
        self.cycle_point.push(bind);
        if let Some(early) = self
            .early_pushforwards
            .take()
            .filter(|_| self.cycle_point.len() == self.trace_elements.ilog2() as usize)
        {
            let point = self.cycle_point.iter().rev().copied().collect::<Vec<_>>();
            let seed = BytecodePushforwardSeed {
                base: vec![point.clone()],
                weighted: vec![point],
            };
            let columns = self
                .bytecode_columns
                .take()
                .and_then(|columns| columns.filled());
            if columns.is_none() {
                early.signal_urgent();
            }
            match columns {
                Some(columns) => {
                    early.metal_start_late_gpu(seed, Arc::clone(&self.context), Some(columns));
                }
                None => early.start_late(seed),
            }
        }
        // Precompute masses for `PrefaultDuringAddressPhase` once the full cycle point is known.
        self.early_masses = self
            .booleanity_rows
            .take()
            .filter(|_| {
                self.trace_elements >= EARLY_PUSHFORWARD_CUTOFF_ELEMENTS
                    && self.cycle_point.len() == self.trace_elements.ilog2() as usize
            })
            .and_then(|rows| rows.written_rows(self.trace_elements))
            .and_then(|rows| {
                EarlyMasses::start(
                    Arc::clone(&self.context),
                    rows,
                    None,
                    EARLY_PUSHFORWARD_CHUNKS,
                    std::mem::take(&mut self.cycle_point),
                )
            });
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalInstructionReadRafKernel {
    type Relation = InstructionReadRaf<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        self.cpu.output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }

    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        if let Some(early) = self.early_ra.take() {
            session.park(early);
        }
        if let Some(spare) = self.spare.take() {
            session.park(spare);
        }
        if let Some(early) = self.early_masses.take() {
            session.park(early);
        }
        crate::mem::drop_in_background_thread(self);
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::num::NonZeroUsize;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use jolt_claims::protocols::jolt::geometry::instruction::InstructionReadRafDimensions;
    use jolt_claims::protocols::jolt::relations::instruction::{
        InstructionReadRafChallenges, InstructionReadRafInputClaims,
    };
    use jolt_field::Ring as _;

    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};

    #[test]
    fn early_read_raf_finish_propagates_worker_panic_and_spawn_error() -> Result<(), Box<dyn Error>>
    {
        let make = |state| EarlyInstructionReadRaf {
            reduction_point: None,
            point: Mutex::new(None),
            state: Mutex::new(Some(state)),
            rows: Arc::new(OnceLock::new()),
            log_t: 14,
        };
        let handle = Builder::new().spawn(
            || -> Result<Option<EarlyAddressPhases>, KernelError<AkitaField>> {
                #[expect(
                    clippy::panic,
                    reason = "injects a worker panic to verify resume_unwind"
                )]
                {
                    panic!("injected early read-raf panic")
                }
            },
        )?;
        match catch_unwind(AssertUnwindSafe(|| {
            make(EarlyReadRafState::Running(handle)).finish(&[])
        })) {
            Err(payload) => assert_eq!(
                payload.downcast_ref::<&str>().copied(),
                Some("injected early read-raf panic")
            ),
            Ok(_) => return Err("worker panic did not propagate".into()),
        }
        assert!(matches!(
            make(EarlyReadRafState::SpawnFailed(IoError::other(
                "simulated thread limit"
            )))
            .finish(&[]),
            Err(KernelError::SumcheckKernel(
                SumcheckKernelError::ComputeBackend {
                    backend: "metal",
                    ..
                }
            ))
        ));
        Ok(())
    }

    #[test]
    fn non_capacity_metal_error_propagates_from_prepare() -> Result<(), Box<dyn Error>> {
        let context = Arc::new(SolinasMetal::for_akita()?);
        let log_t = 14;
        let (mut prepared_err, mut injected) = (None, 0);
        with_trace_backend(log_t, 4, mixed_rows(23), |backend, _| {
            let Some(v) = NonZeroUsize::new(8) else {
                return;
            };
            let relation =
                InstructionReadRaf::new(InstructionReadRafDimensions::new(log_t, 128, v));
            let claims = InstructionReadRafInputClaims {
                lookup_output: AkitaField::zero(),
                left_lookup_operand: AkitaField::zero(),
                right_lookup_operand: AkitaField::zero(),
            };
            let pt: Vec<_> = (0..log_t as u64)
                .map(|i| AkitaField::from_u64(i * 19 + 5))
                .collect();
            let points = InstructionReadRafInputClaims {
                lookup_output: pt.clone(),
                left_lookup_operand: pt.clone(),
                right_lookup_operand: pt,
            };
            let challenges = InstructionReadRafChallenges {
                gamma: AkitaField::from_u64(17),
            };
            let fail = FailNextCommitGuard::fail_all(&context);
            prepared_err = MetalInstructionReadRaf {
                context: Arc::clone(&context),
                config: InstructionReadRafMetalConfig::default(),
                instruction_ra: InstructionRaVirtualizationMetalConfig::default(),
                product_tables_pool: ProductTablesPool::default(),
                outer_workspace: ColumnPool::default(),
                _keep_alive: None,
            }
            .prepare(
                &mut ProofSession::default(),
                backend,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
            )
            .err();
            injected = fail.injected_count();
        });
        assert!(matches!(
            prepared_err,
            Some(KernelError::SumcheckKernel(
                SumcheckKernelError::ComputeBackend {
                    backend: "metal",
                    ..
                }
            ))
        ));
        assert!(injected >= 1);
        Ok(())
    }
}
