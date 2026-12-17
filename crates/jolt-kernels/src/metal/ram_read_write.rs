use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io::Error as IoError;
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{Builder, JoinHandle};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_akita::AkitaField;
use jolt_field::{Ring as _, Zero as _};
use jolt_openings::CommitmentScheme;
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::ram_read_write_checking::RamReadWriteChecking;
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::deferred::build_pool;
use super::instruction_input::LaterStagesHeadStart;
use super::registers_read_write::DeviceGate;
use super::solinas::{
    BuiltRamCyclePrefix, IncSubBlock, MetalError, PrefixBuildConfig, PrefixFillBatch, PrefixGroup,
    RamCycleHandoff, RamCyclePrefix, RamCycleSecondLevel, SolinasMetal, ValChunk, VAL_CHUNK_TARGET,
};
use super::spartan_product::metal_error;
use super::{device_error, MetalBackend};
use crate::optimized::ram_read_write::{CycleMajorEntry, RamReadWriteKernel, NO_ACCESS};
use crate::optimized::ram_trace::{BesideRamColumns, RamAccessColumns};
use crate::optimized::support::{
    eq_round_error, run_in_head_start_pool_with_threads, GruenRoundMessage, HeadStartQos,
};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

const BLOCK_BITS: usize = 12;
const SECOND_LEVEL_BITS: usize = 14;
const FILL_CYCLES: usize = 1 << 18;

fn block_bits(cycles: usize) -> Option<usize> {
    let bits = BLOCK_BITS.min(cycles.checked_ilog2()?.checked_sub(2)? as usize);
    (bits >= BLOCK_BITS).then_some(bits)
}

fn second_level_bits(cycles: usize, block_bits: usize) -> usize {
    SECOND_LEVEL_BITS.min((cycles.trailing_zeros() as usize).saturating_sub(block_bits))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RamReadWriteMetalConfig {
    pub trace_cutoff_elements: usize,
    pub second_level_groups: usize,
}

impl Default for RamReadWriteMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 20,
            second_level_groups: 1 << 20,
        }
    }
}

type KernelBox = Box<dyn SumcheckKernel<AkitaField, Relation = RamReadWriteChecking<AkitaField>>>;

struct MetalRamReadWrite {
    context: Arc<SolinasMetal>,
    config: RamReadWriteMetalConfig,
    later_stages: LaterStagesHeadStart,
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.ram_read_write = Box::new(MetalRamReadWrite {
        context: Arc::clone(&metal.context),
        config: metal.config.ram_read_write,
        later_stages: LaterStagesHeadStart::new(metal),
    });
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct EarlyRamPrefix {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    filled: Arc<Mutex<Option<EarlyFill>>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    stage2: Arc<DeviceGate>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    write_protected: Arc<OnceLock<Vec<(usize, usize)>>>,
}

pub(super) fn publish_write_protected(session: &ProofSession, intervals: &[(usize, usize)]) {
    if let Some(early) = session.state::<EarlyRamPrefix>() {
        let _ = early.write_protected.set(intervals.to_vec());
    }
}

impl Drop for EarlyRamPrefix {
    fn drop(&mut self) {
        self.stage2.open();
    }
}

fn lock_early_fill(slot: &Mutex<Option<EarlyFill>>) -> MutexGuard<'_, Option<EarlyFill>> {
    slot.lock()
        .unwrap_or_else(|_| resume_unwind(Box::new("EarlyRamPrefix mutex poisoned")))
}

struct JoinedSecond(Option<JoinHandle<Result<RamCycleSecondLevel, MetalError>>>);

impl JoinedSecond {
    fn join(mut self) -> Result<Option<RamCycleSecondLevel>, MetalError> {
        let Some(handle) = self.0.take() else {
            return Ok(None);
        };
        match handle.join() {
            Ok(Ok(level)) => Ok(Some(level)),
            Ok(Err(error))
                if error.is_capacity_error() || matches!(error, MetalError::EmptyInput) =>
            {
                Ok(None)
            }
            Ok(Err(error)) => Err(error),
            Err(panic) => resume_unwind(panic),
        }
    }
}

impl Drop for JoinedSecond {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Debug)]
enum PrefixFillError {
    Metal(MetalError),
    Spawn(IoError),
}

impl From<MetalError> for PrefixFillError {
    fn from(error: MetalError) -> Self {
        Self::Metal(error)
    }
}

impl Display for PrefixFillError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Metal(error) => error.fmt(f),
            Self::Spawn(error) => write!(f, "failed to spawn ram-second-level thread: {error}"),
        }
    }
}

struct EarlyFill {
    cycles: usize,
    block_bits: usize,
    filled: FilledPrefix,
    pre_marked_intervals: Vec<(usize, usize)>,
}

fn weight_capacity_bound(cycles: usize) -> usize {
    1 << (cycles.trailing_zeros() as usize / 2 + 1)
}

pub(super) fn head_start(
    metal: &MetalBackend,
    session: &mut ProofSession,
    cycles: usize,
) -> Option<BesideRamColumns> {
    let context = Arc::clone(&metal.context);
    let config = metal.config.ram_read_write;
    let block_bits = block_bits(cycles).filter(|_| cycles >= config.trace_cutoff_elements)?;
    let slot = Arc::new(Mutex::new(None));
    let stage2 = Arc::<DeviceGate>::default();
    let write_protected = Arc::new(OnceLock::<Vec<(usize, usize)>>::new());
    session.park(EarlyRamPrefix {
        filled: Arc::clone(&slot),
        stage2: Arc::clone(&stage2),
        write_protected: Arc::clone(&write_protected),
    });
    Some(Box::new(move |columns| {
        let Some(pre_marked_intervals) = write_protected.get().cloned() else {
            return;
        };
        #[cfg(feature = "parallel")]
        let width = (rayon::current_num_threads() * 2 / 3).max(1);
        #[cfg(not(feature = "parallel"))]
        let width = 1;
        let filled = run_in_head_start_pool_with_threads(width, HeadStartQos::Default, || {
            fill_prefix(
                &context,
                config,
                columns,
                &|address| {
                    pre_marked_intervals
                        .iter()
                        .any(|&(start, end)| address >= start && address < end)
                },
                PrefixFillGeometry {
                    cycles,
                    block_bits,
                    weight_capacity: weight_capacity_bound(cycles),
                    gamma: AkitaField::zero(),
                },
                Some(stage2),
            )
        });
        match filled {
            Ok(Some(filled)) => {
                *lock_early_fill(&slot) = Some(EarlyFill {
                    cycles,
                    block_bits,
                    filled,
                    pre_marked_intervals,
                });
            }
            Err(PrefixFillError::Metal(error)) if error.is_capacity_error() => {}
            Err(error) => {
                tracing::warn!(%error, "early RAM read-write device prefix failed");
            }
            Ok(None) => {}
        }
    }))
}

pub(super) fn wake_second_level(session: &ProofSession) {
    if let Some(early) = session.state::<EarlyRamPrefix>() {
        early.stage2.open();
    }
}

pub(super) fn wake_early_prefix(session: &ProofSession) {
    if let Some(early) = session.state::<EarlyRamPrefix>() {
        early.stage2.open();
        let slot = lock_early_fill(&early.filled);
        if let Some(fill) = slot.as_ref() {
            fill.filled.prefix.prefix.touch_columns();
        }
    }
}

impl PrepareKernel<AkitaField, RamReadWriteChecking<AkitaField>> for MetalRamReadWrite {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RamReadWriteChecking<AkitaField>>,
    ) -> Result<KernelBox, KernelError<AkitaField>> {
        self.later_stages.start(session, witness);
        let tau_low = inputs.relation.product_tau_low();
        let cycles = 1usize << tau_low.len();
        let Some(block_bits) =
            block_bits(cycles).filter(|_| cycles >= self.config.trace_cutoff_elements)
        else {
            let mut cpu = RamReadWriteKernel::prepare(session, witness, &inputs)?;
            cpu.keep_unbound_columns();
            return Ok(Box::new(cpu));
        };
        let gamma = inputs.challenges.gamma;
        let gruen = GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh);
        let weights = gruen.e_in_current().len().max(gruen.e_out_current().len());
        let geometry = PrefixFillGeometry {
            cycles,
            block_bits,
            weight_capacity: weights,
            gamma,
        };
        let (mut cpu, filled) = match session.take::<EarlyRamPrefix>() {
            Some(early) => {
                early.stage2.open();
                let cpu = RamReadWriteKernel::prepare(session, witness, &inputs)?;
                let relation_intervals = inputs.relation.write_protected_word_intervals();
                let early = lock_early_fill(&early.filled).take().filter(|fill| {
                    fill.cycles == cycles
                        && fill.block_bits == block_bits
                        && fill.filled.weight_capacity >= weights
                        && fill.pre_marked_intervals == relation_intervals
                });
                let filled = match (early, cpu.unbound_columns()) {
                    (Some(mut early), _) => {
                        early.filled.prefix.prefix.set_gamma(gamma);
                        Ok(Some(early.filled))
                    }
                    (None, Some(columns)) => fill_prefix(
                        &self.context,
                        self.config,
                        columns,
                        &|address| cpu.write_protected(address),
                        geometry,
                        None,
                    ),
                    (None, None) => Ok(None),
                };
                (cpu, filled)
            }
            None => RamReadWriteKernel::prepare_beside(
                session,
                witness,
                &inputs,
                |columns, protected| {
                    on_deferred_pool(|| {
                        fill_prefix(
                            &self.context,
                            self.config,
                            columns,
                            protected,
                            geometry,
                            None,
                        )
                    })
                },
            )?,
        };
        cpu.keep_unbound_columns();
        let filled = if cpu.unbound_columns().is_some() {
            filled
        } else {
            Ok(None)
        };
        match filled {
            Ok(Some(FilledPrefix {
                prefix:
                    DevicePrefix {
                        prefix,
                        group_offsets,
                        groups,
                        occupied_blocks,
                    },
                second,
                second_bits,
                ..
            })) => Ok(Box::new(MetalRamReadWriteKernel {
                cpu,
                device_rounds: block_bits + second.as_ref().map_or(0, |_| second_bits),
                device: Some(Device::Prefix { prefix, second }),
                group_offsets,
                groups,
                occupied_blocks,
                gruen,
                challenges: Vec::with_capacity(block_bits + second_bits),
                block_bits,
                gamma,
            })),
            Ok(None) | Err(PrefixFillError::Metal(MetalError::EmptyInput)) => Ok(Box::new(cpu)),
            Err(PrefixFillError::Metal(error)) if error.is_capacity_error() => Ok(Box::new(cpu)),
            Err(PrefixFillError::Metal(error)) => Err(device_error(error)),
            Err(error @ PrefixFillError::Spawn(_)) => {
                Err(KernelError::SumcheckKernel(metal_error(&error)))
            }
        }
    }
}

/// Isolates prefix construction from the prover's Rayon workers when the deferred pool is available.
fn on_deferred_pool<T: Send>(job: impl FnOnce() -> T + Send) -> T {
    match build_pool() {
        Some(pool) => pool.install(job),
        None => job(),
    }
}

struct FilledPrefix {
    prefix: DevicePrefix,
    second: Option<JoinedSecond>,
    second_bits: usize,
    weight_capacity: usize,
}

#[derive(Clone, Copy)]
struct PrefixFillGeometry {
    cycles: usize,
    block_bits: usize,
    weight_capacity: usize,
    gamma: AkitaField,
}

fn fill_prefix(
    context: &SolinasMetal,
    config: RamReadWriteMetalConfig,
    columns: &RamAccessColumns,
    protected: &(dyn Fn(usize) -> bool + Sync),
    geometry: PrefixFillGeometry,
    gate: Option<Arc<DeviceGate>>,
) -> Result<Option<FilledPrefix>, PrefixFillError> {
    let _span =
        tracing::info_span!("MetalRamReadWrite::prepare", cycles = geometry.cycles).entered();
    let Some(prefix) = DevicePrefix::fill(context, columns, protected, geometry)? else {
        return Ok(None);
    };
    let second_bits = second_level_bits(geometry.cycles, geometry.block_bits);
    let groups = prefix.group_offsets.last().copied().unwrap_or(0) as usize;
    let weight_capacity = geometry.weight_capacity;
    let second = if second_bits > 0 && groups >= config.second_level_groups {
        let source = prefix.prefix.second_source(Arc::clone(&prefix.groups));
        let group_offsets = prefix.group_offsets.clone();
        let handle = Builder::new()
            .name("ram-second-level".to_owned())
            .spawn(move || {
                if let Some(gate) = gate {
                    gate.wait();
                }
                let _span = tracing::info_span!("MetalRamReadWrite::second_level").entered();
                on_deferred_pool(|| source.build(&group_offsets, second_bits, weight_capacity))
            })
            .map_err(PrefixFillError::Spawn)?;
        Some(JoinedSecond(Some(handle)))
    } else {
        None
    };
    Ok(Some(FilledPrefix {
        prefix,
        second,
        second_bits,
        weight_capacity,
    }))
}

struct DevicePrefix {
    prefix: RamCyclePrefix,
    group_offsets: Vec<u32>,
    groups: Arc<Vec<PrefixGroup>>,
    occupied_blocks: usize,
}

fn sort_mapped_keys(keys: &mut Vec<u64>, scratch: &mut Vec<u64>, min_addr: u32, max_addr: u32) {
    let n = keys.len();
    let mut span = max_addr.saturating_sub(min_addr);
    if n <= 1 || span == 0 {
        return;
    }
    if n <= 32 || n > u16::MAX as usize {
        keys.sort_unstable();
        return;
    }
    const DIGIT_BITS: u32 = 10;
    const RADIX: usize = 1 << DIGIT_BITS;
    const MASK: u32 = (RADIX as u32) - 1;
    scratch.resize(n, 0);
    let mut shift = 0u32;
    while span != 0 {
        let mut counts = [0u16; RADIX];
        for &key in keys.iter() {
            let digit = ((((key >> 16) as u32) - min_addr) >> shift) & MASK;
            counts[digit as usize] += 1;
        }
        let mut sum = 0u16;
        for c in &mut counts {
            let count = *c;
            *c = sum;
            sum += count;
        }
        for &key in keys.iter() {
            let digit = ((((key >> 16) as u32) - min_addr) >> shift) & MASK;
            let slot = &mut counts[digit as usize];
            scratch[*slot as usize] = key;
            *slot += 1;
        }
        std::mem::swap(keys, scratch);
        shift += DIGIT_BITS;
        span >>= DIGIT_BITS;
    }
}

impl DevicePrefix {
    fn fill(
        context: &SolinasMetal,
        columns: &RamAccessColumns,
        protected: &(dyn Fn(usize) -> bool + Sync),
        geometry: PrefixFillGeometry,
    ) -> Result<Option<Self>, MetalError> {
        let PrefixFillGeometry {
            cycles,
            block_bits,
            weight_capacity,
            gamma,
        } = geometry;
        let block_len = 1usize << block_bits;
        let sub_bits = block_bits.min(3);
        let sub_shift = block_bits - sub_bits;
        let addresses = columns.addresses.prefix();
        let pre_values = columns.pre_values();
        let post_values = columns.post_values();
        let blocks = cycles >> block_bits;
        let _ = u32::try_from(blocks).map_err(|_| MetalError::InputTooLong(blocks))?;
        let rows = columns.value_prefix_len().max(addresses.len());
        let dense_len = addresses.len().min(pre_values.len()).min(post_values.len());
        let fill_blocks = (FILL_CYCLES >> block_bits).max(1);
        let ranges: Vec<Range<usize>> = (0..blocks)
            .step_by(fill_blocks)
            .map(|first| first..(first + fill_blocks).min(blocks))
            .collect();

        let build_batch = |range: Range<usize>| -> (PrefixFillBatch, usize) {
            let mut inc_row_flags = Vec::new();
            let mut inc_deltas = Vec::new();
            let mut inc_subs = Vec::with_capacity(range.len() * 4);
            let mut val_keys = Vec::new();
            let mut val_pre = Vec::new();
            let mut val_post = Vec::new();
            let mut val_chunks = Vec::with_capacity(range.len() * 2);
            let mut ro_val_keys = Vec::new();
            let mut ro_val_pre = Vec::new();
            let mut ro_val_chunks = Vec::with_capacity(range.len() * 2);
            let mut groups = Vec::new();
            let mut ro_block_groups = Vec::new();
            let mut rw_block_groups = Vec::new();
            let mut block_group_counts = Vec::with_capacity(range.len());
            // Packed `(column << 16) | local_idx`: radix sort preserves row order per column.
            let mut mapped_keys: Vec<u64> = Vec::with_capacity(block_len);
            let mut mapped_scratch: Vec<u64> = Vec::with_capacity(block_len);
            let mut mapped_rows: Vec<u16> = Vec::with_capacity(block_len);
            let mut mapped_pre: Vec<u64> = Vec::with_capacity(block_len);
            let mut mapped_post: Vec<u64> = Vec::with_capacity(block_len);
            let mut occupied = 0usize;

            for block in range {
                mapped_keys.clear();
                mapped_rows.clear();
                mapped_pre.clear();
                mapped_post.clear();
                let mut cur_sub: Option<(u32, u32)> = None;
                let mut block_has_access = false;
                let mut min_addr = u32::MAX;
                let mut max_addr = 0u32;

                let cycle_range =
                    (block * block_len).min(rows)..((block + 1) * block_len).min(rows);
                let mut push_cycle = |cycle: usize, address: u32, pre_v: u64, post_v: u64| {
                    if address == NO_ACCESS && pre_v == post_v {
                        return;
                    }
                    block_has_access = true;
                    let row = (cycle & (block_len - 1)) as u32;
                    let sub = row >> sub_shift;
                    match cur_sub {
                        Some((prev_sub, start)) if prev_sub != sub => {
                            inc_subs.push(IncSubBlock {
                                block: block as u32,
                                sub: prev_sub,
                                start,
                                len: inc_row_flags.len() as u32 - start,
                            });
                            cur_sub = Some((sub, inc_row_flags.len() as u32));
                        }
                        None => cur_sub = Some((sub, inc_row_flags.len() as u32)),
                        _ => {}
                    }
                    let has_col = address != NO_ACCESS;
                    let is_prot = has_col && protected(address as usize);
                    inc_row_flags.push(
                        row | (u32::from(has_col) << 15)
                            | (u32::from(is_prot) << 16)
                            | (u32::from(pre_v != post_v) << 17)
                            | (u32::from(post_v < pre_v) << 18),
                    );
                    inc_deltas.push(pre_v.abs_diff(post_v));
                    if has_col {
                        min_addr = min_addr.min(address);
                        max_addr = max_addr.max(address);
                        let local_idx = mapped_keys.len() as u64;
                        mapped_keys.push((u64::from(address) << 16) | local_idx);
                        mapped_rows.push(row as u16);
                        mapped_pre.push(pre_v);
                        mapped_post.push(post_v);
                    }
                };

                if cycle_range.end <= dense_len {
                    let base = cycle_range.start;
                    let addrs = &addresses[cycle_range.clone()];
                    let pres = &pre_values[cycle_range.clone()];
                    let posts = &post_values[cycle_range];
                    for i in 0..addrs.len() {
                        push_cycle(base + i, addrs[i], pres[i], posts[i]);
                    }
                } else {
                    for cycle in cycle_range {
                        push_cycle(
                            cycle,
                            addresses.get(cycle).copied().unwrap_or(NO_ACCESS),
                            pre_values.get(cycle).copied().unwrap_or(0),
                            post_values.get(cycle).copied().unwrap_or(0),
                        );
                    }
                }
                if let Some((prev_sub, start)) = cur_sub {
                    inc_subs.push(IncSubBlock {
                        block: block as u32,
                        sub: prev_sub,
                        start,
                        len: inc_row_flags.len() as u32 - start,
                    });
                }
                if block_has_access {
                    occupied = block + 1;
                }

                sort_mapped_keys(&mut mapped_keys, &mut mapped_scratch, min_addr, max_addr);
                ro_block_groups.clear();
                rw_block_groups.clear();
                let block_group_base = groups.len() as u32;
                let mut ro_chunk_start = ro_val_keys.len() as u32;
                let mut ro_chunk_group_offset = block_group_base;
                let mut rw_chunk_start = val_keys.len() as u32;
                let mut rw_chunk_group_offset = 0u32;
                let rw_chunks_block_start = val_chunks.len();
                let mut pos = 0usize;
                while pos < mapped_keys.len() {
                    let col = (mapped_keys[pos] >> 16) as u32;
                    let run_start = pos;
                    let mut run_has_write = false;
                    while pos < mapped_keys.len() && (mapped_keys[pos] >> 16) as u32 == col {
                        let idx = (mapped_keys[pos] & 0xffff) as usize;
                        run_has_write |= mapped_pre[idx] != mapped_post[idx];
                        pos += 1;
                    }
                    let first_idx = (mapped_keys[run_start] & 0xffff) as usize;
                    let last_idx = (mapped_keys[pos - 1] & 0xffff) as usize;
                    let group = PrefixGroup {
                        column: col,
                        pre: mapped_pre[first_idx],
                        post: mapped_post[last_idx],
                        has_write: run_has_write,
                    };
                    if !run_has_write {
                        let chunk_len = ro_val_keys.len() as u32 - ro_chunk_start;
                        if chunk_len >= VAL_CHUNK_TARGET as u32 {
                            ro_val_chunks.push(ValChunk {
                                block: block as u32,
                                group_offset_in_batch: ro_chunk_group_offset,
                                start: ro_chunk_start,
                                len: chunk_len,
                            });
                            ro_chunk_start = ro_val_keys.len() as u32;
                            ro_chunk_group_offset = block_group_base + ro_block_groups.len() as u32;
                        }
                        ro_block_groups.push(group);
                        for (offset, &key) in mapped_keys[run_start..pos].iter().enumerate() {
                            let idx = (key & 0xffff) as usize;
                            ro_val_keys
                                .push(u32::from(mapped_rows[idx]) | (u32::from(offset == 0) << 15));
                            ro_val_pre.push(mapped_pre[idx]);
                        }
                    } else {
                        let chunk_len = val_keys.len() as u32 - rw_chunk_start;
                        if chunk_len >= VAL_CHUNK_TARGET as u32 {
                            val_chunks.push(ValChunk {
                                block: block as u32,
                                group_offset_in_batch: rw_chunk_group_offset,
                                start: rw_chunk_start,
                                len: chunk_len,
                            });
                            rw_chunk_start = val_keys.len() as u32;
                            rw_chunk_group_offset = rw_block_groups.len() as u32;
                        }
                        rw_block_groups.push(group);
                        for (offset, &key) in mapped_keys[run_start..pos].iter().enumerate() {
                            let idx = (key & 0xffff) as usize;
                            let (pre_v, post_v) = (mapped_pre[idx], mapped_post[idx]);
                            val_keys.push(
                                u32::from(mapped_rows[idx])
                                    | (u32::from(offset == 0) << 15)
                                    | (u32::from(pre_v != post_v) << 16),
                            );
                            val_pre.push(pre_v);
                            val_post.push(post_v);
                        }
                    }
                }
                let final_ro_len = ro_val_keys.len() as u32 - ro_chunk_start;
                if final_ro_len > 0 {
                    ro_val_chunks.push(ValChunk {
                        block: block as u32,
                        group_offset_in_batch: ro_chunk_group_offset,
                        start: ro_chunk_start,
                        len: final_ro_len,
                    });
                }
                let final_rw_len = val_keys.len() as u32 - rw_chunk_start;
                if final_rw_len > 0 {
                    val_chunks.push(ValChunk {
                        block: block as u32,
                        group_offset_in_batch: rw_chunk_group_offset,
                        start: rw_chunk_start,
                        len: final_rw_len,
                    });
                }
                let rw_group_base = block_group_base + ro_block_groups.len() as u32;
                for chunk in &mut val_chunks[rw_chunks_block_start..] {
                    chunk.group_offset_in_batch += rw_group_base;
                }
                groups.extend_from_slice(&ro_block_groups);
                groups.extend_from_slice(&rw_block_groups);
                block_group_counts.push((ro_block_groups.len() + rw_block_groups.len()) as u32);
            }

            (
                PrefixFillBatch {
                    inc_row_flags,
                    inc_deltas,
                    inc_subs,
                    val_keys,
                    val_pre,
                    val_post,
                    val_chunks,
                    ro_val_keys,
                    ro_val_pre,
                    ro_val_chunks,
                    groups,
                    block_group_counts,
                },
                occupied,
            )
        };

        #[cfg(feature = "parallel")]
        let built: Vec<(PrefixFillBatch, usize)> =
            ranges.into_par_iter().map(build_batch).collect();
        #[cfg(not(feature = "parallel"))]
        let built: Vec<(PrefixFillBatch, usize)> = ranges.into_iter().map(build_batch).collect();

        let occupied_blocks = built.iter().map(|&(_, occ)| occ).max().unwrap_or(0);
        if occupied_blocks == 0 {
            return Ok(None);
        }
        let batches: Vec<PrefixFillBatch> = built.into_iter().map(|(batch, _)| batch).collect();
        let BuiltRamCyclePrefix {
            prefix,
            group_offsets,
            groups,
        } = context.build_ram_cycle_prefix(
            &batches,
            PrefixBuildConfig {
                blocks,
                block_bits,
                weight_capacity,
                gamma,
            },
        )?;
        crate::mem::drop_in_background_thread(batches);
        Ok(Some(DevicePrefix {
            prefix,
            group_offsets,
            groups,
            occupied_blocks,
        }))
    }
}

enum Device {
    Prefix {
        prefix: RamCyclePrefix,
        second: Option<JoinedSecond>,
    },
    Second {
        level: RamCycleSecondLevel,
        increments: Vec<AkitaField>,
        scales: Vec<AkitaField>,
    },
}

struct MetalRamReadWriteKernel {
    cpu: RamReadWriteKernel<AkitaField>,
    device: Option<Device>,
    device_rounds: usize,
    group_offsets: Vec<u32>,
    groups: Arc<Vec<PrefixGroup>>,
    occupied_blocks: usize,
    gruen: GruenSplitEqPolynomial<AkitaField>,
    challenges: Vec<AkitaField>,
    block_bits: usize,
    gamma: AkitaField,
}

#[cfg(feature = "allocative")]
impl Allocative for MetalRamReadWriteKernel {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_field(Key::new("cpu"), &self.cpu);
        visitor.visit_field(Key::new("group_offsets"), &self.group_offsets);
        visitor.exit();
    }
}

fn bound_tables(challenges: &[AkitaField]) -> (Vec<AkitaField>, Vec<AkitaField>) {
    let mut eq = vec![AkitaField::from_u64(1)];
    for &challenge in challenges {
        let (low, high): (Vec<_>, Vec<_>) = eq
            .iter()
            .map(|value| {
                let high = *value * challenge;
                (*value - high, high)
            })
            .unzip();
        eq = low;
        eq.extend(high);
    }
    let mut above = AkitaField::zero();
    let mut suffix = vec![AkitaField::zero(); eq.len()];
    for (slot, value) in suffix.iter_mut().zip(&eq).rev() {
        *slot = above;
        above += *value;
    }
    (eq, suffix)
}

fn bind_low(column: &mut Vec<AkitaField>, challenge: AkitaField) {
    *column = column
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| pair[0] + challenge * (pair[1] - pair[0]))
        .collect();
}

fn merge_ro_rw<T>(
    ro_range: Range<usize>,
    rw_range: Range<usize>,
    col_of: impl Fn(usize) -> u32,
    build: impl Fn(usize) -> T,
    out: &mut Vec<T>,
) {
    let (mut ro, mut rw) = (ro_range.start, rw_range.start);
    while ro < ro_range.end && rw < rw_range.end {
        if col_of(ro) <= col_of(rw) {
            out.push(build(ro));
            ro += 1;
        } else {
            out.push(build(rw));
            rw += 1;
        }
    }
    for i in ro..ro_range.end {
        out.push(build(i));
    }
    for i in rw..rw_range.end {
        out.push(build(i));
    }
}

impl MetalRamReadWriteKernel {
    fn prefix_tables(&self) -> [Vec<AkitaField>; 4] {
        let (eq, suffix) = bound_tables(&self.challenges);
        let scaled = |f: AkitaField| eq.iter().map(|v| f * *v).collect::<Vec<_>>();
        let unprotected = scaled(self.gamma);
        let protected = scaled(self.gamma + self.gamma * self.gamma);
        [eq, suffix, unprotected, protected]
    }

    fn leave_prefix(&mut self) -> Result<(), SumcheckKernelError<AkitaField>> {
        let Some(Device::Prefix { mut prefix, second }) = self.device.take() else {
            return Ok(());
        };
        let groups = self.group_offsets.last().copied().unwrap_or(0) as usize;
        let [eq, suffix, unprotected, protected] = self.prefix_tables();
        let mut handoff = prefix
            .handoff([&eq, &suffix, &unprotected, &protected], groups)
            .map_err(|error| metal_error(&error))?;
        let level = match second {
            Some(second) => second.join().map_err(|error| metal_error(&error))?,
            None => None,
        };
        if let Some(mut level) = level {
            level.load(&handoff).map_err(|error| metal_error(&error))?;
            self.device = Some(Device::Second {
                level,
                increments: std::mem::take(&mut handoff.increments),
                scales: std::mem::take(&mut handoff.scales),
            });
            crate::mem::drop_in_background_thread((prefix, handoff));
            return Ok(());
        }
        let resumed = self.resume_from_prefix(&mut handoff);
        crate::mem::drop_in_background_thread((prefix, handoff));
        resumed
    }

    fn leave_second(&mut self) -> Result<(), SumcheckKernelError<AkitaField>> {
        let Some(Device::Second {
            mut level,
            increments,
            ..
        }) = self.device.take()
        else {
            return Ok(());
        };
        let (eq, suffix) = bound_tables(&self.challenges[self.block_bits..]);
        level
            .handoff([&eq, &suffix])
            .map_err(|error| metal_error(&error))?;
        let cells = level.cells();
        if self.challenges.len() == self.cpu.log_t() && self.cpu.can_resume_dense_address() {
            let inc_scalar = increments.first().copied().unwrap_or_else(AkitaField::zero);
            let result = self
                .cpu
                .resume_address_dense(&self.challenges, inc_scalar, |ra, val| {
                    for (index, cell) in cells.iter().enumerate() {
                        let [cell_val, cell_ra] = level.cell_value(index);
                        let col = cell.column as usize;
                        ra[col] = cell_ra;
                        val[col] = cell_val;
                    }
                });
            crate::mem::drop_in_background_thread((level, increments));
            return Ok(result?);
        }
        let merge_row = |(ro_range, rw_range): &(Range<usize>, Range<usize>)| {
            let mut out = Vec::with_capacity(ro_range.len() + rw_range.len());
            merge_ro_rw(
                ro_range.clone(),
                rw_range.clone(),
                |i| cells[i].column,
                |i| {
                    let cell = &cells[i];
                    let [val, ra] = level.cell_value(i);
                    CycleMajorEntry {
                        row: cell.row,
                        col: cell.column,
                        prev_val: cell.prev_val,
                        next_val: cell.next_val,
                        val,
                        ra,
                    }
                },
                &mut out,
            );
            out
        };
        #[cfg(feature = "parallel")]
        let row_vecs: Vec<Vec<CycleMajorEntry<AkitaField>>> =
            level.row_cell_splits().par_iter().map(merge_row).collect();
        #[cfg(not(feature = "parallel"))]
        let row_vecs: Vec<Vec<CycleMajorEntry<AkitaField>>> =
            level.row_cell_splits().iter().map(merge_row).collect();
        let mut entries = Vec::with_capacity(cells.len());
        for mut row_entries in row_vecs {
            entries.append(&mut row_entries);
        }
        crate::mem::drop_in_background_thread(level);
        Ok(self
            .cpu
            .resume_cycle(&self.challenges, entries, increments)?)
    }

    fn second_message(
        &self,
        level: &mut RamCycleSecondLevel,
        increments: &[AkitaField],
        scales: &[AkitaField],
    ) -> Result<[AkitaField; 2], MetalError> {
        let (eq, suffix) = bound_tables(&self.challenges[self.block_bits..]);
        let (e_in, e_out) = (self.gruen.e_in_current(), self.gruen.e_out_current());
        let [value_zero, value_leading, address_zero] = level.message(
            self.challenges.len() - self.block_bits,
            [&eq, &suffix],
            e_in,
            e_out,
        )?;
        let in_bits = e_in.len().trailing_zeros() as usize;
        let in_mask = e_in.len() - 1;
        let mut increment_zero = AkitaField::zero();
        let mut increment_leading = AkitaField::zero();
        for (pair, (increment, scale)) in increments
            .as_chunks::<2>()
            .0
            .iter()
            .zip(scales.as_chunks::<2>().0)
            .enumerate()
        {
            let weight = e_out[pair >> in_bits] * e_in[pair & in_mask];
            increment_zero += weight * increment[0] * scale[0];
            increment_leading += weight * (increment[1] - increment[0]) * (scale[1] - scale[0]);
        }
        let one_plus_gamma = AkitaField::from_u64(1) + self.gamma;
        Ok([
            increment_zero
                + one_plus_gamma * value_zero
                + self.gamma * self.gamma * self.gamma * address_zero,
            increment_leading + one_plus_gamma * value_leading,
        ])
    }

    fn resume_from_prefix(
        &mut self,
        handoff: &mut RamCycleHandoff,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let groups = self.group_offsets.last().copied().unwrap_or(0) as usize;
        if handoff.groups() != groups || self.groups.len() != groups {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM read-write handoff groups disagree with the fill".to_owned(),
            });
        }
        let blocks = self.group_offsets.len().saturating_sub(1);
        let build_block_range = |range: Range<usize>| -> Vec<CycleMajorEntry<AkitaField>> {
            let mut entries = Vec::with_capacity(
                (self.group_offsets[range.end] - self.group_offsets[range.start]) as usize,
            );
            for block in range {
                let start = self.group_offsets[block] as usize;
                let end = self.group_offsets[block + 1] as usize;
                let split = start + self.groups[start..end].partition_point(|g| !g.has_write);
                merge_ro_rw(
                    start..split,
                    split..end,
                    |i| self.groups[i].column,
                    |i| {
                        let meta = self.groups[i];
                        let [val, ra] = handoff.group(i);
                        CycleMajorEntry {
                            row: block as u32,
                            col: meta.column,
                            prev_val: meta.pre,
                            next_val: meta.post,
                            val,
                            ra,
                        }
                    },
                    &mut entries,
                );
            }
            entries
        };
        #[cfg(feature = "parallel")]
        let entries = if blocks >= 256 && groups >= 8_192 {
            let chunk_blocks = (blocks / 32).max(64);
            let ranges: Vec<Range<usize>> = (0..blocks)
                .step_by(chunk_blocks)
                .map(|first| first..(first + chunk_blocks).min(blocks))
                .collect();
            let chunks: Vec<Vec<CycleMajorEntry<AkitaField>>> =
                ranges.into_par_iter().map(build_block_range).collect();
            jolt_utils::par_concat(&chunks)
        } else {
            build_block_range(0..blocks)
        };
        #[cfg(not(feature = "parallel"))]
        let entries = build_block_range(0..blocks);
        let mut increments = std::mem::take(&mut handoff.increments);
        increments.truncate(self.occupied_blocks);
        Ok(self
            .cpu
            .resume_cycle(&self.challenges, entries, increments)?)
    }

    fn apply_bind(
        &mut self,
        challenge: AkitaField,
        round: usize,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.challenges.push(challenge);
        if let Some(Device::Second {
            increments, scales, ..
        }) = &mut self.device
        {
            bind_low(increments, challenge);
            bind_low(scales, challenge);
        }
        if self.challenges.len() == self.block_bits {
            self.leave_prefix()?;
        }
        if matches!(&self.device, Some(Device::Second { level, .. })
            if self.challenges.len() == self.block_bits + level.bits())
        {
            self.leave_second()?;
        }
        Ok(())
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalRamReadWriteKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self.device.is_some() && self.challenges.len() + 1 < self.device_rounds {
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
        if self.device.is_none() {
            return self.cpu.prove_round(bind, round, previous_claim);
        }
        if let Some(challenge) = bind {
            self.apply_bind(challenge, round)?;
        }
        let Some(mut device) = self.device.take() else {
            return self.cpu.prove_round(None, round, previous_claim);
        };
        let quadratic = match &mut device {
            Device::Prefix { prefix, .. } => {
                let [eq, suffix, unprotected, protected] = self.prefix_tables();
                prefix.message(
                    self.challenges.len(),
                    [&eq, &suffix, &unprotected, &protected],
                    self.gruen.e_in_current(),
                    self.gruen.e_out_current(),
                )
            }
            Device::Second {
                level,
                increments,
                scales,
            } => self.second_message(level, increments, scales),
        };
        self.device = Some(device);
        let [q_zero, q_leading] = quadratic.map_err(|error| metal_error(&error))?;
        let mut unrecoverable = false;
        let message = self
            .gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(q_zero, q_leading, previous_claim, round, || {
                unrecoverable = true;
                AkitaField::zero()
            });
        if unrecoverable {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM read-write eq factor vanishes at one".to_owned(),
            });
        }
        Ok(message?)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if self.device.is_none() {
            return self.cpu.finish_rounds(bind);
        }
        let round = self.challenges.len();
        self.apply_bind(bind, round)?;
        if self.device.is_none() {
            Ok(())
        } else {
            self.cpu.finish_rounds(bind)
        }
    }
}

impl SumcheckKernel<AkitaField> for MetalRamReadWriteKernel {
    type Relation = RamReadWriteChecking<AkitaField>;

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

    fn park_residue(self: Box<Self>, session: &mut ProofSession) {
        Box::new(self.cpu).park_residue(session);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::ReadWriteDimensions;
    use jolt_sumcheck::SumcheckError;
    use jolt_verifier::stages::stage2::ram_read_write_checking::{
        RamReadWriteChallenges, RamReadWriteInputClaims,
    };

    use super::*;
    use crate::metal::solinas::RAM_CYCLE_PREFIX_MAX_BLOCK_BITS;
    use crate::optimized::testing::{ram_fixture, trimmed, FixtureShape, RamOp};
    use crate::ReferenceBackend;

    fn point(len: usize, seed: u64) -> Vec<AkitaField> {
        (0..len as u64)
            .map(|i| AkitaField::from_u64(seed + 37 * i + 5))
            .collect()
    }

    fn p_minus_one() -> AkitaField {
        AkitaField::zero() - AkitaField::from_u64(1)
    }

    struct RamCase {
        shape: FixtureShape,
        ops: Vec<RamOp>,
        tau: Vec<AkitaField>,
        binds: Vec<AkitaField>,
        gamma: AkitaField,
        expected_domain: RoundExecutionDomain,
        early_pre_marked: Option<Vec<(usize, usize)>>,
    }

    impl RamCase {
        fn default_for(shape: FixtureShape, ops: Vec<RamOp>) -> Self {
            Self {
                shape,
                ops,
                tau: point(shape.log_t, 17),
                binds: point(shape.log_t + shape.log_k(), 71),
                gamma: AkitaField::from_u64(0x5EED_1234),
                expected_domain: RoundExecutionDomain::Accelerator,
                early_pre_marked: None,
            }
        }
    }

    fn check_ram_case(case: RamCase) {
        const _: () = assert!(BLOCK_BITS <= RAM_CYCLE_PREFIX_MAX_BLOCK_BITS);
        let fixture = ram_fixture(case.shape, Vec::new(), case.ops);
        let witness: &dyn JoltWitnessPlane<AkitaField> = &fixture;
        let log_k = case.shape.log_k();
        let relation = RamReadWriteChecking::<AkitaField>::new(
            ReadWriteDimensions::new(case.shape.log_t, log_k, case.shape.log_t, log_k),
            log_k,
            case.tau,
            vec![(3, 6), (7, case.shape.ram_k)],
        );
        let claims = RamReadWriteInputClaims {
            ram_read_value: AkitaField::zero(),
            ram_write_value: AkitaField::zero(),
            load: AkitaField::zero(),
            store: AkitaField::zero(),
        };
        let points = RamReadWriteInputClaims::<Vec<AkitaField>>::default();
        let challenges = RamReadWriteChallenges { gamma: case.gamma };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut probe = PrepareKernel::<AkitaField, _>::prepare(
            &ReferenceBackend,
            &mut ProofSession::default(),
            witness,
            inputs(),
        )
        .unwrap();
        let input_claim = match probe.prove_round(None, 0, AkitaField::zero()) {
            Ok(_) => AkitaField::zero(),
            Err(SumcheckKernelError::Sumcheck(SumcheckError::RoundCheckFailed {
                actual, ..
            })) => actual,
            Err(error) => unreachable!("unexpected probe error: {error}"),
        };
        let mut reference = PrepareKernel::<AkitaField, _>::prepare(
            &ReferenceBackend,
            &mut ProofSession::default(),
            witness,
            inputs(),
        )
        .unwrap();
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let config = RamReadWriteMetalConfig {
            trace_cutoff_elements: 1,
            second_level_groups: 1,
        };
        let mut session = ProofSession::default();
        if let Some(pre_marked) = case.early_pre_marked {
            let cycles = 1usize << case.shape.log_t;
            let bits = block_bits(cycles).unwrap();
            let columns = RamAccessColumns::collect_full::<AkitaField>(
                &mut session,
                witness,
                case.shape.log_t,
            )
            .unwrap();
            let stage2 = Arc::<DeviceGate>::default();
            let filled = fill_prefix(
                &context,
                config,
                &columns,
                &|address| pre_marked.iter().any(|&(s, e)| address >= s && address < e),
                PrefixFillGeometry {
                    cycles,
                    block_bits: bits,
                    weight_capacity: weight_capacity_bound(cycles),
                    gamma: AkitaField::zero(),
                },
                Some(Arc::clone(&stage2)),
            )
            .unwrap()
            .unwrap();
            let write_protected = Arc::new(OnceLock::new());
            let _ = write_protected.set(pre_marked.clone());
            session.park(EarlyRamPrefix {
                filled: Arc::new(Mutex::new(Some(EarlyFill {
                    cycles,
                    block_bits: bits,
                    filled,
                    pre_marked_intervals: pre_marked,
                }))),
                stage2,
                write_protected,
            });
            wake_early_prefix(&session);
        }
        let slot = MetalRamReadWrite {
            later_stages: LaterStagesHeadStart::for_context(&context),
            context,
            config,
        };
        let mut metal = slot.prepare(&mut session, witness, inputs()).unwrap();
        assert_eq!(metal.execution_domain(), case.expected_domain);
        let mut claim = input_claim;
        let mut bind = None;
        for (round, &challenge) in case.binds.iter().enumerate() {
            let expected = reference.prove_round(bind, round, claim).unwrap();
            let actual = metal.prove_round(bind, round, claim).unwrap();
            assert_eq!(trimmed(&expected), trimmed(&actual), "round {round}");
            claim = expected.evaluate(challenge);
            bind = Some(challenge);
        }
        let last = *case.binds.last().unwrap();
        reference.finish_rounds(last).unwrap();
        metal.finish_rounds(last).unwrap();
        assert_eq!(
            metal.output_claims(&claims).unwrap(),
            reference.output_claims(&claims).unwrap()
        );
    }

    fn mixed_traffic(cycles: usize, ram_k: usize) -> Vec<RamOp> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..cycles)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let word = (state >> 33) % (ram_k as u64).min(24);
                match (state >> 60) & 7 {
                    0 => RamOp::None,
                    1 => RamOp::UnmappedWrite {
                        pre: state >> 9,
                        post: state >> 5,
                    },
                    2..=4 => RamOp::Read { word },
                    _ => RamOp::Write {
                        word,
                        post: state >> 7,
                    },
                }
            })
            .collect()
    }

    #[test]
    fn device_prefix_and_second_level_match_reference() {
        check_ram_case(RamCase {
            expected_domain: RoundExecutionDomain::Host,
            ..RamCase::default_for(
                FixtureShape {
                    log_t: 14,
                    ram_k: 32,
                },
                vec![RamOp::None; 1 << 14],
            )
        });
        check_ram_case(RamCase::default_for(
            FixtureShape {
                log_t: 14,
                ram_k: 32,
            },
            (0..(1 << 14))
                .map(|i| {
                    if i % 7 == 0 {
                        RamOp::UnmappedWrite {
                            pre: i as u64 * 3,
                            post: i as u64 * 5 + 1,
                        }
                    } else {
                        RamOp::None
                    }
                })
                .collect(),
        ));
        check_ram_case(RamCase::default_for(
            FixtureShape {
                log_t: 17,
                ram_k: 64,
            },
            mixed_traffic(100_000, 64),
        ));
        check_ram_case(RamCase::default_for(
            FixtureShape {
                log_t: 18,
                ram_k: 64,
            },
            mixed_traffic(200_000, 64),
        ));
    }

    #[test]
    fn extreme_values_aba_degenerate_challenges_and_early_prefix_match_reference() {
        let shape = FixtureShape {
            log_t: 16,
            ram_k: 64,
        };
        let pm1 = p_minus_one();
        let mut ops = vec![RamOp::None; 1 << shape.log_t];
        ops[0] = RamOp::Write {
            word: 0,
            post: u64::MAX,
        };
        ops[1] = RamOp::Write { word: 0, post: 0 };
        ops[4] = RamOp::UnmappedWrite {
            pre: 0,
            post: u64::MAX,
        };
        ops[5] = RamOp::UnmappedWrite {
            pre: u64::MAX,
            post: 0,
        };
        // ABA write-back inside one prefix block flowing across second-level rounds.
        ops[32] = RamOp::Write {
            word: 1,
            post: u64::MAX,
        };
        ops[96] = RamOp::Read { word: 1 };
        ops[4064] = RamOp::Write { word: 1, post: 0 };
        ops[4096 + 33] = RamOp::Write {
            word: 1,
            post: u64::MAX,
        };
        ops[4096 + 97] = RamOp::Write { word: 1, post: 0 };
        ops[8192 + 34] = RamOp::Read { word: 1 };
        ops[12288 + 35] = RamOp::Write {
            word: 1,
            post: u64::MAX,
        };
        ops[12288 + 99] = RamOp::Write { word: 1, post: 0 };
        ops[36] = RamOp::Write {
            word: 10,
            post: u64::MAX,
        };
        ops[4096 + 37] = RamOp::Write { word: 10, post: 0 };
        ops[4096 + 101] = RamOp::Write {
            word: 10,
            post: u64::MAX,
        };
        ops[(1 << shape.log_t) - 1] = RamOp::Write {
            word: 63,
            post: u64::MAX,
        };

        let tau = (0..shape.log_t)
            .map(|i| match i {
                5 | 14 => AkitaField::from_u64(1),
                i if i % 2 == 0 => pm1,
                _ => pm1 - AkitaField::from_u64(i as u64 + 1),
            })
            .collect::<Vec<_>>();
        let binds = (0..shape.log_t + shape.log_k())
            .map(|i| match i {
                4 | 13 | 16 => AkitaField::zero(),
                5 | 14 | 17 => AkitaField::from_u64(1),
                i if i % 2 == 0 => pm1,
                _ => pm1 - AkitaField::from_u64(i as u64 + 2),
            })
            .collect::<Vec<_>>();

        for (gamma, pre_marked) in [
            (AkitaField::zero(), None),
            (pm1, Some(vec![(3, 6), (7, shape.ram_k)])),
            (pm1, Some(vec![(0, 1)])), // interval mismatch triggers clean synchronous rebuild
        ] {
            check_ram_case(RamCase {
                tau: tau.clone(),
                binds: binds.clone(),
                gamma,
                early_pre_marked: pre_marked,
                ..RamCase::default_for(shape, ops.clone())
            });
        }
    }

    #[test]
    #[expect(clippy::panic, reason = "tests worker thread panic propagation")]
    fn joined_second_propagates_panic_and_non_capacity_error_while_capacity_falls_back() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let cap = JoinedSecond(Some(std::thread::spawn(|| {
            Err(MetalError::WorkingSetTooLarge {
                current: 1,
                additional: 1,
                maximum: 1,
            })
        })));
        assert!(cap.join().unwrap().is_none());
        let empty = JoinedSecond(Some(std::thread::spawn(|| Err(MetalError::EmptyInput))));
        assert!(empty.join().unwrap().is_none());
        let err = JoinedSecond(Some(std::thread::spawn(|| Err(MetalError::NotExecuted))));
        assert!(matches!(err.join(), Err(MetalError::NotExecuted)));
        let panicked = JoinedSecond(Some(std::thread::spawn(|| -> Result<_, MetalError> {
            panic!("synthetic second-level panic");
        })));
        assert!(catch_unwind(AssertUnwindSafe(|| panicked.join())).is_err());
    }

    #[test]
    fn sort_mapped_keys_matches_unstable_sort_across_spans() {
        let mut scratch = Vec::new();
        let cases: &[(&str, Vec<u32>)] = &[
            ("empty", Vec::new()),
            ("single", vec![42]),
            ("constant_span_zero", vec![77; 128]),
            ("small_below_cutoff", (0..25u32).rev().collect()),
            (
                "one_pass_10bit",
                (0..512u32).map(|i| 100 + ((i * 73) % 900)).collect(),
            ),
            (
                "two_pass_20bit",
                (0..2048u32)
                    .map(|i| 500 + ((i.wrapping_mul(2_654_435_761)) & 0x000f_ffff))
                    .collect(),
            ),
            (
                "three_pass_full_u32",
                (0..1024u32)
                    .map(|i| {
                        if i % 17 == 0 {
                            u32::MAX - 1
                        } else if i % 19 == 0 {
                            0
                        } else {
                            i.wrapping_mul(0x9e37_79b9)
                        }
                    })
                    .collect(),
            ),
        ];
        for (name, addrs) in cases {
            let mut got: Vec<u64> = addrs
                .iter()
                .enumerate()
                .map(|(local_idx, &addr)| (u64::from(addr) << 16) | local_idx as u64)
                .collect();
            let mut expected = got.clone();
            expected.sort_unstable();
            let (min_addr, max_addr) = addrs
                .iter()
                .fold((u32::MAX, 0u32), |(lo, hi), &a| (lo.min(a), hi.max(a)));
            sort_mapped_keys(&mut got, &mut scratch, min_addr, max_addr);
            assert_eq!(got, expected, "sort_mapped_keys mismatch on {name}");
        }
    }
}
