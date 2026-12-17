use std::any::Any;
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::{mem, ptr, slice};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::signed::S256;
use jolt_field::{
    Accumulator as _, One as _, Prime128Offset6A23801F as AkitaField, Ring as _, WithAccumulator,
    Zero as _,
};
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBuffer, ComputeCommandEncoderRef,
    ComputePipelineState, ComputePipelineStateRef, MTLResourceOptions, MTLSize, NSRange,
};
use rayon::prelude::*;

use super::super::{
    allocate_buffer, buffer_from_slice, commit_command_buffer, create_blit_encoder,
    create_command_buffer, create_compute_encoder, encode_column_reductions, set_inline_bytes,
    validate_completed_command, BlockClaims, Fp128, InFlightCommands, MetalError, PendingFill,
    PipelineLimits, SolinasMetal, SpareBuffer,
};
use super::{
    check_simd32, fill_dense_suffix_gap, write_akita_fields, CompactOuterGuard, GatherSource,
    PrefaultedProductTables, ProductConstantSuffix, ProductSequence, ProductSequenceConfig,
    ProductSequenceMode, ProductSequenceParams, Rv64CompactOuterGuard,
    OUTER_GUARD_RV64_BIND_R1_PIPELINE, OUTER_GUARD_RV64_BIND_R2_PIPELINE,
    OUTER_GUARD_RV64_BIND_R3_PIPELINE, OUTER_GUARD_RV64_SPLIT, PRODUCT_SEQUENCE_SIMD_WIDTH,
    REDUCE_PIPELINE,
};

/// Words per cycle; `columns.metal` documents their order.
pub(crate) const STAGE2_COLUMN_WORDS: usize = 6;
pub(crate) const STAGE2_RIGHT_INPUT_NEGATIVE: u64 = 1;
pub(crate) const STAGE2_BRANCH: u64 = 2;
pub(crate) const STAGE2_NOOP_STEP_UP: u64 = 4;
pub(crate) const STAGE2_NOOP_STEP_DOWN: u64 = 8;
pub(crate) const STAGE2_IS_NOOP: u64 = 16;
pub(crate) const STAGE2_NEXT_IS_NOOP: u64 = 32;
pub(crate) const STAGE2_LEFT_OPERAND_IS_INPUT: u64 = 64;
#[cfg(any(test, not(feature = "field-inline")))]
pub(crate) const STAGE2_UNISKIP_SUM_LANES: usize = 22;
const STAGE2_OPENING_SUM_LANES: usize = 11;

const OUTER_TABLES_RV64_PIPELINE: &str = "solinas_stage1_rv64_outer_tables";
const INPUT_SUMS_FUSED_PIPELINE: &str = "solinas_stage1_input_sums_fused";
const STAGE1_FUSED_BOOL_LANES: usize = 20;
const STAGE1_FUSED_THREADS: usize = 256;
const STAGE2_UNISKIP_SUMS_PIPELINE: &str = "solinas_stage2_uniskip_sums";
const STAGE2_OPENING_SUMS_PIPELINE: &str = "solinas_stage2_opening_sums";
const UNISKIP_SUMS_GROUPED_PIPELINE: &str = "solinas_stage1_uniskip_sums_grouped";
const COLUMN_MESSAGE_PIPELINE: &str = "solinas_product_sequence_column_message";
const COLUMN_TRANSITION_PIPELINE: &str = "solinas_product_sequence_column_fused_transition";
const STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE: &str = "solinas_stage2_fused_column_message";
const STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE: &str =
    "solinas_stage2_fused_column_fused_transition";
const STAGE2_FUSED_DENSE_TRANSITION_PIPELINE: &str = "solinas_stage2_fused_dense_transition";
const UNISKIP_NODES: usize = 9;

pub(crate) type Stage2ColumnRow = [u64; STAGE2_COLUMN_WORDS];
pub(crate) type Stage2Columns = DeviceColumns<STAGE2_COLUMN_WORDS>;

pub(crate) const STAGE1_COLUMN_WORDS: usize = 9;
pub(crate) type Stage1ColumnRow = [u64; STAGE1_COLUMN_WORDS];
pub(crate) type Stage1Columns = DeviceColumns<STAGE1_COLUMN_WORDS>;
pub(crate) const STAGE1_IMMEDIATE_NEGATIVE: u64 = 1 << 9;
pub(crate) const STAGE1_SHOULD_BRANCH: u64 = 1 << 10;
pub(crate) const STAGE1_NEXT_IS_VIRTUAL: u64 = 1 << 11;
pub(crate) const STAGE1_NEXT_IS_FIRST_IN_SEQUENCE: u64 = 1 << 12;
pub(crate) const STAGE1_CIRCUIT_FLAG_SHIFT: u32 = 16;
pub(crate) const STAGE1_WORD_LANES: usize = 19;
pub(crate) const STAGE1_LEADING_BOOL_LANES: usize = 3;
const STAGE1_MAX_BOOL_LANES: usize = 35;

/// `W` words per cycle in a shared device buffer.
pub(crate) struct DeviceColumns<const W: usize> {
    /// Declared before `buffer` so an in-flight zero fill drains before `buffer` drops.
    fill: PendingFill,
    buffer: Buffer,
    cycles: usize,
    /// Leading cycle count before a constant suffix; `prefix_cycles..cycles` repeat row `prefix_cycles`.
    prefix_cycles: usize,
    /// Retains any pooled checkout until this handle and every `Arc<Self>` spare/gather reader drops.
    lease: Option<Arc<dyn Any + Send + Sync>>,
}

#[cfg(feature = "allocative")]
impl<const W: usize> Allocative for DeviceColumns<W> {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(Key::new("device_storage"), self.buffer.length() as usize);
        visitor.exit();
    }
}

pub(crate) fn bind_column_pair_lease<L: Any + Send + Sync>(
    stage1: &mut Stage1Columns,
    stage2: &mut Stage2Columns,
    make_lease: impl FnOnce(Buffer, Buffer) -> Arc<L>,
) {
    debug_assert!(stage1.lease.is_none() && stage2.lease.is_none());
    let lease: Arc<dyn Any + Send + Sync> =
        make_lease(stage1.buffer.clone(), stage2.buffer.clone());
    stage1.lease = Some(Arc::clone(&lease));
    stage2.lease = Some(lease);
}

impl<const W: usize> DeviceColumns<W> {
    pub(crate) fn from_leased_buffer(
        buffer: Buffer,
        cycles: usize,
        lease: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, MetalError> {
        let needed = cycles
            .checked_mul(size_of::<[u64; W]>())
            .ok_or(MetalError::InputTooLong(cycles))? as u64;
        if buffer.length() < needed {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: needed as usize,
                got: buffer.length() as usize,
            });
        }
        Ok(Self {
            fill: PendingFill::none(),
            buffer,
            cycles,
            prefix_cycles: cycles,
            lease: Some(lease),
        })
    }

    pub(crate) fn cycles(&self) -> usize {
        self.cycles
    }

    pub(crate) fn prefix_cycles(&self) -> usize {
        self.prefix_cycles
    }

    pub(crate) fn set_prefix_cycles(&mut self, prefix_cycles: usize) {
        self.prefix_cycles = prefix_cycles.min(self.cycles);
    }

    /// Retains `Arc<Self>` inside [`SpareBuffer`] so pooled leases stay checked out until spare consumers drop.
    /// The spare aliases these rows: its consumer must not write it until every
    /// [`rows`](Self::rows) reader of this column set has returned.
    pub(crate) fn spare_buffer(self: &Arc<Self>) -> SpareBuffer {
        SpareBuffer::new(
            self.buffer.clone(),
            Some(Arc::clone(self) as Arc<dyn Any + Send + Sync>),
        )
    }

    pub(crate) fn rows_mut(&mut self) -> Result<&mut [[u64; W]], MetalError> {
        self.fill.wait_and_validate()?;
        if self.cycles == 0 {
            return Ok(&mut []);
        }
        // SAFETY: `self.buffer` holds at least `self.cycles` rows of plain
        // words at a page-aligned address, the fill completed cleanly, `lease`
        // keeps any pooled allocation out of the pool, and `&mut self`
        // prevents any `Arc<Self>` spare buffer or gather source from existing.
        Ok(unsafe {
            slice::from_raw_parts_mut(self.buffer.contents().cast::<[u64; W]>(), self.cycles)
        })
    }

    fn rows(&self) -> &[[u64; W]] {
        debug_assert!(!self.fill.is_some());
        if self.cycles == 0 {
            return &[];
        }
        // SAFETY: `self.buffer` holds at least `self.cycles` rows of plain
        // words and `lease` keeps the allocation checked out. Every caller
        // rejects a pending `fill` in release before calling. The only host
        // writer reachable through `&self` is `spare_buffer`'s consumer: its
        // sole caller, `MetalOuterRemainderKernel::park_residue`, parks these
        // pages for `MetalInstructionInput::spare_storage` (stage 3) or
        // `MetalInstructionReadRaf::prepare` (stage 5), which the stage
        // drivers run only after stage 2's last reader,
        // `stage2_columns::opening_values` in
        // `MetalProductRemainderKernel::output_claims`, has returned. No type
        // enforces that ordering.
        unsafe { slice::from_raw_parts(self.buffer.contents().cast::<[u64; W]>(), self.cycles) }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ColumnParams {
    weights: [Fp128; 6],
    cycles: u32,
}

impl SolinasMetal {
    pub(crate) fn allocate_columns<const W: usize>(
        &self,
        cycles: usize,
    ) -> Result<DeviceColumns<W>, MetalError> {
        self.allocate_columns_in(cycles, 0)
    }

    pub(crate) fn allocate_columns_in<const W: usize>(
        &self,
        cycles: usize,
        min_bytes: u64,
    ) -> Result<DeviceColumns<W>, MetalError> {
        self.new_columns_in(cycles, min_bytes, false)
    }

    pub(crate) fn prefault_columns<const W: usize>(
        &self,
        cycles: usize,
    ) -> Result<DeviceColumns<W>, MetalError> {
        self.prefault_columns_in(cycles, 0)
    }

    pub(crate) fn prefault_columns_in<const W: usize>(
        &self,
        cycles: usize,
        min_bytes: u64,
    ) -> Result<DeviceColumns<W>, MetalError> {
        self.new_columns_in(cycles, min_bytes, true)
    }

    fn new_columns_in<const W: usize>(
        &self,
        cycles: usize,
        min_bytes: u64,
        prefault: bool,
    ) -> Result<DeviceColumns<W>, MetalError> {
        let bytes = (cycles
            .checked_mul(size_of::<[u64; W]>())
            .ok_or(MetalError::InputTooLong(cycles))? as u64)
            .max(min_bytes);
        self.validate_buffer_length(bytes)?;
        let buffer = allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        let fill = if prefault {
            PendingFill::new(self.start_zero_fill(&buffer)?)
        } else {
            PendingFill::none()
        };
        Ok(DeviceColumns {
            fill,
            buffer,
            cycles,
            prefix_cycles: cycles,
            lease: None,
        })
    }

    fn start_zero_fill(&self, buffer: &Buffer) -> Result<CommandBuffer, MetalError> {
        let command_buffer = create_command_buffer(&self.fill_queue)?;
        let encoder = &create_blit_encoder(&command_buffer)?;
        encoder.fill_buffer(buffer, NSRange::new(0, buffer.length()), 0);
        encoder.end_encoding();
        Ok(commit_command_buffer(&self.fill_queue, command_buffer))
    }

    pub(crate) fn touch_columns_pair(
        &self,
        stage1: &Stage1Columns,
        stage2: &Stage2Columns,
    ) -> Result<(), MetalError> {
        self.touch_pages_batch_private(&[stage1.buffer.clone(), stage2.buffer.clone()])
    }

    pub(crate) fn prewarm_columns(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for name in [
            OUTER_TABLES_RV64_PIPELINE,
            INPUT_SUMS_FUSED_PIPELINE,
            STAGE2_UNISKIP_SUMS_PIPELINE,
            STAGE2_OPENING_SUMS_PIPELINE,
            UNISKIP_SUMS_GROUPED_PIPELINE,
        ] {
            let _ = self.compile_named_pipeline(name)?;
        }
        for name in [
            OUTER_GUARD_RV64_BIND_R1_PIPELINE,
            OUTER_GUARD_RV64_BIND_R2_PIPELINE,
            OUTER_GUARD_RV64_BIND_R3_PIPELINE,
        ] {
            let _ = self.compile_product_pipeline(name, 2)?;
        }
        Ok(())
    }
}

/// Stage-2 sequence backed by raw columns, with the weights of its tables.
#[derive(Clone, Copy)]
pub(crate) enum ColumnSource {
    /// The product remainder's two factors: the three lane weights and the
    /// left factor's constant.
    ProductRemainder([AkitaField; 4]),
    /// The instruction claim reduction's table: the five operand weights in
    /// claim order and the right lookup operand's weight times `2^64`.
    ClaimReduction([AkitaField; 6]),
}

impl ColumnSource {
    fn factors(&self) -> usize {
        match self {
            Self::ProductRemainder(_) => 2,
            Self::ClaimReduction(_) => 1,
        }
    }

    fn kind(&self) -> u32 {
        match self {
            Self::ProductRemainder(_) => 0,
            Self::ClaimReduction(_) => 1,
        }
    }

    fn weights(&self) -> [AkitaField; 6] {
        match *self {
            Self::ProductRemainder([w0, w1, w2, constant]) => [
                w0,
                w1,
                w2,
                constant,
                AkitaField::default(),
                AkitaField::default(),
            ],
            Self::ClaimReduction(weights) => weights,
        }
    }

    fn eval_row(&self, row: Stage2ColumnRow) -> Vec<AkitaField> {
        let [c0, c1, c2, c3, c4, flags] = row;
        match *self {
            Self::ProductRemainder([w0, w1, w2, constant]) => {
                let left = w0 * AkitaField::from_u64(c0) + w1 * AkitaField::from_u64(c1) + constant;
                let mut right = w0 * AkitaField::from_u64(c2);
                if (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0 {
                    right = -right;
                }
                if (flags & STAGE2_BRANCH) != 0 {
                    right += w1;
                }
                if (flags & STAGE2_NOOP_STEP_UP) != 0 {
                    right += w2;
                }
                if (flags & STAGE2_NOOP_STEP_DOWN) != 0 {
                    right -= w2;
                }
                vec![left, right]
            }
            Self::ClaimReduction(w) => {
                let left_op = if (flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0 {
                    c0
                } else {
                    0
                };
                let mut right_in = w[4] * AkitaField::from_u64(c2);
                if (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0 {
                    right_in = -right_in;
                }
                let val = w[0] * AkitaField::from_u64(c1)
                    + w[1] * AkitaField::from_u64(left_op)
                    + w[2] * AkitaField::from_u64(c3)
                    + w[5] * AkitaField::from_u64(c4)
                    + w[3] * AkitaField::from_u64(c0)
                    + right_in;
                vec![val]
            }
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Stage2FusedColumnParams {
    pr_weights: [Fp128; 4],
    icr_weights: [Fp128; 6],
    icr_w_left_both: Fp128,
    source_elements: u32,
    e_in_length: u32,
    e_out_length: u32,
    reserved: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Stage2FusedTransitionParams {
    pr_lo: [Fp128; 3],
    pr_hi: [Fp128; 3],
    pr_const: Fp128,
    icr_lo: [Fp128; 6],
    icr_hi: [Fp128; 6],
    icr_lo_left_both: Fp128,
    icr_hi_left_both: Fp128,
    source_elements: u32,
    e_in_length: u32,
    e_out_length: u32,
    reserved: u32,
}

const STAGE2_FUSED_THREADS: usize = 256;
const ROLE_BITS_BOTH: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage2PairRole {
    ProductRemainder,
    ClaimReduction,
}

impl Stage2PairRole {
    const fn idx(self) -> usize {
        match self {
            Self::ProductRemainder => 0,
            Self::ClaimReduction => 1,
        }
    }

    const fn bit(self) -> u8 {
        1 << self.idx()
    }
}

#[derive(Clone)]
struct Stage2PairPrSlot {
    weights: [AkitaField; 4],
    tables_a: Buffer,
    tables_b: Buffer,
    tail_product: AkitaField,
    tail_values: [AkitaField; 2],
    e_in: Vec<AkitaField>,
    e_out: Vec<AkitaField>,
}

#[derive(Clone)]
struct Stage2PairIcrSlot {
    weights: [AkitaField; 6],
    tables_a: Buffer,
    tables_b: Buffer,
    tail_value: AkitaField,
    e_in: Vec<AkitaField>,
    e_out: Vec<AkitaField>,
}

enum Stage2RoundSlot<T> {
    Empty,
    Running,
    Ready(T),
}

type Stage2KeyedSlot<K> = Stage2RoundSlot<Option<(K, Stage2FusedR1Result, u8)>>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stage2R1Key {
    challenge: AkitaField,
    e_in_len: usize,
    e_out_len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stage2DenseKey {
    challenge: AkitaField,
    elements: usize,
    source_in_a: bool,
    e_in_len: usize,
    e_out_len: usize,
    active_elements: usize,
}

struct Stage2FusedR1Result {
    next_active: usize,
    pr_msg: Vec<AkitaField>,
    icr_msg: Vec<AkitaField>,
}

impl Stage2FusedR1Result {
    fn msg(&self, role: Stage2PairRole) -> Vec<AkitaField> {
        match role {
            Stage2PairRole::ProductRemainder => self.pr_msg.clone(),
            Stage2PairRole::ClaimReduction => self.icr_msg.clone(),
        }
    }
}

struct Stage2PairBuffers {
    e_in: Buffer,
    e_out: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
    e_in_cap: usize,
    e_out_cap: usize,
    e_out_cached: Vec<AkitaField>,
}

#[derive(Clone)]
struct Stage2FusedPipelines {
    r0: ComputePipelineState,
    r1: ComputePipelineState,
    dense: ComputePipelineState,
    reduce: ComputePipelineState,
}

struct Stage2PairState {
    cycles: usize,
    registered: [bool; 2],
    aborted: bool,
    pending_fills: [PendingFill; 2],
    pr: Option<Stage2PairPrSlot>,
    icr: Option<Stage2PairIcrSlot>,
    r0: Stage2RoundSlot<Option<(Vec<AkitaField>, Vec<AkitaField>)>>,
    r1: Stage2KeyedSlot<Stage2R1Key>,
    dense: Vec<Stage2KeyedSlot<Stage2DenseKey>>,
    buffers: Option<Stage2PairBuffers>,
    pipelines: Option<Stage2FusedPipelines>,
}

/// Coordinates single-pass Stage-2 R0, R1, and dense R2+ GPU dispatches
/// shared by `ProductRemainder` and `InstructionClaimReduction` over identical
/// [`Stage2Columns`] and `tau_low` weights.
pub(crate) struct Stage2ColumnPair {
    columns: Arc<Stage2Columns>,
    state: Mutex<Stage2PairState>,
    cvar: Condvar,
}

/// RAII guard that aborts a [`Stage2ColumnPair`], waits for any in-flight
/// paired round, and drains this role's deferred `PendingFill` if a registered
/// member drops or detaches early.
pub(crate) struct Stage2PairGuard {
    pair: Arc<Stage2ColumnPair>,
    role: Stage2PairRole,
    armed: bool,
}

impl Stage2PairGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }

    pub(crate) fn pair(&self) -> &Arc<Stage2ColumnPair> {
        &self.pair
    }
}

impl Drop for Stage2PairGuard {
    fn drop(&mut self) {
        if self.armed {
            drop(self.pair.abort_and_take_role_fill(self.role));
        }
    }
}

#[derive(Clone, Copy)]
enum Stage2RunningKind {
    R0,
    R1,
    Dense(usize),
}

struct Stage2RunningGuard<'a> {
    pair: &'a Stage2ColumnPair,
    kind: Stage2RunningKind,
    armed: bool,
}

impl<'a> Stage2RunningGuard<'a> {
    fn new(pair: &'a Stage2ColumnPair, kind: Stage2RunningKind) -> Self {
        Self {
            pair,
            kind,
            armed: true,
        }
    }

    fn complete(mut self, write_ready: impl FnOnce(&mut Stage2PairState)) {
        let mut state = self.pair.lock_state();
        write_ready(&mut state);
        self.armed = false;
        self.pair.cvar.notify_all();
    }
}

impl Drop for Stage2RunningGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self.pair.lock_state_for_cleanup();
        match self.kind {
            Stage2RunningKind::R0 => state.r0 = Stage2RoundSlot::Ready(None),
            Stage2RunningKind::R1 => state.r1 = Stage2RoundSlot::Ready(None),
            Stage2RunningKind::Dense(round) => {
                if let Some(slot) = state.dense.get_mut(round) {
                    *slot = Stage2RoundSlot::Ready(None);
                }
            }
        }
        state.aborted = true;
        self.pair.cvar.notify_all();
    }
}

pub(super) struct Stage2PairAttachment {
    role: Stage2PairRole,
    guard: Stage2PairGuard,
    dense_round: usize,
}

struct Stage2AttachedPair {
    pr: Stage2PairPrSlot,
    icr: Stage2PairIcrSlot,
}

impl Stage2ColumnPair {
    pub(crate) fn new(columns: Arc<Stage2Columns>) -> Arc<Self> {
        let cycles = columns.cycles();
        Arc::new(Self {
            columns,
            state: Mutex::new(Stage2PairState {
                cycles,
                registered: [false; 2],
                aborted: false,
                pending_fills: [PendingFill::none(), PendingFill::none()],
                pr: None,
                icr: None,
                r0: Stage2RoundSlot::Empty,
                r1: Stage2RoundSlot::Empty,
                dense: Vec::new(),
                buffers: None,
                pipelines: None,
            }),
            cvar: Condvar::new(),
        })
    }

    fn lock_state(&self) -> MutexGuard<'_, Stage2PairState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.aborted = true;
                self.cvar.notify_all();
                drop(state);
                std::panic::resume_unwind(Box::new("Stage2ColumnPair state lock poisoned"));
            }
        }
    }

    fn wait_state<'a>(
        &self,
        guard: MutexGuard<'a, Stage2PairState>,
    ) -> MutexGuard<'a, Stage2PairState> {
        match self.cvar.wait(guard) {
            Ok(guard) => guard,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.aborted = true;
                self.cvar.notify_all();
                drop(state);
                std::panic::resume_unwind(Box::new("Stage2ColumnPair condvar poisoned"));
            }
        }
    }

    fn lock_state_for_cleanup(&self) -> MutexGuard<'_, Stage2PairState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn register_role(
        self: &Arc<Self>,
        role: Stage2PairRole,
        cycles: usize,
    ) -> Option<Stage2PairGuard> {
        let mut state = self.lock_state();
        let idx = role.idx();
        if state.aborted || state.registered[idx] || state.cycles != cycles {
            return None;
        }
        state.registered[idx] = true;
        self.cvar.notify_all();
        Some(Stage2PairGuard {
            pair: Arc::clone(self),
            role,
            armed: true,
        })
    }

    pub(crate) fn register_pr(self: &Arc<Self>, cycles: usize) -> Option<Stage2PairGuard> {
        self.register_role(Stage2PairRole::ProductRemainder, cycles)
    }

    pub(crate) fn register_icr(self: &Arc<Self>, cycles: usize) -> Option<Stage2PairGuard> {
        self.register_role(Stage2PairRole::ClaimReduction, cycles)
    }

    #[cfg(test)]
    fn abort(&self) {
        let mut state = self.lock_state_for_cleanup();
        state.aborted = true;
        self.cvar.notify_all();
    }

    fn abort_and_take_role_fill(&self, role: Stage2PairRole) -> PendingFill {
        let mut state = self.lock_state_for_cleanup();
        state.aborted = true;
        self.cvar.notify_all();
        while matches!(state.r1, Stage2RoundSlot::Running)
            || state
                .dense
                .iter()
                .any(|slot| matches!(slot, Stage2RoundSlot::Running))
        {
            state = self
                .cvar
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match role {
            Stage2PairRole::ProductRemainder => state.pr = None,
            Stage2PairRole::ClaimReduction => state.icr = None,
        }
        mem::replace(&mut state.pending_fills[role.idx()], PendingFill::none())
    }

    fn take_both_pending_fills(&self) -> (PendingFill, PendingFill) {
        let mut state = self.lock_state();
        (
            mem::replace(&mut state.pending_fills[0], PendingFill::none()),
            mem::replace(&mut state.pending_fills[1], PendingFill::none()),
        )
    }

    fn take_role_pending_fill(&self, role: Stage2PairRole) -> PendingFill {
        let mut state = self.lock_state();
        mem::replace(&mut state.pending_fills[role.idx()], PendingFill::none())
    }

    fn wait_both_attached(&self) -> Option<Stage2AttachedPair> {
        let mut state = self.lock_state();
        loop {
            if state.aborted || !state.registered[0] || !state.registered[1] {
                return None;
            }
            if let (Some(pr), Some(icr)) = (&state.pr, &state.icr) {
                return Some(Stage2AttachedPair {
                    pr: pr.clone(),
                    icr: icr.clone(),
                });
            }
            state = self.wait_state(state);
        }
    }

    fn claim_keyed_slot<K: Copy + Eq>(
        &self,
        role: Stage2PairRole,
        key: K,
        get_slot: impl Fn(&mut Stage2PairState) -> (&mut Stage2KeyedSlot<K>, bool),
    ) -> Result<Option<(usize, Vec<AkitaField>)>, ()> {
        let mut state = self.lock_state();
        loop {
            if state.aborted {
                return Ok(None);
            }
            let (slot, can_start) = get_slot(&mut state);
            match slot {
                Stage2RoundSlot::Ready(Some((first_key, r, consumed))) => {
                    if *first_key != key || (*consumed & role.bit()) != 0 {
                        state.aborted = true;
                        self.cvar.notify_all();
                        return Ok(None);
                    }
                    *consumed |= role.bit();
                    return Ok(Some((r.next_active, r.msg(role))));
                }
                Stage2RoundSlot::Ready(None) => return Ok(None),
                Stage2RoundSlot::Running => {
                    state = self.wait_state(state);
                }
                Stage2RoundSlot::Empty => {
                    if !can_start {
                        state.aborted = true;
                        self.cvar.notify_all();
                        return Ok(None);
                    }
                    *slot = Stage2RoundSlot::Running;
                    return Err(());
                }
            }
        }
    }
}

impl ProductSequence {
    /// Attaches a prepared Stage-2 column sequence to a shared [`Stage2ColumnPair`]
    /// so R0, R1, and dense R2+ rounds share one Metal dispatch and reduction.
    pub(crate) fn attach_stage2_pair(
        &mut self,
        mut guard: Stage2PairGuard,
        source: ColumnSource,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(), MetalError> {
        let pipelines =
            validate_stage2_fused_pipelines(&self.context, STAGE2_FUSED_THREADS, e_in.len())?;
        let pair = Arc::clone(guard.pair());
        let role = match source {
            ColumnSource::ProductRemainder(_) => Stage2PairRole::ProductRemainder,
            ColumnSource::ClaimReduction(_) => Stage2PairRole::ClaimReduction,
        };
        let tail_product = self
            .constant_suffix
            .as_ref()
            .map_or_else(AkitaField::zero, |suffix| suffix.tail_product);
        {
            let mut state = pair.lock_state();
            if state.aborted || state.cycles != self.initial_elements {
                state.aborted = true;
                pair.cvar.notify_all();
                guard.disarm();
                return Ok(());
            }
            let _ = state.pipelines.get_or_insert(pipelines);
            state.pending_fills[role.idx()] =
                mem::replace(&mut self.pending_fill, PendingFill::none());
            match source {
                ColumnSource::ProductRemainder(weights) => {
                    let tail_values = self
                        .constant_suffix
                        .as_ref()
                        .and_then(|s| {
                            (s.tail_values.len() == 2).then(|| [s.tail_values[0], s.tail_values[1]])
                        })
                        .unwrap_or([AkitaField::zero(); 2]);
                    state.pr = Some(Stage2PairPrSlot {
                        weights,
                        tables_a: self.buffers.tables_a.clone(),
                        tables_b: self.buffers.tables_b.clone(),
                        tail_product,
                        tail_values,
                        e_in: e_in.to_vec(),
                        e_out: e_out.to_vec(),
                    });
                }
                ColumnSource::ClaimReduction(weights) => {
                    let tail_value = self
                        .constant_suffix
                        .as_ref()
                        .and_then(|s| s.tail_values.first().copied())
                        .unwrap_or_else(AkitaField::zero);
                    state.icr = Some(Stage2PairIcrSlot {
                        weights,
                        tables_a: self.buffers.tables_a.clone(),
                        tables_b: self.buffers.tables_b.clone(),
                        tail_value,
                        e_in: e_in.to_vec(),
                        e_out: e_out.to_vec(),
                    });
                }
            }
            if let (Some(pr), Some(icr)) = (&state.pr, &state.icr) {
                if pr.e_in != icr.e_in || pr.e_out != icr.e_out {
                    state.aborted = true;
                }
            }
            pair.cvar.notify_all();
        }
        self.stage2_pair = Some(Stage2PairAttachment {
            role,
            guard,
            dense_round: 0,
        });
        Ok(())
    }

    pub(super) fn wait_stage2_pair_pending_fill(&mut self) -> Result<(), MetalError> {
        if let Some(slot) = self.stage2_pair.as_ref() {
            let mut fill = slot.guard.pair().take_role_pending_fill(slot.role);
            fill.wait_and_validate()?;
        }
        Ok(())
    }

    fn detach_stage2_pair(&mut self) {
        if let Some(mut slot) = self.stage2_pair.take() {
            let pair = Arc::clone(slot.guard.pair());
            let role = slot.role;
            slot.guard.disarm();
            self.pending_fill = pair.abort_and_take_role_fill(role);
        }
    }

    fn finish_stage2_fused_step(&mut self, next_active: usize, source_in_a: bool) {
        self.current_elements /= 2;
        self.source_in_a = source_in_a;
        if let Some(suffix) = &mut self.constant_suffix {
            if next_active >= self.current_elements {
                self.constant_suffix = None;
            } else {
                suffix.active_elements = next_active;
            }
        }
    }

    fn run_stage2_fused_leader<R, Out>(
        &mut self,
        pair: &Stage2ColumnPair,
        kind: Stage2RunningKind,
        run: impl FnOnce() -> Result<(R, Out), MetalError>,
        publish: impl FnOnce(&mut Stage2PairState, R),
    ) -> Result<Out, MetalError> {
        let running_guard = Stage2RunningGuard::new(pair, kind);
        let (result, out) = match run() {
            Ok(pair_res) => pair_res,
            Err(error) => {
                drop(running_guard);
                self.detach_stage2_pair();
                return Err(error);
            }
        };
        running_guard.complete(|state| publish(state, result));
        Ok(out)
    }

    pub(super) fn try_execute_stage2_fused_round(
        &mut self,
        mode: ProductSequenceMode,
        challenge: Option<AkitaField>,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<Option<Vec<AkitaField>>, MetalError> {
        let Some(slot) = self.stage2_pair.as_ref() else {
            return Ok(None);
        };
        let (role, dense_round, pair) =
            (slot.role, slot.dense_round, Arc::clone(slot.guard.pair()));
        let Some(attached) = pair.wait_both_attached() else {
            self.detach_stage2_pair();
            return Ok(None);
        };

        match mode {
            ProductSequenceMode::Message => {
                if self.gather.is_none() {
                    self.detach_stage2_pair();
                    return Ok(None);
                }
                let mut state = pair.lock_state();
                loop {
                    if state.aborted {
                        drop(state);
                        self.detach_stage2_pair();
                        return Ok(None);
                    }
                    match &state.r0 {
                        Stage2RoundSlot::Ready(result) => {
                            let out = result.as_ref().map(|(pr, icr)| match role {
                                Stage2PairRole::ProductRemainder => pr.clone(),
                                Stage2PairRole::ClaimReduction => icr.clone(),
                            });
                            if out.is_none() {
                                drop(state);
                                self.detach_stage2_pair();
                            }
                            return Ok(out);
                        }
                        Stage2RoundSlot::Running => state = pair.wait_state(state),
                        Stage2RoundSlot::Empty => {
                            state.r0 = Stage2RoundSlot::Running;
                            break;
                        }
                    }
                }
                drop(state);
                let ctx = self.context.clone();
                let msg = self.run_stage2_fused_leader(
                    &pair,
                    Stage2RunningKind::R0,
                    || {
                        let msgs = dispatch_stage2_fused_r0(
                            &ctx,
                            &pair,
                            &attached,
                            e_in,
                            e_out,
                            STAGE2_FUSED_THREADS,
                        )?;
                        let own = match role {
                            Stage2PairRole::ProductRemainder => msgs.0.clone(),
                            Stage2PairRole::ClaimReduction => msgs.1.clone(),
                        };
                        Ok((msgs, own))
                    },
                    |state, msgs| state.r0 = Stage2RoundSlot::Ready(Some(msgs)),
                )?;
                Ok(Some(msg))
            }
            ProductSequenceMode::FusedTransition if self.gather.is_some() => {
                let challenge = challenge.ok_or(MetalError::InvalidProductSequenceTableLength {
                    minimum: 4,
                    got: self.current_elements,
                })?;
                let key = Stage2R1Key {
                    challenge,
                    e_in_len: e_in.len(),
                    e_out_len: e_out.len(),
                };
                let (next_active, msg) = match pair
                    .claim_keyed_slot(role, key, |s| (&mut s.r1, true))
                {
                    Ok(Some(found)) => found,
                    Ok(None) => {
                        self.detach_stage2_pair();
                        return Ok(None);
                    }
                    Err(()) => {
                        let ctx = self.context.clone();
                        self.run_stage2_fused_leader(
                            &pair,
                            Stage2RunningKind::R1,
                            || {
                                let (mut pr_fill, mut icr_fill) = pair.take_both_pending_fills();
                                pr_fill
                                    .wait_and_validate()
                                    .and(icr_fill.wait_and_validate())?;
                                let r1 = dispatch_stage2_fused_r1(
                                    &ctx,
                                    &pair,
                                    &attached,
                                    challenge,
                                    e_in,
                                    e_out,
                                    STAGE2_FUSED_THREADS,
                                )?;
                                let out = (r1.next_active, r1.msg(role));
                                Ok((r1, out))
                            },
                            |state, r1| {
                                state.r1 = Stage2RoundSlot::Ready(Some((key, r1, role.bit())));
                            },
                        )?
                    }
                };
                self.gather = None;
                self.finish_stage2_fused_step(next_active, true);
                Ok(Some(msg))
            }
            ProductSequenceMode::FusedTransition => {
                let challenge = challenge.ok_or(MetalError::InvalidProductSequenceTableLength {
                    minimum: 4,
                    got: self.current_elements,
                })?;
                let active_elements = self
                    .constant_suffix
                    .as_ref()
                    .map_or(self.current_elements, |s| {
                        s.active_elements.min(self.current_elements)
                    });
                let key = Stage2DenseKey {
                    challenge,
                    elements: self.current_elements,
                    source_in_a: self.source_in_a,
                    e_in_len: e_in.len(),
                    e_out_len: e_out.len(),
                    active_elements,
                };
                let (next_active, msg) = match pair.claim_keyed_slot(role, key, |s| {
                    while s.dense.len() <= dense_round {
                        s.dense.push(Stage2RoundSlot::Empty);
                    }
                    let prev_both = if dense_round == 0 {
                        matches!(&s.r1, Stage2RoundSlot::Ready(Some((_, _, c))) if *c == ROLE_BITS_BOTH)
                    } else {
                        matches!(&s.dense[dense_round - 1], Stage2RoundSlot::Ready(Some((_, _, c))) if *c == ROLE_BITS_BOTH)
                    };
                    (&mut s.dense[dense_round], prev_both)
                }) {
                    Ok(Some(found)) => found,
                    Ok(None) => {
                        self.detach_stage2_pair();
                        return Ok(None);
                    }
                    Err(()) => {
                        let ctx = self.context.clone();
                        self.run_stage2_fused_leader(
                            &pair,
                            Stage2RunningKind::Dense(dense_round),
                            || {
                                let res = dispatch_stage2_fused_dense(
                                    &ctx,
                                    &pair,
                                    &attached,
                                    key,
                                    e_in,
                                    e_out,
                                    STAGE2_FUSED_THREADS,
                                )?;
                                let out = (res.next_active, res.msg(role));
                                Ok((res, out))
                            },
                            |state, res| {
                                state.dense[dense_round] =
                                    Stage2RoundSlot::Ready(Some((key, res, role.bit())));
                            },
                        )?
                    }
                };
                self.finish_stage2_fused_step(next_active, !self.source_in_a);
                if let Some(slot) = self.stage2_pair.as_mut() {
                    slot.dense_round = dense_round + 1;
                }
                Ok(Some(msg))
            }
        }
    }
}

fn ensure_stage2_pair_buffers(
    context: &SolinasMetal,
    pair: &Stage2ColumnPair,
    e_in: &[AkitaField],
    e_out_len: usize,
    e_out_active: &[AkitaField],
) -> Result<(Buffer, Buffer, Buffer, Buffer, Stage2FusedPipelines), MetalError> {
    let e_in_len = e_in.len();
    let mut state = pair.lock_state();
    let reuse = state
        .buffers
        .as_ref()
        .is_some_and(|b| b.e_in_cap >= e_in_len && b.e_out_cap >= e_out_len);
    if !reuse {
        let partial_elements = 3 * e_out_len;
        state.buffers = Some(Stage2PairBuffers {
            e_in: context.new_product_sequence_buffer(e_in_len)?,
            e_out: context.new_product_sequence_buffer(e_out_len)?,
            partial_a: context.new_product_sequence_buffer(partial_elements)?,
            partial_b: context.new_product_sequence_buffer(partial_elements)?,
            e_in_cap: e_in_len,
            e_out_cap: e_out_len,
            e_out_cached: Vec::new(),
        });
    }
    let pipelines = if let Some(cached) = state.pipelines.as_ref() {
        cached.clone()
    } else {
        let compiled = Stage2FusedPipelines {
            r0: context.compile_named_pipeline(STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE)?,
            r1: context.compile_named_pipeline(STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE)?,
            dense: context.compile_named_pipeline(STAGE2_FUSED_DENSE_TRANSITION_PIPELINE)?,
            reduce: context.compile_product_pipeline(REDUCE_PIPELINE, 3)?,
        };
        state.pipelines = Some(compiled.clone());
        compiled
    };
    let bufs = state
        .buffers
        .as_mut()
        .ok_or(MetalError::InputTooLong(e_out_len))?;
    write_akita_fields(&bufs.e_in, bufs.e_in_cap, e_in)?;
    if bufs.e_out_cached.as_slice() != e_out_active {
        write_akita_fields(&bufs.e_out, bufs.e_out_cap, e_out_active)?;
        bufs.e_out_cached.clear();
        bufs.e_out_cached.extend_from_slice(e_out_active);
    }
    Ok((
        bufs.e_in.clone(),
        bufs.e_out.clone(),
        bufs.partial_a.clone(),
        bufs.partial_b.clone(),
        pipelines,
    ))
}

fn resolve_stage2_fused_dispatch_threads(
    pipeline: &'static str,
    limits: PipelineLimits,
    reduce_limits: PipelineLimits,
    configured_threads: usize,
    e_in_len: usize,
) -> Result<usize, MetalError> {
    check_simd32(pipeline, limits)?;
    check_simd32(REDUCE_PIPELINE, reduce_limits)?;
    let max_valid = (limits.max_total_threads_per_threadgroup / PRODUCT_SEQUENCE_SIMD_WIDTH)
        * PRODUCT_SEQUENCE_SIMD_WIDTH;
    if max_valid < PRODUCT_SEQUENCE_SIMD_WIDTH {
        return Err(MetalError::InvalidThreadgroupWidth {
            requested: PRODUCT_SEQUENCE_SIMD_WIDTH,
            execution_width: limits.thread_execution_width,
            maximum: limits.max_total_threads_per_threadgroup,
        });
    }
    let cap = configured_threads.min(STAGE2_FUSED_THREADS).min(max_valid);
    let target = e_in_len
        .max(1)
        .next_power_of_two()
        .clamp(
            PRODUCT_SEQUENCE_SIMD_WIDTH,
            cap.max(PRODUCT_SEQUENCE_SIMD_WIDTH),
        )
        .min(cap);
    SolinasMetal::resolve_threadgroup_width(Some(target), limits)
}

fn validate_stage2_fused_pipelines(
    context: &SolinasMetal,
    transition_threads: usize,
    e_in_len: usize,
) -> Result<Stage2FusedPipelines, MetalError> {
    let r0 = context.compile_named_pipeline(STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE)?;
    let r1 = context.compile_named_pipeline(STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE)?;
    let dense = context.compile_named_pipeline(STAGE2_FUSED_DENSE_TRANSITION_PIPELINE)?;
    let reduce = context.compile_product_pipeline(REDUCE_PIPELINE, 3)?;
    let reduce_limits = SolinasMetal::limits(&reduce);
    for (name, pipeline, threads) in [
        (
            STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE,
            &r0,
            STAGE2_FUSED_THREADS,
        ),
        (
            STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE,
            &r1,
            transition_threads,
        ),
        (
            STAGE2_FUSED_DENSE_TRANSITION_PIPELINE,
            &dense,
            transition_threads,
        ),
    ] {
        let _ = resolve_stage2_fused_dispatch_threads(
            name,
            SolinasMetal::limits(pipeline),
            reduce_limits,
            threads,
            e_in_len,
        )?;
    }
    Ok(Stage2FusedPipelines {
        r0,
        r1,
        dense,
        reduce,
    })
}

fn stage2_fused_tail(
    elements: usize,
    active: usize,
    tg_source_elements: usize,
    pr_tail_product: AkitaField,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
) -> (usize, Option<AkitaField>) {
    let active_e_out = if active < elements {
        active.div_ceil(tg_source_elements).min(e_out.len())
    } else {
        e_out.len()
    };
    let tail_contrib = (active_e_out < e_out.len()).then(|| {
        let e_in_sum: AkitaField = e_in.iter().copied().sum();
        let tail_e_out_sum: AkitaField = e_out[active_e_out..].iter().copied().sum();
        pr_tail_product * e_in_sum * tail_e_out_sum
    });
    (active_e_out, tail_contrib)
}

struct Stage2FusedTargets<'a> {
    pipeline: &'a ComputePipelineState,
    reduce_pipeline: &'a ComputePipelineState,
    partial_a: &'a Buffer,
    partial_b: &'a Buffer,
}

fn run_stage2_fused_kernel(
    context: &SolinasMetal,
    targets: Stage2FusedTargets<'_>,
    grid_blocks: usize,
    dispatch_threads: usize,
    tail_contrib: Option<AkitaField>,
    label: &'static str,
    bind_args: impl FnOnce(&ComputeCommandEncoderRef),
) -> Result<(Vec<AkitaField>, Vec<AkitaField>), MetalError> {
    let reduce_limits = SolinasMetal::limits(targets.reduce_pipeline);
    let queue = context.queue.clone();
    let command_buffer = create_command_buffer(&queue)?;
    autoreleasepool(|| {
        let encoder = &create_compute_encoder(&command_buffer)?;
        encoder.set_compute_pipeline_state(targets.pipeline);
        bind_args(encoder);
        let dynamic_memory =
            3 * (dispatch_threads / PRODUCT_SEQUENCE_SIMD_WIDTH) * size_of::<Fp128>();
        encoder.set_threadgroup_memory_length(0, dynamic_memory as u64);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: grid_blocks as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: dispatch_threads as u64,
                height: 1,
                depth: 1,
            },
        );
        let final_in_a = encode_column_reductions(
            encoder,
            targets.reduce_pipeline,
            targets.partial_a,
            targets.partial_b,
            grid_blocks,
            3,
            reduce_limits.thread_execution_width,
        )?;
        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        validate_completed_command(&command_buffer)?;
        let final_buffer = if final_in_a {
            targets.partial_a
        } else {
            targets.partial_b
        };
        // SAFETY: the fused dispatch and 3-lane reductions wrote 3 Fp128 values
        // and the command buffer completed cleanly.
        let raw = unsafe { slice::from_raw_parts(final_buffer.contents().cast::<Fp128>(), 3) };
        context.validate_inputs(label, raw)?;
        let mut pr0 = raw[0].into_jolt_field();
        if let Some(contrib) = tail_contrib {
            pr0 += contrib;
        }
        Ok((
            vec![pr0, raw[1].into_jolt_field()],
            vec![raw[2].into_jolt_field()],
        ))
    })
}

fn dispatch_stage2_fused_r0(
    context: &SolinasMetal,
    pair: &Stage2ColumnPair,
    attached: &Stage2AttachedPair,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
    configured_threads: usize,
) -> Result<(Vec<AkitaField>, Vec<AkitaField>), MetalError> {
    let cycles = pair.columns.cycles();
    let (active_e_out, tail_contrib) = stage2_fused_tail(
        cycles,
        pair.columns.prefix_cycles(),
        2 * e_in.len(),
        attached.pr.tail_product,
        e_in,
        e_out,
    );
    if active_e_out == 0 {
        let pr0 = tail_contrib.unwrap_or_else(AkitaField::zero);
        return Ok((vec![pr0, AkitaField::zero()], vec![AkitaField::zero()]));
    }
    let (e_in_buf, e_out_buf, partial_a, partial_b, pipelines) =
        ensure_stage2_pair_buffers(context, pair, e_in, e_out.len(), &e_out[..active_e_out])?;
    let dispatch_threads = resolve_stage2_fused_dispatch_threads(
        STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE,
        SolinasMetal::limits(&pipelines.r0),
        SolinasMetal::limits(&pipelines.reduce),
        configured_threads,
        e_in.len(),
    )?;
    let params = Stage2FusedColumnParams {
        pr_weights: attached.pr.weights.map(|w| Fp128::from_jolt_field(&w)),
        icr_weights: attached.icr.weights.map(|w| Fp128::from_jolt_field(&w)),
        icr_w_left_both: Fp128::from_jolt_field(
            &(attached.icr.weights[1] + attached.icr.weights[3]),
        ),
        source_elements: u32::try_from(cycles).map_err(|_| MetalError::InputTooLong(cycles))?,
        e_in_length: u32::try_from(e_in.len()).map_err(|_| MetalError::InputTooLong(e_in.len()))?,
        e_out_length: u32::try_from(active_e_out)
            .map_err(|_| MetalError::InputTooLong(active_e_out))?,
        reserved: 0,
    };
    run_stage2_fused_kernel(
        context,
        Stage2FusedTargets {
            pipeline: &pipelines.r0,
            reduce_pipeline: &pipelines.reduce,
            partial_a: &partial_a,
            partial_b: &partial_b,
        },
        active_e_out,
        dispatch_threads,
        tail_contrib,
        "stage2 fused column message",
        |encoder| {
            for (i, b) in [&pair.columns.buffer, &e_in_buf, &e_out_buf, &partial_a]
                .into_iter()
                .enumerate()
            {
                encoder.set_buffer(i as u64, Some(b), 0);
            }
            set_inline_bytes(encoder, 4, &params);
        },
    )
}

fn dispatch_stage2_fused_r1(
    context: &SolinasMetal,
    pair: &Stage2ColumnPair,
    attached: &Stage2AttachedPair,
    challenge: AkitaField,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
    configured_threads: usize,
) -> Result<Stage2FusedR1Result, MetalError> {
    let cycles = pair.columns.cycles();
    let (active_e_out, tail_contrib) = stage2_fused_tail(
        cycles,
        pair.columns.prefix_cycles(),
        4 * e_in.len(),
        attached.pr.tail_product,
        e_in,
        e_out,
    );
    let next_active = active_e_out * (2 * e_in.len());
    if active_e_out == 0 {
        let pr0 = tail_contrib.unwrap_or_else(AkitaField::zero);
        return Ok(Stage2FusedR1Result {
            next_active: 0,
            pr_msg: vec![pr0, AkitaField::zero()],
            icr_msg: vec![AkitaField::zero()],
        });
    }
    let (e_in_buf, e_out_buf, partial_a, partial_b, pipelines) =
        ensure_stage2_pair_buffers(context, pair, e_in, e_out.len(), &e_out[..active_e_out])?;
    let dispatch_threads = resolve_stage2_fused_dispatch_threads(
        STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE,
        SolinasMetal::limits(&pipelines.r1),
        SolinasMetal::limits(&pipelines.reduce),
        configured_threads,
        e_in.len(),
    )?;
    let one_minus_r = AkitaField::one() - challenge;
    let icr_left_both = attached.icr.weights[1] + attached.icr.weights[3];
    let params = Stage2FusedTransitionParams {
        pr_lo: std::array::from_fn(|i| {
            Fp128::from_jolt_field(&(one_minus_r * attached.pr.weights[i]))
        }),
        pr_hi: std::array::from_fn(|i| {
            Fp128::from_jolt_field(&(challenge * attached.pr.weights[i]))
        }),
        pr_const: Fp128::from_jolt_field(&attached.pr.weights[3]),
        icr_lo: attached
            .icr
            .weights
            .map(|w| Fp128::from_jolt_field(&(one_minus_r * w))),
        icr_hi: attached
            .icr
            .weights
            .map(|w| Fp128::from_jolt_field(&(challenge * w))),
        icr_lo_left_both: Fp128::from_jolt_field(&(one_minus_r * icr_left_both)),
        icr_hi_left_both: Fp128::from_jolt_field(&(challenge * icr_left_both)),
        source_elements: u32::try_from(cycles).map_err(|_| MetalError::InputTooLong(cycles))?,
        e_in_length: u32::try_from(e_in.len()).map_err(|_| MetalError::InputTooLong(e_in.len()))?,
        e_out_length: u32::try_from(active_e_out)
            .map_err(|_| MetalError::InputTooLong(active_e_out))?,
        reserved: 0,
    };
    let (pr_msg, icr_msg) = run_stage2_fused_kernel(
        context,
        Stage2FusedTargets {
            pipeline: &pipelines.r1,
            reduce_pipeline: &pipelines.reduce,
            partial_a: &partial_a,
            partial_b: &partial_b,
        },
        active_e_out,
        dispatch_threads,
        tail_contrib,
        "stage2 fused column transition",
        |encoder| {
            for (i, b) in [
                &pair.columns.buffer,
                &attached.pr.tables_a,
                &attached.icr.tables_a,
                &e_in_buf,
                &e_out_buf,
                &partial_a,
            ]
            .into_iter()
            .enumerate()
            {
                encoder.set_buffer(i as u64, Some(b), 0);
            }
            set_inline_bytes(encoder, 6, &params);
        },
    )?;
    Ok(Stage2FusedR1Result {
        next_active,
        pr_msg,
        icr_msg,
    })
}

fn dispatch_stage2_fused_dense(
    context: &SolinasMetal,
    pair: &Stage2ColumnPair,
    attached: &Stage2AttachedPair,
    key: Stage2DenseKey,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
    configured_threads: usize,
) -> Result<Stage2FusedR1Result, MetalError> {
    let elements = key.elements;
    let tg_source_elements = 4 * e_in.len();
    let (active_e_out, tail_contrib) = stage2_fused_tail(
        elements,
        key.active_elements,
        tg_source_elements,
        attached.pr.tail_product,
        e_in,
        e_out,
    );
    let next_active = active_e_out * (2 * e_in.len());
    if active_e_out == 0 {
        let pr0 = tail_contrib.unwrap_or_else(AkitaField::zero);
        return Ok(Stage2FusedR1Result {
            next_active: 0,
            pr_msg: vec![pr0, AkitaField::zero()],
            icr_msg: vec![AkitaField::zero()],
        });
    }
    let ((pr_src, pr_dst), (icr_src, icr_dst)) = if key.source_in_a {
        (
            (&attached.pr.tables_a, &attached.pr.tables_b),
            (&attached.icr.tables_a, &attached.icr.tables_b),
        )
    } else {
        (
            (&attached.pr.tables_b, &attached.pr.tables_a),
            (&attached.icr.tables_b, &attached.icr.tables_a),
        )
    };
    let needed = active_e_out * tg_source_elements;
    if needed > key.active_elements {
        fill_dense_suffix_gap(
            pr_src,
            2,
            elements,
            key.active_elements,
            needed,
            &attached.pr.tail_values,
        );
        fill_dense_suffix_gap(
            icr_src,
            1,
            elements,
            key.active_elements,
            needed,
            &[attached.icr.tail_value],
        );
    }
    let (e_in_buf, e_out_buf, partial_a, partial_b, pipelines) =
        ensure_stage2_pair_buffers(context, pair, e_in, e_out.len(), &e_out[..active_e_out])?;
    let limits = SolinasMetal::limits(&pipelines.dense);
    let reduce_limits = SolinasMetal::limits(&pipelines.reduce);
    let packed = e_in.len() < PRODUCT_SEQUENCE_SIMD_WIDTH && e_in.len().is_power_of_two();
    let target = if packed {
        if active_e_out.saturating_mul(e_in.len()) <= 4096 {
            64
        } else {
            128
        }
    } else {
        e_in.len()
    };
    let dispatch_threads = resolve_stage2_fused_dispatch_threads(
        STAGE2_FUSED_DENSE_TRANSITION_PIPELINE,
        limits,
        reduce_limits,
        configured_threads,
        target,
    )?;
    let (grid_blocks, reserved) = if packed {
        let blocks_per_tg = (dispatch_threads / PRODUCT_SEQUENCE_SIMD_WIDTH)
            * (PRODUCT_SEQUENCE_SIMD_WIDTH / e_in.len());
        let blocks = active_e_out.div_ceil(blocks_per_tg);
        (
            blocks,
            u32::try_from(blocks).map_err(|_| MetalError::InputTooLong(blocks))?,
        )
    } else {
        (active_e_out, 0)
    };
    let challenge_fp = Fp128::from_jolt_field(&key.challenge);
    let params = ProductSequenceParams {
        source_elements: u32::try_from(elements).map_err(|_| MetalError::InputTooLong(elements))?,
        e_in_length: u32::try_from(e_in.len()).map_err(|_| MetalError::InputTooLong(e_in.len()))?,
        e_out_length: u32::try_from(active_e_out)
            .map_err(|_| MetalError::InputTooLong(active_e_out))?,
        _reserved: reserved,
    };
    let (pr_msg, icr_msg) = run_stage2_fused_kernel(
        context,
        Stage2FusedTargets {
            pipeline: &pipelines.dense,
            reduce_pipeline: &pipelines.reduce,
            partial_a: &partial_a,
            partial_b: &partial_b,
        },
        grid_blocks,
        dispatch_threads,
        tail_contrib,
        "stage2 fused dense transition",
        |encoder| {
            for (i, b) in [
                pr_src, pr_dst, icr_src, icr_dst, &e_in_buf, &e_out_buf, &partial_a,
            ]
            .into_iter()
            .enumerate()
            {
                encoder.set_buffer(i as u64, Some(b), 0);
            }
            set_inline_bytes(encoder, 7, &challenge_fp);
            set_inline_bytes(encoder, 8, &params);
        },
    )?;
    Ok(Stage2FusedR1Result {
        next_active,
        pr_msg,
        icr_msg,
    })
}

impl SolinasMetal {
    /// A stage-2 sequence whose unbound tables stay in `columns`: its first
    /// message reads them directly and its first bind materializes them dense
    /// at half length, avoiding full-size table allocation and writes.
    pub(crate) fn prepare_column_product_sequence(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        columns: &Arc<Stage2Columns>,
        source: ColumnSource,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        config: ProductSequenceConfig,
    ) -> Result<ProductSequence, MetalError> {
        let cycles = columns.cycles;
        let factors = source.factors();
        if cycles < 4 || !cycles.is_power_of_two() || columns.fill.is_some() {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: 4,
                got: cycles,
            });
        }
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(cycles))?;
        if covered != cycles / 2 {
            return Err(MetalError::ProductSequenceWeightShape {
                expected: cycles / 2,
                covered,
            });
        }
        // After the first bind the weights cover a quarter of the cycles; the
        // dense storage is sized for that round and the buffers for this one.
        let dense_e_in = e_in.len().div_ceil(2).max(1);
        let mut sequence = self.prepare_product_sequence_storage(
            prefaulted,
            cycles / 2,
            factors,
            dense_e_in,
            (cycles / 4) / dense_e_in,
            config,
        )?;
        sequence.buffers.e_in = self.new_product_sequence_buffer(e_in.len())?;
        sequence.buffers.e_out = self.new_product_sequence_buffer(e_out.len())?;
        let partial_elements = factors * e_out.len();
        sequence.buffers.partial_a = self.new_product_sequence_buffer(partial_elements)?;
        sequence.buffers.partial_b = self.new_product_sequence_buffer(partial_elements)?;
        sequence.e_in_capacity = e_in.len();
        sequence.e_out_capacity = e_out.len();
        sequence.initial_elements = cycles;
        sequence.current_elements = cycles;

        let params = ColumnParams {
            weights: source
                .weights()
                .map(|weight| Fp128::from_jolt_field(&weight)),
            cycles: u32::try_from(cycles).map_err(|_| MetalError::InputTooLong(cycles))?,
        };
        let params_buffer = buffer_from_slice(&self.device, slice::from_ref(&params))?;
        sequence.gather = Some(GatherSource {
            buffers: vec![columns.buffer.clone(), params_buffer],
            _owners: vec![Arc::clone(columns) as Arc<dyn Any + Send + Sync>],
            parameter: source.kind(),
            fused_eq: None,
            fused_ra: None,
            transition_threads_per_threadgroup: None,
            hybrid_r2_threads_per_threadgroup: None,
            message_pipeline: self.compile_product_pipeline(COLUMN_MESSAGE_PIPELINE, factors)?,
            transition_pipeline: self
                .compile_product_pipeline(COLUMN_TRANSITION_PIPELINE, factors)?,
            hybrid_r2_pipeline: None,
        });
        if columns.prefix_cycles < cycles {
            let tail_values = source.eval_row(columns.rows()[columns.prefix_cycles]);
            let tail_product = tail_values
                .iter()
                .copied()
                .fold(AkitaField::one(), |acc, value| acc * value);
            sequence.constant_suffix = Some(ProductConstantSuffix {
                active_elements: columns.prefix_cycles,
                tail_values,
                tail_product,
            });
        }
        Ok(sequence)
    }

    pub(crate) fn prewarm_column_product_pipelines(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for factors in [1, 2] {
            for name in [COLUMN_MESSAGE_PIPELINE, COLUMN_TRANSITION_PIPELINE] {
                let _ = self.compile_product_pipeline(name, factors)?;
            }
        }
        let _ = self.compile_named_pipeline(STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE)?;
        let _ = self.compile_named_pipeline(STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE)?;
        let _ = self.compile_named_pipeline(STAGE2_FUSED_DENSE_TRANSITION_PIPELINE)?;
        let _ = self.compile_product_pipeline(REDUCE_PIPELINE, 3)?;
        Ok(())
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct OuterRv64TableParams {
    suffix_f1: Fp128,
    suffix_df: Fp128,
    suffix_f2: Fp128,
    suffix_f3: Fp128,
    any_bool_mask: u64,
    cycles: u32,
    prefix_cycles: u32,
    e_in_len: u32,
    active_e_out: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UniskipSumParams {
    first_cycle: u32,
    cycles: u32,
    pairs_per_block: u32,
    rows_per_thread: u32,
}

impl SolinasMetal {
    fn alloc_shared_buffer(&self, bytes: u64) -> Result<Buffer, MetalError> {
        self.validate_buffer_length(bytes)?;
        let buffer = allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        if buffer.contents().is_null() {
            return Err(MetalError::InvalidInstructionInputState(
                "the device rejected a stage-1 uni-skip shared buffer",
            ));
        }
        Ok(buffer)
    }

    fn try_field_buffer(&self, values: &[AkitaField]) -> Result<Buffer, MetalError> {
        let bytes = values
            .len()
            .max(1)
            .checked_mul(size_of::<Fp128>())
            .ok_or(MetalError::InputTooLong(values.len()))? as u64;
        let buffer = self.alloc_shared_buffer(bytes)?;
        write_akita_fields(&buffer, values.len(), values)?;
        Ok(buffer)
    }

    /// Evaluates the nine stage-1 uni-skip nodes over ready row ranges from `next`.
    /// Each cycle weight splits into stream weights `e_cycle[i] * (1 - stream)` and `e_cycle[i] * stream`.
    #[expect(
        clippy::too_many_arguments,
        reason = "grouped stage-1 uniskip dispatch takes column, weight, and pacer inputs"
    )]
    pub(crate) fn stage1_uniskip_sums_grouped(
        &self,
        stage1: &Stage1Columns,
        stage2: &Stage2Columns,
        e_out: &[AkitaField],
        e_cycle: &[AkitaField],
        stream: AkitaField,
        max_range: usize,
        mut next: impl FnMut() -> Option<Range<usize>>,
        in_flight_limit: impl Fn() -> usize,
    ) -> Result<Vec<AkitaField>, MetalError> {
        const ROWS_PER_TG: usize = 1024;
        const THREADS: u64 = 256;
        const SIMD_WIDTH: usize = 32;
        const MAX_IN_FLIGHT: usize = 12;
        let cycles = stage1.cycles;
        let pairs_per_block = e_cycle.len();
        if stage2.cycles != cycles
            || e_out.len().checked_mul(pairs_per_block) != Some(cycles)
            || !pairs_per_block.is_power_of_two()
        {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: e_out.len().saturating_mul(pairs_per_block),
            });
        }
        let cycle =
            |index: usize| u32::try_from(index).map_err(|_| MetalError::InputTooLong(index));
        let rows_per_tg = ROWS_PER_TG.min(pairs_per_block);
        let pipeline = self.compile_named_pipeline(UNISKIP_SUMS_GROUPED_PIPELINE)?;
        let limits = Self::limits(&pipeline);
        if limits.thread_execution_width != SIMD_WIDTH {
            return Err(MetalError::UnsupportedSpartanOuterExecutionWidth {
                pipeline: UNISKIP_SUMS_GROUPED_PIPELINE,
                expected: SIMD_WIDTH,
                got: limits.thread_execution_width,
            });
        }
        if limits.max_total_threads_per_threadgroup < THREADS as usize {
            return Err(MetalError::InvalidThreadgroupWidth {
                requested: THREADS as usize,
                execution_width: limits.thread_execution_width,
                maximum: limits.max_total_threads_per_threadgroup,
            });
        }
        let e_out_buffer = self.try_field_buffer(e_out)?;
        let factors_buffer = self.try_field_buffer(&[AkitaField::one() - stream, stream])?;
        let table_elems = 8usize
            .checked_mul(pairs_per_block)
            .ok_or(MetalError::InputTooLong(pairs_per_block))?;
        let table_bytes = table_elems
            .checked_mul(size_of::<Fp128>())
            .ok_or(MetalError::InputTooLong(table_elems))?;
        let e_tables_buffer = self.alloc_shared_buffer(table_bytes as u64)?;
        // SAFETY: `alloc_shared_buffer` validated `table_bytes` and confirmed a
        // non-null shared mapping for `table_elems` `Fp128` entries; no command
        // buffer reads it before initialization finishes.
        let table_slots = unsafe {
            slice::from_raw_parts_mut(e_tables_buffer.contents().cast::<Fp128>(), table_elems)
        };
        let two_pow_32 = AkitaField::from_u64(1u64 << 32);
        for (i, &weight) in e_cycle.iter().enumerate() {
            let mut scaled = weight;
            for pos in 0..4 {
                table_slots[pos * pairs_per_block + i] = Fp128::from_jolt_field(&scaled);
                table_slots[(4 + pos) * pairs_per_block + i] = Fp128::from_jolt_field(&(-scaled));
                scaled *= two_pow_32;
            }
        }
        let max_groups = max_range.div_ceil(rows_per_tg).max(1);
        let partial_bytes = max_groups
            .checked_mul(UNISKIP_NODES)
            .and_then(|n| n.checked_mul(size_of::<Fp128>()))
            .ok_or(MetalError::InputTooLong(max_range))?;
        let mut free: Vec<Buffer> = (0..MAX_IN_FLIGHT)
            .map(|_| self.alloc_shared_buffer(partial_bytes as u64))
            .collect::<Result<Vec<_>, _>>()?;
        let mut total = vec![AkitaField::default(); UNISKIP_NODES];
        let mut in_flight = InFlightCommands::new();
        let mut ended = false;
        let offset = self.offset;
        loop {
            while !ended
                && in_flight.len() < in_flight_limit().clamp(1, MAX_IN_FLIGHT)
                && !free.is_empty()
            {
                let Some(range) = next() else {
                    ended = true;
                    break;
                };
                if range.is_empty() {
                    continue;
                }
                if !range.start.is_multiple_of(rows_per_tg) {
                    return Err(MetalError::SpartanOuterUniskipShape {
                        rows: range.start,
                        e_in: rows_per_tg,
                        e_out: cycles,
                    });
                }
                if range.len() > max_range || range.end > cycles {
                    return Err(MetalError::InputTooLong(range.end));
                }
                let Some(partials) = free.pop() else {
                    break;
                };
                let groups = range.len().div_ceil(rows_per_tg);
                let params = UniskipSumParams {
                    first_cycle: cycle(range.start)?,
                    cycles: cycle(range.end)?,
                    pairs_per_block: cycle(pairs_per_block)?,
                    rows_per_thread: cycle(rows_per_tg)?,
                };
                let command_buffer = create_command_buffer(&self.queue)?;
                let encoder = &create_compute_encoder(&command_buffer)?;
                encoder.set_compute_pipeline_state(&pipeline);
                encoder.set_buffer(0, Some(&stage1.buffer), 0);
                encoder.set_buffer(1, Some(&stage2.buffer), 0);
                encoder.set_buffer(2, Some(&e_out_buffer), 0);
                encoder.set_buffer(3, Some(&e_tables_buffer), 0);
                encoder.set_buffer(4, Some(&factors_buffer), 0);
                encoder.set_buffer(5, Some(&partials), 0);
                encoder.set_bytes(
                    6,
                    size_of::<UniskipSumParams>() as u64,
                    ptr::from_ref(&params).cast(),
                );
                encoder.dispatch_thread_groups(
                    MTLSize {
                        width: (groups as u64).max(1),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: THREADS,
                        height: 1,
                        depth: 1,
                    },
                );
                encoder.end_encoding();
                let command_buffer = commit_command_buffer(&self.queue, command_buffer);
                in_flight.push(command_buffer, (partials, groups));
            }
            let Some((command_buffer, (partials, groups))) = in_flight.pop() else {
                return Ok(total);
            };
            command_buffer.wait_until_completed();
            validate_completed_command(&command_buffer)?;
            // SAFETY: the command buffer that wrote `groups` partials of
            // `UNISKIP_NODES` elements completed cleanly.
            let written = unsafe {
                slice::from_raw_parts(partials.contents().cast::<Fp128>(), groups * UNISKIP_NODES)
            };
            for chunk in written.as_chunks::<UNISKIP_NODES>().0 {
                for (index, (sum, value)) in total.iter_mut().zip(chunk).enumerate() {
                    if !value.is_canonical(offset) {
                        return Err(MetalError::NonCanonicalInput {
                            side: "stage-1 uni-skip sums",
                            index,
                            offset,
                        });
                    }
                    *sum += value.into_jolt_field::<AkitaField>();
                }
            }
            free.push(partials);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Stage1FusedSumParams {
    first_block: u32,
    num_blocks: u32,
    e_low_len: u32,
    bool_lanes: u32,
    total_lanes: u32,
}

#[cfg(any(test, not(feature = "field-inline")))]
#[repr(C)]
#[derive(Clone, Copy)]
struct Stage2UniskipSumParams {
    first_block: u32,
    num_blocks: u32,
    e_low_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Stage2OpeningSumParams {
    first_block: u32,
    num_blocks: u32,
    e_low_len: u32,
    write_lookup_output_bit: u32,
    virtual_instruction_bit: u32,
}

pub(crate) struct Stage1OpeningBlocks {
    context: SolinasMetal,
    claims: Arc<BlockClaims>,
    partials: Buffer,
    active_blocks: usize,
    lanes: usize,
    bool_lanes: usize,
    e_low: Vec<AkitaField>,
    stage1: Arc<Stage1Columns>,
    stage2: Arc<Stage2Columns>,
    job: Option<JoinHandle<Result<Vec<Range<usize>>, MetalError>>>,
}

impl Stage1OpeningBlocks {
    pub(crate) fn finish(mut self, e_high: &[AkitaField]) -> Result<Vec<AkitaField>, MetalError> {
        let cycles = self.stage1.cycles;
        if e_high.len().saturating_mul(self.e_low.len()) != cycles {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: e_high.len().saturating_mul(self.e_low.len()),
            });
        }
        let (stage1_rows, stage2_rows) = (self.stage1.rows(), self.stage2.rows());
        let mut suffix_totals = vec![AkitaField::default(); self.lanes];
        if self.active_blocks < e_high.len() {
            let suffix_high: AkitaField = e_high[self.active_blocks..].iter().copied().sum();
            let low_sum: AkitaField = self.e_low.iter().copied().sum();
            let suffix_weight = suffix_high * low_sum;
            let suffix_row = self.active_blocks * self.e_low.len();
            let mut acc = vec![LaneSum::default(); self.lanes];
            stage1_lanes(
                &mut acc,
                suffix_weight,
                &stage1_rows[suffix_row],
                &stage2_rows[suffix_row],
                self.bool_lanes,
            );
            for (total, sum) in suffix_totals.iter_mut().zip(acc) {
                *total = sum.reduce();
            }
        }
        if self.active_blocks == 0 {
            return Ok(suffix_totals);
        }

        // Leave one thread unsubscribed from Rayon so the device feeder keeps
        // its queue full without scheduling stalls.
        let workers = rayon::current_num_threads().saturating_sub(1).max(1);
        let host = || {
            let mut total = vec![AkitaField::default(); self.lanes];
            let mut sums = vec![LaneSum::default(); self.lanes];
            while let Some(blocks) = self.claims.claim_host(1) {
                let high = blocks.start;
                for (low, &weight) in self.e_low.iter().enumerate() {
                    stage1_lanes(
                        &mut sums,
                        weight,
                        &stage1_rows[high * self.e_low.len() + low],
                        &stage2_rows[high * self.e_low.len() + low],
                        self.bool_lanes,
                    );
                }
                for (total, sum) in total.iter_mut().zip(&mut sums) {
                    *total += e_high[high] * mem::take(sum).reduce();
                }
            }
            total
        };
        let host_sums = (0..workers).into_par_iter().map(|_| host()).reduce(
            || vec![AkitaField::default(); self.lanes],
            |mut left, right| {
                for (sum, value) in left.iter_mut().zip(right) {
                    *sum += value;
                }
                left
            },
        );
        let device_ranges = match self.job.take() {
            Some(job) => match job.join() {
                Ok(result) => result?,
                Err(payload) => std::panic::resume_unwind(payload),
            },
            None => Vec::new(),
        };
        // SAFETY: every block in `device_ranges` was written by a validated
        // command buffer, and `job.join()` drained all in-flight device work.
        let all_partials = unsafe {
            slice::from_raw_parts(
                self.partials.contents().cast::<Fp128>(),
                self.active_blocks * self.lanes,
            )
        };
        let offset = self.context.offset;
        let lanes = self.lanes;
        let mut sums = device_ranges
            .par_iter()
            .try_fold(
                || vec![<AkitaField as WithAccumulator>::Accumulator::default(); lanes],
                |mut acc, range| -> Result<_, MetalError> {
                    for block in range.clone() {
                        let weight = e_high[block];
                        let row = &all_partials[block * lanes..(block + 1) * lanes];
                        for (index, (sum, value)) in acc.iter_mut().zip(row).enumerate() {
                            if !value.is_canonical(offset) {
                                return Err(MetalError::NonCanonicalInput {
                                    side: "stage-1 input sums",
                                    index,
                                    offset,
                                });
                            }
                            sum.fmadd(weight, value.into_jolt_field());
                        }
                    }
                    Ok(acc)
                },
            )
            .map(|res| res.map(|acc| acc.into_iter().map(|sum| sum.reduce()).collect::<Vec<_>>()))
            .try_reduce(
                || vec![AkitaField::default(); lanes],
                |mut left, right| {
                    for (sum, value) in left.iter_mut().zip(right) {
                        *sum += value;
                    }
                    Ok(left)
                },
            )?;
        for ((sum, host_val), suffix_val) in sums.iter_mut().zip(host_sums).zip(suffix_totals) {
            *sum += host_val + suffix_val;
        }
        Ok(sums)
    }
}

impl Drop for Stage1OpeningBlocks {
    fn drop(&mut self) {
        self.claims.close();
        if let Some(job) = self.job.take() {
            let _ = job.join();
        }
    }
}

impl SolinasMetal {
    pub(crate) fn begin_stage1_opening_blocks(
        &self,
        stage1: Arc<Stage1Columns>,
        stage2: Arc<Stage2Columns>,
        e_low: Vec<AkitaField>,
        bool_lanes: usize,
        prefix_cycles: usize,
    ) -> Result<Stage1OpeningBlocks, MetalError> {
        const DEVICE_CHUNKS: usize = 24;
        const MIN_CHUNK_CYCLES: usize = 1 << 21;
        const IN_FLIGHT: usize = 8;
        let cycles = stage1.cycles;
        if bool_lanes > STAGE1_FUSED_BOOL_LANES {
            return Err(MetalError::InputTooLong(bool_lanes));
        }
        if stage2.cycles != cycles
            || e_low.is_empty()
            || !e_low.len().is_power_of_two()
            || !cycles.is_multiple_of(e_low.len())
            || stage1.fill.is_some()
            || stage2.fill.is_some()
        {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: e_low.len(),
            });
        }
        let lanes = STAGE1_WORD_LANES + bool_lanes;
        let active_blocks = prefix_cycles.min(cycles).div_ceil(e_low.len());
        let claims = Arc::new(BlockClaims::new(active_blocks));
        let partial_bytes = (active_blocks
            .max(1)
            .checked_mul(lanes)
            .and_then(|count| count.checked_mul(size_of::<Fp128>()))
            .ok_or(MetalError::InputTooLong(active_blocks))?) as u64;
        self.validate_buffer_length(partial_bytes)?;
        let partials = allocate_buffer(
            &self.device,
            partial_bytes,
            MTLResourceOptions::StorageModeShared,
        )?;
        if active_blocks == 0 {
            return Ok(Stage1OpeningBlocks {
                context: self.clone(),
                claims,
                partials,
                active_blocks,
                lanes,
                bool_lanes,
                e_low,
                stage1,
                stage2,
                job: None,
            });
        }

        let fused_pipeline = self.compile_named_pipeline(INPUT_SUMS_FUSED_PIPELINE)?;
        let fused_limits = Self::limits(&fused_pipeline);
        check_simd32(INPUT_SUMS_FUSED_PIPELINE, fused_limits)?;
        let fused_threads =
            Self::resolve_threadgroup_width(Some(STAGE1_FUSED_THREADS), fused_limits)?;

        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| MetalError::InputTooLong(n));
        let e_low_len_u32 = to_u32(e_low.len())?;
        let total_lanes_u32 = to_u32(lanes)?;
        let bool_lanes_u32 = to_u32(bool_lanes)?;
        let chunk_blocks = active_blocks
            .div_ceil(DEVICE_CHUNKS)
            .max(MIN_CHUNK_CYCLES / e_low.len())
            .max(1)
            .min(active_blocks)
            .min(u32::MAX as usize / lanes);
        let e_low_buffer = self.try_field_buffer(&e_low)?;

        let bg_context = self.clone();
        let bg_claims = Arc::clone(&claims);
        let bg_partials = partials.clone();
        let bg_stage1 = Arc::clone(&stage1);
        let bg_stage2 = Arc::clone(&stage2);
        let job = Builder::new()
            .name("metal-stage1-openings".to_owned())
            .spawn(move || -> Result<Vec<Range<usize>>, MetalError> {
                let mut device_ranges = Vec::new();
                let mut in_flight = InFlightCommands::new();
                let run = (|| -> Result<(), MetalError> {
                    loop {
                        while in_flight.len() < IN_FLIGHT {
                            let Some(blocks) = bg_claims.claim_device(chunk_blocks) else {
                                break;
                            };
                            let num_blocks = blocks.len();
                            let byte_offset = (blocks.start * lanes * size_of::<Fp128>()) as u64;
                            let fused_params = Stage1FusedSumParams {
                                first_block: to_u32(blocks.start)?,
                                num_blocks: to_u32(num_blocks)?,
                                e_low_len: e_low_len_u32,
                                bool_lanes: bool_lanes_u32,
                                total_lanes: total_lanes_u32,
                            };
                            let command_buffer = create_command_buffer(&bg_context.queue)?;
                            let encoder = &create_compute_encoder(&command_buffer)?;
                            encoder.set_compute_pipeline_state(&fused_pipeline);
                            encoder.set_buffer(0, Some(&bg_stage1.buffer), 0);
                            encoder.set_buffer(1, Some(&bg_stage2.buffer), 0);
                            encoder.set_buffer(2, Some(&e_low_buffer), 0);
                            encoder.set_buffer(3, Some(&bg_partials), byte_offset);
                            set_inline_bytes(encoder, 4, &fused_params);
                            encoder.dispatch_thread_groups(
                                MTLSize {
                                    width: num_blocks as u64,
                                    height: 1,
                                    depth: 1,
                                },
                                MTLSize {
                                    width: fused_threads as u64,
                                    height: 1,
                                    depth: 1,
                                },
                            );
                            encoder.end_encoding();
                            let command_buffer =
                                commit_command_buffer(&bg_context.queue, command_buffer);
                            in_flight.push(command_buffer, blocks);
                        }
                        let Some((command_buffer, blocks)) = in_flight.pop() else {
                            return Ok(());
                        };
                        command_buffer.wait_until_completed();
                        validate_completed_command(&command_buffer)?;
                        device_ranges.push(blocks);
                    }
                })();
                if let Err(error) = run {
                    bg_claims.close();
                    return Err(error);
                }
                Ok(device_ranges)
            })
            .map_err(|_| {
                MetalError::InvalidInstructionInputState("failed to spawn stage-1 opening thread")
            })?;
        Ok(Stage1OpeningBlocks {
            context: self.clone(),
            claims,
            partials,
            active_blocks,
            lanes,
            bool_lanes,
            e_low,
            stage1,
            stage2,
            job: Some(job),
        })
    }
}

pub(crate) struct Stage2OpeningBlocks {
    fill: PendingFill,
    partials: Buffer,
    blocks: usize,
    low_len: usize,
}

impl Stage2OpeningBlocks {
    pub(crate) fn finish(
        mut self,
        stage2: &Stage2Columns,
        e_high: &[AkitaField],
        (write_lookup_output_bit, virtual_instruction_bit): (u32, u32),
    ) -> Result<Vec<AkitaField>, MetalError> {
        let covered = e_high.len().saturating_mul(self.low_len);
        if covered != stage2.cycles || stage2.fill.is_some() {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: stage2.cycles,
                got: covered,
            });
        }
        self.fill.wait_and_validate()?;
        // SAFETY: the completed command wrote every block's opening lanes.
        let partials = unsafe {
            slice::from_raw_parts(
                self.partials.contents().cast::<Fp128>(),
                self.blocks * STAGE2_OPENING_SUM_LANES,
            )
        };
        let mut sums =
            [<AkitaField as WithAccumulator>::Accumulator::default(); STAGE2_OPENING_SUM_LANES];
        for (&weight, block) in e_high[..self.blocks]
            .iter()
            .zip(partials.chunks_exact(sums.len()))
        {
            for (sum, &value) in sums.iter_mut().zip(block) {
                sum.fmadd(weight, value.into_jolt_field());
            }
        }
        let mut totals = sums.map(|sum| sum.reduce()).to_vec();
        if self.blocks < e_high.len() {
            // The low equality weights sum to one.
            let suffix_weight = e_high[self.blocks..].iter().copied().sum();
            let mut suffix = [LaneSum::default(); STAGE2_OPENING_SUM_LANES];
            stage2_opening_lanes(
                &mut suffix,
                suffix_weight,
                &stage2.rows()[self.blocks * self.low_len],
                write_lookup_output_bit,
                virtual_instruction_bit,
            );
            for (total, sum) in totals.iter_mut().zip(suffix) {
                *total += sum.reduce();
            }
        }
        Ok(totals)
    }
}

impl Drop for Stage2OpeningBlocks {
    fn drop(&mut self) {
        if let Err(error) = self.fill.wait_and_validate() {
            tracing::warn!(%error, "stage-2 opening blocks failed while being discarded");
        }
    }
}

impl SolinasMetal {
    fn prepare_stage2_sum_pipeline(
        &self,
        name: &'static str,
        lanes: usize,
    ) -> Result<(ComputePipelineState, usize, u64), MetalError> {
        let pipeline = self.compile_named_pipeline(name)?;
        let limits = Self::limits(&pipeline);
        check_simd32(name, limits)?;
        let threads = Self::resolve_threadgroup_width(None, limits)?.min(256);
        let shared = (lanes * (threads / PRODUCT_SEQUENCE_SIMD_WIDTH) * size_of::<Fp128>()) as u64;
        Ok((pipeline, threads, shared))
    }

    pub(crate) fn begin_stage2_opening_blocks(
        &self,
        stage2: &Stage2Columns,
        e_low: &[AkitaField],
        (write_lookup_output_bit, virtual_instruction_bit): (u32, u32),
    ) -> Result<Stage2OpeningBlocks, MetalError> {
        if stage2.fill.is_some() {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: stage2.cycles,
                got: e_low.len(),
            });
        }
        let blocks = stage2
            .prefix_cycles()
            .min(stage2.cycles)
            .div_ceil(e_low.len());
        let partials = allocate_buffer(
            &self.device,
            (blocks.max(1) * STAGE2_OPENING_SUM_LANES * size_of::<Fp128>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        let fill = if blocks == 0 {
            PendingFill::none()
        } else {
            let (pipeline, threads, shared) = self.prepare_stage2_sum_pipeline(
                STAGE2_OPENING_SUMS_PIPELINE,
                STAGE2_OPENING_SUM_LANES,
            )?;
            let high = self.try_field_buffer(&vec![AkitaField::one(); blocks])?;
            let low = self.try_field_buffer(e_low)?;
            let params = Stage2OpeningSumParams {
                first_block: 0,
                num_blocks: u32::try_from(blocks).map_err(|_| MetalError::InputTooLong(blocks))?,
                e_low_len: u32::try_from(e_low.len())
                    .map_err(|_| MetalError::InputTooLong(e_low.len()))?,
                write_lookup_output_bit,
                virtual_instruction_bit,
            };
            PendingFill::new(self.enqueue_stage2_sum(
                &pipeline,
                [&stage2.buffer, &high, &low, &partials],
                (blocks, threads, shared),
                &params,
            )?)
        };
        Ok(Stage2OpeningBlocks {
            fill,
            partials,
            blocks,
            low_len: e_low.len(),
        })
    }

    fn enqueue_stage2_sum<P: Copy>(
        &self,
        pipeline: &ComputePipelineStateRef,
        buffers: [&Buffer; 4],
        (blocks, threads, shared): (usize, usize, u64),
        params: &P,
    ) -> Result<CommandBuffer, MetalError> {
        let command = create_command_buffer(&self.queue)?;
        let encoder = &create_compute_encoder(&command)?;
        encoder.set_compute_pipeline_state(pipeline);
        for (slot, buffer) in buffers.into_iter().enumerate() {
            encoder.set_buffer(slot as u64, Some(buffer), 0);
        }
        encoder.set_bytes(4, size_of::<P>() as u64, ptr::from_ref(params).cast());
        encoder.set_threadgroup_memory_length(0, shared);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: blocks as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads as u64,
                height: 1,
                depth: 1,
            },
        );
        encoder.end_encoding();
        Ok(commit_command_buffer(&self.queue, command))
    }

    #[cfg(any(test, not(feature = "field-inline")))]
    pub(crate) fn stage2_uniskip_sums(
        &self,
        stage2: &Stage2Columns,
        e_high: &[AkitaField],
        e_low: &[AkitaField],
    ) -> Result<Vec<AkitaField>, MetalError> {
        self.coalesced_stage2_sums(
            STAGE2_UNISKIP_SUMS_PIPELINE,
            stage2,
            STAGE2_UNISKIP_SUM_LANES,
            (e_high, e_low),
            |first_block, num_blocks, e_low_len| Stage2UniskipSumParams {
                first_block,
                num_blocks,
                e_low_len,
            },
            stage2_uniskip_lanes,
        )
    }

    pub(crate) fn stage2_opening_sums(
        &self,
        stage2: &Stage2Columns,
        e_high: &[AkitaField],
        e_low: &[AkitaField],
        (write_lookup_output_bit, virtual_instruction_bit): (u32, u32),
    ) -> Result<Vec<AkitaField>, MetalError> {
        self.coalesced_stage2_sums(
            STAGE2_OPENING_SUMS_PIPELINE,
            stage2,
            STAGE2_OPENING_SUM_LANES,
            (e_high, e_low),
            |first_block, num_blocks, e_low_len| Stage2OpeningSumParams {
                first_block,
                num_blocks,
                e_low_len,
                write_lookup_output_bit,
                virtual_instruction_bit,
            },
            |sums, weight, row| {
                stage2_opening_lanes(
                    sums,
                    weight,
                    row,
                    write_lookup_output_bit,
                    virtual_instruction_bit,
                );
            },
        )
    }

    fn coalesced_stage2_sums<P: Copy>(
        &self,
        pipeline_name: &'static str,
        stage2: &Stage2Columns,
        lanes: usize,
        (e_high, e_low): (&[AkitaField], &[AkitaField]),
        params: impl Fn(u32, u32, u32) -> P,
        accumulate: impl Fn(&mut [LaneSum], AkitaField, &Stage2ColumnRow),
    ) -> Result<Vec<AkitaField>, MetalError> {
        let cycles = stage2.cycles;
        if e_high.len() * e_low.len() != cycles
            || !e_low.len().is_power_of_two()
            || stage2.fill.is_some()
        {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: e_high.len() * e_low.len(),
            });
        }
        let rows = stage2.rows();
        let active_blocks = stage2.prefix_cycles().min(cycles).div_ceil(e_low.len());
        let mut total = vec![AkitaField::default(); lanes];
        if active_blocks < e_high.len() {
            let suffix_high: AkitaField = e_high[active_blocks..].iter().copied().sum();
            let low_sum: AkitaField = e_low.iter().copied().sum();
            let mut acc = vec![LaneSum::default(); lanes];
            accumulate(
                &mut acc,
                suffix_high * low_sum,
                &rows[active_blocks * e_low.len()],
            );
            for (slot, sum) in total.iter_mut().zip(acc) {
                *slot = sum.reduce();
            }
        }
        if active_blocks == 0 {
            return Ok(total);
        }

        let (pipeline, threads, tg_bytes) =
            self.prepare_stage2_sum_pipeline(pipeline_name, lanes)?;
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| MetalError::InputTooLong(n));
        let (e_high_buffer, e_low_buffer) = (
            self.try_field_buffer(&e_high[..active_blocks])?,
            self.try_field_buffer(e_low)?,
        );
        let partials = allocate_buffer(
            &self.device,
            (active_blocks * lanes * size_of::<Fp128>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        let dispatch_params = params(0, to_u32(active_blocks)?, to_u32(e_low.len())?);
        let command_buffer = self.enqueue_stage2_sum(
            &pipeline,
            [&stage2.buffer, &e_high_buffer, &e_low_buffer, &partials],
            (active_blocks, threads, tg_bytes),
            &dispatch_params,
        )?;
        command_buffer.wait_until_completed();
        validate_completed_command(&command_buffer)?;
        // SAFETY: the validated command wrote `active_blocks * lanes` canonical elements.
        let raw = unsafe {
            slice::from_raw_parts(partials.contents().cast::<Fp128>(), active_blocks * lanes)
        };
        for chunk in raw.chunks_exact(lanes) {
            for (sum, value) in total.iter_mut().zip(chunk) {
                *sum += value.into_jolt_field::<AkitaField>();
            }
        }
        Ok(total)
    }
}

type LaneSum = <AkitaField as WithAccumulator>::SignedProductAccumulator;

fn wide(value: u128, is_positive: bool) -> S256 {
    S256::new([value as u64, (value >> 64) as u64, 0, 0], is_positive)
}

/// One cycle's stage-2 product uni-skip lanes (`solinas_stage2_uniskip_sums`
/// lists them). A product goes whole into its low lane.
#[cfg(any(test, not(feature = "field-inline")))]
fn stage2_uniskip_lanes(sums: &mut [LaneSum], weight: AkitaField, row: &Stage2ColumnRow) {
    let [left, output, right, _, _, flags] = *row;
    let positive = flags & STAGE2_RIGHT_INPUT_NEGATIVE == 0;
    if left != 0 {
        sums[0].fmadd_u64(weight, left);
    }
    if output != 0 {
        sums[1].fmadd_u64(weight, output);
    }
    if right != 0 {
        sums[2].fmadd_signed_u64(weight, right, positive);
        if left != 0 {
            sums[3].fmadd_s256(
                weight,
                &wide(u128::from(left) * u128::from(right), positive),
            );
        }
        if output != 0 {
            sums[5].fmadd_s256(
                weight,
                &wide(u128::from(output) * u128::from(right), positive),
            );
        }
    }
    let mut group = |base: usize| {
        sums[base].add(weight);
        if left != 0 {
            sums[base + 1].fmadd_u64(weight, left);
        }
        if output != 0 {
            sums[base + 2].fmadd_u64(weight, output);
        }
    };
    let branch = flags & STAGE2_BRANCH != 0;
    if branch {
        group(7);
    }
    if flags & STAGE2_NOOP_STEP_UP != 0 {
        group(10);
        if branch {
            group(16);
        }
    }
    if flags & STAGE2_NOOP_STEP_DOWN != 0 {
        group(13);
        if branch {
            group(19);
        }
    }
}

/// One cycle's stage-2 opening-value lanes (`solinas_stage2_opening_sums`
/// lists them).
fn stage2_opening_lanes(
    sums: &mut [LaneSum],
    weight: AkitaField,
    row: &Stage2ColumnRow,
    write_lookup_output_bit: u32,
    virtual_instruction_bit: u32,
) {
    let [left, output, right, operand_low, operand_high, flags] = *row;
    let positive = flags & STAGE2_RIGHT_INPUT_NEGATIVE == 0;
    if left != 0 {
        sums[0].fmadd_u64(weight, left);
        if flags & STAGE2_LEFT_OPERAND_IS_INPUT != 0 {
            sums[2].fmadd_u64(weight, left);
        }
    }
    if output != 0 {
        sums[1].fmadd_u64(weight, output);
    }
    if right != 0 {
        sums[3].fmadd_signed_u64(weight, right, positive);
    }
    if operand_low != 0 {
        sums[4].fmadd_u64(weight, operand_low);
    }
    if operand_high != 0 {
        sums[5].fmadd_u64(weight, operand_high);
    }
    for (lane, set) in [
        (6, flags & STAGE2_BRANCH != 0),
        (7, flags & STAGE2_IS_NOOP != 0),
        (8, flags & STAGE2_NEXT_IS_NOOP != 0),
        (9, (flags >> write_lookup_output_bit) & 1 != 0),
        (10, (flags >> virtual_instruction_bit) & 1 != 0),
    ] {
        if set {
            sums[lane].add(weight);
        }
    }
}

/// Accumulates one cycle's stage-1 lanes; the product goes whole into its low lane.
fn stage1_lanes(
    sums: &mut [LaneSum],
    weight: AkitaField,
    stage1: &Stage1ColumnRow,
    stage2: &Stage2ColumnRow,
    bool_lanes: usize,
) {
    const LOW: u64 = u32::MAX as u64;
    let [pcs, unexpanded_pcs, immediate, ram_address, rs1, rs2, rd_write, ram_read, ram_write] =
        *stage1;
    let [left, output, right, operand_low, operand_high, flags] = *stage2;
    let positive = flags & STAGE2_RIGHT_INPUT_NEGATIVE == 0;
    let left_operand = if flags & STAGE2_LEFT_OPERAND_IS_INPUT != 0 {
        left
    } else {
        0
    };
    for (lane, word) in [
        (0, left),
        (3, pcs & LOW),
        (4, unexpanded_pcs & LOW),
        (6, ram_address),
        (7, rs1),
        (8, rs2),
        (9, rd_write),
        (10, ram_read),
        (11, ram_write),
        (12, left_operand),
        (13, operand_low),
        (14, unexpanded_pcs >> 32),
        (15, pcs >> 32),
        (16, output),
        (18, operand_high),
    ] {
        if word != 0 {
            sums[lane].fmadd_u64(weight, word);
        }
    }
    if right != 0 {
        sums[1].fmadd_signed_u64(weight, right, positive);
        if left != 0 {
            sums[2].fmadd_s256(
                weight,
                &wide(u128::from(left) * u128::from(right), positive),
            );
        }
    }
    if immediate != 0 {
        sums[5].fmadd_signed_u64(weight, immediate, flags & STAGE1_IMMEDIATE_NEGATIVE == 0);
    }
    let mut bools = (((flags >> 10) & 7) | ((flags >> STAGE1_CIRCUIT_FLAG_SHIFT) << 3))
        & ((1u64 << bool_lanes) - 1);
    while bools != 0 {
        sums[STAGE1_WORD_LANES + bools.trailing_zeros() as usize].add(weight);
        bools &= bools - 1;
    }
}

pub(super) fn eval_outer_forms(
    stage1: &Stage1ColumnRow,
    stage2: &Stage2ColumnRow,
    weights: &[AkitaField],
    bool_lanes: usize,
) -> [AkitaField; 4] {
    let lanes = STAGE1_WORD_LANES + bool_lanes;
    let mut unit = vec![LaneSum::default(); lanes];
    stage1_lanes(&mut unit, AkitaField::one(), stage1, stage2, bool_lanes);
    let constants_base = 4 * lanes;
    let mut out = std::array::from_fn(|form| weights[constants_base + form]);
    for (lane, acc) in unit.into_iter().enumerate() {
        let value = acc.reduce();
        if value != AkitaField::default() {
            let w = &weights[4 * lane..4 * lane + 4];
            for form in 0..4 {
                out[form] += w[form] * value;
            }
        }
    }
    out
}

impl ProductSequence {
    /// Writes the outer remainder's `Az` and `Bz` tables over active blocks
    /// from the columns (RV64 R1CS layout) and returns round-0's `[q(1), q(inf)]`.
    /// `weights` holds four per lane (`Az` at stream 0 and 1, then `Bz`),
    /// word lanes first, then the four constants.
    pub(crate) fn fill_outer_tables(
        &mut self,
        stage1: &Stage1Columns,
        stage2: &Stage2Columns,
        weights: &[AkitaField],
        bool_lanes: usize,
        prefix_cycles: usize,
        eq_weights: (&[AkitaField], &[AkitaField]),
    ) -> Result<Vec<AkitaField>, MetalError> {
        let (e_in, e_out) = eq_weights;
        let cycles = stage1.cycles;
        let lanes = STAGE1_WORD_LANES + bool_lanes;
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(cycles))?;
        if self.factors != 2
            || self.current_elements != self.initial_elements
            || !self.source_in_a
            || self.initial_elements != 2 * cycles
            || stage2.cycles != cycles
            || weights.len() != 4 * (lanes + 1)
            || bool_lanes > STAGE1_MAX_BOOL_LANES
            || stage1.fill.is_some()
            || stage2.fill.is_some()
            || e_in.is_empty()
            || e_out.is_empty()
            || covered != cycles
        {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: self.factors * self.initial_elements,
                got: 4 * cycles,
            });
        }

        let mut word_form_mask = [0u32; STAGE1_WORD_LANES];
        let mut bool_form_mask = [0u32; STAGE1_MAX_BOOL_LANES];
        let mut any_bool_mask = 0u64;
        for (lane, lane_weights) in weights.as_chunks::<4>().0.iter().take(lanes).enumerate() {
            let mut mask = 0u32;
            for (form, weight) in lane_weights.iter().enumerate() {
                if *weight != AkitaField::default() {
                    mask |= 1u32 << form;
                }
            }
            if lane < STAGE1_WORD_LANES {
                word_form_mask[lane] = mask;
            } else {
                let bool_idx = lane - STAGE1_WORD_LANES;
                bool_form_mask[bool_idx] = mask;
                if mask != 0 {
                    any_bool_mask |= 1u64 << bool_idx;
                }
            }
        }
        const RV64_WORD_FORM_MASK: [u32; STAGE1_WORD_LANES] = [
            0xc, 0x8, 0x8, 0x4, 0x8, 0x8, 0xc, 0x8, 0x4, 0xc, 0x4, 0x4, 0x4, 0x8, 0xc, 0x4, 0xc,
            0x8, 0x8,
        ];
        const RV64_AZ_BOOL_LANES: [usize; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16];
        let rv64_lookup_entries = 2 * OUTER_GUARD_RV64_SPLIT + 2 + 4 * 256 + 4;
        let use_rv64 = cycles.is_multiple_of(8)
            && cycles >= cycles / 8 + rv64_lookup_entries
            && word_form_mask
                .iter()
                .zip(RV64_WORD_FORM_MASK)
                .all(|(&got, allowed)| got & !allowed == 0)
            && bool_form_mask.iter().enumerate().all(|(bit, &mask)| {
                ((mask & 0xc) == 0 || bit == 12 || bit == 14)
                    && (mask.trailing_zeros() >= 2
                        || (bit < 17 && bit != 12 && bit != 14 && bit != 15))
            })
            && weights[4 * 3 + 2] == -weights[4 * 15 + 2];
        if !use_rv64 {
            return Err(MetalError::InputTooLong(cycles));
        }

        self.wait_for_storage()?;

        let prefix = prefix_cycles.min(cycles);
        let suffix_fields = if prefix < cycles {
            eval_outer_forms(
                &stage1.rows()[prefix],
                &stage2.rows()[prefix],
                weights,
                bool_lanes,
            )
        } else {
            [AkitaField::default(); 4]
        };
        let active_e_out = prefix.div_ceil(e_in.len()).min(e_out.len());
        let active_cycles = active_e_out * e_in.len();

        let (q_one_tail, q_inf_tail) = if active_e_out < e_out.len() {
            let e_in_sum: AkitaField = e_in.iter().copied().sum();
            let tail_e_out_sum: AkitaField = e_out[active_e_out..].iter().copied().sum();
            let tail_mass = e_in_sum * tail_e_out_sum;
            let [az0, az1, bz0, bz1] = suffix_fields;
            (
                tail_mass * (az1 * bz1),
                tail_mass * ((az1 - az0) * (bz1 - bz0)),
            )
        } else {
            (AkitaField::default(), AkitaField::default())
        };

        self.set_outer_pair_suffix(
            2 * active_cycles,
            [
                [suffix_fields[0], suffix_fields[1]],
                [suffix_fields[2], suffix_fields[3]],
            ],
        );
        if active_e_out == 0 {
            return Ok(vec![q_one_tail, q_inf_tail]);
        }

        write_akita_fields(&self.buffers.e_in, self.e_in_capacity, e_in)?;
        write_akita_fields(
            &self.buffers.e_out,
            self.e_out_capacity,
            &e_out[..active_e_out],
        )?;

        let constants_base = 4 * lanes;
        let bool_weight = |bool_idx: usize, form: usize| -> AkitaField {
            if bool_idx < bool_lanes {
                weights[4 * (STAGE1_WORD_LANES + bool_idx) + form]
            } else {
                AkitaField::default()
            }
        };
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| MetalError::InputTooLong(n));
        let prefix_u32 = to_u32(prefix)?;
        for name in [
            OUTER_GUARD_RV64_BIND_R1_PIPELINE,
            OUTER_GUARD_RV64_BIND_R2_PIPELINE,
            OUTER_GUARD_RV64_BIND_R3_PIPELINE,
        ] {
            let _ = self.compile_compact_bind_pipeline(name)?;
        }
        let compact_guard = CompactOuterGuard::Unbound(Box::new(Rv64CompactOuterGuard {
            prefix: prefix_u32,
            constant: [weights[constants_base], weights[constants_base + 1]],
            coefficients: std::array::from_fn(|i| {
                let b = RV64_AZ_BOOL_LANES[i];
                [bool_weight(b, 0), bool_weight(b, 1)]
            }),
            tail_pairs: [
                [suffix_fields[0], suffix_fields[1]],
                [suffix_fields[2], suffix_fields[3]],
            ],
        }));

        let pipeline = self
            .context
            .compile_named_pipeline(OUTER_TABLES_RV64_PIPELINE)?;
        let limits = SolinasMetal::limits(&pipeline);
        check_simd32(OUTER_TABLES_RV64_PIPELINE, limits)?;
        let max_threads = SolinasMetal::resolve_threadgroup_width(None, limits)?.min(256);
        let dispatch_threads = (e_in.len().clamp(PRODUCT_SEQUENCE_SIMD_WIDTH, max_threads)
            / PRODUCT_SEQUENCE_SIMD_WIDTH)
            .max(1)
            * PRODUCT_SEQUENCE_SIMD_WIDTH;
        let tg_bytes =
            (2 * (dispatch_threads / PRODUCT_SEQUENCE_SIMD_WIDTH) * size_of::<Fp128>()) as u64;

        let rv64_params = OuterRv64TableParams {
            suffix_f1: Fp128::from_jolt_field(&suffix_fields[1]),
            suffix_df: Fp128::from_jolt_field(&(suffix_fields[1] - suffix_fields[0])),
            suffix_f2: Fp128::from_jolt_field(&suffix_fields[2]),
            suffix_f3: Fp128::from_jolt_field(&suffix_fields[3]),
            any_bool_mask,
            cycles: to_u32(cycles)?,
            prefix_cycles: prefix_u32,
            e_in_len: to_u32(e_in.len())?,
            active_e_out: to_u32(active_e_out)?,
            _pad0: 0,
            _pad1: 0,
        };

        let mut packed = vec![AkitaField::default(); 64 + 4 * OUTER_GUARD_RV64_SPLIT];
        let (c_bz0, c_bz1) = (weights[constants_base + 2], weights[constants_base + 3]);
        let (b12_0, b14_0) = (bool_weight(12, 2), bool_weight(14, 2));
        let (b12_1, b14_1) = (bool_weight(12, 3), bool_weight(14, 3));
        let w = |lane: usize, form: usize| weights[4 * lane + form];
        packed[..40].copy_from_slice(&[
            c_bz0,
            c_bz0 + b12_0,
            c_bz0 + b14_0,
            c_bz0 + b12_0 + b14_0,
            c_bz1,
            c_bz1 + b12_1,
            c_bz1 + b14_1,
            c_bz1 + b12_1 + b14_1,
            w(0, 2),
            w(0, 2) + w(12, 2),
            w(16, 2),
            w(3, 2),
            w(15, 2),
            w(14, 2),
            w(6, 2),
            w(9, 2),
            w(8, 2),
            w(10, 2),
            w(11, 2),
            w(10, 2) + w(11, 2),
            w(0, 3),
            w(16, 3),
            w(4, 3),
            w(14, 3),
            w(6, 3),
            w(9, 3),
            w(1, 3),
            -w(1, 3),
            w(2, 3),
            -w(2, 3),
            w(17, 3),
            -w(17, 3),
            w(13, 3),
            w(18, 3),
            w(5, 3),
            -w(5, 3),
            w(7, 3),
            w(0, 3) + w(7, 3),
            w(9, 3) + w(16, 3),
            w(9, 2) + w(16, 2),
        ]);
        packed[64] = weights[constants_base + 1];
        packed[65] = weights[constants_base + 1] - weights[constants_base];
        for (base, lanes_half) in [
            (64usize, &RV64_AZ_BOOL_LANES[..7]),
            (64 + 2 * OUTER_GUARD_RV64_SPLIT, &RV64_AZ_BOOL_LANES[7..14]),
        ] {
            let coeffs: Vec<_> = lanes_half
                .iter()
                .map(|&b| {
                    let c1 = bool_weight(b, 1);
                    [c1, c1 - bool_weight(b, 0)]
                })
                .collect();
            let pairs = packed[base..base + 2 * OUTER_GUARD_RV64_SPLIT]
                .as_chunks_mut::<2>()
                .0;
            super::fill_rv64_subset_table(pairs, &coeffs, |a, b| [a[0] + b[0], a[1] + b[1]]);
        }
        let weights_buffer = self.context.try_field_buffer(&packed)?;

        let command_buffer = create_command_buffer(&self.context.queue)?;
        let encoder = &create_compute_encoder(&command_buffer)?;
        encoder.set_compute_pipeline_state(&pipeline);
        for (i, b) in [
            &stage1.buffer,
            &stage2.buffer,
            &weights_buffer,
            &self.buffers.tables_a,
            &self.buffers.e_in,
            &self.buffers.e_out,
            &self.buffers.partial_a,
        ]
        .into_iter()
        .enumerate()
        {
            encoder.set_buffer(i as u64, Some(b), 0);
        }
        set_inline_bytes(encoder, 7, &rv64_params);
        encoder.set_threadgroup_memory_length(0, tg_bytes);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: active_e_out as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: dispatch_threads as u64,
                height: 1,
                depth: 1,
            },
        );
        let final_in_a = encode_column_reductions(
            encoder,
            &self.reduction_pipeline,
            &self.buffers.partial_a,
            &self.buffers.partial_b,
            active_e_out,
            2,
            self.reduction_limits.thread_execution_width,
        )?;
        encoder.end_encoding();
        let command_buffer = commit_command_buffer(&self.context.queue, command_buffer);
        command_buffer.wait_until_completed();
        validate_completed_command(&command_buffer)?;

        let final_buffer = if final_in_a {
            &self.buffers.partial_a
        } else {
            &self.buffers.partial_b
        };
        // SAFETY: the validated reduction wrote two canonical fields (`q(1)`,
        // `q(inf)`) at the start of the selected partial buffer.
        let values = unsafe { slice::from_raw_parts(final_buffer.contents().cast::<Fp128>(), 2) };
        self.context
            .validate_inputs("stage1 outer fill round-0 message", values)?;
        self.compact_outer = Some(compact_guard);
        Ok(vec![
            values[0].into_jolt_field::<AkitaField>() + q_one_tail,
            values[1].into_jolt_field::<AkitaField>() + q_inf_tail,
        ])
    }
}

const _: () = assert!(size_of::<OuterRv64TableParams>() == 96);
const _: () = assert!(size_of::<Stage1FusedSumParams>() == 20);

#[cfg(test)]
mod tests {
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};
    use metal::MTLCommandBufferStatus;

    use super::super::tests::{bind_factor_tables, dense_direct_message, poison_buffer, Rng};
    use super::super::ProductTablesPool;
    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;

    fn bind_gruen(
        g: &mut GruenSplitEqPolynomial<AkitaField>,
        r: AkitaField,
    ) -> Result<(), MetalError> {
        g.round_mut().ok_or(MetalError::EmptyInput)?.bind(r);
        Ok(())
    }

    fn populated_columns(
        context: &SolinasMetal,
        cycles: usize,
    ) -> Result<(Stage1Columns, Stage2Columns), MetalError> {
        let mut s1 = context.prefault_columns(cycles)?;
        let mut s2 = context.prefault_columns(cycles)?;
        for (i, (r1, r2)) in s1
            .rows_mut()?
            .iter_mut()
            .zip(s2.rows_mut()?.iter_mut())
            .enumerate()
        {
            let v = (i as u64) + 1;
            *r1 = [v; STAGE1_COLUMN_WORDS];
            *r2 = [v, v, v, v, 0, STAGE2_LEFT_OPERAND_IS_INPUT | STAGE2_BRANCH];
        }
        Ok((s1, s2))
    }

    fn populate_stage1_columns(
        context: &SolinasMetal,
        cycles: usize,
        prefix_cycles: usize,
        bool_lanes: usize,
    ) -> Result<(Stage1Columns, Stage2Columns), MetalError> {
        let (mut s1, mut s2) = (
            context.prefault_columns(cycles)?,
            context.prefault_columns(cycles)?,
        );
        let suf_s1: Stage1ColumnRow = [
            (0x44 << 32) | 0x40,
            (0x104 << 32) | 0x100,
            0x7777,
            0x2000,
            0x5555_6666_7777_8888,
            0,
            0x1111_2222_3333_4444,
            0,
            0,
        ];
        let suf_s2: Stage2ColumnRow = [
            0x0000_0001_0000_0003,
            0x9999_0000_1111_2222,
            0x0000_0002_0000_0005,
            0xaaaa_bbbb_cccc_dddd,
            0x1234,
            STAGE2_RIGHT_INPUT_NEGATIVE
                | STAGE2_LEFT_OPERAND_IS_INPUT
                | STAGE1_IMMEDIATE_NEGATIVE
                | STAGE1_SHOULD_BRANCH
                | (1u64 << STAGE1_CIRCUIT_FLAG_SHIFT),
        ];
        for (c, (r1, r2)) in s1
            .rows_mut()?
            .iter_mut()
            .zip(s2.rows_mut()?.iter_mut())
            .enumerate()
        {
            if c >= prefix_cycles {
                (*r1, *r2) = (suf_s1, suf_s2);
                continue;
            }
            let x = (c as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(1);
            let y = (c as u64)
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                .wrapping_add(3);
            let mut flags = ((c as u64) & 7) << 10
                | if c % 2 == 1 {
                    STAGE2_RIGHT_INPUT_NEGATIVE
                } else {
                    0
                }
                | if c % 3 == 0 {
                    STAGE2_LEFT_OPERAND_IS_INPUT
                } else {
                    0
                }
                | if c % 5 == 0 {
                    STAGE1_IMMEDIATE_NEGATIVE
                } else {
                    0
                };
            if bool_lanes > 3 {
                flags |= ((x ^ (x >> 17)) & ((1u64 << (bool_lanes - 3)) - 1))
                    << STAGE1_CIRCUIT_FLAG_SHIFT;
            }
            *r1 = [
                ((x & 0xffff_ffff) << 32) | ((y & 0xffff_ffff) ^ 0x1234),
                (((x >> 32) & 0xffff_ffff) << 32) | ((y >> 32) & 0xffff_ffff),
                if c % 7 == 0 { 0 } else { x ^ y },
                if c % 4 == 0 { 0 } else { x.rotate_left(7) },
                if c % 6 == 0 { 0 } else { y.rotate_right(11) },
                if c % 5 == 1 { 0 } else { x.wrapping_add(y) },
                y ^ 0xdead_beef,
                if c % 8 == 0 { 0 } else { x },
                if c % 9 == 0 { 0 } else { y },
            ];
            *r2 = [
                if c % 11 == 0 { 0 } else { x },
                if c % 13 == 0 { 0 } else { y },
                if c % 7 == 2 { 0 } else { x.rotate_left(19) },
                y.wrapping_mul(3),
                if c % 10 == 0 { 0 } else { x >> 13 },
                flags,
            ];
        }
        Ok((s1, s2))
    }

    fn reference_stage1_uniskip_sums(
        stage1: &[Stage1ColumnRow],
        stage2: &[Stage2ColumnRow],
        e_out: &[AkitaField],
        e_in: &[AkitaField],
    ) -> Vec<AkitaField> {
        const EXT: [[i64; 10]; UNISKIP_NODES] = [
            [
                2002, -15_015, 51_480, -105_105, 140_140, -126_126, 76_440, -30_030, 6930, -715,
            ],
            [
                715, -5148, 17160, -34320, 45045, -40040, 24024, -9360, 2145, -220,
            ],
            [
                220, -1485, 4752, -9240, 11880, -10395, 6160, -2376, 540, -55,
            ],
            [55, -330, 990, -1848, 2310, -1980, 1155, -440, 99, -10],
            [10, -45, 120, -210, 252, -210, 120, -45, 10, -1],
            [-1, 10, -45, 120, -210, 252, -210, 120, -45, 10],
            [-10, 99, -440, 1155, -1980, 2310, -1848, 990, -330, 55],
            [
                -55, 540, -2376, 6160, -10395, 11880, -9240, 4752, -1485, 220,
            ],
            [
                -220, 2145, -9360, 24024, -40040, 45045, -34320, 17160, -5148, 715,
            ],
        ];
        let f = AkitaField::from_u64;
        let fi = |v: i64| {
            if v < 0 {
                -f(v.unsigned_abs())
            } else {
                f(v.unsigned_abs())
            }
        };
        let two_pow_64 = AkitaField::from_u128(1u128 << 64);
        let pairs_per_block = e_in.len() / 2;
        let mut totals = vec![AkitaField::zero(); UNISKIP_NODES];
        for (cycle, (s1, s2)) in stage1.iter().zip(stage2).enumerate() {
            let (pc, next_pc) = (f(s1[0] & 0xffff_ffff), f(s1[0] >> 32));
            let (upc, next_upc) = (f(s1[1] & 0xffff_ffff), f(s1[1] >> 32));
            let [_, _, imm, ram_addr, rs1, rs2, rd_wr, ram_rd, ram_wr] = s1.map(f);
            let (left_in, lookup_out, right_mag) = (f(s2[0]), f(s2[1]), f(s2[2]));
            let right_op = AkitaField::from_u128(u128::from(s2[3]) | (u128::from(s2[4]) << 64));
            let flags = s2[5];
            let left_op = if (flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0 {
                left_in
            } else {
                AkitaField::zero()
            };
            let right_neg = (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0;
            let signed_imm = if ((flags >> 9) & 1) != 0 { -imm } else { imm };
            let signed_right = if right_neg { -right_mag } else { right_mag };
            let prod_mag = AkitaField::from_u128(u128::from(s2[0]) * u128::from(s2[2]));
            let signed_prod = if right_neg { -prod_mag } else { prod_mag };
            let bools = ((flags >> 10) & 7) | ((flags >> 16) << 3);
            let b = |k: u32| ((bools >> k) & 1) as i64;
            let (should_br, next_virt, next_first) = (b(0), b(1), b(2));
            let (add, sub, mul, load, store, jump, wr_lkp, virt) =
                (b(3), b(4), b(5), b(6), b(7), b(8), b(9), b(10));
            let (assert_f, no_upd, advice, comp, is_last) = (b(11), b(12), b(13), b(14), b(16));
            let outer = e_out[cycle / pairs_per_block];
            let pair = cycle & (pairs_per_block - 1);
            let (w_even, w_odd) = (outer * e_in[2 * pair], outer * e_in[2 * pair + 1]);
            for (node, c) in EXT.iter().enumerate() {
                let az1 = fi(c[0]
                    + load * (-c[0] + c[1] + c[2])
                    + store * (-c[0] + c[3])
                    + (add + sub + mul) * (c[4] - c[5])
                    + c[5]
                    + assert_f * c[6]
                    + jump * c[7]
                    + (virt - is_last) * c[8]
                    + (next_virt - next_first) * c[9]);
                let bz1 = ram_addr * fi(c[0])
                    + ram_rd * fi(c[1] + c[2])
                    + ram_wr * fi(-c[1] - c[3])
                    + rd_wr * fi(-c[2])
                    + rs2 * fi(c[3])
                    + left_op * fi(c[4] + c[5])
                    + left_in * fi(-c[5])
                    + lookup_out * fi(c[6] - c[7])
                    + next_upc * fi(c[7])
                    + (next_pc - pc) * fi(c[8])
                    + fi(-c[6] - c[8] + c[9] - no_upd * c[9]);
                let az2 = fi(c[4]
                    + c[8]
                    + (load + store) * c[0]
                    + add * (c[1] - c[4])
                    + sub * (c[2] - c[4])
                    + mul * (c[3] - c[4])
                    - advice * c[4]
                    + wr_lkp * c[5]
                    + jump * (c[6] - c[8])
                    + should_br * (c[7] - c[8]));
                let bz2 = (ram_addr - rs1) * fi(c[0])
                    + signed_imm * fi(-c[0] - c[7])
                    + lookup_out * fi(c[0] - c[5])
                    + left_in * fi(-c[1] - c[2])
                    + signed_right * fi(-c[1] + c[2] - c[4])
                    + rd_wr * fi(c[5] + c[6])
                    + upc * fi(-c[6] - c[7] - c[8])
                    + next_upc * fi(c[7] + c[8])
                    + right_op * fi(c[1] + c[2] + c[3] + c[4])
                    + signed_prod * fi(-c[3])
                    + two_pow_64 * fi(-c[2])
                    + fi(-4 * (c[6] + c[8]) + comp * 2 * (c[6] + c[8]) + no_upd * 4 * c[8]);
                totals[node] += w_even * (az1 * bz1) + w_odd * (az2 * bz2);
            }
        }
        totals
    }

    fn default_stage2_sources() -> (ColumnSource, ColumnSource) {
        let p_minus_1 = -AkitaField::one();
        (
            ColumnSource::ProductRemainder([
                p_minus_1,
                AkitaField::from_u64(13),
                AkitaField::from_u64(31),
                AkitaField::one(),
            ]),
            ColumnSource::ClaimReduction([
                AkitaField::from_u64(5),
                p_minus_1,
                AkitaField::from_u64(19),
                AkitaField::from_u64(23),
                AkitaField::one(),
                AkitaField::from_u64(41),
            ]),
        )
    }

    fn attach_stage2_pair_seqs(
        context: &SolinasMetal,
        cols: &Arc<Stage2Columns>,
        (pr_pf, icr_pf): (
            Option<PrefaultedProductTables>,
            Option<PrefaultedProductTables>,
        ),
        (pr_src, icr_src): (ColumnSource, ColumnSource),
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(Arc<Stage2ColumnPair>, ProductSequence, ProductSequence), MetalError> {
        let pair = Stage2ColumnPair::new(Arc::clone(cols));
        let pr_guard = pair
            .register_pr(cols.cycles())
            .ok_or(MetalError::EmptyInput)?;
        let icr_guard = pair
            .register_icr(cols.cycles())
            .ok_or(MetalError::EmptyInput)?;
        let mut pr = context.prepare_column_product_sequence(
            pr_pf,
            cols,
            pr_src,
            e_in,
            e_out,
            ProductSequenceConfig::default(),
        )?;
        let mut icr = context.prepare_column_product_sequence(
            icr_pf,
            cols,
            icr_src,
            e_in,
            e_out,
            ProductSequenceConfig::default(),
        )?;
        pr.attach_stage2_pair(pr_guard, pr_src, e_in, e_out)?;
        icr.attach_stage2_pair(icr_guard, icr_src, e_in, e_out)?;
        Ok((pair, pr, icr))
    }

    #[test]
    fn stage1_uniskip_sums_grouped_matches_reference_and_enforces_limits() -> Result<(), MetalError>
    {
        let context = SolinasMetal::for_akita()?;
        let mut rng = Rng(0x51a7_e100_c100_79b9);
        let all_bools = (1u64 << 17) - 1;
        let pack = |bools: u64, pol: usize| -> u64 {
            ((bools & 7) << 10)
                | ((bools >> 3) << 16)
                | if (pol & 1) != 0 {
                    STAGE2_RIGHT_INPUT_NEGATIVE
                } else {
                    0
                }
                | if (pol & 2) != 0 { 1 << 9 } else { 0 }
                | if (pol & 4) != 0 {
                    STAGE2_LEFT_OPERAND_IS_INPUT
                } else {
                    0
                }
        };
        for (cycles, ppb, chunk, active, max_sat) in [
            (4usize, 2usize, 4usize, 4usize, false),
            (256, 64, 128, 256, false),
            (4096, 2048, 2048, 2500, false),
            (8192, 2048, 2048, 8192, true),
        ] {
            let (mut s1, mut s2) = (
                context.prefault_columns(cycles)?,
                context.prefault_columns(cycles)?,
            );
            for (i, (r1, r2)) in s1
                .rows_mut()?
                .iter_mut()
                .zip(s2.rows_mut()?.iter_mut())
                .enumerate()
            {
                if max_sat {
                    *r1 = [u64::MAX; STAGE1_COLUMN_WORDS];
                    *r2 = [
                        u64::MAX,
                        u64::MAX,
                        u64::MAX,
                        u64::MAX,
                        u64::MAX,
                        pack(
                            if i % 3 == 0 {
                                all_bools
                            } else {
                                (i as u64 * 0x1_0305) & all_bools
                            },
                            i & 7,
                        ),
                    ];
                } else {
                    *r1 = std::array::from_fn(|_| rng.next_u64());
                    *r2 = [
                        rng.next_u64(),
                        rng.next_u64(),
                        rng.next_u64(),
                        rng.next_u64(),
                        rng.next_u64(),
                        pack(rng.next_u64() & all_bools, rng.next_u64() as usize),
                    ];
                }
            }
            let make_w = |rng: &mut Rng, len: usize| -> Vec<_> {
                (0..len)
                    .map(|_| {
                        if max_sat {
                            -AkitaField::one()
                        } else {
                            rng.next_field()
                        }
                    })
                    .collect()
            };
            let (e_out, e_cycle) = (make_w(&mut rng, cycles / ppb), make_w(&mut rng, ppb));
            let stream = if max_sat {
                -AkitaField::one()
            } else {
                rng.next_field()
            };
            let e_in: Vec<_> = e_cycle
                .iter()
                .flat_map(|&w| [w * (AkitaField::one() - stream), w * stream])
                .collect();
            let expected = reference_stage1_uniskip_sums(
                &s1.rows()[..active],
                &s2.rows()[..active],
                &e_out,
                &e_in,
            );
            let mut start = 0usize;
            let actual = context.stage1_uniskip_sums_grouped(
                &s1,
                &s2,
                &e_out,
                &e_cycle,
                stream,
                chunk,
                || {
                    (start < active).then(|| {
                        let end = (start + chunk).min(active);
                        let r = start..end;
                        start = end;
                        r
                    })
                },
                || 12,
            )?;
            assert_eq!(actual, expected);
        }

        let (cycles, ppb) = (2048usize, 1024usize);
        let (s1, s2) = (
            context.prefault_columns(cycles)?,
            context.prefault_columns(cycles)?,
        );
        let (e_out, e_cycle) = (vec![AkitaField::one(); 2], vec![AkitaField::one(); ppb]);
        let over = (context.device.max_buffer_length() as usize
            / (UNISKIP_NODES * size_of::<Fp128>()))
            + 1;
        assert!(matches!(
            context.stage1_uniskip_sums_grouped(
                &s1,
                &s2,
                &e_out,
                &e_cycle,
                AkitaField::from_u64(5),
                over.saturating_mul(ppb),
                || None,
                || 1
            ),
            Err(MetalError::BufferTooLong { .. })
        ));
        let mut yielded = false;
        assert!(matches!(
            context.stage1_uniskip_sums_grouped(
                &s1,
                &s2,
                &e_out,
                &e_cycle,
                AkitaField::from_u64(5),
                ppb,
                || (!yielded).then(|| {
                    yielded = true;
                    1..1 + ppb
                }),
                || 1
            ),
            Err(MetalError::SpartanOuterUniskipShape { .. })
        ));
        Ok(())
    }

    #[test]
    fn column_passes_reject_pending_fill_and_failed_commands() -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;

        let mut s2_pending: Stage2Columns = context.prefault_columns(1)?;
        let _ = s2_pending.rows_mut()?;
        let fill = context.start_zero_fill(&s2_pending.buffer)?;
        fill.wait_until_completed();
        validate_completed_command(&fill)?;
        s2_pending.fill = PendingFill::new(fill);
        let w1 = [AkitaField::one()];
        assert!(matches!(
            context.stage2_uniskip_sums(&s2_pending, &w1, &w1),
            Err(MetalError::ProductSequenceStorageLength { .. })
        ));
        assert!(matches!(
            context.stage2_opening_sums(&s2_pending, &w1, &w1, (16, 17)),
            Err(MetalError::ProductSequenceStorageLength { .. })
        ));

        {
            let fail = FailNextCommitGuard::fail_at(&context, 1);
            let mut cols = context.prefault_columns::<STAGE2_COLUMN_WORDS>(256)?;
            assert!(matches!(cols.rows_mut(), Err(MetalError::CommandFailed(_))));
            assert_eq!(fail.injected_count(), 1);
        }

        let cycles = 1usize << 11;
        let (stage1, stage2) = populated_columns(&context, cycles)?;
        let e_high: Vec<_> = (0..32).map(|i| AkitaField::from_u64(i + 7)).collect();
        let e_low: Vec<_> = (0..64).map(|i| AkitaField::from_u64(i + 11)).collect();
        {
            let fail = FailNextCommitGuard::fail_at(&context, 1);
            assert!(matches!(
                context.stage2_uniskip_sums(&stage2, &e_high, &e_low),
                Err(MetalError::CommandFailed(_))
            ));
            assert_eq!(fail.injected_count(), 1);
        }
        {
            let fail = FailNextCommitGuard::fail_at(&context, 1);
            let mut chunk = 0usize;
            assert!(matches!(
                context.stage1_uniskip_sums_grouped(
                    &stage1,
                    &stage2,
                    &e_high,
                    &e_low,
                    AkitaField::from_u64(9),
                    cycles / 2,
                    || {
                        let s = chunk * (cycles / 2);
                        chunk += 1;
                        (s < cycles).then_some(s..s + cycles / 2)
                    },
                    || 12
                ),
                Err(MetalError::CommandFailed(_))
            ));
            assert_eq!((fail.injected_count(), fail.drained_on_drop()), (1, 1));
        }

        let mut outer = context.prepare_prefaulted_product_sequence_in_place(
            None,
            2 * cycles,
            2,
            &e_high,
            &e_low,
            ProductSequenceConfig::default(),
            |_| Ok::<(), MetalError>(()),
        )??;
        let mut weights = vec![AkitaField::zero(); 4 * (STAGE1_WORD_LANES + 5)];
        weights[2] = AkitaField::one();
        let fail = FailNextCommitGuard::fail_at(&context, 1);
        assert!(matches!(
            outer.fill_outer_tables(&stage1, &stage2, &weights, 4, cycles, (&e_high, &e_low)),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
        Ok(())
    }

    #[test]
    fn stage2_uniskip_and_opening_sums_match_reference_with_constant_suffix(
    ) -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let (write_bit, virt_bit, high_scale) = (18u32, 21u32, AkitaField::from_u128(1u128 << 64));
        for (log_h, log_l, prefix) in [
            (2usize, 2usize, 0usize),
            (2, 2, 7),
            (5, 6, 1),
            (5, 6, 1303),
            (5, 6, 2048),
        ] {
            let (nh, nl) = (1usize << log_h, 1usize << log_l);
            let mut stage2 = context.prefault_columns::<STAGE2_COLUMN_WORDS>(nh * nl)?;
            let tail: Stage2ColumnRow = [
                0xdead_beef_cafe_1234,
                0x1234_5678_9abc_def0,
                0x9999_8888_7777_6666,
                0x0000_1111_2222_3333,
                0x4444_5555_6666_7777,
                STAGE2_IS_NOOP
                    | STAGE2_NEXT_IS_NOOP
                    | STAGE2_RIGHT_INPUT_NEGATIVE
                    | STAGE2_LEFT_OPERAND_IS_INPUT
                    | (1u64 << write_bit),
            ];
            for (c, row) in stage2.rows_mut()?.iter_mut().enumerate() {
                if c >= prefix {
                    *row = tail;
                    continue;
                }
                let flags = [
                    (2, 1, STAGE2_RIGHT_INPUT_NEGATIVE),
                    (3, 0, STAGE2_LEFT_OPERAND_IS_INPUT),
                    (5, 0, STAGE2_BRANCH),
                    (7, 0, STAGE2_IS_NOOP),
                    (11, 0, STAGE2_NEXT_IS_NOOP),
                    (13, 0, STAGE2_NOOP_STEP_UP),
                    (17, 0, STAGE2_NOOP_STEP_DOWN),
                    (19, 0, 1u64 << write_bit),
                    (23, 0, 1u64 << virt_bit),
                ]
                .into_iter()
                .fold(0u64, |f, (d, r, b)| if c % d == r { f | b } else { f });
                *row = [
                    if c % 4 == 0 {
                        0
                    } else {
                        (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1000_0001
                    },
                    if c % 6 == 0 {
                        0
                    } else {
                        (c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x2000_0003
                    },
                    if c % 8 == 0 {
                        0
                    } else {
                        (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0x3000_0005
                    },
                    (c as u64).wrapping_mul(0x517c_c1b7_2722_0a95),
                    (c as u64).wrapping_mul(0x2545_f491_4f6c_dd1d),
                    flags,
                ];
            }
            stage2.set_prefix_cycles(prefix);
            let e_high: Vec<_> = (0..nh)
                .map(|i| AkitaField::from_u64((i as u64) * 37 + 13))
                .collect();
            let e_low: Vec<_> = (0..nl)
                .map(|i| AkitaField::from_u64((i as u64) * 53 + 29))
                .collect();
            let rows = stage2.rows();
            let mut ref_u = vec![AkitaField::default(); STAGE2_UNISKIP_SUM_LANES];
            let mut ref_o = vec![AkitaField::default(); STAGE2_OPENING_SUM_LANES];
            for (h, &eh) in e_high.iter().enumerate() {
                let mut ua = vec![LaneSum::default(); STAGE2_UNISKIP_SUM_LANES];
                let mut oa = vec![LaneSum::default(); STAGE2_OPENING_SUM_LANES];
                for (l, &el) in e_low.iter().enumerate() {
                    stage2_uniskip_lanes(&mut ua, el, &rows[h * nl + l]);
                    stage2_opening_lanes(&mut oa, el, &rows[h * nl + l], write_bit, virt_bit);
                }
                for (d, a) in ref_u.iter_mut().zip(ua) {
                    *d += eh * a.reduce();
                }
                for (d, a) in ref_o.iter_mut().zip(oa) {
                    *d += eh * a.reduce();
                }
            }
            let mut got_u = context.stage2_uniskip_sums(&stage2, &e_high, &e_low)?;
            for (lo, hi) in [(3, 4), (5, 6)] {
                let c = got_u[hi] * high_scale;
                got_u[lo] += c;
                got_u[hi] = AkitaField::default();
            }
            assert_eq!(got_u, ref_u);
            assert_eq!(
                context.stage2_opening_sums(&stage2, &e_high, &e_low, (write_bit, virt_bit))?,
                ref_o
            );
            let blocks =
                context.begin_stage2_opening_blocks(&stage2, &e_low, (write_bit, virt_bit))?;
            if prefix == nh * nl {
                assert_eq!(
                    blocks.finish(&stage2, &e_high, (write_bit, virt_bit))?,
                    ref_o
                );
            } else {
                drop(blocks);
            }
        }
        Ok(())
    }

    #[test]
    fn stage1_opening_blocks_match_reference_and_extremes() -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let (s1_sm, s2_sm) = populate_stage1_columns(&context, 16, 16, 19)?;
        assert!(matches!(
            context.begin_stage1_opening_blocks(
                Arc::new(s1_sm),
                Arc::new(s2_sm),
                vec![AkitaField::one(); 4],
                21,
                16
            ),
            Err(MetalError::InputTooLong(21))
        ));
        for (log_h, log_l, prefix, bools, extreme) in [
            (2usize, 2usize, 0usize, 19usize, false),
            (4, 5, 211, 19, false),
            (5, 6, 2048, 20, false),
            (2, 8, 1024, 19, true),
        ] {
            let (nh, nl) = (1usize << log_h, 1usize << log_l);
            let (mut s1, mut s2) = populate_stage1_columns(&context, nh * nl, prefix, bools)?;
            if extreme {
                let flags = STAGE2_RIGHT_INPUT_NEGATIVE
                    | STAGE2_LEFT_OPERAND_IS_INPUT
                    | STAGE1_IMMEDIATE_NEGATIVE
                    | (7u64 << 10)
                    | (((1u64 << (bools - 3)) - 1) << STAGE1_CIRCUIT_FLAG_SHIFT);
                s1.rows_mut()?.fill([u64::MAX; STAGE1_COLUMN_WORDS]);
                s2.rows_mut()?
                    .fill([u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, flags]);
            }
            let mk = |n, m, a| {
                (0..n)
                    .map(|i| {
                        if extreme {
                            -AkitaField::one()
                        } else {
                            AkitaField::from_u64(i as u64 * m + a)
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let (e_high, e_low) = (mk(nh, 37, 13), mk(nl, 53, 29));
            let lanes = STAGE1_WORD_LANES + bools;
            let mut expected = vec![AkitaField::zero(); lanes];
            for (h, &eh) in e_high.iter().enumerate() {
                let mut acc = vec![LaneSum::default(); lanes];
                for (l, &el) in e_low.iter().enumerate() {
                    stage1_lanes(
                        &mut acc,
                        el,
                        &s1.rows()[h * nl + l],
                        &s2.rows()[h * nl + l],
                        bools,
                    );
                }
                for (s, a) in expected.iter_mut().zip(acc) {
                    *s += eh * a.reduce();
                }
            }
            let (s1, s2) = (Arc::new(s1), Arc::new(s2));
            let mut got = context
                .begin_stage1_opening_blocks(
                    Arc::clone(&s1),
                    Arc::clone(&s2),
                    e_low.clone(),
                    bools,
                    prefix,
                )?
                .finish(&e_high)?;
            let hi = got[17];
            got[2] += hi * AkitaField::from_u128(1 << 64);
            got[17] = AkitaField::zero();
            assert_eq!(got, expected);
            drop(context.begin_stage1_opening_blocks(s1, s2, e_low, bools, prefix)?);
        }
        Ok(())
    }

    #[test]
    fn stage2_fused_and_standalone_sequences_cover_suffix_extremes_poison_and_abort(
    ) -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let (zero, one, p_minus_1) = (AkitaField::zero(), AkitaField::one(), -AkitaField::one());
        let pr_source = ColumnSource::ProductRemainder([
            p_minus_1,
            AkitaField::from_u64(17),
            AkitaField::from_u64(29),
            AkitaField::from_u64(43),
        ]);
        let icr_source = ColumnSource::ClaimReduction([
            p_minus_1,
            AkitaField::from_u64(11),
            AkitaField::from_u64(23),
            AkitaField::from_u64(37),
            p_minus_1,
            AkitaField::from_u64(53),
        ]);
        let (pr_pool, icr_pool) = (ProductTablesPool::default(), ProductTablesPool::default());
        let ref_msg = |tables: &[Vec<AkitaField>], e_in: &[AkitaField], e_out: &[AkitaField]| {
            let flat: Vec<_> = tables.iter().flatten().copied().collect();
            dense_direct_message(&flat, tables.len(), tables[0].len(), e_in, e_out)
        };
        let make_w = |len: usize, seed: u64| -> Vec<_> {
            (0..len)
                .map(|i| match (i as u64 + seed) % 4 {
                    0 => zero,
                    1 => one,
                    2 => p_minus_1,
                    _ => AkitaField::from_u64(23 + 41 * i as u64 + seed),
                })
                .collect()
        };
        let challenges = [
            zero,
            one,
            p_minus_1,
            AkitaField::from_u64(101),
            AkitaField::from_u64(313),
        ];
        for (log_t, prefix, poison_pool, abort_after_r0, wide_conc) in [
            (2usize, 0usize, false, false, false),
            (2, 1, false, false, false),
            (2, 4, false, false, false),
            (8, 137, false, true, false),
            (10, 613, true, false, false),
            (18, 190_000, false, false, true),
        ] {
            let cycles = 1usize << log_t;
            let mut cols = context.prefault_columns::<STAGE2_COLUMN_WORDS>(cycles)?;
            let suf: Stage2ColumnRow = [
                u64::MAX - 3,
                0x1234_5678_9abc_def0,
                u64::MAX - 9,
                0xdead_beef_cafe_babe,
                7,
                STAGE2_LEFT_OPERAND_IS_INPUT | STAGE2_BRANCH | STAGE2_NOOP_STEP_UP,
            ];
            for (c, row) in cols.rows_mut()?.iter_mut().enumerate() {
                if c >= prefix {
                    *row = suf;
                    continue;
                }
                let flags = if c % 4 < 2 {
                    STAGE2_LEFT_OPERAND_IS_INPUT
                } else {
                    0
                } | if c % 2 == 0 {
                    STAGE2_RIGHT_INPUT_NEGATIVE
                } else {
                    0
                } | if c % 3 == 0 { STAGE2_BRANCH } else { 0 }
                    | if c % 5 == 0 { STAGE2_NOOP_STEP_UP } else { 0 }
                    | if c % 7 == 0 { STAGE2_NOOP_STEP_DOWN } else { 0 };
                let c4 = if c % 9 == 0 { u64::MAX } else { 0 };
                *row = match c % 4 {
                    0 => [
                        u64::MAX,
                        u64::MAX - 1,
                        u64::MAX - 2,
                        u64::MAX - 3,
                        c4,
                        flags,
                    ],
                    1 => [0, 1, u64::MAX - 1, 2, c4, flags],
                    2 => [
                        0x8000_0000_0000_0000u64.wrapping_add(c as u64),
                        u64::MAX ^ (c as u64),
                        1,
                        u64::MAX - c as u64,
                        c4,
                        flags,
                    ],
                    _ => [
                        (c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                        (c as u64).wrapping_mul(0x517c_c1b7_2722_0a95),
                        (c as u64).wrapping_mul(0x2545_f491_4f6c_dd1d),
                        (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb),
                        c4,
                        flags,
                    ],
                };
            }
            cols.set_prefix_cycles(prefix);
            let cols = Arc::new(cols);
            let mut cur_pr = vec![Vec::with_capacity(cycles), Vec::with_capacity(cycles)];
            let mut cur_icr = vec![Vec::with_capacity(cycles)];
            for &row in cols.rows() {
                let p = pr_source.eval_row(row);
                cur_pr[0].push(p[0]);
                cur_pr[1].push(p[1]);
                cur_icr[0].push(icr_source.eval_row(row)[0]);
            }
            let tau: Vec<_> = (0..log_t as u64)
                .map(|i| match i % 4 {
                    0 => zero,
                    1 => one,
                    2 => p_minus_1,
                    _ => AkitaField::from_u64(131 + 29 * i),
                })
                .collect();
            let mut g = GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh);
            let (e_in0, e_out0) = if wide_conc {
                (make_w(512, 1), make_w((cycles / 2) / 512, 2))
            } else {
                (g.e_in_current().to_vec(), g.e_out_current().to_vec())
            };
            let (pr_pre, icr_pre) = if poison_pool {
                let mut p = context.prefault_pooled_product_tables(&pr_pool, 2, cycles / 2)?;
                let mut q = context.prefault_pooled_product_tables(&icr_pool, 1, cycles / 2)?;
                p.fill.wait_and_validate()?;
                q.fill.wait_and_validate()?;
                for b in [&p.tables_a, &p.tables_b, &q.tables_a, &q.tables_b] {
                    poison_buffer(b);
                }
                (Some(p), Some(q))
            } else {
                (None, None)
            };
            let (pair, mut pr, mut icr) = attach_stage2_pair_seqs(
                &context,
                &cols,
                (pr_pre, icr_pre),
                (pr_source, icr_source),
                &e_in0,
                &e_out0,
            )?;
            let mut pr_ref = context.prepare_column_product_sequence(
                None,
                &cols,
                pr_source,
                &e_in0,
                &e_out0,
                ProductSequenceConfig::default(),
            )?;
            let mut icr_ref = context.prepare_column_product_sequence(
                None,
                &cols,
                icr_source,
                &e_in0,
                &e_out0,
                ProductSequenceConfig::default(),
            )?;
            let run_pair =
                |f1: &mut (dyn FnMut() -> Result<Vec<AkitaField>, MetalError> + Send),
                 f2: &mut dyn FnMut() -> Result<Vec<AkitaField>, MetalError>| {
                    if wide_conc {
                        std::thread::scope(|s| {
                            let h = s.spawn(f1);
                            let r2 = f2();
                            (
                                h.join().unwrap_or(Err(MetalError::CommandFailed(
                                    MTLCommandBufferStatus::Error,
                                ))),
                                r2,
                            )
                        })
                    } else {
                        (f1(), f2())
                    }
                };
            let (exp_pr0, exp_icr0) = (
                ref_msg(&cur_pr, &e_in0, &e_out0),
                ref_msg(&cur_icr, &e_in0, &e_out0),
            );
            let (r_pr0, r_icr0) = run_pair(&mut || pr.message(&e_in0, &e_out0), &mut || {
                icr.message(&e_in0, &e_out0)
            });
            assert_eq!((r_pr0?, r_icr0?), (exp_pr0.clone(), exp_icr0.clone()));
            assert_eq!(
                (
                    pr_ref.message(&e_in0, &e_out0)?,
                    icr_ref.message(&e_in0, &e_out0)?
                ),
                (exp_pr0, exp_icr0)
            );
            if abort_after_r0 {
                pair.abort();
            }
            let rounds = if wide_conc {
                3
            } else {
                log_t.saturating_sub(1).min(challenges.len())
            };
            for round in 0..rounds {
                let c = if wide_conc {
                    [p_minus_1, zero, one][round]
                } else {
                    challenges[round]
                };
                cur_pr = bind_factor_tables(&cur_pr, c);
                cur_icr = bind_factor_tables(&cur_icr, c);
                let (ei, eo) = if wide_conc {
                    (
                        make_w(512, 3 + 2 * round as u64),
                        make_w((cur_pr[0].len() / 2) / 512, 4 + 2 * round as u64),
                    )
                } else {
                    bind_gruen(&mut g, c)?;
                    (g.e_in_current().to_vec(), g.e_out_current().to_vec())
                };
                let (ep, ei_exp) = (ref_msg(&cur_pr, &ei, &eo), ref_msg(&cur_icr, &ei, &eo));
                let (mp, mi) = run_pair(&mut || pr.bind_and_message(c, &ei, &eo), &mut || {
                    icr.bind_and_message(c, &ei, &eo)
                });
                assert_eq!((mp?, mi?), (ep.clone(), ei_exp.clone()));
                assert_eq!(
                    (
                        pr_ref.bind_and_message(c, &ei, &eo)?,
                        icr_ref.bind_and_message(c, &ei, &eo)?
                    ),
                    (ep, ei_exp)
                );
            }
            if !wide_conc {
                let mut pr_t = vec![vec![zero; pr.current_elements()]; 2];
                pr.read_current_factor_tables(&mut pr_t)?;
                assert_eq!(pr_t, cur_pr);
                let mut icr_t = vec![vec![zero; icr.current_elements()]; 1];
                icr.read_current_factor_tables(&mut icr_t)?;
                assert_eq!(icr_t, cur_icr);
            }
            assert_eq!(
                pr.read_current_factor_prefixes()?,
                pr_ref.read_current_factor_prefixes()?
            );
            assert_eq!(
                icr.read_current_factor_prefixes()?,
                icr_ref.read_current_factor_prefixes()?
            );
        }
        Ok(())
    }

    #[test]
    fn stage2_pair_early_drop_drains_pending_fill_before_lease_release() -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let cycles = 1usize << 10;
        let mut cols = context.prefault_columns::<STAGE2_COLUMN_WORDS>(cycles)?;
        let _ = cols.rows_mut()?;
        let cols = Arc::new(cols);
        let tau: Vec<_> = (0..10).map(|i| AkitaField::from_u64(19 + 7 * i)).collect();
        let g0 = GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh);
        let sources = default_stage2_sources();
        let pool = ProductTablesPool::default();
        let pr_pf = context.prefault_pooled_product_tables(&pool, 2, cycles / 2)?;
        assert!(pr_pf.fill.is_some());
        let (pair, pr_seq, icr_seq) = attach_stage2_pair_seqs(
            &context,
            &cols,
            (
                Some(pr_pf),
                Some(context.prefault_product_tables(1, cycles / 2)?),
            ),
            sources,
            g0.e_in_current(),
            g0.e_out_current(),
        )?;
        drop(pr_seq);
        assert!(pool.is_populated());
        {
            let s = pair.lock_state_for_cleanup();
            assert!(s.aborted && s.pr.is_none() && !s.pending_fills[0].is_some());
        }
        drop(icr_seq);

        // Poisoned pair lock propagates panic on proof path while Drop still drains fills & returns lease.
        let pool2 = ProductTablesPool::default();
        let (pair2, mut pr2, icr2) = attach_stage2_pair_seqs(
            &context,
            &cols,
            (
                Some(context.prefault_pooled_product_tables(&pool2, 2, cycles / 2)?),
                Some(context.prefault_product_tables(1, cycles / 2)?),
            ),
            sources,
            g0.e_in_current(),
            g0.e_out_current(),
        )?;
        let p2 = Arc::clone(&pair2);
        assert!(std::thread::spawn(move || {
            let _g = p2.state.lock();
            std::panic::resume_unwind(Box::new("poison"));
        })
        .join()
        .is_err());
        let (ei, eo) = (g0.e_in_current().to_vec(), g0.e_out_current().to_vec());
        assert!(std::panic::catch_unwind(AssertUnwindSafe(move || {
            let _ = pr2.message(&ei, &eo);
        }))
        .is_err());
        assert!(pool2.is_populated());
        drop(icr2);
        let s2 = pair2.lock_state_for_cleanup();
        assert!(s2.aborted && !s2.pending_fills[0].is_some() && !s2.pending_fills[1].is_some());
        Ok(())
    }

    #[test]
    fn stage2_pair_poisoned_publish_unwinds_without_hanging() -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let cycles = 1usize << 8;
        let (_, raw_cols) = populated_columns(&context, cycles)?;
        let cols = Arc::new(raw_cols);
        let tau: Vec<_> = (0..8).map(|i| AkitaField::from_u64(23 + 11 * i)).collect();
        let g0 = GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh);
        let sources = default_stage2_sources();
        for kind in [
            Stage2RunningKind::R1,
            Stage2RunningKind::Dense(0),
            Stage2RunningKind::R0,
        ] {
            let pool = ProductTablesPool::default();
            let (pair, pr_seq, icr_seq) = attach_stage2_pair_seqs(
                &context,
                &cols,
                (
                    Some(context.prefault_pooled_product_tables(&pool, 2, cycles / 2)?),
                    Some(context.prefault_product_tables(1, cycles / 2)?),
                ),
                sources,
                g0.e_in_current(),
                g0.e_out_current(),
            )?;
            {
                let mut s = pair.lock_state();
                match kind {
                    Stage2RunningKind::R0 => s.r0 = Stage2RoundSlot::Running,
                    Stage2RunningKind::R1 => s.r1 = Stage2RoundSlot::Running,
                    Stage2RunningKind::Dense(r) => {
                        s.dense.resize_with(r + 1, || Stage2RoundSlot::Empty);
                        s.dense[r] = Stage2RoundSlot::Running;
                    }
                }
            }
            let pp = Arc::clone(&pair);
            assert!(std::thread::spawn(move || {
                let _g = pp.state.lock();
                std::panic::resume_unwind(Box::new("poison"));
            })
            .join()
            .is_err());
            let (tx, rx) = mpsc::channel();
            let pw = Arc::clone(&pair);
            let worker = std::thread::spawn(move || {
                let res = std::panic::catch_unwind(AssertUnwindSafe(move || {
                    let g = Stage2RunningGuard::new(&pw, kind);
                    g.complete(|s| match kind {
                        Stage2RunningKind::R0 => s.r0 = Stage2RoundSlot::Ready(None),
                        Stage2RunningKind::R1 => s.r1 = Stage2RoundSlot::Ready(None),
                        Stage2RunningKind::Dense(r) => s.dense[r] = Stage2RoundSlot::Ready(None),
                    });
                    drop(pr_seq);
                }));
                let _ = tx.send(res.is_err());
            });
            let received = rx.recv_timeout(Duration::from_secs(2));
            if let Ok(panicked) = received {
                assert!(worker.join().is_ok() && panicked);
            } else {
                let mut s = pair.lock_state_for_cleanup();
                (s.aborted, s.r0, s.r1) = (
                    true,
                    Stage2RoundSlot::Ready(None),
                    Stage2RoundSlot::Ready(None),
                );
                for slot in &mut s.dense {
                    *slot = Stage2RoundSlot::Ready(None);
                }
                pair.cvar.notify_all();
                drop(s);
                let _ = worker.join();
            }
            drop(icr_seq);
            assert!(
                received.is_ok(),
                "poisoned publish left slot Running and hung Stage2PairGuard::drop"
            );
            assert!(pool.is_populated());
            let s = pair.lock_state_for_cleanup();
            assert!(s.aborted && !s.pending_fills[0].is_some() && !s.pending_fills[1].is_some());
            assert!(match kind {
                Stage2RunningKind::R0 => matches!(s.r0, Stage2RoundSlot::Ready(None)),
                Stage2RunningKind::R1 => matches!(s.r1, Stage2RoundSlot::Ready(None)),
                Stage2RunningKind::Dense(r) =>
                    matches!(s.dense.get(r), Some(Stage2RoundSlot::Ready(None))),
            });
        }
        Ok(())
    }

    #[test]
    fn stage2_pair_mismatch_sequential_order_and_asymmetric_drop_do_not_deadlock(
    ) -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let (_, raw_cols) = populated_columns(&context, 256)?;
        let cols = Arc::new(raw_cols);
        let tau: Vec<_> = (0..8).map(|i| AkitaField::from_u64(41 + 13 * i)).collect();
        let sources = default_stage2_sources();

        {
            let g0 = GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh);
            let (pair, mut pr, mut icr) = attach_stage2_pair_seqs(
                &context,
                &cols,
                (None, None),
                sources,
                g0.e_in_current(),
                g0.e_out_current(),
            )?;
            let _ = (
                pr.message(g0.e_in_current(), g0.e_out_current())?,
                icr.message(g0.e_in_current(), g0.e_out_current())?,
            );
            let (c_pr, c_icr, c_r2) = (
                AkitaField::from_u64(5),
                AkitaField::from_u64(7),
                AkitaField::from_u64(11),
            );
            let (mut gp, mut gi) = (
                GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh),
                GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh),
            );
            bind_gruen(&mut gp, c_pr)?;
            bind_gruen(&mut gi, c_icr)?;
            let ((pei1, peo1), (iei1, ieo1)) = (
                (gp.e_in_current().to_vec(), gp.e_out_current().to_vec()),
                (gi.e_in_current().to_vec(), gi.e_out_current().to_vec()),
            );
            bind_gruen(&mut gp, c_r2)?;
            bind_gruen(&mut gi, c_r2)?;
            let ((pei2, peo2), (iei2, ieo2)) = (
                (gp.e_in_current().to_vec(), gp.e_out_current().to_vec()),
                (gi.e_in_current().to_vec(), gi.e_out_current().to_vec()),
            );
            let (tx, rx) = mpsc::channel();
            let cleanup = Arc::clone(&pair);
            let worker = std::thread::spawn(move || {
                let out = std::thread::scope(|s| {
                    let h = s.spawn(|| -> Result<(), MetalError> {
                        let _ = pr.bind_and_message(c_pr, &pei1, &peo1)?;
                        let _ = pr.bind_and_message(c_r2, &pei2, &peo2)?;
                        Ok(())
                    });
                    let _ = icr.bind_and_message(c_icr, &iei1, &ieo1)?;
                    let _ = icr.bind_and_message(c_r2, &iei2, &ieo2)?;
                    h.join().map_err(|_| MetalError::EmptyInput)??;
                    Ok::<(), MetalError>(())
                });
                let _ = tx.send(out);
            });
            match rx.recv_timeout(Duration::from_secs(30)) {
                Ok(out) => {
                    worker.join().map_err(|_| MetalError::EmptyInput)?;
                    out?;
                }
                Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {
                    cleanup.abort();
                    let _ = worker.join();
                    return Err(MetalError::EmptyInput);
                }
            }
        }

        for drop_pr in [false, true] {
            let mut g = GruenSplitEqPolynomial::new(&tau, BindingOrder::LowToHigh);
            let (ei0, eo0) = (g.e_in_current().to_vec(), g.e_out_current().to_vec());
            let (_pair, mut pr, mut icr) =
                attach_stage2_pair_seqs(&context, &cols, (None, None), sources, &ei0, &eo0)?;
            let mut icr_ref = context.prepare_column_product_sequence(
                None,
                &cols,
                sources.1,
                &ei0,
                &eo0,
                ProductSequenceConfig::default(),
            )?;
            let _ = pr.message(&ei0, &eo0)?;
            assert_eq!(icr.message(&ei0, &eo0)?, icr_ref.message(&ei0, &eo0)?);
            let c1 = AkitaField::from_u64(13);
            bind_gruen(&mut g, c1)?;
            let (ei1, eo1) = (g.e_in_current().to_vec(), g.e_out_current().to_vec());
            let _ = pr.bind_and_message(c1, &ei1, &eo1)?;
            assert_eq!(
                icr.bind_and_message(c1, &ei1, &eo1)?,
                icr_ref.bind_and_message(c1, &ei1, &eo1)?
            );
            if drop_pr {
                drop(pr);
            }
            let c2 = AkitaField::from_u64(29);
            bind_gruen(&mut g, c2)?;
            assert_eq!(
                icr.bind_and_message(c2, g.e_in_current(), g.e_out_current())?,
                icr_ref.bind_and_message(c2, g.e_in_current(), g.e_out_current())?
            );
        }
        Ok(())
    }

    #[test]
    fn stage2_fused_dispatch_limits_enforce_simd32_and_threadgroup_bounds() -> Result<(), MetalError>
    {
        let lim = |ew, max_tg| PipelineLimits {
            thread_execution_width: ew,
            max_total_threads_per_threadgroup: max_tg,
            static_threadgroup_memory_length: 0,
        };
        let ok = lim(32, 1024);
        assert!(matches!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE,
                lim(16, 1024),
                ok,
                256,
                128
            ),
            Err(MetalError::UnsupportedProductSequenceExecutionWidth {
                expected: 32,
                got: 16,
                ..
            })
        ));
        assert!(matches!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_DENSE_TRANSITION_PIPELINE,
                ok,
                lim(16, 1024),
                256,
                128
            ),
            Err(MetalError::UnsupportedProductSequenceExecutionWidth {
                pipeline: REDUCE_PIPELINE,
                ..
            })
        ));
        assert!(matches!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_COLUMN_TRANSITION_PIPELINE,
                lim(32, 16),
                ok,
                256,
                64
            ),
            Err(MetalError::InvalidThreadgroupWidth { maximum: 16, .. })
        ));
        assert!(matches!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_DENSE_TRANSITION_PIPELINE,
                ok,
                ok,
                48,
                512
            ),
            Err(MetalError::InvalidThreadgroupWidth { requested: 48, .. })
        ));
        assert_eq!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE,
                lim(32, 150),
                ok,
                256,
                512
            )?,
            128
        );
        assert_eq!(
            resolve_stage2_fused_dispatch_threads(
                STAGE2_FUSED_COLUMN_MESSAGE_PIPELINE,
                ok,
                ok,
                256,
                16
            )?,
            32
        );
        Ok(())
    }
}
