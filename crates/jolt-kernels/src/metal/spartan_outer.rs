use core::fmt::Display;
use std::any::Any;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{scope, Builder, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_field::signed::S128;
use jolt_field::Zero;
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_riscv::{CircuitFlagSet, CircuitFlags, InstructionFlags, JoltInstruction, JoltTraceRow};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::witnesses::{
    lookup_values, Imm, LeftInstructionInput, LeftLookupOperand, LookupOutput,
    NextIsFirstInSequence, NextIsVirtual, NextPc, NextUnexpandedPc, Pc, Product, RamAddress,
    RamReadValue, RamWriteValue, RdWriteValue, RightInstructionInput, RightLookupOperand, Rs1Value,
    Rs2Value, ShouldBranch, UnexpandedPc,
};
use jolt_witness::{JoltWitnessPlane, RandomAccessRows, WitnessError};
use metal::Buffer;
use rayon::prelude::*;

use super::instruction_claim_reduction::InstructionClaimReductionMetalConfig;
use super::instruction_input::InstructionInputMetalConfig;
use super::ram_read_write::wake_second_level;
use super::registers_read_write::{EarlyRegisterRows, RegistersReadWriteMetalConfig};
use super::solinas::{
    bind_column_pair_lease, instruction_input_dense_bytes, MetalError, PrefaultedProductTables,
    ProductSequence, ProductSequenceConfig, ProductTablesPool, SolinasMetal, SpareFieldBuffers,
    Stage1ColumnRow, Stage1Columns, Stage1OpeningBlocks, Stage2ColumnRow, Stage2Columns,
    STAGE1_CIRCUIT_FLAG_SHIFT, STAGE1_IMMEDIATE_NEGATIVE, STAGE1_LEADING_BOOL_LANES,
    STAGE1_NEXT_IS_FIRST_IN_SEQUENCE, STAGE1_NEXT_IS_VIRTUAL, STAGE1_SHOULD_BRANCH,
    STAGE1_WORD_LANES, STAGE2_BRANCH, STAGE2_IS_NOOP, STAGE2_LEFT_OPERAND_IS_INPUT,
    STAGE2_NEXT_IS_NOOP, STAGE2_NOOP_STEP_DOWN, STAGE2_NOOP_STEP_UP, STAGE2_RIGHT_INPUT_NEGATIVE,
};
use super::spartan_product::ProductRemainderMetalConfig;
use super::stage2_columns::SPARTAN_COLUMNS_SUPPORTED;
use super::{device_error, MetalBackend};
use crate::mem::drop_in_background_thread;
use crate::optimized::ram_read_write::EarlyRamValFinal;
#[cfg(not(feature = "field-inline"))]
use crate::optimized::spartan_outer::BlockPlan;
use crate::optimized::spartan_outer::{
    OffloadedOuterRemainder, OptimizedOuterRemainder, OptimizedOuterUniskip, OuterRowObserver,
    SpartanOuterRow,
};
use crate::optimized::support::run_in_background_pool;
use crate::uniskip::UniskipKernel;
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_field::Ring;
use jolt_poly::EqPolynomial;

const FACTORS: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OuterRemainderMetalConfig {
    /// Smallest trace, in cycles, whose rounds run on the GPU.
    pub trace_cutoff_elements: usize,
    /// Table length at which the rounds return to the CPU kernel.
    pub cutoff_elements: usize,
    pub dispatch: ProductSequenceConfig,
}

impl OuterRemainderMetalConfig {
    fn admits(&self, elements: usize) -> bool {
        elements >= 2 * self.trace_cutoff_elements && elements > 2 * self.cutoff_elements
    }
}

impl Default for OuterRemainderMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 16,
            cutoff_elements: 1 << 13,
            dispatch: ProductSequenceConfig::default(),
        }
    }
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal.context.prewarm_product_pipelines(FACTORS) {
        tracing::warn!(%error, "Metal outer remainder pipeline prewarm failed");
    }
    let slot = MetalOuterRemainder {
        context: Arc::clone(&metal.context),
        config: metal.config.spartan_outer_remainder,
        stage2: (
            metal.config.spartan_product_remainder,
            metal.config.instruction_claim_reduction,
        ),
        instruction_input: metal.config.instruction_input,
        registers_read_write: metal.config.registers_read_write,
        product_tables_pool: metal.product_tables_pool.clone(),
        aux_product_tables_pool: metal.aux_product_tables_pool.clone(),
        #[cfg(test)]
        wait_for_device_claim: false,
    };
    if let Ok(mut head_start) = metal.outer_head_start.lock() {
        *head_start = metal
            .trace_cycles
            .filter(|&cycles| slot.columns_admitted(cycles))
            .map(|cycles| {
                let columns = match PendingOuterColumns::mapped(
                    &metal.context,
                    &metal.outer_workspace,
                    cycles,
                ) {
                    Ok(columns) => Some(columns),
                    Err(error) if error.is_capacity_error() => None,
                    Err(error) => {
                        tracing::warn!(%error, "Metal stage-1 head-start column map failed");
                        None
                    }
                };
                HeadStart { cycles, columns }
            });
    }
    backend.spartan_outer_uniskip = Box::new(slot.clone());
    backend.spartan_outer_remainder = Box::new(slot);
}

/// Apple IOGPU can unwire idle mappings and serialize touches with stage 0; Metal exposes no residency event.
const PREFAULT_DELAY_NS_PER_CYCLE: u64 = 4;

pub(super) struct HeadStart {
    cycles: usize,
    columns: Option<PendingOuterColumns>,
}

pub(super) type ColumnPool = Arc<Mutex<Option<ColumnBuffers>>>;

pub(super) struct ColumnBuffers {
    pub(super) cycles: usize,
    pub(super) stage1: Buffer,
    pub(super) stage2: Buffer,
}

struct ColumnLease {
    buffers: Option<ColumnBuffers>,
    pool: ColumnPool,
}

impl Drop for ColumnLease {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.pool.lock() {
            *pool = self.buffers.take();
        }
    }
}

fn lease_column_buffers(
    pool: &ColumnPool,
    buffers: ColumnBuffers,
) -> (Buffer, Buffer, Arc<dyn Any + Send + Sync>) {
    let stage1 = buffers.stage1.clone();
    let stage2 = buffers.stage2.clone();
    let lease: Arc<dyn Any + Send + Sync> = Arc::new(ColumnLease {
        buffers: Some(buffers),
        pool: Arc::clone(pool),
    });
    (stage1, stage2, lease)
}

/// Checks out the resident pair if `predicate` accepts it, discarding a non-matching pair.
pub(super) fn checkout_column_pool(
    pool: &ColumnPool,
    predicate: impl FnOnce(&ColumnBuffers) -> bool,
) -> Option<(Buffer, Buffer, Arc<dyn Any + Send + Sync>)> {
    let buffers = pool.lock().ok()?.take().filter(predicate)?;
    Some(lease_column_buffers(pool, buffers))
}

/// Checks out the resident pair if `predicate` accepts it, leaving a non-matching pair pooled.
pub(super) fn try_checkout_column_pool(
    pool: &ColumnPool,
    predicate: impl FnOnce(&ColumnBuffers) -> bool,
) -> Option<(Buffer, Buffer, Arc<dyn Any + Send + Sync>)> {
    let mut slot = pool.lock().ok()?;
    if !slot.as_ref().is_some_and(predicate) {
        return None;
    }
    Some(lease_column_buffers(pool, slot.take()?))
}

pub(super) fn begin_head_start(
    metal: &MetalBackend,
    session: &mut ProofSession,
    access: Option<&RandomAccessRows>,
) {
    let Some((cycles, Some(columns))) = metal.outer_head_start.lock().ok().and_then(|mut slot| {
        let head_start = slot.as_mut()?;
        Some((head_start.cycles, head_start.columns.take()))
    }) else {
        return;
    };
    let Some(access) = access.filter(|access| EarlyOuterColumns::enabled(access, cycles)) else {
        return;
    };
    let delay = Duration::from_millis((PREFAULT_DELAY_NS_PER_CYCLE * cycles as u64) / 1_000_000);
    // Every row in `0..cycles` of both padding-free `[u64; W]` buffers is
    // overwritten before any stage reads them, and `begin_with_pool`'s delayed
    // residency touch refreshes device mappings ahead of stage 1.
    match EarlyOuterColumns::begin_with_pool(
        Arc::clone(&metal.context),
        columns,
        access.clone(),
        delay,
        Some(metal.product_tables_pool.clone()),
    ) {
        Ok(early) => session.park(early),
        Err(error) => tracing::warn!(%error, "Metal stage-1 early columns failed"),
    }
}

/// Matches `extended_t1_values`'s `x_out` block in `optimized::spartan_outer`.
fn pass_block_cycles(cycles: usize) -> usize {
    let tau_low = cycles.trailing_zeros() as usize + 1;
    (1usize << (tau_low - tau_low / 2)) / 2
}

fn join_all_handles(handles: &mut Vec<JoinHandle<()>>) -> Option<Box<dyn Any + Send>> {
    let mut panic = None;
    for handle in handles.drain(..) {
        if let Err(payload) = handle.join() {
            if panic.is_none() {
                panic = Some(payload);
            }
        }
    }
    panic
}

#[derive(Default)]
struct BlockNotify {
    waiters: AtomicUsize,
    lock: Mutex<()>,
    signal: Condvar,
}

impl BlockNotify {
    fn wait_while(&self, slot: &AtomicU8, target: u8) {
        if slot.load(Ordering::Acquire) != target {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = self.waiters.fetch_add(1, Ordering::SeqCst);
        while slot.load(Ordering::SeqCst) == target {
            guard = self
                .signal
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        let _ = self.waiters.fetch_sub(1, Ordering::SeqCst);
    }

    fn wake(&self) {
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.signal.notify_all();
        }
    }
}

struct EarlyOuterColumns {
    faulters: FaulterJobs,
    jobs: EarlyOuterJobs,
    blocks: Option<Arc<EarlyBlocks>>,
}

struct EarlyOuterJobs(Vec<JoinHandle<()>>);

impl EarlyOuterJobs {
    fn join_all(&mut self) -> Option<Box<dyn Any + Send>> {
        join_all_handles(&mut self.0)
    }
}

impl Drop for EarlyOuterJobs {
    fn drop(&mut self) {
        let _panic = self.join_all();
    }
}

struct FaulterJobs {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl FaulterJobs {
    fn stop_and_join(&mut self) -> Option<Box<dyn Any + Send>> {
        if self.handles.is_empty() {
            return None;
        }
        self.stop.store(true, Ordering::Release);
        join_all_handles(&mut self.handles)
    }
}

impl Drop for FaulterJobs {
    fn drop(&mut self) {
        let _panic = self.stop_and_join();
    }
}

impl Drop for EarlyOuterColumns {
    fn drop(&mut self) {
        self.signal_stop();
        let _faulters = self.faulters.stop_and_join();
        let _jobs = self.jobs.join_all();
    }
}

enum PrefaultedTablesSlot {
    Pending,
    ClaimedByStage1,
    Ready(PrefaultedOuterTables),
}

struct EarlyBlocks {
    columns: PendingOuterColumns,
    stage1: *mut Stage1ColumnRow,
    stage2: *mut Stage2ColumnRow,
    states: Arc<Vec<AtomicU8>>,
    stop: Arc<AtomicBool>,
    notify: Arc<BlockNotify>,
    started: (Mutex<bool>, Condvar),
    prefaulted_tables: Mutex<PrefaultedTablesSlot>,
    #[cfg(test)]
    panic_block: Option<usize>,
    #[cfg(test)]
    panic_fired: AtomicBool,
}

// SAFETY: a block's rows are written only by the thread that took the block
// (`take(index, Self::EARLY_TAKEN)` or `take(index, Self::PASS_TAKEN)`) and
// read only once its state says they are written.
unsafe impl Send for EarlyBlocks {}
// SAFETY: as above.
unsafe impl Sync for EarlyBlocks {}

#[cfg(feature = "allocative")]
impl Allocative for EarlyOuterColumns {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        if let Some(blocks) = &self.blocks {
            visitor.visit_field(Key::new("columns"), &blocks.columns);
        }
        visitor.exit();
    }
}

/// Releases a claimed [`EarlyBlocks`] slot on unwind so [`EarlyBlocks::written`]
/// never waits indefinitely on a panicked background writer.
struct BlockClaimGuard<'a> {
    slot: &'a AtomicU8,
    notify: &'a BlockNotify,
    state: u8,
}

impl<'a> BlockClaimGuard<'a> {
    fn new(slot: &'a AtomicU8, notify: &'a BlockNotify) -> Self {
        Self {
            slot,
            notify,
            state: EarlyBlocks::UNFIT,
        }
    }

    fn finish(mut self, state: u8) {
        self.state = state;
    }
}

impl Drop for BlockClaimGuard<'_> {
    fn drop(&mut self) {
        self.slot.store(self.state, Ordering::SeqCst);
        self.notify.wake();
    }
}

impl EarlyBlocks {
    const OPEN: u8 = 0;
    const EARLY_TAKEN: u8 = 1;
    const WRITTEN: u8 = 2;
    const UNFIT: u8 = 3;
    #[cfg(not(feature = "field-inline"))]
    const PASS_TAKEN: u8 = 4;
    const FAULTING: u8 = 5;
    const FAULTED: u8 = 6;

    fn block_cycles(&self) -> usize {
        pass_block_cycles(self.columns.stage1.cycles())
    }

    fn take(&self, index: usize, target: u8) -> bool {
        let Some(state) = self.states.get(index) else {
            return false;
        };
        loop {
            match state.load(Ordering::Acquire) {
                cur @ (Self::OPEN | Self::FAULTED) => {
                    if state
                        .compare_exchange(cur, target, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        return true;
                    }
                }
                Self::FAULTING => self.notify.wait_while(state, Self::FAULTING),
                _ => return false,
            }
        }
    }

    #[cfg(not(feature = "field-inline"))]
    fn written(&self, index: usize) -> bool {
        if self.take(index, Self::PASS_TAKEN) {
            return false;
        }
        let Some(state) = self.states.get(index) else {
            return false;
        };
        loop {
            // Waiting on `PASS_TAKEN` would deadlock: the stage-1 pass owns that block.
            match state.load(Ordering::Acquire) {
                Self::EARLY_TAKEN => self.notify.wait_while(state, Self::EARLY_TAKEN),
                state => return state == Self::WRITTEN,
            }
        }
    }

    fn write(&self, access: &RandomAccessRows) {
        let block_cycles = self.block_cycles();
        let blocks =
            (access.physical_cycles().min(access.cycles()) / block_cycles).min(self.states.len());
        // Claim low-to-high so stage 0 builds a leading prefix while faulters work high-to-low.
        let cursor = AtomicUsize::new(0);
        let _ = rayon::broadcast(|_| loop {
            if self.stop.load(Ordering::Acquire) {
                return;
            }
            let index = cursor.fetch_add(1, Ordering::Relaxed);
            if index >= blocks {
                return;
            }
            if !self.take(index, Self::EARLY_TAKEN) {
                continue;
            }
            let Some(slot) = self.states.get(index) else {
                return;
            };
            let claim = BlockClaimGuard::new(slot, &self.notify);
            #[cfg(test)]
            #[expect(clippy::panic, reason = "test-only panic injection")]
            if self.panic_block == Some(index) {
                self.panic_fired.store(true, Ordering::Release);
                panic!("injected early-writer panic on block {index}");
            }
            let range = index * block_cycles..(index + 1) * block_cycles;
            // SAFETY: `index < blocks` keeps `range` within `0..self.columns.stage1.cycles()`,
            // and this thread holds exclusive ownership of block `index`.
            let unfit = unsafe { pack_trace_block(access, range, self.stage1, self.stage2) };
            claim.finish(if unfit { Self::UNFIT } else { Self::WRITTEN });
        });
    }
}

impl EarlyOuterColumns {
    fn enabled(access: &RandomAccessRows, cycles: usize) -> bool {
        !cfg!(feature = "field-inline") && access.cycles() == cycles
    }

    #[cfg(all(test, not(feature = "field-inline")))]
    fn begin(
        context: Arc<SolinasMetal>,
        columns: PendingOuterColumns,
        access: RandomAccessRows,
        touch_delay: Duration,
    ) -> Result<Self, String> {
        Self::begin_with_pool(context, columns, access, touch_delay, None)
    }

    fn begin_with_pool(
        context: Arc<SolinasMetal>,
        columns: PendingOuterColumns,
        access: RandomAccessRows,
        touch_delay: Duration,
        product_tables_pool: Option<ProductTablesPool>,
    ) -> Result<Self, String> {
        Self::begin_inner(
            context,
            columns,
            access,
            touch_delay,
            product_tables_pool,
            #[cfg(test)]
            None,
        )
    }

    fn begin_inner(
        context: Arc<SolinasMetal>,
        mut columns: PendingOuterColumns,
        access: RandomAccessRows,
        touch_delay: Duration,
        product_tables_pool: Option<ProductTablesPool>,
        #[cfg(test)] panic_block: Option<usize>,
    ) -> Result<Self, String> {
        let cycles = columns.stage1.cycles();
        let num_blocks = cycles / pass_block_cycles(cycles);
        let FaulterParts {
            states,
            stop,
            notify,
            jobs: faulter_jobs,
            raw_ptrs,
        } = columns.take_faulter_parts(num_blocks);
        let (stage1, stage2) = match raw_ptrs {
            Some(ptrs) => ptrs,
            None => (
                columns
                    .stage1
                    .rows_mut()
                    .map_err(|e| e.to_string())?
                    .as_mut_ptr(),
                columns
                    .stage2
                    .rows_mut()
                    .map_err(|e| e.to_string())?
                    .as_mut_ptr(),
            ),
        };
        let blocks = Arc::new(EarlyBlocks {
            states,
            columns,
            stage1,
            stage2,
            stop,
            notify,
            started: (Mutex::new(false), Condvar::new()),
            prefaulted_tables: Mutex::new(PrefaultedTablesSlot::Pending),
            #[cfg(test)]
            panic_block,
            #[cfg(test)]
            panic_fired: AtomicBool::new(false),
        });
        // Declared after `blocks` so any error or unwind during spawn stops and
        // joins live workers strictly before `blocks` (and its buffers) drop.
        let faulters = faulter_jobs;
        let writer = Arc::clone(&blocks);
        let job = Builder::new()
            .name("metal-stage1-early-columns".to_owned())
            .spawn(move || {
                let _span = tracing::info_span!("MetalOuterRemainder::early_columns").entered();
                run_in_background_pool(|| writer.write(&access));
            })
            .map_err(|e| format!("failed to spawn early columns thread: {e}"))?;
        let mut jobs = EarlyOuterJobs(vec![job]);
        let touched = Arc::clone(&blocks);
        let touch = match Builder::new()
            .name("metal-stage1-touch".to_owned())
            .spawn(move || {
                let wait_for = |duration: Duration| {
                    let (started, signal) = &touched.started;
                    let guard = started.lock().unwrap_or_else(PoisonError::into_inner);
                    if !*guard && !duration.is_zero() {
                        drop(signal.wait_timeout_while(guard, duration, |started| !*started));
                    }
                };
                let prefault_tables = |pool: &ProductTablesPool| {
                    if !touched.stop.load(Ordering::Acquire) {
                        let mut slot = touched
                            .prefaulted_tables
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        if matches!(*slot, PrefaultedTablesSlot::Pending) {
                            match context.prefault_pooled_product_tables(pool, FACTORS, 2 * cycles)
                            {
                                Ok(tables) => {
                                    *slot =
                                        PrefaultedTablesSlot::Ready(PrefaultedOuterTables(tables));
                                }
                                Err(error) if error.is_capacity_error() => {}
                                Err(error) => {
                                    tracing::warn!(
                                        %error,
                                        "Metal stage-1 early pooled table prefault failed"
                                    );
                                }
                            }
                        }
                    }
                };
                // On a cold pool, start faulting the new product tables a quarter of the
                // way through `touch_delay` so the fill-queue blit finishes before stage 1.
                let cold_pool = product_tables_pool
                    .as_ref()
                    .is_some_and(|pool| !pool.is_populated());
                if cold_pool {
                    let start = Instant::now();
                    wait_for(touch_delay / 4);
                    if let Some(pool) = product_tables_pool.as_ref() {
                        prefault_tables(pool);
                    }
                    wait_for(touch_delay.saturating_sub(start.elapsed()));
                } else {
                    wait_for(touch_delay);
                    if let Some(pool) = product_tables_pool.as_ref() {
                        prefault_tables(pool);
                    }
                }
                let _span = tracing::info_span!("MetalOuterRemainder::touch_columns").entered();
                if let Err(error) =
                    context.touch_columns_pair(&touched.columns.stage1, &touched.columns.stage2)
                {
                    if !error.is_capacity_error() {
                        tracing::warn!(%error, "Metal stage-1 column touch failed");
                    }
                }
            }) {
            Ok(handle) => handle,
            Err(error) => {
                blocks.stop.store(true, Ordering::Release);
                return Err(format!("failed to spawn early touch thread: {error}"));
            }
        };
        jobs.0.push(touch);
        Ok(Self {
            faulters,
            jobs,
            blocks: Some(blocks),
        })
    }

    fn take_prefaulted_tables(&self) -> Option<PrefaultedOuterTables> {
        let blocks = self.blocks.as_deref()?;
        let mut slot = blocks
            .prefaulted_tables
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match std::mem::replace(&mut *slot, PrefaultedTablesSlot::ClaimedByStage1) {
            PrefaultedTablesSlot::Ready(tables) => Some(tables),
            PrefaultedTablesSlot::Pending | PrefaultedTablesSlot::ClaimedByStage1 => None,
        }
    }

    fn blocks(&self) -> Option<&EarlyBlocks> {
        self.blocks.as_deref()
    }

    fn signal_stop(&self) {
        if let Some(blocks) = &self.blocks {
            blocks.stop.store(true, Ordering::Release);
            let mut started = blocks
                .started
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *started = true;
            drop(started);
            blocks.started.1.notify_all();
        }
    }

    fn stop_and_join_faulters(&mut self) {
        self.signal_stop();
        if let Some(payload) = self.faulters.stop_and_join() {
            let _jobs = self.jobs.join_all();
            std::panic::resume_unwind(payload);
        }
    }

    fn finish(mut self) -> Option<EarlyBlocks> {
        self.signal_stop();
        let faulter_panic = self.faulters.stop_and_join();
        let job_panic = self.jobs.join_all();
        if let Some(payload) = faulter_panic.or(job_panic) {
            std::panic::resume_unwind(payload);
        }
        self.blocks.take().and_then(Arc::into_inner)
    }
}

/// The word inputs (`SPARTAN_OUTER_R1CS_INPUTS` positions) in word-lane
/// order; the two lanes after them are the high halves of the product and
/// of the right lookup operand.
const WORD_LANE_INPUTS: [usize; 17] = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19];
const PRODUCT_INPUT: usize = 2;
const RIGHT_OPERAND_INPUT: usize = 14;
/// The boolean inputs ahead of the circuit flags, in boolean-lane order.
const LEADING_BOOL_INPUTS: [usize; STAGE1_LEADING_BOOL_LANES] = [3, 17, 18];
const FIRST_FLAG_INPUT: usize = 20;

fn lane_inputs(inputs: usize) -> impl Iterator<Item = (usize, bool)> {
    WORD_LANE_INPUTS
        .into_iter()
        .map(|input| (input, false))
        .chain([(PRODUCT_INPUT, true), (RIGHT_OPERAND_INPUT, true)])
        .chain(LEADING_BOOL_INPUTS.into_iter().map(|input| (input, false)))
        .chain((FIRST_FLAG_INPUT..inputs).map(|input| (input, false)))
}

struct BackgroundColumnFaulter {
    states: Arc<Vec<AtomicU8>>,
    notify: Arc<BlockNotify>,
    jobs: FaulterJobs,
    stage1_ptr: *mut Stage1ColumnRow,
    stage2_ptr: *mut Stage2ColumnRow,
}

struct FaulterParts {
    states: Arc<Vec<AtomicU8>>,
    stop: Arc<AtomicBool>,
    notify: Arc<BlockNotify>,
    jobs: FaulterJobs,
    raw_ptrs: Option<(*mut Stage1ColumnRow, *mut Stage2ColumnRow)>,
}

// SAFETY: `stage1_ptr`/`stage2_ptr` point into the owning `PendingOuterColumns`
// buffers, and `jobs` joins all faulter threads before those buffers drop.
unsafe impl Send for BackgroundColumnFaulter {}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PendingOuterColumns {
    /// Declared before `stage1` and `stage2` so any live faulter threads are
    /// stopped and joined strictly before the underlying Metal buffers drop.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    faulter: Option<BackgroundColumnFaulter>,
    stage1: Stage1Columns,
    stage2: Stage2Columns,
}

impl PendingOuterColumns {
    fn allocate(context: &SolinasMetal, cycles: usize) -> Result<Self, MetalError> {
        Ok(Self {
            faulter: None,
            stage1: context
                .allocate_columns_in(cycles, instruction_input_dense_bytes(cycles)[0])?,
            stage2: context.allocate_columns(cycles)?,
        })
    }

    fn prefault(context: &SolinasMetal, cycles: usize) -> Result<Self, MetalError> {
        Ok(Self {
            faulter: None,
            stage1: context
                .prefault_columns_in(cycles, instruction_input_dense_bytes(cycles)[0])?,
            stage2: context.prefault_columns(cycles)?,
        })
    }

    fn start_background_faulter(&mut self, cycles: usize) {
        const MIN_BACKGROUND_FAULT_CYCLES: usize = 1 << 22;
        self.start_background_faulter_inner(
            cycles,
            MIN_BACKGROUND_FAULT_CYCLES,
            #[cfg(test)]
            Duration::ZERO,
        );
    }

    fn start_background_faulter_inner(
        &mut self,
        cycles: usize,
        min_cycles: usize,
        #[cfg(test)] per_block_delay: Duration,
    ) {
        const FAULTER_THREADS: usize = 3;
        const BLOCK_CHUNK: usize = 16;
        #[cfg(target_arch = "aarch64")]
        const PAGE_WORDS: usize = 16384 / std::mem::size_of::<u64>();
        #[cfg(not(target_arch = "aarch64"))]
        const PAGE_WORDS: usize = 4096 / std::mem::size_of::<u64>();

        if cycles < min_cycles {
            return;
        }
        let block_cycles = pass_block_cycles(cycles);
        debug_assert!(block_cycles > 0 && cycles.is_multiple_of(block_cycles));
        let num_blocks = cycles / block_cycles;
        let Ok(s1_rows) = self.stage1.rows_mut() else {
            return;
        };
        let Ok(s2_rows) = self.stage2.rows_mut() else {
            return;
        };
        let stage1_ptr = s1_rows.as_mut_ptr();
        let stage2_ptr = s2_rows.as_mut_ptr();
        let s1_base = stage1_ptr as usize;
        let s2_base = stage2_ptr as usize;
        let s1_block_words =
            block_cycles * (std::mem::size_of::<Stage1ColumnRow>() / std::mem::size_of::<u64>());
        let s2_block_words =
            block_cycles * (std::mem::size_of::<Stage2ColumnRow>() / std::mem::size_of::<u64>());

        let states: Arc<Vec<AtomicU8>> = Arc::new(
            (0..num_blocks)
                .map(|_| AtomicU8::new(EarlyBlocks::OPEN))
                .collect(),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(BlockNotify::default());
        let next_high = Arc::new(AtomicUsize::new(num_blocks));
        let mut handles = Vec::with_capacity(FAULTER_THREADS);
        for tid in 0..FAULTER_THREADS {
            let states = Arc::clone(&states);
            let stop = Arc::clone(&stop);
            let notify = Arc::clone(&notify);
            let next_high = Arc::clone(&next_high);
            let spawned = Builder::new()
                .name(format!("metal-stage1-fault-{tid}"))
                .spawn(move || {
                    let _span =
                        tracing::info_span!("MetalOuterRemainder::bg_fault_columns").entered();
                    let s1_words = s1_base as *mut u64;
                    let s2_words = s2_base as *mut u64;
                    loop {
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        let mut hi = next_high.load(Ordering::Relaxed);
                        let lo = loop {
                            if hi == 0 {
                                return;
                            }
                            let new_hi = hi.saturating_sub(BLOCK_CHUNK);
                            match next_high.compare_exchange_weak(
                                hi,
                                new_hi,
                                Ordering::AcqRel,
                                Ordering::Relaxed,
                            ) {
                                Ok(_) => break new_hi,
                                Err(observed) => hi = observed,
                            }
                        };
                        for idx in (lo..hi).rev() {
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            let slot = &states[idx];
                            if slot
                                .compare_exchange(
                                    EarlyBlocks::OPEN,
                                    EarlyBlocks::FAULTING,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_err()
                            {
                                continue;
                            }
                            #[cfg(test)]
                            if !per_block_delay.is_zero() {
                                std::thread::sleep(per_block_delay);
                            }
                            // SAFETY: `PendingOuterColumns::faulter` / `EarlyOuterColumns::faulters`
                            // joins this thread before `stage1`/`stage2` drop and before stage 1's
                            // `OuterColumnWriter` runs; `idx` is in `0..num_blocks`, and
                            // transitioning `states[idx]` from `OPEN` to `FAULTING` grants
                            // exclusive write ownership of block `idx` against `EarlyBlocks::write`.
                            unsafe {
                                let p1 = s1_words.add(idx * s1_block_words);
                                let mut off = 0usize;
                                while off < s1_block_words {
                                    std::ptr::write_volatile(p1.add(off), 0);
                                    off += PAGE_WORDS;
                                }
                                let p2 = s2_words.add(idx * s2_block_words);
                                let mut off = 0usize;
                                while off < s2_block_words {
                                    std::ptr::write_volatile(p2.add(off), 0);
                                    off += PAGE_WORDS;
                                }
                            }
                            slot.store(EarlyBlocks::FAULTED, Ordering::SeqCst);
                            notify.wake();
                        }
                    }
                });
            if let Ok(handle) = spawned {
                handles.push(handle);
            }
        }
        if !handles.is_empty() {
            self.faulter = Some(BackgroundColumnFaulter {
                states,
                notify,
                jobs: FaulterJobs { stop, handles },
                stage1_ptr,
                stage2_ptr,
            });
        }
    }

    fn stop_faulter(&mut self) {
        self.faulter = None;
    }

    fn take_faulter_parts(&mut self, num_blocks: usize) -> FaulterParts {
        if let Some(faulter) = self.faulter.take() {
            debug_assert_eq!(faulter.states.len(), num_blocks);
            let stop = Arc::clone(&faulter.jobs.stop);
            return FaulterParts {
                states: faulter.states,
                stop,
                notify: faulter.notify,
                jobs: faulter.jobs,
                raw_ptrs: Some((faulter.stage1_ptr, faulter.stage2_ptr)),
            };
        }
        let stop = Arc::new(AtomicBool::new(false));
        FaulterParts {
            states: Arc::new(
                (0..num_blocks)
                    .map(|_| AtomicU8::new(EarlyBlocks::OPEN))
                    .collect(),
            ),
            stop: Arc::clone(&stop),
            notify: Arc::new(BlockNotify::default()),
            jobs: FaulterJobs {
                stop,
                handles: Vec::new(),
            },
            raw_ptrs: None,
        }
    }

    fn mapped(
        context: &SolinasMetal,
        pool: &ColumnPool,
        cycles: usize,
    ) -> Result<Self, MetalError> {
        let _span = tracing::info_span!("MetalOuterRemainder::map_columns").entered();
        if let Some((stage1_buffer, stage2_buffer, lease)) =
            checkout_column_pool(pool, |buffers| buffers.cycles == cycles)
        {
            return Ok(Self {
                faulter: None,
                stage1: Stage1Columns::from_leased_buffer(
                    stage1_buffer,
                    cycles,
                    Arc::clone(&lease),
                )?,
                stage2: Stage2Columns::from_leased_buffer(stage2_buffer, cycles, lease)?,
            });
        }
        let mut columns = Self::allocate(context, cycles)?;
        let pool = Arc::clone(pool);
        bind_column_pair_lease(
            &mut columns.stage1,
            &mut columns.stage2,
            |stage1, stage2| {
                Arc::new(ColumnLease {
                    buffers: Some(ColumnBuffers {
                        cycles,
                        stage1,
                        stage2,
                    }),
                    pool,
                })
            },
        );
        columns.start_background_faulter(cycles);
        Ok(columns)
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OuterColumns {
    stage1: Arc<Stage1Columns>,
    stage2: Arc<Stage2Columns>,
}

struct OuterColumnWriter<'a> {
    stage1: *mut Stage1ColumnRow,
    stage2: *mut Stage2ColumnRow,
    cycles: usize,
    prefix_cycles: AtomicUsize,
    overflow: AtomicBool,
    share: Option<&'a UniskipShare>,
    #[cfg(not(feature = "field-inline"))]
    early: Option<&'a EarlyBlocks>,
}

struct UniskipShare {
    chunk_cycles: usize,
    written: Vec<AtomicUsize>,
    unclaimed_hint: AtomicUsize,
    pass_done_hint: AtomicBool,
    state: Mutex<ShareState>,
    signal: Condvar,
    sums: Mutex<Option<Receiver<DeviceSums>>>,
    device_error: Mutex<Option<MetalError>>,
    #[cfg(test)]
    wait_for_device_claim: bool,
}

struct ShareState {
    claimed: Vec<bool>,
    ready: VecDeque<usize>,
    unclaimed: usize,
    low_cursor: usize,
    high_cursor: usize,
    pass_done: bool,
    #[cfg(test)]
    device_claimed: bool,
    #[cfg(test)]
    waiting_in_next: bool,
}

type DeviceSums = Result<Vec<AkitaField>, MetalError>;

impl UniskipShare {
    const CHUNK_CYCLES: usize = 1 << 19;

    fn new(
        cycles: usize,
        pairs_per_block: usize,
        #[cfg(test)] wait_for_device_claim: bool,
    ) -> Option<Self> {
        let enabled = !cfg!(feature = "field-inline");
        let chunk_cycles = Self::CHUNK_CYCLES.max(pairs_per_block).min(cycles);
        let chunks = cycles / chunk_cycles;
        (enabled && chunks != 0).then(|| Self {
            chunk_cycles,
            written: (0..chunks).map(|_| AtomicUsize::new(0)).collect(),
            unclaimed_hint: AtomicUsize::new(chunks),
            pass_done_hint: AtomicBool::new(false),
            state: Mutex::new(ShareState {
                claimed: vec![false; chunks],
                ready: VecDeque::with_capacity(chunks),
                unclaimed: chunks,
                low_cursor: 0,
                high_cursor: chunks,
                pass_done: false,
                #[cfg(test)]
                device_claimed: false,
                #[cfg(test)]
                waiting_in_next: false,
            }),
            signal: Condvar::new(),
            sums: Mutex::new(None),
            device_error: Mutex::new(None),
            #[cfg(test)]
            wait_for_device_claim,
        })
    }

    fn chunk(&self, index: usize) -> Range<usize> {
        let start = index * self.chunk_cycles;
        let written = self
            .written
            .get(index)
            .map_or(0, |written| written.load(Ordering::Acquire));
        start..start + written
    }

    fn mark_block_shown(&self, cycles: Range<usize>) {
        let index = cycles.start / self.chunk_cycles;
        let Some(written) = self.written.get(index) else {
            return;
        };
        if written.fetch_add(cycles.len(), Ordering::AcqRel) + cycles.len() == self.chunk_cycles {
            if let Ok(mut state) = self.state.lock() {
                if !state.claimed[index] {
                    state.ready.push_back(index);
                }
            }
            self.signal.notify_all();
        }
    }

    fn claim_for_device(&self, state: &mut ShareState, index: usize) -> Option<Range<usize>> {
        if state.claimed[index] {
            return None;
        }
        state.claimed[index] = true;
        state.unclaimed -= 1;
        self.unclaimed_hint
            .store(state.unclaimed, Ordering::Release);
        let cycles = self.chunk(index);
        if cycles.is_empty() {
            return None;
        }
        #[cfg(test)]
        {
            state.device_claimed = true;
            self.signal.notify_all();
        }
        Some(cycles)
    }

    fn next(&self) -> Option<Range<usize>> {
        let mut state = self.state.lock().ok()?;
        loop {
            if state.unclaimed == 0 {
                #[cfg(test)]
                self.signal.notify_all();
                return None;
            }
            while let Some(index) = state.ready.pop_front() {
                if let Some(cycles) = self.claim_for_device(&mut state, index) {
                    return Some(cycles);
                }
            }
            if state.pass_done {
                while state.low_cursor < state.claimed.len() {
                    let index = state.low_cursor;
                    state.low_cursor += 1;
                    if let Some(cycles) = self.claim_for_device(&mut state, index) {
                        return Some(cycles);
                    }
                }
                #[cfg(test)]
                self.signal.notify_all();
                return None;
            }
            #[cfg(test)]
            {
                state.waiting_in_next = true;
                self.signal.notify_all();
            }
            state = self.signal.wait(state).ok()?;
        }
    }

    fn record_device_error(&self, error: MetalError) {
        *self
            .device_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(error);
    }

    fn take_device_error(&self) -> Option<MetalError> {
        self.device_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Adaptive in-flight limit for `stage1_uniskip_sums_grouped`: keep a deep queue
    /// while the host is still writing columns or plenty of chunks remain so
    /// scheduler jitter never starves the GPU, then taper near the end so the
    /// device does not hoard chunks ahead of host `reclaim()`.
    fn device_in_flight_limit(&self) -> usize {
        const MAX_IN_FLIGHT: usize = 12;
        const TAPER_THRESHOLD: usize = 24;
        if !self.pass_done_hint.load(Ordering::Acquire) {
            return MAX_IN_FLIGHT;
        }
        let remaining = self.unclaimed_hint.load(Ordering::Acquire);
        if remaining >= TAPER_THRESHOLD {
            MAX_IN_FLIGHT
        } else {
            (remaining / 4).clamp(2, MAX_IN_FLIGHT)
        }
    }

    fn reclaim(&self) -> Option<Range<usize>> {
        let mut state = self.state.lock().ok()?;
        if !state.pass_done {
            state.pass_done = true;
            self.pass_done_hint.store(true, Ordering::Release);
            self.signal.notify_all();
        }
        #[cfg(test)]
        if self.wait_for_device_claim {
            while !state.device_claimed && state.unclaimed > 0 {
                state = self.signal.wait(state).ok()?;
            }
        }
        while state.high_cursor > 0 {
            state.high_cursor -= 1;
            let index = state.high_cursor;
            if state.claimed[index] {
                continue;
            }
            state.claimed[index] = true;
            state.unclaimed -= 1;
            self.unclaimed_hint
                .store(state.unclaimed, Ordering::Release);
            let cycles = self.chunk(index);
            if !cycles.is_empty() {
                return Some(cycles);
            }
        }
        None
    }

    fn end_pass(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.pass_done = true;
            self.pass_done_hint.store(true, Ordering::Release);
        }
        self.signal.notify_all();
    }

    /// Closes all remaining unclaimed chunks so the device thread exits without
    /// dispatching partially written ranges after a witness error or unwind.
    fn abort(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.claimed.fill(true);
            state.ready.clear();
            state.unclaimed = 0;
            state.low_cursor = state.claimed.len();
            state.high_cursor = 0;
            state.pass_done = true;
            self.unclaimed_hint.store(0, Ordering::Release);
            self.pass_done_hint.store(true, Ordering::Release);
        }
        self.signal.notify_all();
    }
}

struct ShareAbortGuard<'a> {
    share: &'a UniskipShare,
    active: bool,
}

impl<'a> ShareAbortGuard<'a> {
    fn new(share: &'a UniskipShare) -> Self {
        Self {
            share,
            active: true,
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for ShareAbortGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.share.abort();
        }
    }
}

// SAFETY: the column pointers are used only by `OuterRowObserver`'s unsafe
// methods, whose `# Safety` contracts (upheld by `extended_t1_values`, and one
// pass per writer by `OptimizedOuterUniskip::prepare_observed`'s callers here)
// keep the pass's writes on distinct cycles, its reads on finished ones, and
// `suffix` after both. `plan` keeps the pass off `EarlyBlocks`' background
// writer: `EarlyBlocks::written` claims a block with `take(index, PASS_TAKEN)`
// before the pass writes it, and reports it held only once the writer's
// `EARLY_TAKEN` claim ended `WRITTEN`. That writer packs only whole blocks
// inside the physical trace, which `constant_suffix_start` never cuts, so never
// the pass's trailing partial block, which `plan` is not asked about. The other
// fields are atomics and `Sync` references.
unsafe impl Sync for OuterColumnWriter<'_> {}

struct RowPackInput {
    pcs: [u64; 4],
    imm: i128,
    ram_regs: [u64; 6],
    left_input: u64,
    right_input: i128,
    lookup_output: u64,
    left_operand: u64,
    right_operand: u128,
    circuit_flag_bits: u64,
    branch_flag: bool,
    is_noop: bool,
    next_is_noop: bool,
    should_branch: bool,
    next_is_virtual: bool,
    next_is_first: bool,
}

#[inline(always)]
fn fast_lookup_values(
    row: &JoltTraceRow,
    rs1_value: u64,
    rs2_value: u64,
    rd_write_value: u64,
) -> ((u64, i128), (u64, u128), u64) {
    let rs1 = if row.rs1_index().is_some() {
        rs1_value
    } else {
        0
    };
    let rs2 = if row.rs2_index().is_some() {
        rs2_value
    } else {
        0
    };
    let rd = if row.rd_index().is_some() {
        rd_write_value
    } else {
        0
    };
    let (imm, pc) = (row.imm(), row.unexpanded_pc());
    let imm_u64 = imm as u64;
    let imm_m = i128::from(imm_u64);
    let sext = |v: u64| v as u32 as i32 as i64 as u64;
    let rr = |out: u64| ((rs1, i128::from(rs2)), (rs1, u128::from(rs2)), out);
    let ri_m = |out: u64| ((rs1, imm_m), (rs1, u128::from(imm_u64)), out);
    let ri = |out: u64| ((rs1, imm), (rs1, u128::from(imm_u64)), out);
    let r1 = |out: u64| ((rs1, 0), (0, u128::from(rs1)), out);
    let rr_0 = |op: u128, out: u64| ((rs1, i128::from(rs2)), (0, op), out);
    let ri_0 = |op: u128, out: u64| ((rs1, imm_m), (0, op), out);
    match row.instruction_kind().unwrap_or_default() {
        JoltInstruction::Noop(_)
        | JoltInstruction::Sd(_)
        | JoltInstruction::Fence(_)
        | JoltInstruction::Success(_)
        | JoltInstruction::Panic(_)
        | JoltInstruction::VirtualHostIO(_) => ((0, 0), (0, 0), 0),
        JoltInstruction::Ld(_) => ((0, i128::from(rd)), (0, u128::from(rd)), 0),
        JoltInstruction::Add(_) => rr_0(u128::from(rs1) + u128::from(rs2), rs1.wrapping_add(rs2)),
        JoltInstruction::Addi(_) => ri_0(
            u128::from(rs1) + u128::from(imm_u64),
            rs1.wrapping_add(imm_u64),
        ),
        JoltInstruction::AddW(_) => rr_0(
            u128::from(rs1) + u128::from(rs2),
            sext(rs1.wrapping_add(rs2)),
        ),
        JoltInstruction::AddiW(_) => ri_0(
            u128::from(rs1) + u128::from(imm_u64),
            sext(rs1.wrapping_add(imm_u64)),
        ),
        JoltInstruction::Sub(_) => rr_0(
            u128::from(rs1) + ((1u128 << 64) - u128::from(rs2)),
            rs1.wrapping_sub(rs2),
        ),
        JoltInstruction::SubW(_) => rr_0(
            u128::from(rs1) + ((1u128 << 64) - u128::from(rs2)),
            sext(rs1.wrapping_sub(rs2)),
        ),
        JoltInstruction::And(_) => rr(rs1 & rs2),
        JoltInstruction::AndI(_) => ri_m(rs1 & imm_u64),
        JoltInstruction::Andn(_) => rr(rs1 & !rs2),
        JoltInstruction::Or(_) => rr(rs1 | rs2),
        JoltInstruction::OrI(_) => ri_m(rs1 | imm_u64),
        JoltInstruction::Xor(_) => rr(rs1 ^ rs2),
        JoltInstruction::XorI(_) => ri_m(rs1 ^ imm_u64),
        JoltInstruction::Beq(_) | JoltInstruction::AssertEq(_) => rr(u64::from(rs1 == rs2)),
        JoltInstruction::Bne(_) => rr(u64::from(rs1 != rs2)),
        JoltInstruction::Bge(_) => rr(u64::from((rs1 as i64) >= (rs2 as i64))),
        JoltInstruction::BgeU(_) => rr(u64::from(rs1 >= rs2)),
        JoltInstruction::Blt(_) | JoltInstruction::Slt(_) => {
            rr(u64::from((rs1 as i64) < (rs2 as i64)))
        }
        JoltInstruction::BltU(_) | JoltInstruction::SltU(_) => rr(u64::from(rs1 < rs2)),
        JoltInstruction::SltI(_) => ri_m(u64::from((rs1 as i64) < (imm_u64 as i64))),
        JoltInstruction::SltIU(_) => ri_m(u64::from(rs1 < imm_u64)),
        JoltInstruction::Auipc(_) => (
            (pc, imm),
            (0, (i128::from(pc) + imm) as u128),
            pc.wrapping_add(imm_u64),
        ),
        JoltInstruction::Jal(_) => (
            (pc, imm_m),
            (0, (i128::from(pc) + imm_m) as u128),
            pc.wrapping_add(imm_u64),
        ),
        JoltInstruction::Jalr(_) => ri_0(
            (i128::from(rs1) + imm_m) as u128,
            rs1.wrapping_add(imm_u64) & !1,
        ),
        JoltInstruction::Lui(_) => ((0, imm_m), (0, u128::from(imm_u64)), imm_u64),
        JoltInstruction::Mul(_) => rr_0(u128::from(rs1) * u128::from(rs2), rs1.wrapping_mul(rs2)),
        JoltInstruction::MulHU(_) => {
            let p = u128::from(rs1) * u128::from(rs2);
            rr_0(p, (p >> 64) as u64)
        }
        JoltInstruction::MulW(_) => rr_0(
            u128::from(rs1) * u128::from(rs2),
            sext(rs1.wrapping_mul(rs2)),
        ),
        JoltInstruction::MulI(_) => ri_0(
            u128::from(rs1) * u128::from(imm_u64),
            rs1.wrapping_mul(imm_u64),
        ),
        JoltInstruction::MulIW(_) => ri_0(
            u128::from(rs1) * u128::from(imm_u64),
            sext(rs1.wrapping_mul(imm_u64)),
        ),
        JoltInstruction::VirtualAdvice(_) | JoltInstruction::VirtualAdviceLoad(_) => {
            ((0, 0), (0, u128::from(rd)), rd)
        }
        JoltInstruction::AssertLte(_) => rr(u64::from(rs1 <= rs2)),
        JoltInstruction::AssertMulUNoOverflow(_) => {
            let p = u128::from(rs1) * u128::from(rs2);
            rr_0(p, u64::from(p <= u128::from(u64::MAX)))
        }
        JoltInstruction::AssertValidDiv0(_) => rr(u64::from(rs1 != 0 || rs2 == u64::MAX)),
        JoltInstruction::AssertValidUnsignedRemainder(_) => rr(u64::from(rs2 == 0 || rs1 < rs2)),
        JoltInstruction::Pow2(_) => r1(1u64 << (rs1 & 63)),
        JoltInstruction::Pow2I(_) => ((0, imm_m), (0, u128::from(imm_u64)), 1u64 << (imm_u64 & 63)),
        JoltInstruction::Pow2W(_) => r1(1u64 << (rs1 & 31)),
        JoltInstruction::Pow2IW(_) => ((0, imm), (0, u128::from(imm_u64)), 1u64 << (imm_u64 & 31)),
        JoltInstruction::VirtualSignExtendWord(_) => r1(sext(rs1)),
        JoltInstruction::VirtualZeroExtendWord(_) => r1(u64::from(rs1 as u32)),
        JoltInstruction::VirtualSrl(_) => rr(rs1 >> rs2.trailing_zeros()),
        JoltInstruction::VirtualSrli(_) => ri(rs1 >> imm_u64.trailing_zeros()),
        JoltInstruction::VirtualSra(_) => rr(((rs1 as i64) >> rs2.trailing_zeros()) as u64),
        JoltInstruction::VirtualSrai(_) => ri(((rs1 as i64) >> imm_u64.trailing_zeros()) as u64),
        JoltInstruction::VirtualSrlw(_) => rr(sext(
            (u128::from(rs1 as u32) >> rs2.trailing_zeros()) as u64,
        )),
        JoltInstruction::VirtualSrliw(_) => ri(sext(
            (u128::from(rs1 as u32) >> imm_u64.trailing_zeros()) as u64,
        )),
        JoltInstruction::VirtualRotri(_) => ri(rs1.rotate_right(imm_u64.trailing_zeros() & 63)),
        JoltInstruction::VirtualRotriw(_) => {
            let (r, v) = (imm_u64.trailing_zeros().min(32), rs1 as u32);
            ri(u64::from(if r == 0 || r == 32 {
                v
            } else {
                v.rotate_right(r)
            }))
        }
        JoltInstruction::VirtualXorRot32(_) => rr((rs1 ^ rs2).rotate_right(32)),
        JoltInstruction::VirtualXorRot24(_) => rr((rs1 ^ rs2).rotate_right(24)),
        JoltInstruction::VirtualXorRot16(_) => rr((rs1 ^ rs2).rotate_right(16)),
        JoltInstruction::VirtualXorRot63(_) => rr((rs1 ^ rs2).rotate_right(63)),
        JoltInstruction::VirtualXorRot2(_) => rr((rs1 ^ rs2).rotate_right(2)),
        JoltInstruction::VirtualXorRot61(_) => rr((rs1 ^ rs2).rotate_right(61)),
        JoltInstruction::VirtualXorRotL1(_) => rr(rs1 ^ rs2.rotate_left(1)),
        JoltInstruction::VirtualXorRotW16(_) => {
            rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(16)))
        }
        JoltInstruction::VirtualXorRotW12(_) => {
            rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(12)))
        }
        JoltInstruction::VirtualXorRotW8(_) => rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(8))),
        JoltInstruction::VirtualXorRotW7(_) => rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(7))),
        JoltInstruction::VirtualXorRotW22(_) => {
            rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(22)))
        }
        JoltInstruction::VirtualXorRotW19(_) => {
            rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(19)))
        }
        JoltInstruction::VirtualXorRotW6(_) => rr(u64::from(((rs1 ^ rs2) as u32).rotate_right(6))),
        JoltInstruction::VirtualShiftRightBitmask(_) => r1(u64::MAX << (rs1 & 63)),
        JoltInstruction::VirtualShiftRightBitmaski(_) => (
            (0, imm_m),
            (0, u128::from(imm_u64)),
            u64::MAX << (imm_u64 & 63),
        ),
        JoltInstruction::VirtualShiftRightBitmaskW(_) => r1(u64::from(u32::MAX << (rs1 & 31))),
        _ => lookup_values(row),
    }
}

/// Layout must match `columns.metal`.
#[inline(always)]
fn pack_column_words(input: RowPackInput) -> ((Stage1ColumnRow, Stage2ColumnRow), bool) {
    let [pc, next_pc, unexpanded_pc, next_unexpanded_pc] = input.pcs;
    let [ram_address, rs1, rs2, rd_write, ram_read, ram_write] = input.ram_regs;
    let right_abs = input.right_input.unsigned_abs();
    let imm_abs = input.imm.unsigned_abs();
    let unfit = right_abs > u128::from(u64::MAX)
        || imm_abs > u128::from(u64::MAX)
        || (pc | next_pc | unexpanded_pc | next_unexpanded_pc) > u64::from(u32::MAX)
        || (input.left_operand != 0 && input.left_operand != input.left_input);
    let flags = (input.circuit_flag_bits << STAGE1_CIRCUIT_FLAG_SHIFT)
        | (u64::from(input.right_input < 0) * STAGE2_RIGHT_INPUT_NEGATIVE)
        | (u64::from(input.branch_flag) * STAGE2_BRANCH)
        | (u64::from(input.next_is_noop && !input.is_noop) * STAGE2_NOOP_STEP_UP)
        | (u64::from(input.is_noop && !input.next_is_noop) * STAGE2_NOOP_STEP_DOWN)
        | (u64::from(input.is_noop) * STAGE2_IS_NOOP)
        | (u64::from(input.next_is_noop) * STAGE2_NEXT_IS_NOOP)
        | (u64::from(input.left_operand != 0) * STAGE2_LEFT_OPERAND_IS_INPUT)
        | (u64::from(input.imm < 0) * STAGE1_IMMEDIATE_NEGATIVE)
        | (u64::from(input.should_branch) * STAGE1_SHOULD_BRANCH)
        | (u64::from(input.next_is_virtual) * STAGE1_NEXT_IS_VIRTUAL)
        | (u64::from(input.next_is_first) * STAGE1_NEXT_IS_FIRST_IN_SEQUENCE);
    (
        (
            [
                (pc as u32 as u64) | ((next_pc as u32 as u64) << 32),
                (unexpanded_pc as u32 as u64) | ((next_unexpanded_pc as u32 as u64) << 32),
                imm_abs as u64,
                ram_address,
                rs1,
                rs2,
                rd_write,
                ram_read,
                ram_write,
            ],
            [
                input.left_input,
                input.lookup_output,
                right_abs as u64,
                input.right_operand as u64,
                (input.right_operand >> 64) as u64,
                flags,
            ],
        ),
        unfit,
    )
}

#[inline(always)]
fn pack_trace_row(
    row: &JoltTraceRow,
    next: Option<&JoltTraceRow>,
) -> ((Stage1ColumnRow, Stage2ColumnRow), bool) {
    let rs1_value = row.rs1_value();
    let (rs2_value, rd_write_value, ram_address, ram_read_value, ram_write_value) = if row.is_load()
    {
        let rv = row.ram_read_value();
        (0, rv, row.ram_address(), rv, rv)
    } else if row.is_store() {
        let s2 = row.rs2_value();
        (s2, 0, row.ram_address(), row.ram_read_value(), s2)
    } else {
        (row.rs2_value(), row.rd_write_value(), 0, 0, 0)
    };
    let ((left_input, right_input), (left_operand, right_operand), lookup_output) =
        fast_lookup_values(row, rs1_value, rs2_value, rd_write_value);
    let (next_pc, next_unexpanded_pc, next_is_virtual, next_is_first, next_is_noop) = match next {
        Some(next_row) => {
            let nf = next_row.circuit_flags();
            (
                next_row.pc(),
                next_row.unexpanded_pc(),
                nf[CircuitFlags::VirtualInstruction],
                nf[CircuitFlags::IsFirstInSequence],
                next_row.is_noop(),
            )
        }
        None => (0, 0, false, false, true),
    };
    let branch_flag = row.instruction_flags()[InstructionFlags::Branch];
    // When `right_abs <= u64::MAX`, `S64(left_input) * S128(right_input)` never
    // truncates and always equals `left_input * right_abs` with sign
    // `right_input >= 0`, so product checks cannot differ from `pack_row`.
    pack_column_words(RowPackInput {
        pcs: [row.pc(), next_pc, row.unexpanded_pc(), next_unexpanded_pc],
        imm: row.imm(),
        ram_regs: [
            ram_address,
            rs1_value,
            rs2_value,
            rd_write_value,
            ram_read_value,
            ram_write_value,
        ],
        left_input,
        right_input,
        lookup_output,
        left_operand,
        right_operand,
        circuit_flag_bits: u64::from(row.circuit_flags().bits()),
        branch_flag,
        is_noop: row.is_noop(),
        next_is_noop,
        should_branch: branch_flag && lookup_output == 1,
        next_is_virtual,
        next_is_first,
    })
}

/// # Safety
/// `stage1` and `stage2` must be valid for non-aliasing writes across `range`.
unsafe fn pack_trace_block(
    access: &RandomAccessRows,
    range: Range<usize>,
    stage1: *mut Stage1ColumnRow,
    stage2: *mut Stage2ColumnRow,
) -> bool {
    let physical = access.trace().proof_rows();
    let cycles = access.cycles();
    let mut unfit = false;
    if range.end < physical.len() && range.end <= cycles {
        let rows = &physical[range.start..=range.end];
        for (offset, pair) in rows.windows(2).enumerate() {
            let ((a, b), row_unfit) = pack_trace_row(&pair[0], Some(&pair[1]));
            unfit |= row_unfit;
            let cycle = range.start + offset;
            // SAFETY: caller guarantees `cycle` is in bounds and unaliased.
            unsafe {
                stage1.add(cycle).write(a);
                stage2.add(cycle).write(b);
            }
        }
        return unfit;
    }
    let padding = JoltTraceRow::default();
    for cycle in range {
        let current = physical.get(cycle).unwrap_or(&padding);
        let next = (cycle + 1 < cycles).then(|| physical.get(cycle + 1).unwrap_or(&padding));
        let ((a, b), row_unfit) = pack_trace_row(current, next);
        unfit |= row_unfit;
        // SAFETY: caller guarantees `cycle` is in bounds and unaliased.
        unsafe {
            stage1.add(cycle).write(a);
            stage2.add(cycle).write(b);
        }
    }
    unfit
}

fn pack_row(row: &SpartanOuterRow) -> ((Stage1ColumnRow, Stage2ColumnRow), bool) {
    let right_input = row.right_instruction_input.0;
    let left_input = row.left_instruction_input.0;
    let (columns, mut unfit) = pack_column_words(RowPackInput {
        pcs: [
            row.pc.0,
            row.next_pc.0,
            row.unexpanded_pc.0,
            row.next_unexpanded_pc.0,
        ],
        imm: row.imm.0,
        ram_regs: [
            row.ram_address.0,
            row.rs1_value.0,
            row.rs2_value.0,
            row.rd_write_value.0,
            row.ram_read_value.0,
            row.ram_write_value.0,
        ],
        left_input,
        right_input,
        lookup_output: row.lookup_output.0,
        left_operand: row.left_lookup_operand.0,
        right_operand: row.right_lookup_operand.0,
        circuit_flag_bits: row.circuit_flag_bits(),
        branch_flag: row.branch_flag,
        is_noop: row.is_noop,
        next_is_noop: row.next_is_noop,
        should_branch: row.should_branch.0,
        next_is_virtual: row.next_is_virtual.0,
        next_is_first: row.next_is_first_in_sequence.0,
    });
    let product = u128::from(left_input) * u128::from(columns.1[2]);
    let [product_low, product_high] = row.product.0.magnitude_limbs();
    unfit |= (u128::from(product_low) | u128::from(product_high) << 64 != product)
        || (product != 0 && row.product.0.is_positive != (right_input >= 0));
    (columns, unfit)
}

fn unpack_row(stage1: &Stage1ColumnRow, stage2: &Stage2ColumnRow) -> SpartanOuterRow {
    const LOW: u64 = u32::MAX as u64;
    let [pcs, unexpanded_pcs, immediate, ram_address, rs1, rs2, rd_write, ram_read, ram_write] =
        *stage1;
    let [left_input, lookup_output, right_magnitude, operand_low, operand_high, flags] = *stage2;
    let signed = |magnitude: u64, negative: u64| {
        let magnitude = i128::from(magnitude);
        if flags & negative != 0 {
            -magnitude
        } else {
            magnitude
        }
    };
    let set = |flag: u64| flags & flag != 0;
    let product = u128::from(left_input) * u128::from(right_magnitude);
    SpartanOuterRow {
        left_instruction_input: LeftInstructionInput(left_input),
        right_instruction_input: RightInstructionInput(signed(
            right_magnitude,
            STAGE2_RIGHT_INPUT_NEGATIVE,
        )),
        product: Product(S128::new(
            [product as u64, (product >> 64) as u64],
            !set(STAGE2_RIGHT_INPUT_NEGATIVE),
        )),
        should_branch: ShouldBranch(set(STAGE1_SHOULD_BRANCH)),
        pc: Pc(pcs & LOW),
        unexpanded_pc: UnexpandedPc(unexpanded_pcs & LOW),
        imm: Imm(signed(immediate, STAGE1_IMMEDIATE_NEGATIVE)),
        ram_address: RamAddress(ram_address),
        rs1_value: Rs1Value(rs1),
        rs2_value: Rs2Value(rs2),
        rd_write_value: RdWriteValue(rd_write),
        ram_read_value: RamReadValue(ram_read),
        ram_write_value: RamWriteValue(ram_write),
        left_lookup_operand: LeftLookupOperand(if set(STAGE2_LEFT_OPERAND_IS_INPUT) {
            left_input
        } else {
            0
        }),
        right_lookup_operand: RightLookupOperand(
            u128::from(operand_low) | u128::from(operand_high) << 64,
        ),
        next_unexpanded_pc: NextUnexpandedPc(unexpanded_pcs >> 32),
        next_pc: NextPc(pcs >> 32),
        next_is_virtual: NextIsVirtual(set(STAGE1_NEXT_IS_VIRTUAL)),
        next_is_first_in_sequence: NextIsFirstInSequence(set(STAGE1_NEXT_IS_FIRST_IN_SEQUENCE)),
        lookup_output: LookupOutput(lookup_output),
        circuit_flags: CircuitFlagSet::from_bits((flags >> STAGE1_CIRCUIT_FLAG_SHIFT) as u32),
        branch_flag: set(STAGE2_BRANCH),
        is_noop: set(STAGE2_IS_NOOP),
        next_is_noop: set(STAGE2_NEXT_IS_NOOP),
    }
}

impl<'a> OuterColumnWriter<'a> {
    fn new(
        stage1: *mut Stage1ColumnRow,
        stage2: *mut Stage2ColumnRow,
        cycles: usize,
        share: Option<&'a UniskipShare>,
        early: Option<&'a EarlyBlocks>,
    ) -> Self {
        #[cfg(feature = "field-inline")]
        let _ = early;
        Self {
            stage1,
            stage2,
            cycles,
            prefix_cycles: AtomicUsize::new(cycles),
            overflow: AtomicBool::new(false),
            share,
            #[cfg(not(feature = "field-inline"))]
            early,
        }
    }

    fn pack(&self, row: &SpartanOuterRow) -> (Stage1ColumnRow, Stage2ColumnRow) {
        let (columns, unfit) = pack_row(row);
        if unfit {
            self.overflow.store(true, Ordering::Relaxed);
        }
        columns
    }
}

impl OuterRowObserver<AkitaField> for OuterColumnWriter<'_> {
    unsafe fn row(&self, cycle: usize, row: &SpartanOuterRow) {
        if cycle < self.cycles {
            let (a, b) = self.pack(row);
            // SAFETY: in bounds, and the caller's contract gives this cycle no
            // other write or read.
            unsafe {
                self.stage1.add(cycle).write(a);
                self.stage2.add(cycle).write(b);
            }
        }
    }

    unsafe fn suffix(&self, start: usize, row: &SpartanOuterRow) {
        fn fill_chunks<const N: usize>(slice: &mut [[u64; N]], value: [u64; N]) {
            const SUFFIX_FILL_CHUNK: usize = 1 << 14;
            let is_zero = value == [0u64; N];
            slice.par_chunks_mut(SUFFIX_FILL_CHUNK).for_each(|chunk| {
                if is_zero {
                    // SAFETY: `chunk` is a valid exclusively borrowed slice of `[u64; N]`.
                    unsafe { std::ptr::write_bytes(chunk.as_mut_ptr(), 0, chunk.len()) };
                } else {
                    chunk.fill(value);
                }
            });
        }
        // Every prefix block in `0..start` has already been packed and shown
        // before `suffix` runs; notify the device share immediately so it can
        // claim any trailing partial chunk without waiting for this fill.
        if let Some(share) = self.share {
            share.end_pass();
        }
        let start = start.min(self.cycles);
        self.prefix_cycles.store(start, Ordering::Relaxed);
        let (a, b) = self.pack(row);
        // SAFETY: `start..self.cycles` is disjoint from `0..start`, which holds
        // every `row` and `pack_deferred_block` write (the caller's contract)
        // and every `EarlyBlocks` block, and this runs synchronously before
        // `extended_t1_values` returns.
        let (stage1, stage2) = unsafe {
            (
                std::slice::from_raw_parts_mut(self.stage1.add(start), self.cycles - start),
                std::slice::from_raw_parts_mut(self.stage2.add(start), self.cycles - start),
            )
        };
        rayon::join(|| fill_chunks(stage1, a), || fill_chunks(stage2, b));
    }

    #[cfg(not(feature = "field-inline"))]
    fn plan(&self, cycles: Range<usize>) -> BlockPlan {
        BlockPlan {
            held: self.early.is_some_and(|early| {
                cycles.len() == early.block_cycles() && early.written(cycles.start / cycles.len())
            }),
            deferred: self.share.is_some(),
        }
    }

    unsafe fn held_row(&self, cycle: usize) -> Result<SpartanOuterRow, WitnessError> {
        if cycle >= self.cycles {
            return Err(WitnessError::InvalidDimensions {
                label: "Metal stage-1 columns",
                reason: format!("cycle {cycle} is past the columns"),
            });
        }
        // SAFETY: in bounds, and the caller's contract puts the cycle in a
        // block `plan` held, whose `WRITTEN` state `EarlyBlocks::written`
        // acquired from the writer, or in a reclaimed block the joined pass
        // wrote; nobody writes either again.
        Ok(unsafe { unpack_row(&*self.stage1.add(cycle), &*self.stage2.add(cycle)) })
    }

    unsafe fn pack_deferred_block(&self, cycles: Range<usize>, access: &RandomAccessRows) -> bool {
        if cycles.end > self.cycles {
            return false;
        }
        // SAFETY: `cycles` is within `0..self.cycles`, and the caller's contract
        // gives its cycles no other write or read.
        let unfit = unsafe { pack_trace_block(access, cycles, self.stage1, self.stage2) };
        if unfit {
            self.overflow.store(true, Ordering::Relaxed);
        }
        true
    }

    fn deferred_block_shown(&self, cycles: Range<usize>) {
        if let Some(share) = self.share {
            share.mark_block_shown(cycles);
        }
    }

    fn reclaim(&self) -> Option<Range<usize>> {
        self.share?.reclaim()
    }

    fn deferred_sums(&self) -> Result<Option<Vec<AkitaField>>, WitnessError> {
        let Some(share) = self.share else {
            return Ok(None);
        };
        share.end_pass();
        let failed = |reason: String| WitnessError::InvalidDimensions {
            label: "Metal outer uni-skip sums",
            reason,
        };
        let sums = share
            .sums
            .lock()
            .ok()
            .and_then(|mut sums| sums.take())
            .ok_or_else(|| failed("the device's thread was not started".to_owned()))?;
        match sums.recv().map_err(|error| failed(error.to_string()))? {
            Ok(values) => Ok(Some(values)),
            Err(error) => {
                let reason = error.to_string();
                share.record_device_error(error);
                Err(failed(reason))
            }
        }
    }
}

#[derive(Clone)]
struct MetalOuterRemainder {
    context: Arc<SolinasMetal>,
    config: OuterRemainderMetalConfig,
    stage2: (
        ProductRemainderMetalConfig,
        InstructionClaimReductionMetalConfig,
    ),
    instruction_input: InstructionInputMetalConfig,
    registers_read_write: RegistersReadWriteMetalConfig,
    product_tables_pool: ProductTablesPool,
    aux_product_tables_pool: ProductTablesPool,
    #[cfg(test)]
    wait_for_device_claim: bool,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefaultedOuterTables(PrefaultedProductTables);

impl UniskipKernel<AkitaField, OuterRemainder<AkitaField>> for MetalOuterRemainder {
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[AkitaField],
        witness: &dyn JoltWitnessPlane<AkitaField>,
    ) -> Result<(), KernelError<AkitaField>> {
        let cycles = 1usize << log_t;
        let elements = 2 * cycles;
        if self.config.admits(elements) {
            let early_tables = session
                .state::<EarlyOuterColumns>()
                .filter(|early| {
                    early
                        .blocks()
                        .is_some_and(|blocks| blocks.columns.stage1.cycles() == cycles)
                })
                .and_then(EarlyOuterColumns::take_prefaulted_tables);
            if let Some(tables) = early_tables {
                session.park(tables);
            } else {
                match self.context.checkout_or_prefault_product_tables(
                    &self.product_tables_pool,
                    FACTORS,
                    elements,
                ) {
                    Ok(tables) => session.park(PrefaultedOuterTables(tables)),
                    Err(error) if error.is_capacity_error() => {}
                    Err(error) => {
                        tracing::warn!(%error, "Metal outer remainder storage prefault failed");
                    }
                }
            }
        }
        // Start stage 2's auxiliary claim-reduction table prefault at stage 1
        // entry so a cold first proof finishes faulting before stage 2 round 0.
        super::instruction_claim_reduction::prefault_storage(
            &self.context,
            &self.aux_product_tables_pool,
            &self.stage2.1,
            session,
            cycles,
        );
        if self.prepare_with_columns(session, log_t, tau, witness)? {
            return Ok(());
        }
        OptimizedOuterUniskip.prepare(session, log_t, tau, witness)
    }

    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        late_tau: &[AkitaField],
        inputs: &(),
    ) -> Result<UnivariatePoly<AkitaField>, KernelError<AkitaField>> {
        OptimizedOuterUniskip.first_round_poly(session, late_tau, inputs)
    }
}

impl MetalOuterRemainder {
    fn columns_admitted(&self, cycles: usize) -> bool {
        SPARTAN_COLUMNS_SUPPORTED
            && self.config.admits(2 * cycles)
            && self.stage2.0.admits(cycles)
            && self.stage2.1.admits(cycles)
    }

    fn prepare_with_columns(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[AkitaField],
        witness: &dyn JoltWitnessPlane<AkitaField>,
    ) -> Result<bool, KernelError<AkitaField>> {
        let cycles = 1usize << log_t;
        let mut early = session.take::<EarlyOuterColumns>().filter(|early| {
            early
                .blocks()
                .is_some_and(|blocks| blocks.columns.stage1.cycles() == cycles)
        });
        let pending = session
            .take::<PendingOuterColumns>()
            .filter(|columns| columns.stage1.cycles() == cycles);
        if !self.columns_admitted(cycles) {
            return Ok(false);
        }
        let mut pending = match (&early, pending) {
            (Some(_), _) => None,
            (None, Some(pending)) => Some(pending),
            (None, None) => match PendingOuterColumns::prefault(&self.context, cycles) {
                Ok(pending) => Some(pending),
                Err(error) if error.is_capacity_error() => return Ok(false),
                Err(error) => return Err(device_error(error)),
            },
        };
        if let Some(early) = &mut early {
            early.stop_and_join_faulters();
        }
        if let Some(pending) = &mut pending {
            pending.stop_faulter();
        }
        let (stage1_rows, stage2_rows) = match (&early, &mut pending) {
            (Some(early), _) => {
                let Some(blocks) = early.blocks() else {
                    return Ok(false);
                };
                (blocks.stage1, blocks.stage2)
            }
            (None, Some(pending)) => (
                pending
                    .stage1
                    .rows_mut()
                    .map_err(device_error)?
                    .as_mut_ptr(),
                pending
                    .stage2
                    .rows_mut()
                    .map_err(device_error)?
                    .as_mut_ptr(),
            ),
            (None, None) => return Ok(false),
        };
        let finish_columns =
            |early: Option<EarlyOuterColumns>, pending: Option<PendingOuterColumns>| match early {
                Some(early) => early.finish().map(|blocks| blocks.columns),
                None => pending,
            };
        let tau_low = tau.get(..=log_t).unwrap_or_default();
        let (out_point, in_point) = tau_low.split_at(tau_low.len() / 2);
        let share = UniskipShare::new(
            cycles,
            (1usize << in_point.len()) / 2,
            #[cfg(test)]
            self.wait_for_device_claim,
        );
        let shared = if let Some(share) = share.as_ref() {
            let early_blocks = early.as_ref().and_then(EarlyOuterColumns::blocks);
            let (stage1, stage2) = match (&early, &pending) {
                (Some(early), _) => {
                    let Some(blocks) = early.blocks() else {
                        return Ok(false);
                    };
                    (&blocks.columns.stage1, &blocks.columns.stage2)
                }
                (None, Some(pending)) => (&pending.stage1, &pending.stage2),
                (None, None) => return Ok(false),
            };
            let result = scope(|scope| {
                let (sender, receiver) = mpsc::channel();
                *share.sums.lock().unwrap_or_else(PoisonError::into_inner) = Some(receiver);
                let device = Builder::new()
                    .name("metal-uniskip-sums".to_owned())
                    .spawn_scoped(scope, move || {
                        super::raise_calling_thread_class();
                        let _span = tracing::info_span!("MetalOuterUniskip::device_sums").entered();
                        let sums = match in_point.split_last() {
                            Some((&stream, cycle_point)) => {
                                self.context.stage1_uniskip_sums_grouped(
                                    stage1,
                                    stage2,
                                    &EqPolynomial::<AkitaField>::evals(out_point, None),
                                    &EqPolynomial::<AkitaField>::evals(cycle_point, None),
                                    stream,
                                    share.chunk_cycles,
                                    || share.next(),
                                    || share.device_in_flight_limit(),
                                )
                            }
                            None => Err(MetalError::InputTooLong(cycles)),
                        };
                        drop(sender.send(sums));
                    });
                let device = match device {
                    Ok(handle) => handle,
                    Err(error) => {
                        return Err(KernelError::SumcheckKernel(metal_error(&error)));
                    }
                };
                let writer = OuterColumnWriter::new(
                    stage1_rows,
                    stage2_rows,
                    cycles,
                    Some(share),
                    early_blocks,
                );
                let mut abort_guard = ShareAbortGuard::new(share);
                // SAFETY: `writer` is a local passed to this one pass.
                let prepared = unsafe {
                    OptimizedOuterUniskip::prepare_observed(session, log_t, tau, witness, &writer)
                };
                if prepared.is_ok() {
                    abort_guard.disarm();
                    share.end_pass();
                } else {
                    drop(abort_guard);
                }
                if let Err(payload) = device.join() {
                    std::panic::resume_unwind(payload);
                }
                Ok((
                    prepared,
                    writer.overflow.into_inner(),
                    writer.prefix_cycles.into_inner(),
                ))
            });
            match result {
                Ok(outcome) => Some(outcome),
                Err(error) => {
                    let _ = finish_columns(early, pending);
                    return Err(error);
                }
            }
        } else {
            None
        };
        let (written, overflow, prefix_cycles) = match shared {
            Some((Ok(()), false, prefix_cycles)) => {
                (finish_columns(early, pending), false, prefix_cycles)
            }
            // Join any early writer before fallback or error return so no
            // background thread writes concurrently, and propagate any panic.
            Some((prepared, pass_overflow, _)) => {
                let mut written = finish_columns(early, pending);
                if pass_overflow {
                    OptimizedOuterUniskip.prepare(session, log_t, tau, witness)?;
                    (None, true, cycles)
                } else if let Some(share_error) =
                    share.as_ref().and_then(UniskipShare::take_device_error)
                {
                    if !share_error.is_capacity_error() {
                        return Err(device_error(share_error));
                    }
                    if let Some(columns) = written.as_mut() {
                        let s1 = columns.stage1.rows_mut().map_err(device_error)?;
                        let s2 = columns.stage2.rows_mut().map_err(device_error)?;
                        let writer = OuterColumnWriter::new(
                            s1.as_mut_ptr(),
                            s2.as_mut_ptr(),
                            cycles,
                            None,
                            None,
                        );
                        // SAFETY: `writer` is a local passed to this one pass.
                        unsafe {
                            OptimizedOuterUniskip::prepare_observed(
                                session, log_t, tau, witness, &writer,
                            )
                        }?;
                        (
                            written,
                            writer.overflow.into_inner(),
                            writer.prefix_cycles.into_inner(),
                        )
                    } else {
                        OptimizedOuterUniskip.prepare(session, log_t, tau, witness)?;
                        (None, false, cycles)
                    }
                } else {
                    prepared?;
                    (written, false, cycles)
                }
            }
            None => {
                let early_blocks = early.as_ref().and_then(EarlyOuterColumns::blocks);
                let writer =
                    OuterColumnWriter::new(stage1_rows, stage2_rows, cycles, None, early_blocks);
                // SAFETY: `writer` is a local passed to this one pass.
                unsafe {
                    OptimizedOuterUniskip::prepare_observed(session, log_t, tau, witness, &writer)
                }?;
                let overflow = writer.overflow.into_inner();
                let prefix_cycles = writer.prefix_cycles.into_inner();
                (finish_columns(early, pending), overflow, prefix_cycles)
            }
        };
        if let Some(mut written) = written.filter(|_| !overflow) {
            written.stage2.set_prefix_cycles(prefix_cycles);
            let columns = OuterColumns {
                stage1: Arc::new(written.stage1),
                stage2: Arc::new(written.stage2),
            };
            super::stage2_columns::share(session, Arc::clone(&columns.stage2));
            session.park(columns);
        }
        Ok(true)
    }

    fn prefault_stage2(&self, session: &mut ProofSession, cycles: usize) {
        // The columns first: stage 2 writes them before either table.
        if self.stage2.0.admits(cycles)
            && self.stage2.1.admits(cycles)
            && super::stage2_columns::shared(session).is_none()
        {
            super::stage2_columns::prefault(&self.context, session, cycles);
        }
        super::spartan_product::prefault_storage(
            &self.context,
            &self.product_tables_pool,
            &self.stage2.0,
            session,
            cycles,
        );
        super::instruction_claim_reduction::prefault_storage(
            &self.context,
            &self.aux_product_tables_pool,
            &self.stage2.1,
            session,
            cycles,
        );
    }
}

type KernelBox = Box<dyn SumcheckKernel<AkitaField, Relation = OuterRemainder<AkitaField>>>;

impl PrepareKernel<AkitaField, OuterRemainder<AkitaField>> for MetalOuterRemainder {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, OuterRemainder<AkitaField>>,
    ) -> Result<KernelBox, KernelError<AkitaField>> {
        let prefaulted = session
            .take::<PrefaultedOuterTables>()
            .map(|tables| tables.0);
        let elements = 1usize << inputs.relation.rounds();
        if !self.config.admits(elements) {
            return OptimizedOuterRemainder.prepare(session, witness, inputs);
        }
        let _span = tracing::info_span!("MetalOuterRemainder::prepare").entered();
        super::instruction_input::start_trace_plane_touch(
            &self.context,
            self.instruction_input,
            session,
            witness,
        );
        EarlyRegisterRows::begin_stage1(session, witness, self.registers_read_write, &self.context);
        let mut host = OffloadedOuterRemainder::unfilled(session, &inputs)?;
        let columns = session.take::<OuterColumns>();
        let stage2_prefault = if columns.is_none() {
            self.prefault_stage2(session, elements / 2);
            false
        } else {
            true
        };
        let (e_in, e_out) = host.weights();
        let (e_in, e_out) = (e_in.to_vec(), e_out.to_vec());
        let resident = prefaulted.is_some();
        let prepared = self.context.prepare_prefaulted_product_sequence_in_place(
            prefaulted,
            elements,
            FACTORS,
            &e_in,
            &e_out,
            self.config.dispatch,
            |tables| {
                if columns.is_some() {
                    return Ok(());
                }
                let (az, bz) = tables.split_at_mut(elements);
                host.fill(az, bz)
            },
        );
        match prepared {
            Ok(sequence) => {
                let mut sequence = sequence?;
                let mut first_q_evals = None;
                if let Some(columns) = &columns {
                    wake_second_level(session);
                    let (fill_result, early_val_final) = scope(|threads| {
                        let early_val_final = Builder::new()
                            .name("early-ram-val-final".to_owned())
                            .spawn_scoped(threads, || {
                                let _span =
                                    tracing::info_span!("MetalOuterRemainder::early_ram_val_final")
                                        .entered();
                                let val_final = witness
                                    .oracle_table(JoltPolynomialId::Virtual(
                                        JoltVirtualPolynomial::RamValFinal,
                                    ))
                                    .ok()?;
                                let carry = val_final.clone();
                                Some(EarlyRamValFinal { val_final, carry })
                            })
                            .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?;
                        let fill_result = fill_tables(&mut sequence, &host, columns, &e_in, &e_out);
                        let early_val_final = early_val_final
                            .join()
                            .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
                        Ok::<_, KernelError<AkitaField>>((fill_result, early_val_final))
                    })?;
                    if let Some(early) = early_val_final {
                        session.park(early);
                    }
                    match fill_result {
                        Ok(q_evals) => first_q_evals = Some(q_evals),
                        Err(error) if error.is_capacity_error() => return host.into_host(),
                        Err(error) => return Err(device_error(error)),
                    }
                    host.offload_tables();
                }
                if !resident {
                    if let Err(error) = sequence.make_resident() {
                        if !error.is_capacity_error() {
                            return Err(device_error(error));
                        }
                    }
                }
                Ok(Box::new(MetalOuterRemainderKernel {
                    host,
                    cutoff_elements: self.config.cutoff_elements,
                    sequence: Some(sequence),
                    first_q_evals,
                    opening_blocks: None,
                    columns,
                    stage2_prefault: stage2_prefault.then(|| (self.clone(), elements / 2)),
                    context: Arc::clone(&self.context),
                }))
            }
            Err(error) if error.is_capacity_error() => host.into_host(),
            Err(error) => Err(device_error(error)),
        }
    }
}

fn high_lane_scale() -> AkitaField {
    AkitaField::from_u128(1 << 64)
}

fn fill_tables(
    sequence: &mut ProductSequence,
    host: &OffloadedOuterRemainder<AkitaField>,
    columns: &OuterColumns,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
) -> Result<Vec<AkitaField>, MetalError> {
    let _span = tracing::info_span!("MetalOuterRemainder::fill").entered();
    let (forms, constants) = host.input_forms();
    let scale = high_lane_scale();
    let mut weights = Vec::with_capacity(4 * (forms.len() + 3));
    for (input, high) in lane_inputs(forms.len()) {
        let form = forms.get(input).copied().unwrap_or_default();
        weights.extend(form.map(|weight| if high { weight * scale } else { weight }));
    }
    weights.extend(constants);
    sequence.fill_outer_tables(
        &columns.stage1,
        &columns.stage2,
        &weights,
        forms.len() - STAGE1_WORD_LANES + 2,
        host.prefix_cycles(),
        (e_in, e_out),
    )
}

pub(super) fn metal_error(error: &dyn Display) -> SumcheckKernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: error.to_string(),
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalOuterRemainderKernel {
    host: OffloadedOuterRemainder<AkitaField>,
    cutoff_elements: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<ProductSequence>,
    first_q_evals: Option<Vec<AkitaField>>,
    /// Declared ahead of `columns` so dropping joins the worker before column
    /// buffers return to the pool.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    opening_blocks: Option<Stage1OpeningBlocks>,
    columns: Option<OuterColumns>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    stage2_prefault: Option<(MetalOuterRemainder, usize)>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    context: Arc<SolinasMetal>,
}

impl MetalOuterRemainderKernel {
    fn maybe_begin_opening_blocks(&mut self) {
        if self.opening_blocks.is_some() {
            return;
        }
        let (Some(columns), Some(low)) = (&self.columns, self.host.low_cycle_point()) else {
            return;
        };
        let inputs = self.host.input_forms().0.len();
        match self.context.begin_stage1_opening_blocks(
            Arc::clone(&columns.stage1),
            Arc::clone(&columns.stage2),
            EqPolynomial::<AkitaField>::evals(&low, None),
            inputs - STAGE1_WORD_LANES + 2,
            self.host.prefix_cycles(),
        ) {
            Ok(blocks) => self.opening_blocks = Some(blocks),
            Err(error) if error.is_capacity_error() => {}
            Err(error) => {
                tracing::warn!(%error, "Metal stage-1 early opening blocks failed");
            }
        }
    }

    fn device_inputs(&mut self, columns: &OuterColumns) -> Result<Vec<AkitaField>, MetalError> {
        let _span = tracing::info_span!("MetalOuterRemainder::input_sums").entered();
        let point = self.host.cycle_point();
        let (high, low) = point.split_at(point.len() - point.len() / 2);
        let inputs = self.host.input_forms().0.len();
        let e_high = EqPolynomial::<AkitaField>::evals(high, None);
        let sums = match self.opening_blocks.take() {
            Some(blocks) => blocks.finish(&e_high)?,
            None => self
                .context
                .begin_stage1_opening_blocks(
                    Arc::clone(&columns.stage1),
                    Arc::clone(&columns.stage2),
                    EqPolynomial::<AkitaField>::evals(low, None),
                    inputs - STAGE1_WORD_LANES + 2,
                    self.host.prefix_cycles(),
                )?
                .finish(&e_high)?,
        };
        let scale = high_lane_scale();
        let mut values = vec![AkitaField::zero(); inputs];
        for ((input, high), sum) in lane_inputs(inputs).zip(sums) {
            values[input] += if high { sum * scale } else { sum };
        }
        Ok(values)
    }

    fn restore_cpu_tail(
        &mut self,
        sequence: &ProductSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let mut tables = sequence
            .read_current_factor_prefixes()
            .map_err(|error| metal_error(&error))?;
        let (bz, bz_tail) = tables.pop().unwrap_or_default();
        let (az, az_tail) = tables.pop().unwrap_or_default();
        self.host
            .restore_dense_with_suffix(az, az_tail, bz, bz_tail);
        Ok(())
    }
}

pub(super) fn drop_sequence(sequence: ProductSequence) {
    // Pooled sequences return their table buffers without unmapping; drop
    // synchronously so later stages see the populated pool immediately.
    if sequence.is_leased() {
        drop(sequence);
    } else {
        drop_in_background_thread(sequence);
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalOuterRemainderKernel {
    fn num_rounds(&self) -> usize {
        self.host.host_ref().num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self
            .sequence
            .as_ref()
            .is_some_and(|sequence| sequence.current_elements() > self.cutoff_elements)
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
        if let Some(mut sequence) = self.sequence.take() {
            if sequence.current_elements() <= self.cutoff_elements {
                self.restore_cpu_tail(&sequence)?;
                drop_sequence(sequence);
                self.maybe_begin_opening_blocks();
                let poly = self.host.host().prove_round(bind, round, previous_claim)?;
                self.maybe_begin_opening_blocks();
                return Ok(poly);
            }
            let Some(challenge) = bind else {
                if self.host.has_first_message() {
                    self.sequence = Some(sequence);
                    return Ok(self.host.first_message(round, previous_claim)?);
                }
                if let Some(q_evals) = self.first_q_evals.take() {
                    self.sequence = Some(sequence);
                    return Ok(self.host.message(&q_evals, round, previous_claim)?);
                }
                let (e_in, e_out) = self.host.weights();
                let q_evals = sequence
                    .message(e_in, e_out)
                    .map_err(|error| metal_error(&error))?;
                self.sequence = Some(sequence);
                return Ok(self.host.message(&q_evals, round, previous_claim)?);
            };
            let _span = tracing::info_span!(
                "MetalOuterRemainder::round",
                elements = sequence.current_elements()
            )
            .entered();
            self.host.bind_offloaded(challenge)?;
            let (e_in, e_out) = self.host.weights();
            let q_evals = sequence
                .bind_and_message(challenge, e_in, e_out)
                .map_err(|error| metal_error(&error))?;
            let handoff_ready = sequence.current_elements() <= self.cutoff_elements;
            self.sequence = Some(sequence);
            if handoff_ready {
                self.maybe_begin_opening_blocks();
            }
            return Ok(self.host.message(&q_evals, round, previous_claim)?);
        }
        let poly = self.host.host().prove_round(bind, round, previous_claim)?;
        self.maybe_begin_opening_blocks();
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_cpu_tail(&sequence)?;
            drop_sequence(sequence);
        }
        self.host.host().finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalOuterRemainderKernel {
    type Relation = OuterRemainder<AkitaField>;

    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        drop(self.opening_blocks.take());
        if let Some(sequence) = self.sequence.take() {
            drop_sequence(sequence);
        }
        // Stage 3's dense tables take the column buffers' resident pages
        // (the stage-2 columns once stage 2's builds have read them).
        if let Some(columns) = self.columns.take() {
            SpareFieldBuffers::park(session, columns.stage1.spare_buffer());
            SpareFieldBuffers::park(session, columns.stage2.spare_buffer());
        }
        if let Some((slot, cycles)) = self.stage2_prefault.take() {
            slot.prefault_stage2(session, cycles);
        }
        drop_in_background_thread(self);
    }

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        if let Some(columns) = self.columns.clone() {
            match self.device_inputs(&columns) {
                Ok(values) => return self.host.claims_from_inputs(values, inputs),
                Err(error) if error.is_capacity_error() => {}
                Err(error) => return Err(metal_error(&error)),
            }
        }
        self.host.host().output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.host.host_ref().validate_derived_tables(
            relation,
            input_points,
            output_points,
            challenges,
        )
    }
}

#[cfg(all(test, not(feature = "field-inline")))]
#[expect(clippy::expect_used, clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::error::Error;
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc;
    use std::time::Instant;

    use jolt_riscv::{
        Flags as _, JoltInstructionKind, JoltInstructionRow, JoltTraceRow, NormalizedOperands,
        RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite,
    };
    use jolt_witness::RowSource;

    use super::super::solinas::fault_injection::FailNextCommitGuard;
    use super::super::MetalConfig;
    use super::*;
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};

    fn tau_vec(len: usize) -> Vec<AkitaField> {
        (0..len)
            .map(|i| AkitaField::from_u64(101 + 17 * i as u64))
            .collect()
    }

    fn cpu_first_round_poly(
        witness: &dyn JoltWitnessPlane<AkitaField>,
        log_t: usize,
        tau: &[AkitaField],
    ) -> UnivariatePoly<AkitaField> {
        let mut session = ProofSession::default();
        OptimizedOuterUniskip
            .prepare(&mut session, log_t, tau, witness)
            .unwrap();
        OptimizedOuterUniskip
            .first_round_poly(&mut session, &tau[log_t + 1..], &())
            .unwrap()
    }

    fn park_stopped_early(
        context: &Arc<SolinasMetal>,
        cycles: usize,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        session: &mut ProofSession,
    ) {
        let early = EarlyOuterColumns::begin(
            Arc::clone(context),
            PendingOuterColumns::prefault(context, cycles).unwrap(),
            witness.random_access().unwrap(),
            Duration::from_secs(10),
        )
        .unwrap();
        early.signal_stop();
        session.park(early);
    }

    fn extract_outer_columns(
        mut session: ProofSession,
    ) -> (Vec<Stage1ColumnRow>, Vec<Stage2ColumnRow>) {
        let outer = session
            .take::<OuterColumns>()
            .expect("run parked OuterColumns");
        drop(session);
        (
            Arc::try_unwrap(outer.stage1)
                .ok()
                .unwrap()
                .rows_mut()
                .unwrap()
                .to_vec(),
            Arc::try_unwrap(outer.stage2)
                .ok()
                .unwrap()
                .rows_mut()
                .unwrap()
                .to_vec(),
        )
    }

    type Regs = (Option<(u8, u64)>, Option<(u8, u64)>, Option<(u8, u64, u64)>);

    fn mk_row(
        kind: JoltInstructionKind,
        address: usize,
        (rs1, rs2, rd): Regs,
        imm: i128,
        ram: RamAccess,
        bpc: u32,
    ) -> Result<JoltTraceRow, Box<dyn Error>> {
        Ok(JoltTraceRow::new(
            JoltInstructionRow {
                instruction_kind: kind,
                address,
                operands: NormalizedOperands {
                    rd: rd.map(|(r, _, _)| r),
                    rs1: rs1.map(|(r, _)| r),
                    rs2: rs2.map(|(r, _)| r),
                    imm,
                },
                virtual_sequence_remaining: None,
                is_first_in_sequence: matches!(ram, RamAccess::NoOp) && rs2.is_some(),
                is_compressed: imm < 0,
            },
            RegisterState {
                rs1: rs1.map(|(register, value)| RegisterRead { register, value }),
                rs2: rs2.map(|(register, value)| RegisterRead { register, value }),
                rd: rd.map(|(register, pre_value, post_value)| RegisterWrite {
                    register,
                    pre_value,
                    post_value,
                }),
            },
            ram,
            bpc,
        )?)
    }

    fn unfit_unexpanded_pc_row() -> JoltTraceRow {
        mk_row(
            JoltInstructionKind::ADDI,
            0x1_0000_0008,
            (Some((2, 5)), None, Some((1, 8, 11))),
            3,
            RamAccess::NoOp,
            3,
        )
        .unwrap()
    }

    // An unexpanded PC above `u32::MAX` forces fallback, which must not wait on stage 1's own block claim.
    #[test]
    fn early_columns_fallback_on_unfit_row_matches_cpu() {
        let (log_t, cycles) = (12usize, 1usize << 12);
        let mut rows = mixed_rows(3000);
        rows[2000] = unfit_unexpanded_pc_row();
        let tau = tau_vec(log_t + 2);
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, false);
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            with_trace_backend(log_t, 4, rows, |witness, _| {
                let expected = cpu_first_round_poly(witness, log_t, &tau);
                let mut session = ProofSession::default();
                park_stopped_early(&context, cycles, witness, &mut session);
                let actual = slot
                    .prepare_with_columns(&mut session, log_t, &tau, witness)
                    .and_then(|used| {
                        assert!(used);
                        assert!(session.take::<OuterColumns>().is_none());
                        slot.first_round_poly(&mut session, &tau[log_t + 1..], &())
                    });
                let _ = tx.send(actual.map(|poly| (poly, expected)));
            });
        });
        let (actual, expected) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("prepare_with_columns hung in fallback with EarlyOuterColumns")
            .expect("fallback should succeed");
        handle.join().expect("worker thread panicked");
        assert_eq!(actual, expected);
    }

    #[test]
    fn uniskip_share_abort_suppresses_partial_chunks() {
        let share = Arc::new(UniskipShare::new(1 << 22, 1 << 10, false).unwrap());
        share.written[0].store(1 << 10, Ordering::Release);
        let consumer_share = Arc::clone(&share);
        let consumer = std::thread::spawn(move || consumer_share.next());
        let mut state = share.state.lock().unwrap();
        while !state.waiting_in_next {
            state = share.signal.wait(state).unwrap();
        }
        drop(state);
        share.abort();
        assert_eq!(consumer.join().unwrap(), None);
    }

    #[test]
    fn uniskip_share_claims_out_of_order_chunks_exactly_once() {
        let chunk = UniskipShare::CHUNK_CYCLES;
        let share = Arc::new(UniskipShare::new(chunk * 4, 1 << 10, false).unwrap());
        share.mark_block_shown(chunk * 2..chunk * 3);
        let first = share.next().expect("ready chunk 2 should be claimed");
        assert_eq!(first, chunk * 2..chunk * 3);
        share.mark_block_shown(0..chunk);
        share.mark_block_shown(chunk..chunk + (1 << 10));
        share.end_pass();
        let mut claimed = vec![first];
        while let Some(range) = share.reclaim() {
            claimed.push(range);
        }
        while let Some(range) = share.next() {
            claimed.push(range);
        }
        claimed.sort_by_key(|range| range.start);
        assert_eq!(
            claimed,
            vec![0..chunk, chunk..chunk + (1 << 10), chunk * 2..chunk * 3]
        );
    }

    #[test]
    fn early_outer_columns_prefaults_and_reuses_pooled_tables() {
        let (log_t, cycles) = (10usize, 1usize << 10);
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        with_trace_backend(log_t, 4, mixed_rows(700), |witness, _| {
            let access = witness.random_access().unwrap();
            for prewarm_pool in [false, true] {
                let pool = ProductTablesPool::default();
                if prewarm_pool {
                    drop(
                        context
                            .prefault_pooled_product_tables(&pool, FACTORS, 2 * cycles)
                            .unwrap(),
                    );
                }
                let mut early = EarlyOuterColumns::begin_with_pool(
                    Arc::clone(&context),
                    PendingOuterColumns::prefault(&context, cycles).unwrap(),
                    access.clone(),
                    Duration::ZERO,
                    Some(pool.clone()),
                )
                .unwrap();
                assert!(early.jobs.join_all().is_none());
                let tables = early.take_prefaulted_tables().expect("pooled tables ready");
                assert!(early.take_prefaulted_tables().is_none());
                drop((early, tables));
                assert!(context
                    .try_checkout_pooled_product_tables(&pool, FACTORS, 2 * cycles)
                    .unwrap()
                    .is_some());
            }
        });
    }

    #[test]
    fn stage1_uniskip_device_matches_cpu_across_tile_shapes() {
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, true);
        for (log_t, active_rows, zero_one_tau) in [
            (10usize, 700usize, false),
            (11, 1500, false),
            (14, 12_000, false),
            (14, 12_000, true),
        ] {
            let split = log_t.div_ceil(2);
            let tau: Vec<AkitaField> = (0..log_t + 2)
                .map(|i| {
                    if zero_one_tau && (i < 2 || (i >= split && i < split + 2)) {
                        AkitaField::from_u64((i % 2) as u64)
                    } else {
                        AkitaField::from_u64(101 + 17 * i as u64)
                    }
                })
                .collect();
            with_trace_backend(log_t, 4, mixed_rows(active_rows), |witness, _| {
                let expected = cpu_first_round_poly(witness, log_t, &tau);
                let mut session = ProofSession::default();
                park_stopped_early(&context, 1usize << log_t, witness, &mut session);
                assert!(slot
                    .prepare_with_columns(&mut session, log_t, &tau, witness)
                    .unwrap());
                assert_eq!(
                    slot.first_round_poly(&mut session, &tau[log_t + 1..], &())
                        .unwrap(),
                    expected
                );
            });
        }
    }

    #[test]
    fn prepare_with_columns_error_aborts_share_and_returns_err() {
        let (log_t, cycles) = (12usize, 1usize << 12);
        // `bad_tau` of length `log_t + 1` gives the device thread a valid `tau_low`
        // so it blocks in `UniskipShare::next()` while `prepare_observed` rejects it.
        let bad_tau = tau_vec(log_t + 1);
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, false);
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let outcome = with_trace_backend(log_t, 4, mixed_rows(3000), |witness, _| {
                let mut session = ProofSession::default();
                park_stopped_early(&context, cycles, witness, &mut session);
                slot.prepare_with_columns(&mut session, log_t, &bad_tau, witness)
            });
            let _ = tx.send(outcome);
        });
        let err = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("prepare_with_columns hung waiting on UniskipShare::next after error")
            .unwrap_err();
        handle.join().expect("worker thread panicked");
        assert!(matches!(err, KernelError::InvariantViolation { .. }));
    }

    #[test]
    fn device_uniskip_command_failure_propagates_error_without_hanging() {
        let (log_t, cycles) = (12usize, 1usize << 12);
        let tau = tau_vec(log_t + 2);
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, true);
        with_trace_backend(log_t, 4, mixed_rows(3000), |witness, _| {
            let mut session = ProofSession::default();
            park_stopped_early(&context, cycles, witness, &mut session);
            let fail = FailNextCommitGuard::fail_all(&context);
            let err = slot
                .prepare_with_columns(&mut session, log_t, &tau, witness)
                .unwrap_err();
            assert!(fail.injected_count() >= 1);
            assert!(matches!(
                err,
                KernelError::Device { source } if source.is::<MetalError>()
            ));
        });
    }

    #[test]
    fn early_writer_panic_does_not_strand_written_and_propagates() {
        let (log_t, cycles) = (12usize, 1usize << 12);
        let tau = tau_vec(log_t + 2);
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, false);
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let outcome = with_trace_backend(log_t, 4, mixed_rows(3000), |witness, _| {
                let early = EarlyOuterColumns::begin_inner(
                    Arc::clone(&context),
                    PendingOuterColumns::prefault(&context, cycles).unwrap(),
                    witness.random_access().unwrap(),
                    Duration::from_secs(10),
                    None,
                    Some(0),
                )
                .unwrap();
                let deadline = Instant::now() + Duration::from_secs(2);
                while !early.blocks().unwrap().panic_fired.load(Ordering::Acquire) {
                    assert!(
                        Instant::now() < deadline,
                        "early writer never claimed block 0"
                    );
                    std::thread::yield_now();
                }
                let mut session = ProofSession::default();
                session.park(early);
                let payload = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    slot.prepare_with_columns(&mut session, log_t, &tau, witness)
                }))
                .expect_err("expected early-writer panic to propagate");
                let message = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_default();
                (session.take::<OuterColumns>().is_some(), message)
            });
            let _ = tx.send(outcome);
        });
        let (has_columns, message) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("prepare_with_columns hung waiting on panicked early writer");
        handle.join().expect("worker thread panicked");
        assert!(!has_columns);
        assert!(message.contains("injected early-writer panic on block 0"));
    }

    #[test]
    fn begin_head_start_reused_dirty_pool_buffers_match_fresh_buffers() {
        let (log_t, cycles) = (12usize, 1usize << 12);
        let tau = tau_vec(log_t + 2);
        let metal = MetalBackend::new(MetalConfig::default()).expect("Metal backend available");
        for physical_rows in [3000, cycles] {
            let slot = test_slot(&metal.context, false);
            with_trace_backend(log_t, 4, mixed_rows(physical_rows), |witness, _| {
                let expected_poly = cpu_first_round_poly(witness, log_t, &tau);
                let access = witness.random_access().unwrap();

                let mut fresh_session = ProofSession::default();
                fresh_session.park(PendingOuterColumns::prefault(&metal.context, cycles).unwrap());
                assert!(slot
                    .prepare_with_columns(&mut fresh_session, log_t, &tau, witness)
                    .unwrap());
                let (fresh_s1, fresh_s2) = extract_outer_columns(fresh_session);

                let mut dirty = PendingOuterColumns::prefault(&metal.context, cycles).unwrap();
                const SENTINEL: u64 = 0xA5A5_A5A5_A5A5_A5A5;
                dirty
                    .stage1
                    .rows_mut()
                    .unwrap()
                    .as_flattened_mut()
                    .fill(SENTINEL);
                dirty
                    .stage2
                    .rows_mut()
                    .unwrap()
                    .as_flattened_mut()
                    .fill(SENTINEL);
                let pool = Arc::clone(&metal.outer_workspace);
                bind_column_pair_lease(&mut dirty.stage1, &mut dirty.stage2, |stage1, stage2| {
                    Arc::new(ColumnLease {
                        buffers: Some(ColumnBuffers {
                            cycles,
                            stage1,
                            stage2,
                        }),
                        pool,
                    })
                });
                drop(dirty);

                let reused =
                    PendingOuterColumns::mapped(&metal.context, &metal.outer_workspace, cycles)
                        .expect("mapped checks out pooled buffers");
                *metal.outer_head_start.lock().unwrap() = Some(HeadStart {
                    cycles,
                    columns: Some(reused),
                });
                let mut dirty_session = ProofSession::default();
                begin_head_start(&metal, &mut dirty_session, Some(&access));
                assert!(dirty_session.state::<EarlyOuterColumns>().is_some());
                assert!(slot
                    .prepare_with_columns(&mut dirty_session, log_t, &tau, witness)
                    .unwrap());
                assert_eq!(
                    slot.first_round_poly(&mut dirty_session, &tau[log_t + 1..], &())
                        .unwrap(),
                    expected_poly
                );
                let (dirty_s1, dirty_s2) = extract_outer_columns(dirty_session);
                assert_eq!((dirty_s1, dirty_s2), (fresh_s1, fresh_s2));
            });
        }
    }

    #[test]
    fn faulter_interleaving_with_padded_tail_matches_host_fill() {
        let (log_t, cycles) = (14usize, 1usize << 14);
        let block_cycles = pass_block_cycles(cycles);
        let partial_block = 111usize;
        let physical_rows = partial_block * block_cycles + block_cycles / 2 + 7;
        let tau = tau_vec(log_t + 2);
        let metal = MetalBackend::production().expect("Metal device available");
        let slot = test_slot(&metal.context, false);
        with_trace_backend(log_t, 4, mixed_rows(physical_rows), |witness, _| {
            let access = witness.random_access().unwrap();
            let mut fresh = ProofSession::default();
            fresh.park(PendingOuterColumns::prefault(&metal.context, cycles).unwrap());
            assert!(slot
                .prepare_with_columns(&mut fresh, log_t, &tau, witness)
                .unwrap());
            let expected_poly = slot
                .first_round_poly(&mut fresh, &tau[log_t + 1..], &())
                .unwrap();
            let (fresh_s1, fresh_s2) = extract_outer_columns(fresh);
            assert!(
                fresh_s1[partial_block * block_cycles][0] != 0
                    || fresh_s2[partial_block * block_cycles][0] != 0
            );

            let mut faulted = PendingOuterColumns::allocate(&metal.context, cycles).unwrap();
            faulted.start_background_faulter_inner(cycles, 0, Duration::from_millis(12));
            std::thread::sleep(Duration::from_millis(2));
            let mut session = ProofSession::default();
            session.park(
                EarlyOuterColumns::begin(
                    Arc::clone(&metal.context),
                    faulted,
                    access,
                    Duration::ZERO,
                )
                .unwrap(),
            );
            assert!(slot
                .prepare_with_columns(&mut session, log_t, &tau, witness)
                .unwrap());
            assert_eq!(
                slot.first_round_poly(&mut session, &tau[log_t + 1..], &())
                    .unwrap(),
                expected_poly
            );
            assert_eq!(extract_outer_columns(session), (fresh_s1, fresh_s2));
        });
    }

    #[test]
    fn pack_trace_row_and_block_match_spartan_outer_row_for_every_instruction(
    ) -> Result<(), Box<dyn Error>> {
        let (rs1, rs2, rd) = (
            0x8123_4567_89ab_cdefu64,
            0xf000_0000_0000_0020u64,
            0xdead_beef_cafe_babeu64,
        );
        let mut rows = Vec::new();
        for &imm in &[32i128, -32i128] {
            for &kind in JoltInstructionKind::ALL {
                let lowered = JoltInstruction::from(JoltInstructionRow {
                    instruction_kind: kind,
                    address: 0x1000,
                    operands: NormalizedOperands::default(),
                    virtual_sequence_remaining: None,
                    is_first_in_sequence: false,
                    is_compressed: false,
                });
                let (cf, inf) = (lowered.circuit_flags(), lowered.instruction_flags());
                let row = if inf.get(InstructionFlags::IsNoop) {
                    JoltTraceRow::default()
                } else if cf.get(CircuitFlags::Load) {
                    mk_row(
                        kind,
                        0x2004,
                        (Some((1, rs1)), None, Some((3, 0x55, rd))),
                        imm,
                        RamAccess::Read(RamRead {
                            address: 0x4000,
                            value: rd,
                        }),
                        7,
                    )?
                } else if cf.get(CircuitFlags::Store) {
                    mk_row(
                        kind,
                        0x2008,
                        (Some((1, rs1)), Some((2, rs2)), None),
                        imm,
                        RamAccess::Write(RamWrite {
                            address: 0x4008,
                            pre_value: 0x66,
                            post_value: rs2,
                        }),
                        9,
                    )?
                } else {
                    mk_row(
                        kind,
                        0x200c,
                        (Some((1, rs1)), Some((2, rs2)), Some((3, 0x77, rd))),
                        imm,
                        RamAccess::NoOp,
                        11,
                    )?
                };
                rows.push(row);
            }
        }
        rows.push(mk_row(
            JoltInstructionKind::ADDI,
            0x2010,
            (None, None, None),
            17,
            RamAccess::NoOp,
            13,
        )?);
        rows.push(mk_row(
            JoltInstructionKind::LD,
            0x2014,
            (Some((1, rs1)), None, None),
            8,
            RamAccess::Read(RamRead {
                address: 0x4010,
                value: 0,
            }),
            15,
        )?);
        rows.push(unfit_unexpanded_pc_row());
        rows.push(JoltTraceRow::default());

        let physical_len = rows.len();
        let log_t = physical_len.next_power_of_two().trailing_zeros() as usize + 1;
        let cycles = 1usize << log_t;
        let mut check: Result<(), Box<dyn Error>> = Ok(());
        with_trace_backend(log_t, 4, rows, |witness, _| {
            check = (|| -> Result<(), Box<dyn Error>> {
                let access = witness.random_access().ok_or("random access unavailable")?;
                let mut got_s1 = vec![Stage1ColumnRow::default(); cycles];
                let mut got_s2 = vec![Stage2ColumnRow::default(); cycles];
                let split = physical_len - 2;
                // SAFETY: `got_s1`/`got_s2` have length `cycles` with exclusive access.
                let unfit_fast = unsafe {
                    pack_trace_block(&access, 0..split, got_s1.as_mut_ptr(), got_s2.as_mut_ptr())
                };
                // SAFETY: `got_s1`/`got_s2` have length `cycles` with exclusive access.
                let unfit_tail = unsafe {
                    pack_trace_block(
                        &access,
                        split..cycles,
                        got_s1.as_mut_ptr(),
                        got_s2.as_mut_ptr(),
                    )
                };
                let mut expected_unfit_fast = false;
                for cycle in 0..cycles {
                    let ((exp_s1, exp_s2), exp_unfit) =
                        pack_row(&access.window::<SpartanOuterRow>(cycle)?);
                    if cycle < split {
                        expected_unfit_fast |= exp_unfit;
                    }
                    if !exp_unfit {
                        assert_eq!(
                            (got_s1[cycle], got_s2[cycle]),
                            (exp_s1, exp_s2),
                            "cycle {cycle}"
                        );
                    }
                }
                assert_eq!(unfit_fast, expected_unfit_fast);
                assert!(unfit_tail);
                Ok(())
            })();
        });
        check
    }
}

#[cfg(all(test, feature = "field-inline"))]
#[expect(clippy::expect_used, reason = "test module")]
mod tests {
    use super::*;
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};

    #[test]
    fn field_inline_declines_outer_device_columns() {
        let log_t = 12;
        let tau = vec![AkitaField::from_u64(7); log_t + 2];
        let context = Arc::new(SolinasMetal::for_akita().expect("Metal device available"));
        let slot = test_slot(&context, false);
        with_trace_backend(log_t, 4, mixed_rows(1), |witness, _| {
            let mut session = ProofSession::default();
            assert!(!slot
                .prepare_with_columns(&mut session, log_t, &tau, witness)
                .expect("field-inline must decline before reading the witness"));
        });
    }
}

#[cfg(test)]
fn test_slot(context: &Arc<SolinasMetal>, wait_for_device_claim: bool) -> MetalOuterRemainder {
    MetalOuterRemainder {
        context: Arc::clone(context),
        config: OuterRemainderMetalConfig {
            trace_cutoff_elements: 1 << 8,
            cutoff_elements: 1 << 4,
            dispatch: ProductSequenceConfig::default(),
        },
        stage2: (
            ProductRemainderMetalConfig {
                trace_cutoff_elements: 1 << 8,
                cutoff_elements: 1 << 4,
                dispatch: ProductSequenceConfig::default(),
            },
            InstructionClaimReductionMetalConfig {
                trace_cutoff_elements: 1 << 8,
                cutoff_elements: 1 << 4,
                dispatch: ProductSequenceConfig::default(),
            },
        ),
        instruction_input: InstructionInputMetalConfig::default(),
        registers_read_write: RegistersReadWriteMetalConfig::default(),
        product_tables_pool: ProductTablesPool::default(),
        aux_product_tables_pool: ProductTablesPool::default(),
        wait_for_device_claim,
    }
}
