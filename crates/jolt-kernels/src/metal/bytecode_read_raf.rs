use std::ops::RangeInclusive;
use std::panic;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{self, Builder, JoinHandle};

use jolt_akita::AkitaField;
use jolt_field::{One, Zero};
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeReadRafAddressPhase;
use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
use jolt_witness::JoltWitnessPlane;

use super::instruction_ra_virtualization::InstructionRaVirtualizationMetalConfig;
use super::solinas::{
    FusedColumns, FusedEqTerms, MetalError, PrefaultedProductTables, ProductSequence,
    ProductSequenceConfig, SolinasMetal, SpareProductTables,
};
use super::spartan_product::metal_error;
use super::MetalBackend;
use crate::optimized::bytecode_read_raf::{bytecode_cycle_column, BytecodeCycleHost, ColumnsPoll};
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::optimized::support::{run_in_head_start_pool, HeadStartQos};
use crate::optimized::{OptimizedBytecodeReadRafAddress, OptimizedBytecodeReadRafCycle};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BytecodeReadRafMetalConfig {
    pub trace_cutoff_elements: usize,
    pub cutoff_elements: usize,
    pub dispatch: ProductSequenceConfig,
}

impl Default for BytecodeReadRafMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 14,
            cutoff_elements: 1 << 10,
            dispatch: ProductSequenceConfig {
                message_threads_per_threadgroup: Some(256),
                transition_threads_per_threadgroup: Some(256),
            },
        }
    }
}

const PREWARMED_FACTORS: RangeInclusive<usize> = 4..=9;
// Matches `FusedEqTerms::device_layout`'s 4-bit term-count fields.
const MAX_FUSED_EQ_TERMS: usize = 15;

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if metal.config.bytecode_read_raf.trace_cutoff_elements != usize::MAX {
        for factors in PREWARMED_FACTORS {
            if let Err(error) = metal
                .context
                .prewarm_fused_product_pipelines(factors)
                .and_then(|()| metal.context.prewarm_touch_pages())
            {
                tracing::warn!(%error, factors, "Metal bytecode cycle pipeline prewarm failed");
            }
        }
    }
    backend.bytecode_read_raf_address = Box::new(MetalBytecodeReadRafAddress {
        context: Arc::clone(&metal.context),
        config: metal.config.bytecode_read_raf,
        instruction_ra: metal.config.instruction_ra_virtualization,
    });
    backend.bytecode_read_raf_cycle = Box::new(MetalBytecodeReadRafCycle {
        context: Arc::clone(&metal.context),
        config: metal.config.bytecode_read_raf,
    });
}

struct MetalBytecodeReadRafAddress {
    context: Arc<SolinasMetal>,
    config: BytecodeReadRafMetalConfig,
    instruction_ra: InstructionRaVirtualizationMetalConfig,
}

impl PrepareKernel<AkitaField, BytecodeReadRafAddressPhase<AkitaField>>
    for MetalBytecodeReadRafAddress
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, BytecodeReadRafAddressPhase<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = BytecodeReadRafAddressPhase<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        self.instruction_ra
            .begin_early_message(&self.context, session);
        let dimensions = inputs.relation.dimensions();
        let trace_elements = 1usize << dimensions.log_t();
        let factors = 3 + dimensions.num_committed_ra_polys();
        if trace_elements >= 8
            && trace_elements >= self.config.trace_cutoff_elements
            && trace_elements >= 4 * self.config.cutoff_elements
            && PREWARMED_FACTORS.contains(&factors)
        {
            let tables = session
                .take::<SpareProductTables>()
                .and_then(|spare| spare.for_tables(factors, trace_elements / 2))
                .or_else(|| {
                    self.context
                        .prefault_product_tables(factors, trace_elements / 2)
                        .ok()
                });
            if let Some(tables) = tables {
                session.park(tables);
            }
        }
        OptimizedBytecodeReadRafAddress.prepare(session, witness, inputs)
    }
}

type PendingColumns = (Arc<SolinasMetal>, Arc<ConstantSuffix<InstructionCycleRow>>);

enum DeferredColumnsJob {
    Running(JoinHandle<Result<FusedColumns, MetalError>>),
    SpawnFailed(String),
}

enum ColumnsFillState {
    Ready(FusedColumns),
    Failed(String),
    Unavailable,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct DeferredBytecodeColumns {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pending: Mutex<Option<PendingColumns>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    running: Mutex<Option<DeferredColumnsJob>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    filled: Arc<OnceLock<ColumnsFillState>>,
    cycles: usize,
}

struct NotifyColumnsOnDrop<F: FnOnce()> {
    filled: Arc<OnceLock<ColumnsFillState>>,
    notify: Arc<Mutex<Option<F>>>,
}

impl<F: FnOnce()> Drop for NotifyColumnsOnDrop<F> {
    fn drop(&mut self) {
        let _ = self.filled.set(if thread::panicking() {
            ColumnsFillState::Failed("bytecode columns fill panicked".to_owned())
        } else {
            ColumnsFillState::Unavailable
        });
        if let Some(notify) = self
            .notify
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            notify();
        }
    }
}

impl DeferredBytecodeColumns {
    pub(super) fn new(
        context: Arc<SolinasMetal>,
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    ) -> Self {
        Self {
            cycles: rows.len(),
            pending: Mutex::new(Some((context, rows))),
            running: Mutex::new(None),
            filled: Arc::new(OnceLock::new()),
        }
    }

    pub(super) fn start_with_notify(&self, on_done: impl FnOnce() + Send + 'static) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        let mut running = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        let Some((context, rows)) = pending.take() else {
            if running.is_none() {
                let _ = self.filled.set(ColumnsFillState::Unavailable);
            }
            on_done();
            return;
        };
        let notify = Arc::new(Mutex::new(Some(on_done)));
        let worker_notify = Arc::clone(&notify);
        let worker_filled = Arc::clone(&self.filled);
        *running = Some(
            match Builder::new()
                .name("bytecode-columns".to_owned())
                .spawn(move || {
                    let _notify = NotifyColumnsOnDrop {
                        filled: Arc::clone(&worker_filled),
                        notify: worker_notify,
                    };
                    let _span =
                        tracing::info_span!("MetalBytecodeReadRafCycle::early_columns").entered();
                    let columns = run_in_head_start_pool(HeadStartQos::Default, || {
                        let prefix_len = rows.prefix_len();
                        let reps = rows.representatives();
                        let suffix = reps.get(prefix_len).map_or((0, 0), bytecode_cycle_column);
                        context.fill_fused_columns_with_suffix(
                            rows.len(),
                            prefix_len,
                            suffix,
                            |cycle| bytecode_cycle_column(&reps[cycle]),
                        )
                    });
                    let state = match &columns {
                        Ok(columns) => ColumnsFillState::Ready(columns.clone()),
                        Err(error) if error.is_capacity_error() => ColumnsFillState::Unavailable,
                        Err(error) => ColumnsFillState::Failed(error.to_string()),
                    };
                    let _ = worker_filled.set(state);
                    columns
                }) {
                Ok(handle) => DeferredColumnsJob::Running(handle),
                Err(error) => {
                    let message = format!("failed to spawn bytecode columns fill: {error}");
                    let _ = self.filled.set(ColumnsFillState::Failed(message.clone()));
                    if let Some(on_done) =
                        notify.lock().unwrap_or_else(PoisonError::into_inner).take()
                    {
                        on_done();
                    }
                    DeferredColumnsJob::SpawnFailed(message)
                }
            },
        );
    }

    pub(super) fn filled(&self) -> Option<FusedColumns> {
        match self.poll_columns() {
            ColumnsPoll::Ready(columns) => Some(columns),
            ColumnsPoll::Failed(_) | ColumnsPoll::Unavailable | ColumnsPoll::Pending => None,
        }
    }

    pub(super) fn poll_columns(&self) -> ColumnsPoll {
        match self.filled.get() {
            Some(ColumnsFillState::Ready(columns)) => ColumnsPoll::Ready(columns.clone()),
            Some(ColumnsFillState::Failed(message)) => ColumnsPoll::Failed(message.clone()),
            Some(ColumnsFillState::Unavailable) => ColumnsPoll::Unavailable,
            None => ColumnsPoll::Pending,
        }
    }

    fn finish(&self, cycles: usize) -> Result<Option<FusedColumns>, MetalError> {
        if self.cycles != cycles {
            return Ok(None);
        }
        let Some(job) = self
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        else {
            return Ok(None);
        };
        match job {
            DeferredColumnsJob::Running(handle) => match handle.join() {
                Ok(columns) => columns.map(Some),
                Err(payload) => panic::resume_unwind(payload),
            },
            DeferredColumnsJob::SpawnFailed(message) => {
                Err(MetalError::BytecodeColumnsSpawn(message))
            }
        }
    }
}

impl Drop for DeferredBytecodeColumns {
    fn drop(&mut self) {
        if let Some(DeferredColumnsJob::Running(fill)) = self
            .running
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            if let Err(payload) = fill.join() {
                if !thread::panicking() {
                    panic::resume_unwind(payload);
                }
            }
        }
    }
}

struct MetalBytecodeReadRafCycle {
    context: Arc<SolinasMetal>,
    config: BytecodeReadRafMetalConfig,
}

impl PrepareKernel<AkitaField, BytecodeReadRafCycle<AkitaField>> for MetalBytecodeReadRafCycle {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, BytecodeReadRafCycle<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = BytecodeReadRafCycle<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let trace_elements = 1usize << inputs.relation.dimensions().log_t();
        // Taken before any return so CPU paths release the storage.
        let prefaulted = session.take::<PrefaultedProductTables>();
        let cpu = OptimizedBytecodeReadRafCycle::metal_prepare(session, witness, inputs)?;
        let factors = cpu.metal_factor_count().filter(|factors| {
            trace_elements >= 8
                && trace_elements >= self.config.trace_cutoff_elements
                && self.config.cutoff_elements <= trace_elements / 4
                && PREWARMED_FACTORS.contains(factors)
        });
        let gather = cpu.metal_gather().filter(|gather| {
            gather.chunk_bits > 0
                && gather.combined.0.len() <= MAX_FUSED_EQ_TERMS
                && gather.fused_combined.len() <= MAX_FUSED_EQ_TERMS
        });
        let (Some(factors), Some(gather)) = (factors, gather) else {
            return Ok(cpu.into_kernel());
        };
        let (e_in, e_out) = unit_weights(trace_elements / 2, trace_elements / 2);
        let cpu_elements = 1 << self.config.cutoff_elements.max(2).ilog2();
        let alignment = (2 * (trace_elements / cpu_elements)).max(trace_elements / e_out.len());
        let live = gather.prefix_len().max(1).div_ceil(alignment) * alignment;
        let sequence = (|| {
            let columns = match session.take::<Arc<DeferredBytecodeColumns>>() {
                Some(deferred) => deferred.finish(trace_elements)?,
                None => None,
            };
            let columns = match columns {
                Some(columns) => columns,
                None => self
                    .context
                    .fill_fused_columns(trace_elements, |cycle| gather.column(cycle))?,
            };
            let _span = tracing::info_span!("MetalBytecodeReadRafCycle::prepare").entered();
            self.context.prepare_fused_gathered_product_sequence(
                prefaulted,
                trace_elements,
                factors - 3,
                gather.chunk_bits,
                columns,
                &FusedEqTerms {
                    low_bits: gather.low_bits,
                    first: &gather.combined.0,
                    first_excess: gather.combined.1,
                    second: &gather.fused_combined,
                },
                &gather.tables,
                &e_in,
                &e_out,
                self.config.dispatch,
            )
        })();
        match sequence {
            Ok(mut sequence) => {
                sequence.set_bytecode_prefix(live);
                Ok(Box::new(MetalBytecodeReadRafCycleKernel {
                    cpu,
                    config: self.config,
                    factors,
                    sequence: Some(sequence),
                }))
            }
            Err(error) if error.is_capacity_error() => Ok(cpu.into_kernel()),
            Err(error) => Err(KernelError::SumcheckKernel(metal_error(&error))),
        }
    }
}

fn unit_weights(pairs: usize, live_pairs: usize) -> (Vec<AkitaField>, Vec<AkitaField>) {
    let e_in = 1
        << pairs
            .trailing_zeros()
            .div_ceil(2)
            .min(live_pairs.trailing_zeros());
    (
        vec![AkitaField::one(); e_in],
        vec![AkitaField::one(); live_pairs / e_in],
    )
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalBytecodeReadRafCycleKernel {
    cpu: BytecodeCycleHost<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    config: BytecodeReadRafMetalConfig,
    factors: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<ProductSequence>,
}

impl MetalBytecodeReadRafCycleKernel {
    fn restore_cpu_tail(
        &mut self,
        sequence: &ProductSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let _span = tracing::info_span!("MetalBytecodeReadRafCycle::readback").entered();
        let mut tables =
            vec![vec![AkitaField::zero(); sequence.bytecode_prefix_elements()]; self.factors];
        sequence
            .read_current_factor_tables(&mut tables)
            .map_err(|error| metal_error(&error))?;
        self.cpu
            .metal_restore(tables, sequence.current_elements())
            .ok_or_else(|| metal_error(&"bytecode cycle readback has the wrong shape"))
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalBytecodeReadRafCycleKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.kernel_ref().num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self
            .sequence
            .as_ref()
            .is_some_and(|s| s.current_elements() > self.config.cutoff_elements)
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
            if sequence.current_elements() <= self.config.cutoff_elements {
                self.restore_cpu_tail(&sequence)?;
                return self.cpu.kernel().prove_round(bind, round, previous_claim);
            }
            let _span = tracing::info_span!(
                "MetalBytecodeReadRafCycle::round",
                elements = sequence.current_elements()
            )
            .entered();
            let leading_coeff = sequence.gathered_leading_coeff();
            let div = if bind.is_some() { 4 } else { 2 };
            let (e_in, e_out) = unit_weights(
                sequence.current_elements() / div,
                sequence.bytecode_prefix_elements() / div,
            );
            let mut sums = match bind {
                Some(challenge) => sequence.bind_and_message(challenge, &e_in, &e_out),
                None => sequence.message(&e_in, &e_out),
            }
            .map_err(|error| metal_error(&error))?;
            if let Some(challenge) = bind {
                self.cpu.metal_bind_coefficients(challenge);
            }
            if sequence.bytecode_prefix_elements() < sequence.current_elements() {
                self.cpu
                    .metal_add_suffix(
                        sequence.bytecode_prefix_elements() / 2,
                        &mut sums,
                        leading_coeff,
                    )
                    .ok_or_else(|| metal_error(&"bytecode cycle suffix is unavailable"))?;
            }
            self.sequence = Some(sequence);
            return self
                .cpu
                .metal_message(&sums, previous_claim, leading_coeff)
                .ok_or_else(|| metal_error(&"bytecode cycle device message has too few samples"));
        }
        self.cpu.kernel().prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_cpu_tail(&sequence)?;
        }
        self.cpu.kernel().finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalBytecodeReadRafCycleKernel {
    type Relation = BytecodeReadRafCycle<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        self.cpu.kernel().output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu.kernel_ref().validate_derived_tables(
            relation,
            input_points,
            output_points,
            challenges,
        )
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests exercise panic propagation and unwrap valid fixtures"
)]
mod tests {
    use std::array;
    use std::panic::AssertUnwindSafe;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[cfg(feature = "field-inline")]
    use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;
    use jolt_claims::protocols::jolt::geometry::bytecode::{
        BytecodeReadRafDimensions, LATTICE_FUSED_INC_STAGES,
    };
    use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
    use jolt_claims::protocols::jolt::relations::bytecode::BytecodeReadRafAddressPhaseChallenges;
    use jolt_claims::protocols::jolt::JoltOneHotConfig;
    use jolt_field::Ring;
    use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
    use jolt_program::preprocess::{
        BytecodePreprocessing, JoltProgramPreprocessing, RAMPreprocessing,
    };
    use jolt_riscv::{
        JoltInstructionKind, JoltInstructionRow, JoltTraceRow, NormalizedOperands, RamAccess,
        RegisterRead, RegisterState, RegisterWrite, RV64IMAC_JOLT,
    };
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::field_inline_bytecode::{
        field_inline_stage_gamma_powers, FieldInlineBytecodeFold,
    };
    use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeStagePoints;
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::stage6a::field_inline::FieldInlineBytecodeReadRafGeometry;
    use jolt_verifier::stages::stage6b::bytecode_read_raf::{
        BytecodeReadRafCycleInputs, BytecodeReadRafCyclePhaseCommittedChallenges,
        BytecodeReadRafInputClaims, BytecodeReadRafTableFoldInputs,
    };
    use jolt_witness::witnesses::FusedInc;
    use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

    use super::*;
    use crate::optimized::parity::{probe_input_claim, run_lockstep};
    use crate::ReferenceBackend;

    fn point(len: usize, seed: u64) -> Vec<AkitaField> {
        (0..len as u64)
            .map(|i| {
                AkitaField::from_u64(
                    seed.wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(i * 2 + 3),
                )
            })
            .collect()
    }

    fn deferred_with_job(cycles: usize, job: DeferredColumnsJob) -> DeferredBytecodeColumns {
        DeferredBytecodeColumns {
            pending: Mutex::new(None),
            running: Mutex::new(Some(job)),
            filled: Arc::new(OnceLock::new()),
            cycles,
        }
    }

    #[test]
    fn deferred_bytecode_columns_drop_joins_running_fill_on_discard() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let reps: Vec<_> = (0..=4096usize)
            .map(|i| {
                InstructionCycleRow::new(
                    i as u128,
                    Some(i % 4),
                    i % 2 == 0,
                    (i * 7 + 3) & 0xff,
                    None,
                    FusedInc((i as i128) - 512),
                )
            })
            .collect();
        let deferred =
            DeferredBytecodeColumns::new(context, Arc::new(ConstantSuffix::new(reps, 1 << 16)));
        let filled = Arc::clone(&deferred.filled);
        deferred.start_with_notify(|| {});
        drop(deferred);
        assert!(filled.get().is_some());
    }

    #[test]
    fn deferred_bytecode_columns_propagates_errors_panics_and_unwind_safe_drop() {
        let spawn_failed = deferred_with_job(
            64,
            DeferredColumnsJob::SpawnFailed("injected spawn".to_owned()),
        );
        assert!(matches!(
            spawn_failed.finish(64),
            Err(MetalError::BytecodeColumnsSpawn(message))
                if message.contains("injected spawn")
        ));

        let refused = deferred_with_job(
            64,
            DeferredColumnsJob::Running(thread::spawn(|| {
                Err(MetalError::BufferAllocationRefused { requested: 4096 })
            })),
        );
        assert!(refused
            .finish(64)
            .is_err_and(|error| error.is_capacity_error()));

        let finish_panic = deferred_with_job(
            64,
            DeferredColumnsJob::Running(thread::spawn(|| panic!("finish"))),
        );
        assert!(panic::catch_unwind(AssertUnwindSafe(|| finish_panic.finish(64))).is_err());

        let normal_drop = deferred_with_job(
            64,
            DeferredColumnsJob::Running(thread::spawn(|| panic!("drop"))),
        );
        assert!(panic::catch_unwind(AssertUnwindSafe(|| drop(normal_drop))).is_err());

        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = deferred_with_job(
                64,
                DeferredColumnsJob::Running(thread::spawn(move || {
                    flag.store(true, Ordering::Release);
                    panic!("worker");
                })),
            );
            panic!("outer");
        }));
        assert!(caught.is_err() && ran.load(Ordering::Acquire));
    }

    #[test]
    fn bytecode_read_raf_factors_10_shape_refuses_metal_and_matches_cpu() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let (log_t, log_k_chunk) = (6usize, 1u8);
        let program: Vec<_> = (0..65usize)
            .map(|i| JoltInstructionRow {
                instruction_kind: JoltInstructionKind::ADDI,
                address: 0x8000_0000 + i * 4,
                operands: NormalizedOperands {
                    rd: Some(1),
                    rs1: Some(2),
                    rs2: None,
                    imm: i as i128 + 1,
                },
                virtual_sequence_remaining: None,
                is_first_in_sequence: false,
                is_compressed: false,
            })
            .collect();
        let bytecode =
            BytecodePreprocessing::preprocess(program.clone(), 0x8000_0000, RV64IMAC_JOLT).unwrap();
        let rows: Vec<_> = (0..16usize)
            .map(|c| {
                let inst = program[c % program.len()];
                let pc = bytecode.get_pc(&inst).unwrap() as u32;
                JoltTraceRow::new(
                    inst,
                    RegisterState {
                        rs1: Some(RegisterRead {
                            register: 2,
                            value: c as u64 + 3,
                        }),
                        rd: Some(RegisterWrite {
                            register: 1,
                            pre_value: c as u64,
                            post_value: c as u64 + inst.operands.imm as u64 + 3,
                        }),
                        ..Default::default()
                    },
                    RamAccess::NoOp,
                    pc,
                )
                .unwrap()
            })
            .collect();
        let preprocessing = Arc::new(JoltProgramPreprocessing {
            bytecode,
            ram: RAMPreprocessing::default(),
            memory_layout: Default::default(),
            max_padded_trace_length: 1 << log_t,
        });
        let jolt_program = Arc::new(JoltProgram::default());
        let witness = TraceBackend::new(
            JoltVmWitnessConfig::new(
                log_t,
                64,
                JoltOneHotConfig {
                    log_k_chunk,
                    lookups_ra_virtual_log_k_chunk: 16,
                },
            ),
            JoltVmWitnessInputs::new(
                &jolt_program,
                &preprocessing,
                TraceOutput::new(TraceData::new(rows), Default::default(), None, None),
            ),
        );

        let dimensions = BytecodeReadRafDimensions::new(log_t, 7, 7);
        assert_eq!(3 + dimensions.num_committed_ra_polys(), 10);
        let config = BytecodeReadRafMetalConfig {
            trace_cutoff_elements: 8,
            cutoff_elements: 2,
            ..BytecodeReadRafMetalConfig::default()
        };
        let address_challenges = BytecodeReadRafAddressPhaseChallenges {
            gamma: AkitaField::from_u64(3),
            stage1_gamma: AkitaField::from_u64(5),
            stage2_gamma: AkitaField::from_u64(7),
            stage3_gamma: AkitaField::from_u64(11),
            stage4_gamma: AkitaField::from_u64(13),
            stage5_gamma: AkitaField::from_u64(17),
        };
        let address_relation = BytecodeReadRafAddressPhase::new(
            dimensions,
            false,
            BytecodeStagePoints {
                stage_cycle_points: array::from_fn(|s| point(log_t, 11 + s as u64)),
                register_read_write_point: point(REGISTER_ADDRESS_BITS + log_t, 23),
                register_val_evaluation_point: point(REGISTER_ADDRESS_BITS + log_t, 29),
                fused_inc_cycle_points: (0..LATTICE_FUSED_INC_STAGES)
                    .map(|s| point(log_t, 41 + s as u64))
                    .collect(),
            },
            0,
        );
        #[cfg(feature = "field-inline")]
        let address_relation =
            address_relation.with_field_inline_geometry(FieldInlineBytecodeReadRafGeometry {
                read_write_point: point(FIELD_REGISTERS_LOG_K + log_t, 61),
                val_evaluation_point: point(FIELD_REGISTERS_LOG_K + log_t, 67),
            });

        let mut address_session = ProofSession::default();
        let _ = MetalBytecodeReadRafAddress {
            context: Arc::clone(&context),
            config,
            instruction_ra: InstructionRaVirtualizationMetalConfig::default(),
        }
        .prepare(
            &mut address_session,
            &witness,
            ProverInputs {
                relation: &address_relation,
                claims: &Default::default(),
                points: &Default::default(),
                challenges: &address_challenges,
            },
        )
        .unwrap();
        assert!(address_session.take::<PrefaultedProductTables>().is_none());

        let stage_gammas = address_challenges.stage_gamma_powers();
        #[cfg(feature = "field-inline")]
        let (frw, fve) = (
            point(FIELD_REGISTERS_LOG_K + log_t, 41),
            point(FIELD_REGISTERS_LOG_K + log_t, 43),
        );
        let cycle_relation = BytecodeReadRafCycle::full(BytecodeReadRafCycleInputs {
            dimensions,
            r_address: point(dimensions.log_k(), 19),
            stage_cycle_points: array::from_fn(|s| point(log_t, 11 + s as u64)),
            entry_bytecode_index: 0,
            committed_chunk_bits: log_k_chunk as usize,
            table_fold: Some(BytecodeReadRafTableFoldInputs {
                bytecode: &preprocessing.bytecode.bytecode,
                register_read_write_point: &point(REGISTER_ADDRESS_BITS, 23),
                register_val_evaluation_point: &point(REGISTER_ADDRESS_BITS, 29),
                stage_gammas: array::from_fn(|s| stage_gammas[s].as_slice()),
            }),
            #[cfg(feature = "field-inline")]
            field_inline: FieldInlineBytecodeFold {
                read_write_address: frw[..FIELD_REGISTERS_LOG_K].to_vec(),
                read_write_cycle: frw[FIELD_REGISTERS_LOG_K..].to_vec(),
                val_evaluation_address: fve[..FIELD_REGISTERS_LOG_K].to_vec(),
                val_evaluation_cycle: fve[FIELD_REGISTERS_LOG_K..].to_vec(),
                gammas: field_inline_stage_gamma_powers(&address_challenges),
            },
        })
        .unwrap();
        let cycle_challenges = BytecodeReadRafCyclePhaseCommittedChallenges {
            gamma: AkitaField::from_u64(31),
        };
        let (cycle_claims, cycle_points) = (
            BytecodeReadRafInputClaims::<AkitaField>::default(),
            BytecodeReadRafInputClaims::<Vec<AkitaField>>::default(),
        );
        let inputs = || ProverInputs {
            relation: &cycle_relation,
            claims: &cycle_claims,
            points: &cycle_points,
            challenges: &cycle_challenges,
        };

        let host = OptimizedBytecodeReadRafCycle::metal_prepare(
            &mut ProofSession::default(),
            &witness,
            inputs(),
        )
        .unwrap();
        assert_eq!(host.metal_factor_count(), Some(10));
        assert!(host.metal_gather().is_some());

        let mut ref_kernel = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        let mut metal_kernel = MetalBytecodeReadRafCycle { context, config }
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert_eq!(metal_kernel.execution_domain(), RoundExecutionDomain::Host);

        let claim = probe_input_claim(ref_kernel.as_mut());
        assert_ne!(claim, AkitaField::zero());
        run_lockstep(
            ref_kernel.as_mut(),
            metal_kernel.as_mut(),
            claim,
            &point(log_t, 103),
        );
        assert_eq!(
            ref_kernel.output_claims(&cycle_claims).unwrap(),
            metal_kernel.output_claims(&cycle_claims).unwrap(),
        );
    }
}
