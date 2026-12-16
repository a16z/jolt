//! Metal starts the stage-4 register cycle rounds on packed rows. The CPU finishes
//! small cycle tables and proves the address rounds from the bound register columns.

use std::cmp::Ordering;
use std::io::Error as IoError;
use std::ops::RangeInclusive;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{Builder, JoinHandle};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Visitor};
use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::ReadWriteDimensions;
use jolt_field::Zero as _;
use jolt_openings::CommitmentScheme;
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::registers_read_write_checking::{
    RegistersReadWriteChecking, RegistersReadWriteOutputClaims,
};
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};

use super::instruction_read_raf::EarlyInstructionReadRaf;
use super::solinas::registers_read_write::{
    RegistersReadWriteCycleFinish, RegistersReadWriteCycleSequence, RegistersReadWriteWorkspace,
};
use super::solinas::{MetalError, SolinasMetal};
use super::spartan_outer::{checkout_column_pool, ColumnPool};
use super::spartan_product::metal_error;
use super::{device_error, device_slot, MetalBackend};
use crate::device::{Admission, AdmitKernel, Decline};
use crate::optimized::registers_read_write::{
    AlignedPackedRegisterRows, AlignedPackedRegisterRowsError, OptimizedRegistersReadWrite,
    SharedRdIndices,
};
use crate::optimized::support::{
    eq_round_error, run_in_head_start_pool_with_threads, GruenRoundMessage, HeadStartQos,
};
use crate::{
    JoltBackend, KernelError, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

const SEQUENCE_LOG_T: RangeInclusive<usize> = 7..=28;
const OPERAND_CARRY_MIN_LOG_T: usize = 10;
const EARLY_ROW_THREADS: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegistersReadWriteMetalConfig {
    /// Traces shorter than this stay on the optimized CPU kernel.
    pub trace_cutoff_elements: usize,
    /// Minimum trace length for carrying `rs1` through the fold instead of scanning rows for
    /// operand openings. This also requires at least 1024 cycles and a nonzero `gamma`.
    pub device_operand_claims_cutoff_elements: usize,
}

impl Default for RegistersReadWriteMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 20,
            device_operand_claims_cutoff_elements: 1 << 25,
        }
    }
}

type KernelBox =
    Box<dyn SumcheckKernel<AkitaField, Relation = RegistersReadWriteChecking<AkitaField>>>;

struct MetalRegistersReadWrite {
    context: Arc<SolinasMetal>,
    config: RegistersReadWriteMetalConfig,
    outer_workspace: ColumnPool,
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    // An unsuccessful prewarm leaves pipeline compilation to sequence preparation.
    if !metal.context.is_prewarming() {
        if let Err(error) = metal.context.prewarm_registers_read_write_pipelines() {
            tracing::warn!(%error, "Metal registers read-write pipeline prewarm failed");
        }
    }
    backend.registers_read_write = Box::new(device_slot(
        MetalRegistersReadWrite {
            context: Arc::clone(&metal.context),
            config: metal.config.registers_read_write,
            outer_workspace: Arc::clone(&metal.outer_workspace),
        },
        OptimizedRegistersReadWrite,
    ));
}

/// Holds a head start's device work until stage 2 opens the gate.
#[derive(Default)]
pub(super) struct DeviceGate {
    open: Mutex<bool>,
    opened: Condvar,
}

impl DeviceGate {
    pub(super) fn open(&self) {
        let mut open = self.open.lock().unwrap_or_else(PoisonError::into_inner);
        *open = true;
        drop(open);
        self.opened.notify_all();
    }

    pub(super) fn wait(&self) {
        let mut open = self.open.lock().unwrap_or_else(PoisonError::into_inner);
        while !*open {
            open = self
                .opened
                .wait(open)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

enum EarlyRegisterRowsError {
    Rows(AlignedPackedRegisterRowsError),
    Metal(MetalError),
    Spawn(IoError),
}

enum EarlyRowsState {
    Running(JoinHandle<Result<RegisterRows, EarlyRegisterRowsError>>),
    SpawnFailed(IoError),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct EarlyRegisterRows {
    physical_rows: usize,
    cycles: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    state: Option<EarlyRowsState>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gate: Arc<DeviceGate>,
}

struct RegisterRows {
    source: RegisterRowsSource,
    shared_rd: SharedRdIndices,
}

enum RegisterRowsSource {
    Sequence {
        sequence: Box<RegistersReadWriteCycleSequence>,
        rows: Arc<AlignedPackedRegisterRows>,
    },
    Host(Arc<AlignedPackedRegisterRows>),
}

impl RegisterRowsSource {
    fn rows(&self) -> &Arc<AlignedPackedRegisterRows> {
        match self {
            Self::Sequence { rows, .. } | Self::Host(rows) => rows,
        }
    }
}

impl EarlyRegisterRows {
    pub(super) fn started(session: &ProofSession) -> bool {
        session.state::<Self>().is_some()
    }

    /// Starts host-only packed register row collection at stage 1's GPU-bound
    /// remainder entry, holding device residency work behind `DeviceGate`
    /// until stage 2 opens it via [`Self::start`].
    pub(super) fn begin_stage1(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        config: RegistersReadWriteMetalConfig,
        context: &SolinasMetal,
    ) {
        if Self::started(session) {
            return;
        }
        if let Some(access) = witness.random_access() {
            Self::spawn(session, access, config, context, Arc::default());
        }
    }

    pub(super) fn start(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        config: RegistersReadWriteMetalConfig,
        context: &SolinasMetal,
    ) {
        if let Some(begun) = session.state::<Self>() {
            begun.gate.open();
            return;
        }
        if let Some(access) = witness.random_access() {
            let gate = Arc::<DeviceGate>::default();
            gate.open();
            Self::spawn(session, access, config, context, gate);
        }
    }

    fn spawn(
        session: &mut ProofSession,
        access: RandomAccessRows,
        config: RegistersReadWriteMetalConfig,
        context: &SolinasMetal,
        gate: Arc<DeviceGate>,
    ) {
        let cycles = access.cycles();
        if !cycles.is_power_of_two()
            || cycles < config.trace_cutoff_elements
            || !SEQUENCE_LOG_T.contains(&(cycles.trailing_zeros() as usize))
        {
            return;
        }
        let physical_rows = access.physical_cycles().min(cycles);
        let thread_gate = Arc::clone(&gate);
        let context = context.clone();
        let running = Builder::new()
            .name("register-rows-head-start".to_owned())
            .spawn(move || -> Result<RegisterRows, EarlyRegisterRowsError> {
                let _span = tracing::info_span!("MetalRegistersReadWrite::early_rows").entered();
                let (rows, rd_indices) = run_in_head_start_pool_with_threads(
                    EARLY_ROW_THREADS,
                    HeadStartQos::Utility,
                    || AlignedPackedRegisterRows::collect_with_rd_indices(&access, physical_rows),
                )
                .map_err(EarlyRegisterRowsError::Rows)?;
                let rows = Arc::new(rows);
                let shared_rd = SharedRdIndices::new(rd_indices, cycles);
                thread_gate.wait();
                let log_t = cycles.trailing_zeros() as usize;
                let carry_operand_claims = cycles >= config.device_operand_claims_cutoff_elements
                    && log_t >= OPERAND_CARRY_MIN_LOG_T;
                let primed = context
                    .prime_registers_read_write_source(Arc::clone(&rows))
                    .and_then(|primed| {
                        context.prepare_registers_read_write_cycle_sequence_primed(
                            primed,
                            log_t,
                            AkitaField::zero(),
                            carry_operand_claims,
                        )
                    });
                let source = match primed {
                    Ok(sequence) => RegisterRowsSource::Sequence {
                        sequence: Box::new(sequence),
                        rows,
                    },
                    Err(error) if error.is_capacity_error() => RegisterRowsSource::Host(rows),
                    Err(error) => return Err(EarlyRegisterRowsError::Metal(error)),
                };
                Ok(RegisterRows { source, shared_rd })
            });
        let state = match running {
            Ok(running) => EarlyRowsState::Running(running),
            Err(error) => EarlyRowsState::SpawnFailed(error),
        };
        session.park(Self {
            physical_rows,
            cycles,
            state: Some(state),
            gate,
        });
    }

    fn join(
        mut self,
        physical_rows: usize,
        cycles: usize,
    ) -> Option<Result<RegisterRows, EarlyRegisterRowsError>> {
        self.gate.open();
        let rows = match self.state.take()? {
            EarlyRowsState::Running(running) => match running.join() {
                Ok(rows) => rows,
                Err(payload) => std::panic::resume_unwind(payload),
            },
            EarlyRowsState::SpawnFailed(error) => Err(EarlyRegisterRowsError::Spawn(error)),
        };
        (self.physical_rows == physical_rows && self.cycles == cycles).then_some(rows)
    }
}

impl Drop for EarlyRegisterRows {
    fn drop(&mut self) {
        if let Some(EarlyRowsState::Running(running)) = self.state.take() {
            self.gate.open();
            let _ = running.join();
        }
    }
}

type RegistersAdmission = Admission<AkitaField, RegistersReadWriteChecking<AkitaField>>;

/// The bytecode pushforwards start whether the device or the CPU kernel
/// proves the member.
fn decline(
    session: &mut ProofSession,
    reason: Decline,
) -> Result<RegistersAdmission, KernelError<AkitaField>> {
    EarlyInstructionReadRaf::begin_bytecode_pushforwards(session);
    Ok(Err(reason))
}

impl AdmitKernel<AkitaField, RegistersReadWriteChecking<AkitaField>> for MetalRegistersReadWrite {
    fn admit(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RegistersReadWriteChecking<AkitaField>>,
    ) -> Result<RegistersAdmission, KernelError<AkitaField>> {
        let dimensions = inputs.relation.register_dimensions();
        let log_t = dimensions.log_t();
        let cycles = 1usize << log_t;
        if cycles < self.config.trace_cutoff_elements {
            return decline(session, Decline::BelowMinimumSize);
        }
        let sequenced = SEQUENCE_LOG_T.contains(&log_t)
            && inputs.points.rd_write_value.len() == log_t
            && dimensions.phase1_num_rounds() == log_t;
        let Some(access) = witness
            .random_access()
            .filter(|access| sequenced && cycles <= access.cycles())
        else {
            return decline(
                session,
                Decline::UnsupportedShape("no register cycle sequence for this trace"),
            );
        };
        let _span = tracing::info_span!("MetalRegistersReadWrite::prepare", cycles).entered();
        let physical_rows = access.physical_cycles().min(cycles);
        let early = session
            .take::<EarlyRegisterRows>()
            .and_then(|early| early.join(physical_rows, cycles));
        let RegisterRows { source, shared_rd } = match early.unwrap_or_else(|| {
            AlignedPackedRegisterRows::collect_with_rd_indices(&access, physical_rows)
                .map(|(rows, rd_indices)| RegisterRows {
                    source: RegisterRowsSource::Host(Arc::new(rows)),
                    shared_rd: SharedRdIndices::new(rd_indices, cycles),
                })
                .map_err(EarlyRegisterRowsError::Rows)
        }) {
            Ok(source) => source,
            Err(EarlyRegisterRowsError::Rows(AlignedPackedRegisterRowsError::Capacity(_))) => {
                return decline(
                    session,
                    Decline::UnsupportedShape("more active registers than the device state holds"),
                );
            }
            Err(EarlyRegisterRowsError::Rows(AlignedPackedRegisterRowsError::Witness(error))) => {
                return Err(KernelError::Witness(error));
            }
            Err(EarlyRegisterRowsError::Rows(AlignedPackedRegisterRowsError::Storage(reason))) => {
                return Err(KernelError::InvariantViolation { reason });
            }
            Err(EarlyRegisterRowsError::Metal(error)) => {
                return Err(device_error(error));
            }
            Err(EarlyRegisterRowsError::Spawn(error)) => {
                return Err(KernelError::SumcheckKernel(
                    SumcheckKernelError::ComputeBackend {
                        backend: "metal",
                        message: format!("register rows head-start thread: {error}"),
                    },
                ));
            }
        };
        let rows = Arc::clone(source.rows());

        let gamma = inputs.challenges.gamma;
        let device_operand_claims = cycles >= self.config.device_operand_claims_cutoff_elements
            && log_t >= OPERAND_CARRY_MIN_LOG_T
            && !gamma.is_zero();
        let operand_rows = (!device_operand_claims).then(|| Arc::clone(&rows));
        let mut sequence = match match source {
            RegisterRowsSource::Sequence { mut sequence, .. }
                if sequence.carries_operand_claims() == device_operand_claims =>
            {
                sequence.set_gamma(gamma);
                Ok(*sequence)
            }
            RegisterRowsSource::Sequence { rows, .. } | RegisterRowsSource::Host(rows) => {
                self.context.prepare_registers_read_write_cycle_sequence(
                    rows,
                    log_t,
                    gamma,
                    device_operand_claims,
                )
            }
        } {
            Ok(sequence) => sequence,
            Err(error) if error.is_capacity_error() => {
                return decline(session, Decline::DeviceLimit);
            }
            Err(error) => return Err(device_error(error)),
        };
        session.park(shared_rd);
        if let Some((slot_a, slot_b, lease)) = checkout_column_pool(&self.outer_workspace, |_| true)
        {
            sequence.attach_workspace(RegistersReadWriteWorkspace::new(slot_a, slot_b, lease));
        }
        let gruen =
            GruenSplitEqPolynomial::new(&inputs.points.rd_write_value, BindingOrder::LowToHigh);
        // Start bytecode pushforwards after building `gruen` so their domain
        // scan on the global Rayon pool cannot starve this prepare.
        EarlyInstructionReadRaf::begin_bytecode_pushforwards(session);
        Ok(Ok(Box::new(MetalRegistersReadWriteKernel {
            sequence,
            operand_rows,
            continuation: None,
            gruen,
            r_cycle: inputs.points.rd_write_value.clone(),
            bound_challenges: Vec::with_capacity(dimensions.read_write_rounds()),
            gamma,
            dimensions,
            finished: false,
        })))
    }
}

struct MetalRegistersReadWriteKernel {
    sequence: RegistersReadWriteCycleSequence,
    operand_rows: Option<Arc<AlignedPackedRegisterRows>>,
    continuation: Option<KernelBox>,
    gruen: GruenSplitEqPolynomial<AkitaField>,
    r_cycle: Vec<AkitaField>,
    bound_challenges: Vec<AkitaField>,
    gamma: AkitaField,
    dimensions: ReadWriteDimensions,
    finished: bool,
}

#[cfg(feature = "allocative")]
impl Allocative for MetalRegistersReadWriteKernel {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        visitor.enter_self_sized::<Self>().exit();
    }
}

impl MetalRegistersReadWriteKernel {
    fn log_t(&self) -> usize {
        self.dimensions.log_t()
    }

    fn cycle_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        let observation = match bind {
            Some(challenge) => {
                self.gruen
                    .round_mut()
                    .ok_or_else(|| eq_round_error(round))?
                    .bind(challenge);
                self.bound_challenges.push(challenge);
                self.sequence.bind_and_message(
                    challenge,
                    self.gruen.e_in_current(),
                    self.gruen.e_out_current(),
                )
            }
            None => self.sequence.message(
                self.gruen.e_in_current(),
                self.gruen.e_out_current(),
                self.gamma,
            ),
        }
        .map_err(|error| metal_error(&error))?;
        let mut unrecoverable = false;
        let message = self
            .gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(
                observation.quadratic[0],
                observation.quadratic[1],
                previous_claim,
                round,
                || {
                    unrecoverable = true;
                    AkitaField::default()
                },
            );
        if unrecoverable {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "registers read-write eq factor vanishes at one".to_owned(),
            });
        }
        Ok(message?)
    }

    fn enter_address_phase(
        &mut self,
        challenge: AkitaField,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        self.bound_challenges.push(challenge);
        let RegistersReadWriteCycleFinish { roots, increment } = self
            .sequence
            .finish(challenge)
            .map_err(|error| metal_error(&error))?;
        let mut continuation = OptimizedRegistersReadWrite::resume_after_cycle_phase(
            self.dimensions,
            &self.r_cycle,
            &self.bound_challenges,
            roots,
            increment,
            self.operand_rows.as_deref(),
        )
        .map_err(|error| SumcheckKernelError::ComputeBackend {
            backend: "metal",
            message: error.to_string(),
        })?;
        let polynomial = continuation.prove_round(None, round, previous_claim)?;
        self.continuation = Some(continuation);
        Ok(polynomial)
    }

    fn continuation_mut(&mut self) -> Result<&mut KernelBox, SumcheckKernelError<AkitaField>> {
        self.continuation
            .as_mut()
            .ok_or_else(|| SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "registers read-write address round preceded the cycle handoff".to_owned(),
            })
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalRegistersReadWriteKernel {
    fn num_rounds(&self) -> usize {
        self.dimensions.read_write_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self.bound_challenges.len() + 1 < self.log_t() {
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
        if self.finished
            || round != self.bound_challenges.len() + usize::from(bind.is_some())
            || (round == 0) != bind.is_none()
        {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "registers read-write received an out-of-order round".to_owned(),
            });
        }
        match (round.cmp(&self.log_t()), bind) {
            (Ordering::Less, bind) => self.cycle_round(bind, round, previous_claim),
            (Ordering::Equal, Some(challenge)) => {
                self.enter_address_phase(challenge, round, previous_claim)
            }
            (Ordering::Greater, Some(challenge)) => {
                self.bound_challenges.push(challenge);
                self.continuation_mut()?
                    .prove_round(Some(challenge), round, previous_claim)
            }
            (_, None) => Err(eq_round_error(round).into()),
        }
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.continuation_mut()?.finish_rounds(bind)?;
        self.bound_challenges.push(bind);
        self.finished = true;
        Ok(())
    }
}

impl SumcheckKernel<AkitaField> for MetalRegistersReadWriteKernel {
    type Relation = RegistersReadWriteChecking<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<RegistersReadWriteOutputClaims<AkitaField>, SumcheckKernelError<AkitaField>> {
        let continuation = match &mut self.continuation {
            Some(continuation) if self.finished => continuation,
            _ => {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "registers read-write output requested before finish",
                });
            }
        };
        let mut outputs = continuation.output_claims(inputs)?;
        if self.operand_rows.is_none() {
            let point = self
                .dimensions
                .read_write_opening_point(&self.bound_challenges)
                .map_err(|_| SumcheckKernelError::InvariantViolation {
                    reason: "invalid register read/write opening point",
                })?;
            let claims = self
                .sequence
                .operand_claims(&point.r_cycle, &point.r_address)
                .map_err(|error| metal_error(&error))?;
            outputs.rs1_ra = claims[0];
            outputs.rs2_ra = claims[1];
        }
        Ok(outputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.continuation
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "registers read-write validation requested before the cycle handoff",
            })?
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_field::Ring as _;
    use jolt_poly::Polynomial;
    use jolt_verifier::stages::stage4::registers_read_write_checking::{
        RegistersReadWriteChallenges, RegistersReadWriteInputClaims,
    };
    use jolt_witness::{JoltWitnessOracle, RowSource as _};
    use metal::{Device, MTLResourceOptions};

    use super::super::spartan_outer::ColumnBuffers;
    use super::*;
    use crate::mem::wait_for_background_work;
    use crate::metal::solinas::allocate_buffer;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;
    use crate::optimized::parity::run_lockstep;
    use crate::optimized::registers_read_write::test_support::{structured_fixture, TraceFixture};
    use crate::{PrepareKernel, ReferenceBackend};

    fn point(len: usize, seed: u64) -> Vec<AkitaField> {
        (0..len as u64)
            .map(|i| AkitaField::from_u64(seed + 37 * i + 5))
            .collect()
    }

    fn dirty_workspace_pool(device: &Device, bytes_a: u64, bytes_b: u64) -> ColumnPool {
        let alloc_dirty = |bytes: u64| {
            let buffer =
                allocate_buffer(device, bytes, MTLResourceOptions::StorageModeShared).unwrap();
            // SAFETY: freshly allocated shared buffer with `bytes` writable bytes.
            unsafe {
                std::ptr::write_bytes(buffer.contents().cast::<u8>(), 0xA5, bytes as usize);
            }
            buffer
        };
        Arc::new(Mutex::new(Some(ColumnBuffers {
            cycles: 0,
            stage1: alloc_dirty(bytes_a),
            stage2: alloc_dirty(bytes_b),
        })))
    }

    struct ParityOptions {
        workspace_sizes: Option<(u64, u64)>,
        overlapping: Option<TraceFixture>,
        config: RegistersReadWriteMetalConfig,
        early_start: bool,
        gamma: AkitaField,
    }

    impl Default for ParityOptions {
        fn default() -> Self {
            Self {
                workspace_sizes: None,
                overlapping: None,
                config: RegistersReadWriteMetalConfig {
                    trace_cutoff_elements: 1,
                    ..RegistersReadWriteMetalConfig::default()
                },
                early_start: false,
                gamma: AkitaField::from_u64(31),
            }
        }
    }

    fn zero_inputs(
        log_t: usize,
        gamma: AkitaField,
    ) -> (
        RegistersReadWriteChecking<AkitaField>,
        RegistersReadWriteInputClaims<AkitaField>,
        RegistersReadWriteInputClaims<Vec<AkitaField>>,
        RegistersReadWriteChallenges<AkitaField>,
    ) {
        let relation = RegistersReadWriteChecking::new(ReadWriteDimensions::new(
            log_t,
            REGISTER_ADDRESS_BITS,
            log_t,
            0,
        ));
        let r_cycle = point(log_t, 19);
        let claims = RegistersReadWriteInputClaims {
            rd_write_value: AkitaField::zero(),
            rs1_value: AkitaField::zero(),
            rs2_value: AkitaField::zero(),
        };
        let points = RegistersReadWriteInputClaims {
            rd_write_value: r_cycle.clone(),
            rs1_value: r_cycle.clone(),
            rs2_value: r_cycle,
        };
        (
            relation,
            claims,
            points,
            RegistersReadWriteChallenges { gamma },
        )
    }

    fn check_against_reference(fixture: TraceFixture, log_t: usize, opts: ParityOptions) {
        fixture.with_plane(log_t, |witness| {
            let (relation, _, points, challenges) = zero_inputs(log_t, opts.gamma);
            let r_cycle = &points.rd_write_value;
            let eval = |poly: JoltVirtualPolynomial| {
                let table = JoltWitnessOracle::<AkitaField>::oracle_table(
                    witness,
                    JoltPolynomialId::Virtual(poly),
                )
                .unwrap();
                Polynomial::new(table).evaluate(r_cycle)
            };
            let claims = RegistersReadWriteInputClaims {
                rd_write_value: eval(JoltVirtualPolynomial::RdWriteValue),
                rs1_value: eval(JoltVirtualPolynomial::Rs1Value),
                rs2_value: eval(JoltVirtualPolynomial::Rs2Value),
            };
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let input_claim = claims.rd_write_value
                + challenges.gamma * claims.rs1_value
                + challenges.gamma * challenges.gamma * claims.rs2_value;
            let round_challenges = point(log_t + REGISTER_ADDRESS_BITS, 101);
            let mut expected = ReferenceBackend
                .prepare(&mut ProofSession::default(), witness, inputs())
                .unwrap();
            let context = Arc::new(SolinasMetal::for_akita().unwrap());
            let outer_workspace = opts
                .workspace_sizes
                .map_or_else(ColumnPool::default, |(a, b)| {
                    dirty_workspace_pool(context.device(), a, b)
                });
            let slot = device_slot(
                MetalRegistersReadWrite {
                    context,
                    config: opts.config,
                    outer_workspace: Arc::clone(&outer_workspace),
                },
                OptimizedRegistersReadWrite,
            );
            let mut session = ProofSession::default();
            if opts.early_start {
                let MetalRegistersReadWrite {
                    config, context, ..
                } = &slot.device;
                EarlyRegisterRows::start(&mut session, witness, *config, context);
                assert!(EarlyRegisterRows::started(&session));
            }
            let mut metal = slot.prepare(&mut session, witness, inputs()).unwrap();
            let shared_rd = session.take::<SharedRdIndices>().unwrap();
            let mut opt_session = ProofSession::default();
            let _ = OptimizedRegistersReadWrite
                .prepare(&mut opt_session, witness, inputs())
                .unwrap();
            let expected_rd = opt_session.take::<SharedRdIndices>().unwrap();
            assert_eq!(
                (shared_rd.cycles, shared_rd.indices),
                (expected_rd.cycles, expected_rd.indices)
            );
            if opts.workspace_sizes.is_some() {
                assert!(outer_workspace.lock().unwrap().is_none());
            }
            let _other = opts.overlapping.map(|fixture| {
                fixture.with_plane(log_t, |witness| {
                    slot.prepare(&mut ProofSession::default(), witness, inputs())
                        .unwrap()
                })
            });
            run_lockstep(
                expected.as_mut(),
                metal.as_mut(),
                input_claim,
                &round_challenges,
            );
            if opts.workspace_sizes.is_some() {
                assert!(outer_workspace.lock().unwrap().is_some());
            }
            assert_eq!(
                metal.output_claims(&claims).unwrap(),
                expected.output_claims(&claims).unwrap()
            );
            drop(metal);
            if opts.early_start {
                wait_for_background_work();
            }
        });
    }

    #[test]
    fn minimum_log_t_7_and_overlapping_kernels_match_reference() {
        let mut fixture = TraceFixture::new();
        for cycle in 0..97usize {
            match cycle % 4 {
                0 => fixture.noop(),
                1 => fixture.op(Some(1 + (cycle % 15) as u8), Some(2), Some(3)),
                2 => fixture.op(Some(3 + (cycle % 12) as u8), Some(1), None),
                _ => fixture.op(None, Some(4), Some(5)),
            }
        }
        check_against_reference(
            fixture,
            7,
            ParityOptions {
                overlapping: Some(structured_fixture(90)),
                ..ParityOptions::default()
            },
        );
    }

    #[test]
    fn metal_cycle_rounds_fall_back_when_workspace_arena_overflows() {
        check_against_reference(
            structured_fixture(600),
            10,
            ParityOptions {
                workspace_sizes: Some((4096, 4096)),
                ..ParityOptions::default()
            },
        );
    }

    #[test]
    fn metal_cycle_rounds_match_reference_unremapped_low_registers() {
        let build = || {
            let mut fixture = TraceFixture::new();
            for cycle in 0..200usize {
                match cycle % 5 {
                    0 => fixture.noop(),
                    1 => fixture.op(Some(1 + (cycle % 31) as u8), Some(2), Some(3)),
                    2 => fixture.op(Some(4 + (cycle % 20) as u8), Some(1), None),
                    3 => fixture.op(None, Some(4), Some(5)),
                    _ => fixture.op(Some(2 + (cycle % 15) as u8), Some(2), Some(4)),
                }
            }
            fixture
        };
        build().with_plane(8, |witness| {
            let access = witness.random_access().unwrap();
            let (packed, _) = AlignedPackedRegisterRows::collect_with_rd_indices(
                &access,
                access.physical_cycles(),
            )
            .unwrap();
            assert!(!packed.device_view().remaps_registers());
        });
        check_against_reference(build(), 8, ParityOptions::default());
    }

    #[test]
    fn remapped_odd_log_t_11_operand_carry_early_start_and_dirty_workspace_match_reference() {
        let mut fixture = TraceFixture::new();
        for cycle in 0..1303usize {
            match (cycle / 32) % 4 {
                0 => fixture.op(Some(1), Some(2), Some(3)),
                1 => fixture.op(Some(10), Some(11), Some(12)),
                2 => fixture.op(Some(70), Some(71), Some(72)),
                _ => fixture.op(Some(90), Some(91), Some(92)),
            }
        }
        check_against_reference(
            fixture,
            11,
            ParityOptions {
                workspace_sizes: Some((4 << 20, 4 << 20)),
                config: RegistersReadWriteMetalConfig {
                    trace_cutoff_elements: 1,
                    device_operand_claims_cutoff_elements: 1,
                },
                early_start: true,
                gamma: AkitaField::from_u64(0x1234_5678_9abc),
                ..ParityOptions::default()
            },
        );
    }

    #[test]
    fn early_register_rows_begin_stage1_is_idempotent_and_drops_cleanly_before_gate(
    ) -> Result<(), MetalError> {
        let log_t = 10;
        let cycles = 1usize << log_t;
        let context = SolinasMetal::for_akita()?;
        let config = RegistersReadWriteMetalConfig {
            trace_cutoff_elements: 1,
            ..RegistersReadWriteMetalConfig::default()
        };
        let mut joined_len = None;
        structured_fixture(600).with_plane(log_t, |witness| {
            {
                let mut session = ProofSession::default();
                EarlyRegisterRows::begin_stage1(&mut session, witness, config, &context);
                assert!(EarlyRegisterRows::started(&session));
                EarlyRegisterRows::begin_stage1(&mut session, witness, config, &context);
                assert!(EarlyRegisterRows::started(&session));
            }
            wait_for_background_work();
            {
                let mut session = ProofSession::default();
                EarlyRegisterRows::begin_stage1(&mut session, witness, config, &context);
                EarlyRegisterRows::start(&mut session, witness, config, &context);
                joined_len = session
                    .take::<EarlyRegisterRows>()
                    .and_then(|early| early.join(600, cycles))
                    .and_then(Result::ok)
                    .map(|joined| joined.source.rows().len());
            }
            wait_for_background_work();
        });
        assert_eq!(joined_len, Some(600));
        Ok(())
    }

    #[test]
    fn device_gate_recovers_from_mutex_poison_and_blocks_until_opened() {
        let poison = |gate: &Arc<DeviceGate>| {
            let g = Arc::clone(gate);
            let _ = std::thread::spawn(move || {
                let _guard = g.open.lock().unwrap();
                std::panic::resume_unwind(Box::new("poison gate mutex"));
            })
            .join();
            assert!(gate.open.is_poisoned());
        };
        let gate_open = Arc::new(DeviceGate::default());
        poison(&gate_open);
        gate_open.open();
        assert!(*gate_open
            .open
            .lock()
            .unwrap_or_else(PoisonError::into_inner));

        let gate_wait = Arc::new(DeviceGate::default());
        poison(&gate_wait);
        let (tx, rx) = mpsc::channel();
        let wait_gate = Arc::clone(&gate_wait);
        let waiter = std::thread::spawn(move || {
            wait_gate.wait();
            tx.send(()).unwrap();
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_millis(50)),
            Err(RecvTimeoutError::Timeout),
            "poisoned gate must keep waiting until opened"
        );
        gate_wait.open();
        rx.recv().unwrap();
        waiter.join().unwrap();
    }

    #[test]
    fn early_register_rows_propagates_non_capacity_metal_spawn_and_panic_failures() {
        let log_t = 10;
        let cycles = 1usize << log_t;
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let config = RegistersReadWriteMetalConfig {
            trace_cutoff_elements: 1,
            ..RegistersReadWriteMetalConfig::default()
        };
        let slot = device_slot(
            MetalRegistersReadWrite {
                context: Arc::clone(&context),
                config,
                outer_workspace: ColumnPool::default(),
            },
            OptimizedRegistersReadWrite,
        );
        structured_fixture(600).with_plane(log_t, |witness| {
            let (relation, claims, points, challenges) =
                zero_inputs(log_t, AkitaField::from_u64(31));
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };

            let fail = FailNextCommitGuard::fail_at(&context, 1);
            let mut session = ProofSession::default();
            EarlyRegisterRows::start(&mut session, witness, config, &context);
            let err = slot.prepare(&mut session, witness, inputs()).err();
            assert_eq!(fail.injected_count(), 1);
            drop(fail);
            assert!(matches!(
                err,
                Some(KernelError::Device { source }) if source.is::<MetalError>()
            ));
            wait_for_background_work();

            let mut spawn_session = ProofSession::default();
            spawn_session.park(EarlyRegisterRows {
                physical_rows: 600,
                cycles,
                state: Some(EarlyRowsState::SpawnFailed(IoError::other("spawn error"))),
                gate: Arc::default(),
            });
            let err = slot.prepare(&mut spawn_session, witness, inputs()).err();
            assert!(matches!(
                err,
                Some(KernelError::SumcheckKernel(
                    SumcheckKernelError::ComputeBackend {
                        backend: "metal",
                        ..
                    }
                ))
            ));

            let panicking = EarlyRegisterRows {
                physical_rows: 600,
                cycles,
                state: Some(EarlyRowsState::Running(std::thread::spawn(|| {
                    std::panic::resume_unwind(Box::new("injected early rows panic"));
                }))),
                gate: Arc::default(),
            };
            assert!(
                std::panic::catch_unwind(AssertUnwindSafe(|| panicking.join(600, cycles))).is_err()
            );
        });
    }
}
