use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::{Builder, JoinHandle};

use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::geometry::dimensions::committed_address_chunks;
use jolt_field::{One, Zero};
use jolt_openings::CommitmentScheme;
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
use jolt_witness::JoltWitnessPlane;

use super::instruction_read_raf::{join_on_drop, join_propagating_panic, metal_error};
use super::solinas::{
    Fp128, InstructionRaGroupDispatch, InstructionRaLookupWords, InstructionRaSequence,
    InstructionRaSequenceConfig, InstructionRaSequenceStorage, MetalError,
    PendingInstructionRaGroupMessages, SolinasMetal, SpareFieldBuffers,
    INSTRUCTION_RA_MATERIALIZE_WIDTH,
};
use super::{device_error, device_slot, MetalBackend};
use crate::device::{Admission, AdmitKernel, Decline};
use crate::optimized::booleanity::metal::DeferredBooleanityRows;
use crate::optimized::instruction_ra_virtualization::{
    InstructionRaSeed, OptimizedInstructionRaVirtualization,
    OptimizedInstructionRaVirtualizationKernel,
};
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::optimized::support::run_in_background_pool;
use crate::reference::views::eq_table;
use crate::{
    JoltBackend, KernelError, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionRaVirtualizationMetalConfig {
    pub trace_cutoff_elements: usize,
    pub cutoff_elements: usize,
    pub dispatch: InstructionRaSequenceConfig,
}

const AKITA_CHUNK_BITS: usize = 4;
const STAGE5_RA_MIN_CYCLES: usize = 1 << 22;

fn is_instruction_ra_capacity_error(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(
            error,
            MetalError::UnsupportedInstructionRaExecutionWidth { .. }
                | MetalError::InvalidThreadgroupWidth { .. }
        )
}

impl InstructionRaVirtualizationMetalConfig {
    pub(super) fn begin_early_message(&self, context: &SolinasMetal, session: &mut ProofSession) {
        let speculative = session.take::<Stage5InstructionRa>();
        let Some(seed) = session.take::<InstructionRaSeed<AkitaField>>() else {
            return;
        };
        if seed.cycle.contains(&AkitaField::one()) {
            return;
        }
        if let Some(pending) = speculative.and_then(|early| early.for_seed(&seed)) {
            session.park(EarlyInstructionRaMessage { seed, pending });
            return;
        }
        let Some(trace_elements) = u32::try_from(seed.cycle.len())
            .ok()
            .and_then(|log_t| 1usize.checked_shl(log_t))
            .filter(|&trace_elements| self.admits(trace_elements))
        else {
            return;
        };
        let Some(lookups) = session
            .state::<InstructionRaLookupRows>()
            .and_then(|rows| lookup_words_with_suffix(&rows.0, trace_elements))
        else {
            return;
        };
        let Some((tables, inner, outer)) = seed.metal_first_round(AKITA_CHUNK_BITS) else {
            return;
        };
        match context.begin_instruction_ra_group_messages(
            &lookups,
            &tables,
            &inner,
            &outer,
            InstructionRaGroupDispatch::Single,
        ) {
            Ok(command) => session.park(EarlyInstructionRaMessage {
                seed,
                pending: EarlyRaWork::Weighted(command),
            }),
            Err(error) if is_instruction_ra_capacity_error(&error) => {}
            Err(error) => session.park(EarlyInstructionRaMessage {
                seed,
                pending: EarlyRaWork::Failed(error),
            }),
        }
    }

    pub(super) fn prefaulted_storage(
        &self,
        context: &SolinasMetal,
        log_t: usize,
        spare: Option<&mut SpareFieldBuffers>,
    ) -> Result<Option<InstructionRaSequenceStorage>, MetalError> {
        let trace_elements = 1usize << log_t;
        if !self.admits(trace_elements) {
            return Ok(None);
        }
        let weights = GruenSplitEqPolynomial::<AkitaField>::new(
            &vec![AkitaField::zero(); log_t],
            BindingOrder::LowToHigh,
        );
        let mut storage = match context.prepare_instruction_ra_storage(
            trace_elements,
            weights.e_in_current().len(),
            weights.e_out_current().len(),
            self.dispatch,
            spare,
        ) {
            Ok(storage) => storage,
            Err(error) if is_instruction_ra_capacity_error(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        storage.prefault()?;
        Ok(Some(storage))
    }

    pub(super) fn dense_table_bytes(&self, log_t: usize) -> Option<(u64, u64)> {
        let trace_elements = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
        if !self.admits(trace_elements) {
            return None;
        }
        let factors = 128 / AKITA_CHUNK_BITS;
        let dense_elements =
            factors.checked_mul(trace_elements / INSTRUCTION_RA_MATERIALIZE_WIDTH)?;
        let larger = u64::try_from(dense_elements.checked_mul(size_of::<Fp128>())?).ok()?;
        let smaller = u64::try_from((dense_elements / 2).checked_mul(size_of::<Fp128>())?).ok()?;
        Some((larger, smaller))
    }

    fn admits(&self, trace_elements: usize) -> bool {
        trace_elements >= self.trace_cutoff_elements
            && trace_elements >= 2 * INSTRUCTION_RA_MATERIALIZE_WIDTH
            && self.cutoff_elements < trace_elements / INSTRUCTION_RA_MATERIALIZE_WIDTH
    }
}

impl Default for InstructionRaVirtualizationMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 12,
            cutoff_elements: 1 << 8,
            dispatch: InstructionRaSequenceConfig::default(),
        }
    }
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal.context.prewarm_instruction_ra_pipelines() {
        tracing::warn!(%error, "Metal instruction RA pipeline prewarm failed");
    }
    backend.instruction_ra_virtualization = Box::new(device_slot(
        MetalInstructionRaVirtualization {
            context: metal.context.clone(),
            config: metal.config.instruction_ra_virtualization,
        },
        OptimizedInstructionRaVirtualization,
    ));
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct InstructionRaLookupRows(pub(super) Arc<DeferredBooleanityRows>);

fn lookup_words_with_suffix(
    rows: &DeferredBooleanityRows,
    trace_elements: usize,
) -> Option<InstructionRaLookupWords> {
    let written = rows.written_rows(trace_elements)?;
    let source = rows.source();
    let prefix_rows = source.prefix_len();
    let pad_lookup = if source.len() > 0 {
        source[prefix_rows].lookup_index()
    } else {
        0
    };
    Some(written.lookup_words().with_suffix(prefix_rows, pad_lookup))
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct EarlyInstructionRaMessage {
    seed: InstructionRaSeed<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pending: EarlyRaWork,
}

enum EarlyRaWork {
    Weighted(PendingInstructionRaGroupMessages),
    DeferredOuter {
        worker: Stage5InstructionRaWorker,
        outer: Vec<AkitaField>,
    },
    Failed(MetalError),
}

struct Stage5InstructionRaWorker {
    point: Option<Sender<Vec<AkitaField>>>,
    running: Option<JoinHandle<Result<Option<PendingInstructionRaGroupMessages>, MetalError>>>,
}

impl Stage5InstructionRaWorker {
    fn finish(&mut self) -> Result<Option<PendingInstructionRaGroupMessages>, MetalError> {
        // Close the point channel before joining so a worker waiting for coordinates can exit.
        drop(self.point.take());
        self.running
            .take()
            .map(join_propagating_panic)
            .transpose()
            .map(|o| o.flatten())
    }
}

impl Drop for Stage5InstructionRaWorker {
    fn drop(&mut self) {
        drop(self.point.take());
        if let Some(running) = self.running.take() {
            join_on_drop(running);
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct Stage5InstructionRa {
    address: Vec<AkitaField>,
    low: Vec<AkitaField>,
    low_count: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    worker: Stage5InstructionRaWorker,
}

impl Stage5InstructionRa {
    pub(super) fn enabled(
        trace_elements: usize,
        config: InstructionRaVirtualizationMetalConfig,
    ) -> bool {
        trace_elements >= STAGE5_RA_MIN_CYCLES
            && u32::try_from(trace_elements).is_ok()
            && config.admits(trace_elements)
    }

    pub(super) fn start(
        context: Arc<SolinasMetal>,
        rows: Arc<DeferredBooleanityRows>,
        address: Vec<AkitaField>,
        trace_elements: usize,
    ) -> Result<Option<Self>, SumcheckKernelError<AkitaField>> {
        if address.len() != 128 {
            return Ok(None);
        }
        let low_count = (trace_elements.ilog2() as usize).div_ceil(2);
        let table_address = address.clone();
        let (point_send, point_recv) = mpsc::channel::<Vec<AkitaField>>();
        let worker = Builder::new()
            .name("instruction-ra-stage5".to_owned())
            .spawn(move || {
                let tables: Vec<_> = committed_address_chunks(&table_address, AKITA_CHUNK_BITS)
                    .iter()
                    .flat_map(|chunk| eq_table(chunk))
                    .collect();
                let pair_tables =
                    run_in_background_pool(|| context.instruction_ra_pair_tables(&tables))?;
                let Ok(low) = point_recv.recv() else {
                    return Ok(None);
                };
                let Some(lookups) = lookup_words_with_suffix(&rows, trace_elements) else {
                    return Ok(None);
                };
                let inner = EqPolynomial::evals(low.as_slice(), None);
                // The high cycle coordinates are not yet bound. Each GPU
                // output is an unweighted outer block until `for_seed`.
                let unit_outer = vec![AkitaField::one(); trace_elements / 2 / inner.len()];
                context
                    .begin_instruction_ra_group_messages(
                        &lookups,
                        &tables,
                        &inner,
                        &unit_outer,
                        InstructionRaGroupDispatch::Paced { pair_tables },
                    )
                    .map(Some)
            })
            .map_err(|error| {
                metal_error(&format!(
                    "failed to spawn instruction-ra-stage5 thread: {error}"
                ))
            })?;
        Ok(Some(Self {
            address,
            low: Vec::new(),
            low_count,
            worker: Stage5InstructionRaWorker {
                point: Some(point_send),
                running: Some(worker),
            },
        }))
    }

    pub(super) fn try_dispatch(&mut self, cycle_binds: &[AkitaField]) {
        if cycle_binds.len() != self.low_count {
            return;
        }
        let Some(send) = self.worker.point.take() else {
            return;
        };
        if cycle_binds.contains(&AkitaField::one()) {
            return;
        }
        self.low = cycle_binds.iter().rev().copied().collect();
        // The least significant cycle variable is the one round zero sums over.
        let _ = send.send(self.low[..self.low_count - 1].to_vec());
    }

    fn for_seed(self, seed: &InstructionRaSeed<AkitaField>) -> Option<EarlyRaWork> {
        let (high, low) = seed
            .cycle
            .split_at_checked(seed.cycle.len().checked_sub(self.low_count)?)?;
        if self.address != seed.address || self.low != low {
            return None;
        }
        Some(EarlyRaWork::DeferredOuter {
            worker: self.worker,
            outer: EqPolynomial::evals(high, None),
        })
    }
}

struct MetalInstructionRaVirtualization {
    context: Arc<SolinasMetal>,
    config: InstructionRaVirtualizationMetalConfig,
}

impl AdmitKernel<AkitaField, InstructionRaVirtualization<AkitaField>>
    for MetalInstructionRaVirtualization
{
    fn admit(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, InstructionRaVirtualization<AkitaField>>,
    ) -> Result<
        Admission<AkitaField, InstructionRaVirtualization<AkitaField>>,
        KernelError<AkitaField>,
    > {
        let relation = inputs.relation;
        drop(session.take::<Stage5InstructionRa>());
        let trace_elements = 1usize << relation.dimensions().log_t();
        let dispatch = self.config.dispatch;
        let early = session
            .take::<EarlyInstructionRaMessage>()
            .filter(|early| {
                relation.committed_chunk_bits() == AKITA_CHUNK_BITS
                    && early.seed.address == relation.instruction_address()
                    && early.seed.cycle == relation.instruction_read_raf_cycle()
            })
            .map(|early| early.pending);
        let offloaded = if relation.committed_chunk_bits() != AKITA_CHUNK_BITS {
            Err(Decline::UnsupportedShape(
                "committed chunks are not four bits wide",
            ))
        } else if !self.config.admits(trace_elements) {
            Err(Decline::BelowMinimumSize)
        } else if relation
            .instruction_read_raf_cycle()
            .contains(&AkitaField::one())
        {
            // The 4-bit GPU path omits q(0), which an equality coordinate of 1 needs.
            Err(Decline::UnsupportedShape("an equality coordinate is one"))
        } else {
            OptimizedInstructionRaVirtualizationKernel::metal_offloaded(
                relation,
                inputs.challenges.gamma,
            )?
            .ok_or(Decline::UnsupportedShape(
                "no offloaded instruction RA table layout",
            ))
        };
        let (cpu, chunk_tables) = match offloaded {
            Ok(offloaded) => offloaded,
            Err(decline) => return Ok(Err(decline)),
        };

        let (e_in_capacity, e_out_capacity) = {
            let (e_in, e_out) = cpu.metal_weights().map_err(|_| KernelError::Unsupported {
                reason: "Metal instruction RA virtualization failed to prepare",
            })?;
            (e_in.len(), e_out.len())
        };
        let resident = session.take::<InstructionRaLookupRows>().and_then(|rows| {
            let words = lookup_words_with_suffix(&rows.0, trace_elements)?;
            (words.device_registry_id() == self.context.device_registry_id()).then_some(words)
        });
        let source_rows = match resident {
            Some(lookups) => Ok(lookups),
            None => Err(InstructionCycleRow::shared(
                session,
                witness,
                trace_elements,
            )?),
        };
        let prefaulted = session
            .take::<InstructionRaSequenceStorage>()
            .filter(|storage| {
                storage.matches(
                    &self.context,
                    trace_elements,
                    e_in_capacity,
                    e_out_capacity,
                    dispatch,
                )
            });
        let sequence = {
            let _span =
                tracing::info_span!("MetalInstructionRaVirtualization::sequence_prepare").entered();
            match source_rows {
                Ok(lookups) => Ok(lookups),
                Err(rows) => self.context.upload_instruction_ra_lookup_words(&rows),
            }
            .and_then(|lookups| {
                match prefaulted {
                    Some(storage) => storage,
                    None => self.context.prepare_instruction_ra_storage(
                        trace_elements,
                        e_in_capacity,
                        e_out_capacity,
                        dispatch,
                        None,
                    )?,
                }
                .attach(lookups, &chunk_tables)
            })
        };
        let sequence = match sequence {
            Ok(sequence) => sequence,
            Err(error) if is_instruction_ra_capacity_error(&error) => {
                return Ok(Err(Decline::DeviceLimit));
            }
            Err(error) => return Err(device_error(error)),
        };
        let host_elements = cpu.metal_num_polys() * self.config.cutoff_elements;
        Ok(Ok(Box::new(MetalInstructionRaVirtualizationKernel {
            cpu,
            gamma: inputs.challenges.gamma,
            early,
            sequence: Some(sequence),
            host_tail: vec![AkitaField::zero(); host_elements],
            cutoff_elements: self.config.cutoff_elements,
        })))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalInstructionRaVirtualizationKernel {
    cpu: OptimizedInstructionRaVirtualizationKernel<AkitaField>,
    gamma: AkitaField,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    early: Option<EarlyRaWork>,
    sequence: Option<InstructionRaSequence>,
    host_tail: Vec<AkitaField>,
    cutoff_elements: usize,
}

impl MetalInstructionRaVirtualizationKernel {
    fn restore_cpu_tail(
        &mut self,
        sequence: &InstructionRaSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let _span = tracing::info_span!("MetalInstructionRaVirtualization::readback").entered();
        let elements = sequence.current_elements();
        let output = self
            .host_tail
            .get_mut(..self.cpu.metal_num_polys() * elements)
            .ok_or_else(|| metal_error(&"dense readback exceeds the host tail"))?;
        sequence
            .read_current_tables(output)
            .map_err(|error| metal_error(&error))?;
        Ok(self.cpu.metal_restore_dense(output, elements)?)
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>>
    for MetalInstructionRaVirtualizationKernel
{
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self.sequence.as_ref().is_some_and(|sequence| {
            !sequence.is_dense() || sequence.current_elements() > self.cutoff_elements
        }) {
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
        let Some(mut sequence) = self.sequence.take() else {
            return self.cpu.prove_round(bind, round, previous_claim);
        };
        if sequence.is_dense() && sequence.current_elements() <= self.cutoff_elements {
            self.restore_cpu_tail(&sequence)?;
            return self.cpu.prove_round(bind, round, previous_claim);
        }
        let _span = tracing::info_span!(
            "MetalInstructionRaVirtualization::round",
            elements = sequence.current_elements(),
            dense = sequence.is_dense()
        )
        .entered();
        let q_evals = if let Some(challenge) = bind {
            self.cpu.metal_bind_offloaded(challenge)?;
            let (e_in, e_out) = self.cpu.metal_weights()?;
            sequence.bind_and_message(challenge, e_in, e_out)
        } else {
            let early_virtuals = match self.early.take() {
                Some(pending) => {
                    let _span =
                        tracing::info_span!("MetalInstructionRaVirtualization::early_message")
                            .entered();
                    let result = match pending {
                        EarlyRaWork::Weighted(command) => command.finish(None).map(Some),
                        EarlyRaWork::DeferredOuter { mut worker, outer } => {
                            worker.finish().and_then(|command| {
                                command
                                    .map(|command| command.finish(Some(&outer)))
                                    .transpose()
                            })
                        }
                        EarlyRaWork::Failed(error) => Err(error),
                    };
                    match result {
                        Ok(virtuals) => virtuals,
                        Err(error) if is_instruction_ra_capacity_error(&error) => None,
                        Err(error) => return Err(metal_error(&error)),
                    }
                }
                None => None,
            };
            if let Some(q_evals) = early_virtuals
                .and_then(|virtuals| self.cpu.metal_weigh_virtuals(self.gamma, &virtuals))
            {
                Ok(q_evals)
            } else {
                let (e_in, e_out) = self.cpu.metal_weights()?;
                sequence.message(e_in, e_out)
            }
        }
        .map_err(|error| metal_error(&error))?;
        self.sequence = Some(sequence);
        Ok(self.cpu.metal_message(q_evals, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_cpu_tail(&sequence)?;
        }
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalInstructionRaVirtualizationKernel {
    type Relation = InstructionRaVirtualization<AkitaField>;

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
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::num::NonZeroUsize;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    use jolt_claims::protocols::jolt::geometry::instruction::InstructionRaVirtualizationDimensions;
    use jolt_claims::protocols::jolt::relations::instruction::{
        InstructionRaVirtualizationChallenges, InstructionRaVirtualizationInputClaims,
    };
    use jolt_field::Ring as _;
    use jolt_poly::eq_index_msb;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use metal::MTLResourceOptions;

    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;
    use crate::metal::solinas::{allocate_buffer, SpareBuffer};
    use crate::metal::spartan_outer::{try_checkout_column_pool, ColumnBuffers, ColumnPool};
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};
    use crate::optimized::parity::{probe_input_claim, run_lockstep};
    use crate::{PrepareKernel, ReferenceBackend};

    fn point(seed: u64, step: u64, n: usize) -> Vec<AkitaField> {
        (0..n as u64)
            .map(|i| AkitaField::from_u64(seed + step * i))
            .collect()
    }

    fn test_dimensions(log_t: usize) -> InstructionRaVirtualizationDimensions {
        InstructionRaVirtualizationDimensions::new(
            log_t,
            NonZeroUsize::new(8).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap()
    }

    fn empty_points() -> InstructionRaVirtualizationInputClaims<Vec<AkitaField>> {
        InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![Vec::new(); 8],
        }
    }

    fn verify_metal_matches_cpu(
        metal_kernel: MetalInstructionRaVirtualization,
        backend: &dyn JoltWitnessPlane<AkitaField>,
        session: &mut ProofSession,
        relation: &InstructionRaVirtualization<AkitaField>,
        gamma_and_claim: (AkitaField, Option<AkitaField>),
        binds: &[AkitaField],
    ) -> Box<dyn SumcheckKernel<AkitaField, Relation = InstructionRaVirtualization<AkitaField>>>
    {
        let (gamma, claim) = gamma_and_claim;
        let claims = InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![AkitaField::zero(); 8],
        };
        let points = empty_points();
        let challenges = InstructionRaVirtualizationChallenges { gamma };
        let inputs = || ProverInputs {
            relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let claim = claim.unwrap_or_else(|| {
            let mut reference = ReferenceBackend
                .prepare(&mut ProofSession::default(), backend, inputs())
                .unwrap();
            probe_input_claim(reference.as_mut())
        });
        let mut cpu = OptimizedInstructionRaVirtualization
            .prepare(&mut ProofSession::default(), backend, inputs())
            .unwrap();
        let mut metal = device_slot(metal_kernel, OptimizedInstructionRaVirtualization)
            .prepare(session, backend, inputs())
            .unwrap();
        run_lockstep(cpu.as_mut(), metal.as_mut(), claim, binds);
        assert_eq!(
            cpu.output_claims(&claims).unwrap(),
            metal.output_claims(&claims).unwrap()
        );
        metal
    }

    #[test]
    fn metal_instruction_ra_matches_cpu_across_handoffs_and_shapes() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let gamma = AkitaField::from_u64(31);
        let points = empty_points();
        let challenges = InstructionRaVirtualizationChallenges { gamma };
        for (log_t, cutoff, round, coord) in [
            (15, 1 << 10, 5, AkitaField::zero()),
            (15, 1 << 7, 6, AkitaField::one()),
            (12, 1 << 7, 0, AkitaField::zero()),
            (12, 1 << 7, 0, AkitaField::one()),
        ] {
            with_trace_backend(log_t, 4, mixed_rows(31), |backend, _| {
                let mut cycle = point(400, 37, log_t);
                cycle[log_t - 1 - round] = coord;
                let relation = InstructionRaVirtualization::new(
                    test_dimensions(log_t),
                    point(700, 37, 128),
                    cycle,
                    4,
                );
                let binds = point(883, 37, log_t);
                let metal = verify_metal_matches_cpu(
                    MetalInstructionRaVirtualization {
                        context: Arc::clone(&context),
                        config: InstructionRaVirtualizationMetalConfig {
                            cutoff_elements: cutoff,
                            ..Default::default()
                        },
                    },
                    backend,
                    &mut ProofSession::default(),
                    &relation,
                    (gamma, None),
                    &binds,
                );
                let output_points = relation.derive_opening_points(&binds, &points).unwrap();
                metal
                    .validate_derived_tables(&relation, &points, &output_points, &challenges)
                    .unwrap();
            });
        }
    }

    #[test]
    fn stage5_ra_handles_known_and_unknown_unit_coordinates() {
        let (log_t, rows) = (22, 1 << 22);
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let gamma = AkitaField::from_u64(31);
        for round in [0usize, 11] {
            with_trace_backend(log_t, 4, mixed_rows(1), |backend, _| {
                let address = point(700, 37, 128);
                let mut cycle = point(400, 37, log_t);
                cycle[log_t - 1 - round] = AkitaField::one();
                let mut session = ProofSession::default();
                let source = InstructionCycleRow::shared_for_next_consumer::<AkitaField>(
                    &mut session,
                    backend,
                    rows,
                )
                .unwrap();
                let row_val = |row: &InstructionCycleRow| {
                    let (mut power, mut val) = (AkitaField::one(), AkitaField::zero());
                    for (g, chunk) in address.as_chunks::<16>().0.iter().enumerate() {
                        val +=
                            power * eq_index_msb(chunk, row.lookup_index() >> (128 - 16 * (g + 1)));
                        power *= gamma;
                    }
                    val
                };
                let prefix = source.prefix_len();
                let claim = source.representatives()[..prefix]
                    .iter()
                    .enumerate()
                    .map(|(i, row)| eq_index_msb(&cycle, i as u128) * row_val(row))
                    .sum::<AkitaField>()
                    + EqPolynomial::suffix_sum(&cycle, prefix) * row_val(&source[prefix]);
                let device_rows = Arc::new(DeferredBooleanityRows::new(&context, source).unwrap());
                device_rows.start();
                let mut early = Stage5InstructionRa::start(
                    Arc::clone(&context),
                    Arc::clone(&device_rows),
                    address.clone(),
                    rows,
                )
                .unwrap()
                .unwrap();
                let low_count = log_t.div_ceil(2);
                let binds: Vec<_> = cycle.iter().rev().take(low_count).copied().collect();
                early.try_dispatch(&binds);
                assert_eq!(early.low.is_empty(), round < low_count);
                session.park(InstructionRaLookupRows(Arc::clone(&device_rows)));
                session.park(early);
                session.park(InstructionRaSeed {
                    address: address.clone(),
                    cycle: cycle.clone(),
                });
                let config = InstructionRaVirtualizationMetalConfig::default();
                config.begin_early_message(&context, &mut session);
                assert!(session.state::<Stage5InstructionRa>().is_none());
                assert!(session.state::<EarlyInstructionRaMessage>().is_none());
                assert_eq!(Arc::strong_count(&device_rows), 2);
                let relation =
                    InstructionRaVirtualization::new(test_dimensions(log_t), address, cycle, 4);
                let _ = verify_metal_matches_cpu(
                    MetalInstructionRaVirtualization {
                        context: Arc::clone(&context),
                        config,
                    },
                    backend,
                    &mut session,
                    &relation,
                    (gamma, Some(claim)),
                    &point(883, 37, log_t),
                );
            });
        }
    }

    #[test]
    fn outer_workspace_reuse_preserves_undersized_and_returns_leases() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let log_t = 12;
        let config = InstructionRaVirtualizationMetalConfig {
            cutoff_elements: 1 << 6,
            ..Default::default()
        };
        let (dense_a_bytes, dense_b_bytes) = config.dense_table_bytes(log_t).unwrap();
        let fits = |b: &ColumnBuffers| {
            let (l1, l2) = (b.stage1.length(), b.stage2.length());
            l1.max(l2) >= dense_a_bytes && l1.min(l2) >= dense_b_bytes
        };
        let pool = ColumnPool::default();
        *pool.lock().unwrap() = Some(ColumnBuffers {
            cycles: 1 << 6,
            stage1: allocate_buffer(
                context.device(),
                dense_b_bytes,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap(),
            stage2: allocate_buffer(
                context.device(),
                dense_b_bytes / 2,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap(),
        });
        assert!(try_checkout_column_pool(&pool, fits).is_none());
        assert!(pool.lock().unwrap().is_some());

        *pool.lock().unwrap() = Some(ColumnBuffers {
            cycles: 1 << log_t,
            stage1: allocate_buffer(
                context.device(),
                dense_a_bytes + 4096,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap(),
            stage2: allocate_buffer(
                context.device(),
                dense_b_bytes + 4096,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap(),
        });
        let (s1, s2, lease) = try_checkout_column_pool(&pool, fits).unwrap();
        let mut spare = SpareFieldBuffers::new(vec![
            SpareBuffer::new(s1, Some(Arc::clone(&lease))),
            SpareBuffer::new(s2, Some(lease)),
        ]);
        assert!(pool.lock().unwrap().is_none());
        drop(
            config
                .prefaulted_storage(&context, log_t, Some(&mut spare))
                .unwrap()
                .unwrap(),
        );
        assert!(pool.lock().unwrap().is_some());
    }

    #[test]
    fn stage5_ra_worker_drop_closes_and_panic_propagates() {
        let (point_tx, point_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let running = Builder::new()
            .spawn(move || {
                assert_eq!(
                    point_rx.recv_timeout(Duration::from_secs(2)),
                    Err(RecvTimeoutError::Disconnected)
                );
                done_tx.send(()).unwrap();
                Ok(None)
            })
            .unwrap();
        drop(Stage5InstructionRaWorker {
            point: Some(point_tx),
            running: Some(running),
        });
        assert_eq!(done_rx.try_recv(), Ok(()));

        let panicking = Builder::new()
            .spawn(
                || -> Result<Option<PendingInstructionRaGroupMessages>, MetalError> {
                    #[expect(
                        clippy::panic,
                        reason = "injects a worker panic to verify resume_unwind"
                    )]
                    {
                        panic!("injected stage5 worker panic")
                    }
                },
            )
            .unwrap();
        let mut worker = Stage5InstructionRaWorker {
            point: None,
            running: Some(panicking),
        };
        let result = catch_unwind(AssertUnwindSafe(|| worker.finish()));
        assert!(result.is_err());
        if let Err(err) = result {
            assert_eq!(
                err.downcast_ref::<&str>().copied(),
                Some("injected stage5 worker panic")
            );
        }
    }

    #[test]
    fn non_capacity_metal_error_propagates_from_prepare() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let log_t = 12;
        with_trace_backend(log_t, 4, mixed_rows(19), |backend, _| {
            let relation = InstructionRaVirtualization::new(
                test_dimensions(log_t),
                point(700, 37, 128),
                point(400, 37, log_t),
                4,
            );
            let claims = InstructionRaVirtualizationInputClaims {
                instruction_ra: vec![AkitaField::zero(); 8],
            };
            let points = empty_points();
            let challenges = InstructionRaVirtualizationChallenges {
                gamma: AkitaField::from_u64(31),
            };
            let fail = FailNextCommitGuard::fail_at(&context, 1);
            let result = MetalInstructionRaVirtualization {
                context: Arc::clone(&context),
                config: InstructionRaVirtualizationMetalConfig {
                    cutoff_elements: 1 << 6,
                    ..Default::default()
                },
            }
            .admit(
                &mut ProofSession::default(),
                backend,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
            );
            assert!(matches!(
                result,
                Err(KernelError::Device { source }) if source.is::<MetalError>()
            ));
            assert_eq!(fail.injected_count(), 1);
        });
    }
}
