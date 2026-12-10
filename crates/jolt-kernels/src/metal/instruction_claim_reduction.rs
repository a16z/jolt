use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;
use jolt_witness::JoltWitnessPlane;

use super::deferred::DeferredKernel;
use super::solinas::{
    ColumnSource, PrefaultedProductTables, ProductSequence, ProductSequenceConfig,
    ProductTablesPool, SolinasMetal,
};
use super::spartan_outer::{drop_sequence, metal_error};
use super::MetalBackend;
use crate::optimized::instruction_claim_reduction::OptimizedInstructionClaimReductionKernel;
use crate::optimized::stage2_openings::Stage2Openings;
use crate::optimized::support::BundleStore;
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionClaimReductionMetalConfig {
    /// Traces shorter than this many cycles use the CPU kernel.
    pub trace_cutoff_elements: usize,
    /// Table length at which the rounds return to the CPU kernel.
    pub cutoff_elements: usize,
    pub dispatch: ProductSequenceConfig,
}

impl InstructionClaimReductionMetalConfig {
    pub(super) fn admits(&self, cycles: usize) -> bool {
        cycles >= self.trace_cutoff_elements && cycles > 2 * self.cutoff_elements
    }
}

impl Default for InstructionClaimReductionMetalConfig {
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
    if let Err(error) = metal
        .context
        .prewarm_product_pipelines(1)
        .and_then(|()| metal.context.prewarm_touch_pages())
    {
        tracing::warn!(%error, "Metal instruction claim-reduction pipeline prewarm failed");
    }
    backend.instruction_claim_reduction = Box::new(MetalInstructionClaimReduction {
        context: Arc::clone(&metal.context),
        config: metal.config.instruction_claim_reduction,
    });
}

struct MetalInstructionClaimReduction {
    context: Arc<SolinasMetal>,
    config: InstructionClaimReductionMetalConfig,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefaultedClaimReductionTables(PrefaultedProductTables);

pub(super) fn prefault_storage(
    context: &SolinasMetal,
    pool: &ProductTablesPool,
    config: &InstructionClaimReductionMetalConfig,
    session: &mut ProofSession,
    cycles: usize,
) {
    if !config.admits(cycles) || session.state::<PrefaultedClaimReductionTables>().is_some() {
        return;
    }
    match context.prefault_pooled_product_tables(
        pool,
        1,
        super::stage2_columns::dense_table_elements(cycles),
    ) {
        Ok(tables) => session.park(PrefaultedClaimReductionTables(tables)),
        Err(error) if error.is_capacity_error() => {}
        Err(error) => {
            tracing::warn!(%error, "Metal instruction claim-reduction storage prefault failed");
        }
    }
}

type KernelBox =
    Box<dyn SumcheckKernel<AkitaField, Relation = InstructionClaimReduction<AkitaField>>>;

impl PrepareKernel<AkitaField, InstructionClaimReduction<AkitaField>>
    for MetalInstructionClaimReduction
{
    /// Defers preparation so the batch can start before this shorter relation is ready.
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, InstructionClaimReduction<AkitaField>>,
    ) -> Result<KernelBox, KernelError<AkitaField>> {
        let tau_low = inputs.relation.tau_low().to_vec();
        let cycles = 1usize << tau_low.len();
        let rows = BundleStore::resolve(witness, cycles)?;
        let shared = Stage2Openings::shared(session, &rows, cycles);
        let gamma = inputs.challenges.gamma;
        let config = self.config;
        let mut prefaulted = session
            .take::<PrefaultedClaimReductionTables>()
            .map(|tables| tables.0);
        let shared_columns = super::stage2_columns::take_with_pair(session);
        let columns = shared_columns.as_ref().map(|(c, _)| Arc::clone(c));
        if !config.admits(cycles) {
            return DeferredKernel::spawn(tau_low.len(), move || {
                Ok(Box::new(
                    OptimizedInstructionClaimReductionKernel::new(&tau_low, rows, gamma)?
                        .with_shared_openings(shared),
                ) as Box<_>)
            });
        }
        let mut pair_guard = shared_columns
            .as_ref()
            .and_then(|(_, pair)| pair.register_icr(cycles));
        let context = Arc::clone(&self.context);
        DeferredKernel::spawn_accelerator(tau_low.len(), move || {
            let _span =
                tracing::info_span!("MetalInstructionClaimReduction::prepare", cycles).entered();
            let mut sequence = None;
            let cpu = OptimizedInstructionClaimReductionKernel::with_combined(
                &tau_low,
                rows,
                gamma,
                |gruen, prefix_cycles, _tail, cell| {
                    let Some(columns) = columns.as_ref() else {
                        return OptimizedInstructionClaimReductionKernel::collect_combined(
                            prefix_cycles,
                            cell,
                        );
                    };
                    let source = ColumnSource::ClaimReduction(
                        OptimizedInstructionClaimReductionKernel::operand_weights(gamma),
                    );
                    let prepared = context
                        .prepare_column_product_sequence(
                            prefaulted.take(),
                            columns,
                            source,
                            gruen.e_in_current(),
                            gruen.e_out_current(),
                            config.dispatch,
                        )
                        .and_then(|mut sequence| {
                            if let Some(guard) = pair_guard.take() {
                                sequence.attach_stage2_pair(
                                    guard,
                                    source,
                                    gruen.e_in_current(),
                                    gruen.e_out_current(),
                                )?;
                            }
                            Ok(sequence)
                        });
                    match prepared {
                        Ok(prepared) => {
                            sequence = Some(prepared);
                            Ok(Vec::new())
                        }
                        Err(error) if error.is_capacity_error() => {
                            drop(pair_guard.take());
                            OptimizedInstructionClaimReductionKernel::collect_combined(
                                prefix_cycles,
                                cell,
                            )
                        }
                        Err(error) => {
                            drop(pair_guard.take());
                            Err(KernelError::SumcheckKernel(metal_error(&error)))
                        }
                    }
                },
            )?
            .with_shared_openings(shared);
            Ok(match sequence {
                Some(sequence) => Box::new(MetalInstructionClaimReductionKernel {
                    cpu,
                    cutoff_elements: config.cutoff_elements,
                    sequence: Some(sequence),
                }) as Box<_>,
                None => Box::new(cpu),
            })
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalInstructionClaimReductionKernel {
    cpu: OptimizedInstructionClaimReductionKernel<AkitaField>,
    cutoff_elements: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<ProductSequence>,
}

impl MetalInstructionClaimReductionKernel {
    fn restore_cpu_tail(
        &mut self,
        sequence: &ProductSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let mut tables = vec![vec![AkitaField::zero(); sequence.current_elements()]];
        sequence
            .read_current_factor_tables(&mut tables)
            .map_err(|error| metal_error(&error))?;
        self.cpu
            .metal_restore_dense(tables.pop().unwrap_or_default());
        Ok(())
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>>
    for MetalInstructionClaimReductionKernel
{
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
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
                return self.cpu.prove_round(bind, round, previous_claim);
            }
            let _span = tracing::info_span!(
                "MetalInstructionClaimReduction::round",
                elements = sequence.current_elements()
            )
            .entered();
            let sums = if let Some(challenge) = bind {
                self.cpu.metal_bind_offloaded(challenge)?;
                let (e_in, e_out) = self.cpu.metal_weights();
                sequence.bind_and_message(challenge, e_in, e_out)
            } else {
                let (e_in, e_out) = self.cpu.metal_weights();
                sequence.message(e_in, e_out)
            }
            .map_err(|error| metal_error(&error))?;
            self.sequence = Some(sequence);
            let slope = sums
                .first()
                .ok_or_else(|| metal_error(&"claim-reduction device message is empty"))?;
            return Ok(self.cpu.metal_message(*slope, round, previous_claim)?);
        }
        self.cpu.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_cpu_tail(&sequence)?;
            drop_sequence(sequence);
        }
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalInstructionClaimReductionKernel {
    type Relation = InstructionClaimReduction<AkitaField>;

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
