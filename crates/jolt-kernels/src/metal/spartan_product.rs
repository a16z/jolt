use core::fmt::Display;
use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_witness::JoltWitnessPlane;

use super::deferred::DeferredKernel;
use super::solinas::{
    ColumnSource, EarlyStage3FoldsShare, MetalError, PrefaultedProductTables, ProductSequence,
    ProductSequenceConfig, ProductTablesPool, SolinasMetal, Stage2Columns, Stage2OpeningBlocks,
};
use super::spartan_shift::EarlyStage3FoldsSlot;
use super::MetalBackend;
use crate::mem::drop_in_background_thread;
use crate::optimized::spartan_product::{OffloadedProductRemainder, OptimizedProductRemainder};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

const FACTORS: usize = 2;
const STAGE3_EARLY_FOLDS_TRIGGER_ELEMENTS: usize = 1 << 21;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductRemainderMetalConfig {
    pub trace_cutoff_elements: usize,
    pub cutoff_elements: usize,
    pub dispatch: ProductSequenceConfig,
}

impl ProductRemainderMetalConfig {
    pub(super) fn admits(&self, cycles: usize) -> bool {
        cycles >= self.trace_cutoff_elements && cycles > 2 * self.cutoff_elements
    }
}

impl Default for ProductRemainderMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 16,
            cutoff_elements: 1 << 13,
            dispatch: ProductSequenceConfig::default(),
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefaultedProductRemainderTables(PrefaultedProductTables);

pub(super) fn prefault_storage(
    context: &SolinasMetal,
    pool: &ProductTablesPool,
    config: &ProductRemainderMetalConfig,
    session: &mut ProofSession,
    cycles: usize,
) {
    if !config.admits(cycles) {
        return;
    }
    match context.checkout_or_prefault_product_tables(
        pool,
        FACTORS,
        super::stage2_columns::dense_table_elements(cycles),
    ) {
        Ok(tables) => session.park(PrefaultedProductRemainderTables(tables)),
        Err(error) if error.is_capacity_error() => {}
        Err(error) => tracing::warn!(%error, "Metal product remainder storage prefault failed"),
    }
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal
        .context
        .prewarm_product_pipelines(FACTORS)
        .and_then(|()| metal.context.prewarm_touch_pages())
    {
        tracing::warn!(%error, "Metal product remainder pipeline prewarm failed");
    }
    backend.spartan_product_remainder = Box::new(MetalProductRemainder {
        context: Arc::clone(&metal.context),
        config: metal.config.spartan_product_remainder,
    });
}

struct MetalProductRemainder {
    context: Arc<SolinasMetal>,
    config: ProductRemainderMetalConfig,
}

type KernelBox = Box<dyn SumcheckKernel<AkitaField, Relation = ProductRemainder<AkitaField>>>;

impl PrepareKernel<AkitaField, ProductRemainder<AkitaField>> for MetalProductRemainder {
    fn prepare(
        &self,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, ProductRemainder<AkitaField>>,
    ) -> Result<KernelBox, KernelError<AkitaField>> {
        let rounds = inputs.relation.rounds();
        let config = self.config;
        let prefaulted = session
            .take::<PrefaultedProductRemainderTables>()
            .map(|tables| tables.0);
        if !config.admits(1usize << rounds) {
            let fill = OptimizedProductRemainder::prepare_tables_later(session, &inputs)?;
            return DeferredKernel::spawn(rounds, fill);
        }
        let mut host = OffloadedProductRemainder::unfilled(session, &inputs)?;
        let context = Arc::clone(&self.context);
        let shared_columns = super::stage2_columns::shared_with_pair(session);
        let columns = shared_columns.as_ref().map(|(c, _)| Arc::clone(c));
        let pair_guard = shared_columns
            .as_ref()
            .and_then(|(_, pair)| pair.register_pr(1usize << rounds));
        let early_folds = session
            .state::<EarlyStage3FoldsSlot>()
            .map(|slot| Arc::clone(&slot.0));
        DeferredKernel::spawn_accelerator(rounds, move || {
            let _span = tracing::info_span!("MetalProductRemainder::prepare").entered();
            let cycles = host.cycles();
            let (e_in, e_out) = host.weights();
            let (e_in, e_out) = (e_in.to_vec(), e_out.to_vec());
            let (prepared, cols) = if let Some(shared) = columns.as_ref() {
                let source = ColumnSource::ProductRemainder(host.lane_weights()?);
                let res = context
                    .prepare_column_product_sequence(
                        prefaulted,
                        shared,
                        source,
                        &e_in,
                        &e_out,
                        config.dispatch,
                    )
                    .and_then(|mut sequence| {
                        if let Some(guard) = pair_guard {
                            sequence.attach_stage2_pair(guard, source, &e_in, &e_out)?;
                        }
                        Ok(sequence)
                    });
                (res.map(Ok), columns.map(|c| (c, context)))
            } else {
                let res = context.prepare_prefaulted_product_sequence_in_place(
                    prefaulted,
                    cycles,
                    FACTORS,
                    &e_in,
                    &e_out,
                    config.dispatch,
                    |tables| {
                        let (left, right) = tables.split_at_mut(cycles);
                        host.fill(left, right)
                    },
                );
                (res, None)
            };
            match prepared {
                Ok(sequence) => {
                    let sequence = sequence?;
                    if cols.is_none() {
                        sequence
                            .make_resident()
                            .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?;
                    } else {
                        host.offload_tables();
                    }
                    Ok(Box::new(MetalProductRemainderKernel {
                        host,
                        cutoff_elements: config.cutoff_elements,
                        sequence: Some(sequence),
                        opening_blocks: None,
                        columns: cols,
                        early_folds,
                    }) as Box<_>)
                }
                Err(error) if is_product_capacity_refusal(&error) => host.into_host(),
                Err(error) => Err(KernelError::SumcheckKernel(metal_error(&error))),
            }
        })
    }
}

pub(super) fn is_product_capacity_refusal(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(
            error,
            MetalError::UnsupportedProductSequenceExecutionWidth { .. }
        )
}

pub(super) fn metal_error(error: &dyn Display) -> SumcheckKernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: error.to_string(),
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalProductRemainderKernel {
    host: OffloadedProductRemainder<AkitaField>,
    cutoff_elements: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<ProductSequence>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    opening_blocks: Option<Stage2OpeningBlocks>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    columns: Option<(Arc<Stage2Columns>, Arc<SolinasMetal>)>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    early_folds: Option<Arc<EarlyStage3FoldsShare>>,
}

impl MetalProductRemainderKernel {
    fn maybe_begin_opening_blocks(&mut self) -> Result<(), SumcheckKernelError<AkitaField>> {
        if self.opening_blocks.is_some() {
            return Ok(());
        }
        let Some((columns, context)) = &self.columns else {
            return Ok(());
        };
        match super::stage2_columns::begin_opening_blocks(
            context,
            columns,
            &self.host.cycle_point(),
        ) {
            Ok(blocks) => self.opening_blocks = blocks,
            Err(error) if is_product_capacity_refusal(&error) => {}
            Err(error) => return Err(metal_error(&error)),
        }
        Ok(())
    }

    fn restore_and_release_sequence(
        &mut self,
        sequence: ProductSequence,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let mut tables = vec![vec![AkitaField::zero(); sequence.current_elements()]; FACTORS];
        sequence
            .read_current_factor_tables(&mut tables)
            .map_err(|error| metal_error(&error))?;
        let right = tables.pop().unwrap_or_default();
        let left = tables.pop().unwrap_or_default();
        self.host.restore_dense(left, right);
        // Pooled sequences return buffers without unmapping; drop synchronously so stage 4 sees them.
        if sequence.is_leased() {
            drop(sequence);
        } else {
            drop_in_background_thread(sequence);
        }
        Ok(())
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalProductRemainderKernel {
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
            if sequence.current_elements() <= STAGE3_EARLY_FOLDS_TRIGGER_ELEMENTS {
                if let Some(share) = self.early_folds.take() {
                    share.trigger().map_err(|error| metal_error(&error))?;
                }
            }
            if sequence.current_elements() <= self.cutoff_elements {
                self.restore_and_release_sequence(sequence)?;
                self.maybe_begin_opening_blocks()?;
                return self.host.host().prove_round(bind, round, previous_claim);
            }
            let Some(challenge) = bind else {
                if self.host.has_first_message() {
                    self.sequence = Some(sequence);
                    return Ok(self.host.first_message(round, previous_claim)?);
                }
                let (e_in, e_out) = self.host.weights();
                let q_evals = sequence
                    .message(e_in, e_out)
                    .map_err(|error| metal_error(&error))?;
                self.sequence = Some(sequence);
                return Ok(self.host.message(&q_evals, round, previous_claim)?);
            };
            let _span = tracing::info_span!(
                "MetalProductRemainder::round",
                elements = sequence.current_elements()
            )
            .entered();
            self.host.bind_offloaded(challenge)?;
            let (e_in, e_out) = self.host.weights();
            let q_evals = sequence
                .bind_and_message(challenge, e_in, e_out)
                .map_err(|error| metal_error(&error))?;
            self.sequence = Some(sequence);
            return Ok(self.host.message(&q_evals, round, previous_claim)?);
        }
        let poly = self.host.host().prove_round(bind, round, previous_claim)?;
        self.maybe_begin_opening_blocks()?;
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if let Some(sequence) = self.sequence.take() {
            self.restore_and_release_sequence(sequence)?;
        }
        self.host.host().finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalProductRemainderKernel {
    type Relation = ProductRemainder<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        if let Some((columns, context)) = self.columns.take() {
            let point = self.host.cycle_point();
            match super::stage2_columns::opening_values(
                &context,
                &columns,
                &point,
                self.opening_blocks.take(),
            ) {
                Ok(values) => self.host.provide_openings(point, values),
                Err(error) if is_product_capacity_refusal(&error) => {}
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
