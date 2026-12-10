use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::HammingWeightClaimReduction;
use jolt_witness::JoltWitnessPlane;

use super::pushforward::{self, CHUNK_BITS};
use super::solinas::{BooleanityRows, MetalError, SolinasMetal};
use super::spartan_product::metal_error;
use super::MetalBackend;
use crate::optimized::booleanity::metal::TraceBooleanityRows;
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::hamming_weight_claim_reduction::OptimizedHammingWeightClaimReduction;
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

const TRACE_CUTOFF_ELEMENTS: usize = 1 << 18;

struct HammingWeightFront {
    context: Arc<SolinasMetal>,
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal.context.prewarm_booleanity_address_pushforward() {
        tracing::warn!(%error, "Metal pushforward pipeline prewarm failed");
    }
    backend.hamming_weight_claim_reduction = Box::new(HammingWeightFront {
        context: Arc::clone(&metal.context),
    });
}

impl HammingWeightFront {
    /// Akita omits the zero digit of instruction and bytecode chunks, so those
    /// pushforward entries are cleared.
    fn pushforwards(
        &self,
        rows: BooleanityRows,
        host: &ConstantSuffix<InstructionCycleRow>,
        relation: &HammingWeightClaimReduction<AkitaField>,
    ) -> Result<Vec<Vec<AkitaField>>, MetalError> {
        let _span = tracing::info_span!("MetalHammingWeight::pushforwards").entered();
        let layout = relation.dimensions().layout;
        let masses = pushforward::masses(
            &self.context,
            rows,
            Some(host),
            (layout.instruction(), layout.bytecode(), layout.ram()),
            relation.r_cycle(),
        )?;
        let zero_omitted = layout.instruction() + layout.bytecode();
        Ok(masses
            .chunks(1 << CHUNK_BITS)
            .enumerate()
            .map(|(column, masses)| {
                let mut masses = masses.to_vec();
                if column < zero_omitted {
                    if let Some(zero) = masses.first_mut() {
                        *zero = AkitaField::zero();
                    }
                }
                masses
            })
            .collect())
    }
}

impl PrepareKernel<AkitaField, HammingWeightClaimReduction<AkitaField>> for HammingWeightFront {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, HammingWeightClaimReduction<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = HammingWeightClaimReduction<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let cycles = 1usize << relation.r_cycle().len();
        let rows = session
            .take::<TraceBooleanityRows>()
            .map(|rows| rows.0)
            .filter(|rows| {
                cfg!(feature = "akita")
                    && rows.len() == cycles
                    && cycles >= TRACE_CUTOFF_ELEMENTS
                    && dimensions.log_k_chunk == CHUNK_BITS
                    && relation.r_address().len() == CHUNK_BITS
                    && relation.virtualization_points().len() == dimensions.layout.total()
            })
            .zip(InstructionCycleRow::cached(session, witness, cycles));
        let Some((rows, host)) = rows else {
            return OptimizedHammingWeightClaimReduction.prepare(session, witness, inputs);
        };
        match self.pushforwards(rows, &host, relation) {
            Ok(g_evals) => OptimizedHammingWeightClaimReduction::kernel_from_pushforwards(
                relation,
                inputs.challenges,
                g_evals,
            ),
            Err(error)
                if error.is_capacity_error()
                    || matches!(
                        error,
                        MetalError::BooleanityAddressThreadgroupMemory { .. }
                            | MetalError::UnsupportedBooleanityExecutionWidth { .. }
                    ) =>
            {
                OptimizedHammingWeightClaimReduction.prepare(session, witness, inputs)
            }
            Err(error) => Err(KernelError::SumcheckKernel(metal_error(&error))),
        }
    }
}
