use jolt_akita::AkitaField;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
use jolt_verifier::stages::stage6b::booleanity::Booleanity;
use jolt_witness::JoltWitnessPlane;

use super::pushforward::EarlyMasses;
use super::solinas::BooleanitySequenceConfig;
use super::spartan_product::metal_error;
use super::MetalBackend;
use crate::optimized::booleanity::metal::{BooleanityDenseStorage, MetalBooleanityCycleKernel};
use crate::optimized::booleanity::OptimizedBooleanityAddress;
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

const TRACE_CUTOFF_ELEMENTS: usize = 1 << 18;
const CPU_TAIL_ELEMENTS: usize = 1 << 9;

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal
        .context
        .prewarm_booleanity_pipelines()
        .and_then(|()| metal.context.prewarm_touch_pages())
    {
        tracing::warn!(%error, "Metal booleanity pipeline prewarm failed");
    }
    backend.booleanity_cycle = Box::new(metal.clone());
    backend.booleanity_address = Box::new(PrefaultDuringAddressPhase(metal.clone()));
}

struct PrefaultDuringAddressPhase(MetalBackend);

impl PrepareKernel<AkitaField, BooleanityAddressPhase<AkitaField>> for PrefaultDuringAddressPhase {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, BooleanityAddressPhase<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = BooleanityAddressPhase<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        if let Some(storage) = BooleanityDenseStorage::prefault(
            &self.0.context,
            &self.0.aux_product_tables_pool,
            TRACE_CUTOFF_ELEMENTS,
            BooleanitySequenceConfig::default(),
            inputs.relation.dimensions(),
        ) {
            session.park(storage);
        }
        let early_tables = match session.take::<EarlyMasses>() {
            Some(early) => early
                .tables(
                    inputs.relation.dimensions().layout,
                    &inputs.relation.reference_cycle(),
                )
                .map_err(|message| KernelError::SumcheckKernel(metal_error(&message)))?,
            None => None,
        };
        OptimizedBooleanityAddress::prepare_with_masses(session, witness, inputs, |_| early_tables)
    }
}

impl PrepareKernel<AkitaField, Booleanity<AkitaField>> for MetalBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, Booleanity<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = Booleanity<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        MetalBooleanityCycleKernel::prepare(
            &self.context,
            TRACE_CUTOFF_ELEMENTS,
            CPU_TAIL_ELEMENTS,
            BooleanitySequenceConfig::default(),
            session,
            witness,
            inputs,
        )
    }
}
