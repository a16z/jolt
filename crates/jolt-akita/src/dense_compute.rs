//! Optional inner arithmetic with the ordinary dense opening implementation.
use crate::{adapters::AkitaBackendExtField, AkitaField};
use akita_error::AkitaError;
use akita_pcs::custom_source::{
    cpu_external_inner_commitment_capability, cpu_external_inner_prepared_setup,
    AvailablePolynomialTypes, BackendKindId, CommitInnerPlan, CommitSourceDescriptor,
    CommitmentSource, CpuFoldResponses, CpuPreparedSetup, DecomposeFoldBatchPlan,
    DecomposeFoldPlan, DecomposeFoldWitness, ExternalInnerCommitmentCapability,
    ExternalInnerCommitmentInput, ExternalInnerCommitmentOperation, ExternalOperationIdentity,
    OpeningBatchKernel, OpeningFoldOutput, OpeningFoldPlan, PolynomialRepresentation,
    PolynomialTypeSelection, PreparedExternalInnerCommitment, RootOpeningSource, RootPolyMeta,
    RootPolyShape, SourceCoefficients, SubringCoefficientPackingBatchKernel,
    SubringCoefficientPackingPartials, SubringCoefficientPackingPlan,
};
use akita_pcs::{CpuBackend, DensePoly};
use akita_types::{AkitaExpandedSetup, RingVec};
use std::{any::Any, borrow::Cow, fmt::Debug, sync::Arc};

/// Arithmetic for a dense source whose storage and opening remain CPU-owned.
/// Admission is side-effect-free; errors after admission must propagate.
pub trait DenseCommitKernel: Debug + Send + Sync {
    /// Optional exact integer opening arithmetic. None declines before execution;
    /// admitted failures propagate. Returned coefficients are position/digit/ring.
    fn decompose_fold(
        &self,
        _coefficients: &[AkitaField],
        _plan: DecomposeFoldPlan<'_>,
    ) -> Result<Option<Vec<i32>>, AkitaError> {
        Ok(None)
    }
    fn supports(&self, plan: &CommitInnerPlan) -> bool;
    fn commit(
        &self,
        expanded: &AkitaExpandedSetup<AkitaField>,
        coefficients: &[AkitaField],
        plan: &CommitInnerPlan,
    ) -> Result<RingVec<AkitaField>, AkitaError>;
}

pub(crate) struct DenseComputeSource {
    pub(crate) poly: DensePoly<AkitaField>,
    pub(crate) kernel: Arc<dyn DenseCommitKernel>,
}
struct DenseOperation;
impl DenseOperation {
    fn capability() -> Result<ExternalInnerCommitmentCapability, AkitaError> {
        cpu_external_inner_commitment_capability::<DenseComputeSource, Self, AkitaField>(
            "jolt-dense-compute",
        )
    }
}
impl ExternalInnerCommitmentOperation<AkitaField> for DenseOperation {
    fn identity(&self) -> ExternalOperationIdentity {
        ExternalOperationIdentity::of::<DenseComputeSource, Self, CpuPreparedSetup<AkitaField>>()
    }
    fn commit_group(
        &self,
        plan: &CommitInnerPlan,
        sources: &[ExternalInnerCommitmentInput<'_>],
        context: &dyn Any,
    ) -> Result<Vec<RingVec<AkitaField>>, AkitaError> {
        let prepared = cpu_external_inner_prepared_setup::<AkitaField>(context)?;
        sources
            .iter()
            .map(|input| {
                let source = input.payload::<DenseComputeSource>()?;
                source
                    .kernel
                    .commit(prepared.expanded(), source.poly.field_coeffs(), plan)
            })
            .collect()
    }
}
impl RootPolyMeta<AkitaField> for DenseComputeSource {
    fn num_vars(&self) -> usize {
        RootPolyMeta::num_vars(&self.poly)
    }
}
impl<const D: usize> RootPolyShape<AkitaField, D> for DenseComputeSource {
    fn num_vars(&self) -> usize {
        RootPolyMeta::num_vars(&self.poly)
    }
    fn num_ring_elems(&self) -> usize {
        <DensePoly<AkitaField> as RootPolyShape<AkitaField, D>>::num_ring_elems(&self.poly)
    }
}
impl SourceCoefficients<AkitaField> for DenseComputeSource {
    fn source_coefficients(&self) -> Result<Cow<'_, [AkitaField]>, AkitaError> {
        self.poly.source_coefficients()
    }
}
impl CommitmentSource<AkitaField> for DenseComputeSource {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        self.poly.descriptor()
    }
    fn committed_centered_reach(
        &self,
        modulus: u128,
        threshold: u128,
    ) -> Result<(u128, u128), AkitaError> {
        self.poly.committed_centered_reach(modulus, threshold)
    }
    fn available_polynomial_types(
        &self,
        plan: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        self.poly.available_polynomial_types(plan)
    }
    fn represent_as(
        &self,
        selected: PolynomialTypeSelection,
        plan: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, AkitaField>, AkitaError> {
        self.poly.represent_as(selected, plan)
    }
    fn external_inner_commitment_capability(
        &self,
        backend: BackendKindId,
        plan: &CommitInnerPlan,
    ) -> Result<Option<ExternalInnerCommitmentCapability>, AkitaError> {
        let c = DenseOperation::capability()?;
        Ok((backend == c.backend() && self.kernel.supports(plan)).then_some(c))
    }
    fn prepare_external_inner_commitment(
        &self,
        selected: ExternalInnerCommitmentCapability,
        plan: &CommitInnerPlan,
    ) -> Result<PreparedExternalInnerCommitment<'_, AkitaField>, AkitaError> {
        if selected != DenseOperation::capability()? || !self.kernel.supports(plan) {
            return Err(AkitaError::InvalidInput(
                "dense arithmetic capability mismatch".into(),
            ));
        }
        PreparedExternalInnerCommitment::new(selected, self, &DenseOperation, None)
    }
}
pub(crate) struct DenseComputeBatch<'a, const D: usize>(&'a [&'a DenseComputeSource]);
impl<const D: usize> RootOpeningSource<AkitaField, D> for DenseComputeSource {
    type OpeningView<'a> =
        <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::OpeningView<'a>;
    type OpeningBatchView<'a> = DenseComputeBatch<'a, D>;
    fn opening_view(&self) -> Result<Self::OpeningView<'_>, AkitaError> {
        <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::opening_view(&self.poly)
    }
    fn opening_batch<'a>(polys: &'a [&'a Self]) -> Result<Self::OpeningBatchView<'a>, AkitaError> {
        for p in polys {
            let _ =
                <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::opening_view(&p.poly)?;
        }
        Ok(DenseComputeBatch(polys))
    }
}
impl<const D: usize> OpeningBatchKernel<DenseComputeBatch<'_, D>, AkitaField, D>
    for CpuBackend<AkitaField, AkitaBackendExtField>
{
    fn evaluate_and_fold_batch(
        &self,
        prepared: Option<&Self::PreparedSetup>,
        source: DenseComputeBatch<'_, D>,
        plan: OpeningFoldPlan<'_, AkitaField>,
    ) -> Result<Vec<OpeningFoldOutput<AkitaField, D>>, AkitaError> {
        let polys = source.0.iter().map(|p| &p.poly).collect::<Vec<_>>();
        let view =
            <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::opening_batch(&polys)?;
        <Self as OpeningBatchKernel<_, AkitaField, D>>::evaluate_and_fold_batch(
            self, prepared, view, plan,
        )
    }
    fn decompose_fold_batch(
        &self,
        prepared: Option<&Self::PreparedSetup>,
        source: DenseComputeBatch<'_, D>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> Result<CpuFoldResponses, AkitaError> {
        if let (512, [poly]) = (D, source.0) {
            let (positions, digits, basis) = plan.scalar_params();
            if positions != 0 {
                let blocks = plan.validate_uniform_batch(std::iter::once(
                    RootPolyShape::<AkitaField, D>::num_live_ring_elems(&poly.poly)
                        .div_ceil(positions),
                ))?;
                let selected = match plan {
                    DecomposeFoldBatchPlan::Sparse { challenges, .. } => Some((challenges, false)),
                    DecomposeFoldBatchPlan::SparseChunked {
                        challenges,
                        chunk_ranges,
                        ..
                    } if chunk_ranges.len() == 1
                        && chunk_ranges
                            .first()
                            .is_some_and(|range| range.start == 0 && range.end == blocks) =>
                    {
                        Some((challenges.as_slice(), true))
                    }
                    DecomposeFoldBatchPlan::SparseChunked { .. } => None,
                };
                if let Some((challenges, chunked)) = selected {
                    if let Some(flat) = poly.kernel.decompose_fold(
                        poly.poly.field_coeffs(),
                        DecomposeFoldPlan {
                            challenges,
                            num_positions_per_block: positions,
                            num_digits: digits,
                            log_basis: basis,
                        },
                    )? {
                        let expected = akita_error::checked::product([positions, digits, D])
                            .ok_or_else(|| {
                                AkitaError::InvalidInput("dense fold output extent overflow".into())
                            })?;
                        if flat.len() != expected {
                            return Err(AkitaError::InvalidSize {
                                expected,
                                actual: flat.len(),
                            });
                        }
                        let witness = DecomposeFoldWitness::from_centered_flat::<D>(flat)?;
                        return if chunked {
                            CpuFoldResponses::chunked::<D>(vec![witness])
                        } else {
                            Ok(CpuFoldResponses::sparse(witness))
                        };
                    }
                }
            }
        }
        let polys = source.0.iter().map(|p| &p.poly).collect::<Vec<_>>();
        let view =
            <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::opening_batch(&polys)?;
        <Self as OpeningBatchKernel<_, AkitaField, D>>::decompose_fold_batch(
            self, prepared, view, plan,
        )
    }
}
impl<const D: usize>
    SubringCoefficientPackingBatchKernel<
        DenseComputeBatch<'_, D>,
        AkitaField,
        AkitaBackendExtField,
        D,
    > for CpuBackend<AkitaField, AkitaBackendExtField>
{
    fn coefficient_packing_partials_batch(
        &self,
        prepared: Option<&Self::PreparedSetup>,
        source: DenseComputeBatch<'_, D>,
        plan: SubringCoefficientPackingPlan<'_, AkitaBackendExtField>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<AkitaField>>, AkitaError> {
        let polys = source.0.iter().map(|p| &p.poly).collect::<Vec<_>>();
        let view =
            <DensePoly<AkitaField> as RootOpeningSource<AkitaField, D>>::opening_batch(&polys)?;
        <Self as SubringCoefficientPackingBatchKernel<_,AkitaField,AkitaBackendExtField,D>>::coefficient_packing_partials_batch(self,prepared,view,plan)
    }
}
