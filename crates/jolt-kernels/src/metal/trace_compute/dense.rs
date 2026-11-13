use super::{compute_error, MetalTraceSetup};
use akita_error::AkitaError;
use akita_pcs::custom_source::CommitInnerPlan;
use akita_types::{AkitaExpandedSetup, RingVec};
use jolt_akita::{AkitaField, DenseCommitKernel};
use std::{
    fmt::{Debug, Formatter, Result as FmtResult},
    sync::Arc,
};

pub(super) struct DenseCompute {
    pub(super) shared: Arc<MetalTraceSetup>,
}
impl Debug for DenseCompute {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MetalDenseCompute").finish_non_exhaustive()
    }
}
impl DenseCommitKernel for DenseCompute {
    fn supports(&self, plan: &CommitInnerPlan) -> bool {
        plan.ring_dimension == 512
            && plan.n_a == 2
            && plan.num_positions_per_block == 512
            && plan.num_digits_inner == 5
            && plan.log_basis_inner == 14
            && plan.num_live_blocks != 0
            && self.shared.expanded.shared_matrix().num_field_elements() >= 2 * 2560 * 512
    }
    fn commit(
        &self,
        expanded: &AkitaExpandedSetup<AkitaField>,
        coefficients: &[AkitaField],
        plan: &CommitInnerPlan,
    ) -> Result<RingVec<AkitaField>, AkitaError> {
        if !self.supports(plan) || !std::ptr::eq(expanded, self.shared.expanded.as_ref()) {
            return Err(compute_error("dense Metal setup or geometry mismatch"));
        }
        let matrix = expanded
            .shared_matrix()
            .as_field_slice()
            .get(..2 * 2560 * 512)
            .ok_or_else(|| compute_error("dense public matrix prefix missing"))?;
        let output = akita_metal::dense::commit(
            &self.shared.metal,
            matrix,
            coefficients,
            plan.num_live_blocks,
        )
        .map_err(compute_error)?;
        RingVec::from_coeffs_with_ring_dim(output, 512)
    }
}
