use super::{compute_error, MetalTraceSetup};
use akita_error::AkitaError;
use akita_metal::dense::packed::{self, PackedDigits};
use akita_pcs::custom_source::{
    CommitInnerPlan, DecomposeFoldPlan, PackedDigitCommitKernel, PackedDigitSlice,
};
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
    fn decompose_fold(
        &self,
        coefficients: &[AkitaField],
        plan: DecomposeFoldPlan<'_>,
    ) -> Result<Option<Vec<i32>>, AkitaError> {
        if plan.num_positions_per_block != 512 || plan.num_digits != 5 || plan.log_basis != 14 {
            return Ok(None);
        }
        for challenge in plan.challenges {
            challenge.validate::<512>()?;
        }
        let challenges: Vec<_> = plan
            .challenges
            .iter()
            .map(|c| akita_metal::onehot_fold::OneHotFoldChallenge {
                positions: &c.positions,
                coefficients: &c.coeffs,
            })
            .collect();
        if !akita_metal::dense_fold::supports_bound(&challenges) {
            return Ok(None);
        }
        akita_metal::dense_fold::fold(&self.shared.metal, coefficients, 512, &challenges)
            .map(Some)
            .map_err(compute_error)
    }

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

/// Below this many rings the host commits a recursive witness faster than
/// the device prepares its key.
const MIN_PACKED_RINGS: usize = 1 << 14;

pub(super) struct PackedCompute {
    pub(super) shared: Arc<MetalTraceSetup>,
}
impl Debug for PackedCompute {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MetalPackedCompute").finish_non_exhaustive()
    }
}
impl PackedDigitCommitKernel<AkitaField> for PackedCompute {
    fn commit(
        &self,
        expanded: &AkitaExpandedSetup<AkitaField>,
        digits: PackedDigitSlice<'_>,
        plan: &CommitInnerPlan,
    ) -> Result<Option<Vec<AkitaField>>, AkitaError> {
        let (rows, width) = (plan.n_a, plan.num_positions_per_block);
        if plan.ring_dimension != 512
            || plan.num_digits_inner != 1
            || digits.len / 512 < MIN_PACKED_RINGS
            || !std::ptr::eq(expanded, self.shared.expanded.as_ref())
            || !packed::supports(rows, width, digits.abs_bound)
        {
            return Ok(None);
        }
        let Some(matrix) = rows
            .checked_mul(width)
            .and_then(|rings| rings.checked_mul(512))
            .and_then(|fields| expanded.shared_matrix().as_field_slice().get(..fields))
        else {
            return Ok(None);
        };
        packed::commit(
            &self.shared.metal,
            matrix,
            rows,
            width,
            plan.num_live_blocks,
            PackedDigits {
                storage: digits.storage,
                bit_width: digits.bit_width,
                first: digits.first,
                stored: digits.stored,
                len: digits.len,
                abs_bound: digits.abs_bound,
            },
        )
        .map(Some)
        .map_err(compute_error)
    }
}
