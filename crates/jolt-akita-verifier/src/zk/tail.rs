use std::sync::Arc;

use akita_config::RecursiveCommitmentConfig;
use akita_error::AkitaError;
use akita_params::{
    digest_descriptor_bytes,
    zk::{
        AkitaZkL2Input, AkitaZkL2Plan, BLINDING_LOG_BASIS, DEFAULT_BOX_CAP_FAILURE_BITS,
        DEFAULT_CHALLENGE_OP_NORM, DEFAULT_PROJECTION_HONEST_ABORT_BITS,
        DEFAULT_WEAK_OPENING_FACTOR, MIN_RESIDUAL_SIGMA_BINDING_RANK,
    },
    ScheduleRowDigest,
};
use akita_zk_common::{
    compute_zk_tail_digest,
    pad_commit::{PadCommitmentParams, PadCommitmentSetup, PAD_DIGITS_PER_FIELD_ELEMENT},
    required_zk_shared_matrix_elements,
    sigma::{FirstMessageCommitSetup, ResidualCommitmentSetup, SigmaParams, SigmaWitnessLayout},
    AkitaZkProfile, CompletionAux2, CompletionZ26, CompletionZ27, Q128Profile, TailMatrixMode,
    ZkTailManifestEntry,
};
use jolt_zk::masking::PadLayout;

use crate::AkitaField;

pub type CompletionAux = RecursiveCommitmentConfig<CompletionAux2>;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ZWidth {
    Z26 = 26,
    Z27 = 27,
}

impl ZWidth {
    fn select(cap: u64) -> Result<Self, AkitaError> {
        match u32::try_from(cap) {
            Ok(bound) if CompletionZ26::covers_response_box(bound) => Ok(Self::Z26),
            Ok(bound) if CompletionZ27::covers_response_box(bound) => Ok(Self::Z27),
            _ => Err(AkitaError::InvalidSetup(format!(
                "Akita ZK response box {cap} exceeds the supported Z presets"
            ))),
        }
    }
}

pub struct TailPlan {
    pub width: ZWidth,
    plan: AkitaZkL2Plan,
    pad_params: PadCommitmentParams,
    first_msg_len: usize,
    opening_row_digest: ScheduleRowDigest,
    layout_digest: [u8; 32],
    pub nu_z: usize,
    pub nu_aux: usize,
    pub required: usize,
    pub pad_setup: PadCommitmentSetup<AkitaField>,
    pub sigma: SigmaParams,
}

impl TailPlan {
    pub fn new(
        residual: &ResidualCommitmentSetup<AkitaField>,
        layout: &PadLayout,
        opening_row_digest: ScheduleRowDigest,
    ) -> Result<Self, AkitaError> {
        if residual.inner_rank() < MIN_RESIDUAL_SIGMA_BINDING_RANK
            || residual.outer_rank() < MIN_RESIDUAL_SIGMA_BINDING_RANK
        {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK residual ranks are below the residual binding minimum".into(),
            ));
        }
        let d = residual.ring_dim();
        let pad_geometry = PadCommitmentParams::new(
            Q128Profile::MODULUS_PROFILE,
            d,
            MIN_RESIDUAL_SIGMA_BINDING_RANK,
            layout,
        )?;
        let operand_pad_cells = pad_geometry.operand_pad_cols * d;
        let half = 1u64 << (BLINDING_LOG_BASIS - 1);
        let config = residual.geometry().config;
        let mut input = AkitaZkL2Input {
            modulus: Q128Profile::MODULUS_PROFILE,
            claim_extension_degree: Q128Profile::EXT_DEGREE,
            rej1_alpha: config.rej1_alpha(),
            ring_dimension: Some(d),
            residual_witness_priv_len: residual.w_k_padded_len(),
            residual_witness_pub_len: 0,
            residual_witness_abs_bound: 1 << (residual.geometry().witness_log_basis - 1),
            residual_block_count: residual.live_blocks(),
            residual_block_cells: residual.block_width() * d,
            residual_pub_block_count: 0,
            min_inner_rows: residual.inner_image_len() / residual.live_blocks(),
            outer_slices: 1,
            outer_digits: residual.outer_digits(),
            outer_digit_abs_bound: 1 << (residual.outer_log_basis() - 1),
            pad_cells: (pad_geometry.pad_ring_cols + pad_geometry.g_mask_cols) * d,
            operand_pad_cells,
            operand_pad_l2_sq: (pad_geometry.num_operand_pads as u128)
                * (PAD_DIGITS_PER_FIELD_ELEMENT as u128)
                * u128::from(half * half),
            challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
            weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
            projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
            box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
        };
        let mut plan = AkitaZkL2Plan::select(&input)?;
        // Budget the prefix's excess residual blinding as private radix-16 cells.
        let insufficient_blinding = || {
            AkitaError::InvalidSetup(
                "Akita ZK residual blinding is shorter than the L2 plan requires".into(),
            )
        };
        let excess_blinding = residual
            .r_res_len()
            .checked_sub(plan.residual_blinding_cols * d)
            .ok_or_else(insufficient_blinding)?;
        if excess_blinding != 0 {
            input.pad_cells += excess_blinding;
            let adjusted = AkitaZkL2Plan::select(&input)?;
            if residual.r_res_len() < adjusted.residual_blinding_cols * d {
                return Err(insufficient_blinding());
            }
            plan = adjusted;
        }
        let width = ZWidth::select(plan.l_box_cap)?;
        let pad_params = PadCommitmentParams::from_l2_plan(&plan, layout)?;
        let first_msg_len =
            SigmaWitnessLayout::required_v_len(Some(residual.geometry()), &pad_params)?;
        let expanded = residual.expanded();
        let required = required_zk_shared_matrix_elements(
            Some(residual.geometry()),
            &pad_params,
            first_msg_len,
        )?;
        let pad_setup =
            PadCommitmentSetup::from_l2_plan_expanded(Arc::clone(expanded), &plan, layout)?;
        let sigma = SigmaParams::from_l2_plan(&plan, f64::from(config.rej1_alpha()))?;
        let first = FirstMessageCommitSetup::<
            AkitaField,
            { Q128Profile::FIRST_MSG_RING_DIM },
            { Q128Profile::COMPRESSION_D1 },
            { Q128Profile::COMPRESSION_D2 },
            { Q128Profile::CRT_NUM_PRIMES },
            { Q128Profile::FIRST_MSG_SLICES },
        >::from_expanded(Arc::clone(expanded), first_msg_len)?;
        let witness = SigmaWitnessLayout::compute(Some(residual), &pad_setup, &first)?;
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = witness.nu_aux;
        Ok(Self {
            width,
            plan,
            pad_params,
            first_msg_len,
            opening_row_digest,
            layout_digest: pad_layout_digest(layout),
            nu_z,
            nu_aux,
            required,
            pad_setup,
            sigma,
        })
    }

    pub fn entry(&self, mode: TailMatrixMode) -> ZkTailManifestEntry {
        let digest = compute_zk_tail_digest(
            &self.plan,
            &self.pad_params,
            &self.sigma,
            self.first_msg_len,
            self.nu_z,
            self.nu_aux,
            self.required,
            mode,
        );
        ZkTailManifestEntry {
            opening_row_digest: self.opening_row_digest,
            pad_layout_digest: self.layout_digest,
            nu_z: self.nu_z,
            nu_aux: self.nu_aux,
            required_stream_len: self.required,
            tail_digest: digest_descriptor_bytes(&[&[self.width as u8][..], &digest].concat()),
        }
    }
}

pub(super) fn pad_layout_digest(layout: &PadLayout) -> [u8; 32] {
    let mut bytes = b"jolt/akita-zk-pad-layout/v1".to_vec();
    bytes.extend(
        [
            layout.num_pads,
            layout.auxiliary.start,
            layout.auxiliary.end,
        ]
        .into_iter()
        .chain(layout.operand_pads.iter().map(|pad| pad.0))
        .flat_map(|size| (size as u64).to_le_bytes()),
    );
    digest_descriptor_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::{AkitaError, ZWidth};

    #[test]
    fn response_box_must_fit_both_signed_endpoints() {
        assert!(matches!(ZWidth::select((1 << 25) - 1), Ok(ZWidth::Z26)));
        assert!(matches!(ZWidth::select(1 << 25), Ok(ZWidth::Z27)));
        for cap in [1 << 26, 1 << 32] {
            assert!(matches!(
                ZWidth::select(cap),
                Err(AkitaError::InvalidSetup(_))
            ));
        }
    }
}
