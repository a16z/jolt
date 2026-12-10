use std::sync::Arc;

use akita_error::AkitaError;
use akita_params::{
    digest_descriptor_bytes,
    zk::{
        AkitaZkL2Input, AkitaZkL2Plan, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
        DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
        MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
    },
    ScheduleRowDigest,
};
use akita_zk_common::{
    compute_zk_tail_digest,
    pad_commit::{PadCommitmentParams, PadCommitmentSetup, PAD_DIGITS_PER_SCALAR},
    required_zk_shared_matrix_elements,
    sigma::{FirstMessageCommitSetup, ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout},
    AkitaZkProfile, Q128Profile, ZkTailManifestEntry,
};
use jolt_zk::masking::PadLayout;

use crate::AkitaField;

pub struct TailPlan {
    pub pad_setup: PadCommitmentSetup<AkitaField>,
    pub sigma: SigmaParams,
    pub entry: ZkTailManifestEntry,
}

impl TailPlan {
    pub fn new(
        anchor: &ResidualAnchorSetup<AkitaField>,
        layout: &PadLayout,
        opening_row_digest: ScheduleRowDigest,
    ) -> Result<Self, AkitaError> {
        if anchor.n_a() < MIN_RESIDUAL_SIGMA_BINDING_RANK
            || anchor.n_b() < MIN_RESIDUAL_SIGMA_BINDING_RANK
        {
            return Err(AkitaError::InvalidSetup(
                "Whiteout anchor ranks are below the residual binding minimum".into(),
            ));
        }
        let d = anchor.ring_dim();
        let pad_geometry = PadCommitmentParams::new(
            Q128Profile::MODULUS_PROFILE,
            d,
            MIN_RESIDUAL_SIGMA_BINDING_RANK,
            layout,
        )?;
        let const_ops_cells = pad_geometry.const_op_ring_cols * d;
        let half = 1u64 << (RESIDUAL_RANDOMNESS_LOG_BASIS - 1);
        let config = anchor.geometry().config;
        let mut input = AkitaZkL2Input {
            modulus: Q128Profile::MODULUS_PROFILE,
            claim_extension_degree: Q128Profile::EXT_DEGREE,
            rej1_alpha: config.rej1_alpha(),
            ring_dimension: Some(d),
            residual_witness_priv_len: anchor.w_k_padded_len(),
            residual_witness_pub_len: 0,
            residual_witness_abs_bound: 1 << (anchor.geometry().witness_log_basis - 1),
            residual_block_count: anchor.live_blocks(),
            residual_block_cells: anchor.cols_a() * d,
            residual_pub_block_count: 0,
            min_inner_rows: anchor.inner_image_len() / anchor.live_blocks(),
            outer_slices: 1,
            outer_digits: anchor.outer_digits(),
            outer_digit_abs_bound: 1 << (anchor.outer_log_basis() - 1),
            pad_cells: (pad_geometry.pad_ring_cols + pad_geometry.mask_g_ring_cols) * d,
            const_ops_cells,
            const_ops_l2_sq: (pad_geometry.num_operand_pads as u128)
                * (PAD_DIGITS_PER_SCALAR as u128)
                * u128::from(half * half),
            challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
            weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
            projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
            box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
        };
        let mut plan = AkitaZkL2Plan::select(&input)?;
        // Budget the prefix's excess anchor salt as private radix-16 cells.
        let insufficient_salt = || {
            AkitaError::InvalidSetup(
                "Whiteout anchor salt is shorter than the L2 plan requires".into(),
            )
        };
        let excess_salt = anchor
            .r_a_len()
            .checked_sub(plan.anchor_salt_columns * d)
            .ok_or_else(insufficient_salt)?;
        if excess_salt != 0 {
            input.pad_cells += excess_salt;
            let adjusted = AkitaZkL2Plan::select(&input)?;
            if anchor.r_a_len() < adjusted.anchor_salt_columns * d {
                return Err(insufficient_salt());
            }
            plan = adjusted;
        }
        let pad_params = PadCommitmentParams::from_l2_plan(&plan, layout)?;
        let v_len = SigmaWitnessLayout::required_v_len(Some(anchor.geometry()), &pad_params)?;
        let expanded = anchor.expanded();
        let required =
            required_zk_shared_matrix_elements(Some(anchor.geometry()), &pad_params, v_len)?;
        let pad_setup =
            PadCommitmentSetup::from_l2_plan_expanded(Arc::clone(expanded), &plan, layout)?;
        let sigma = SigmaParams::from_l2_plan(&plan, f64::from(config.rej1_alpha()))?;
        let first =
            FirstMessageCommitSetup::<AkitaField>::from_expanded(Arc::clone(expanded), v_len)?;
        let witness = SigmaWitnessLayout::compute(Some(anchor), &pad_setup, &first)?;
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = witness.nu_aux;
        let entry = ZkTailManifestEntry {
            opening_row_digest,
            pad_layout_digest: pad_layout_digest(layout),
            nu_z,
            nu_aux,
            required_stream_len: required,
            tail_digest: compute_zk_tail_digest(
                &plan,
                &pad_params,
                &sigma,
                v_len,
                nu_z,
                nu_aux,
                required,
            ),
        };
        Ok(Self {
            pad_setup,
            sigma,
            entry,
        })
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
