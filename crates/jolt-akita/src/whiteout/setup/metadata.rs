use std::sync::Arc;

use jolt_openings::OpeningsError;

use crate::{
    adapters::{AkitaVerifierScheduleArtifacts, BackendVerifierCache},
    AkitaChunkProfile, AkitaProverSetup, AkitaScheduleArtifacts, AkitaVerifierSetup,
    AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};

use super::{with_opening, AkitaWhiteoutFinalGroup, AkitaWhiteoutShape, Opening};

// The pad counter needs a prepared opening before the exact tail size is known.
pub(super) const OFFLINE_MATRIX_ELEMENTS: usize = 1 << 22;

impl AkitaWhiteoutShape {
    /// Jolt's witness kernels use the PCS setup metadata. The masked opening
    /// itself uses the shared backend already held by this shape.
    pub fn witness_setup(
        &self,
        schedules: Arc<AkitaScheduleArtifacts>,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        let one_hot_k = match self.final_group {
            AkitaWhiteoutFinalGroup::OneHotK16 => AKITA_ONE_HOT_K16,
            AkitaWhiteoutFinalGroup::OneHotK256 => AKITA_ONE_HOT_K256,
            AkitaWhiteoutFinalGroup::Dense(_) => {
                return Err(OpeningsError::InvalidSetup(
                    "Jolt requires a one-hot trace group in Akita ZK mode".into(),
                ));
            }
        };
        let bytes = with_opening!(&self.opening, |opening| opening
            .pcs
            .catalog
            .to_artifact_bytes())
        .map_err(|error| OpeningsError::InvalidSetup(error.to_string()))?;
        let verifier = AkitaVerifierSetup {
            max_num_vars: self.groups.num_vars,
            max_num_polys_per_commitment_group: self.groups.num_polys,
            max_total_batch_polys: self.groups.num_polys + self.groups.precommitted.len(),
            default_layout_digest: layout_digest,
            one_hot_k,
            schedule_artifacts: Arc::new(AkitaVerifierScheduleArtifacts::OneHot {
                profile: AkitaChunkProfile::default(),
                one_hot: bytes.into(),
            }),
            prepared: None,
            backend_cache: BackendVerifierCache::default(),
        };
        let prover = AkitaProverSetup {
            inherited_setup: None,
            full_width: Default::default(),
            backend_prover_setup: None,
            cpu_backend: None,
            one_hot_backend_prover_setup: None,
            one_hot_cpu_backend: None,
            schedule_artifacts: schedules,
            verifier: verifier.clone(),
        };
        Ok((prover, verifier))
    }
}
