use std::sync::Arc;

use jolt_openings::OpeningsError;

use crate::{AkitaProverSetup, AkitaScheduleArtifacts, AkitaVerifierSetup};

use super::AkitaZkShape;

// The pad counter needs a prepared opening before the exact tail size is known.
pub(super) const OFFLINE_MATRIX_ELEMENTS: usize = 1 << 22;

impl AkitaZkShape {
    /// Jolt's witness kernels use the PCS setup metadata. The masked opening
    /// itself uses the shared backend already held by this shape. The embedded
    /// one-hot bytes are a Whiteout catalog. Clear PCS methods such as
    /// `one_hot_backend_num_vars` cannot interpret them.
    pub fn witness_setup(
        &self,
        schedules: Arc<AkitaScheduleArtifacts>,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        let verifier = self.verifier.witness_metadata(layout_digest)?;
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

#[cfg(test)]
mod tests {
    use akita_config::TrustedScheduleCatalog;
    use akita_params::zk::AkitaZkConfig;
    use jolt_akita_verifier::{
        adapters::AkitaVerifierScheduleArtifacts,
        configs::JoltOneHotK16,
        prepared::PreparedBytes,
        zk::config::{Zk, CHUNKING},
    };
    use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PrecommittedShape};

    use super::*;
    use crate::{
        zk::{AkitaZkFinalGroup, AkitaZkSetup, CompletionMode},
        AkitaChunkProfile,
    };

    #[test]
    #[expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "the opening and witness setup are test fixtures"
    )]
    fn akita_zk_witness_setup_covers_larger_precommitted_group() {
        let setup = AkitaZkSetup::new_on_demand(
            AkitaZkFinalGroup::OneHotK16,
            AkitaZkConfig::new(2, 7, 256).unwrap(),
            CompletionMode::Direct,
        )
        .unwrap();
        let groups = MaskedOpeningShape {
            precommitted: vec![PrecommittedShape {
                num_vars: 17,
                source: DenseSource::Bounded,
            }],
            num_vars: 16,
            num_polys: 39,
        };
        let shape = setup.prepare_shape(&groups).unwrap();
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::default());
        let (prover, verifier) = shape.witness_setup(schedules, [0; 32]).unwrap();
        assert_eq!(prover.verifier, verifier);
        assert_eq!(verifier.max_num_vars(), 16);
        let AkitaVerifierScheduleArtifacts::OneHot {
            one_hot: PreparedBytes::Owned(bytes),
            ..
        } = verifier.schedule_artifacts.as_ref()
        else {
            panic!("expected an inline one-hot witness catalog");
        };
        let catalog =
            TrustedScheduleCatalog::<Zk<JoltOneHotK16>>::from_artifact_bytes(bytes, CHUNKING)
                .unwrap();
        let max_precommitted = catalog
            .rows()
            .flat_map(|row| &row.profiles().precommitteds)
            .map(|profile| profile.group.num_vars())
            .max();
        assert_eq!(max_precommitted, Some(17));
    }
}
