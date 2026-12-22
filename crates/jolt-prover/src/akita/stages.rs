use common::jolt_device::JoltDevice;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_kernels::{JoltBackend, KernelContext};
use jolt_openings::CommitmentScheme;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::{
    stages::pow::{PowSite, StagePowNonces},
    CheckedInputs,
};

use crate::stages::stage1::{prove_stage1, Stage1ProverOutput};
use crate::stages::stage2::{prove_stage2, Stage2ProverOutput};
use crate::stages::stage3::{prove_stage3, Stage3ProverOutput};
use crate::stages::stage4::{prove_stage4, Stage4ProverOutput};
use crate::stages::stage5::{prove_stage5, Stage5ProverOutput};
use crate::stages::stage6a::{prove_stage6a, Stage6aProverOutput};
use crate::stages::stage6b::{prove_stage6b, Stage6bProverOutput};
use crate::stages::stage7::{prove_stage7, Stage7ProverOutput};
use crate::{
    boundary::finish_stage, JoltProverPreprocessing, ProofMode, ProverConfig, ProverError,
};

pub(super) struct Stages<F: JoltField, C> {
    pub(super) stage1: Stage1ProverOutput<F, C>,
    pub(super) stage2: Stage2ProverOutput<F, C>,
    pub(super) stage3: Stage3ProverOutput<F, C>,
    pub(super) stage4: Stage4ProverOutput<F, C>,
    pub(super) stage5: Stage5ProverOutput<F, C>,
    pub(super) stage6a: Stage6aProverOutput<F, C>,
    pub(super) stage6b: Stage6bProverOutput<F, C>,
    pub(super) stage7: Stage7ProverOutput<F, C>,
}

impl<F: JoltField, C> Stages<F, C> {
    pub(super) fn nonces(&self) -> StagePowNonces {
        [
            (PowSite::Stage1Tau, self.stage1.tau_pow_nonce),
            (PowSite::Stage1, self.stage1.pow_nonce),
            (PowSite::Stage2TauHigh, self.stage2.tau_high_pow_nonce),
            (PowSite::Stage2, self.stage2.pow_nonce),
            (PowSite::Stage3, self.stage3.pow_nonce),
            (PowSite::Stage4, self.stage4.pow_nonce),
            (PowSite::Stage5, self.stage5.pow_nonce),
            (PowSite::Stage6a, self.stage6a.pow_nonce),
            (PowSite::Stage6b, self.stage6b.pow_nonce),
            (PowSite::Stage7, self.stage7.pow_nonce),
        ]
        .into_iter()
        .collect()
    }
}

/// Inputs to stages 1 through 7 that the clear and ZK provers share once their
/// witness commitments are absorbed into `transcript`.
pub(super) struct StageInputs<'a, PCS, VC, T>
where
    PCS: CommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
{
    pub(super) checked: &'a CheckedInputs,
    pub(super) config: &'a ProverConfig,
    pub(super) public_io: &'a JoltDevice,
    pub(super) preprocessing: &'a JoltProverPreprocessing<PCS, VC>,
    pub(super) transcript: &'a mut T,
}

impl<F, PCS, VC, T> StageInputs<'_, PCS, VC, T>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
    VC: VectorCommitment<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    #[expect(non_snake_case)]
    pub(super) fn prove_stages(
        self,
        backend: &mut KernelContext<'_, F, JoltBackend<F, PCS>>,
        mode: &ProofMode<'_, VC>,
    ) -> Result<Stages<F, VC::Output>, ProverError<F>> {
        let Self {
            checked,
            config,
            public_io,
            preprocessing,
            transcript,
        } = self;
        let log_T = config.trace_length.ilog2() as usize;
        let stage1 = prove_stage1::<F, PCS, VC, T>(backend, mode, log_T, transcript)?;
        finish_stage("stage1", log_T, backend.session(), &stage1.clear_output);
        let stage2 = prove_stage2::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            public_io,
            &stage1.clear_output,
            transcript,
        )?;
        finish_stage("stage2", log_T, backend.session(), &stage2.clear_output);
        let stage3 = prove_stage3::<F, PCS, VC, T>(
            backend,
            mode,
            config,
            &stage1.clear_output,
            &stage2.clear_output,
            transcript,
        )?;
        finish_stage("stage3", log_T, backend.session(), &stage3.clear_output);
        let stage4 = prove_stage4::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            preprocessing,
            &stage2.clear_output,
            &stage3.clear_output,
            transcript,
        )?;
        finish_stage("stage4", log_T, backend.session(), &stage4.clear_output);
        let stage5 = prove_stage5::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            preprocessing,
            &stage2.clear_output,
            &stage4.clear_output,
            transcript,
        )?;
        finish_stage("stage5", log_T, backend.session(), &stage5.clear_output);
        let stage6a = prove_stage6a::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            preprocessing,
            &stage1.clear_output,
            &stage2.clear_output,
            &stage3.clear_output,
            &stage4.clear_output,
            &stage5.clear_output,
            transcript,
        )?;
        finish_stage("stage6a", log_T, backend.session(), &stage6a.clear_output);
        let stage6b = prove_stage6b::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            preprocessing,
            &stage1.clear_output,
            &stage2.clear_output,
            &stage3.clear_output,
            &stage4.clear_output,
            &stage5.clear_output,
            &stage6a.clear_output,
            transcript,
        )?;
        finish_stage("stage6b", log_T, backend.session(), &stage6b.clear_output);
        let stage7 = prove_stage7::<F, PCS, VC, T>(
            backend,
            mode,
            checked,
            config,
            preprocessing,
            &stage4.clear_output,
            &stage6b.clear_output,
            transcript,
        )?;
        finish_stage("stage7", log_T, backend.session(), &stage7.clear_output);
        Ok(Stages {
            stage1,
            stage2,
            stage3,
            stage4,
            stage5,
            stage6a,
            stage6b,
            stage7,
        })
    }
}
