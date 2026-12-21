use common::jolt_device::JoltDevice;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_kernels::optimized::instruction_ra_virtualization::InstructionRaSeed;
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_kernels::optimized::instruction_read_raf::InstructionReadRafSeed;
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_kernels::optimized::BytecodePushforwardSeed;
use jolt_kernels::{JoltBackend, KernelContext};
use jolt_openings::CommitmentScheme;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::pow::{PowSite, StagePowNonces};

use super::stage0::Stage0Output;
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

impl<F, PCS, T> Stage0Output<PCS, T>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    #[expect(non_snake_case)]
    pub(super) fn prove_stages<VC>(
        &mut self,
        backend: &mut KernelContext<'_, F, JoltBackend<F, PCS>>,
        mode: &ProofMode<'_, VC>,
        config: &ProverConfig,
        public_io: &JoltDevice,
        preprocessing: &JoltProverPreprocessing<PCS, VC>,
    ) -> Result<Stages<F, VC::Output>, ProverError<F>>
    where
        VC: VectorCommitment<Field = F>,
    {
        let checked = &self.checked;
        let transcript = &mut self.transcript;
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        backend.park(InstructionReadRafSeed {
            reduction_point: stage2
                .clear_output
                .output_points
                .instruction_claim_reduction_point()
                .to_vec(),
        });
        let stage3 = prove_stage3::<F, PCS, VC, T>(
            backend,
            mode,
            config,
            &stage1.clear_output,
            &stage2.clear_output,
            transcript,
        )?;
        finish_stage("stage3", log_T, backend.session(), &stage3.clear_output);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let cycle_suffix = |p: &[F]| p.get(p.len().saturating_sub(log_T)..).map(<[F]>::to_vec);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let s2 = &stage2.clear_output.output_points;
            backend.park(BytecodePushforwardSeed {
                base: [
                    stage1
                        .clear_output
                        .cycle_binding()
                        .map(|b| b.iter().rev().copied().collect()),
                    Some(s2.product_remainder_point().to_vec()),
                    Some(
                        stage3
                            .clear_output
                            .output_points
                            .shift_opening_point()
                            .to_vec(),
                    ),
                ]
                .into_iter()
                .flatten()
                .collect(),
                weighted: cycle_suffix(s2.ram_read_write.inc()).into_iter().collect(),
            });
            backend.begin_metal_stage4_head_starts();
        }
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let stage4_points = &stage4.clear_output.output_points;
            let register_read_write = cycle_suffix(stage4_points.registers_read_write_point());
            backend.park(BytecodePushforwardSeed {
                base: register_read_write.clone().into_iter().collect(),
                weighted: [
                    cycle_suffix(stage4_points.ram_val_check.ram_inc()),
                    register_read_write,
                ]
                .into_iter()
                .flatten()
                .collect(),
            });
        }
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        backend.park(InstructionRaSeed {
            address: stage5.clear_output.output_points.instruction_r_address(),
            cycle: stage5
                .clear_output
                .output_points
                .instruction_r_cycle()
                .to_vec(),
        });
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
