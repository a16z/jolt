use jolt_akita::whiteout::AkitaPadOpening;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    ClearSumcheckRecorder, CompressedSumcheckProof, RecordedSumcheck, SumcheckError,
    SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use jolt_zk::masking::{CommittedPads, InputClaims, MaskedMessages, MaskingRecorder};

pub(super) struct State<'a, F> {
    pads: &'a mut CommittedPads<F, AkitaPadOpening>,
    tape: &'a mut MaskedMessages<F>,
    staged: usize,
}

impl<'a, F: JoltField> State<'a, F> {
    pub(super) fn new(
        pads: &'a mut CommittedPads<F, AkitaPadOpening>,
        tape: &'a mut MaskedMessages<F>,
    ) -> Self {
        Self {
            pads,
            tape,
            staged: 0,
        }
    }

    pub(super) fn parts(
        &mut self,
    ) -> (
        &mut CommittedPads<F, AkitaPadOpening>,
        &mut MaskedMessages<F>,
    ) {
        (self.pads, self.tape)
    }

    pub(super) fn send_staged(
        &mut self,
        values: &[F],
        transcript: &mut impl FieldTranscript<F>,
    ) -> Result<(), SumcheckError<F>> {
        let _ = self.pads.send(values, self.tape, transcript)?;
        self.staged = values.len();
        Ok(())
    }

    pub(super) fn recorder<VC: VectorCommitment<Field = F>>(&mut self) -> ModeRecorder<'_, VC> {
        ModeRecorder::Masked {
            recorder: MaskingRecorder::new(self.pads, self.tape, InputClaims::Derived),
            staged: core::mem::take(&mut self.staged),
        }
    }
}

pub enum ModeRecorder<'a, VC: VectorCommitment> {
    Clear(ClearSumcheckRecorder<VC::Field>),
    Masked {
        recorder: MaskingRecorder<'a, VC::Field, AkitaPadOpening>,
        staged: usize,
    },
}

impl<F: JoltField, VC: VectorCommitment<Field = F>> SumcheckRecorder<F> for ModeRecorder<'_, VC> {
    type Proof = CompressedSumcheckProof<F>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F], transcript: &mut T) {
        match self {
            Self::Clear(recorder) => recorder.absorb_input_claims(claims, transcript),
            Self::Masked { recorder, .. } => recorder.absorb_input_claims(claims, transcript),
        }
    }

    fn retains_scheduled_width(&self) -> bool {
        match self {
            Self::Clear(recorder) => recorder.retains_scheduled_width(),
            Self::Masked { recorder, .. } => recorder.retains_scheduled_width(),
        }
    }

    fn absorb_round<T>(
        &mut self,
        polynomial: &UnivariatePoly<F>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        match self {
            Self::Clear(recorder) => recorder.absorb_round(polynomial, degree, transcript),
            Self::Masked { recorder, .. } => recorder.absorb_round(polynomial, degree, transcript),
        }
    }

    fn finish<T>(
        self,
        outputs: &[F],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F, Self::Proof>, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        match self {
            Self::Clear(recorder) => recorder.finish(outputs, transcript),
            Self::Masked { recorder, staged } => {
                let remaining =
                    outputs
                        .get(staged..)
                        .ok_or(SumcheckError::MissingEvaluationSource {
                            kind: "staged output",
                        })?;
                recorder.finish(remaining, transcript)
            }
        }
    }
}
