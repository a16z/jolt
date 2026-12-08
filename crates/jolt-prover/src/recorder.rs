//! The compile-time proof-mode seam: one constructor per mode-divergent
//! object, with the mode carried entirely in `#[cfg(all(feature = "zk", not(feature = "akita")))]` types.
//!
//! Stage recipes stay mode-agnostic: they call [`ProofMode::recorder`] for
//! the batch recorder and [`ProofMode::prove_uniskip`] for the uni-skip arm,
//! and both return the clear or committed flavor depending on how the crate
//! was compiled. There is no runtime flag to drift — the recorder type *is*
//! the mode, exactly as the stage drivers were designed around
//! (`specs/prover-stage-drivers.md`).

#[cfg(any(not(feature = "zk"), feature = "akita"))]
use core::marker::PhantomData;

use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::SumcheckProof;
#[cfg(any(not(feature = "zk"), feature = "akita"))]
use jolt_sumcheck::{prove_uniskip_clear, ClearSumcheckRecorder};
#[cfg(all(feature = "zk", not(feature = "akita")))]
use jolt_sumcheck::{
    prove_uniskip_committed, CommittedSumcheckRecorder, CommittedSumcheckWitness, RecordedSumcheck,
};
use jolt_transcript::{Encoding, FieldTranscript, ProverTranscript};
#[cfg(all(feature = "zk", not(feature = "akita")))]
use rand_core::OsRng;

use crate::ProverError;

#[cfg(all(feature = "akita", feature = "zk"))]
use jolt_akita::whiteout::AkitaPadOpening;
#[cfg(all(feature = "akita", feature = "zk"))]
use jolt_sumcheck::CompressedSumcheckProof;
#[cfg(all(feature = "akita", feature = "zk"))]
use jolt_zk::masking::{prove_uniskip_masked, CommittedPads, MaskedMessages};
#[cfg(all(feature = "akita", feature = "zk"))]
use std::cell::RefCell;
#[cfg(all(feature = "akita", feature = "zk"))]
#[path = "akita/whiteout/recorder.rs"]
mod masked;
#[cfg(all(feature = "akita", feature = "zk"))]
pub use masked::ModeRecorder;
#[cfg(all(feature = "akita", feature = "zk"))]
use masked::State;

/// The compiled mode's batch recorder: compressed clear proofs or committed
/// proofs with retained witnesses for BlindFold.
#[cfg(all(feature = "zk", not(feature = "akita")))]
pub type ModeRecorder<'a, VC> =
    CommittedSumcheckRecorder<'a, <VC as VectorCommitment>::Field, VC, OsRng>;
#[cfg(not(feature = "zk"))]
pub type ModeRecorder<'a, VC> = ClearSumcheckRecorder<<VC as VectorCommitment>::Field>;

/// A proved uni-skip round in the compiled mode: the wire proof, the
/// reduction challenge, and the prover-internal output claim (absorbed by the
/// clear arm, committed and retained by the ZK arm).
pub struct ProvedUniskipMode<F: JoltField, C> {
    pub proof: SumcheckProof<F, C>,
    pub challenge: F,
    pub output_claim: F,
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    pub witness: CommittedSumcheckWitness<F>,
}

/// The per-proof mode context. Clear builds carry nothing; ZK builds carry
/// the vector-commitment setup every committed recorder and uni-skip commit
/// against (the same setup the verifier validates in `CheckedInputs`).
pub struct ProofMode<'a, VC: VectorCommitment> {
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    vc_setup: &'a VC::Setup,
    #[cfg(any(not(feature = "zk"), feature = "akita"))]
    _vc: PhantomData<&'a VC>,
    #[cfg(all(feature = "akita", feature = "zk"))]
    masked: Option<RefCell<State<'a, VC::Field>>>,
}

impl<'a, VC: VectorCommitment> ProofMode<'a, VC> {
    /// `vc_setup` is the preprocessing's BlindFold vector-commitment setup;
    /// required (and validated against) only in ZK builds.
    pub fn new(vc_setup: Option<&'a VC::Setup>) -> Result<Self, ProverError<VC::Field>> {
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        {
            let vc_setup = vc_setup.ok_or(ProverError::Verifier(
                jolt_verifier::VerifierError::MissingVectorCommitmentSetup,
            ))?;
            Ok(Self { vc_setup })
        }
        #[cfg(any(not(feature = "zk"), feature = "akita"))]
        {
            let _ = vc_setup;
            Ok(Self {
                _vc: PhantomData,
                #[cfg(all(feature = "akita", feature = "zk"))]
                masked: None,
            })
        }
    }

    #[cfg(all(feature = "akita", feature = "zk"))]
    pub(crate) fn whiteout(
        pads: &'a mut CommittedPads<VC::Field, AkitaPadOpening>,
        messages: &'a mut MaskedMessages<VC::Field>,
    ) -> Self {
        Self {
            _vc: PhantomData,
            masked: Some(RefCell::new(State::new(pads, messages))),
        }
    }

    #[cfg(all(feature = "akita", feature = "zk"))]
    pub(crate) fn send_staged<T: FieldTranscript<VC::Field>>(
        &self,
        values: &[VC::Field],
        transcript: &mut T,
    ) -> Result<(), ProverError<VC::Field>> {
        if let Some(state) = &self.masked {
            state.borrow_mut().send_staged(values, transcript)?;
        }
        Ok(())
    }

    /// Run a batch with the recorder for this proof.
    #[cfg(feature = "zk")]
    pub fn with_recorder<R>(
        &self,
        run: impl FnOnce(ModeRecorder<'_, VC>) -> Result<R, ProverError<VC::Field>>,
    ) -> Result<R, ProverError<VC::Field>> {
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        let recorder = CommittedSumcheckRecorder::new(self.vc_setup, OsRng)?;
        #[cfg(all(feature = "akita", feature = "zk"))]
        if let Some(state) = &self.masked {
            return run(state.borrow_mut().recorder());
        }
        #[cfg(all(feature = "akita", feature = "zk"))]
        let recorder = ModeRecorder::Clear(ClearSumcheckRecorder::new());
        run(recorder)
    }

    #[cfg(not(feature = "zk"))]
    pub fn with_recorder<R>(
        &self,
        run: impl FnOnce(ModeRecorder<VC>) -> Result<R, ProverError<VC::Field>>,
    ) -> Result<R, ProverError<VC::Field>> {
        run(ClearSumcheckRecorder::new())
    }

    /// Prove a uni-skip first round in the compiled mode. The clear arm
    /// absorbs the full labeled polynomial and the output claim; the ZK arm
    /// commits the coefficients and the output claim and retains the witness.
    #[expect(
        clippy::type_complexity,
        reason = "the associated-type projections spell out one small struct"
    )]
    pub fn prove_uniskip<T>(
        &self,
        round_poly: UnivariatePoly<VC::Field>,
        input_claim: VC::Field,
        degree: usize,
        domain_size: usize,
        transcript: &mut T,
    ) -> Result<ProvedUniskipMode<VC::Field, VC::Output>, ProverError<VC::Field>>
    where
        VC::Output: Clone + Encoding,
        T: FieldTranscript<VC::Field> + ProverTranscript,
    {
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        {
            let proved = prove_uniskip_committed::<VC::Field, VC, T, _>(
                round_poly,
                input_claim,
                degree,
                domain_size,
                self.vc_setup,
                OsRng,
                transcript,
            )?;
            Ok(ProvedUniskipMode {
                proof: proved.proof,
                challenge: proved.challenge,
                output_claim: proved.output_claim,
                witness: proved.witness,
            })
        }
        #[cfg(all(feature = "akita", feature = "zk"))]
        if let Some(state) = &self.masked {
            let mut state = state.borrow_mut();
            let (pads, tape) = state.parts();
            let proved = prove_uniskip_masked(
                pads,
                tape,
                &round_poly,
                input_claim,
                degree,
                domain_size,
                transcript,
            )?;
            return Ok(ProvedUniskipMode {
                proof: CompressedSumcheckProof::default().into(),
                challenge: proved.challenge,
                output_claim: proved.output_claim,
            });
        }
        #[cfg(any(not(feature = "zk"), feature = "akita"))]
        {
            let _ = self;
            let proved = prove_uniskip_clear::<VC::Field, T>(
                round_poly,
                input_claim,
                degree,
                domain_size,
                transcript,
            )?;
            Ok(ProvedUniskipMode {
                proof: proved.proof.into(),
                challenge: proved.challenge,
                output_claim: proved.output_claim,
            })
        }
    }
}

/// Split a recorded sumcheck into its wire proof and the ZK-retained
/// witness; an absent witness is a recorder-contract violation in a ZK build.
#[cfg(all(feature = "zk", not(feature = "akita")))]
#[expect(
    clippy::type_complexity,
    reason = "the pair is the two halves of RecordedSumcheck, nothing more"
)]
pub(crate) fn split_recorded<F: JoltField, C>(
    recorded: RecordedSumcheck<F, SumcheckProof<F, C>>,
) -> Result<(SumcheckProof<F, C>, CommittedSumcheckWitness<F>), ProverError<F>> {
    let witness = recorded
        .committed_witness
        .ok_or(ProverError::InvariantViolation {
            reason: "the committed recorder retained no witness",
        })?;
    Ok((recorded.proof, witness))
}
