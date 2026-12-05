#![cfg(all(feature = "transcript-keccak", feature = "binary"))]
#![expect(clippy::unwrap_used, reason = "tests")]

use jolt_field::F8;
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, FieldTranscript, Keccak,
    ProverTranscript, PublicTrialTranscript, Transcript, VerificationError,
};

const SESSION: [u8; 32] = protocol_tag(b"jolt/public-trial");
const STATEMENT: &[u8; 5] = b"claim";

#[test]
fn successful_public_trial_commits_and_failed_trial_discards_public_operations() {
    let mut prover = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    let message = BytesMsg(b"commitment");
    prover.send(&message);

    let mut search = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    search.send(&message);
    search.append_bytes(b"candidate");
    let nonce = search.public_grind(5).unwrap();

    let discarded: Result<(), VerificationError> = prover.public_trial(|trial| {
        trial.append_bytes(b"discarded");
        let _: Vec<F8> = trial.challenge_vector(25)?;
        Err(VerificationError)
    });
    assert!(discarded.is_err());

    let draw: F8 = prover
        .public_trial(|trial| {
            trial.append_bytes(b"candidate");
            trial.check_submitted_public_grind(5, nonce)?;
            trial.challenge()
        })
        .unwrap();
    let next: F8 = prover.challenge().unwrap();

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, STATEMENT, prover.narg_string());
    let sent: BytesMsg = verifier.prover_message().unwrap();
    assert_eq!(sent.as_slice(), message.as_slice());
    verifier.append_bytes(b"candidate");
    verifier.check_public_grind(5, nonce).unwrap();
    assert_eq!(
        FieldTranscript::<F8>::challenge(&mut verifier).unwrap(),
        draw
    );
    assert_eq!(
        FieldTranscript::<F8>::challenge(&mut verifier).unwrap(),
        next
    );
    verifier.check_eof().unwrap();
}

#[cfg(feature = "test-utils")]
#[test]
#[expect(clippy::panic, reason = "exercise rollback during unwinding")]
fn unwinding_a_scripted_trial_restores_challenges_records_and_sponge() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use jolt_transcript::ScriptedTranscript;

    let mut prover = ScriptedTranscript::with_script(
        prover_transcript::<Keccak>(&SESSION, STATEMENT),
        vec![F8::from_raw(1)],
    );
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        prover.public_trial(|trial| -> Result<(), VerificationError> {
            trial.append_bytes(b"discarded");
            let _: F8 = trial.challenge()?;
            panic!("discard the trial");
        })
    }));
    assert!(unwound.is_err());
    assert_eq!(prover.events(), []);
    assert_eq!(prover.draws(), []);
    assert_eq!(prover.grinds(), []);
    assert_eq!(prover.challenge().unwrap(), F8::from_raw(1));

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let _: F8 = verifier.challenge().unwrap();
    let next: F8 = verifier.challenge().unwrap();
    assert_eq!(prover.challenge().unwrap(), next);
}
