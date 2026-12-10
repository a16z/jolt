#![expect(clippy::expect_used, reason = "tests assert successful proof setup")]
#![expect(
    clippy::unwrap_used,
    reason = "benchmarks and tests unwrap successful PCS operations"
)]

use crate::support::{f, layout, polynomial, setup_for};
use jolt_akita::{AkitaChunkProfile, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams};
use jolt_openings::{CommitmentScheme, OpeningsError, VerifierCommitmentScheme};
use jolt_poly::Polynomial;
use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};
use rayon::ThreadPoolBuilder;

#[test]
fn akita_single_opening_roundtrips_across_dimensions() {
    single_opening_roundtrip(14, 10, (2..16).map(f).collect(), b"akita-e2e-arity-14");
    single_opening_roundtrip(15, 20, (3..18).map(f).collect(), b"akita-e2e-arity-15");
    single_opening_roundtrip(16, 30, (5..21).map(f).collect(), b"akita-e2e-arity-16");
}

#[test]
fn akita_single_opening_rejects_wrong_eval_point_setup_and_transcript() {
    let (prover_setup, verifier_setup) = setup_for(14, 1, layout(7));
    let poly = polynomial(14, 100);
    let point: Vec<_> = (0..14).map(|i| f(2 + 3 * i)).collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = AkitaScheme::commit(&poly, &prover_setup).unwrap();

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"akita-e2e-rejects"), b"");
    let proof = AkitaScheme::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut prover_state,
    )
    .unwrap();

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"akita-e2e-rejects"), b"");
    assert!(
        AkitaScheme::verify(
            &commitment,
            &point,
            eval + f(1),
            &proof,
            &verifier_setup,
            &mut transcript,
        )
        .is_err(),
        "wrong evaluation should reject"
    );

    let mut wrong_point = point.clone();
    wrong_point[2] += f(1);
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"akita-e2e-rejects"), b"");
    assert!(
        AkitaScheme::verify(
            &commitment,
            &wrong_point,
            eval,
            &proof,
            &verifier_setup,
            &mut transcript,
        )
        .is_err(),
        "wrong opening point should reject"
    );

    let mut wrong_transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"akita-e2e-wrong-domain"),
        b"",
    );
    assert!(
        AkitaScheme::verify(
            &commitment,
            &point,
            eval,
            &proof,
            &verifier_setup,
            &mut wrong_transcript,
        )
        .is_err(),
        "different transcript domain should reject"
    );

    let (_, wrong_layout_setup) = setup_for(14, 1, layout(8));
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"akita-e2e-rejects"), b"");
    assert!(
        AkitaScheme::verify(
            &commitment,
            &point,
            eval,
            &proof,
            &wrong_layout_setup,
            &mut transcript,
        )
        .is_err(),
        "wrong verifier setup key should reject"
    );
}

#[test]
fn akita_commit_group_rejects_shape_pathologies() {
    let (prover_setup, _) = setup_for(14, 2, layout(7));
    let poly_a = polynomial(14, 1);
    let mixed_vars = polynomial(13, 40);

    let empty: Vec<Polynomial<_>> = Vec::new();
    assert!(matches!(
        AkitaScheme::commit_group(&prover_setup, layout(7), &empty),
        Err(OpeningsError::InvalidBatch(_))
    ));

    assert!(matches!(
        AkitaScheme::commit_group(&prover_setup, layout(7), &[poly_a.clone(), mixed_vars]),
        Err(OpeningsError::InvalidBatch(_))
    ));

    assert!(matches!(
        AkitaScheme::commit_group(
            &prover_setup,
            layout(7),
            &[poly_a.clone(), polynomial(14, 20), polynomial(14, 40)],
        ),
        Err(OpeningsError::InvalidBatch(_))
    ));

    let (wrong_dimension_setup, _) = AkitaScheme::setup(AkitaSetupParams::new(
        16,
        2,
        layout(7),
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
    ))
    .unwrap();
    assert!(matches!(
        AkitaScheme::commit_group(&wrong_dimension_setup, layout(7), &[poly_a]),
        Err(OpeningsError::InvalidBatch(_))
    ));
}

#[test]
fn akita_commit_group_preserves_statement_layout_digest() {
    let (prover_setup, _) = setup_for(14, 2, layout(7));
    let (commitment, _) =
        AkitaScheme::commit_group(&prover_setup, layout(11), &[polynomial(14, 1)])
            .expect("direct commitments carry their statement layout digest");

    assert_eq!(commitment.layout_digest(), layout(11));
    assert_eq!(commitment.num_vars(), 14);
    assert_eq!(commitment.poly_count(), 1);
}

fn single_opening_roundtrip(
    num_vars: usize,
    offset: u64,
    point: Vec<jolt_akita::AkitaField>,
    label: &'static [u8],
) {
    let (prover_setup, verifier_setup) = setup_for(num_vars, 1, layout(7));
    let poly = polynomial(num_vars, offset);
    let eval = poly.evaluate(&point);
    let (commitment, hint) = AkitaScheme::commit(&poly, &prover_setup).unwrap();

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(label), b"");
    let proof = AkitaScheme::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut prover_state,
    )
    .unwrap();

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(label), b"");
    AkitaScheme::verify(
        &commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut verifier_transcript,
    )
    .expect("single proof should verify");
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
}

#[test]
fn prepare_stage2_matches_between_single_and_multi_thread_pools() {
    let num_vars = 16;
    let (prover_setup, verifier_setup) = setup_for(num_vars, 1, layout(11));
    let poly = polynomial(num_vars, 37);
    let point: Vec<_> = (0..num_vars).map(|i| f(5 + 3 * i as u64)).collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = AkitaScheme::commit(&poly, &prover_setup).unwrap();
    let prove_on = |threads: usize| {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(16 * 1024 * 1024)
            .build()
            .unwrap()
            .install(|| {
                let mut tr =
                    prover_transcript::<Blake2b512>(&protocol_tag(b"stage2-pool-parity"), b"");
                AkitaScheme::open(
                    &poly,
                    &point,
                    eval,
                    &prover_setup,
                    Some(hint.clone()),
                    &mut tr,
                )
                .unwrap()
            })
    };
    let (p1, p4) = (prove_on(1), prove_on(4));
    assert_eq!(p1, p4);
    let mut vtr = prover_transcript::<Blake2b512>(&protocol_tag(b"stage2-pool-parity"), b"");
    AkitaScheme::verify(&commitment, &point, eval, &p4, &verifier_setup, &mut vtr).expect("verify");
}
