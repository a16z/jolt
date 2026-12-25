#![expect(clippy::expect_used, reason = "tests may panic on assertion failures")]
#![expect(
    clippy::unwrap_used,
    reason = "benchmarks and tests unwrap successful PCS operations"
)]

use jolt_crypto::HomomorphicCommitment;
use jolt_dory::{DoryCommitmentOf, DoryCurve, DorySchemeOf};
use jolt_field::{Field, Ring};
use jolt_openings::{
    AdditivelyHomomorphic, CommitmentScheme, StreamingCommitment, VerifierCommitmentScheme,
    VerifierZkOpeningScheme, ZkOpeningScheme,
};
use jolt_poly::{MultilinearPoly, OneHotPolynomial, Polynomial};
use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512, FieldTranscript, Keccak};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

/// Instantiates the named generic tests once per enabled curve.
macro_rules! per_curve_tests {
    ($($name:ident),* $(,)?) => {
        #[cfg(feature = "bn254")]
        mod bn254 {
            $(#[test]
            fn $name() {
                super::$name::<jolt_crypto::Bn254>();
            })*
        }

        #[cfg(feature = "bls12-381")]
        mod bls12_381 {
            $(#[test]
            fn $name() {
                super::$name::<jolt_crypto::Bls12381>();
            })*
        }
    };
}

fn round_trip<C: DoryCurve, T: FieldTranscript<C::ScalarField>>(
    new_transcript: impl Fn(&[u8]) -> T,
    num_vars: usize,
    seed: u64,
    label: &'static [u8],
) {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = new_transcript(label);
    let proof =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, Some(hint), &mut pt).unwrap();

    let mut vt = new_transcript(label);
    DorySchemeOf::<C>::verify(&commitment, &point, eval, &proof, &verifier_setup, &mut vt)
        .expect("round-trip verification (with hint) must succeed");

    let mut pt2 = new_transcript(label);
    let proof2 =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, None, &mut pt2).unwrap();

    let mut vt2 = new_transcript(label);
    DorySchemeOf::<C>::verify(
        &commitment,
        &point,
        eval,
        &proof2,
        &verifier_setup,
        &mut vt2,
    )
    .expect("round-trip verification (without hint) must succeed");
}

fn commit_open_verify_various_sizes<C: DoryCurve>() {
    for num_vars in [2, 3, 4, 6] {
        round_trip::<C, _>(
            |label| prover_transcript::<Blake2b512>(&protocol_tag(label), b""),
            num_vars,
            100 + num_vars as u64,
            b"cov-sizes",
        );
    }
}

fn commit_open_verify_both_transcripts<C: DoryCurve>() {
    let num_vars = 4;
    round_trip::<C, _>(
        |label| prover_transcript::<Blake2b512>(&protocol_tag(label), b""),
        num_vars,
        200,
        b"blake2b-rt",
    );
    round_trip::<C, _>(
        |label| prover_transcript::<Keccak>(&protocol_tag(label), b""),
        num_vars,
        200,
        b"keccak-rt",
    );
}

fn streaming_equals_direct_various_sizes<C: DoryCurve>() {
    for num_vars in [2usize, 4, 6] {
        let sigma = num_vars.div_ceil(2);
        let num_cols = 1usize << sigma;
        let mut rng = ChaCha20Rng::seed_from_u64(300 + num_vars as u64);

        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);

        let (direct, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
        for row in poly.evaluations().chunks(num_cols) {
            DorySchemeOf::<C>::feed(&mut partial, row, &prover_setup);
        }
        let streamed = DorySchemeOf::<C>::finish(partial, &prover_setup);

        assert_eq!(
            direct, streamed,
            "streaming and direct must match for num_vars={num_vars}"
        );
    }
}

fn one_hot_commitment_matches_dense<C: DoryCurve>() {
    let num_vars = 4;
    let k = 4;
    let indices = vec![Some(2), None, Some(0), Some(3)];
    let mut evals = vec![C::ScalarField::from_u64(0); 1 << num_vars];
    for (row, col) in indices.iter().enumerate() {
        if let Some(col) = col {
            evals[row * k + *col as usize] = C::ScalarField::from_u64(1);
        }
    }

    let one_hot = OneHotPolynomial::new(k, indices);
    let dense = Polynomial::new(evals);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

    let (one_hot_commitment, _) = DorySchemeOf::<C>::commit(&one_hot, &prover_setup).unwrap();
    let (dense_commitment, _) =
        DorySchemeOf::<C>::commit(dense.evaluations(), &prover_setup).unwrap();

    assert_eq!(
        one_hot_commitment, dense_commitment,
        "one-hot commitment must match the equivalent dense table"
    );
}

fn streaming_zk_commitment_is_blinded_and_verifies<C: DoryCurve>() {
    let num_vars = 4usize;
    let sigma = num_vars.div_ceil(2);
    let num_cols = 1usize << sigma;
    let mut rng = ChaCha20Rng::seed_from_u64(350);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);

    let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
    for row in poly.evaluations().chunks(num_cols) {
        DorySchemeOf::<C>::feed(&mut partial, row, &prover_setup);
    }
    let (commitment, hint) = DorySchemeOf::<C>::finish_zk(partial, &prover_setup);

    let mut partial_again = DorySchemeOf::<C>::begin(&prover_setup);
    for row in poly.evaluations().chunks(num_cols) {
        DorySchemeOf::<C>::feed(&mut partial_again, row, &prover_setup);
    }
    let (commitment_again, _) = DorySchemeOf::<C>::finish_zk(partial_again, &prover_setup);
    assert_ne!(
        commitment, commitment_again,
        "streaming ZK commitments must use fresh blinding"
    );

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"stream-zk"), b"");
    let (proof, eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"stream-zk"), b"");
    let verified_eval_com =
        DorySchemeOf::<C>::verify_zk(&commitment, &point, &proof, &verifier_setup, &mut vt)
            .expect("streaming ZK commitment must verify");
    assert_eq!(verified_eval_com, eval_com);
}

fn wrong_eval_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(400);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-eval"), b"");
    let proof =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, Some(hint), &mut pt).unwrap();

    let tampered_eval = eval + C::ScalarField::from_u64(1);
    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-eval"), b"");
    let result = DorySchemeOf::<C>::verify(
        &commitment,
        &point,
        tampered_eval,
        &proof,
        &verifier_setup,
        &mut vt,
    );
    assert!(result.is_err(), "tampered eval must be rejected");
}

/// dory-pcs takes `nu` and `sigma` from the proof and accepts any split
/// with `nu <= sigma`; Jolt's verifier fixes the split from the point's
/// length and rejects every other split, in both modes.
fn non_canonical_matrix_split_rejected<C: DoryCurve>() {
    let num_vars = 5;
    let mut rng = ChaCha20Rng::seed_from_u64(450);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let session = protocol_tag(b"matrix-split");

    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();
    let proof = DorySchemeOf::<C>::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    assert_eq!((proof.0.nu, proof.0.sigma), (2, 3));
    DorySchemeOf::<C>::verify(
        &commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .expect("the canonical split verifies");

    let (zk_commitment, zk_hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();
    let (zk_proof, _, _) = DorySchemeOf::<C>::open_zk(
        &poly,
        &point,
        eval,
        &prover_setup,
        zk_hint,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();

    for (nu, sigma) in [(1, 4), (0, 5)] {
        let mut split = proof.clone();
        split.0.nu = nu;
        split.0.sigma = sigma;
        assert!(
            DorySchemeOf::<C>::verify(
                &commitment,
                &point,
                eval,
                &split,
                &verifier_setup,
                &mut prover_transcript::<Blake2b512>(&session, b""),
            )
            .is_err(),
            "split nu={nu}, sigma={sigma} must be rejected"
        );

        let mut zk_split = zk_proof.clone();
        zk_split.0.nu = nu;
        zk_split.0.sigma = sigma;
        assert!(
            DorySchemeOf::<C>::verify_zk(
                &zk_commitment,
                &point,
                &zk_split,
                &verifier_setup,
                &mut prover_transcript::<Blake2b512>(&session, b""),
            )
            .is_err(),
            "ZK split nu={nu}, sigma={sigma} must be rejected"
        );
    }
}

fn wrong_point_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(500);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-point"), b"");
    let proof =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, Some(hint), &mut pt).unwrap();

    let mut tampered_point = point.clone();
    tampered_point[0] += C::ScalarField::from_u64(1);
    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-point"), b"");
    let result = DorySchemeOf::<C>::verify(
        &commitment,
        &tampered_point,
        eval,
        &proof,
        &verifier_setup,
        &mut vt,
    );
    assert!(result.is_err(), "tampered point must be rejected");
}

fn combine_linear_combination<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(600);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

    let poly_a = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let poly_b = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);

    let (commit_a, _) = DorySchemeOf::<C>::commit(poly_a.evaluations(), &prover_setup).unwrap();
    let (commit_b, _) = DorySchemeOf::<C>::commit(poly_b.evaluations(), &prover_setup).unwrap();

    let c1 = <C::ScalarField as Field>::random(&mut rng);
    let c2 = <C::ScalarField as Field>::random(&mut rng);

    let combined = DoryCommitmentOf::<C>::combine(&[commit_a, commit_b], &[c1, c2]);

    let weighted_evals: Vec<C::ScalarField> = poly_a
        .evaluations()
        .iter()
        .zip(poly_b.evaluations().iter())
        .map(|(a, b)| c1 * *a + c2 * *b)
        .collect();
    let (commit_weighted, _) = DorySchemeOf::<C>::commit(&weighted_evals, &prover_setup).unwrap();

    assert_eq!(
        combined, commit_weighted,
        "combine must match commitment of weighted sum"
    );
}

fn deterministic_commitment<C: DoryCurve>() {
    let num_vars = 4;
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

    let mut rng = ChaCha20Rng::seed_from_u64(700);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);

    let (c1, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();
    let (c2, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    assert_eq!(c1, c2, "same poly + setup must yield identical commitment");
}

fn zk_commitment_is_blinded<C: DoryCurve>() {
    let num_vars = 4;
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

    let mut rng = ChaCha20Rng::seed_from_u64(750);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);

    let (c1, _) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();
    let (c2, _) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    assert_ne!(c1, c2, "ZK Dory commitments must use fresh blinding");
}

fn wrong_commitment_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(900);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);

    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-commit"), b"");
    let proof =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, Some(hint), &mut pt).unwrap();

    let wrong_poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let (wrong_commitment, _) =
        DorySchemeOf::<C>::commit(wrong_poly.evaluations(), &prover_setup).unwrap();
    assert_ne!(commitment, wrong_commitment);

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-commit"), b"");
    let result = DorySchemeOf::<C>::verify(
        &wrong_commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut vt,
    );
    assert!(result.is_err(), "wrong commitment must be rejected");
}

fn wrong_transcript_domain_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1000);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"correct-domain"), b"");
    let proof =
        DorySchemeOf::<C>::open(&poly, &point, eval, &prover_setup, Some(hint), &mut pt).unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"wrong-domain"), b"");
    let result =
        DorySchemeOf::<C>::verify(&commitment, &point, eval, &proof, &verifier_setup, &mut vt);
    assert!(result.is_err(), "wrong transcript domain must be rejected");
}

fn zk_round_trip<C: DoryCurve, T: FieldTranscript<C::ScalarField>>(
    new_transcript: impl Fn(&[u8]) -> T,
    num_vars: usize,
    seed: u64,
    label: &'static [u8],
) {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = new_transcript(label);
    let (proof, eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let mut vt = new_transcript(label);
    let verified_eval_com =
        DorySchemeOf::<C>::verify_zk(&commitment, &point, &proof, &verifier_setup, &mut vt)
            .expect("ZK round-trip verification must succeed");
    assert_eq!(verified_eval_com, eval_com);
}

fn zk_round_trip_various_sizes<C: DoryCurve>() {
    for num_vars in [2, 3, 4, 6] {
        zk_round_trip::<C, _>(
            |label| prover_transcript::<Blake2b512>(&protocol_tag(label), b""),
            num_vars,
            1100 + num_vars as u64,
            b"zk-cov-sizes",
        );
    }
}

fn zk_round_trip_both_transcripts<C: DoryCurve>() {
    let num_vars = 4;
    zk_round_trip::<C, _>(
        |label| prover_transcript::<Blake2b512>(&protocol_tag(label), b""),
        num_vars,
        1200,
        b"zk-blake2b-rt",
    );
    zk_round_trip::<C, _>(
        |label| prover_transcript::<Keccak>(&protocol_tag(label), b""),
        num_vars,
        1200,
        b"zk-keccak-rt",
    );
}

fn transparent_verify_rejects_zk_opening_proof<C: DoryCurve>() {
    let num_vars = 4;
    let mut rng = ChaCha20Rng::seed_from_u64(1301);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt =
        prover_transcript::<Blake2b512>(&protocol_tag(b"zk-proof-transparent-verify"), b"");
    let (proof, _eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let mut vt =
        prover_transcript::<Blake2b512>(&protocol_tag(b"zk-proof-transparent-verify"), b"");
    let result =
        DorySchemeOf::<C>::verify(&commitment, &point, eval, &proof, &verifier_setup, &mut vt);
    assert!(
        result.is_err(),
        "transparent verification must reject ZK opening proofs"
    );
}

fn zk_wrong_commitment_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1400);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);

    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-wrong-commit"), b"");
    let (proof, _eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let wrong_poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let (wrong_commitment, _) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(wrong_poly.evaluations(), &prover_setup)
            .unwrap();
    assert_ne!(commitment, wrong_commitment);

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-wrong-commit"), b"");
    let result =
        DorySchemeOf::<C>::verify_zk(&wrong_commitment, &point, &proof, &verifier_setup, &mut vt);
    assert!(result.is_err(), "ZK: wrong commitment must be rejected");
}

fn transparent_commitment_rejected_for_zk_blinded_proof<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1450);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);

    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (transparent_commitment, _) =
        DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();
    let (_zk_commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-transparent-reject"), b"");
    let (proof, _eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-transparent-reject"), b"");
    let result = DorySchemeOf::<C>::verify_zk(
        &transparent_commitment,
        &point,
        &proof,
        &verifier_setup,
        &mut vt,
    );
    assert!(
        result.is_err(),
        "transparent commitment must not verify against a proof using a ZK commit blind"
    );
}

fn zk_combined_commitment_and_hint_verify<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1475);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);

    let poly_a = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let poly_b = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let (commit_a, hint_a) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly_a.evaluations(), &prover_setup)
            .unwrap();
    let (commit_b, hint_b) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly_b.evaluations(), &prover_setup)
            .unwrap();

    let c1 = <C::ScalarField as Field>::random(&mut rng);
    let c2 = <C::ScalarField as Field>::random(&mut rng);
    let combined_commitment = DoryCommitmentOf::<C>::combine(&[commit_a, commit_b], &[c1, c2]);
    let combined_hint = DorySchemeOf::<C>::combine_hints(vec![hint_a, hint_b], &[c1, c2]);

    let weighted_evals: Vec<C::ScalarField> = poly_a
        .evaluations()
        .iter()
        .zip(poly_b.evaluations().iter())
        .map(|(a, b)| c1 * *a + c2 * *b)
        .collect();
    let weighted_poly = Polynomial::new(weighted_evals);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = weighted_poly.evaluate(&point);

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-combined"), b"");
    let (proof, eval_com, _blind) = DorySchemeOf::<C>::open_zk(
        &weighted_poly,
        &point,
        eval,
        &prover_setup,
        combined_hint,
        &mut pt,
    )
    .unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-combined"), b"");
    let verified_eval_com = DorySchemeOf::<C>::verify_zk(
        &combined_commitment,
        &point,
        &proof,
        &verifier_setup,
        &mut vt,
    )
    .expect("combined ZK commitment and hint must verify");
    assert_eq!(verified_eval_com, eval_com);
}

fn wrong_eval_commitment_rejected_zk<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1600);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-tampered-y-com"), b"");
    let (mut proof, _eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    // Replace proof.y_com (the hiding commitment to the evaluation) with a
    // different valid G1. dory::verify must reject because the Σ₁/Σ₂ sub-proofs
    // bind y_com cryptographically to the rest of the proof.
    proof.0.y_com = Some(Default::default());

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-tampered-y-com"), b"");
    let result =
        DorySchemeOf::<C>::verify_zk(&commitment, &point, &proof, &verifier_setup, &mut vt);
    assert!(result.is_err(), "tampered proof.y_com must be rejected");
}

fn zk_wrong_transcript_domain_rejected<C: DoryCurve>() {
    let num_vars = 3;
    let mut rng = ChaCha20Rng::seed_from_u64(1500);

    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(poly.evaluations(), &prover_setup).unwrap();

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-correct-domain"), b"");
    let (proof, _eval_com, _blind) =
        DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut pt).unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"zk-wrong-domain"), b"");
    let result =
        DorySchemeOf::<C>::verify_zk(&commitment, &point, &proof, &verifier_setup, &mut vt);
    assert!(
        result.is_err(),
        "ZK: wrong transcript domain must be rejected"
    );
}

/// Hints from a shared commitment grid are ragged: a polynomial narrower than
/// the grid streams fewer rows than a grid-spanning one. `combine_hints` pads
/// the narrow hint with identity rows (the zero-embedding's missing rows), so
/// the combined hint must open the RLC of the wide polynomial with the
/// zero-extended narrow one.
fn ragged_hint_combination_verifies<C: DoryCurve>() {
    let wide_vars = 6;
    let narrow_vars = 4;
    let mut rng = ChaCha20Rng::seed_from_u64(88);
    let prover_setup = DorySchemeOf::<C>::setup_prover(wide_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(wide_vars);

    let wide = Polynomial::<C::ScalarField>::random(wide_vars, &mut rng);
    let narrow = Polynomial::<C::ScalarField>::random(narrow_vars, &mut rng);

    let (wide_commit, wide_hint) =
        DorySchemeOf::<C>::commit(wide.evaluations(), &prover_setup).unwrap();

    // Commit the narrow polynomial at the wide grid's row width, as the
    // shared-grid witness commitment does — fewer hint rows than the wide.
    let row_width = 1usize << wide_vars.div_ceil(2);
    let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
    for chunk in narrow.evaluations().chunks(row_width) {
        DorySchemeOf::<C>::feed(&mut partial, chunk, &prover_setup);
    }
    let (narrow_commit, narrow_hint) = DorySchemeOf::<C>::finish_with_hint(partial, &prover_setup);

    let c1 = <C::ScalarField as Field>::random(&mut rng);
    let c2 = <C::ScalarField as Field>::random(&mut rng);
    let combined_commitment =
        DoryCommitmentOf::<C>::combine(&[wide_commit, narrow_commit], &[c1, c2]);
    let combined_hint = DorySchemeOf::<C>::combine_hints(vec![wide_hint, narrow_hint], &[c1, c2]);

    let mut narrow_embedded = narrow.evaluations().to_vec();
    narrow_embedded.resize(1 << wide_vars, C::ScalarField::from_u64(0));
    let joint = Polynomial::new(
        wide.evaluations()
            .iter()
            .zip(&narrow_embedded)
            .map(|(w, n)| c1 * *w + c2 * *n)
            .collect::<Vec<_>>(),
    );
    let point: Vec<C::ScalarField> = (0..wide_vars)
        .map(|_| <C::ScalarField as Field>::random(&mut rng))
        .collect();
    let eval = joint.evaluate(&point);

    let mut pt = prover_transcript::<Blake2b512>(&protocol_tag(b"ragged-hints"), b"");
    let proof = DorySchemeOf::<C>::open(
        &joint,
        &point,
        eval,
        &prover_setup,
        Some(combined_hint),
        &mut pt,
    )
    .unwrap();

    let mut vt = prover_transcript::<Blake2b512>(&protocol_tag(b"ragged-hints"), b"");
    DorySchemeOf::<C>::verify(
        &combined_commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut vt,
    )
    .expect("ragged hint combination must verify");
}

fn random_point<C: DoryCurve>(num_vars: usize, rng: &mut ChaCha20Rng) -> Vec<C::ScalarField> {
    (0..num_vars)
        .map(|_| <C::ScalarField as Field>::random(rng))
        .collect()
}

/// A one-hot polynomial opens and verifies in both modes.
fn one_hot_open_verify<C: DoryCurve>() {
    let num_vars = 5;
    let k = 4;
    let mut rng = ChaCha20Rng::seed_from_u64(1700);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let indices: Vec<Option<u8>> = (0..(1u8 << num_vars) / k as u8)
        .map(|row| (row % 3 != 2).then_some(row % k as u8))
        .collect();
    let poly = OneHotPolynomial::new(k, indices);
    let point = random_point::<C>(num_vars, &mut rng);
    let eval = poly.evaluate(&point);
    let session = protocol_tag(b"one-hot-open");

    let (commitment, hint) = DorySchemeOf::<C>::commit(&poly, &prover_setup).unwrap();
    let proof = DorySchemeOf::<C>::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    DorySchemeOf::<C>::verify(
        &commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .expect("one-hot opening must verify");

    let (zk_commitment, zk_hint) = DorySchemeOf::<C>::commit_zk(&poly, &prover_setup).unwrap();
    let (zk_proof, eval_com, _) = DorySchemeOf::<C>::open_zk(
        &poly,
        &point,
        eval,
        &prover_setup,
        zk_hint,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    let verified_eval_com = DorySchemeOf::<C>::verify_zk(
        &zk_commitment,
        &point,
        &zk_proof,
        &verifier_setup,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .expect("one-hot ZK opening must verify");
    assert_eq!(verified_eval_com, eval_com);
}

/// Swapping two GT elements of a reduce round breaks the proof.
fn tampered_round_message_rejected<C: DoryCurve>() {
    let num_vars = 4;
    let mut rng = ChaCha20Rng::seed_from_u64(1800);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point = random_point::<C>(num_vars, &mut rng);
    let eval = poly.evaluate(&point);
    let session = protocol_tag(b"tampered-round");

    let (commitment, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();
    let mut proof = DorySchemeOf::<C>::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    let round = proof.0.first_messages.first_mut().unwrap();
    assert_ne!(round.d1_left, round.d1_right);
    std::mem::swap(&mut round.d1_left, &mut round.d1_right);

    let result = DorySchemeOf::<C>::verify(
        &commitment,
        &point,
        eval,
        &proof,
        &verifier_setup,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    );
    assert!(result.is_err(), "tampered round message must be rejected");
}

per_curve_tests!(
    commit_open_verify_various_sizes,
    commit_open_verify_both_transcripts,
    streaming_equals_direct_various_sizes,
    one_hot_commitment_matches_dense,
    streaming_zk_commitment_is_blinded_and_verifies,
    wrong_eval_rejected,
    non_canonical_matrix_split_rejected,
    wrong_point_rejected,
    combine_linear_combination,
    deterministic_commitment,
    zk_commitment_is_blinded,
    wrong_commitment_rejected,
    wrong_transcript_domain_rejected,
    zk_round_trip_various_sizes,
    zk_round_trip_both_transcripts,
    transparent_verify_rejects_zk_opening_proof,
    zk_wrong_commitment_rejected,
    transparent_commitment_rejected_for_zk_blinded_proof,
    zk_combined_commitment_and_hint_verify,
    wrong_eval_commitment_rejected_zk,
    zk_wrong_transcript_domain_rejected,
    ragged_hint_combination_verifies,
    one_hot_open_verify,
    tampered_round_message_rejected,
);

/// BN254 commitment and proof bytes for a fixed setup and seed. The digests
/// were produced by the pre-generic implementation (upstream `869239d82`) and
/// freeze the BN254 wire format.
#[cfg(feature = "bn254")]
#[test]
fn bn254_bytes_match_frozen_digests() {
    use ark_bn254::{Fr as ArkBn254Fr, G1Projective, G2Projective};
    use ark_ec::PrimeGroup;
    use ark_serialize::CanonicalSerialize;
    use dory::backends::arkworks::{ArkG1, ArkG2, ArkworksProverSetup, BN254};
    use dory::primitives::arithmetic::PairingCurve;
    use dory::setup::ProverSetup;
    use jolt_crypto::Bn254;
    use jolt_dory::{DoryProverSetupOf, DoryScheme};
    use jolt_field::Fr;
    use rand_core::RngCore;
    use sha2::{Digest, Sha256};
    use std::fmt::Write;

    const NUM_VARS: usize = 6;

    fn scalar(rng: &mut ChaCha20Rng) -> ArkBn254Fr {
        ArkBn254Fr::from(<Fr as Field>::random(rng))
    }

    fn digest(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .fold(String::new(), |mut hex, b| {
                write!(hex, "{b:02x}").unwrap();
                hex
            })
    }

    let mut rng = ChaCha20Rng::seed_from_u64(0x601D);
    let n = 1usize << NUM_VARS.div_ceil(2);
    let g1 = G1Projective::generator();
    let g2 = G2Projective::generator();
    let g1_vec: Vec<ArkG1> = (0..n).map(|_| ArkG1(g1 * scalar(&mut rng))).collect();
    let g2_vec: Vec<ArkG2> = (0..n).map(|_| ArkG2(g2 * scalar(&mut rng))).collect();
    let h1 = ArkG1(g1 * scalar(&mut rng));
    let h2 = ArkG2(g2 * scalar(&mut rng));
    let ht = BN254::pair(&h1, &h2);
    let setup = DoryProverSetupOf::<Bn254>(ArkworksProverSetup(ProverSetup {
        g1_vec,
        g2_vec,
        h1,
        h2,
        ht,
    }));

    let poly = Polynomial::<Fr>::random(NUM_VARS, &mut rng);
    let point: Vec<Fr> = (0..NUM_VARS)
        .map(|_| <Fr as Field>::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let k = 8usize;
    let indices: Vec<Option<u8>> = (0..(1usize << NUM_VARS) / k)
        .map(|_| Some((rng.next_u32() % k as u32) as u8))
        .collect();
    let one_hot = OneHotPolynomial::new(k, indices);

    let (commitment, hint) = DoryScheme::commit(poly.evaluations(), &setup).unwrap();
    let (one_hot_commitment, _) = DoryScheme::commit(&one_hot, &setup).unwrap();
    let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"golden"), b"");
    let proof = DoryScheme::open(&poly, &point, eval, &setup, Some(hint), &mut transcript).unwrap();

    let mut bytes = Vec::new();
    commitment.0.serialize_compressed(&mut bytes).unwrap();
    assert_eq!(
        digest(&bytes),
        "db7ac755680cdcbb880903a4116c1dab0373cc111b0687d30721bb0026e9fc1b"
    );
    bytes.clear();
    one_hot_commitment
        .0
        .serialize_compressed(&mut bytes)
        .unwrap();
    assert_eq!(
        digest(&bytes),
        "5f0c1e3cd5cc4f7dfa85d90d2d2fb3d2bcc17efe0c3634d74b68afef335d4afa"
    );
    bytes.clear();
    proof.0.serialize_compressed(&mut bytes).unwrap();
    assert_eq!(bytes.len(), 8690);
    assert_eq!(
        digest(&bytes),
        "f13598626f658a6558f59ed4587ea8d18d3494321b85072040fc14a5933d42b5"
    );
    assert_eq!(
        digest(&serde_json::to_vec(&proof).unwrap()),
        "b1c63922fc68a0de9d991d827c8d6e5ea26e11f35f5eab9d77ebd8ffdf4e966d"
    );
}

/// Opens and verifies a fresh polynomial over `C`, returning the serialized
/// prover setup it used.
#[cfg(all(feature = "bn254", feature = "bls12-381"))]
fn setup_bytes_after_round_trip<C: DoryCurve>(num_vars: usize, seed: u64) -> Vec<u8> {
    round_trip::<C, _>(
        |label| prover_transcript::<Blake2b512>(&protocol_tag(label), b""),
        num_vars,
        seed,
        b"two-curves",
    );
    serde_json::to_vec(&DorySchemeOf::<C>::setup_prover(num_vars)).unwrap()
}

/// BN254 and BLS12-381 setups of the same size coexist in one process: each
/// curve's setup loads identically before and after the other curve's runs,
/// and concurrent proofs on both curves verify.
#[cfg(all(feature = "bn254", feature = "bls12-381"))]
#[test]
fn bn254_and_bls12_381_setups_do_not_interfere() {
    use jolt_crypto::{Bls12381, Bn254};

    let num_vars = 8;
    let bn254_before = setup_bytes_after_round_trip::<Bn254>(num_vars, 1900);
    let bls_before = setup_bytes_after_round_trip::<Bls12381>(num_vars, 1901);
    assert_ne!(bn254_before, bls_before);

    let (bn254_after, bls_after) = std::thread::scope(|scope| {
        let bn254 = scope.spawn(|| setup_bytes_after_round_trip::<Bn254>(num_vars, 1902));
        let bls = scope.spawn(|| setup_bytes_after_round_trip::<Bls12381>(num_vars, 1903));
        (bn254.join().unwrap(), bls.join().unwrap())
    });
    assert_eq!(bn254_before, bn254_after);
    assert_eq!(bls_before, bls_after);
}
