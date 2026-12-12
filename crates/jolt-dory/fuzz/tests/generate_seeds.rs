//! Regenerates the checked-in `seeds/deser_commitment/` corpus from a genuine
//! serialized Dory commitment, proof and verifier setup on each curve, so
//! mutation explores the neighborhood of valid encodings instead of pure
//! garbage.
//!
//! Run explicitly, then commit the outputs:
//! `cargo test --manifest-path crates/jolt-dory/fuzz/Cargo.toml --features bls12-381 -- --ignored`

use std::fs;
use std::path::Path;

#[cfg(feature = "bls12-381")]
use jolt_crypto::Bls12381;
use jolt_crypto::Bn254;
use jolt_dory::{DoryCurve, DorySchemeOf};
use jolt_field::Field;
use jolt_openings::CommitmentScheme;
use jolt_poly::Polynomial;
use jolt_transcript::{prover_transcript, Blake2b512};
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

fn write_seeds<C: DoryCurve>(seed_dir: &Path, prefix: &str) {
    let config = bincode::config::standard();

    let num_vars = 2;
    let mut rng = ChaCha20Rng::seed_from_u64(0x5EED);
    let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
    let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);
    let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
    let point: Vec<C::ScalarField> = (0..num_vars)
        .map(|_| C::ScalarField::random(&mut rng))
        .collect();
    let eval = poly.evaluate(&point);
    let (commitment, hint) =
        DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).expect("commit");
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"seed-gen"), b"");
    let proof = DorySchemeOf::<C>::open(
        &poly,
        &point,
        eval,
        &prover_setup,
        Some(hint),
        &mut transcript,
    )
    .expect("open");

    let commitment_bytes =
        bincode::serde::encode_to_vec(&commitment, config).expect("encode commitment");
    fs::write(
        seed_dir.join(format!("{prefix}valid-commitment-bincode")),
        commitment_bytes,
    )
    .expect("write commitment seed");
    let proof_bytes = bincode::serde::encode_to_vec(&proof, config).expect("encode proof");
    fs::write(
        seed_dir.join(format!("{prefix}valid-proof-bincode")),
        proof_bytes,
    )
    .expect("write proof seed");
    let verifier_setup_bytes =
        bincode::serde::encode_to_vec(&verifier_setup, config).expect("encode verifier setup");
    fs::write(
        seed_dir.join(format!("{prefix}valid-verifier-setup-bincode")),
        verifier_setup_bytes,
    )
    .expect("write verifier setup seed");
}

#[test]
#[ignore = "writes the checked-in seed corpus; run explicitly and commit the outputs"]
fn generate_deser_commitment_seeds() {
    let seed_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("seeds/deser_commitment");
    fs::create_dir_all(&seed_dir).expect("seed directory");

    write_seeds::<Bn254>(&seed_dir, "");
    #[cfg(feature = "bls12-381")]
    write_seeds::<Bls12381>(&seed_dir, "bls12-381-");
}
