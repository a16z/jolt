#[cfg(feature = "bn254")]
macro_rules! curve_serialization_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $g2:ty, $gt:ty) => {
        mod $mod_name {
            use super::*;
            use jolt_crypto::{JoltGroup, PairingGroup, PedersenSetup};
            use rand_chacha::ChaCha20Rng;
            use rand_core::SeedableRng;

            fn bincode_roundtrip<
                T: serde::Serialize + serde::de::DeserializeOwned + Eq + std::fmt::Debug,
            >(
                val: &T,
            ) -> T {
                let config = bincode::config::standard();
                let bytes = bincode::serde::encode_to_vec(val, config).expect("serialize");
                let (recovered, _): (T, _) =
                    bincode::serde::decode_from_slice(&bytes, config).expect("deserialize");
                recovered
            }

            #[test]
            fn g1_json_roundtrip() {
                let mut rng = ChaCha20Rng::seed_from_u64(0);
                let g = <$curve>::random_g1(&mut rng);
                let json = serde_json::to_string(&g).expect("serialize");
                let recovered: $g1 = serde_json::from_str(&json).expect("deserialize");
                assert_eq!(g, recovered);
            }

            #[test]
            fn g1_identity_roundtrip() {
                let z = <$g1>::identity();
                let recovered = bincode_roundtrip(&z);
                assert_eq!(z, recovered);
                assert!(recovered.is_identity());
            }

            #[test]
            fn g2_generator_and_identity_roundtrip() {
                let g = <$curve>::g2_generator();
                assert_eq!(bincode_roundtrip(&g), g);
                let z = <$g2>::identity();
                let recovered = bincode_roundtrip(&z);
                assert_eq!(z, recovered);
                assert!(recovered.is_identity());
            }

            #[test]
            fn gt_identity_and_pairing_roundtrip() {
                let z = <$gt>::identity();
                let recovered = bincode_roundtrip(&z);
                assert_eq!(z, recovered);
                assert!(recovered.is_identity());

                let e = <$curve>::pairing(&<$curve>::g1_generator(), &<$curve>::g2_generator());
                assert_eq!(bincode_roundtrip(&e), e);
            }

            #[test]
            fn pedersen_setup_bincode_roundtrip() {
                let mut rng = ChaCha20Rng::seed_from_u64(200);
                let gens: Vec<$g1> = (0..5).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let blinding = <$curve>::random_g1(&mut rng);
                let setup = PedersenSetup::new(gens, blinding);

                let config = bincode::config::standard();
                let bytes = bincode::serde::encode_to_vec(&setup, config).expect("serialize");
                let (recovered, _): (PedersenSetup<$g1>, _) =
                    bincode::serde::decode_from_slice(&bytes, config).expect("deserialize");
                assert_eq!(setup.message_generators, recovered.message_generators);
                assert_eq!(setup.blinding_generator, recovered.blinding_generator);
            }
        }
    };
}

#[cfg(feature = "bn254")]
use jolt_crypto::{Bn254, Bn254G1, Bn254G2, Bn254GT};
#[cfg(feature = "bn254")]
curve_serialization_tests!(bn254, Bn254, Bn254G1, Bn254G2, Bn254GT);

/// A sequence of `NoCommitment` decodes only when empty. An element that
/// decoded from zero bytes would cost the decoder one step per announced
/// element with nothing behind the count.
#[test]
#[expect(clippy::expect_used, reason = "tests should fail loudly")]
fn no_commitment_is_never_decoded() {
    use jolt_crypto::NoCommitment;

    let config = bincode::config::standard();
    let (empty, consumed): (Vec<NoCommitment>, _) =
        bincode::serde::decode_from_slice(&[0], config).expect("empty sequence");
    assert_eq!((empty, consumed), (Vec::new(), 1));
    for count in [3u64, u64::MAX] {
        let encoded = bincode::serde::encode_to_vec(count, config).expect("encode count");
        assert!(
            bincode::serde::decode_from_slice::<Vec<NoCommitment>, _>(&encoded, config).is_err()
        );
    }
}
