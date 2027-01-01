#[cfg(any(feature = "bn254", feature = "bls12-381"))]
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

#[cfg(feature = "bls12-381")]
use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT};
#[cfg(feature = "bls12-381")]
curve_serialization_tests!(bls12_381, Bls12381, Bls12381G1, Bls12381G2, Bls12381GT);

#[cfg(feature = "bls12-381")]
#[expect(clippy::expect_used, reason = "tests should fail loudly")]
mod bls12_381_golden_and_validation {
    use ark_bls12_381::{Bls12_381 as ArkBls12381, G1Affine, G2Affine};
    use ark_ec::{pairing::Pairing, AffineRepr};
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
    use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT, JoltGroup, PairingGroup};
    use jolt_transcript::Encoding;
    use sha2::{Digest, Sha256};

    // Standard IETF / Zcash BLS12-381 G1 generator (compressed, 48 bytes).
    const G1_GEN_COMPRESSED: [u8; 48] = [
        0x97, 0xf1, 0xd3, 0xa7, 0x31, 0x97, 0xd7, 0x94, 0x26, 0x95, 0x63, 0x8c, 0x4f, 0xa9, 0xac,
        0x0f, 0xc3, 0x68, 0x8c, 0x4f, 0x97, 0x74, 0xb9, 0x05, 0xa1, 0x4e, 0x3a, 0x3f, 0x17, 0x1b,
        0xac, 0x58, 0x6c, 0x55, 0xe8, 0x3f, 0xf9, 0x7a, 0x1a, 0xef, 0xfb, 0x3a, 0xf0, 0x0a, 0xdb,
        0x22, 0xc6, 0xbb,
    ];

    // Standard IETF / Zcash BLS12-381 G1 generator (uncompressed, 96 bytes).
    const G1_GEN_UNCOMPRESSED: [u8; 96] = [
        0x17, 0xf1, 0xd3, 0xa7, 0x31, 0x97, 0xd7, 0x94, 0x26, 0x95, 0x63, 0x8c, 0x4f, 0xa9, 0xac,
        0x0f, 0xc3, 0x68, 0x8c, 0x4f, 0x97, 0x74, 0xb9, 0x05, 0xa1, 0x4e, 0x3a, 0x3f, 0x17, 0x1b,
        0xac, 0x58, 0x6c, 0x55, 0xe8, 0x3f, 0xf9, 0x7a, 0x1a, 0xef, 0xfb, 0x3a, 0xf0, 0x0a, 0xdb,
        0x22, 0xc6, 0xbb, 0x08, 0xb3, 0xf4, 0x81, 0xe3, 0xaa, 0xa0, 0xf1, 0xa0, 0x9e, 0x30, 0xed,
        0x74, 0x1d, 0x8a, 0xe4, 0xfc, 0xf5, 0xe0, 0x95, 0xd5, 0xd0, 0x0a, 0xf6, 0x00, 0xdb, 0x18,
        0xcb, 0x2c, 0x04, 0xb3, 0xed, 0xd0, 0x3c, 0xc7, 0x44, 0xa2, 0x88, 0x8a, 0xe4, 0x0c, 0xaa,
        0x23, 0x29, 0x46, 0xc5, 0xe7, 0xe1,
    ];

    // Standard IETF / Zcash BLS12-381 G2 generator (compressed, 96 bytes).
    const G2_GEN_COMPRESSED: [u8; 96] = [
        0x93, 0xe0, 0x2b, 0x60, 0x52, 0x71, 0x9f, 0x60, 0x7d, 0xac, 0xd3, 0xa0, 0x88, 0x27, 0x4f,
        0x65, 0x59, 0x6b, 0xd0, 0xd0, 0x99, 0x20, 0xb6, 0x1a, 0xb5, 0xda, 0x61, 0xbb, 0xdc, 0x7f,
        0x50, 0x49, 0x33, 0x4c, 0xf1, 0x12, 0x13, 0x94, 0x5d, 0x57, 0xe5, 0xac, 0x7d, 0x05, 0x5d,
        0x04, 0x2b, 0x7e, 0x02, 0x4a, 0xa2, 0xb2, 0xf0, 0x8f, 0x0a, 0x91, 0x26, 0x08, 0x05, 0x27,
        0x2d, 0xc5, 0x10, 0x51, 0xc6, 0xe4, 0x7a, 0xd4, 0xfa, 0x40, 0x3b, 0x02, 0xb4, 0x51, 0x0b,
        0x64, 0x7a, 0xe3, 0xd1, 0x77, 0x0b, 0xac, 0x03, 0x26, 0xa8, 0x05, 0xbb, 0xef, 0xd4, 0x80,
        0x56, 0xc8, 0xc1, 0x21, 0xbd, 0xb8,
    ];

    // Standard IETF / Zcash BLS12-381 G2 generator (uncompressed, 192 bytes).
    const G2_GEN_UNCOMPRESSED: [u8; 192] = [
        0x13, 0xe0, 0x2b, 0x60, 0x52, 0x71, 0x9f, 0x60, 0x7d, 0xac, 0xd3, 0xa0, 0x88, 0x27, 0x4f,
        0x65, 0x59, 0x6b, 0xd0, 0xd0, 0x99, 0x20, 0xb6, 0x1a, 0xb5, 0xda, 0x61, 0xbb, 0xdc, 0x7f,
        0x50, 0x49, 0x33, 0x4c, 0xf1, 0x12, 0x13, 0x94, 0x5d, 0x57, 0xe5, 0xac, 0x7d, 0x05, 0x5d,
        0x04, 0x2b, 0x7e, 0x02, 0x4a, 0xa2, 0xb2, 0xf0, 0x8f, 0x0a, 0x91, 0x26, 0x08, 0x05, 0x27,
        0x2d, 0xc5, 0x10, 0x51, 0xc6, 0xe4, 0x7a, 0xd4, 0xfa, 0x40, 0x3b, 0x02, 0xb4, 0x51, 0x0b,
        0x64, 0x7a, 0xe3, 0xd1, 0x77, 0x0b, 0xac, 0x03, 0x26, 0xa8, 0x05, 0xbb, 0xef, 0xd4, 0x80,
        0x56, 0xc8, 0xc1, 0x21, 0xbd, 0xb8, 0x06, 0x06, 0xc4, 0xa0, 0x2e, 0xa7, 0x34, 0xcc, 0x32,
        0xac, 0xd2, 0xb0, 0x2b, 0xc2, 0x8b, 0x99, 0xcb, 0x3e, 0x28, 0x7e, 0x85, 0xa7, 0x63, 0xaf,
        0x26, 0x74, 0x92, 0xab, 0x57, 0x2e, 0x99, 0xab, 0x3f, 0x37, 0x0d, 0x27, 0x5c, 0xec, 0x1d,
        0xa1, 0xaa, 0xa9, 0x07, 0x5f, 0xf0, 0x5f, 0x79, 0xbe, 0x0c, 0xe5, 0xd5, 0x27, 0x72, 0x7d,
        0x6e, 0x11, 0x8c, 0xc9, 0xcd, 0xc6, 0xda, 0x2e, 0x35, 0x1a, 0xad, 0xfd, 0x9b, 0xaa, 0x8c,
        0xbd, 0xd3, 0xa7, 0x6d, 0x42, 0x9a, 0x69, 0x51, 0x60, 0xd1, 0x2c, 0x92, 0x3a, 0xc9, 0xcc,
        0x3b, 0xac, 0xa2, 0x89, 0xe1, 0x93, 0x54, 0x86, 0x08, 0xb8, 0x28, 0x01,
    ];

    // SHA-256 of the 576-byte encoding of e(G1, G2). Compressed and
    // uncompressed Fq12 encodings coincide.
    const GT_GEN_SHA256: [u8; 32] = [
        0xff, 0x99, 0x12, 0x60, 0x3b, 0xb0, 0x2b, 0x77, 0xbc, 0x6e, 0xc1, 0xde, 0xae, 0xdd, 0xf9,
        0xd1, 0xfe, 0xe4, 0x0a, 0xc1, 0x7a, 0x78, 0x1f, 0xb1, 0x3c, 0x9c, 0x6e, 0x7a, 0x9f, 0x74,
        0xd2, 0x2b,
    ];

    #[test]
    fn golden_generator_and_identity_encodings() {
        let g1 = Bls12381::g1_generator();
        let mut g1_comp = Vec::new();
        g1.serialize_compressed(&mut g1_comp)
            .expect("serialize g1 compressed");
        assert_eq!(g1_comp.as_slice(), &G1_GEN_COMPRESSED);
        assert_eq!(g1.encode().as_ref(), &G1_GEN_COMPRESSED);
        let g1_serde: Vec<u8> =
            serde_json::from_str(&serde_json::to_string(&g1).expect("json")).expect("vec");
        assert_eq!(g1_serde.as_slice(), &G1_GEN_COMPRESSED);
        assert_eq!(
            Bls12381G1::deserialize_compressed(&G1_GEN_COMPRESSED[..]).expect("deser g1"),
            g1
        );
        let g1_json = serde_json::to_string(&G1_GEN_COMPRESSED.to_vec()).expect("json");
        assert_eq!(
            serde_json::from_str::<Bls12381G1>(&g1_json).expect("serde g1"),
            g1
        );

        let mut g1_uncomp = Vec::new();
        g1.serialize_uncompressed(&mut g1_uncomp)
            .expect("serialize g1 uncompressed");
        assert_eq!(g1_uncomp.as_slice(), &G1_GEN_UNCOMPRESSED);
        assert_eq!(
            Bls12381G1::deserialize_uncompressed(&G1_GEN_UNCOMPRESSED[..]).expect("deser g1"),
            g1
        );

        let mut g1_id = [0u8; 48];
        g1_id[0] = 0xc0;
        assert_eq!(Bls12381G1::identity().encode().as_ref(), &g1_id);

        let g2 = Bls12381::g2_generator();
        let mut g2_comp = Vec::new();
        g2.serialize_compressed(&mut g2_comp)
            .expect("serialize g2 compressed");
        assert_eq!(g2_comp.as_slice(), &G2_GEN_COMPRESSED);
        assert_eq!(g2.encode().as_ref(), &G2_GEN_COMPRESSED);
        let g2_serde: Vec<u8> =
            serde_json::from_str(&serde_json::to_string(&g2).expect("json")).expect("vec");
        assert_eq!(g2_serde.as_slice(), &G2_GEN_COMPRESSED);
        assert_eq!(
            Bls12381G2::deserialize_compressed(&G2_GEN_COMPRESSED[..]).expect("deser g2"),
            g2
        );
        let g2_json = serde_json::to_string(&G2_GEN_COMPRESSED.to_vec()).expect("json");
        assert_eq!(
            serde_json::from_str::<Bls12381G2>(&g2_json).expect("serde g2"),
            g2
        );

        let mut g2_uncomp = Vec::new();
        g2.serialize_uncompressed(&mut g2_uncomp)
            .expect("serialize g2 uncompressed");
        assert_eq!(g2_uncomp.as_slice(), &G2_GEN_UNCOMPRESSED);
        assert_eq!(
            Bls12381G2::deserialize_uncompressed(&G2_GEN_UNCOMPRESSED[..]).expect("deser g2"),
            g2
        );

        let mut g2_id = [0u8; 96];
        g2_id[0] = 0xc0;
        assert_eq!(Bls12381G2::identity().encode().as_ref(), &g2_id);

        // GT identity is Fq12::ONE = (1, 0, ..., 0) in 12 little-endian 48-byte Fq coordinates.
        let mut gt_id_expected = [0u8; 576];
        gt_id_expected[0] = 1;
        let gt_id = Bls12381GT::identity();
        assert_eq!(gt_id.encode().as_ref(), &gt_id_expected);
        let gt_id_serde: Vec<u8> =
            serde_json::from_str(&serde_json::to_string(&gt_id).expect("json")).expect("vec");
        assert_eq!(gt_id_serde.as_slice(), &gt_id_expected);

        let gt_gen = Bls12381::pairing(&g1, &g2);
        let mut gt_comp = Vec::new();
        gt_gen
            .serialize_compressed(&mut gt_comp)
            .expect("serialize gt compressed");
        let mut gt_uncomp = Vec::new();
        gt_gen
            .serialize_uncompressed(&mut gt_uncomp)
            .expect("serialize gt uncompressed");
        let config = bincode::config::standard();
        let (gt_bincode, _): (Vec<u8>, _) = bincode::serde::decode_from_slice(
            &bincode::serde::encode_to_vec(gt_gen, config).expect("bincode encode"),
            config,
        )
        .expect("bincode decode");
        let encodings = [
            ("Encoding::encode", gt_gen.encode().as_ref().to_vec()),
            ("compressed", gt_comp.clone()),
            ("uncompressed", gt_uncomp),
            ("bincode", gt_bincode),
        ];
        for (mode, bytes) in &encodings {
            assert_eq!(bytes.len(), 576, "{mode}");
            assert_eq!(Sha256::digest(bytes).as_slice(), GT_GEN_SHA256, "{mode}");
        }
        assert_eq!(
            Bls12381GT::deserialize_compressed(&gt_comp[..]).expect("deser gt"),
            gt_gen
        );
        let mut ark_gt_bytes = Vec::new();
        ArkBls12381::pairing(G1Affine::generator(), G2Affine::generator())
            .0
            .serialize_compressed(&mut ark_gt_bytes)
            .expect("serialize ark gt");
        assert_eq!(gt_comp, ark_gt_bytes);
    }
}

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
