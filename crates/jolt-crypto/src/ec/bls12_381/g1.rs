use ark_bls12_381::{Fr as ArkFr, G1Affine, G1Projective};
use jolt_field::Bls12381Fr;

use crate::ec::ark_wrapper::{ark_scalar_mul, impl_jolt_group_wrapper};

impl_jolt_group_wrapper!(
    Bls12381G1,
    G1Projective,
    G1Affine,
    ArkFr,
    Bls12381Fr,
    check_on_curve = true,
    ark_serialize = true,
    scalar_mul = ark_scalar_mul,
    "BLS12-381 G1 group element (projective coordinates)."
);

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may fail loudly")]
mod tests {
    use super::*;
    use crate::Bls12381;
    use ark_bls12_381::Fq;
    use ark_ec::AffineRepr;
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Valid};
    use ark_std::UniformRand;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn deserialize_accepts_subgroup_point() {
        let g = Bls12381::g1_generator();
        let json = serde_json::to_string(&g).unwrap();
        let recovered: Bls12381G1 = serde_json::from_str(&json).unwrap();
        assert_eq!(recovered, g);

        let mut compressed = Vec::new();
        g.serialize_compressed(&mut compressed).unwrap();
        assert_eq!(
            Bls12381G1::deserialize_compressed(&compressed[..]).unwrap(),
            g
        );

        let mut uncompressed = Vec::new();
        g.serialize_uncompressed(&mut uncompressed).unwrap();
        assert_eq!(
            Bls12381G1::deserialize_uncompressed(&uncompressed[..]).unwrap(),
            g
        );
    }

    #[test]
    fn deserialize_checks_subgroup_only_when_validating() {
        let mut rng = ChaCha20Rng::seed_from_u64(19);
        // BLS12-381 G1 has cofactor (x - 1)^2 / 3 ≈ 2^126, so a random curve point
        // lies outside the order-r subgroup with overwhelming probability.
        let point = loop {
            let x = Fq::rand(&mut rng);
            if let Some(p) = G1Affine::get_point_from_x_unchecked(x, true) {
                if !p.is_in_correct_subgroup_assuming_on_curve() {
                    break p;
                }
            }
        };

        let mut compressed = Vec::new();
        point.serialize_compressed(&mut compressed).unwrap();
        let json = serde_json::to_string(&compressed).unwrap();
        assert!(serde_json::from_str::<Bls12381G1>(&json).is_err());
        assert!(Bls12381G1::deserialize_compressed(&compressed[..]).is_err());

        let mut uncompressed = Vec::new();
        point.serialize_uncompressed(&mut uncompressed).unwrap();
        assert!(Bls12381G1::deserialize_uncompressed(&uncompressed[..]).is_err());

        // The unchecked decoders check only the curve equation, leaving
        // subgroup membership to `Valid::check`.
        let decoded = Bls12381G1::deserialize_compressed_unchecked(&compressed[..]).unwrap();
        assert_eq!(decoded, Bls12381G1::from(G1Projective::from(point)));
        assert!(decoded.check().is_err());
        let decoded = Bls12381G1::deserialize_uncompressed_unchecked(&uncompressed[..]).unwrap();
        assert_eq!(decoded, Bls12381G1::from(G1Projective::from(point)));
        assert!(decoded.check().is_err());
    }

    #[test]
    fn deserialize_uncompressed_rejects_off_curve_point() {
        // Scaling (x, y) -> (c^2 x, c^3 y) with c = 2 maps y^2 = x^3 + 4
        // isomorphically to y^2 = x^3 + 4 * 64. Because a = 0 short-Weierstrass
        // formulas and the GLV endomorphism do not read b, the scaled point still
        // satisfies `is_in_correct_subgroup_assuming_on_curve` while lying off E,
        // exposing the ark-bls12-381 fork's missing `is_on_curve` check.
        let gen = G1Affine::generator();
        let off_curve = G1Affine::new_unchecked(gen.x * Fq::from(4u64), gen.y * Fq::from(8u64));
        assert!(!off_curve.is_on_curve());
        assert!(off_curve.is_in_correct_subgroup_assuming_on_curve());

        let mut uncompressed = Vec::new();
        off_curve.serialize_uncompressed(&mut uncompressed).unwrap();

        assert!(Bls12381G1::deserialize_uncompressed(&uncompressed[..]).is_err());
        assert!(Bls12381G1::deserialize_uncompressed_unchecked(&uncompressed[..]).is_err());
        assert!(Bls12381G1::from(G1Projective::from(off_curve))
            .check()
            .is_err());
    }

    #[test]
    fn deserialize_rejects_wrong_length_encoding() {
        let g = Bls12381::g1_generator();
        let mut bytes = Vec::new();
        g.serialize_compressed(&mut bytes).unwrap();

        let mut trailing = bytes.clone();
        trailing.push(0);
        let err = serde_json::from_str::<Bls12381G1>(&serde_json::to_string(&trailing).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");

        let mut truncated = bytes;
        let _ = truncated.pop();
        let err = serde_json::from_str::<Bls12381G1>(&serde_json::to_string(&truncated).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");
    }
}
