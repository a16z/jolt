use ark_bls12_381::{Fr as ArkFr, G2Affine, G2Projective};
use jolt_field::Bls12381Fr;

use crate::ec::ark_wrapper::impl_jolt_group_wrapper;
use crate::ec::bls12_381::glv::g2::scalar_mul_g2;

impl_jolt_group_wrapper!(
    Bls12381G2,
    G2Projective,
    G2Affine,
    ArkFr,
    Bls12381Fr,
    check_on_curve = true,
    ark_serialize = true,
    scalar_mul = scalar_mul_g2,
    "BLS12-381 G2 group element (projective coordinates)."
);

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may fail loudly")]
mod tests {
    use super::*;
    use crate::Bls12381;
    use ark_bls12_381::{Fq, Fq2};
    use ark_ec::AffineRepr;
    use ark_ff::AdditiveGroup;
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Valid};
    use ark_std::UniformRand;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn deserialize_accepts_subgroup_point() {
        let g = Bls12381::g2_generator();
        let json = serde_json::to_string(&g).unwrap();
        let recovered: Bls12381G2 = serde_json::from_str(&json).unwrap();
        assert_eq!(recovered, g);

        let mut compressed = Vec::new();
        g.serialize_compressed(&mut compressed).unwrap();
        assert_eq!(
            Bls12381G2::deserialize_compressed(&compressed[..]).unwrap(),
            g
        );

        let mut uncompressed = Vec::new();
        g.serialize_uncompressed(&mut uncompressed).unwrap();
        assert_eq!(
            Bls12381G2::deserialize_uncompressed(&uncompressed[..]).unwrap(),
            g
        );
    }

    #[test]
    fn deserialize_checks_subgroup_only_when_validating() {
        let mut rng = ChaCha20Rng::seed_from_u64(29);
        let point = loop {
            let x = Fq2::rand(&mut rng);
            if let Some(p) = G2Affine::get_point_from_x_unchecked(x, true) {
                if !p.is_in_correct_subgroup_assuming_on_curve() {
                    break p;
                }
            }
        };

        let mut compressed = Vec::new();
        point.serialize_compressed(&mut compressed).unwrap();
        let json = serde_json::to_string(&compressed).unwrap();
        assert!(serde_json::from_str::<Bls12381G2>(&json).is_err());
        assert!(Bls12381G2::deserialize_compressed(&compressed[..]).is_err());

        let mut uncompressed = Vec::new();
        point.serialize_uncompressed(&mut uncompressed).unwrap();
        assert!(Bls12381G2::deserialize_uncompressed(&uncompressed[..]).is_err());

        // The unchecked decoders check only the curve equation, leaving
        // subgroup membership to `Valid::check`.
        let decoded = Bls12381G2::deserialize_compressed_unchecked(&compressed[..]).unwrap();
        assert_eq!(decoded, Bls12381G2::from(G2Projective::from(point)));
        assert!(decoded.check().is_err());
        let decoded = Bls12381G2::deserialize_uncompressed_unchecked(&uncompressed[..]).unwrap();
        assert_eq!(decoded, Bls12381G2::from(G2Projective::from(point)));
        assert!(decoded.check().is_err());
    }

    #[test]
    fn deserialize_uncompressed_rejects_off_curve_point() {
        // Scaling by c = 2 ∈ Fq fixes c under Frobenius, so (c^2 x, c^3 y) lies
        // off E' yet still satisfies `is_in_correct_subgroup_assuming_on_curve`.
        let gen = G2Affine::generator();
        let c2 = Fq2::new(Fq::from(4u64), Fq::ZERO);
        let c3 = Fq2::new(Fq::from(8u64), Fq::ZERO);
        let off_curve = G2Affine::new_unchecked(gen.x * c2, gen.y * c3);
        assert!(!off_curve.is_on_curve());
        assert!(off_curve.is_in_correct_subgroup_assuming_on_curve());

        let mut uncompressed = Vec::new();
        off_curve.serialize_uncompressed(&mut uncompressed).unwrap();

        assert!(Bls12381G2::deserialize_uncompressed(&uncompressed[..]).is_err());
        assert!(Bls12381G2::deserialize_uncompressed_unchecked(&uncompressed[..]).is_err());
        assert!(Bls12381G2::from(G2Projective::from(off_curve))
            .check()
            .is_err());
    }

    #[test]
    fn deserialize_rejects_wrong_length_encoding() {
        let g = Bls12381::g2_generator();
        let mut bytes = Vec::new();
        g.serialize_compressed(&mut bytes).unwrap();

        let mut trailing = bytes.clone();
        trailing.push(0);
        let err = serde_json::from_str::<Bls12381G2>(&serde_json::to_string(&trailing).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");

        let mut truncated = bytes;
        let _ = truncated.pop();
        let err = serde_json::from_str::<Bls12381G2>(&serde_json::to_string(&truncated).unwrap())
            .unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");
    }
}
