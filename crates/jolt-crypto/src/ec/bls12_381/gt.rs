use ark_bls12_381::{Fq12, Fr as ArkFr};

use crate::ec::ark_wrapper::impl_jolt_gt_wrapper;

impl_jolt_gt_wrapper!(
    Bls12381GT,
    Fq12,
    ArkFr,
    "BLS12-381 target group element (pairing output).

GT is mathematically multiplicative (Fq12 multiplication), but we expose it
with **additive notation** via `JoltGroup` for uniformity with G1/G2:

| JoltGroup operation | GT semantics        |
|---------------------|---------------------|
| `Add` (`+`)         | Fq12 multiplication |
| `Neg` (`-x`)        | Fq12 inverse        |
| `Sub` (`-`)         | Fq12 mul-by-inverse |
| `identity()`        | `Fq12::ONE`         |
| `double()`          | Fq12 squaring       |

`Mul`/`MulAssign` are also provided as convenience aliases that map directly
to the same Fq12 multiplication, for callers who prefer multiplicative
notation in pairing contexts."
);

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may fail loudly")]
mod tests {
    use super::*;
    use crate::{Bls12381, PairingGroup};
    use ark_ff::{AdditiveGroup, Field, PrimeField};
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
    use ark_std::UniformRand;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn encode_bytes(fq12: &Fq12) -> Vec<u8> {
        let mut buf = Vec::new();
        fq12.serialize_compressed(&mut buf).unwrap();
        buf
    }

    fn encode_as_json(fq12: &Fq12) -> String {
        serde_json::to_string(&encode_bytes(fq12)).unwrap()
    }

    #[test]
    fn deserialize_accepts_pairing_output() {
        let gt = Bls12381::pairing(&Bls12381::g1_generator(), &Bls12381::g2_generator());
        let recovered: Bls12381GT = serde_json::from_str(&encode_as_json(&gt.0)).unwrap();
        assert_eq!(recovered, gt);
        assert_eq!(
            Bls12381GT::deserialize_compressed(&encode_bytes(&gt.0)[..]).unwrap(),
            gt
        );
    }

    #[test]
    fn deserialize_rejects_zero() {
        let err = serde_json::from_str::<Bls12381GT>(&encode_as_json(&Fq12::ZERO)).unwrap_err();
        assert!(err.to_string().contains("zero"), "{err}");
        assert!(Bls12381GT::deserialize_compressed(&encode_bytes(&Fq12::ZERO)[..]).is_err());
        assert!(
            Bls12381GT::deserialize_compressed_unchecked(&encode_bytes(&Fq12::ZERO)[..]).is_err()
        );
    }

    #[test]
    fn deserialize_rejects_non_unitary_element() {
        let mut rng = ChaCha20Rng::seed_from_u64(37);
        let z = Fq12::rand(&mut rng);
        let err = serde_json::from_str::<Bls12381GT>(&encode_as_json(&z)).unwrap_err();
        assert!(err.to_string().contains("not unitary"), "{err}");
        assert!(Bls12381GT::deserialize_compressed(&encode_bytes(&z)[..]).is_err());
    }

    #[test]
    fn deserialize_rejects_unitary_non_r_torsion_element() {
        let mut rng = ChaCha20Rng::seed_from_u64(38);
        let z = Fq12::rand(&mut rng);
        let mut conj = z;
        let _ = conj.conjugate_in_place();
        let u = conj * z.inverse().unwrap();
        assert_ne!(
            u.pow(ArkFr::MODULUS),
            Fq12::ONE,
            "unlucky sample landed in GT"
        );
        let err = serde_json::from_str::<Bls12381GT>(&encode_as_json(&u)).unwrap_err();
        assert!(err.to_string().contains("r-torsion"), "{err}");
        assert!(Bls12381GT::deserialize_compressed(&encode_bytes(&u)[..]).is_err());
        assert!(Bls12381GT::deserialize_compressed_unchecked(&encode_bytes(&u)[..]).is_err());
    }

    #[test]
    fn deserialize_rejects_wrong_length_encoding() {
        let gt = Bls12381::pairing(&Bls12381::g1_generator(), &Bls12381::g2_generator());
        let mut buf = encode_bytes(&gt.0);
        buf.push(0);
        let json = serde_json::to_string(&buf).unwrap();
        let err = serde_json::from_str::<Bls12381GT>(&json).unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");
    }
}
