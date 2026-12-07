use ark_bn254::{Fq12, Fr as ArkFr};

use crate::ec::ark_wrapper::impl_jolt_gt_wrapper;

impl_jolt_gt_wrapper!(
    Bn254GT,
    Fq12,
    ArkFr,
    "BN254 target group element (pairing output).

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
    use crate::{Bn254, PairingGroup};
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
        let gt = Bn254::pairing(&Bn254::g1_generator(), &Bn254::g2_generator());
        let recovered: Bn254GT = serde_json::from_str(&encode_as_json(&gt.0)).unwrap();
        assert_eq!(recovered, gt);
    }

    #[test]
    fn deserialize_rejects_zero() {
        let err = serde_json::from_str::<Bn254GT>(&encode_as_json(&Fq12::ZERO)).unwrap_err();
        assert!(err.to_string().contains("zero"), "{err}");
        assert!(Bn254GT::deserialize_compressed_unchecked(&encode_bytes(&Fq12::ZERO)[..]).is_err());
    }

    #[test]
    fn deserialize_rejects_non_unitary_element() {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        // A random Fq12 element is unitary with probability ~q^-6.
        let z = Fq12::rand(&mut rng);
        let err = serde_json::from_str::<Bn254GT>(&encode_as_json(&z)).unwrap_err();
        assert!(err.to_string().contains("not unitary"), "{err}");
    }

    #[test]
    fn deserialize_rejects_unitary_non_r_torsion_element() {
        let mut rng = ChaCha20Rng::seed_from_u64(8);
        // u = z^(q^6-1) = conj(z)/z is unitary by construction but lies in the
        // full norm-1 subgroup (order q^6+1), outside GT w.o.p. This must pass
        // the unitarity pre-filter and be caught by the exact x^r check.
        let z = Fq12::rand(&mut rng);
        let mut conj = z;
        let _ = conj.conjugate_in_place();
        let u = conj * z.inverse().unwrap();
        assert_ne!(
            u.pow(ArkFr::MODULUS),
            Fq12::ONE,
            "unlucky sample landed in GT"
        );
        let err = serde_json::from_str::<Bn254GT>(&encode_as_json(&u)).unwrap_err();
        assert!(err.to_string().contains("r-torsion"), "{err}");
        assert!(Bn254GT::deserialize_compressed_unchecked(&encode_bytes(&u)[..]).is_err());
    }

    #[test]
    fn deserialize_rejects_wrong_length_encoding() {
        let gt = Bn254::pairing(&Bn254::g1_generator(), &Bn254::g2_generator());
        let mut buf = Vec::new();
        gt.0.serialize_compressed(&mut buf).unwrap();
        buf.push(0);
        let json = serde_json::to_string(&buf).unwrap();
        let err = serde_json::from_str::<Bn254GT>(&json).unwrap_err();
        assert!(err.to_string().contains("exactly"), "{err}");
    }
}
