mod g1;
mod g2;
mod gt;

#[doc(hidden)]
pub mod batch_addition;
#[doc(hidden)]
pub mod glv;

pub use g1::Bn254G1;
pub use g2::Bn254G2;
pub use gt::Bn254GT;

use ark_bn254::{Bn254 as ArkBn254, Fr as ArkFr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_std::UniformRand;
use jolt_field::{Fr, JoltField};
use rand_core::RngCore;

use crate::ec::ark_wrapper::field_to_ark_fr;
use crate::PairingGroup;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bn254;

impl Bn254 {
    /// Standard G1 generator. Useful for tests and PCS setup code.
    pub fn g1_generator() -> Bn254G1 {
        Bn254G1(G1Affine::generator().into())
    }

    /// Standard G2 generator. Useful for tests and PCS setup code.
    pub fn g2_generator() -> Bn254G2 {
        Bn254G2(G2Affine::generator().into())
    }

    /// Samples a uniformly random G1 element.
    pub fn random_g1<R: RngCore>(rng: &mut R) -> Bn254G1 {
        Bn254G1(G1Projective::rand(rng))
    }
}

impl PairingGroup for Bn254 {
    type ScalarField = Fr;
    type G1 = Bn254G1;
    type G2 = Bn254G2;
    type GT = Bn254GT;

    fn pairing(g1: &Self::G1, g2: &Self::G2) -> Self::GT {
        Bn254GT(ArkBn254::pairing(g1.0, g2.0).0)
    }

    fn multi_pairing(g1s: &[Self::G1], g2s: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(g1s.len(), g2s.len());
        // Batched projective → affine normalization (one inversion for all points)
        // is 10-100× faster than per-point `into_affine` for typical Dory/KZG verifier
        // sizes.
        let g1_affines = G1Projective::normalize_batch(Bn254G1::as_inner_slice(g1s));
        let g2_affines = G2Projective::normalize_batch(Bn254G2::as_inner_slice(g2s));
        Bn254GT(ArkBn254::multi_pairing(&g1_affines, &g2_affines).0)
    }
}

#[inline]
pub(crate) fn field_to_fr<F: JoltField>(f: &F) -> ArkFr {
    field_to_ark_fr(f)
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "tests may fail loudly")]
mod tests {
    use ark_serialize::CanonicalSerialize;

    use super::{Bn254, Bn254G1, Bn254G2};

    fn encode_with_trailing_byte<P: CanonicalSerialize>(point: &P) -> Vec<u8> {
        let mut bytes = Vec::new();
        point
            .serialize_compressed(&mut bytes)
            .expect("serialize point");
        bytes.push(0);
        bytes
    }

    #[test]
    fn g1_deserialize_rejects_wrong_length_encoding() {
        let bytes = encode_with_trailing_byte(&Bn254::g1_generator().0);
        let json = serde_json::to_string(&bytes).expect("encode bytes");
        let err = serde_json::from_str::<Bn254G1>(&json).expect_err("trailing byte");
        assert!(err.to_string().contains("exactly"), "{err}");
    }

    #[test]
    fn g2_deserialize_rejects_wrong_length_encoding() {
        let bytes = encode_with_trailing_byte(&Bn254::g2_generator().0);
        let json = serde_json::to_string(&bytes).expect("encode bytes");
        let err = serde_json::from_str::<Bn254G2>(&json).expect_err("trailing byte");
        assert!(err.to_string().contains("exactly"), "{err}");
    }
}
