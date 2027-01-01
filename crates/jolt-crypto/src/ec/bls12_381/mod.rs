mod g1;
mod g2;
mod gt;

#[doc(hidden)]
pub mod batch_addition;
#[doc(hidden)]
pub mod glv;

pub use g1::Bls12381G1;
pub use g2::Bls12381G2;
pub use gt::Bls12381GT;

use ark_bls12_381::{Bls12_381 as ArkBls12381, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup};
use ark_std::UniformRand;
use jolt_field::Bls12381Fr;
use rand_core::RngCore;

use crate::PairingGroup;

/// Invalid input to a BLS12-381 vector update or batch addition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Bls12381RoutineError {
    /// The addend slice length differs from the length of the vector being updated.
    #[error("expected {expected} addends, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    /// An index set selects a point past the end of `bases`.
    #[error("index {index} is out of bounds for {bases_len} bases")]
    IndexOutOfBounds { index: usize, bases_len: usize },
}

fn check_lengths(expected: usize, actual: usize) -> Result<(), Bls12381RoutineError> {
    if expected == actual {
        Ok(())
    } else {
        Err(Bls12381RoutineError::LengthMismatch { expected, actual })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bls12381;

impl Bls12381 {
    /// Standard G1 generator. Useful for tests and PCS setup code.
    pub fn g1_generator() -> Bls12381G1 {
        Bls12381G1(G1Affine::generator().into())
    }

    /// Standard G2 generator. Useful for tests and PCS setup code.
    pub fn g2_generator() -> Bls12381G2 {
        Bls12381G2(G2Affine::generator().into())
    }

    /// Samples a uniformly random G1 element.
    pub fn random_g1<R: RngCore>(rng: &mut R) -> Bls12381G1 {
        Bls12381G1(G1Projective::rand(rng))
    }
}

impl PairingGroup for Bls12381 {
    type ScalarField = Bls12381Fr;
    type G1 = Bls12381G1;
    type G2 = Bls12381G2;
    type GT = Bls12381GT;

    fn pairing(g1: &Self::G1, g2: &Self::G2) -> Self::GT {
        Bls12381GT(ArkBls12381::pairing(g1.0, g2.0).0)
    }

    fn multi_pairing(g1s: &[Self::G1], g2s: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(g1s.len(), g2s.len());
        let g1_affines = G1Projective::normalize_batch(Bls12381G1::as_inner_slice(g1s));
        let g2_affines = G2Projective::normalize_batch(Bls12381G2::as_inner_slice(g2s));
        Bls12381GT(ArkBls12381::multi_pairing(&g1_affines, &g2_affines).0)
    }
}
