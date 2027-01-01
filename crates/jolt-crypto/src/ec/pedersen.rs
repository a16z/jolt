use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use super::group::JoltGroup;
use crate::commitment::{Commitment, VectorCommitment};

const EMPTY_GENERATORS_MSG: &str = "Pedersen setup requires at least one message generator";

/// Pedersen vector commitment scheme over `G` with scalars in `G::ScalarField`.
///
/// Commitment: `C = Σᵢ values[i] * message_generators[i] + blinding * blinding_generator`
///
/// This provides a blanket `VectorCommitment` implementation for any group
/// that implements `JoltGroup`, pinning `VectorCommitment::Field` to
/// `G::ScalarField` so mismatched curve/field pairs are rejected at compile time.
#[cfg_attr(
    all(feature = "bn254", feature = "bls12-381"),
    doc = r"
```
use jolt_crypto::{Bls12381G1, Bn254G1, Pedersen, VectorCommitment};
fn assert_vc<V: VectorCommitment<Field = F>, F>() {}
assert_vc::<Pedersen<Bn254G1>, jolt_field::Fr>();
assert_vc::<Pedersen<Bls12381G1>, jolt_field::Bls12381Fr>();
```

```compile_fail,E0271
use jolt_crypto::{Bls12381G1, Pedersen, VectorCommitment};
fn assert_vc<V: VectorCommitment<Field = F>, F>() {}
assert_vc::<Pedersen<Bls12381G1>, jolt_field::Fr>();
```

```compile_fail,E0308
use jolt_crypto::{Bls12381, Bls12381G1, PairingGroup, Pedersen, PedersenSetup, VectorCommitment};
use jolt_field::Ring;
let g = Bls12381::g1_generator();
let setup = PedersenSetup::new(vec![g], g);
let _ = Pedersen::<Bls12381G1>::commit(&setup, &[jolt_field::Fr::from_u64(1)], &jolt_field::Fr::from_u64(1));
```
"
)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Pedersen<G: JoltGroup> {
    _marker: PhantomData<G>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(bound = "")]
pub struct PedersenSetup<G: JoltGroup> {
    pub message_generators: Vec<G>,
    pub blinding_generator: G,
}

impl<G: JoltGroup> PedersenSetup<G> {
    /// Constructs setup from externally-provided generators (e.g., from a PCS URS).
    ///
    /// # Panics
    ///
    /// Panics if `message_generators` is empty.
    pub fn new(message_generators: Vec<G>, blinding_generator: G) -> Self {
        assert!(!message_generators.is_empty(), "{EMPTY_GENERATORS_MSG}");
        Self {
            message_generators,
            blinding_generator,
        }
    }
}

impl<'de, G: JoltGroup> Deserialize<'de> for PedersenSetup<G> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(bound = "")]
        struct Raw<G: JoltGroup> {
            message_generators: Vec<G>,
            blinding_generator: G,
        }
        let raw = Raw::<G>::deserialize(deserializer)?;
        if raw.message_generators.is_empty() {
            return Err(serde::de::Error::custom(EMPTY_GENERATORS_MSG));
        }
        Ok(Self {
            message_generators: raw.message_generators,
            blinding_generator: raw.blinding_generator,
        })
    }
}

impl<G: JoltGroup> Commitment for Pedersen<G> {
    type Output = G;
}

impl<G: JoltGroup> VectorCommitment for Pedersen<G> {
    type Field = G::ScalarField;
    type Setup = PedersenSetup<G>;

    #[inline]
    fn capacity(setup: &Self::Setup) -> usize {
        setup.message_generators.len()
    }

    /// Computes `C = Σᵢ values[i] · message_generators[i] + blinding · blinding_generator`.
    ///
    /// Short inputs commit over a prefix of the generators, which is equivalent
    /// to zero-padding: `commit(setup, [a], r) == commit(setup, [a, 0], r)`.
    /// This matters for binding: Pedersen only binds inputs of a fixed length.
    /// Callers that accept variable-length inputs must pin the length
    /// independently (e.g., append it to the Fiat-Shamir transcript) to
    /// avoid accepting two different-length openings of the same commitment.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() > Self::capacity(setup)`.
    #[inline]
    fn commit(setup: &Self::Setup, values: &[G::ScalarField], blinding: &G::ScalarField) -> G {
        assert!(
            values.len() <= setup.message_generators.len(),
            "values length ({}) exceeds generator count ({})",
            values.len(),
            setup.message_generators.len(),
        );
        let (generators, _) = setup.message_generators.split_at(values.len());
        let msg = G::msm(generators, values);
        let blind = setup.blinding_generator.scalar_mul(blinding);
        msg + blind
    }

    fn verify(
        setup: &Self::Setup,
        commitment: &G,
        values: &[G::ScalarField],
        blinding: &G::ScalarField,
    ) -> bool {
        *commitment == Self::commit(setup, values, blinding)
    }
}
