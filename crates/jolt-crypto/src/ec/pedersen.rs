use std::marker::PhantomData;

#[cfg(feature = "bn254")]
use jolt_field::Fr;
use jolt_field::JoltField;
use serde::{Deserialize, Serialize};

use super::group::{GroupScalarField, JoltGroup};
use crate::commitment::{Commitment, VectorCommitment};

const EMPTY_GENERATORS_MSG: &str = "Pedersen setup requires at least one message generator";

/// Pedersen vector commitment scheme over any `JoltGroup` with BN254 `Fr`
/// scalars.
///
/// Commitment: `C = Σᵢ values[i] * message_generators[i] + blinding * blinding_generator`
///
/// This provides a blanket `VectorCommitment` implementation for any group
/// that implements `JoltGroup`, so concrete backends inherit Pedersen
/// commitments. Use [`TypedPedersen`] to pick another scalar field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Pedersen<G: JoltGroup> {
    _marker: PhantomData<G>,
}

/// Pedersen vector commitment scheme over `G` with scalars in `G`'s own
/// scalar field `F`, the same commitment as [`Pedersen`] for any curve (e.g.
/// `TypedPedersen<Bls12381G1, Bls12381Fr>`).
///
/// The bound `G: GroupScalarField<ScalarField = F>` rejects a mismatched pair
/// at compile time: scalars from a smaller field would wrap at the wrong
/// modulus and break the commitment's linearity.
#[cfg_attr(
    all(feature = "bn254", feature = "bls12-381"),
    doc = r"
```
use jolt_crypto::{Bls12381G1, TypedPedersen};
let _ = core::marker::PhantomData::<TypedPedersen<Bls12381G1, jolt_field::Bls12381Fr>>;
```

```compile_fail,E0271
use jolt_crypto::{Bls12381G1, TypedPedersen};
let _ = core::marker::PhantomData::<TypedPedersen<Bls12381G1, jolt_field::Fr>>;
```
"
)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct TypedPedersen<G: GroupScalarField<ScalarField = F>, F: JoltField> {
    _marker: PhantomData<(G, F)>,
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

fn pedersen_capacity<G: JoltGroup>(setup: &PedersenSetup<G>) -> usize {
    setup.message_generators.len()
}

fn pedersen_commit<G: JoltGroup, F: JoltField>(
    setup: &PedersenSetup<G>,
    values: &[F],
    blinding: &F,
) -> G {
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

fn pedersen_verify<G: JoltGroup, F: JoltField>(
    setup: &PedersenSetup<G>,
    commitment: &G,
    values: &[F],
    blinding: &F,
) -> bool {
    *commitment == pedersen_commit(setup, values, blinding)
}

impl<G: GroupScalarField<ScalarField = F>, F: JoltField> Commitment for TypedPedersen<G, F> {
    type Output = G;
}

impl<G: GroupScalarField<ScalarField = F>, F: JoltField> VectorCommitment for TypedPedersen<G, F> {
    type Field = F;
    type Setup = PedersenSetup<G>;

    #[inline]
    fn capacity(setup: &Self::Setup) -> usize {
        pedersen_capacity(setup)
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
    fn commit(setup: &Self::Setup, values: &[F], blinding: &F) -> G {
        pedersen_commit(setup, values, blinding)
    }

    fn verify(setup: &Self::Setup, commitment: &G, values: &[F], blinding: &F) -> bool {
        pedersen_verify(setup, commitment, values, blinding)
    }
}

impl<G: JoltGroup> Commitment for Pedersen<G> {
    type Output = G;
}

#[cfg(feature = "bn254")]
impl<G: JoltGroup> VectorCommitment for Pedersen<G> {
    type Field = Fr;
    type Setup = PedersenSetup<G>;

    #[inline]
    fn capacity(setup: &Self::Setup) -> usize {
        pedersen_capacity(setup)
    }

    /// Same as [`TypedPedersen::commit`] with `F = Fr`.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() > Self::capacity(setup)`.
    #[inline]
    fn commit(setup: &Self::Setup, values: &[Fr], blinding: &Fr) -> G {
        pedersen_commit(setup, values, blinding)
    }

    fn verify(setup: &Self::Setup, commitment: &G, values: &[Fr], blinding: &Fr) -> bool {
        pedersen_verify(setup, commitment, values, blinding)
    }
}
