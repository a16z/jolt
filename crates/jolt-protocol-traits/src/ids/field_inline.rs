//! Identifiers for defining expressions and openings in the field-inline relation family.

use derive_more::{From, TryInto};
use serde::{Deserialize, Serialize};

use crate::expr::Expr;

/// An expression that uses field-inline identifiers for openings and scalar values.
pub type FieldInlineExpr<F> =
    Expr<F, FieldInlineOpeningId, FieldInlineDerivedId, FieldInlineChallengeId>;

/// Identifies the field-inline relation that produces an opening.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldInlineRelationId {
    FieldRegistersSpartanOuter,
    FieldRegistersClaimReduction,
    FieldRegistersProduct,
    FieldRegistersReadWriteChecking,
    FieldRegistersValEvaluation,
    FieldRegistersIncClaimReduction,
}

/// Names challenges used to fold field register claims for reduction.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersClaimReductionChallenge {
    Gamma,
}

/// Names derived weights used to reduce field register claims.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersClaimReductionPublic {
    EqSpartan,
}

/// Names challenges that batch field register read and write claims.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersReadWriteChallenge {
    Gamma,
}

/// Names the cycle weight for the field register read and write expression.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersReadWritePublic {
    EqCycle,
}

/// Names the cycle comparison used to evaluate field register values.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersValEvaluationPublic {
    LtCycle,
}

/// Names challenges used to batch field register increment claims.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersIncClaimReductionChallenge {
    Gamma,
}

/// Identifies transcript challenges in field-inline symbolic expressions.
#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From,
)]
pub enum FieldInlineChallengeId {
    FieldRegistersClaimReduction(FieldRegistersClaimReductionChallenge),
    FieldRegistersReadWrite(FieldRegistersReadWriteChallenge),
    FieldRegistersIncClaimReduction(FieldRegistersIncClaimReductionChallenge),
}

/// Identifies field-inline polynomials checked against commitments.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldInlineCommittedPolynomial {
    FieldRdInc,
}

impl FieldInlineCommittedPolynomial {
    /// All field-inline committed polynomials in proof-payload order.
    pub const ALL: [Self; 1] = [Self::FieldRdInc];
}

/// Identifies field-inline polynomials whose claims are checked by relations.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldInlineVirtualPolynomial {
    FieldRs1Value,
    FieldRs2Value,
    FieldRdValue,
    FieldProduct,
    FieldInvProduct,
    FieldRs1Ra,
    FieldRs2Ra,
    FieldRdWa,
    FieldRegistersVal,
}

/// Distinguishes committed and virtual polynomials when naming a field-inline opening.
#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From,
)]
pub enum FieldInlinePolynomialId {
    Committed(FieldInlineCommittedPolynomial),
    Virtual(FieldInlineVirtualPolynomial),
}

/// Identifies a field-inline polynomial opening at a relation.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldInlineOpeningId {
    Polynomial {
        polynomial: FieldInlinePolynomialId,
        relation: FieldInlineRelationId,
    },
}

impl FieldInlineOpeningId {
    /// Names a polynomial opening produced by the given relation.
    pub fn polynomial(
        polynomial: impl Into<FieldInlinePolynomialId>,
        relation: FieldInlineRelationId,
    ) -> Self {
        Self::Polynomial {
            polynomial: polynomial.into(),
            relation,
        }
    }

    /// Names a relation opening whose value is checked against a commitment.
    pub fn committed(
        polynomial: FieldInlineCommittedPolynomial,
        relation: FieldInlineRelationId,
    ) -> Self {
        Self::polynomial(polynomial, relation)
    }

    /// Names a relation opening whose value is checked by the protocol.
    pub fn virtual_polynomial(
        polynomial: FieldInlineVirtualPolynomial,
        relation: FieldInlineRelationId,
    ) -> Self {
        Self::polynomial(polynomial, relation)
    }
}

/// Names derived weights used to reduce field register increment claims.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FieldRegistersIncClaimReductionPublic {
    EqReadWrite,
    EqValEvaluation,
}

// `TryInto` is the `From` embeddings' inverse: each relation's
// `derive_output_term` projects the family id onto its own public enum through
// the generated `TryFrom` impls instead of a hand-written destructure.
/// Identifies deterministic scalar inputs to field-inline symbolic expressions.
#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From, TryInto,
)]
pub enum FieldInlineDerivedId {
    FieldRegistersClaimReduction(FieldRegistersClaimReductionPublic),
    FieldRegistersReadWrite(FieldRegistersReadWritePublic),
    FieldRegistersValEvaluation(FieldRegistersValEvaluationPublic),
    FieldRegistersIncClaimReduction(FieldRegistersIncClaimReductionPublic),
}
