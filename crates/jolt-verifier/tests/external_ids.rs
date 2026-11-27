use core::marker::PhantomData;
use jolt_claims::protocols::composed::{ComposedOpeningId, ExternalId};
use jolt_claims::protocols::field_inline::{
    FieldInlineChallengeId, FieldInlineDerivedId, FieldRegistersClaimReductionChallenge,
    FieldRegistersClaimReductionPublic,
};
use jolt_claims::protocols::jolt::geometry::spartan::{
    lookup_output_product, SpartanProductDimensions,
};
use jolt_claims::protocols::jolt::{
    JoltChallengeId, JoltDerivedId, JoltOpeningId, JoltRelationId, RamValCheckChallenge,
    RamValCheckPublic, TraceDimensions,
};
use jolt_claims::{
    challenge, constant, derived, opening, Expr, InputClaims, MissingOpeningValue, NoChallenges,
    OutputClaims, SumcheckChallenges, SymbolicSumcheck,
};
use jolt_field::{Fr, JoltField, Ring};
use jolt_verifier::stages::ids::{VerifierChallengeId, VerifierDerivedId};
use jolt_verifier::stages::relations::{resolve_member_opening, ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::stages::stage2::outputs::{
    InstructionClaimReduction, InstructionClaimReductionOutputClaims, ProductRemainder,
    ProductRemainderOutputClaims,
};
use jolt_verifier::VerifierError;
use serde::{Deserialize, Serialize};

const FAMILY: &str = "example";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RelationId {
    External,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VirtualPolynomial {
    Value,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PolynomialId {
    Virtual(VirtualPolynomial),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct OpeningId {
    polynomial: PolynomialId,
    relation: RelationId,
}

const OPENING: OpeningId = OpeningId {
    polynomial: PolynomialId::Virtual(VirtualPolynomial::Value),
    relation: RelationId::External,
};
const LOCAL_OPENING: OpeningId = OpeningId {
    polynomial: PolynomialId::Virtual(VirtualPolynomial::Local),
    relation: RelationId::External,
};
const LOCAL_ID: ComposedOpeningId = ComposedOpeningId::External(ExternalId {
    family: FAMILY,
    index: 0,
});

impl From<OpeningId> for ComposedOpeningId {
    fn from(id: OpeningId) -> Self {
        match id.polynomial {
            PolynomialId::Virtual(VirtualPolynomial::Value) => lookup_output_product().into(),
            PolynomialId::Virtual(VirtualPolynomial::Local) => LOCAL_ID,
        }
    }
}

impl TryFrom<ComposedOpeningId> for OpeningId {
    type Error = ComposedOpeningId;

    fn try_from(id: ComposedOpeningId) -> Result<Self, Self::Error> {
        if id == LOCAL_ID {
            Ok(LOCAL_OPENING)
        } else {
            Ok(OPENING)
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(ids = self)]
struct ExternalInputs<C> {
    #[opening(Value, from = External)]
    value: Option<C>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, OutputClaims)]
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
#[protocol(ids = self)]
#[relation(External)]
struct ExternalOutputs<C> {
    #[opening(Value)]
    value: C,
    #[opening(Local)]
    local: C,
}

#[derive(Clone)]
struct ExternalSymbolic;

impl SymbolicSumcheck for ExternalSymbolic {
    type RelationId = RelationId;
    type OpeningId = OpeningId;
    type DerivedId = JoltDerivedId;
    type ChallengeId = JoltChallengeId;
    type Shape = ();
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = ExternalInputs<C>;
    type Outputs<C> = ExternalOutputs<C>;

    fn new((): ()) -> Self {
        Self
    }

    fn id() -> RelationId {
        RelationId::External
    }

    fn rounds(&self) -> usize {
        1
    }

    fn degree(&self) -> usize {
        1
    }

    fn input_expression<F: Ring>(&self) -> Expr<F, OpeningId, JoltDerivedId, JoltChallengeId> {
        constant(F::from_u64(0))
    }

    fn output_expression<F: Ring>(&self) -> Expr<F, OpeningId, JoltDerivedId, JoltChallengeId> {
        opening(OPENING) + opening(LOCAL_OPENING)
    }
}

#[derive(Clone)]
struct External<F>(ExternalSymbolic, PhantomData<F>);

impl<F: JoltField> ConcreteSumcheck<F> for External<F> {
    type Symbolic = ExternalSymbolic;

    const EXTERNAL_ID_FAMILY: Option<&'static str> = Some(FAMILY);

    fn symbolic(&self) -> &Self::Symbolic {
        &self.0
    }

    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        _: &ExternalInputs<Vec<F>>,
    ) -> Result<ExternalOutputs<Vec<F>>, VerifierError> {
        Ok(ExternalOutputs {
            value: sumcheck_point.to_vec(),
            local: sumcheck_point.to_vec(),
        })
    }
}

#[derive(SumcheckBatch)]
struct MixedSumchecks<F: JoltField> {
    external: External<F>,
    product_remainder: ProductRemainder<F>,
    instruction_claim_reduction: InstructionClaimReduction<F>,
}

#[test]
fn external_member_cannot_shadow_a_builtin_opening() {
    let fr = Fr::from_u64;
    let batch = MixedSumchecks {
        external: External(ExternalSymbolic, PhantomData),
        product_remainder: ProductRemainder::new(
            SpartanProductDimensions::new(4),
            fr(1),
            fr(2),
            Vec::new(),
        ),
        instruction_claim_reduction: InstructionClaimReduction::new(
            TraceDimensions::new(4),
            Vec::new(),
        ),
    };
    let product = ProductRemainderOutputClaims {
        left_instruction_input: fr(4),
        right_instruction_input: fr(5),
        is_noop: fr(6),
        write_lookup_output_to_rd: fr(7),
        lookup_output: fr(8),
        branch_flag: fr(9),
        next_is_noop: fr(10),
        virtual_instruction: fr(11),
    };
    #[cfg(feature = "field-inline")]
    let product = product.into();
    let claims = MixedOutputClaims {
        external: ExternalOutputs {
            value: fr(99),
            local: fr(98),
        },
        product_remainder: product,
        instruction_claim_reduction: InstructionClaimReductionOutputClaims {
            lookup_output: fr(8),
            left_lookup_operand: fr(12),
            right_lookup_operand: fr(13),
            left_instruction_input: fr(4),
            right_instruction_input: fr(5),
        },
    };

    assert!(batch.validate_aliases(&claims).is_ok());
    let foreign = ComposedOpeningId::External(ExternalId {
        family: "other",
        index: 0,
    });
    assert_eq!(
        resolve_member_opening::<Fr, External<Fr>>(&claims.external, &foreign),
        None
    );
    assert_eq!(
        resolve_member_opening::<Fr, External<Fr>>(&claims.external, &LOCAL_ID),
        Some(fr(98))
    );
    assert!(matches!(
        batch.validate_output_claims(&claims),
        Err(VerifierError::StageClaimSumcheckFailed { stage, .. })
            if stage == format!("{:?}", batch.external.id())
    ));
}

const JOLT_DERIVED: VerifierDerivedId =
    VerifierDerivedId::Jolt(JoltDerivedId::RamValCheck(RamValCheckPublic::InitEval));
const JOLT_CHALLENGE: VerifierChallengeId =
    VerifierChallengeId::Jolt(JoltChallengeId::RamValCheck(RamValCheckChallenge::Gamma));
const FIELD_INLINE_DERIVED: VerifierDerivedId =
    VerifierDerivedId::FieldInline(FieldInlineDerivedId::FieldRegistersClaimReduction(
        FieldRegistersClaimReductionPublic::EqSpartan,
    ));
const FIELD_INLINE_CHALLENGE: VerifierChallengeId =
    VerifierChallengeId::FieldInline(FieldInlineChallengeId::FieldRegistersClaimReduction(
        FieldRegistersClaimReductionChallenge::Gamma,
    ));

struct NoOpenings;

impl InputClaims<Fr> for NoOpenings {
    fn canonical_order(&self) -> Vec<JoltOpeningId> {
        Vec::new()
    }

    fn resolve_input(&self, _: &JoltOpeningId) -> Option<Fr> {
        None
    }
}

impl OutputClaims<Fr> for NoOpenings {
    fn canonical_order(&self) -> Vec<JoltOpeningId> {
        Vec::new()
    }

    fn resolve_output(&self, _: &JoltOpeningId) -> Option<Fr> {
        None
    }

    fn from_opening_values(
        _: impl FnMut(&JoltOpeningId) -> Option<Fr>,
    ) -> Result<Self, MissingOpeningValue<JoltOpeningId>> {
        Ok(Self)
    }
}

type ChallengeId = VerifierChallengeId;

#[derive(SumcheckChallenges)]
#[protocol(ids = self)]
struct CompositeChallenges<F> {
    #[challenge(JOLT_CHALLENGE)]
    jolt: F,
    #[challenge(FIELD_INLINE_CHALLENGE)]
    field_inline: F,
}

#[derive(Clone)]
struct CompositeRelation;

impl SymbolicSumcheck for CompositeRelation {
    type RelationId = JoltRelationId;
    type OpeningId = JoltOpeningId;
    type DerivedId = VerifierDerivedId;
    type ChallengeId = VerifierChallengeId;
    type Shape = ();
    type Challenges<F> = CompositeChallenges<F>;
    type Inputs<C> = NoOpenings;
    type Outputs<C> = NoOpenings;

    fn new((): ()) -> Self {
        Self
    }

    fn id() -> JoltRelationId {
        JoltRelationId::RamValCheck
    }

    fn rounds(&self) -> usize {
        1
    }

    fn degree(&self) -> usize {
        1
    }

    fn input_expression<F: Ring>(
        &self,
    ) -> Expr<F, JoltOpeningId, VerifierDerivedId, VerifierChallengeId> {
        derived(JOLT_DERIVED) * challenge(JOLT_CHALLENGE)
            + derived(FIELD_INLINE_DERIVED) * challenge(FIELD_INLINE_CHALLENGE)
    }

    fn output_expression<F: Ring>(
        &self,
    ) -> Expr<F, JoltOpeningId, VerifierDerivedId, VerifierChallengeId> {
        constant(F::from_u64(0))
    }
}

impl ConcreteSumcheck<Fr> for CompositeRelation {
    type Symbolic = Self;

    fn symbolic(&self) -> &Self::Symbolic {
        self
    }

    fn derive_opening_points(&self, _: &[Fr], _: &NoOpenings) -> Result<NoOpenings, VerifierError> {
        Ok(NoOpenings)
    }

    fn derive_input_term(
        &self,
        id: &VerifierDerivedId,
        _: &CompositeChallenges<Fr>,
    ) -> Result<Fr, VerifierError> {
        match *id {
            JOLT_DERIVED => Ok(Fr::from_u64(2)),
            FIELD_INLINE_DERIVED => Ok(Fr::from_u64(5)),
            _ => Err(VerifierError::MissingStageClaimDerived { id: *id }),
        }
    }
}

#[test]
fn composite_ids_resolve_builtin_terms_in_input_expression() {
    let challenges = CompositeChallenges {
        jolt: Fr::from_u64(3),
        field_inline: Fr::from_u64(7),
    };
    assert!(matches!(
        CompositeRelation.input_claim(&NoOpenings, &challenges),
        Ok(value) if value == Fr::from_u64(41)
    ));
}
