//! Identifiers for defining expressions and openings in the Jolt relation family.

use derive_more::From;
use jolt_openings::CommitmentGroupRole;
use jolt_riscv::{CircuitFlags, InstructionFlags};
use serde::{Deserialize, Serialize};

use crate::expr::{Expr, FactoredExpr};

/// An expression that uses Jolt identifiers for openings and scalar values.
pub type JoltExpr<F> = Expr<F, JoltOpeningId, JoltDerivedId, JoltChallengeId>;
pub type JoltFactoredExpr<F> = FactoredExpr<F, JoltOpeningId, JoltDerivedId, JoltChallengeId>;

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum JoltRelationId {
    SpartanOuter,
    SpartanProductVirtualization,
    SpartanShift,
    InstructionClaimReduction,
    InstructionInputVirtualization,
    InstructionReadRaf,
    InstructionRaVirtualization,
    RamReadWriteChecking,
    RamRafEvaluation,
    RamOutputCheck,
    RamValCheck,
    RamRaClaimReduction,
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved12(RetiredIdentifier),
    RamRaVirtualization,
    RegistersClaimReduction,
    RegistersReadWriteChecking,
    RegistersValEvaluation,
    BytecodeReadRaf,
    Booleanity,
    AdviceClaimReductionCyclePhase,
    AdviceClaimReduction,
    BytecodeClaimReductionCyclePhase,
    BytecodeClaimReduction,
    ProgramImageClaimReductionCyclePhase,
    ProgramImageClaimReduction,
    IncClaimReduction,
    HammingWeightClaimReduction,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamReadWriteChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamReadWritePublic {
    EqCycle,
    /// Cycle equality times the write-protected-word mask C.
    WriteProtectedEqCycle,
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved2(RetiredIdentifier),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamValCheckChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamValCheckPublic {
    LtCyclePlusGamma,
    /// `Val_init(r_address)`'s public portion — the part of the initial RAM
    /// evaluation not carried by committed advice / program-image openings.
    InitEval,
    /// The negated block selector (`-selector`) weighting one committed advice
    /// contribution (`untrusted`/`trusted`) in the `Val_init` decomposition.
    InitSelector(JoltAdviceKind),
    /// The negated selector (`-1`) weighting the committed program-image
    /// contribution in the `Val_init` decomposition (committed program mode).
    InitSelectorProgramImage,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamRaClaimReductionChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamRaVirtualizationPublic {
    EqCycle,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamRafEvaluationPublic {
    UnmapAddress,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamOutputCheckPublic {
    EqAddress,
    IoMask,
    ValIo,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RamRaClaimReductionPublic {
    EqCycleRaf,
    EqCycleReadWrite,
    EqCycleValCheck,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BooleanityChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BooleanityPublic {
    EqAddressCycle,
    /// The batching weight γ^exponent, shared by the two terms of one opening.
    GammaPow {
        exponent: usize,
    },
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IncClaimReductionChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IncClaimReductionPublic {
    EqRamReadWrite,
    EqRamValCheck,
    EqRegistersReadWrite,
    EqRegistersValEvaluation,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HammingWeightClaimReductionChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HammingWeightClaimReductionPublic {
    EqBooleanity,
    /// Akita path: `eq(r_booleanity_address, 0)` — the digit-zero baseline
    /// weight of a Booleanity leg (`specs/digit-zero-virtualization.md`).
    EqBooleanityAtDigitZero,
    EqVirtualization(usize),
    /// Akita path: `eq(r_virtualization_address_i, 0)` — the digit-zero
    /// baseline weight of a virtualization leg.
    EqVirtualizationAtDigitZero(usize),
    /// Reserved ordinal for the retired balanced-increment representation.
    ReservedBalancedIncValueAtAddress,
    /// `gamma^k` for `k >= 2` as one derived leaf: the batching coefficient of
    /// the k-th leg.
    GammaPow(usize),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BytecodeReadRafChallenge {
    Gamma,
    Stage1Gamma,
    Stage2Gamma,
    Stage3Gamma,
    Stage4Gamma,
    Stage5Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BytecodeReadRafPublic {
    StageValue(usize),
    /// Committed program mode: `eq(stage_cycle_point_s, r_cycle)` factor
    /// multiplying the staged `BytecodeValClaim(s)` opening. In full mode this
    /// factor is folded into `StageValue(s)` instead.
    StageCycleEq(usize),
    SpartanOuterRaf,
    SpartanShiftRaf,
    Entry,
    /// `challenge^exponent` for an exponent of at least two, as one derived
    /// leaf (see `geometry::bytecode::challenge_pow_expr`).
    ChallengePow {
        challenge: BytecodeReadRafChallenge,
        exponent: usize,
    },
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
pub enum JoltAdviceKind {
    Trusted,
    Untrusted,
}

impl JoltAdviceKind {
    /// Sets the canonical group order and transcript label for this advice kind.
    pub const fn group_role(self) -> CommitmentGroupRole {
        match self {
            Self::Untrusted => CommitmentGroupRole::new(0, b"untrusted_advice", "untrusted-advice"),
            Self::Trusted => CommitmentGroupRole::new(1, b"trusted_advice", "trusted-advice"),
        }
    }
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AdviceClaimReductionPublic {
    FinalScale(JoltAdviceKind),
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BytecodeClaimReductionChallenge {
    Eta,
}

/// Uninhabited payload preserving retired identifier slots in the wire format.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RetiredIdentifier {}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BytecodeClaimReductionPublic {
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved0(RetiredIdentifier),
    OutputWeight,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgramImageClaimReductionPublic {
    FinalScale,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SpartanShiftChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SpartanShiftPublic {
    EqPlusOneOuter,
    EqPlusOneProduct,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SpartanProductVirtualizationPublic {
    UniskipLagrangeWeight(usize),
    LagrangeWeight(usize),
    TauKernel,
    /// The statement's panic bit, read by product lane 3's input claim.
    ClaimedPanic,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SpartanOuterPublic {
    /// `LK(τ_high, r₀) · eq(τ_low, ·)` — the uni-skip kernel times the cycle eq.
    TauKernel,
    /// The `Az` linear-form weight of R1CS input column `i` (linear in the
    /// stream variable).
    AzWeight(usize),
    /// The `Bz` linear-form weight of R1CS input column `i`.
    BzWeight(usize),
    /// The `Az` linear form's public-column contribution.
    AzConstant,
    /// The `Bz` linear form's public-column contribution.
    BzConstant,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegistersReadWriteChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegistersReadWritePublic {
    EqCycle,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegistersValEvaluationPublic {
    LtCycle,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegistersClaimReductionChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegistersClaimReductionPublic {
    EqSpartan,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionClaimReductionChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionClaimReductionPublic {
    EqSpartan,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionInputChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionInputPublic {
    EqProduct,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionReadRafChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionReadRafPublic {
    EqTableValue(usize),
    EqRafConstant,
    EqRafFlag,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionRaVirtualizationChallenge {
    Gamma,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InstructionRaVirtualizationPublic {
    EqCycle,
}

#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From,
)]
pub enum JoltChallengeId {
    RamReadWrite(RamReadWriteChallenge),
    RamValCheck(RamValCheckChallenge),
    RamRaClaimReduction(RamRaClaimReductionChallenge),
    Booleanity(BooleanityChallenge),
    IncClaimReduction(IncClaimReductionChallenge),
    HammingWeightClaimReduction(HammingWeightClaimReductionChallenge),
    BytecodeReadRaf(BytecodeReadRafChallenge),
    BytecodeClaimReduction(BytecodeClaimReductionChallenge),
    SpartanShift(SpartanShiftChallenge),
    RegistersReadWrite(RegistersReadWriteChallenge),
    RegistersClaimReduction(RegistersClaimReductionChallenge),
    InstructionClaimReduction(InstructionClaimReductionChallenge),
    InstructionInput(InstructionInputChallenge),
    InstructionReadRaf(InstructionReadRafChallenge),
    InstructionRaVirtualization(InstructionRaVirtualizationChallenge),
}

/// Lattice layouts supply an explicit canonical identifier order; `Ord` is
/// used only for keyed lookup and does not assign physical slots.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum JoltCommittedPolynomial {
    RdInc,
    RamInc,
    InstructionRa(usize),
    BytecodeRa(usize),
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved4(RetiredIdentifier),
    RamRa(usize),
    TrustedAdvice,
    UntrustedAdvice,
    ProgramImageInit,
    // Reserved codec slots; uninhabited and rejected during deserialization.
    Reserved9(RetiredIdentifier),
    Reserved10(RetiredIdentifier),
    ProgramBytecode,
}

#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub enum JoltVirtualPolynomial {
    PC,
    UnexpandedPC,
    NextPC,
    NextUnexpandedPC,
    NextIsNoop,
    NextIsVirtual,
    NextIsFirstInSequence,
    LeftLookupOperand,
    RightLookupOperand,
    LeftInstructionInput,
    RightInstructionInput,
    Product,
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved12(RetiredIdentifier),
    ShouldBranch,
    Rd,
    Imm,
    Rs1Value,
    Rs2Value,
    RdWriteValue,
    Rs1Ra,
    Rs2Ra,
    RdWa,
    LookupOutput,
    InstructionRaf,
    InstructionRafFlag,
    InstructionRa(usize),
    RegistersVal,
    RamAddress,
    RamRa,
    RamReadValue,
    RamWriteValue,
    RamVal,
    RamValInit,
    RamValFinal,
    // Reserved codec slot; uninhabited and rejected during deserialization.
    Reserved34(RetiredIdentifier),
    UnivariateSkip,
    OpFlags(CircuitFlags),
    InstructionFlags(InstructionFlags),
    LookupTableFlag(usize),
    BytecodeValClaim(usize),
    BytecodeReadRafAddrClaim,
    BooleanityAddrClaim,
    BytecodeClaimReductionIntermediate,
    ProgramImageInitContributionRw,
    // Lattice-mode: the gamma-batched RamInc/RdInc stream (its destination
    // selector is the existing `OpFlags(Store)`; its unsigned shift is a
    // constant folded into the chunk reconstruction). Appended for codec
    // stability.
    FusedInc,
}

#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From,
)]
pub enum JoltPolynomialId {
    Committed(JoltCommittedPolynomial),
    Virtual(JoltVirtualPolynomial),
}

// Word-aligned so that the verifier's many id moves and comparisons are word
// operations rather than byte-granular ones, which a zkVM guest pays several
// trace rows per byte for.
#[derive(Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(align(8))]
pub enum JoltOpeningId {
    Polynomial {
        polynomial: JoltPolynomialId,
        relation: JoltRelationId,
    },
    UntrustedAdvice {
        relation: JoltRelationId,
    },
    TrustedAdvice {
        relation: JoltRelationId,
    },
}

impl JoltOpeningId {
    /// The polynomial this opening refers to; advice openings resolve to
    /// their committed advice polynomials.
    pub const fn polynomial_id(self) -> JoltPolynomialId {
        match self {
            Self::Polynomial { polynomial, .. } => polynomial,
            Self::TrustedAdvice { .. } => {
                JoltPolynomialId::Committed(JoltCommittedPolynomial::TrustedAdvice)
            }
            Self::UntrustedAdvice { .. } => {
                JoltPolynomialId::Committed(JoltCommittedPolynomial::UntrustedAdvice)
            }
        }
    }

    /// Names a polynomial opening produced by the given relation.
    pub fn polynomial(polynomial: impl Into<JoltPolynomialId>, relation: JoltRelationId) -> Self {
        Self::Polynomial {
            polynomial: polynomial.into(),
            relation,
        }
    }

    /// Names a relation opening whose value is checked against a commitment.
    pub fn committed(polynomial: JoltCommittedPolynomial, relation: JoltRelationId) -> Self {
        Self::polynomial(polynomial, relation)
    }

    /// Names a relation opening whose value is checked by the protocol.
    pub fn virtual_polynomial(polynomial: JoltVirtualPolynomial, relation: JoltRelationId) -> Self {
        Self::polynomial(polynomial, relation)
    }

    /// Names the untrusted advice opening produced by the given relation.
    pub fn untrusted_advice(relation: JoltRelationId) -> Self {
        Self::UntrustedAdvice { relation }
    }

    /// Names the trusted advice opening produced by the given relation.
    pub fn trusted_advice(relation: JoltRelationId) -> Self {
        Self::TrustedAdvice { relation }
    }
}

#[derive(
    Hash, PartialEq, Eq, Copy, Clone, Debug, PartialOrd, Ord, Serialize, Deserialize, From,
)]
pub enum JoltDerivedId {
    RamReadWrite(RamReadWritePublic),
    RamValCheck(RamValCheckPublic),
    RamRafEvaluation(RamRafEvaluationPublic),
    RamOutputCheck(RamOutputCheckPublic),
    RamRaClaimReduction(RamRaClaimReductionPublic),
    RamRaVirtualization(RamRaVirtualizationPublic),
    // Reserved codec slot; uninhabited and rejected during deserialization.
    #[from(skip)]
    Reserved6(RetiredIdentifier),
    Booleanity(BooleanityPublic),
    IncClaimReduction(IncClaimReductionPublic),
    HammingWeightClaimReduction(HammingWeightClaimReductionPublic),
    BytecodeReadRaf(BytecodeReadRafPublic),
    AdviceClaimReduction(AdviceClaimReductionPublic),
    BytecodeClaimReduction(BytecodeClaimReductionPublic),
    ProgramImageClaimReduction(ProgramImageClaimReductionPublic),
    SpartanShift(SpartanShiftPublic),
    SpartanProductVirtualization(SpartanProductVirtualizationPublic),
    SpartanOuter(SpartanOuterPublic),
    RegistersReadWrite(RegistersReadWritePublic),
    RegistersValEvaluation(RegistersValEvaluationPublic),
    RegistersClaimReduction(RegistersClaimReductionPublic),
    InstructionClaimReduction(InstructionClaimReductionPublic),
    InstructionInput(InstructionInputPublic),
    InstructionReadRaf(InstructionReadRafPublic),
    InstructionRaVirtualization(InstructionRaVirtualizationPublic),
    /// Derived id for relation tests. This variant stays last to preserve wire tags.
    #[cfg(any(test, feature = "test-utils"))]
    Test,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "wire regression tests fail loudly")]
mod tests {
    use super::*;

    #[test]
    fn advice_group_roles_fix_order_and_transcript_tags() {
        let untrusted = JoltAdviceKind::Untrusted.group_role();
        let trusted = JoltAdviceKind::Trusted.group_role();

        assert!(untrusted.order() < trusted.order());
        assert_eq!(untrusted.transcript_label(), b"untrusted_advice");
        assert_eq!(trusted.transcript_label(), b"trusted_advice");
    }

    #[test]
    fn retired_identifiers_are_rejected_without_shifting_live_tags() {
        let config = bincode::config::standard();
        for (id, tag) in [
            (JoltCommittedPolynomial::RamRa(3), vec![5, 3]),
            (JoltCommittedPolynomial::ProgramImageInit, vec![8]),
            (JoltCommittedPolynomial::ProgramBytecode, vec![11]),
        ] {
            assert_eq!(bincode::serde::encode_to_vec(id, config).unwrap(), tag);
            let (decoded, consumed) =
                bincode::serde::decode_from_slice::<JoltCommittedPolynomial, _>(&tag, config)
                    .unwrap();
            assert_eq!(decoded, id);
            assert_eq!(consumed, tag.len());
        }
        assert!(
            bincode::serde::decode_from_slice::<JoltCommittedPolynomial, _>(&[4, 0], config)
                .is_err()
        );
        assert_eq!(
            bincode::serde::encode_to_vec(BytecodeClaimReductionPublic::OutputWeight, config)
                .unwrap(),
            vec![1]
        );
        assert!(
            bincode::serde::decode_from_slice::<BytecodeClaimReductionPublic, _>(&[0, 0], config)
                .is_err()
        );
        for (id, tag) in [
            (RamReadWritePublic::EqCycle, vec![0]),
            (RamReadWritePublic::WriteProtectedEqCycle, vec![1]),
        ] {
            assert_eq!(bincode::serde::encode_to_vec(id, config).unwrap(), tag);
        }
        assert_eq!(
            bincode::serde::encode_to_vec(
                JoltDerivedId::RamReadWrite(RamReadWritePublic::WriteProtectedEqCycle),
                config
            )
            .unwrap(),
            vec![0, 1]
        );
        assert!(
            bincode::serde::decode_from_slice::<RamReadWritePublic, _>(&[2, 0], config).is_err()
        );
        for (id, tag) in [
            (JoltRelationId::RamRaVirtualization, vec![13]),
            (JoltRelationId::HammingWeightClaimReduction, vec![26]),
        ] {
            assert_eq!(bincode::serde::encode_to_vec(id, config).unwrap(), tag);
            let (decoded, consumed) =
                bincode::serde::decode_from_slice::<JoltRelationId, _>(&tag, config).unwrap();
            assert_eq!(decoded, id);
            assert_eq!(consumed, tag.len());
        }
        assert!(bincode::serde::decode_from_slice::<JoltRelationId, _>(&[12, 0], config).is_err());
        assert_eq!(
            bincode::serde::encode_to_vec(JoltVirtualPolynomial::UnivariateSkip, config).unwrap(),
            vec![35]
        );
        assert!(
            bincode::serde::decode_from_slice::<JoltVirtualPolynomial, _>(&[34, 0], config)
                .is_err()
        );
        for (id, tag) in [
            (JoltVirtualPolynomial::ShouldBranch, vec![13]),
            (JoltVirtualPolynomial::Rd, vec![14]),
        ] {
            assert_eq!(bincode::serde::encode_to_vec(id, config).unwrap(), tag);
        }
        assert!(
            bincode::serde::decode_from_slice::<JoltVirtualPolynomial, _>(&[12, 0], config)
                .is_err()
        );
        for (id, tag) in [
            (SpartanProductVirtualizationPublic::TauKernel, vec![2]),
            (SpartanProductVirtualizationPublic::ClaimedPanic, vec![3]),
        ] {
            assert_eq!(bincode::serde::encode_to_vec(id, config).unwrap(), tag);
        }
        assert_eq!(
            bincode::serde::encode_to_vec(
                JoltDerivedId::Booleanity(BooleanityPublic::EqAddressCycle),
                config
            )
            .unwrap(),
            vec![7, 0]
        );
        assert!(bincode::serde::decode_from_slice::<JoltDerivedId, _>(&[6, 0], config).is_err());
    }
}
