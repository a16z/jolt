//! Transcript-free claim data model: the `*Claims` resolvers.
//!
//! This is the *order + id-resolution* half of the per-relation opening-claim
//! plumbing. It is implemented by `#[derive(OutputClaims)]` /
//! `#[derive(InputClaims)]` on each relation's claim struct and makes the
//! canonical opening **order** and **count** a single-sourced consequence of a
//! struct's field declaration order, instead of the hand-written copies that
//! historically drift apart. Each relation's claim struct is generic over an
//! opening *cell* instantiated at `F` (the serialized wire value), `Vec<F>`
//! (the verifier-derived opening point), or another cell type mapped via
//! [`MapCells`]. Both derives emit the value resolver on the `F` form and the
//! point accessors on the `Vec<F>` form, and `#[derive(OutputClaims)]` also
//! emits [`MapCells`] over any cell pair.
//!
//! Transcript I/O (`append_openings`, `draw_challenges`) deliberately lives in
//! `jolt-verifier`: `jolt-claims` stays free of any `Transcript` dependency. The
//! verifier-side `append_openings` is a thin consumer of [`OutputClaims::opening_values`],
//! so it cannot disagree with the canonical order defined here.

use jolt_field::JoltField;
use thiserror::Error;

use crate::protocols::jolt::{JoltChallengeId, JoltOpeningId};

/// A `Challenges` struct could not be built from a drawn-value stream. Surfaced
/// by [`SumcheckChallenges::from_transcript_values`]; a relation that draws
/// challenges but does not override `ConcreteSumcheck::draw_challenges` (so the
/// draw-nothing default feeds it an empty stream) is the typical cause.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Error)]
pub enum ChallengeDrawError {
    /// The stream ran dry before every required (scalar) field was populated.
    #[error("challenge value stream exhausted: only {populated} of {required} required challenge field(s) populated")]
    StreamExhausted { required: usize, populated: usize },

    /// The struct holds vector challenges, so no per-field scalar stream can
    /// populate it; the relation must override `draw_challenges`.
    #[error(
        "challenge struct holds vector challenges that no per-field scalar stream can populate"
    )]
    NotStreamConstructible,
}

/// A produced opening's value could not be resolved while assembling a claims
/// struct from an id-keyed source. Surfaced by
/// [`OutputClaims::from_opening_values`] for a plain (non-`Option`) field whose
/// declared id the source cannot answer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Error)]
#[error("no value for produced opening {id:?}")]
pub struct MissingOpeningValue<O: core::fmt::Debug> {
    pub id: O,
}

/// Canonical encoders and the output-formula resolver for a relation's
/// *produced* opening-claim struct.
///
/// The implementor's field declaration order is the single definition of
/// canonical opening order: [`opening_values`](Self::opening_values) and
/// [`canonical_order`](Self::canonical_order) derive from it, so the Fiat-Shamir
/// `append_openings` (in `jolt-verifier`) that iterates `opening_values()` cannot
/// disagree.
///
/// Generic over the opening-id type `O` (defaulting to [`JoltOpeningId`]) so the
/// trait can live in the framework half and be reused by other protocol families.
pub trait OutputClaims<F: JoltField, O = JoltOpeningId> {
    /// Produced opening scalars in canonical (field-declaration) order:
    /// `opening_values()[k]` is exactly `resolve_output(canonical_order()[k])`.
    /// The default builds it from [`canonical_order`](Self::canonical_order) +
    /// [`resolve_output`](Self::resolve_output); the derive overrides it with
    /// the direct field walk, which agrees because all three come from the same
    /// fields and the ids within one `OutputClaims` struct are distinct.
    #[expect(
        clippy::expect_used,
        reason = "every canonical_order id is emitted from the same field as resolve_output, so resolution is infallible by construction"
    )]
    fn opening_values(&self) -> Vec<F> {
        self.canonical_order()
            .iter()
            .map(|id| {
                self.resolve_output(id)
                    .expect("every canonical_order id resolves via resolve_output by construction")
            })
            .collect()
    }

    /// The produced opening ids in canonical (field-declaration) order. Mirrors
    /// [`opening_values`](Self::opening_values) one-for-one: same length, and
    /// `canonical_order()[k]` is the id of `opening_values()[k]`. Takes `&self`
    /// because `Vec`/`Option` fields make the length and presence
    /// instance-dependent.
    fn canonical_order(&self) -> Vec<O>;

    /// Resolve a produced opening's value by id, for evaluating the relation's
    /// output `Expr`. Returns `None` for ids this struct does not carry (callers
    /// turn that into a `MissingOpeningClaim` error).
    fn resolve_output(&self, id: &O) -> Option<F>;

    /// Assemble this claims struct from an id-keyed value source — the inverse
    /// of [`resolve_output`](Self::resolve_output). Each field's declared
    /// opening id is resolved through `resolve` in field declaration order: a
    /// `Vec` family consumes indices `0, 1, ...` for as long as `resolve`
    /// answers, an `Option` field is present iff its id resolves, and a plain
    /// field whose id does not resolve is an error. This is how generic code
    /// (the naive reference prover foremost) builds typed claim structs
    /// without naming fields.
    fn from_opening_values(
        resolve: impl FnMut(&O) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<O>>
    where
        Self: Sized,
        O: core::fmt::Debug;
}

/// A produced-claim carrier over cell type `A`, mapped cell by cell into the
/// same claim carrier over cell type `B`.
///
/// Cells are visited in canonical (field-declaration) order, each with its
/// opening id, and the result has exactly the source's shape: every `Vec`
/// family keeps its length, every `Option` cell its presence, and every enum
/// its variant. `#[derive(OutputClaims)]` implements it; the non-derived
/// output types implement it by hand.
pub trait MapCells<A, B, O = JoltOpeningId> {
    /// The same claim carrier over cell type `B`.
    type Mapped;

    /// Map every cell through `f`, stopping at the first error.
    fn try_map_cells<E>(
        &self,
        f: &mut impl FnMut(&O, &A) -> Result<B, E>,
    ) -> Result<Self::Mapped, E>;
}

/// Support trait used by `#[derive(OutputClaims)]` to evaluate fixed opening
/// IDs for `MapCells` in an unbounded `impl` for `Carrier<()>` referenced by
/// absolute path, keeping all generated type and value names out of the
/// payload's lexical scope while preserving `Self`.
#[doc(hidden)]
pub trait __MapCellId<const INDEX: usize, O> {
    fn id() -> O;
}

/// The input-formula resolver for a relation's *consumed* opening-claim struct
/// (populated by explicit cross-stage wiring).
///
/// Generic over the opening-id type `O` (defaulting to [`JoltOpeningId`]).
pub trait InputClaims<F: JoltField, O = JoltOpeningId> {
    /// The consumed opening ids in canonical (field-declaration) order. Takes
    /// `&self` because `Vec`/`Option` fields make the length and presence
    /// instance-dependent.
    fn canonical_order(&self) -> Vec<O>;

    /// Resolve a consumed opening's value by id, for evaluating the relation's
    /// input `Expr`. Returns `None` for ids this struct does not carry.
    fn resolve_input(&self, id: &O) -> Option<F>;
}

/// The challenge resolver for a relation's drawn Fiat-Shamir challenges.
///
/// Unlike the opening-claim resolvers, challenges carry no opening point, so the
/// implementor is generic over the field `F` directly (not an opening cell) and
/// reads each field's value directly.
///
/// Generic over the challenge-id type `C` (defaulting to [`JoltChallengeId`]).
pub trait SumcheckChallenges<F: JoltField, C = JoltChallengeId>: Sized {
    /// Build this `Challenges` struct from already-drawn Fiat-Shamir scalars,
    /// consuming one value per field in canonical (field-declaration) order.
    ///
    /// This lets a transcript-side caller draw challenges and populate the struct
    /// without restating the field order. The verifier's
    /// `ConcreteSumcheck::draw_challenges` uses it for its draw-nothing default
    /// (passing an empty iterator), so the bound that enables the default is
    /// `SumcheckChallenges` — which every `Challenges` already implements — rather
    /// than `Default`.
    ///
    /// Each scalar field consumes one value; a scalar field with no value left
    /// returns [`ChallengeDrawError`] (a relation that draws challenges must
    /// override the draw, not rely on the empty-stream default). An `Option` field
    /// is conditional: it takes the next value if present and stays `None`
    /// otherwise.
    fn from_transcript_values<I: Iterator<Item = F>>(values: I)
        -> Result<Self, ChallengeDrawError>;

    /// Resolve a drawn Fiat-Shamir challenge by id, for evaluating a relation's
    /// input/output `Expr`. Returns `None` for ids this struct does not carry.
    fn resolve_challenge(&self, id: &C) -> Option<F>;
}

/// `Challenges` for a relation that draws no Fiat-Shamir challenges: resolves
/// every id to `None`. Generic over the field so it fits `type Challenges<F>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
pub struct NoChallenges<F>(::core::marker::PhantomData<F>);

impl<F: JoltField, C> SumcheckChallenges<F, C> for NoChallenges<F> {
    fn from_transcript_values<I: Iterator<Item = F>>(
        _values: I,
    ) -> Result<Self, ChallengeDrawError> {
        Ok(Self(::core::marker::PhantomData))
    }

    fn resolve_challenge(&self, _id: &C) -> Option<F> {
        None
    }
}

/// Placeholder `Inputs`/`Outputs` for a symbolic-only relation (no concrete
/// resolution): it declares the GATs `SymbolicSumcheck` requires without owning
/// real claim structs. Never resolved (no `ConcreteSumcheck` impl references it).
pub struct NoInputs<C>(::core::marker::PhantomData<C>);
pub struct NoOutputs<C>(::core::marker::PhantomData<C>);

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod sumcheck_challenges_tests {
    use crate::protocols::jolt::{BooleanityChallenge, JoltChallengeId, RamReadWriteChallenge};
    use crate::{ChallengeDrawError, SumcheckChallenges};
    use jolt_field::{Fr, Ring};

    fn fr(value: u64) -> Fr {
        Fr::from_u64(value)
    }

    #[derive(SumcheckChallenges)]
    struct ScalarChallenge<F> {
        #[challenge(RamReadWriteChallenge::Gamma)]
        gamma: F,
    }

    #[test]
    fn scalar_resolves_matching_id_and_misses_others() {
        let challenges = ScalarChallenge { gamma: fr(7) };

        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(RamReadWriteChallenge::Gamma)),
            Some(fr(7)),
        );
        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(BooleanityChallenge::Gamma)),
            None,
        );
    }

    #[derive(SumcheckChallenges)]
    struct MultiChallenge<F> {
        #[challenge(RamReadWriteChallenge::Gamma)]
        ram: F,
        #[challenge(BooleanityChallenge::Gamma)]
        booleanity: F,
    }

    #[test]
    fn multi_field_disambiguates_by_full_path() {
        let challenges = MultiChallenge {
            ram: fr(1),
            booleanity: fr(2),
        };

        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(RamReadWriteChallenge::Gamma)),
            Some(fr(1)),
        );
        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(BooleanityChallenge::Gamma)),
            Some(fr(2)),
        );
    }

    #[test]
    fn from_transcript_values_fills_fields_in_declaration_order() {
        let challenges: MultiChallenge<Fr> =
            MultiChallenge::from_transcript_values([fr(1), fr(2), fr(3)].into_iter()).unwrap();
        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(RamReadWriteChallenge::Gamma)),
            Some(fr(1)),
        );
        assert_eq!(
            challenges.resolve_challenge(&JoltChallengeId::from(BooleanityChallenge::Gamma)),
            Some(fr(2)),
        );
    }

    #[test]
    fn from_transcript_values_errors_when_stream_runs_dry() {
        let result = MultiChallenge::<Fr>::from_transcript_values([fr(1)].into_iter());
        assert_eq!(
            result.err(),
            Some(ChallengeDrawError::StreamExhausted {
                required: 2,
                populated: 1,
            }),
        );
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod opening_family_tests {
    use crate::protocols::jolt::{
        JoltCommittedPolynomial, JoltOpeningId, JoltRelationId, JoltVirtualPolynomial,
    };
    use crate::{InputClaims, MapCells, OutputClaims};
    use jolt_field::{Fr, Ring};

    #[derive(OutputClaims)]
    #[relation(Booleanity)]
    struct Produced<C> {
        #[opening(committed = InstructionRa)]
        values: Vec<C>,
    }

    #[derive(InputClaims)]
    struct Consumed<C> {
        #[opening(LookupTableFlag, from = SpartanOuter)]
        values: Vec<C>,
    }

    #[test]
    fn indexed_openings_check_family_relation_and_bounds() {
        for len in [0, 3] {
            let values = (0..len)
                .map(|i| Fr::from_u64(i as u64 + 11))
                .collect::<Vec<_>>();
            let produced = Produced {
                values: values.clone(),
            };
            let consumed = Consumed {
                values: values.clone(),
            };
            for index in [0, 1, 2, 3, usize::MAX] {
                let output = JoltOpeningId::committed(
                    JoltCommittedPolynomial::InstructionRa(index),
                    JoltRelationId::Booleanity,
                );
                let input = JoltOpeningId::virtual_polynomial(
                    JoltVirtualPolynomial::LookupTableFlag(index),
                    JoltRelationId::SpartanOuter,
                );
                assert_eq!(produced.resolve_output(&output), values.get(index).copied());
                assert_eq!(consumed.resolve_input(&input), values.get(index).copied());
                assert_eq!(produced.resolve_output(&input), None);
                assert_eq!(consumed.resolve_input(&output), None);
                assert_eq!(
                    produced.resolve_output(&JoltOpeningId::committed(
                        JoltCommittedPolynomial::InstructionRa(index),
                        JoltRelationId::SpartanOuter,
                    )),
                    None
                );
                assert_eq!(
                    consumed.resolve_input(&JoltOpeningId::virtual_polynomial(
                        JoltVirtualPolynomial::LookupTableFlag(index),
                        JoltRelationId::Booleanity,
                    )),
                    None
                );
            }
        }
    }

    #[derive(Debug, PartialEq, Eq, OutputClaims)]
    #[relation(RamValCheck)]
    struct Mixed<C> {
        #[opening(untrusted_advice)]
        untrusted_advice: Option<C>,
        #[opening(trusted_advice)]
        trusted_advice: Option<C>,
        #[opening(RamRa)]
        ram_ra: C,
        #[opening(committed = InstructionRa)]
        instruction_ra: Vec<C>,
    }

    #[test]
    fn map_cells_follows_canonical_order_and_keeps_shape() {
        let untrusted_id = JoltOpeningId::UntrustedAdvice {
            relation: JoltRelationId::RamValCheck,
        };
        let trusted_id = JoltOpeningId::TrustedAdvice {
            relation: JoltRelationId::RamValCheck,
        };
        let ram_ra_id = JoltOpeningId::virtual_polynomial(
            JoltVirtualPolynomial::RamRa,
            JoltRelationId::RamValCheck,
        );
        let instruction_ra_0 = JoltOpeningId::committed(
            JoltCommittedPolynomial::InstructionRa(0),
            JoltRelationId::RamValCheck,
        );
        let instruction_ra_1 = JoltOpeningId::committed(
            JoltCommittedPolynomial::InstructionRa(1),
            JoltRelationId::RamValCheck,
        );

        let source = Mixed {
            untrusted_advice: None,
            trusted_advice: Some(Fr::from_u64(1)),
            ram_ra: Fr::from_u64(2),
            instruction_ra: vec![Fr::from_u64(3), Fr::from_u64(4)],
        };
        let expected_ids = vec![trusted_id, ram_ra_id, instruction_ra_0, instruction_ra_1];
        let mut visited = Vec::new();
        let mapped = source
            .try_map_cells(&mut |id, value| {
                visited.push(*id);
                Ok::<(JoltOpeningId, Fr), ()>((*id, *value))
            })
            .unwrap();
        assert_eq!(visited, expected_ids);
        assert_eq!(visited, source.canonical_order());
        assert_eq!(
            mapped,
            Mixed {
                untrusted_advice: None,
                trusted_advice: Some((trusted_id, Fr::from_u64(1))),
                ram_ra: (ram_ra_id, Fr::from_u64(2)),
                instruction_ra: vec![
                    (instruction_ra_0, Fr::from_u64(3)),
                    (instruction_ra_1, Fr::from_u64(4)),
                ],
            }
        );

        let empty_vec_source = Mixed {
            untrusted_advice: Some(Fr::from_u64(5)),
            trusted_advice: None,
            ram_ra: Fr::from_u64(6),
            instruction_ra: Vec::new(),
        };
        let mut empty_visited = Vec::new();
        let mapped_empty = empty_vec_source
            .try_map_cells(&mut |id, value| {
                empty_visited.push(*id);
                Ok::<(JoltOpeningId, Fr), ()>((*id, *value))
            })
            .unwrap();
        assert_eq!(empty_visited, vec![untrusted_id, ram_ra_id]);
        assert_eq!(empty_visited, empty_vec_source.canonical_order());
        assert_eq!(
            mapped_empty,
            Mixed {
                untrusted_advice: Some((untrusted_id, Fr::from_u64(5))),
                trusted_advice: None,
                ram_ra: (ram_ra_id, Fr::from_u64(6)),
                instruction_ra: Vec::new(),
            }
        );

        for (fail_at, expected_id, expected_value) in [
            (1usize, trusted_id, Fr::from_u64(1)),
            (2, ram_ra_id, Fr::from_u64(2)),
            (3, instruction_ra_0, Fr::from_u64(3)),
            (4, instruction_ra_1, Fr::from_u64(4)),
        ] {
            let mut calls = 0usize;
            let failed = source.try_map_cells(&mut |id, value| {
                calls += 1;
                if calls == fail_at {
                    Err((*id, *value))
                } else {
                    Ok((*id, *value))
                }
            });
            assert_eq!(failed, Err((expected_id, expected_value)));
            assert_eq!(calls, fail_at);
        }
    }

    #[test]
    fn map_cells_hygiene_avoids_colliding_carrier_and_payload_names() {
        use jolt_riscv::CircuitFlags;

        let load_id = JoltOpeningId::virtual_polynomial(
            JoltVirtualPolynomial::OpFlags(CircuitFlags::Load),
            JoltRelationId::SpartanOuter,
        );

        {
            use CircuitFlags::Load as f;

            #[derive(Debug, PartialEq, Eq, OutputClaims)]
            #[relation(SpartanOuter)]
            struct r#__A<C> {
                #[opening(OpFlags(f))]
                flag: C,
            }

            let mapped = r#__A {
                flag: Fr::from_u64(7),
            }
            .try_map_cells(&mut |id, value| Ok::<_, ()>((*id, *value)))
            .unwrap();
            assert_eq!(mapped.flag, (load_id, Fr::from_u64(7)));
        }

        {
            use jolt_riscv::CircuitFlags as __A;
            use jolt_riscv::CircuitFlags::Load as __jolt_map_f;

            let store_id = JoltOpeningId::virtual_polynomial(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::Store),
                JoltRelationId::SpartanOuter,
            );

            #[derive(Debug, PartialEq, Eq, OutputClaims)]
            #[relation(SpartanOuter)]
            struct PayloadAliases<C> {
                #[opening(OpFlags(__A::Store))]
                type_alias: C,
                #[opening(OpFlags(__jolt_map_f))]
                callback_alias: C,
            }

            #[derive(Debug, PartialEq, Eq, OutputClaims)]
            #[relation(SpartanOuter)]
            struct NeighborUnderAmbientAlias<C> {
                #[opening(PC)]
                pc: C,
            }

            use jolt_riscv::CircuitFlags as __JoltMapIds;
            use jolt_riscv::CircuitFlags::Jump as __jolt_map_id_0;
            let jump_id = JoltOpeningId::virtual_polynomial(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::Jump),
                JoltRelationId::SpartanOuter,
            );
            let add_operands_id = JoltOpeningId::virtual_polynomial(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::AddOperands),
                JoltRelationId::SpartanOuter,
            );
            let subtract_operands_id = JoltOpeningId::virtual_polynomial(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::SubtractOperands),
                JoltRelationId::SpartanOuter,
            );
            macro_rules! ambient_flag_val {
                () => {
                    __jolt_map_f
                };
            }
            macro_rules! ambient_flag_id0 {
                () => {
                    __jolt_map_id_0
                };
            }
            macro_rules! ambient_flag_ty {
                () => {
                    __A::Store
                };
            }
            macro_rules! ambient_flag_trait_alias {
                () => {
                    __JoltMapIds::AddOperands
                };
            }

            #[derive(Debug, PartialEq, Eq, OutputClaims)]
            #[relation(SpartanOuter)]
            struct MacroExpandedPayloads<C> {
                #[opening(OpFlags(ambient_flag_val!()))]
                value_macro: C,
                #[opening(OpFlags(ambient_flag_id0!()))]
                id_helper_macro: C,
                #[opening(OpFlags(ambient_flag_ty!()))]
                type_macro: C,
                #[opening(OpFlags(ambient_flag_trait_alias!()))]
                trait_alias_macro: C,
                #[opening(OpFlags(Self::FLAG))]
                self_const: C,
            }

            impl<C> MacroExpandedPayloads<C> {
                const FLAG: CircuitFlags = CircuitFlags::SubtractOperands;
            }

            let aliased = PayloadAliases {
                type_alias: Fr::from_u64(8),
                callback_alias: Fr::from_u64(9),
            }
            .try_map_cells(&mut |id, value| Ok::<_, ()>((*id, *value)))
            .unwrap();
            assert_eq!(aliased.type_alias, (store_id, Fr::from_u64(8)));
            assert_eq!(aliased.callback_alias, (load_id, Fr::from_u64(9)));

            let pc_id = JoltOpeningId::virtual_polynomial(
                JoltVirtualPolynomial::PC,
                JoltRelationId::SpartanOuter,
            );
            let neighbor = NeighborUnderAmbientAlias {
                pc: Fr::from_u64(10),
            }
            .try_map_cells(&mut |id, value| Ok::<_, ()>((*id, *value)))
            .unwrap();
            assert_eq!(neighbor.pc, (pc_id, Fr::from_u64(10)));

            let macro_source = MacroExpandedPayloads {
                value_macro: Fr::from_u64(11),
                id_helper_macro: Fr::from_u64(12),
                type_macro: Fr::from_u64(13),
                trait_alias_macro: Fr::from_u64(14),
                self_const: Fr::from_u64(15),
            };
            let macro_mapped = macro_source
                .try_map_cells(&mut |id, value| Ok::<_, ()>((*id, *value)))
                .unwrap();
            assert_eq!(
                [
                    macro_mapped.value_macro.0,
                    macro_mapped.id_helper_macro.0,
                    macro_mapped.type_macro.0,
                    macro_mapped.trait_alias_macro.0,
                    macro_mapped.self_const.0,
                ]
                .as_slice(),
                macro_source.canonical_order().as_slice()
            );
            assert_eq!(macro_mapped.value_macro, (load_id, Fr::from_u64(11)));
            assert_eq!(macro_mapped.id_helper_macro, (jump_id, Fr::from_u64(12)));
            assert_eq!(macro_mapped.type_macro, (store_id, Fr::from_u64(13)));
            assert_eq!(
                macro_mapped.trait_alias_macro,
                (add_operands_id, Fr::from_u64(14))
            );
            assert_eq!(
                macro_mapped.self_const,
                (subtract_operands_id, Fr::from_u64(15))
            );
        }
    }
}
