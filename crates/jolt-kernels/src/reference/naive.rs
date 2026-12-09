//! The naive reference prover: a slow but correct prover for relations whose
//! factored output expression is their sumcheck summand. Relations whose
//! symbolic output is only a staged intermediate (such as the Booleanity and
//! bytecode address phases) use hand-written reference kernels, and uni-skip
//! first rounds (single univariate rounds) are handled by the uni-skip prover.
//! (Derived ids correspond one-to-one with multilinears by design.)
//!
//! Its state holds dense tables keyed by distinct `Opening` and `Derived` id
//! alongside pre-resolved scalar `challenge_values`: repeated occurrences of
//! the same id share one table, `Opening` ids resolve to polynomials
//! materialized from the witness, `Derived` ids resolve to the polynomial forms
//! of what the verifier's `derive_output_term` evaluates at a point
//! (eq/LT/selector tables, materialized over the domain by the caller), and
//! `Challenge` ids resolve directly to their drawn scalars. A relation's
//! dual-role openings — ids appearing on both its typed `InputClaims` and
//! `OutputClaims` structs — are inferred, not declared: an opening id names
//! exactly one claim cell system-wide, so a shared id *is* the same cell and
//! the wire output value is forced to equal the consumed input claim. Typed
//! extraction resolves them straight off the `inputs` the driver hands back
//! (they are never sources in the output expression, so no table produces them); the kernel
//! carries no copy. Each round message is
//! `FactoredExpr::try_evaluate` run pointwise over the remaining hypercube — cost
//! `O((degree+1) · 2^rounds · expression size)` per round, a **test oracle at harness
//! scale**. It is the reference implementation optimized kernels are
//! equivalence-tested against. The optimized RAM RAF-evaluation kernel also
//! runs it in production proofs.
//!
//! Two self-checks pin it: the engine's running-claim check
//! (`s(0) + s(1) == previous_claim`, re-checked per member here), and
//! [`validate_derived_tables`](crate::SumcheckKernel::validate_derived_tables)
//! — each bound `Derived` table's final value must equal `derive_output_term`
//! at the bound point, tying the hand-materialized tables to the verifier's
//! scalar path. The stage recipes run it on every member after the round
//! loop.

use std::collections::BTreeMap;
use std::marker::PhantomData;

#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_claims::{InputClaims, OutputClaims, Source, SumcheckChallenges, SymbolicSumcheck};
use jolt_field::JoltField;
use jolt_poly::lagrange::{interpolate_nodes_to_coeffs, validate_nodes};
use jolt_poly::{BindingOrder, Polynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ChallengeIdOf, ConcreteSumcheck, ConcreteSumcheckChallenges, DerivedIdOf, OpeningIdOf,
    SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::VerifierError;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{KernelError, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError};

/// Shared dense reference round driver: evaluate the summand at `degree + 1`
/// checked nodes (`0`, `1`, then the canonical images of `2, 3, ...`) over the
/// Boolean remainder, enforce the running claim, then interpolate.
///
/// Requires degree at least one. Node availability and distinctness are checked
/// before evaluating any summand; the message retains `degree + 1` coefficients.
pub(crate) fn sample_dense_round<F: JoltField>(
    half: usize,
    degree: usize,
    round: usize,
    previous_claim: F,
    term: impl Fn(usize, F) -> Result<F, SumcheckError<F>> + Sync,
) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
    let domain_size = degree
        .checked_add(1)
        .ok_or(SumcheckError::DegreeOverflow { degree })?;
    let mut nodes = Vec::new();
    for sample in 0..domain_size {
        let point = match sample {
            0 => F::zero(),
            1 => F::one(),
            _ => F::from_u128_checked(sample as u128)
                .ok_or(SumcheckError::IntegerDomainNotDistinct { domain_size })?,
        };
        nodes.push(point);
    }
    validate_nodes(&nodes).map_err(|_| SumcheckError::IntegerDomainNotDistinct { domain_size })?;
    let mut evals = Vec::with_capacity(domain_size);
    for &point in &nodes {
        #[cfg(feature = "parallel")]
        let sum = (0..half)
            .into_par_iter()
            .map(|y| term(y, point))
            .try_reduce(F::zero, |a, b| Ok(a + b))?;
        #[cfg(not(feature = "parallel"))]
        let sum =
            (0..half).try_fold(F::zero(), |acc, y| term(y, point).map(|value| acc + value))?;
        evals.push(sum);
    }
    let actual = evals[0] + evals[1];
    if actual != previous_claim {
        return Err(SumcheckError::RoundCheckFailed {
            round,
            expected: previous_claim,
            actual,
        });
    }
    let coefficients = interpolate_nodes_to_coeffs(&nodes, &evals)
        .map_err(|_| SumcheckError::IntegerDomainNotDistinct { domain_size })?;
    Ok(UnivariatePoly::new(coefficients))
}

/// See the module docs. Construct with every leaf table the relation's output
/// expression references. [`NaiveSumcheckProver::new`] validates coverage and sizes so
/// the round loop cannot miss a leaf.
/// Use [`with_proof_state`](Self::with_proof_state) to dispatch the prover in a
/// context with a different proof-state type.
pub struct NaiveSumcheckProver<F, R, S = ProofSession>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Sync,
    DerivedIdOf<F, R>: Ord + Sync,
    ChallengeIdOf<F, R>: Ord + Sync,
{
    relation: R,
    /// The expression's `Challenge` leaves pre-resolved to scalars at
    /// construction, so the round loop reads plain `Sync` data (the typed
    /// `Challenges` struct is borrowed with a lifetime and stays with the
    /// caller that drew it).
    challenge_values: BTreeMap<ChallengeIdOf<F, R>, F>,
    opening_tables: BTreeMap<OpeningIdOf<F, R>, Polynomial<F>>,
    derived_tables: BTreeMap<DerivedIdOf<F, R>, Polynomial<F>>,
    binding_order: BindingOrder,
    /// Active variables in the stored tables. An enclosing kernel handles
    /// any inactive variables in the relation's full round schedule.
    table_rounds: usize,
    rounds_bound: usize,
    proof_state: PhantomData<fn() -> S>,
}

/// Hand-written because the id-keyed table maps cannot go through the derive:
/// `ChallengeIdOf<F, R>`/`OpeningIdOf<F, R>`/`DerivedIdOf<F, R>` have no `Allocative`
/// impl, and giving them one cascades through jolt-claims for types that own
/// no heap. Sized arithmetically instead — table bytes by `len()`, exact at
/// the mid-stage snapshot (see
/// [`visit_heap_free_elements`](crate::backend::visit_heap_free_elements)).
#[cfg(feature = "allocative")]
impl<F, R, S> Allocative for NaiveSumcheckProver<F, R, S>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Sync,
    DerivedIdOf<F, R>: Ord + Sync,
    ChallengeIdOf<F, R>: Ord + Sync,
{
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut allocative::Visitor<'b>) {
        fn visit_tables<K, F>(
            visitor: &mut allocative::Visitor<'_>,
            key: allocative::Key,
            tables: &BTreeMap<K, Polynomial<F>>,
        ) {
            let mut visitor = visitor.enter(key, size_of::<BTreeMap<K, Polynomial<F>>>());
            visitor.visit_simple(
                allocative::Key::new("nodes"),
                tables.len() * size_of::<(K, Polynomial<F>)>(),
            );
            visitor.visit_simple(
                allocative::Key::new("elements"),
                tables
                    .values()
                    .map(|poly| poly.len() * size_of::<F>())
                    .sum(),
            );
            visitor.exit();
        }

        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            allocative::Key::new("challenge_values"),
            self.challenge_values.len() * size_of::<(ChallengeIdOf<F, R>, F)>(),
        );
        visit_tables(
            &mut visitor,
            allocative::Key::new("opening_tables"),
            &self.opening_tables,
        );
        visit_tables(
            &mut visitor,
            allocative::Key::new("derived_tables"),
            &self.derived_tables,
        );
        visitor.exit();
    }
}

impl<F, R> NaiveSumcheckProver<F, R>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Sync,
    DerivedIdOf<F, R>: Ord + Sync,
    ChallengeIdOf<F, R>: Ord + Sync,
{
    /// Validate that every leaf of the relation's output expression is
    /// resolvable — each `Opening`/`Derived` factor has a table of exactly
    /// `2^rounds` evaluations, each `Challenge` factor a drawn scalar — and
    /// assemble the prover. Dual-role openings (input/output id intersection)
    /// need no construction-time state — extraction resolves them off the
    /// `inputs` the driver hands back — but their premise is enforced here:
    /// a table keyed by a consumed id is rejected, so extraction's
    /// table-then-echo fallback is unambiguous.
    ///
    /// `binding_order` is part of each relation's fixed convention — the
    /// produced round polynomials depend on it, so byte parity with the
    /// legacy prover requires matching its choice (e.g. the Spartan outer
    /// remainder binds `LowToHigh`).
    pub fn new(
        inputs: &ProverInputs<'_, F, R>,
        opening_tables: BTreeMap<OpeningIdOf<F, R>, Polynomial<F>>,
        derived_tables: BTreeMap<DerivedIdOf<F, R>, Polynomial<F>>,
        binding_order: BindingOrder,
    ) -> Result<Self, KernelError<F>> {
        Self::new_with_table_rounds(
            inputs,
            opening_tables,
            derived_tables,
            binding_order,
            inputs.relation.rounds(),
        )
    }

    /// Evaluate the supplied relation's summand over compact tables. The
    /// caller owns placement and multiplicity of omitted inactive rounds;
    /// this kernel binds only the `table_rounds` variables stored in each table.
    pub(crate) fn new_with_table_rounds(
        inputs: &ProverInputs<'_, F, R>,
        opening_tables: BTreeMap<OpeningIdOf<F, R>, Polynomial<F>>,
        derived_tables: BTreeMap<DerivedIdOf<F, R>, Polynomial<F>>,
        binding_order: BindingOrder,
        table_rounds: usize,
    ) -> Result<Self, KernelError<F>> {
        let relation = inputs.relation;
        let challenges = inputs.challenges;
        if table_rounds > relation.rounds() {
            return Err(KernelError::InvariantViolation {
                reason: "table dimension exceeds the relation's round count",
            });
        }
        let expected_len = 1usize << table_rounds;
        let check_len = |table: &Polynomial<F>, id: &dyn core::fmt::Debug| {
            if table.len() == expected_len {
                Ok(())
            } else {
                Err(KernelError::TableSizeMismatch {
                    table: format!("{id:?}"),
                    expected: expected_len,
                    got: table.len(),
                })
            }
        };
        let expression = relation.symbolic().factored_output_expression::<F>();
        let mut challenge_values = BTreeMap::new();
        for factor in expression.sources() {
            match factor {
                Source::Opening(id) => {
                    let table = opening_tables
                        .get(id)
                        .ok_or(KernelError::MissingOpeningTable { id: (*id).into() })?;
                    check_len(table, id)?;
                }
                Source::Derived(id) => {
                    let table = derived_tables
                        .get(id)
                        .ok_or(KernelError::MissingDerivedTable { id: (*id).into() })?;
                    check_len(table, id)?;
                }
                Source::Challenge(id) => {
                    let value = challenges
                        .resolve_challenge(id)
                        .ok_or(KernelError::MissingChallenge { id: (*id).into() })?;
                    let _ = challenge_values.insert(*id, value);
                }
            }
        }

        // The dual-role premise, enforced up front: extraction resolves an
        // output id from its table when one exists (summand leaves and bound
        // passenger openings alike) and echoes the consumed input claim
        // otherwise, so a table keyed by a *consumed* id would shadow the
        // echo with an evaluation at the wrong point.
        if let Some(id) = inputs
            .claims
            .canonical_order()
            .into_iter()
            .find(|id| opening_tables.contains_key(id))
        {
            return Err(KernelError::ConsumedClaimShadowed { id: id.into() });
        }

        Ok(Self {
            relation: relation.clone(),
            challenge_values,
            opening_tables,
            derived_tables,
            binding_order,
            table_rounds,
            rounds_bound: 0,
            proof_state: PhantomData,
        })
    }
}

impl<F, R, S> NaiveSumcheckProver<F, R, S>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Sync,
    DerivedIdOf<F, R>: Ord + Sync,
    ChallengeIdOf<F, R>: Ord + Sync,
{
    /// Use the prover in a context with proof state `T`, preserving its tables
    /// and round progress. The prover has no residues to store in that state.
    pub fn with_proof_state<T>(self) -> NaiveSumcheckProver<F, R, T> {
        NaiveSumcheckProver {
            relation: self.relation,
            challenge_values: self.challenge_values,
            opening_tables: self.opening_tables,
            derived_tables: self.derived_tables,
            binding_order: self.binding_order,
            table_rounds: self.table_rounds,
            rounds_bound: self.rounds_bound,
            proof_state: PhantomData,
        }
    }

    fn remaining_rounds(&self) -> usize {
        self.table_rounds - self.rounds_bound
    }

    fn bind_tables(&mut self, challenge: F) {
        for table in self.opening_tables.values_mut() {
            table.bind_with_order(challenge, self.binding_order);
        }
        for table in self.derived_tables.values_mut() {
            table.bind_with_order(challenge, self.binding_order);
        }
        self.rounds_bound += 1;
    }

    fn require_fully_bound(&self) -> Result<(), SumcheckKernelError<F>> {
        match self.remaining_rounds() {
            0 => Ok(()),
            remaining => Err(SumcheckKernelError::NotFullyBound { remaining }),
        }
    }
}

impl<F, R, S> ProveRounds<F> for NaiveSumcheckProver<F, R, S>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Sync,
    DerivedIdOf<F, R>: Ord + Sync,
    ChallengeIdOf<F, R>: Ord + Sync,
{
    fn num_rounds(&self) -> usize {
        self.table_rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind_tables(challenge);
        }
        let half = (1usize << self.remaining_rounds()) / 2;
        let degree = self.relation.degree();
        let expression = self.relation.symbolic().factored_output_expression::<F>();
        let opening_tables = &self.opening_tables;
        let derived_tables = &self.derived_tables;
        let challenge_values = &self.challenge_values;
        let binding_order = self.binding_order;

        sample_dense_round(half, degree, round, previous_claim, |y, point| {
            expression.try_evaluate(
                |id| {
                    opening_tables
                        .get(id)
                        .map(|table| table.sumcheck_round_eval_with_order(y, point, binding_order))
                        .ok_or(SumcheckError::MissingEvaluationSource { kind: "opening" })
                },
                |id| {
                    challenge_values
                        .get(id)
                        .copied()
                        .ok_or(SumcheckError::MissingEvaluationSource { kind: "challenge" })
                },
                |id| {
                    derived_tables
                        .get(id)
                        .map(|table| table.sumcheck_round_eval_with_order(y, point, binding_order))
                        .ok_or(SumcheckError::MissingEvaluationSource { kind: "derived" })
                },
            )
        })
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind_tables(bind);
        Ok(())
    }
}

impl<F, R, S> SumcheckKernel<F, S> for NaiveSumcheckProver<F, R, S>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, ChallengeIdOf<F, R>>,
    OpeningIdOf<F, R>: Send + Sync,
    DerivedIdOf<F, R>: Ord + Send + Sync,
    ChallengeIdOf<F, R>: Ord + Send + Sync,
{
    type Relation = R;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, R>,
    ) -> Result<SumcheckOutputClaims<F, R>, SumcheckKernelError<F>> {
        self.require_fully_bound()?;
        let opening_tables = &self.opening_tables;
        // Ids no table serves are the dual-role openings: read the consumed
        // input claim back (the same cell, exactly as the verifier wires it).
        SumcheckOutputClaims::<F, R>::from_opening_values(|id| {
            opening_tables
                .get(id)
                .map(|table| table.evals()[0])
                .or_else(|| inputs.resolve_input(id))
        })
        .map_err(SumcheckKernelError::from)
    }

    /// The `Derived`-leaf cross-check: each bound table's final value must
    /// equal the verifier's `derive_output_term` at the bound point. This is
    /// what pins a hand-materialized eq/LT/selector table (orientation,
    /// binding order, contents) to the relation's scalar path. Derived ids
    /// the relation's scalar path does not serve (staged intermediates) are
    /// skipped — those are pinned by `expected_final_claim` instead.
    fn validate_derived_tables(
        &self,
        relation: &R,
        input_points: &SumcheckInputPoints<F, R>,
        output_points: &SumcheckOutputPoints<F, R>,
        challenges: &ConcreteSumcheckChallenges<F, R>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.require_fully_bound()?;
        for (id, table) in &self.derived_tables {
            let expected =
                match relation.derive_output_term(id, input_points, output_points, challenges) {
                    Ok(value) => value,
                    Err(VerifierError::MissingStageClaimDerived { .. }) => continue,
                    Err(error) => return Err(error.into()),
                };
            let got = table.evals()[0];
            if got != expected {
                return Err(SumcheckKernelError::DerivedTableDrift {
                    id: (*id).into(),
                    expected,
                    got,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use jolt_claims::impl_flat_output_expression;
    use jolt_verifier::stages::ids::VerifierDerivedId;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    use jolt_claims::protocols::jolt::{
        InstructionReadRafChallenge, JoltDerivedId, JoltExpr, JoltFactoredExpr, JoltOpeningId,
        JoltRelationId, JoltVirtualPolynomial,
    };
    use jolt_claims::{
        challenge, derived, opening, OutputClaims, SumcheckChallenges, SymbolicSumcheck,
    };
    use jolt_field::{Fr, JoltField, One, Ring, Zero, F8};
    use jolt_poly::{BindingOrder, EqPolynomial, Polynomial};
    use jolt_sumcheck::SumcheckError;
    use jolt_sumcheck::{
        prove_batch, BatchMember, BatchPrelude, ClearSumcheckRecorder, DegreeSchedule, ProveRounds,
        SequentialRounds, SumcheckProof, SumcheckRecorder,
    };
    use jolt_transcript::{prover_transcript, Blake2b512, FieldTranscript, Transcript};
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::VerifierError;

    use super::{sample_dense_round, NaiveSumcheckProver};
    use crate::{KernelError, ProverInputs, SumcheckKernel, SumcheckKernelError};

    const TOY_RELATION: JoltRelationId = JoltRelationId::RegistersValEvaluation;

    #[test]
    fn dense_round_retains_declared_degree_trailing_zeros() {
        fn check<F: JoltField>() {
            let c_0 = F::from_u128_checked(0x35).unwrap();
            let c_1 = F::from_u128_checked(0x42).unwrap();
            let message =
                sample_dense_round(1, 4, 0, c_0 + c_0 + c_1, |_, x| Ok(c_0 + c_1 * x)).unwrap();
            assert_eq!(
                message.coefficients(),
                &[c_0, c_1, F::zero(), F::zero(), F::zero()]
            );
        }
        check::<Fr>();
        check::<F8>();
    }

    #[test]
    fn dense_round_unavailable_node_precedes_sampling() {
        let called = AtomicBool::new(false);
        for degree in [256, usize::MAX - 1] {
            let result = sample_dense_round(1, degree, 0, F8::one(), |_, _| {
                called.store(true, Ordering::Relaxed);
                Ok(F8::zero())
            });
            assert!(matches!(
                result,
                Err(SumcheckError::IntegerDomainNotDistinct { domain_size })
                    if domain_size == degree + 1
            ));
        }
        assert!(!called.load(Ordering::Relaxed));
    }

    #[test]
    fn dense_round_degree_overflow_precedes_sampling() {
        let called = AtomicBool::new(false);
        let result = sample_dense_round(1, usize::MAX, 0, Fr::one(), |_, _| {
            called.store(true, Ordering::Relaxed);
            Ok(Fr::zero())
        });
        assert!(matches!(
            result,
            Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
        ));
        assert!(!called.load(Ordering::Relaxed));
    }

    fn virt(polynomial: JoltVirtualPolynomial) -> JoltOpeningId {
        JoltOpeningId::virtual_polynomial(polynomial, TOY_RELATION)
    }

    #[derive(jolt_claims::SumcheckChallenges)]
    struct ToyChallenges<F> {
        #[challenge(InstructionReadRafChallenge::Gamma)]
        gamma: F,
    }

    #[derive(jolt_claims::InputClaims)]
    struct ToyInputs<C> {
        #[opening(UnexpandedPC, from = RegistersValEvaluation)]
        total: C,
        // The dual-role cell: consumed here and re-staged on
        // `ToyOutputs::untrusted` via the shared-id inference.
        #[opening(untrusted_advice, from = RegistersValEvaluation)]
        untrusted: Option<C>,
    }

    #[derive(jolt_claims::OutputClaims)]
    #[relation(RegistersValEvaluation)]
    struct ToyOutputs<C> {
        #[opening(LookupOutput)]
        a: C,
        #[opening(LeftLookupOperand)]
        b: C,
        #[opening(InstructionRa)]
        instruction_ra: Vec<C>,
        #[opening(RightLookupOperand)]
        c: C,
        #[opening(untrusted_advice)]
        untrusted: Option<C>,
    }

    #[derive(Clone)]
    struct ToySymbolic {
        rounds: usize,
    }

    impl SymbolicSumcheck for ToySymbolic {
        type RelationId = JoltRelationId;
        type OpeningId = JoltOpeningId;
        type DerivedId = JoltDerivedId;
        type ChallengeId = jolt_claims::protocols::jolt::JoltChallengeId;
        type Shape = usize;
        type Challenges<F> = ToyChallenges<F>;
        type Inputs<C> = ToyInputs<C>;
        type Outputs<C> = ToyOutputs<C>;

        fn new(shape: usize) -> Self {
            Self { rounds: shape }
        }

        fn id() -> JoltRelationId {
            TOY_RELATION
        }

        fn rounds(&self) -> usize {
            self.rounds
        }

        fn degree(&self) -> usize {
            3
        }

        fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
            opening(virt(JoltVirtualPolynomial::UnexpandedPC))
        }

        impl_flat_output_expression!();

        fn factored_output_expression<F: Ring>(&self) -> JoltFactoredExpr<F> {
            (opening(virt(JoltVirtualPolynomial::LookupOutput))
                * opening(virt(JoltVirtualPolynomial::LeftLookupOperand))
                * derived(JoltDerivedId::Test)
                + challenge(InstructionReadRafChallenge::Gamma)
                    * opening(virt(JoltVirtualPolynomial::InstructionRa(0)))
                    * opening(virt(JoltVirtualPolynomial::InstructionRa(1)))
                + opening(virt(JoltVirtualPolynomial::RightLookupOperand)))
            .into()
        }
    }

    #[derive(Clone)]
    struct ToyRelation<F: JoltField> {
        symbolic: ToySymbolic,
        reference_point: Vec<F>,
    }

    impl<F: JoltField> ConcreteSumcheck<F> for ToyRelation<F> {
        type Symbolic = ToySymbolic;

        fn symbolic(&self) -> &ToySymbolic {
            &self.symbolic
        }

        fn derive_opening_points(
            &self,
            sumcheck_point: &[F],
            _input_points: &ToyInputs<Vec<F>>,
        ) -> Result<ToyOutputs<Vec<F>>, VerifierError> {
            let point = sumcheck_point.to_vec();
            Ok(ToyOutputs {
                a: point.clone(),
                b: point.clone(),
                instruction_ra: vec![point.clone(), point.clone()],
                c: point,
                untrusted: None,
            })
        }

        fn derive_output_term(
            &self,
            id: &JoltDerivedId,
            _input_points: &ToyInputs<Vec<F>>,
            output_points: &ToyOutputs<Vec<F>>,
            _challenges: &ToyChallenges<F>,
        ) -> Result<F, VerifierError> {
            match id {
                JoltDerivedId::Test => {
                    Ok(EqPolynomial::new(self.reference_point.clone()).evaluate(output_points.a()))
                }
                _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            }
        }
    }

    const ROUNDS: usize = 4;
    const SIZE: usize = 1 << ROUNDS;

    fn dense(seed: u64) -> Polynomial<Fr> {
        Polynomial::new(
            (0..SIZE as u64)
                .map(|i| Fr::from_u64(seed + 7 * i + 3))
                .collect::<Vec<_>>(),
        )
    }

    fn reference_point() -> Vec<Fr> {
        (0..ROUNDS).map(|i| Fr::from_u64(1000 + i as u64)).collect()
    }

    fn opening_tables() -> BTreeMap<JoltOpeningId, Polynomial<Fr>> {
        BTreeMap::from([
            (virt(JoltVirtualPolynomial::LookupOutput), dense(11)),
            (virt(JoltVirtualPolynomial::LeftLookupOperand), dense(22)),
            (virt(JoltVirtualPolynomial::InstructionRa(0)), dense(33)),
            (virt(JoltVirtualPolynomial::InstructionRa(1)), dense(44)),
            (virt(JoltVirtualPolynomial::RightLookupOperand), dense(55)),
        ])
    }

    fn derived_tables(reference_point: &[Fr]) -> BTreeMap<JoltDerivedId, Polynomial<Fr>> {
        BTreeMap::from([(
            JoltDerivedId::Test,
            Polynomial::new(EqPolynomial::new(reference_point.to_vec()).evaluations()),
        )])
    }

    fn brute_force_sum(
        opening_tables: &BTreeMap<JoltOpeningId, Polynomial<Fr>>,
        derived_tables: &BTreeMap<JoltDerivedId, Polynomial<Fr>>,
        gamma: Fr,
    ) -> Fr {
        let expression = ToySymbolic::new(ROUNDS).factored_output_expression::<Fr>();
        (0..SIZE)
            .map(|y| {
                expression.evaluate(
                    |id| opening_tables[id].evals()[y],
                    |_| gamma,
                    |id| derived_tables[id].evals()[y],
                )
            })
            .sum()
    }

    #[test]
    fn custom_proof_state_preserves_naive_rounds_and_claims() {
        struct CustomState;

        let relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        let challenges = ToyChallenges {
            gamma: Fr::from_u64(5),
        };
        let opening_tables = opening_tables();
        let derived_tables = derived_tables(&relation.reference_point);
        let inputs = ToyInputs {
            total: brute_force_sum(&opening_tables, &derived_tables, challenges.gamma),
            untrusted: Some(Fr::from_u64(7)),
        };
        let points = ToyInputs {
            total: vec![Fr::zero(); ROUNDS],
            untrusted: None,
        };
        let prepare = ProverInputs {
            relation: &relation,
            claims: &inputs,
            points: &points,
            challenges: &challenges,
        };
        let mut default = NaiveSumcheckProver::new(
            &prepare,
            opening_tables.clone(),
            derived_tables.clone(),
            BindingOrder::HighToLow,
        )
        .unwrap();
        let mut custom = NaiveSumcheckProver::new(
            &prepare,
            opening_tables,
            derived_tables,
            BindingOrder::HighToLow,
        )
        .unwrap()
        .with_proof_state::<CustomState>();
        let custom: &mut dyn SumcheckKernel<Fr, CustomState, Relation = ToyRelation<Fr>> =
            &mut custom;

        let challenges_point = reference_point();
        let mut claim = inputs.total;
        let mut bind = None;
        for (round, &point) in challenges_point.iter().enumerate() {
            let expected = default.prove_round(bind, round, claim).unwrap();
            let actual = custom.prove_round(bind, round, claim).unwrap();
            assert_eq!(actual.coefficients(), expected.coefficients());
            claim = actual.evaluate(point);
            bind = Some(point);
        }
        let last = bind.unwrap();
        default.finish_rounds(last).unwrap();
        custom.finish_rounds(last).unwrap();
        let output_points = relation
            .derive_opening_points(&challenges_point, &points)
            .unwrap();
        custom
            .validate_derived_tables(&relation, &points, &output_points, &challenges)
            .unwrap();
        let expected = default.output_claims(&inputs).unwrap();
        let actual = custom.output_claims(&inputs).unwrap();
        assert_eq!(actual.canonical_order(), expected.canonical_order());
        for id in actual.canonical_order() {
            assert_eq!(actual.resolve_output(&id), expected.resolve_output(&id));
        }
    }

    #[test]
    fn naive_prover_round_trips_against_relation_algebra() {
        let relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        let mut prover_state =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"naive-toy"), b"");
        let challenges = relation.draw_challenges(&mut prover_state).unwrap();
        let gamma = challenges.gamma;

        let opening_tables = opening_tables();
        let derived_tables = derived_tables(&reference_point());
        let claimed_sum = brute_force_sum(&opening_tables, &derived_tables, gamma);

        let untrusted_value = Fr::from_u64(4242);
        let inputs = ToyInputs {
            total: claimed_sum,
            untrusted: Some(untrusted_value),
        };
        let input_points = ToyInputs {
            total: vec![Fr::from_u64(9); ROUNDS],
            untrusted: None,
        };
        let input_claim = relation.input_claim(&inputs, &challenges).unwrap();
        assert_eq!(input_claim, claimed_sum);
        let mut recorder = ClearSumcheckRecorder::<Fr>::new();
        recorder.absorb_input_claims(&[input_claim], &mut prover_state);
        let coefficient: Fr = prover_state.challenge().unwrap();
        let prelude = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim,
                coefficient,
                rounds: ROUNDS,
                offset: 0,
            }],
            DegreeSchedule::uniform(ROUNDS, relation.degree()),
        )
        .unwrap();

        let mut naive = NaiveSumcheckProver::new(
            &ProverInputs {
                relation: &relation,
                claims: &inputs,
                points: &input_points,
                challenges: &challenges,
            },
            opening_tables,
            derived_tables,
            BindingOrder::HighToLow,
        )
        .unwrap();
        let mut members: Vec<&mut dyn ProveRounds<Fr>> = vec![&mut naive];
        let proved = prove_batch(
            &prelude,
            &mut members,
            &mut SequentialRounds,
            &mut recorder,
            &mut prover_state,
        )
        .unwrap();

        let output_points = relation
            .derive_opening_points(&proved.challenges, &input_points)
            .unwrap();
        let output_claims = naive.output_claims(&inputs).unwrap();
        naive
            .validate_derived_tables(&relation, &input_points, &output_points, &challenges)
            .unwrap();

        assert_eq!(output_claims.untrusted, Some(untrusted_value));
        assert_eq!(
            output_claims.canonical_order(),
            vec![
                virt(JoltVirtualPolynomial::LookupOutput),
                virt(JoltVirtualPolynomial::LeftLookupOperand),
                virt(JoltVirtualPolynomial::InstructionRa(0)),
                virt(JoltVirtualPolynomial::InstructionRa(1)),
                virt(JoltVirtualPolynomial::RightLookupOperand),
                JoltOpeningId::untrusted_advice(TOY_RELATION),
            ],
        );

        let expected = relation
            .expected_output(&input_points, &output_claims, &output_points, &challenges)
            .unwrap();
        assert_eq!(coefficient * expected, proved.final_claim);
        assert_eq!(proved.member_claims, vec![expected]);

        let recorded = recorder
            .finish(&output_claims.opening_values(), &mut prover_state)
            .unwrap();
        let verifier_relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        let mut verifier_transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"naive-toy"), b"");
        let verifier_challenges = verifier_relation
            .draw_challenges(&mut verifier_transcript)
            .unwrap();
        let verifier_input_claim = verifier_relation
            .input_claim(&inputs, &verifier_challenges)
            .unwrap();
        verifier_transcript.append(&verifier_input_claim);
        let verifier_coefficient: Fr = verifier_transcript.challenge().unwrap();
        let reduction = SumcheckProof::<Fr, Fr>::from(recorded.proof)
            .verify_compressed_scheduled(
                &DegreeSchedule::uniform(ROUNDS, verifier_relation.degree()),
                verifier_coefficient * verifier_input_claim,
                &mut verifier_transcript,
            )
            .unwrap();
        for value in output_claims.opening_values() {
            verifier_transcript.append(&value);
        }

        assert_eq!(reduction.value, proved.final_claim);
        assert_eq!(reduction.point.as_slice(), proved.challenges.as_slice());
        assert_eq!(
            prover_state.verifier_message::<[u8; 32]>(),
            verifier_transcript.verifier_message::<[u8; 32]>()
        );
    }

    /// A derived table materialized at the wrong point survives the sumcheck
    /// (the prover's sum is self-consistent) but is caught by the
    /// `derive_output_term` cross-check — the drift detector that pins
    /// hand-written table resolvers to the verifier's scalar path.
    #[test]
    fn derived_table_drift_is_detected() {
        let relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        let mut transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"naive-drift"), b"");
        let challenges = relation.draw_challenges(&mut transcript).unwrap();
        let gamma = challenges.gamma;

        let drifted_point: Vec<Fr> = (0..ROUNDS).map(|i| Fr::from_u64(77 + i as u64)).collect();
        let opening_tables = opening_tables();
        let derived_tables = derived_tables(&drifted_point);
        let claimed_sum = brute_force_sum(&opening_tables, &derived_tables, gamma);

        let coefficient: Fr = transcript.challenge().unwrap();
        let prelude = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: claimed_sum,
                coefficient,
                rounds: ROUNDS,
                offset: 0,
            }],
            DegreeSchedule::uniform(ROUNDS, relation.degree()),
        )
        .unwrap();
        let mut recorder = ClearSumcheckRecorder::<Fr>::new();
        let inputs = ToyInputs {
            total: claimed_sum,
            untrusted: None,
        };
        let input_points = ToyInputs {
            total: vec![Fr::from_u64(9); ROUNDS],
            untrusted: None,
        };
        let mut naive = NaiveSumcheckProver::new(
            &ProverInputs {
                relation: &relation,
                claims: &inputs,
                points: &input_points,
                challenges: &challenges,
            },
            opening_tables,
            derived_tables,
            BindingOrder::HighToLow,
        )
        .unwrap();
        let mut members: Vec<&mut dyn ProveRounds<Fr>> = vec![&mut naive];
        let proved = prove_batch(
            &prelude,
            &mut members,
            &mut SequentialRounds,
            &mut recorder,
            &mut transcript,
        )
        .unwrap();

        let output_points = relation
            .derive_opening_points(&proved.challenges, &input_points)
            .unwrap();
        assert!(matches!(
            naive.validate_derived_tables(&relation, &input_points, &output_points, &challenges),
            Err(SumcheckKernelError::DerivedTableDrift {
                id: VerifierDerivedId::Jolt(JoltDerivedId::Test),
                ..
            }),
        ));
    }

    #[test]
    fn construction_validates_leaf_coverage_and_sizes() {
        let challenges =
            ToyChallenges::from_transcript_values([Fr::from_u64(5)].into_iter()).unwrap();
        let claims = ToyInputs {
            total: Fr::from_u64(0),
            untrusted: None,
        };
        let points = ToyInputs {
            total: vec![Fr::from_u64(9); ROUNDS],
            untrusted: None,
        };
        let c_id = virt(JoltVirtualPolynomial::RightLookupOperand);

        let mut incomplete = opening_tables();
        let _ = incomplete.remove(&c_id);
        let relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        assert!(matches!(
            NaiveSumcheckProver::new(
                &ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
                incomplete,
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
            ),
            Err(KernelError::MissingOpeningTable { id }) if id == c_id.into(),
        ));

        let mut mis_sized = opening_tables();
        let _ = mis_sized.insert(c_id, Polynomial::new(vec![Fr::from_u64(1); SIZE / 2]));
        assert!(matches!(
            NaiveSumcheckProver::new(
                &ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
                mis_sized,
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
            ),
            Err(KernelError::TableSizeMismatch { .. }),
        ));

        let inputs = ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        assert!(matches!(
            NaiveSumcheckProver::new_with_table_rounds(
                &inputs,
                opening_tables(),
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
                ROUNDS - 1,
            ),
            Err(KernelError::TableSizeMismatch { expected, got, .. })
                if expected == SIZE / 2 && got == SIZE,
        ));
        assert!(matches!(
            NaiveSumcheckProver::new_with_table_rounds(
                &inputs,
                opening_tables(),
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
                ROUNDS + 1,
            ),
            Err(KernelError::InvariantViolation { .. }),
        ));
    }

    #[test]
    fn construction_rejects_table_for_consumed_id() {
        let challenges =
            ToyChallenges::from_transcript_values([Fr::from_u64(5)].into_iter()).unwrap();
        let advice_id = JoltOpeningId::untrusted_advice(TOY_RELATION);
        let claims = ToyInputs {
            total: Fr::from_u64(0),
            untrusted: Some(Fr::from_u64(4242)),
        };
        let points = ToyInputs {
            total: vec![Fr::from_u64(9); ROUNDS],
            untrusted: None,
        };
        let relation = ToyRelation {
            symbolic: ToySymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };

        // A table keyed by the consumed dual-role advice id — the shadowing
        // case: extraction would report its bound value instead of echoing
        // the consumed claim.
        let mut shadowing = opening_tables();
        let _ = shadowing.insert(advice_id, dense(66));
        assert!(matches!(
            NaiveSumcheckProver::new(
                &ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
                shadowing,
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
            ),
            Err(KernelError::ConsumedClaimShadowed { id }) if id == advice_id.into(),
        ));
    }

    /// The ambiguous-role twin of [`ToyInputs`]: its consumed id is one of
    /// the toy summand's own leaves, so the leaf's mandatory table collides
    /// with the consumed claim and construction must reject it.
    #[derive(jolt_claims::InputClaims)]
    struct ToyLeafInputs<C> {
        #[opening(LookupOutput, from = RegistersValEvaluation)]
        total: C,
    }

    #[derive(Clone)]
    struct ToyLeafSymbolic(ToySymbolic);

    impl SymbolicSumcheck for ToyLeafSymbolic {
        type RelationId = JoltRelationId;
        type OpeningId = JoltOpeningId;
        type DerivedId = JoltDerivedId;
        type ChallengeId = jolt_claims::protocols::jolt::JoltChallengeId;
        type Shape = usize;
        type Challenges<F> = ToyChallenges<F>;
        type Inputs<C> = ToyLeafInputs<C>;
        type Outputs<C> = ToyOutputs<C>;

        fn new(shape: usize) -> Self {
            Self(ToySymbolic::new(shape))
        }

        fn id() -> JoltRelationId {
            TOY_RELATION
        }

        fn rounds(&self) -> usize {
            self.0.rounds()
        }

        fn degree(&self) -> usize {
            self.0.degree()
        }

        fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
            opening(virt(JoltVirtualPolynomial::LookupOutput))
        }

        impl_flat_output_expression!();

        fn factored_output_expression<F: Ring>(&self) -> JoltFactoredExpr<F> {
            self.0.factored_output_expression::<F>()
        }
    }

    #[derive(Clone)]
    struct ToyLeafRelation<F: JoltField> {
        symbolic: ToyLeafSymbolic,
        reference_point: Vec<F>,
    }

    impl<F: JoltField> ConcreteSumcheck<F> for ToyLeafRelation<F> {
        type Symbolic = ToyLeafSymbolic;

        fn symbolic(&self) -> &ToyLeafSymbolic {
            &self.symbolic
        }

        fn derive_opening_points(
            &self,
            sumcheck_point: &[F],
            _input_points: &ToyLeafInputs<Vec<F>>,
        ) -> Result<ToyOutputs<Vec<F>>, VerifierError> {
            let point = sumcheck_point.to_vec();
            Ok(ToyOutputs {
                a: point.clone(),
                b: point.clone(),
                instruction_ra: vec![point.clone(), point.clone()],
                c: point,
                untrusted: None,
            })
        }

        fn derive_output_term(
            &self,
            id: &JoltDerivedId,
            _input_points: &ToyLeafInputs<Vec<F>>,
            output_points: &ToyOutputs<Vec<F>>,
            _challenges: &ToyChallenges<F>,
        ) -> Result<F, VerifierError> {
            match id {
                JoltDerivedId::Test => {
                    Ok(EqPolynomial::new(self.reference_point.clone()).evaluate(output_points.a()))
                }
                _ => Err(VerifierError::MissingStageClaimDerived { id: (*id).into() }),
            }
        }
    }

    #[test]
    fn construction_rejects_consumed_claim_that_is_a_leaf() {
        let challenges =
            ToyChallenges::from_transcript_values([Fr::from_u64(5)].into_iter()).unwrap();
        let claims = ToyLeafInputs {
            total: Fr::from_u64(0),
        };
        let points = ToyLeafInputs {
            total: vec![Fr::from_u64(9); ROUNDS],
        };
        let relation = ToyLeafRelation {
            symbolic: ToyLeafSymbolic::new(ROUNDS),
            reference_point: reference_point(),
        };
        let leaf_id = virt(JoltVirtualPolynomial::LookupOutput);
        assert!(matches!(
            NaiveSumcheckProver::new(
                &ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
                opening_tables(),
                derived_tables(&reference_point()),
                BindingOrder::HighToLow,
            ),
            Err(KernelError::ConsumedClaimShadowed { id }) if id == leaf_id.into(),
        ));
    }
}
