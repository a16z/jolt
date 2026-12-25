//! Optimized instruction claim reduction (stage 2).
//!
//! The eager kernel combines five operands into `C(j) = Σ_i γ^i·o_i(j)` and
//! binds only `C`. Gruen factoring avoids a dense eq table. One split-eq row
//! walk recovers the five output claims at the bound point. `with_scanner`
//! instead binds the five columns through the prefix–suffix kernel in
//! `optimized::claim_reduction`.

use crate::optimized::support::eq_round_error;
use jolt_claims::protocols::jolt::relations::claim_reductions::instruction::InstructionClaimReductionOutputClaims;
use jolt_claims::protocols::jolt::{InstructionClaimReductionPublic, JoltDerivedId};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, Polynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
#[cfg(feature = "parallel")]
use jolt_utils::par_collect_windows;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;
use jolt_witness::witnesses::{
    LeftInstructionInput, LeftLookupOperand, LookupOutput, RightInstructionInput,
    RightLookupOperand,
};
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::sync::Arc;

use super::claim_reduction::{ClaimReductionKernel, ClaimReductionScanner};
use super::prefix_product::PrefixColumn;
use super::stage2_openings::Stage2Openings;
use super::support::{
    fallible_collect_bytes, pin_derived_term, BundleStore, GruenRoundMessage, RoundProgress,
};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// The five reduced tables, in output-claim declaration order.
const NUM_TABLES: usize = 5;

/// One cycle's five reduced instruction operands as native scalars — the
/// compact backing of the γ-combined table build and the post-hoc
/// output-claim walk.
#[derive(Clone, Copy, Debug, PartialEq, WitnessBundle)]
pub struct InstructionOperandRow {
    pub lookup_output: LookupOutput,
    pub left_lookup_operand: LeftLookupOperand,
    pub right_lookup_operand: RightLookupOperand,
    pub left_instruction_input: LeftInstructionInput,
    pub right_instruction_input: RightInstructionInput,
}

impl InstructionOperandRow {
    /// The row's five operand values as field elements, in output-claim
    /// declaration order — the exact entries the dense reduced tables hold.
    #[inline]
    fn field_values<F: JoltField>(&self) -> [F; NUM_TABLES] {
        [
            F::from_u64(self.lookup_output.0),
            F::from_u64(self.left_lookup_operand.0),
            F::from_u128(self.right_lookup_operand.0),
            F::from_u64(self.left_instruction_input.0),
            F::from_i128(self.right_instruction_input.0),
        ]
    }
}

pub struct OptimizedInstructionClaimReduction;

impl OptimizedInstructionClaimReduction {
    /// Bind the five columns by prefix and suffix when the backend can
    /// reduce them in two scans without materializing the combined table.
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: ClaimReductionScanner<F, NUM_TABLES>>(
        inputs: ProverInputs<'_, F, InstructionClaimReduction<F>>,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionClaimReduction<F>>>, KernelError<F>>
    {
        Ok(Box::new(ClaimReductionKernel::<F, S, NUM_TABLES>::new(
            inputs.relation.rounds(),
            inputs.relation.tau_low(),
            inputs.challenges.gamma,
            scanner,
        )?))
    }

    /// Construction allowance over `2^log_t` cycles, or `None` past
    /// `usize::MAX`. The fallible-collect bound covers the combined prefix
    /// table; parallel materialization fills its destination directly.
    /// Not counted: the row store, a handle on the witness's rows when it
    /// has one.
    pub fn construction_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        fallible_collect_bytes::<F>(1usize.checked_shl(u32::try_from(log_t).ok()?)?)
    }

    /// Peak bytes over `2^log_t` cycles, `log_t >= 1`, from the end of
    /// `prepare` through the output walk, or `None` past `usize::MAX`: the
    /// combined table bounded by `T` entries, its split-eq tables
    /// ([`GruenSplitEqPolynomial::low_to_high_bytes`]) and `log_t` challenge
    /// slots, plus the larger of the buffer the table's first in-place shrink
    /// allocates ([`Polynomial::in_place_shrink_len`]) and the output walk's
    /// reversed challenges and two eq tables. Both windows keep the table's
    /// full capacity counted. Not counted: the row store, a handle on the
    /// witness's rows when it has one; the round messages.
    pub fn post_prepare_peak_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        let pow2 = |bits: usize| 1usize.checked_shl(u32::try_from(bits).ok()?);
        let cycles = pow2(log_t)?;
        let walk = log_t
            .checked_add(pow2(log_t / 2)?)?
            .checked_add(pow2(log_t.div_ceil(2))?)?;
        cycles
            .checked_add(log_t)?
            .checked_add(Polynomial::<F>::in_place_shrink_len(cycles).max(walk))?
            .checked_mul(size_of::<F>())?
            .checked_add(GruenSplitEqPolynomial::<F>::low_to_high_bytes(log_t)?)
    }
}

impl<F: JoltField> PrepareKernel<F, InstructionClaimReduction<F>>
    for OptimizedInstructionClaimReduction
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionClaimReduction<F>>>, KernelError<F>>
    {
        let cycles = 1usize << inputs.relation.tau_low().len();
        let rows = BundleStore::resolve(witness, cycles)?;
        let shared = Stage2Openings::shared(session, &rows, cycles);
        Ok(Box::new(
            OptimizedInstructionClaimReductionKernel::new(
                inputs.relation.tau_low(),
                rows,
                inputs.challenges.gamma,
            )?
            .with_shared_openings(shared),
        ))
    }
}

struct CombineCoefficients<F> {
    gamma_powers: [F; NUM_TABLES],
    right_lookup_hi: F,
    /// `(lo, hi)` coefficient pairs for the signed lane: `.0` negative, `.1`
    /// positive.
    right_input_coeffs: ((F, F), (F, F)),
}

impl<F: JoltField> CombineCoefficients<F> {
    fn new(gamma: F) -> Self {
        let gamma_sqr = gamma * gamma;
        let gamma_powers = [
            F::one(),
            gamma,
            gamma_sqr,
            gamma_sqr * gamma,
            gamma_sqr * gamma_sqr,
        ];
        let shift_64 = F::from_u128(1u128 << 64);
        let right_lookup_hi = gamma_powers[2] * shift_64;
        let right_input_coeffs = {
            let positive = (gamma_powers[4], gamma_powers[4] * shift_64);
            ((-positive.0, -positive.1), positive)
        };
        Self {
            gamma_powers,
            right_lookup_hi,
            right_input_coeffs,
        }
    }

    #[inline]
    fn combine(&self, row: &InstructionOperandRow) -> F {
        let mut acc = F::Accumulator::default();
        acc.fmadd_u64(self.gamma_powers[0], row.lookup_output.0);
        acc.fmadd_u64(self.gamma_powers[1], row.left_lookup_operand.0);
        let right_lookup = row.right_lookup_operand.0;
        acc.fmadd_u64(self.gamma_powers[2], right_lookup as u64);
        acc.fmadd_u64(self.right_lookup_hi, (right_lookup >> 64) as u64);
        acc.fmadd_u64(self.gamma_powers[3], row.left_instruction_input.0);
        let right_input = row.right_instruction_input.0;
        let magnitude = right_input.unsigned_abs();
        let (lo, hi) = if right_input < 0 {
            self.right_input_coeffs.0
        } else {
            self.right_input_coeffs.1
        };
        acc.fmadd_u64(lo, magnitude as u64);
        acc.fmadd_u64(hi, (magnitude >> 64) as u64);
        acc.reduce()
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct OptimizedInstructionClaimReductionKernel<F: JoltField> {
    progress: RoundProgress,
    /// The γ-combined operand table `C(j) = Σ_i γ^i·o_i(j)` — the only bound
    /// table (the summand is linear in the five operands).
    combined: PrefixColumn<F>,
    prefix_cycles: usize,
    rows: BundleStore<InstructionOperandRow>,
    /// The opening walk shared with the batch's product remainder.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    shared_openings: Option<Arc<Stage2Openings<F>>>,
    gruen: GruenSplitEqPolynomial<F>,
    bound_challenges: Vec<F>,
}

impl<F: JoltField> OptimizedInstructionClaimReductionKernel<F> {
    pub(crate) fn with_shared_openings(mut self, shared: Option<Arc<Stage2Openings<F>>>) -> Self {
        self.shared_openings = shared;
        self
    }

    pub(crate) fn new(
        tau_low: &[F],
        rows: BundleStore<InstructionOperandRow>,
        gamma: F,
    ) -> Result<Self, KernelError<F>> {
        Self::with_combined(tau_low, rows, gamma, |_, prefix_cycles, _, cell| {
            Self::collect_combined(prefix_cycles, cell)
        })
    }

    pub(crate) fn collect_combined(
        prefix_cycles: usize,
        cell: &(dyn Fn(usize) -> Result<F, WitnessError> + Sync),
    ) -> Result<Vec<F>, KernelError<F>> {
        #[cfg(feature = "parallel")]
        {
            Ok(par_collect_windows(prefix_cycles, cell)?)
        }
        #[cfg(not(feature = "parallel"))]
        {
            Ok((0..prefix_cycles).map(cell).collect::<Result<_, _>>()?)
        }
    }

    /// Passes the split-eq state, prefix length, suffix value, and per-cycle evaluator to `materialize`.
    /// Return the whole prefix, or an empty vector if the device will restore it before the first host round.
    pub(crate) fn with_combined(
        tau_low: &[F],
        rows: BundleStore<InstructionOperandRow>,
        gamma: F,
        materialize: impl FnOnce(
            &GruenSplitEqPolynomial<F>,
            usize,
            F,
            &(dyn Fn(usize) -> Result<F, WitnessError> + Sync),
        ) -> Result<Vec<F>, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
        let log_t = tau_low.len();
        if let BundleStore::Retained(rows) = &rows {
            if rows.len() != 1 << log_t {
                return Err(KernelError::TableSizeMismatch {
                    table: "instruction claim-reduction operand rows".to_owned(),
                    expected: 1 << log_t,
                    got: rows.len(),
                });
            }
        }
        let coefficients = CombineCoefficients::new(gamma);
        let cycles = 1usize << log_t;
        let access = rows.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        let tail = coefficients.combine(&access.row(prefix_cycles.min(cycles - 1))?);
        let gruen = GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh);
        let combined = materialize(&gruen, prefix_cycles, tail, &|j| {
            Ok(coefficients.combine(&access.row(j)?))
        })?;
        Ok(Self {
            progress: RoundProgress::new(log_t),
            combined: PrefixColumn {
                values: combined,
                tail: [tail; 2],
            },
            prefix_cycles,
            rows,
            shared_openings: None,
            gruen,
            bound_challenges: Vec::with_capacity(log_t),
        })
    }

    fn operand_claims(&self) -> Result<[F; NUM_TABLES], WitnessError> {
        let reversed: Vec<F> = self.bound_challenges.iter().rev().copied().collect();
        if let Some(values) = self
            .shared_openings
            .as_ref()
            .and_then(|shared| shared.at(&reversed))
        {
            return Ok([
                values.lookup_output,
                values.left_lookup_operand,
                values.right_lookup_operand,
                values.left_instruction_input,
                values.right_instruction_input,
            ]);
        }
        let split = reversed.len() / 2;
        let (r_hi, r_lo) = reversed.split_at(split);
        let e_hi = EqPolynomial::<F>::evals(r_hi, None);
        let e_lo = EqPolynomial::<F>::evals(r_lo, None);
        let lo_len = e_lo.len();
        let access = self.rows.access();

        let block = |idx_hi: usize| -> Result<[F; NUM_TABLES], WitnessError> {
            let mut lookup_output = F::Accumulator::default();
            let mut left_lookup = F::Accumulator::default();
            let mut right_lookup = F::Accumulator::default();
            let mut left_input = F::Accumulator::default();
            let mut right_input = F::SignedProductAccumulator::default();
            let start = idx_hi * lo_len;
            for (offset, &weight) in e_lo.iter().take(self.prefix_cycles - start).enumerate() {
                let row = access.row(start + offset)?;
                lookup_output.fmadd_u64(weight, row.lookup_output.0);
                left_lookup.fmadd_u64(weight, row.left_lookup_operand.0);
                right_lookup.fmadd_u128(weight, row.right_lookup_operand.0);
                left_input.fmadd_u64(weight, row.left_instruction_input.0);
                right_input.fmadd_i128(weight, row.right_instruction_input.0);
            }
            let e_hi_eval = e_hi[idx_hi];
            Ok([
                lookup_output.reduce(),
                left_lookup.reduce(),
                right_lookup.reduce(),
                left_input.reduce(),
                right_input.reduce(),
            ]
            .map(|sum| e_hi_eval * sum))
        };
        let merge = |mut left: [F; NUM_TABLES], right: [F; NUM_TABLES]| {
            for (left, right) in left.iter_mut().zip(right) {
                *left += right;
            }
            left
        };

        let blocks = self.prefix_cycles.div_ceil(lo_len);
        #[cfg(feature = "parallel")]
        let mut folded = (0..blocks).into_par_iter().map(block).try_reduce(
            || [F::zero(); NUM_TABLES],
            |left, right| Ok(merge(left, right)),
        )?;
        #[cfg(not(feature = "parallel"))]
        let mut folded = {
            let mut folded = [F::zero(); NUM_TABLES];
            for idx_hi in 0..blocks {
                folded = merge(folded, block(idx_hi)?);
            }
            folded
        };
        let tail = access
            .row(self.prefix_cycles.min((1usize << reversed.len()) - 1))?
            .field_values::<F>();
        let mass = EqPolynomial::<F>::suffix_sum(&reversed, self.prefix_cycles);
        for (sum, value) in folded.iter_mut().zip(tail) {
            *sum += mass * value;
        }
        Ok(folded)
    }

    /// `s(t) = ℓ(t) · Σ_y E(y) · combo(t, y)` at `t ∈ {0, 1, 2}`, with the
    /// γ-combination folded before the point interpolation (exact by
    /// linearity of binding).
    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        const POINTS: usize = 3;
        let combined = &self.combined;
        let prefix_pairs = combined.values.len().div_ceil(2);
        let mut q_evals = self.gruen.par_fold_out_in_prefix(
            prefix_pairs,
            || [F::zero(); POINTS],
            |acc, row, _x_in, e_in| {
                let (lo, hi) = combined.pair(row);
                let step = hi - lo;
                let mut eval = lo;
                for value in acc.iter_mut() {
                    *value += e_in * eval;
                    eval += step;
                }
            },
            |_x_out, e_out, mut acc| {
                for value in &mut acc {
                    *value *= e_out;
                }
                acc
            },
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(&b) {
                    *a += *b;
                }
                a
            },
        );

        let tail_mass = self.gruen.suffix_weight(prefix_pairs) * combined.tail[0];
        for value in &mut q_evals {
            *value += tail_mass;
        }
        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_round_poly(&mut q_evals, previous_claim, round)
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.progress.bound();
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        let _ = self.combined.bind(challenge);
        self.bound_challenges.push(challenge);
        self.progress.advance();
        Ok(())
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> OptimizedInstructionClaimReductionKernel<F> {
    /// The five operand weights of the combined table in claim order, then
    /// the right lookup operand's weight on its high 64 bits: what a backend
    /// combining the operand columns itself applies.
    pub(crate) fn operand_weights(gamma: F) -> [F; 6] {
        let coefficients = CombineCoefficients::new(gamma);
        let [lookup_output, left_lookup, right_lookup, left_input, right_input] =
            coefficients.gamma_powers;
        [
            lookup_output,
            left_lookup,
            right_lookup,
            left_input,
            right_input,
            coefficients.right_lookup_hi,
        ]
    }

    pub(crate) fn metal_weights(&self) -> (&[F], &[F]) {
        (self.gruen.e_in_current(), self.gruen.e_out_current())
    }

    /// Binds the split-eq state only; the combined table binds on the device.
    pub(crate) fn metal_bind_offloaded(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.progress.bound();
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.bound_challenges.push(challenge);
        self.progress.advance();
        Ok(())
    }

    /// The round polynomial from the device's `Σ_y E(y)·(C(1, y) − C(0, y))`:
    /// the inner sum is linear in `t`, so the previous claim
    /// `ℓ(0)·q(0) + ℓ(1)·q(1)` fixes `q(0)`.
    pub(crate) fn metal_message(
        &self,
        slope: F,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let gruen = self.gruen.round().ok_or_else(|| eq_round_error(round))?;
        let (l_zero, l_one) = gruen.linear_evals();
        let inverse = (l_zero + l_one)
            .inverse()
            .ok_or(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual: F::zero(),
            })?;
        let q_zero = (previous_claim - l_one * slope) * inverse;
        let q_one = q_zero + slope;
        gruen.checked_round_poly(&mut [q_zero, q_one, q_one + slope], previous_claim, round)
    }

    pub(crate) fn metal_restore_dense(&mut self, values: Vec<F>) {
        self.combined = PrefixColumn {
            values,
            tail: [F::zero(); 2],
        };
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>>
    for OptimizedInstructionClaimReductionKernel<F>
{
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(self.message(round, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        Ok(self.bind(bind)?)
    }
}

fn instruction_claims<F>(
    [lookup_output, left_lookup_operand, right_lookup_operand, left_instruction_input, right_instruction_input]: [F; NUM_TABLES],
) -> InstructionClaimReductionOutputClaims<F> {
    InstructionClaimReductionOutputClaims {
        lookup_output,
        left_lookup_operand,
        right_lookup_operand,
        left_instruction_input,
        right_instruction_input,
    }
}

fn pin_instruction_eq<F: JoltField>(
    relation: &InstructionClaimReduction<F>,
    input_points: &SumcheckInputPoints<F, InstructionClaimReduction<F>>,
    output_points: &SumcheckOutputPoints<F, InstructionClaimReduction<F>>,
    challenges: &ConcreteSumcheckChallenges<F, InstructionClaimReduction<F>>,
    scalar: F,
) -> Result<(), SumcheckKernelError<F>> {
    let id = JoltDerivedId::from(InstructionClaimReductionPublic::EqSpartan);
    pin_derived_term(
        relation,
        id,
        input_points,
        output_points,
        challenges,
        scalar,
    )
}

impl<F: JoltField> SumcheckKernel<F> for OptimizedInstructionClaimReductionKernel<F> {
    type Relation = InstructionClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        self.operand_claims().map(instruction_claims).map_err(|_| {
            SumcheckKernelError::InvariantViolation {
                reason: "instruction operand walk re-extraction failed after the rounds",
            }
        })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        pin_instruction_eq(
            relation,
            input_points,
            output_points,
            challenges,
            self.gruen.current_scalar(),
        )
    }
}

impl<F: JoltField, S: ClaimReductionScanner<F, NUM_TABLES>> SumcheckKernel<F>
    for ClaimReductionKernel<F, S, NUM_TABLES>
{
    type Relation = InstructionClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.bound_values().map(instruction_claims)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        pin_instruction_eq(
            relation,
            input_points,
            output_points,
            challenges,
            self.bound_eq()?,
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::collections::BTreeMap;

    use jolt_claims::protocols::jolt::geometry::claim_reductions::instruction::{
        left_instruction_input_reduced, left_lookup_operand_reduced, lookup_output_reduced,
        right_instruction_input_reduced, right_lookup_operand_reduced,
    };
    use jolt_claims::protocols::jolt::relations::claim_reductions::instruction::{
        InstructionClaimReductionChallenges, InstructionClaimReductionInputClaims,
    };
    use jolt_claims::protocols::jolt::{
        InstructionClaimReductionPublic, JoltDerivedId, TraceDimensions,
    };
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField, Ring};
    use jolt_poly::{BindingOrder, Polynomial};
    use jolt_sumcheck::ProveRounds;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;

    use jolt_witness::witnesses::{
        LeftInstructionInput, LeftLookupOperand, LookupOutput, RightInstructionInput,
        RightLookupOperand,
    };

    use crate::reference::views::eq_table;
    use crate::{NaiveSumcheckProver, ProverInputs, SumcheckKernel};

    use super::{BundleStore, InstructionOperandRow, OptimizedInstructionClaimReductionKernel};

    fn fr(value: u64) -> Fr {
        Fr::from_u64(value)
    }

    fn challenge(round: usize) -> Fr {
        fr(0xA5A5_1234_DEAD_BEEF ^ (round as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x33)
    }

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn assert_parity(log_t: usize, seed: u64, suffix: Option<(usize, bool)>) {
        let mut state = seed;
        let mut rows: Vec<InstructionOperandRow> = (0..1usize << log_t)
            .map(|_| InstructionOperandRow {
                lookup_output: LookupOutput(splitmix(&mut state)),
                left_lookup_operand: LeftLookupOperand(splitmix(&mut state)),
                right_lookup_operand: RightLookupOperand(
                    (u128::from(splitmix(&mut state)) << 64) | u128::from(splitmix(&mut state)),
                ),
                left_instruction_input: LeftInstructionInput(splitmix(&mut state)),
                right_instruction_input: RightInstructionInput(
                    i128::from(splitmix(&mut state) as i64) - (1i128 << 64),
                ),
            })
            .collect();
        if let Some((prefix, zero)) = suffix {
            let tail = if zero {
                InstructionOperandRow {
                    lookup_output: LookupOutput(0),
                    left_lookup_operand: LeftLookupOperand(0),
                    right_lookup_operand: RightLookupOperand(0),
                    left_instruction_input: LeftInstructionInput(0),
                    right_instruction_input: RightInstructionInput(0),
                }
            } else {
                rows[rows.len() - 1]
            };
            rows[prefix..].fill(tail);
        }
        let tables: Vec<Vec<Fr>> = (0..5)
            .map(|i| rows.iter().map(|row| row.field_values::<Fr>()[i]).collect())
            .collect();
        let tau_low: Vec<Fr> = (0..log_t).map(|i| fr(500 + 41 * i as u64)).collect();
        let gamma = fr(0xC0FF_EE11);
        let relation =
            InstructionClaimReduction::<Fr>::new(TraceDimensions::new(log_t), tau_low.clone());

        let ids = [
            lookup_output_reduced(),
            left_lookup_operand_reduced(),
            right_lookup_operand_reduced(),
            left_instruction_input_reduced(),
            right_instruction_input_reduced(),
        ];
        let opening_tables: BTreeMap<_, _> = ids
            .into_iter()
            .zip(&tables)
            .map(|(id, values)| (id, Polynomial::new(values.clone())))
            .collect();
        let derived_tables = BTreeMap::from([(
            JoltDerivedId::from(InstructionClaimReductionPublic::EqSpartan),
            Polynomial::new(eq_table(&tau_low)),
        )]);
        let input_claims = InstructionClaimReductionInputClaims {
            lookup_output: fr(0),
            left_lookup_operand: fr(0),
            right_lookup_operand: fr(0),
            left_instruction_input: fr(0),
            right_instruction_input: fr(0),
        };
        let input_points = InstructionClaimReductionInputClaims {
            lookup_output: Vec::new(),
            left_lookup_operand: Vec::new(),
            right_lookup_operand: Vec::new(),
            left_instruction_input: Vec::new(),
            right_instruction_input: Vec::new(),
        };
        let challenges = InstructionClaimReductionChallenges { gamma };
        let inputs = ProverInputs {
            relation: &relation,
            claims: &input_claims,
            points: &input_points,
            challenges: &challenges,
        };
        let mut reference = NaiveSumcheckProver::new(
            &inputs,
            opening_tables,
            derived_tables,
            BindingOrder::LowToHigh,
        )
        .unwrap();

        let mut optimized = OptimizedInstructionClaimReductionKernel::new(
            &tau_low,
            BundleStore::Retained(rows),
            gamma,
        )
        .unwrap();

        let eq = eq_table(&tau_low);
        let gamma_powers = [
            fr(1),
            gamma,
            gamma * gamma,
            gamma * gamma * gamma,
            gamma * gamma * gamma * gamma,
        ];
        let mut claim = fr(0);
        for j in 0..1usize << log_t {
            let mut combo = fr(0);
            for (table, power) in tables.iter().zip(&gamma_powers) {
                combo += *power * table[j];
            }
            claim += eq[j] * combo;
        }

        let rounds = reference.num_rounds();
        assert_eq!(rounds, optimized.num_rounds());
        for round in 0..rounds {
            let bind = round.checked_sub(1).map(challenge);
            let reference_poly = reference.prove_round(bind, round, claim).unwrap();
            let optimized_poly = optimized.prove_round(bind, round, claim).unwrap();
            assert_eq!(
                reference_poly.coefficients(),
                optimized_poly.coefficients(),
                "round {round} polynomial mismatch (log_t={log_t})"
            );
            claim = reference_poly.evaluate(challenge(round));
        }
        reference.finish_rounds(challenge(rounds - 1)).unwrap();
        optimized.finish_rounds(challenge(rounds - 1)).unwrap();

        let reference_outputs = reference.output_claims(&input_claims).unwrap();
        let optimized_outputs = optimized.output_claims(&input_claims).unwrap();
        assert_eq!(reference_outputs, optimized_outputs);

        let sumcheck_point: Vec<Fr> = (0..rounds).map(challenge).collect();
        let output_points = relation
            .derive_opening_points(&sumcheck_point, &input_points)
            .unwrap();
        optimized
            .validate_derived_tables(&relation, &input_points, &output_points, &challenges)
            .unwrap();
    }

    #[test]
    fn parity_even_log_t() {
        assert_parity(4, 7, None);
    }

    #[test]
    fn parity_odd_log_t() {
        assert_parity(3, 99, None);
    }
    #[test]
    fn constant_suffix_rounds_and_claims_match_reference() {
        for prefix in [0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64] {
            for zero in [false, true] {
                assert_parity(6, 103, Some((prefix, zero)));
            }
        }
    }

    fn check_operand_claims_at_scalar_boundaries<F: JoltField>() {
        let unsigned = [0, 1, u128::MAX, 1u128 << 127, (1u128 << 64) + 7];
        let signed = [0, 1, -1, i128::MIN, i128::MAX, -(1i128 << 64)];
        let original: Vec<_> = (0..32)
            .map(|i| InstructionOperandRow {
                lookup_output: LookupOutput(u64::MAX - i as u64),
                left_lookup_operand: LeftLookupOperand(i as u64),
                right_lookup_operand: RightLookupOperand(unsigned[i % unsigned.len()]),
                left_instruction_input: LeftInstructionInput(1u64 << (i % 64)),
                right_instruction_input: RightInstructionInput(signed[i % signed.len()]),
            })
            .collect();
        let points = [
            [0, 1, 0, 1, 0],
            [2, 3, 5, 7, 11],
            [u128::MAX - 7, 3, u128::MAX - 19, 7, 11],
        ];
        for prefix in [0, 1, 7, 8, 9, 31, 32] {
            let mut rows = original.clone();
            rows[prefix..].fill(original[31]);
            for point in points {
                let point = point.map(F::from_u128);
                let weights = eq_table(&point);
                let expected: [F; 5] = std::array::from_fn(|column| {
                    weights
                        .iter()
                        .zip(&rows)
                        .map(|(weight, row)| *weight * row.field_values::<F>()[column])
                        .sum()
                });
                let mut kernel = OptimizedInstructionClaimReductionKernel::new(
                    &[F::from_u64(13); 5],
                    BundleStore::Retained(rows.clone()),
                    F::from_u64(17),
                )
                .unwrap();
                kernel.bound_challenges = point.into_iter().rev().collect();
                assert_eq!(kernel.operand_claims().unwrap(), expected);
            }
        }
    }

    #[test]
    fn operand_claims_match_dense_evaluation_at_scalar_boundaries() {
        check_operand_claims_at_scalar_boundaries::<Fr>();
        #[cfg(feature = "akita")]
        check_operand_claims_at_scalar_boundaries::<Prime128Offset6A23801F>();
    }
}
