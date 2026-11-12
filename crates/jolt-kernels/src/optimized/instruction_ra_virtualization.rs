//! Optimized instruction RA virtualization (stage 6b) kernel.
//!
//! The summand is `eq(r_cycle, j) · Σ_v γ^v · Π_{i<N} ra_{N·v+i}(chunk_i, j)`
//! over the cycle domain. The reference kernel materializes every committed
//! one-hot `(K × T)` grid through `oracle_table` and address-folds it (`K·T`
//! multiply-adds per committed chunk), then interprets the relation
//! expression through the naive prover. This kernel exploits the one-hot
//! structure instead: each committed `InstructionRa` chunk is a point mass at
//! that chunk of the cycle's 128-bit lookup index, so the address-folded
//! value is a single eq-table lookup,
//!
//! `ra_i(r_chunk_i, j) = eq(r_chunk_i, chunk_i(k_j)) = eq_table_i[chunk_i(k_j)]`
//!
//! — `T` lookups per committed chunk instead of a `K × T` grid walk, and no
//! grid materialization at all. The per-cycle lookup indices are reclaimed
//! from the [`ProofSession`] through `SharedInstructionRows` when the stage-5
//! optimized kernel already collected them, or collected fresh otherwise.
//!
//! Round messages use the Gruen split-eq factorization: `eq(r_cycle, ·)` is
//! never materialized or bound as a `T`-sized table; each round computes the
//! inner factor `q(t) = Σ_y E_out·E_in · Σ_v γ^v Π_i ra(t, y)` on the grid
//! `[1, …, N−1, ∞]` with deferred-reduction accumulation (per-batch `γ^v`
//! pre-scaled into the batch's first table, so the row loop is pure
//! products), recovers `q(0)` from `s(0) + s(1) = previous_claim`, and
//! recomposes `s = ℓ · q` (legacy `compute_mles_product_sum` /
//! `finish_mles_product_sum_from_evals`). The emitted coefficient vector is
//! the unique degree-`(N+1)` polynomial through the same values the naive
//! prover interpolates, so round polynomials and output claims are
//! byte-identical (field arithmetic is exact under any regrouping, and
//! deferred reduction is exact mod `p`).
//!
//! The bound eq factor is pinned to the verifier's scalar path by
//! [`validate_derived_tables`](crate::SumcheckKernel::validate_derived_tables):
//! the fully-bound Gruen scalar must equal `derive_output_term(EqCycle)`,
//! exactly as the naive tier's bound `EqCycle` table is checked.

use crate::optimized::support::eq_round_error;
mod categorical;
#[cfg(feature = "metal")]
pub(crate) mod metal;

use std::sync::Arc;

use super::instruction_read_raf::LookupIndexChunks;
use super::lazy_ra::LazyFoldedRa;
use super::support::{
    accumulate_product_grid, map_indices, pin_derived_term, product_grid_scratch_len,
    GruenRoundMessage, RoundProgress, MAX_GRID_FACTORS,
};
use crate::constant_suffix::ConstantSuffix;
use crate::instruction_rows::InstructionCycleRow;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_claims::protocols::jolt::geometry::dimensions::committed_address_chunks;
use jolt_claims::protocols::jolt::relations::instruction::InstructionRaVirtualizationOutputClaims;
use jolt_claims::protocols::jolt::{InstructionRaVirtualizationPublic, JoltDerivedId};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
use jolt_witness::JoltWitnessPlane;

pub struct OptimizedInstructionRaVirtualization;

impl<F: JoltField> PrepareKernel<F, InstructionRaVirtualization<F>>
    for OptimizedInstructionRaVirtualization
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionRaVirtualization<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionRaVirtualization<F>>>, KernelError<F>>
    {
        Ok(Box::new(
            OptimizedInstructionRaVirtualizationKernel::prepare(session, witness, inputs)?,
        ))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct OptimizedInstructionRaVirtualizationKernel<F: JoltField> {
    progress: RoundProgress,
    num_committed_per_virtual: usize,
    /// Inverse batch weights for active columns, and one for disabled columns
    /// retained unscaled so their final opening values remain available.
    opening_unscale: Vec<F>,
    active_virtuals: usize,
    /// Address-folded committed RA selectors, one per committed chunk:
    /// `folded[i][j] = eq(r_chunk_i, chunk_i(k_j))` — with each virtual
    /// batch's first table pre-scaled by `γ^v` so the round loop needs no
    /// batching multiplies — served lazily off the shared rows for the
    /// first four binds instead of `N × T` dense.
    folded_ra: Option<LazyFoldedRa<F, LookupIndexChunks>>,
    gruen: GruenSplitEqPolynomial<F>,
}

impl<F: JoltField> OptimizedInstructionRaVirtualizationKernel<F> {
    fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionRaVirtualization<F>>,
    ) -> Result<Self, KernelError<F>> {
        let relation = inputs.relation;
        let cycles = 1usize << relation.dimensions().log_t();
        let rows = InstructionCycleRow::shared(session, witness, cycles)?;
        Self::new(
            relation.dimensions().log_t(),
            relation.dimensions().num_virtual_ra_polys(),
            relation.dimensions().num_committed_per_virtual(),
            relation.instruction_address(),
            relation.instruction_read_raf_cycle(),
            relation.committed_chunk_bits(),
            rows,
            inputs.challenges.gamma,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors the relation accessors")]
    pub(crate) fn new(
        log_t: usize,
        num_virtual: usize,
        num_committed_per_virtual: usize,
        instruction_address: &[F],
        instruction_read_raf_cycle: &[F],
        committed_chunk_bits: usize,
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
    ) -> Result<Self, KernelError<F>> {
        let num_committed = num_virtual * num_committed_per_virtual;
        let chunks = committed_address_chunks(instruction_address, committed_chunk_bits);
        if chunks.len() != num_committed
            || instruction_address.len() != num_committed * committed_chunk_bits
        {
            return Err(KernelError::InvariantViolation {
                reason: "instruction address chunk count disagrees with the committed RA count",
            });
        }
        if committed_chunk_bits == 0 || committed_chunk_bits > 32 {
            return Err(KernelError::Unsupported {
                reason: "committed RA chunk width outside the supported one-hot range",
            });
        }
        if num_committed_per_virtual > MAX_GRID_FACTORS {
            return Err(KernelError::Unsupported {
                reason: "more committed RA chunks per virtual polynomial than the product grid \
                         supports",
            });
        }
        if rows.len() != 1 << log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "stage-6b instruction rows".to_owned(),
                expected: 1 << log_t,
                got: rows.len(),
            });
        }
        if instruction_read_raf_cycle.len() != log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "instruction read-RAF cycle point".to_owned(),
                expected: log_t,
                got: instruction_read_raf_cycle.len(),
            });
        }

        let gamma_inv = gamma.inverse().unwrap_or_else(F::one);
        let mut gamma_powers = Vec::with_capacity(num_virtual);
        let mut opening_unscale = Vec::with_capacity(num_virtual);
        let mut power = F::one();
        let mut power_inv = F::one();
        for _ in 0..num_virtual {
            gamma_powers.push(power);
            opening_unscale.push(power_inv);
            power *= gamma;
            power_inv *= gamma_inv;
        }

        // One eq table per committed chunk point (each `2^w` entries); the
        // point-mass fold stays lazy — one table lookup per gathered cycle —
        // instead of materializing `N × T` dense selectors up front. Each
        // virtual batch's `γ^v` weight rides in the batch's first table.
        let chunk_tables: Vec<Vec<F>> = map_indices(chunks.len(), |i| {
            let mut table = eq_table(&chunks[i]);
            if i % num_committed_per_virtual == 0 {
                let weight = gamma_powers[i / num_committed_per_virtual];
                if !weight.is_zero() && weight != F::one() {
                    for value in &mut table {
                        *value *= weight;
                    }
                }
            }
            table
        });
        let folded_ra = LazyFoldedRa::new(
            chunk_tables,
            LookupIndexChunks::new(rows, num_committed, committed_chunk_bits),
        );

        Ok(Self {
            progress: RoundProgress::new(log_t),
            num_committed_per_virtual,
            opening_unscale,
            active_virtuals: gamma_powers
                .iter()
                .take_while(|power| !power.is_zero())
                .count(),
            folded_ra: Some(folded_ra),
            gruen: GruenSplitEqPolynomial::new(instruction_read_raf_cycle, BindingOrder::LowToHigh),
        })
    }

    /// `s(t) = ℓ(t) · q(t)` with
    /// `q(t) = Σ_y E(y) · Σ_v γ^v Π_{i<N} ra_{N·v+i}(t, y)` (the `γ^v` live
    /// in the pre-scaled tables): `q` is evaluated on the grid
    /// `[1, …, N−1, ∞]` with deferred-reduction accumulation at every level
    /// (per-row product lanes, per-block `e_in` folds, cross-block `e_out`
    /// folds), `q(0)` is recovered from `s(0) + s(1) = previous_claim`, and
    /// [`jolt_poly::GruenRound::gruen_poly_from_evals`] recomposes the
    /// unique degree-`(N+1)` coefficient vector.
    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let n = self.num_committed_per_virtual;
        if n < 2 {
            return self.message_single_factor(round, previous_claim);
        }
        let folded_ra = self
            .folded_ra
            .as_ref()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "instruction RA host state",
            })?;
        let num_committed = folded_ra.num_polys();
        let paired = folded_ra.paired_lo_hi(num_committed);
        let gather = |row, pairs: &mut [(F, F)]| {
            if let Some(paired) = &paired {
                paired.gather(row, pairs);
            } else {
                folded_ra.lo_hi_all(row, pairs);
            }
        };
        let prefix_pairs = folded_ra.prefix_len().div_ceil(2);
        let constant_groups: Vec<_> = folded_ra
            .tail_values()
            .chunks_exact(n)
            .take(self.active_virtuals)
            .map(|values| (values, values.iter().copied().product::<F>()))
            .collect();
        let tail = constant_groups
            .iter()
            .map(|(_, product)| *product)
            .sum::<F>();
        let tail_mass = self.gruen.suffix_weight(prefix_pairs) * tail;

        struct Scratch<F: JoltField> {
            lanes: Vec<F::Accumulator>,
            row_lanes: Vec<F::Accumulator>,
            pairs: Vec<(F, F)>,
            evals: Vec<F>,
            steps: Vec<F>,
            grid: Vec<F>,
        }

        let block_lanes = if let Some(lanes) = self.categorical_lanes(prefix_pairs) {
            lanes
        } else {
            self.gruen.par_fold_out_in_prefix(
                prefix_pairs,
                || Scratch {
                    lanes: vec![F::Accumulator::default(); n],
                    row_lanes: vec![F::Accumulator::default(); n],
                    pairs: vec![(F::zero(), F::zero()); num_committed],
                    evals: vec![F::zero(); n],
                    steps: vec![F::zero(); n],
                    grid: vec![F::zero(); product_grid_scratch_len(n)],
                },
                |scratch, row, _x_in, e_in| {
                    gather(row, &mut scratch.pairs);
                    for lane in &mut scratch.row_lanes {
                        *lane = F::Accumulator::default();
                    }
                    for (group, pairs) in scratch
                        .pairs
                        .chunks_exact(n)
                        .take(self.active_virtuals)
                        .enumerate()
                    {
                        if let Some((values, product)) = constant_groups.get(group) {
                            if pairs
                                .iter()
                                .zip(*values)
                                .all(|((lo, hi), value)| lo == value && hi == value)
                            {
                                // Equal endpoints make this product constant; its
                                // degree-n coefficient (the last lane) is zero.
                                for lane in &mut scratch.row_lanes[..n - 1] {
                                    lane.add(*product);
                                }
                                continue;
                            }
                        }
                        for ((pair, eval), step) in pairs
                            .iter()
                            .zip(scratch.evals.iter_mut())
                            .zip(scratch.steps.iter_mut())
                        {
                            *eval = pair.1;
                            *step = pair.1 - pair.0;
                        }
                        accumulate_product_grid(
                            &scratch.evals,
                            &scratch.steps,
                            &mut scratch.row_lanes,
                            &mut scratch.grid,
                        );
                    }
                    for (lane, row_lane) in scratch.lanes.iter_mut().zip(&scratch.row_lanes) {
                        lane.fmadd(e_in, row_lane.reduce());
                    }
                },
                |_x_out, e_out, scratch| {
                    let mut out = vec![F::Accumulator::default(); n];
                    for (out, lane) in out.iter_mut().zip(scratch.lanes) {
                        out.fmadd(e_out, lane.reduce());
                    }
                    out
                },
                |mut a, b| {
                    for (a, b) in a.iter_mut().zip(b) {
                        a.merge(b);
                    }
                    a
                },
            )
        };

        let mut q_evals: Vec<F> = block_lanes.into_iter().map(|lane| lane.reduce()).collect();
        // Finite grid values receive the constant suffix; its leading
        // coefficient (the infinity evaluation) is zero.
        for value in q_evals.iter_mut().take(n - 1) {
            *value += tail_mass;
        }
        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom(&q_evals, previous_claim, round, || {
                tail_mass
                    + self.gruen.par_fold_out_in_prefix(
                        prefix_pairs,
                        || {
                            (
                                vec![(F::zero(), F::zero()); num_committed],
                                F::Accumulator::default(),
                            )
                        },
                        |(pairs, sum), row, _, weight| {
                            gather(row, pairs);
                            let value = pairs.chunks_exact(n).take(self.active_virtuals).fold(
                                F::zero(),
                                |sum, factors| {
                                    sum + factors
                                        .iter()
                                        .fold(F::one(), |product, pair| product * pair.0)
                                },
                            );
                            sum.fmadd(weight, value);
                        },
                        |_, weight, (_, sum)| weight * sum.reduce(),
                        |a, b| a + b,
                    )
            })
    }

    /// Degenerate `N = 1` geometry (virtual = committed): the grid recovery
    /// assumes `q(1)` is sampled, so fall back to explicit `t = 0..=2`
    /// sampling of the quadratic summand.
    fn message_single_factor(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let folded_ra = self
            .folded_ra
            .as_ref()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "instruction RA host state",
            })?;
        let num_committed = folded_ra.num_polys();
        let prefix_pairs = folded_ra.prefix_len().div_ceil(2);
        let tail = folded_ra
            .tail_values()
            .iter()
            .take(self.active_virtuals)
            .copied()
            .sum::<F>();
        let tail_mass = self.gruen.suffix_weight(prefix_pairs) * tail;
        let mut q_evals = self.gruen.par_fold_out_in_prefix(
            prefix_pairs,
            || ([F::zero(); 3], vec![(F::zero(), F::zero()); num_committed]),
            |(acc, pairs), row, _x_in, e_in| {
                folded_ra.lo_hi_all(row, pairs);
                let mut at_0 = F::zero();
                let mut at_1 = F::zero();
                let mut at_2 = F::zero();
                for (lo, hi) in pairs.iter().take(self.active_virtuals) {
                    at_0 += *lo;
                    at_1 += *hi;
                    at_2 += *hi + *hi - *lo;
                }
                acc[0] += e_in * at_0;
                acc[1] += e_in * at_1;
                acc[2] += e_in * at_2;
            },
            |_x_out, e_out, (mut acc, _)| {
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
        for value in &mut q_evals {
            *value += tail_mass;
        }

        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_round_poly(&mut q_evals, previous_claim, round)
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        self.folded_ra
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "instruction RA host state",
            })?
            .bind(challenge);
        self.advance_bind(challenge)?;
        Ok(())
    }

    fn advance_bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(self.progress.bound()))?
            .bind(challenge);
        self.progress.advance();
        Ok(())
    }
}

impl<F: JoltField> ProveRounds<F> for OptimizedInstructionRaVirtualizationKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        self.message(round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind)?;
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for OptimizedInstructionRaVirtualizationKernel<F> {
    type Relation = InstructionRaVirtualization<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionRaVirtualizationOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        // Unscale the batch-first tables' γ^v pre-scaling back to the
        // committed polynomials' claims.
        let mut committed_instruction_ra = self
            .folded_ra
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "instruction RA host state missing at extraction",
            })?
            .final_values();
        for (index, value) in committed_instruction_ra.iter_mut().enumerate() {
            if index % self.num_committed_per_virtual == 0 {
                *value *= self.opening_unscale[index / self.num_committed_per_virtual];
            }
        }
        Ok(InstructionRaVirtualizationOutputClaims {
            committed_instruction_ra,
        })
    }

    /// The Gruen scalar after full binding is the bound `EqCycle` value; pin
    /// it to the verifier's `derive_output_term`, exactly as the naive tier's
    /// materialized eq table is pinned.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let id = JoltDerivedId::from(InstructionRaVirtualizationPublic::EqCycle);
        pin_derived_term(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            self.gruen.current_scalar(),
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use crate::optimized::parity::ExceptionalEq;
    use std::sync::Arc;

    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;

    use jolt_claims::protocols::jolt::geometry::dimensions::committed_address_chunks;
    use jolt_claims::protocols::jolt::geometry::instruction::{
        committed_instruction_ra, InstructionRaVirtualizationDimensions,
    };
    use jolt_claims::protocols::jolt::relations::instruction::{
        InstructionRaVirtualizationChallenges, InstructionRaVirtualizationInputClaims,
    };
    use jolt_claims::protocols::jolt::{InstructionRaVirtualizationPublic, JoltDerivedId};
    use jolt_field::{Fr, Ring};
    use jolt_poly::{BindingOrder, Polynomial};
    use jolt_sumcheck::ProveRounds;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
    #[cfg(feature = "akita")]
    use jolt_witness::witnesses::FusedInc;
    use jolt_witness::witnesses::{InstructionRafFlag, LookupIndex, TableIndex};
    use jolt_witness::{FixedBackend, PolynomialEncoding, Shape};

    use crate::reference::instruction_read_raf::InstructionReadRafWitness;
    use crate::reference::views::{address_fold, eq_table};
    use crate::{
        KernelError, NaiveSumcheckProver, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    };

    use super::super::support::MAX_GRID_FACTORS;
    use super::super::testing::{with_ram_fixture, FixtureShape};
    use super::{OptimizedInstructionRaVirtualization, OptimizedInstructionRaVirtualizationKernel};
    use crate::instruction_rows::{
        InstructionCycleRow, SharedInstructionRows, SharedInstructionRowsWeak,
    };

    #[test]
    fn constant_suffix_matches_dense_rounds() {
        for prefix in [0, 1, 15, 16, 17, 31, 32, 33, 63] {
            for factors in [1, 2, 4, 8] {
                for exceptional in [None].into_iter().chain(ExceptionalEq::ALL.map(Some)) {
                    assert_parity_case(
                        6,
                        2,
                        factors,
                        2,
                        277,
                        true,
                        fr(31),
                        exceptional,
                        Some(prefix),
                    );
                }
            }
        }
    }

    fn pack(rows: &[InstructionReadRafWitness]) -> Vec<InstructionCycleRow> {
        rows.iter()
            .map(|row| {
                InstructionCycleRow::new(
                    row.lookup_index.0,
                    row.table_index.0,
                    row.raf_flag.0,
                    0,
                    None,
                    #[cfg(feature = "akita")]
                    FusedInc::default(),
                )
            })
            .collect()
    }

    fn fr(value: u64) -> Fr {
        Fr::from_u64(value)
    }

    fn challenge(round: usize) -> Fr {
        fr(0xD1B5_4A32_D192_ED03 ^ (round as u64).wrapping_mul(0x94D0_49BB_1331_11EB) ^ 3)
    }

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fixture_rows(log_t: usize, seed: u64) -> Vec<InstructionReadRafWitness> {
        let mut state = seed;
        (0..1usize << log_t)
            .map(|j| {
                let lookup_index = match j {
                    0 => 0u128,
                    1 => u128::MAX,
                    _ if (8..16).contains(&(j % 32)) => u128::from(splitmix(&mut state) & 3),
                    _ => ((splitmix(&mut state) as u128) << 64) | splitmix(&mut state) as u128,
                };
                InstructionReadRafWitness {
                    lookup_index: LookupIndex(lookup_index),
                    table_index: TableIndex(None),
                    raf_flag: InstructionRafFlag(false),
                }
            })
            .collect()
    }

    /// Builds the committed one-hot `(K × T)` grid for chunk `i` exactly as
    /// the trace backend serves it: address-major, hot at that chunk of the
    /// cycle's lookup index, every cycle hot.
    fn one_hot_grid(
        rows: &[InstructionReadRafWitness],
        chunk_index: usize,
        num_committed: usize,
        chunk_bits: usize,
    ) -> Vec<Fr> {
        let k = 1usize << chunk_bits;
        let t = rows.len();
        let shift = (num_committed - 1 - chunk_index) * chunk_bits;
        let mask = (1u128 << chunk_bits) - 1;
        let mut grid = vec![fr(0); k * t];
        for (j, row) in rows.iter().enumerate() {
            let hot = ((row.lookup_index.0 >> shift) & mask) as usize;
            grid[(hot * t) | j] = fr(1);
        }
        grid
    }

    /// Reference (naive prover over address-folded oracle grids, exactly as
    /// the reference `prepare` assembles it) vs the optimized kernel, same
    /// challenges: byte-equal round polynomials and output claims, and the
    /// optimized eq-scalar passes the derived-table cross-check.
    ///
    /// `with_session` builds the optimized kernel through the `prepare` slot
    /// with pre-parked stage-5 rows instead of direct construction,
    /// exercising the session take/park-back carry.
    fn assert_parity(
        log_t: usize,
        num_virtual: usize,
        per_virtual: usize,
        chunk_bits: usize,
        seed: u64,
        with_session: bool,
    ) {
        assert_parity_with_gamma(
            log_t,
            num_virtual,
            per_virtual,
            chunk_bits,
            seed,
            with_session,
            fr(0xFEED_5EED),
        );
    }

    fn assert_parity_with_gamma(
        log_t: usize,
        num_virtual: usize,
        per_virtual: usize,
        chunk_bits: usize,
        seed: u64,
        with_session: bool,
        gamma: Fr,
    ) {
        assert_parity_case(
            log_t,
            num_virtual,
            per_virtual,
            chunk_bits,
            seed,
            with_session,
            gamma,
            None,
            None,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test shape plus exceptional equality case"
    )]
    fn assert_parity_case(
        log_t: usize,
        num_virtual: usize,
        per_virtual: usize,
        chunk_bits: usize,
        seed: u64,
        with_session: bool,
        gamma: Fr,
        exceptional: Option<ExceptionalEq>,
        prefix: Option<usize>,
    ) {
        let num_committed = num_virtual * per_virtual;
        let dimensions = InstructionRaVirtualizationDimensions::new(
            log_t,
            NonZeroUsize::new(num_virtual).unwrap(),
            NonZeroUsize::new(per_virtual).unwrap(),
        )
        .unwrap();
        let mut rows = fixture_rows(log_t, seed);
        if let Some(prefix) = prefix {
            for row in &mut rows[prefix..] {
                row.lookup_index = LookupIndex(0);
            }
        }
        let instruction_address: Vec<Fr> = (0..num_committed * chunk_bits)
            .map(|i| fr(300 + 13 * i as u64))
            .collect();
        let r_cycle: Vec<Fr> = exceptional.map_or_else(
            || (0..log_t).map(|i| fr(7000 + 29 * i as u64)).collect(),
            |case| case.point(log_t, challenge(0)),
        );
        let relation = InstructionRaVirtualization::<Fr>::new(
            dimensions,
            instruction_address.clone(),
            r_cycle.clone(),
            chunk_bits,
        );

        let mut backend = FixedBackend::new();
        for index in 0..num_committed {
            let grid = one_hot_grid(&rows, index, num_committed, chunk_bits);
            backend
                .insert(
                    committed_instruction_ra(index).polynomial_id(),
                    Shape::new(chunk_bits + log_t, PolynomialEncoding::Dense),
                    grid,
                )
                .unwrap();
        }
        let chunks = committed_address_chunks(&instruction_address, chunk_bits);
        let mut opening_tables = BTreeMap::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let folded =
                address_fold::<Fr>(&backend, committed_instruction_ra(index), log_t, chunk)
                    .unwrap();
            let _ = opening_tables.insert(committed_instruction_ra(index), Polynomial::new(folded));
        }
        let derived_tables = BTreeMap::from([(
            JoltDerivedId::from(InstructionRaVirtualizationPublic::EqCycle),
            Polynomial::new(eq_table(&r_cycle)),
        )]);

        let input_claims = InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![fr(0); num_virtual],
        };
        let input_points = InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![Vec::new(); num_virtual],
        };
        let challenges = InstructionRaVirtualizationChallenges { gamma };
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

        let mut optimized: Box<dyn SumcheckKernel<Fr, Relation = InstructionRaVirtualization<Fr>>> =
            if with_session {
                // The witness plane comes from an unrelated trace fixture: a
                // missed take of the parked rows would stream that trace's
                // lookup indices instead and fail the parity loop loudly.
                let shape = FixtureShape { log_t, ram_k: 16 };
                with_ram_fixture(shape, Vec::new(), |witness| {
                    let mut session = ProofSession::default();
                    session.park(SharedInstructionRows(Arc::new(pack(&rows).into())));
                    let kernel = OptimizedInstructionRaVirtualization
                        .prepare(
                            &mut session,
                            witness,
                            ProverInputs {
                                relation: &relation,
                                claims: &input_claims,
                                points: &input_points,
                                challenges: &challenges,
                            },
                        )
                        .unwrap();
                    assert!(
                        session.state::<SharedInstructionRows>().is_some()
                            || session.state::<SharedInstructionRowsWeak>().is_some(),
                        "prepare must park a shared-rows carry back for later consumers"
                    );
                    kernel
                })
            } else {
                Box::new(
                    OptimizedInstructionRaVirtualizationKernel::new(
                        log_t,
                        num_virtual,
                        per_virtual,
                        &instruction_address,
                        &r_cycle,
                        chunk_bits,
                        Arc::new(pack(&rows).into()),
                        gamma,
                    )
                    .unwrap(),
                )
            };

        let eq_cycle = eq_table(&r_cycle);
        let mut claim = fr(0);
        for j in 0..rows.len() {
            let mut sum = fr(0);
            let mut gamma_power = fr(1);
            for v in 0..num_virtual {
                let mut product = fr(1);
                for i in 0..per_virtual {
                    let index = v * per_virtual + i;
                    let shift = (num_committed - 1 - index) * chunk_bits;
                    let hot =
                        ((rows[j].lookup_index.0 >> shift) & ((1u128 << chunk_bits) - 1)) as usize;
                    product *= eq_table(&chunks[index])[hot];
                }
                sum += gamma_power * product;
                gamma_power *= gamma;
            }
            claim += eq_cycle[j] * sum;
        }

        let rounds = reference.num_rounds();
        assert_eq!(rounds, optimized.num_rounds());
        assert_eq!(rounds, log_t);
        for round in 0..rounds {
            let bind = round.checked_sub(1).map(challenge);
            let reference_poly = reference.prove_round(bind, round, claim).unwrap();
            let optimized_poly = optimized.prove_round(bind, round, claim).unwrap();
            assert_eq!(
                reference_poly.coefficients(),
                optimized_poly.coefficients(),
                "round {round} polynomial mismatch (log_t={log_t}, V={num_virtual}, N={per_virtual})"
            );
            claim = reference_poly.evaluate(challenge(round));
        }
        reference.finish_rounds(challenge(rounds - 1)).unwrap();
        optimized.finish_rounds(challenge(rounds - 1)).unwrap();

        let reference_outputs = reference.output_claims(&input_claims).unwrap();
        let optimized_outputs = optimized.output_claims(&input_claims).unwrap();
        assert_eq!(
            reference_outputs.committed_instruction_ra,
            optimized_outputs.committed_instruction_ra
        );
        if gamma == fr(0) {
            assert!(reference_outputs
                .committed_instruction_ra
                .iter()
                .skip(per_virtual)
                .any(|value| *value != fr(0)));
        }

        let sumcheck_point: Vec<Fr> = (0..rounds).map(challenge).collect();
        let output_points = relation
            .derive_opening_points(&sumcheck_point, &input_points)
            .unwrap();
        optimized
            .validate_derived_tables(&relation, &input_points, &output_points, &challenges)
            .unwrap();
        reference
            .validate_derived_tables(&relation, &input_points, &output_points, &challenges)
            .unwrap();
    }

    /// Production shape: 8 virtuals × 4 committed each, 4-bit chunks (the
    /// 128-bit instruction address).
    #[test]
    fn parity_categorical_quartics() {
        assert_parity(10, 8, 4, 4, 933, false);
        for gamma in [fr(0), fr(1), fr(31)] {
            for prefix in [0, 513, 1023] {
                assert_parity_case(10, 2, 4, 2, 377, false, gamma, None, Some(prefix));
            }
        }
        for case in ExceptionalEq::ALL {
            assert_parity_case(10, 2, 4, 2, 377, false, fr(31), Some(case), Some(513));
        }
    }

    #[test]
    fn paired_gathers_preserve_rounds_and_exceptional_eq() {
        for exceptional in [None].into_iter().chain(ExceptionalEq::ALL.map(Some)) {
            assert_parity_case(
                15,
                1,
                4,
                4,
                388,
                false,
                fr(31),
                exceptional,
                Some((1 << 15) - 5),
            );
        }
    }

    #[test]
    fn parity_production_geometry() {
        assert_parity(4, 8, 4, 4, 42, false);
    }

    #[test]
    fn parity_eight_factors_past_lazy_materialization() {
        assert_parity(6, 4, 8, 4, 43, false);
    }

    /// The product grid's factor bound is a construction error in every
    /// build profile, not a debug assertion in the round loop.
    #[test]
    fn rejects_more_factors_than_the_product_grid_supports() {
        for (per_virtual, supported) in [(MAX_GRID_FACTORS, true), (MAX_GRID_FACTORS + 1, false)] {
            let log_t = 2;
            let instruction_address: Vec<Fr> = (0..per_virtual as u64).map(fr).collect();
            let kernel = OptimizedInstructionRaVirtualizationKernel::new(
                log_t,
                1,
                per_virtual,
                &instruction_address,
                &[fr(3), fr(5)],
                1,
                Arc::new(pack(&fixture_rows(log_t, 47)).into()),
                fr(7),
            );
            if supported {
                assert!(
                    kernel.is_ok(),
                    "{per_virtual} committed chunks per virtual polynomial"
                );
            } else {
                assert!(matches!(kernel, Err(KernelError::Unsupported { .. })));
            }
        }
    }

    #[test]
    fn parity_small_odd_geometry() {
        assert_parity(3, 3, 2, 2, 1337, false);
    }

    #[test]
    fn parity_past_lazy_materialization() {
        // log_t = 6: three lazy binds, dense materialization at the fourth
        // (`T/16` = 4 entries), then two plain multilinear binds.
        assert_parity(6, 2, 2, 4, 7, false);
    }

    #[test]
    fn parity_zero_batching_challenge_preserves_all_openings() {
        assert_parity_with_gamma(6, 2, 2, 4, 7, false, fr(0));
        assert_parity_with_gamma(3, 3, 1, 2, 1337, false, fr(0));
    }

    /// Through the `prepare` slot with pre-parked stage-5 rows: the session
    /// take/park-back carry serves this kernel the same rows and parks them
    /// back for the stage-6a/6b booleanity consumers.
    #[test]
    fn parity_with_carried_session_rows() {
        assert_parity(4, 8, 4, 4, 42, true);
    }
    #[test]
    fn parity_exceptional_eq_in_lazy_and_dense_virtualization() {
        for factors in [1usize, 2, 4] {
            for case in ExceptionalEq::ALL {
                assert_parity_case(6, 2, factors, 2, 277, true, fr(31), Some(case), None);
            }
        }
    }
}
