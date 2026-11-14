//! The optimized RAM RA virtualization (stage 6b) kernel.
//!
//! The summand is `eq(r_cycle, j) · Π_i ra_i(chunk_i, j)` over the cycle
//! domain. The reference kernel materializes every committed one-hot
//! `(2^w × T)` RAM RA grid through `oracle_table` and address-folds it; this
//! kernel is the RAM twin of
//! [`instruction_ra_virtualization`](super::instruction_ra_virtualization):
//!
//! - **Point-mass address folding**: each committed `RamRa` chunk is a point
//!   mass at that chunk of the cycle's remapped word address (cold on
//!   no-access cycles), so the address-folded value is a single eq-table
//!   lookup — `ra_i(r_chunk_i, j) = eq_table_i[chunk_i(address_j)]`, zero
//!   when the cycle makes no access. `T` lookups per chunk, no grid.
//! - **Shared address column**: [`SharedRamAddresses::shared`] supplies one
//!   address column to the optimized RAM kernels.
//! - **Gruen split-eq factoring**: `eq(r_cycle, ·)` is never materialized or
//!   bound; each round emits `s(t) = ℓ(t) · Σ_y E(y) · Π_i ra_i(t, y)` at
//!   a minimal product grid, recovering the missing value from the running
//!   claim. Round polynomials and output claims are
//!   byte-identical (field arithmetic is exact under any regrouping).

use crate::optimized::support::eq_round_error;
use jolt_claims::protocols::jolt::geometry::dimensions::committed_address_chunks;
use jolt_claims::protocols::jolt::relations::ram::RamRaVirtualizationOutputClaims;
use jolt_claims::protocols::jolt::{JoltDerivedId, RamRaVirtualizationPublic};
use jolt_field::{Accumulator, JoltField};
use std::sync::Arc;

use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6b::ram_ra_virtualization::RamRaVirtualization;
use jolt_witness::JoltWitnessPlane;

use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa};
use super::ram_trace::{AccessedRows, RamAddresses, SharedRamAddresses, NO_ACCESS};
use super::support::{
    accumulate_product_grid, pin_derived_term, product_grid_scratch_len, GruenRoundMessage,
    RoundProgress, MAX_GRID_FACTORS,
};
use super::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg(feature = "metal")]
pub(crate) mod metal;

impl<F: JoltField> PrepareKernel<F, RamRaVirtualization<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaVirtualization<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
        Ok(Box::new(RamRaVirtualizationKernel::prepare(
            session, witness, inputs,
        )?))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RamAddressChunks {
    addresses: Arc<RamAddresses>,
    num_committed: usize,
    committed_chunk_bits: usize,
}

impl ChunkIndexSource for RamAddressChunks {
    fn gather_pairs<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) {
        let start = 2 * row * width;
        // Every committed selector vanishes on a no-access cycle.
        if self.addresses.no_access_in(start..start + 2 * width) {
            out.fill((F::zero(), F::zero()));
        } else {
            super::lazy_ra::gather_pairs_by_index(self, tables, width, row, out);
        }
    }

    fn constant_suffix_start(&self) -> usize {
        self.addresses.prefix_len()
    }

    fn num_columns(&self) -> usize {
        self.num_committed
    }

    fn cycles(&self) -> usize {
        self.addresses.len()
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> Option<usize> {
        let address = self.addresses[j];
        if address == NO_ACCESS {
            return None;
        }
        let shift = (self.num_committed - 1 - i) * self.committed_chunk_bits;
        let mask = (1u128 << self.committed_chunk_bits) - 1;
        Some(((u128::from(address) >> shift) & mask) as usize)
    }
}

/// The address-folded selectors of a trace whose accesses are listed: one
/// entry per folded cycle that covers an access, 0 everywhere else.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ListedSelectors<F: JoltField> {
    /// The folded cycles that cover an access, in increasing order.
    cycles: Vec<u32>,
    /// `columns` selector values per entry of `cycles`.
    values: Vec<F>,
    columns: usize,
    /// The rows pairing `cycles`; round messages sum over these alone.
    rows: AccessedRows,
}

impl<F: JoltField> ListedSelectors<F> {
    fn new(accessed: &[u32], tables: &[Vec<F>], source: &RamAddressChunks) -> Self {
        let mut values = Vec::with_capacity(accessed.len() * tables.len());
        for &cycle in accessed {
            for (column, table) in tables.iter().enumerate() {
                let index = source.index(column, cycle as usize);
                values.push(index.map_or(F::zero(), |index| table[index]));
            }
        }
        Self {
            cycles: accessed.to_vec(),
            values,
            columns: tables.len(),
            rows: AccessedRows::new(accessed),
        }
    }

    fn at(&self, cycle: usize) -> Option<&[F]> {
        let cycle = u32::try_from(cycle).ok()?;
        let entry = self.cycles.binary_search(&cycle).ok()?;
        Some(&self.values[entry * self.columns..][..self.columns])
    }

    fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) {
        let (lo, hi) = (self.at(2 * row), self.at(2 * row + 1));
        let side = |side: Option<&[F]>, column| side.map_or(F::zero(), |values| values[column]);
        for (column, out) in out.iter_mut().enumerate() {
            *out = (side(lo, column), side(hi, column));
        }
    }

    fn bind(&mut self, challenge: F) {
        let columns = self.columns;
        let (mut entry, mut bound) = (0, 0);
        while entry < self.cycles.len() {
            let cycle = self.cycles[entry];
            let odd = cycle & 1 == 1;
            let paired = !odd && self.cycles.get(entry + 1) == Some(&(cycle | 1));
            for column in 0..columns {
                let first = self.values[entry * columns + column];
                let (lo, hi) = if paired {
                    (first, self.values[(entry + 1) * columns + column])
                } else if odd {
                    (F::zero(), first)
                } else {
                    (first, F::zero())
                };
                self.values[bound * columns + column] = lo + challenge * (hi - lo);
            }
            self.cycles[bound] = cycle >> 1;
            bound += 1;
            entry += 1 + usize::from(paired);
        }
        self.cycles.truncate(bound);
        self.values.truncate(bound * columns);
        self.rows.bind();
    }
}

/// Address-folded committed RA selectors, one per committed chunk:
/// `folded[i][j] = eq(r_chunk_i, chunk_i(address_j))`, 0 on no-access cycles.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Selectors<F: JoltField> {
    /// Served lazily off the shared columns for the first four binds instead
    /// of `N × T` dense.
    Lazy(LazyFoldedRa<F, RamAddressChunks>),
    Listed(ListedSelectors<F>),
}

impl<F: JoltField> Selectors<F> {
    fn num_polys(&self) -> usize {
        match self {
            Self::Lazy(lazy) => lazy.num_polys(),
            Self::Listed(listed) => listed.columns,
        }
    }

    /// The folded cycles past this length hold only zero selectors.
    fn prefix_len(&self) -> usize {
        match self {
            Self::Lazy(lazy) => lazy.prefix_len(),
            Self::Listed(listed) => listed.cycles.last().map_or(0, |&last| last as usize + 1),
        }
    }

    /// The rows on which the selectors are not all zero, when they are listed.
    fn rows(&self) -> Option<&AccessedRows> {
        match self {
            Self::Lazy(_) => None,
            Self::Listed(listed) => Some(&listed.rows),
        }
    }

    fn lo_hi(&self, column: usize, row: usize) -> (F, F) {
        match self {
            Self::Lazy(lazy) => lazy.lo_hi(column, row),
            Self::Listed(listed) => {
                let side = |cycle| listed.at(cycle).map_or(F::zero(), |values| values[column]);
                (side(2 * row), side(2 * row + 1))
            }
        }
    }

    fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) {
        match self {
            Self::Lazy(lazy) => lazy.lo_hi_all(row, out),
            Self::Listed(listed) => listed.lo_hi_all(row, out),
        }
    }

    fn bind(&mut self, challenge: F) {
        match self {
            Self::Lazy(lazy) => lazy.bind(challenge),
            Self::Listed(listed) => listed.bind(challenge),
        }
    }

    fn final_values(&self) -> Vec<F> {
        match self {
            Self::Lazy(lazy) => lazy.final_values(),
            Self::Listed(listed) => listed
                .at(0)
                .map_or_else(|| vec![F::zero(); listed.columns], <[F]>::to_vec),
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RamRaVirtualizationKernel<F: JoltField> {
    progress: RoundProgress,
    folded_ra: Selectors<F>,
    gruen: GruenSplitEqPolynomial<F>,
}

impl<F: JoltField> RamRaVirtualizationKernel<F> {
    fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaVirtualization<F>>,
    ) -> Result<Self, KernelError<F>> {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let log_t = dimensions.log_t();
        let ram_reduced_address = relation.ram_reduced_address();
        let committed_chunk_bits = relation.committed_chunk_bits();
        let chunks = committed_address_chunks(ram_reduced_address, committed_chunk_bits);
        let num_committed = dimensions.num_committed_ra_polys();
        if chunks.len() != num_committed {
            return Err(KernelError::InvariantViolation {
                reason: "RAM address chunk count disagrees with the committed RA count",
            });
        }
        if committed_chunk_bits == 0 || committed_chunk_bits > 32 {
            return Err(KernelError::Unsupported {
                reason: "committed RAM RA chunk width outside the supported one-hot range",
            });
        }
        if num_committed > MAX_GRID_FACTORS {
            return Err(KernelError::Unsupported {
                reason: "more committed RAM RA chunks than the product grid supports",
            });
        }
        let ram_reduced_cycle = relation.ram_reduced_cycle();
        if ram_reduced_cycle.len() != log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "RAM RA reduced cycle point".to_owned(),
                expected: log_t,
                got: ram_reduced_cycle.len(),
            });
        }

        let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
        // Last RAM consumer: release the session's address handle.
        let _ = session.take::<SharedRamAddresses>();
        super::ram_trace::validate_addresses(&addresses, 1usize << ram_reduced_address.len())?;

        // One eq table per committed chunk point (each `2^w` entries); the
        // point-mass fold stays lazy — one table lookup per accessed cycle —
        // instead of materializing `N × T` dense selectors up front.
        let chunk_tables: Vec<Vec<F>> = chunks.iter().map(|chunk| eq_table(chunk)).collect();
        let source = RamAddressChunks {
            addresses,
            num_committed,
            committed_chunk_bits,
        };
        let folded_ra = match source.addresses.accessed() {
            Some(accessed) => {
                Selectors::Listed(ListedSelectors::new(accessed, &chunk_tables, &source))
            }
            None => Selectors::Lazy(LazyFoldedRa::new(chunk_tables, source)),
        };

        Ok(Self {
            progress: RoundProgress::new(log_t),
            folded_ra,
            gruen: GruenSplitEqPolynomial::new(ram_reduced_cycle, BindingOrder::LowToHigh),
        })
    }

    /// `s(t) = ℓ(t) · q(t)` with `q(t) = Σ_y E(y) · Π_i ra_i(t, y)`,
    /// evaluated on the grid `[1, …, N−1, ∞]` through
    /// [`accumulate_product_grid`]: `e_in` rides in the first factor, so the
    /// products accumulate unreduced across each inner block, and
    /// [`GruenRoundMessage::checked_toom`] recovers `q(0)` from the running
    /// claim, evaluating it directly only when the linear factor vanishes
    /// at zero.
    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let num_committed = self.folded_ra.num_polys();
        if num_committed < 2 {
            return self.message_few_factors(round, previous_claim);
        }
        let folded_ra = &self.folded_ra;
        let prefix_pairs = folded_ra.prefix_len().div_ceil(2);
        // A common zero endpoint makes the product a scalar times t^N or
        // (1-t)^N. Accumulate the scalar before expanding this fixed grid.
        let zero_side_grids: [Vec<F>; 2] = std::array::from_fn(|side| {
            let mut grid: Vec<F> = (1..num_committed)
                .map(|point| {
                    let point = F::from_u64(point as u64);
                    let value = if side == 0 { point } else { F::one() - point };
                    (0..num_committed).fold(F::one(), |power, _| power * value)
                })
                .collect();
            let leading = if side == 1 && !num_committed.is_multiple_of(2) {
                -F::one()
            } else {
                F::one()
            };
            grid.push(leading);
            grid
        });

        struct Scratch<F: JoltField> {
            lanes: Vec<F::Accumulator>,
            zero_side_sums: [F::Accumulator; 2],
            pairs: Vec<(F, F)>,
            evals: Vec<F>,
            steps: Vec<F>,
            grid: Vec<F>,
        }

        let make_scratch = || Scratch {
            lanes: vec![F::Accumulator::default(); num_committed],
            zero_side_sums: [F::Accumulator::default(); 2],
            pairs: vec![(F::zero(), F::zero()); num_committed],
            evals: vec![F::zero(); num_committed],
            steps: vec![F::zero(); num_committed],
            grid: vec![F::zero(); product_grid_scratch_len(num_committed)],
        };
        let add_row = |scratch: &mut Scratch<F>, row: usize, _x_in: usize, e_in: F| {
            folded_ra.lo_hi_all(row, &mut scratch.pairs);
            let (lo, hi) = scratch.pairs[0];
            // A zero linear factor annihilates every product-grid evaluation.
            if lo.is_zero() && hi.is_zero() {
                return;
            }
            let zero_side =
                if lo.is_zero() && scratch.pairs[1..].iter().all(|pair| pair.0.is_zero()) {
                    Some(0)
                } else if hi.is_zero() && scratch.pairs[1..].iter().all(|pair| pair.1.is_zero()) {
                    Some(1)
                } else {
                    None
                };
            if let Some(side) = zero_side {
                let select = |&(lo, hi): &(F, F)| if side == 0 { hi } else { lo };
                let last = num_committed - 1;
                let product = scratch.pairs[..last]
                    .iter()
                    .fold(e_in, |product, pair| product * select(pair));
                scratch.zero_side_sums[side].fmadd(product, select(&scratch.pairs[last]));
                return;
            }
            for ((&(lo, hi), eval), step) in scratch
                .pairs
                .iter()
                .zip(scratch.evals.iter_mut())
                .zip(scratch.steps.iter_mut())
            {
                *eval = hi;
                *step = hi - lo;
            }
            scratch.evals[0] *= e_in;
            scratch.steps[0] *= e_in;
            accumulate_product_grid(
                &scratch.evals,
                &scratch.steps,
                &mut scratch.lanes,
                &mut scratch.grid,
            );
        };
        let close_block = |_x_out: usize, e_out: F, mut scratch: Scratch<F>| {
            for (sum, grid) in scratch.zero_side_sums.into_iter().zip(&zero_side_grids) {
                let sum = sum.reduce();
                for (lane, &coefficient) in scratch.lanes.iter_mut().zip(grid) {
                    lane.fmadd(sum, coefficient);
                }
            }
            let mut out = vec![F::Accumulator::default(); num_committed];
            for (out, lane) in out.iter_mut().zip(scratch.lanes) {
                out.fmadd(e_out, lane.reduce());
            }
            out
        };
        let merge_blocks = |mut a: Vec<F::Accumulator>, b: Vec<F::Accumulator>| {
            for (a, b) in a.iter_mut().zip(b) {
                a.merge(b);
            }
            a
        };
        let block_lanes = match folded_ra.rows() {
            Some(rows) => rows.fold(
                &self.gruen,
                make_scratch,
                add_row,
                close_block,
                merge_blocks,
            ),
            None => self.gruen.par_fold_out_in_prefix(
                prefix_pairs,
                make_scratch,
                add_row,
                close_block,
                merge_blocks,
            ),
        };

        let q_evals: Vec<F> = block_lanes.into_iter().map(|lane| lane.reduce()).collect();
        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom(&q_evals, previous_claim, round, || {
                let make_sum = || {
                    (
                        vec![(F::zero(), F::zero()); num_committed],
                        F::Accumulator::default(),
                    )
                };
                let add_row = |(pairs, sum): &mut (Vec<(F, F)>, F::Accumulator),
                               row: usize,
                               _: usize,
                               weight: F| {
                    folded_ra.lo_hi_all(row, pairs);
                    let value = pairs
                        .iter()
                        .fold(F::one(), |product, pair| product * pair.0);
                    sum.fmadd(weight, value);
                };
                let close_block = |_: usize, weight: F, (_, sum): (Vec<(F, F)>, F::Accumulator)| {
                    weight * sum.reduce()
                };
                match folded_ra.rows() {
                    Some(rows) => {
                        rows.fold(&self.gruen, make_sum, add_row, close_block, |a, b| a + b)
                    }
                    None => self.gruen.par_fold_out_in_prefix(
                        prefix_pairs,
                        make_sum,
                        add_row,
                        close_block,
                        |a, b| a + b,
                    ),
                }
            })
    }

    /// Fewer than two committed chunks: the grid needs `q(1)` among its
    /// samples, so sample the summand explicitly at `t = 0, …, N + 1`.
    fn message_few_factors(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let num_committed = self.folded_ra.num_polys();
        let points = num_committed + 2;
        let prefix_pairs = if num_committed == 0 {
            self.gruen.e_out_current_len() * self.gruen.e_in_current_len()
        } else {
            self.folded_ra.prefix_len().div_ceil(2)
        };

        let mut q_evals = self.gruen.par_fold_out_in_prefix(
            prefix_pairs,
            || vec![F::zero(); points],
            |acc, row, _x_in, e_in| {
                if num_committed == 0 {
                    for value in acc.iter_mut() {
                        *value += e_in;
                    }
                    return;
                }
                let (lo, hi) = self.folded_ra.lo_hi(0, row);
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
        self.folded_ra.bind(challenge);
        self.progress.advance();
        Ok(())
    }
}

impl<F: JoltField> ProveRounds<F> for RamRaVirtualizationKernel<F> {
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
        self.bind(bind)
    }
}

impl<F: JoltField> SumcheckKernel<F> for RamRaVirtualizationKernel<F> {
    type Relation = RamRaVirtualization<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamRaVirtualizationOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(RamRaVirtualizationOutputClaims {
            ram_ra: self.folded_ra.final_values(),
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
        pin_derived_term(
            relation,
            JoltDerivedId::from(RamRaVirtualizationPublic::EqCycle),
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
    use jolt_claims::protocols::jolt::geometry::ram::{
        committed_ram_ra, RamRaVirtualizationDimensions,
    };
    use jolt_claims::protocols::jolt::relations::ram::RamRaVirtualizationInputClaims;
    use jolt_claims::NoChallenges;
    use jolt_field::{Fr, Ring};
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::VerifierError;

    use super::super::parity::ExceptionalEq;
    use super::super::testing::{
        assert_parity, random_scalars, with_ram_fixture, FixtureShape, RamOp,
    };
    use super::*;
    use crate::reference::views::address_fold;
    use crate::ReferenceBackend;

    const CHUNK_BITS: usize = 4;

    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>, seed: u64) {
        run_parity_with(
            shape,
            ops,
            seed,
            None,
            |reference, optimized, claim, inputs| {
                assert_parity(reference, optimized, claim, inputs, seed);
            },
        );
    }

    type KernelBox = Box<dyn SumcheckKernel<Fr, Relation = RamRaVirtualization<Fr>>>;

    fn run_parity_with(
        shape: FixtureShape,
        ops: Vec<RamOp>,
        seed: u64,
        exceptional: Option<ExceptionalEq>,
        finish: impl FnOnce(KernelBox, KernelBox, Fr, &ProverInputs<'_, Fr, RamRaVirtualization<Fr>>),
    ) {
        with_ram_fixture(shape, ops, |witness| {
            let log_k = shape.log_k();
            let num_committed = log_k.div_ceil(CHUNK_BITS);
            let ram_reduced_address = random_scalars(log_k, seed ^ 0xA0DE);
            let ram_reduced_cycle = exceptional.map_or_else(
                || random_scalars(shape.log_t, seed ^ 0xC1C1),
                |case| case.point(shape.log_t, random_scalars(1, seed)[0]),
            );
            let relation = RamRaVirtualization::<Fr>::new(
                RamRaVirtualizationDimensions::new(shape.log_t, num_committed),
                ram_reduced_address.clone(),
                ram_reduced_cycle.clone(),
                CHUNK_BITS,
            );

            let chunks = committed_address_chunks(&ram_reduced_address, CHUNK_BITS);
            let folded: Vec<Vec<Fr>> = chunks
                .iter()
                .enumerate()
                .map(|(index, chunk)| {
                    address_fold(witness, committed_ram_ra(index), shape.log_t, chunk).unwrap()
                })
                .collect();
            let eq_cycle = eq_table(&ram_reduced_cycle);
            let input_claim: Fr = (0..1usize << shape.log_t)
                .map(|j| {
                    folded
                        .iter()
                        .fold(eq_cycle[j], |product, table| product * table[j])
                })
                .sum();
            if exceptional.is_none() {
                assert_ne!(input_claim, Fr::from_u64(0), "degenerate fixture");
            }

            let claims = RamRaVirtualizationInputClaims {
                ram_ra_reduced: input_claim,
            };
            let points = RamRaVirtualizationInputClaims::<Vec<Fr>>::default();
            let challenges = NoChallenges::default();
            let inputs = ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };

            let mut reference_session = ProofSession::default();
            let reference = PrepareKernel::<Fr, _>::prepare(
                &ReferenceBackend,
                &mut reference_session,
                witness,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
            )
            .unwrap();
            // Pre-warm the session so the kernel exercises the shared-columns
            // reclaim path (the real pipeline parks them in stage 2).
            let mut session = ProofSession::default();
            let _ = SharedRamAddresses::shared::<Fr>(&mut session, witness, shape.log_t).unwrap();
            let optimized = PrepareKernel::<Fr, _>::prepare(
                &OptimizedBackend,
                &mut session,
                witness,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
            )
            .unwrap();

            finish(reference, optimized, input_claim, &inputs);
        });
    }

    fn mixed_ops() -> Vec<RamOp> {
        vec![
            RamOp::Write { word: 3, post: 5 },
            RamOp::Read { word: 3 },
            RamOp::None,
            RamOp::Write { word: 9, post: 4 },
            RamOp::Read { word: 9 },
            RamOp::None,
            RamOp::Write { word: 3, post: 8 },
            RamOp::Read { word: 15 },
        ]
    }

    #[test]
    fn parity_single_committed_chunk() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 16,
            },
            mixed_ops(),
            431,
        );
    }

    #[test]
    fn parity_two_committed_chunks() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 256,
            },
            vec![
                RamOp::Write { word: 3, post: 5 },
                RamOp::Write { word: 200, post: 7 },
                RamOp::Read { word: 200 },
                RamOp::None,
                RamOp::Read { word: 3 },
                RamOp::Write { word: 63, post: 2 },
            ],
            433,
        );
    }

    #[test]
    fn parity_interior_no_access_pairs() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 256,
            },
            vec![
                RamOp::Write { word: 200, post: 7 },
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::Read { word: 200 },
            ],
            457,
        );
    }

    #[test]
    fn parity_cold_groups_through_all_lazy_widths() {
        // Three accesses keep this trace above the listed-access limit.
        let mut ops = vec![RamOp::None; 49];
        ops[0] = RamOp::Read { word: 0 };
        ops[24] = RamOp::Read { word: 0 };
        ops[48] = RamOp::Read { word: 0 };
        run_parity(
            FixtureShape {
                log_t: 11,
                ram_k: 256,
            },
            ops,
            467,
        );
    }

    #[test]
    fn parity_listed_accesses_in_a_long_trace() {
        let mut ops = vec![RamOp::None; 6000];
        for (cycle, word) in [
            (0, 3),
            (1, 200),
            (2, 3),
            (77, 4660),
            (4095, 9),
            (4096, 9),
            (5999, 65535),
        ] {
            ops[cycle] = RamOp::Read { word };
        }
        run_parity(
            FixtureShape {
                log_t: 13,
                ram_k: 1 << 16,
            },
            ops,
            479,
        );
    }

    #[test]
    fn parity_odd_degree_with_one_sided_accesses() {
        run_parity(
            FixtureShape {
                log_t: 6,
                ram_k: 1 << 12,
            },
            mixed_ops(),
            461,
        );
    }

    #[test]
    fn parity_four_committed_chunks_past_lazy_materialization() {
        run_parity(
            FixtureShape {
                log_t: 6,
                ram_k: 1 << 16,
            },
            vec![
                RamOp::Write { word: 3, post: 5 },
                RamOp::Write {
                    word: 0xabcd,
                    post: 7,
                },
                RamOp::Read { word: 0xabcd },
                RamOp::None,
                RamOp::Read { word: 3 },
                RamOp::Write {
                    word: 0x1234,
                    post: 2,
                },
            ],
            439,
        );
    }

    #[test]
    fn parity_exceptional_eq_in_lazy_and_dense_virtualization() {
        for ram_k in [256, 1 << 16] {
            for case in ExceptionalEq::ALL {
                run_parity_with(
                    FixtureShape { log_t: 6, ram_k },
                    mixed_ops(),
                    449,
                    Some(case),
                    |reference, optimized, claim, inputs| {
                        assert_parity(reference, optimized, claim, inputs, 449);
                    },
                );
            }
        }
    }

    #[test]
    fn zero_committed_chunks_prove_in_parity_and_fail_closed() {
        let seed = 443;
        run_parity_with(
            FixtureShape { log_t: 3, ram_k: 1 },
            vec![RamOp::None; 3],
            seed,
            None,
            |mut reference, mut optimized, input_claim, inputs| {
                let challenges = super::super::testing::drive_parity_rounds(
                    reference.as_mut(),
                    optimized.as_mut(),
                    input_claim,
                    inputs,
                    seed,
                );
                let output_points = inputs
                    .relation
                    .derive_opening_points(&challenges, inputs.points)
                    .unwrap();
                for kernel in [reference, optimized] {
                    let error = kernel
                        .validate_derived_tables(
                            inputs.relation,
                            inputs.points,
                            &output_points,
                            inputs.challenges,
                        )
                        .unwrap_err();
                    assert!(
                        matches!(
                            &error,
                            SumcheckKernelError::Verifier(
                                VerifierError::StageClaimPublicInputFailed { .. }
                            )
                        ),
                        "expected the fail-closed public-input error, got {error:?}"
                    );
                }
            },
        );
    }

    #[test]
    fn parity_padded_chunk_count() {
        // log_k = 6 with 4-bit chunks: `committed_address_chunks` front-pads
        // the reduced address, so chunk 0 spans only two real address bits.
        run_parity(
            FixtureShape {
                log_t: 3,
                ram_k: 64,
            },
            vec![
                RamOp::Write { word: 33, post: 9 },
                RamOp::Read { word: 33 },
                RamOp::Write { word: 5, post: 1 },
            ],
            439,
        );
    }
}
