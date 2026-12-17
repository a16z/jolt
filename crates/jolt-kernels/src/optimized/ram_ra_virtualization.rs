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
use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltPolynomialId, JoltVirtualPolynomial, RamRaVirtualizationPublic,
};
use jolt_field::{Accumulator, JoltField};
use std::convert::Infallible;
use std::sync::Arc;

use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6b::ram_ra_virtualization::RamRaVirtualization;
use jolt_witness::JoltWitnessPlane;

use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa, PairedBranchTables};
use super::ra_scanner::{RaRound, RaScanner};
use super::ram_trace::{RamAddresses, SharedRamAddresses, NO_ACCESS};
use super::support::{
    accumulate_product_grid, fold_out_in_prefix, pin_derived_term, product_grid_scratch_len,
    GruenRoundMessage, RoundProgress, MAX_GRID_FACTORS,
};
use super::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

impl<F: JoltField> PrepareKernel<F, RamRaVirtualization<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaVirtualization<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
        RamRaVirtualizationKernel::prepare(inputs, |log_t, ram_log_k| {
            let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
            // Last RAM consumer: release the session's address handle.
            let _ = session.take::<SharedRamAddresses>();
            super::ram_trace::validate_addresses(&addresses, 1usize << ram_log_k)?;
            Ok(addresses)
        })
    }
}

/// The streaming stage-6b slot: no address column survives the earlier
/// streaming RAM stages, so preparation collects one (at most `4·T` bytes,
/// the default kernel's carry) and checks its addresses against `ram_K` for
/// this stage alone.
pub struct StreamingRamRaVirtualization;

impl<F: JoltField> PrepareKernel<F, RamRaVirtualization<F>> for StreamingRamRaVirtualization {
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaVirtualization<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
        RamRaVirtualizationKernel::prepare(inputs, |log_t, ram_log_k| {
            let addresses = super::ram_trace::collect_addresses(witness, log_t)?;
            super::ram_trace::validate_addresses(&addresses, 1usize << ram_log_k)?;
            Ok(addresses)
        })
    }
}

impl<F: JoltField> RamRaVirtualizationKernel<F> {
    /// The virtualization kernel over the address column `addresses(log_T,
    /// log_K)` serves, after the relation's geometry checks.
    fn prepare(
        inputs: ProverInputs<'_, F, RamRaVirtualization<F>>,
        addresses: impl FnOnce(usize, usize) -> Result<Arc<RamAddresses>, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
        let relation = inputs.relation;
        Self::with_selectors(relation, |tables, _| {
            let num_committed = tables.len();
            let addresses = addresses(
                relation.dimensions().log_t(),
                relation.ram_reduced_address().len(),
            )?;
            Ok(Selectors::Lazy(LazyFoldedRa::new(
                tables,
                RamAddressChunks {
                    addresses,
                    num_committed,
                    committed_chunk_bits: relation.committed_chunk_bits(),
                },
            )))
        })
    }
}

impl<F: JoltField, S: RaScanner<F>> RamRaVirtualizationKernel<F, S> {
    #[doc(hidden)]
    pub fn with_scanner(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        relation: &RamRaVirtualization<F>,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
        // The device map was validated against the witness RAM domain.
        let shape = witness.shape(JoltPolynomialId::Virtual(
            JoltVirtualPolynomial::RamValFinal,
        ))?;
        if relation.ram_reduced_address().len() != shape.log_rows {
            return Err(KernelError::InvariantViolation {
                reason: "RAM virtualization address width disagrees with the witness",
            });
        }
        let _ = session.take::<SharedRamAddresses>();
        Self::with_selectors(relation, |tables, eq| {
            let columns = tables.len();
            scanner.start(tables, 1, eq)?;
            Ok(Selectors::Device { scanner, columns })
        })
    }

    fn with_selectors(
        relation: &RamRaVirtualization<F>,
        selectors: impl FnOnce(
            Vec<Vec<F>>,
            &GruenSplitEqPolynomial<F>,
        ) -> Result<Selectors<F, S>, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaVirtualization<F>>>, KernelError<F>> {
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

        // One eq table per committed chunk point (each `2^w` entries); the
        // point-mass fold stays lazy — one table lookup per accessed cycle —
        // instead of materializing `N × T` dense selectors up front.
        let chunk_tables: Vec<Vec<F>> = chunks.iter().map(|chunk| eq_table(chunk)).collect();
        let gruen = GruenSplitEqPolynomial::new(ram_reduced_cycle, BindingOrder::LowToHigh);
        let folded_ra = selectors(chunk_tables, &gruen)?;
        Ok(Box::new(Self {
            progress: RoundProgress::new(log_t),
            started: false,
            folded_ra,
            gruen,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RamAddressChunks {
    addresses: Arc<RamAddresses>,
    num_committed: usize,
    committed_chunk_bits: usize,
}

impl RamAddressChunks {
    #[inline]
    fn chunk(&self, address: u32, factor: usize) -> usize {
        let shift = (self.num_committed - 1 - factor) * self.committed_chunk_bits;
        let mask = (1u64 << self.committed_chunk_bits) - 1;
        ((u64::from(address) >> shift) & mask) as usize
    }
}

impl ChunkIndexSource for RamAddressChunks {
    fn gather_pairs<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) {
        let prefix = self.addresses.prefix();
        let prefix_len = prefix.len();
        let start = 2 * row * width;
        out.fill((F::zero(), F::zero()));
        if start >= prefix_len {
            return;
        }
        if width == 1 {
            let a0 = prefix[start];
            let a1 = prefix.get(start + 1).copied().unwrap_or(NO_ACCESS);
            if a0 != NO_ACCESS || a1 != NO_ACCESS {
                for (i, (slot, table)) in out.iter_mut().zip(tables).enumerate() {
                    if a0 != NO_ACCESS {
                        slot.0 = table[self.chunk(a0, i)];
                    }
                    if a1 != NO_ACCESS {
                        slot.1 = table[self.chunk(a1, i)];
                    }
                }
            }
            return;
        }
        for (side, slice_start) in [(0usize, start), (1, start + width)] {
            if slice_start >= prefix_len {
                continue;
            }
            for (offset, &addr) in prefix[slice_start..(slice_start + width).min(prefix_len)]
                .iter()
                .enumerate()
            {
                if addr == NO_ACCESS {
                    continue;
                }
                for (i, (slot, table)) in out.iter_mut().zip(tables).enumerate() {
                    let val = table[offset * (table.len() / width) + self.chunk(addr, i)];
                    if side == 0 {
                        slot.0 += val;
                    } else {
                        slot.1 += val;
                    }
                }
            }
        }
    }

    fn gather_values<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [&mut [F]],
        output_row: usize,
    ) {
        for column in out.iter_mut() {
            column[output_row] = F::zero();
        }
        let prefix = self.addresses.prefix();
        let start = row * width;
        if start >= prefix.len() {
            return;
        }
        for (offset, &addr) in prefix[start..(start + width).min(prefix.len())]
            .iter()
            .enumerate()
        {
            if addr == NO_ACCESS {
                continue;
            }
            for (i, (column, table)) in out.iter_mut().zip(tables).enumerate() {
                column[output_row] += table[offset * (table.len() / width) + self.chunk(addr, i)];
            }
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
    fn visit_paired_branches<F: JoltField, const BRANCHES: usize>(
        &self,
        tables: &PairedBranchTables<F>,
        start: usize,
        visit: impl FnMut(usize, F),
    ) {
        if self.committed_chunk_bits == 4 && self.num_committed <= 8 && BRANCHES <= 32 {
            let prefix = self.addresses.prefix();
            let slice = if start < prefix.len() {
                let end = (start + BRANCHES).min(prefix.len());
                &prefix[start..end]
            } else {
                &[]
            };
            tables.visit_sparse_four_bit_u32::<BRANCHES>(slice, NO_ACCESS, visit);
        } else {
            tables.visit_indexed(self, 0..tables.columns(), start, BRANCHES / 2, visit);
        }
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> Option<usize> {
        let address = self.addresses[j];
        if address == NO_ACCESS {
            return None;
        }
        Some(self.chunk(address, i))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Selectors<F: JoltField, S> {
    Lazy(LazyFoldedRa<F, RamAddressChunks>),
    Device { scanner: S, columns: usize },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RamRaVirtualizationKernel<F: JoltField, S = Infallible> {
    progress: RoundProgress,
    started: bool,
    /// Address-folded committed RA selectors, one per committed chunk:
    /// `folded[i][j] = eq(r_chunk_i, chunk_i(address_j))`, 0 on no-access
    /// cycles, served lazily off the shared columns for the first four
    /// binds instead of `N × T` dense.
    folded_ra: Selectors<F, S>,
    gruen: GruenSplitEqPolynomial<F>,
}

impl<F: JoltField, S: RaScanner<F>> RamRaVirtualizationKernel<F, S> {
    /// `s(t) = ℓ(t) · q(t)` with `q(t) = Σ_y E(y) · Π_i ra_i(t, y)`,
    /// evaluated on the grid `[1, …, N−1, ∞]` through
    /// [`accumulate_product_grid`]: `e_in` rides in the first factor, so the
    /// products accumulate unreduced across each inner block, and
    /// [`GruenRoundMessage::checked_toom`] recovers `q(0)` from the running
    /// claim, evaluating it directly only when the linear factor vanishes
    /// at zero.
    fn message(
        &self,
        folded_ra: &LazyFoldedRa<F, RamAddressChunks>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let num_committed = folded_ra.num_polys();
        if num_committed < 2 {
            return self.message_few_factors(folded_ra, round, previous_claim);
        }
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
            const_sum: F::Accumulator,
            pairs: Vec<(F, F)>,
            evals: Vec<F>,
            steps: Vec<F>,
            grid: Vec<F>,
        }

        let make_scratch = |pairs_len: usize| Scratch {
            lanes: vec![F::Accumulator::default(); num_committed],
            zero_side_sums: [F::Accumulator::default(); 2],
            const_sum: F::Accumulator::default(),
            pairs: vec![(F::zero(), F::zero()); pairs_len],
            evals: vec![F::zero(); num_committed],
            steps: vec![F::zero(); num_committed],
            grid: vec![F::zero(); product_grid_scratch_len(num_committed)],
        };
        let finalize = |_x_out: usize, e_out: F, mut scratch: Scratch<F>| {
            for (sum, grid) in scratch.zero_side_sums.into_iter().zip(&zero_side_grids) {
                let sum = sum.reduce();
                for (lane, &coefficient) in scratch.lanes.iter_mut().zip(grid) {
                    lane.fmadd(sum, coefficient);
                }
            }
            let const_val = scratch.const_sum.reduce();
            for lane in &mut scratch.lanes[..num_committed - 1] {
                lane.add(const_val);
            }
            let mut out = vec![F::Accumulator::default(); num_committed];
            for (out, lane) in out.iter_mut().zip(scratch.lanes) {
                out.fmadd(e_out, lane.reduce());
            }
            out
        };
        let merge = |mut a: Vec<F::Accumulator>, b: Vec<F::Accumulator>| {
            for (a, b) in a.iter_mut().zip(b) {
                a.merge(b);
            }
            a
        };

        let block_lanes = if let LazyFoldedRa::Lazy {
            tables,
            width: 1,
            factors: 1,
            source,
            ..
        } = folded_ra
        {
            let prefix = source.addresses.prefix();
            let last = num_committed - 1;
            let accum_single = |target: &mut F::Accumulator, addr: u32, e_in: F| {
                let mut prod = e_in;
                for (i, table) in tables[..last].iter().enumerate() {
                    prod *= table[source.chunk(addr, i)];
                }
                target.fmadd(prod, tables[last][source.chunk(addr, last)]);
            };
            fold_out_in_prefix(
                &self.gruen,
                prefix_pairs,
                || make_scratch(0),
                |scratch, row, _x_in, e_in| {
                    let start = 2 * row;
                    let a0 = prefix[start];
                    let a1 = prefix.get(start + 1).copied().unwrap_or(NO_ACCESS);
                    if a0 == NO_ACCESS && a1 == NO_ACCESS {
                        return;
                    }
                    if a0 == NO_ACCESS {
                        accum_single(&mut scratch.zero_side_sums[0], a1, e_in);
                        return;
                    }
                    if a1 == NO_ACCESS {
                        accum_single(&mut scratch.zero_side_sums[1], a0, e_in);
                        return;
                    }
                    if a0 == a1 {
                        accum_single(&mut scratch.const_sum, a0, e_in);
                        return;
                    }
                    for (i, ((table, eval), step)) in tables
                        .iter()
                        .zip(scratch.evals.iter_mut())
                        .zip(scratch.steps.iter_mut())
                        .enumerate()
                    {
                        let lo = table[source.chunk(a0, i)];
                        let hi = table[source.chunk(a1, i)];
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
                },
                finalize,
                merge,
            )
        } else {
            fold_out_in_prefix(
                &self.gruen,
                prefix_pairs,
                || make_scratch(num_committed),
                |scratch, row, _x_in, e_in| {
                    folded_ra.lo_hi_all(row, &mut scratch.pairs);
                    let (lo, hi) = scratch.pairs[0];
                    if lo.is_zero() && hi.is_zero() {
                        return;
                    }
                    let zero_side = if lo.is_zero()
                        && scratch.pairs[1..].iter().all(|pair| pair.0.is_zero())
                    {
                        Some(0)
                    } else if hi.is_zero() && scratch.pairs[1..].iter().all(|pair| pair.1.is_zero())
                    {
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
                    if lo == hi && scratch.pairs[1..].iter().all(|pair| pair.0 == pair.1) {
                        let last = num_committed - 1;
                        let product = scratch.pairs[..last]
                            .iter()
                            .fold(e_in, |product, pair| product * pair.0);
                        scratch.const_sum.fmadd(product, scratch.pairs[last].0);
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
                },
                finalize,
                merge,
            )
        };

        let q_evals: Vec<F> = block_lanes.into_iter().map(|lane| lane.reduce()).collect();
        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom(&q_evals, previous_claim, round, || {
                fold_out_in_prefix(
                    &self.gruen,
                    prefix_pairs,
                    || {
                        (
                            vec![(F::zero(), F::zero()); num_committed],
                            F::Accumulator::default(),
                        )
                    },
                    |(pairs, sum), row, _, weight| {
                        folded_ra.lo_hi_all(row, pairs);
                        let value = pairs
                            .iter()
                            .fold(F::one(), |product, pair| product * pair.0);
                        sum.fmadd(weight, value);
                    },
                    |_, weight, (_, sum)| weight * sum.reduce(),
                    |a, b| a + b,
                )
            })
    }

    /// Fewer than two committed chunks: the grid needs `q(1)` among its
    /// samples, so sample the summand explicitly at `t = 0, …, N + 1`.
    fn message_few_factors(
        &self,
        folded_ra: &LazyFoldedRa<F, RamAddressChunks>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let num_committed = folded_ra.num_polys();
        let points = num_committed + 2;
        let prefix_pairs = if num_committed == 0 {
            self.gruen.e_out_current_len() * self.gruen.e_in_current_len()
        } else {
            folded_ra.prefix_len().div_ceil(2)
        };

        let mut q_evals = fold_out_in_prefix(
            &self.gruen,
            prefix_pairs,
            || vec![F::zero(); points],
            |acc, row, _x_in, e_in| {
                if num_committed == 0 {
                    for value in acc.iter_mut() {
                        *value += e_in;
                    }
                    return;
                }
                let (lo, hi) = folded_ra.lo_hi(0, row);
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

    fn tables(&self) -> Result<&LazyFoldedRa<F, RamAddressChunks>, SumcheckKernelError<F>> {
        match &self.folded_ra {
            Selectors::Lazy(tables) => Ok(tables),
            Selectors::Device { .. } => Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM virtualization scanner did not hand over its columns",
            }),
        }
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.progress.bound();
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        if let Selectors::Lazy(tables) = &mut self.folded_ra {
            tables.bind(challenge);
        }
        self.progress.advance();
        Ok(())
    }
}

impl<F: JoltField, S: RaScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for RamRaVirtualizationKernel<F, S>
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
        if self.started != bind.is_some()
            || round != self.progress.bound() + usize::from(self.started)
            || round >= self.progress.total()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid RAM virtualization round",
            });
        }
        self.started = true;
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        if let Selectors::Device { scanner, columns } = &self.folded_ra {
            match RaRound::scan(
                scanner,
                &self.gruen,
                bind,
                round,
                previous_claim,
                *columns,
                *columns,
            )? {
                RaRound::Message(poly) => return Ok(poly),
                RaRound::Dense(values) => {
                    self.folded_ra = Selectors::Lazy(LazyFoldedRa::Dense(values));
                }
            }
        }
        Ok(self.message(self.tables()?, round, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if !self.started || self.progress.bound() + 1 != self.progress.total() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "unexpected RAM virtualization final bind",
            });
        }
        let _ = self.tables()?;
        Ok(self.bind(bind)?)
    }
}

impl<F: JoltField, S: RaScanner<F>> SumcheckKernel<F> for RamRaVirtualizationKernel<F, S> {
    type Relation = RamRaVirtualization<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamRaVirtualizationOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(RamRaVirtualizationOutputClaims {
            ram_ra: self.tables()?.final_values(),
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

    #[test]
    fn out_of_domain_address_fails_in_both_slots() {
        let shape = FixtureShape {
            log_t: 3,
            ram_k: 16,
        };
        with_ram_fixture(shape, vec![RamOp::Read { word: 9 }], |witness| {
            let relation = RamRaVirtualization::<Fr>::new(
                RamRaVirtualizationDimensions::new(shape.log_t, 1),
                vec![Fr::from_u64(0); 3],
                vec![Fr::from_u64(0); shape.log_t],
                CHUNK_BITS,
            );
            let claims = RamRaVirtualizationInputClaims {
                ram_ra_reduced: Fr::from_u64(0),
            };
            let points = RamRaVirtualizationInputClaims::<Vec<Fr>>::default();
            let challenges = NoChallenges::default();
            let slots: [&dyn PrepareKernel<Fr, RamRaVirtualization<Fr>>; 2] =
                [&OptimizedBackend, &StreamingRamRaVirtualization];
            for slot in slots {
                assert!(matches!(
                    slot.prepare(
                        &mut ProofSession::default(),
                        witness,
                        ProverInputs {
                            relation: &relation,
                            claims: &claims,
                            points: &points,
                            challenges: &challenges,
                        },
                    ),
                    Err(KernelError::InvariantViolation { .. })
                ));
            }
        });
    }

    /// The default slot, and the streaming slot that collects its own
    /// address column, against the reference tier.
    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>, seed: u64) {
        let slots: [&dyn PrepareKernel<Fr, RamRaVirtualization<Fr>>; 2] =
            [&OptimizedBackend, &StreamingRamRaVirtualization];
        for slot in slots {
            run_parity_with(
                shape,
                ops.clone(),
                seed,
                None,
                slot,
                |reference, optimized, claim, inputs| {
                    assert_parity(reference, optimized, claim, inputs, seed);
                },
            );
        }
    }

    type KernelBox = Box<dyn SumcheckKernel<Fr, Relation = RamRaVirtualization<Fr>>>;

    fn run_parity_with(
        shape: FixtureShape,
        ops: Vec<RamOp>,
        seed: u64,
        exceptional: Option<ExceptionalEq>,
        slot: &dyn PrepareKernel<Fr, RamRaVirtualization<Fr>>,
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
            let optimized = slot
                .prepare(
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
        let mut ops = vec![RamOp::None; 49];
        ops[0] = RamOp::Read { word: 0 };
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
                    &OptimizedBackend,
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
            &OptimizedBackend,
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

    #[test]
    fn parity_large_trace_exercises_fold_threshold_and_gather_pairs() {
        let mut ops = vec![RamOp::None; 3072];
        for (i, slot) in ops[..512].iter_mut().enumerate() {
            let word = ((i / 2) % 256) as u64;
            *slot = if i % 4 == 0 {
                RamOp::Write {
                    word,
                    post: (i as u64) + 1,
                }
            } else {
                RamOp::Read { word }
            };
        }
        for (offset, slot) in ops[1536..3072].iter_mut().enumerate() {
            let i = 1536 + offset;
            if i % 3 != 0 {
                let word = (((i * 73) ^ (i >> 2)) & 0x3fff) as u64;
                *slot = if i % 5 == 0 {
                    RamOp::Write {
                        word,
                        post: (i as u64) * 3 + 7,
                    }
                } else {
                    RamOp::Read { word }
                };
            }
        }
        run_parity(
            FixtureShape {
                log_t: 12,
                ram_k: 1 << 14,
            },
            ops,
            479,
        );
    }
}
