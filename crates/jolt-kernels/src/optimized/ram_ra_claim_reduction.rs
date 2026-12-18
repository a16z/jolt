//! The optimized RAM RA claim-reduction (stage 5) kernel.
//!
//! Port of legacy `zkvm/claim_reductions/ram_ra.rs`. The summand
//! `(eq(r_cycle_raf, j) + γ·eq(r_cycle_rw, j) + γ²·eq(r_cycle_val, j)) · ra(r_address, j)`
//! has per-term tensor structure `eq_lo(j_lo)·eq_hi(j_hi)·H(j)` with
//! `H(j) = eq(r_address)[addresses[j]]` computed by the active scanner.
//! No round needs a dense `T`-sized field table:
//!
//! - **Prefix rounds** (low-to-high): one scan builds
//!   `Q_x[j_lo] = Σ_{j_hi} H[j]·eq(r_x_hi)[j_hi]` for each cycle point.
//!   The kernel binds Q against the cached levels of the low equality
//!   factors. Binding low variables commutes
//!   with summing out the high ones, so the messages equal the reference's
//!   dense-table rounds exactly.
//! - **Suffix rounds**: at the phase switch one more `O(T)` pass gathers
//!   `H'[j_hi] = Σ_{j_lo} eq(r_prefix)[j_lo]·H[j]` (the partial evaluation of
//!   `ra` at the prefix challenges); the bound prefix eq factors collapse to
//!   the scalars `eq(r_x_lo, r_prefix)` folded into the term coefficients.
//!
//! Round messages recover the linear coefficient from `s(0) + s(1)` supplied by the engine.

use std::sync::Arc;

use jolt_claims::protocols::jolt::{JoltDerivedId, RamRaClaimReductionPublic};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
#[cfg(feature = "parallel")]
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage5::ram_ra_claim_reduction::{
    RamRaClaimReduction, RamRaClaimReductionOutputClaims,
};
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::ram_events::{RamEvent, RamEventLog};
use super::ram_trace::{RamAddresses, SharedRamAddresses, NO_ACCESS};
use super::support::{bind_pairs, map_reduce_chunks, pin_derived_term, RoundProgress};
use super::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

/// The three consumed claims (RAF, read-write, val-check), in γ-power order.
const TERMS: usize = 3;

impl<F: JoltField> PrepareKernel<F, RamRaClaimReduction<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaClaimReduction<F>>>, KernelError<F>> {
        OptimizedBackend::ram_ra_with_scanner(inputs, |log_t, address| {
            let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
            super::ram_trace::validate_addresses(&addresses, 1usize << address.len())?;
            Ok(HostRamRa {
                accesses: RamAccesses::Column(addresses),
                eq_address: eq_table(address),
            })
        })
    }
}

/// The streaming stage-5 slot: the reduction reads each access off the
/// [`RamEventLog`], which this last consumer takes from the session and
/// releases at the phase switch.
pub struct StreamingRamRaClaimReduction;

impl<F: JoltField> PrepareKernel<F, RamRaClaimReduction<F>> for StreamingRamRaClaimReduction {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRaClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaClaimReduction<F>>>, KernelError<F>> {
        OptimizedBackend::ram_ra_with_scanner(inputs, |log_t, address| {
            let log = RamEventLog::take(session, witness, log_t, 1usize << address.len())?;
            Ok(HostRamRa {
                accesses: RamAccesses::Events(log),
                eq_address: eq_table(address),
            })
        })
    }
}

impl StreamingRamRaClaimReduction {
    /// Called by a device slot that serves stage 5 in this slot's place, so
    /// the log that streaming host kernels in stages 2 and 4 parked does not
    /// outlive its last consumer.
    #[doc(hidden)]
    pub fn release_event_log(session: &mut ProofSession) {
        let _ = session.take::<RamEventLog>();
    }
}

#[doc(hidden)]
pub const fn ram_ra_prefix_vars(log_t: usize) -> usize {
    log_t / 2
}

/// The three prefix tables are in RAF, read-write and val-check order.
/// The second pass returns the folded selector in high-cycle order.
#[doc(hidden)]
pub trait RamRaScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    fn build_q(
        &self,
        eq_hi: &[Vec<F>; TERMS],
        width: usize,
    ) -> Result<[Vec<F>; TERMS], KernelError<F>>;
    fn fold(self, eq_prefix: &[F], height: usize) -> Result<Vec<F>, SumcheckKernelError<F>>;
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct HostRamRa<F> {
    accesses: RamAccesses,
    eq_address: Vec<F>,
}

impl<F: JoltField> RamRaScanner<F> for HostRamRa<F> {
    fn build_q(
        &self,
        eq_hi: &[Vec<F>; TERMS],
        width: usize,
    ) -> Result<[Vec<F>; TERMS], KernelError<F>> {
        Ok(build_q_tables(
            &self.accesses,
            &self.eq_address,
            eq_hi,
            width,
        ))
    }

    fn fold(self, eq_prefix: &[F], height: usize) -> Result<Vec<F>, SumcheckKernelError<F>> {
        let h = gather_h_prime(&self.accesses, &self.eq_address, eq_prefix, height);
        if self.eq_address.len() >= (1 << 16) {
            super::support::drop_on_dedicated_thread("ram-ra-claim-drop", self);
        }
        Ok(h)
    }
}

impl OptimizedBackend {
    #[doc(hidden)]
    pub fn ram_ra_with_scanner<F: JoltField, S: RamRaScanner<F>>(
        inputs: ProverInputs<'_, F, RamRaClaimReduction<F>>,
        scanner: impl FnOnce(usize, &[F]) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaClaimReduction<F>>>, KernelError<F>> {
        let log_t = inputs.relation.trace_dimensions().log_t();
        let ram_log_k = inputs.relation.ram_log_k();
        let points = [
            inputs.points.raf(),
            inputs.points.read_write(),
            inputs.points.val_check(),
        ];
        if log_t >= usize::BITS as usize
            || ram_log_k >= usize::BITS as usize
            || points.iter().any(|point| point.len() != ram_log_k + log_t)
        {
            return Err(KernelError::InvariantViolation {
                reason: "RAM RA claim-reduction has invalid dimensions",
            });
        }
        // derive_opening_points requires a shared address prefix.
        let scanner = scanner(log_t, &points[1][..ram_log_k])?;
        let gamma = inputs.challenges.gamma;
        let gamma_powers = [F::one(), gamma, gamma * gamma];

        let prefix_bits = ram_ra_prefix_vars(log_t);
        let suffix_bits = log_t - prefix_bits;
        let cycle_points = points.map(|p| &p[ram_log_k..]);
        // Each cached level supplies the equality weights above the current
        // pair. The top suffix level goes directly to the scanner.
        let mut eq = cycle_points.map(|point| CycleEq {
            levels: EqPolynomial::evals_cached_msb(&point[..suffix_bits], None),
            point: point.to_vec(),
            bound: F::one(),
        });
        let eq_hi = eq
            .each_mut()
            .map(|term| term.levels.swap_remove(suffix_bits));

        let phase = if prefix_bits == 0 {
            Phase::Suffix(checked_fold(scanner, &[F::one()], 1 << suffix_bits)?)
        } else {
            let width = 1 << prefix_bits;
            let q = scanner.build_q(&eq_hi, width)?;
            if q.iter().any(|column| column.len() != width) {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong RAM RA prefix column length",
                });
            }
            drop(eq_hi);
            for term in &mut eq {
                term.levels.extend(EqPolynomial::evals_cached_msb(
                    &term.point[suffix_bits..log_t - 1],
                    None,
                ));
            }
            Phase::Prefix {
                q,
                scanner,
                challenges: Vec::with_capacity(prefix_bits),
            }
        };

        Ok(Box::new(RaReductionKernel {
            progress: RoundProgress::new(log_t),
            gamma_powers,
            eq,
            phase,
        }))
    }
}

fn checked_fold<F: JoltField, S: RamRaScanner<F>>(
    scanner: S,
    eq_prefix: &[F],
    height: usize,
) -> Result<Vec<F>, SumcheckKernelError<F>> {
    let h = scanner.fold(eq_prefix, height)?;
    if h.len() != height {
        return Err(SumcheckKernelError::InvariantViolation {
            reason: "wrong RAM RA suffix length",
        });
    }
    Ok(h)
}

/// Where the reduction reads each accessing cycle's remapped address.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum RamAccesses {
    /// The default kernels' session-shared address column.
    Column(Arc<RamAddresses>),
    /// The streaming family's event log.
    Events(RamEventLog),
}

impl RamAccesses {
    /// `N` tables of `len` entries summing `term(tables, cycle, address)` over
    /// the accesses.
    fn scatter<F: JoltField, const N: usize>(
        &self,
        len: usize,
        term: impl Fn(&mut [Vec<F>; N], usize, usize) + Sync,
    ) -> [Vec<F>; N] {
        match self {
            Self::Column(addresses) => scatter_column(addresses.prefix(), len, term),
            Self::Events(log) => scatter_events(log.events(), len, term),
        }
    }
}

/// [`RamAccesses::scatter`] over the address column, in `2^14`-cycle chunks
/// folded into per-split tables.
fn scatter_column<F: JoltField, const N: usize>(
    addresses: &[u32],
    len: usize,
    term: impl Fn(&mut [Vec<F>; N], usize, usize) + Sync,
) -> [Vec<F>; N] {
    let fill = |tables: &mut [Vec<F>; N], base: usize, chunk: &[u32]| {
        for (i, &address) in chunk.iter().enumerate() {
            if address != NO_ACCESS {
                term(tables, base + i, address as usize);
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        const CHUNK: usize = 1 << 14;
        addresses
            .par_chunks(CHUNK)
            .enumerate()
            .fold(
                || core::array::from_fn(|_| unsafe_allocate_zero_vec(len)),
                |mut tables, (chunk_index, chunk)| {
                    fill(&mut tables, chunk_index * CHUNK, chunk);
                    tables
                },
            )
            .reduce(
                || core::array::from_fn(|_| unsafe_allocate_zero_vec(len)),
                |mut acc, tables| {
                    for (acc_x, table) in acc.iter_mut().zip(&tables) {
                        for (a, v) in acc_x.iter_mut().zip(table) {
                            *a += *v;
                        }
                    }
                    acc
                },
            )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut tables = core::array::from_fn(|_| vec![F::zero(); len]);
        fill(&mut tables, 0, addresses);
        tables
    }
}

/// Events per [`scatter_events`] task: one task, and no extra slot, for up to
/// this many.
const EVENTS_PER_TASK: usize = 1 << 14;

/// [`RamAccesses::scatter`] over the event log: one task per
/// [`EVENTS_PER_TASK`] events, up to the pool's thread count, each filling
/// one slot; slot 0 is the result and the others merge into it in place.
fn scatter_events<F: JoltField, const N: usize>(
    events: &[RamEvent],
    len: usize,
    term: impl Fn(&mut [Vec<F>; N], usize, usize) + Sync,
) -> [Vec<F>; N] {
    let zero = || core::array::from_fn(|_| vec![F::zero(); len]);
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    let tasks = events.len().div_ceil(EVENTS_PER_TASK).clamp(1, threads);
    let per_task = events.len().div_ceil(tasks).max(1);
    let mut total: [Vec<F>; N] = zero();
    let mut extra: Vec<[Vec<F>; N]> = (1..tasks).map(|_| zero()).collect();
    let fill = |(slot, chunk): (&mut [Vec<F>; N], &[RamEvent])| {
        for event in chunk {
            if let Some(address) = event.address {
                term(slot, event.cycle as usize, address as usize);
            }
        }
    };
    #[cfg(feature = "parallel")]
    rayon::iter::once(&mut total)
        .chain(extra.par_iter_mut())
        .zip(events.par_chunks(per_task))
        .for_each(fill);
    #[cfg(not(feature = "parallel"))]
    core::iter::once(&mut total)
        .chain(extra.iter_mut())
        .zip(events.chunks(per_task))
        .for_each(fill);
    for slot in extra {
        for (table, partial) in total.iter_mut().zip(slot) {
            for (sum, value) in table.iter_mut().zip(partial) {
                *sum += value;
            }
        }
    }
    total
}

fn build_q_tables<F: JoltField>(
    accesses: &RamAccesses,
    eq_address: &[F],
    eq_hi: &[Vec<F>; TERMS],
    prefix_size: usize,
) -> [Vec<F>; TERMS] {
    match accesses {
        RamAccesses::Column(addresses) => {
            build_q_tables_column(addresses.prefix(), eq_address, eq_hi, prefix_size)
        }
        RamAccesses::Events(_) => {
            let prefix_bits = prefix_size.ilog2();
            accesses.scatter(prefix_size, |q: &mut [Vec<F>; TERMS], c, address| {
                let c_lo = c & (prefix_size - 1);
                let c_hi = c >> prefix_bits;
                let h_c = eq_address[address];
                for x in 0..TERMS {
                    q[x][c_lo] += h_c * eq_hi[x][c_hi];
                }
            })
        }
    }
}

fn build_q_tables_column<F: JoltField>(
    prefix: &[u32],
    eq_address: &[F],
    eq_hi: &[Vec<F>; TERMS],
    prefix_size: usize,
) -> [Vec<F>; TERMS] {
    debug_assert!(eq_address.len().is_power_of_two());
    let mask = eq_address.len() - 1;
    let accumulate_block = |acc: &mut [[F::Accumulator; TERMS]], c_hi: usize, chunk: &[u32]| {
        let e = [eq_hi[0][c_hi], eq_hi[1][c_hi], eq_hi[2][c_hi]];
        let mut add = |idx: usize, address: u32| {
            if address != NO_ACCESS {
                let h = eq_address[(address as usize) & mask];
                let slot = &mut acc[idx];
                for x in 0..TERMS {
                    slot[x].fmadd(h, e[x]);
                }
            }
        };
        let (quads, rem) = chunk.as_chunks::<4>();
        for (q, quad) in quads.iter().enumerate() {
            if (quad[0] & quad[1] & quad[2] & quad[3]) != NO_ACCESS {
                for (lane, &address) in quad.iter().enumerate() {
                    add(4 * q + lane, address);
                }
            }
        }
        let rem_base = quads.len() * 4;
        for (offset, &address) in rem.iter().enumerate() {
            add(rem_base + offset, address);
        }
    };
    let reduce_acc = |acc: Vec<[F::Accumulator; TERMS]>| -> [Vec<F>; TERMS] {
        let mut tables: [Vec<F>; TERMS] = core::array::from_fn(|_| Vec::with_capacity(prefix_size));
        for slot in acc {
            for x in 0..TERMS {
                tables[x].push(slot[x].reduce());
            }
        }
        tables
    };

    #[cfg(feature = "parallel")]
    {
        const BLOCKS_PER_TASK: usize = 32;
        prefix
            .par_chunks(BLOCKS_PER_TASK * prefix_size)
            .enumerate()
            .fold(
                || vec![[F::Accumulator::default(); TERMS]; prefix_size],
                |mut acc, (task_idx, big_chunk)| {
                    let hi_base = task_idx * BLOCKS_PER_TASK;
                    for (local_hi, chunk) in big_chunk.chunks(prefix_size).enumerate() {
                        accumulate_block(&mut acc, hi_base + local_hi, chunk);
                    }
                    acc
                },
            )
            .map(reduce_acc)
            .reduce(
                || core::array::from_fn(|_| unsafe_allocate_zero_vec(prefix_size)),
                |mut acc, tables| {
                    for (acc_x, table) in acc.iter_mut().zip(&tables) {
                        for (a, v) in acc_x.iter_mut().zip(table) {
                            *a += *v;
                        }
                    }
                    acc
                },
            )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut acc = vec![[F::Accumulator::default(); TERMS]; prefix_size];
        for (c_hi, chunk) in prefix.chunks(prefix_size).enumerate() {
            accumulate_block(&mut acc, c_hi, chunk);
        }
        reduce_acc(acc)
    }
}

fn gather_h_prime<F: JoltField>(
    accesses: &RamAccesses,
    eq_address: &[F],
    eq_prefix: &[F],
    suffix_size: usize,
) -> Vec<F> {
    let prefix_size = eq_prefix.len();
    match accesses {
        RamAccesses::Column(addresses) => {
            debug_assert!(eq_address.len().is_power_of_two());
            let mask = eq_address.len() - 1;
            let prefix = addresses.prefix();
            let active = prefix.len().div_ceil(prefix_size).min(suffix_size);
            let mut h = vec![F::zero(); suffix_size];
            let sum_chunk = |chunk: &[u32]| -> F {
                let mut acc = F::Accumulator::default();
                let mut add = |idx: usize, address: u32| {
                    if address != NO_ACCESS {
                        acc.fmadd(eq_address[(address as usize) & mask], eq_prefix[idx]);
                    }
                };
                let (quads, rem) = chunk[..chunk.len().min(eq_prefix.len())].as_chunks::<4>();
                for (q, quad) in quads.iter().enumerate() {
                    if (quad[0] & quad[1] & quad[2] & quad[3]) != NO_ACCESS {
                        for (lane, &address) in quad.iter().enumerate() {
                            add(4 * q + lane, address);
                        }
                    }
                }
                let rem_base = quads.len() * 4;
                for (offset, &address) in rem.iter().enumerate() {
                    add(rem_base + offset, address);
                }
                acc.reduce()
            };
            #[cfg(feature = "parallel")]
            {
                const BLOCKS_PER_TASK: usize = 8;
                h[..active]
                    .par_chunks_mut(BLOCKS_PER_TASK)
                    .zip(prefix.par_chunks(BLOCKS_PER_TASK * prefix_size))
                    .for_each(|(slots, big_chunk)| {
                        for (slot, chunk) in slots.iter_mut().zip(big_chunk.chunks(prefix_size)) {
                            *slot = sum_chunk(chunk);
                        }
                    });
            }
            #[cfg(not(feature = "parallel"))]
            h[..active]
                .iter_mut()
                .zip(prefix.chunks(prefix_size))
                .for_each(|(slot, chunk)| *slot = sum_chunk(chunk));
            h
        }
        RamAccesses::Events(_) => {
            let prefix_bits = prefix_size.ilog2();
            let [h] = accesses.scatter(suffix_size, |[h]: &mut [Vec<F>; 1], c, address| {
                h[c >> prefix_bits] += eq_address[address] * eq_prefix[c & (prefix_size - 1)];
            });
            h
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F: JoltField, S> {
    Prefix {
        q: [Vec<F>; TERMS],
        scanner: S,
        challenges: Vec<F>,
    },
    Suffix(Vec<F>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CycleEq<F> {
    levels: Vec<Vec<F>>,
    point: Vec<F>,
    bound: F,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RaReductionKernel<F: JoltField, S> {
    progress: RoundProgress,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma_powers: [F; TERMS],
    eq: [CycleEq<F>; TERMS],
    phase: Phase<F, S>,
}

impl<F: JoltField, S: RamRaScanner<F>> RaReductionKernel<F, S> {
    fn bind(&mut self, r: F) -> Result<(), SumcheckKernelError<F>> {
        self.progress.advance();
        let remaining = self.progress.total() - self.progress.bound();
        for term in &mut self.eq {
            let t = term.point[remaining];
            term.bound *= (F::one() - t) * (F::one() - r) + t * r;
            let _ = term.levels.pop();
        }
        match &mut self.phase {
            Phase::Prefix { q, challenges, .. } => {
                challenges.push(r);
                if q[0].len() == 2 {
                    self.transition_to_suffix(1 << remaining)?;
                } else {
                    #[cfg(feature = "parallel")]
                    if q[0].len() >= 1024 {
                        q.par_iter_mut().for_each(|table| bind_pairs(table, r));
                        return Ok(());
                    }
                    for table in q {
                        bind_pairs(table, r);
                    }
                }
            }
            Phase::Suffix(h) => bind_pairs(h, r),
        }
        Ok(())
    }

    fn transition_to_suffix(&mut self, height: usize) -> Result<(), SumcheckKernelError<F>> {
        let Phase::Prefix {
            scanner,
            mut challenges,
            ..
        } = core::mem::replace(&mut self.phase, Phase::Suffix(Vec::new()))
        else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM RA prefix already bound",
            });
        };
        // Low-to-high challenges reversed give the big-endian prefix point.
        challenges.reverse();
        self.phase = Phase::Suffix(checked_fold(scanner, &eq_table(&challenges), height)?);
        Ok(())
    }

    fn message(&self, previous_claim: F) -> UnivariatePoly<F> {
        let index = self.progress.total() - self.progress.bound() - 1;
        let tables = match &self.phase {
            Phase::Prefix { q, .. } => q.each_ref().map(Vec::as_slice),
            Phase::Suffix(h) => [h.as_slice(); TERMS],
        };
        // The three current eq factors have different coordinates, so the
        // aggregate claim alone cannot recover their individual slopes.
        // Accumulate both endpoints before applying (1-t) + (2t-1)X.
        let eq = &self.eq;
        let powers = self.gamma_powers;
        let [zero, leading] = map_reduce_chunks(
            tables[0].len() / 2,
            256,
            |range| {
                let mut zero = F::zero();
                let mut leading = F::zero();
                for ((term, gamma), values) in eq.iter().zip(powers).zip(tables) {
                    let mut lo = F::Accumulator::default();
                    let mut hi = F::Accumulator::default();
                    let weights = &term.levels[index][range.clone()];
                    for (&[a, b], &w) in
                        values.as_chunks::<2>().0[range.clone()].iter().zip(weights)
                    {
                        lo.fmadd(a, w);
                        hi.fmadd(b, w);
                    }
                    let a = lo.reduce();
                    let t = term.point[index];
                    let scale = gamma * term.bound;
                    zero += scale * (F::one() - t) * a;
                    leading += scale * (t + t - F::one()) * (hi.reduce() - a);
                }
                [zero, leading]
            },
            |[a, b], [c, d]| [a + c, b + d],
            || [F::zero(); 2],
        );
        UnivariatePoly::new(vec![zero, previous_claim - zero - zero - leading, leading])
    }
}

impl<F: JoltField, S: RamRaScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for RaReductionKernel<F, S>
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
        if round >= self.num_rounds()
            || round != self.progress.bound() + usize::from(bind.is_some())
            || bind.is_some() != (round != 0)
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid RAM RA reduction round",
            });
        }
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(self.message(previous_claim))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if self.progress.bound() + 1 != self.num_rounds() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM RA reduction expected its final challenge",
            });
        }
        self.bind(bind)
    }
}

impl<F: JoltField, S: RamRaScanner<F>> SumcheckKernel<F> for RaReductionKernel<F, S> {
    type Relation = RamRaClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamRaClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let Phase::Suffix(h) = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM RA claim-reduction fully bound but still in the prefix phase",
            });
        };
        Ok(RamRaClaimReductionOutputClaims { ram_ra: h[0] })
    }

    /// Pin each independently bound equality factor to the verifier's scalar path.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let ids = [
            RamRaClaimReductionPublic::EqCycleRaf,
            RamRaClaimReductionPublic::EqCycleReadWrite,
            RamRaClaimReductionPublic::EqCycleValCheck,
        ];
        for (x, public_id) in ids.into_iter().enumerate() {
            pin_derived_term(
                relation,
                JoltDerivedId::from(public_id),
                input_points,
                output_points,
                challenges,
                self.eq[x].bound,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module: fail loudly")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::geometry::ram::ram_ra_claim_reduction;
    use jolt_claims::protocols::jolt::relations::ram::{
        RamRaClaimReductionChallenges, RamRaClaimReductionInputClaims,
    };
    use jolt_field::{Fr, Ring};

    use jolt_witness::TraceBackend;

    use super::super::testing::{assert_parity, ram_fixture, random_scalars, FixtureShape, RamOp};
    use super::*;
    use crate::reference::views::address_fold;
    use crate::ReferenceBackend;

    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>, seed: u64) {
        parity_on(&ram_fixture(shape, Vec::new(), ops), shape, seed);
    }

    /// The default and streaming slots against the reference tier; the
    /// streaming slot takes the session's event log.
    fn parity_on(witness: &TraceBackend, shape: FixtureShape, seed: u64) {
        let r_address = random_scalars(shape.log_k(), seed);
        let r_cycle_raf = random_scalars(shape.log_t, seed ^ 0x11);
        let r_cycle_rw = random_scalars(shape.log_t, seed ^ 0x22);
        let r_cycle_val = random_scalars(shape.log_t, seed ^ 0x33);
        let gamma = random_scalars(1, seed ^ 0x44)[0];

        let relation =
            RamRaClaimReduction::<Fr>::new(TraceDimensions::new(shape.log_t), shape.log_k());
        let claims = RamRaClaimReductionInputClaims {
            raf: Fr::from_u64(0),
            read_write: Fr::from_u64(0),
            val_check: Fr::from_u64(0),
        };
        let points = RamRaClaimReductionInputClaims::<Vec<Fr>> {
            raf: [r_address.clone(), r_cycle_raf.clone()].concat(),
            read_write: [r_address.clone(), r_cycle_rw.clone()].concat(),
            val_check: [r_address.clone(), r_cycle_val.clone()].concat(),
        };
        let challenges = RamRaClaimReductionChallenges { gamma };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };

        let ra_folded =
            address_fold::<Fr>(witness, ram_ra_claim_reduction(), shape.log_t, &r_address).unwrap();
        let eq_raf = eq_table::<Fr>(&r_cycle_raf);
        let eq_rw = eq_table::<Fr>(&r_cycle_rw);
        let eq_val = eq_table::<Fr>(&r_cycle_val);
        let input_claim = (0..1usize << shape.log_t)
            .map(|j| (eq_raf[j] + gamma * eq_rw[j] + gamma * gamma * eq_val[j]) * ra_folded[j])
            .sum();

        let slots: [&dyn PrepareKernel<Fr, RamRaClaimReduction<Fr>>; 2] =
            [&OptimizedBackend, &StreamingRamRaClaimReduction];
        for slot in slots {
            let reference = PrepareKernel::<Fr, _>::prepare(
                &ReferenceBackend,
                &mut ProofSession::default(),
                witness,
                inputs(),
            )
            .unwrap();
            let mut session = ProofSession::default();
            let optimized = slot.prepare(&mut session, witness, inputs()).unwrap();
            assert!(session.state::<RamEventLog>().is_none());
            assert_parity(reference, optimized, input_claim, &inputs(), seed ^ 0x55);
        }
    }

    fn mixed_ops() -> Vec<RamOp> {
        vec![
            RamOp::Write { word: 2, post: 7 },
            RamOp::Read { word: 2 },
            RamOp::Write { word: 5, post: 1 },
            RamOp::None,
            RamOp::Read { word: 5 },
            RamOp::Write { word: 2, post: 3 },
        ]
    }

    #[test]
    fn matches_reference_on_mixed_traffic() {
        run_parity(FixtureShape { log_t: 4, ram_k: 8 }, mixed_ops(), 53);
    }

    #[test]
    fn matches_reference_on_odd_log_t() {
        let mut ops = mixed_ops();
        ops.extend([
            RamOp::Read { word: 2 },
            RamOp::Write { word: 3, post: 9 },
            RamOp::None,
            RamOp::Read { word: 3 },
        ]);
        run_parity(FixtureShape { log_t: 5, ram_k: 8 }, ops, 59);
    }

    /// Increments without an access never reach `H`, and a trace without
    /// RAM events reduces to zero.
    #[test]
    fn matches_reference_with_unmapped_increments_and_without_events() {
        let shape = FixtureShape { log_t: 4, ram_k: 8 };
        let mut ops = mixed_ops();
        ops.insert(1, RamOp::UnmappedWrite { pre: 6, post: 2 });
        run_parity(shape, ops, 67);
        parity_on(&ram_fixture(shape, Vec::new(), Vec::new()), shape, 71);
    }

    #[test]
    fn matches_reference_on_single_round() {
        // `log_T = 1` has no prefix rounds: the kernel starts in the suffix
        // phase, gathering `H` over the single cycle bit.
        run_parity(
            FixtureShape { log_t: 1, ram_k: 8 },
            vec![RamOp::Write { word: 1, post: 4 }],
            61,
        );
    }
}
