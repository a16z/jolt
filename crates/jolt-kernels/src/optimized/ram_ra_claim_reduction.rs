//! The optimized RAM RA claim-reduction (stage 5) kernel.
//!
//! Port of legacy `zkvm/claim_reductions/ram_ra.rs`. The summand
//! `(eq(r_cycle_raf, j) + γ·eq(r_cycle_rw, j) + γ²·eq(r_cycle_val, j)) · ra(r_address, j)`
//! has per-term tensor structure `eq_lo(j_lo)·eq_hi(j_hi)·H(j)` with
//! `H(j) = eq(r_address)[addresses[j]]` served off the session-shared RAM
//! access columns, so no round ever touches a dense `T`-sized table:
//!
//! - **Prefix rounds** (`log_T/2`, low-to-high): the round loop runs over
//!   `P_x[j_lo] = eq(r_x_lo)[j_lo]` and
//!   `Q_x[j_lo] = Σ_{j_hi} H[j]·eq(r_x_hi)[j_hi]` — six `O(√T)` tables, with
//!   `Q` built in one `O(T)` columns pass. Binding low variables commutes
//!   with summing out the high ones, so the messages equal the reference's
//!   dense-table rounds exactly.
//! - **Suffix rounds**: at the phase switch one more `O(T)` pass gathers
//!   `H'[j_hi] = Σ_{j_lo} eq(r_prefix)[j_lo]·H[j]` (the partial evaluation of
//!   `ra` at the prefix challenges); the bound prefix eq factors collapse to
//!   the scalars `eq(r_x_lo, r_prefix)` folded into the term coefficients.
//!
//! Round messages sample `t ∈ {0, 2}` with the engine hint supplying `s(1)`.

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
use super::support::{bind_pairs, pin_derived_term, RoundProgress};
use super::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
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
        RaReductionKernel::prepare(inputs, |log_t, ram_log_k| {
            let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
            super::ram_trace::validate_addresses(&addresses, 1usize << ram_log_k)?;
            Ok(RamAccesses::Column(addresses))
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
        RaReductionKernel::prepare(inputs, |log_t, ram_log_k| {
            RamEventLog::take(session, witness, log_t, 1usize << ram_log_k).map(RamAccesses::Events)
        })
    }
}

/// The reduction's checked geometry and input points, owned so the table
/// construction can leave the preparing thread.
struct ReductionInputs<F> {
    log_t: usize,
    ram_log_k: usize,
    /// The RAF, read-write, and value-check input points.
    points: [Vec<F>; TERMS],
    gamma: F,
}

impl<F: JoltField> ReductionInputs<F> {
    fn checked(
        inputs: &ProverInputs<'_, F, RamRaClaimReduction<F>>,
    ) -> Result<Self, KernelError<F>> {
        let relation = inputs.relation;
        let log_t = relation.trace_dimensions().log_t();
        let ram_log_k = relation.ram_log_k();
        let points = [
            inputs.points.raf().to_vec(),
            inputs.points.read_write().to_vec(),
            inputs.points.val_check().to_vec(),
        ];
        if points.iter().any(|point| point.len() != ram_log_k + log_t) {
            return Err(KernelError::InvariantViolation {
                reason: "RAM RA claim-reduction input point has the wrong variable count",
            });
        }
        Ok(Self {
            log_t,
            ram_log_k,
            points,
            gamma: inputs.challenges.gamma,
        })
    }
}

impl<F: JoltField> RaReductionKernel<F> {
    /// The reduction kernel over the accesses `accesses(log_T, log_K)` serves,
    /// after the input points' geometry checks.
    fn prepare(
        inputs: ProverInputs<'_, F, RamRaClaimReduction<F>>,
        accesses: impl FnOnce(usize, usize) -> Result<RamAccesses, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRaClaimReduction<F>>>, KernelError<F>> {
        let inputs = ReductionInputs::checked(&inputs)?;
        let accesses = accesses(inputs.log_t, inputs.ram_log_k)?;
        Ok(Box::new(Self::build(&inputs, accesses)))
    }

    fn build(inputs: &ReductionInputs<F>, accesses: RamAccesses) -> Self {
        let ReductionInputs {
            log_t,
            ram_log_k,
            ref points,
            gamma,
        } = *inputs;
        // The shared address prefix (the relation's `derive_opening_points`
        // hard-checks that all three inputs agree on it).
        let r_address = &points[1][..ram_log_k];
        let eq_address = eq_table(r_address);

        let gamma_powers = [F::one(), gamma, gamma * gamma];

        let prefix_bits = log_t / 2;
        let suffix_bits = log_t - prefix_bits;
        let cycle_points: [&[F]; TERMS] = [
            &points[0][ram_log_k..],
            &points[1][ram_log_k..],
            &points[2][ram_log_k..],
        ];
        let eq_hi = cycle_points.map(|r| eq_table(&r[..suffix_bits]));

        let phase = if prefix_bits == 0 {
            Phase::Suffix {
                h: gather_h_prime(&accesses, &eq_address, &[F::one()], 0, suffix_bits),
                eq_hi,
                scales: [F::one(); TERMS],
            }
        } else {
            Phase::Prefix {
                p: cycle_points.map(|r| eq_table(&r[suffix_bits..])),
                q: build_q_tables(&accesses, &eq_address, &eq_hi, prefix_bits),
                eq_hi,
                accesses,
                eq_address,
                r_cycle_lo: cycle_points.map(|r| r[suffix_bits..].to_vec()),
                challenges: Vec::with_capacity(prefix_bits),
            }
        };

        RaReductionKernel {
            progress: RoundProgress::new(log_t),
            prefix_bits,
            gamma_powers,
            phase,
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
type ReductionKernelBox<F> = Box<dyn SumcheckKernel<F, Relation = RamRaClaimReduction<F>>>;

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OptimizedBackend {
    /// Validates the geometry and address column before returning a job that builds the tables.
    pub(crate) fn ram_ra_claim_reduction_later<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamRaClaimReduction<F>>,
    ) -> Result<
        impl FnOnce() -> Result<ReductionKernelBox<F>, KernelError<F>> + Send + 'static,
        KernelError<F>,
    > {
        let inputs = ReductionInputs::checked(inputs)?;
        let addresses = SharedRamAddresses::shared(session, witness, inputs.log_t)?;
        super::ram_trace::validate_addresses(&addresses, 1usize << inputs.ram_log_k)?;
        Ok(move || {
            Ok(Box::new(RaReductionKernel::build(
                &inputs,
                RamAccesses::Column(addresses),
            )) as Box<_>)
        })
    }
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
    prefix_bits: usize,
) -> [Vec<F>; TERMS] {
    let prefix_size = 1usize << prefix_bits;
    match accesses {
        RamAccesses::Column(addresses) => {
            build_q_tables_column(addresses.prefix(), eq_address, eq_hi, prefix_size)
        }
        RamAccesses::Events(_) => {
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
    prefix_bits: usize,
    suffix_bits: usize,
) -> Vec<F> {
    let prefix_size = 1usize << prefix_bits;
    let suffix_size = 1usize << suffix_bits;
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
            let [h] = accesses.scatter(suffix_size, |[h]: &mut [Vec<F>; 1], c, address| {
                h[c >> prefix_bits] += eq_address[address] * eq_prefix[c & (prefix_size - 1)];
            });
            h
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "one kernel object per proof; boxing buys nothing"
)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F: JoltField> {
    Prefix {
        p: [Vec<F>; TERMS],
        q: [Vec<F>; TERMS],
        eq_hi: [Vec<F>; TERMS],
        accesses: RamAccesses,
        eq_address: Vec<F>,
        r_cycle_lo: [Vec<F>; TERMS],
        challenges: Vec<F>,
    },
    Suffix {
        h: Vec<F>,
        eq_hi: [Vec<F>; TERMS],
        #[cfg_attr(feature = "allocative", allocative(skip))]
        scales: [F; TERMS],
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RaReductionKernel<F: JoltField> {
    progress: RoundProgress,
    prefix_bits: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma_powers: [F; TERMS],
    phase: Phase<F>,
}

impl<F: JoltField> RaReductionKernel<F> {
    fn bind(&mut self, r: F) {
        self.progress.advance();
        match &mut self.phase {
            Phase::Prefix {
                p, q, challenges, ..
            } => {
                for table in p.iter_mut().chain(q.iter_mut()) {
                    bind_pairs(table, r);
                }
                challenges.push(r);
                if p[0].len() == 1 {
                    self.transition_to_suffix();
                }
            }
            Phase::Suffix { h, eq_hi, .. } => {
                bind_pairs(h, r);
                for table in eq_hi.iter_mut() {
                    bind_pairs(table, r);
                }
            }
        }
    }

    fn transition_to_suffix(&mut self) {
        let placeholder = Phase::Suffix {
            h: Vec::new(),
            eq_hi: [Vec::new(), Vec::new(), Vec::new()],
            scales: [F::one(); TERMS],
        };
        let Phase::Prefix {
            eq_hi,
            accesses,
            eq_address,
            r_cycle_lo,
            challenges,
            ..
        } = core::mem::replace(&mut self.phase, placeholder)
        else {
            debug_assert!(false, "transition called outside the prefix phase");
            return;
        };
        // Low-to-high challenges reversed give the big-endian prefix point.
        let r_prefix: Vec<F> = challenges.iter().rev().copied().collect();
        let eq_prefix = eq_table(&r_prefix);
        let h = gather_h_prime(
            &accesses,
            &eq_address,
            &eq_prefix,
            self.prefix_bits,
            self.progress.total() - self.prefix_bits,
        );
        let scales = core::array::from_fn(|x| EqPolynomial::<F>::mle(&r_cycle_lo[x], &r_prefix));
        self.phase = Phase::Suffix { h, eq_hi, scales };
        if eq_address.len() >= (1 << 16) {
            super::support::drop_on_dedicated_thread("ram-ra-claim-drop", (accesses, eq_address));
        }
    }

    /// `[s(0), s(2)]` of the current round polynomial; `s(1)` comes from the
    /// engine hint.
    fn message_evals(&self) -> [F; 2] {
        match &self.phase {
            Phase::Prefix { p, q, .. } => {
                let mut evals = [F::zero(); 2];
                for x in 0..TERMS {
                    let (p_x, q_x) = (&p[x], &q[x]);
                    let mut sum = [F::zero(); 2];
                    for y in 0..p_x.len() / 2 {
                        let (p_0, p_1) = (p_x[2 * y], p_x[2 * y + 1]);
                        let (q_0, q_1) = (q_x[2 * y], q_x[2 * y + 1]);
                        sum[0] += p_0 * q_0;
                        sum[1] += (p_1 + p_1 - p_0) * (q_1 + q_1 - q_0);
                    }
                    evals[0] += self.gamma_powers[x] * sum[0];
                    evals[1] += self.gamma_powers[x] * sum[1];
                }
                evals
            }
            Phase::Suffix { h, eq_hi, scales } => {
                let coeff: [F; TERMS] = core::array::from_fn(|x| self.gamma_powers[x] * scales[x]);
                let mut evals = [F::zero(); 2];
                for y in 0..h.len() / 2 {
                    let (h_0, h_1) = (h[2 * y], h[2 * y + 1]);
                    let mut eq_0 = F::zero();
                    let mut eq_2 = F::zero();
                    for x in 0..TERMS {
                        let (e_0, e_1) = (eq_hi[x][2 * y], eq_hi[x][2 * y + 1]);
                        eq_0 += coeff[x] * e_0;
                        eq_2 += coeff[x] * (e_1 + e_1 - e_0);
                    }
                    evals[0] += h_0 * eq_0;
                    evals[1] += (h_1 + h_1 - h_0) * eq_2;
                }
                evals
            }
        }
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for RaReductionKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        Ok(UnivariatePoly::from_evals_and_hint(
            previous_claim,
            &self.message_evals(),
        ))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for RaReductionKernel<F> {
    type Relation = RamRaClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamRaClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let Phase::Suffix { h, .. } = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM RA claim-reduction fully bound but still in the prefix phase",
            });
        };
        Ok(RamRaClaimReductionOutputClaims { ram_ra: h[0] })
    }

    /// Pin the factored eq tables to the verifier's scalar path: for each
    /// cycle point, `scale_x · eq_hi_x` fully bound must equal
    /// `derive_output_term` at the bound point.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let Phase::Suffix { eq_hi, scales, .. } = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM RA claim-reduction fully bound but still in the prefix phase",
            });
        };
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
                scales[x] * eq_hi[x][0],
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
