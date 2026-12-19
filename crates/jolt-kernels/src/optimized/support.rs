mod product_sum;
mod repeat_cache;
pub(crate) use product_sum::{LowDegreeProductSum, TailFactorProducts};
pub(crate) use repeat_cache::{repeat_hash, repeats_often, repeats_often_in_window, RepeatCache};

use std::ops::Range;
#[cfg(feature = "parallel")]
use std::thread::Builder;

use jolt_field::{Accumulator, JoltField};
use jolt_poly::{
    BindingOrder, EqPolynomial, GruenRound, GruenSplitEqPolynomial, LtPolynomial, Polynomial,
    TensorEqTable, UnivariatePoly,
};
use jolt_sumcheck::SumcheckError;
#[cfg(feature = "parallel")]
use jolt_utils::par_collect_windows;
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_utils::par_collect_windows_into;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, DerivedIdOf, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::VerifierError;
use jolt_witness::{
    stream_witnesses, JoltWitnessPlane, RandomAccessRows, RowSource, StreamConsumer, WitnessBundle,
    WitnessError,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::SumcheckKernelError;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) const fn missing_eval_source<F: JoltField>(kind: &'static str) -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource { kind }
}

/// A kernel's bound-round count against its total — the one home of the
/// "claims only after every round is bound" invariant.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RoundProgress {
    bound: usize,
    total: usize,
}

impl RoundProgress {
    pub(crate) fn new(total: usize) -> Self {
        Self { bound: 0, total }
    }

    /// Total rounds — the kernel's `ProveRounds::num_rounds`.
    pub(crate) fn total(&self) -> usize {
        self.total
    }

    pub(crate) fn bound(&self) -> usize {
        self.bound
    }

    pub(crate) fn advance(&mut self) {
        self.bound += 1;
    }

    /// Gate for every output-claim / derived-table entry point.
    pub(crate) fn require_complete<F: JoltField>(&self) -> Result<(), SumcheckKernelError<F>> {
        if self.bound == self.total {
            Ok(())
        } else {
            Err(SumcheckKernelError::NotFullyBound {
                remaining: self.total - self.bound,
            })
        }
    }
}

/// A bound-round count against its total, as [`RoundOrder`] reads it.
pub(crate) trait RoundCount {
    fn bound(&self) -> usize;
    fn total(&self) -> usize;
}

impl RoundCount for RoundProgress {
    fn bound(&self) -> usize {
        RoundProgress::bound(self)
    }

    fn total(&self) -> usize {
        RoundProgress::total(self)
    }
}

/// A bound-round count plus the driver's round order: round 0 comes without a
/// bind and each later round binds the round before it. Round 0 counts once
/// its message is recorded, so an unbound round 0 whose message fails leaves
/// the order unchanged; a later round counts once its bind advances the order.
/// A kernel that revisits its challenges keeps them in the order as
/// [`RoundChallenges`], so their number is its one bound-round count.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RoundOrder<P = RoundProgress> {
    progress: P,
    started: bool,
}

impl RoundOrder {
    pub(crate) fn new(total: usize) -> Self {
        Self {
            progress: RoundProgress::new(total),
            started: false,
        }
    }

    pub(crate) fn advance(&mut self) {
        self.progress.advance();
    }
}

impl<F: JoltField> RoundOrder<RoundChallenges<F>> {
    pub(crate) fn with_challenges(total: usize) -> Self {
        Self {
            progress: RoundChallenges::new(total),
            started: false,
        }
    }

    /// Advances the order, keeping the bound round's `challenge`.
    pub(crate) fn push(&mut self, challenge: F) {
        self.progress.push(challenge);
    }
}

impl<P: RoundCount> RoundOrder<P> {
    pub(crate) fn progress(&self) -> &P {
        &self.progress
    }

    pub(crate) fn check_round<F: JoltField>(
        &self,
        bind: bool,
        round: usize,
    ) -> Result<(), SumcheckKernelError<F>> {
        if bind != self.started
            || round != self.progress.bound() + usize::from(self.started)
            || round >= self.progress.total()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "sumcheck round out of order",
            });
        }
        Ok(())
    }

    pub(crate) fn record_message(&mut self) {
        self.started = true;
    }

    pub(crate) fn check_final_bind<F: JoltField>(&self) -> Result<(), SumcheckKernelError<F>> {
        if !self.started || self.progress.bound() + 1 != self.progress.total() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "final bind out of order",
            });
        }
        Ok(())
    }
}

/// Below this many rows, a sequential split-eq fold avoids Rayon pool wakeups
/// and per-block scratch allocations across small tail rounds.
const SMALL_FOLD_PREFIX_THRESHOLD: usize = 1024;

pub(crate) fn fold_out_in_prefix_with_threshold<F: JoltField, OuterAcc: Send, InnerAcc: Send>(
    eq: &GruenSplitEqPolynomial<F>,
    len: usize,
    threshold: usize,
    make_inner: impl Fn() -> InnerAcc + Sync + Send,
    inner_step: impl Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
    outer_step: impl Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
    merge: impl Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
) -> OuterAcc {
    if len >= threshold {
        return eq.par_fold_out_in_prefix(len, make_inner, inner_step, outer_step, merge);
    }
    let e_out = eq.e_out_current();
    let e_in = eq.e_in_current();
    assert!(len <= e_out.len() * e_in.len());
    let outer_len = len.div_ceil(e_in.len());
    let mut acc = None;
    for (x_out, &e_out_val) in e_out[..outer_len].iter().enumerate() {
        let mut inner_acc = make_inner();
        let inner_len = (len - x_out * e_in.len()).min(e_in.len());
        for (x_in, &e_in_val) in e_in[..inner_len].iter().enumerate() {
            let row = eq.group_index(x_out, x_in);
            inner_step(&mut inner_acc, row, x_in, e_in_val);
        }
        let value = outer_step(x_out, e_out_val, inner_acc);
        acc = Some(match acc {
            Some(acc) => merge(acc, value),
            None => value,
        });
    }
    acc.unwrap_or_else(|| outer_step(0, F::zero(), make_inner()))
}

pub(crate) fn fold_out_in_prefix<F: JoltField, OuterAcc: Send, InnerAcc: Send>(
    eq: &GruenSplitEqPolynomial<F>,
    len: usize,
    make_inner: impl Fn() -> InnerAcc + Sync + Send,
    inner_step: impl Fn(&mut InnerAcc, usize, usize, F) + Sync + Send,
    outer_step: impl Fn(usize, F, InnerAcc) -> OuterAcc + Sync + Send,
    merge: impl Fn(OuterAcc, OuterAcc) -> OuterAcc + Sync + Send,
) -> OuterAcc {
    fold_out_in_prefix_with_threshold(
        eq,
        len,
        SMALL_FOLD_PREFIX_THRESHOLD,
        make_inner,
        inner_step,
        outer_step,
        merge,
    )
}

/// The streaming chunk of [`collect_rows`]: large enough that the per-chunk
/// rayon extraction dispatch amortizes (the stock bundle pass uses 2^12-row
/// chunks — at 2^23 cycles the two thousand dispatches rival the extraction
/// itself).
const COLLECT_ROWS_CHUNK: usize = 1 << 16;

pub(crate) fn collect_par_map<B: WitnessBundle, V: Copy + Send>(
    access: &RandomAccessRows,
    cycles: usize,
    pack: impl Fn(B) -> V + Send + Sync,
) -> Result<Vec<V>, WitnessError> {
    let window = |index| access.window::<B>(index).map(&pack);
    #[cfg(feature = "parallel")]
    return par_collect_windows(cycles, window);
    #[cfg(not(feature = "parallel"))]
    (0..cycles).map(window).collect()
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn collect_par_map_into<B: WitnessBundle, V: Copy + Send>(
    access: &RandomAccessRows,
    cycles: usize,
    out: &mut Vec<V>,
    pack: impl Fn(B) -> V + Send + Sync,
) -> Result<(), WitnessError> {
    par_collect_windows_into(out, cycles, |index| access.window::<B>(index).map(&pack))
}

/// `jolt_witness::collect_bundles` with a wider streaming chunk and a
/// pre-sized destination (the stock pass also grows its vector realloc by
/// realloc). Chunk size never changes the collected bundles — the pass
/// carries the lookahead row across chunk boundaries — so this is walk-shape
/// only.
pub(crate) fn collect_rows<B: WitnessBundle + Copy + Send + Sync>(
    source: &(impl RowSource + ?Sized),
    cycles: usize,
) -> Result<Vec<B>, WitnessError> {
    if let Some(access) = source.random_access() {
        if cycles <= access.cycles() {
            return collect_par_map(&access, cycles, |bundle: B| bundle);
        }
    }
    struct Presized<B> {
        rows: Vec<B>,
    }
    impl<B: WitnessBundle + Copy + Send + Sync> StreamConsumer for Presized<B> {
        type Witness = B;

        fn consume(&mut self, chunk: &[B]) {
            self.rows.extend_from_slice(chunk);
        }
    }
    let mut consumers = (Presized::<B> {
        rows: Vec::with_capacity(cycles),
    },);
    stream_witnesses(source, 0..cycles, COLLECT_ROWS_CHUNK, &mut consumers)?;
    Ok(consumers.0.rows)
}

/// Largest factor count [`accumulate_product_grid`] accepts; `n!` must fit a
/// `u64` for the finite-difference extension. Kernels whose factor count
/// follows the one-hot chunk widths reject a larger one at construction.
pub(crate) const MAX_GRID_FACTORS: usize = 20;

/// Scratch length [`accumulate_product_grid`] needs for `n` factors: two
/// child tables per tree level plus one difference table.
pub(crate) const fn product_grid_scratch_len(n: usize) -> usize {
    6 * n + 2
}

/// Largest factor count whose grid is cheaper to walk directly (every
/// factor multiplied at every point) than through the product tree.
const DIRECT_GRID_FACTORS: usize = 4;

/// Accumulates `Π factors` into `lane`, fusing the last multiply into the
/// deferred-reduction accumulator. Requires at least two factors.
#[inline]
fn accumulate_product<F: JoltField>(factors: &[F], lane: &mut F::Accumulator) {
    let last = factors.len() - 1;
    let mut product = factors[0];
    for factor in &factors[1..last] {
        product *= *factor;
    }
    lane.fmadd(product, factors[last]);
}

/// Walk one row's product grid: with `evals` the `t = 1` values of `n`
/// linear factors and `steps` their slopes, accumulate their product at
/// `t = 1, …, n − 1` into `lanes[t − 1]` and its leading coefficient
/// `Π steps` into `lanes[n − 1]`, where `n = lanes.len() ≥ 2`.
///
/// Above [`DIRECT_GRID_FACTORS`] the product is built as a balanced tree:
/// each node multiplies its two halves pointwise at exactly as many points
/// as its degree, after extending both halves to those points by finite
/// differences (additions only). That costs `O(n log n)` multiplications
/// instead of the `n · (n − 2)` of multiplying every factor at every point;
/// the root's multiplications fuse into the deferred-reduction lanes.
/// Four, five, eight, and nine factors take unrolled forms of the same tree that keep
/// every table on the stack.
/// `scratch` must hold [`product_grid_scratch_len`]`(n)` elements.
#[inline]
pub(crate) fn accumulate_product_grid<F: JoltField>(
    evals: &[F],
    steps: &[F],
    lanes: &mut [F::Accumulator],
    scratch: &mut [F],
) {
    let n = lanes.len();
    debug_assert!((2..=MAX_GRID_FACTORS).contains(&n));
    debug_assert_eq!(evals.len(), n);
    debug_assert_eq!(steps.len(), n);
    match (evals, steps, lanes) {
        (
            [a, b, c, d, e, f, g, h, i],
            [da, db, dc, dd, de, df, dg, dh, di],
            lanes @ [_, _, _, _, _, _, _, _, _],
        ) if db.is_zero() && dc.is_zero() && dd.is_zero() && de.is_zero() => {
            let constant = *b * *c * *d * *e;
            let samples = quintic_product_samples([*a, *f, *g, *h, *i], [*da, *df, *dg, *dh, *di]);
            let mut grid = [F::zero(); 8];
            grid[..5].copy_from_slice(&samples[..5]);
            extend_by_differences(&mut grid, 5, samples[5], scratch);
            for (lane, value) in lanes[..8].iter_mut().zip(grid) {
                lane.fmadd(constant, value);
            }
        }
        (
            [a, b, c, d, e, f, g, h, i],
            [da, db, dc, dd, de, df, dg, dh, di],
            lanes @ [_, _, _, _, _, _, _, _, _],
        ) => {
            let left = quartic_product_samples([*a, *b, *c, *d], [*da, *db, *dc, *dd]);
            let right = quintic_product_samples([*e, *f, *g, *h, *i], [*de, *df, *dg, *dh, *di]);
            let mut left_grid = [F::zero(); 8];
            let mut right_grid = [F::zero(); 8];
            left_grid[..4].copy_from_slice(&left[..4]);
            right_grid[..5].copy_from_slice(&right[..5]);
            extend_by_differences(&mut left_grid, 4, left[4], scratch);
            extend_by_differences(&mut right_grid, 5, right[5], scratch);
            for ((lane, left), right) in lanes[..8].iter_mut().zip(left_grid).zip(right_grid) {
                lane.fmadd(left, right);
            }
            lanes[8].fmadd(left[4], right[5]);
        }
        ([a, b, c, d, e], [da, db, dc, dd, de], lanes @ [_, _, _, _, _]) => {
            let left = quadratic_product_samples([*a, *b], [*da, *db]);
            let right = quadratic_product_samples([*d, *e], [*dd, *de]);
            let left_third = quadratic_next(left);
            let right_third = quadratic_next(right);
            let c_second = *c + *dc;
            let c_third = c_second + *dc;
            let cubic = [
                *c * right[0],
                c_second * right[1],
                c_third * right_third,
                *dc * right[2],
            ];
            let third_difference = cubic[3].mul_u64(6);
            let cubic_next = cubic[2] - cubic[1];
            let cubic_next = cubic_next + cubic_next + cubic_next + cubic[0] + third_difference;
            let left_fourth = left_third + left[2];
            let left_fourth = left_fourth + left_fourth - left[1];
            lanes[0].fmadd(left[0], cubic[0]);
            lanes[1].fmadd(left[1], cubic[1]);
            lanes[2].fmadd(left_third, cubic[2]);
            lanes[3].fmadd(left_fourth, cubic_next);
            lanes[4].fmadd(left[2], cubic[3]);
        }

        ([a, b, c, d], [da, db, dc, dd], lanes @ [_, _, _, _]) => {
            let left = quadratic_product_samples([*a, *b], [*da, *db]);
            let right = quadratic_product_samples([*c, *d], [*dc, *dd]);
            lanes[0].fmadd(left[0], right[0]);
            lanes[1].fmadd(left[1], right[1]);
            lanes[2].fmadd(quadratic_next(left), quadratic_next(right));
            lanes[3].fmadd(left[2], right[2]);
        }
        (
            [a, b, c, d, e, f, g, h],
            [da, db, dc, dd, de, df, dg, dh],
            lanes @ [_, _, _, _, _, _, _, _],
        ) => {
            let left = quartic_product_samples([*a, *b, *c, *d], [*da, *db, *dc, *dd]);
            let right = quartic_product_samples([*e, *f, *g, *h], [*de, *df, *dg, *dh]);
            let mut left_window = [left[0], left[1], left[2], left[3]];
            let mut right_window = [right[0], right[1], right[2], right[3]];
            for ((lane, left), right) in lanes.iter_mut().zip(left_window).zip(right_window) {
                lane.fmadd(left, right);
            }
            let left_six = left[4].mul_u64(6);
            let right_six = right[4].mul_u64(6);
            for lane in &mut lanes[4..7] {
                let left_next = quartic_next(left_window, left_six);
                let right_next = quartic_next(right_window, right_six);
                lane.fmadd(left_next, right_next);
                left_window = [left_window[1], left_window[2], left_window[3], left_next];
                right_window = [
                    right_window[1],
                    right_window[2],
                    right_window[3],
                    right_next,
                ];
            }
            lanes[7].fmadd(left[4], right[4]);
        }
        (evals, steps, lanes) if n <= DIRECT_GRID_FACTORS => {
            let point = &mut scratch[..n];
            point.copy_from_slice(evals);
            accumulate_product(point, &mut lanes[0]);
            for lane in &mut lanes[1..n - 1] {
                for (value, step) in point.iter_mut().zip(steps) {
                    *value += *step;
                }
                accumulate_product(point, lane);
            }
            accumulate_product(steps, &mut lanes[n - 1]);
        }
        (evals, steps, lanes) => {
            let mid = n / 2;
            let (left, rest) = scratch.split_at_mut(n - 1);
            let (right, rest) = rest.split_at_mut(n - 1);
            let left_lead = linear_product(&evals[..mid], &steps[..mid], &mut left[..mid], rest);
            let right_lead =
                linear_product(&evals[mid..], &steps[mid..], &mut right[..n - mid], rest);
            extend_by_differences(left, mid, left_lead, rest);
            extend_by_differences(right, n - mid, right_lead, rest);
            for ((lane, left), right) in lanes[..n - 1].iter_mut().zip(&*left).zip(&*right) {
                lane.fmadd(*left, *right);
            }
            lanes[n - 1].fmadd(left_lead, right_lead);
        }
    }
}

#[inline]
fn quintic_product_samples<F: JoltField>(values: [F; 5], steps: [F; 5]) -> [F; 6] {
    let left = quadratic_product_samples([values[0], values[1]], [steps[0], steps[1]]);
    let right = quadratic_product_samples([values[3], values[4]], [steps[3], steps[4]]);
    let c_second = values[2] + steps[2];
    let c_third = c_second + steps[2];
    let mut cubic = [
        values[2] * right[0],
        c_second * right[1],
        c_third * quadratic_next(right),
        F::zero(),
        F::zero(),
    ];
    let lead = steps[2] * right[2];
    let mut scratch = [F::zero(); 6];
    extend_by_differences(&mut cubic, 3, lead, &mut scratch);
    let mut quad = [left[0], left[1], F::zero(), F::zero(), F::zero()];
    extend_by_differences(&mut quad, 2, left[2], &mut scratch);
    [
        quad[0] * cubic[0],
        quad[1] * cubic[1],
        quad[2] * cubic[2],
        quad[3] * cubic[3],
        quad[4] * cubic[4],
        left[2] * lead,
    ]
}

#[inline]
fn quadratic_product_samples<F: JoltField>(values: [F; 2], steps: [F; 2]) -> [F; 3] {
    [
        values[0] * values[1],
        (values[0] + steps[0]) * (values[1] + steps[1]),
        steps[0] * steps[1],
    ]
}

#[inline]
fn quadratic_next<F: JoltField>(samples: [F; 3]) -> F {
    let next = samples[1] + samples[2];
    next + next - samples[0]
}

#[inline]
fn quartic_product_samples<F: JoltField>(values: [F; 4], steps: [F; 4]) -> [F; 5] {
    let left = quadratic_product_samples([values[0], values[1]], [steps[0], steps[1]]);
    let right = quadratic_product_samples([values[2], values[3]], [steps[2], steps[3]]);
    let left_third = quadratic_next(left);
    let right_third = quadratic_next(right);
    let left_next = left_third + left[2];
    let right_next = right_third + right[2];
    [
        left[0] * right[0],
        left[1] * right[1],
        left_third * right_third,
        (left_next + left_next - left[1]) * (right_next + right_next - right[1]),
        left[2] * right[2],
    ]
}

#[inline]
fn quartic_next<F: JoltField>(window: [F; 4], six_leading: F) -> F {
    // The fourth finite difference is 24 times the leading coefficient.
    let mut next = six_leading + window[3] - window[2] + window[1];
    next = next + next - window[2];
    next + next - window[0]
}

/// The product of the linear factors `values[i] + (t − 1) · steps[i]` at
/// `t = 1, …, degree` into `out` (`degree = values.len() = out.len()`);
/// returns its leading coefficient.
fn linear_product<F: JoltField>(values: &[F], steps: &[F], out: &mut [F], scratch: &mut [F]) -> F {
    let degree = values.len();
    if degree == 1 {
        out[0] = values[0];
        return steps[0];
    }
    let mid = degree / 2;
    let (left, rest) = scratch.split_at_mut(degree);
    let (right, rest) = rest.split_at_mut(degree);
    let left_lead = linear_product(&values[..mid], &steps[..mid], &mut left[..mid], rest);
    let right_lead = linear_product(
        &values[mid..],
        &steps[mid..],
        &mut right[..degree - mid],
        rest,
    );
    extend_by_differences(left, mid, left_lead, rest);
    extend_by_differences(right, degree - mid, right_lead, rest);
    for ((out, left), right) in out.iter_mut().zip(&*left).zip(&*right) {
        *out = *left * *right;
    }
    left_lead * right_lead
}

/// Extends a degree-`degree` polynomial known at `t = 1, …, degree`
/// (`values[..degree]`) with leading coefficient `lead` to every
/// `t ≤ values.len()`: the `degree`-th difference is the constant
/// `degree! · lead`, so each new point costs `degree` additions after one
/// backward-difference table at `t = degree`.
#[inline(always)]
fn extend_by_differences<F: JoltField>(
    values: &mut [F],
    degree: usize,
    lead: F,
    scratch: &mut [F],
) {
    const FACTORIALS: [u64; MAX_GRID_FACTORS + 1] = {
        let mut table = [1u64; MAX_GRID_FACTORS + 1];
        let mut i = 1;
        while i <= MAX_GRID_FACTORS {
            table[i] = table[i - 1] * i as u64;
            i += 1;
        }
        table
    };
    if values.len() <= degree {
        return;
    }
    let (known, unknown) = values.split_at_mut(degree);
    if degree == 1 {
        let mut value = known[0];
        for next in unknown {
            value += lead;
            *next = value;
        }
        return;
    }
    // `back[k] = ∇^k p(degree)`: the last entry of each difference order.
    let (work, back) = scratch.split_at_mut(degree);
    let back = &mut back[..degree];
    work.copy_from_slice(known);
    back[0] = work[degree - 1];
    for (order, last) in back.iter_mut().enumerate().skip(1) {
        for i in (order..degree).rev() {
            work[i] -= work[i - 1];
        }
        *last = work[degree - 1];
    }
    let top = if degree == 2 {
        lead + lead
    } else {
        lead.mul_u64(FACTORIALS[degree])
    };
    for next in unknown {
        let mut higher = top;
        for difference in back.iter_mut().rev() {
            *difference += higher;
            higher = *difference;
        }
        *next = higher;
    }
}

/// Accumulate `eq · F(value)` for a full-range `u64` with two u32 products.
/// BN254's five-limb small-scalar buckets do not check for overflow and must
/// stay below `p * 2^64` (one full-u64 product fits; splitting into u32 halves
/// leaves more than 2^31 terms). `eq_shifted` must be `eq · 2^32`; the two
/// fused adds sum to exactly `eq · F(value)`.
#[inline]
pub(crate) fn fmadd_u64_split<F: JoltField>(
    accumulator: &mut F::SmallScalarAccumulator,
    eq: F,
    eq_shifted: F,
    value: u64,
) {
    accumulator.fmadd_u64(eq_shifted, value >> 32);
    accumulator.fmadd_u64(eq, value & 0xFFFF_FFFF);
}

/// `[1, γ, γ², …, γ^{N−1}]`.
pub(crate) fn gamma_powers_array<F: JoltField, const N: usize>(gamma: F) -> [F; N] {
    let mut powers = [F::one(); N];
    for i in 1..N {
        powers[i] = powers[i - 1] * gamma;
    }
    powers
}

/// `[1, γ, γ², …]` of length `count`.
pub(crate) fn gamma_powers<F: JoltField>(gamma: F, count: usize) -> Vec<F> {
    let mut powers = Vec::with_capacity(count);
    let mut power = F::one();
    for _ in 0..count {
        powers.push(power);
        power *= gamma;
    }
    powers
}

/// `scale · eq(point, ·)` evaluations, big-endian (`point[0]` pairs the index
/// MSB) — the scaled variant of the reference tier's `eq_table`.
pub(crate) fn scaled_eq_table<F: JoltField>(point: &[F], scale: F) -> Vec<F> {
    EqPolynomial::<F>::evals(point, Some(scale))
}

/// `eq(point, ·)` evaluations, big-endian.
pub(crate) fn eq_table<F: JoltField>(point: &[F]) -> Vec<F> {
    EqPolynomial::<F>::evals(point, None)
}

/// The `(lo, hi)` sumcheck pair of a low-to-high-bound table at group `y`:
/// the two evaluations whose linear extension `lo + t·(hi − lo)` is the
/// table's per-round univariate restriction.
#[inline(always)]
pub(crate) fn pair<F: JoltField>(table: &Polynomial<F>, y: usize) -> (F, F) {
    let evals = table.evals();
    (evals[2 * y], evals[2 * y + 1])
}

/// Bind every table one round low-to-high, in place.
pub(crate) fn bind_all<'a, F: JoltField>(
    tables: impl IntoIterator<Item = &'a mut Polynomial<F>>,
    challenge: F,
) {
    for table in tables {
        table.bind_with_order(challenge, BindingOrder::LowToHigh);
    }
}

/// In-place low-to-high bind of a raw table:
/// `t[y] ← t[2y] + r·(t[2y+1] − t[2y])`.
pub(crate) fn bind_pairs<F: JoltField>(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    for y in 0..half {
        let even = table[2 * y];
        table[y] = r.mul_add(table[2 * y + 1] - even, even);
    }
    table.truncate(half);
}

/// Bytes a Rayon fallible `collect::<Result<Vec<T>, _>>()` of `len` entries
/// may hold at once, or `None` past `usize::MAX`. The collect is unindexed:
/// it folds each split into its own vector on a linked list, then appends
/// them into one table reserved at `len`. Split sizes have no lower bound, so
/// each entry is priced at its worst: its table slot, four vector slots (a
/// one-entry split reserves four) and a list node.
pub(crate) fn fallible_collect_bytes<T>(len: usize) -> Option<usize> {
    len.checked_mul(5 * size_of::<T>() + size_of::<Vec<T>>() + 2 * size_of::<usize>())
}

/// The drawn challenges of a kernel's bound rounds, tracked against the
/// round total — one authority for both the challenge history and the
/// bound-rounds invariant. Kernels that never revisit their challenges use
/// [`RoundProgress`] instead.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RoundChallenges<F> {
    challenges: Vec<F>,
    total: usize,
}

impl<F: JoltField> RoundChallenges<F> {
    pub(crate) fn new(total: usize) -> Self {
        Self {
            challenges: Vec::with_capacity(total),
            total,
        }
    }

    /// Total rounds — the kernel's `ProveRounds::num_rounds`.
    pub(crate) fn total(&self) -> usize {
        self.total
    }

    pub(crate) fn bound(&self) -> usize {
        self.challenges.len()
    }

    pub(crate) fn push(&mut self, challenge: F) {
        self.challenges.push(challenge);
    }

    /// The challenges bound so far, in binding order.
    pub(crate) fn as_slice(&self) -> &[F] {
        &self.challenges
    }

    /// The bound-round progress these challenges record.
    pub(crate) fn progress(&self) -> RoundProgress {
        RoundProgress {
            bound: self.challenges.len(),
            total: self.total,
        }
    }

    /// Gate for every output-claim / derived-table entry point.
    pub(crate) fn require_complete(&self) -> Result<(), SumcheckKernelError<F>> {
        if self.challenges.len() == self.total {
            Ok(())
        } else {
            Err(SumcheckKernelError::NotFullyBound {
                remaining: self.total - self.challenges.len(),
            })
        }
    }
}

impl<F: JoltField> RoundCount for RoundChallenges<F> {
    fn bound(&self) -> usize {
        RoundChallenges::bound(self)
    }

    fn total(&self) -> usize {
        RoundChallenges::total(self)
    }
}

/// Pin a kernel-maintained derived value (typically its fully bound split-eq
/// scalar) against the verifier's own `derive_output_term` — the optimized
/// tier's drift detector for tables it never materializes, mirroring the
/// naive tier's check on its hand-materialized derived tables.
pub(crate) fn pin_derived_term<F: JoltField, R: ConcreteSumcheck<F>>(
    relation: &R,
    id: DerivedIdOf<F, R>,
    input_points: &SumcheckInputPoints<F, R>,
    output_points: &SumcheckOutputPoints<F, R>,
    challenges: &ConcreteSumcheckChallenges<F, R>,
    got: F,
) -> Result<(), SumcheckKernelError<F>> {
    let expected = relation.derive_output_term(&id, input_points, output_points, challenges)?;
    if got != expected {
        return Err(SumcheckKernelError::DerivedTableDrift {
            id: id.into(),
            expected,
            got,
        });
    }
    Ok(())
}

/// [`pin_derived_term`], passing vacuously when the relation does not derive
/// the term under this proof shape (`MissingStageClaimDerived`).
pub(crate) fn pin_derived_term_if_derived<F: JoltField, R: ConcreteSumcheck<F>>(
    relation: &R,
    id: DerivedIdOf<F, R>,
    input_points: &SumcheckInputPoints<F, R>,
    output_points: &SumcheckOutputPoints<F, R>,
    challenges: &ConcreteSumcheckChallenges<F, R>,
    got: F,
) -> Result<(), SumcheckKernelError<F>> {
    match relation.derive_output_term(&id, input_points, output_points, challenges) {
        Ok(expected) if got != expected => Err(SumcheckKernelError::DerivedTableDrift {
            id: id.into(),
            expected,
            got,
        }),
        Ok(_) | Err(VerifierError::MissingStageClaimDerived { .. }) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// The error for a finished equality state: [`jolt_poly::GruenSplitEqPolynomial::round`]
/// and [`jolt_poly::GruenSplitEqPolynomial::round_mut`] return `None` once every round is
/// bound.
pub(crate) fn eq_round_error<F: JoltField>(round: usize) -> SumcheckError<F> {
    SumcheckError::InvalidEqRoundState { round }
}

pub(crate) trait GruenRoundMessage<F: JoltField> {
    /// `s(t) = ℓ(t) · q(t)` at `t = 0, 1, …, q_evals.len() − 1`, checked
    /// against `s(0) + s(1) = previous_claim` (the reference tier's round
    /// consistency pin) and interpolated through `UnivariatePoly::from_evals`.
    /// `q_evals` is scaled into the `s` evaluations in place.
    ///
    /// This is the assembly half of the Gruen trick: the split-eq factor
    /// contributes only its per-round linear term `ℓ`, so kernels sample the
    /// remaining summand `q` alone and the product is restored per point —
    /// never a full-domain eq-weighted sweep.
    fn checked_round_poly(
        &self,
        q_evals: &mut [F],
        previous_claim: F,
        round: usize,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>>;

    fn checked_cubic(
        &self,
        q_zero: F,
        q_leading: F,
        previous_claim: F,
        round: usize,
        q_at_one: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>>;

    fn checked_toom(
        &self,
        q_evals: &[F],
        previous_claim: F,
        round: usize,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>>;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn checked_cubic_non_vanishing(
        &self,
        q_zero: F,
        q_leading: F,
        previous_claim: F,
        round: usize,
        kind: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let mut vanishing = false;
        let poly = self.checked_cubic(q_zero, q_leading, previous_claim, round, || {
            vanishing = true;
            F::zero()
        })?;
        if vanishing {
            return Err(SumcheckError::MissingEvaluationSource { kind });
        }
        Ok(poly)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn checked_toom_non_vanishing(
        &self,
        q_evals: &[F],
        previous_claim: F,
        round: usize,
        kind: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let mut vanishing = false;
        let poly = self.checked_toom(q_evals, previous_claim, round, || {
            vanishing = true;
            F::zero()
        })?;
        if vanishing {
            return Err(SumcheckError::MissingEvaluationSource { kind });
        }
        Ok(poly)
    }

    /// [`Self::checked_cubic`] with `q(1)` from a scanner, which must return it
    /// exactly when `ℓ(1) = 0`, the only case that reads it. Any other
    /// presence is a [`SumcheckKernelError::InvariantViolation`] with `reason`.
    fn checked_scanned_cubic(
        &self,
        q_zero: F,
        q_leading: F,
        q_one: Option<F>,
        previous_claim: F,
        round: usize,
        reason: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>>;

    /// [`Self::checked_toom`] with `q(0)` from a scanner, which must return it
    /// exactly when `ℓ(0) = 0`, the only case that reads it. Any other
    /// presence is a [`SumcheckKernelError::InvariantViolation`] with `reason`.
    fn checked_scanned_toom(
        &self,
        q_evals: &[F],
        q_zero: Option<F>,
        previous_claim: F,
        round: usize,
        reason: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>>;

    #[cfg(feature = "field-inline")]
    fn checked_linear(
        &self,
        q_one: F,
        previous_claim: F,
        round: usize,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>>;
}

impl<F: JoltField> GruenRoundMessage<F> for GruenRound<'_, F> {
    fn checked_round_poly(
        &self,
        q_evals: &mut [F],
        previous_claim: F,
        round: usize,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        debug_assert!(q_evals.len() >= 2);
        let (l_at_0, l_at_1) = self.linear_evals();
        let l_step = l_at_1 - l_at_0;
        let mut l_eval = l_at_0;
        for q in q_evals.iter_mut() {
            *q *= l_eval;
            l_eval += l_step;
        }

        let round_sum = q_evals[0] + q_evals[1];
        if round_sum != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual: round_sum,
            });
        }
        Ok(UnivariatePoly::from_evals(q_evals))
    }

    fn checked_cubic(
        &self,
        q_zero: F,
        q_leading: F,
        previous_claim: F,
        round: usize,
        q_at_one: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.gruen_poly_deg_3(q_zero, q_leading, previous_claim, q_at_one)
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            })
    }

    fn checked_toom(
        &self,
        q_evals: &[F],
        previous_claim: F,
        round: usize,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.gruen_poly_from_evals(q_evals, previous_claim, q_at_zero)
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            })
    }

    fn checked_scanned_cubic(
        &self,
        q_zero: F,
        q_leading: F,
        q_one: Option<F>,
        previous_claim: F,
        round: usize,
        reason: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if q_one.is_some() != self.linear_evals().1.is_zero() {
            return Err(SumcheckKernelError::InvariantViolation { reason });
        }
        self.checked_cubic(q_zero, q_leading, previous_claim, round, || {
            q_one.unwrap_or_else(F::zero)
        })
        .map_err(Into::into)
    }

    fn checked_scanned_toom(
        &self,
        q_evals: &[F],
        q_zero: Option<F>,
        previous_claim: F,
        round: usize,
        reason: &'static str,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if q_zero.is_some() != self.linear_evals().0.is_zero() {
            return Err(SumcheckKernelError::InvariantViolation { reason });
        }
        self.checked_toom(q_evals, previous_claim, round, || {
            q_zero.unwrap_or_else(F::zero)
        })
        .map_err(Into::into)
    }

    #[cfg(feature = "field-inline")]
    fn checked_linear(
        &self,
        q_one: F,
        previous_claim: F,
        round: usize,
        q_at_zero: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.gruen_poly_deg_2(q_one, previous_claim, q_at_zero)
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            })
    }
}

/// Sum `task(0), …, task(tasks − 1)` elementwise (each yields a `len`-sized
/// vector), failing fast on the first error.
pub(crate) fn try_par_sum_vecs<F: JoltField, E: Send>(
    tasks: usize,
    len: usize,
    task: impl Fn(usize) -> Result<Vec<F>, E> + Send + Sync,
) -> Result<Vec<F>, E> {
    let merge = |mut left: Vec<F>, right: Vec<F>| {
        if left.is_empty() {
            return right;
        }
        for (left, right) in left.iter_mut().zip(right) {
            *left += right;
        }
        left
    };
    #[cfg(feature = "parallel")]
    {
        (0..tasks).into_par_iter().map(task).try_reduce(
            || vec![F::zero(); len],
            |left, right| Ok(merge(left, right)),
        )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut folded = vec![F::zero(); len];
        for index in 0..tasks {
            folded = merge(folded, task(index)?);
        }
        Ok(folded)
    }
}

/// Assemble a round message from evaluations at `{0, 2, 3, .., degree}`,
/// recovering `s(1) = previous_claim − s(0)` — exactly the evaluation vector
/// the reference tier computes directly (its own round check pins
/// `s(0) + s(1) = previous_claim`), interpolated through the same
/// `UnivariatePoly::from_evals` path, so the coefficient vectors are
/// byte-identical on honest inputs.
pub(crate) fn round_poly_from_skipped_evals<F: JoltField>(
    evals_without_one: &[F],
    previous_claim: F,
) -> UnivariatePoly<F> {
    let mut evals = Vec::with_capacity(evals_without_one.len() + 1);
    evals.push(evals_without_one[0]);
    evals.push(previous_claim - evals_without_one[0]);
    evals.extend_from_slice(&evals_without_one[1..]);
    UnivariatePoly::from_evals(&evals)
}

pub(crate) fn merge_evals<F: JoltField>(mut left: Vec<F>, right: Vec<F>) -> Vec<F> {
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
    left
}

/// Adds one low-to-high pair of the cubic `a(t) · b(t) · c(t)`, each factor
/// given by its `(lo, hi)` values, to the deferred-reduction lanes of
/// `t = 0, 2, 3`.
#[inline]
pub(crate) fn accumulate_triple_product<F: JoltField>(
    acc: &mut [F::Accumulator; 3],
    (a_0, a_1): (F, F),
    (b_0, b_1): (F, F),
    (c_0, c_1): (F, F),
) {
    let (a_m, b_m, c_m) = (a_1 - a_0, b_1 - b_0, c_1 - c_0);
    let (a_2, b_2, c_2) = (a_1 + a_m, b_1 + b_m, c_1 + c_m);
    acc[0].fmadd(a_0 * b_0, c_0);
    acc[1].fmadd(a_2 * b_2, c_2);
    acc[2].fmadd((a_2 + a_m) * (b_2 + b_m), c_2 + c_m);
}

/// Small pair groups run on the calling thread to avoid queueing behind background work.
#[cfg(feature = "parallel")]
const SMALL_PAR_THRESHOLD: usize = 4096;

/// `s(t)` samples at `t ∈ {0, 2, 3}` of the cubic triple-product summand
/// `Σ_y a(y) · b(y) · c(y)` over the remaining low-to-high `(lo, hi)` pairs,
/// through the deferred-reduction accumulator; `s(1)` comes from the engine's
/// `from_evals_and_hint` recovery.
pub(crate) fn triple_product_round_evals<F: JoltField>(
    half: usize,
    a: impl Fn(usize) -> (F, F) + Send + Sync,
    b: impl Fn(usize) -> (F, F) + Send + Sync,
    c: impl Fn(usize) -> (F, F) + Send + Sync,
) -> [F; 3] {
    let accumulate = |y: usize, acc: &mut [F::Accumulator; 3]| {
        accumulate_triple_product(acc, a(y), b(y), c(y));
    };

    #[cfg(feature = "parallel")]
    if half > SMALL_PAR_THRESHOLD {
        return (0..half)
            .into_par_iter()
            .fold(
                || [F::Accumulator::default(); 3],
                |mut acc, y| {
                    accumulate(y, &mut acc);
                    acc
                },
            )
            .map(|acc| acc.map(F::Accumulator::reduce))
            .reduce(
                || [F::zero(); 3],
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
            );
    }
    let mut acc = [F::Accumulator::default(); 3];
    for y in 0..half {
        accumulate(y, &mut acc);
    }
    acc.map(F::Accumulator::reduce)
}

/// Sum per-pair-group evaluation contributions over `y = 0..groups` into a
/// `slots`-sized vector — the dense-table round walk of the pair-group
/// kernels ([`pair`] serves the `(lo, hi)` values inside `accumulate`).
pub(crate) fn par_sum_pair_groups<F: JoltField>(
    groups: usize,
    slots: usize,
    accumulate: impl Fn(&mut [F], usize) + Send + Sync,
) -> Vec<F> {
    par_sum_pair_groups_reusing(groups, slots, || (), |acc, (), y| accumulate(acc, y))
}

/// [`par_sum_pair_groups`] with a per-thread scratch buffer, for kernels
/// whose group walk reuses an allocation across groups (the scratch is
/// fully overwritten per group).
pub(crate) fn par_sum_pair_groups_reusing<F: JoltField, S: Send>(
    groups: usize,
    slots: usize,
    scratch: impl Fn() -> S + Send + Sync,
    accumulate: impl Fn(&mut [F], &mut S, usize) + Send + Sync,
) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if groups > SMALL_PAR_THRESHOLD {
        return (0..groups)
            .into_par_iter()
            .fold(
                || (vec![F::zero(); slots], scratch()),
                |(mut acc, mut scratch), y| {
                    accumulate(&mut acc, &mut scratch, y);
                    (acc, scratch)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(|| vec![F::zero(); slots], merge_evals);
    }
    let mut acc = vec![F::zero(); slots];
    let mut scratch = scratch();
    for y in 0..groups {
        accumulate(&mut acc, &mut scratch, y);
    }
    acc
}

pub(crate) fn map_reduce_chunks<R: Send>(
    len: usize,
    chunk_size: usize,
    map: impl Fn(Range<usize>) -> R + Send + Sync,
    merge: impl Fn(R, R) -> R + Send + Sync,
    identity: impl Fn() -> R + Send + Sync,
) -> R {
    if len == 0 {
        return identity();
    }
    #[cfg(feature = "parallel")]
    {
        let chunks = len.div_ceil(chunk_size);
        if chunks > 1 {
            return (0..chunks)
                .into_par_iter()
                .map(|c| map(c * chunk_size..((c + 1) * chunk_size).min(len)))
                .reduce(identity, merge);
        }
    }
    let _ = (merge, identity, chunk_size);
    map(0..len)
}

/// Collect `f(0), …, f(len − 1)`.
pub(crate) fn map_indices<T: Send>(len: usize, f: impl Fn(usize) -> T + Send + Sync) -> Vec<T> {
    #[cfg(feature = "parallel")]
    {
        (0..len).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..len).map(f).collect()
    }
}

pub(crate) fn scan_chunk_size(len: usize) -> usize {
    #[cfg(feature = "parallel")]
    {
        len.div_ceil(rayon::current_num_threads()).max(1024)
    }
    #[cfg(not(feature = "parallel"))]
    {
        len.max(1)
    }
}

/// Pool threads that can run a parallel pass's closures at once; one without
/// `parallel`. A rayon worker runs one closure body at a time, so per-call
/// scratch a pass allocates inside its closures is live at most this many times.
pub(crate) fn pool_workers() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

/// `LT(·, r) + constant` served from split tables and bound low-to-high
/// (legacy `LtPolynomial` port).
///
/// Big-endian index `j = j_hi ‖ j_lo` with `r = r_hi ‖ r_lo`:
/// `LT(j, r) = LT(j_hi, r_hi) + eq(j_hi, r_hi) · LT(j_lo, r_lo)`, so an
/// additive constant folds into the `~√T` hi table and low-to-high binding
/// touches only `lt_lo`; once the lo variables are exhausted the lo scalar
/// folds into `lt_hi` and binding continues densely. Values equal the dense
/// `LtPolynomial::evaluations(r)` table (plus the constant) bound identically
/// — binding acts linearly on the `j_lo` tensor factor. (jolt-poly's
/// `LtPolynomial` binds high-to-low only, so the low-to-high variant lives
/// here.)
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) enum SplitLt<F> {
    Split {
        lt_lo: Vec<F>,
        lt_hi: Vec<F>,
        eq_hi: Vec<F>,
    },
    Dense(Vec<F>),
}

impl<F: JoltField> SplitLt<F> {
    /// Variables of `lt_lo` over a `vars`-variable point; `lt_hi` and
    /// `eq_hi` take the rest.
    pub(super) const fn lo_vars(vars: usize) -> usize {
        vars / 2
    }

    /// Bytes the tables hold at their largest over `vars >= 2` variables, or
    /// `None` past `usize::MAX`: the three split tables, then the dense table
    /// the last `lt_lo` bind builds beside them, `lt_lo` keeping its capacity.
    pub(crate) fn peak_bytes(vars: usize) -> Option<usize> {
        let hi = 1usize << (vars - Self::lo_vars(vars));
        (1usize << Self::lo_vars(vars))
            .checked_add(hi.checked_mul(3)?)?
            .checked_mul(size_of::<F>())
    }

    pub(crate) fn new(r_cycle: &[F]) -> Self {
        Self::new_plus_constant(r_cycle, F::zero())
    }

    /// `LT(·, r_cycle) + constant` — the constant rides in the hi table.
    pub(crate) fn new_plus_constant(r_cycle: &[F], constant: F) -> Self {
        let mid = Self::lo_vars(r_cycle.len());
        let (r_hi, r_lo) = r_cycle.split_at(r_cycle.len() - mid);
        if r_lo.is_empty() {
            return Self::Dense(
                LtPolynomial::evaluations(r_hi)
                    .into_iter()
                    .map(|lt| lt + constant)
                    .collect(),
            );
        }
        Self::Split {
            lt_lo: LtPolynomial::evaluations(r_lo),
            lt_hi: LtPolynomial::evaluations(r_hi)
                .into_iter()
                .map(|lt| lt + constant)
                .collect(),
            eq_hi: EqPolynomial::<F>::evals(r_hi, None),
        }
    }

    /// The tables `(lt_lo, lt_hi, eq_hi)` while low variables remain:
    /// `LT[j] = lt_hi[hi] + eq_hi[hi] * lt_lo[lo]` at `j = hi * lt_lo.len() + lo`.
    pub(crate) fn split(&self) -> Option<(&[F], &[F], &[F])> {
        match self {
            Self::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => Some((lt_lo, lt_hi, eq_hi)),
            Self::Dense(_) => None,
        }
    }

    /// `(LT[2y], LT[2y + 1])` under low-to-high pairing.
    #[inline]
    pub(crate) fn pair(&self, y: usize) -> (F, F) {
        match self {
            Self::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                let lo_len = lt_lo.len();
                let j = 2 * y;
                let hi = j / lo_len;
                let base = lt_hi[hi];
                let scale = eq_hi[hi];
                debug_assert!(lo_len >= 2, "adjacent lo indices share the hi part");
                (
                    base + scale * lt_lo[j % lo_len],
                    base + scale * lt_lo[(j + 1) % lo_len],
                )
            }
            Self::Dense(table) => (table[2 * y], table[2 * y + 1]),
        }
    }

    pub(crate) fn bind(&mut self, r: F) {
        match self {
            Self::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                bind_pairs(lt_lo, r);
                if lt_lo.len() == 1 {
                    let lo_scalar = lt_lo[0];
                    let dense: Vec<F> = lt_hi
                        .iter()
                        .zip(eq_hi.iter())
                        .map(|(&lt, &eq)| lt + eq * lo_scalar)
                        .collect();
                    *self = Self::Dense(dense);
                }
            }
            Self::Dense(table) => bind_pairs(table, r),
        }
    }

    pub(crate) fn final_value(&self) -> F {
        match self {
            Self::Dense(table) => {
                debug_assert_eq!(table.len(), 1);
                table[0]
            }
            Self::Split { .. } => unreachable!("split state always has lo variables to bind"),
        }
    }
}

/// Where a kernel's typed rows live: a slice-backed witness serves an
/// owning handle and every pass re-extracts its windows on the fly — the
/// materialized row vector never exists; re-emulating sources retain the
/// collected rows. The generic twin of the spartan-outer kernel's store,
/// for every carry-style typed-row consumer.
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "B")
)]
pub(crate) enum BundleStore<B> {
    /// The witness plane owns these rows; it reports them itself.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    Owned(RandomAccessRows),
    Retained(
        #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
         Vec<B>,
    ),
}

impl<B: WitnessBundle + Copy + Send + Sync> BundleStore<B> {
    /// Resident rows spanning exactly the stage's `2^log_t` cycle domain.
    /// Sources without that view fail instead of materializing a row vector.
    pub(crate) fn resident<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
        label: &'static str,
    ) -> Result<Self, WitnessError> {
        let rows = witness
            .random_access()
            .ok_or(WitnessError::UnavailableView { label })?;
        let cycles = u32::try_from(log_t)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift));
        if cycles != Some(rows.cycles()) {
            return Err(WitnessError::InvalidDimensions {
                label,
                reason: format!("{} rows for a 2^{log_t}-cycle stage", rows.cycles()),
            });
        }
        Ok(Self::Owned(rows))
    }

    /// Resolve for a witness plane: the owning handle when the source is
    /// slice-backed (and covers the cycle domain), a materialized collect
    /// otherwise.
    pub(crate) fn resolve<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Self, crate::KernelError<F>> {
        match witness.random_access() {
            Some(rows) if cycles <= rows.cycles() => Ok(Self::Owned(rows)),
            _ => Ok(Self::Retained(collect_rows(witness, cycles)?)),
        }
    }

    pub(crate) fn access(&self) -> BundleAccess<'_, B> {
        match self {
            Self::Owned(rows) => BundleAccess::View(rows),
            Self::Retained(rows) => BundleAccess::Retained(rows),
        }
    }

    /// One serial visit of `range` in callbacks of at most `chunk` rows, each
    /// receiving its first cycle and the bundles [`BundleAccess::row`] gives.
    /// Callers pairing within each callback must align the range and chunk to pairs.
    pub(crate) fn visit(
        &self,
        range: Range<usize>,
        chunk: usize,
        mut visit: impl FnMut(usize, &[B]) -> Result<(), WitnessError>,
    ) -> Result<(), WitnessError> {
        let rows = match self {
            Self::Owned(rows) => return rows.visit_bundles(range, chunk, visit),
            Self::Retained(rows) => rows,
        };
        let invalid = |reason: String| WitnessError::InvalidDimensions {
            label: "kernel row store",
            reason,
        };
        if chunk == 0 {
            return Err(invalid("visit chunk size must be nonzero".to_owned()));
        }
        let visited = rows
            .get(range.clone())
            .ok_or_else(|| invalid(format!("cycle range {range:?} exceeds {} rows", rows.len())))?;
        for (index, bundles) in visited.chunks(chunk).enumerate() {
            visit(range.start + index * chunk, bundles)?;
        }
        Ok(())
    }
}

pub(crate) enum BundleAccess<'a, B> {
    View(&'a RandomAccessRows),
    Retained(&'a [B]),
}

impl<B: WitnessBundle + Copy> BundleAccess<'_, B> {
    /// The typed row at cycle `t` — an extraction window over a slice-backed
    /// source, an indexed copy from a retained vector. Pure per index.
    #[inline]
    pub(crate) fn row(&self, t: usize) -> Result<B, WitnessError> {
        match self {
            Self::View(view) => view.window(t),
            Self::Retained(rows) => Ok(rows[t]),
        }
    }
}

impl<B: WitnessBundle + Copy + PartialEq> BundleAccess<'_, B> {
    pub(crate) fn constant_suffix_start(&self, cycles: usize) -> Result<usize, WitnessError> {
        match self {
            Self::View(view) => {
                let prefix = view.physical_cycles().min(cycles);
                // Only the final window lacks a next row; it is padding unless the
                // trace fills its domain. Compare it to the ordinary padding window
                // before treating that suffix as constant.
                if prefix < cycles && self.row(prefix)? != self.row(cycles - 1)? {
                    Ok(cycles)
                } else {
                    Ok(prefix)
                }
            }
            Self::Retained(rows) => {
                let last = &rows[cycles - 1];
                Ok(rows[..cycles]
                    .iter()
                    .rposition(|row| row != last)
                    .map_or(0, |i| i + 1))
            }
        }
    }
}

/// With `parallel`, spawning the drop keeps page unmapping off the Rayon pool.
pub(crate) fn drop_on_dedicated_thread<T: Send + 'static>(name: &'static str, value: T) {
    #[cfg(feature = "parallel")]
    {
        let spawned = Builder::new()
            .name(name.to_owned())
            .spawn(move || drop(value));
        crate::mem::track_background_thread(spawned);
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = name;
        drop(value);
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) enum HeadStartQos {
    Utility,
    Default,
}

/// With `parallel`, the utility-QoS pool uses a third of the current pool's threads (at least one)
/// to leave capacity for the active stage. The job runs inline if the pool is unavailable.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn run_in_background_pool<T: Send>(job: impl FnOnce() -> T + Send) -> T {
    run_in_head_start_pool(HeadStartQos::Utility, job)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn run_in_head_start_pool<T: Send>(
    qos: HeadStartQos,
    job: impl FnOnce() -> T + Send,
) -> T {
    #[cfg(feature = "parallel")]
    let threads = (rayon::current_num_threads() / 3).max(1);
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    run_in_head_start_pool_with_threads(threads, qos, job)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn run_in_head_start_pool_with_threads<T: Send>(
    threads: usize,
    qos: HeadStartQos,
    job: impl FnOnce() -> T + Send,
) -> T {
    #[cfg(feature = "parallel")]
    {
        use libc::qos_class_t::{QOS_CLASS_DEFAULT, QOS_CLASS_UTILITY};
        use rayon::ThreadPoolBuilder;

        let class = match qos {
            HeadStartQos::Utility => QOS_CLASS_UTILITY,
            HeadStartQos::Default => QOS_CLASS_DEFAULT,
        };
        let builder = ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|index| format!("head-start-{index}"))
            .stack_size(64 << 20)
            .start_handler(move |_| {
                // SAFETY: changes the calling thread's own scheduling class.
                let _ = unsafe { libc::pthread_set_qos_class_self_np(class, 0) };
            });
        match builder.build() {
            Ok(pool) => pool.install(job),
            Err(_) => job(),
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (threads, qos);
        job()
    }
}

pub(crate) struct PrefixCycleWeights<F: JoltField> {
    eq: TensorEqTable<F>,
    prefix: usize,
    tail_mass: F,
}

impl<F: JoltField> PrefixCycleWeights<F> {
    const BLOCK_BITS: usize = 12;

    /// Rows of a `2^log_t`-cycle domain with `prefix_cycles` before its
    /// constant suffix: the prefix and one row for the suffix
    /// ([`Self::rows`]).
    pub(crate) fn row_count(log_t: usize, prefix_cycles: usize) -> usize {
        prefix_cycles.min((1usize << log_t) - 1) + 1
    }

    pub(crate) fn new(point: &[F], prefix_cycles: usize) -> Self {
        Self::new_with_min_inner_bits(point, prefix_cycles, Self::BLOCK_BITS)
    }

    pub(crate) fn new_with_min_inner_bits(
        point: &[F],
        prefix_cycles: usize,
        min_inner_bits: usize,
    ) -> Self {
        let prefix = Self::row_count(point.len(), prefix_cycles) - 1;
        let active_bits = prefix.next_power_of_two().ilog2() as usize;
        let (leading_point, active_point) = point.split_at(point.len() - active_bits);
        // Every index below the prefix has zero leading coordinates.
        let scale = leading_point
            .iter()
            .fold(F::one(), |scale, &r| scale * (F::one() - r));
        let inner_bits = active_bits.div_ceil(2).max(active_bits.min(min_inner_bits));
        Self {
            eq: TensorEqTable::new_with_scaling_and_split(
                active_point,
                scale,
                active_bits - inner_bits,
            ),
            prefix,
            tail_mass: EqPolynomial::suffix_sum(point, prefix),
        }
    }

    fn block_len(&self) -> usize {
        self.eq.e_in().len().min(1 << Self::BLOCK_BITS)
    }

    pub(crate) fn blocks(&self) -> usize {
        self.prefix.div_ceil(self.block_len()) + 1
    }

    /// Each block has one outer factor. The final singleton carries the entire
    /// constant suffix, including the last row when the prefix fills the domain.
    pub(crate) fn block(&self, index: usize) -> PrefixCycleBlock<'_, F> {
        let block_len = self.block_len();
        if index == self.prefix.div_ceil(block_len) {
            return PrefixCycleBlock {
                start: self.prefix,
                inner: std::slice::from_ref(&self.tail_mass),
                outer: F::one(),
            };
        }
        let start = index * block_len;
        let count = block_len.min(self.prefix - start);
        let inner_len = self.eq.e_in().len();
        let inner_start = start % inner_len;
        PrefixCycleBlock {
            start,
            inner: &self.eq.e_in()[inner_start..inner_start + count],
            outer: self.eq.e_out()[start / inner_len],
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.prefix + 1
    }

    /// One weight per row `0..=prefix`, the last carrying the constant suffix.
    pub(crate) fn to_dense(&self) -> Vec<F> {
        map_indices(self.prefix + 1, |row| self.evaluate(row))
    }

    pub(crate) fn evaluate(&self, row: usize) -> F {
        assert!(row <= self.prefix);
        if row == self.prefix {
            self.tail_mass
        } else {
            self.eq.evaluate_index(row)
        }
    }

    /// When `start..start + len` lies strictly inside the prefix (`0..prefix`)
    /// and within a single outer equality block, returns `(inner_slice, outer)`
    /// so callers can accumulate `inner_slice[offset]` without multiplying per
    /// cycle and apply `outer` once per merged slot.
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    pub(crate) fn single_outer_slice(&self, start: usize, len: usize) -> Option<(&[F], F)> {
        if len == 0 {
            return None;
        }
        let end = start.checked_add(len)?;
        if end > self.prefix {
            return None;
        }
        let e_in = self.eq.e_in();
        let inner_len = e_in.len();
        let outer_index = start / inner_len;
        if (end - 1) / inner_len != outer_index {
            return None;
        }
        let inner_start = start % inner_len;
        Some((
            &e_in[inner_start..inner_start + len],
            self.eq.e_out()[outer_index],
        ))
    }

    /// Invokes `f(offset, weight)` for each row in `start..start + len`,
    /// hoisting the outer equality factor per inner block.
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    pub(crate) fn for_each_in_range(&self, start: usize, len: usize, mut f: impl FnMut(usize, F)) {
        if len == 0 {
            return;
        }
        let end = start + len;
        assert!(end <= self.prefix + 1);
        let prefix_end = end.min(self.prefix);
        if start < prefix_end {
            let e_in = self.eq.e_in();
            let e_out = self.eq.e_out();
            let inner_len = e_in.len();
            let mut row = start;
            while row < prefix_end {
                let outer = e_out[row / inner_len];
                let inner_start = row % inner_len;
                let count = (inner_len - inner_start).min(prefix_end - row);
                let base_offset = row - start;
                for (i, &inner) in e_in[inner_start..inner_start + count].iter().enumerate() {
                    f(base_offset + i, outer * inner);
                }
                row += count;
            }
        }
        if end == self.prefix + 1 {
            f(self.prefix - start, self.tail_mass);
        }
    }
}

/// Rows `start..start + inner.len()` weigh `outer * inner[i]`.
pub(crate) struct PrefixCycleBlock<'a, F> {
    pub(crate) start: usize,
    pub(crate) inner: &'a [F],
    pub(crate) outer: F,
}

impl<F: JoltField> PrefixCycleBlock<'_, F> {
    /// Applies the block's outer factor to sums accumulated with `inner` weights.
    pub(crate) fn scale(&self, values: &mut [F]) {
        if !self.outer.is_one() {
            for value in values {
                *value *= self.outer;
            }
        }
    }
}

#[inline(always)]
pub(crate) fn mul_0_optimized<F: JoltField>(left: F, right: F) -> F {
    if left.is_zero() || right.is_zero() {
        F::zero()
    } else {
        left * right
    }
}

/// First-bind value at half-domain index `y` of a raw column:
/// `raw(2y) + r1·(raw(2y+1) − raw(2y))`.
#[inline]
pub(crate) fn bound_pair<F: JoltField>(raw: impl Fn(usize) -> F, r1: F, y: usize) -> F {
    let lo = raw(2 * y);
    let hi = raw(2 * y + 1);
    lo + mul_0_optimized(r1, hi - lo)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixture and extraction assertions")]
mod bundle_access_tests {
    use jolt_claims::protocols::jolt::JoltPolynomialId;
    use jolt_witness::__private::TraceRow;
    use jolt_witness::testing::with_sample_backend;
    use jolt_witness::witnesses::WitnessEnv;

    use super::{BundleAccess, RowSource, WitnessBundle, WitnessError};
    use crate::optimized::instruction_input::InstructionInputRow;

    #[derive(Clone, Copy, PartialEq)]
    struct SuccessorPresent(bool);

    impl WitnessBundle for SuccessorPresent {
        fn from_row(
            _row: &TraceRow,
            next: Option<&TraceRow>,
            _env: &WitnessEnv<'_>,
        ) -> Result<Self, WitnessError> {
            Ok(Self(next.is_some()))
        }

        fn annotated_ids() -> Vec<JoltPolynomialId> {
            Vec::new()
        }
    }

    #[test]
    fn padding_suffix_keeps_terminal_lookahead_difference() {
        with_sample_backend(|witness| {
            let rows = witness.random_access().unwrap();
            assert_eq!(
                BundleAccess::<InstructionInputRow>::View(&rows)
                    .constant_suffix_start(4)
                    .unwrap(),
                2
            );
            assert_eq!(
                BundleAccess::<SuccessorPresent>::View(&rows)
                    .constant_suffix_start(4)
                    .unwrap(),
                4
            );
        });
    }
}

#[cfg(test)]
mod product_grid_tests {
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Accumulator, Fr, JoltField};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use super::{
        accumulate_product_grid, product_grid_scratch_len, LowDegreeProductSum, TailFactorProducts,
        MAX_GRID_FACTORS,
    };

    /// Accumulates several rows into shared lanes and compares every lane to
    /// the factors multiplied one by one at that lane's point. The scratch is
    /// refilled with random elements before each row, and the first two rows
    /// have all-zero slopes and all-zero values.
    fn assert_product_grid<F: JoltField>(factors: usize) {
        let mut rng = ChaCha20Rng::seed_from_u64(431);
        let mut lanes = vec![F::Accumulator::default(); factors];
        let mut expected = vec![F::zero(); factors];
        let mut deferred_lanes = vec![F::Accumulator::default(); factors];
        let mut low_degree = LowDegreeProductSum::default();
        let mut uncached = LowDegreeProductSum::default();
        let mut uncached_lanes = vec![F::Accumulator::default(); factors];
        let mut scratch = vec![F::zero(); product_grid_scratch_len(factors)];
        let mut random = |zero: bool| -> Vec<F> {
            (0..factors)
                .map(|_| {
                    let value = F::random(&mut rng);
                    if zero {
                        F::zero()
                    } else {
                        value
                    }
                })
                .collect()
        };
        let mut tail_values = random(false);
        if factors > 4 {
            tail_values[4] = F::zero();
        }
        let tail_products = TailFactorProducts::new(&tail_values[1..]);
        for row in 0..32 {
            let mut values = random(row == 1);
            let mut steps = random(row == 0);
            if factors == 9 && row == 2 {
                steps[1..5].fill(F::zero());
            }
            if factors == 9 && row >= 3 {
                let degree = (row - 3) % 10;
                for index in 0..9 - degree {
                    steps[index] = F::zero();
                    if index != 0 && row % 2 == 0 {
                        values[index] = tail_values[index];
                    }
                }
                if row == 13 {
                    values[0] = F::zero();
                }
            }
            for (slot, value) in scratch.iter_mut().zip(random(false).iter().cycle()) {
                *slot = *value;
            }
            accumulate_product_grid(&values, &steps, &mut lanes, &mut scratch);
            if !low_degree.try_accumulate(&values, &steps, tail_products.as_ref()) {
                accumulate_product_grid(&values, &steps, &mut deferred_lanes, &mut scratch);
            }
            if !uncached.try_accumulate(&values, &steps, None) {
                accumulate_product_grid(&values, &steps, &mut uncached_lanes, &mut scratch);
            }
            for (index, expected) in expected.iter_mut().enumerate() {
                *expected += if index == factors - 1 {
                    steps.iter().copied().product::<F>()
                } else {
                    let point = F::from_u64(index as u64);
                    values
                        .iter()
                        .zip(&steps)
                        .map(|(value, step)| *value + point * *step)
                        .product::<F>()
                };
            }
        }
        low_degree.merge_into(&mut deferred_lanes, &mut scratch);
        uncached.merge_into(&mut uncached_lanes, &mut scratch);
        for (index, (lane, expected)) in uncached_lanes.iter().zip(&expected).enumerate() {
            assert_eq!(
                lane.reduce(),
                *expected,
                "{factors} factors, uncached lane {index}"
            );
        }
        for (index, ((lane, deferred), expected)) in
            lanes.iter().zip(deferred_lanes).zip(expected).enumerate()
        {
            assert_eq!(lane.reduce(), expected, "{factors} factors, lane {index}");
            assert_eq!(
                deferred.reduce(),
                expected,
                "{factors} factors, adaptive lane {index}"
            );
        }
    }

    /// Covers the direct walk (2, 3), the unrolled forms (4, 5, 8, 9), and the
    /// balanced tree at every other length up to the largest supported one,
    /// odd splits included.
    #[test]
    fn products_match_direct_evaluations_at_every_supported_length() {
        for factors in 2..=MAX_GRID_FACTORS {
            assert_product_grid::<Fr>(factors);
        }
    }

    #[cfg(feature = "akita")]
    #[test]
    fn products_match_direct_evaluations_at_every_supported_length_fp128() {
        for factors in 2..=MAX_GRID_FACTORS {
            assert_product_grid::<Prime128Offset6A23801F>(factors);
        }
    }
}

#[cfg(test)]
mod prefix_cycle_weights_tests {
    use super::PrefixCycleWeights;
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField};
    use jolt_poly::eq_index_msb;

    fn check<F: JoltField>() {
        for (bits, requested) in [
            (0usize, 0usize),
            (0, 1),
            (6, 0),
            (6, 1),
            (6, 3),
            (6, 31),
            (6, 32),
            (6, 33),
            (6, 63),
            (6, 64),
            (12, 0),
            (12, 129),
            (12, 4095),
            (25, 4095),
            (25, 4096),
            (25, 4097),
            (25, 8193),
            (27, 0),
            (27, 1),
            (27, 129),
        ] {
            for exceptional in [false, true] {
                let point: Vec<F> = (0..bits)
                    .map(|i| {
                        if exceptional && (i == 0 || i == bits - 1) {
                            F::from_u64(u64::from(i != 0))
                        } else {
                            F::from_u64(19 + 7 * i as u64)
                        }
                    })
                    .collect();
                let prefix = requested.min((1usize << bits) - 1);
                let mut expected: Vec<F> = (0..prefix)
                    .map(|row| eq_index_msb(&point, row as u128))
                    .collect();
                expected.push(F::one() - expected.iter().copied().sum::<F>());
                let weights = PrefixCycleWeights::new(&point, requested);
                let mut actual = Vec::new();
                for index in 0..weights.blocks() {
                    let block = weights.block(index);
                    assert_eq!(block.start, actual.len());
                    actual.extend(block.inner.iter().map(|value| block.outer * *value));
                }
                assert_eq!(actual, expected);
                assert_eq!(weights.to_dense(), expected);
                for (row, value) in expected.iter().enumerate() {
                    assert_eq!(weights.evaluate(row), *value);
                }
                let mut ranged = Vec::new();
                for start in (0..expected.len()).step_by(7) {
                    let len = 7.min(expected.len() - start);
                    weights.for_each_in_range(start, len, |offset, value| {
                        assert_eq!(offset, ranged.len() - start);
                        ranged.push(value);
                    });
                }
                assert_eq!(ranged, expected);
            }
        }
    }

    #[test]
    fn factored_blocks_and_constant_suffix_match_equality_weights() {
        check::<Fr>();
        #[cfg(feature = "akita")]
        check::<Prime128Offset6A23801F>();
    }

    #[test]
    fn prefix_cycle_weights_min_inner_bits_and_single_outer_slice_match_reference() {
        use jolt_field::Ring as _;
        for (log_t, prefix_cycles, min_inner_bits) in
            [(18usize, 200_000usize, 16usize), (10, 777, 16)]
        {
            let point: Vec<Fr> = (0..log_t)
                .map(|i| Fr::from_u64((i as u64) * 13 + 5))
                .collect();
            let baseline = PrefixCycleWeights::new(&point, prefix_cycles);
            let wider =
                PrefixCycleWeights::new_with_min_inner_bits(&point, prefix_cycles, min_inner_bits);
            assert_eq!(wider.rows(), baseline.rows());
            let (total_rows, prefix) = (wider.rows(), wider.rows() - 1);
            assert!(
                wider.single_outer_slice(0, 0).is_none()
                    && wider.single_outer_slice(prefix, 1).is_none()
            );
            let step = 1usize << min_inner_bits.min(log_t);
            for (start, len) in [
                (0usize, step.min(prefix)),
                (7, 513usize.min(prefix.saturating_sub(7))),
                (
                    step.saturating_sub(5),
                    10usize.min(total_rows.saturating_sub(step.saturating_sub(5))),
                ),
            ] {
                if len == 0 || start + len > total_rows {
                    continue;
                }
                let (mut r, mut w) = (Vec::with_capacity(len), Vec::with_capacity(len));
                baseline.for_each_in_range(start, len, |_, v| r.push(v));
                wider.for_each_in_range(start, len, |_, v| w.push(v));
                assert_eq!(w, r);
                if let Some((inner, outer)) = wider.single_outer_slice(start, len) {
                    assert_eq!(inner.iter().map(|&v| v * outer).collect::<Vec<_>>(), r);
                } else {
                    let ilen = wider.eq.e_in().len();
                    assert!(start + len > prefix || start / ilen != (start + len - 1) / ilen);
                }
            }
            assert_eq!(wider.evaluate(prefix), baseline.evaluate(prefix));
        }
    }

    #[test]
    fn par_sum_pair_groups_reusing_matches_serial_across_threshold() {
        use super::par_sum_pair_groups_reusing;
        #[cfg(feature = "parallel")]
        use super::SMALL_PAR_THRESHOLD;
        use jolt_field::{Fr, Ring as _, Zero as _};

        #[cfg(feature = "parallel")]
        let sizes = [0usize, SMALL_PAR_THRESHOLD, SMALL_PAR_THRESHOLD + 1];
        #[cfg(not(feature = "parallel"))]
        let sizes = [0usize, 17];
        for groups in sizes {
            let mut expected = vec![Fr::zero(); 3];
            for y in 0..groups {
                let x = Fr::from_u64((y as u64).wrapping_mul(13).wrapping_add(5));
                expected[0] += x;
                expected[1] += x * x;
                expected[2] += x + Fr::from_u64(y as u64);
            }
            let got: Vec<Fr> = par_sum_pair_groups_reusing(
                groups,
                3,
                || [Fr::zero(); 2],
                |acc, scratch, y| {
                    let x = Fr::from_u64((y as u64).wrapping_mul(13).wrapping_add(5));
                    scratch[0] = x;
                    scratch[1] = x * x;
                    acc[0] += scratch[0];
                    acc[1] += scratch[1];
                    acc[2] += scratch[0] + Fr::from_u64(y as u64);
                },
            );
            assert_eq!(got, expected);
        }
    }
}

#[cfg(test)]
mod round_order_tests {
    use jolt_field::Fr;

    use super::RoundOrder;
    use crate::SumcheckKernelError;

    fn accepts(order: &RoundOrder, bind: bool, round: usize) -> bool {
        order.check_round::<Fr>(bind, round).is_ok()
    }

    /// `ProveRounds`' contract: no bind on round 0, the previous round's
    /// challenge on each later round, then one final bind.
    #[test]
    fn accepts_only_the_driver_order() {
        assert!(RoundOrder::new(1).check_final_bind::<Fr>().is_err());

        let mut order = RoundOrder::new(2);
        assert!(!accepts(&order, true, 0));
        assert!(!accepts(&order, true, 1));
        assert!(accepts(&order, false, 0));
        order.record_message();
        assert!(!accepts(&order, false, 0));
        assert!(!accepts(&order, false, 1));
        assert!(order.check_final_bind::<Fr>().is_err());
        assert!(accepts(&order, true, 1));
        order.advance();
        order.record_message();
        assert!(!accepts(&order, true, 2));
        assert!(matches!(
            order.progress().require_complete::<Fr>(),
            Err(SumcheckKernelError::NotFullyBound { remaining: 1 })
        ));
        assert!(order.check_final_bind::<Fr>().is_ok());
        order.advance();
        assert!(order.check_final_bind::<Fr>().is_err());
        assert!(order.progress().require_complete::<Fr>().is_ok());
    }
}
