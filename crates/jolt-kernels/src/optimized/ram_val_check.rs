//! Optimized RAM value check (stage 4).
//!
//! Summand: `inc(j) · ra(j) · (LT(j, r_cycle) + γ)`.
//! [`LazyFoldedRa`] keeps `ra` lazy until dense storage is cheaper or four binds
//! have completed; [`SplitLt`] stores
//! `LT + γ` in ~√T space. [`IncColumn`] derives `inc` from raw trace values
//! for two rounds, then retains an explicit prefix with a zero suffix.

use jolt_claims::protocols::jolt::{JoltDerivedId, RamValCheckPublic};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{bind_prefix_in_place, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::ram_val_check::{RamValCheck, RamValCheckOutputClaims};
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::Arc;

use super::lazy_ra::{ChunkIndexSource, LazyBind, LazyFoldedRa, DEFAULT_MAX_WIDTH};
use super::ram_events::RamEventLog;
use super::ram_trace::{ram_access_columns_bytes, RamAccessColumns, RamAddresses, NO_ACCESS};
use super::rw_matrix::SparseCycleColumn;
use super::support::{
    accumulate_triple_product, bound_pair, map_indices, pin_derived_term,
    triple_product_round_evals, RoundOrder, RoundProgress, SplitLt,
};
use super::value_scan::{ValueScanner, ValueTail};
use super::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RamAddressIndices {
    addresses: Arc<RamAddresses>,
}

impl ChunkIndexSource for RamAddressIndices {
    fn constant_suffix_start(&self) -> usize {
        self.addresses.prefix_len()
    }

    fn num_columns(&self) -> usize {
        1
    }

    fn cycles(&self) -> usize {
        self.addresses.len()
    }

    #[inline]
    fn index(&self, _i: usize, j: usize) -> Option<usize> {
        let address = self.addresses[j];
        (address != NO_ACCESS).then_some(address as usize)
    }
}

impl<F: JoltField> PrepareKernel<F, RamValCheck<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        Ok(Box::new(RamValCheckKernel::unbound(
            session, witness, &inputs,
        )?))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OptimizedBackend {
    pub(crate) fn ram_val_check_sparse_from_columns<F: JoltField>(
        log_t: usize,
        columns: &RamAccessColumns,
        eq_address: &[F],
        r_cycle: &[F],
        gamma: F,
    ) -> Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>> {
        let lt = SplitLt::new_plus_constant(r_cycle, gamma);
        Box::new(SparseValCheckKernel::from_columns(
            log_t, columns, eq_address, lt,
        ))
    }
}

/// The value check's geometry, its input point split at the address
/// variables.
struct ValueCheckPoint<'a, F> {
    log_t: usize,
    ram_log_k: usize,
    r_address: &'a [F],
    r_cycle: &'a [F],
}

fn value_check_point<'a, F: JoltField>(
    inputs: &ProverInputs<'a, F, RamValCheck<F>>,
) -> Result<ValueCheckPoint<'a, F>, KernelError<F>> {
    let log_t = inputs.relation.trace_dimensions().log_t();
    let ram_log_k = inputs.relation.ram_log_k();
    let ram_val_point: &'a [F] = &inputs.points.ram_val;
    if ram_val_point.len() != ram_log_k + log_t {
        return Err(KernelError::InvariantViolation {
            reason: "RAM value-check input point has the wrong variable count",
        });
    }
    let (r_address, r_cycle) = ram_val_point.split_at(ram_log_k);
    Ok(ValueCheckPoint {
        log_t,
        ram_log_k,
        r_address,
        r_cycle,
    })
}

/// The output claims at the bound `ra` and `inc`; advice outputs echo their
/// input claims, which the check does not bind.
fn output_claims_at<F: JoltField>(
    inputs: &SumcheckInputClaims<F, RamValCheck<F>>,
    ram_ra: F,
    ram_inc: F,
) -> RamValCheckOutputClaims<F> {
    RamValCheckOutputClaims {
        untrusted_advice: inputs.untrusted_advice,
        trusted_advice: inputs.trusted_advice,
        program_image: inputs.program_image,
        ram_ra,
        ram_inc,
    }
}

/// Checks the bound split-LT value against the verifier's scalar path.
fn pin_lt<F: JoltField>(
    relation: &RamValCheck<F>,
    input_points: &SumcheckInputPoints<F, RamValCheck<F>>,
    output_points: &SumcheckOutputPoints<F, RamValCheck<F>>,
    challenges: &ConcreteSumcheckChallenges<F, RamValCheck<F>>,
    lt: &SplitLt<F>,
) -> Result<(), SumcheckKernelError<F>> {
    let id = JoltDerivedId::from(RamValCheckPublic::LtCyclePlusGamma);
    pin_derived_term(
        relation,
        id,
        input_points,
        output_points,
        challenges,
        lt.final_value(),
    )
}

/// Bytes the value check's scalar tables and the RAM access columns request
/// at their largest over `2^log_t` cycles, `ram_k` addresses and the
/// `prefix_cycles` cycles before the trace's constant suffix, or `None` past
/// `usize::MAX`. The bound replays the kernel's binds. The `ra` address table
/// doubles through the lazy branch schedule ([`LazyBind`]), each new table
/// beside the old one, until `ra` materializes at most
/// `⌈prefix_cycles / 2w⌉` values at the switch's width `w`; each later bind
/// reserves their initial capacity plus the bound half for a possible shrink
/// copy. The second bind builds the `⌈prefix_cycles / 4⌉`-entry increment
/// table beside the check's own value columns, then drops those columns.
/// Later binds retain the increment allocation bound and reserve its bound
/// half for a possible shrink copy. Every window counts the shared address
/// column and stage 2's value columns, which may still await their background
/// drop ([`ram_access_columns_bytes`]), the LT tables at their largest
/// (`SplitLt::peak_bytes`), and the branch tables queued for a background drop
/// at the switch, which no window assumes has run. Not counted: the access
/// columns' collection (the eager check reserves it separately), transients
/// inside `jolt-poly` constructors, the boxed kernel, `Vec` and `Arc` headers,
/// round messages, Rayon jobs and the macOS purge's cache-pump requests.
pub fn scalar_window_bytes<F: JoltField>(
    log_t: usize,
    ram_k: usize,
    prefix_cycles: usize,
) -> Option<usize> {
    /// `ra` between binds: the lazy branch table at `width` branches, or the
    /// queued branch tables beside the materialized values.
    enum Ra {
        Lazy {
            width: usize,
            table: usize,
        },
        Materialized {
            queued: usize,
            len: usize,
            capacity: usize,
        },
    }
    impl Ra {
        fn held(&self) -> Option<usize> {
            match *self {
                Self::Lazy { table, .. } => Some(table),
                Self::Materialized {
                    queued, capacity, ..
                } => queued.checked_add(capacity),
            }
        }
    }

    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    let mut peak = 0usize;
    // `generations` of access columns beside `entries` scalars.
    let mut window = |generations: usize, entries: usize| -> Option<()> {
        let bytes = ram_access_columns_bytes(prefix_cycles, generations)?
            .checked_add(entries.checked_mul(size_of::<F>())?)?;
        peak = peak.max(bytes);
        Some(())
    };
    // The address eq table and the one-entry tail beside both generations.
    window(2, ram_k.checked_add(1)?)?;
    let mut ra = Ra::Lazy {
        width: 1,
        table: ram_k,
    };
    // The increment table's `(len, capacity)` once the second bind builds it.
    let mut increments: Option<(usize, usize)> = None;
    for bind in 1..=log_t {
        let generations = if bind == 1 { 2 } else { 1 };
        let increments_held = match increments {
            None if bind == 2 => {
                let len = prefix_cycles.div_ceil(4);
                window(2, len.checked_add(ra.held()?)?)?;
                increments = Some((len, len));
                len
            }
            None => 0,
            Some((len, capacity)) => {
                let buffer = len.div_ceil(2);
                window(1, capacity.checked_add(buffer)?.checked_add(ra.held()?)?)?;
                increments = Some((len.div_ceil(2), capacity));
                capacity
            }
        };
        ra = match ra {
            Ra::Lazy { width, table } => {
                let doubled = table.checked_mul(2)?;
                let values = prefix_cycles.div_ceil(2 * width);
                match LazyBind::new(width, DEFAULT_MAX_WIDTH, 1, cycles, [table].into_iter()) {
                    LazyBind::Double => {
                        window(
                            generations,
                            increments_held.checked_add(table.checked_add(doubled)?)?,
                        )?;
                        Ra::Lazy {
                            width: 2 * width,
                            table: doubled,
                        }
                    }
                    LazyBind::DoubleThenMaterialize => {
                        let tables = table
                            .checked_add(doubled)?
                            .max(doubled.checked_add(values)?);
                        window(generations, increments_held.checked_add(tables)?)?;
                        Ra::Materialized {
                            queued: doubled,
                            len: values,
                            capacity: values,
                        }
                    }
                    LazyBind::FusedMaterialize => {
                        window(
                            generations,
                            increments_held.checked_add(table.checked_add(values)?)?,
                        )?;
                        Ra::Materialized {
                            queued: table,
                            len: values,
                            capacity: values,
                        }
                    }
                }
            }
            Ra::Materialized {
                queued,
                len,
                capacity,
            } => {
                let held = queued.checked_add(capacity)?.checked_add(len.div_ceil(2))?;
                window(generations, increments_held.checked_add(held)?)?;
                Ra::Materialized {
                    queued,
                    len: len.div_ceil(2),
                    capacity,
                }
            }
        };
    }
    peak.checked_add(SplitLt::<F>::peak_bytes(log_t)?)
}

/// Raw trace values for two rounds; an explicit prefix with a zero suffix afterward.
/// Reads have `post == pre`, and no-ops are zero, matching `RamInc`.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum IncColumn<F: JoltField> {
    Raw(RamAccessColumns),
    RawBound {
        columns: RamAccessColumns,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        r1: F,
    },
    Bound(Vec<F>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct RamValCheckKernel<F: JoltField> {
    rounds: RoundOrder,
    inc: IncColumn<F>,
    ra: LazyFoldedRa<F, RamAddressIndices>,
    lt: SplitLt<F>,
}

impl<F: JoltField> ValueTail<F> for RamValCheckKernel<F> {
    fn from_columns(
        rounds: RoundOrder,
        inc: Vec<F>,
        selector: Vec<F>,
        lt: SplitLt<F>,
    ) -> (Self, [F; 3]) {
        let host = Self {
            rounds,
            lt,
            inc: IncColumn::Bound(inc),
            ra: LazyFoldedRa::Prefix {
                values: vec![selector],
                tail: vec![F::zero()],
            },
        };
        let evals = host.round_evals();
        (host, evals)
    }
}

impl<F: JoltField> RamValCheckKernel<F> {
    pub(super) fn scan(
        scanner: impl ValueScanner<F>,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        let point = value_check_point(&inputs)?;
        Self::start(
            scanner,
            point.r_address,
            point.r_cycle,
            inputs.challenges.gamma,
        )
    }

    fn unbound(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Self, KernelError<F>> {
        let ValueCheckPoint {
            log_t,
            ram_log_k,
            r_address,
            r_cycle,
        } = value_check_point(inputs)?;

        let columns = RamAccessColumns::collect_full(session, witness, log_t)?;
        super::ram_trace::validate_addresses(&columns.addresses, 1usize << ram_log_k)?;
        let addresses = Arc::clone(&columns.addresses);

        Ok(Self {
            rounds: RoundOrder::new(log_t),
            inc: IncColumn::Raw(columns),
            ra: LazyFoldedRa::new(vec![eq_table(r_address)], RamAddressIndices { addresses }),
            lt: SplitLt::new_plus_constant(r_cycle, inputs.challenges.gamma),
        })
    }

    fn round_evals(&self) -> [F; 3] {
        let ra = |y: usize| self.ra.lo_hi(0, y);
        let lt = |y: usize| self.lt.pair(y);
        match &self.inc {
            IncColumn::Raw(columns) => triple_product_round_evals(
                columns.value_prefix_len().div_ceil(2),
                |y| (columns.increment(2 * y), columns.increment(2 * y + 1)),
                ra,
                lt,
            ),
            IncColumn::RawBound { columns, r1 } => triple_product_round_evals(
                columns.value_prefix_len().div_ceil(4),
                |y| {
                    let inc = |j| columns.increment(j);
                    (bound_pair(inc, *r1, 2 * y), bound_pair(inc, *r1, 2 * y + 1))
                },
                ra,
                lt,
            ),
            IncColumn::Bound(inc) => triple_product_round_evals(
                inc.len().div_ceil(2),
                |y| (inc[2 * y], inc.get(2 * y + 1).copied().unwrap_or(F::zero())),
                ra,
                lt,
            ),
        }
    }

    fn bind(&mut self, challenge: F) {
        let mut freed_columns = false;
        if let IncColumn::Bound(inc) = &mut self.inc {
            let _ = bind_prefix_in_place(inc, challenge, F::zero());
        } else {
            let placeholder = IncColumn::Raw(RamAccessColumns {
                addresses: Arc::new(Vec::new().into()),
                pre_values: Vec::new(),
                post_values: Vec::new(),
                #[cfg(feature = "parallel")]
                first_accesses: None,
            });
            self.inc = match std::mem::replace(&mut self.inc, placeholder) {
                IncColumn::Raw(columns) => IncColumn::RawBound {
                    columns,
                    r1: challenge,
                },
                IncColumn::RawBound { columns, r1 } => {
                    freed_columns = true;
                    IncColumn::Bound(map_indices(columns.value_prefix_len().div_ceil(4), |y| {
                        let first = |j| bound_pair(|k| columns.increment(k), r1, j);
                        bound_pair(first, challenge, y)
                    }))
                }
                IncColumn::Bound(_) => unreachable!("bound inc binds in place above"),
            };
        }
        self.ra.bind(challenge);
        self.lt.bind(challenge);
        self.rounds.advance();
        // Return freed `T`-sized columns before the stage boundary.
        if freed_columns {
            crate::mem::purge_retained_memory(self.rounds.progress().total());
        }
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for RamValCheckKernel<F> {
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let evals = self.round_evals();
        self.rounds.record_message();
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for RamValCheckKernel<F> {
    type Relation = RamValCheck<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<F>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let ram_inc = match &self.inc {
            IncColumn::Raw(columns) => columns.increment(0),
            IncColumn::RawBound { columns, r1 } => bound_pair(|j| columns.increment(j), *r1, 0),
            IncColumn::Bound(inc) => inc.first().copied().unwrap_or(F::zero()),
        };
        Ok(output_claims_at(inputs, self.ra.final_values()[0], ram_inc))
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        pin_lt(relation, input_points, output_points, challenges, &self.lt)
    }
}

/// The streaming stage-4 value-check slot. `inc` and the address-folded
/// `ra(j) = eq(r_address, address(j))` vanish off the [`RamEventLog`]'s
/// events, so each binds as a row-sorted [`SparseCycleColumn`]: `inc` over
/// the nonzero increments, `ra` over the remapped accesses. Neither support
/// contains the other, and a row pair can hold an increment in one half and
/// an access in the other: its product vanishes at `t ∈ {0, 1}` but not at
/// the sampled `t ∈ {2, 3}`, so a round sums over the pairs where `inc` has
/// an entry, merge-walking `ra`, never only over the rows both columns share.
/// The split LT tables are the default kernel's.
pub struct StreamingRamValCheck;

impl<F: JoltField> PrepareKernel<F, RamValCheck<F>> for StreamingRamValCheck {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        let ValueCheckPoint {
            log_t,
            ram_log_k,
            r_address,
            r_cycle,
        } = value_check_point(&inputs)?;
        // Shared, not taken: the stage-5 RA claim reduction, host or device,
        // releases the log.
        let log = RamEventLog::shared(session, witness, log_t, 1usize << ram_log_k)?;
        let eq_address = eq_table(r_address);
        let lt = SplitLt::new_plus_constant(r_cycle, inputs.challenges.gamma);
        Ok(Box::new(SparseValCheckKernel::new(
            log_t,
            &log,
            &eq_address,
            lt,
        )))
    }
}

/// Tile boundaries align to bind rounds: no pair crosses them until the
/// first `TILE_BITS` challenges have been bound.
const TILE_BITS: usize = 16;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ValueCheckTile<F: JoltField> {
    inc: SparseCycleColumn<F>,
    ra: SparseCycleColumn<F>,
}

impl<F: JoltField> ValueCheckTile<F> {
    fn bind(&mut self, challenge: F, complement: F) {
        self.inc.bind_tile(challenge, complement);
        self.ra.bind_tile(challenge, complement);
    }

    /// `[s(0), s(2), s(3)]` of `Σ_y inc_y(t) · ra_y(t) · lt_y(t)` over the
    /// pairs where `inc` has an entry: each run of whole pairs seeks `ra` once
    /// and merge-walks it, a pair without an access reading zero.
    fn round_evals(&self, lt: &SplitLt<F>) -> [F; 3] {
        let mut pairs = self.inc.pairs().peekable();
        let mut ra = self.ra.cursor(pairs.peek().map_or(0, |&(pair, _)| pair));
        let mut acc = [F::Accumulator::default(); 3];
        for (pair, [inc_0, inc_1]) in pairs {
            let [ra_0, ra_1] = ra.pair(pair);
            accumulate_triple_product(&mut acc, (inc_0, inc_1), (ra_0, ra_1), lt.pair(pair));
        }
        acc.map(F::Accumulator::reduce)
    }

    /// Single-pass in-place bind of `inc` and `ra` fused with the next round's
    /// `[s(0), s(2), s(3)]` accumulation.
    fn bind_and_eval(&mut self, challenge: F, complement: F, lt: &SplitLt<F>) -> [F; 3] {
        let mut acc = [F::Accumulator::default(); 3];
        SparseCycleColumn::bind_and_eval_tile(
            &mut self.inc,
            &mut self.ra,
            challenge,
            complement,
            |pair, [inc_0, inc_1], [ra_0, ra_1]| {
                accumulate_triple_product(&mut acc, (inc_0, inc_1), (ra_0, ra_1), lt.pair(pair));
            },
        );
        acc.map(F::Accumulator::reduce)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct SparseValCheckKernel<F: JoltField> {
    progress: RoundProgress,
    tiles: Vec<ValueCheckTile<F>>,
    lt: SplitLt<F>,
}

impl<F: JoltField> SparseValCheckKernel<F> {
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    fn from_columns(
        log_t: usize,
        columns: &RamAccessColumns,
        eq_address: &[F],
        lt: SplitLt<F>,
    ) -> Self {
        let tile_size = 1usize << TILE_BITS;
        let cycles = columns
            .value_prefix_len()
            .max(columns.addresses.prefix().len());
        let num_tiles = cycles.div_ceil(tile_size);
        let build = |tile: usize| {
            let start = tile << TILE_BITS;
            let end = (start + tile_size).min(cycles);
            SparseCycleColumn::value_check_columns_from_range(columns, start..end, eq_address)
                .map(|(inc, ra)| ValueCheckTile { inc, ra })
        };
        #[cfg(feature = "parallel")]
        let tiles = (0..num_tiles).into_par_iter().filter_map(build).collect();
        #[cfg(not(feature = "parallel"))]
        let tiles = (0..num_tiles).filter_map(build).collect();
        Self {
            progress: RoundProgress::new(log_t),
            tiles,
            lt,
        }
    }

    fn new(log_t: usize, log: &RamEventLog, eq_address: &[F], lt: SplitLt<F>) -> Self {
        let mut rest = log.events();
        let mut runs = Vec::new();
        while let Some(first) = rest.first() {
            let tile = first.cycle >> TILE_BITS;
            let end = rest.partition_point(|event| event.cycle >> TILE_BITS == tile);
            let (run, tail) = rest.split_at(end);
            runs.push(run);
            rest = tail;
        }
        let build = |events| {
            let (inc, ra) = SparseCycleColumn::value_check_columns(events, eq_address);
            ValueCheckTile { inc, ra }
        };
        #[cfg(feature = "parallel")]
        let tiles = runs.into_par_iter().map(build).collect();
        #[cfg(not(feature = "parallel"))]
        let tiles = runs.into_iter().map(build).collect();
        Self {
            progress: RoundProgress::new(log_t),
            tiles,
            lt,
        }
    }

    fn bind(&mut self, challenge: F) {
        let complement = F::one() - challenge;
        let bind = |tile: &mut ValueCheckTile<F>| tile.bind(challenge, complement);
        #[cfg(feature = "parallel")]
        let ran_par = self.tiles.len() > 1 && self.progress.bound() + 1 < TILE_BITS;
        #[cfg(feature = "parallel")]
        if ran_par {
            self.tiles.par_iter_mut().for_each(bind);
        }
        #[cfg(not(feature = "parallel"))]
        let ran_par = false;
        if !ran_par {
            self.tiles.iter_mut().for_each(bind);
        }

        self.lt.bind(challenge);
        self.progress.advance();
        if self.progress.bound() == TILE_BITS {
            // The next bind can pair rows from different tiles; each tile holds at most one row.
            if let Some((first, tail)) = self.tiles.split_first_mut() {
                for tile in tail {
                    first.inc.append_tile(&mut tile.inc);
                    first.ra.append_tile(&mut tile.ra);
                }
            }
            self.tiles.truncate(1);
        }
    }

    fn round_evals(&self) -> [F; 3] {
        let task = |tile: &ValueCheckTile<F>| tile.round_evals(&self.lt);
        let add = |a: [F; 3], b: [F; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        #[cfg(feature = "parallel")]
        if self.tiles.len() > 1 {
            return self
                .tiles
                .par_iter()
                .map(task)
                .reduce(|| [F::zero(); 3], add);
        }
        self.tiles.iter().map(task).fold([F::zero(); 3], add)
    }

    fn bind_and_eval(&mut self, challenge: F) -> [F; 3] {
        let complement = F::one() - challenge;
        self.lt.bind(challenge);
        self.progress.advance();
        let lt = &self.lt;
        let task = |tile: &mut ValueCheckTile<F>| tile.bind_and_eval(challenge, complement, lt);
        let add = |a: [F; 3], b: [F; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
        #[cfg(feature = "parallel")]
        if self.tiles.len() > 1 {
            return self
                .tiles
                .par_iter_mut()
                .map(task)
                .reduce(|| [F::zero(); 3], add);
        }
        self.tiles.iter_mut().map(task).fold([F::zero(); 3], add)
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for SparseValCheckKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let evals = match bind {
            Some(challenge) if self.progress.bound() + 1 < TILE_BITS => {
                self.bind_and_eval(challenge)
            }
            Some(challenge) => {
                self.bind(challenge);
                self.round_evals()
            }
            None => self.round_evals(),
        };
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for SparseValCheckKernel<F> {
    type Relation = RamValCheck<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        debug_assert!(self.tiles.len() <= 1);
        let (ram_ra, ram_inc) = self.tiles.first().map_or((F::zero(), F::zero()), |tile| {
            (tile.ra.bound_value(), tile.inc.bound_value())
        });
        Ok(output_claims_at(inputs, ram_ra, ram_inc))
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        pin_lt(relation, input_points, output_points, challenges, &self.lt)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module: fail loudly")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::geometry::ram::{
        ram_inc_val_check, ram_ra_val_check, RamValCheckInit,
    };
    use jolt_claims::protocols::jolt::relations::ram::{
        RamValCheckChallenges, RamValCheckInputClaims,
    };
    use jolt_field::{Fr, One, Ring, Zero};
    use jolt_poly::LtPolynomial;

    use jolt_witness::{JoltWitnessOracle, TraceBackend};

    use super::super::testing::{assert_parity, ram_fixture, random_scalars, FixtureShape, RamOp};
    use super::*;
    use crate::reference::views::address_fold;
    use crate::ReferenceBackend;

    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>, seed: u64) {
        parity_on(&ram_fixture(shape, Vec::new(), ops), shape, seed);
    }

    /// The default and streaming slots against the reference tier; the
    /// streaming slot leaves the event log parked for stage 5.
    fn parity_on(witness: &TraceBackend, shape: FixtureShape, seed: u64) {
        let r_address = random_scalars(shape.log_k(), seed);
        let r_cycle = random_scalars(shape.log_t, seed ^ 0x11);
        let gamma = random_scalars(1, seed ^ 0x22)[0];
        let relation = RamValCheck::<Fr>::new(
            TraceDimensions::new(shape.log_t),
            shape.log_k(),
            RamValCheckInit::full(Fr::from_u64(0)),
        );
        let claims = RamValCheckInputClaims {
            ram_val: Fr::from_u64(0),
            ram_val_final: Fr::from_u64(0),
            untrusted_advice: None,
            trusted_advice: None,
            program_image: None,
        };
        let points = RamValCheckInputClaims::<Vec<Fr>> {
            ram_val: [r_address.clone(), r_cycle.clone()].concat(),
            ram_val_final: r_address.clone(),
            untrusted_advice: None,
            trusted_advice: None,
            program_image: None,
        };
        let challenges = RamValCheckChallenges { gamma };

        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };

        let ra_folded =
            address_fold::<Fr>(witness, ram_ra_val_check(), shape.log_t, &r_address).unwrap();
        let inc: Vec<Fr> = witness
            .oracle_table(ram_inc_val_check().polynomial_id())
            .unwrap();
        let lt = LtPolynomial::evaluations(&r_cycle);
        let input_claim = (0..1usize << shape.log_t)
            .map(|j| inc[j] * ra_folded[j] * (lt[j] + gamma))
            .sum();

        let slots: [&dyn PrepareKernel<Fr, RamValCheck<Fr>>; 2] =
            [&OptimizedBackend, &StreamingRamValCheck];
        for (index, slot) in slots.into_iter().enumerate() {
            let reference = PrepareKernel::<Fr, _>::prepare(
                &ReferenceBackend,
                &mut ProofSession::default(),
                witness,
                inputs(),
            )
            .unwrap();
            let mut session = ProofSession::default();
            let optimized = slot.prepare(&mut session, witness, inputs()).unwrap();
            assert_eq!(session.state::<RamEventLog>().is_some(), index == 1);
            assert_parity(reference, optimized, input_claim, &inputs(), seed ^ 0x33);
        }
    }

    fn mixed_ops() -> Vec<RamOp> {
        vec![
            RamOp::Write { word: 3, post: 5 },
            RamOp::Read { word: 3 },
            RamOp::None,
            RamOp::Write { word: 9, post: 4 },
            RamOp::Read { word: 9 },
            RamOp::Write { word: 3, post: 8 },
            RamOp::Read { word: 15 },
        ]
    }

    #[test]
    fn matches_reference_on_mixed_traffic() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 16,
            },
            mixed_ops(),
            31,
        );
    }

    #[test]
    fn matches_reference_on_odd_log_t() {
        // Five rounds: the lazy `ra` crosses its dense materialization and
        // the split LT collapses its lo tables mid-protocol.
        let mut ops = mixed_ops();
        ops.extend([
            RamOp::Write { word: 7, post: 2 },
            RamOp::Read { word: 7 },
            RamOp::None,
            RamOp::Read { word: 3 },
        ]);
        run_parity(
            FixtureShape {
                log_t: 5,
                ram_k: 16,
            },
            ops,
            37,
        );
    }

    /// Increments without an access, in row pairs that hold one and in pairs
    /// that do not, and a trace without any RAM event.
    #[test]
    fn matches_reference_with_unmapped_increments_and_without_events() {
        let shape = FixtureShape {
            log_t: 4,
            ram_k: 16,
        };
        run_parity(
            shape,
            vec![
                RamOp::UnmappedWrite { pre: 2, post: 9 },
                RamOp::Read { word: 4 },
                RamOp::Write { word: 4, post: 6 },
                RamOp::UnmappedWrite { pre: 5, post: 1 },
                RamOp::None,
                RamOp::None,
                RamOp::UnmappedWrite { pre: 0, post: 3 },
            ],
            43,
        );
        parity_on(&ram_fixture(shape, Vec::new(), Vec::new()), shape, 47);
    }

    #[test]
    fn zero_suffix_boundaries_match_reference() {
        let shape = FixtureShape {
            log_t: 5,
            ram_k: 16,
        };
        for prefix in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32] {
            let ops = mixed_ops().into_iter().cycle().take(prefix).collect();
            run_parity(shape, ops, 401 + prefix as u64);
        }
        run_parity(FixtureShape { log_t: 5, ram_k: 1 }, vec![RamOp::None], 499);
    }

    #[test]
    fn matches_reference_on_single_round() {
        run_parity(
            FixtureShape { log_t: 1, ram_k: 8 },
            vec![RamOp::Write { word: 1, post: 4 }],
            41,
        );
    }

    /// Over 2^13 cycles, 64 addresses and 4096 proof rows, `ra` doubles at
    /// the first three binds and materializes 256 values at the fourth. The
    /// largest window opens the second bind: its 1024-entry increment table
    /// beside the 128-entry `ra` table, the `u32` address column and two
    /// generations of `u64` value columns, 4096 · 36 + 1152 · 32 = 184,320
    /// bytes. The windows before it hold at most 153,600 bytes (the first
    /// bind's 64- and 128-entry tables beside both generations), and those
    /// after it at most 143,360 (the fifth bind's). The LT tables add
    /// 64 + 3 · 128 entries, 14,336 bytes.
    #[test]
    fn scalar_windows_peak_at_the_second_bind() {
        assert_eq!(
            scalar_window_bytes::<Fr>(13, 64, 4096),
            Some(184_320 + 14_336)
        );
    }

    /// With 4096 addresses over 2^13 cycles, doubling the 4096-entry `ra`
    /// table would hold as many field elements as the 4096 dense values, so
    /// the first bind materializes 2048 values from it directly
    /// (`LazyBind::FusedMaterialize`). The largest window opens the second
    /// bind: its 1024-entry increment table beside the queued 4096-entry
    /// table and the 2048 values, the `u32` address column and two
    /// generations of `u64` value columns, 4096 · 36 + 7168 · 32 = 376,832
    /// bytes, plus the same 14,336 LT bytes.
    #[test]
    fn scalar_windows_fused_materialize_at_the_first_bind() {
        assert_eq!(
            scalar_window_bytes::<Fr>(13, 4096, 4096),
            Some(376_832 + 14_336)
        );
    }

    #[test]
    fn sparse_val_check_fused_bind_and_eval_matches_reference_across_tile_boundary() {
        let log_t = TILE_BITS + 2;
        let cycles = 1usize << log_t;
        let mut ops = vec![RamOp::None; cycles];
        for tile in 0..4usize {
            let base = tile << TILE_BITS;
            let word = ((tile * 5 + 3) % 32) as u64;
            ops[base + 1] = RamOp::Write {
                word,
                post: (tile as u64 + 1) * 11,
            };
            ops[base + 2] = RamOp::Read { word };
            ops[base + 17] = RamOp::UnmappedWrite {
                pre: (tile as u64) * 3,
                post: (tile as u64) * 3 + 7,
            };
            ops[base + (1 << TILE_BITS) - 2] = RamOp::Write {
                word: ((tile * 7 + 1) % 32) as u64,
                post: (tile as u64 + 2) * 19,
            };
        }
        run_parity(FixtureShape { log_t, ram_k: 32 }, ops, 907);
        run_parity(
            FixtureShape { log_t, ram_k: 32 },
            vec![RamOp::None; cycles],
            908,
        );
    }

    #[test]
    fn sparse_val_check_from_columns_matches_event_log_across_jagged_prefixes_and_empty_tiles() {
        let log_t = TILE_BITS + 2;
        let ram_k = 16usize;
        let eq_address = eq_table(&random_scalars(4, 0x51A7));
        let r_cycle = random_scalars(log_t, 0x51A8);
        let gamma = Fr::from_u64(37);
        let tile_size = 1usize << TILE_BITS;
        let mut addrs = vec![NO_ACCESS; 2 * tile_size + 11];
        let mut pre = vec![0u64; 3 * tile_size + 29];
        let mut post = vec![0u64; 3 * tile_size + 5];
        (addrs[0], addrs[1], addrs[tile_size - 1]) = (3, 7, 15);
        (addrs[2 * tile_size + 3], addrs[2 * tile_size + 10]) = (9, 11);
        (pre[1], post[1]) = (10, 25);
        (pre[2], post[2]) = (99, 12);
        (pre[tile_size - 1], post[tile_size - 1]) = (4, 4);
        (pre[2 * tile_size + 10], post[2 * tile_size + 10]) = (1, 9);
        (pre[3 * tile_size + 2], post[3 * tile_size + 2]) = (7, 19);
        pre[3 * tile_size + 20] = 44;

        let columns = RamAccessColumns {
            addresses: Arc::new(RamAddresses::from(addrs)),
            pre_values: pre,
            post_values: post,
            #[cfg(feature = "parallel")]
            first_accesses: None,
        };
        let log = RamEventLog::from_columns(&columns, log_t, ram_k);
        let rand = random_scalars(log_t, 0x51A9);
        let mixed: Vec<Fr> = (0..log_t)
            .map(|r| [Fr::zero(), Fr::one(), Fr::zero() - Fr::one(), rand[r]][r % 4])
            .collect();
        for challenges in [vec![Fr::zero(); log_t], vec![Fr::one(); log_t], mixed] {
            let mut via_col = SparseValCheckKernel::from_columns(
                log_t,
                &columns,
                &eq_address,
                SplitLt::new_plus_constant(&r_cycle, gamma),
            );
            let mut via_log = SparseValCheckKernel::new(
                log_t,
                &log,
                &eq_address,
                SplitLt::new_plus_constant(&r_cycle, gamma),
            );
            assert_eq!(via_col.tiles.len(), via_log.tiles.len());
            assert_eq!(via_col.round_evals(), via_log.round_evals());
            for (round, &challenge) in challenges.iter().enumerate() {
                let e_col = if round + 1 < TILE_BITS {
                    Some(via_col.bind_and_eval(challenge))
                } else {
                    via_col.bind(challenge);
                    (round + 1 < log_t).then(|| via_col.round_evals())
                };
                via_log.bind(challenge);
                if let Some(e_col) = e_col {
                    assert_eq!(e_col, via_log.round_evals(), "round {round}");
                }
            }
            assert_eq!(
                (
                    via_col.tiles[0].ra.bound_value(),
                    via_col.tiles[0].inc.bound_value()
                ),
                (
                    via_log.tiles[0].ra.bound_value(),
                    via_log.tiles[0].inc.bound_value()
                ),
            );
        }
    }
}
