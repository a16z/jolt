//! Optimized RAM value check (stage 4).
//!
//! Summand: `inc(j) · ra(j) · (LT(j, r_cycle) + γ)`.
//! [`LazyFoldedRa`] keeps `ra` lazy until dense storage is cheaper or four binds
//! have completed; [`SplitLt`] stores
//! `LT + γ` in ~√T space. [`IncColumn`] derives `inc` from raw trace values
//! for two rounds, then retains an explicit prefix with a zero suffix.

use jolt_claims::protocols::jolt::{JoltDerivedId, RamValCheckPublic};
use jolt_field::JoltField;
use jolt_poly::{bind_prefix_in_place, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::ram_val_check::{RamValCheck, RamValCheckOutputClaims};
use jolt_witness::JoltWitnessPlane;
use std::sync::Arc;

use super::lazy_ra::{ChunkIndexSource, LazyBind, LazyFoldedRa, DEFAULT_MAX_WIDTH};
use super::ram_trace::{ram_access_columns_bytes, RamAccessColumns, RamAddresses, NO_ACCESS};
use super::support::{
    accumulate_triple_product, bound_pair, map_indices, pin_derived_term,
    triple_product_round_evals, RoundProgress, SplitLt,
};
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
        if let Some(listed) = session.take::<ListedIncrements<F>>() {
            if let Some(kernel) = listed.into_kernel(witness, &inputs)? {
                return Ok(Box::new(kernel));
            }
        }
        let log_t = inputs.relation.trace_dimensions().log_t();
        let columns = RamAccessColumns::collect_full(session, witness, log_t)?;
        let addresses = Arc::clone(&columns.addresses);
        Ok(Box::new(RamValCheckKernel::prepare_state(
            inputs,
            addresses,
            IncColumn::Raw(columns),
        )?))
    }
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

/// The address and cycle halves of the checked input point, for a trace whose
/// `addresses` fit the relation's address domain.
fn checked_point<'a, F: JoltField>(
    inputs: &ProverInputs<'a, F, RamValCheck<F>>,
    addresses: &RamAddresses,
) -> Result<(&'a [F], &'a [F]), KernelError<F>> {
    let log_t = inputs.relation.trace_dimensions().log_t();
    let ram_log_k = inputs.relation.ram_log_k();
    if inputs.points.ram_val.len() != ram_log_k + log_t {
        return Err(KernelError::InvariantViolation {
            reason: "RAM value-check input point has the wrong variable count",
        });
    }
    super::ram_trace::validate_addresses(addresses, 1usize << ram_log_k)?;
    Ok(inputs.points.ram_val.split_at(ram_log_k))
}

/// The output claims for the bound `ram_ra` and `ram_inc`. Advice outputs
/// echo their input claims; they are not bound here.
fn output_claims<F: JoltField>(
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

/// Check the bound split-LT value against the verifier's scalar path.
fn pin_bound_lt<F: JoltField>(
    lt: &SplitLt<F>,
    relation: &RamValCheck<F>,
    input_points: &SumcheckInputPoints<F, RamValCheck<F>>,
    output_points: &SumcheckOutputPoints<F, RamValCheck<F>>,
    challenges: &ConcreteSumcheckChallenges<F, RamValCheck<F>>,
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
struct RamValCheckKernel<F: JoltField> {
    progress: RoundProgress,
    inc: IncColumn<F>,
    ra: LazyFoldedRa<F, RamAddressIndices>,
    lt: SplitLt<F>,
}

impl<F: JoltField> RamValCheckKernel<F> {
    fn prepare_state(
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
        addresses: Arc<RamAddresses>,
        inc: IncColumn<F>,
    ) -> Result<Self, KernelError<F>> {
        let (r_address, r_cycle) = checked_point(&inputs, &addresses)?;
        Ok(Self {
            progress: RoundProgress::new(r_cycle.len()),
            inc,
            ra: LazyFoldedRa::new(vec![eq_table(r_address)], RamAddressIndices { addresses }),
            lt: SplitLt::new_plus_constant(r_cycle, inputs.challenges.gamma),
        })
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
        self.progress.advance();
        // Return freed `T`-sized columns before the stage boundary.
        if freed_columns {
            crate::mem::purge_retained_memory(self.progress.total());
        }
    }
}

impl<F: JoltField> ProveRounds<F> for RamValCheckKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }

        // Each arm keeps representation branches outside the inner loop.
        let ra = |y: usize| self.ra.lo_hi(0, y);
        let lt = |y: usize| self.lt.pair(y);
        let evals = match &self.inc {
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
        };

        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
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
        self.progress.require_complete()?;
        let ram_inc = match &self.inc {
            IncColumn::Raw(columns) => columns.increment(0),
            IncColumn::RawBound { columns, r1 } => bound_pair(|j| columns.increment(j), *r1, 0),
            IncColumn::Bound(inc) => inc.first().copied().unwrap_or(F::zero()),
        };
        Ok(output_claims(inputs, self.ra.final_values()[0], ram_inc))
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        pin_bound_lt(&self.lt, relation, input_points, output_points, challenges)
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
    use jolt_field::{Fr, Ring};
    use jolt_poly::LtPolynomial;

    use super::super::ram_trace::RamCycleRecords;
    use super::super::testing::{
        assert_parity, random_scalars, with_ram_fixture, FixtureShape, RamOp,
    };
    use super::*;
    use crate::reference::views::address_fold;
    use crate::ReferenceBackend;

    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>, seed: u64) {
        run_parity_from(shape, ops, seed, false);
    }

    /// `listed` parks the stage-2 records' increments first, as the CPU
    /// read-write preparation does for a trace with few of them.
    fn run_parity_from(shape: FixtureShape, ops: Vec<RamOp>, seed: u64, listed: bool) {
        with_ram_fixture(shape, ops, |witness| {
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
            let mut session = ProofSession::default();
            if listed {
                RamCycleRecords::prepare::<Fr>(&mut session, witness, 1 << shape.log_t).unwrap();
                let records = session.state::<Arc<RamCycleRecords>>().unwrap();
                let increments = ListedIncrements::<Fr>::from_records(records).unwrap();
                session.park(increments);
            }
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

            let ra_folded =
                address_fold::<Fr>(witness, ram_ra_val_check(), shape.log_t, &r_address).unwrap();
            let inc: Vec<Fr> = witness
                .oracle_table(ram_inc_val_check().polynomial_id())
                .unwrap();
            let lt = LtPolynomial::evaluations(&r_cycle);
            let input_claim = (0..1usize << shape.log_t)
                .map(|j| inc[j] * ra_folded[j] * (lt[j] + gamma))
                .sum();

            assert_parity(
                reference,
                optimized,
                input_claim,
                &ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
                seed ^ 0x33,
            );
        });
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
    fn listed_increments_match_reference() {
        let mut ops = vec![RamOp::None; 3001];
        ops[0] = RamOp::Write { word: 3, post: 5 };
        ops[1] = RamOp::Read { word: 3 };
        ops[2050] = RamOp::Read { word: 9 };
        ops[3000] = RamOp::Write { word: 3, post: 8 };
        run_parity_from(
            FixtureShape {
                log_t: 14,
                ram_k: 16,
            },
            ops,
            0x51,
            true,
        );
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

    #[test]
    fn zero_suffix_boundaries_match_reference() {
        let shape = FixtureShape {
            log_t: 5,
            ram_k: 16,
        };
        for prefix in [0, 1, 2, 3, 6, 7, 8, 14, 15, 16, 30, 31] {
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
}

mod listed;
pub(crate) use listed::ListedIncrements;
#[cfg(feature = "metal")]
use listed::ListedValueKernel;
#[cfg(feature = "metal")]
pub(crate) mod metal;
