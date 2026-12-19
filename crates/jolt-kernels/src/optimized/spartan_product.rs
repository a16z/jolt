//! Optimized stage-2 Spartan product-virtualization kernels: the same
//! technique set as [`super::spartan_outer`] (typed small-scalar rows,
//! integer Lagrange extension over the centered uni-skip domain, unreduced
//! accumulation, split-eq/Gruen rounds, fused round-0 materialization,
//! in-place binding, post-hoc opening walk), on the much smaller product
//! geometry: a 3-node uni-skip window over three factor lanes, a remainder
//! over the plain cycle domain, and eight per-cycle witness columns.
//!
//! The base-domain `t1` values are the upstream Spartan product claims.
//! Only extension nodes are computed from the witness; the supplied claims
//! fill the base nodes when the first-round polynomial is assembled.

use crate::optimized::support::eq_round_error;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::ComposedOpeningId;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::geometry::product::selected_product_remainder_output_openings;
use jolt_verifier::stages::relations::OpeningIdOf;
use std::cell::LazyCell;
use std::collections::BTreeMap;

#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::geometry::SPARTAN_PRODUCT_BASE_LANES;
use jolt_claims::protocols::composed::geometry::SPARTAN_PRODUCT_UNISKIP_DOMAIN_SIZE;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::geometry::product::{
    composed_remainder_factor_contributions, FieldProductLaneFactors,
};
use jolt_claims::protocols::jolt::geometry::spartan::{
    branch_flag_product, is_noop_product, left_instruction_input_product, lookup_output_product,
    next_is_noop_product, right_instruction_input_product, virtual_instruction_product,
    write_lookup_output_to_rd_product, SpartanProductDimensions, PRODUCT_HALT_LANE_LEFT_FACTOR,
};
use jolt_claims::protocols::jolt::{JoltDerivedId, SpartanProductVirtualizationPublic};
use jolt_claims::{InputClaims as _, NoChallenges, OutputClaims as _};
use std::sync::Arc;

use jolt_field::signed::{S128, S192, S256};
use jolt_field::{Accumulator as _, JoltField, WithAccumulator};
use jolt_poly::lagrange::{
    centered_lagrange_evals, centered_lagrange_kernel, interpolate_to_coeffs, poly_mul,
};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_riscv::{CircuitFlags, InstructionFlags};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck as _, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_verifier::stages::stage2::product_uniskip::ProductUniskip;
#[cfg(feature = "field-inline")]
use jolt_witness::field_inline::FieldInlineSpartanRow;
use jolt_witness::witnesses::{
    InstructionFlag, LeftInstructionInput, LeftLookupOperand, LookupOutput, NextIsNoop, OpFlag,
    RightInstructionInput, RightLookupOperand,
};
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::prefix_product::PrefixColumn;
#[cfg(feature = "field-inline")]
use super::spartan_outer::{FieldInlineRowCursor, FieldSpartanCarry};
#[cfg(all(feature = "metal", target_os = "macos"))]
use super::stage2_openings::Stage2OpeningValues;
use super::stage2_openings::Stage2Openings;
#[cfg(feature = "field-inline")]
use super::support::map_reduce_chunks;
use super::support::{
    pin_derived_term_if_derived, try_par_sum_vecs, BundleAccess, BundleStore, GruenRoundMessage,
    PrefixCycleWeights, RoundChallenges,
};
use crate::uniskip::{ProductUniskipUpstream, UniskipKernel};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg(not(feature = "field-inline"))]
pub(crate) mod device;
#[cfg(not(feature = "field-inline"))]
use super::prefix_product::SpartanRound;
#[cfg(not(feature = "field-inline"))]
use device::ProductScanner;

mod streaming;
pub use streaming::StreamingProductRemainder;

const DOMAIN: usize = SPARTAN_PRODUCT_UNISKIP_DOMAIN_SIZE;
const EXTENDED_SIZE: usize = 2 * DOMAIN - 1;
const EXTENSION_SIZE: usize = DOMAIN - 1;
const DOMAIN_START: i64 = -((DOMAIN as i64 - 1) / 2);
const EXTENDED_START: i64 = -((EXTENDED_SIZE as i64 - 1) / 2);
const BASE_START: usize = (DOMAIN_START - EXTENDED_START) as usize;

/// The per-cycle product-virtualization witness: the three left/right factor
/// lanes plus the two wire passengers, as native small scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
pub struct SpartanProductRow {
    #[opening(LeftInstructionInput)]
    pub left_instruction_input: LeftInstructionInput,
    #[opening(RightInstructionInput)]
    pub right_instruction_input: RightInstructionInput,
    #[opening(InstructionFlags(InstructionFlags::IsNoop))]
    pub is_noop: InstructionFlag,
    #[opening(OpFlags(CircuitFlags::WriteLookupOutputToRD))]
    pub write_lookup_output_to_rd: OpFlag,
    #[opening(LookupOutput)]
    pub lookup_output: LookupOutput,
    #[opening(InstructionFlags(InstructionFlags::Branch))]
    pub branch_flag: InstructionFlag,
    #[opening(NextIsNoop)]
    pub next_is_noop: NextIsNoop,
    #[opening(OpFlags(CircuitFlags::VirtualInstruction))]
    pub virtual_instruction: OpFlag,
    /// The lookup operands are not product-lane columns: they ride the same
    /// row extraction for a backend that builds stage 2's other tables from
    /// this pass ([`ProductRowObserver`]).
    #[opening(LeftLookupOperand)]
    pub left_lookup_operand: LeftLookupOperand,
    #[opening(RightLookupOperand)]
    pub right_lookup_operand: RightLookupOperand,
}

pub(crate) trait ProductRowObserver: Sync {
    /// A cycle before the trace's constant suffix, from the pass's worker threads.
    ///
    /// # Safety
    /// Each `cycle` at most once per observer, below the `start` later passed
    /// to [`suffix`](Self::suffix), and never concurrently with or after it.
    unsafe fn row(&self, cycle: usize, row: &SpartanProductRow);

    /// The row every cycle from `start` on repeats.
    ///
    /// # Safety
    /// At most once per observer, after every [`row`](Self::row) call has returned.
    unsafe fn suffix(&self, start: usize, row: &SpartanProductRow);
}

impl SpartanProductRow {
    // Two full-u64 lanes can exceed the small accumulator's Barrett window.
    // Keep the left fold on the wide accumulator.
    #[inline]
    fn factors<F: JoltField>(
        &self,
        #[cfg(feature = "field-inline")] field_row: Option<&FieldInlineSpartanRow<F>>,
        weights: &[F],
    ) -> [F; 2] {
        let mut left = F::Accumulator::default();
        left.fmadd_u64(weights[0], self.left_instruction_input.0);
        left.fmadd_u64(weights[1], self.lookup_output.0);
        left.fmadd_u64(weights[2], u64::from(PRODUCT_HALT_LANE_LEFT_FACTOR));
        let mut right = <F as WithAccumulator>::SignedProductAccumulator::default();
        right.fmadd_i128(weights[0], self.right_instruction_input.0);
        right.fmadd_u64(weights[1], u64::from(self.branch_flag.0));
        right.fmadd_i64(weights[2], self.noop_step());
        let factors = [left.reduce(), right.reduce()];
        #[cfg(feature = "field-inline")]
        if let Some(field_row) = field_row {
            #[expect(clippy::expect_used, reason = "the composed weights span DOMAIN nodes")]
            let (field_left, field_right) = composed_remainder_factor_contributions(
                weights,
                SPARTAN_PRODUCT_BASE_LANES,
                &FieldProductLaneFactors {
                    rs1_value: field_row.rs1_value,
                    rs2_value: field_row.rs2_value,
                    rd_value: field_row.rd_value,
                },
            )
            .expect("composed product weights cover the field-inline lanes");
            return [factors[0] + field_left, factors[1] + field_right];
        }
        factors
    }

    /// Lane 3's right factor, `NextIsNoop − IsNoop`.
    #[inline]
    pub(crate) fn noop_step(&self) -> i64 {
        i64::from(self.next_is_noop.0) - i64::from(self.is_noop.0)
    }
}

fn extension_positions() -> impl Iterator<Item = usize> {
    (0..BASE_START).chain(BASE_START + DOMAIN..EXTENDED_SIZE)
}

fn extension_coefficients() -> [[i64; DOMAIN]; EXTENSION_SIZE] {
    let mut out = [[0i64; DOMAIN]; EXTENSION_SIZE];
    for (position, coefficients) in extension_positions().zip(out.iter_mut()) {
        let node = EXTENDED_START + position as i64;
        for (i, coefficient) in coefficients.iter_mut().enumerate() {
            let mut numerator: i128 = 1;
            let mut denominator: i128 = 1;
            for j in 0..DOMAIN {
                if j == i {
                    continue;
                }
                numerator *= i128::from(node - (DOMAIN_START + j as i64));
                denominator *= i128::from(i as i64 - j as i64);
            }
            debug_assert_eq!(numerator % denominator, 0);
            *coefficient = (numerator / denominator) as i64;
        }
    }
    out
}

/// `left(node) · right(node)` outside the base domain, as exact integers:
/// `|left| < 2^74` (two u64 lanes and lane 3's constant, times composed coefficients ≤ 2^7),
/// `|right| < 2^137` (the i128 lane), product `< 2^211` — inside `S256`. For cycles
/// without field-inline activity: the field-inline lanes' factors are all zero there,
/// so the three rv64 coefficient slots below are the whole composed sum; active
/// field-inline cycles route through [`field_extension_products`]. `coefficients` is
/// [`extension_coefficients`], hoisted out of the per-cycle loop (its integer Lagrange
/// build is not free at `2^23` calls).
fn extension_products(
    row: &SpartanProductRow,
    coefficients: &[[i64; DOMAIN]; EXTENSION_SIZE],
) -> [S256; EXTENSION_SIZE] {
    let mut out = [S256::zero(); EXTENSION_SIZE];
    let left_lanes = [
        i128::from(row.left_instruction_input.0),
        i128::from(row.lookup_output.0),
        i128::from(PRODUCT_HALT_LANE_LEFT_FACTOR),
    ];
    let right_wide = S192::from_i128(row.right_instruction_input.0);
    let right_flags = [i64::from(row.branch_flag.0), row.noop_step()];
    for (slot, coefficients) in out.iter_mut().zip(coefficients) {
        let mut left: i128 = 0;
        for (lane, &c) in left_lanes.iter().zip(coefficients) {
            left += i128::from(c) * lane;
        }
        let mut right = S192::from_i64(coefficients[0]).mul_trunc::<3, 3>(&right_wide);
        right +=
            S192::from_i64(coefficients[1] * right_flags[0] + coefficients[2] * right_flags[1]);
        *slot = S128::from_i128(left).mul_trunc::<3, 4>(&right);
    }
    out
}
/// The field twin of [`extension_products`] for active field-inline cycles: the composed
/// left/right factor forms with the field-inline lane contributions from the pinned
/// jolt-claims composed-lane helper (the same fold the verifier's composed checks
/// perform).
#[cfg(feature = "field-inline")]
fn field_extension_products<F: JoltField>(
    row: &SpartanProductRow,
    field_row: &FieldInlineSpartanRow<F>,
    coefficients: &[[F; DOMAIN]; EXTENSION_SIZE],
) -> [F; EXTENSION_SIZE] {
    let factors = FieldProductLaneFactors {
        rs1_value: field_row.rs1_value,
        rs2_value: field_row.rs2_value,
        rd_value: field_row.rd_value,
    };
    let left_lanes = [
        F::from_u64(row.left_instruction_input.0),
        F::from_u64(row.lookup_output.0),
        F::from_u64(u64::from(PRODUCT_HALT_LANE_LEFT_FACTOR)),
    ];
    let right_lanes = [
        F::from_i128(row.right_instruction_input.0),
        F::from_bool(row.branch_flag.0),
        F::from_i64(row.noop_step()),
    ];
    let mut out = [F::zero(); EXTENSION_SIZE];
    for (slot, weights) in out.iter_mut().zip(coefficients) {
        let mut left = F::zero();
        let mut right = F::zero();
        for ((&weight, &left_lane), &right_lane) in
            weights.iter().zip(&left_lanes).zip(&right_lanes)
        {
            left += weight * left_lane;
            right += weight * right_lane;
        }
        #[expect(clippy::expect_used, reason = "the composed weights span DOMAIN nodes")]
        let (field_left, field_right) =
            composed_remainder_factor_contributions(weights, SPARTAN_PRODUCT_BASE_LANES, &factors)
                .expect("composed product weights cover the field-inline lanes");
        *slot = (left + field_left) * (right + field_right);
    }
    out
}

#[cfg(feature = "field-inline")]
fn extension_coefficient_fields<F: JoltField>() -> [[F; DOMAIN]; EXTENSION_SIZE] {
    extension_coefficients().map(|coefficients| coefficients.map(F::from_i64))
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct SpartanProductCarry<F: JoltField> {
    log_t: usize,
    prefix_cycles: usize,
    tau_low: Vec<F>,
    rows: BundleStore<SpartanProductRow>,
    #[cfg(feature = "field-inline")]
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    extension_values: Vec<F>,
}

/// The weighted sums the uni-skip extension nodes are formed from: `LI·RI`,
/// `LO·RI` and `RI` over all rows, and per `(BR, NS)` group — index
/// `3·BR + NS + 1` — the summed weight, `LI` and `LO`.
#[cfg(all(feature = "metal", target_os = "macos", not(feature = "field-inline")))]
pub(crate) struct ProductUniskipSums<F> {
    pub(crate) left_input_right_input: F,
    pub(crate) lookup_output_right_input: F,
    pub(crate) right_input: F,
    pub(crate) groups: [(F, F, F); 6],
}

#[cfg(all(feature = "metal", target_os = "macos", not(feature = "field-inline")))]
impl<F: JoltField> ProductUniskipSums<F> {
    fn extension_values(
        &self,
        coefficients: &[[i64; DOMAIN]; EXTENSION_SIZE],
    ) -> [F; EXTENSION_SIZE] {
        let halt = F::from_u64(u64::from(PRODUCT_HALT_LANE_LEFT_FACTOR));
        let Self {
            left_input_right_input,
            lookup_output_right_input,
            right_input,
            groups,
        } = *self;
        coefficients.map(|c| {
            let c = c.map(F::from_i64);
            let mut value = c[0]
                * (c[0] * left_input_right_input
                    + c[1] * lookup_output_right_input
                    + c[2] * halt * right_input);
            for (index, (weight, left_input, lookup_output)) in groups.into_iter().enumerate() {
                let branch = F::from_u64((index / 3) as u64);
                let noop_step = F::from_i64((index % 3) as i64 - 1);
                value += (c[1] * branch + c[2] * noop_step)
                    * (c[0] * left_input + c[1] * lookup_output + c[2] * halt * weight);
            }
            value
        })
    }
}

fn extension_t1_values<F: JoltField>(
    rows: &BundleAccess<'_, SpartanProductRow>,
    prefix_cycles: usize,
    tau_low: &[F],
    #[cfg(feature = "field-inline")] field_rows: &[(usize, FieldInlineSpartanRow<F>)],
    observer: Option<&dyn ProductRowObserver>,
) -> Result<Vec<F>, WitnessError> {
    let split = tau_low.len() / 2;
    let (out_point, in_point) = tau_low.split_at(split);
    let e_out = EqPolynomial::<F>::evals(out_point, None);
    let e_in = EqPolynomial::<F>::evals(in_point, None);
    let in_len = e_in.len();
    let coefficients = extension_coefficients();
    #[cfg(feature = "field-inline")]
    let field_coefficients = extension_coefficient_fields::<F>();

    let block = |x_out: usize| -> Result<Vec<F>, WitnessError> {
        let mut accumulators: Vec<<F as WithAccumulator>::SignedProductAccumulator> =
            vec![Default::default(); EXTENSION_SIZE];
        #[cfg(feature = "field-inline")]
        let mut field_sums = vec![F::zero(); EXTENSION_SIZE];
        #[cfg(feature = "field-inline")]
        let mut field_cursor = FieldInlineRowCursor::seek(field_rows, x_out * in_len);
        for (x_in, &e) in e_in
            .iter()
            .take(prefix_cycles.saturating_sub(x_out * in_len))
            .enumerate()
        {
            let t = x_out * in_len + x_in;
            let row = rows.row(t)?;
            if let Some(observer) = observer {
                // SAFETY: `try_par_sum_vecs` runs each `x_out` once and the
                // observer has no other pass (`prepare_observed`'s contract), so
                // `t` is fresh; `t < prefix_cycles`, and `suffix` runs after the
                // pass joins.
                unsafe { observer.row(t, &row) };
            }
            #[cfg(feature = "field-inline")]
            if let Some(field_row) = field_cursor.advance(t) {
                let products = field_extension_products(&row, field_row, &field_coefficients);
                for (sum, product) in field_sums.iter_mut().zip(&products) {
                    *sum += e * *product;
                }
                continue;
            }
            let products = extension_products(&row, &coefficients);
            for (accumulator, product) in accumulators.iter_mut().zip(&products) {
                accumulator.fmadd_s256(e, product);
            }
        }
        #[cfg(feature = "field-inline")]
        return Ok(accumulators
            .into_iter()
            .zip(field_sums)
            .map(|(accumulator, field_sum)| e_out[x_out] * (accumulator.reduce() + field_sum))
            .collect());
        #[cfg(not(feature = "field-inline"))]
        Ok(accumulators
            .into_iter()
            .map(|accumulator| e_out[x_out] * accumulator.reduce())
            .collect())
    };
    let mut values = try_par_sum_vecs(prefix_cycles.div_ceil(in_len), EXTENSION_SIZE, block)?;
    if prefix_cycles < 1usize << tau_low.len() {
        let mass = EqPolynomial::suffix_sum(tau_low, prefix_cycles);
        let tail = rows.row(prefix_cycles)?;
        if let Some(observer) = observer {
            // SAFETY: once, after `try_par_sum_vecs` joined every `row` call.
            unsafe { observer.suffix(prefix_cycles, &tail) };
        }
        let products = extension_products(&tail, &coefficients);
        for (value, product) in values.iter_mut().zip(products) {
            let mut accumulator = <F as WithAccumulator>::SignedProductAccumulator::default();
            accumulator.fmadd_s256(mass, &product);
            *value += accumulator.reduce();
        }
    }
    Ok(values)
}

/// The stage-2 product uni-skip front. `prepare` runs on `τ_low` only;
/// `τ_high` arrives as the single late challenge of `first_round_poly`.
pub struct OptimizedProductUniskip;

impl OptimizedProductUniskip {
    #[cfg(test)]
    fn prepare_from_rows<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[F],
        rows: Vec<SpartanProductRow>,
        #[cfg(feature = "field-inline")] field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    ) -> Result<(), KernelError<F>> {
        if rows.len() != 1usize << log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan product row count disagrees with log_t",
            });
        }
        Self::prepare_from_store(
            session,
            log_t,
            tau_low,
            BundleStore::Retained(rows),
            #[cfg(feature = "field-inline")]
            field_rows,
            None,
        )
    }

    #[cfg(feature = "field-inline")]
    fn field_rows<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<Vec<(usize, FieldInlineSpartanRow<F>)>, KernelError<F>> {
        if let Some(carry) = session.take::<FieldSpartanCarry<F>>() {
            return Ok(carry.0);
        }
        Ok(witness
            .field_inline()
            .ok_or(KernelError::Witness(WitnessError::UnavailableView {
                label: "composed Spartan product field-inline oracle",
            }))?
            .field_inline_spartan_rows()?)
    }

    /// [`UniskipKernel::prepare`] from the pass's sums, for a backend that
    /// formed them over the whole cycle domain itself.
    #[cfg(all(feature = "metal", target_os = "macos", not(feature = "field-inline")))]
    pub(crate) fn prepare_from_sums<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[F],
        witness: &dyn JoltWitnessPlane<F>,
        sums: &ProductUniskipSums<F>,
    ) -> Result<(), KernelError<F>> {
        if tau_low.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan product tau_low must carry log_t challenges",
            });
        }
        let rows = BundleStore::resolve(witness, 1usize << log_t)?;
        let prefix_cycles = rows.access().constant_suffix_start(1 << log_t)?;
        session.park(SpartanProductCarry {
            log_t,
            prefix_cycles,
            tau_low: tau_low.to_vec(),
            rows,
            extension_values: sums.extension_values(&extension_coefficients()).to_vec(),
        });
        Ok(())
    }

    /// # Safety
    /// `observer` is passed to no other `prepare_observed` call.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) unsafe fn prepare_observed<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[F],
        witness: &dyn JoltWitnessPlane<F>,
        observer: &dyn ProductRowObserver,
    ) -> Result<(), KernelError<F>> {
        let _span = tracing::info_span!("SpartanProductUniskip::prepare").entered();
        let rows = BundleStore::resolve(witness, 1usize << log_t)?;
        #[cfg(feature = "field-inline")]
        let field_rows = Self::field_rows(session, witness)?;
        Self::prepare_from_store(
            session,
            log_t,
            tau_low,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            Some(observer),
        )
    }

    fn prepare_from_store<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[F],
        rows: BundleStore<SpartanProductRow>,
        #[cfg(feature = "field-inline")] field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
        observer: Option<&dyn ProductRowObserver>,
    ) -> Result<(), KernelError<F>> {
        if tau_low.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan product tau_low must carry log_t challenges",
            });
        }
        #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
        let mut prefix_cycles = rows.access().constant_suffix_start(1 << log_t)?;
        #[cfg(feature = "field-inline")]
        if let Some((cycle, _)) = field_rows.last() {
            prefix_cycles = prefix_cycles.max(cycle.saturating_add(1)).min(1 << log_t);
        }
        let extension_values = extension_t1_values(
            &rows.access(),
            prefix_cycles,
            tau_low,
            #[cfg(feature = "field-inline")]
            &field_rows,
            observer,
        )?;
        session.park(SpartanProductCarry {
            log_t,
            prefix_cycles,
            tau_low: tau_low.to_vec(),
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            extension_values,
        });
        Ok(())
    }
}

impl<F: JoltField> UniskipKernel<F, ProductRemainder<F>, ProductUniskipUpstream<F>>
    for OptimizedProductUniskip
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[F],
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<(), KernelError<F>> {
        let rows = BundleStore::resolve(witness, 1usize << log_t)?;
        #[cfg(feature = "field-inline")]
        let field_rows = Self::field_rows(session, witness)?;
        Self::prepare_from_store(
            session,
            log_t,
            tau_low,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            None,
        )
    }

    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        late_tau: &[F],
        upstream: &ProductUniskipUpstream<F>,
    ) -> Result<UnivariatePoly<F>, KernelError<F>> {
        let &[tau_high] = late_tau else {
            return Err(KernelError::InvariantViolation {
                reason:
                    "the product uni-skip first-round polynomial expects exactly one late challenge",
            });
        };
        let carry =
            session
                .state::<SpartanProductCarry<F>>()
                .ok_or(KernelError::InvariantViolation {
                    reason:
                        "the product uni-skip slot parked no carry for the first-round polynomial",
                })?;
        let kernel_values = centered_lagrange_evals::<F>(DOMAIN, tau_high)?;
        let kernel_coefficients = interpolate_to_coeffs(DOMAIN_START, &kernel_values);
        let mut t1_values = vec![F::zero(); EXTENDED_SIZE];
        for (position, value) in extension_positions().zip(&carry.extension_values) {
            t1_values[position] = *value;
        }
        // At a base node, the relation's Lagrange input claim selects the
        // corresponding lane's value from the stage-1 Spartan-outer openings;
        // lane 3's value also reads the claimed panic bit. The shared relation
        // keeps the composed lane order, including field-inline. Those openings
        // sit at `product_tau_low`'s point by construction in stage 2, so the
        // uni-skip round sum no longer cross-checks them against the witness:
        // the stage driver's final-claim self-check and the verifier do.
        for (lane, value) in t1_values
            .iter_mut()
            .skip(BASE_START)
            .take(DOMAIN)
            .enumerate()
        {
            let node = F::from_i64(DOMAIN_START + lane as i64);
            let relation = ProductUniskip::new(
                SpartanProductDimensions::new(carry.log_t),
                node,
                upstream.claimed_panic,
            );
            *value = relation.input_claim(&upstream.openings, &NoChallenges::default())?;
        }
        let t1_coefficients = interpolate_to_coeffs(EXTENDED_START, &t1_values);
        Ok(UnivariatePoly::new(poly_mul(
            &kernel_coefficients,
            &t1_coefficients,
        )))
    }
}

/// The stage-2 product remainder slot: reclaims the uni-skip carry and builds
/// the linear-time round kernel.
pub struct OptimizedProductRemainder;

impl OptimizedProductRemainder {
    /// Peak bytes of the remainder over `prefix_cycles` cycles before the
    /// trace's constant suffix, or `None` past `usize::MAX`: `left` and
    /// `right` at their allocated entries each, `prefix_cycles` rounded up to
    /// even, which binding never grows, plus a `prefix_cycles + 1`-entry
    /// allowance that bounds any binding shrink copy. Not counted: the row
    /// store, a handle on the witness's rows when it has one; the split-eq
    /// tables; the opening walk's eq factors and per-block sums; the
    /// field-inline rows.
    pub fn peak_bytes<F: JoltField>(prefix_cycles: usize) -> Option<usize> {
        let len = prefix_cycles.div_ceil(2).checked_mul(2)?;
        let transient = prefix_cycles.checked_add(1)?;
        len.checked_mul(2)?
            .checked_add(transient)?
            .checked_mul(size_of::<F>())
    }
}

fn take_carry<F: JoltField>(
    session: &mut ProofSession,
) -> Result<SpartanProductCarry<F>, KernelError<F>> {
    session
        .take::<SpartanProductCarry<F>>()
        .ok_or(KernelError::InvariantViolation {
            reason: "the product uni-skip slot parked no carry for the remainder member",
        })
}

fn rows_unavailable<F: JoltField>(_: WitnessError) -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource {
        kind: "Spartan product trace rows",
    }
}

impl<F: JoltField> PrepareKernel<F, ProductRemainder<F>> for OptimizedProductRemainder {
    fn prepare(
        &self,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, ProductRemainder<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = ProductRemainder<F>>>, KernelError<F>> {
        let carry = take_carry(session)?;
        let mut kernel = ProductRemainderKernel::prepare(carry, &inputs)?;
        kernel.share_openings(session);
        Ok(Box::new(kernel))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
type PreparedProductRemainder<F> =
    Result<Box<dyn SumcheckKernel<F, Relation = ProductRemainder<F>>>, KernelError<F>>;

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OptimizedProductRemainder {
    pub(crate) fn prepare_tables_later<F: JoltField>(
        session: &mut ProofSession,
        inputs: &ProverInputs<'_, F, ProductRemainder<F>>,
    ) -> Result<impl FnOnce() -> PreparedProductRemainder<F> + Send + 'static, KernelError<F>> {
        let mut kernel = ProductRemainderKernel::unfilled(take_carry(session)?, inputs)?;
        kernel.share_openings(session);
        Ok(move || {
            kernel.fill_eager_tables()?;
            Ok(Box::new(kernel) as Box<_>)
        })
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct OffloadedProductRemainder<F: JoltField>(ProductRemainderKernel<F>);

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> OffloadedProductRemainder<F> {
    pub(crate) fn unfilled(
        session: &mut ProofSession,
        inputs: &ProverInputs<'_, F, ProductRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        let mut kernel = ProductRemainderKernel::unfilled(take_carry(session)?, inputs)?;
        kernel.share_openings(session);
        Ok(Self(kernel))
    }

    pub(crate) fn cycles(&self) -> usize {
        1 << self.0.challenges.total()
    }

    pub(crate) fn weights(&self) -> (&[F], &[F]) {
        (
            self.0.split_eq.e_in_current(),
            self.0.split_eq.e_out_current(),
        )
    }

    pub(crate) fn fill(&mut self, left: &mut [F], right: &mut [F]) -> Result<(), KernelError<F>> {
        let stored_cycles = self.0.stored_cycles();
        if left.len() != self.cycles() || right.len() != left.len() {
            return Err(KernelError::InvariantViolation {
                reason: "offloaded product tables disagree with the cycle domain",
            });
        }
        let (left_prefix, left_suffix) = left.split_at_mut(stored_cycles);
        let (right_prefix, right_suffix) = right.split_at_mut(stored_cycles);
        let (endpoints, [left_tail, right_tail]) =
            self.0.fill_factor_tables(left_prefix, right_prefix)?;
        left_suffix.fill(left_tail);
        right_suffix.fill(right_tail);
        self.0.tables = ProductTables::Offloaded;
        self.0.pending_endpoints = Some(endpoints);
        Ok(())
    }

    pub(crate) fn lane_weights(&self) -> Result<[F; 4], KernelError<F>> {
        let &[first, second, third] = self.0.lagrange_weights.as_slice() else {
            return Err(KernelError::InvariantViolation {
                reason: "the product remainder expects three lane weights",
            });
        };
        Ok([
            first,
            second,
            third,
            third.mul_u64(u64::from(PRODUCT_HALT_LANE_LEFT_FACTOR)),
        ])
    }

    pub(crate) fn cycle_point(&self) -> Vec<F> {
        self.0.challenges.as_slice().iter().rev().copied().collect()
    }

    pub(crate) fn provide_openings(&self, point: Vec<F>, values: Stage2OpeningValues<F>) {
        if let Some(shared) = &self.0.shared_openings {
            shared.provide(point, values);
        }
    }

    pub(crate) fn offload_tables(&mut self) {
        self.0.tables = ProductTables::Offloaded;
        self.0.pending_endpoints = None;
    }

    pub(crate) fn has_first_message(&self) -> bool {
        self.0.pending_endpoints.is_some()
    }

    pub(crate) fn into_host(
        mut self,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = ProductRemainder<F>>>, KernelError<F>> {
        self.0.fill_eager_tables()?;
        Ok(Box::new(self.0))
    }

    pub(crate) fn first_message(
        &mut self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let (q_zero, q_infinity) =
            self.0
                .pending_endpoints
                .take()
                .ok_or(SumcheckError::MissingEvaluationSource {
                    kind: "Spartan product round-0 endpoints",
                })?;
        self.0
            .split_eq
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic_non_vanishing(
                q_zero,
                q_infinity,
                previous_claim,
                round,
                "offloaded Spartan product round with a vanishing eq factor",
            )
    }

    pub(crate) fn bind_offloaded(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.0.challenges.bound();
        self.0
            .split_eq
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.0.challenges.push(challenge);
        Ok(())
    }

    pub(crate) fn message(
        &self,
        q_evals: &[F],
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.0
            .split_eq
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom_non_vanishing(
                q_evals,
                previous_claim,
                round,
                "offloaded Spartan product round with a vanishing eq factor",
            )
    }

    pub(crate) fn restore_dense(&mut self, left: Vec<F>, right: Vec<F>) {
        let table = |values| PrefixColumn {
            values,
            tail: [F::zero(); 2],
        };
        self.0.tables = ProductTables::Dense {
            left: table(left),
            right: table(right),
        };
    }

    pub(crate) fn host(&mut self) -> &mut impl SumcheckKernel<F, Relation = ProductRemainder<F>> {
        &mut self.0
    }

    pub(crate) fn host_ref(&self) -> &impl SumcheckKernel<F, Relation = ProductRemainder<F>> {
        &self.0
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum ProductTables<F: JoltField> {
    Streamed {
        dense_round: usize,
    },
    Dense {
        left: PrefixColumn<F>,
        right: PrefixColumn<F>,
    },
    /// A backend holds the dense tables ([`OffloadedProductRemainder`]).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Offloaded,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ProductRemainderKernel<F: JoltField> {
    tables: ProductTables<F>,
    prefix_cycles: usize,
    purged: bool,
    split_eq: GruenSplitEqPolynomial<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pending_endpoints: Option<(F, F)>,
    challenges: RoundChallenges<F>,
    rows: BundleStore<SpartanProductRow>,
    /// The opening walk shared with the batch's instruction claim reduction.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    shared_openings: Option<Arc<Stage2Openings<F>>>,
    #[cfg(feature = "field-inline")]
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    lagrange_weights: Vec<F>,
}
type FilledFactorTables<F> = ((F, F), [F; 2]);

impl<F: JoltField> ProductRemainderKernel<F> {
    fn share_openings(&mut self, session: &mut ProofSession) {
        self.shared_openings =
            Stage2Openings::shared(session, &self.rows, 1usize << self.challenges.total());
    }

    fn unfilled(
        carry: SpartanProductCarry<F>,
        inputs: &ProverInputs<'_, F, ProductRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        let SpartanProductCarry {
            log_t,
            prefix_cycles,
            tau_low,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            ..
        } = carry;
        let rounds = inputs.relation.rounds();
        if rounds != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "product remainder rounds disagree with the uni-skip carry's log_t",
            });
        }
        let uniskip_challenge = inputs.relation.uniskip_challenge();
        let tau_high = inputs.relation.tau_high();
        let weights = centered_lagrange_evals::<F>(DOMAIN, uniskip_challenge)?;
        let scale = centered_lagrange_kernel::<F>(DOMAIN, tau_high, uniskip_challenge)?;
        let split_eq = GruenSplitEqPolynomial::new_with_scaling(
            &tau_low,
            BindingOrder::LowToHigh,
            Some(scale),
        );

        Ok(Self {
            tables: ProductTables::Streamed {
                dense_round: rounds,
            },
            prefix_cycles,
            purged: false,
            split_eq,
            pending_endpoints: None,
            challenges: RoundChallenges::new(rounds),
            rows,
            shared_openings: None,
            #[cfg(feature = "field-inline")]
            field_rows,
            lagrange_weights: weights,
        })
    }

    /// The `[left, right]` factors on the rows' constant suffix; zero, and
    /// never read, when the trace fills its cycle domain.
    fn suffix_factors(&self) -> Result<[F; 2], WitnessError> {
        if self.prefix_cycles < 1 << self.challenges.total() {
            Ok(self.rows.access().row(self.prefix_cycles)?.factors(
                #[cfg(feature = "field-inline")]
                None,
                &self.lagrange_weights,
            ))
        } else {
            Ok([F::zero(); 2])
        }
    }

    /// The prefix cycles the dense tables store: the odd boundary pair stays
    /// explicit, its second row being a tail representative.
    fn stored_cycles(&self) -> usize {
        self.prefix_cycles.div_ceil(2) * 2
    }

    fn fill_eager_tables(&mut self) -> Result<(), KernelError<F>> {
        let stored_cycles = self.stored_cycles();
        let mut left: Vec<F> = unsafe_allocate_zero_vec(stored_cycles);
        let mut right: Vec<F> = unsafe_allocate_zero_vec(stored_cycles);
        let (endpoints, [left_tail, right_tail]) =
            self.fill_factor_tables(&mut left, &mut right)?;
        self.tables = ProductTables::Dense {
            left: PrefixColumn {
                values: left,
                tail: [left_tail; 2],
            },
            right: PrefixColumn {
                values: right,
                tail: [right_tail; 2],
            },
        };
        self.pending_endpoints = Some(endpoints);
        Ok(())
    }

    /// Writes the factors of the stored prefix cycles into `left` and
    /// `right`, [`Self::stored_cycles`] long each, and returns round 0's
    /// endpoints with the constant suffix's factors.
    fn fill_factor_tables(
        &self,
        left: &mut [F],
        right: &mut [F],
    ) -> Result<FilledFactorTables<F>, KernelError<F>> {
        let rows = &self.rows;
        let split_eq = &self.split_eq;
        let stored_cycles = self.stored_cycles();
        let e_out = split_eq.e_out_current();
        let e_in = split_eq.e_in_current();
        let in_len = e_in.len();
        let width = 2 * in_len;
        let access = rows.access();
        let weights_ref = &self.lagrange_weights;
        let [left_tail, right_tail] = self.suffix_factors()?;
        #[cfg(feature = "field-inline")]
        let field_rows_ref: &[(usize, FieldInlineSpartanRow<F>)] = &self.field_rows;
        let block = |x_out: usize,
                     left_chunk: &mut [F],
                     right_chunk: &mut [F]|
         -> Result<(F, F), WitnessError> {
            let mut inner_zero = F::zero();
            let mut inner_infinity = F::zero();
            #[cfg(feature = "field-inline")]
            let mut field_cursor = FieldInlineRowCursor::seek(field_rows_ref, 2 * x_out * in_len);
            for (x_in, &e) in e_in.iter().take(left_chunk.len() / 2).enumerate() {
                let pair = x_out * in_len + x_in;
                let [left_low, right_low] = access.row(2 * pair)?.factors(
                    #[cfg(feature = "field-inline")]
                    field_cursor.advance(2 * pair),
                    weights_ref,
                );
                let [left_high, right_high] = access.row(2 * pair + 1)?.factors(
                    #[cfg(feature = "field-inline")]
                    field_cursor.advance(2 * pair + 1),
                    weights_ref,
                );
                left_chunk[2 * x_in] = left_low;
                left_chunk[2 * x_in + 1] = left_high;
                right_chunk[2 * x_in] = right_low;
                right_chunk[2 * x_in + 1] = right_high;
                inner_zero += e * (left_low * right_low);
                inner_infinity += e * ((left_high - left_low) * (right_high - right_low));
            }
            Ok((e_out[x_out] * inner_zero, e_out[x_out] * inner_infinity))
        };
        let add = |left: (F, F), right: (F, F)| (left.0 + right.0, left.1 + right.1);

        #[cfg(feature = "parallel")]
        let endpoints = left
            .par_chunks_mut(width)
            .zip(right.par_chunks_mut(width))
            .enumerate()
            .map(|(x_out, (left_chunk, right_chunk))| block(x_out, left_chunk, right_chunk))
            .try_reduce(
                || (F::zero(), F::zero()),
                |left, right| Ok(add(left, right)),
            )?;
        #[cfg(not(feature = "parallel"))]
        let endpoints = {
            let mut folded = (F::zero(), F::zero());
            for (x_out, (left_chunk, right_chunk)) in left
                .chunks_mut(width)
                .zip(right.chunks_mut(width))
                .enumerate()
            {
                folded = add(folded, block(x_out, left_chunk, right_chunk)?);
            }
            folded
        };

        let endpoints = (
            endpoints.0 + split_eq.suffix_weight(stored_cycles / 2) * left_tail * right_tail,
            endpoints.1,
        );
        Ok((endpoints, [left_tail, right_tail]))
    }

    fn prepare(
        carry: SpartanProductCarry<F>,
        inputs: &ProverInputs<'_, F, ProductRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        let mut kernel = Self::unfilled(carry, inputs)?;
        kernel.fill_eager_tables()?;
        Ok(kernel)
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.challenges.bound();
        let gruen_round = self
            .split_eq
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?;
        if let ProductTables::Dense { left, right } = &mut self.tables {
            left.bind_pair(right, challenge, self.challenges.total(), &mut self.purged);
        }
        gruen_round.bind(challenge);
        self.challenges.push(challenge);
        self.pending_endpoints = None;
        Ok(())
    }

    fn cached_openings(&self, point: &[F]) -> Option<Vec<F>> {
        let values = self.shared_openings.as_ref()?.at(point)?;
        Some(vec![
            values.left_instruction_input,
            values.right_instruction_input,
            values.is_noop,
            values.write_lookup_output_to_rd,
            values.lookup_output,
            values.branch_flag,
            values.next_is_noop,
            values.virtual_instruction,
        ])
    }

    fn claimed_inputs(&self, weights: &PrefixCycleWeights<F>) -> Result<Vec<F>, WitnessError> {
        let access = self.rows.access();

        let blocks = weights.blocks();
        let block = |index: usize| -> Result<Vec<F>, WitnessError> {
            let block = weights.block(index);
            let mut words: [<F as WithAccumulator>::SignedProductAccumulator; 3] =
                [Default::default(), Default::default(), Default::default()];
            let mut flags: [<F as WithAccumulator>::SmallScalarAccumulator; 5] = Default::default();
            for (t, &weight) in (block.start..).zip(block.inner) {
                let row = access.row(t)?;
                if row.left_instruction_input.0 != 0 {
                    words[0].fmadd_u64(weight, row.left_instruction_input.0);
                }
                if row.right_instruction_input.0 != 0 {
                    words[1].fmadd_i128(weight, row.right_instruction_input.0);
                }
                if row.lookup_output.0 != 0 {
                    words[2].fmadd_u64(weight, row.lookup_output.0);
                }
                for (flag, set) in flags.iter_mut().zip([
                    row.is_noop.0,
                    row.write_lookup_output_to_rd.0,
                    row.branch_flag.0,
                    row.next_is_noop.0,
                    row.virtual_instruction.0,
                ]) {
                    if set {
                        flag.fmadd_u64(weight, 1);
                    }
                }
            }
            let [left_input, right_input, lookup_output] = words;
            let [is_noop, write_lookup, branch, next_is_noop, virtual_instruction] = flags;
            let mut values = vec![
                left_input.reduce(),
                right_input.reduce(),
                is_noop.reduce(),
                write_lookup.reduce(),
                lookup_output.reduce(),
                branch.reduce(),
                next_is_noop.reduce(),
                virtual_instruction.reduce(),
            ];
            block.scale(&mut values);
            Ok(values)
        };
        try_par_sum_vecs(blocks, 8, block)
    }

    /// The three field-inline factor opening values at the bound cycle point
    /// (`selected_product_remainder_output_openings` order: rs1, rs2, rd) — one
    /// eq-weighted walk over the sparse field-inline rows.
    #[cfg(feature = "field-inline")]
    fn field_claimed_inputs(&self, weights: &PrefixCycleWeights<F>) -> [F; 3] {
        map_reduce_chunks(
            self.field_rows.len(),
            1 << 12,
            |range| {
                let mut values = [F::zero(); 3];
                for (cycle, row) in &self.field_rows[range] {
                    let weight = weights.evaluate(*cycle);
                    values[0] += weight * row.rs1_value;
                    values[1] += weight * row.rs2_value;
                    values[2] += weight * row.rd_value;
                }
                values
            },
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
            || [F::zero(); 3],
        )
    }
}

impl<F: JoltField> ProductRemainderKernel<F> {
    fn advance(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
        #[cfg(not(feature = "field-inline"))] scanner: Option<&dyn ProductScanner<F>>,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        if let ProductTables::Streamed { dense_round } = self.tables {
            if self.challenges.bound() == dense_round {
                self.pending_endpoints = Some(self.fill_tables().map_err(rows_unavailable)?);
            }
            #[cfg(not(feature = "field-inline"))]
            if let Some(scanner) = scanner {
                let eq = &self.split_eq;
                let gruen = eq.round().ok_or_else(|| eq_round_error(round))?;
                let need_one = gruen.linear_evals().1.is_zero();
                let pairs = eq.e_in_current_len() * eq.e_out_current_len();
                match scanner.round(bind, pairs, need_one)? {
                    SpartanRound::Endpoints {
                        zero,
                        infinity,
                        one,
                    } => {
                        return gruen.checked_scanned_cubic(
                            zero,
                            infinity,
                            one,
                            previous_claim,
                            round,
                            "product scanner must return q(1) exactly for a singular hint",
                        );
                    }
                    SpartanRound::Dense(values) => {
                        let [left, right] = PrefixColumn::scanned(values, eq)?;
                        self.tables = ProductTables::Dense { left, right };
                    }
                }
            }
        }
        match &self.tables {
            ProductTables::Streamed { .. } => Ok(self.streamed_round(round, previous_claim)?),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ProductTables::Offloaded => Err(SumcheckError::MissingEvaluationSource {
                kind: "Spartan product tables held by a backend",
            }
            .into()),
            ProductTables::Dense { left, right } => {
                let gruen_round = self.split_eq.round().ok_or_else(|| eq_round_error(round))?;
                let (q_zero, q_infinity) = self
                    .pending_endpoints
                    .take()
                    .unwrap_or_else(|| left.product_endpoints(right, &self.split_eq));
                Ok(
                    gruen_round.checked_cubic(q_zero, q_infinity, previous_claim, round, || {
                        left.product_at_one(right, &self.split_eq)
                    })?,
                )
            }
        }
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for ProductRemainderKernel<F> {
    fn num_rounds(&self) -> usize {
        self.challenges.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.advance(
            bind,
            round,
            previous_claim,
            #[cfg(not(feature = "field-inline"))]
            None,
        )
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        Ok(self.bind(bind)?)
    }
}

impl<F: JoltField> SumcheckKernel<F> for ProductRemainderKernel<F> {
    type Relation = ProductRemainder<F>;

    #[cfg_attr(
        not(feature = "field-inline"),
        expect(
            clippy::useless_conversion,
            reason = "field-inline selects composed claims and opening ids"
        )
    )]
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let point: Vec<F> = self.challenges.as_slice().iter().rev().copied().collect();
        let weights = LazyCell::new(|| PrefixCycleWeights::new(&point, self.prefix_cycles));
        let values = match self.cached_openings(&point) {
            Some(openings) => openings,
            None => self.claimed_inputs(&weights).map_err(|_| {
                SumcheckKernelError::InvariantViolation {
                    reason: "product opening walk re-extraction failed after the rounds",
                }
            })?,
        };
        let ids = [
            left_instruction_input_product(),
            right_instruction_input_product(),
            is_noop_product(),
            write_lookup_output_to_rd_product(),
            lookup_output_product(),
            branch_flag_product(),
            next_is_noop_product(),
            virtual_instruction_product(),
        ];
        let claims: BTreeMap<OpeningIdOf<F, Self::Relation>, F> =
            ids.into_iter().map(Into::into).zip(values).collect();
        #[cfg(feature = "field-inline")]
        let claims: BTreeMap<_, _> = claims
            .into_iter()
            .chain(
                selected_product_remainder_output_openings()
                    .into_iter()
                    .map(ComposedOpeningId::from)
                    .zip(self.field_claimed_inputs(&weights)),
            )
            .collect();
        SumcheckOutputClaims::<F, Self::Relation>::from_opening_values(|id| {
            claims.get(id).copied().or_else(|| inputs.resolve_input(id))
        })
        .map_err(SumcheckKernelError::from)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let ids = std::iter::once(SpartanProductVirtualizationPublic::TauKernel)
            .chain((0..DOMAIN).map(SpartanProductVirtualizationPublic::LagrangeWeight));
        for public_id in ids {
            let id = JoltDerivedId::from(public_id);
            let got = match public_id {
                SpartanProductVirtualizationPublic::TauKernel => self.split_eq.current_scalar(),
                SpartanProductVirtualizationPublic::LagrangeWeight(index) => {
                    self.lagrange_weights[index]
                }
                SpartanProductVirtualizationPublic::UniskipLagrangeWeight(_)
                | SpartanProductVirtualizationPublic::ClaimedPanic => continue,
            };
            pin_derived_term_if_derived(
                relation,
                id,
                input_points,
                output_points,
                challenges,
                got,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
#[cfg_attr(
    all(feature = "metal", target_os = "macos"),
    expect(clippy::panic, reason = "test module")
)]
mod tests {
    use crate::optimized::parity::ExceptionalEq;
    #[cfg(feature = "field-inline")]
    use jolt_claims::protocols::composed::{ComposedClaims, FieldProductUniskipInputs};
    #[cfg(feature = "field-inline")]
    use jolt_claims::protocols::field_inline::{
        FieldInlinePolynomialId, FieldInlineVirtualPolynomial,
    };
    use jolt_claims::protocols::jolt::geometry::spartan::SpartanProductDimensions;
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_claims::NoChallenges;
    use jolt_field::{CanonicalBytes, Fr, Ring};
    use jolt_verifier::stages::stage2::product_remainder::product_remainder_input_values_from_uniskip_output;
    use jolt_verifier::stages::stage2::product_uniskip::ProductUniskipInputClaims;
    use jolt_witness::testing::with_sample_backend;
    use jolt_witness::witnesses::ToField;
    #[cfg(feature = "field-inline")]
    use jolt_witness::FixedFieldInline;
    use jolt_witness::{BundleSource, JoltWitnessOracle};
    use jolt_witness::{FixedBackend, PolynomialEncoding, Shape, TraceBackend};

    use super::*;
    use crate::optimized::streaming::{prefix_end, DenseCap};
    use crate::reference::spartan_product::{ReferenceProductRemainder, SpartanProductKernel};
    use crate::ReferenceBackend;

    /// The eight product columns in the output claims' canonical order.
    const COLUMNS: [JoltVirtualPolynomial; 8] = [
        JoltVirtualPolynomial::LeftInstructionInput,
        JoltVirtualPolynomial::RightInstructionInput,
        JoltVirtualPolynomial::InstructionFlags(InstructionFlags::IsNoop),
        JoltVirtualPolynomial::OpFlags(CircuitFlags::WriteLookupOutputToRD),
        JoltVirtualPolynomial::LookupOutput,
        JoltVirtualPolynomial::InstructionFlags(InstructionFlags::Branch),
        JoltVirtualPolynomial::NextIsNoop,
        JoltVirtualPolynomial::OpFlags(CircuitFlags::VirtualInstruction),
    ];

    fn column_field_value(row: &SpartanProductRow, index: usize) -> Fr {
        match index {
            0 => row.left_instruction_input.to_field(),
            1 => row.right_instruction_input.to_field(),
            2 => row.is_noop.to_field(),
            3 => row.write_lookup_output_to_rd.to_field(),
            4 => row.lookup_output.to_field(),
            5 => row.branch_flag.to_field(),
            6 => row.next_is_noop.to_field(),
            7 => row.virtual_instruction.to_field(),
            _ => unreachable!("8 product columns"),
        }
    }

    fn synthetic_rows(log_t: usize, seed: u64) -> Vec<SpartanProductRow> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..1usize << log_t)
            .map(|_| {
                let bits = next();
                let signed = {
                    let value = next();
                    let magnitude = i128::from(value >> 1) << 60;
                    if value & 1 == 1 {
                        -magnitude
                    } else {
                        magnitude
                    }
                };
                SpartanProductRow {
                    left_instruction_input: LeftInstructionInput(next()),
                    right_instruction_input: RightInstructionInput(signed),
                    is_noop: InstructionFlag(bits & 1 == 1),
                    write_lookup_output_to_rd: OpFlag(bits & 2 == 2),
                    lookup_output: LookupOutput(next()),
                    branch_flag: InstructionFlag(bits & 4 == 4),
                    next_is_noop: NextIsNoop(bits & 8 == 8),
                    virtual_instruction: OpFlag(bits & 16 == 16),
                    left_lookup_operand: LeftLookupOperand(0),
                    right_lookup_operand: RightLookupOperand(0),
                }
            })
            .collect()
    }

    #[cfg(feature = "field-inline")]
    fn synthetic_field_rows(log_t: usize, seed: u64) -> Vec<(usize, FieldInlineSpartanRow<Fr>)> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let base = Fr::from_u64(state);
            base * base + base
        };
        (0..1usize << log_t)
            .filter(|cycle| cycle % 3 == 1 || log_t == 1)
            .map(|cycle| {
                (
                    cycle,
                    FieldInlineSpartanRow {
                        rs1_value: next(),
                        rs2_value: next(),
                        rd_value: next(),
                        ..FieldInlineSpartanRow::default()
                    },
                )
            })
            .collect()
    }

    fn fixed_backend_from_rows(
        log_t: usize,
        rows: &[SpartanProductRow],
        #[cfg(feature = "field-inline")] field_rows: &[(usize, FieldInlineSpartanRow<Fr>)],
    ) -> FixedBackend<Fr> {
        let mut backend = FixedBackend::new();
        for (index, variable) in COLUMNS.iter().enumerate() {
            let values: Vec<Fr> = rows
                .iter()
                .map(|row| column_field_value(row, index))
                .collect();
            backend
                .insert(
                    JoltPolynomialId::Virtual(*variable),
                    Shape::new(log_t, PolynomialEncoding::Dense),
                    values,
                )
                .unwrap();
        }
        #[cfg(feature = "field-inline")]
        {
            let mut field_inline = FixedFieldInline::default();
            for (id, value) in [
                (FieldInlineVirtualPolynomial::FieldRs1Value, 0usize),
                (FieldInlineVirtualPolynomial::FieldRs2Value, 1),
                (FieldInlineVirtualPolynomial::FieldRdValue, 2),
            ] {
                let mut table = vec![Fr::from_u64(0); 1 << log_t];
                for (cycle, row) in field_rows {
                    table[*cycle] = [row.rs1_value, row.rs2_value, row.rd_value][value];
                }
                field_inline
                    .insert(
                        FieldInlinePolynomialId::Virtual(id),
                        Shape::new(log_t, PolynomialEncoding::Dense),
                        table,
                    )
                    .unwrap();
            }
            backend.set_field_inline(field_inline);
        }
        backend
    }

    fn true_input_claim(
        rows: &[SpartanProductRow],
        #[cfg(feature = "field-inline")] field_rows: &[(usize, FieldInlineSpartanRow<Fr>)],
        tau_low: &[Fr],
        tau_high: Fr,
        r0: Fr,
    ) -> Fr {
        let eq = EqPolynomial::new(tau_low.to_vec()).evaluations();
        let weights = centered_lagrange_evals::<Fr>(DOMAIN, r0).unwrap();
        let scale = centered_lagrange_kernel::<Fr>(DOMAIN, tau_high, r0).unwrap();
        let mut total = Fr::from_u64(0);
        for (j, (row, &eq_value)) in rows.iter().zip(&eq).enumerate() {
            #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
            let mut left = weights[0] * column_field_value(row, 0)
                + weights[1] * column_field_value(row, 4)
                + weights[2] * Fr::from_u64(2);
            #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
            let mut right = weights[0] * column_field_value(row, 1)
                + weights[1] * column_field_value(row, 5)
                + weights[2] * (column_field_value(row, 6) - column_field_value(row, 2));
            #[cfg(feature = "field-inline")]
            if let Some((_, field_row)) = field_rows.iter().find(|(cycle, _)| *cycle == j) {
                let (field_left, field_right) = composed_remainder_factor_contributions(
                    &weights,
                    SPARTAN_PRODUCT_BASE_LANES,
                    &FieldProductLaneFactors {
                        rs1_value: field_row.rs1_value,
                        rs2_value: field_row.rs2_value,
                        rd_value: field_row.rd_value,
                    },
                )
                .unwrap();
                left += field_left;
                right += field_right;
            }
            #[cfg(not(feature = "field-inline"))]
            let _ = j;
            total += eq_value * left * right;
        }
        scale * total
    }

    /// Upstream lane inputs whose lane values are the brute-force lane sums at
    /// `tau_low`, with lane 3's value spread over nonzero `halt` and
    /// `halt_panic` openings, so that it is
    /// `(2 − Π)·halt + halt_panic` only under the claimed `Π`.
    fn uniskip_input_claims(
        rows: &[SpartanProductRow],
        #[cfg(feature = "field-inline")] field_rows: &[(usize, FieldInlineSpartanRow<Fr>)],
        tau_low: &[Fr],
        claimed_panic: bool,
    ) -> ProductUniskipUpstream<Fr> {
        let at = |lane| {
            let node = Fr::from_i64(DOMAIN_START + lane);
            true_input_claim(
                rows,
                #[cfg(feature = "field-inline")]
                field_rows,
                tau_low,
                node,
                node,
            )
        };
        let halt = Fr::from_u64(23);
        let halt_panic = at(2) - (Fr::from_u64(2) - Fr::from_bool(claimed_panic)) * halt;
        let inputs = ProductUniskipInputClaims {
            product: at(0),
            should_branch: at(1),
            halt,
            halt_panic,
        };
        #[cfg(feature = "field-inline")]
        let inputs = ComposedClaims {
            base: inputs,
            field_inline: FieldProductUniskipInputs {
                product: at(SPARTAN_PRODUCT_BASE_LANES as i64),
                inv_product: at(SPARTAN_PRODUCT_BASE_LANES as i64 + 1),
            },
        };
        ProductUniskipUpstream {
            openings: inputs,
            claimed_panic,
        }
    }

    struct ParityInputs {
        log_t: usize,
        seed: u64,
        rows: Vec<SpartanProductRow>,
        #[cfg(feature = "field-inline")]
        field_rows: Vec<(usize, FieldInlineSpartanRow<Fr>)>,
        tau_low: Vec<Fr>,
        tau_high: Fr,
        r0: Fr,
        depth: Option<usize>,
    }

    /// The streaming remainder under the cap its tables first fit at round
    /// `depth`.
    fn streamed_remainder<F: JoltField>(
        session: &mut ProofSession,
        inputs: &ProverInputs<'_, F, ProductRemainder<F>>,
        depth: usize,
    ) -> ProductRemainderKernel<F> {
        let cap = DenseCap {
            bytes: 2 * size_of::<F>(),
            per_rows: 1 << depth,
        };
        ProductRemainderKernel::prepare_streamed(take_carry(session).unwrap(), inputs, cap).unwrap()
    }

    fn parity_case(dummy_plane: &dyn JoltWitnessPlane<Fr>, log_t: usize, seed: u64) {
        parity_case_with_eq(dummy_plane, log_t, seed, None, false, None, None);
    }

    fn parity_case_with_eq(
        dummy_plane: &dyn JoltWitnessPlane<Fr>,
        log_t: usize,
        seed: u64,
        exceptional: Option<ExceptionalEq>,
        zero_scale: bool,
        prefix: Option<usize>,
        depth: Option<usize>,
    ) {
        let mut rows = synthetic_rows(log_t, seed);
        if let Some(prefix) = prefix {
            let tail = rows[rows.len() - 1];
            rows[prefix..].fill(tail);
        }
        #[cfg(feature = "field-inline")]
        let mut field_rows = synthetic_field_rows(log_t, seed ^ 0xF1E1D);
        #[cfg(feature = "field-inline")]
        if let Some(prefix) = prefix {
            // Odd seeds keep field rows past the integer suffix boundary.
            crate::optimized::testing::trim_field_rows(
                &mut field_rows,
                log_t,
                prefix,
                seed % 2 == 1,
            );
        }
        parity_run(
            dummy_plane,
            ParityInputs {
                depth,
                log_t,
                seed,
                rows,
                #[cfg(feature = "field-inline")]
                field_rows,
                tau_low: exceptional.map_or_else(
                    || {
                        (0..log_t)
                            .map(|i| Fr::from_u64(5 + seed + 11 * i as u64))
                            .collect()
                    },
                    |case| case.point(log_t, Fr::from_u64(1201 + seed)),
                ),
                tau_high: Fr::from_u64(if zero_scale { 0 } else { 6007 + seed }),
                r0: Fr::from_u64(if zero_scale { 1 } else { 31337 + seed }),
            },
        );
    }

    fn parity_run(dummy_plane: &dyn JoltWitnessPlane<Fr>, inputs: ParityInputs) {
        let ParityInputs {
            log_t,
            seed,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            tau_low,
            tau_high,
            r0,
            depth,
        } = inputs;
        let backend = fixed_backend_from_rows(
            log_t,
            &rows,
            #[cfg(feature = "field-inline")]
            &field_rows,
        );

        let mut reference_session = ProofSession::default();
        reference_session
            .park(SpartanProductKernel::<Fr>::prepare(log_t, &tau_low, &backend).unwrap());
        let mut optimized_session = ProofSession::default();
        OptimizedProductUniskip::prepare_from_rows(
            &mut optimized_session,
            log_t,
            &tau_low,
            rows.clone(),
            #[cfg(feature = "field-inline")]
            field_rows.clone(),
        )
        .unwrap();
        for claimed_panic in [false, true] {
            let upstream = uniskip_input_claims(
                &rows,
                #[cfg(feature = "field-inline")]
                &field_rows,
                &tau_low,
                claimed_panic,
            );
            let reference_uniskip = ReferenceBackend
                .first_round_poly(&mut reference_session, &[tau_high], &upstream)
                .unwrap();
            let optimized_uniskip = OptimizedProductUniskip
                .first_round_poly(&mut optimized_session, &[tau_high], &upstream)
                .unwrap();
            assert_eq!(
                optimized_uniskip, reference_uniskip,
                "product uni-skip first-round polynomial, log_t = {log_t}, Π = {claimed_panic}"
            );
        }

        let input_claim = true_input_claim(
            &rows,
            #[cfg(feature = "field-inline")]
            &field_rows,
            &tau_low,
            tau_high,
            r0,
        );
        let relation = ProductRemainder::new(
            SpartanProductDimensions::new(log_t),
            r0,
            tau_high,
            tau_low.clone(),
        );
        let claims = product_remainder_input_values_from_uniskip_output(input_claim);
        let points = SumcheckInputPoints::<Fr, ProductRemainder<Fr>>::default();
        let no_challenges = NoChallenges::<Fr>::default();

        let mut reference_kernel = ReferenceProductRemainder
            .prepare(
                &mut reference_session,
                dummy_plane,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &no_challenges,
                },
            )
            .unwrap();
        let inputs = ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &no_challenges,
        };
        let mut optimized_kernel = match depth {
            None => ProductRemainderKernel::prepare(
                take_carry(&mut optimized_session).unwrap(),
                &inputs,
            )
            .unwrap(),
            Some(depth) => streamed_remainder(&mut optimized_session, &inputs, depth),
        };

        let challenges: Vec<Fr> = (0..log_t)
            .map(|i| {
                if seed.is_multiple_of(2) && i < 2 {
                    Fr::from_u64(i as u64)
                } else {
                    Fr::from_u64(1201 + seed + 43 * i as u64)
                }
            })
            .collect();
        let mut bind = None;
        let mut previous = input_claim;
        for (round, &challenge) in challenges.iter().enumerate() {
            let reference_round = reference_kernel.prove_round(bind, round, previous).unwrap();
            let optimized_round = optimized_kernel.prove_round(bind, round, previous).unwrap();
            if let Some(depth) = depth {
                match &optimized_kernel.tables {
                    ProductTables::Dense { left, right } => {
                        assert!(round >= depth);
                        assert_eq!(left.values.len(), right.values.len());
                        if round == depth {
                            // The fill stops at the split-eq group that holds
                            // the last cycle before the constant suffix.
                            let pair = depth + 1;
                            let group = optimized_kernel.split_eq.e_in_current().len() << pair;
                            let end = prefix_end(optimized_kernel.prefix_cycles, group, 1 << log_t);
                            assert_eq!(left.values.len(), 2 * (end >> pair));
                        }
                    }
                    ProductTables::Streamed { .. } => assert!(round < depth),
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    ProductTables::Offloaded => panic!("the optimized kernel keeps its tables"),
                }
            }
            assert_eq!(
                optimized_round, reference_round,
                "product round {round} polynomial, log_t = {log_t}"
            );
            previous = reference_round.evaluate(challenge);
            bind = Some(challenge);
        }
        let last = *challenges.last().unwrap();
        reference_kernel.finish_rounds(last).unwrap();
        optimized_kernel.finish_rounds(last).unwrap();

        let reference_outputs = reference_kernel.output_claims(&claims).unwrap();
        let optimized_outputs = optimized_kernel.output_claims(&claims).unwrap();
        assert_eq!(
            optimized_outputs, reference_outputs,
            "product output claims, log_t = {log_t}"
        );

        let output_points = relation
            .derive_opening_points(&challenges, &points)
            .unwrap();
        reference_kernel
            .validate_derived_tables(&relation, &points, &output_points, &no_challenges)
            .unwrap();
        optimized_kernel
            .validate_derived_tables(&relation, &points, &output_points, &no_challenges)
            .unwrap();
    }

    #[test]
    fn remainder_matches_reference_at_exceptional_eq_and_zero_scaling() {
        with_sample_backend(|dummy| {
            for case in ExceptionalEq::ALL {
                parity_case_with_eq(dummy, 4, 379, Some(case), false, None, None);
            }
            parity_case_with_eq(dummy, 4, 379, None, true, None, None);
        });
    }

    #[test]
    fn constant_tails_match_reference_rounds_and_openings() {
        with_sample_backend(|dummy| {
            for prefix in [0, 1, 3, 7, 8, 9, 15, 16] {
                for seed in [379, 380] {
                    parity_case_with_eq(dummy, 4, seed, None, false, Some(prefix), None);
                    for case in ExceptionalEq::ALL {
                        parity_case_with_eq(dummy, 4, seed, Some(case), false, Some(prefix), None);
                    }
                }
                parity_case_with_eq(dummy, 4, 379, None, true, Some(prefix), None);
            }
        });
    }

    #[test]
    fn streamed_remainder_matches_reference_at_every_crossover() {
        with_sample_backend(|dummy| {
            for log_t in [1, 3, 6] {
                for depth in 0..=log_t {
                    parity_case_with_eq(dummy, log_t, 379, None, false, None, Some(depth));
                }
            }
            for depth in [0, 1, 3, 4] {
                for case in ExceptionalEq::ALL {
                    parity_case_with_eq(dummy, 4, 379, Some(case), false, None, Some(depth));
                }
                parity_case_with_eq(dummy, 4, 379, None, true, None, Some(depth));
                for prefix in [0, 1, 3, 4, 7, 8, 9, 16] {
                    for seed in [379, 380] {
                        parity_case_with_eq(dummy, 4, seed, None, false, Some(prefix), Some(depth));
                    }
                }
            }
            // Suffixes that start inside a split-eq group, on a group
            // boundary and in the last group, over prefixes of several
            // groups and tasks.
            for depth in [0, 2, 6] {
                for prefix in [37, 96, 250] {
                    parity_case_with_eq(dummy, 8, 380, None, false, Some(prefix), Some(depth));
                }
            }
            parity_case_with_eq(dummy, 13, 379, None, false, None, Some(12));
        });
    }

    #[test]
    fn synthetic_parity_with_reference_kernels() {
        with_sample_backend(|dummy| {
            for (log_t, seed) in [(1usize, 71u64), (2, 72), (3, 73), (4, 74)] {
                parity_case(dummy, log_t, seed);
            }
        });
    }

    fn heavy(value: Fr) -> bool {
        let mut bytes_le = [0u8; 32];
        value.to_bytes_le(&mut bytes_le);
        u64::from_le_bytes(bytes_le[24..].try_into().unwrap()) >= 0x2200_0000_0000_0000
    }

    /// Round-0 materialization at the small-scalar accumulator's Barrett
    /// boundary: both full-u64 left lanes at `u64::MAX` under uni-skip
    /// weights whose canonical values exceed `0.7·p`, where two
    /// `fmadd_u64` terms reach ~2^318.6 and leave the `reduce_nplus1`
    /// window (2^318). The wide accumulator path must still match the
    /// reference kernel's straight field arithmetic round for round.
    #[test]
    fn full_range_left_lanes_under_heavy_uniskip_weights_match_reference() {
        let log_t = 2;
        let seed = 91;
        let rows: Vec<SpartanProductRow> = synthetic_rows(log_t, seed)
            .into_iter()
            .map(|row| SpartanProductRow {
                left_instruction_input: LeftInstructionInput(u64::MAX),
                lookup_output: LookupOutput(u64::MAX),
                ..row
            })
            .collect();
        // At integer points the centered Lagrange weights are small (signed)
        // integers, and small-integer points keep the low-degree weights
        // structured, so walk a squaring iteration (full-field after two
        // steps) until both full-u64 lane weights are heavy.
        let mut r0 = Fr::from_u64(0x9E37_79B9_7F4A_7C15);
        let r0 = (1u64..=4096)
            .map(|k| {
                r0 = r0 * r0 + Fr::from_u64(k);
                r0
            })
            .find(|&r0| {
                let weights = centered_lagrange_evals::<Fr>(DOMAIN, r0).unwrap();
                heavy(weights[0]) && heavy(weights[1])
            })
            .unwrap();
        with_sample_backend(|dummy| {
            for depth in [None, Some(0), Some(1), Some(log_t)] {
                parity_run(
                    dummy,
                    ParityInputs {
                        log_t,
                        seed,
                        rows: rows.clone(),
                        #[cfg(feature = "field-inline")]
                        field_rows: Vec::new(),
                        tau_low: vec![Fr::from_u64(5), Fr::from_u64(16)],
                        tau_high: Fr::from_u64(6007),
                        r0,
                        depth,
                    },
                );
            }
        });
    }

    type BuildRemainder = fn(
        &mut ProofSession,
        &TraceBackend,
        ProverInputs<'_, Fr, ProductRemainder<Fr>>,
        usize,
    ) -> Box<dyn SumcheckKernel<Fr, Relation = ProductRemainder<Fr>>>;

    /// The trait-path parity body over a real trace backend, with the
    /// remainder driven by the true joint-domain sum (the trace fixtures are
    /// not constraint-satisfying; see the outer module's twin test).
    fn sample_case(backend: &TraceBackend, log_t: usize, build: BuildRemainder) {
        {
            let tau_low: Vec<Fr> = (0..log_t)
                .map(|i| Fr::from_u64(41 + 19 * i as u64))
                .collect();
            let tau_high = Fr::from_u64(7211);
            let rows: Vec<SpartanProductRow> = backend.bundles().unwrap();
            #[cfg(feature = "field-inline")]
            let field_rows = JoltWitnessOracle::<Fr>::field_inline(backend)
                .unwrap()
                .field_inline_spartan_rows()
                .unwrap();
            let uniskip_inputs = uniskip_input_claims(
                &rows,
                #[cfg(feature = "field-inline")]
                &field_rows,
                &tau_low,
                false,
            );

            let mut reference_session = ProofSession::default();
            <ReferenceBackend as UniskipKernel<
                Fr,
                ProductRemainder<Fr>,
                ProductUniskipUpstream<Fr>,
            >>::prepare(
                &ReferenceBackend,
                &mut reference_session,
                log_t,
                &tau_low,
                backend,
            )
            .unwrap();
            let reference_uniskip = ReferenceBackend
                .first_round_poly(&mut reference_session, &[tau_high], &uniskip_inputs)
                .unwrap();

            let mut optimized_session = ProofSession::default();
            <OptimizedProductUniskip as UniskipKernel<
                Fr,
                ProductRemainder<Fr>,
                ProductUniskipUpstream<Fr>,
            >>::prepare(
                &OptimizedProductUniskip,
                &mut optimized_session,
                log_t,
                &tau_low,
                backend,
            )
            .unwrap();
            let optimized_uniskip = OptimizedProductUniskip
                .first_round_poly(&mut optimized_session, &[tau_high], &uniskip_inputs)
                .unwrap();
            assert_eq!(optimized_uniskip, reference_uniskip);

            let r0 = Fr::from_u64(15013);
            let input_claim = true_input_claim(
                &rows,
                #[cfg(feature = "field-inline")]
                &field_rows,
                &tau_low,
                tau_high,
                r0,
            );

            let relation = ProductRemainder::new(
                SpartanProductDimensions::new(log_t),
                r0,
                tau_high,
                tau_low.clone(),
            );
            let claims = product_remainder_input_values_from_uniskip_output(input_claim);
            let points = SumcheckInputPoints::<Fr, ProductRemainder<Fr>>::default();
            let no_challenges = NoChallenges::<Fr>::default();
            let mut reference_kernel = ReferenceProductRemainder
                .prepare(
                    &mut reference_session,
                    backend,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &no_challenges,
                    },
                )
                .unwrap();
            let mut optimized_kernel = build(
                &mut optimized_session,
                backend,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &no_challenges,
                },
                log_t,
            );

            let challenges: Vec<Fr> = (0..log_t)
                .map(|i| Fr::from_u64(883 + 29 * i as u64))
                .collect();
            let mut bind = None;
            let mut previous = input_claim;
            for (round, &challenge) in challenges.iter().enumerate() {
                let reference_round = reference_kernel.prove_round(bind, round, previous).unwrap();
                let optimized_round = optimized_kernel.prove_round(bind, round, previous).unwrap();
                assert_eq!(optimized_round, reference_round, "round {round}");
                previous = reference_round.evaluate(challenge);
                bind = Some(challenge);
            }
            let last = *challenges.last().unwrap();
            reference_kernel.finish_rounds(last).unwrap();
            optimized_kernel.finish_rounds(last).unwrap();
            assert_eq!(
                optimized_kernel.output_claims(&claims).unwrap(),
                reference_kernel.output_claims(&claims).unwrap()
            );
        }
    }

    /// Full trait-path parity: without field-inline on the canned sample trace; with
    /// field-inline enabled over a field-inline fixture trace (the sample backend
    /// carries no field-inline view), exercising the trace-backed sparse field-inline
    /// row seam.
    #[test]
    fn sample_trace_parity_through_the_trait_path() {
        let default: BuildRemainder = |session, backend, inputs, _| {
            OptimizedProductRemainder
                .prepare(session, backend, inputs)
                .unwrap()
        };
        let streaming: BuildRemainder = |session, backend, inputs, _| {
            StreamingProductRemainder
                .prepare(session, backend, inputs)
                .unwrap()
        };
        let at_one: BuildRemainder =
            |session, _, inputs, _| Box::new(streamed_remainder(session, &inputs, 1));
        let all_rounds: BuildRemainder =
            |session, _, inputs, log_t| Box::new(streamed_remainder(session, &inputs, log_t));
        for build in [default, streaming, at_one, all_rounds] {
            #[cfg(not(feature = "field-inline"))]
            with_sample_backend(|backend| sample_case(backend, 2, build));
            #[cfg(feature = "field-inline")]
            crate::optimized::field_registers_testing::structured_field_register_fixture(12)
                .with_plane(4, |backend| sample_case(backend, 4, build));
        }
    }

    #[test]
    fn extension_coefficients_match_field_lagrange() {
        for (position, coefficients) in extension_positions().zip(extension_coefficients().iter()) {
            let node = EXTENDED_START + position as i64;
            let expected = centered_lagrange_evals::<Fr>(DOMAIN, Fr::from_i64(node)).unwrap();
            for (i, &coefficient) in coefficients.iter().enumerate() {
                assert_eq!(
                    Fr::from_i64(coefficient),
                    expected[i],
                    "node {node}, basis {i}"
                );
            }
        }
    }

    #[test]
    fn bundle_columns_match_oracle_tables() {
        with_sample_backend(|backend| {
            let rows: Vec<SpartanProductRow> = backend.bundles().unwrap();
            for (index, variable) in COLUMNS.iter().enumerate() {
                let table: Vec<Fr> = JoltWitnessOracle::<Fr>::oracle_table(
                    backend,
                    JoltPolynomialId::Virtual(*variable),
                )
                .unwrap();
                let column: Vec<Fr> = rows
                    .iter()
                    .map(|row| column_field_value(row, index))
                    .collect();
                assert_eq!(column, table, "{variable:?}");
            }
        });
    }
}
