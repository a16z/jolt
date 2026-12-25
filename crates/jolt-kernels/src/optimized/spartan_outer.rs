//! Optimized stage-1 Spartan outer kernels with the reference kernels' exact
//! wire behavior:
//!
//! - **Typed small-scalar row evaluation**: the 19 eq-conditional constraint
//!   rows are evaluated per cycle as integers (`i64` guards, `i128` B values,
//!   the second-group values split as `hi·2^64 + lo`) straight off a
//!   typed witness bundle — the ordinary R1CS input tables are never
//!   materialized as field vectors (`R1CSEval::{eval_az,eval_bz}_*_group`).
//! - **Univariate skip over the centered integer domain**: the first-round
//!   polynomial needs only `DOMAIN − 1` extended-node evaluations (in-domain
//!   nodes vanish). Finite differences extend the row values exactly.
//!   Ordinary cycles use integer additions plus one field × `i128` fmadd
//!   per `(cycle, stream, node)` (two for the split second stream). Active
//!   field-inline cycles extend the B values in the field.
//! - **Unreduced accumulation**: field × wide-integer products accumulate
//!   through `jolt-field`'s specialized accumulators and reduce once per block
//!   (`FullAccumS`/`SmallAccumU`/`WideAccumS` + `barrett_reduce`).
//! - **Split-eq (Gruen/Dao-Thaler) factoring**: `eq(τ_low, ·)` is held as an
//!   `E_out ⊗ E_in` tensor and a per-round linear factor
//!   ([`GruenSplitEqPolynomial`]); round polynomials come from the two
//!   endpoints `q(0)`, `q(∞)` and the running claim (`gruen_poly_deg_3`),
//!   never from four full-domain evaluation sweeps.
//! - **Fused round-0 materialization**: the bound `Az`/`Bz` tables over the
//!   joint `(cycle ‖ stream)` domain and the first round's endpoints are
//!   produced by one pass over the typed rows
//!   (`OuterLinearStage::fused_materialise_polynomials_round_zero`).
//! - **Constant padding suffixes**: `Az`/`Bz` retain an explicit cycle prefix
//!   and a two-entry stream tail. The first bind makes that tail constant;
//!   later rounds include it through its total equality weight.
//! - **Post-hoc opening evaluation**: the ordinary produced opening claims come
//!   from one final eq-weighted walk over the typed rows
//!   (`R1CSEval::compute_claimed_inputs`), not from binding all input polynomials
//!   through every round.
//!
//! Byte parity with the reference kernels holds because every step computes
//! the same field values by exact integer/field algebra (the integer
//! extension equals the field Lagrange extension at integer nodes; ring
//! homomorphism does the rest), and the wire assembly reuses the
//! reference's own `jolt-poly` interpolation path.

use crate::optimized::support::eq_round_error;
#[cfg(feature = "field-inline")]
use core::cmp::Ordering;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::ComposedOpeningId;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::geometry::spartan::outer_output_openings as field_outer_output_openings;
use jolt_verifier::stages::relations::OpeningIdOf;
use std::collections::BTreeMap;
use std::ops::{Add, Range, Sub};

#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::r1cs::field_constraints::limb_radix;
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::r1cs::field_constraints::{
    ROW_ADVICE_LIMB, ROW_ASSERT_EQ, ROW_ASSERT_ZERO, ROW_FADD, ROW_FINV, ROW_FMUL, ROW_FSUB,
    ROW_LOAD_ACCUMULATE_FROM_MEMORY, ROW_LOAD_ACCUMULATE_FROM_REGISTER, ROW_LOAD_IMM,
};
use jolt_claims::protocols::composed::r1cs::rv64::NUM_EQ_CONSTRAINTS as RV64_NUM_EQ_CONSTRAINTS;
use jolt_claims::protocols::composed::r1cs::{
    SPARTAN_OUTER_FIRST_GROUP_ROWS, SPARTAN_OUTER_SECOND_GROUP_ROWS,
};
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::geometry::spartan::FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUT_COUNT;
use jolt_claims::protocols::jolt::geometry::spartan::{
    outer_opening, SpartanOuterDimensions, SPARTAN_OUTER_R1CS_INPUTS,
};
use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltOpeningId, JoltPolynomialId, SpartanOuterPublic,
};
use jolt_claims::{InputClaims as _, OutputClaims as _};
use jolt_field::signed::{S128, S256, S64};
use jolt_field::{Accumulator as _, JoltField, WithAccumulator};
use jolt_poly::lagrange::{
    centered_lagrange_evals, centered_lagrange_kernel, interpolate_to_coeffs, poly_mul,
};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
// The COMPOSED R1CS shapes (feature-aware): identical to the rv64-only constants
// without field-inline, the field-inline-extended row/column composition under
// `field-inline` — the same sources the reference kernel folds with.
use jolt_claims::protocols::composed::r1cs::{
    spartan_outer_constraints, spartan_outer_opening_columns, spartan_outer_row_weights,
    SPARTAN_OUTER_SECOND_GROUP_ROW_COUNT, SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
};
use jolt_riscv::{
    CircuitFlagSet, CircuitFlags, InstructionFlags, JoltTraceRow as TraceRow, CIRCUIT_FLAGS,
    NUM_CIRCUIT_FLAGS,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck as _, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
#[cfg(feature = "field-inline")]
use jolt_witness::field_inline::FieldInlineSpartanRow;
use jolt_witness::witnesses::{
    lookup_values, Imm, LeftInstructionInput, LeftLookupOperand, LookupOutput,
    NextIsFirstInSequence, NextIsVirtual, NextPc, NextUnexpandedPc, Pc, Product, RamAddress,
    RamReadValue, RamWriteValue, RdWriteValue, RightInstructionInput, RightLookupOperand, Rs1Value,
    Rs2Value, ShouldBranch, UnexpandedPc, WitnessEnv,
};
use jolt_witness::{JoltWitnessPlane, RandomAccessRows, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::prefix_product::PrefixColumn;
#[cfg(feature = "field-inline")]
use super::support::map_reduce_chunks;
use super::support::{
    pin_derived_term_if_derived, try_par_sum_vecs, BundleAccess, BundleStore, GruenRoundMessage,
    PrefixCycleWeights, RepeatCache, RoundChallenges,
};
use crate::uniskip::UniskipKernel;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg(not(feature = "field-inline"))]
mod b_folds;
mod guard_groups;
#[cfg(not(feature = "field-inline"))]
mod input_groups;
#[cfg(not(feature = "field-inline"))]
use b_folds::PreparedBFolds;
#[cfg(feature = "field-inline")]
use guard_groups::GuardGroups;
use guard_groups::{GuardEndpointGroup, GuardEndpoints, GUARD_ENDPOINT_ENTRIES};
#[cfg(not(feature = "field-inline"))]
use input_groups::{input_forms, InputGroups};

#[cfg(not(feature = "field-inline"))]
pub(crate) mod device;
#[cfg(not(feature = "field-inline"))]
use super::prefix_product::SpartanRound;
#[cfg(not(feature = "field-inline"))]
use device::OuterScanner;
mod streaming;
pub use streaming::StreamingOuterRemainder;

const DOMAIN: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE;
const SECOND_GROUP_LEN: usize = SPARTAN_OUTER_SECOND_GROUP_ROW_COUNT;
const EXTENDED_SIZE: usize = 2 * DOMAIN - 1;
const EXTENDED_NODE_COUNT: usize = DOMAIN - 1;
const DOMAIN_START: i64 = -((DOMAIN as i64 - 1) / 2);
const EXTENDED_START: i64 = -((EXTENDED_SIZE as i64 - 1) / 2);
/// The rv64 prefixes of the composed stream groups
/// (`SPARTAN_OUTER_{FIRST,SECOND}_GROUP_ROWS` order): field-inline rows append behind
/// them under `field-inline`; the complete order lives in those row arrays.
const RV64_FIRST_GROUP_LEN: usize = RV64_NUM_EQ_CONSTRAINTS.div_ceil(2);
const RV64_SECOND_GROUP_LEN: usize = RV64_NUM_EQ_CONSTRAINTS / 2;

#[cfg(feature = "field-inline")]
const _: () = {
    let first = [
        ROW_FADD,
        ROW_FSUB,
        ROW_FMUL,
        ROW_FINV,
        ROW_LOAD_ACCUMULATE_FROM_MEMORY,
    ];
    let second = [
        ROW_ASSERT_EQ,
        ROW_LOAD_ACCUMULATE_FROM_REGISTER,
        ROW_ASSERT_ZERO,
        ROW_LOAD_IMM,
        ROW_ADVICE_LIMB,
    ];
    let mut i = 0;
    while i < first.len() {
        assert!(
            SPARTAN_OUTER_FIRST_GROUP_ROWS[RV64_FIRST_GROUP_LEN + i]
                == RV64_NUM_EQ_CONSTRAINTS + first[i]
        );
        assert!(
            SPARTAN_OUTER_SECOND_GROUP_ROWS[RV64_SECOND_GROUP_LEN + i]
                == RV64_NUM_EQ_CONSTRAINTS + second[i]
        );
        i += 1;
    }
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpartanOuterRow {
    pub(crate) left_instruction_input: LeftInstructionInput,
    pub(crate) right_instruction_input: RightInstructionInput,
    pub(crate) product: Product,
    pub(crate) should_branch: ShouldBranch,
    pub(crate) pc: Pc,
    pub(crate) unexpanded_pc: UnexpandedPc,
    pub(crate) imm: Imm,
    pub(crate) ram_address: RamAddress,
    pub(crate) rs1_value: Rs1Value,
    pub(crate) rs2_value: Rs2Value,
    pub(crate) rd_write_value: RdWriteValue,
    pub(crate) ram_read_value: RamReadValue,
    pub(crate) ram_write_value: RamWriteValue,
    pub(crate) left_lookup_operand: LeftLookupOperand,
    pub(crate) right_lookup_operand: RightLookupOperand,
    pub(crate) next_unexpanded_pc: NextUnexpandedPc,
    pub(crate) next_pc: NextPc,
    pub(crate) next_is_virtual: NextIsVirtual,
    pub(crate) next_is_first_in_sequence: NextIsFirstInSequence,
    pub(crate) lookup_output: LookupOutput,
    pub(crate) circuit_flags: CircuitFlagSet,
    /// Not R1CS inputs: three stage-2 columns, extracted here for a backend
    /// that builds stage 2's tables from this pass ([`OuterRowObserver`]).
    pub(crate) branch_flag: bool,
    pub(crate) is_noop: bool,
    pub(crate) next_is_noop: bool,
}

/// Sees every row the outer uni-skip pass extracts, and may take the sums
/// of whole blocks of cycles off the pass.
pub(crate) trait OuterRowObserver<F>: Sync {
    /// Receives each individually extracted prefix row; worker threads may call this concurrently.
    ///
    /// # Safety
    /// Across `row` and `pack_deferred_block`, each cycle at most once per
    /// observer, outside every block `plan` reported held, below the `start`
    /// later passed to `suffix`, and never concurrently with or after it.
    unsafe fn row(&self, cycle: usize, row: &SpartanOuterRow);

    /// The row every cycle from `start` on repeats.
    ///
    /// # Safety
    /// At most once per observer, after every `row` and `pack_deferred_block`
    /// call has returned.
    unsafe fn suffix(&self, start: usize, row: &SpartanOuterRow);

    /// How the pass treats `cycles`, one full `x_out` block. Asked once per
    /// block, before its rows.
    #[cfg(not(feature = "field-inline"))]
    fn plan(&self, _cycles: Range<usize>) -> BlockPlan {
        BlockPlan::default()
    }

    /// A row of a block the observer [holds](BlockPlan::held).
    ///
    /// # Safety
    /// `cycle` lies in a block `plan` reported held, or in a block `reclaim`
    /// returned after every `row` and `pack_deferred_block` call had returned.
    unsafe fn held_row(&self, cycle: usize) -> Result<SpartanOuterRow, WitnessError> {
        Err(WitnessError::InvalidDimensions {
            label: "Spartan outer row observer",
            reason: format!("the observer holds no row for cycle {cycle}"),
        })
    }

    /// Packs a deferred block's rows directly from compact trace storage when
    /// the observer supports it. Returning `true` skips per-cycle bundle
    /// extraction (`row()`) for `cycles`.
    ///
    /// # Safety
    /// As for `row`, for every cycle of `cycles`.
    unsafe fn pack_deferred_block(
        &self,
        _cycles: Range<usize>,
        _access: &RandomAccessRows,
    ) -> bool {
        false
    }

    /// A deferred block is complete: the observer has every row of it.
    fn deferred_block_shown(&self, _cycles: Range<usize>) {}

    /// Deferred blocks the observer gives back, once every block has been
    /// visited: the pass sums them from the rows the observer holds. Asked
    /// until `None`.
    fn reclaim(&self) -> Option<Range<usize>> {
        None
    }

    /// The deferred blocks' weighted sums at the extended nodes, in
    /// [`EXTENDED_POSITIONS`] order, once every block has been visited.
    /// `None` when no block was deferred.
    fn deferred_sums(&self) -> Result<Option<Vec<F>>, WitnessError> {
        Ok(None)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BlockPlan {
    /// The observer already has the block's rows ([`OuterRowObserver::held_row`]):
    /// the pass neither extracts nor shows them.
    pub(crate) held: bool,
    /// The observer forms the block's sums
    /// ([`OuterRowObserver::deferred_sums`]); the pass leaves them out.
    pub(crate) deferred: bool,
}

impl SpartanOuterRow {
    /// The circuit flags as bits, in `CIRCUIT_FLAGS` order.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn circuit_flag_bits(&self) -> u64 {
        const _: () = {
            let mut index = 0;
            while index < CIRCUIT_FLAGS.len() {
                assert!(CIRCUIT_FLAGS[index] as usize == index);
                index += 1;
            }
        };
        u64::from(self.circuit_flags.bits())
    }

    fn folded_groups<F: JoltField>(&self, lagrange: &[F]) -> ([F; 2], [F; 2]) {
        let values = self.group_values();
        (
            [
                fold_guards(lagrange, &values.a_first),
                fold_guards(lagrange, &values.a_second),
            ],
            values.fold_b([lagrange, lagrange]),
        )
    }

    fn fold_streams<F: JoltField>(
        &self,
        #[cfg(feature = "field-inline")] field_row: Option<&FieldInlineSpartanRow<F>>,
        first: &[F],
        second: &[F],
    ) -> [(F, F); 2] {
        #[cfg(feature = "field-inline")]
        if let Some(field_row) = field_row {
            let values = self.field_group_values(field_row);
            let [b_first, b_second] = values.fold_b([first, second]);
            return [
                (fold_guards(first, &values.integer.a_first), b_first),
                (fold_guards(second, &values.integer.a_second), b_second),
            ];
        }
        let values = self.group_values();
        let [b_first, b_second] = values.fold_b([first, second]);
        [
            (fold_guards(first, &values.a_first), b_first),
            (fold_guards(second, &values.a_second), b_second),
        ]
    }
}

impl WitnessBundle for SpartanOuterRow {
    #[inline]
    fn from_row(
        row: &TraceRow,
        next: Option<&TraceRow>,
        _env: &WitnessEnv<'_>,
    ) -> Result<Self, WitnessError> {
        let circuit_flags = row.circuit_flags();
        let instruction_flags = row.instruction_flags();
        let (
            (left_instruction_input, right_instruction_input),
            (left_lookup_operand, right_lookup_operand),
            lookup_output,
        ) = lookup_values(row);
        let next_flags = next.map(TraceRow::circuit_flags);

        Ok(Self {
            left_instruction_input: LeftInstructionInput(left_instruction_input),
            right_instruction_input: RightInstructionInput(right_instruction_input),
            product: Product(
                S64::from_u64(left_instruction_input)
                    .mul_trunc::<2, 2>(&S128::from_i128(right_instruction_input)),
            ),
            should_branch: ShouldBranch(
                instruction_flags[InstructionFlags::Branch] && lookup_output == 1,
            ),
            pc: Pc(row.pc()),
            unexpanded_pc: UnexpandedPc(row.unexpanded_pc()),
            imm: Imm(row.imm()),
            ram_address: RamAddress(row.ram_address()),
            rs1_value: Rs1Value(row.rs1_value()),
            rs2_value: Rs2Value(row.rs2_value()),
            rd_write_value: RdWriteValue(row.rd_write_value()),
            ram_read_value: RamReadValue(row.ram_read_value()),
            ram_write_value: RamWriteValue(row.ram_write_value()),
            left_lookup_operand: LeftLookupOperand(left_lookup_operand),
            right_lookup_operand: RightLookupOperand(right_lookup_operand),
            next_unexpanded_pc: NextUnexpandedPc(next.map_or(0, TraceRow::unexpanded_pc)),
            next_pc: NextPc(next.map_or(0, TraceRow::pc)),
            next_is_virtual: NextIsVirtual(
                next_flags.is_some_and(|flags| flags[CircuitFlags::VirtualInstruction]),
            ),
            next_is_first_in_sequence: NextIsFirstInSequence(
                next_flags.is_some_and(|flags| flags[CircuitFlags::IsFirstInSequence]),
            ),
            lookup_output: LookupOutput(lookup_output),
            circuit_flags,
            branch_flag: instruction_flags[InstructionFlags::Branch],
            is_noop: row.is_noop(),
            next_is_noop: next.is_none_or(TraceRow::is_noop),
        })
    }

    fn annotated_ids() -> Vec<JoltPolynomialId> {
        SPARTAN_OUTER_R1CS_INPUTS
            .into_iter()
            .map(JoltPolynomialId::Virtual)
            .collect()
    }
}

/// One cycle's integer values of the composed eq-conditional rows, split into
/// the two uni-skip stream groups. A-side guards satisfy `|a| ≤ 3`, with at
/// most two per group above 1 in magnitude (one ≤ 2, one ≤ 3); first-group B
/// values satisfy `|b| ≤ 2^64`. Second-group B magnitudes are below 2^129 (the
/// `RightLookupOperand`/`Product`/`Imm`-bearing rows), so each is carried as
/// `hi·2^64 + lo` with `|lo|, |hi| < 2^65`. Under `field-inline` the arrays
/// span the composed groups including field-inline rows with inactive
/// columns; active field-inline cycles use [`FieldGroupValues`] instead.
/// These bounds follow from the bundle's scalar types, without flag exclusivity:
/// first-group exceptions are `Add + Sub + Mul` and its complement; second-group
/// exceptions are `Load + Store` and `1 − Add − Sub − Mul − Advice`. Appended
/// guards are booleans; their integer B passengers are `−1`, negated words,
/// and the two halves of `−Imm`, including `Imm = i128::MIN`.
struct RowGroupValues {
    a_first: [i64; DOMAIN],
    a_second: [i64; SECOND_GROUP_LEN],
    b_first: [i128; DOMAIN],
    b_second_lo: [i128; SECOND_GROUP_LEN],
    b_second_hi: [i128; SECOND_GROUP_LEN],
}

impl RowGroupValues {
    fn fold_b<F: JoltField>(&self, weights: [&[F]; 2]) -> [F; 2] {
        [
            fold_values(weights[0], &self.b_first, &[0; DOMAIN]),
            fold_values(weights[1], &self.b_second_lo, &self.b_second_hi),
        ]
    }
}

/// One active field-inline cycle's composed group values, in field form: the
/// field-inline magnitudes are full field elements, so the integer pipeline cannot
/// carry them. Its work is proportional to active cycles, which may occupy
/// the entire trace.
#[cfg(feature = "field-inline")]
struct FieldGroupValues<F> {
    integer: RowGroupValues,
    b_first: [F; DOMAIN - RV64_FIRST_GROUP_LEN],
    b_second: [F; SECOND_GROUP_LEN - RV64_SECOND_GROUP_LEN],
}

#[cfg(feature = "field-inline")]
impl<F: JoltField> FieldGroupValues<F> {
    fn extended_products(&self) -> [(F, F); EXTENDED_NODE_COUNT] {
        let az_first = extend(&self.integer.a_first);
        let az_second = extend(&self.integer.a_second);
        let mut bz_first = self.integer.b_first.map(F::from_i128);
        let mut bz_second: [F; SECOND_GROUP_LEN] = std::array::from_fn(|i| {
            F::from_i128(self.integer.b_second_lo[i])
                + F::from_i128(self.integer.b_second_hi[i]).mul_pow_2(64)
        });
        for (b, correction) in bz_first[RV64_FIRST_GROUP_LEN..]
            .iter_mut()
            .zip(self.b_first)
        {
            *b += correction;
        }
        for (b, correction) in bz_second[RV64_SECOND_GROUP_LEN..]
            .iter_mut()
            .zip(self.b_second)
        {
            *b += correction;
        }
        let bz_first = extend(&bz_first);
        let bz_second = extend(&bz_second);
        std::array::from_fn(|slot| {
            (
                F::from_i64(az_first[slot]) * bz_first[slot],
                F::from_i64(az_second[slot]) * bz_second[slot],
            )
        })
    }

    /// Only B carries field corrections; the A folds are `self.integer`'s.
    fn fold_b(&self, weights: [&[F]; 2]) -> [F; 2] {
        let [first, second] = self.integer.fold_b(weights);
        let first_correction: F = weights[0][RV64_FIRST_GROUP_LEN..]
            .iter()
            .zip(self.b_first)
            .map(|(c, b)| *c * b)
            .sum();
        let second_correction: F = weights[1][RV64_SECOND_GROUP_LEN..SECOND_GROUP_LEN]
            .iter()
            .zip(self.b_second)
            .map(|(c, b)| *c * b)
            .sum();
        [first + first_correction, second + second_correction]
    }
}

/// Transfers the extracted field rows from the outer kernel to the product kernel.
#[cfg(feature = "field-inline")]
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField")
)]
pub(crate) struct FieldSpartanCarry<F: JoltField>(
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    pub(crate) Vec<(usize, FieldInlineSpartanRow<F>)>,
);

#[cfg(feature = "field-inline")]
pub(crate) struct FieldInlineRowCursor<'a, F> {
    rows: &'a [(usize, FieldInlineSpartanRow<F>)],
    next: usize,
}

#[cfg(feature = "field-inline")]
impl<'a, F> FieldInlineRowCursor<'a, F> {
    /// A cursor positioned at the first row with cycle ≥ `start` — each
    /// parallel block seeks independently.
    pub(crate) fn seek(rows: &'a [(usize, FieldInlineSpartanRow<F>)], start: usize) -> Self {
        Self {
            rows,
            next: rows.partition_point(|&(cycle, _)| cycle < start),
        }
    }

    /// The field-inline row at cycle `t`, if any; `t` must be non-decreasing across
    /// calls on one cursor.
    pub(crate) fn advance(&mut self, t: usize) -> Option<&'a FieldInlineSpartanRow<F>> {
        while let Some(&(cycle, ref row)) = self.rows.get(self.next) {
            match cycle.cmp(&t) {
                Ordering::Less => self.next += 1,
                Ordering::Equal => {
                    self.next += 1;
                    return Some(row);
                }
                Ordering::Greater => return None,
            }
        }
        None
    }
}

impl SpartanOuterRow {
    /// Every field [`Self::guard_values`] reads, packed: rows with equal
    /// sources have equal guards.
    #[cfg(not(feature = "field-inline"))]
    #[inline(always)]
    fn guard_source(&self) -> u64 {
        u64::from(self.circuit_flags.bits())
            | u64::from(self.should_branch.0) << 32
            | u64::from(self.next_is_virtual.0) << 33
            | u64::from(self.next_is_first_in_sequence.0) << 34
    }

    #[inline(always)]
    fn guard_values(&self) -> ([i64; DOMAIN], [i64; SECOND_GROUP_LEN]) {
        let flag = |value: bool| i64::from(value);
        let load = flag(self.circuit_flags[CircuitFlags::Load]);
        let store = flag(self.circuit_flags[CircuitFlags::Store]);
        let add = flag(self.circuit_flags[CircuitFlags::AddOperands]);
        let sub = flag(self.circuit_flags[CircuitFlags::SubtractOperands]);
        let mul = flag(self.circuit_flags[CircuitFlags::MultiplyOperands]);
        let jump = flag(self.circuit_flags[CircuitFlags::Jump]);
        let should_branch = flag(self.should_branch.0);

        // Rows 1, 2, 3, 4, 5, 6, 11, 14, 17, 18.
        let rv64_a_first = [
            1 - load - store,
            load,
            load,
            store,
            add + sub + mul,
            1 - add - sub - mul,
            flag(self.circuit_flags[CircuitFlags::Assert]),
            jump,
            flag(self.circuit_flags[CircuitFlags::VirtualInstruction])
                - flag(self.circuit_flags[CircuitFlags::IsLastInSequence]),
            flag(self.next_is_virtual.0) - flag(self.next_is_first_in_sequence.0),
        ];
        // Rows 0, 7, 8, 9, 10, 12, 13, 15, 16.
        let rv64_a_second = [
            load + store,
            add,
            sub,
            mul,
            1 - add - sub - mul - flag(self.circuit_flags[CircuitFlags::Advice]),
            flag(self.circuit_flags[CircuitFlags::WriteLookupOutputToRD]),
            jump,
            should_branch,
            1 - should_branch - jump,
        ];

        let mut first = [0; DOMAIN];
        let mut second = [0; SECOND_GROUP_LEN];
        first[..RV64_FIRST_GROUP_LEN].copy_from_slice(&rv64_a_first);
        second[..RV64_SECOND_GROUP_LEN].copy_from_slice(&rv64_a_second);
        #[cfg(feature = "field-inline")]
        {
            first[RV64_FIRST_GROUP_LEN..].copy_from_slice(&[
                flag(self.circuit_flags[CircuitFlags::FieldAdd]),
                flag(self.circuit_flags[CircuitFlags::FieldSub]),
                flag(self.circuit_flags[CircuitFlags::FieldMul]),
                flag(self.circuit_flags[CircuitFlags::FieldInv]),
                flag(self.circuit_flags[CircuitFlags::FieldLoadAccumulateFromMemory]),
            ]);
            second[RV64_SECOND_GROUP_LEN..].copy_from_slice(&[
                flag(self.circuit_flags[CircuitFlags::FieldAssertEq]),
                flag(self.circuit_flags[CircuitFlags::FieldLoadAccumulateFromRegister]),
                flag(self.circuit_flags[CircuitFlags::FieldAssertZero]),
                flag(self.circuit_flags[CircuitFlags::FieldLoadImm]),
                flag(self.circuit_flags[CircuitFlags::FieldAdviceLimb]),
            ]);
        }
        (first, second)
    }

    /// Evaluate the ordinary constraint rows and inactive field rows with exact integer
    /// arithmetic. Formulas transcribe `jolt-claims`'s `rv64_eq_constraint_rows`
    /// verbatim (matrix semantics, not satisfied-witness shortcuts), grouped as
    /// `SPARTAN_OUTER_{FIRST,SECOND}_GROUP_ROWS` orders them.
    fn group_values(&self) -> RowGroupValues {
        let flag = |value: bool| i64::from(value);
        let (a_first, a_second) = self.guard_values();
        let word = |value: u64| i128::from(value);
        let diff = |a: u64, b: u64| word(a) - word(b);
        let rv64_b_first = [
            word(self.ram_address.0),
            diff(self.ram_read_value.0, self.ram_write_value.0),
            diff(self.ram_read_value.0, self.rd_write_value.0),
            diff(self.rs2_value.0, self.ram_write_value.0),
            word(self.left_lookup_operand.0),
            diff(self.left_lookup_operand.0, self.left_instruction_input.0),
            word(self.lookup_output.0) - 1,
            diff(self.next_unexpanded_pc.0, self.lookup_output.0),
            diff(self.next_pc.0, self.pc.0) - 1,
            i128::from(1 - flag(self.circuit_flags[CircuitFlags::DoNotUpdateUnexpandedPC])),
        ];

        let halves = |value: i128| (value >> 64, word(value as u64));
        let right_lookup = self.right_lookup_operand.0;
        let (right_lookup_hi, right_lookup_lo) =
            (word((right_lookup >> 64) as u64), word(right_lookup as u64));
        let (right_input_hi, right_input_lo) = halves(self.right_instruction_input.0);
        let (imm_hi, imm_lo) = halves(self.imm.0);
        let [product_lo, product_hi] = self.product.0.magnitude_limbs();
        let product_sign: i128 = if self.product.0.is_positive { 1 } else { -1 };
        let (product_hi, product_lo) = (
            product_sign * word(product_hi),
            product_sign * word(product_lo),
        );
        let left_input = word(self.left_instruction_input.0);
        let compressed = 2 * i128::from(self.circuit_flags[CircuitFlags::IsCompressed]);
        let pc_step = diff(self.next_unexpanded_pc.0, self.unexpanded_pc.0);
        let rv64_b_second_lo = [
            diff(self.ram_address.0, self.rs1_value.0) - imm_lo + word(self.lookup_output.0),
            right_lookup_lo - left_input - right_input_lo,
            right_lookup_lo - left_input + right_input_lo,
            right_lookup_lo - product_lo,
            right_lookup_lo - right_input_lo,
            diff(self.rd_write_value.0, self.lookup_output.0),
            diff(self.rd_write_value.0, self.unexpanded_pc.0) - 4 + compressed,
            pc_step - imm_lo,
            pc_step - 4
                + 4 * i128::from(self.circuit_flags[CircuitFlags::DoNotUpdateUnexpandedPC])
                + compressed,
        ];
        let rv64_b_second_hi = [
            -imm_hi,
            right_lookup_hi - right_input_hi,
            right_lookup_hi + right_input_hi - 1,
            right_lookup_hi - product_hi,
            right_lookup_hi - right_input_hi,
            0,
            0,
            -imm_hi,
            0,
        ];

        let mut values = RowGroupValues {
            a_first,
            a_second,
            b_first: [0; DOMAIN],
            b_second_lo: [0; SECOND_GROUP_LEN],
            b_second_hi: [0; SECOND_GROUP_LEN],
        };
        values.b_first[..RV64_FIRST_GROUP_LEN].copy_from_slice(&rv64_b_first);
        values.b_second_lo[..RV64_SECOND_GROUP_LEN].copy_from_slice(&rv64_b_second_lo);
        values.b_second_hi[..RV64_SECOND_GROUP_LEN].copy_from_slice(&rv64_b_second_hi);

        // Field rows with zero field values still use their ordinary op flags.
        // Nonzero field magnitudes are supplied by `field_group_values` below.
        #[cfg(feature = "field-inline")]
        {
            let rd_write_value = word(self.rd_write_value.0);
            values.b_first[RV64_FIRST_GROUP_LEN + 3] = -1;
            values.b_first[RV64_FIRST_GROUP_LEN + 4] = -rd_write_value;
            values.b_second_lo[RV64_SECOND_GROUP_LEN + 1] = -word(self.rs1_value.0);
            values.b_second_lo[RV64_SECOND_GROUP_LEN + 3] = -imm_lo;
            values.b_second_hi[RV64_SECOND_GROUP_LEN + 3] = -imm_hi;
            values.b_second_lo[RV64_SECOND_GROUP_LEN + 4] = -rd_write_value;
        }

        values
    }

    /// The composed group values of one active field-inline cycle, in field form: the
    /// rv64 guards/magnitudes promoted plus the field-inline rows' native field values
    /// (`jolt-claims`'s `field_eq_constraint_rows` transcribed at the composed group
    /// positions). Exact — the integer pipeline and this one compute the same field
    /// elements, so routing a cycle either way is wire-invisible; the integer path
    /// simply cannot represent an active cycle's field magnitudes.
    #[cfg(feature = "field-inline")]
    fn field_group_values<F: JoltField>(
        &self,
        field_row: &FieldInlineSpartanRow<F>,
    ) -> FieldGroupValues<F> {
        // The integer rows already include constants and RV64 passengers of the
        // appended constraints. Only their field-value corrections belong here.
        FieldGroupValues {
            integer: self.group_values(),
            b_first: [
                field_row.rs1_value + field_row.rs2_value - field_row.rd_value,
                field_row.rs1_value - field_row.rs2_value - field_row.rd_value,
                field_row.product - field_row.rd_value,
                field_row.inv_product,
                field_row.rd_value - limb_radix::<F>() * field_row.rs1_value,
            ],
            b_second: [
                field_row.rs1_value - field_row.rs2_value,
                field_row.rd_value - limb_radix::<F>() * field_row.rs1_value,
                field_row.rs1_value,
                field_row.rd_value,
                field_row.rs1_value - limb_radix::<F>() * field_row.rd_value,
            ],
        }
    }
}

const LEFT_NODE_COUNT: usize = (DOMAIN_START - EXTENDED_START) as usize;

/// Each extended node's position in the `2·DOMAIN − 1` window, in
/// [`extend`]'s slot order.
const EXTENDED_POSITIONS: [usize; EXTENDED_NODE_COUNT] = {
    let mut positions = [0; EXTENDED_NODE_COUNT];
    let mut slot = 0;
    while slot < EXTENDED_NODE_COUNT {
        positions[slot] = if slot < LEFT_NODE_COUNT {
            slot
        } else {
            slot + DOMAIN
        };
        slot += 1;
    }
    positions
};

/// `(Λ, max |L_i(node)|)` over the extended nodes, from the Lagrange product
/// formula. The assertions below pin the `i128` exactness argument of
/// [`extend`] and [`NodeProducts`] at compile time for the selected domain.
const EXTENSION_GAIN: (u128, u128) = {
    let (mut gain, mut max_coefficient) = (0u128, 0u128);
    let mut slot = 0;
    while slot < EXTENDED_NODE_COUNT {
        let node = EXTENDED_START + EXTENDED_POSITIONS[slot] as i64;
        let mut sum = 0u128;
        let mut i = 0;
        while i < DOMAIN {
            let (mut numerator, mut denominator) = (1i128, 1i128);
            let mut j = 0;
            while j < DOMAIN {
                if j != i {
                    numerator *= (node - DOMAIN_START - j as i64) as i128;
                    denominator *= i as i128 - j as i128;
                }
                j += 1;
            }
            assert!(numerator % denominator == 0);
            let coefficient = (numerator / denominator).unsigned_abs();
            sum += coefficient;
            if coefficient > max_coefficient {
                max_coefficient = coefficient;
            }
            i += 1;
        }
        if sum > gain {
            gain = sum;
        }
        slot += 1;
    }
    (gain, max_coefficient)
};

const _: () = {
    let (gain, max_coefficient) = EXTENSION_GAIN;
    let difference_growth = 1u128 << (DOMAIN - 1);
    let az = gain + 3 * max_coefficient;
    let bz = gain * (1 << 65);
    assert!(az < 1 << 63);
    assert!(3 * gain * difference_growth < 1 << 63);
    assert!(bz * difference_growth < 1 << 127);
    assert!(az * bz < 1 << 126);
};

/// Exact extension of the degree-`< DOMAIN` interpolant of `values`
/// (on the base window's consecutive nodes; missing top values are zero) to
/// every extended node, in [`EXTENDED_POSITIONS`] order. Finite differences
/// replace the Lagrange dot products: the base window's difference table
/// yields the forward diagonal at its first node and the backward diagonal
/// at its last, and since `Δ^DOMAIN` vanishes, each step outward costs
/// `DOMAIN − 1` additions. For integer inputs, every intermediate is a `k`-th
/// difference over the extended window, bounded by `2^(DOMAIN−1) · max|P|`,
/// and `max|P| ≤ Λ · max|value|` with `Λ = max_node Σ_i |L_i(node)|`:
/// `Λ < 2^20` on the 10-node rv64 domain, `Λ < 2^30` on `field-inline`'s 15.
/// Thus guard intermediates are below `3·2^44 < 2^46`, within `i64`.
fn extend<T>(values: &[T]) -> [T; EXTENDED_NODE_COUNT]
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    let mut row = [T::default(); DOMAIN];
    row[..values.len()].copy_from_slice(values);
    let mut forward = row;
    let mut backward = row;
    backward[0] = row[DOMAIN - 1];
    for order in 1..DOMAIN {
        for j in 0..DOMAIN - order {
            row[j] = row[j + 1] - row[j];
        }
        forward[order] = row[0];
        backward[order] = row[DOMAIN - 1 - order];
    }
    let mut extended = [T::default(); EXTENDED_NODE_COUNT];
    let (left, right) = extended.split_at_mut(LEFT_NODE_COUNT);
    for value in left.iter_mut().rev() {
        for order in (0..DOMAIN - 1).rev() {
            forward[order] = forward[order] - forward[order + 1];
        }
        *value = forward[0];
    }
    for value in right {
        for order in (0..DOMAIN - 1).rev() {
            backward[order] = backward[order] + backward[order + 1];
        }
        *value = backward[0];
    }
    extended
}

/// One extended node's `Az·Bz` for one cycle: the first stream's product and
/// the second stream's as `hi·2^64 + lo`. With the [`RowGroupValues`] ranges,
/// `|az| ≤ Λ + 3·max|L_i|` and every extended B value (or half) is below
/// `Λ·2^65`. On the rv64 domain that is `|az| < 2^20`, B below `2^85`
/// (difference-table intermediates below `2^94`) and products below `2^105`;
/// on `field-inline`'s domain `|az| < 2^31`, B below `2^95` (intermediates
/// below `2^109`) and products below `2^126` — exact `i128` arithmetic
/// throughout, pinned by the [`EXTENSION_GAIN`] assertions.
#[derive(Clone, Copy)]
struct NodeProducts {
    first: i128,
    second_lo: i128,
    second_hi: i128,
}

fn extended_products(values: &RowGroupValues) -> [NodeProducts; EXTENDED_NODE_COUNT] {
    let az_first = extend(&values.a_first);
    let az_second = extend(&values.a_second);
    let bz_first = extend(&values.b_first);
    let bz_second_lo = extend(&values.b_second_lo);
    let bz_second_hi = extend(&values.b_second_hi);
    std::array::from_fn(|slot| NodeProducts {
        first: i128::from(az_first[slot]) * bz_first[slot],
        second_lo: i128::from(az_second[slot]) * bz_second_lo[slot],
        second_hi: i128::from(az_second[slot]) * bz_second_hi[slot],
    })
}

fn wide_value(top: i128, low: u64) -> S256 {
    let is_positive = top >= 0;
    let (top, low) = if is_positive {
        (top.unsigned_abs(), low)
    } else {
        // −(top·2^64 + low) = (|top| − [low ≠ 0])·2^64 + (−low mod 2^64).
        (
            top.unsigned_abs() - u128::from(low != 0),
            low.wrapping_neg(),
        )
    };
    S256::new([low, top as u64, (top >> 64) as u64, 0], is_positive)
}

fn fold_guards<F: JoltField>(weights: &[F], guards: &[i64]) -> F {
    let mut az = <F as WithAccumulator>::SmallScalarAccumulator::default();
    for (&weight, &guard) in weights.iter().zip(guards) {
        az.fmadd_i64(weight, guard);
    }
    az.reduce()
}

fn fold_values<F: JoltField>(weights: &[F], lo: &[i128], hi: &[i128]) -> F {
    let mut bz = <F as WithAccumulator>::SignedProductAccumulator::default();
    for ((&weight, &lo), &hi) in weights.iter().zip(lo).zip(hi) {
        accumulate_group_value(&mut bz, weight, lo, hi);
    }
    bz.reduce()
}

#[inline]
fn accumulate_group_value<F: JoltField>(
    sum: &mut F::SignedProductAccumulator,
    weight: F,
    lo: i128,
    hi: i128,
) {
    let (top, low) = (hi + (lo >> 64), lo as u64);
    match top {
        0 => sum.fmadd_signed_u64(weight, low, true),
        -1 if low != 0 => sum.fmadd_signed_u64(weight, low.wrapping_neg(), false),
        _ => sum.fmadd_s256(weight, &wide_value(top, low)),
    }
}

/// The uni-skip carry: everything the uni-skip front computes that the
/// remainder slot reclaims — the typed-row store (reused for
/// materialization and the final opening walk), the stage challenge vector,
/// and the extended-node evaluations of `t1`.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct SpartanOuterCarry<F: JoltField> {
    log_t: usize,
    prefix_cycles: usize,
    tau: Vec<F>,
    /// Typed-row store: slice-backed witnesses stay unmaterialized (the
    /// ~176 B × T row vector is the prover's peak allocation at large scale).
    rows: BundleStore<SpartanOuterRow>,
    #[cfg(feature = "field-inline")]
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    /// All `2·DOMAIN − 1` node values of `t1`; in-domain nodes stay zero (a
    /// satisfying witness vanishes there), matching the reference layout.
    t1_values: Vec<F>,
}

pub struct OptimizedOuterUniskip;

impl OptimizedOuterUniskip {
    #[cfg(test)]
    fn prepare_from_rows<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        rows: Vec<SpartanOuterRow>,
        #[cfg(feature = "field-inline")] field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    ) -> Result<(), KernelError<F>> {
        if rows.len() != 1usize << log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan outer row count disagrees with log_t",
            });
        }
        Self::prepare_from_store(
            session,
            log_t,
            tau,
            BundleStore::Retained(rows),
            #[cfg(feature = "field-inline")]
            field_rows,
            None,
        )
    }

    /// # Safety
    /// `observer` is passed to no other `prepare_observed` call.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) unsafe fn prepare_observed<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        witness: &dyn JoltWitnessPlane<F>,
        observer: &dyn OuterRowObserver<F>,
    ) -> Result<(), KernelError<F>> {
        let _span = tracing::info_span!("SpartanOuterUniskip::prepare").entered();
        Self::prepare_from_store(
            session,
            log_t,
            tau,
            BundleStore::resolve(witness, 1usize << log_t)?,
            #[cfg(feature = "field-inline")]
            Self::field_rows(witness)?,
            Some(observer),
        )
    }

    #[cfg(feature = "field-inline")]
    fn field_rows<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<Vec<(usize, FieldInlineSpartanRow<F>)>, KernelError<F>> {
        Ok(witness
            .field_inline()
            .ok_or(KernelError::Witness(WitnessError::UnavailableView {
                label: "composed Spartan outer field-inline oracle",
            }))?
            .field_inline_spartan_rows()?)
    }

    fn prepare_from_store<F: JoltField>(
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        rows: BundleStore<SpartanOuterRow>,
        #[cfg(feature = "field-inline")] field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
        observer: Option<&dyn OuterRowObserver<F>>,
    ) -> Result<(), KernelError<F>> {
        if tau.len() != log_t + 2 {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan outer tau must carry log_t + 2 challenges",
            });
        }
        let (tau_low, _) = tau.split_at(log_t + 1);
        #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
        let mut prefix_cycles = rows.access().constant_suffix_start(1 << log_t)?;
        #[cfg(feature = "field-inline")]
        if let Some((cycle, _)) = field_rows.last() {
            prefix_cycles = prefix_cycles.max(cycle.saturating_add(1)).min(1 << log_t);
        }
        let t1_values = Self::extended_t1_values(
            &rows.access(),
            prefix_cycles,
            tau_low,
            #[cfg(feature = "field-inline")]
            &field_rows,
            observer,
        )?;
        session.park(SpartanOuterCarry {
            log_t,
            prefix_cycles,
            tau: tau.to_vec(),
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            t1_values,
        });
        Ok(())
    }

    fn extended_t1_values<F: JoltField>(
        rows: &BundleAccess<'_, SpartanOuterRow>,
        prefix_cycles: usize,
        tau_low: &[F],
        #[cfg(feature = "field-inline")] field_rows: &[(usize, FieldInlineSpartanRow<F>)],
        observer: Option<&dyn OuterRowObserver<F>>,
    ) -> Result<Vec<F>, WitnessError> {
        let split = tau_low.len() / 2;
        let (out_point, in_point) = tau_low.split_at(split);
        let e_out = EqPolynomial::<F>::evals(out_point, None);
        let e_in = EqPolynomial::<F>::evals(in_point, None);
        // `in_point` always covers the stream bit (τ_low's last entry), so every
        // (cycle, stream) pair sits inside one `x_out` block.
        let pairs_per_block = e_in.len() / 2;
        #[cfg(not(feature = "field-inline"))]
        let (cycle_point, stream) = in_point.split_at(in_point.len() - 1);
        #[cfg(not(feature = "field-inline"))]
        let (e_cycle, stream) = (EqPolynomial::<F>::evals(cycle_point, None), stream[0]);
        let two_pow_64 = F::from_u128(1 << 64);

        #[cfg(not(feature = "field-inline"))]
        let (first_forms, second_forms) = {
            let matrices = spartan_outer_constraints::<F>();
            let unsupported = WitnessError::InvalidDimensions {
                label: "Spartan outer constraint rows",
                reason: "a uni-skip B row reads a column the native sums do not cover".to_owned(),
            };
            (
                input_forms::<F, DOMAIN>(&matrices.b, &SPARTAN_OUTER_FIRST_GROUP_ROWS)
                    .ok_or_else(|| unsupported.clone())?,
                input_forms::<F, SECOND_GROUP_LEN>(&matrices.b, &SPARTAN_OUTER_SECOND_GROUP_ROWS)
                    .ok_or(unsupported)?,
            )
        };
        let block_sums = |x_out: usize, reclaimed: bool| {
            let block_pairs = pairs_per_block.min(prefix_cycles - x_out * pairs_per_block);
            let block = x_out * pairs_per_block..x_out * pairs_per_block + block_pairs;
            #[cfg(feature = "field-inline")]
            let plan = BlockPlan {
                held: reclaimed,
                deferred: false,
            };
            #[cfg(not(feature = "field-inline"))]
            let plan = if reclaimed {
                BlockPlan {
                    held: true,
                    deferred: false,
                }
            } else {
                observer
                    .filter(|_| block_pairs == pairs_per_block)
                    .map(|observer| observer.plan(block.clone()))
                    .unwrap_or_default()
            };
            if plan.deferred {
                if let Some(observer) = observer {
                    if !plan.held {
                        let packed = match rows {
                            // SAFETY: as for the undeferred `row` call below; only
                            // the pass asks `plan`, which deferred this full block
                            // without holding it.
                            BundleAccess::View(access) => unsafe {
                                observer.pack_deferred_block(block.clone(), access)
                            },
                            BundleAccess::Retained(_) => false,
                        };
                        if !packed {
                            for t in block.clone() {
                                // SAFETY: as above; nothing packed these cycles.
                                unsafe { observer.row(t, &rows.row(t)?) };
                            }
                        }
                    }
                    observer.deferred_block_shown(block);
                }
                return Ok(Vec::new());
            }
            let mut sums = [(
                <F as WithAccumulator>::SignedProductAccumulator::default(),
                <F as WithAccumulator>::SignedProductAccumulator::default(),
            ); EXTENDED_NODE_COUNT];
            #[cfg(feature = "field-inline")]
            let mut first_groups = GuardGroups::<F, DOMAIN, 1>::new();
            #[cfg(feature = "field-inline")]
            let mut second_groups = GuardGroups::<F, SECOND_GROUP_LEN, 2>::new();
            #[cfg(not(feature = "field-inline"))]
            let mut groups = InputGroups::new(&first_forms, &second_forms);
            #[cfg(feature = "field-inline")]
            let mut field_sums = [F::zero(); EXTENDED_NODE_COUNT];
            #[cfg(feature = "field-inline")]
            let mut field_cursor = FieldInlineRowCursor::seek(field_rows, x_out * pairs_per_block);
            let held = observer.filter(|_| plan.held);
            for pair in 0..block_pairs {
                let t = x_out * pairs_per_block + pair;
                let row = if let Some(observer) = held {
                    // SAFETY: `plan` reported this block held, or `reclaim`
                    // returned it after the pass joined.
                    unsafe { observer.held_row(t)? }
                } else {
                    let row = rows.row(t)?;
                    if let Some(observer) = observer {
                        // SAFETY: reclaimed blocks are held, so this runs in the
                        // pass, on a block `plan` did not hold. The pass visits
                        // each `x_out` once (`try_par_sum_vecs`) and the observer
                        // has no other pass (`prepare_observed`'s contract), so
                        // `t` is fresh; `t < prefix_cycles`, and `suffix` runs
                        // after the pass joins.
                        unsafe { observer.row(t, &row) };
                    }
                    row
                };
                let (e_first, e_second) = (e_in[2 * pair], e_in[2 * pair + 1]);
                #[cfg(feature = "field-inline")]
                if let Some(field_row) = field_cursor.advance(t) {
                    let values = row.field_group_values(field_row);
                    let products = values.extended_products();
                    for (sum, (first, second)) in field_sums.iter_mut().zip(&products) {
                        *sum += e_first * *first + e_second * *second;
                    }
                    continue;
                }
                #[cfg(feature = "field-inline")]
                let values = row.group_values();
                #[cfg(feature = "field-inline")]
                let first_added = first_groups.try_add(&values.a_first, [&values.b_first], e_first);
                #[cfg(feature = "field-inline")]
                let second_added = second_groups.try_add(
                    &values.a_second,
                    [&values.b_second_lo, &values.b_second_hi],
                    e_second,
                );
                #[cfg(not(feature = "field-inline"))]
                let (first_added, second_added) = {
                    let added = groups.try_add(&row, e_cycle[pair]);
                    (added, added)
                };
                if !first_added || !second_added {
                    #[cfg(not(feature = "field-inline"))]
                    let values = row.group_values();
                    let products = extended_products(&values);
                    for ((low, high), product) in sums.iter_mut().zip(products) {
                        if !first_added {
                            low.fmadd_i128(e_first, product.first);
                        }
                        if !second_added {
                            low.fmadd_i128(e_second, product.second_lo);
                            high.fmadd_i128(e_second, product.second_hi);
                        }
                    }
                }
            }
            #[cfg(feature = "field-inline")]
            let (first, second) = (
                first_groups.finish(two_pow_64),
                second_groups.finish(two_pow_64),
            );
            #[cfg(feature = "field-inline")]
            let grouped = first.into_iter().zip(second).map(|(a, b)| a + b);
            #[cfg(not(feature = "field-inline"))]
            let grouped = groups.finish(stream);
            #[cfg(feature = "field-inline")]
            return Ok(sums
                .into_iter()
                .zip(field_sums)
                .zip(grouped)
                .map(|(((low, high), field_sum), grouped)| {
                    e_out[x_out] * (low.reduce() + two_pow_64 * high.reduce() + field_sum + grouped)
                })
                .collect());
            #[cfg(not(feature = "field-inline"))]
            Ok(sums
                .into_iter()
                .zip(grouped)
                .map(|((low, high), grouped)| {
                    e_out[x_out] * (low.reduce() + two_pow_64 * high.reduce() + grouped)
                })
                .collect())
        };
        let cycles = 1usize << (tau_low.len() - 1);
        let tail_row = (prefix_cycles < cycles)
            .then(|| rows.row(prefix_cycles))
            .transpose()?;
        let mut extended = try_par_sum_vecs(
            prefix_cycles.div_ceil(pairs_per_block),
            EXTENDED_NODE_COUNT,
            |x_out| block_sums(x_out, false),
        )?;
        if extended.is_empty() {
            extended.resize(EXTENDED_NODE_COUNT, F::zero());
        }
        if let Some((tail, observer)) = tail_row.as_ref().zip(observer) {
            // SAFETY: once, after `try_par_sum_vecs` joined every `row` and
            // `pack_deferred_block` call.
            unsafe { observer.suffix(prefix_cycles, tail) };
        }
        while let Some(cycles) = observer.and_then(|observer| observer.reclaim()) {
            let first = cycles.start / pairs_per_block;
            let reclaimed = try_par_sum_vecs(
                cycles.len() / pairs_per_block,
                EXTENDED_NODE_COUNT,
                |block| block_sums(first + block, true),
            )?;
            for (value, reclaimed) in extended.iter_mut().zip(reclaimed) {
                *value += reclaimed;
            }
        }
        if let Some(deferred) = observer
            .map(|observer| observer.deferred_sums())
            .transpose()?
            .flatten()
        {
            for (value, deferred) in extended.iter_mut().zip(deferred) {
                *value += deferred;
            }
        }
        if let Some(tail) = &tail_row {
            let products = extended_products(&tail.group_values());
            let stream = tau_low[tau_low.len() - 1];
            let mass = EqPolynomial::suffix_sum(&tau_low[..tau_low.len() - 1], prefix_cycles);
            for (value, product) in extended.iter_mut().zip(products) {
                *value += mass
                    * ((F::one() - stream) * F::from_i128(product.first)
                        + stream
                            * (F::from_i128(product.second_lo)
                                + two_pow_64 * F::from_i128(product.second_hi)));
            }
        }

        Ok(Self::node_values(extended))
    }

    fn node_values<F: JoltField>(extended: impl IntoIterator<Item = F>) -> Vec<F> {
        let mut t1_values = vec![F::zero(); EXTENDED_SIZE];
        for (position, value) in EXTENDED_POSITIONS.into_iter().zip(extended) {
            t1_values[position] = value;
        }
        t1_values
    }
}

impl<F: JoltField> UniskipKernel<F, OuterRemainder<F>> for OptimizedOuterUniskip {
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<(), KernelError<F>> {
        let rows = BundleStore::resolve(witness, 1usize << log_t)?;
        #[cfg(feature = "field-inline")]
        let field_rows = Self::field_rows(witness)?;
        Self::prepare_from_store(
            session,
            log_t,
            tau,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            None,
        )
    }

    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        _late_tau: &[F],
        _inputs: &(),
    ) -> Result<UnivariatePoly<F>, KernelError<F>> {
        let carry =
            session
                .state::<SpartanOuterCarry<F>>()
                .ok_or(KernelError::InvariantViolation {
                    reason:
                        "the outer uni-skip slot parked no carry for the first-round polynomial",
                })?;
        let tau_high = carry.tau[carry.log_t + 1];
        let kernel_values = centered_lagrange_evals::<F>(DOMAIN, tau_high)?;
        let kernel_coefficients = interpolate_to_coeffs(DOMAIN_START, &kernel_values);
        let t1_coefficients = interpolate_to_coeffs(EXTENDED_START, &carry.t1_values);
        Ok(UnivariatePoly::new(poly_mul(
            &kernel_coefficients,
            &t1_coefficients,
        )))
    }
}

/// The stage-1 remainder slot: reclaims the uni-skip carry and builds the
/// linear-time round kernel.
pub struct OptimizedOuterRemainder;

impl OptimizedOuterRemainder {
    /// Peak bytes of the remainder over `prefix_cycles` cycles before the
    /// trace's constant suffix, or `None` past `usize::MAX`: `Az` and `Bz` at
    /// their `2 · prefix_cycles` allocated entries each, which binding never
    /// grows, plus a `prefix_cycles + 1`-entry allowance that bounds any
    /// binding shrink copy. Not counted: the row store, a handle on the
    /// witness's rows when it has one; the uni-skip carry; the split-eq
    /// tables; the opening walk's eq factors and per-block sums; the
    /// field-inline rows.
    pub fn peak_bytes<F: JoltField>(prefix_cycles: usize) -> Option<usize> {
        let len = prefix_cycles.checked_mul(2)?;
        let transient = prefix_cycles.checked_add(1)?;
        len.checked_mul(2)?
            .checked_add(transient)?
            .checked_mul(size_of::<F>())
    }
}

fn take_carry<F: JoltField>(
    session: &mut ProofSession,
) -> Result<SpartanOuterCarry<F>, KernelError<F>> {
    session
        .take::<SpartanOuterCarry<F>>()
        .ok_or(KernelError::InvariantViolation {
            reason: "the outer uni-skip slot parked no carry for the remainder member",
        })
}

fn rows_unavailable<F: JoltField>(_: WitnessError) -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource {
        kind: "Spartan outer trace rows",
    }
}

impl<F: JoltField> PrepareKernel<F, OuterRemainder<F>> for OptimizedOuterRemainder {
    fn prepare(
        &self,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, OuterRemainder<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = OuterRemainder<F>>>, KernelError<F>> {
        let carry = take_carry(session)?;
        Ok(Box::new(OuterRemainderKernel::prepare(carry, &inputs)?))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct OffloadedOuterRemainder<F: JoltField>(OuterRemainderKernel<F>);

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> OffloadedOuterRemainder<F> {
    pub(crate) fn unfilled(
        session: &mut ProofSession,
        inputs: &ProverInputs<'_, F, OuterRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        Ok(Self(OuterRemainderKernel::unfilled(
            take_carry(session)?,
            inputs,
        )?))
    }

    pub(crate) fn elements(&self) -> usize {
        1 << self.0.challenges.total()
    }

    pub(crate) const fn prefix_cycles(&self) -> usize {
        self.0.prefix_cycles
    }

    pub(crate) fn weights(&self) -> (&[F], &[F]) {
        (
            self.0.split_eq.e_in_current(),
            self.0.split_eq.e_out_current(),
        )
    }

    pub(crate) fn fill(&mut self, az: &mut [F], bz: &mut [F]) -> Result<(), KernelError<F>> {
        if az.len() != self.elements() || bz.len() != az.len() {
            return Err(KernelError::InvariantViolation {
                reason: "offloaded outer tables disagree with the round domain",
            });
        }
        let stored = 2 * self.0.prefix_cycles;
        let (az_prefix, az_suffix) = az.split_at_mut(stored);
        let (bz_prefix, bz_suffix) = bz.split_at_mut(stored);
        let (endpoints, az_tail, bz_tail) = self.0.fill_group_tables(az_prefix, bz_prefix)?;
        for (suffix, tail) in [(az_suffix, az_tail), (bz_suffix, bz_tail)] {
            for pair in suffix.as_chunks_mut::<2>().0 {
                pair.copy_from_slice(&tail);
            }
        }
        self.0.tables = OuterTables::Offloaded;
        self.0.pending_endpoints = Some(endpoints);
        Ok(())
    }

    /// `[Az(0), Az(1), Bz(0), Bz(1)]` linear-form weights per `SPARTAN_OUTER_R1CS_INPUTS` entry and constants.
    pub(crate) fn input_forms(&self) -> (Vec<[F; 4]>, [F; 4]) {
        let d = &self.0.derived;
        let weights = (0..d.az_weights[0].len())
            .map(|i| {
                [
                    d.az_weights[0][i],
                    d.az_weights[1][i],
                    d.bz_weights[0][i],
                    d.bz_weights[1][i],
                ]
            })
            .collect();
        let constants = [
            d.az_constant[0],
            d.az_constant[1],
            d.bz_constant[0],
            d.bz_constant[1],
        ];
        (weights, constants)
    }

    pub(crate) fn offload_tables(&mut self) {
        self.0.tables = OuterTables::Offloaded;
        self.0.pending_endpoints = None;
    }

    pub(crate) fn has_first_message(&self) -> bool {
        self.0.pending_endpoints.is_some()
    }

    pub(crate) fn cycle_point(&self) -> Vec<F> {
        self.0.cycle_point()
    }

    pub(crate) fn low_cycle_point(&self) -> Option<Vec<F>> {
        let low_len = self.0.num_rounds().saturating_sub(1) / 2;
        let bound = self.0.challenges.as_slice();
        (low_len > 0 && bound.len() > low_len)
            .then(|| bound[1..=low_len].iter().rev().copied().collect())
    }

    pub(crate) fn claims_from_inputs(
        &self,
        claimed: Vec<F>,
        inputs: &SumcheckInputClaims<F, OuterRemainder<F>>,
    ) -> Result<SumcheckOutputClaims<F, OuterRemainder<F>>, SumcheckKernelError<F>> {
        self.0.challenges.require_complete()?;
        self.0.claims_from(claimed, inputs)
    }

    pub(crate) fn into_host(
        mut self,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = OuterRemainder<F>>>, KernelError<F>> {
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
                    kind: "Spartan outer round-0 endpoints",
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
                "offloaded Spartan outer round with a vanishing eq factor",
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
                "offloaded Spartan outer round with a vanishing eq factor",
            )
    }

    pub(crate) fn restore_dense_with_suffix(
        &mut self,
        az: Vec<F>,
        az_tail: [F; 2],
        bz: Vec<F>,
        bz_tail: [F; 2],
    ) {
        self.0.tables = OuterTables::Dense {
            az: PrefixColumn {
                values: az,
                tail: az_tail,
            },
            bz: PrefixColumn {
                values: bz,
                tail: bz_tail,
            },
        };
    }

    pub(crate) fn host(&mut self) -> &mut impl SumcheckKernel<F, Relation = OuterRemainder<F>> {
        &mut self.0
    }

    pub(crate) fn host_ref(&self) -> &impl SumcheckKernel<F, Relation = OuterRemainder<F>> {
        &self.0
    }
}

/// The `Az`/`Bz` linear forms folded at both stream values — the closed forms
/// of the relation's derived leaves after the stream bind, kept for
/// [`SumcheckKernel::validate_derived_tables`].
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct DerivedWeights<F> {
    az_weights: [Vec<F>; 2],
    bz_weights: [Vec<F>; 2],
    #[cfg_attr(feature = "allocative", allocative(skip))]
    az_constant: [F; 2],
    #[cfg_attr(feature = "allocative", allocative(skip))]
    bz_constant: [F; 2],
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum OuterTables<F: JoltField> {
    Streamed {
        dense_round: usize,
    },
    Dense {
        az: PrefixColumn<F>,
        bz: PrefixColumn<F>,
    },
    /// A backend holds the dense tables ([`OffloadedOuterRemainder`]).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Offloaded,
}

/// The outer remainder rounds over the joint `(cycle ‖ stream)`
/// domain (stream = index LSB, bound `LowToHigh`).
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OuterRemainderKernel<F: JoltField> {
    tables: OuterTables<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    lagrange: [F; DOMAIN],
    prefix_cycles: usize,
    purged: bool,
    split_eq: GruenSplitEqPolynomial<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pending_endpoints: Option<(F, F)>,
    challenges: RoundChallenges<F>,
    rows: BundleStore<SpartanOuterRow>,
    #[cfg(feature = "field-inline")]
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    field_rows: Vec<(usize, FieldInlineSpartanRow<F>)>,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    opening_ids: Vec<JoltOpeningId>,
    derived: DerivedWeights<F>,
}
type FilledGroupTables<F> = ((F, F), [F; 2], [F; 2]);

impl<F: JoltField> OuterRemainderKernel<F> {
    fn unfilled(
        carry: SpartanOuterCarry<F>,
        inputs: &ProverInputs<'_, F, OuterRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        let SpartanOuterCarry {
            log_t,
            prefix_cycles,
            tau,
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            ..
        } = carry;
        let rounds = inputs.relation.rounds();
        if rounds != log_t + 1 {
            return Err(KernelError::InvariantViolation {
                reason: "outer remainder rounds disagree with the uni-skip carry's log_t",
            });
        }
        let uniskip_challenge = inputs.relation.uniskip_challenge();
        let tau_high = tau[log_t + 1];
        let tau_low = &tau[..=log_t];
        let lagrange: [F; DOMAIN] = centered_lagrange_evals::<F>(DOMAIN, uniskip_challenge)?
            .try_into()
            .map_err(|_| KernelError::InvariantViolation {
                reason: "centered Lagrange weights must span the uni-skip domain",
            })?;
        let kernel = centered_lagrange_kernel::<F>(DOMAIN, tau_high, uniskip_challenge)?;
        let split_eq = GruenSplitEqPolynomial::new_with_scaling(
            tau_low,
            BindingOrder::LowToHigh,
            Some(kernel),
        );

        let dimensions = SpartanOuterDimensions::rv64(log_t);
        let opening_ids: Vec<JoltOpeningId> = dimensions
            .variables()
            .iter()
            .map(|&variable| outer_opening(variable))
            .collect();
        let derived = Self::derived_weights(uniskip_challenge)?;
        Ok(Self {
            tables: OuterTables::Streamed {
                dense_round: rounds,
            },
            lagrange,
            prefix_cycles,
            purged: false,
            split_eq,
            pending_endpoints: None,
            challenges: RoundChallenges::new(rounds),
            rows,
            #[cfg(feature = "field-inline")]
            field_rows,
            opening_ids,
            derived,
        })
    }

    /// `Az` and `Bz` at both stream values on the rows' constant suffix;
    /// zero, and never read, when the trace fills its cycle domain.
    fn suffix_groups(&self) -> Result<([F; 2], [F; 2]), WitnessError> {
        if self.prefix_cycles < 1 << (self.challenges.total() - 1) {
            Ok(self
                .rows
                .access()
                .row(self.prefix_cycles)?
                .folded_groups(&self.lagrange))
        } else {
            Ok(([F::zero(); 2], [F::zero(); 2]))
        }
    }

    fn fill_eager_tables(&mut self) -> Result<(), KernelError<F>> {
        let mut az: Vec<F> = unsafe_allocate_zero_vec(2 * self.prefix_cycles);
        let mut bz: Vec<F> = unsafe_allocate_zero_vec(2 * self.prefix_cycles);
        let (endpoints, az_tail, bz_tail) = self.fill_group_tables(&mut az, &mut bz)?;
        self.tables = OuterTables::Dense {
            az: PrefixColumn {
                values: az,
                tail: az_tail,
            },
            bz: PrefixColumn {
                values: bz,
                tail: bz_tail,
            },
        };
        self.pending_endpoints = Some(endpoints);
        Ok(())
    }

    /// Writes `Az` and `Bz` at both stream values for the cycles before the
    /// constant suffix into `az` and `bz` (`2 · prefix_cycles` entries each).
    /// Returns round 0's endpoints over the whole domain and each table's
    /// two-periodic suffix.
    fn fill_group_tables(
        &self,
        az: &mut [F],
        bz: &mut [F],
    ) -> Result<FilledGroupTables<F>, KernelError<F>> {
        let prefix_cycles = self.prefix_cycles;
        let rows = &self.rows;
        let split_eq = &self.split_eq;
        #[cfg(not(feature = "field-inline"))]
        let b_folds = PreparedBFolds::new(&self.derived)?;
        let e_out = split_eq.e_out_current();
        let e_in = split_eq.e_in_current();
        let in_len = e_in.len();
        let width = 2 * in_len;
        let access = rows.access();
        let lagrange = &self.lagrange;
        let (az_tail, bz_tail) = self.suffix_groups()?;
        #[cfg(feature = "field-inline")]
        let field_rows_ref: &[(usize, FieldInlineSpartanRow<F>)] = &self.field_rows;
        // `try_reduce` discards every block result once one block fails, so
        // groups an aborted block leaves in a reused cache never reach a result.
        let block = |groups: &mut RepeatCache<GuardEndpointGroup<F>>,
                     x_out: usize,
                     az_chunk: &mut [F],
                     bz_chunk: &mut [F]|
         -> Result<(F, F), WitnessError> {
            let mut guard_endpoints = GuardEndpoints::new(lagrange, groups);
            #[cfg(feature = "field-inline")]
            let mut field_cursor = FieldInlineRowCursor::seek(field_rows_ref, x_out * in_len);
            for x_in in 0..az_chunk.len() / 2 {
                let t = x_out * in_len + x_in;
                let row = access.row(t)?;
                #[cfg(feature = "field-inline")]
                let (values, [bz_zero, bz_one]) = if let Some(field_row) = field_cursor.advance(t) {
                    let values = row.field_group_values(field_row);
                    let bz = values.fold_b([lagrange, lagrange]);
                    (values.integer, bz)
                } else {
                    let values = row.group_values();
                    let bz = values.fold_b([lagrange, lagrange]);
                    (values, bz)
                };
                #[cfg(feature = "field-inline")]
                let (a_first, a_second) = (values.a_first, values.a_second);
                #[cfg(feature = "field-inline")]
                let [az_zero, az_one] =
                    guard_endpoints.add(&a_first, &a_second, [bz_zero, bz_one], e_in[x_in]);
                #[cfg(not(feature = "field-inline"))]
                let [bz_zero, bz_one] = b_folds.fold(&row);
                #[cfg(not(feature = "field-inline"))]
                let [az_zero, az_one] = guard_endpoints.add_from(
                    row.guard_source(),
                    || row.guard_values(),
                    [bz_zero, bz_one],
                    e_in[x_in],
                );
                az_chunk[2 * x_in] = az_zero;
                az_chunk[2 * x_in + 1] = az_one;
                bz_chunk[2 * x_in] = bz_zero;
                bz_chunk[2 * x_in + 1] = bz_one;
            }
            let [inner_zero, inner_infinity] = guard_endpoints.finish();
            Ok((e_out[x_out] * inner_zero, e_out[x_out] * inner_infinity))
        };
        let add = |left: (F, F), right: (F, F)| (left.0 + right.0, left.1 + right.1);

        #[cfg(feature = "parallel")]
        let endpoints = az
            .par_chunks_mut(width)
            .zip(bz.par_chunks_mut(width))
            .enumerate()
            .map_init(
                || RepeatCache::new(GUARD_ENDPOINT_ENTRIES),
                |groups, (x_out, (az_chunk, bz_chunk))| block(groups, x_out, az_chunk, bz_chunk),
            )
            .try_reduce(
                || (F::zero(), F::zero()),
                |left, right| Ok(add(left, right)),
            )?;
        #[cfg(not(feature = "parallel"))]
        let endpoints = {
            let mut folded = (F::zero(), F::zero());
            let mut groups = RepeatCache::new(GUARD_ENDPOINT_ENTRIES);
            for (x_out, (az_chunk, bz_chunk)) in
                az.chunks_mut(width).zip(bz.chunks_mut(width)).enumerate()
            {
                folded = add(folded, block(&mut groups, x_out, az_chunk, bz_chunk)?);
            }
            folded
        };
        let tail_mass = split_eq.suffix_weight(prefix_cycles);
        let endpoints = (
            endpoints.0 + tail_mass * az_tail[0] * bz_tail[0],
            endpoints.1 + tail_mass * (az_tail[1] - az_tail[0]) * (bz_tail[1] - bz_tail[0]),
        );
        Ok((endpoints, az_tail, bz_tail))
    }

    fn prepare(
        carry: SpartanOuterCarry<F>,
        inputs: &ProverInputs<'_, F, OuterRemainder<F>>,
    ) -> Result<Self, KernelError<F>> {
        let mut kernel = Self::unfilled(carry, inputs)?;
        kernel.fill_eager_tables()?;
        Ok(kernel)
    }

    /// Az/Bz column weights at both stream values over the composed opening-column
    /// selection, from the same `jolt-claims` sources the verifier's coefficient build
    /// uses (36 rv64 columns without field-inline; the non-contiguous 46 + 5 selection
    /// under `field-inline`).
    fn derived_weights(uniskip_challenge: F) -> Result<DerivedWeights<F>, KernelError<F>> {
        let matrices = spartan_outer_constraints::<F>();
        let columns: Vec<usize> = spartan_outer_opening_columns();
        let mut az_weights = [Vec::new(), Vec::new()];
        let mut bz_weights = [Vec::new(), Vec::new()];
        let mut az_constant = [F::zero(); 2];
        let mut bz_constant = [F::zero(); 2];
        for (index, stream) in [F::zero(), F::one()].into_iter().enumerate() {
            let weights = spartan_outer_row_weights(uniskip_challenge, stream)?;
            let weighted = matrices.weighted_columns(&weights, &columns)?;
            az_weights[index] = weighted.a;
            bz_weights[index] = weighted.b;
            let constants = matrices.public_column_contributions(&weights, 0, F::one())?;
            az_constant[index] = constants.a;
            bz_constant[index] = constants.b;
        }
        Ok(DerivedWeights {
            az_weights,
            bz_weights,
            az_constant,
            bz_constant,
        })
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.challenges.bound();
        let gruen_round = self
            .split_eq
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?;
        if let OuterTables::Dense { az, bz } = &mut self.tables {
            az.bind_pair(bz, challenge, self.challenges.total() - 1, &mut self.purged);
        }
        gruen_round.bind(challenge);
        self.challenges.push(challenge);
        self.pending_endpoints = None;
        Ok(())
    }

    /// The output claims from the R1CS inputs' values at the bound cycle
    /// point, in `SPARTAN_OUTER_R1CS_INPUTS` order.
    fn claims_from(
        &self,
        claimed: Vec<F>,
        inputs: &SumcheckInputClaims<F, OuterRemainder<F>>,
    ) -> Result<SumcheckOutputClaims<F, OuterRemainder<F>>, SumcheckKernelError<F>> {
        let ids = self.opening_ids.iter().copied();
        #[cfg(feature = "field-inline")]
        let ids = ids.map(ComposedOpeningId::from);
        let claims: BTreeMap<OpeningIdOf<F, OuterRemainder<F>>, F> = ids.zip(claimed).collect();
        #[cfg(feature = "field-inline")]
        let claims: BTreeMap<_, _> = claims
            .into_iter()
            .chain(
                field_outer_output_openings()
                    .into_iter()
                    .map(ComposedOpeningId::from)
                    .zip(self.field_claimed_inputs(&self.cycle_weights())),
            )
            .collect();
        SumcheckOutputClaims::<F, OuterRemainder<F>>::from_opening_values(|id| {
            claims.get(id).copied().or_else(|| inputs.resolve_input(id))
        })
        .map_err(SumcheckKernelError::from)
    }

    fn cycle_weights(&self) -> PrefixCycleWeights<F> {
        let reversed = self.cycle_point();
        let _span = tracing::info_span!("SpartanOuter::claimed_input_weights").entered();
        PrefixCycleWeights::new(&reversed, self.prefix_cycles)
    }

    fn cycle_point(&self) -> Vec<F> {
        self.challenges.as_slice()[1..]
            .iter()
            .rev()
            .copied()
            .collect()
    }

    #[tracing::instrument(skip_all, name = "SpartanOuter::claimed_inputs")]
    fn claimed_inputs(&self, weights: &PrefixCycleWeights<F>) -> Result<Vec<F>, WitnessError> {
        let access = self.rows.access();
        let blocks = weights.blocks();
        let block = |index: usize| -> Result<Vec<F>, WitnessError> {
            let block = weights.block(index);
            let mut accumulator = ClaimAccumulator::<F>::default();
            for (t, &weight) in (block.start..).zip(block.inner) {
                let row = access.row(t)?;
                accumulator.add_row(weight, &row);
            }
            let mut values = accumulator.finish();
            block.scale(&mut values);
            Ok(values)
        };
        let _span = tracing::info_span!("SpartanOuter::claimed_input_walk").entered();
        try_par_sum_vecs(blocks, VARIABLE_COUNT, block)
    }

    /// The field-inline opening values at the bound cycle point: one eq-weighted walk
    /// over the sparse field-inline rows (columns in
    /// `FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUTS` order — the appendage order the
    /// composed remainder relation folds).
    #[cfg(feature = "field-inline")]
    fn field_claimed_inputs(&self, weights: &PrefixCycleWeights<F>) -> Vec<F> {
        map_reduce_chunks(
            self.field_rows.len(),
            1 << 12,
            |range| {
                let mut values = [F::zero(); FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUT_COUNT];
                for (cycle, row) in &self.field_rows[range] {
                    let weight = weights.evaluate(*cycle);
                    for (value, column) in values.iter_mut().zip(row.columns()) {
                        *value += weight * column;
                    }
                }
                values
            },
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
            || [F::zero(); FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUT_COUNT],
        )
        .to_vec()
    }
}

const VARIABLE_COUNT: usize = SPARTAN_OUTER_R1CS_INPUTS.len();
/// The circuit flags close `SPARTAN_OUTER_R1CS_INPUTS`, in `CIRCUIT_FLAGS` order.
const FLAG_INPUT_BASE: usize = VARIABLE_COUNT - NUM_CIRCUIT_FLAGS;

/// Which canonical inputs are boolean-valued: those stay on the small-scalar
/// accumulator, whose 5-limb (320-bit) window only has headroom when the
/// scalar sum stays tiny (Σ ≤ block size for 0/1 scalars). Word-valued
/// columns would overflow it — a full-range `u64` scalar puts a single term
/// at ~2^318 — so they go through the signed-product path instead.
const BOOLEAN_INPUT: [bool; VARIABLE_COUNT] = {
    let mut mask = [false; VARIABLE_COUNT];
    mask[3] = true; // ShouldBranch
    mask[17] = true; // NextIsVirtual
    mask[18] = true; // NextIsFirstInSequence
    let mut flag = FLAG_INPUT_BASE;
    while flag < VARIABLE_COUNT {
        mask[flag] = true;
        flag += 1;
    }
    mask
};

struct ClaimAccumulator<F: JoltField> {
    small: Vec<<F as WithAccumulator>::SmallScalarAccumulator>,
    wide: Vec<<F as WithAccumulator>::SignedProductAccumulator>,
}

impl<F: JoltField> Default for ClaimAccumulator<F> {
    fn default() -> Self {
        Self {
            small: vec![Default::default(); VARIABLE_COUNT],
            wide: vec![Default::default(); VARIABLE_COUNT],
        }
    }
}

impl<F: JoltField> ClaimAccumulator<F> {
    fn add_row(&mut self, weight: F, row: &SpartanOuterRow) {
        let mut flag = |index: usize, value: bool| {
            self.small[index].fmadd_u64(weight, u64::from(value));
        };
        flag(3, row.should_branch.0);
        flag(17, row.next_is_virtual.0);
        flag(18, row.next_is_first_in_sequence.0);
        for (offset, circuit_flag) in CIRCUIT_FLAGS.into_iter().enumerate() {
            flag(FLAG_INPUT_BASE + offset, row.circuit_flags[circuit_flag]);
        }

        let mut word = |index: usize, magnitude: u128, is_positive: bool| {
            if let Ok(magnitude) = u64::try_from(magnitude) {
                self.wide[index].fmadd_signed_u64(weight, magnitude, is_positive);
            } else {
                self.wide[index].fmadd_s256(
                    weight,
                    &S256::new(
                        [magnitude as u64, (magnitude >> 64) as u64, 0, 0],
                        is_positive,
                    ),
                );
            }
        };
        word(0, u128::from(row.left_instruction_input.0), true);
        word(4, u128::from(row.pc.0), true);
        word(5, u128::from(row.unexpanded_pc.0), true);
        word(7, u128::from(row.ram_address.0), true);
        word(8, u128::from(row.rs1_value.0), true);
        word(9, u128::from(row.rs2_value.0), true);
        word(10, u128::from(row.rd_write_value.0), true);
        word(11, u128::from(row.ram_read_value.0), true);
        word(12, u128::from(row.ram_write_value.0), true);
        word(13, u128::from(row.left_lookup_operand.0), true);
        word(15, u128::from(row.next_unexpanded_pc.0), true);
        word(16, u128::from(row.next_pc.0), true);
        word(19, u128::from(row.lookup_output.0), true);

        let product_limbs = row.product.0.magnitude_limbs();
        word(
            1,
            row.right_instruction_input.0.unsigned_abs(),
            row.right_instruction_input.0 >= 0,
        );
        word(
            2,
            (u128::from(product_limbs[1]) << 64) | u128::from(product_limbs[0]),
            row.product.0.is_positive,
        );
        word(6, row.imm.0.unsigned_abs(), row.imm.0 >= 0);
        word(14, row.right_lookup_operand.0, true);
    }

    fn finish(self) -> Vec<F> {
        self.small
            .into_iter()
            .zip(self.wide)
            .zip(BOOLEAN_INPUT)
            .map(|((small, wide), boolean)| {
                if boolean {
                    small.reduce()
                } else {
                    wide.reduce()
                }
            })
            .collect()
    }
}

impl<F: JoltField> OuterRemainderKernel<F> {
    fn advance(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
        #[cfg(not(feature = "field-inline"))] scanner: Option<&dyn OuterScanner<F>>,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        if let OuterTables::Streamed { dense_round } = self.tables {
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
                            "outer scanner must return q(1) exactly for a singular hint",
                        );
                    }
                    SpartanRound::Dense(values) => {
                        let [az, bz] = PrefixColumn::scanned(values, eq)?;
                        self.tables = OuterTables::Dense { az, bz };
                    }
                }
            }
        }
        match &self.tables {
            OuterTables::Streamed { .. } => Ok(self.streamed_round(round, previous_claim)?),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            OuterTables::Offloaded => Err(SumcheckError::MissingEvaluationSource {
                kind: "Spartan outer tables held by a backend",
            }
            .into()),
            OuterTables::Dense { az, bz } => {
                let endpoints = self
                    .pending_endpoints
                    .take()
                    .unwrap_or_else(|| az.product_endpoints(bz, &self.split_eq));
                self.message(round, previous_claim, endpoints, || {
                    az.product_at_one(bz, &self.split_eq)
                })
            }
        }
    }

    fn message(
        &self,
        round: usize,
        previous_claim: F,
        (zero, infinity): (F, F),
        at_one: impl FnOnce() -> F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let gruen = self.split_eq.round().ok_or_else(|| eq_round_error(round))?;
        Ok(gruen.checked_cubic(zero, infinity, previous_claim, round, at_one)?)
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for OuterRemainderKernel<F> {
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

impl<F: JoltField> SumcheckKernel<F> for OuterRemainderKernel<F> {
    type Relation = OuterRemainder<F>;

    #[cfg(feature = "field-inline")]
    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        session.park(FieldSpartanCarry(std::mem::take(&mut self.field_rows)));
        crate::mem::drop_in_background_thread(self);
    }

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let weights = self.cycle_weights();
        let claimed =
            self.claimed_inputs(&weights)
                .map_err(|_| SumcheckKernelError::InvariantViolation {
                    reason: "outer opening walk re-extraction failed after the rounds",
                })?;
        self.claims_from(claimed, inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        // The stream challenge binds the per-stream weight pairs; the split-eq
        // scalar is the fully bound TauKernel — both from the kernel's own
        // state, cross-checked against the verifier's coefficient build.
        let stream = self.challenges.as_slice()[0];
        let blend = |pair: [&F; 2]| *pair[0] + stream * (*pair[1] - *pair[0]);
        let variable_count = self.derived.az_weights[0].len();
        let ids = std::iter::once(SpartanOuterPublic::TauKernel)
            .chain((0..variable_count).map(SpartanOuterPublic::AzWeight))
            .chain((0..variable_count).map(SpartanOuterPublic::BzWeight))
            .chain([
                SpartanOuterPublic::AzConstant,
                SpartanOuterPublic::BzConstant,
            ]);
        for public_id in ids {
            let id = JoltDerivedId::from(public_id);
            let got = match public_id {
                SpartanOuterPublic::TauKernel => self.split_eq.current_scalar(),
                SpartanOuterPublic::AzWeight(index) => blend([
                    &self.derived.az_weights[0][index],
                    &self.derived.az_weights[1][index],
                ]),
                SpartanOuterPublic::BzWeight(index) => blend([
                    &self.derived.bz_weights[0][index],
                    &self.derived.bz_weights[1][index],
                ]),
                SpartanOuterPublic::AzConstant => {
                    blend([&self.derived.az_constant[0], &self.derived.az_constant[1]])
                }
                SpartanOuterPublic::BzConstant => {
                    blend([&self.derived.bz_constant[0], &self.derived.bz_constant[1]])
                }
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
mod tests;
