//! Fold B's constraint coefficients once, before applying them to each native row.
use super::{DerivedWeights, SpartanOuterRow};
use crate::KernelError;
use jolt_claims::protocols::composed::r1cs::{
    rv64::{
        V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC, V_FLAG_IS_COMPRESSED, V_IMM, V_LEFT_INSTRUCTION_INPUT,
        V_LEFT_LOOKUP_OPERAND, V_LOOKUP_OUTPUT, V_NEXT_PC, V_NEXT_UNEXPANDED_PC, V_PC, V_PRODUCT,
        V_RAM_ADDRESS, V_RAM_READ_VALUE, V_RAM_WRITE_VALUE, V_RD_WRITE_VALUE,
        V_RIGHT_INSTRUCTION_INPUT, V_RIGHT_LOOKUP_OPERAND, V_RS1_VALUE, V_RS2_VALUE,
        V_UNEXPANDED_PC,
    },
    spartan_outer_opening_columns,
};
use jolt_field::signed::S256;
use jolt_field::{Accumulator as _, JoltField, WithAccumulator};
use jolt_riscv::CircuitFlags;

#[inline]
fn fmadd_word<F: JoltField>(
    sum: &mut <F as WithAccumulator>::SignedProductAccumulator,
    weight: F,
    magnitude: u128,
    is_positive: bool,
) {
    if let Ok(magnitude) = u64::try_from(magnitude) {
        sum.fmadd_signed_u64(weight, magnitude, is_positive);
    } else if let Ok(value) = i128::try_from(magnitude) {
        sum.fmadd_i128(weight, if is_positive { value } else { -value });
    } else {
        sum.fmadd_s256(
            weight,
            &S256::new(
                [magnitude as u64, (magnitude >> 64) as u64, 0, 0],
                is_positive,
            ),
        );
    }
}

const FIRST_COLUMNS: [usize; 11] = [
    V_RAM_ADDRESS,
    V_RAM_READ_VALUE,
    V_RAM_WRITE_VALUE,
    V_RD_WRITE_VALUE,
    V_RS2_VALUE,
    V_LEFT_LOOKUP_OPERAND,
    V_LEFT_INSTRUCTION_INPUT,
    V_LOOKUP_OUTPUT,
    V_NEXT_UNEXPANDED_PC,
    V_NEXT_PC,
    V_PC,
];
// Second-group columns whose native values fit in a `u64`.
const SECOND_WORD_COLUMNS: [usize; 7] = [
    V_RAM_ADDRESS,
    V_RS1_VALUE,
    V_LOOKUP_OUTPUT,
    V_LEFT_INSTRUCTION_INPUT,
    V_RD_WRITE_VALUE,
    V_UNEXPANDED_PC,
    V_NEXT_UNEXPANDED_PC,
];
// Second-group columns with signed or 128-bit native values.
const SECOND_WIDE_COLUMNS: [usize; 4] = [
    V_RIGHT_LOOKUP_OPERAND,
    V_RIGHT_INSTRUCTION_INPUT,
    V_PRODUCT,
    V_IMM,
];
const UNSUPPORTED_COLUMN: &str =
    "Spartan outer B matrix uses a column the native fold does not read";

pub(super) struct PreparedBFolds<F: JoltField> {
    first: [F; 11],
    second_word: [F; 7],
    second_wide: [F; 4],
    first_constant: [F; 2],
    second_constant: [F; 4],
}
impl<F: JoltField> PreparedBFolds<F> {
    pub(super) fn new(derived: &DerivedWeights<F>) -> Result<Self, KernelError<F>> {
        // Reuse the canonical matrix's already-combined coefficients. No second
        // list of constraint formulas or assumptions about satisfying rows.
        let unsupported = || KernelError::InvariantViolation {
            reason: UNSUPPORTED_COLUMN,
        };
        let columns = spartan_outer_opening_columns();
        if derived
            .bz_weights
            .iter()
            .any(|weights| weights.len() != columns.len())
        {
            return Err(unsupported());
        }
        for (stream, weights) in derived.bz_weights.iter().enumerate() {
            for (&column, &weight) in columns.iter().zip(weights) {
                let supported = column == V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC
                    || if stream == 0 {
                        FIRST_COLUMNS.contains(&column)
                    } else {
                        SECOND_WORD_COLUMNS.contains(&column)
                            || SECOND_WIDE_COLUMNS.contains(&column)
                            || column == V_FLAG_IS_COMPRESSED
                    };
                if !supported && weight != F::zero() {
                    return Err(unsupported());
                }
            }
        }
        let weight = |stream: usize, column: usize| {
            columns
                .iter()
                .position(|&candidate| candidate == column)
                .map(|index| derived.bz_weights[stream][index])
                .ok_or_else(unsupported)
        };
        let mut first = [F::zero(); 11];
        let mut second_word = [F::zero(); 7];
        let mut second_wide = [F::zero(); 4];
        for (slot, &column) in first.iter_mut().zip(&FIRST_COLUMNS) {
            *slot = weight(0, column)?;
        }
        for (slot, &column) in second_word.iter_mut().zip(&SECOND_WORD_COLUMNS) {
            *slot = weight(1, column)?;
        }
        for (slot, &column) in second_wide.iter_mut().zip(&SECOND_WIDE_COLUMNS) {
            *slot = weight(1, column)?;
        }
        let first_d = weight(0, V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC)?;
        let second_d = weight(1, V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC)?;
        let second_c = weight(1, V_FLAG_IS_COMPRESSED)?;
        Ok(Self {
            first,
            second_word,
            second_wide,
            first_constant: [derived.bz_constant[0], derived.bz_constant[0] + first_d],
            second_constant: std::array::from_fn(|index| {
                derived.bz_constant[1]
                    + if index & 1 != 0 { second_d } else { F::zero() }
                    + if index & 2 != 0 { second_c } else { F::zero() }
            }),
        })
    }
    #[inline(never)]
    pub(super) fn fold(&self, row: &SpartanOuterRow) -> [F; 2] {
        let d = usize::from(row.circuit_flags[CircuitFlags::DoNotUpdateUnexpandedPC]);
        let c = usize::from(row.circuit_flags[CircuitFlags::IsCompressed]);
        // Defer the u64 scalar products on both Fr and Fp128. Fr's general
        // accumulator would reduce each product separately.
        let mut first = <F as WithAccumulator>::SignedProductAccumulator::default();
        first.add(self.first_constant[d]);
        for (&w, v) in self.first.iter().zip(first_words(row)) {
            if v != 0 {
                first.fmadd_u64(w, v);
            }
        }
        let mut second = <F as WithAccumulator>::SignedProductAccumulator::default();
        second.add(self.second_constant[d + 2 * c]);
        for (&w, v) in self.second_word.iter().zip(second_words(row)) {
            if v != 0 {
                second.fmadd_u64(w, v);
            }
        }
        for (&w, (v, negative)) in self.second_wide.iter().zip(second_wides(row)) {
            if v != 0 {
                fmadd_word(&mut second, w, v, !negative);
            }
        }
        [first.reduce(), second.reduce()]
    }
}

/// The row's values of `FIRST_COLUMNS`, in order.
#[inline]
fn first_words(row: &SpartanOuterRow) -> [u64; 11] {
    [
        row.ram_address.0,
        row.ram_read_value.0,
        row.ram_write_value.0,
        row.rd_write_value.0,
        row.rs2_value.0,
        row.left_lookup_operand.0,
        row.left_instruction_input.0,
        row.lookup_output.0,
        row.next_unexpanded_pc.0,
        row.next_pc.0,
        row.pc.0,
    ]
}

/// The row's values of `SECOND_WORD_COLUMNS`, in order.
#[inline]
fn second_words(row: &SpartanOuterRow) -> [u64; 7] {
    [
        row.ram_address.0,
        row.rs1_value.0,
        row.lookup_output.0,
        row.left_instruction_input.0,
        row.rd_write_value.0,
        row.unexpanded_pc.0,
        row.next_unexpanded_pc.0,
    ]
}

/// The row's values of `SECOND_WIDE_COLUMNS`, in order, as
/// `(magnitude, is_negative)`.
#[inline]
fn second_wides(row: &SpartanOuterRow) -> [(u128, bool); 4] {
    let [lo, hi] = row.product.0.magnitude_limbs();
    [
        (row.right_lookup_operand.0, false),
        (
            row.right_instruction_input.0.unsigned_abs(),
            row.right_instruction_input.0 < 0,
        ),
        (
            u128::from(lo) + (u128::from(hi) << 64),
            !row.product.0.is_positive,
        ),
        (row.imm.0.unsigned_abs(), row.imm.0 < 0),
    ]
}

/// The word columns either stream's B rows read: `FIRST_COLUMNS` and
/// `SECOND_WORD_COLUMNS` with their five common columns listed once.
const INPUT_WORD_COLUMNS: [usize; 13] = [
    V_RAM_ADDRESS,
    V_RAM_READ_VALUE,
    V_RAM_WRITE_VALUE,
    V_RD_WRITE_VALUE,
    V_RS1_VALUE,
    V_RS2_VALUE,
    V_LEFT_LOOKUP_OPERAND,
    V_LEFT_INSTRUCTION_INPUT,
    V_LOOKUP_OUTPUT,
    V_UNEXPANDED_PC,
    V_NEXT_UNEXPANDED_PC,
    V_NEXT_PC,
    V_PC,
];

#[inline]
fn input_words(row: &SpartanOuterRow) -> [u64; 13] {
    [
        row.ram_address.0,
        row.ram_read_value.0,
        row.ram_write_value.0,
        row.rd_write_value.0,
        row.rs1_value.0,
        row.rs2_value.0,
        row.left_lookup_operand.0,
        row.left_instruction_input.0,
        row.lookup_output.0,
        row.unexpanded_pc.0,
        row.next_unexpanded_pc.0,
        row.next_pc.0,
        row.pc.0,
    ]
}

/// Weighted sums, over a set of rows, of every input the two streams' B rows
/// read: what the uni-skip pass keeps per guard group in place of the B rows'
/// own sums. One weight per row serves both streams, whose cycle weights
/// differ by a constant factor.
#[derive(Default)]
pub(super) struct InputSums<F: JoltField> {
    weight: <F as WithAccumulator>::SumAccumulator,
    do_not_update: <F as WithAccumulator>::SumAccumulator,
    is_compressed: <F as WithAccumulator>::SumAccumulator,
    words: [<F as WithAccumulator>::SignedProductAccumulator; 13],
    wides: [<F as WithAccumulator>::SignedProductAccumulator; 4],
}

impl<F: JoltField> InputSums<F> {
    /// Whether the sums cover matrix column `column`.
    pub(super) fn reads(column: usize) -> bool {
        column == V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC
            || column == V_FLAG_IS_COMPRESSED
            || INPUT_WORD_COLUMNS.contains(&column)
            || SECOND_WIDE_COLUMNS.contains(&column)
    }

    #[inline]
    pub(super) fn add(&mut self, row: &SpartanOuterRow, weight: F) {
        self.weight.add(weight);
        if row.circuit_flags[CircuitFlags::DoNotUpdateUnexpandedPC] {
            self.do_not_update.add(weight);
        }
        if row.circuit_flags[CircuitFlags::IsCompressed] {
            self.is_compressed.add(weight);
        }
        for (sum, v) in self.words.iter_mut().zip(input_words(row)) {
            if v != 0 {
                sum.fmadd_u64(weight, v);
            }
        }
        for (sum, (v, negative)) in self.wides.iter_mut().zip(second_wides(row)) {
            if v != 0 {
                fmadd_word(sum, weight, v, !negative);
            }
        }
    }

    /// The summed weight and each covered column's weighted sum.
    pub(super) fn finish(self) -> (F, Vec<(usize, F)>) {
        let mut sums = vec![
            (
                V_FLAG_DO_NOT_UPDATE_UNEXPANDED_PC,
                self.do_not_update.reduce(),
            ),
            (V_FLAG_IS_COMPRESSED, self.is_compressed.reduce()),
        ];
        sums.extend(
            INPUT_WORD_COLUMNS
                .into_iter()
                .zip(self.words.map(|sum| sum.reduce())),
        );
        sums.extend(
            SECOND_WIDE_COLUMNS
                .into_iter()
                .zip(self.wides.map(|sum| sum.reduce())),
        );
        (self.weight.reduce(), sums)
    }
}
