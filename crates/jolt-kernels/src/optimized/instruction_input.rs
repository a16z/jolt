//! Optimized instruction input virtualization (stage 3).
//!
//! `GruenSplitEqPolynomial` factors the eq term out of
//! `eq(r_product, j) · ((is_rs2·rs2 + is_imm·imm + is_rd·rd) + γ·(is_rs1·rs1 + is_pc·upc))(j)`.
//!
//! Round 0 evaluates native integer rows. Early binds retain Boolean flags as
//! packed bit patterns and materialize only operands. The constant suffix
//! contributes its summed equality weight. The bound eq scalar is checked
//! against the verifier.

use crate::optimized::support::eq_round_error;
mod flags;
mod native;
mod streaming;

use flags::PackedFlags;
use native::NativePairSums;
pub use streaming::StreamingInstructionInput;

use jolt_claims::protocols::jolt::relations::instruction::InstructionInputOutputClaims;
use jolt_claims::protocols::jolt::{InstructionInputPublic, JoltDerivedId};
use jolt_field::{Accumulator as _, JoltField};
use jolt_poly::{bind_prefix_in_place, BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_riscv::InstructionFlags;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage3::outputs::InstructionInput;
use jolt_witness::witnesses::{
    Imm, InstructionFlag, RdWriteValue, Rs1Value, Rs2Value, ToField, UnexpandedPc,
};
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::support::{
    fold_out_in_prefix_with_threshold, pin_derived_term, BundleStore, GruenRoundMessage,
    RoundProgress,
};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// The ten operand/flag tables, in output-claim declaration order:
/// `[is_rs1, rs1, is_pc, upc, is_rs2, rs2, is_imm, imm, is_rd, rd]`.
const NUM_TABLES: usize = 10;

use crate::mem::purge_retained_memory;

const LATE_PURGE_ROUNDS: usize = 8;

#[cfg(feature = "parallel")]
const MATERIALIZE_CHUNK: usize = 1 << 12;

/// Below this pair count, dense sumcheck rounds run serially on the calling
/// thread to avoid Rayon synchronization against concurrent head-start work.
const SERIAL_DENSE_PAIR_CUTOFF: usize = 1 << 13;

fn bind_prefix_serial_in_place<F: JoltField>(values: &mut Vec<F>, scalar: F, boundary: F) {
    let n = values.len();
    if n == 0 {
        return;
    }
    let pairs = n / 2;
    for k in 0..pairs {
        let lo = values[2 * k];
        let hi = values[2 * k + 1];
        values[k] = scalar.mul_add(hi - lo, lo);
    }
    if !n.is_multiple_of(2) {
        let lo = values[n - 1];
        values[pairs] = scalar.mul_add(boundary - lo, lo);
    }
    values.truncate(n.div_ceil(2));
}

/// One cycle's ten operand/flag values as native scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
pub struct InstructionInputRow {
    #[opening(InstructionFlags(InstructionFlags::LeftOperandIsRs1Value))]
    pub is_rs1: InstructionFlag,
    pub rs1_value: Rs1Value,
    #[opening(InstructionFlags(InstructionFlags::LeftOperandIsPC))]
    pub is_pc: InstructionFlag,
    pub unexpanded_pc: UnexpandedPc,
    #[opening(InstructionFlags(InstructionFlags::RightOperandIsRs2Value))]
    pub is_rs2: InstructionFlag,
    pub rs2_value: Rs2Value,
    #[opening(InstructionFlags(InstructionFlags::RightOperandIsImm))]
    pub is_imm: InstructionFlag,
    pub imm: Imm,
    #[opening(InstructionFlags(InstructionFlags::RightOperandIsRdWriteValue))]
    pub is_rd: InstructionFlag,
    pub rd_write_value: RdWriteValue,
}

impl InstructionInputRow {
    fn flags(&self) -> [bool; 5] {
        [
            self.is_rs1.0,
            self.is_pc.0,
            self.is_rs2.0,
            self.is_imm.0,
            self.is_rd.0,
        ]
    }

    fn operands<F: JoltField>(&self) -> [F; 5] {
        [
            self.rs1_value.to_field(),
            self.unexpanded_pc.to_field(),
            self.rs2_value.to_field(),
            self.imm.to_field(),
            self.rd_write_value.to_field(),
        ]
    }

    #[inline]
    pub(crate) fn field_values<F: JoltField>(&self) -> [F; NUM_TABLES] {
        [
            self.is_rs1.to_field(),
            self.rs1_value.to_field(),
            self.is_pc.to_field(),
            self.unexpanded_pc.to_field(),
            self.is_rs2.to_field(),
            self.rs2_value.to_field(),
            self.is_imm.to_field(),
            self.imm.to_field(),
            self.is_rd.to_field(),
            self.rd_write_value.to_field(),
        ]
    }
}

pub struct OptimizedInstructionInput;

impl OptimizedInstructionInput {
    /// Reservation over `prefix_cycles` cycles before the constant suffix,
    /// or `None` past `usize::MAX`. All five operand tables are charged at
    /// their first-bind capacity throughout; binding in place can retain it.
    /// Each bind also reserves its bound half for a possible `shrink_to_fit`
    /// copy, then the old and new packed words and lookup tables together.
    /// Saturation replaces the packed flags with five field columns.
    /// Not counted: the row store, a handle on the witness's rows when it has
    /// one; the split-eq tables. These are allocation bounds, not live sizes.
    pub fn peak_bytes<F: JoltField>(prefix_cycles: usize) -> Option<usize> {
        let bytes = |field: usize, words: usize| {
            field
                .checked_mul(size_of::<F>())?
                .checked_add(words.checked_mul(size_of::<u128>())?)
        };
        let mut len = prefix_cycles.div_ceil(2);
        let capacity = len;
        let mut bits = PackedFlags::<F>::FIRST_BITS;
        let mut peak = 0usize;
        loop {
            let lut = 1usize << bits;
            let bound = len.div_ceil(2);
            let buffer = len.div_ceil(2);
            let operands = capacity.checked_mul(NUM_TABLES / 2)?;
            peak = peak.max(bytes(operands.checked_add(buffer)?.checked_add(lut)?, len)?);
            if bits == PackedFlags::<F>::SATURATED_BITS {
                let flags = bound.checked_mul(NUM_TABLES / 2)?;
                return Some(peak.max(bytes(operands.checked_add(flags)?.checked_add(lut)?, len)?));
            }
            let words = len.checked_add(bound)?;
            peak = peak.max(bytes(operands.checked_add(lut + lut * lut)?, words)?);
            len = bound;
            bits *= 2;
        }
    }
}

impl<F: JoltField> PrepareKernel<F, InstructionInput<F>> for OptimizedInstructionInput {
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionInput<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionInput<F>>>, KernelError<F>> {
        let r_product = inputs.relation.product_remainder_opening_point();
        let rows = BundleStore::resolve(witness, 1usize << r_product.len())?;
        Ok(Box::new(OptimizedInstructionInputKernel::new(
            r_product,
            rows,
            inputs.challenges.gamma,
        )?))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum InputState<F: JoltField> {
    Native(BundleStore<InstructionInputRow>),
    Packed {
        operands: [Vec<F>; 5],
        flags: PackedFlags<F>,
    },
    Dense(Vec<Vec<F>>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct OptimizedInstructionInputKernel<F: JoltField> {
    progress: RoundProgress,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma: F,
    state: InputState<F>,
    prefix_len: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    tail: [F; NUM_TABLES],
    gruen: GruenSplitEqPolynomial<F>,
}

fn row_extraction_error<F: JoltField>(_: WitnessError) -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource {
        kind: "instruction input operand row",
    }
}

fn operand_product<F: JoltField>(values: &[F; NUM_TABLES], gamma: F) -> F {
    let right = values[4] * values[5] + values[6] * values[7] + values[8] * values[9];
    let left = values[0] * values[1] + values[2] * values[3];
    right + gamma * left
}

impl<F: JoltField> OptimizedInstructionInputKernel<F> {
    pub(crate) fn new(
        r_product: &[F],
        rows: BundleStore<InstructionInputRow>,
        gamma: F,
    ) -> Result<Self, KernelError<F>> {
        let log_t = r_product.len();
        if let BundleStore::Retained(rows) = &rows {
            if rows.len() != 1 << log_t {
                return Err(KernelError::TableSizeMismatch {
                    table: "instruction input operand rows".to_owned(),
                    expected: 1 << log_t,
                    got: rows.len(),
                });
            }
        }
        let tail = rows.access().row((1 << log_t) - 1)?;
        let prefix_len = rows.access().constant_suffix_start(1 << log_t)?;
        Ok(Self {
            prefix_len,
            tail: tail.field_values(),
            progress: RoundProgress::new(log_t),
            gamma,
            state: InputState::Native(rows),
            gruen: GruenSplitEqPolynomial::new(r_product, BindingOrder::LowToHigh),
        })
    }

    /// The kernel resumed after a device ran `bound_rounds` rounds, passing
    /// its already-bound split-eq state and the active prefix (`0..prefix_len`,
    /// with implicit zero suffix) of all ten tables in output-claim order.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn resume_dense_prefix(
        gruen: GruenSplitEqPolynomial<F>,
        gamma: F,
        total_rounds: usize,
        bound_rounds: usize,
        prefix_len: usize,
        tables: Vec<Vec<F>>,
    ) -> Result<Self, KernelError<F>> {
        let remaining = total_rounds.checked_sub(bound_rounds);
        if tables.len() != NUM_TABLES
            || remaining.is_none_or(|remaining| {
                prefix_len > (1usize << remaining)
                    || tables.iter().any(|table| table.len() != prefix_len)
            })
        {
            return Err(KernelError::InvariantViolation {
                reason: "instruction input dense handoff has the wrong shape",
            });
        }
        let mut progress = RoundProgress::new(total_rounds);
        for _ in 0..bound_rounds {
            progress.advance();
        }
        Ok(Self {
            prefix_len,
            tail: [F::zero(); NUM_TABLES],
            progress,
            gamma,
            state: InputState::Dense(tables),
            gruen,
        })
    }

    /// Constant and leading coefficients of the native quadratic, with its
    /// endpoint at one when the equality factor cannot recover it.
    fn native_q_terms<const TERMS: usize>(
        &self,
        rows: &BundleStore<InstructionInputRow>,
    ) -> Result<[F; TERMS], WitnessError> {
        const { assert!(TERMS == 2 || TERMS == 3) };
        let access = rows.access();
        let e_out = self.gruen.e_out_current();
        let e_in = self.gruen.e_in_current();
        let in_len = e_in.len();
        let gamma = self.gamma;
        let pairs = self.prefix_len.div_ceil(2);
        let outer_len = pairs.div_ceil(in_len);

        let block = |x_out: usize| -> Result<[F; TERMS], WitnessError> {
            let mut sums = NativePairSums::new();
            let inner_len = (pairs - x_out * in_len).min(in_len);
            for (x_in, &e_in) in e_in[..inner_len].iter().enumerate() {
                let y = x_out * in_len + x_in;
                sums.add(&access.row(2 * y)?, &access.row(2 * y + 1)?, e_in);
            }
            Ok(sums.finish(e_out[x_out], gamma))
        };
        let merge = |mut a: [F; TERMS], b: [F; TERMS]| {
            for (a, b) in a.iter_mut().zip(&b) {
                *a += *b;
            }
            a
        };

        #[cfg(feature = "parallel")]
        {
            (0..outer_len)
                .into_par_iter()
                .map(block)
                .try_reduce(|| [F::zero(); TERMS], |a, b| Ok(merge(a, b)))
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut folded = [F::zero(); TERMS];
            for x_out in 0..outer_len {
                folded = merge(folded, block(x_out)?);
            }
            Ok(folded)
        }
    }

    /// Sum the quadratic's constant and leading coefficients directly. The
    /// current sumcheck claim supplies its remaining coefficient through the
    /// same Gruen reconstruction used by other quadratic kernels.
    fn bound_message(
        &self,
        pair_at: impl Fn(usize, usize) -> (F, F) + Sync,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let pairs = self.prefix_len.div_ceil(2);
        let threshold = SERIAL_DENSE_PAIR_CUTOFF + 1;
        let coefficients = fold_out_in_prefix_with_threshold(
            &self.gruen,
            pairs,
            threshold,
            || [F::Accumulator::default(); 4],
            |lanes, row, _x_in, e_in| {
                let mut inner = [F::Accumulator::default(); 4];
                for pair in 0..5 {
                    let (flag_0, flag_1) = pair_at(2 * pair, row);
                    let (value_0, value_1) = pair_at(2 * pair + 1, row);
                    let offset = if pair < 2 { 0 } else { 2 };
                    inner[offset].fmadd(flag_0, value_0);
                    inner[offset + 1].fmadd(flag_1 - flag_0, value_1 - value_0);
                }
                for (lane, inner) in lanes.iter_mut().zip(inner) {
                    lane.fmadd(e_in, inner.reduce());
                }
            },
            |_x_out, e_out, [left_0, left_2, right_0, right_2]| {
                [
                    e_out * (right_0.reduce() + self.gamma * left_0.reduce()),
                    e_out * (right_2.reduce() + self.gamma * left_2.reduce()),
                ]
            },
            |a, b| [a[0] + b[0], a[1] + b[1]],
        );
        let suffix = self.gruen.suffix_weight(pairs) * operand_product(&self.tail, self.gamma);
        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(
                coefficients[0] + suffix,
                coefficients[1],
                previous_claim,
                round,
                || {
                    suffix
                        + fold_out_in_prefix_with_threshold(
                            &self.gruen,
                            pairs,
                            threshold,
                            F::Accumulator::default,
                            |sum, row, _x_in, e_in| {
                                let values = core::array::from_fn(|i| pair_at(i, row).1);
                                sum.fmadd(e_in, operand_product(&values, self.gamma));
                            },
                            |_x_out, e_out, sum| e_out * sum.reduce(),
                            |a, b| a + b,
                        )
                },
            )
    }

    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        match &self.state {
            InputState::Native(rows) => {
                let gruen_round = self.gruen.round().ok_or_else(|| eq_round_error(round))?;
                let suffix = self.gruen.suffix_weight(self.prefix_len.div_ceil(2))
                    * operand_product(&self.tail, self.gamma);
                if gruen_round.linear_evals().1.is_zero() {
                    let [q_zero, q_leading, q_one] = self
                        .native_q_terms::<3>(rows)
                        .map_err(row_extraction_error)?;
                    gruen_round.checked_cubic(
                        q_zero + suffix,
                        q_leading,
                        previous_claim,
                        round,
                        || q_one + suffix,
                    )
                } else {
                    let [q_zero, q_leading] = self
                        .native_q_terms::<2>(rows)
                        .map_err(row_extraction_error)?;
                    // The nonzero equality factor recovers q(1) from the claim.
                    gruen_round.checked_cubic(
                        q_zero + suffix,
                        q_leading,
                        previous_claim,
                        round,
                        F::zero,
                    )
                }
            }
            InputState::Dense(tables) => self.bound_message(
                |i, row| {
                    (
                        tables[i][2 * row],
                        tables[i].get(2 * row + 1).copied().unwrap_or(self.tail[i]),
                    )
                },
                round,
                previous_claim,
            ),
            InputState::Packed { operands, flags } => self.bound_message(
                |i, row| {
                    if i % 2 == 0 {
                        (flags.value(i / 2, 2 * row), flags.value(i / 2, 2 * row + 1))
                    } else {
                        (
                            operands[i / 2][2 * row],
                            operands[i / 2]
                                .get(2 * row + 1)
                                .copied()
                                .unwrap_or(self.tail[i]),
                        )
                    }
                },
                round,
                previous_claim,
            ),
        }
    }

    fn materialize_half(
        rows: &BundleStore<InstructionInputRow>,
        challenge: F,
        half: usize,
        tail: [bool; 5],
    ) -> Result<InputState<F>, WitnessError> {
        let access = rows.access();
        let cell = |y: usize| -> Result<([F; 5], u128), WitnessError> {
            let even_row = access.row(2 * y)?;
            let odd_row = access.row(2 * y + 1)?;
            let word = PackedFlags::<F>::encode(even_row.flags(), odd_row.flags());
            let even = even_row.operands::<F>();
            let odd = odd_row.operands::<F>();
            Ok((
                core::array::from_fn(|i| even[i] + challenge * (odd[i] - even[i])),
                word,
            ))
        };

        let mut tables: [Vec<F>; 5] = core::array::from_fn(|_| unsafe_allocate_zero_vec(half));
        let mut words = vec![0u128; half];
        #[cfg(feature = "parallel")]
        {
            let [t0, t1, t2, t3, t4] = &mut tables;
            (
                t0.par_chunks_mut(MATERIALIZE_CHUNK),
                t1.par_chunks_mut(MATERIALIZE_CHUNK),
                t2.par_chunks_mut(MATERIALIZE_CHUNK),
                t3.par_chunks_mut(MATERIALIZE_CHUNK),
                t4.par_chunks_mut(MATERIALIZE_CHUNK),
                words.par_chunks_mut(MATERIALIZE_CHUNK),
            )
                .into_par_iter()
                .enumerate()
                .try_for_each(|(chunk_index, chunks)| -> Result<(), WitnessError> {
                    let base = chunk_index * MATERIALIZE_CHUNK;
                    let (c0, c1, c2, c3, c4, codes) = chunks;
                    for offset in 0..c0.len() {
                        let (values, word) = cell(base + offset)?;
                        c0[offset] = values[0];
                        c1[offset] = values[1];
                        c2[offset] = values[2];
                        c3[offset] = values[3];
                        c4[offset] = values[4];
                        codes[offset] = word;
                    }
                    Ok(())
                })?;
        }
        #[cfg(not(feature = "parallel"))]
        for y in 0..half {
            let (values, word) = cell(y)?;
            for (table, value) in tables.iter_mut().zip(values) {
                table[y] = value;
            }
            words[y] = word;
        }
        Ok(InputState::Packed {
            operands: tables,
            flags: PackedFlags::new(words, tail, challenge),
        })
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.progress.bound();
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        match &mut self.state {
            InputState::Native(rows) => {
                self.state = Self::materialize_half(
                    rows,
                    challenge,
                    self.prefix_len.div_ceil(2),
                    core::array::from_fn(|i| self.tail[2 * i] == F::one()),
                )
                .map_err(row_extraction_error)?;
                purge_retained_memory(self.progress.total());
            }
            InputState::Packed { operands, flags } => {
                for (i, table) in operands.iter_mut().enumerate() {
                    let _ = bind_prefix_in_place(table, challenge, self.tail[2 * i + 1]);
                }
                if flags.saturated() {
                    let flag_tables = flags.materialize_bound(challenge);
                    let values = core::mem::take(operands);
                    self.state = InputState::Dense(
                        flag_tables
                            .into_iter()
                            .zip(values)
                            .flat_map(|(flag, value)| [flag, value])
                            .collect(),
                    );
                } else {
                    flags.bind(challenge);
                }
            }
            InputState::Dense(tables) => {
                if self.prefix_len <= 2 * SERIAL_DENSE_PAIR_CUTOFF {
                    for (table, tail) in tables.iter_mut().zip(self.tail) {
                        bind_prefix_serial_in_place(table, challenge, tail);
                    }
                } else {
                    for (table, tail) in tables.iter_mut().zip(self.tail) {
                        let _ = bind_prefix_in_place(table, challenge, tail);
                    }
                }
                if self.progress.bound() + 1 == LATE_PURGE_ROUNDS {
                    purge_retained_memory(self.progress.total());
                }
            }
        }
        self.prefix_len = self.prefix_len.div_ceil(2);
        self.progress.advance();
        Ok(())
    }

    fn final_values(&self) -> Result<[F; NUM_TABLES], WitnessError> {
        match &self.state {
            InputState::Native(rows) => Ok(rows.access().row(0)?.field_values()),
            InputState::Packed { operands, flags } => Ok(core::array::from_fn(|i| {
                if i % 2 == 0 {
                    flags.value(i / 2, 0)
                } else {
                    operands[i / 2].first().copied().unwrap_or(self.tail[i])
                }
            })),
            InputState::Dense(tables) => Ok(core::array::from_fn(|i| {
                tables[i].first().copied().unwrap_or(self.tail[i])
            })),
        }
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for OptimizedInstructionInputKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(self.message(round, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        Ok(self.bind(bind)?)
    }
}

impl<F: JoltField> SumcheckKernel<F> for OptimizedInstructionInputKernel<F> {
    type Relation = InstructionInput<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionInputOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let [left_operand_is_rs1, rs1_value, left_operand_is_pc, unexpanded_pc, right_operand_is_rs2, rs2_value, right_operand_is_imm, imm, right_operand_is_rd_write_value, rd_write_value] =
            self.final_values()
                .map_err(|_| SumcheckKernelError::InvariantViolation {
                    reason: "instruction input row re-extraction failed after the rounds",
                })?;
        Ok(InstructionInputOutputClaims {
            left_operand_is_rs1,
            rs1_value,
            left_operand_is_pc,
            unexpanded_pc,
            right_operand_is_rs2,
            rs2_value,
            right_operand_is_imm,
            imm,
            right_operand_is_rd_write_value,
            rd_write_value,
        })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let id = JoltDerivedId::from(InstructionInputPublic::EqProduct);
        pin_derived_term(
            relation,
            id,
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
    use std::collections::BTreeMap;

    use jolt_claims::protocols::jolt::geometry::instruction::{
        imm, left_operand_is_pc, left_operand_is_rs1, rd_write_value, right_operand_is_imm,
        right_operand_is_rd_write_value, right_operand_is_rs2, rs1_value, rs2_value, unexpanded_pc,
    };
    use jolt_claims::protocols::jolt::relations::instruction::{
        InstructionInputChallenges, InstructionInputInputClaims,
    };
    use jolt_claims::protocols::jolt::{InstructionInputPublic, JoltDerivedId, TraceDimensions};
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField};
    use jolt_poly::{BindingOrder, Polynomial};
    use jolt_sumcheck::ProveRounds;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::stages::stage3::outputs::InstructionInput;
    use jolt_witness::witnesses::{
        Imm, InstructionFlag, RdWriteValue, Rs1Value, Rs2Value, UnexpandedPc,
    };

    use crate::reference::views::eq_table;
    use crate::{NaiveSumcheckProver, ProverInputs, SumcheckKernel};

    use super::{BundleStore, InstructionInputRow, OptimizedInstructionInputKernel};

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn assert_parity(log_t: usize, seed: u64, prefix: usize, boolean_challenges: bool) {
        assert_parity_field::<Fr>(log_t, seed, prefix, boolean_challenges, 0xDADA_CAFE);
    }

    fn assert_parity_field<F: JoltField>(
        log_t: usize,
        seed: u64,
        prefix: usize,
        boolean_challenges: bool,
        gamma_value: u64,
    ) {
        let fr = F::from_u64;
        let mut state = seed;
        let mut rows: Vec<InstructionInputRow> = (0..1usize << log_t)
            .map(|index| {
                let raw = splitmix(&mut state);
                let wide = ((splitmix(&mut state) as i128) << 64) | splitmix(&mut state) as i128;
                InstructionInputRow {
                    is_rs1: InstructionFlag(raw & 1 != 0),
                    rs1_value: Rs1Value(splitmix(&mut state)),
                    is_pc: InstructionFlag(raw & 2 != 0),
                    unexpanded_pc: UnexpandedPc(splitmix(&mut state)),
                    is_rs2: InstructionFlag(raw & 4 != 0),
                    rs2_value: Rs2Value(splitmix(&mut state)),
                    is_imm: InstructionFlag(if index < 4 {
                        index == 1 || index == 2
                    } else {
                        raw & 8 != 0
                    }),
                    imm: Imm(match index {
                        0 | 3 => i128::MIN,
                        1 | 2 => i128::MAX,
                        _ if index % 3 == 0 => -wide,
                        _ => wide,
                    }),
                    is_rd: InstructionFlag(raw & 16 != 0),
                    rd_write_value: RdWriteValue(splitmix(&mut state)),
                }
            })
            .collect();
        let tail = rows[rows.len() - 1];
        rows[prefix..].fill(tail);
        let challenge = |round| {
            if boolean_challenges {
                fr((round % 2) as u64)
            } else {
                F::from_u64(
                    0x1357_9BDF_2468_ACE0
                        ^ (round as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ 0x55,
                )
            }
        };
        let tables: Vec<Vec<F>> = (0..10)
            .map(|table| {
                rows.iter()
                    .map(|row| row.field_values::<F>()[table])
                    .collect()
            })
            .collect();
        let r_product: Vec<F> = (0..log_t)
            .map(|i| {
                if boolean_challenges {
                    fr((i % 2) as u64)
                } else {
                    fr(900 + 53 * i as u64)
                }
            })
            .collect();
        let gamma = fr(gamma_value);
        let relation = InstructionInput::<F>::new(TraceDimensions::new(log_t), r_product.clone());

        let ids = [
            left_operand_is_rs1(),
            rs1_value(),
            left_operand_is_pc(),
            unexpanded_pc(),
            right_operand_is_rs2(),
            rs2_value(),
            right_operand_is_imm(),
            imm(),
            right_operand_is_rd_write_value(),
            rd_write_value(),
        ];
        let opening_tables: BTreeMap<_, _> = ids
            .into_iter()
            .zip(&tables)
            .map(|(id, values)| (id, Polynomial::new(values.clone())))
            .collect();
        let derived_tables = BTreeMap::from([(
            JoltDerivedId::from(InstructionInputPublic::EqProduct),
            Polynomial::new(eq_table(&r_product)),
        )]);
        let input_claims = InstructionInputInputClaims {
            right_instruction_input: fr(0),
            left_instruction_input: fr(0),
        };
        let input_points = InstructionInputInputClaims {
            right_instruction_input: Vec::new(),
            left_instruction_input: Vec::new(),
        };
        let challenges = InstructionInputChallenges { gamma };
        let inputs = ProverInputs {
            relation: &relation,
            claims: &input_claims,
            points: &input_points,
            challenges: &challenges,
        };
        let mut reference = NaiveSumcheckProver::new(
            &inputs,
            opening_tables,
            derived_tables,
            BindingOrder::LowToHigh,
        )
        .unwrap();

        let mut optimized =
            OptimizedInstructionInputKernel::new(&r_product, BundleStore::Retained(rows), gamma)
                .unwrap();

        let eq = eq_table(&r_product);
        let mut claim = fr(0);
        for j in 0..1usize << log_t {
            let right = tables[4][j] * tables[5][j]
                + tables[6][j] * tables[7][j]
                + tables[8][j] * tables[9][j];
            let left = tables[0][j] * tables[1][j] + tables[2][j] * tables[3][j];
            claim += eq[j] * (right + gamma * left);
        }

        let rounds = reference.num_rounds();
        assert_eq!(rounds, optimized.num_rounds());
        for round in 0..rounds {
            let bind = round.checked_sub(1).map(challenge);
            let reference_poly = reference.prove_round(bind, round, claim).unwrap();
            let optimized_poly = optimized.prove_round(bind, round, claim).unwrap();
            assert_eq!(
                reference_poly.coefficients(),
                optimized_poly.coefficients(),
                "round {round} polynomial mismatch (log_t={log_t})"
            );
            claim = reference_poly.evaluate(challenge(round));
        }
        reference.finish_rounds(challenge(rounds - 1)).unwrap();
        optimized.finish_rounds(challenge(rounds - 1)).unwrap();

        let reference_outputs = reference.output_claims(&input_claims).unwrap();
        let optimized_outputs = optimized.output_claims(&input_claims).unwrap();
        assert_eq!(reference_outputs, optimized_outputs);

        let sumcheck_point: Vec<F> = (0..rounds).map(challenge).collect();
        let output_points = relation
            .derive_opening_points(&sumcheck_point, &input_points)
            .unwrap();
        optimized
            .validate_derived_tables(&relation, &input_points, &output_points, &challenges)
            .unwrap();
    }

    #[test]
    fn parity_even_log_t() {
        for prefix in 0..=16 {
            for boolean_challenges in [false, true] {
                assert_parity(4, 21, prefix, boolean_challenges);
            }
        }
    }

    #[test]
    fn parity_odd_log_t() {
        assert_parity(3, 8080, 5, false);
    }

    #[test]
    fn parity_single_round() {
        for exceptional in [false, true] {
            assert_parity(1, 4242, 1, exceptional);
        }
    }

    #[test]
    fn parity_two_rounds() {
        assert_parity(2, 1717, 4, false);
    }

    #[test]
    fn parity_through_packed_to_dense_transition() {
        for prefix in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64] {
            for exceptional in [false, true] {
                assert_parity(6, 919, prefix, exceptional);
            }
        }
    }

    #[cfg(feature = "akita")]
    #[test]
    fn parity_fp128_with_constant_tails_and_exceptional_challenges() {
        for log_t in [5, 6] {
            let size = 1usize << log_t;
            for prefix in [0, 1, 2, 15, 16, 17, size - 1, size] {
                for exceptional in [false, true] {
                    for gamma in [0, 1, 0xDADA_CAFE] {
                        assert_parity_field::<Prime128Offset6A23801F>(
                            log_t,
                            717,
                            prefix,
                            exceptional,
                            gamma,
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "akita", feature = "metal", target_os = "macos"))]
    #[test]
    fn serial_dense_cutoff_boundary_and_exceptional_q1() {
        use super::{
            bind_prefix_serial_in_place, operand_product, NUM_TABLES, SERIAL_DENSE_PAIR_CUTOFF,
        };
        use jolt_field::{One as _, Ring as _, Zero as _};
        use jolt_poly::GruenSplitEqPolynomial;

        type F = Prime128Offset6A23801F;
        let eval_dense = |tables: &[Vec<F>], gruen: &GruenSplitEqPolynomial<F>, gamma: F| {
            let (e_out, e_in) = (gruen.e_out_current(), gruen.e_in_current());
            let mut out = [F::zero(); 3];
            for pair in 0..tables[0].len().div_ceil(2) {
                let w = e_out[pair / e_in.len()] * e_in[pair % e_in.len()];
                let at_0 = core::array::from_fn(|t| tables[t][2 * pair]);
                let at_1 = core::array::from_fn(|t| {
                    tables[t].get(2 * pair + 1).copied().unwrap_or_else(F::zero)
                });
                let step = core::array::from_fn(|t| at_1[t] - at_0[t]);
                out[0] += w * operand_product(&at_0, gamma);
                out[1] += w * operand_product(&at_1, gamma);
                out[2] += w * operand_product(&step, gamma);
            }
            out
        };
        for (prefix_len, exceptional, gamma) in [
            (2 * SERIAL_DENSE_PAIR_CUTOFF - 1, true, -F::one()),
            (2 * SERIAL_DENSE_PAIR_CUTOFF + 1, false, F::zero()),
        ] {
            let (total_rounds, bound_rounds) = (17usize, 2usize);
            let r_product: Vec<F> = (0..total_rounds)
                .map(|i| {
                    if exceptional && i == total_rounds - 1 - bound_rounds {
                        F::zero()
                    } else {
                        F::from_u64(31 + 17 * i as u64)
                    }
                })
                .collect();
            let mut gruen = GruenSplitEqPolynomial::new(&r_product, BindingOrder::LowToHigh);
            for b in 0..bound_rounds {
                gruen
                    .round_mut()
                    .unwrap()
                    .bind(F::from_u64(5 + 3 * b as u64));
            }
            let mut tables: Vec<Vec<F>> = (0..NUM_TABLES)
                .map(|t| {
                    (0..prefix_len)
                        .map(|i| {
                            [
                                F::zero(),
                                F::one(),
                                -F::one(),
                                F::from_u64((i + t + 3) as u64),
                            ][(i + t) % 4]
                        })
                        .collect()
                })
                .collect();
            let mut kernel = OptimizedInstructionInputKernel::resume_dense_prefix(
                gruen.clone(),
                gamma,
                total_rounds,
                bound_rounds,
                prefix_len,
                tables.clone(),
            )
            .unwrap();
            let challenges = [F::zero(), F::one(), -F::one(), F::from_u64(97)];
            let desc0 = eval_dense(&tables, &gruen, gamma);
            let (l0, l1) = gruen.round().unwrap().linear_evals();
            let mut claim = l0 * desc0[0] + l1 * desc0[1];
            for step in 0..(total_rounds - bound_rounds) {
                let bind = step
                    .checked_sub(1)
                    .map(|s| challenges[s % challenges.len()]);
                if let Some(c) = bind {
                    gruen.round_mut().unwrap().bind(c);
                    for t in &mut tables {
                        bind_prefix_serial_in_place(t, c, F::zero());
                    }
                }
                let desc = eval_dense(&tables, &gruen, gamma);
                let expected = gruen
                    .round()
                    .unwrap()
                    .gruen_poly_deg_3(desc[0], desc[2], claim, || desc[1])
                    .unwrap();
                assert_eq!(
                    kernel
                        .prove_round(bind, bound_rounds + step, claim)
                        .unwrap()
                        .coefficients(),
                    expected.coefficients()
                );
                claim = expected.evaluate(challenges[step % challenges.len()]);
            }
            let last_c = challenges[(total_rounds - bound_rounds - 1) % challenges.len()];
            kernel.finish_rounds(last_c).unwrap();
            let o = kernel
                .output_claims(&InstructionInputInputClaims {
                    right_instruction_input: F::zero(),
                    left_instruction_input: F::zero(),
                })
                .unwrap();
            let got = [
                o.left_operand_is_rs1,
                o.rs1_value,
                o.left_operand_is_pc,
                o.unexpanded_pc,
                o.right_operand_is_rs2,
                o.rs2_value,
                o.right_operand_is_imm,
                o.imm,
                o.right_operand_is_rd_write_value,
                o.rd_write_value,
            ];
            for (t, val) in got.into_iter().enumerate() {
                let hi = tables[t].get(1).copied().unwrap_or_else(F::zero);
                assert_eq!(val, tables[t][0] + last_c * (hi - tables[t][0]));
            }
        }
    }
}
