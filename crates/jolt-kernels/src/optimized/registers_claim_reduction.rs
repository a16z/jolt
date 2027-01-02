//! Registers claim reduction (stage 3), using the prefix–suffix decomposition
//! of ePrint 2025/611, Appendix A. The scanner builds Q by summing over high
//! indices. Once the low bits are bound it folds the raw register values
//! again, this time over the low indices, to recover three separate columns.
//!
//! The low-to-high Gruen split coincides with this decomposition. Its outer
//! table supplies the scanner's suffix weights. The inner tables weight the
//! Q rounds, then the outer tables weight the three-column rounds. Both
//! phases share the running equality scalar.

use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltPolynomialId, RegistersClaimReductionPublic,
};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial};
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage3::registers_claim_reduction::{
    RegistersClaimReduction, RegistersClaimReductionOutputClaims,
};
use jolt_witness::__private::TraceRow;
use jolt_witness::witnesses::WitnessEnv;
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::claim_reduction::{
    cycle_domain, suffix_vars, ClaimReductionKernel, ClaimReductionScanner,
};
use super::support::{fmadd_u64_split, pin_derived_term, pool_workers, BundleStore};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// Per-cycle `[rd write value, rs1 value, rs2 value]`, kept as raw `u64`s so
/// the eq folds run on small-scalar fused multiply-adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RegisterValuesRow(pub(crate) [u64; 3]);

impl WitnessBundle for RegisterValuesRow {
    fn from_row(
        row: &TraceRow,
        _next: Option<&TraceRow>,
        _env: &WitnessEnv<'_>,
    ) -> Result<Self, WitnessError> {
        Ok(Self([
            row.rd_write_value(),
            row.rs1_value(),
            row.rs2_value(),
        ]))
    }

    fn annotated_ids() -> Vec<JoltPolynomialId> {
        Vec::new()
    }
}

pub struct OptimizedRegistersClaimReduction;

/// Prefix entries per Q-build block.
const BLOCK: usize = 32;

impl OptimizedRegistersClaimReduction {
    /// Peak table bytes, excluding transient allocations in polynomial evaluation
    /// and parallel collection. Q and the split equality state survive until
    /// the scanner returns the three folded columns.
    pub fn peak_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        let hi = suffix_vars(log_t);
        let lo = log_t - hi;
        let p = 1usize.checked_shl(u32::try_from(lo).ok()?)?;
        let s = 1usize.checked_shl(u32::try_from(hi).ok()?)?;
        let blocks = pool_workers().min(p.div_ceil(BLOCK));
        let scratch = blocks
            .checked_mul(BLOCK.min(p))?
            .checked_mul(3 * size_of::<F::SmallScalarAccumulator>())?;
        // Reversed challenges, prefix weights, shifted weights and fold rows.
        let transition = lo
            .checked_add(p.checked_mul(2)?)?
            .checked_add(s.checked_mul(3)?)?
            .checked_mul(size_of::<F>())?;
        GruenSplitEqPolynomial::<F>::low_to_high_bytes(log_t)?
            .checked_add(p.checked_add(log_t)?.checked_mul(size_of::<F>())?)?
            .checked_add(scratch.max(transition))
    }
}

impl<F: JoltField> PrepareKernel<F, RegistersClaimReduction<F>>
    for OptimizedRegistersClaimReduction
{
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        Self::with_scanner(inputs, |cycles| CpuRegistersScanner::new(witness, cycles))
    }
}

#[doc(hidden)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct CpuRegistersScanner {
    values: BundleStore<RegisterValuesRow>,
    cycles: usize,
    prefix_cycles: usize,
}

impl CpuRegistersScanner {
    pub fn new<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Self, KernelError<F>> {
        if !cycles.is_power_of_two() {
            return Err(KernelError::InvariantViolation {
                reason: "registers cycle domain must be a power of two",
            });
        }
        let values = BundleStore::<RegisterValuesRow>::resolve(witness, cycles)?;
        let access = values.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        Ok(Self {
            values,
            cycles,
            prefix_cycles,
        })
    }
}

impl CpuRegistersScanner {
    /// `suffix_folds`, when supplied, holds per low index the three columns'
    /// `eq_suffix`-weighted sums over the cycles before the constant suffix,
    /// and replaces the scan of the register values.
    pub(crate) fn q_table<F: JoltField>(
        &self,
        eq_suffix: &[F],
        gamma: F,
        gamma_sq: F,
        suffix_folds: Option<&[[F; 3]]>,
    ) -> Result<Vec<F>, KernelError<F>> {
        let access = self.values.access();
        let prefix_cycles = self.prefix_cycles;
        let cycles = self.cycles;
        if !eq_suffix.len().is_power_of_two() || eq_suffix.len() > cycles {
            return Err(KernelError::InvariantViolation {
                reason: "invalid registers suffix length",
            });
        }
        let width = cycles / eq_suffix.len();
        let prefix_vars = width.ilog2() as usize;
        let tail = access
            .row(prefix_cycles.min(cycles - 1))?
            .0
            .map(F::from_u64);

        let live_high = prefix_cycles.div_ceil(width);
        let partial = prefix_cycles % width;
        let tail_weight: F = eq_suffix[live_high..].iter().copied().sum();
        let partial_weight = eq_suffix
            .get(prefix_cycles / width)
            .copied()
            .unwrap_or(F::zero());
        let tail_value = tail[0] + gamma * tail[1] + gamma_sq * tail[2];
        let tail_term = |x_lo: usize| {
            let weight = tail_weight
                + if partial != 0 && x_lo >= partial {
                    partial_weight
                } else {
                    F::zero()
                };
            weight * tail_value
        };
        if let Some(folds) = suffix_folds {
            return Ok(folds
                .iter()
                .enumerate()
                .map(|(x_lo, fold)| {
                    fold[0] + gamma * fold[1] + gamma_sq * fold[2] + tail_term(x_lo)
                })
                .collect());
        }

        let build_q_block =
            |(block_index, q_block): (usize, &mut [F])| -> Result<(), WitnessError> {
                let mut folds = vec![[F::SmallScalarAccumulator::default(); 3]; q_block.len()];
                for (x_hi, &eq_hi) in eq_suffix.iter().take(live_high).enumerate() {
                    let eq_hi_shifted = eq_hi.mul_pow_2(32);
                    let base = x_hi << prefix_vars;
                    let live = prefix_cycles.saturating_sub(base + block_index * BLOCK);
                    for (i, fold) in folds.iter_mut().take(live).enumerate() {
                        let x_lo = block_index * BLOCK + i;
                        let row = access.row(base + x_lo)?.0;
                        fmadd_u64_split(&mut fold[0], eq_hi, eq_hi_shifted, row[0]);
                        fmadd_u64_split(&mut fold[1], eq_hi, eq_hi_shifted, row[1]);
                        fmadd_u64_split(&mut fold[2], eq_hi, eq_hi_shifted, row[2]);
                    }
                }
                for (i, (q, fold)) in q_block.iter_mut().zip(folds).enumerate() {
                    *q = fold[0].reduce()
                        + gamma * fold[1].reduce()
                        + gamma_sq * fold[2].reduce()
                        + tail_term(block_index * BLOCK + i);
                }
                Ok(())
            };
        let mut q = vec![F::zero(); 1 << prefix_vars];
        #[cfg(feature = "parallel")]
        q.par_chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(build_q_block)?;
        #[cfg(not(feature = "parallel"))]
        q.chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(build_q_block)?;

        Ok(q)
    }
}

impl<F: JoltField> ClaimReductionScanner<F, 3> for CpuRegistersScanner {
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>> {
        self.q_table(eq_suffix, gamma, gamma_sq, None)
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 3]>, SumcheckKernelError<F>> {
        if !eq_prefix.len().is_power_of_two()
            || eq_prefix.len() > self.cycles
            || eq_prefix.len().ilog2() as usize != r_prefix.len()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid registers prefix length",
            });
        }
        self.fold_rows(r_prefix, eq_prefix).map_err(|_| {
            SumcheckError::MissingEvaluationSource {
                kind: "register values row",
            }
            .into()
        })
    }
}

impl CpuRegistersScanner {
    fn fold_rows<F: JoltField>(
        &self,
        r_prefix: &[F],
        eq_prefix: &[F],
    ) -> Result<Vec<[F; 3]>, WitnessError> {
        let eq_prefix_shifted: Vec<F> = eq_prefix.iter().map(|eq| eq.mul_pow_2(32)).collect();
        let chunk = eq_prefix.len();
        let remaining = self.cycles / chunk;
        let access = self.values.access();
        let tail = access
            .row(self.prefix_cycles.min(self.cycles - 1))?
            .0
            .map(F::from_u64);
        let boundary_mass = EqPolynomial::<F>::suffix_sum(r_prefix, self.prefix_cycles % chunk);

        let fold_chunk = |chunk_index: usize| -> Result<[F; 3], WitnessError> {
            let base = chunk_index * chunk;
            let live = self.prefix_cycles.saturating_sub(base).min(chunk);
            if live == 0 {
                return Ok(tail);
            }
            let mut fold = [F::SmallScalarAccumulator::default(); 3];
            for (offset, (&eq, &eq_shifted)) in eq_prefix[..live]
                .iter()
                .zip(&eq_prefix_shifted[..live])
                .enumerate()
            {
                let row = access.row(base + offset)?;
                fmadd_u64_split(&mut fold[0], eq, eq_shifted, row.0[0]);
                fmadd_u64_split(&mut fold[1], eq, eq_shifted, row.0[1]);
                fmadd_u64_split(&mut fold[2], eq, eq_shifted, row.0[2]);
            }
            let mut values = fold.map(F::SmallScalarAccumulator::reduce);
            if live < chunk {
                for (value, tail) in values.iter_mut().zip(tail) {
                    *value += boundary_mass * tail;
                }
            }
            Ok(values)
        };
        #[cfg(feature = "parallel")]
        let folds: Vec<[F; 3]> = (0..remaining)
            .into_par_iter()
            .map(fold_chunk)
            .collect::<Result<_, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let folds: Vec<[F; 3]> = (0..remaining).map(fold_chunk).collect::<Result<_, _>>()?;

        Ok(folds)
    }
}

impl OptimizedRegistersClaimReduction {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: ClaimReductionScanner<F, 3>>(
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        let (tau, cycles) = Self::domain(&inputs)?;
        Self::kernel(tau, inputs.challenges.gamma, scanner(cycles)?)
    }

    /// The relation's tau and the size of its cycle domain.
    pub(crate) fn domain<'a, F: JoltField>(
        inputs: &ProverInputs<'a, F, RegistersClaimReduction<F>>,
    ) -> Result<(&'a [F], usize), KernelError<F>> {
        let tau: &[F] = inputs.relation.product_uniskip_tau_low();
        Ok((tau, cycle_domain(inputs.relation.rounds(), tau)?))
    }

    /// `tau` and `scanner` cover one [`Self::domain`]-checked cycle domain.
    pub(crate) fn kernel<F: JoltField, S: ClaimReductionScanner<F, 3>>(
        tau: &[F],
        gamma: F,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        Ok(Box::new(ClaimReductionKernel::<F, S, 3>::new(
            tau.len(),
            tau,
            gamma,
            |_| Ok(scanner),
        )?))
    }
}

impl<F: JoltField, S: ClaimReductionScanner<F, 3>> SumcheckKernel<F>
    for ClaimReductionKernel<F, S, 3>
{
    type Relation = RegistersClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        let [rd_write_value, rs1_value, rs2_value] = self.bound_values()?;
        Ok(RegistersClaimReductionOutputClaims {
            rd_write_value,
            rs1_value,
            rs2_value,
        })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        let id = JoltDerivedId::from(RegistersClaimReductionPublic::EqSpartan);
        pin_derived_term(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            self.bound_eq()?,
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_field::{Fr, Ring};
    use jolt_poly::Polynomial;
    use jolt_verifier::stages::stage3::registers_claim_reduction::{
        RegistersClaimReduction, RegistersClaimReductionChallenges,
        RegistersClaimReductionInputClaims,
    };
    use jolt_witness::JoltWitnessOracle;

    use super::super::registers_read_write::test_support::{
        assert_kernel_parity, assert_nontrivial, challenge_sequence, structured_fixture,
        TraceFixture,
    };
    use super::OptimizedRegistersClaimReduction;

    fn run_parity(fixture: TraceFixture, log_t: usize, seed: u64) {
        fixture.with_plane(log_t, |backend| {
            let tau = challenge_sequence(log_t, seed ^ 0x7E7E);
            let relation =
                RegistersClaimReduction::<Fr>::new(TraceDimensions::new(log_t), tau.clone());
            let evaluate = |polynomial: JoltVirtualPolynomial| {
                let table = JoltWitnessOracle::<Fr>::oracle_table(
                    backend,
                    JoltPolynomialId::Virtual(polynomial),
                )
                .unwrap();
                Polynomial::new(table).evaluate(&tau)
            };
            let gamma = Fr::from_u64(0x0DDB_A11C_0FFE_E123);
            let claims = RegistersClaimReductionInputClaims {
                rd_write_value: evaluate(JoltVirtualPolynomial::RdWriteValue),
                rs1_value: evaluate(JoltVirtualPolynomial::Rs1Value),
                rs2_value: evaluate(JoltVirtualPolynomial::Rs2Value),
            };
            let input_claim =
                claims.rd_write_value + gamma * claims.rs1_value + gamma * gamma * claims.rs2_value;
            assert_nontrivial(input_claim);
            let round_challenges = challenge_sequence(log_t, seed);
            assert_kernel_parity(
                &OptimizedRegistersClaimReduction,
                backend,
                &relation,
                &claims,
                &RegistersClaimReductionInputClaims::default(),
                &RegistersClaimReductionChallenges { gamma },
                input_claim,
                &round_challenges,
            );
        });
    }

    #[test]
    fn parity_structured_odd_log_t() {
        run_parity(structured_fixture(8), 3, 101);
    }

    #[test]
    fn parity_structured_even_log_t() {
        run_parity(structured_fixture(16), 4, 103);
    }

    #[test]
    fn parity_minimal_single_round() {
        // log_t = 1: the P·Q phase covers the single round and the dense
        // phase materializes inside `finish_rounds`.
        let mut fixture = TraceFixture::new();
        fixture.op(Some(6), Some(2), Some(3));
        fixture.op(None, Some(6), Some(6));
        run_parity(fixture, 1, 107);
    }

    #[test]
    fn parity_padded_trace() {
        let mut fixture = TraceFixture::new();
        fixture.op(Some(8), Some(1), None);
        fixture.op(Some(9), Some(8), Some(8));
        fixture.op(None, Some(9), Some(8));
        run_parity(fixture, 2, 109);
    }
    #[test]
    fn padding_at_prefix_and_fold_boundaries_matches_reference() {
        for prefix in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64] {
            run_parity(structured_fixture(prefix), 6, 113 + prefix as u64);
        }
    }
}
