//! The optimized registers claim-reduction (stage 3) kernel.
//!
//! Byte-parity contract: identical round polynomials and output claims to the
//! reference kernel (`reference/registers_claim_reduction.rs`), which binds
//! four dense `T`-sized tables (`eq(τ_low)` plus the three value columns)
//! every round.
//!
//! Carries forward the former registers claim-reduction optimizations:
//!
//! - **Prefix–suffix P·Q decomposition** (eprint 2025/611, Appendix A) for
//!   the first half of the rounds: `Σ_j eq(τ, j)·V(j)` becomes
//!   `Σ_{x_lo} P(x_lo)·Q(x_lo)` with `P = eq(τ_lo)` and
//!   `Q(x_lo) = Σ_{x_hi} eq(τ_hi)[x_hi]·V(x_hi‖x_lo)` — two √T-sized tables
//!   per round instead of four T-sized ones. Since `eq` factors across the
//!   variable split and suffix-summing commutes with prefix partial
//!   evaluation, every P·Q round polynomial equals the dense summand's
//!   exactly.
//! - **Phase-2 regeneration**: once the prefix is bound, the three value
//!   columns are folded by `eq(r_prefix)` straight from the raw `u64` trace
//!   values into `2^(remaining)`-sized tables, and the eq table is the
//!   suffix table scaled by the bound-prefix eq factor — the exact partial
//!   binds of the dense tables, recomputed instead of carried.
//! - **Raw `u64` trace values with small-scalar deferred-reduction
//!   accumulation** (`fmadd_u64`) for the Q build and the phase-2 folds.

use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltPolynomialId, RegistersClaimReductionPublic,
};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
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

use super::support::{
    bind_pairs, fmadd_u64_split, pin_derived_term, pool_workers, BundleStore, RoundChallenges,
};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// Per-cycle `[rd write value, rs1 value, rs2 value]`, kept as raw `u64`s so
/// the eq folds run on small-scalar fused multiply-adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RegisterValuesRow([u64; 3]);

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

#[cfg(feature = "metal")]
pub(crate) mod metal;

/// Weighted sums of the rd-write, rs1 and rs2 columns over the rows below
/// `prefix_cycles`, computed away from the host scan. Every row from
/// `prefix_cycles` on equals `tail`.
pub(crate) struct PrefixColumnSums<F> {
    pub(crate) sums: Vec<[F; 3]>,
    pub(crate) prefix_cycles: usize,
    pub(crate) tail: [u64; 3],
}

/// A source that can replace the host trace scans of the prefix–suffix build
/// and of the dense transition. `None` declines, and the kernel scans the
/// trace itself.
pub(crate) trait PrefixSumSource<F: JoltField>: Send {
    /// `sums[x_lo]` is `Σ_{x_hi} eq_suffix[x_hi] · column(x_hi ‖ x_lo)`.
    fn column_sums(
        &mut self,
        eq_suffix: &[F],
        prefix_vars: usize,
        cycles: usize,
    ) -> Result<Option<PrefixColumnSums<F>>, SumcheckError<F>>;

    /// `sums[x_hi]` is `Σ_{x_lo} eq_prefix[x_lo] · column(x_hi ‖ x_lo)`.
    fn chunk_folds(
        self: Box<Self>,
        eq_prefix: &[F],
        cycles: usize,
    ) -> Result<Option<PrefixColumnSums<F>>, SumcheckError<F>>;
}

/// Prefix entries per Q-build block.
const BLOCK: usize = 32;

/// Variables of `tau_hi`, the suffix half of the `log_t`-variable point;
/// `tau_lo`, the prefix half, takes the rest.
const fn suffix_vars(log_t: usize) -> usize {
    log_t / 2
}

impl OptimizedRegistersClaimReduction {
    /// Peak bytes of the kernel over `2^log_t` cycles, or `None` past
    /// `usize::MAX`, with `P` prefix and `S` suffix entries ([`suffix_vars`]).
    /// Preparation holds the `P`-entry prefix eq table, the `S`-entry suffix
    /// eq table and the `P`-entry Q table while the pool's Q blocks fold. The
    /// dense transition holds the prefix and Q tables at their `2P` capacity,
    /// the `2P` prefix eq tables and the `3S` folds beside the four `S`-entry
    /// dense tables. Not counted: transients inside `jolt-poly` evaluations
    /// and the parallel collect's partial buffers.
    pub fn peak_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        let (p, s) = (
            1usize << (log_t - suffix_vars(log_t)),
            1usize << suffix_vars(log_t),
        );
        let blocks = pool_workers().min(p.div_ceil(BLOCK));
        let scratch = blocks
            .checked_mul(BLOCK.min(p))?
            .checked_mul(3 * size_of::<F::SmallScalarAccumulator>())?;
        let bytes = |p_tables: usize, s_tables: usize| {
            p.checked_mul(p_tables)?
                .checked_add(s.checked_mul(s_tables)?)?
                .checked_mul(size_of::<F>())
        };
        Some(bytes(2, 1)?.checked_add(scratch)?.max(bytes(4, 7)?))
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
        Self::prepare_with_source(witness, inputs, None)
    }
}

impl OptimizedRegistersClaimReduction {
    /// The kernel, with an optional source for the prefix–suffix sums.
    pub(crate) fn prepare_with_source<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
        source: Option<Box<dyn PrefixSumSource<F>>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        let relation = inputs.relation;
        let log_t = relation.rounds();
        if log_t == 0 {
            return Err(KernelError::Unsupported {
                reason: "optimized registers claim reduction requires at least one cycle round",
            });
        }
        let tau: &[F] = relation.product_uniskip_tau_low();
        if tau.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "registers claim-reduction tau point has the wrong variable count",
            });
        }
        let cycles = 1usize << log_t;
        let values = BundleStore::<RegisterValuesRow>::resolve(witness, cycles)?;
        let access = values.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        let gamma = inputs.challenges.gamma;
        let gamma_sq = gamma * gamma;

        Ok(Box::new(ClaimReductionKernel {
            log_t,
            prefix_cycles,
            gamma,
            gamma_sq,
            tau: tau.to_vec(),
            values,
            phase: Phase::PrefixSuffix {
                p: Vec::new(),
                q: Vec::new(),
            },
            built: false,
            source,
            challenges: RoundChallenges::new(log_t),
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F> {
    /// First half of the rounds: the P·Q buffers over the prefix variables.
    PrefixSuffix { p: Vec<F>, q: Vec<F> },
    /// Remaining rounds: the eq table and the three value columns, dense.
    Dense {
        eq: Vec<F>,
        rd_write_value: Vec<F>,
        rs1_value: Vec<F>,
        rs2_value: Vec<F>,
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ClaimReductionKernel<F: JoltField> {
    log_t: usize,
    prefix_cycles: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma: F,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma_sq: F,
    tau: Vec<F>,
    values: BundleStore<RegisterValuesRow>,
    phase: Phase<F>,
    /// False until the first round builds the `P`·`Q` buffers. Deferring that
    /// scan out of `prepare` lets a round scheduler run it while other members
    /// of the batch wait on a device.
    built: bool,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: Option<Box<dyn PrefixSumSource<F>>>,
    challenges: RoundChallenges<F>,
}

impl<F: JoltField> ClaimReductionKernel<F> {
    fn build_prefix_suffix(&mut self) -> Result<(), SumcheckError<F>> {
        if self.built {
            return Ok(());
        }
        self.built = true;
        let missing = |_: WitnessError| SumcheckError::MissingEvaluationSource {
            kind: "register values row",
        };
        let log_t = self.log_t;
        let (gamma, gamma_sq) = (self.gamma, self.gamma_sq);
        let tau = self.tau.as_slice();
        let cycles = 1usize << log_t;
        let (tau_hi, tau_lo) = tau.split_at(suffix_vars(log_t));
        let prefix_vars = tau_lo.len();
        let p = EqPolynomial::<F>::evals(tau_lo, None);
        let eq_suffix = EqPolynomial::<F>::evals(tau_hi, None);
        let width = 1usize << prefix_vars;
        let access = self.values.access();
        let mut prefix_cycles = self.prefix_cycles;
        let mut tail = access
            .row(prefix_cycles.min(cycles - 1))
            .map_err(missing)?
            .0;
        // A source's sums cover the rows below its own constant-suffix start,
        // which may differ from this kernel's; the tail terms follow it.
        let supplied = match self.source.as_mut() {
            Some(source) => source.column_sums(&eq_suffix, prefix_vars, cycles)?,
            None => None,
        };
        // A source that declined these sums is not asked for the folds either.
        if supplied.is_none() {
            self.source = None;
        }
        if let Some(supplied) = &supplied {
            if supplied.sums.len() != width || supplied.prefix_cycles > cycles {
                return Err(SumcheckError::Compute {
                    backend: "registers claim reduction",
                    reason: "supplied prefix sums have the wrong shape".to_owned(),
                });
            }
            prefix_cycles = supplied.prefix_cycles;
            tail = supplied.tail;
        }
        let tail = tail.map(F::from_u64);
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
        if let Some(supplied) = supplied {
            let q = supplied
                .sums
                .iter()
                .enumerate()
                .map(|(x_lo, sum)| sum[0] + gamma * sum[1] + gamma_sq * sum[2] + tail_term(x_lo))
                .collect();
            self.phase = Phase::PrefixSuffix { p, q };
            return Ok(());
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
            .try_for_each(build_q_block)
            .map_err(missing)?;
        #[cfg(not(feature = "parallel"))]
        q.chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(build_q_block)
            .map_err(missing)?;
        self.phase = Phase::PrefixSuffix { p, q };
        Ok(())
    }

    fn transition_to_dense(&mut self) -> Result<(), SumcheckError<F>> {
        let missing = |_: WitnessError| SumcheckError::MissingEvaluationSource {
            kind: "register values row",
        };
        let bound = self.challenges.bound();
        let r_prefix: Vec<F> = self.challenges.as_slice().iter().rev().copied().collect();
        let eq_prefix = EqPolynomial::<F>::evals(&r_prefix, None);
        let chunk = eq_prefix.len();
        let cycles = 1usize << self.log_t;
        let remaining = 1usize << (self.log_t - bound);
        let access = self.values.access();
        // A source's folds cover the rows below its own constant-suffix start,
        // which may differ from this kernel's; the tail terms follow it.
        let supplied = match self.source.take() {
            Some(source) => source.chunk_folds(&eq_prefix, cycles)?,
            None => None,
        };
        let (prefix_cycles, tail) = match &supplied {
            Some(supplied)
                if supplied.sums.len() != remaining || supplied.prefix_cycles > cycles =>
            {
                return Err(SumcheckError::Compute {
                    backend: "registers claim reduction",
                    reason: "supplied chunk folds have the wrong shape".to_owned(),
                });
            }
            Some(supplied) => (supplied.prefix_cycles, supplied.tail),
            None => (
                self.prefix_cycles,
                access
                    .row(self.prefix_cycles.min(cycles - 1))
                    .map_err(missing)?
                    .0,
            ),
        };
        let tail = tail.map(F::from_u64);
        let eq_prefix_shifted: Vec<F> = if supplied.is_some() {
            Vec::new()
        } else {
            eq_prefix.iter().map(|eq| eq.mul_pow_2(32)).collect()
        };
        let boundary_mass = EqPolynomial::<F>::suffix_sum(&r_prefix, prefix_cycles % chunk);
        let finish_chunk = |mut values: [F; 3], live: usize| {
            if live < chunk {
                for (value, tail) in values.iter_mut().zip(tail) {
                    *value += boundary_mass * tail;
                }
            }
            values
        };

        let fold_chunk = |chunk_index: usize| -> Result<[F; 3], WitnessError> {
            let base = chunk_index * chunk;
            let live = prefix_cycles.saturating_sub(base).min(chunk);
            if live == 0 {
                return Ok(tail);
            }
            if let Some(supplied) = &supplied {
                return Ok(finish_chunk(supplied.sums[chunk_index], live));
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
            Ok(finish_chunk(
                fold.map(F::SmallScalarAccumulator::reduce),
                live,
            ))
        };
        #[cfg(feature = "parallel")]
        let folds: Vec<[F; 3]> = (0..remaining)
            .into_par_iter()
            .map(fold_chunk)
            .collect::<Result<_, _>>()
            .map_err(missing)?;
        #[cfg(not(feature = "parallel"))]
        let folds: Vec<[F; 3]> = (0..remaining)
            .map(fold_chunk)
            .collect::<Result<_, _>>()
            .map_err(missing)?;

        self.values = BundleStore::Retained(Vec::new());

        let (tau_hi, tau_lo) = self.tau.split_at(suffix_vars(self.log_t));
        let eq_prefix_eval = EqPolynomial::<F>::mle(&r_prefix, tau_lo);
        self.phase = Phase::Dense {
            eq: EqPolynomial::<F>::evals(tau_hi, Some(eq_prefix_eval)),
            rd_write_value: folds.iter().map(|fold| fold[0]).collect(),
            rs1_value: folds.iter().map(|fold| fold[1]).collect(),
            rs2_value: folds.iter().map(|fold| fold[2]).collect(),
        };
        Ok(())
    }

    fn bind(&mut self, r: F) -> Result<(), SumcheckError<F>> {
        self.challenges.push(r);
        if matches!(&self.phase, Phase::PrefixSuffix { p, .. } if p.len() == 2) {
            return self.transition_to_dense();
        }
        match &mut self.phase {
            Phase::PrefixSuffix { p, q } => {
                for table in [p, q] {
                    bind_pairs(table, r);
                }
            }
            Phase::Dense {
                eq,
                rd_write_value,
                rs1_value,
                rs2_value,
            } => {
                for table in [eq, rd_write_value, rs1_value, rs2_value] {
                    bind_pairs(table, r);
                }
            }
        }
        Ok(())
    }
}

impl<F: JoltField> ProveRounds<F> for ClaimReductionKernel<F> {
    fn num_rounds(&self) -> usize {
        self.log_t
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.build_prefix_suffix()?;
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }

        // Degree-2 member: evals at t = 0 and t = 2; s(1) from the hint.
        let evals: [F; 2] = match &self.phase {
            Phase::PrefixSuffix { p, q } => {
                let mut acc = [F::Accumulator::default(); 2];
                for y in 0..p.len() / 2 {
                    let (p_0, p_1) = (p[2 * y], p[2 * y + 1]);
                    let (q_0, q_1) = (q[2 * y], q[2 * y + 1]);
                    acc[0].fmadd(p_0, q_0);
                    acc[1].fmadd(p_1 + p_1 - p_0, q_1 + q_1 - q_0);
                }
                acc.map(F::Accumulator::reduce)
            }
            Phase::Dense {
                eq,
                rd_write_value,
                rs1_value,
                rs2_value,
            } => {
                let mut acc = [F::Accumulator::default(); 2];
                for y in 0..eq.len() / 2 {
                    let pair = |table: &[F]| (table[2 * y], table[2 * y + 1]);
                    let (eq_0, eq_1) = pair(eq);
                    let (rd_0, rd_1) = pair(rd_write_value);
                    let (rs1_0, rs1_1) = pair(rs1_value);
                    let (rs2_0, rs2_1) = pair(rs2_value);
                    acc[0].fmadd(eq_0, rd_0 + self.gamma * rs1_0 + self.gamma_sq * rs2_0);
                    acc[1].fmadd(
                        eq_1 + eq_1 - eq_0,
                        (rd_1 + rd_1 - rd_0)
                            + self.gamma * (rs1_1 + rs1_1 - rs1_0)
                            + self.gamma_sq * (rs2_1 + rs2_1 - rs2_0),
                    );
                }
                acc.map(F::Accumulator::reduce)
            }
        };

        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind)
    }
}

impl<F: JoltField> SumcheckKernel<F> for ClaimReductionKernel<F> {
    type Relation = RegistersClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let Phase::Dense {
            rd_write_value,
            rs1_value,
            rs2_value,
            ..
        } = &self.phase
        else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "claim reduction must finish in the dense phase",
            });
        };
        Ok(RegistersClaimReductionOutputClaims {
            rd_write_value: rd_write_value[0],
            rs1_value: rs1_value[0],
            rs2_value: rs2_value[0],
        })
    }

    /// Pin the regenerated eq table to the verifier's scalar path: its fully
    /// bound value must equal `derive_output_term(EqSpartan)`.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let Phase::Dense { eq, .. } = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "claim reduction must finish in the dense phase",
            });
        };
        let id = JoltDerivedId::from(RegistersClaimReductionPublic::EqSpartan);
        pin_derived_term(relation, id, input_points, output_points, challenges, eq[0])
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
