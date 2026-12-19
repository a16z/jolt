//! The optimized RAM RAF-evaluation (stage 2) kernel.
//!
//! Computes the cycle-folded `ra` in `O(T + K)` from the session-shared RAM
//! access columns (`ra_folded(k) = Σ_{j : addresses[j] = k} eq(τ_low, j)`) and
//! runs a direct low-to-high sumcheck over `unmap(k) · ra_folded(k)` exploiting
//! the affine invariant `unmap_r(k) = base_r + step_r · k` across low-to-high
//! binds — avoiding both the `K`-sized `unmap` table and the naive expression
//! interpreter, and fusing each round's `ra` bind with the next round's sums.
//!
//! Inactive cycle rounds use a scalar multiplicity, without replicating tables.

use std::marker::PhantomData;

use jolt_claims::protocols::jolt::relations::ram::RamRafEvaluationOutputClaims;
use jolt_claims::protocols::jolt::{JoltDerivedId, RamRafEvaluationPublic};
use jolt_field::JoltField;
use jolt_poly::{TensorEqTable, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::ram_events::RamEventLog;
use super::ram_trace::SharedRamAddresses;
use super::read_write::RamAddressKernel;
use super::support::{pin_derived_term, RoundProgress};
use super::OptimizedBackend;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg(feature = "parallel")]
const PAR_PAIRS_THRESHOLD: usize = 1 << 12;

impl<F: JoltField> PrepareKernel<F, RamRafEvaluation<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRafEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>> {
        prepare_folded::<F, ()>(inputs, |log_t, tau_low, addresses| {
            let address_column = SharedRamAddresses::shared(session, witness, log_t)?;
            super::ram_trace::validate_addresses(&address_column, addresses)?;
            Ok(super::ram_trace::fold_cycles(
                &address_column,
                tau_low,
                addresses,
            ))
        })
    }
}

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
type PreparedRamRaf<F> =
    Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>>;

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
impl OptimizedBackend {
    /// [`PrepareKernel::prepare`] for the RAF slot, split where the trace is
    /// read: the returned job waits for the session's address column
    /// ([`SharedRamAddresses::begin`]), folds it and finishes the kernel. This
    /// member's rounds are the batch's last `log K`, so a caller that runs
    /// the job on another thread keeps both trace passes off the batch's
    /// first round. `None` when the witness cannot serve another thread.
    pub(crate) fn prepare_ram_raf_later<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamRafEvaluation<F>>,
    ) -> Result<Option<impl FnOnce() -> PreparedRamRaf<F> + Send + 'static>, KernelError<F>> {
        let relation = inputs.relation;
        let dimensions = relation.read_write_dimensions();
        let ram_log_k = relation.ram_log_k();
        let tau_low = relation.tau_low();
        if tau_low.len() != dimensions.log_t() || ram_log_k != dimensions.log_k() {
            return Err(KernelError::InvariantViolation {
                reason: "RAM RAF evaluation inputs disagree with the trace/address geometry",
            });
        }
        let Some(pending) = SharedRamAddresses::begin(session, witness, dimensions.log_t()) else {
            return Ok(None);
        };
        let addresses = 1usize << ram_log_k;
        let lowest_address = relation.lowest_address();
        let relation = relation.clone();
        let tau_low = tau_low.to_vec();
        Ok(Some(move || {
            let address_column = pending.get()?;
            super::ram_trace::validate_addresses(&address_column, addresses)?;
            let ra_folded = super::ram_trace::fold_cycles(&address_column, &tau_low, addresses);
            let kernel = Box::new(RafEvaluationKernel::<F, ()>::new(
                ram_log_k,
                lowest_address,
                ra_folded,
            )?);
            RamAddressKernel::wrap(kernel, dimensions, &relation)
        }))
    }
}

/// Fold each cycle's equality weight into the bucket of its remapped RAM
/// word. The address rounds consume the result and retain no scanner state.
#[doc(hidden)]
pub trait RamRafScanner<F: JoltField>: Sized + 'static {
    fn fold(self, tau_low: &[F], words: usize) -> Result<Vec<F>, KernelError<F>>;

    fn prepare(
        self,
        inputs: ProverInputs<'_, F, RamRafEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>> {
        prepare_folded::<F, Self>(inputs, |_, tau_low, words| self.fold(tau_low, words))
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField, S")
)]
struct RafEvaluationKernel<F: JoltField, S> {
    scanner: PhantomData<fn() -> S>,
    progress: RoundProgress,
    unmap_base: F,
    unmap_step: F,
    ra: Vec<F>,
    scratch: Vec<F>,
}

impl<F: JoltField, S> RafEvaluationKernel<F, S> {
    fn new(
        ram_log_k: usize,
        lowest_address: u64,
        ra_folded: Vec<F>,
    ) -> Result<Self, KernelError<F>> {
        let expected = 1usize << ram_log_k;
        if ra_folded.len() != expected {
            return Err(KernelError::TableSizeMismatch {
                table: "ram_ra_raf_evaluation".to_owned(),
                expected,
                got: ra_folded.len(),
            });
        }
        Ok(Self {
            scanner: PhantomData,
            progress: RoundProgress::new(ram_log_k),
            unmap_base: F::from_u64(lowest_address),
            unmap_step: F::from_u64(8),
            ra: ra_folded,
            scratch: Vec::new(),
        })
    }

    #[inline]
    fn fold_pair((s0, s1_u, sum_a, sum_b): &mut (F, F, F, F), u: F, a: F, b: F) {
        if !a.is_zero() {
            *s0 += u * a;
            *sum_a += a;
        }
        if !b.is_zero() {
            *s1_u += u * b;
            *sum_b += b;
        }
    }

    #[inline]
    fn fold_unbound_chunk(chunk: &[F], k0: usize, base: F, two_step: F) -> [F; 4] {
        let mut u = base + two_step * F::from_u64(k0 as u64);
        let mut acc = (F::zero(), F::zero(), F::zero(), F::zero());
        for &[a, b] in chunk.as_chunks::<2>().0 {
            Self::fold_pair(&mut acc, u, a, b);
            u += two_step;
        }
        [acc.0, acc.1, acc.2, acc.3]
    }

    #[inline]
    fn fold_bound_chunk(
        src: &[F],
        dst: &mut [F],
        challenge: F,
        k0: usize,
        base: F,
        two_step: F,
    ) -> [F; 4] {
        let mut u = base + two_step * F::from_u64(k0 as u64);
        let mut acc = (F::zero(), F::zero(), F::zero(), F::zero());
        let bind_pair = |q0: F, q1: F| {
            if q0.is_zero() && q1.is_zero() {
                F::zero()
            } else {
                q0 + challenge * (q1 - q0)
            }
        };
        for (&[q0, q1, q2, q3], out) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<2>().0)
        {
            let (a, b) = (bind_pair(q0, q1), bind_pair(q2, q3));
            (out[0], out[1]) = (a, b);
            Self::fold_pair(&mut acc, u, a, b);
            u += two_step;
        }
        [acc.0, acc.1, acc.2, acc.3]
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn merge_sums(mut a: [F; 4], b: [F; 4]) -> [F; 4] {
        for i in 0..4 {
            a[i] += b[i];
        }
        a
    }

    fn build_poly(
        &self,
        sums: [F; 4],
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let [s0, s1_u, sum_a, sum_b] = sums;
        let step = self.unmap_step;
        let s1 = s1_u + step * sum_b;
        let actual = s0 + s1;
        if actual != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            });
        }
        let c0 = s0;
        let c2 = step * (sum_b - sum_a);
        let c1 = s1 - c0 - c2;
        Ok(UnivariatePoly::new(vec![c0, c1, c2]))
    }
}

impl<F: JoltField, S> ProveRounds<F, SumcheckKernelError<F>> for RafEvaluationKernel<F, S> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let sums = if let Some(challenge) = bind {
            if self.ra.len() < 4 {
                return Err(SumcheckKernelError::ComputeBackend {
                    backend: "optimized",
                    message: "RAM RAF evaluation table exhausted before round".to_owned(),
                });
            }
            self.unmap_base += challenge * self.unmap_step;
            self.unmap_step += self.unmap_step;
            self.progress.advance();

            let new_len = self.ra.len() / 2;
            self.scratch.resize(new_len, F::zero());
            let base = self.unmap_base;
            let two_step = self.unmap_step + self.unmap_step;

            let sums = {
                #[cfg(feature = "parallel")]
                {
                    if new_len / 2 >= PAR_PAIRS_THRESHOLD {
                        let chunk_pairs = (new_len / 64).max(1024);
                        self.ra
                            .par_chunks(chunk_pairs * 4)
                            .zip(self.scratch[..new_len].par_chunks_mut(chunk_pairs * 2))
                            .enumerate()
                            .map(|(chunk_idx, (src, dst))| {
                                Self::fold_bound_chunk(
                                    src,
                                    dst,
                                    challenge,
                                    chunk_idx * chunk_pairs,
                                    base,
                                    two_step,
                                )
                            })
                            .reduce(|| [F::zero(); 4], Self::merge_sums)
                    } else {
                        Self::fold_bound_chunk(
                            &self.ra,
                            &mut self.scratch[..new_len],
                            challenge,
                            0,
                            base,
                            two_step,
                        )
                    }
                }
                #[cfg(not(feature = "parallel"))]
                Self::fold_bound_chunk(
                    &self.ra,
                    &mut self.scratch[..new_len],
                    challenge,
                    0,
                    base,
                    two_step,
                )
            };
            std::mem::swap(&mut self.ra, &mut self.scratch);
            self.ra.truncate(new_len);
            sums
        } else {
            if self.ra.len() < 2 {
                return Err(SumcheckKernelError::ComputeBackend {
                    backend: "optimized",
                    message: "RAM RAF evaluation table too short for first round".to_owned(),
                });
            }
            let base = self.unmap_base;
            let two_step = self.unmap_step + self.unmap_step;
            #[cfg(feature = "parallel")]
            if self.ra.len() / 2 >= PAR_PAIRS_THRESHOLD {
                let chunk_pairs = (self.ra.len() / 64).max(1024);
                self.ra
                    .par_chunks(chunk_pairs * 2)
                    .enumerate()
                    .map(|(chunk_idx, chunk)| {
                        Self::fold_unbound_chunk(chunk, chunk_idx * chunk_pairs, base, two_step)
                    })
                    .reduce(|| [F::zero(); 4], Self::merge_sums)
            } else {
                Self::fold_unbound_chunk(&self.ra, 0, base, two_step)
            }
            #[cfg(not(feature = "parallel"))]
            Self::fold_unbound_chunk(&self.ra, 0, base, two_step)
        };

        Ok(self.build_poly(sums, round, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if self.ra.len() < 2 {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "optimized",
                message: "RAM RAF evaluation table too short for final bind".to_owned(),
            });
        }
        self.unmap_base += bind * self.unmap_step;
        self.unmap_step += self.unmap_step;
        let final_val = self.ra[0] + bind * (self.ra[1] - self.ra[0]);
        self.ra.truncate(1);
        self.ra[0] = final_val;
        self.progress.advance();
        Ok(())
    }
}

impl<F: JoltField, S: 'static> SumcheckKernel<F> for RafEvaluationKernel<F, S> {
    type Relation = RamRafEvaluation<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamRafEvaluationOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(RamRafEvaluationOutputClaims { ram_ra: self.ra[0] })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let id = JoltDerivedId::from(RamRafEvaluationPublic::UnmapAddress);
        pin_derived_term(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            self.unmap_base,
        )
    }
}

/// The streaming stage-2 RAF slot: [`fold_parts`](super::ram_trace::fold_parts)
/// sums `ra_folded` over the session's [`RamEventLog`], each access's weight
/// one split-eq product, in `O(events + √T + K)`.
pub struct StreamingRamRafEvaluation;

impl<F: JoltField> PrepareKernel<F, RamRafEvaluation<F>> for StreamingRamRafEvaluation {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRafEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>> {
        prepare_folded::<F, ()>(inputs, |log_t, tau_low, addresses| {
            let log = RamEventLog::shared(session, witness, log_t, addresses)?;
            let eq_cycle = TensorEqTable::new(tau_low);
            Ok(super::ram_trace::fold_parts(
                log.events(),
                addresses,
                |ra_folded, _, events| {
                    for event in events {
                        if let Some(address) = event.address {
                            ra_folded[address as usize] +=
                                eq_cycle.evaluate_index(event.cycle as usize);
                        }
                    }
                },
            ))
        })
    }
}

/// The RAF kernel over `fold(log_T, τ_low, K)`'s cycle-folded `ra`, after the
/// relation's geometry checks.
fn prepare_folded<F: JoltField, S: 'static>(
    inputs: ProverInputs<'_, F, RamRafEvaluation<F>>,
    fold: impl FnOnce(usize, &[F], usize) -> Result<Vec<F>, KernelError<F>>,
) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>> {
    let relation = inputs.relation;
    let dimensions = relation.read_write_dimensions();
    let ram_log_k = relation.ram_log_k();
    let tau_low = relation.tau_low();
    if tau_low.len() != dimensions.log_t() || ram_log_k != dimensions.log_k() {
        return Err(KernelError::InvariantViolation {
            reason: "RAM RAF evaluation inputs disagree with the trace/address geometry",
        });
    }

    let addresses = 1usize << ram_log_k;
    let ra_folded = fold(dimensions.log_t(), tau_low, addresses)?;
    let kernel = Box::new(RafEvaluationKernel::<F, S>::new(
        ram_log_k,
        relation.lowest_address(),
        ra_folded,
    )?);
    RamAddressKernel::wrap(kernel, dimensions, relation)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::ReadWriteDimensions;
    use jolt_claims::protocols::jolt::geometry::ram::{
        ram_ra_raf_evaluation, RamRafEvaluationDimensions,
    };
    use jolt_claims::protocols::jolt::relations::ram::RamRafEvaluationInputClaims;
    use jolt_claims::NoChallenges;
    use jolt_field::{Fr, Ring, Zero};
    use jolt_witness::TraceBackend;
    #[cfg(feature = "parallel")]
    use rayon::ThreadPoolBuilder;

    use super::super::testing::{
        assert_parity, ram_fixture, random_scalars, with_ram_fixture, FixtureShape, RamOp,
    };
    use super::*;
    use crate::reference::views::cycle_fold;
    use crate::ReferenceBackend;

    #[test]
    fn matches_reference_on_mixed_traffic() {
        let shape = FixtureShape { log_t: 4, ram_k: 8 };
        let ops = vec![
            RamOp::Write { word: 6, post: 2 },
            RamOp::Read { word: 6 },
            RamOp::None,
            RamOp::Write { word: 3, post: 9 },
            RamOp::UnmappedWrite { pre: 4, post: 1 },
            RamOp::Read { word: 3 },
            RamOp::Read { word: 6 },
        ];
        run_parity(&ram_fixture(shape, Vec::new(), ops), shape);
    }

    #[test]
    fn matches_reference_without_ram_events() {
        let shape = FixtureShape { log_t: 4, ram_k: 8 };
        run_parity(&ram_fixture(shape, Vec::new(), Vec::new()), shape);
    }

    #[test]
    fn matches_reference_across_fold_parts() {
        let shape = FixtureShape { log_t: 6, ram_k: 4 };
        let ops = (0..40)
            .map(|i| match i % 3 {
                0 => RamOp::Write {
                    word: 2 + i % 2,
                    post: i,
                },
                1 => RamOp::Read { word: 2 + i % 2 },
                _ => RamOp::None,
            })
            .collect();
        let witness = ram_fixture(shape, Vec::new(), ops);
        let check = || run_parity(&witness, shape);
        #[cfg(feature = "parallel")]
        ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(check);
        #[cfg(not(feature = "parallel"))]
        check();
    }

    /// The default and streaming slots against the reference tier at every
    /// supported phase split.
    fn run_parity(witness: &TraceBackend, shape: FixtureShape) {
        let tau_low = random_scalars(shape.log_t, 83);
        for (phase1, phase2) in [
            (shape.log_t, shape.log_k()),
            (0, shape.log_k()),
            (shape.log_t - 1, 1),
            (0, 0),
        ] {
            let read_write_dimensions =
                ReadWriteDimensions::new(shape.log_t, shape.log_k(), phase1, phase2);
            let relation = RamRafEvaluation::<Fr>::new(
                read_write_dimensions,
                RamRafEvaluationDimensions::try_from(read_write_dimensions).unwrap(),
                shape.log_k(),
                super::super::testing::fixture_lowest_address(),
                tau_low.clone(),
            );
            let claims = RamRafEvaluationInputClaims {
                ram_address: Fr::from_u64(0),
            };
            let points = RamRafEvaluationInputClaims::<Vec<Fr>>::default();
            let challenges = NoChallenges::default();
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };

            let ra_folded =
                cycle_fold::<Fr>(witness, ram_ra_raf_evaluation(), shape.log_k(), &tau_low)
                    .unwrap();
            let lowest = super::super::testing::fixture_lowest_address();
            let input_claim: Fr = (0..shape.ram_k as u64)
                .map(|k| Fr::from_u64(8 * k + lowest) * ra_folded[k as usize])
                .sum();

            let slots: [&dyn PrepareKernel<Fr, RamRafEvaluation<Fr>>; 2] =
                [&OptimizedBackend, &StreamingRamRafEvaluation];
            for slot in slots {
                let reference = PrepareKernel::<Fr, _>::prepare(
                    &ReferenceBackend,
                    &mut ProofSession::default(),
                    witness,
                    inputs(),
                )
                .unwrap();
                let optimized = slot
                    .prepare(&mut ProofSession::default(), witness, inputs())
                    .unwrap();
                assert_parity(
                    reference,
                    optimized,
                    input_claim * Fr::pow2(shape.log_t - phase1),
                    &inputs(),
                    89,
                );
            }
        }
    }

    #[test]
    fn rejects_inconsistent_geometry() {
        let shape = FixtureShape { log_t: 4, ram_k: 8 };
        with_ram_fixture(shape, vec![RamOp::None; 3], |witness| {
            for (read_write_dimensions, raf_dimensions) in [
                (
                    ReadWriteDimensions::new(4, 3, 3, 4),
                    ReadWriteDimensions::new(4, 3, 3, 4),
                ),
                (
                    ReadWriteDimensions::new(4, 3, 0, 3),
                    ReadWriteDimensions::new(4, 3, 4, 3),
                ),
                (
                    ReadWriteDimensions::new(4, 3, 4, 3),
                    ReadWriteDimensions::new(4, 3, 0, 3),
                ),
            ] {
                let relation = RamRafEvaluation::<Fr>::new(
                    read_write_dimensions,
                    RamRafEvaluationDimensions::try_from(raf_dimensions).unwrap(),
                    shape.log_k(),
                    super::super::testing::fixture_lowest_address(),
                    random_scalars(shape.log_t, 83),
                );
                let claims = RamRafEvaluationInputClaims {
                    ram_address: Fr::from_u64(0),
                };
                let points = RamRafEvaluationInputClaims::<Vec<Fr>>::default();
                let challenges = NoChallenges::default();
                let result = PrepareKernel::<Fr, _>::prepare(
                    &OptimizedBackend,
                    &mut ProofSession::default(),
                    witness,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                );
                assert!(matches!(
                    result.map(|_| ()),
                    Err(KernelError::InvariantViolation { .. })
                ));
            }
        });
    }

    #[test]
    fn matches_reference_above_parallel_threshold() {
        use jolt_poly::{BindingOrder, Polynomial};
        let (ram_log_k, addresses, lowest) = (14usize, 1usize << 14, 0x8000_0000u64);
        let mut ra = vec![Fr::zero(); addresses];
        for i in (0..addresses).step_by(7) {
            ra[i] = Fr::from_u64(1 + (i as u64) * 13);
        }
        ra[addresses - 1] = Fr::from_u64(999);
        let mut prev: Fr = ra
            .iter()
            .enumerate()
            .map(|(k, &v)| Fr::from_u64(lowest + 8 * k as u64) * v)
            .sum();
        let mut kernel = RafEvaluationKernel::<Fr, ()>::new(ram_log_k, lowest, ra.clone()).unwrap();
        let mut unmap = Polynomial::new(
            (0..addresses as u64)
                .map(|k| Fr::from_u64(lowest + 8 * k))
                .collect(),
        );
        let mut ra_poly = Polynomial::new(ra);
        let challenges: Vec<Fr> = (0..ram_log_k)
            .map(|r| {
                [
                    Fr::zero(),
                    Fr::from_u64(1),
                    Fr::from_u64(100 + r as u64 * 17),
                    Fr::from_u64(100 + r as u64 * 17),
                ][r % 4]
            })
            .collect();
        let mut prev_c = None;
        for (round, &c) in challenges.iter().enumerate() {
            let poly = kernel.prove_round(prev_c, round, prev).unwrap();
            let mut expected = [Fr::zero(); 3];
            for k in 0..(ra_poly.len() / 2) {
                let (u0, u1) = (unmap.evals()[2 * k], unmap.evals()[2 * k + 1]);
                let (a0, a1) = (ra_poly.evals()[2 * k], ra_poly.evals()[2 * k + 1]);
                expected[0] += u0 * a0;
                expected[1] += u1 * a1;
                expected[2] += (u1 + u1 - u0) * (a1 + a1 - a0);
            }
            assert_eq!(
                poly.coefficients(),
                UnivariatePoly::from_evals(&expected).coefficients(),
                "round {round}"
            );
            prev = poly.evaluate(c);
            prev_c = Some(c);
            unmap.bind_with_order(c, BindingOrder::LowToHigh);
            ra_poly.bind_with_order(c, BindingOrder::LowToHigh);
        }
        kernel.finish_rounds(challenges[ram_log_k - 1]).unwrap();
        let out = kernel
            .output_claims(&RamRafEvaluationInputClaims {
                ram_address: Fr::zero(),
            })
            .unwrap();
        assert_eq!(
            (out.ram_ra, kernel.unmap_base),
            (ra_poly.evals()[0], unmap.evals()[0])
        );
    }
}
