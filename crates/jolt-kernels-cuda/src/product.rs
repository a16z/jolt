use std::sync::{Arc, OnceLock};

use jolt_cuda::AbiType;
use jolt_field::{One, Ring, Zero};
use jolt_kernels::__device::{
    claim_reduction_suffix_vars, OptimizedProductRemainder, OptimizedProductUniskip,
    ProductScanner, SpartanRound,
};
use jolt_kernels::uniskip::{ProductUniskipUpstream, UniskipKernel};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_witness::RandomAccessRows;

use crate::prefix::{PrefixFold, MIN_CYCLES};
use crate::resident::ResidentTrace;
use crate::rounds::{combine, round_error, Factors, RoundPlan, RoundScratch, THREADS};
use crate::slot::{device_error, Decline, Kernel, Plan, PlanContext};
use crate::spartan::Scan;
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = ProductRemainder<Scalar>;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaProduct {
    trace: Arc<ResidentTrace>,
    fold: Arc<Stage2Fold>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Stage2Fold {
    next: Vec<Next>,
    folded: OnceLock<(Vec<Scalar>, Vec<[Scalar; 10]>)>,
}

impl Paired for CudaProduct {
    type Relation = Relation;
    type Inputs = ProductUniskipUpstream<Scalar>;

    fn plan(cx: PlanContext, log_t: usize) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        if !cycles.is_power_of_two() || cycles.ilog2() as usize != log_t {
            return Err(Decline::UnsupportedShape("product trace domain mismatch"));
        }
        let local = cycles / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let height = 1 << claim_reduction_suffix_vars(log_t);
        let width = cycles / height;
        if height < cx.workers || local > u32::MAX as usize || width > i32::MAX as usize {
            return Err(Decline::UnsupportedShape("product shard does not fit"));
        }
        let high = height / cx.workers;
        let partials = 3 * (1 + local.div_ceil(THREADS as usize));
        // Factor table and half-sized bind destination plus the largest
        // concurrent scratch, including both batches' folded columns.
        let rounds = RoundScratch::fields(log_t, cx.workers);
        let scratch = (width + high + partials + 10).max(rounds + Stage2Fold::fields(&cx));
        cx.trace((3 * local + scratch) * size_of::<<Scalar as AbiType>::Device>())
    }

    fn begin(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[Scalar],
        trace: Arc<ResidentTrace>,
        next: Vec<Next>,
    ) -> Result<Self, KernelError<Scalar>> {
        let fold = Arc::new(Stage2Fold {
            next,
            folded: OnceLock::new(),
        });
        let scanner = Self { trace, fold };
        OptimizedProductUniskip::with_scanner(session, rows, tau, &scanner)?;
        session.park(Arc::clone(&scanner.fold));
        Ok(scanner)
    }

    fn first_round(
        session: &mut ProofSession,
        tau: &[Scalar],
        inputs: &Self::Inputs,
    ) -> Result<UnivariatePoly<Scalar>, KernelError<Scalar>> {
        OptimizedProductUniskip.first_round_poly(session, tau, inputs)
    }

    fn remainder(
        self,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedProductRemainder::with_scanner(session, inputs, self)
    }
}

fn product_weights([a, b, c, halt]: [Scalar; 4]) -> [Scalar; 5] {
    [a, b, c, halt, a * Scalar::from_u128(1 << 64)]
}

impl ProductScanner<Scalar> for CudaProduct {
    fn uniskip(
        &self,
        tau: &[Scalar],
        weights: [[Scalar; 4]; 2],
    ) -> Result<[Scalar; 2], KernelError<Scalar>> {
        let (hi, lo) = tau.split_at(claim_reduction_suffix_vars(tau.len()));
        let inner = EqPolynomial::evals(lo, None);
        let outer = EqPolynomial::evals(hi, None);
        let weights = Arc::new(weights.map(product_weights));
        let scales = [Scalar::one()];
        let factors = Factors::shards(&inner, &outer, &scales, self.trace.workers());
        let requests = self
            .fold
            .next
            .iter()
            .zip(factors)
            .map(|(&next, eq)| Scan::ProductUniskip {
                next,
                eq,
                weights: Arc::clone(&weights),
            });
        self.trace
            .spartan(requests)
            .and_then(combine)
            .map_err(device_error)
    }

    fn materialize(
        &self,
        weights: [Scalar; 4],
        eq: &GruenSplitEqPolynomial<Scalar>,
    ) -> Result<(), KernelError<Scalar>> {
        let weights = Arc::new(product_weights(weights));
        let local = self.trace.cycles / self.trace.workers();
        let plans = RoundPlan::shards(eq, self.trace.workers()).map_err(device_error)?;
        let requests = self
            .fold
            .next
            .iter()
            .zip(plans)
            .map(|(&next, plan)| Scan::ProductTables {
                plan,
                next,
                local,
                weights: Arc::clone(&weights),
            });
        let _ = self.trace.spartan(requests).map_err(device_error)?;
        Ok(())
    }

    fn round(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        self.trace.spartan_round(bind, pairs)
    }

    fn openings(&self, point: &[Scalar]) -> Result<[Scalar; 10], SumcheckKernelError<Scalar>> {
        let (hi, lo) = point.split_at(claim_reduction_suffix_vars(point.len()));
        let owned;
        let rows = if let Some((prefix, rows)) = self.fold.folded.get() {
            if prefix != lo {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "product and instruction prefix points disagree",
                });
            }
            rows
        } else {
            // The instruction slot can decline independently of the product.
            owned = self
                .fold
                .rows(&self.trace, &EqPolynomial::evals(lo, None))?;
            &owned
        };
        let mut sums = [Scalar::zero(); 10];
        for (row, weight) in rows.iter().zip(EqPolynomial::<Scalar>::evals(hi, None)) {
            for (sum, &x) in sums.iter_mut().zip(row) {
                *sum += weight * x;
            }
        }
        Ok(sums)
    }
}

impl Stage2Fold {
    // The joint fold also bounds the instruction-only path when product declined.
    pub(crate) fn fields(cx: &PlanContext) -> usize {
        if cx.rows.cycles() / cx.workers < MIN_CYCLES {
            return 0;
        }
        PrefixFold {
            suffix_vars: claim_reduction_suffix_vars(cx.rows.cycles().ilog2() as usize),
            columns: 10,
        }
        .fields(cx, 0)
    }

    fn rows(
        &self,
        trace: &ResidentTrace,
        eq: &[Scalar],
    ) -> Result<Vec<[Scalar; 10]>, SumcheckKernelError<Scalar>> {
        let high = trace.cycles / trace.workers() / eq.len();
        let eq: Arc<[Scalar]> = eq.into();
        let requests = self.next.iter().map(|&next| Scan::ProductFold {
            next,
            eq: Arc::clone(&eq),
            high,
        });
        let mut rows = Vec::with_capacity(high * trace.workers());
        for shard in trace.spartan(requests).map_err(round_error)? {
            if shard.len() != 10 * high {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong stage 2 fold length",
                });
            }
            rows.extend_from_slice(shard.as_chunks::<10>().0);
        }
        Ok(rows)
    }

    pub(crate) fn instruction(
        &self,
        trace: &ResidentTrace,
        prefix: &[Scalar],
        eq: &[Scalar],
    ) -> Result<Vec<[Scalar; 5]>, SumcheckKernelError<Scalar>> {
        let rows = self.rows(trace, eq)?;
        let operands = rows
            .iter()
            .map(|&[a, b, c, d, e, ..]| [a, b, c, d, e])
            .collect();
        self.folded.set((prefix.to_vec(), rows)).map_err(|_| {
            SumcheckKernelError::InvariantViolation {
                reason: "stage 2 fold was already computed",
            }
        })?;
        Ok(operands)
    }
}
