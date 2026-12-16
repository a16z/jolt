use std::sync::{Arc, OnceLock};

use jolt_cuda::AbiType;
use jolt_field::{One, Ring, Zero};
use jolt_kernels::__device::{
    claim_reduction_suffix_vars, OptimizedProductRemainder, OptimizedProductUniskip,
    ProductScanner, SpartanRound,
};
use jolt_kernels::uniskip::{ProductUniskipUpstream, UniskipKernel};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_witness::RandomAccessRows;

use crate::resident::ResidentTrace;
use crate::rounds::{combine, round_error, Factors};
use crate::slot::{device_error, Decline, Kernel, Plan, PlanContext};
use crate::spartan::{Scan, THREADS};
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
        if local < 512 {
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
        let scratch = (width + high + partials + 10).max(width + 10 * high);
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

    fn materialize(&self, weights: [Scalar; 4]) -> Result<(), KernelError<Scalar>> {
        let weights = Arc::new(product_weights(weights));
        let local = self.trace.cycles / self.trace.workers();
        let requests = self.fold.next.iter().map(|&next| Scan::ProductTables {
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
        inner: &[Scalar],
        outer: &[Scalar],
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        self.trace.spartan_round(bind, inner, outer)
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

#[cfg(all(test, feature = "cuda"))]
#[expect(clippy::unwrap_used, reason = "test fixtures")]
mod gpu {
    use std::any::type_name;

    use jolt_claims::protocols::jolt::geometry::spartan::SpartanProductDimensions;
    use jolt_claims::NoChallenges;
    use jolt_kernels::reference::spartan_product::ReferenceProductRemainder;
    use jolt_kernels::{PrepareKernel, ReferenceBackend};
    use jolt_verifier::stages::stage2::product_remainder::product_remainder_input_values_from_uniskip_output;
    use jolt_verifier::stages::stage2::product_uniskip::ProductUniskipInputClaims;

    use super::*;
    use crate::tests::{
        fixture,
        gpu::{check_instruction, check_rounds},
    };
    use crate::{CudaBackend, CudaConfig, Policy};

    #[test]
    fn product_uniskip_rounds_and_openings_match_reference() {
        let mut backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Fallback,
            ..Default::default()
        })
        .unwrap();
        let reference: &dyn UniskipKernel<Scalar, Relation, ProductUniskipUpstream<Scalar>> =
            &ReferenceBackend;
        let log_t = 11;
        let tau: Vec<_> = (0..log_t)
            .map(|i| Scalar::from_u64(13 * i as u64 + 37))
            .collect();
        let high = Scalar::from_u64(71);
        let r = Scalar::from_u64(89);
        let relation = Relation::new(SpartanProductDimensions::new(log_t), r, high, tau.clone());
        for (physical, product_gpu, instruction_gpu) in
            [(1024, true, false), (1733, false, true), (1733, true, true)]
        {
            backend.config.reserve_bytes = if product_gpu { 0 } else { u64::MAX };
            let (front, remainder) = backend.paired::<CudaProduct>(
                Box::new(OptimizedProductUniskip),
                Box::new(OptimizedProductRemainder),
            );
            backend.config.reserve_bytes = if instruction_gpu { 0 } else { u64::MAX };
            let witness = fixture(log_t, physical);
            let mut cpu = ProofSession::default();
            let mut gpu = ProofSession::default();
            reference.prepare(&mut cpu, log_t, &tau, &witness).unwrap();
            front.prepare(&mut gpu, log_t, &tau, &witness).unwrap();
            assert_eq!(
                front.implementation(&gpu) == type_name::<CudaProduct>(),
                product_gpu
            );
            // The fixture has no stage 1 proof. At each base node the
            // reference's Lagrange kernel picks the corresponding lane.
            let mut upstream = ProductUniskipUpstream {
                openings: ProductUniskipInputClaims {
                    product: Scalar::zero(),
                    should_branch: Scalar::zero(),
                    halt: Scalar::zero(),
                    halt_panic: Scalar::zero(),
                },
                claimed_panic: false,
            };
            let [product, should_branch, halt_panic] = [-1, 0, 1].map(|node| {
                let node = Scalar::from_i64(node);
                reference
                    .first_round_poly(&mut cpu, &[node], &upstream)
                    .unwrap()
                    .evaluate(node)
            });
            upstream.openings = ProductUniskipInputClaims {
                product,
                should_branch,
                halt: Scalar::zero(),
                halt_panic,
            };
            let poly = reference
                .first_round_poly(&mut cpu, &[high], &upstream)
                .unwrap();
            assert_eq!(
                front
                    .first_round_poly(&mut gpu, &[high], &upstream)
                    .unwrap(),
                poly
            );
            let claim = poly.evaluate(r);
            let claims = product_remainder_input_values_from_uniskip_output(claim);
            let points = Default::default();
            let challenges = NoChallenges::default();
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let mut expected = ReferenceProductRemainder
                .prepare(&mut cpu, &witness, inputs())
                .unwrap();
            let mut actual = remainder.prepare(&mut gpu, &witness, inputs()).unwrap();
            assert_eq!(
                actual.implementation().contains(type_name::<CudaProduct>()),
                product_gpu
            );
            // The device instruction fold runs before product extraction.
            // A host instruction walk instead consumes the product's cache.
            if instruction_gpu {
                check_instruction(&backend, &mut gpu, &witness, &tau, true);
            }
            check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
            if !instruction_gpu {
                check_instruction(&backend, &mut gpu, &witness, &tau, false);
            }
        }
    }
}
