use std::sync::Arc;

pub(crate) use jolt_claims::protocols::composed::r1cs::rv64::NUM_R1CS_INPUTS as INPUTS;
use jolt_claims::protocols::composed::r1cs::SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE;
use jolt_cuda::{AbiType, CudaError};
use jolt_field::{One, Ring};
use jolt_kernels::__device::{
    OptimizedOuterRemainder, OptimizedOuterUniskip, OuterScanner, SpartanRound,
};
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::RandomAccessRows;

use crate::resident::ResidentTrace;
use crate::rounds::{combine, round_error, Factors};
use crate::slot::{device_error, Decline, Kernel, Plan, PlanContext};
use crate::spartan::{Scan, THREADS};
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = OuterRemainder<Scalar>;
pub(crate) const NODES: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE - 1;

impl Paired for CudaOuter {
    type Relation = Relation;
    type Inputs = ();
    fn plan(cx: PlanContext, log_t: usize) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        if !cycles.is_power_of_two() || cycles.ilog2() as usize != log_t {
            return Err(Decline::UnsupportedShape("outer trace domain mismatch"));
        }
        let local = cycles / cx.workers;
        if local < 512 {
            return Err(Decline::BelowMinimumSize);
        }
        if local > u32::MAX as usize {
            return Err(Decline::UnsupportedShape("outer shard too large"));
        }
        let inner = 1 << (log_t / 2);
        let outer = local / inner;
        let coefficients = 8 * (INPUTS + 1);
        let partials = INPUTS * (1 + local.div_ceil(THREADS as usize));
        // Two [Az,Bz] buffers, the second at half size, plus either the
        // linear forms or the largest reduction and split equality factors.
        let fields = 6 * local + coefficients.max(partials + 5 * inner + outer);
        cx.trace(fields * size_of::<<Scalar as AbiType>::Device>())
    }

    fn begin(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[Scalar],
        trace: Arc<ResidentTrace>,
        next: Vec<Next>,
    ) -> Result<Self, KernelError<Scalar>> {
        let scanner = Self { trace, next };
        OptimizedOuterUniskip::with_scanner(session, rows, tau, &scanner)?;
        Ok(scanner)
    }

    fn first_round(
        session: &mut ProofSession,
        tau: &[Scalar],
        inputs: &(),
    ) -> Result<UnivariatePoly<Scalar>, KernelError<Scalar>> {
        OptimizedOuterUniskip.first_round_poly(session, tau, inputs)
    }

    fn remainder(
        self,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedOuterRemainder::with_scanner(session, inputs, self)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaOuter {
    trace: Arc<ResidentTrace>,
    next: Vec<Next>,
}

impl CudaOuter {
    fn rows<const N: usize>(
        &self,
        cycle: &[Scalar],
        scales: &[Scalar],
    ) -> Result<[Scalar; N], CudaError> {
        let (outer, inner) = cycle.split_at(cycle.len().div_ceil(2));
        let outer = EqPolynomial::evals(outer, None);
        let inner = EqPolynomial::evals(inner, None);
        let factors = Factors::shards(&inner, &outer, scales, self.trace.workers());
        combine(
            self.trace
                .spartan(
                    self.next
                        .iter()
                        .zip(factors)
                        .map(|(&next, eq)| Scan::OuterRows {
                            next,
                            eq,
                            uniskip: N == NODES,
                        }),
                )?,
        )
    }
}

impl OuterScanner<Scalar> for CudaOuter {
    fn uniskip(
        &self,
        cycle: &[Scalar],
        stream: Scalar,
    ) -> Result<[Scalar; NODES], KernelError<Scalar>> {
        let radix = Scalar::from_u128(1 << 64);
        let first = Scalar::one() - stream;
        self.rows(
            cycle,
            &[
                first,
                first * radix,
                stream,
                stream * radix,
                stream * radix * radix,
            ],
        )
        .map_err(device_error)
    }

    fn materialize(&self, coefficients: &[[Scalar; 4]]) -> Result<(), KernelError<Scalar>> {
        if coefficients.len() != INPUTS + 1 {
            return Err(KernelError::InvariantViolation {
                reason: "outer column count disagrees with RV64",
            });
        }
        let radix = Scalar::from_u128(1 << 64);
        let weights: Arc<[Scalar]> = coefficients
            .iter()
            .flatten()
            .flat_map(|&w| [w, w * radix])
            .collect();
        let local = self.trace.cycles / self.trace.workers();
        let requests = self.next.iter().map(|&next| Scan::OuterTables {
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

    fn openings(&self, cycle: &[Scalar]) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        self.rows::<INPUTS>(cycle, &[Scalar::one(), Scalar::from_u128(1 << 64)])
            .map(Vec::from)
            .map_err(round_error)
    }
}

#[cfg(all(test, feature = "cuda"))]
#[expect(clippy::unwrap_used, reason = "test fixtures")]
mod gpu {
    use jolt_claims::protocols::jolt::geometry::spartan::SpartanOuterDimensions;
    use jolt_claims::NoChallenges;
    use jolt_kernels::reference::spartan_outer::ReferenceOuterRemainder;
    use jolt_kernels::ReferenceBackend;
    use jolt_poly::lagrange::centered_domain_start;
    use jolt_verifier::stages::stage1::outer_remainder::outer_remainder_input_values_from_uniskip_output;

    use super::*;
    use crate::{tests::fixture, CudaBackend, CudaConfig, Policy};
    use jolt_kernels::PrepareKernel;
    use std::any::type_name;

    #[test]
    fn outer_front_rounds_and_openings_match_reference() {
        let backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Strict,
            ..Default::default()
        })
        .unwrap();
        let (front, remainder) = backend.paired::<CudaOuter>(
            Box::new(ReferenceBackend),
            Box::new(ReferenceOuterRemainder),
        );
        let reference: &dyn UniskipKernel<Scalar, Relation> = &ReferenceBackend;
        let log_t = 11;
        let tau: Vec<_> = (0..log_t + 2)
            .map(|i| Scalar::from_u64(13 * i as u64 + 37))
            .collect();
        // These extraction fixtures satisfy the pair of RAM-address constraints
        // at the first base node, but need not satisfy the complete R1CS.
        let r = Scalar::from_i64(centered_domain_start(SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE).unwrap());
        let relation = Relation::new(SpartanOuterDimensions::rv64(log_t), tau.clone(), r);
        for physical in [1003, 1733] {
            let witness = fixture(log_t, physical);
            let mut cpu = ProofSession::default();
            let mut gpu = ProofSession::default();
            reference.prepare(&mut cpu, log_t, &tau, &witness).unwrap();
            front.prepare(&mut gpu, log_t, &tau, &witness).unwrap();
            let poly = reference.first_round_poly(&mut cpu, &[], &()).unwrap();
            assert_eq!(front.first_round_poly(&mut gpu, &[], &()).unwrap(), poly);
            let mut claim = poly.evaluate(r);
            let claims = outer_remainder_input_values_from_uniskip_output(claim);
            let points = Default::default();
            let challenges = NoChallenges::default();
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let mut expected = ReferenceOuterRemainder
                .prepare(&mut cpu, &witness, inputs())
                .unwrap();
            let mut actual = remainder.prepare(&mut gpu, &witness, inputs()).unwrap();
            assert!(actual.implementation().contains(type_name::<CudaOuter>()));
            let mut bind = None;
            for round in 0..=log_t {
                let poly = expected.prove_round(bind, round, claim).unwrap();
                assert_eq!(
                    actual.prove_round(bind, round, claim).unwrap(),
                    poly,
                    "round {round}"
                );
                let challenge = Scalar::from_u64(11 * round as u64 + 29);
                claim = poly.evaluate(challenge);
                bind = Some(challenge);
            }
            expected.finish_rounds(bind.unwrap()).unwrap();
            actual.finish_rounds(bind.unwrap()).unwrap();
            assert_eq!(
                actual.output_claims(&claims).unwrap(),
                expected.output_claims(&claims).unwrap()
            );
        }
    }
}
