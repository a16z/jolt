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
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::RandomAccessRows;

use crate::abi::OuterKernels;
use crate::resident::ResidentTrace;
use crate::rounds::{
    combine, dense_rows, reduction_chunks, round_error, Factors, RoundPlan, RoundScratch, TERMS,
    THREADS,
};
use crate::slot::{device_error, Decline, Kernel, Plan, PlanContext};
use crate::spartan::{self, Scan, Source};
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = OuterRemainder<Scalar>;
pub(crate) const NODES: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE - 1;

pub(crate) fn dense_cycles(local: usize) -> usize {
    if cfg!(feature = "akita") && local >= 1024 {
        // At depth one, Bz occupies the two future bound columns. The
        // half-size spare can hold the guard masks and both lookup tables.
        (local / 2).min(dense_rows(4, 12 << 30))
    } else {
        spartan::dense_cycles(local)
    }
}

pub(crate) fn grid(cycles: u32, width: u32, uniskip: bool) -> (u32, u32, u32) {
    const GROUPS: u32 = OuterKernels::<Scalar>::OPENING_GROUPS;
    let threads = if cfg!(feature = "akita") {
        256
    } else {
        THREADS
    };
    if uniskip {
        (cycles.div_ceil(threads), 1, threads)
    } else if cfg!(feature = "akita") {
        (cycles.div_ceil(64 * threads), GROUPS, threads)
    } else {
        (cycles / width, GROUPS, threads)
    }
}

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
        let (front_blocks, ..) = grid(local as u32, inner as u32, true);
        let front = NODES * (front_blocks as usize + 1) + 5 * inner + outer;
        // The cached first bind keeps spare live across the endpoint reduction.
        let chunks = reduction_chunks((local as u32).div_ceil(THREADS));
        let rounds = RoundScratch::fields(log_t + 1, cx.workers) + TERMS * chunks as usize;
        // Openings run after the last dense table has been released.
        let (blocks, ..) = grid(local as u32, inner as u32, false);
        let openings =
            INPUTS * (1 + blocks as usize + reduction_chunks(blocks) as usize) + 2 * inner + outer;
        let fields = (6 * dense_cycles(local) + rounds.max(front)).max(openings);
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

    fn materialize(
        &self,
        coefficients: &[[Scalar; 4]],
        eq: &GruenSplitEqPolynomial<Scalar>,
    ) -> Result<(), KernelError<Scalar>> {
        if coefficients.len() != INPUTS + 1 {
            return Err(KernelError::InvariantViolation {
                reason: "outer column count disagrees with RV64",
            });
        }
        let radix = Scalar::from_u128(1 << 64);
        let weights: Arc<[[Scalar; 8]]> = coefficients
            .iter()
            .map(|&[a, b, c, d]| [a, a * radix, b, b * radix, c, c * radix, d, d * radix])
            .collect();
        let local = self.trace.cycles / self.trace.workers();
        let plans = RoundPlan::shards(eq, self.trace.workers()).map_err(device_error)?;
        let requests = self
            .next
            .iter()
            .zip(plans)
            .map(|(&next, plan)| Scan::Prepare {
                plan,
                next,
                local,
                source: Source::Outer(Arc::clone(&weights)),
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

    fn openings(&self, cycle: &[Scalar]) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        self.rows::<INPUTS>(cycle, &[Scalar::one(), Scalar::from_u128(1 << 64)])
            .map(Vec::from)
            .map_err(round_error)
    }
}
