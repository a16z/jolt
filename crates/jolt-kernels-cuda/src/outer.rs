use std::sync::Arc;

use jolt_claims::protocols::composed::r1cs::{
    rv64::NUM_R1CS_INPUTS as INPUTS, SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
};
use jolt_cuda::{AbiType, CudaError, Violation};
use jolt_field::{One, Ring};
use jolt_kernels::__device::{
    OptimizedOuterRemainder, OptimizedOuterUniskip, OuterScanner, SpartanRound,
};
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::RandomAccessRows;

use crate::resident::ResidentTrace;
use crate::rounds::{combine, Factors, RoundPlan, RoundScratch, THREADS};
use crate::slot::{device_error, round_error, Decline, Kernel, Plan, PlanContext};
use crate::spartan::Scan;
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = OuterRemainder<Scalar>;
const NODES: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE - 1;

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
        let blocks = local.div_ceil(THREADS as usize);
        let partials = INPUTS * (1 + blocks.max(outer));
        // Two [Az,Bz] buffers, the second at half size, plus either the
        // linear forms with the round scratch, or the uni-skip and opening
        // partials with their split equality factors.
        let rounds = RoundScratch::fields(log_t + 1, cx.workers);
        let fields = 6 * local + (coefficients + rounds).max(partials + 5 * inner + outer);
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

/// A row kernel with the inner-factor scales that its `eq` layout holds.
#[derive(Clone, Copy)]
pub(crate) enum RowKernel {
    Uniskip([Scalar; 5]),
    Openings([Scalar; 2]),
}

impl RowKernel {
    fn scales(&self) -> &[Scalar] {
        match self {
            Self::Uniskip(scales) => scales,
            Self::Openings(scales) => scales,
        }
    }

    pub(crate) fn columns(&self) -> usize {
        match self {
            Self::Uniskip(_) => NODES,
            Self::Openings(_) => INPUTS,
        }
    }

    /// The bounds contract of `outer_uniskip` and `outer_openings`: one
    /// `width`-sized table per scale, then one outer weight per `width` terms.
    pub(crate) fn check(&self, eq: &Factors) -> Result<(), CudaError> {
        let layout = (eq.width > 0 && eq.terms.is_multiple_of(eq.width))
            .then(|| self.scales().len() * eq.width + eq.terms / eq.width);
        if layout == Some(eq.values.len()) {
            return Ok(());
        }
        Err(CudaError::Contract {
            operation: "outer row factors",
            violation: Violation::LengthMismatch {
                from: eq.values.len(),
                to: layout.unwrap_or_default(),
            },
        })
    }
}

impl CudaOuter {
    fn rows<const N: usize>(
        &self,
        cycle: &[Scalar],
        kernel: RowKernel,
    ) -> Result<[Scalar; N], CudaError> {
        let (outer, inner) = cycle.split_at(cycle.len().div_ceil(2));
        let outer = EqPolynomial::evals(outer, None);
        let inner = EqPolynomial::evals(inner, None);
        let factors = Factors::shards(&inner, &outer, kernel.scales(), self.trace.workers());
        combine(
            self.trace.spartan(
                self.next
                    .iter()
                    .zip(factors)
                    .map(|(&next, eq)| Scan::OuterRows { next, eq, kernel }),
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
        let scales = [
            first,
            first * radix,
            stream,
            stream * radix,
            stream * radix * radix,
        ];
        self.rows(cycle, RowKernel::Uniskip(scales))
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
        let weights: Arc<[Scalar]> = coefficients
            .iter()
            .flatten()
            .flat_map(|&w| [w, w * radix])
            .collect();
        let local = self.trace.cycles / self.trace.workers();
        let plans = RoundPlan::shards(eq, self.trace.workers()).map_err(device_error)?;
        let requests = self
            .next
            .iter()
            .zip(plans)
            .map(|(&next, plan)| Scan::OuterTables {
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

    fn openings(&self, cycle: &[Scalar]) -> Result<[Scalar; INPUTS], SumcheckKernelError<Scalar>> {
        let scales = [Scalar::one(), Scalar::from_u128(1 << 64)];
        self.rows(cycle, RowKernel::Openings(scales))
            .map_err(round_error)
    }
}
