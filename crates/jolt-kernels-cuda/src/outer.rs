use std::sync::Arc;

use jolt_claims::protocols::composed::r1cs::{
    rv64::NUM_R1CS_INPUTS as INPUTS, SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
};
use jolt_cuda::{AbiType, CudaError, Violation};
use jolt_field::{One, Ring};
use jolt_kernels::__device::{
    Decline, OptimizedOuterRemainder, OptimizedOuterUniskip, OuterScanner, SpartanRound,
};
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::RandomAccessRows;

use crate::abi::OuterKernels;
use crate::resident::ResidentTrace;
use crate::rounds::{combine, dense_rows, reduction_chunks, Factors, RoundScratch, TERMS, THREADS};
use crate::slot::{device_error, round_error, Kernel, Plan, PlanContext};
use crate::spartan::{self, Scan, Source};
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = OuterRemainder<Scalar>;
const NODES: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE - 1;

pub(crate) fn dense_cycles(local: usize) -> usize {
    if cfg!(feature = "akita") && local >= 1024 {
        // At depth one, Bz occupies the two future bound columns. The
        // half-size spare can hold the guard masks and both lookup tables.
        (local / 2).min(dense_rows(4, 12 << 30))
    } else {
        spartan::dense_cycles(local)
    }
}

/// Low cycle variables in the row kernels' inner equality factor; the outer
/// factor holds the rest.
fn row_inner_vars(log_t: usize) -> usize {
    log_t / 2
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
        let inner = 1 << row_inner_vars(log_t);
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
        let (outer, inner) = cycle.split_at(cycle.len() - row_inner_vars(cycle.len()));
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
        let weights: Arc<[[Scalar; 8]]> = coefficients
            .iter()
            .map(|&[a, b, c, d]| [a, a * radix, b, b * radix, c, c * radix, d, d * radix])
            .collect();
        self.trace
            .prepare_spartan(eq, &self.next, Source::Outer(weights))
            .map_err(device_error)
    }

    fn round(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
        need_one: bool,
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        self.trace.spartan_round(bind, pairs, need_one)
    }

    fn openings(&self, cycle: &[Scalar]) -> Result<[Scalar; INPUTS], SumcheckKernelError<Scalar>> {
        let scales = [Scalar::one(), Scalar::from_u128(1 << 64)];
        self.rows(cycle, RowKernel::Openings(scales))
            .map_err(round_error)
    }
}
