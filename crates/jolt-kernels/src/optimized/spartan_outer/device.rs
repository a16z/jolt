use super::{
    take_carry, BundleStore, ConcreteSumcheckChallenges, JoltField, KernelError,
    OptimizedOuterRemainder, OptimizedOuterUniskip, OuterRemainder, OuterRemainderKernel,
    OuterTables, PrefixColumn, ProofSession, ProveRounds, ProverInputs, RandomAccessRows,
    SpartanOuterCarry, SumcheckInputClaims, SumcheckInputPoints, SumcheckKernel,
    SumcheckKernelError, SumcheckOutputClaims, SumcheckOutputPoints, UnivariatePoly,
    EXTENDED_NODE_COUNT, VARIABLE_COUNT,
};
use crate::MaybeAllocative;

/// Device work in the ordinary Spartan outer protocol. The host owns the
/// interpolation, Gruen round state, opening order and derived checks.
pub trait OuterScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// Values of t1 at the extended nodes, ordered by increasing coordinate.
    fn uniskip(&self, cycle: &[F], stream: F) -> Result<[F; EXTENDED_NODE_COUNT], KernelError<F>>;

    /// Each coefficient is [A0, B0, A1, B1], constant wire first.
    fn materialize(&self, coefficients: &[[F; 4]]) -> Result<(), KernelError<F>>;

    /// Bind the preceding challenge if present, then reduce over pairs
    /// weighted by the tensor product of outer and inner.
    fn round(
        &self,
        bind: Option<F>,
        inner: &[F],
        outer: &[F],
    ) -> Result<OuterScan<F>, SumcheckKernelError<F>>;

    /// Opening values at the cycle point in SPARTAN_OUTER_R1CS_INPUTS order.
    fn openings(&self, cycle: &[F]) -> Result<[F; VARIABLE_COUNT], SumcheckKernelError<F>>;
}

pub enum OuterScan<F> {
    Endpoints {
        zero: F,
        infinity: F,
        one: F,
    },
    /// Return the remaining [Az, Bz] pairs in domain order and give
    /// responsibility for this and all subsequent rounds to the host.
    Dense(Vec<[F; 2]>),
}

impl<F: JoltField> OuterRemainderKernel<F> {
    pub(super) fn install_scanned(
        &mut self,
        values: Vec<[F; 2]>,
    ) -> Result<(), SumcheckKernelError<F>> {
        if values.len() != 2 * self.split_eq.e_in_current_len() * self.split_eq.e_out_current_len()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "incorrect Spartan outer table length",
            });
        }
        let (az, bz) = values.into_iter().map(|[a, b]| (a, b)).unzip();
        let column = |values| PrefixColumn {
            values,
            tail: [F::zero(); 2],
        };
        self.tables = OuterTables::Dense {
            az: column(az),
            bz: column(bz),
        };
        Ok(())
    }
}

impl OptimizedOuterUniskip {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField>(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[F],
        scanner: &impl OuterScanner<F>,
    ) -> Result<(), KernelError<F>> {
        let log_t = rows.cycles().ilog2() as usize;
        let [cycle @ .., stream, _] = tau else {
            return Err(KernelError::InvariantViolation {
                reason: "missing Spartan outer tau",
            });
        };
        if cycle.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan outer tau must carry log_t + 2 challenges",
            });
        }
        let t1_values = Self::node_values(scanner.uniskip(cycle, *stream)?);
        session.park(SpartanOuterCarry {
            log_t,
            prefix_cycles: rows.cycles(),
            tau: tau.to_vec(),
            rows: BundleStore::Owned(rows),
            t1_values,
        });
        Ok(())
    }
}

impl OptimizedOuterRemainder {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: OuterScanner<F>>(
        session: &mut ProofSession,
        inputs: ProverInputs<'_, F, OuterRemainder<F>>,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = OuterRemainder<F>>>, KernelError<F>> {
        let host = OuterRemainderKernel::unfilled(take_carry(session)?, &inputs)?;
        let weights = &host.derived;
        let coefficients = std::iter::once([
            weights.az_constant[0],
            weights.bz_constant[0],
            weights.az_constant[1],
            weights.bz_constant[1],
        ])
        .chain((0..VARIABLE_COUNT).map(|i| {
            [
                weights.az_weights[0][i],
                weights.bz_weights[0][i],
                weights.az_weights[1][i],
                weights.bz_weights[1][i],
            ]
        }))
        .collect::<Vec<_>>();
        scanner.materialize(&coefficients)?;
        Ok(Box::new(ScannedOuter { host, scanner }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ScannedOuter<F: JoltField, S> {
    host: OuterRemainderKernel<F>,
    scanner: S,
}

impl<F: JoltField, S: OuterScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ScannedOuter<F, S>
{
    fn num_rounds(&self) -> usize {
        self.host.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.host
            .advance(bind, round, previous_claim, Some(&self.scanner))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.host.finish_rounds(bind)
    }
}

impl<F: JoltField, S: OuterScanner<F>> SumcheckKernel<F> for ScannedOuter<F, S> {
    type Relation = OuterRemainder<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.host.challenges.require_complete()?;
        let claimed = self.scanner.openings(&self.host.cycle_point())?;
        self.host.claims_from(Vec::from(claimed), inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.host
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }
}
