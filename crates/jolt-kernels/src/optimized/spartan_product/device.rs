use jolt_poly::GruenSplitEqPolynomial;
use jolt_witness::RandomAccessRows;

use super::super::prefix_product::SpartanRound;
use super::super::stage2_openings::Stage2OpeningValues;
use super::{
    extension_coefficients, take_carry, BundleStore, ConcreteSumcheckChallenges, JoltField,
    KernelError, OptimizedProductRemainder, OptimizedProductUniskip, ProductRemainder,
    ProductRemainderKernel, ProofSession, ProveRounds, ProverInputs, SpartanProductCarry,
    SumcheckInputClaims, SumcheckInputPoints, SumcheckKernel, SumcheckKernelError,
    SumcheckOutputClaims, SumcheckOutputPoints, UnivariatePoly, EXTENSION_SIZE,
    PRODUCT_HALT_LANE_LEFT_FACTOR,
};
use crate::MaybeAllocative;

/// Product factors at one interpolation node. The last left lane is
/// constant and can be scaled once before scanning the witness.
fn coefficients<F: JoltField>(weights: &[F]) -> [F; 4] {
    [
        weights[0],
        weights[1],
        weights[2],
        weights[2] * F::from_u64(u64::from(PRODUCT_HALT_LANE_LEFT_FACTOR)),
    ]
}

pub trait ProductScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// Return the eq-weighted products at the two extension nodes in order.
    fn uniskip(
        &self,
        tau: &[F],
        weights: [[F; 4]; EXTENSION_SIZE],
    ) -> Result<[F; EXTENSION_SIZE], KernelError<F>>;

    /// One pair of column factors per cycle, including the constant tail.
    /// The host binds `eq` once per round afterwards, so a scanner may plan
    /// every round's split-eq tables from it.
    fn materialize(
        &self,
        weights: [F; 4],
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<(), KernelError<F>>;

    /// Bind the preceding challenge if present, then reduce over pairs
    /// weighted by `eq` from materialize, bound by every challenge so far.
    /// `pairs` is its current `e_in * e_out` count. Endpoints carry q(1)
    /// exactly when `need_one` is set.
    fn round(
        &self,
        bind: Option<F>,
        pairs: usize,
        need_one: bool,
    ) -> Result<SpartanRound<F>, SumcheckKernelError<F>>;

    /// Five instruction operands followed by the five product flags.
    fn openings(&self, point: &[F]) -> Result<[F; 10], SumcheckKernelError<F>>;
}

impl OptimizedProductUniskip {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField>(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[F],
        scanner: &impl ProductScanner<F>,
    ) -> Result<(), KernelError<F>> {
        let log_t = rows.cycles().ilog2() as usize;
        if tau.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan product tau_low must carry log_t challenges",
            });
        }
        let weights = extension_coefficients().map(|lane| coefficients(&lane.map(F::from_i64)));
        let extension_values = scanner.uniskip(tau, weights)?;
        session.park(SpartanProductCarry {
            log_t,
            prefix_cycles: rows.cycles(),
            tau_low: tau.to_vec(),
            rows: BundleStore::Owned(rows),
            extension_values: Vec::from(extension_values),
        });
        Ok(())
    }
}

impl OptimizedProductRemainder {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: ProductScanner<F>>(
        session: &mut ProofSession,
        inputs: ProverInputs<'_, F, ProductRemainder<F>>,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = ProductRemainder<F>>>, KernelError<F>> {
        let mut host = ProductRemainderKernel::unfilled(take_carry(session)?, &inputs)?;
        host.share_openings(session);
        scanner.materialize(coefficients(&host.lagrange_weights), &host.split_eq)?;
        Ok(Box::new(ScannedProduct { host, scanner }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ScannedProduct<F: JoltField, S> {
    host: ProductRemainderKernel<F>,
    scanner: S,
}

impl<F: JoltField, S: ProductScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ScannedProduct<F, S>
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

impl<F: JoltField, S: ProductScanner<F>> SumcheckKernel<F> for ScannedProduct<F, S> {
    type Relation = ProductRemainder<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.host.challenges.require_complete()?;
        let point: Vec<_> = self
            .host
            .challenges
            .as_slice()
            .iter()
            .rev()
            .copied()
            .collect();
        let shared =
            self.host
                .shared_openings
                .as_ref()
                .ok_or(SumcheckKernelError::InvariantViolation {
                    reason: "product scanner has no shared opening cache",
                })?;
        if shared.at(&point).is_none() {
            let [lookup_output, left_lookup_operand, right_lookup_operand, left_instruction_input, right_instruction_input, is_noop, write_lookup_output_to_rd, branch_flag, next_is_noop, virtual_instruction] =
                self.scanner.openings(&point)?;
            let values = Stage2OpeningValues {
                lookup_output,
                left_lookup_operand,
                right_lookup_operand,
                left_instruction_input,
                right_instruction_input,
                is_noop,
                write_lookup_output_to_rd,
                branch_flag,
                next_is_noop,
                virtual_instruction,
            };
            if !shared.record(point, values) {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "product and instruction opening points disagree",
                });
            }
        }
        self.host.output_claims(inputs)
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
