use super::{
    eq_round_error, geometry, validate_pins, BindingOrder, ConcreteSumcheckChallenges,
    GruenRoundMessage, GruenSplitEqPolynomial, IntervalMask, JoltField, JoltWitnessPlane,
    KernelError, ProofSession, ProveRounds, RamReadWriteChecking, RamReadWriteKernel,
    RamReadWriteOutputClaims, RamValFinalCarry, ReadWriteOrder, SumcheckInputClaims,
    SumcheckInputPoints, SumcheckKernel, SumcheckKernelError, SumcheckOutputClaims,
    SumcheckOutputPoints, UnivariatePoly,
};
use crate::optimized::support::RoundOrder;
use crate::MaybeAllocative;

/// The first address scan consumes the final cycle challenge.
#[derive(Clone, Copy)]
pub enum RamAddressBind<F> {
    FinalCycle(F),
    Address(F),
}

/// Cycle-first device implementation. The scanner holds the sparse cycle
/// matrix and then the dense address tables through the last bind; no table
/// returns to this kernel.
pub trait RamReadWriteScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// Returns q(0) and the quadratic coefficient, and q(1) exactly when
    /// `need_one` marks a singular hint. `gruen` is the split eq that
    /// `DeviceRamReadWrite::prepare` passed to `scan`, bound by exactly the
    /// `bind` challenges so far, so a scanner may plan every cycle round's eq
    /// tables there.
    fn cycle(
        &self,
        bind: Option<F>,
        gruen: &GruenSplitEqPolynomial<F>,
        need_one: bool,
    ) -> Result<([F; 2], Option<F>), SumcheckKernelError<F>>;

    /// Address polynomial at zero and two, before the bound cycle-eq scale.
    fn address(&self, bind: RamAddressBind<F>) -> Result<[F; 2], SumcheckKernelError<F>>;

    /// Returns the bound value, selector, increment and write-protected mask.
    fn finish(&self, bind: RamAddressBind<F>) -> Result<[F; 4], SumcheckKernelError<F>>;
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct DeviceRamReadWrite<F: JoltField, S> {
    scanner: S,
    gruen: GruenSplitEqPolynomial<F>,
    log_t: usize,
    rounds: RoundOrder,
    openings: Option<[F; 4]>,
}

impl<F: JoltField, S: RamReadWriteScanner<F>> DeviceRamReadWrite<F, S> {
    pub fn supports(relation: &RamReadWriteChecking<F>) -> bool {
        matches!(
            geometry(relation),
            Ok((_, _, _, ReadWriteOrder::CycleFirst))
        )
    }

    pub fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        relation: &RamReadWriteChecking<F>,
        scan: impl FnOnce(
            &mut ProofSession,
            &GruenSplitEqPolynomial<F>,
            Vec<F>,
        ) -> Result<(S, Vec<F>), KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        let (log_t, log_k, tau, order) = geometry(relation)?;
        if order != ReadWriteOrder::CycleFirst {
            return Err(KernelError::Unsupported {
                reason: "RAM device binding order",
            });
        }
        let _ = IntervalMask::<F>::new(relation.write_protected_word_intervals())?;
        let gruen = GruenSplitEqPolynomial::new(tau, BindingOrder::LowToHigh);
        let image = RamReadWriteKernel::final_values(witness, relation)?;
        let (scanner, image) = scan(session, &gruen, image)?;
        session.park(RamValFinalCarry(image));
        Ok(Box::new(Self {
            scanner,
            gruen,
            log_t,
            rounds: RoundOrder::new(log_t + log_k),
            openings: None,
        }))
    }

    fn bind(&mut self, r: F, round: usize) -> Result<RamAddressBind<F>, SumcheckKernelError<F>> {
        if let Some(eq) = self.gruen.round_mut() {
            eq.bind(r);
            if round == self.log_t {
                return Ok(RamAddressBind::FinalCycle(r));
            }
            return Err(eq_round_error(round).into());
        }
        Ok(RamAddressBind::Address(r))
    }

    fn openings(&self) -> Result<[F; 4], SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        self.openings
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "RAM read/write openings missing after the final bind",
            })
    }
}

impl<F: JoltField, S: RamReadWriteScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceRamReadWrite<F, S>
{
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        if round < self.log_t {
            if let Some(r) = bind {
                self.gruen
                    .round_mut()
                    .ok_or_else(|| eq_round_error(round))?
                    .bind(r);
            }
            let eq = self.gruen.round().ok_or_else(|| eq_round_error(round))?;
            let need_one = eq.linear_evals().1.is_zero();
            let ([zero, leading], one) = self.scanner.cycle(bind, &self.gruen, need_one)?;
            if bind.is_some() {
                self.rounds.advance();
            }
            let poly = eq.checked_scanned_cubic(
                zero,
                leading,
                one,
                previous_claim,
                round,
                "RAM scanner must return q(1) exactly for a singular hint",
            )?;
            self.rounds.record_message();
            return Ok(poly);
        }
        let bind = self.bind(bind.ok_or_else(|| eq_round_error(round))?, round)?;
        let values = self
            .scanner
            .address(bind)?
            .map(|x| x * self.gruen.current_scalar());
        self.rounds.advance();
        self.rounds.record_message();
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &values))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        let bind = self.bind(bind, self.num_rounds())?;
        self.openings = Some(self.scanner.finish(bind)?);
        self.rounds.advance();
        Ok(())
    }
}

impl<F: JoltField, S: RamReadWriteScanner<F>> SumcheckKernel<F> for DeviceRamReadWrite<F, S> {
    type Relation = RamReadWriteChecking<F>;

    fn output_claims(
        &mut self,
        _: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        let [val, ra, inc, _] = self.openings()?;
        Ok(RamReadWriteOutputClaims { val, ra, inc })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        let [_, _, _, mask] = self.openings()?;
        validate_pins(
            relation,
            input_points,
            output_points,
            challenges,
            self.gruen.current_scalar(),
            mask,
        )
    }
}
