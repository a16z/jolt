use super::{
    eq_round_error, Arc, BindingOrder, CycleRa, CycleState, EqPolynomial, GruenRoundMessage,
    GruenSplitEqPolynomial, InstructionReadRaf, InstructionReadRafOutputClaims, JoltField,
    KernelError, LazyFoldedRa, LookupTableKind, OptimizedInstructionReadRafKernel, PhaseSums,
    Polynomial, ProveRounds, ProverInputs, ScanRows, SumcheckInputClaims, SumcheckKernel,
    SumcheckKernelError, UnivariatePoly, CHUNK_LEN, CHUNK_SIZE, RISCV_XLEN,
};
use crate::MaybeAllocative;

pub const READ_RAF_CHUNK: usize = CHUNK_SIZE;

/// RAF lanes `shift_half`, `left`, `right`, `shift_full`, `identity` and `upper_all_ones`,
/// then the selected tables' suffixes in canonical order.
/// Each lane is indexed by the current high-to-low address digit.
pub struct ReadRafPhase<F>(pub Vec<F>);

pub enum ReadRafCycle<'a, F: JoltField> {
    Start {
        combined: &'a [F],
        tail: &'a [F],
        digits: &'a [Vec<F>],
    },
    Bind(F),
}

pub enum ReadRafStep<F> {
    /// q(0) exactly when `need_zero` requests it, then q(1), ...,
    /// q(number of factors - 1) and the leading coefficient.
    Samples(Option<F>, Vec<F>),
    /// Combined value followed by the virtual RAs, one column per factor.
    Columns(Vec<Vec<F>>),
}

pub trait ReadRafScanner<F: JoltField>: MaybeAllocative + Send + Sized + 'static {
    /// The kernel binds `eq` by exactly the cycle challenges it later passes
    /// to `cycle` as `ReadRafCycle::Bind`, so a scanner may plan every cycle
    /// round's eq tables here.
    fn start(
        &self,
        point: &[F],
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<ReadRafPhase<F>, KernelError<F>>;
    fn phase(
        &self,
        suffix_bits: usize,
        previous: &[F],
    ) -> Result<ReadRafPhase<F>, SumcheckKernelError<F>>;
    /// Samples carry q(0) exactly when `need_zero` is set.
    fn cycle(
        &self,
        step: ReadRafCycle<'_, F>,
        pairs: usize,
        need_zero: bool,
    ) -> Result<ReadRafStep<F>, SumcheckKernelError<F>>;
    fn flags(&self, point: &[F]) -> Result<Vec<F>, SumcheckKernelError<F>>;

    fn prepare(
        self,
        inputs: ProverInputs<'_, F, InstructionReadRaf<F>>,
        live: usize,
        present: u64,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionReadRaf<F>>>, KernelError<F>> {
        let dimensions = inputs.relation.dimensions();
        OptimizedInstructionReadRafKernel::<F>::check_geometry(dimensions)?;
        let point = &inputs.points.lookup_output;
        if point.len() != dimensions.log_t()
            || live > 1usize.checked_shl(dimensions.log_t() as u32).unwrap_or(0)
        {
            return Err(KernelError::InvariantViolation {
                reason: "instruction read-RAF trace geometry",
            });
        }
        let mut inner = OptimizedInstructionReadRafKernel::assemble(
            dimensions,
            point,
            inputs.challenges.gamma,
            ScanRows::Collected {
                rows: Arc::new(Vec::new().into()),
                blocks: Vec::new(),
            },
            Vec::new(),
            Arc::new(Vec::new().into()),
            present,
        )?;
        let eq = GruenSplitEqPolynomial::new(point, BindingOrder::LowToHigh);
        let first = self.start(point, &eq)?;
        let padding = EqPolynomial::suffix_sum(point, live);
        inner.install_phase(
            0,
            first
                .sums(present, padding)
                .ok_or(KernelError::InvariantViolation {
                    reason: "instruction read-RAF phase shape",
                })?,
        );
        Ok(Box::new(ScannedReadRaf {
            inner,
            scanner: self,
            present,
            live,
            state: State::Address { padding, eq },
        }))
    }
}

impl<F: JoltField> ReadRafPhase<F> {
    fn sums(self, present: u64, padding: F) -> Option<PhaseSums<F>> {
        let (chunks, rest) = self.0.as_chunks::<CHUNK_SIZE>();
        if !rest.is_empty() {
            return None;
        }
        let mut chunks = chunks.iter();
        let mut sums = PhaseSums::zero();
        let raf = &mut sums.raf;
        for dest in [
            &mut raf.shift_half,
            &mut raf.left,
            &mut raf.right,
            &mut raf.shift_full,
            &mut raf.identity,
            &mut raf.upper_all_ones,
        ] {
            dest.copy_from_slice(chunks.next()?);
        }
        // The no-op has interleaved index zero, no table and no RAF flag.
        raf.shift_half[0] += padding;
        for table in LookupTableKind::<RISCV_XLEN>::iter() {
            if present & (1u64 << table.index()) != 0 {
                let mut values = Vec::with_capacity(table.suffixes().len() * CHUNK_SIZE);
                for _ in table.suffixes() {
                    values.extend_from_slice(chunks.next()?);
                }
                sums.suffixes[table.index()] = Some(values);
            }
        }
        chunks.next().is_none().then_some(sums)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum State<F: JoltField> {
    Address {
        padding: F,
        eq: GruenSplitEqPolynomial<F>,
    },
    Device {
        combined: Vec<F>,
        eq: GruenSplitEqPolynomial<F>,
        tail: Vec<F>,
    },
    Host,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ScannedReadRaf<F: JoltField, S> {
    inner: OptimizedInstructionReadRafKernel<F>,
    scanner: S,
    present: u64,
    live: usize,
    state: State<F>,
}

impl<F: JoltField, S: ReadRafScanner<F>> ScannedReadRaf<F, S> {
    fn bind(&mut self, r: F) -> Result<(), SumcheckKernelError<F>> {
        let h = &mut self.inner;
        let round = h.rounds.progress().bound();
        if let State::Address { padding, .. } = &mut self.state {
            if h.bind_address(r) {
                let phase = round / CHUNK_LEN + 1;
                if phase < h.phases() {
                    let previous = &h.v_tables[phase - 1];
                    *padding *= previous[0];
                    let sums = self
                        .scanner
                        .phase(h.suffix_len(phase), previous)?
                        .sums(self.present, *padding)
                        .ok_or(SumcheckKernelError::InvariantViolation {
                            reason: "instruction read-RAF phase shape",
                        })?;
                    h.install_phase(phase, sums);
                } else {
                    let State::Address { eq, .. } = std::mem::replace(&mut self.state, State::Host)
                    else {
                        return Err(eq_round_error(round).into());
                    };
                    let combined = h.combined_table();
                    let mut tail = vec![combined[0]];
                    for digits in h
                        .v_tables
                        .chunks_exact(h.phases() / h.dimensions.num_virtual_ra_polys())
                    {
                        tail.push(digits.iter().map(|v| v[0]).product());
                    }
                    self.state = State::Device { combined, eq, tail };
                }
            }
        } else {
            match &mut self.state {
                State::Device { eq, .. } => {
                    eq.round_mut().ok_or_else(|| eq_round_error(round))?.bind(r);
                }
                State::Host => h.bind_cycle(r)?,
                State::Address { .. } => return Err(eq_round_error(round).into()),
            }
            h.cycle_challenges.push(r);
        }
        h.rounds.advance();
        Ok(())
    }

    fn round_message(
        &mut self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let h = &mut self.inner;
        match &self.state {
            State::Address { .. } => return Ok(h.address_message(previous_claim)),
            State::Host => return Ok(h.cycle_message(round, previous_claim)?),
            State::Device { combined, eq, tail } => {
                let pairs = eq.e_in_current_len() * eq.e_out_current_len();
                let gruen = eq.round().ok_or_else(|| eq_round_error(round))?;
                let step = if let Some(&r) = h.cycle_challenges.last() {
                    ReadRafCycle::Bind(r)
                } else {
                    ReadRafCycle::Start {
                        combined,
                        tail,
                        digits: &h.v_tables,
                    }
                };
                let need_zero = gruen.linear_evals().0.is_zero();
                match self.scanner.cycle(step, pairs, need_zero)? {
                    ReadRafStep::Samples(zero, mut samples) if samples.len() == tail.len() => {
                        let prefix_pairs =
                            self.live.div_ceil(1usize << (h.cycle_challenges.len() + 1));
                        let mass =
                            eq.suffix_weight(prefix_pairs) * tail.iter().copied().product::<F>();
                        let zero = zero.map(|v| v + mass);
                        if let Some((_, finite)) = samples.split_last_mut() {
                            for v in finite {
                                *v += mass;
                            }
                        }
                        return gruen.checked_scanned_toom(
                            &samples,
                            zero,
                            previous_claim,
                            round,
                            "read-RAF scanner must return q(0) exactly for a singular hint",
                        );
                    }
                    ReadRafStep::Columns(mut columns)
                        if columns.len() == tail.len()
                            && columns.iter().all(|c| c.len() == pairs * 2) =>
                    {
                        let State::Device { eq, .. } =
                            std::mem::replace(&mut self.state, State::Host)
                        else {
                            return Err(eq_round_error(round).into());
                        };
                        let combined = Polynomial::new(columns.remove(0));
                        h.cycle = Some(CycleState {
                            gruen: eq,
                            combined_val: LazyFoldedRa::Dense(vec![combined]),
                            ra: CycleRa::Lazy(LazyFoldedRa::Dense(
                                columns.into_iter().map(Polynomial::new).collect(),
                            )),
                        });
                    }
                    _ => {
                        return Err(SumcheckKernelError::InvariantViolation {
                            reason: "invalid instruction read-RAF cycle shard",
                        })
                    }
                }
            }
        }
        Ok(h.cycle_message(round, previous_claim)?)
    }
}

impl<F: JoltField, S: ReadRafScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ScannedReadRaf<F, S>
{
    fn num_rounds(&self) -> usize {
        self.inner.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.inner.rounds.check_round(bind.is_some(), round)?;
        if let Some(r) = bind {
            self.bind(r)?;
        }
        let message = self.round_message(round, previous_claim)?;
        self.inner.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, r: F) -> Result<(), SumcheckKernelError<F>> {
        self.inner.rounds.check_final_bind()?;
        if !matches!(self.state, State::Host) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "instruction read-RAF scanner kept its columns through the final bind",
            });
        }
        self.bind(r)
    }
}

impl<F: JoltField, S: ReadRafScanner<F>> SumcheckKernel<F> for ScannedReadRaf<F, S> {
    type Relation = InstructionReadRaf<F>;

    fn output_claims(
        &mut self,
        _: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionReadRafOutputClaims<F>, SumcheckKernelError<F>> {
        self.inner.rounds.progress().require_complete()?;
        let cycle = self
            .inner
            .cycle
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "missing instruction read-RAF tables",
            })?;
        let point: Vec<_> = self.inner.cycle_challenges.iter().rev().copied().collect();
        let mut flags = self.scanner.flags(&point)?;
        let Some(raf) = flags
            .pop()
            .filter(|_| flags.len() == LookupTableKind::<RISCV_XLEN>::COUNT)
        else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid instruction read-RAF flags",
            });
        };
        OptimizedInstructionReadRafKernel::final_claims(cycle, flags, raf)
    }
}
