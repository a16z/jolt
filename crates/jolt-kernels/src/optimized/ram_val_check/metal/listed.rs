//! The value check over a trace that lists its accessed cycles: `ra` is zero
//! at every other cycle and `inc` at all but the captured records, so each
//! round walks the two lists and never the cycles.

use jolt_field::{Accumulator, WithAccumulator};

use super::*;

/// The listed path is taken while the increment records are this fraction of
/// the cycles; past it the device rounds are faster than a serial walk.
const RECORD_SHIFT: u32 = 10;

/// A column that is zero outside its listed rows, in increasing row order.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ListedColumn {
    rows: Vec<u32>,
    values: Vec<F>,
}

impl ListedColumn {
    /// `(y, column[2y], column[2y + 1])` for every `y` with a listed row, in
    /// increasing order.
    fn pairs(&self) -> impl Iterator<Item = (u32, (F, F))> + '_ {
        let mut entries = self.rows.iter().copied().zip(self.values.iter().copied());
        let mut held = entries.next();
        std::iter::from_fn(move || {
            let (row, value) = held?;
            held = entries.next();
            if row % 2 == 1 {
                return Some((row / 2, (F::zero(), value)));
            }
            let odd = match held {
                Some((next, odd)) if next == row + 1 => {
                    held = entries.next();
                    odd
                }
                _ => F::zero(),
            };
            Some((row / 2, (value, odd)))
        })
    }

    fn bind(&mut self, r: F) {
        let (rows, values) = self
            .pairs()
            .map(|(row, (even, odd))| (row, even + r * (odd - even)))
            .unzip();
        *self = Self { rows, values };
    }

    /// The column's value once every variable is bound.
    fn bound(&self) -> F {
        self.values.first().copied().unwrap_or(F::zero())
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct ListedValueKernel {
    progress: RoundProgress,
    inc: ListedColumn,
    ra: ListedColumn,
    lt: SplitLt<F>,
}

impl ListedValueKernel {
    /// `None` when `source` does not list its accessed cycles or holds too
    /// many increment records for a serial walk.
    pub(super) fn new(
        inputs: &ProverInputs<'_, F, RamValCheck<F>>,
        source: &SparseSource,
    ) -> Result<Option<Self>, KernelError<F>> {
        let Some(accessed) = source
            .addresses
            .accessed()
            .filter(|_| source.records <= source.cycles >> RECORD_SHIFT)
        else {
            return Ok(None);
        };
        let (r_address, r_cycle) = checked_point(inputs, &source.addresses)?;
        let eq = eq_table(r_address);
        let (rows, values) = source.increments().unzip();
        Ok(Some(Self {
            progress: RoundProgress::new(r_cycle.len()),
            inc: ListedColumn { rows, values },
            ra: ListedColumn {
                rows: accessed.to_vec(),
                values: accessed
                    .iter()
                    .map(|&cycle| eq[source.addresses[cycle as usize] as usize])
                    .collect(),
            },
            lt: SplitLt::new_plus_constant(r_cycle, inputs.challenges.gamma),
        }))
    }

    fn bind(&mut self, r: F) {
        self.inc.bind(r);
        self.ra.bind(r);
        self.lt.bind(r);
        self.progress.advance();
    }
}

impl ProveRounds<F> for ListedValueKernel {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let mut acc = [<F as WithAccumulator>::Accumulator::default(); 3];
        let mut ra = self.ra.pairs().peekable();
        for (row, inc) in self.inc.pairs() {
            while ra.next_if(|&(accessed, _)| accessed < row).is_some() {}
            // A pair group without an access has `ra` zero on both sides.
            if let Some(&(_, ra)) = ra.peek().filter(|&&(accessed, _)| accessed == row) {
                accumulate_triple_product(&mut acc, inc, ra, self.lt.pair(row as usize));
            }
        }
        Ok(UnivariatePoly::from_evals_and_hint(
            previous_claim,
            &acc.map(Accumulator::reduce),
        ))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl SumcheckKernel<F> for ListedValueKernel {
    type Relation = RamValCheck<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(output_claims(inputs, self.ra.bound(), self.inc.bound()))
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        pin_bound_lt(&self.lt, relation, input_points, output_points, challenges)
    }
}
