//! The value check over a trace that lists its accessed cycles: `ra` is zero
//! at every other cycle and `inc` at all but the captured records, so each
//! round walks the two lists and never the cycles.

use jolt_field::Accumulator;
use jolt_witness::RandomAccessRows;

use super::super::ram_trace::RamCycleRecords;
use super::*;

/// The listed path is taken while the increment records are this fraction of
/// the cycles; past it the dense rounds are faster than a serial walk.
const RECORD_SHIFT: u32 = 10;

/// The nonzero increments of a trace with few of them, kept from the stage-2
/// records for the value check.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ListedIncrements<F: JoltField> {
    cycles: Vec<u32>,
    values: Vec<F>,
    addresses: Arc<RamAddresses>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: RandomAccessRows,
}

impl<F: JoltField> ListedIncrements<F> {
    /// `None` when the records hold too many increments or their trace does
    /// not list its accessed cycles.
    pub(crate) fn from_records(records: &RamCycleRecords) -> Option<Self> {
        let count = records.increments().count();
        (records.addresses.accessed().is_some() && count <= records.addresses.len() >> RECORD_SHIFT)
            .then(|| {
                let (cycles, values) = records
                    .increments()
                    .map(|&(cycle, value)| (cycle, F::from_i128(value)))
                    .unzip();
                Self {
                    cycles,
                    values,
                    addresses: Arc::clone(&records.addresses),
                    source: records.source.clone(),
                }
            })
    }

    /// The kernel over these increments, if they belong to `witness`'s trace.
    pub(super) fn into_kernel(
        self,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Option<ListedValueKernel<F>>, KernelError<F>> {
        if !witness
            .random_access()
            .is_some_and(|rows| rows.same_source(&self.source))
        {
            return Ok(None);
        }
        let records = self.cycles.len();
        ListedValueKernel::new(
            inputs,
            &self.addresses,
            self.cycles.into_iter().zip(self.values),
            records,
        )
    }
}

/// A column that is zero outside its listed rows, in increasing row order.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ListedColumn<F: JoltField> {
    rows: Vec<u32>,
    values: Vec<F>,
}

impl<F: JoltField> ListedColumn<F> {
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
pub(super) struct ListedValueKernel<F: JoltField> {
    progress: RoundProgress,
    inc: ListedColumn<F>,
    ra: ListedColumn<F>,
    lt: SplitLt<F>,
}

impl<F: JoltField> ListedValueKernel<F> {
    /// The kernel over `records` nonzero `increments` in increasing cycle
    /// order. `None` when `addresses` does not list its accessed cycles or
    /// the records are too many for a serial walk.
    pub(super) fn new(
        inputs: &ProverInputs<'_, F, RamValCheck<F>>,
        addresses: &RamAddresses,
        increments: impl Iterator<Item = (u32, F)>,
        records: usize,
    ) -> Result<Option<Self>, KernelError<F>> {
        let Some(accessed) = addresses
            .accessed()
            .filter(|_| records <= addresses.len() >> RECORD_SHIFT)
        else {
            return Ok(None);
        };
        let (r_address, r_cycle) = checked_point(inputs, addresses)?;
        let eq = eq_table(r_address);
        let (rows, values) = increments.unzip();
        Ok(Some(Self {
            progress: RoundProgress::new(r_cycle.len()),
            inc: ListedColumn { rows, values },
            ra: ListedColumn {
                rows: accessed.to_vec(),
                values: accessed
                    .iter()
                    .map(|&cycle| eq[addresses[cycle as usize] as usize])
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

impl<F: JoltField> ProveRounds<F> for ListedValueKernel<F> {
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
        let mut acc = [F::Accumulator::default(); 3];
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

impl<F: JoltField> SumcheckKernel<F> for ListedValueKernel<F> {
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
