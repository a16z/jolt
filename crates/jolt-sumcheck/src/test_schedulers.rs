//! Test schedulers shared by the engine's scheduler-seam tests.

use jolt_field::Field;

use crate::error::{RoundTarget, SumcheckError};
use crate::prover::{FinishWork, RoundScheduler, RoundWork};

/// Calls `run` on each item as often as `round` or `finish` says (0, 1, or 2).
pub(crate) struct Completions {
    pub(crate) round: fn(RoundTarget) -> usize,
    pub(crate) finish: fn(RoundTarget) -> usize,
}

impl<F: Field> RoundScheduler<F> for Completions {
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>> {
        for item in work.iter_mut() {
            for _ in 0..(self.round)(item.target().id()) {
                item.run()?;
            }
        }
        Ok(())
    }

    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [FinishWork<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        for item in finishes.iter_mut() {
            for _ in 0..(self.finish)(item.target().id()) {
                item.run()?;
            }
        }
        Ok(())
    }
}
