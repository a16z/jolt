use jolt_cuda::{AbiType, CudaError, Violation};
use jolt_kernels::__device::Decline;

use crate::claim_reduction::Reduction;
use crate::rounds::LastRound;
use crate::slot::{Plan, PlanContext};
use crate::Scalar;

pub(crate) const MIN_CYCLES: usize = 512;
const MAX_Q_TILES: usize = 64;
pub(crate) const THREADS: u32 = 256;

// Prefix scans and RAM RA give each worker 2^vars / workers high indices.
// Gangs hold 1, 2, 4 or 8 workers (`DeviceGang::validate_size`) and
// `MIN_CYCLES` per worker keeps that count at least 8, so it is a power of
// two and the tiles divide it exactly.
pub(crate) fn q_partials(width: usize, high: usize) -> usize {
    width * high.min(MAX_Q_TILES)
}

pub(crate) fn dimension(n: usize) -> Result<u32, CudaError> {
    u32::try_from(n).map_err(|_| CudaError::Contract {
        operation: "prefix scan grid",
        violation: Violation::LaunchDimension { len: n },
    })
}

pub(crate) struct PrefixFold {
    pub suffix_vars: usize,
    pub columns: usize,
}

impl PrefixFold {
    /// The fold's fields per worker: zero when `last` is reached at the fold's
    /// pair count, since the scan has handed off before it; always counted
    /// for `None`.
    pub(crate) fn fields(&self, cx: &PlanContext, last: Option<LastRound>) -> usize {
        let height = 1usize << self.suffix_vars;
        let local = height / cx.workers;
        if last.is_some_and(|last| last.reached(local)) {
            return 0;
        }
        cx.rows.cycles() / height + self.columns * local
    }
}

impl PlanContext<'_> {
    // The joint fold bounds the instruction-only path when product declined.
    pub(crate) fn stage2_fold_fields(&self) -> usize {
        if self.rows.cycles() / self.workers < MIN_CYCLES {
            return 0;
        }
        let instruction = Reduction::Instruction.fold_plan(self.rows.cycles().ilog2() as usize);
        let fold = if cfg!(feature = "field-inline") {
            instruction
        } else {
            PrefixFold {
                columns: 10,
                ..instruction
            }
        };
        fold.fields(self, None)
    }

    pub(crate) fn prefix(
        self,
        log_t: usize,
        q_columns: usize,
        fold: PrefixFold,
    ) -> Result<Plan, Decline> {
        let cycles = self.rows.cycles();
        if log_t != cycles.ilog2() as usize {
            return Err(Decline::UnsupportedShape(
                "prefix scan domain differs from the trace",
            ));
        }
        if cycles / self.workers < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let height = 1usize << fold.suffix_vars;
        let width = cycles / height;
        if width > i32::MAX as usize || height > i32::MAX as usize {
            return Err(Decline::UnsupportedShape("prefix scan grid does not fit"));
        }
        // Unreachable past MIN_CYCLES with at most 8 workers; guards each build_q's chunks_exact.
        if height < self.workers {
            return Err(Decline::UnsupportedShape("prefix scan grid does not fit"));
        }
        let local = height / self.workers;
        let q = q_columns * (local + q_partials(width, local));
        let fold = fold.fields(&self, None);
        self.trace(q.max(fold) * size_of::<<Scalar as AbiType>::Device>())
    }
}
