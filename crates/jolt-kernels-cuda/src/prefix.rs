use jolt_cuda::{AbiType, CudaError, Violation};
use jolt_kernels::__device::Decline;

use crate::claim_reduction::Reduction;
use crate::slot::{Plan, PlanContext};
use crate::Scalar;

pub(crate) const MIN_CYCLES: usize = 512;
const MAX_Q_TILES: usize = 64;
pub(crate) const THREADS: u32 = 256;

// `DeviceGang::validate_size` admits only power-of-two gangs, and
// `PlanContext::prefix` and `RamRa::plan` decline a worker shard without a
// whole high index, so each worker owns a power-of-two number of high indices
// and the tiles divide it exactly.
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
    pub(crate) fn fields(&self, cx: &PlanContext, after_pairs: usize) -> usize {
        let height = 1usize << self.suffix_vars;
        let local = height / cx.workers;
        if local <= after_pairs {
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
        fold.fields(self, 0)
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
        if width > i32::MAX as usize || height < self.workers || height > i32::MAX as usize {
            return Err(Decline::UnsupportedShape("prefix scan grid does not fit"));
        }
        let local = height / self.workers;
        let q = q_columns * (local + q_partials(width, local));
        let fold = fold.fields(&self, 0);
        self.trace(q.max(fold) * size_of::<<Scalar as AbiType>::Device>())
    }
}
