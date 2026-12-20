use jolt_cuda::{AbiType, CudaError, Grid, Stream, Violation};

use crate::abi::ClaimReductionKernels;
use crate::claim_reduction::Reduction;
use crate::rounds::{Buffer, LastRound};
use crate::slot::{Decline, Plan, PlanContext};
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

pub(crate) fn suffix_shards<T>(weights: &[T], workers: usize) -> impl Iterator<Item = &[T]> {
    debug_assert!(weights.len().is_multiple_of(workers));
    weights.chunks_exact(weights.len() / workers)
}

pub(crate) fn fold_rows<const N: usize>(shards: Vec<Vec<Scalar>>, high: usize) -> Vec<[Scalar; N]> {
    let mut rows = Vec::with_capacity(high * shards.len());
    for shard in shards {
        debug_assert_eq!(shard.len(), high * N);
        rows.extend_from_slice(shard.as_chunks::<N>().0);
    }
    rows
}

/// Producers index logical columns. The reducer sees all lanes of a tile
/// as one contiguous row of scalar columns.
pub(crate) struct QLaunch {
    pub grid: Grid,
    pub log_width: u32,
    pub tiles: u32,
    pub tile_rows: u32,
    columns: u32,
}

impl QLaunch {
    pub(crate) fn new(width: usize, high: usize, lanes: usize) -> Result<Self, CudaError> {
        let columns = dimension(width.saturating_mul(lanes))?;
        let partials = q_partials(width, high);
        let tiles = dimension(partials / width)?;
        Ok(Self {
            grid: Grid::new(dimension(partials.div_ceil(THREADS as usize))?, THREADS),
            log_width: width.ilog2(),
            tiles,
            tile_rows: dimension(high)? / tiles,
            columns,
        })
    }

    pub(crate) fn outputs(&self) -> usize {
        self.columns as usize
    }

    pub(crate) fn partials(&self) -> usize {
        self.outputs() * self.tiles as usize
    }

    #[expect(unsafe_code, reason = "typed launch over complete tiles")]
    pub(crate) fn reduce(
        &self,
        kernels: &ClaimReductionKernels<Scalar>,
        stream: Stream<'_>,
        out: &mut Buffer,
    ) -> Result<(), CudaError> {
        assert_eq!(out.len(), self.partials());
        // SAFETY: The producer filled tiles * columns entries on this stream.
        // Each thread reduces one disjoint column into the first tile.
        unsafe {
            kernels.claim_q_reduce.launch(
                stream,
                Grid::new(self.columns.div_ceil(THREADS), THREADS),
                self.columns,
                self.tiles,
                out,
            )
        }
    }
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

#[cfg(test)]
mod tests {
    use super::{CudaError, QLaunch};

    #[test]
    fn shift_flattens_only_the_reduction_width() -> Result<(), CudaError> {
        let q = QLaunch::new(512, 256, 4)?;
        assert_eq!(q.log_width, 9);
        assert_eq!(q.tiles, 64);
        assert_eq!(q.tile_rows, 4);
        assert_eq!(q.outputs(), 4 * 512);
        assert_eq!(q.partials(), 4 * 512 * 64);
        assert!(QLaunch::new(1 << 30, 8, 4).is_err());
        Ok(())
    }
}
