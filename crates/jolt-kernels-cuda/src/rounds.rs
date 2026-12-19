#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::IntoIter;

use bytemuck::Zeroable;
use jolt_cuda::{AbiType, CudaError, CudaField, DeviceBuffer, Stream, Violation};
use jolt_field::Zero;
use jolt_poly::{split_eq_vars, EqPolynomial, GruenSplitEqPolynomial};

use crate::prefix::dimension;
use crate::Scalar;

pub(crate) type Buffer = DeviceBuffer<<Scalar as AbiType>::Device>;
/// u64 slots per field bucket of `jolt/buckets.cuh`: one per 32-bit half-limb.
pub(crate) const BUCKET_SLOTS: usize = size_of::<<Scalar as AbiType>::Device>() / size_of::<u32>();
pub(crate) const HOST_PAIRS: usize = 128;

/// Caps every dense table budget at this many rows. Tests lower it so small
/// shards reach the deferred prefix widths and late table writes that the
/// production budgets leave to shards of millions of cycles. nextest runs
/// each test in its own process, so a cap set by one test never reaches
/// another.
#[cfg(test)]
pub(crate) static DENSE_ROW_CAP: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Largest power-of-two row count fitting the columns and a half-size
/// bind target. Returns zero if even one complete pair would not fit.
pub(crate) fn dense_rows(columns: usize, budget_bytes: usize) -> usize {
    let fields = budget_bytes / size_of::<<Scalar as AbiType>::Device>();
    let pairs = fields / columns / 3;
    #[cfg(test)]
    let pairs = pairs.min(DENSE_ROW_CAP.load(Ordering::Relaxed) / 2);
    if pairs == 0 {
        0
    } else {
        2 << pairs.ilog2()
    }
}

/// Reconstruct a bound entry from a window of original rows until the
/// dense tables fit. The spare buffer is idle before the first dense bind.
#[derive(Default)]
pub(crate) struct BindPrefix(Vec<Scalar>);

impl BindPrefix {
    pub fn bind(&mut self, next: Scalar) {
        // Cycles bind low-to-high, while evals takes the highest bit first.
        self.0.insert(0, next);
    }

    pub fn weights(&self) -> Vec<Scalar> {
        EqPolynomial::evals(self.0.as_slice(), None)
    }

    pub fn advance(
        &mut self,
        stream: Stream<'_>,
        spare: &mut Buffer,
        next: Scalar,
    ) -> Result<u32, CudaError> {
        self.bind(next);
        if self.0.len() == 1 {
            return Ok(2);
        }
        let weights = self
            .weights()
            .into_iter()
            .map(AbiType::to_device)
            .collect::<Vec<_>>();
        spare.copy_in(stream, 0, &weights)?;
        dimension(weights.len())
    }
}

pub(crate) const THREADS: u32 = 128;
pub(crate) const TERMS: usize = 3;
pub(crate) const REDUCE_THREADS: u32 = 256;

pub(crate) fn reduction_chunks(blocks: u32) -> u32 {
    blocks.div_ceil(4 * REDUCE_THREADS)
}

pub(crate) struct Level {
    pairs: usize,
    pub log_width: u32,
    pub inner: u32,
    pub outer: u32,
}

/// A split-eq scan's last device round: the first whose per-worker pair
/// count is at most the given count. [`RoundPlan::through`] plans the
/// scan's levels through it, and a scan that hands its tables to the host
/// gathers in it.
#[derive(Clone, Copy)]
pub(crate) struct LastRound(pub(crate) usize);

impl LastRound {
    pub(crate) const HOST: Self = Self(HOST_PAIRS);
    pub(crate) const FINAL: Self = Self(1);

    pub(crate) const fn reached(self, pairs: usize) -> bool {
        pairs <= self.0
    }
}

/// Every low-to-high bind halves one of the two tables. Copy the unchanged
/// table only once, retaining its offset for the rounds that reuse it.
pub(crate) struct RoundPlan {
    values: Vec<<Scalar as AbiType>::Device>,
    levels: Vec<Level>,
}

impl RoundPlan {
    pub(crate) fn shards(
        eq: &GruenSplitEqPolynomial<Scalar>,
        workers: usize,
    ) -> Result<Vec<Self>, CudaError> {
        Self::through(eq, workers, LastRound::HOST)
    }

    pub(crate) fn through(
        eq: &GruenSplitEqPolynomial<Scalar>,
        workers: usize,
        last: LastRound,
    ) -> Result<Vec<Self>, CudaError> {
        let mut shards: Vec<_> = (0..workers)
            .map(|_| Self {
                values: Vec::with_capacity(
                    2 * (eq.e_in_current_len() + eq.e_out_current_len() / workers),
                ),
                levels: Vec::with_capacity(eq.remaining_rounds()),
            })
            .collect();
        for (inner, outer) in (0..).map_while(|binds| eq.remaining_tables_after(binds)) {
            let high = outer.len() / workers;
            if high == 0 || !outer.len().is_multiple_of(workers) {
                return Err(CudaError::Contract {
                    operation: "split equality shards",
                    violation: Violation::LengthMismatch {
                        from: outer.len(),
                        to: workers,
                    },
                });
            }
            let pairs = inner.len() * high;
            let log_width = inner.len().ilog2();
            for (shard, chunk) in shards.iter_mut().zip(outer.chunks_exact(high)) {
                let previous = shard.levels.last();
                let mut append = |table: &[Scalar]| {
                    let offset = dimension(shard.values.len())?;
                    shard
                        .values
                        .extend(table.iter().copied().map(AbiType::to_device));
                    Ok::<_, CudaError>(offset)
                };
                let inner = match previous {
                    Some(level) if level.log_width == log_width => level.inner,
                    _ => append(inner)?,
                };
                let outer = match previous {
                    Some(level) if level.pairs >> level.log_width == high => level.outer,
                    _ => append(chunk)?,
                };
                shard.levels.push(Level {
                    pairs,
                    log_width,
                    inner,
                    outer,
                });
            }
            if last.reached(pairs) {
                break;
            }
        }
        Ok(shards)
    }
}

pub(crate) struct RoundScratch {
    pairs: usize,
    pub weights: Buffer,
    pub partials: Buffer,
    pub out: Buffer,
    levels: IntoIter<Level>,
}

impl RoundScratch {
    pub(crate) fn fields(rounds: usize, workers: usize) -> usize {
        Self::fields_for(rounds, workers, TERMS)
    }

    pub(crate) fn fields_for(rounds: usize, workers: usize, terms: usize) -> usize {
        let outer = 1usize << split_eq_vars(rounds).high;
        let pairs = 1usize << (rounds - 1);
        let weights = 2 * (pairs / outer + outer / workers);
        weights + terms * (1 + (pairs / workers).div_ceil(THREADS as usize))
    }

    pub(crate) fn new(
        stream: Stream<'_>,
        plan: RoundPlan,
        pairs: usize,
    ) -> Result<Self, CudaError> {
        Self::with_entries(stream, plan, pairs, pairs)
    }

    pub(crate) fn with_entries(
        stream: Stream<'_>,
        plan: RoundPlan,
        pairs: usize,
        entries: usize,
    ) -> Result<Self, CudaError> {
        Self::with_terms(stream, plan, pairs, entries, TERMS)
    }

    pub(crate) fn with_terms(
        stream: Stream<'_>,
        plan: RoundPlan,
        pairs: usize,
        entries: usize,
        terms: usize,
    ) -> Result<Self, CudaError> {
        let mut weights = Buffer::alloc(stream, plan.values.len())?;
        weights.copy_in(stream, 0, &plan.values)?;
        Ok(Self {
            pairs,
            weights,
            partials: Buffer::alloc(stream, terms * entries.max(1).div_ceil(THREADS as usize))?,
            out: Buffer::alloc(stream, terms)?,
            levels: plan.levels.into_iter(),
        })
    }

    pub(crate) fn next(&mut self, pairs: usize, bind: bool) -> Result<Level, CudaError> {
        let level = self.levels.next().ok_or(CudaError::Contract {
            operation: "split equality round",
            violation: Violation::OutOfOrder,
        })?;
        for expected in [self.pairs >> usize::from(bind), level.pairs] {
            if expected != pairs {
                return Err(CudaError::Contract {
                    operation: "split equality round",
                    violation: Violation::LengthMismatch {
                        from: pairs,
                        to: expected,
                    },
                });
            }
        }
        self.pairs = pairs;
        Ok(level)
    }
}

/// One inner table per scale, then the worker's contiguous outer weights.
/// The outer table must split exactly across the power-of-two gang.
#[cfg(not(feature = "field-inline"))]
pub(crate) struct Factors {
    pub values: Vec<Scalar>,
    pub width: usize,
    pub terms: usize,
}

#[cfg(not(feature = "field-inline"))]
impl Factors {
    pub(crate) fn shards<'a>(
        inner: &'a [Scalar],
        outer: &'a [Scalar],
        scales: &'a [Scalar],
        workers: usize,
    ) -> impl Iterator<Item = Self> + 'a {
        // A short outer dimension must produce a typed WaveSize error, never
        // panic on a zero chunk size. All dimensions here are powers of two.
        outer
            .chunks_exact(outer.len().div_ceil(workers).max(1))
            .map(move |chunk| {
                let values = scales
                    .iter()
                    .flat_map(|&scale| inner.iter().map(move |&v| scale * v))
                    .chain(chunk.iter().copied())
                    .collect();
                Self {
                    values,
                    width: inner.len(),
                    terms: inner.len() * chunk.len(),
                }
            })
    }
}

pub(crate) fn combine<const N: usize>(shards: Vec<Vec<Scalar>>) -> Result<[Scalar; N], CudaError> {
    let mut result = [Scalar::zero(); N];
    for shard in shards {
        if shard.len() != N {
            return Err(CudaError::Contract {
                operation: "gang reduction",
                violation: Violation::LengthMismatch {
                    from: shard.len(),
                    to: N,
                },
            });
        }
        for (acc, x) in result.iter_mut().zip(shard) {
            *acc += x;
        }
    }
    Ok(result)
}

/// Terms a cycle round's endpoint reduction yields: q(0) and the leading
/// coefficient, then q(1) when `need_one` requested it.
pub(crate) const fn endpoint_terms(need_one: bool) -> usize {
    if need_one {
        TERMS
    } else {
        TERMS - 1
    }
}

/// Reads one reply's [`endpoint_terms`] as q(0) and the leading coefficient,
/// with q(1) exactly when `need_one` requested it. `None` if the reply holds
/// any other number of terms.
pub(crate) fn split_endpoints(
    values: &[Scalar],
    need_one: bool,
) -> Option<([Scalar; 2], Option<Scalar>)> {
    match (values, need_one) {
        (&[zero, leading], false) => Some(([zero, leading], None)),
        (&[zero, leading, one], true) => Some(([zero, leading], Some(one))),
        _ => None,
    }
}

/// Sums the shards' [`split_endpoints`].
pub(crate) fn combine_endpoints(
    shards: Vec<Vec<Scalar>>,
    need_one: bool,
) -> Result<([Scalar; 2], Option<Scalar>), CudaError> {
    let mut terms = [Scalar::zero(); 2];
    let mut one = need_one.then(Scalar::zero);
    for shard in shards {
        let (shard_terms, shard_one) =
            split_endpoints(&shard, need_one).ok_or(CudaError::Contract {
                operation: "gang reduction",
                violation: Violation::LengthMismatch {
                    from: shard.len(),
                    to: endpoint_terms(need_one),
                },
            })?;
        for (sum, x) in terms.iter_mut().zip(shard_terms) {
            *sum += x;
        }
        for (sum, x) in one.iter_mut().zip(shard_one) {
            *sum += x;
        }
    }
    Ok((terms, one))
}

/// The fault of a request that found `state` for its proof in a phase that
/// does not take the request, or found no state at all.
pub(crate) fn state_error<T>(operation: &'static str, state: Option<T>) -> CudaError {
    let violation = match state {
        Some(_) => Violation::OutOfOrder,
        None => Violation::MissingAllocation,
    };
    CudaError::Contract {
        operation,
        violation,
    }
}

pub(crate) fn upload(stream: Stream<'_>, values: &[Scalar]) -> Result<Buffer, CudaError> {
    let bits = values
        .iter()
        .copied()
        .map(AbiType::to_device)
        .collect::<Vec<_>>();
    let mut buffer = Buffer::alloc(stream, bits.len())?;
    buffer.copy_in(stream, 0, &bits)?;
    Ok(buffer)
}

pub(crate) fn download(
    stream: Stream<'_>,
    buffer: &Buffer,
    count: usize,
) -> Result<Vec<Scalar>, CudaError> {
    download_at(stream, buffer, 0, count)
}

pub(crate) fn download_at(
    stream: Stream<'_>,
    buffer: &Buffer,
    offset: usize,
    count: usize,
) -> Result<Vec<Scalar>, CudaError> {
    let mut bits = vec![Zeroable::zeroed(); count];
    buffer.copy_out_bits(stream, offset, &mut bits)?;
    bits.into_iter().map(Scalar::read).collect()
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "missing rounds or weights fail the test"
)]
mod tests {
    use jolt_cuda::AbiType;
    use jolt_field::Ring;
    use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};

    use super::{LastRound, RoundPlan, RoundScratch, TERMS, THREADS};
    use crate::Scalar;

    #[test]
    fn packed_shards_track_binds_across_the_split() {
        for log in [18, 19] {
            let point = (2..log + 2)
                .map(|i| Scalar::from_u128(i as u128))
                .collect::<Vec<_>>();
            let mut eq = GruenSplitEqPolynomial::new(&point, BindingOrder::LowToHigh);
            let plans = RoundPlan::shards(&eq, 2).unwrap();
            for plan in &plans {
                let pairs = plan.levels.first().unwrap().pairs;
                let blocks = pairs.div_ceil(THREADS as usize);
                assert!(plan.values.len() + TERMS * (blocks + 1) <= RoundScratch::fields(log, 2));
            }
            for round in 0.. {
                let inner = eq.e_in_current();
                let high = eq.e_out_current_len() / 2;
                for (plan, outer) in plans.iter().zip(eq.e_out_current().chunks_exact(high)) {
                    let level = plan.levels.get(round).unwrap();
                    assert_eq!(level.pairs, inner.len() * outer.len());
                    assert_eq!(1 << level.log_width, inner.len());
                    for (base, table) in [(level.inner, inner), (level.outer, outer)] {
                        let start = base as usize;
                        let actual = plan.values.get(start..start + table.len()).unwrap();
                        assert!(actual
                            .iter()
                            .copied()
                            .eq(table.iter().copied().map(AbiType::to_device)));
                    }
                }
                if LastRound::HOST.reached(inner.len() * high) {
                    break;
                }
                eq.round_mut().unwrap().bind(Scalar::from_u128(37));
            }
        }
    }
}
