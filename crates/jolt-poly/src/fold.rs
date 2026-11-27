//! Checked adjacent-row folds with disjoint chunk prefixes.

use thiserror::Error;

/// Invalid row or chunk geometry for an in-place fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DenseFoldError {
    /// The storage cannot be split into chunks with whole row pairs in each active prefix.
    #[error("fold storage {storage_len}, stride {stride}, prefix {prefix}, lanes {lanes} do not contain whole adjacent row pairs")]
    Geometry {
        storage_len: usize,
        stride: usize,
        prefix: usize,
        lanes: usize,
    },
    /// The buffer length differs from the length required by the plan.
    #[error("fold storage has {actual} entries, expected {expected}")]
    Length { expected: usize, actual: usize },
}

/// Geometry for binding adjacent rows into each chunk's first half.
/// Callers join all chunk readers before compacting their output prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseFoldPlan {
    storage_len: usize,
    stride: usize,
    prefix: usize,
    lanes: usize,
}

impl DenseFoldPlan {
    /// Constructs a plan for equal-sized chunks of `chunk_stride` elements.
    ///
    /// Each chunk starts with `active_prefix` elements containing pairs of
    /// adjacent rows, with `lanes` elements per row. All dimensions must be positive.
    pub fn new(
        storage_len: usize,
        chunk_stride: usize,
        active_prefix: usize,
        lanes: usize,
    ) -> Result<Self, DenseFoldError> {
        let valid = lanes.checked_mul(2).is_some_and(|pair| {
            lanes > 0
                && storage_len > 0
                && chunk_stride > 0
                && active_prefix > 0
                && active_prefix <= chunk_stride
                && storage_len.is_multiple_of(chunk_stride)
                && active_prefix.is_multiple_of(pair)
        });
        if !valid {
            return Err(DenseFoldError::Geometry {
                storage_len,
                stride: chunk_stride,
                prefix: active_prefix,
                lanes,
            });
        }
        Ok(Self {
            storage_len,
            stride: chunk_stride,
            prefix: active_prefix,
            lanes,
        })
    }

    /// Distance in elements between consecutive chunk starts.
    pub fn chunk_stride(self) -> usize {
        self.stride
    }

    /// Number of input elements per chunk, excluding any unused suffix.
    pub fn active_prefix(self) -> usize {
        self.prefix
    }

    /// Number of elements in a chunk after binding its active prefix.
    pub fn output_prefix(self) -> usize {
        self.prefix / 2
    }

    /// Number of chunks in the storage.
    pub fn chunks(self) -> usize {
        self.storage_len / self.stride
    }

    /// Total number of output elements after compaction.
    pub fn output_len(self) -> usize {
        self.chunks() * self.output_prefix()
    }

    /// Bind one active prefix. Each write precedes the next unread row pair.
    /// `values` must contain exactly the plan's active prefix.
    pub fn bind_chunk<F: Copy>(
        self,
        values: &mut [F],
        bind: impl Fn(F, F) -> F,
    ) -> Result<(), DenseFoldError> {
        if values.len() != self.prefix {
            return Err(DenseFoldError::Length {
                expected: self.prefix,
                actual: values.len(),
            });
        }
        self.bind_prefix(values, bind);
        Ok(())
    }

    fn bind_prefix<F: Copy>(self, values: &mut [F], bind: impl Fn(F, F) -> F) {
        for row in 0..self.prefix / (2 * self.lanes) {
            for lane in 0..self.lanes {
                let output = row * self.lanes + lane;
                let low = values[2 * row * self.lanes + lane];
                let high = values[(2 * row + 1) * self.lanes + lane];
                values[output] = bind(low, high);
            }
        }
    }

    /// Gather already-bound chunk prefixes in order, retaining capacity.
    pub fn compact<F: Copy + Send + Sync>(self, values: &mut Vec<F>) -> Result<(), DenseFoldError> {
        if values.len() != self.storage_len {
            return Err(DenseFoldError::Length {
                expected: self.storage_len,
                actual: values.len(),
            });
        }
        #[cfg(feature = "parallel")]
        if self.prefix == self.stride && self.chunks().is_power_of_two() && values.len() >= 1 << 16
        {
            self.compact_halves(values);
            values.truncate(self.output_len());
            return Ok(());
        }
        let output = self.output_prefix();
        for chunk in 1..self.chunks() {
            let start = chunk * self.stride;
            values.copy_within(start..start + output, chunk * output);
        }
        values.truncate(self.output_len());
        Ok(())
    }
    /// Each step reads a disjoint range and writes into chunks whose halves
    /// already moved in the preceding step.
    #[cfg(feature = "parallel")]
    fn compact_halves<F: Copy + Send + Sync>(self, values: &mut [F]) {
        use rayon::prelude::*;

        let half = self.output_prefix();
        let mut moved = 1;
        while moved < self.chunks() {
            let (done, rest) = values.split_at_mut(moved * self.stride);
            done[moved * half..]
                .par_chunks_mut(half)
                .zip(rest[..moved * self.stride].par_chunks_exact(self.stride))
                .for_each(|(to, from)| to.copy_from_slice(&from[..half]));
            moved *= 2;
        }
    }
}

/// Fold one low-first variable without allocating another field buffer.
///
/// `values` must contain a positive even number of elements.
/// The caller supplies the arithmetic, which can use a borrowed runtime modulus.
/// The callback may run concurrently when the `parallel` feature is enabled.
///
/// # Errors
/// Returns [`DenseFoldError::Geometry`] if `values` is empty or has an odd length.
pub fn fold_adjacent<F: Copy + Send + Sync>(
    values: &mut Vec<F>,
    bind: impl Fn(F, F) -> F + Sync,
) -> Result<(), DenseFoldError> {
    let chunk = if values.len().is_multiple_of(4096) {
        4096
    } else {
        values.len()
    };
    let plan = DenseFoldPlan::new(values.len(), chunk, chunk, 1)?;
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        values
            .par_chunks_exact_mut(plan.chunk_stride())
            .for_each(|chunk| plan.bind_prefix(chunk, &bind));
    }
    #[cfg(not(feature = "parallel"))]
    for chunk in values.chunks_exact_mut(plan.chunk_stride()) {
        plan.bind_prefix(chunk, &bind);
    }
    plan.compact(values)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixed valid fold geometry")]
    use super::{fold_adjacent, DenseFoldPlan};

    #[test]
    fn row_folds_and_compaction_preserve_column_order_and_capacity() {
        let mut values: Vec<_> = (0..96).collect();
        let capacity = values.capacity();
        let plan = DenseFoldPlan::new(values.len(), 24, 12, 3).unwrap();
        let expected: Vec<_> = values
            .as_chunks::<24>()
            .0
            .iter()
            .flat_map(|chunk| {
                chunk[..12]
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .flat_map(|pair| (0..3).map(move |lane| pair[lane] + 7 * pair[3 + lane]))
            })
            .collect();
        for chunk in values.chunks_exact_mut(plan.chunk_stride()) {
            plan.bind_chunk(&mut chunk[..plan.active_prefix()], |low, high| {
                low + 7 * high
            })
            .unwrap();
        }
        plan.compact(&mut values).unwrap();
        assert_eq!(values, expected);
        assert_eq!(values.capacity(), capacity);
    }

    #[test]
    fn adjacent_fold_rejects_incomplete_pairs_and_handles_multiple_chunks() {
        for len in [0, 1, 3, 4097] {
            assert!(fold_adjacent(&mut vec![0; len], |low, high| low + high).is_err());
        }
        let mut values: Vec<_> = (0..1 << 16).collect();
        let expected: Vec<_> = values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0] + 3 * pair[1])
            .collect();
        fold_adjacent(&mut values, |low, high| low + 3 * high).unwrap();
        assert_eq!(values, expected);
    }
}
