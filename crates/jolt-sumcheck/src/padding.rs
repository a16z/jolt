//! Multilinear tables with a computed prefix and a constant suffix.

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use thiserror::Error;

/// Reports invalid table geometry or a failed bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PaddingError {
    /// The Boolean table needs a nonzero power-of-two length.
    #[error("a padded table must have a nonzero power-of-two length")]
    InvalidLength,
    /// The supplied evaluations extend past the logical table.
    #[error("the computed prefix exceeds the padded table's length")]
    PrefixTooLong,
    /// The requested evaluation is outside the Boolean table.
    #[error("table index {index} is outside the logical length {length}")]
    IndexOutOfBounds { index: usize, length: usize },
    /// A scalar table has no variable left to bind.
    #[error("the padded table has no unbound variable")]
    FullyBound,
    /// Binding needs space for the remaining computed evaluations.
    #[error("could not reserve a padded table prefix of length {length}")]
    AllocationFailed { length: usize },
}

/// Stores a power-of-two evaluation table using space only for its computed
/// prefix. The remaining entries share one value through each variable bind.
#[derive(Clone, Debug)]
pub struct ConstantTail<T> {
    prefix: Vec<T>,
    tail: T,
    length: usize,
}

impl<T: Copy> ConstantTail<T> {
    /// Constructs a Boolean evaluation table without allocating its suffix.
    ///
    /// # Errors
    ///
    /// Returns an error if the length is zero or is not a power of two, or
    /// if the prefix exceeds the length.
    pub fn new(prefix: Vec<T>, length: usize, tail: T) -> Result<Self, PaddingError> {
        if !length.is_power_of_two() {
            return Err(PaddingError::InvalidLength);
        }
        if prefix.len() > length {
            return Err(PaddingError::PrefixTooLong);
        }
        Ok(Self {
            prefix,
            tail,
            length,
        })
    }

    /// Borrows the computed entries for processing without expanding the suffix.
    pub fn prefix(&self) -> &[T] {
        &self.prefix
    }

    /// Returns the shared value of every implicit entry.
    pub fn tail(&self) -> T {
        self.tail
    }

    /// Returns the logical length, including the implicit suffix.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Reports whether the logical table is empty. Even a fully bound table
    /// has one evaluation.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Reads a computed or implicit entry at a logical table index.
    ///
    /// # Errors
    ///
    /// Returns [`PaddingError::IndexOutOfBounds`] when the index reaches or
    /// exceeds the logical length.
    pub fn get(&self, index: usize) -> Result<T, PaddingError> {
        if index >= self.length {
            return Err(PaddingError::IndexOutOfBounds {
                index,
                length: self.length,
            });
        }
        Ok(self.prefix.get(index).copied().unwrap_or(self.tail))
    }
}

impl<T: Copy + Send + Sync> ConstantTail<T> {
    /// Binds the low variable using `fold(even, odd)` and reuses `scratch` for
    /// the new computed prefix. The fold must preserve the implicit suffix
    /// value, with `fold(tail, tail) == tail`.
    ///
    /// # Errors
    ///
    /// Returns an error if the table is fully bound or the new prefix cannot
    /// be allocated. Both buffers retain their entries on error.
    pub fn bind_low_with(
        &mut self,
        scratch: &mut Vec<T>,
        fold: impl Fn(T, T) -> T + Send + Sync,
    ) -> Result<(), PaddingError> {
        if self.length == 1 {
            return Err(PaddingError::FullyBound);
        }
        let length = self.prefix.len().div_ceil(2);
        scratch
            .try_reserve_exact(length.saturating_sub(scratch.len()))
            .map_err(|_| PaddingError::AllocationFailed { length })?;
        scratch.clear();
        let (pairs, remainder) = self.prefix.as_chunks::<2>();
        let fold_pair = |&[even, odd]: &[T; 2]| fold(even, odd);
        #[cfg(feature = "parallel")]
        pairs.par_iter().map(fold_pair).collect_into_vec(scratch);
        #[cfg(not(feature = "parallel"))]
        scratch.extend(pairs.iter().map(fold_pair));
        if let Some(&even) = remainder.first() {
            scratch.push(fold(even, self.tail));
        }
        std::mem::swap(&mut self.prefix, scratch);
        self.length /= 2;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests assert successful table geometry")]

    use jolt_field::F128;
    use jolt_poly::{BindingOrder, Polynomial};

    use super::{ConstantTail, PaddingError};

    #[test]
    fn binding_preserves_the_dense_multilinear_table() {
        for prefix_len in 0..=16 {
            let tail = F128::from_raw(37);
            let prefix: Vec<_> = (0..prefix_len).map(|i| F128::from_raw(i + 3)).collect();
            let mut evals = prefix.clone();
            evals.resize(16, tail);
            let mut dense = Polynomial::new(evals);
            let mut table = ConstantTail::new(prefix, 16, tail).unwrap();
            let mut scratch = Vec::new();
            for challenge in [3, 5, 7, 11].map(F128::from_raw) {
                dense.bind_with_order(challenge, BindingOrder::LowToHigh);
                table
                    .bind_low_with(&mut scratch, |even, odd| even + challenge * (odd - even))
                    .unwrap();
                assert_eq!(table.tail(), tail);
                assert_eq!(table.len(), dense.len());
                assert_eq!(
                    (0..table.len())
                        .map(|i| table.get(i))
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap(),
                    dense.evals()
                );
            }
            assert_eq!(
                table.bind_low_with(&mut scratch, |even, _| even),
                Err(PaddingError::FullyBound)
            );
        }
    }

    #[test]
    fn arbitrary_lengths_and_indices_return_typed_results() {
        let mut word = 0xc621_4d39usize;
        for bit in 0..usize::BITS {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
            let power = 1usize.rotate_left(bit);
            for length in [0, word, power, power - 1, usize::MAX] {
                for prefix_len in [0, 1, 1 + word % 63] {
                    let prefix = vec![3u8; prefix_len];
                    let result = ConstantTail::new(prefix.clone(), length, 5);
                    if length.count_ones() != 1 {
                        assert!(matches!(result, Err(PaddingError::InvalidLength)));
                        continue;
                    }
                    if prefix_len > length {
                        assert!(matches!(result, Err(PaddingError::PrefixTooLong)));
                        continue;
                    }
                    let mut table = result.unwrap();
                    let mut scratch = Vec::new();
                    assert_eq!(table.prefix(), prefix);
                    assert!(!table.is_empty());
                    for index in [word, 0, prefix_len, length - 1, length, usize::MAX] {
                        let expected = if index >= length {
                            Err(PaddingError::IndexOutOfBounds { index, length })
                        } else if index < prefix_len {
                            Ok(3)
                        } else {
                            Ok(5)
                        };
                        assert_eq!(table.get(index), expected);
                    }
                    for _ in 0..length.trailing_zeros() {
                        table.bind_low_with(&mut scratch, |even, _| even).unwrap();
                    }
                    assert_eq!(
                        table.bind_low_with(&mut scratch, |even, _| even),
                        Err(PaddingError::FullyBound)
                    );
                }
            }
        }
    }
}
