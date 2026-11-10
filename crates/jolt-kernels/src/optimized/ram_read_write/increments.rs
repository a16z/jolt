use super::super::rw_matrix::IncrementValues;
use super::*;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) enum Increments<F: JoltField> {
    Dense(PrefixColumn<F>),
    Sparse(Vec<(u32, F)>),
}
impl<F: JoltField> IncrementValues<F> for Increments<F> {
    fn value(&self, row: usize) -> F {
        match self {
            Self::Dense(values) => values.value(row),
            Self::Sparse(values) => values
                .binary_search_by_key(&row, |(cycle, _)| *cycle as usize)
                .map_or(F::zero(), |index| values[index].1),
        }
    }
}
impl<F: JoltField> Increments<F> {
    pub fn bind(&mut self, challenge: F) {
        match self {
            Self::Dense(values) => {
                let _ = values.bind(challenge);
            }
            Self::Sparse(values) => {
                let mut write = 0;
                let mut read = 0;
                while read < values.len() {
                    let pair = values[read].0 / 2;
                    let mut low = F::zero();
                    let mut high = F::zero();
                    if values[read].0.is_multiple_of(2) {
                        low = values[read].1;
                        read += 1;
                    }
                    if read < values.len() && values[read].0 / 2 == pair {
                        high = values[read].1;
                        read += 1;
                    }
                    let value = low + challenge * (high - low);
                    if value != F::zero() {
                        values[write] = (pair, value);
                        write += 1;
                    }
                }
                values.truncate(write);
            }
        }
    }
}
