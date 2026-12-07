pub mod batch_addition;
pub mod glv;

/// Invalid input to a BLS12-381 vector update or batch addition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Bls12381RoutineError {
    /// The addend slice length differs from the length of the vector being updated.
    #[error("expected {expected} addends, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    /// An index set selects a point past the end of `bases`.
    #[error("index {index} is out of bounds for {bases_len} bases")]
    IndexOutOfBounds { index: usize, bases_len: usize },
}

fn check_lengths(expected: usize, actual: usize) -> Result<(), Bls12381RoutineError> {
    if expected == actual {
        Ok(())
    } else {
        Err(Bls12381RoutineError::LengthMismatch { expected, actual })
    }
}
