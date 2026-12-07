use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};

pub mod batch_addition;
pub mod glv;

/// Invalid input to a BLS12-381 vector update or batch addition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bls12381RoutineError {
    /// The addend slice length differs from the length of the vector being updated.
    LengthMismatch { expected: usize, actual: usize },
    /// An index set selects a point past the end of `bases`.
    IndexOutOfBounds { index: usize, bases_len: usize },
}

impl Display for Bls12381RoutineError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::LengthMismatch { expected, actual } => {
                write!(f, "expected {expected} addends, got {actual}")
            }
            Self::IndexOutOfBounds { index, bases_len } => {
                write!(f, "index {index} is out of bounds for {bases_len} bases")
            }
        }
    }
}

impl Error for Bls12381RoutineError {}

fn check_lengths(expected: usize, actual: usize) -> Result<(), Bls12381RoutineError> {
    if expected == actual {
        Ok(())
    } else {
        Err(Bls12381RoutineError::LengthMismatch { expected, actual })
    }
}
