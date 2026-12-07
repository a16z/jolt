use std::{
    error::Error,
    fmt::{self, Debug, Formatter, Result as FmtResult},
    marker::PhantomData,
};

use jolt_field::{Accumulator, CanonicalBytes, JoltField, WithAccumulator};
use jolt_poly::EqPolynomial;
use jolt_transcript::Encoding;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

#[cfg(feature = "parallel")]
const PAR_THRESHOLD: usize = 1024;

/// Base commitment abstraction: defines only the output type.
///
/// This is the root of the commitment trait hierarchy, shared by both
/// vector commitments ([`VectorCommitment`]) and
/// polynomial commitment schemes (`jolt_openings::CommitmentScheme`).
/// The `Output` associated type is the single piece of connective tissue
/// between these different levels of abstraction.
pub trait Commitment: Clone + Debug + Eq + Send + Sync + 'static {
    type Output: Clone + Debug + Eq + Send + Sync + 'static + Serialize + DeserializeOwned;
}

/// Type-level placeholder for protocols that do not use vector commitments.
pub struct NoVectorCommitment<F>(PhantomData<fn() -> F>);

impl<F> Clone for NoVectorCommitment<F> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<F> Debug for NoVectorCommitment<F> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("NoVectorCommitment")
    }
}

impl<F> PartialEq for NoVectorCommitment<F> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<F> Eq for NoVectorCommitment<F> {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoCommitment;

impl CanonicalBytes for NoCommitment {
    const NUM_BYTES: usize = 0;

    fn to_bytes_le(&self, _out: &mut [u8]) {}
}

/// Absorbs nothing: a transparent protocol never sends one.
impl Encoding for NoCommitment {
    fn encode(&self) -> impl AsRef<[u8]> {
        []
    }
}

impl<F: JoltField> HomomorphicCommitment<F> for NoCommitment {
    fn add(_c1: &Self, _c2: &Self) -> Self {
        Self
    }

    fn linear_combine(_c1: &Self, _c2: &Self, _scalar: &F) -> Self {
        Self
    }
}

impl<F: JoltField> Commitment for NoVectorCommitment<F> {
    type Output = NoCommitment;
}

impl<F: JoltField> VectorCommitment for NoVectorCommitment<F> {
    type Field = F;
    type Setup = ();

    fn capacity(_setup: &Self::Setup) -> usize {
        0
    }

    #[expect(
        clippy::panic,
        reason = "transparent protocols reject ZK before requesting a vector commitment"
    )]
    fn commit(
        _setup: &Self::Setup,
        _values: &[Self::Field],
        _blinding: &Self::Field,
    ) -> Self::Output {
        panic!("NoVectorCommitment cannot commit")
    }

    fn verify(
        _setup: &Self::Setup,
        _commitment: &Self::Output,
        _values: &[Self::Field],
        _blinding: &Self::Field,
    ) -> bool {
        false
    }
}

/// Backend-agnostic vector commitment.
///
/// Extends [`Commitment`] with the ability to commit to a vector of field
/// elements with a blinding factor. Uses `Self::Output` from the supertrait
/// as the commitment value type.
pub trait VectorCommitment:
    Commitment<Output: Copy + Encoding + Serialize + DeserializeOwned>
{
    type Field: JoltField;

    /// Transparent setup parameters (generators, public parameters, etc.).
    type Setup: Clone + Send + Sync;

    /// Maximum number of values this setup can commit to.
    #[must_use]
    fn capacity(setup: &Self::Setup) -> usize;

    /// Commits to `values` with the given `blinding` factor.
    ///
    /// # Panics
    ///
    /// May panic if `values.len()` exceeds [`Self::capacity()`].
    #[must_use]
    fn commit(setup: &Self::Setup, values: &[Self::Field], blinding: &Self::Field) -> Self::Output;

    /// Returns `true` if `commitment` opens to `(values, blinding)`.
    #[must_use]
    fn verify(
        setup: &Self::Setup,
        commitment: &Self::Output,
        values: &[Self::Field],
        blinding: &Self::Field,
    ) -> bool;

    /// Opens a row-major matrix of committed rows at `(row_point, entry_point)`.
    ///
    /// Missing entries at the end of `flattened_rows` are treated as zero.
    /// Callers must either pass exactly `row_count * row_len` entries or commit
    /// each row with the same trailing zero-padding convention; otherwise
    /// verification rejects with [`VectorOpeningError::CommitmentMismatch`].
    fn open_committed_rows(
        flattened_rows: &[Self::Field],
        row_blindings: &[Self::Field],
        row_len: usize,
        row_point: &[Self::Field],
        entry_point: &[Self::Field],
    ) -> Result<(VectorCommitmentOpening<Self::Field>, Self::Field), VectorOpeningError>
    where
        <Self::Field as WithAccumulator>::Accumulator: Accumulator<Element = Self::Field>,
    {
        open_rows(
            flattened_rows,
            row_blindings,
            row_len,
            row_point,
            entry_point,
        )
    }

    /// Verifies a row-combined opening and returns the evaluation at `entry_point`.
    ///
    /// Checks the opening's shape (row and entry point lengths, row commitment
    /// count, combined row length) before calling [`Self::capacity`] and
    /// [`Self::verify`], so a malformed opening returns an error even for an
    /// implementation whose `capacity` panics.
    fn verify_committed_rows(
        setup: &Self::Setup,
        row_commitments: &[Self::Output],
        row_point: &[Self::Field],
        entry_point: &[Self::Field],
        opening: &VectorCommitmentOpening<Self::Field>,
    ) -> Result<Self::Field, VectorOpeningError>
    where
        Self::Output: HomomorphicCommitment<Self::Field>,
        <Self::Field as WithAccumulator>::Accumulator: Accumulator<Element = Self::Field>,
    {
        let row_count = point_len_to_basis_len(row_point.len())?;
        if row_commitments.len() != row_count {
            return Err(VectorOpeningError::RowCommitmentsLengthMismatch {
                expected: row_count,
                got: row_commitments.len(),
            });
        }

        let row_len = opening.combined_vector.len();
        validate_row_len(row_len, entry_point.len())?;
        let capacity = Self::capacity(setup);
        if row_len > capacity {
            return Err(VectorOpeningError::CommitmentCapacityExceeded { capacity, row_len });
        }

        let row_weights = EqPolynomial::new(row_point.to_vec()).evaluations();
        let combined_commitment = combine_commitments(row_commitments, &row_weights);
        if !Self::verify(
            setup,
            &combined_commitment,
            &opening.combined_vector,
            &opening.combined_blinding,
        ) {
            return Err(VectorOpeningError::CommitmentMismatch);
        }

        let entry_weights = EqPolynomial::new(entry_point.to_vec()).evaluations();
        Ok(inner_product(&opening.combined_vector, &entry_weights))
    }
}

/// Opening data for a linear combination of committed rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorCommitmentOpening<F> {
    pub combined_vector: Vec<F>,
    pub combined_blinding: F,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VectorOpeningError {
    RowLenZero,
    RowLenNotPowerOfTwo { row_len: usize },
    PointTooLarge { point_len: usize },
    EntryPointLengthMismatch { expected: usize, got: usize },
    RowBlindingsLengthMismatch { expected: usize, got: usize },
    RowCommitmentsLengthMismatch { expected: usize, got: usize },
    FlattenedRowsTooLong { max: usize, got: usize },
    CommitmentCapacityExceeded { capacity: usize, row_len: usize },
    DimensionOverflow,
    CommitmentMismatch,
}

impl fmt::Display for VectorOpeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowLenZero => write!(f, "row length must be non-zero"),
            Self::RowLenNotPowerOfTwo { row_len } => {
                write!(f, "row length {row_len} is not a power of two")
            }
            Self::PointTooLarge { point_len } => {
                write!(
                    f,
                    "point length {point_len} does not fit in usize dimensions"
                )
            }
            Self::EntryPointLengthMismatch { expected, got } => write!(
                f,
                "entry point length mismatch: expected {expected}, got {got}"
            ),
            Self::RowBlindingsLengthMismatch { expected, got } => write!(
                f,
                "row blinding count mismatch: expected {expected}, got {got}"
            ),
            Self::RowCommitmentsLengthMismatch { expected, got } => write!(
                f,
                "row commitment count mismatch: expected {expected}, got {got}"
            ),
            Self::FlattenedRowsTooLong { max, got } => {
                write!(f, "flattened row data has length {got}, maximum is {max}")
            }
            Self::CommitmentCapacityExceeded { capacity, row_len } => write!(
                f,
                "row length {row_len} exceeds commitment capacity {capacity}"
            ),
            Self::DimensionOverflow => write!(f, "vector opening dimensions overflow usize"),
            Self::CommitmentMismatch => write!(f, "combined vector commitment does not match rows"),
        }
    }
}

impl Error for VectorOpeningError {}

/// Additive homomorphism on commitment values over a scalar field `F`.
///
/// Captures the ability to linearly combine two commitments without
/// knowing the committed values:
/// ```text
/// linear_combine(c1, c2, s) = c1 ⊕ s ⊗ c2
/// ```
///
/// Required by Nova folding for instance-level commitment operations.
/// Not all commitment schemes have this property (e.g., hash-based schemes
/// do not). Pedersen and lattice-based schemes do.
///
/// # Invariant: `Default` is the additive identity
///
/// `Default::default()` must be the neutral element of `add`:
/// `add(&C::default(), c) == c` for all `c`. Aggregation
/// (`combine_commitments`) seeds both its serial fold and its parallel
/// reduction with `C::default()`, so a non-identity default adds an
/// unintended offset to every aggregate.
///
/// Blanket-implemented for [`JoltGroup`](crate::JoltGroup) over any field
/// (via `scalar_mul` + addition; `JoltGroup` requires `Default == identity`).
/// Non-group commitment types (e.g., lattice vectors) can implement this
/// trait directly for their native scalar field.
pub trait HomomorphicCommitment<F: JoltField>: Clone + Default {
    #[must_use]
    fn add(c1: &Self, c2: &Self) -> Self;

    /// Computes `c1 + scalar * c2`.
    #[must_use]
    fn linear_combine(c1: &Self, c2: &Self, scalar: &F) -> Self;
}

/// Derives a commitment setup from a source setup (e.g., PCS SRS → Pedersen generators).
///
/// This is the bridge between a polynomial commitment scheme's structured
/// reference string and a vector commitment's setup parameters. Each PCS
/// implements this for the vector commitment setups it can derive.
///
/// Backend-agnostic: works for EC (Pedersen from Dory/KZG SRS), lattice
/// (matrix columns from lattice SRS), or hash-based (Merkle params) schemes.
pub trait DeriveSetup<Source> {
    fn derive(source: &Source, capacity: usize) -> Self;
}

/// Implements [`VectorCommitment::open_committed_rows`] for the default
/// method and for overrides that check preconditions first.
pub(crate) fn open_rows<F: JoltField>(
    flattened_rows: &[F],
    row_blindings: &[F],
    row_len: usize,
    row_point: &[F],
    entry_point: &[F],
) -> Result<(VectorCommitmentOpening<F>, F), VectorOpeningError>
where
    <F as WithAccumulator>::Accumulator: Accumulator<Element = F>,
{
    let row_count = point_len_to_basis_len(row_point.len())?;
    validate_row_len(row_len, entry_point.len())?;
    let max_len = row_count
        .checked_mul(row_len)
        .ok_or(VectorOpeningError::DimensionOverflow)?;
    if flattened_rows.len() > max_len {
        return Err(VectorOpeningError::FlattenedRowsTooLong {
            max: max_len,
            got: flattened_rows.len(),
        });
    }
    if row_blindings.len() != row_count {
        return Err(VectorOpeningError::RowBlindingsLengthMismatch {
            expected: row_count,
            got: row_blindings.len(),
        });
    }

    let row_weights = EqPolynomial::new(row_point.to_vec()).evaluations();
    let entry_weights = EqPolynomial::new(entry_point.to_vec()).evaluations();
    let combined_vector = combine_rows(flattened_rows, row_len, &row_weights, max_len);
    let combined_blinding = inner_product(row_blindings, &row_weights);

    let evaluation = inner_product(&combined_vector, &entry_weights);
    Ok((
        VectorCommitmentOpening {
            combined_vector,
            combined_blinding,
        },
        evaluation,
    ))
}

fn validate_row_len(row_len: usize, entry_point_len: usize) -> Result<(), VectorOpeningError> {
    if row_len == 0 {
        return Err(VectorOpeningError::RowLenZero);
    }
    if !row_len.is_power_of_two() {
        return Err(VectorOpeningError::RowLenNotPowerOfTwo { row_len });
    }
    let expected = row_len.trailing_zeros() as usize;
    if entry_point_len != expected {
        return Err(VectorOpeningError::EntryPointLengthMismatch {
            expected,
            got: entry_point_len,
        });
    }
    Ok(())
}

fn point_len_to_basis_len(point_len: usize) -> Result<usize, VectorOpeningError> {
    if point_len >= usize::BITS as usize {
        return Err(VectorOpeningError::PointTooLarge { point_len });
    }
    Ok(1usize << point_len)
}

#[cfg(feature = "parallel")]
fn combine_rows<F: JoltField>(
    flattened_rows: &[F],
    row_len: usize,
    row_weights: &[F],
    max_len: usize,
) -> Vec<F>
where
    <F as WithAccumulator>::Accumulator: Accumulator<Element = F>,
{
    let mut combined_vector = vec![F::zero(); row_len];

    if max_len >= PAR_THRESHOLD {
        use rayon::prelude::*;

        combined_vector
            .par_iter_mut()
            .enumerate()
            .for_each(|(entry_index, combined_entry)| {
                let mut acc = <F as WithAccumulator>::Accumulator::default();
                for (row_index, row_weight) in row_weights.iter().copied().enumerate() {
                    if let Some(value) = flattened_rows.get(row_index * row_len + entry_index) {
                        acc.fmadd(row_weight, *value);
                    }
                }
                *combined_entry = acc.reduce();
            });
    } else {
        for (entry_index, combined_entry) in combined_vector.iter_mut().enumerate() {
            let mut acc = <F as WithAccumulator>::Accumulator::default();
            for (row_index, row_weight) in row_weights.iter().copied().enumerate() {
                if let Some(value) = flattened_rows.get(row_index * row_len + entry_index) {
                    acc.fmadd(row_weight, *value);
                }
            }
            *combined_entry = acc.reduce();
        }
    }

    combined_vector
}

#[cfg(not(feature = "parallel"))]
fn combine_rows<F: JoltField>(
    flattened_rows: &[F],
    row_len: usize,
    row_weights: &[F],
    _max_len: usize,
) -> Vec<F>
where
    <F as WithAccumulator>::Accumulator: Accumulator<Element = F>,
{
    let mut combined_vector = vec![F::zero(); row_len];

    for (entry_index, combined_entry) in combined_vector.iter_mut().enumerate() {
        let mut acc = <F as WithAccumulator>::Accumulator::default();
        for (row_index, row_weight) in row_weights.iter().copied().enumerate() {
            if let Some(value) = flattened_rows.get(row_index * row_len + entry_index) {
                acc.fmadd(row_weight, *value);
            }
        }
        *combined_entry = acc.reduce();
    }

    combined_vector
}

fn inner_product<F: JoltField>(lhs: &[F], rhs: &[F]) -> F
where
    <F as WithAccumulator>::Accumulator: Accumulator<Element = F>,
{
    #[cfg(feature = "parallel")]
    {
        if lhs.len() >= PAR_THRESHOLD {
            use rayon::prelude::*;

            return lhs
                .par_iter()
                .zip(rhs.par_iter())
                .fold(
                    <F as WithAccumulator>::Accumulator::default,
                    |mut acc, (left, right)| {
                        acc.fmadd(*left, *right);
                        acc
                    },
                )
                .reduce(
                    <F as WithAccumulator>::Accumulator::default,
                    |mut left, right| {
                        left.merge(right);
                        left
                    },
                )
                .reduce();
        }
    }

    let mut acc = <F as WithAccumulator>::Accumulator::default();
    for (left, right) in lhs.iter().zip(rhs.iter()) {
        acc.fmadd(*left, *right);
    }
    acc.reduce()
}

fn combine_commitments<F, C>(commitments: &[C], weights: &[F]) -> C
where
    F: JoltField,
    C: HomomorphicCommitment<F> + Copy + Send + Sync,
{
    #[cfg(feature = "parallel")]
    {
        if commitments.len() >= PAR_THRESHOLD {
            use rayon::prelude::*;

            return commitments
                .par_iter()
                .zip(weights.par_iter())
                .map(|(commitment, weight)| C::linear_combine(&C::default(), commitment, weight))
                .reduce(C::default, |left, right| C::add(&left, &right));
        }
    }

    commitments
        .iter()
        .zip(weights.iter())
        .fold(C::default(), |acc, (commitment, weight)| {
            C::linear_combine(&acc, commitment, weight)
        })
}

impl<G: crate::JoltGroup, F: JoltField> HomomorphicCommitment<F> for G {
    #[inline]
    fn add(c1: &G, c2: &G) -> G {
        *c1 + c2
    }

    #[inline]
    fn linear_combine(c1: &G, c2: &G, scalar: &F) -> G {
        *c1 + c2.scalar_mul(scalar)
    }
}
