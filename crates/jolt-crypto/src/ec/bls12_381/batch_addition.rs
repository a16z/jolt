//! Affine tree reductions using Montgomery batch inversion at each level.

use ark_bls12_381::{Fq, G1Affine, G1Projective};
use ark_ec::CurveGroup;
#[cfg(feature = "parallel")]
use ark_ff::fields::serial_batch_inversion_and_mul;
use ark_ff::{batch_inversion, AdditiveGroup, Field, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub use super::Bls12381RoutineError;

/// Sums the affine points selected by `indices`. Repeated indices and identity
/// points are supported.
///
/// Returns [`Bls12381RoutineError::IndexOutOfBounds`] for the first index past
/// the end of `bases`.
pub fn batch_g1_additions(
    bases: &[G1Affine],
    indices: &[usize],
) -> Result<G1Affine, Bls12381RoutineError> {
    match indices {
        [] => Ok(G1Affine::identity()),
        &[index] => bases
            .get(index)
            .copied()
            .ok_or(Bls12381RoutineError::IndexOutOfBounds {
                index,
                bases_len: bases.len(),
            }),
        _ => {
            check_indices(bases.len(), indices)?;
            match reduce(bases, &[indices]).as_slice() {
                &[sum] => Ok(sum),
                _ => unreachable!("reduce returns one sum per index set"),
            }
        }
    }
}

/// Sums the selected projective points once per index set, in input order.
/// An empty set produces the identity.
///
/// Returns [`Bls12381RoutineError::IndexOutOfBounds`] for the first index past
/// the end of `bases`, before normalizing any base.
pub fn batch_g1_additions_multi(
    bases: &[G1Projective],
    indices_sets: &[Vec<usize>],
) -> Result<Vec<G1Projective>, Bls12381RoutineError> {
    check_indices(bases.len(), indices_sets.iter().flatten())?;
    if indices_sets.is_empty() {
        return Ok(Vec::new());
    }
    let affines = G1Projective::normalize_batch(bases);
    Ok(reduce(&affines, indices_sets)
        .into_iter()
        .map(G1Projective::from)
        .collect())
}

/// Sums the selected affine points once per index set, in input order.
/// An empty set produces the identity.
///
/// Returns [`Bls12381RoutineError::IndexOutOfBounds`] for the first index past
/// the end of `bases`.
pub fn batch_g1_additions_multi_affine(
    bases: &[G1Affine],
    indices_sets: &[Vec<usize>],
) -> Result<Vec<G1Affine>, Bls12381RoutineError> {
    check_indices(bases.len(), indices_sets.iter().flatten())?;
    Ok(reduce(bases, indices_sets))
}

fn check_indices<'a>(
    bases_len: usize,
    indices: impl IntoIterator<Item = &'a usize>,
) -> Result<(), Bls12381RoutineError> {
    match indices.into_iter().find(|&&index| index >= bases_len) {
        Some(&index) => Err(Bls12381RoutineError::IndexOutOfBounds { index, bases_len }),
        None => Ok(()),
    }
}

fn reduce(bases: &[G1Affine], indices_sets: &[impl AsRef<[usize]> + Sync]) -> Vec<G1Affine> {
    #[cfg(feature = "parallel")]
    fn reduce_wide_levels(mut points: Vec<G1Affine>) -> Vec<G1Affine> {
        const PAIRS_PER_CHUNK: usize = 512;
        const MIN_PARALLEL_PAIRS: usize = 2 * PAIRS_PER_CHUNK;

        if points.len() / 2 < MIN_PARALLEL_PAIRS {
            return points;
        }
        let mut next = vec![G1Affine::identity(); points.len().div_ceil(2)];
        let mut denominators = vec![Fq::ZERO; points.len() / 2];
        while points.len() / 2 >= MIN_PARALLEL_PAIRS {
            let (pairs, tail) = points.as_chunks::<2>();
            let pair_count = pairs.len();
            denominators.truncate(pair_count);
            next.truncate(pair_count);
            // Each worker can invert its own block and write disjoint outputs.
            // The second point buffer keeps these writes clear of unread pairs.
            pairs
                .par_chunks(PAIRS_PER_CHUNK)
                .zip(denominators.par_chunks_mut(PAIRS_PER_CHUNK))
                .zip(next.par_chunks_mut(PAIRS_PER_CHUNK))
                .for_each(|((pairs, inverses), sums)| {
                    for (&[a, b], inverse) in pairs.iter().zip(&mut *inverses) {
                        *inverse = denominator(a, b);
                    }
                    serial_batch_inversion_and_mul(inverses, &Fq::ONE);
                    for ((&[a, b], &inverse), sum) in pairs.iter().zip(&*inverses).zip(sums) {
                        *sum = add_affine(a, b, inverse);
                    }
                });
            next.extend_from_slice(tail);
            std::mem::swap(&mut points, &mut next);
        }
        points
    }

    let mut total = 0;
    let mut sets: Vec<_> = indices_sets
        .iter()
        .map(|indices| {
            let start = total;
            total += indices.as_ref().len();
            start..total
        })
        .collect();
    let indices = indices_sets.iter().flat_map(|set| set.as_ref()).copied();
    #[expect(
        clippy::indexing_slicing,
        reason = "callers pre-validate every index against bases.len()"
    )]
    let gather = |index: usize| bases[index];
    let mut points = Vec::with_capacity(total);
    #[cfg(feature = "parallel")]
    if total >= 2048 && sets.len() > 1 {
        // Indexed collection writes directly into disjoint ranges of the flat point buffer.
        let mut flat_indices = Vec::with_capacity(total);
        flat_indices.extend(indices);
        flat_indices
            .into_par_iter()
            .with_min_len(512)
            .map(gather)
            .collect_into_vec(&mut points);
    } else {
        points.extend(indices.map(gather));
    }
    #[cfg(not(feature = "parallel"))]
    points.extend(indices.map(gather));

    #[cfg(feature = "parallel")]
    if let [set] = sets.as_mut_slice() {
        points = reduce_wide_levels(points);
        set.end = points.len();
    }
    let mut denominators = Vec::with_capacity(points.len() / 2);

    loop {
        denominators.clear();
        for set in &sets {
            #[expect(
                clippy::indexing_slicing,
                reason = "every set lies within points: the gather sizes points to cover all sets and each level only lowers set.end"
            )]
            let segment = &points[set.clone()];
            for &[a, b] in segment.as_chunks::<2>().0 {
                denominators.push(denominator(a, b));
            }
        }
        if denominators.is_empty() {
            break;
        }
        batch_inversion(&mut denominators);

        let mut inverses = denominators.iter().copied();
        #[expect(
            clippy::indexing_slicing,
            reason = "read advances by 2 from set.start while write advances by 1 within set, and odd tails stay inside set"
        )]
        for set in &mut sets {
            let mut write = set.start;
            for (read, inverse) in set
                .clone()
                .step_by(2)
                .zip(inverses.by_ref().take(set.len() / 2))
            {
                points[write] = add_affine(points[read], points[read + 1], inverse);
                write += 1;
            }
            if set.len() % 2 != 0 {
                points[write] = points[set.end - 1];
                write += 1;
            }
            set.end = write;
        }
    }

    sets.into_iter()
        .map(|set| {
            if set.is_empty() {
                G1Affine::identity()
            } else {
                #[expect(
                    clippy::indexing_slicing,
                    reason = "a non-empty set lies within points, so set.start indexes its reduced sum"
                )]
                let sum = points[set.start];
                sum
            }
        })
        .collect()
}

fn denominator(a: G1Affine, b: G1Affine) -> Fq {
    if a.x == b.x && a.y == b.y {
        a.y.double()
    } else {
        b.x - a.x
    }
}

fn add_affine(a: G1Affine, b: G1Affine, inverse: Fq) -> G1Affine {
    if a.infinity {
        return b;
    }
    if b.infinity {
        return a;
    }
    if inverse.is_zero() {
        return G1Affine::identity();
    }
    let numerator = if a.x == b.x {
        let square = a.x.square();
        square.double() + square
    } else {
        b.y - a.y
    };
    let slope = numerator * inverse;
    let x = slope.square() - a.x - b.x;
    let y = slope * (a.x - x) - a.y;
    G1Affine::new_unchecked(x, y)
}
