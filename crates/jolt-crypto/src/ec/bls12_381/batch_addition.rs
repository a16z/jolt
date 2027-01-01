//! Affine tree reductions using Montgomery batch inversion at each level.

use ark_bls12_381::{Fq, G1Affine};
use ark_ff::{batch_inversion, AdditiveGroup, Field, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub use super::Bls12381RoutineError;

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

fn reduce(bases: &[G1Affine], indices_sets: &[Vec<usize>]) -> Vec<G1Affine> {
    let mut total = 0;
    let mut sets: Vec<_> = indices_sets
        .iter()
        .map(|indices| {
            let start = total;
            total += indices.len();
            start..total
        })
        .collect();
    let indices = indices_sets.iter().flatten().copied();
    #[expect(
        clippy::indexing_slicing,
        reason = "batch_g1_additions_multi_affine runs check_indices on every index before calling reduce"
    )]
    let gather = |index: usize| bases[index];
    let mut points = Vec::with_capacity(total);
    #[cfg(feature = "parallel")]
    if total >= 2048 {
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
