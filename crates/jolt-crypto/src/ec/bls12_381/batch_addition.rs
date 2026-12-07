//! Affine tree reductions using Montgomery batch inversion at each level.

use ark_bls12_381::{Fq, G1Affine, G1Projective};
use ark_ec::CurveGroup;
#[cfg(feature = "parallel")]
use ark_ff::fields::serial_batch_inversion_and_mul;
use ark_ff::{batch_inversion, AdditiveGroup, Field, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::Bls12381G1;

/// Sums the affine points selected by `indices`. Each index must be in bounds.
/// Repeated indices and identity points are supported.
#[expect(clippy::indexing_slicing, reason = "base indices must be in bounds")]
pub fn batch_g1_additions(bases: &[G1Affine], indices: &[usize]) -> G1Affine {
    match indices {
        [] => G1Affine::identity(),
        &[index] => bases[index],
        _ => reduce(bases, &[indices])
            .pop()
            .unwrap_or_else(G1Affine::identity),
    }
}

/// Sums the selected projective points once per index set, in input order.
/// Each index must be in bounds. An empty set produces the identity.
pub fn batch_g1_additions_multi(
    bases: &[Bls12381G1],
    indices_sets: &[Vec<usize>],
) -> Vec<Bls12381G1> {
    if indices_sets.is_empty() {
        return Vec::new();
    }
    let affines = G1Projective::normalize_batch(Bls12381G1::as_inner_slice(bases));
    batch_g1_additions_multi_affine(&affines, indices_sets)
        .into_iter()
        .map(|a| Bls12381G1::from(G1Projective::from(a)))
        .collect()
}

/// Sums the selected affine points once per index set, in input order.
/// Each index must be in bounds. An empty set produces the identity.
pub fn batch_g1_additions_multi_affine(
    bases: &[G1Affine],
    indices_sets: &[Vec<usize>],
) -> Vec<G1Affine> {
    reduce(bases, indices_sets)
}

#[expect(
    clippy::indexing_slicing,
    reason = "reduction reads and writes stay within each original segment"
)]
fn reduce(bases: &[G1Affine], indices_sets: &[impl AsRef<[usize]> + Sync]) -> Vec<G1Affine> {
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
    let mut points = Vec::with_capacity(total);
    #[cfg(feature = "parallel")]
    if total >= 2048 && sets.len() > 1 {
        // Indexed collection writes directly into disjoint ranges of the flat point buffer.
        let mut flat_indices = Vec::with_capacity(total);
        flat_indices.extend(indices);
        flat_indices
            .into_par_iter()
            .with_min_len(512)
            .map(|index| bases[index])
            .collect_into_vec(&mut points);
    } else {
        points.extend(indices.map(|index| bases[index]));
    }
    #[cfg(not(feature = "parallel"))]
    points.extend(indices.map(|index| bases[index]));

    #[cfg(feature = "parallel")]
    if let [set] = sets.as_mut_slice() {
        reduce_wide_levels(&mut points);
        set.end = points.len();
    }
    let mut denominators = Vec::with_capacity(points.len() / 2);

    loop {
        denominators.clear();
        for set in &sets {
            for &[a, b] in points[set.clone()].as_chunks::<2>().0 {
                denominators.push(denominator(a, b));
            }
        }
        if denominators.is_empty() {
            break;
        }
        batch_inversion(&mut denominators);

        let mut inverses = denominators.iter().copied();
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
                points[set.start]
            }
        })
        .collect()
}

#[cfg(feature = "parallel")]
#[expect(
    clippy::indexing_slicing,
    reason = "both scratch buffers start large enough for the first level and each next level has fewer pairs"
)]
fn reduce_wide_levels(points: &mut Vec<G1Affine>) {
    const PAIRS_PER_CHUNK: usize = 512;
    const MIN_PARALLEL_PAIRS: usize = 2 * PAIRS_PER_CHUNK;

    if points.len() / 2 < MIN_PARALLEL_PAIRS {
        return;
    }
    let mut next = vec![G1Affine::identity(); points.len().div_ceil(2)];
    let mut denominators = vec![Fq::ZERO; points.len() / 2];
    while points.len() / 2 >= MIN_PARALLEL_PAIRS {
        let (pairs, tail) = points.as_chunks::<2>();
        let pair_count = pairs.len();
        // Each worker can invert its own block and write disjoint outputs.
        // The second point buffer keeps these writes clear of unread pairs.
        pairs
            .par_chunks(PAIRS_PER_CHUNK)
            .zip(denominators[..pair_count].par_chunks_mut(PAIRS_PER_CHUNK))
            .zip(next[..pair_count].par_chunks_mut(PAIRS_PER_CHUNK))
            .for_each(|((pairs, inverses), sums)| {
                for (&[a, b], inverse) in pairs.iter().zip(&mut *inverses) {
                    *inverse = denominator(a, b);
                }
                serial_batch_inversion_and_mul(inverses, &Fq::ONE);
                for ((&[a, b], &inverse), sum) in pairs.iter().zip(&*inverses).zip(sums) {
                    *sum = add_affine(a, b, inverse);
                }
            });
        next.truncate(pair_count);
        next.extend_from_slice(tail);
        std::mem::swap(points, &mut next);
    }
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
