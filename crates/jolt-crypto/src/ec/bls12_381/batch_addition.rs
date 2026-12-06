//! Affine tree reductions sharing a Montgomery batch inversion per level.

use ark_bls12_381::{Fq, G1Affine, G1Projective};
use ark_ec::CurveGroup;
use ark_ff::{batch_inversion, AdditiveGroup, Field, Zero};

/// Sums the affine points selected by `indices`. Each index must be in bounds.
/// Repeated indices and identity points are supported.
pub fn batch_g1_additions(bases: &[G1Affine], indices: &[usize]) -> G1Affine {
    reduce(bases, &[indices])
        .pop()
        .unwrap_or_else(G1Affine::identity)
}

/// Sums the selected projective points once per index set, in input order.
/// Each index must be in bounds. An empty set produces the identity.
pub fn batch_g1_additions_multi(
    bases: &[G1Projective],
    indices_sets: &[Vec<usize>],
) -> Vec<G1Projective> {
    if indices_sets.is_empty() {
        return Vec::new();
    }
    let affines = G1Projective::normalize_batch(bases);
    batch_g1_additions_multi_affine(&affines, indices_sets)
        .into_iter()
        .map(G1Projective::from)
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
    reason = "indices into bases are a caller precondition; reduction reads and writes stay within each original segment"
)]
fn reduce(bases: &[G1Affine], indices_sets: &[impl AsRef<[usize]>]) -> Vec<G1Affine> {
    let total: usize = indices_sets.iter().map(|set| set.as_ref().len()).sum();
    let mut points = Vec::with_capacity(total);
    let mut sets: Vec<_> = indices_sets
        .iter()
        .map(|indices| {
            let start = points.len();
            points.extend(indices.as_ref().iter().map(|&index| bases[index]));
            start..points.len()
        })
        .collect();
    let mut denominators = Vec::with_capacity(total / 2);

    loop {
        denominators.clear();
        for set in &sets {
            for &[a, b] in points[set.clone()].as_chunks::<2>().0 {
                denominators.push(if a.x == b.x && a.y == b.y {
                    a.y.double()
                } else {
                    b.x - a.x
                });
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
