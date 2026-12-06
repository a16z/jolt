use ark_bls12_381::g1::Config as G1Config;
use ark_bls12_381::{Fq, Fr, G1Affine, G1Projective};
use ark_ec::{scalar_mul::glv::GLVConfig, AdditiveGroup, CurveGroup};
use ark_ff::Field;
use ark_std::{cfg_iter, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::scalar::g1_digits;

const NAF_WIDTH: u32 = 4;
const NAF_ODD_MULTIPLES: usize = 1 << (NAF_WIDTH - 2);

struct NafTable {
    odd: [G1Projective; NAF_ODD_MULTIPLES],
    endo: [G1Projective; NAF_ODD_MULTIPLES],
}

impl NafTable {
    fn new(point: G1Projective) -> Self {
        let twice = point.double();
        let mut odd = [point; NAF_ODD_MULTIPLES];
        let mut multiple = point;
        for entry in odd.iter_mut().skip(1) {
            multiple += twice;
            *entry = multiple;
        }
        let endo = odd.map(|p| G1Config::endomorphism(&p));
        Self { odd, endo }
    }
}

enum Precomputation {
    None,
    Endomorphism,
    OddMultiples,
}

// Share the joint width-4 NAF schedule across all bases in a Dory round.
struct JointScalar {
    steps: Vec<(u32, i8, i8)>,
    precomputation: Precomputation,
}

impl JointScalar {
    fn new(scalar: Fr) -> Self {
        let [mut low, mut high] = g1_digits(scalar);
        let mut bit = 0;
        let mut steps = Vec::new();
        while low != 0 || high != 0 {
            let a = Self::naf_digit(&mut low);
            let b = -Self::naf_digit(&mut high);
            if a != 0 || b != 0 {
                steps.push((bit, a, b));
            }
            bit += 1;
        }
        let precomputation = if steps
            .iter()
            .any(|&(_, a, b)| a.unsigned_abs() > 1 || b.unsigned_abs() > 1)
        {
            Precomputation::OddMultiples
        } else if steps.iter().any(|&(_, _, b)| b != 0) {
            Precomputation::Endomorphism
        } else {
            Precomputation::None
        };
        Self {
            steps,
            precomputation,
        }
    }

    fn naf_digit(value: &mut u128) -> i8 {
        if *value & 1 == 0 {
            *value >>= 1;
            return 0;
        }
        let digit = (*value & ((1 << NAF_WIDTH) - 1)) as i8;
        let digit = if digit >= 1 << (NAF_WIDTH - 1) {
            digit - (1 << NAF_WIDTH)
        } else {
            digit
        };
        *value = (*value >> 1).wrapping_add_signed(-i128::from(digit >> 1));
        digit
    }

    fn mul_point(&self, point: G1Projective) -> G1Projective {
        match self.precomputation {
            Precomputation::None => self.evaluate_unit_digits(point, G1Projective::zero()),
            Precomputation::Endomorphism => {
                self.evaluate_unit_digits(point, G1Config::endomorphism(&point))
            }
            Precomputation::OddMultiples => self.mul(&NafTable::new(point)),
        }
    }

    fn evaluate_unit_digits(&self, point: G1Projective, endo: G1Projective) -> G1Projective {
        self.evaluate(|sum, a, b| {
            if a != 0 {
                *sum = add_projective(sum, &if a > 0 { point } else { -point });
            }
            if b != 0 {
                *sum = add_projective(sum, &if b > 0 { endo } else { -endo });
            }
        })
    }

    fn mul(&self, table: &NafTable) -> G1Projective {
        self.evaluate(|sum, a, b| {
            Self::add_digit(sum, &table.odd, a);
            Self::add_digit(sum, &table.endo, b);
        })
    }

    fn evaluate(&self, mut add: impl FnMut(&mut G1Projective, i8, i8)) -> G1Projective {
        let Some(&(highest, ..)) = self.steps.last() else {
            return G1Projective::zero();
        };
        let mut sum = G1Projective::zero();
        let mut previous = highest;
        for &(bit, a, b) in self.steps.iter().rev() {
            for _ in bit..previous {
                let _ = sum.double_in_place();
            }
            add(&mut sum, a, b);
            previous = bit;
        }
        for _ in 0..previous {
            let _ = sum.double_in_place();
        }
        sum
    }

    fn add_digit(sum: &mut G1Projective, table: &[G1Projective], digit: i8) {
        #[expect(
            clippy::indexing_slicing,
            reason = "the schedule selects a table that contains every nonzero digit's odd multiple"
        )]
        if digit != 0 {
            let point = table[usize::from(digit.unsigned_abs()) / 2];
            *sum += if digit > 0 { point } else { -point };
        }
    }
}

#[inline]
fn add_projective(a: &G1Projective, b: &G1Projective) -> G1Projective {
    if a.is_zero() {
        return *b;
    }
    if b.is_zero() {
        return *a;
    }
    let z1_squared = a.z.square();
    let z2_squared = b.z.square();
    let u1 = a.x * z2_squared;
    let u2 = b.x * z1_squared;
    let s1 = a.y * b.z * z2_squared;
    let s2 = b.y * a.z * z1_squared;
    if u1 == u2 {
        return if s1 == s2 {
            a.double()
        } else {
            G1Projective::zero()
        };
    }
    // Jacobian addition with Z3 = Z1*Z2*H. This scale also removes four
    // doublings from the X and Y formulas used by add-2007-bl.
    let h = u2 - u1;
    let h_squared = h.square();
    let j = -h * h_squared;
    let r = s2 - s1;
    let v = u1 * h_squared;
    let x = r.square() + j - v.double();
    let y = Fq::sum_of_products(&[r, s1], &[v - x, j]);
    let z = a.z * b.z * h;
    G1Projective::new_unchecked(x, y, z)
}

fn update_vectors(
    v: &mut [G1Projective],
    addends: &[G1Projective],
    update: impl Fn(&mut G1Projective, &G1Projective) + Sync,
) {
    #[cfg(feature = "parallel")]
    let pairs = v.par_chunks_mut(256).zip(addends.par_chunks(256));
    #[cfg(not(feature = "parallel"))]
    let pairs = std::iter::once((v, addends));
    pairs.for_each(|(v, addends)| {
        for (v, addend) in v.iter_mut().zip(addends) {
            update(v, addend);
        }
    });
}

/// Adds `scalar * generators[i]` to each `v[i]`. The slices must have equal lengths.
pub fn vector_add_scalar_mul_g1_online(
    v: &mut [G1Projective],
    generators: &[G1Projective],
    scalar: Fr,
) {
    assert_eq!(v.len(), generators.len());
    if scalar == Fr::ONE {
        update_vectors(v, generators, |v, base| *v = add_projective(v, base));
        return;
    }
    let scalar = JointScalar::new(scalar);
    update_vectors(v, generators, |v, &base| {
        *v = add_projective(v, &scalar.mul_point(base));
    });
}

/// Replaces each `v[i]` with `scalar * v[i] + gamma[i]`. The slices must have equal lengths.
pub fn vector_scalar_mul_add_gamma_g1_online(
    v: &mut [G1Projective],
    scalar: Fr,
    gamma: &[G1Projective],
) {
    assert_eq!(v.len(), gamma.len());
    if scalar == Fr::ONE {
        update_vectors(v, gamma, |v, gamma| *v = add_projective(v, gamma));
        return;
    }
    let scalar = JointScalar::new(scalar);
    update_vectors(v, gamma, |v, gamma| {
        *v = add_projective(&scalar.mul_point(*v), gamma);
    });
}

const FIXED_WIDTH: u32 = 7;
// Centering the top digit can carry into one bit beyond the magnitude.
const FIXED_ROWS: usize = 129_u32.div_ceil(FIXED_WIDTH) as usize;
const FIXED_MAGNITUDES: usize = 1 << (FIXED_WIDTH - 1);

// Each row already includes its power of the window radix, so each output
// needs only mixed additions. Signed digits halve the number of stored points.
struct FixedBase {
    table: Vec<G1Affine>,
    endo: Vec<G1Affine>,
}

impl FixedBase {
    fn new(mut base: G1Projective) -> Self {
        let mut multiples = Vec::with_capacity(FIXED_ROWS * FIXED_MAGNITUDES);
        for _ in 0..FIXED_ROWS {
            let mut multiple = base;
            for _ in 0..FIXED_MAGNITUDES {
                multiples.push(multiple);
                multiple += base;
            }
            for _ in 0..FIXED_WIDTH {
                let _ = base.double_in_place();
            }
        }
        let table = G1Projective::normalize_batch(&multiples);
        let endo = table.iter().map(G1Config::endomorphism_affine).collect();
        Self { table, endo }
    }

    fn mul(&self, scalar: Fr) -> G1Projective {
        let [mut low, mut high] = g1_digits(scalar);
        let mut sum = G1Projective::zero();
        for (row, endo_row) in self
            .table
            .as_chunks::<FIXED_MAGNITUDES>()
            .0
            .iter()
            .zip(self.endo.as_chunks::<FIXED_MAGNITUDES>().0)
        {
            if low | high == 0 {
                break;
            }
            Self::add_digit(&mut sum, row, &mut low, false);
            Self::add_digit(&mut sum, endo_row, &mut high, true);
        }
        sum
    }

    fn add_digit(sum: &mut G1Projective, row: &[G1Affine], scalar: &mut u128, negate: bool) {
        let digit = (*scalar & ((1 << FIXED_WIDTH) - 1)) as usize;
        *scalar >>= FIXED_WIDTH;
        if digit == 0 {
            return;
        }
        let negative = digit > FIXED_MAGNITUDES;
        let magnitude = if negative {
            *scalar += 1;
            (1 << FIXED_WIDTH) - digit
        } else {
            digit
        };
        #[expect(
            clippy::indexing_slicing,
            reason = "rows have FIXED_MAGNITUDES points and centered nonzero magnitudes fall in 1..=FIXED_MAGNITUDES"
        )]
        let point = row[magnitude - 1];
        *sum += if negative ^ negate { -point } else { point };
    }
}

/// Returns `base * scalars[i]` in input order, sharing the fixed-base table.
pub fn fixed_base_vector_msm_g1(base: &G1Projective, scalars: &[Fr]) -> Vec<G1Projective> {
    let Some((&first, rest)) = scalars.split_first() else {
        return Vec::new();
    };
    if rest.iter().all(|scalar| *scalar == first) {
        return vec![JointScalar::new(first).mul_point(*base); scalars.len()];
    }
    if scalars.len() < FIXED_MAGNITUDES {
        let table = NafTable::new(*base);
        return cfg_iter!(scalars)
            .map(|&scalar| JointScalar::new(scalar).mul(&table))
            .collect();
    }
    let fixed = FixedBase::new(*base);
    cfg_iter!(scalars)
        .map(|&scalar| fixed.mul(scalar))
        .collect()
}
