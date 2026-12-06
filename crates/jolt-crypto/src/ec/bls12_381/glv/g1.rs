use ark_bls12_381::g1::Config as G1Config;
use ark_bls12_381::{Fr, G1Affine, G1Projective};
use ark_ec::{scalar_mul::glv::GLVConfig, AdditiveGroup, CurveGroup};
use ark_std::{cfg_iter, cfg_iter_mut, Zero};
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

// Share the joint width-4 NAF schedule across all bases in a Dory round.
struct JointScalar(Vec<(u32, i8, i8)>);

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
        Self(steps)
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
        if self.0.is_empty() {
            return G1Projective::zero();
        }
        self.mul(&NafTable::new(point))
    }

    fn mul(&self, table: &NafTable) -> G1Projective {
        let Some(&(highest, ..)) = self.0.last() else {
            return G1Projective::zero();
        };
        let mut sum = G1Projective::zero();
        let mut previous = highest;
        for &(bit, a, b) in self.0.iter().rev() {
            for _ in bit..previous {
                let _ = sum.double_in_place();
            }
            Self::add_digit(&mut sum, &table.odd, a);
            Self::add_digit(&mut sum, &table.endo, b);
            previous = bit;
        }
        for _ in 0..previous {
            let _ = sum.double_in_place();
        }
        sum
    }

    fn add_digit(sum: &mut G1Projective, table: &[G1Projective; NAF_ODD_MULTIPLES], digit: i8) {
        #[expect(
            clippy::indexing_slicing,
            reason = "the nonzero digits are odd and have magnitude below 2^(NAF_WIDTH-1)"
        )]
        if digit != 0 {
            let point = table[usize::from(digit.unsigned_abs()) / 2];
            *sum += if digit > 0 { point } else { -point };
        }
    }
}

/// Adds `scalar * generators[i]` to each `v[i]`. The slices must have equal lengths.
pub fn vector_add_scalar_mul_g1_online(
    v: &mut [G1Projective],
    generators: &[G1Projective],
    scalar: Fr,
) {
    assert_eq!(v.len(), generators.len());
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(generators))
        .for_each(|(v, &base)| {
            *v += scalar.mul_point(base);
        });
}

/// Replaces each `v[i]` with `scalar * v[i] + gamma[i]`. The slices must have equal lengths.
pub fn vector_scalar_mul_add_gamma_g1_online(
    v: &mut [G1Projective],
    scalar: Fr,
    gamma: &[G1Projective],
) {
    assert_eq!(v.len(), gamma.len());
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(gamma))
        .for_each(|(v, &gamma)| {
            *v = scalar.mul_point(*v) + gamma;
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
    if scalars.is_empty() {
        return Vec::new();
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
