use ark_bls12_381::g1::Config as G1Config;
use ark_bls12_381::{Fq, Fr, G1Affine, G1Projective};
use ark_ec::{scalar_mul::glv::GLVConfig, AdditiveGroup, CurveGroup};
use ark_ff::Field;
use ark_std::{cfg_iter, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::scalar::g1_digits;
use crate::ec::bls12_381::{check_lengths, Bls12381RoutineError};

const NAF_WIDTH: u32 = 4;
const NAF_ODD_MULTIPLES: usize = 1 << (NAF_WIDTH - 2);

struct NafTable {
    odd: [G1Projective; NAF_ODD_MULTIPLES],
    endo: [G1Projective; NAF_ODD_MULTIPLES],
}

impl NafTable {
    fn new(point: G1Projective) -> Self {
        let odd = Self::odd_multiples(point);
        let endo = odd.map(|p| G1Config::endomorphism(&p));
        Self { odd, endo }
    }

    fn odd_multiples(point: G1Projective) -> [G1Projective; NAF_ODD_MULTIPLES] {
        let twice = point.double();
        let mut odd = [point; NAF_ODD_MULTIPLES];
        let mut multiple = point;
        for entry in odd.iter_mut().skip(1) {
            multiple += twice;
            *entry = multiple;
        }
        odd
    }
}

fn naf_digit(value: &mut u128, width: u32) -> i8 {
    if *value & 1 == 0 {
        *value >>= 1;
        return 0;
    }
    let digit = (*value & ((1 << width) - 1)) as i8;
    let digit = if digit >= 1 << (width - 1) {
        digit - (1 << width)
    } else {
        digit
    };
    *value = (*value >> 1).wrapping_add_signed(-i128::from(digit >> 1));
    digit
}

struct JointScalar {
    steps: Vec<(u32, i8, i8)>,
}

impl JointScalar {
    fn new([mut low, mut high]: [u128; 2]) -> Self {
        let mut bit = 0;
        let mut steps = Vec::new();
        while low != 0 || high != 0 {
            let a = naf_digit(&mut low, NAF_WIDTH);
            let b = -naf_digit(&mut high, NAF_WIDTH);
            if a != 0 || b != 0 {
                steps.push((bit, a, b));
            }
            bit += 1;
        }
        Self { steps }
    }

    fn cost(&self) -> usize {
        let Some(&(highest, ..)) = self.steps.last() else {
            return 0;
        };
        let additions = self
            .steps
            .iter()
            .map(|&(_, a, b)| usize::from(a != 0) + usize::from(b != 0))
            .sum::<usize>();
        DOUBLE_COST * highest as usize + ADD_COST * (additions - 1)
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

// Single-thread costs in units of about 25 ns. The first four were measured on
// an Apple M4 Max: Jacobian doubling, mixed addition, projective addition, and
// the odd-multiple table. ENDO_TABLE_COST, the extra cost of mapping the four
// odd multiples through the endomorphism for the joint window, is an estimate,
// not a measurement. The costs pick between the table-free chain and the
// width-4 window.
const DOUBLE_COST: usize = 8;
const MIXED_ADD_COST: usize = 12;
const ADD_COST: usize = 17;
const ODD_TABLE_COST: usize = 54;
const ENDO_TABLE_COST: usize = 3;

#[derive(Clone, Copy)]
enum Basis {
    Point,
    NegEndomorphism,
}

impl Basis {
    fn apply(self, point: G1Projective) -> G1Projective {
        match self {
            Self::Point => point,
            Self::NegEndomorphism => -G1Config::endomorphism(&point),
        }
    }
}

#[derive(Clone, Copy)]
struct Addend {
    basis: Basis,
    negative: bool,
}

// A signed-digit chain over the point and its negated endomorphism image,
// with every addition mixed and no per-point table.
struct AdditionChain {
    first: Addend,
    steps: Vec<(u32, Addend)>,
    trailing_doublings: u32,
    uses_endomorphism: bool,
}

impl AdditionChain {
    fn new(digits: [u128; 2], signed: bool) -> (Self, usize) {
        assert_ne!(digits, [0, 0], "addition chain requires nonzero digits");
        let [mut low, mut high] = digits;
        let mut bit = 0;
        let mut addends = Vec::new();
        while low | high != 0 {
            for (value, basis) in [
                (&mut low, Basis::Point),
                (&mut high, Basis::NegEndomorphism),
            ] {
                let digit = if signed {
                    naf_digit(value, 2)
                } else {
                    let digit = (*value & 1) as i8;
                    *value >>= 1;
                    digit
                };
                if digit != 0 {
                    let negative = digit < 0;
                    addends.push((bit, Addend { basis, negative }));
                }
            }
            bit += 1;
        }
        let uses_endomorphism = addends
            .iter()
            .any(|(_, addend)| matches!(addend.basis, Basis::NegEndomorphism));
        let mut addends = addends.into_iter().rev();
        let Some((highest, first)) = addends.next() else {
            unreachable!("nonzero G1 decomposition must produce at least one recoded addend");
        };
        let mut previous = highest;
        let steps: Vec<_> = addends
            .map(|(bit, addend)| {
                let doublings = previous - bit;
                previous = bit;
                (doublings, addend)
            })
            .collect();
        let cost = DOUBLE_COST * highest as usize + MIXED_ADD_COST * steps.len();
        let chain = Self {
            first,
            steps,
            trailing_doublings: previous,
            uses_endomorphism,
        };
        (chain, cost)
    }

    fn mul(&self, point: G1Projective) -> G1Projective {
        #[inline]
        fn double_n(mut point: G1Projective, count: u32) -> G1Projective {
            for _ in 0..count {
                let _ = point.double_in_place();
            }
            point
        }

        if point.is_zero() {
            return point;
        }
        // (X, Y) is an affine point of y^2 = x^3 + b*Z^6, which maps to the
        // input curve by scaling Z by the input's Z. The a = 0 doubling and
        // mixed addition never read b, so the chain runs on that curve with
        // affine addends. The endomorphism (x, y) -> (beta*x, y) acts on it too.
        let point_affine = G1Affine::new_unchecked(point.x, point.y);
        let endo_affine = if self.uses_endomorphism {
            -G1Config::endomorphism_affine(&point_affine)
        } else {
            point_affine
        };
        let addend = |addend: Addend| {
            let base = match addend.basis {
                Basis::Point => point_affine,
                Basis::NegEndomorphism => endo_affine,
            };
            if addend.negative {
                -base
            } else {
                base
            }
        };
        let mut sum = G1Projective::from(addend(self.first));
        for &(doublings, next) in &self.steps {
            sum = double_n(sum, doublings);
            sum += addend(next);
        }
        sum = double_n(sum, self.trailing_doublings);
        sum.z *= point.z;
        sum
    }
}

enum OnlineScalar {
    Zero,
    Chain(AdditionChain),
    SingleWindow(Basis, JointScalar),
    JointWindow(JointScalar),
}

impl OnlineScalar {
    fn new(scalar: Fr) -> Self {
        let digits = g1_digits(scalar);
        if digits == [0, 0] {
            return Self::Zero;
        }
        let (binary, binary_cost) = AdditionChain::new(digits, false);
        let (signed, signed_cost) = AdditionChain::new(digits, true);
        let (chain, chain_cost) = if binary_cost <= signed_cost {
            (binary, binary_cost)
        } else {
            (signed, signed_cost)
        };
        let (basis, window) = match digits {
            [low, 0] => (Some(Basis::Point), JointScalar::new([low, 0])),
            [0, high] => (Some(Basis::NegEndomorphism), JointScalar::new([high, 0])),
            digits => (None, JointScalar::new(digits)),
        };
        let table_cost = match basis {
            Some(_) => ODD_TABLE_COST,
            None => ODD_TABLE_COST + ENDO_TABLE_COST,
        };
        if chain_cost <= table_cost + window.cost() {
            return Self::Chain(chain);
        }
        match basis {
            Some(basis) => Self::SingleWindow(basis, window),
            None => Self::JointWindow(window),
        }
    }

    fn mul(&self, point: G1Projective) -> G1Projective {
        match self {
            Self::Zero => G1Projective::zero(),
            Self::Chain(chain) => chain.mul(point),
            Self::SingleWindow(basis, scalar) => {
                let odd = NafTable::odd_multiples(basis.apply(point));
                scalar.evaluate(|sum, digit, _| JointScalar::add_digit(sum, &odd, digit))
            }
            Self::JointWindow(scalar) => scalar.mul(&NafTable::new(point)),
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
    // Jacobian addition with Z3 = Z1*Z2*H. Relative to the fork's add-2007-bl,
    // this scale removes three doublings from the X and Y formulas and one from Z.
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
    let pairs = {
        // Short chunks keep the last chunk on a slow core short; on an Apple
        // M4 Max with 16 Rayon threads, 64 chunks per thread measured best for
        // sparse scalars at 16,384 points.
        let units = 64 * rayon::current_num_threads();
        let chunk = v.len().div_ceil(units).max(8);
        v.par_chunks_mut(chunk).zip(addends.par_chunks(chunk))
    };
    #[cfg(not(feature = "parallel"))]
    let pairs = std::iter::once((v, addends));
    pairs.for_each(|(v, addends)| {
        for (v, addend) in v.iter_mut().zip(addends) {
            update(v, addend);
        }
    });
}

/// Adds `scalar * generators[i]` to each `v[i]`.
///
/// Returns [`Bls12381RoutineError::LengthMismatch`] and leaves `v` unchanged
/// when the slices have different lengths.
pub fn vector_add_scalar_mul_g1_online(
    v: &mut [G1Projective],
    generators: &[G1Projective],
    scalar: Fr,
) -> Result<(), Bls12381RoutineError> {
    check_lengths(v.len(), generators.len())?;
    if scalar == Fr::ONE {
        update_vectors(v, generators, |v, base| *v = add_projective(v, base));
        return Ok(());
    }
    let scalar = OnlineScalar::new(scalar);
    update_vectors(v, generators, |v, &base| {
        *v = add_projective(v, &scalar.mul(base));
    });
    Ok(())
}

/// Replaces each `v[i]` with `scalar * v[i] + gamma[i]`.
///
/// Returns [`Bls12381RoutineError::LengthMismatch`] and leaves `v` unchanged
/// when the slices have different lengths.
pub fn vector_scalar_mul_add_gamma_g1_online(
    v: &mut [G1Projective],
    scalar: Fr,
    gamma: &[G1Projective],
) -> Result<(), Bls12381RoutineError> {
    check_lengths(v.len(), gamma.len())?;
    if scalar == Fr::ONE {
        update_vectors(v, gamma, |v, gamma| *v = add_projective(v, gamma));
        return Ok(());
    }
    let scalar = OnlineScalar::new(scalar);
    update_vectors(v, gamma, |v, gamma| {
        *v = add_projective(&scalar.mul(*v), gamma);
    });
    Ok(())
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

/// Returns `base * scalars[i]` in input order.
///
/// When every scalar is equal, this computes one product and copies it. Otherwise
/// all scalars share one table built from `base`, chosen by the input length.
pub fn fixed_base_vector_msm_g1(base: &G1Projective, scalars: &[Fr]) -> Vec<G1Projective> {
    let Some((&first, rest)) = scalars.split_first() else {
        return Vec::new();
    };
    if rest.iter().all(|scalar| *scalar == first) {
        return vec![OnlineScalar::new(first).mul(*base); scalars.len()];
    }
    if scalars.len() < FIXED_MAGNITUDES {
        let table = NafTable::new(*base);
        return cfg_iter!(scalars)
            .map(|&scalar| JointScalar::new(g1_digits(scalar)).mul(&table))
            .collect();
    }
    let fixed = FixedBase::new(*base);
    cfg_iter!(scalars)
        .map(|&scalar| fixed.mul(scalar))
        .collect()
}
