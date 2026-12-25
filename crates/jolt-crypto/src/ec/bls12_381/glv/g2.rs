use ark_bls12_381::{Fq, Fq2, Fr, G2Projective};
use ark_ec::{AdditiveGroup, PrimeGroup};
use ark_ff::{Field, MontFp};
use ark_std::{cfg_iter, cfg_iter_mut};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::scalar::radix_digits;
use crate::ec::bls12_381::{check_lengths, Bls12381RoutineError};

// For the twist factor xi = 1 + u, the projective multipliers are
// xi^((1-p)/3) and xi^((1-p)/2). Conjugate Z as well as X and Y.
const PSI_X_IMAG: Fq = MontFp!("4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437");
const PSI_Y: Fq2 = Fq2::new(
    MontFp!("2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530"),
    MontFp!("1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257"),
);

// PSI_X * conjugate(PSI_X) lies in Fq, and the corresponding Y multiplier is -1.
const PSI_SQUARED_X: Fq = MontFp!("4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436");

pub(super) fn psi(point: &G2Projective) -> G2Projective {
    let (y, z) = odd_frobenius_yz(point);
    G2Projective::new_unchecked(psi_x(point.x), y, z)
}

fn psi_x(x: Fq2) -> Fq2 {
    Fq2::new(x.c1 * PSI_X_IMAG, x.c0 * PSI_X_IMAG)
}

fn odd_frobenius_yz(point: &G2Projective) -> (Fq2, Fq2) {
    let mut y = point.y;
    let mut z = point.z;
    y.frobenius_map_in_place(1);
    z.frobenius_map_in_place(1);
    (y * PSI_Y, z)
}

fn neg_psi_cubed(x: Fq2, psi_y: Fq2, psi_z: Fq2) -> G2Projective {
    // The composed X multiplier is -u. Negating psi³ cancels the Y
    // negation from psi², so -psi³ has the same Y and Z as psi.
    G2Projective::new_unchecked(Fq2::new(-x.c1, -x.c0), psi_y, psi_z)
}

fn psi_squared(point: &G2Projective) -> G2Projective {
    let x = Fq2::new(point.x.c0 * PSI_SQUARED_X, point.x.c1 * PSI_SQUARED_X);
    G2Projective::new_unchecked(x, -point.y, point.z)
}

#[derive(Clone, Copy)]
enum Basis {
    Point = 1,
    NegPsi = 2,
    PsiSquared = 4,
    NegPsiCubed = 8,
}

impl Basis {
    fn apply(self, point: &G2Projective) -> G2Projective {
        // psi acts by -RADIX. Negating the odd powers lets us use unsigned digits.
        match self {
            Self::Point => *point,
            Self::NegPsi => -psi(point),
            Self::PsiSquared => psi_squared(point),
            Self::NegPsiCubed => {
                let (y, z) = odd_frobenius_yz(point);
                neg_psi_cubed(point.x, y, z)
            }
        }
    }
}

enum JointScalar {
    Zero,
    Single(Basis, u64),
    Joint(JointSchedule),
}

impl JointScalar {
    fn new(scalar: Fr) -> Self {
        match radix_digits(scalar) {
            [0, 0, 0, 0] => Self::Zero,
            [a, 0, 0, 0] => Self::Single(Basis::Point, a),
            [0, b, 0, 0] => Self::Single(Basis::NegPsi, b),
            [0, 0, c, 0] => Self::Single(Basis::PsiSquared, c),
            [0, 0, 0, d] => Self::Single(Basis::NegPsiCubed, d),
            digits => Self::Joint(JointSchedule::new(digits)),
        }
    }

    fn mul(&self, point: &G2Projective) -> G2Projective {
        match self {
            Self::Zero => G2Projective::ZERO,
            Self::Single(basis, 1) => basis.apply(point),
            Self::Single(basis, digit) => basis.apply(point).mul_bigint([*digit]),
            Self::Joint(schedule) => schedule.mul(point),
        }
    }
}

struct Combination {
    mask: u8,
    prefix: u8,
    remaining: u8,
}

struct JointSchedule {
    active: u8,
    masks: Vec<u8>,
    combinations: Vec<Combination>,
}

impl JointSchedule {
    fn new(digits: [u64; 4]) -> Self {
        let [a, b, c, d] = digits;
        let bits = (a | b | c | d).bit_width();
        let mut needed = 0u16;
        let masks = (0..bits)
            .rev()
            .map(|bit| {
                let mask = ((a >> bit) & 1)
                    | (((b >> bit) & 1) << 1)
                    | (((c >> bit) & 1) << 2)
                    | (((d >> bit) & 1) << 3);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "mask contains only four bits"
                )]
                let mask = mask as u8;
                needed |= 1 << mask;
                mask
            })
            .collect();

        let mut active = 0u8;
        let mut available = 0u16;
        for (bit, digit) in digits.into_iter().enumerate() {
            if digit != 0 {
                let mask = 1 << bit;
                active |= mask;
                available |= 1 << mask;
            }
        }

        // Reuse a previously built proper subset when possible. Only masks read by
        // the multiplication are materialized, plus their individual bases.
        let mut combinations = Vec::new();
        for mask in 1u8..16 {
            let entry = 1 << mask;
            if needed & entry == 0 || available & entry != 0 {
                continue;
            }
            let mut prefix = (mask - 1) & mask;
            while available & (1 << prefix) == 0 {
                prefix = (prefix - 1) & mask;
            }
            combinations.push(Combination {
                mask,
                prefix,
                remaining: mask ^ prefix,
            });
            available |= entry;
        }
        Self {
            active,
            masks,
            combinations,
        }
    }

    fn mul(&self, point: &G2Projective) -> G2Projective {
        let mut table = [G2Projective::ZERO; 16];
        #[expect(
            clippy::indexing_slicing,
            reason = "Basis discriminants are four-bit masks below the table length 16"
        )]
        if self.active & Basis::Point as u8 != 0 {
            table[Basis::Point as usize] = *point;
        }
        #[expect(
            clippy::indexing_slicing,
            reason = "Basis discriminants are four-bit masks below the table length 16"
        )]
        if self.active & Basis::PsiSquared as u8 != 0 {
            table[Basis::PsiSquared as usize] = psi_squared(point);
        }
        let neg_psi = self.active & Basis::NegPsi as u8 != 0;
        let neg_psi_cubed_active = self.active & Basis::NegPsiCubed as u8 != 0;
        if neg_psi || neg_psi_cubed_active {
            let (y, z) = odd_frobenius_yz(point);
            #[expect(
                clippy::indexing_slicing,
                reason = "Basis discriminants are four-bit masks below the table length 16"
            )]
            if neg_psi {
                table[Basis::NegPsi as usize] = G2Projective::new_unchecked(psi_x(point.x), -y, z);
            }
            #[expect(
                clippy::indexing_slicing,
                reason = "Basis discriminants are four-bit masks below the table length 16"
            )]
            if neg_psi_cubed_active {
                table[Basis::NegPsiCubed as usize] = neg_psi_cubed(point.x, y, z);
            }
        }
        #[expect(
            clippy::indexing_slicing,
            reason = "combination masks, prefixes and their isolated bits are four-bit masks below the table length 16"
        )]
        for combination in &self.combinations {
            let mut sum = table[usize::from(combination.prefix)];
            let mut remaining = combination.remaining;
            while remaining != 0 {
                let mask = remaining.isolate_lowest_one();
                sum += table[usize::from(mask)];
                remaining ^= mask;
            }
            table[usize::from(combination.mask)] = sum;
        }

        let mut sum = G2Projective::ZERO;
        for &mask in &self.masks {
            let _ = sum.double_in_place();
            #[expect(
                clippy::indexing_slicing,
                reason = "digit-column masks are four-bit masks below the table length 16"
            )]
            if mask != 0 {
                sum += table[usize::from(mask)];
            }
        }
        sum
    }
}

/// Returns `scalar * point` using the four Frobenius powers. `point` must lie in
/// the order-r subgroup, where psi acts as multiplication by -RADIX.
#[inline]
pub(crate) fn scalar_mul_g2(point: &G2Projective, scalar: Fr) -> G2Projective {
    JointScalar::new(scalar).mul(point)
}

/// Returns `scalar * points[i]` in input order using the four Frobenius powers.
pub fn glv_four_scalar_mul_online(scalar: Fr, points: &[G2Projective]) -> Vec<G2Projective> {
    let scalar = JointScalar::new(scalar);
    cfg_iter!(points).map(|point| scalar.mul(point)).collect()
}

/// Adds `scalar * generators[i]` to each `v[i]`.
///
/// Returns [`Bls12381RoutineError::LengthMismatch`] and leaves `v` unchanged
/// when the slices have different lengths.
pub fn vector_add_scalar_mul_g2_online(
    v: &mut [G2Projective],
    generators: &[G2Projective],
    scalar: Fr,
) -> Result<(), Bls12381RoutineError> {
    check_lengths(v.len(), generators.len())?;
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(generators))
        .for_each(|(v, base)| {
            *v += scalar.mul(base);
        });
    Ok(())
}

/// Replaces each `v[i]` with `scalar * v[i] + gamma[i]`.
///
/// Returns [`Bls12381RoutineError::LengthMismatch`] and leaves `v` unchanged
/// when the slices have different lengths.
pub fn vector_scalar_mul_add_gamma_g2_online(
    v: &mut [G2Projective],
    scalar: Fr,
    gamma: &[G2Projective],
) -> Result<(), Bls12381RoutineError> {
    check_lengths(v.len(), gamma.len())?;
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(gamma))
        .for_each(|(v, &gamma)| {
            *v = scalar.mul(v) + gamma;
        });
    Ok(())
}
