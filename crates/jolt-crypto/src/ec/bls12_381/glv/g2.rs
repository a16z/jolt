use ark_bls12_381::{Fq, Fq2, Fr, G2Projective};
use ark_ec::AdditiveGroup;
use ark_ff::{Field, MontFp};
use ark_std::{cfg_iter, cfg_iter_mut, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::scalar::radix_digits;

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
    let mut y = point.y;
    let mut z = point.z;
    y.frobenius_map_in_place(1);
    z.frobenius_map_in_place(1);
    G2Projective::new_unchecked(
        Fq2::new(point.x.c1 * PSI_X_IMAG, point.x.c0 * PSI_X_IMAG),
        y * PSI_Y,
        z,
    )
}

fn psi_squared(point: &G2Projective) -> G2Projective {
    let x = Fq2::new(point.x.c0 * PSI_SQUARED_X, point.x.c1 * PSI_SQUARED_X);
    G2Projective::new_unchecked(x, -point.y, point.z)
}

struct JointScalar(Vec<u8>);

impl JointScalar {
    fn new(scalar: Fr) -> Self {
        let [a, b, c, d] = radix_digits(scalar);
        let bits = (a | b | c | d).bit_width();
        let masks = (0..bits).rev().map(|bit| {
            let mask = ((a >> bit) & 1)
                | (((b >> bit) & 1) << 1)
                | (((c >> bit) & 1) << 2)
                | (((d >> bit) & 1) << 3);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "mask contains only four bits"
            )]
            let mask = mask as u8;
            mask
        });
        Self(masks.collect())
    }

    fn mul(&self, point: &G2Projective) -> G2Projective {
        if self.0.is_empty() {
            return G2Projective::zero();
        }
        // psi acts by -RADIX. Negating the odd powers lets the table use
        // unsigned radix digits.
        let odd = -psi(point);
        let bases = [*point, odd, psi_squared(point), psi_squared(&odd)];
        let mut table = [G2Projective::zero(); 16];
        #[expect(
            clippy::indexing_slicing,
            reason = "each iteration writes the second half of a prefix of length 2 * span"
        )]
        for (bit, base) in bases.into_iter().enumerate() {
            let span = 1 << bit;
            table[span] = base;
            for index in 1..span {
                table[span + index] = table[index] + base;
            }
        }

        let mut sum = G2Projective::zero();
        for &mask in &self.0 {
            let _ = sum.double_in_place();
            #[expect(clippy::indexing_slicing, reason = "each mask contains four bits")]
            if mask != 0 {
                sum += table[usize::from(mask)];
            }
        }
        sum
    }
}

/// Returns `scalar * points[i]` in input order using the four Frobenius powers.
pub fn glv_four_scalar_mul_online(scalar: Fr, points: &[G2Projective]) -> Vec<G2Projective> {
    let scalar = JointScalar::new(scalar);
    cfg_iter!(points).map(|point| scalar.mul(point)).collect()
}

/// Adds `scalar * generators[i]` to each `v[i]`. The slices must have equal lengths.
pub fn vector_add_scalar_mul_g2_online(
    v: &mut [G2Projective],
    generators: &[G2Projective],
    scalar: Fr,
) {
    assert_eq!(v.len(), generators.len());
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(generators))
        .for_each(|(v, base)| {
            *v += scalar.mul(base);
        });
}

/// Replaces each `v[i]` with `scalar * v[i] + gamma[i]`. The slices must have equal lengths.
pub fn vector_scalar_mul_add_gamma_g2_online(
    v: &mut [G2Projective],
    scalar: Fr,
    gamma: &[G2Projective],
) {
    assert_eq!(v.len(), gamma.len());
    let scalar = JointScalar::new(scalar);
    cfg_iter_mut!(v)
        .zip(cfg_iter!(gamma))
        .for_each(|(v, &gamma)| {
            *v = scalar.mul(v) + gamma;
        });
}
