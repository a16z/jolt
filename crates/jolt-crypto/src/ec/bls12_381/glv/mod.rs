//! Variable-time scalar multiplication for points in the prime-order subgroups.

pub mod g1;
pub mod g2;
mod scalar;

pub use super::Bls12381RoutineError;
pub use g1::{vector_add_scalar_mul_g1_online, vector_scalar_mul_add_gamma_g1_online};
pub use g2::{
    glv_four_scalar_mul_online, vector_add_scalar_mul_g2_online,
    vector_scalar_mul_add_gamma_g2_online,
};

use ark_bls12_381::{Fr as ArkFr, G1Projective};
use jolt_field::Bls12381Fr;

use super::{Bls12381G1, Bls12381G2};

/// `v[i] += scalar * generators[i]`, using 2D GLV decomposition.
#[inline]
pub fn vector_add_scalar_mul_g1(
    v: &mut [Bls12381G1],
    generators: &[Bls12381G1],
    scalar: Bls12381Fr,
) {
    assert_eq!(v.len(), generators.len());
    let v_inner = Bls12381G1::as_inner_slice_mut(v);
    let gens_inner = Bls12381G1::as_inner_slice(generators);
    if let Err(err) = vector_add_scalar_mul_g1_online(v_inner, gens_inner, ArkFr::from(scalar)) {
        unreachable!("length equality was just asserted: {err}");
    }
}

/// `v[i] = scalar * v[i] + gamma[i]`, using 2D GLV decomposition.
#[inline]
pub fn vector_scalar_mul_add_gamma_g1(
    v: &mut [Bls12381G1],
    scalar: Bls12381Fr,
    gamma: &[Bls12381G1],
) {
    assert_eq!(v.len(), gamma.len());
    let v_inner = Bls12381G1::as_inner_slice_mut(v);
    let gamma_inner = Bls12381G1::as_inner_slice(gamma);
    if let Err(err) =
        vector_scalar_mul_add_gamma_g1_online(v_inner, ArkFr::from(scalar), gamma_inner)
    {
        unreachable!("length equality was just asserted: {err}");
    }
}

/// Fixed-base MSM: `[base * scalars[0], ..., base * scalars[n-1]]`, using 2D GLV.
#[inline]
pub fn fixed_base_vector_msm_g1(base: &Bls12381G1, scalars: &[Bls12381Fr]) -> Vec<Bls12381G1> {
    let ark_scalars: Vec<ArkFr> = scalars.iter().copied().map(ArkFr::from).collect();
    let inner: G1Projective = (*base).into();
    let results = g1::fixed_base_vector_msm_g1(&inner, &ark_scalars);
    results.into_iter().map(Bls12381G1::from).collect()
}

/// `v[i] += scalar * generators[i]`, using 4D GLS with Frobenius endomorphism.
#[inline]
pub fn vector_add_scalar_mul_g2(
    v: &mut [Bls12381G2],
    generators: &[Bls12381G2],
    scalar: Bls12381Fr,
) {
    assert_eq!(v.len(), generators.len());
    let v_inner = Bls12381G2::as_inner_slice_mut(v);
    let gens_inner = Bls12381G2::as_inner_slice(generators);
    if let Err(err) = vector_add_scalar_mul_g2_online(v_inner, gens_inner, ArkFr::from(scalar)) {
        unreachable!("length equality was just asserted: {err}");
    }
}

/// `v[i] = scalar * v[i] + gamma[i]`, using 4D GLS with Frobenius endomorphism.
#[inline]
pub fn vector_scalar_mul_add_gamma_g2(
    v: &mut [Bls12381G2],
    scalar: Bls12381Fr,
    gamma: &[Bls12381G2],
) {
    assert_eq!(v.len(), gamma.len());
    let v_inner = Bls12381G2::as_inner_slice_mut(v);
    let gamma_inner = Bls12381G2::as_inner_slice(gamma);
    if let Err(err) =
        vector_scalar_mul_add_gamma_g2_online(v_inner, ArkFr::from(scalar), gamma_inner)
    {
        unreachable!("length equality was just asserted: {err}");
    }
}

/// Scalar multiplication of multiple G2 points by a single scalar, using 4D GLS.
#[inline]
pub fn glv_four_scalar_mul(scalar: Bls12381Fr, points: &[Bls12381G2]) -> Vec<Bls12381G2> {
    let points_inner = Bls12381G2::as_inner_slice(points);
    let results = glv_four_scalar_mul_online(ArkFr::from(scalar), points_inner);
    results.into_iter().map(Bls12381G2::from).collect()
}

#[cfg(test)]
mod tests {
    use ark_bls12_381::g1::Config as G1Config;
    use ark_bls12_381::g2::Config as G2Config;
    use ark_bls12_381::{Fq, Fr, G1Projective, G2Projective};
    use ark_ec::{scalar_mul::glv::GLVConfig, AdditiveGroup, AffineRepr, CurveGroup, PrimeGroup};
    use ark_ff::{BigInteger, Field, PrimeField, UniformRand};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use super::g2::psi;
    use super::scalar::{g1_digits, radix_digits, RADIX};

    #[test]
    fn endomorphism_eigenvalues() {
        let x = -Fr::from(RADIX);
        let x2 = x.square();
        assert_eq!(Fr::from_le_bytes_mod_order(&Fq::MODULUS.to_bytes_le()), x);
        assert_eq!(x2.square() - x2 + Fr::ONE, Fr::ZERO);

        let p = G1Projective::generator();
        let lambda = G1Config::LAMBDA;
        let coefficients = G1Config::ENDO_COEFFS;
        assert_eq!(
            coefficients
                .first()
                .map(|beta| beta.square() + beta + Fq::ONE),
            Some(Fq::ZERO)
        );
        assert_eq!(lambda, -x2);
        assert_eq!(
            G1Config::endomorphism(&p),
            p.into_affine().mul_bigint(lambda.into_bigint())
        );

        for q in [
            G2Projective::generator(),
            G2Projective::generator().double(),
        ] {
            let psi_q = psi(&q);
            assert_eq!(psi_q, -(q.into_affine().mul_bigint([RADIX])));
            assert_eq!(psi(&psi(&psi(&psi_q))), G2Config::endomorphism(&q));
        }
    }

    #[test]
    fn decompositions_reconstruct_with_bounded_digits() {
        let mut rng = ChaCha20Rng::seed_from_u64(384);
        let mut power = Fr::ONE;
        let powers = (0..Fr::MODULUS_BIT_SIZE).map(|_| {
            let scalar = power;
            let _ = power.double_in_place();
            scalar
        });
        let x = -Fr::from(RADIX);
        let bound = u128::from(RADIX).pow(2);
        for scalar in [Fr::ZERO, -Fr::ONE]
            .into_iter()
            .chain(powers)
            .chain((0..1024).map(|_| Fr::rand(&mut rng)))
        {
            let [a, b] = g1_digits(scalar);
            assert!(a < bound && b < bound);
            assert_eq!(Fr::from(a) - Fr::from(b) * G1Config::LAMBDA, scalar);
            let [a, b, c, d] = radix_digits(scalar);
            assert!([a, b, c, d].into_iter().all(|digit| digit < RADIX));
            assert_eq!(
                Fr::from(a) - x * (Fr::from(b) - x * (Fr::from(c) - x * Fr::from(d))),
                scalar
            );
        }
    }
}
