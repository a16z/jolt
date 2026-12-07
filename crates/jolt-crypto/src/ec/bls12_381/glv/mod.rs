//! Variable-time scalar multiplication for points in the prime-order subgroups.

mod g1;
mod g2;
mod scalar;

pub use super::Bls12381RoutineError;
pub use g1::{
    fixed_base_vector_msm_g1, vector_add_scalar_mul_g1_online,
    vector_scalar_mul_add_gamma_g1_online,
};
pub use g2::{
    glv_four_scalar_mul_online, vector_add_scalar_mul_g2_online,
    vector_scalar_mul_add_gamma_g2_online,
};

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
        assert_eq!(coefficients.len(), 1);
        assert_eq!(
            coefficients
                .first()
                .map(|beta| beta.square() + beta + Fq::ONE),
            Some(Fq::ZERO)
        );
        assert_eq!(lambda, -x2);
        assert_eq!(lambda.square() + lambda + Fr::ONE, Fr::ZERO);
        assert_eq!(
            G1Config::endomorphism(&p),
            p.into_affine().mul_bigint(lambda.into_bigint())
        );

        assert_eq!(G2Config::LAMBDA, x2.square());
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
