//! Jolt-optimized [`DoryRoutines`](dory::primitives::arithmetic::DoryRoutines)
//! plugged into `dory::prove`/`dory::verify`.
//!
//! As of dory-pcs 0.4.1 the stock routines batch-normalize MSM bases and
//! parallelize the vector ops behind the `parallel` feature (upstreamed from
//! here in a16z/dory#27), so `msm` and `fold_field_vectors` just delegate —
//! those wrappers only contribute the `JoltG1Routines::msm`/
//! `JoltG2Routines::msm` span labels the profiling telemetry grammar
//! addresses. The remaining overrides are Jolt's GLV kernels (2D
//! decomposition for G1, 4D Frobenius for G2): `jolt-optimizations` on BN254
//! and `jolt_crypto::ec::bls12_381::glv` on BLS12-381. They replace the stock
//! full-width scalar multiplications per element; on BN254, G2's fixed-base
//! routine also builds one Shamir table for its base and shares it across
//! the scalars. Group results are exact, so proofs are byte-identical to the
//! stock routines'.
//!
//! The `DoryRoutines` impls for each curve live in `crate::curve`, next to
//! the layout assertions their slice casts rely on.

use std::marker::PhantomData;

pub struct JoltG1Routines<C>(PhantomData<fn() -> C>);

pub struct JoltG2Routines<C>(PhantomData<fn() -> C>);

#[cfg(test)]
mod tests {
    #![expect(clippy::indexing_slicing, reason = "tests index fixture data")]

    use dory::primitives::arithmetic::{DoryRoutines, Field as DoryField, Group};

    use crate::curve::DoryCurve;

    fn random_fr<C: DoryCurve>() -> C::ArkFr {
        <C::ArkFr as DoryField>::random()
    }

    fn g1_routines_match_stock<C: DoryCurve, Stock: DoryRoutines<C::ArkG1>>() {
        type Jolt<C> = <C as DoryCurve>::G1Routines;
        let mut bases: Vec<C::ArkG1> = (0..33).map(|_| C::ArkG1::random()).collect();
        let mut scalars: Vec<C::ArkFr> = (0..33).map(|_| random_fr::<C>()).collect();
        let scalar = random_fr::<C>();
        // Identity points and zero scalars exercise the GLV decomposition
        // and batch-normalization edge cases the random fixtures miss.
        bases[5] = C::ArkG1::identity();
        scalars[9] = <C::ArkFr as DoryField>::zero();

        assert_eq!(
            Jolt::<C>::msm(&bases, &scalars),
            Stock::msm(&bases, &scalars)
        );
        assert_eq!(
            Jolt::<C>::fixed_base_vector_scalar_mul(&bases[0], &scalars),
            Stock::fixed_base_vector_scalar_mul(&bases[0], &scalars)
        );
        assert_eq!(
            Jolt::<C>::fixed_base_vector_scalar_mul(&C::ArkG1::identity(), &scalars),
            Stock::fixed_base_vector_scalar_mul(&C::ArkG1::identity(), &scalars)
        );

        let mut vs_jolt: Vec<C::ArkG1> = (0..33).map(|_| C::ArkG1::random()).collect();
        vs_jolt[3] = C::ArkG1::identity();
        let mut vs_stock = vs_jolt.clone();
        Jolt::<C>::fixed_scalar_mul_bases_then_add(&bases, &mut vs_jolt, &scalar);
        Stock::fixed_scalar_mul_bases_then_add(&bases, &mut vs_stock, &scalar);
        assert_eq!(vs_jolt, vs_stock);

        Jolt::<C>::fixed_scalar_mul_vs_then_add(&mut vs_jolt, &bases, &scalar);
        Stock::fixed_scalar_mul_vs_then_add(&mut vs_stock, &bases, &scalar);
        assert_eq!(vs_jolt, vs_stock);

        let right: Vec<C::ArkFr> = (0..33).map(|_| random_fr::<C>()).collect();
        let mut left_jolt: Vec<C::ArkFr> = (0..33).map(|_| random_fr::<C>()).collect();
        let mut left_stock = left_jolt.clone();
        Jolt::<C>::fold_field_vectors(&mut left_jolt, &right, &scalar);
        Stock::fold_field_vectors(&mut left_stock, &right, &scalar);
        assert_eq!(left_jolt, left_stock);
    }

    fn g2_routines_match_stock<C: DoryCurve, Stock: DoryRoutines<C::ArkG2>>() {
        type Jolt<C> = <C as DoryCurve>::G2Routines;
        let mut bases: Vec<C::ArkG2> = (0..17).map(|_| C::ArkG2::random()).collect();
        let mut scalars: Vec<C::ArkFr> = (0..17).map(|_| random_fr::<C>()).collect();
        let scalar = random_fr::<C>();
        bases[5] = C::ArkG2::identity();
        scalars[9] = <C::ArkFr as DoryField>::zero();

        assert_eq!(
            Jolt::<C>::msm(&bases, &scalars),
            Stock::msm(&bases, &scalars)
        );
        assert_eq!(
            Jolt::<C>::fixed_base_vector_scalar_mul(&bases[0], &scalars),
            Stock::fixed_base_vector_scalar_mul(&bases[0], &scalars)
        );
        assert_eq!(
            Jolt::<C>::fixed_base_vector_scalar_mul(&C::ArkG2::identity(), &scalars),
            Stock::fixed_base_vector_scalar_mul(&C::ArkG2::identity(), &scalars)
        );

        let mut vs_jolt: Vec<C::ArkG2> = (0..17).map(|_| C::ArkG2::random()).collect();
        vs_jolt[3] = C::ArkG2::identity();
        let mut vs_stock = vs_jolt.clone();
        Jolt::<C>::fixed_scalar_mul_bases_then_add(&bases, &mut vs_jolt, &scalar);
        Stock::fixed_scalar_mul_bases_then_add(&bases, &mut vs_stock, &scalar);
        assert_eq!(vs_jolt, vs_stock);

        Jolt::<C>::fixed_scalar_mul_vs_then_add(&mut vs_jolt, &bases, &scalar);
        Stock::fixed_scalar_mul_vs_then_add(&mut vs_stock, &bases, &scalar);
        assert_eq!(vs_jolt, vs_stock);
    }

    #[cfg(feature = "bn254")]
    #[test]
    fn bn254_routines_match_stock() {
        use dory::backends::arkworks::{G1Routines, G2Routines};
        use jolt_crypto::Bn254;
        g1_routines_match_stock::<Bn254, G1Routines>();
        g2_routines_match_stock::<Bn254, G2Routines>();
    }

    #[cfg(feature = "bls12-381")]
    #[test]
    fn bls12_381_routines_match_stock() {
        use dory::backends::arkworks::bls12_381::{G1Routines, G2Routines};
        use jolt_crypto::Bls12381;
        g1_routines_match_stock::<Bls12381, G1Routines>();
        g2_routines_match_stock::<Bls12381, G2Routines>();
    }
}
