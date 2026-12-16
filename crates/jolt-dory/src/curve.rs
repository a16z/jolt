//! Per-curve parameters of the Dory scheme.
//!
//! [`DoryCurve`] ties a Jolt pairing group (`jolt_crypto::Bn254`,
//! `jolt_crypto::Bls12381`) to dory-pcs's arkworks types for the same curve
//! and to the Jolt kernels the scheme uses on it. The scheme, commitment,
//! hint, proof, setup, streaming and transcript code is generic over it.

use std::fmt::Debug;
use std::ops::Deref;

use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use dory::primitives::arithmetic::{
    DoryRoutines, Field as DoryField, Group as DoryGroup, PairingCurve,
};
use dory::proof::DoryProof as DoryPcsProof;
use dory::setup::{ProverSetup, VerifierSetup};
use jolt_crypto::PairingGroup;
use jolt_transcript::ChallengeCodec;

mod sealed {
    use std::io::Read;

    use ark_serialize::SerializationError;

    use super::{ArkProof, DoryCurve};

    /// Token required to call [`Sealed::load_or_generate_setup`], ensuring only
    /// `DorySchemeOf::setup_prover` (which holds the URS lock) invokes it.
    pub struct Private;

    /// Crate-private half of [`DoryCurve`]: the setup loader, which bypasses
    /// `DorySchemeOf::setup_prover`'s URS lock, and the conversion and serde
    /// helpers the scheme uses internally.
    pub trait Sealed {
        /// Loads the prover setup for `max_log_n` from dory-pcs's per-curve
        /// disk cache, generating and saving it when absent. On `wasm32`,
        /// generates it.
        fn load_or_generate_setup(max_log_n: usize, _: Private) -> Self::ArkProverSetup
        where
            Self: DoryCurve;

        fn fr_to_ark(f: &Self::ScalarField) -> Self::ArkFr
        where
            Self: DoryCurve;
        fn ark_to_fr(f: &Self::ArkFr) -> Self::ScalarField
        where
            Self: DoryCurve;
        fn gt_to_ark(gt: &Self::GT) -> Self::ArkGT
        where
            Self: DoryCurve;
        fn ark_to_gt(gt: &Self::ArkGT) -> Self::GT
        where
            Self: DoryCurve;
        fn ark_to_g1(g: Self::ArkG1) -> Self::G1
        where
            Self: DoryCurve;
        fn g1_vec_to_ark(v: Vec<Self::G1>) -> Vec<Self::ArkG1>
        where
            Self: DoryCurve;
        fn ark_to_g1_vec(v: Vec<Self::ArkG1>) -> Vec<Self::G1>
        where
            Self: DoryCurve;
        fn ark_g1_to_projective(g: &Self::ArkG1) -> Self::G1Projective
        where
            Self: DoryCurve;
        fn ark_g1_from_projective(g: Self::G1Projective) -> Self::ArkG1
        where
            Self: DoryCurve;

        /// Sums `bases` over each index set with batched affine additions.
        /// Every index must be below `bases.len()`.
        fn batch_g1_additions_multi_affine(
            bases: &[Self::G1Affine],
            indices_sets: &[Vec<usize>],
        ) -> Vec<Self::G1Affine>
        where
            Self: DoryCurve;

        fn serialize_proof(proof: &ArkProof<Self>) -> Result<Vec<u8>, SerializationError>
        where
            Self: DoryCurve;
        fn deserialize_proof<R: Read>(reader: R) -> Result<ArkProof<Self>, SerializationError>
        where
            Self: DoryCurve;
    }
}

pub(crate) use sealed::{Private, Sealed};

/// dory-pcs's proof type over `C`'s arkworks groups.
pub type ArkProof<C> =
    DoryPcsProof<<C as DoryCurve>::ArkG1, <C as DoryCurve>::ArkG2, <C as DoryCurve>::ArkGT>;

/// A pairing curve the Dory scheme is instantiated over.
///
/// Sealed: implemented for `jolt_crypto::Bn254` (feature `bn254`) and
/// `jolt_crypto::Bls12381` (feature `bls12-381`). Every conversion between
/// the Jolt and dory-pcs wrappers is exact, since both wrap the same arkworks
/// value. Its scalars are drawable from a Jolt transcript.
pub trait DoryCurve: PairingGroup<ScalarField: ChallengeCodec> + Default + Sealed {
    /// dory-pcs's scalar wrapper.
    type ArkFr: DoryField + Debug;
    /// dory-pcs's G1 wrapper.
    type ArkG1: DoryGroup<Scalar = Self::ArkFr>
        + Debug
        + Default
        + CanonicalSerialize
        + CanonicalDeserialize;
    /// dory-pcs's G2 wrapper.
    type ArkG2: DoryGroup<Scalar = Self::ArkFr> + Debug + Default + CanonicalSerialize;
    /// dory-pcs's target-group wrapper.
    type ArkGT: DoryGroup<Scalar = Self::ArkFr>
        + Debug
        + Default
        + CanonicalSerialize
        + CanonicalDeserialize;
    /// dory-pcs's pairing curve marker.
    type Engine: PairingCurve<G1 = Self::ArkG1, G2 = Self::ArkG2, GT = Self::ArkGT>
        + Send
        + Sync
        + 'static;
    /// The G1 routines `dory::prove`/`dory::verify` run with.
    type G1Routines: DoryRoutines<Self::ArkG1>;
    /// The G2 routines `dory::prove`/`dory::verify` run with.
    type G2Routines: DoryRoutines<Self::ArkG2>;
    /// dory-pcs's arkworks prover setup.
    type ArkProverSetup: Clone
        + Debug
        + Send
        + Sync
        + Deref<Target = ProverSetup<Self::Engine>>
        + CanonicalSerialize
        + CanonicalDeserialize;
    /// dory-pcs's arkworks verifier setup.
    type ArkVerifierSetup: Clone
        + Debug
        + Send
        + Sync
        + Deref<Target = VerifierSetup<Self::Engine>>
        + From<VerifierSetup<Self::Engine>>
        + CanonicalSerialize
        + CanonicalDeserialize;
    /// The arkworks projective G1 point both G1 wrappers hold.
    type G1Projective: CurveGroup<Affine = Self::G1Affine>
        + VariableBaseMSM<MulBase = Self::G1Affine>;
    /// The arkworks affine G1 point.
    type G1Affine: Copy + Send + Sync;

    /// The Dory scheme's
    /// [`INSTANCE_TAG`](jolt_openings::VerifierCommitmentScheme::INSTANCE_TAG)
    /// over this curve. Empty for BN254: a tag there would change every
    /// existing BN254 digest.
    const INSTANCE_TAG: &'static [u8];
    /// Byte-size cap on a serialized proof, checked before any parsing. Each
    /// implementation asserts at compile time that it covers the largest
    /// proof [`max_proof_bytes`] allows.
    const MAX_SERIALIZED_PROOF_BYTES: usize;
    /// Compressed encoding widths, checked against arkworks by a unit test.
    const FR_BYTES: usize;
    const G1_BYTES: usize;
    const G2_BYTES: usize;
    const GT_BYTES: usize;
}

/// Size of the largest proof with `rounds` reduce rounds, from the
/// compressed widths of a scalar, G1, G2 and GT element: the VMV message,
/// the `u32` round count, six GT, three G1 and three G2 elements per round,
/// both the transparent final message and every ZK field with their
/// `Option` tags, and `nu`/`sigma` as `u32`.
pub const fn max_proof_bytes(rounds: usize, fr: usize, g1: usize, g2: usize, gt: usize) -> usize {
    let vmv = 2 * gt + g1;
    let per_round = 6 * gt + 3 * g1 + 3 * g2;
    let final_message = 1 + g1 + g2;
    let e2 = 1 + g2;
    let y_com = 1 + g1;
    let sigma1 = 1 + g2 + g1 + 3 * fr;
    let sigma2 = 1 + gt + 2 * fr;
    let scalar_product = 1 + 4 * gt + g1 + g2 + 3 * fr;
    vmv + 4 + rounds * per_round + final_message + 8 + e2 + y_com + sigma1 + sigma2 + scalar_product
}

/// Implements [`DoryCurve`] and the Jolt G1/G2 routines for one curve.
///
/// Invoked inside a module that imports, under these names: `Curve` (the
/// Jolt pairing group), `JoltFr`, `JoltG1`, `JoltGT`, `ArkworksFr`,
/// `G1Projective`, `G1Affine`, `G2Projective`, `Fq12`, `PairingOutput`,
/// dory-pcs's `ArkFr`, `ArkG1`, `ArkG2`, `ArkGT`, `Engine`, `G1Routines`,
/// `G2Routines`, `ArkworksProverSetup`, `ArkworksVerifierSetup`,
/// `ArkDoryProof`, the GLV kernel modules `glv_g1` and `glv_g2`, and
/// `batch_g1_additions_multi_affine`.
macro_rules! impl_dory_curve {
    (
        instance_tag: $instance_tag:expr,
        max_serialized_proof_bytes: $max_bytes:expr,
        fr_bytes: $fr_bytes:expr,
        g1_bytes: $g1_bytes:expr,
        g2_bytes: $g2_bytes:expr,
        gt_bytes: $gt_bytes:expr $(,)?
    ) => {
        use std::io::Read;

        use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, SerializationError};
        use dory::primitives::arithmetic::DoryRoutines;

        use crate::curve::{max_proof_bytes, DoryCurve, Private, Sealed};
        use crate::routines::{JoltG1Routines, JoltG2Routines};
        use crate::types::MAX_SERIALIZED_PROOF_ROUNDS;

        // The conversions below that reinterpret memory rely on the Jolt and
        // dory-pcs wrappers both being `#[repr(transparent)]` over the same
        // arkworks value (jolt-crypto's `impl_jolt_group_wrapper!` and
        // `impl_jolt_gt_wrapper!`, dory-pcs's `ark_group.rs`). These asserts
        // check the size and alignment half of that at compile time.
        const _: () = {
            use std::mem::{align_of, size_of};
            assert!(size_of::<JoltGT>() == size_of::<ArkGT>());
            assert!(align_of::<JoltGT>() == align_of::<ArkGT>());
            assert!(size_of::<ArkFr>() == size_of::<ArkworksFr>());
            assert!(align_of::<ArkFr>() == align_of::<ArkworksFr>());
            assert!(size_of::<ArkG1>() == size_of::<G1Projective>());
            assert!(align_of::<ArkG1>() == align_of::<G1Projective>());
            assert!(size_of::<ArkG2>() == size_of::<G2Projective>());
            assert!(align_of::<ArkG2>() == align_of::<G2Projective>());
            assert!(
                max_proof_bytes(
                    MAX_SERIALIZED_PROOF_ROUNDS,
                    $fr_bytes,
                    $g1_bytes,
                    $g2_bytes,
                    $gt_bytes
                ) <= $max_bytes
            );
        };

        impl DoryCurve for Curve {
            type ArkFr = ArkFr;
            type ArkG1 = ArkG1;
            type ArkG2 = ArkG2;
            type ArkGT = ArkGT;
            type Engine = Engine;
            type G1Routines = JoltG1Routines<Curve>;
            type G2Routines = JoltG2Routines<Curve>;
            type ArkProverSetup = ArkworksProverSetup;
            type ArkVerifierSetup = ArkworksVerifierSetup;
            type G1Projective = G1Projective;
            type G1Affine = G1Affine;

            const INSTANCE_TAG: &'static [u8] = $instance_tag;
            const MAX_SERIALIZED_PROOF_BYTES: usize = $max_bytes;
            const FR_BYTES: usize = $fr_bytes;
            const G1_BYTES: usize = $g1_bytes;
            const G2_BYTES: usize = $g2_bytes;
            const GT_BYTES: usize = $gt_bytes;
        }

        impl Sealed for Curve {
            fn load_or_generate_setup(max_log_n: usize, _: Private) -> ArkworksProverSetup {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    ArkworksProverSetup::new_from_urs(max_log_n)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    ArkworksProverSetup::new(max_log_n)
                }
            }

            #[inline]
            fn fr_to_ark(f: &JoltFr) -> ArkFr {
                ArkFr(ArkworksFr::from(*f))
            }

            #[inline]
            fn ark_to_fr(f: &ArkFr) -> JoltFr {
                JoltFr::from(f.0)
            }

            #[inline]
            fn gt_to_ark(gt: &JoltGT) -> ArkGT {
                ArkGT(PairingOutput(Fq12::from(*gt)))
            }

            #[inline]
            fn ark_to_gt(gt: &ArkGT) -> JoltGT {
                // SAFETY: JoltGT and ArkGT are both repr(transparent) over the
                // curve's Fq12 (size and alignment asserted above). The Jolt
                // wrapper offers no public constructor from Fq12, so the value
                // is reinterpreted rather than rebuilt.
                unsafe { std::mem::transmute_copy(gt) }
            }

            #[inline]
            fn ark_to_g1(g: ArkG1) -> JoltG1 {
                JoltG1::from(g.0)
            }

            #[inline]
            fn g1_vec_to_ark(v: Vec<JoltG1>) -> Vec<ArkG1> {
                // Same layout on both sides, so this collects in place.
                v.into_iter().map(|g| ArkG1(g.into())).collect()
            }

            #[inline]
            fn ark_to_g1_vec(v: Vec<ArkG1>) -> Vec<JoltG1> {
                v.into_iter().map(|g| JoltG1::from(g.0)).collect()
            }

            #[inline]
            fn ark_g1_to_projective(g: &ArkG1) -> G1Projective {
                g.0
            }

            #[inline]
            fn ark_g1_from_projective(g: G1Projective) -> ArkG1 {
                ArkG1(g)
            }

            #[inline]
            fn batch_g1_additions_multi_affine(
                bases: &[G1Affine],
                indices_sets: &[Vec<usize>],
            ) -> Vec<G1Affine> {
                batch_g1_additions_multi_affine(bases, indices_sets)
            }

            fn serialize_proof(proof: &ArkDoryProof) -> Result<Vec<u8>, SerializationError> {
                let mut buf = Vec::with_capacity(proof.compressed_size());
                proof.serialize_compressed(&mut buf)?;
                Ok(buf)
            }

            fn deserialize_proof<R: Read>(reader: R) -> Result<ArkDoryProof, SerializationError> {
                ArkDoryProof::deserialize_compressed(reader)
            }
        }

        #[inline]
        fn fr_slice(scalars: &[ArkFr]) -> &[ArkworksFr] {
            // SAFETY: ArkFr is repr(transparent) over the arkworks scalar
            // (size and alignment asserted above).
            unsafe {
                std::slice::from_raw_parts(scalars.as_ptr().cast::<ArkworksFr>(), scalars.len())
            }
        }

        #[inline]
        fn g1_slice(points: &[ArkG1]) -> &[G1Projective] {
            // SAFETY: ArkG1 is repr(transparent) over G1Projective (size and
            // alignment asserted above).
            unsafe {
                std::slice::from_raw_parts(points.as_ptr().cast::<G1Projective>(), points.len())
            }
        }

        #[inline]
        fn g1_slice_mut(points: &mut [ArkG1]) -> &mut [G1Projective] {
            // SAFETY: as in `g1_slice`; the exclusive borrow carries over.
            unsafe {
                std::slice::from_raw_parts_mut(
                    points.as_mut_ptr().cast::<G1Projective>(),
                    points.len(),
                )
            }
        }

        #[inline]
        fn g2_slice(points: &[ArkG2]) -> &[G2Projective] {
            // SAFETY: ArkG2 is repr(transparent) over G2Projective (size and
            // alignment asserted above).
            unsafe {
                std::slice::from_raw_parts(points.as_ptr().cast::<G2Projective>(), points.len())
            }
        }

        #[inline]
        fn g2_slice_mut(points: &mut [ArkG2]) -> &mut [G2Projective] {
            // SAFETY: as in `g2_slice`; the exclusive borrow carries over.
            unsafe {
                std::slice::from_raw_parts_mut(
                    points.as_mut_ptr().cast::<G2Projective>(),
                    points.len(),
                )
            }
        }

        impl DoryRoutines<ArkG1> for JoltG1Routines<Curve> {
            #[tracing::instrument(skip_all, name = "JoltG1Routines::msm", fields(len = bases.len()))]
            fn msm(bases: &[ArkG1], scalars: &[ArkFr]) -> ArkG1 {
                G1Routines::msm(bases, scalars)
            }

            fn fixed_base_vector_scalar_mul(base: &ArkG1, scalars: &[ArkFr]) -> Vec<ArkG1> {
                if scalars.is_empty() {
                    return vec![];
                }
                glv_g1::fixed_base_vector_msm_g1(&base.0, fr_slice(scalars))
                    .into_iter()
                    .map(ArkG1)
                    .collect()
            }

            fn fixed_scalar_mul_bases_then_add(bases: &[ArkG1], vs: &mut [ArkG1], scalar: &ArkFr) {
                assert_eq!(bases.len(), vs.len(), "lengths must match");
                glv_g1::vector_add_scalar_mul_g1_online(
                    g1_slice_mut(vs),
                    g1_slice(bases),
                    scalar.0,
                );
            }

            fn fixed_scalar_mul_vs_then_add(vs: &mut [ArkG1], addends: &[ArkG1], scalar: &ArkFr) {
                assert_eq!(vs.len(), addends.len(), "lengths must match");
                glv_g1::vector_scalar_mul_add_gamma_g1_online(
                    g1_slice_mut(vs),
                    scalar.0,
                    g1_slice(addends),
                );
            }

            fn fold_field_vectors(left: &mut [ArkFr], right: &[ArkFr], scalar: &ArkFr) {
                <G1Routines as DoryRoutines<ArkG1>>::fold_field_vectors(left, right, scalar);
            }
        }

        impl DoryRoutines<ArkG2> for JoltG2Routines<Curve> {
            #[tracing::instrument(skip_all, name = "JoltG2Routines::msm", fields(len = bases.len()))]
            fn msm(bases: &[ArkG2], scalars: &[ArkFr]) -> ArkG2 {
                G2Routines::msm(bases, scalars)
            }

            fn fixed_base_vector_scalar_mul(base: &ArkG2, scalars: &[ArkFr]) -> Vec<ArkG2> {
                if scalars.is_empty() {
                    return vec![];
                }
                glv_g2::fixed_base_vector_msm_g2(&base.0, fr_slice(scalars))
                    .into_iter()
                    .map(ArkG2)
                    .collect()
            }

            fn fixed_scalar_mul_bases_then_add(bases: &[ArkG2], vs: &mut [ArkG2], scalar: &ArkFr) {
                assert_eq!(bases.len(), vs.len(), "lengths must match");
                glv_g2::vector_add_scalar_mul_g2_online(
                    g2_slice_mut(vs),
                    g2_slice(bases),
                    scalar.0,
                );
            }

            fn fixed_scalar_mul_vs_then_add(vs: &mut [ArkG2], addends: &[ArkG2], scalar: &ArkFr) {
                assert_eq!(vs.len(), addends.len(), "lengths must match");
                glv_g2::vector_scalar_mul_add_gamma_g2_online(
                    g2_slice_mut(vs),
                    scalar.0,
                    g2_slice(addends),
                );
            }

            fn fold_field_vectors(left: &mut [ArkFr], right: &[ArkFr], scalar: &ArkFr) {
                <G2Routines as DoryRoutines<ArkG2>>::fold_field_vectors(left, right, scalar);
            }
        }
    };
}

#[cfg(feature = "bn254")]
mod bn254 {
    use ark_bn254::{Fq12, Fr as ArkworksFr, G1Affine, G1Projective, G2Projective};
    use ark_ec::pairing::PairingOutput;
    use dory::backends::arkworks::{
        ArkDoryProof, ArkFr, ArkG1, ArkG2, ArkGT, ArkworksProverSetup, ArkworksVerifierSetup,
        G1Routines, G2Routines, BN254 as Engine,
    };
    use jolt_crypto::ec::bn254::batch_addition::batch_g1_additions_multi_affine;
    use jolt_crypto::{Bn254 as Curve, Bn254G1 as JoltG1, Bn254GT as JoltGT};
    use jolt_field::Fr as JoltFr;
    use jolt_optimizations as glv_g1;

    mod glv_g2 {
        use ark_bn254::{Fr, G2Projective};
        use jolt_optimizations::{glv_four_precompute, glv_four_scalar_mul};
        #[cfg(feature = "parallel")]
        use rayon::prelude::*;

        pub(super) use jolt_optimizations::{
            vector_add_scalar_mul_g2_online, vector_scalar_mul_add_gamma_g2_online,
        };

        /// Builds one Shamir table for `base` and shares it across the
        /// scalars, where the online kernel would run a full 4D GLV
        /// multiplication per scalar.
        pub(super) fn fixed_base_vector_msm_g2(
            base: &G2Projective,
            scalars: &[Fr],
        ) -> Vec<G2Projective> {
            let table = glv_four_precompute(&[*base]);
            #[cfg(feature = "parallel")]
            let scalars_iter = scalars.par_iter();
            #[cfg(not(feature = "parallel"))]
            let scalars_iter = scalars.iter();
            scalars_iter
                .map(|scalar| {
                    #[expect(
                        clippy::indexing_slicing,
                        reason = "glv_four_scalar_mul returns one point per precomputed base and the table holds exactly one base"
                    )]
                    glv_four_scalar_mul(&table, *scalar)[0]
                })
                .collect()
        }
    }

    impl_dory_curve!(
        instance_tag: b"",
        max_serialized_proof_bytes: 512 * 1024,
        fr_bytes: 32,
        g1_bytes: 32,
        g2_bytes: 64,
        gt_bytes: 384,
    );
}

#[cfg(feature = "bls12-381")]
mod bls12_381 {
    use ark_bls12_381::{Fq12, Fr as ArkworksFr, G1Affine, G1Projective, G2Projective};
    use ark_ec::pairing::PairingOutput;
    use dory::backends::arkworks::bls12_381::{
        ArkDoryProof, ArkFr, ArkG1, ArkG2, ArkGT, ArkworksProverSetup, ArkworksVerifierSetup,
        G1Routines, G2Routines, BLS12_381 as Engine,
    };
    use jolt_crypto::ec::bls12_381::batch_addition;
    use jolt_crypto::{Bls12381 as Curve, Bls12381G1 as JoltG1, Bls12381GT as JoltGT};
    use jolt_field::Bls12381Fr as JoltFr;

    // jolt-crypto's BLS12-381 vector updates and batch addition return
    // `Result`s for mismatched lengths and out-of-range indices. These
    // adapters give them BN254's infallible signatures so `impl_dory_curve!`
    // stays uniform. Their callers rule out both errors first: the
    // `DoryRoutines` impls assert equal lengths, and `streaming.rs` only
    // collects column indices below the base-prefix length.
    fn batch_g1_additions_multi_affine(
        bases: &[G1Affine],
        indices_sets: &[Vec<usize>],
    ) -> Vec<G1Affine> {
        match batch_addition::batch_g1_additions_multi_affine(bases, indices_sets) {
            Ok(sums) => sums,
            Err(err) => unreachable!("precondition checked by caller: {err}"),
        }
    }

    mod glv_g1 {
        use ark_bls12_381::{Fr, G1Projective};
        use jolt_crypto::ec::bls12_381::glv::g1;

        pub(super) use g1::fixed_base_vector_msm_g1;

        pub(super) fn vector_add_scalar_mul_g1_online(
            v: &mut [G1Projective],
            generators: &[G1Projective],
            scalar: Fr,
        ) {
            if let Err(err) = g1::vector_add_scalar_mul_g1_online(v, generators, scalar) {
                unreachable!("precondition checked by caller: {err}");
            }
        }

        pub(super) fn vector_scalar_mul_add_gamma_g1_online(
            v: &mut [G1Projective],
            scalar: Fr,
            gamma: &[G1Projective],
        ) {
            if let Err(err) = g1::vector_scalar_mul_add_gamma_g1_online(v, scalar, gamma) {
                unreachable!("precondition checked by caller: {err}");
            }
        }
    }

    mod glv_g2 {
        use ark_bls12_381::{Fr, G2Projective};
        use jolt_crypto::ec::bls12_381::glv::g2;
        #[cfg(feature = "parallel")]
        use rayon::prelude::*;

        /// Runs the online kernel once per scalar: it builds its joint table
        /// for each scalar, and jolt-crypto has no kernel that shares one
        /// across scalars.
        pub(super) fn fixed_base_vector_msm_g2(
            base: &G2Projective,
            scalars: &[Fr],
        ) -> Vec<G2Projective> {
            #[cfg(feature = "parallel")]
            let scalars_iter = scalars.par_iter();
            #[cfg(not(feature = "parallel"))]
            let scalars_iter = scalars.iter();
            scalars_iter
                .map(|scalar| {
                    #[expect(
                        clippy::indexing_slicing,
                        reason = "glv_four_scalar_mul_online returns one point per base and is passed exactly one base"
                    )]
                    g2::glv_four_scalar_mul_online(*scalar, &[*base])[0]
                })
                .collect()
        }

        pub(super) fn vector_add_scalar_mul_g2_online(
            v: &mut [G2Projective],
            generators: &[G2Projective],
            scalar: Fr,
        ) {
            if let Err(err) = g2::vector_add_scalar_mul_g2_online(v, generators, scalar) {
                unreachable!("precondition checked by caller: {err}");
            }
        }

        pub(super) fn vector_scalar_mul_add_gamma_g2_online(
            v: &mut [G2Projective],
            scalar: Fr,
            gamma: &[G2Projective],
        ) {
            if let Err(err) = g2::vector_scalar_mul_add_gamma_g2_online(v, scalar, gamma) {
                unreachable!("precondition checked by caller: {err}");
            }
        }
    }

    // BN254's 512 KiB cap scaled by the GT width ratio 576 / 384, the
    // element that dominates every round.
    impl_dory_curve!(
        instance_tag: b"/bls12-381",
        max_serialized_proof_bytes: 768 * 1024,
        fr_bytes: 32,
        g1_bytes: 48,
        g2_bytes: 96,
        gt_bytes: 576,
    );
}
