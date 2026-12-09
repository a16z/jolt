//! Field and ring abstractions for the Jolt zkVM.
//!
//! A slim algebraic ladder — [`AdditiveGroup`] → [`Ring`] → [`Field`] — with
//! orthogonal capabilities: [`CanonicalBytes`]/[`CanonicalEncoding`] (the
//! Fiat-Shamir transcript surface and the field decode surface on top of it)
//! and [`WithAccumulator`] (deferred-reduction fused multiply-add).
//! [`JoltField`] is the blanket-implemented bundle of everything Jolt's
//! protocol stack requires of a scalar field: `Field + CanonicalEncoding +
//! WithAccumulator + Serialize + DeserializeOwned`. Because the impl is a
//! blanket, no field type can forget to opt in.
//!
//! # Architecture: contracts and backends
//!
//! The crate is two layers with a one-way dependency:
//!
//! 1. **Contract layer** (crate root, unconditional): every trait the crate
//!    defines — the spine above plus the capability contracts
//!    [`PseudoMersenne`], [`ExtField`], [`Ext2Config`], [`MulBaseUnreduced`],
//!    [`Unreduced`], [`Fold`], [`Packed`], [`WithPacking`] — together with
//!    the stamping macros ([`impl_ring_ops!`], [`impl_group_ops!`],
//!    [`impl_serde_bytes!`]) and the backend-neutral value types
//!    ([`Limbs`], the [`signed`] bigint families). Contract files contain
//!    trait definitions only; the crate's full capability surface is
//!    readable from the root regardless of enabled features.
//! 2. **Backend layer** (feature-gated modules): implementations of the
//!    contracts. Backends never reference each other and the contract layer
//!    never references a backend, so a backend can be deleted or added
//!    without touching the contracts. A new backend implements the spine
//!    (serde and the [`JoltField`] umbrella come free via the exported
//!    macros and the blanket impl) and opts into whichever capability
//!    contracts it can serve.
//!
//! # Backends
//!
//! - `bn254` (default): BN254 `Fr`/`Fq` wrapping arkworks, plus
//!   `WideAccumulator`, a 9-limb accumulator with deferred Montgomery
//!   reduction (first-party Barrett/Montgomery kernels).
//! - `bls12-381`: BLS12-381 scalar and base fields wrapping arkworks. The
//!   scalar field shares its Montgomery and Barrett kernels with BN254.
//! - `solinas`: fully first-party pseudo-Mersenne fields `p = 2^k − c` —
//!   `Fp32`/`Fp64` stamped from one fold algebra plus the hand-written
//!   two-limb `Fp128`; cyclotomic extension towers `FpExt2`/`FpExt4`/
//!   `FpExt8` with Frobenius/Moore machinery; unreduced lane accumulators
//!   and fold matrices; packed SIMD backends (NEON, AVX2, AVX-512) for
//!   32/64/128-bit lanes and packed extensions.
//!
//! - `binary`: `F64`, `F128`, and `F192` binary fields for Jolt,
//!   matching Akita's binary-field commitment (LaBinius) coordinates, with
//!   compile-time carry-less multiply kernels and a portable fallback.
//!
//! # Feature flags
//!
//! - `bn254` (default) — the arkworks-backed BN254 backend.
//! - `bls12-381` — the arkworks-backed BLS12-381 backend.
//! - `solinas` — the pseudo-Mersenne backend (scalar, extension, unreduced,
//!   packed, and the conditional-parallelism helpers in
//!   `solinas::parallel`).
//! - `binary` — the binary-field backend, off by default.
//! - `xgf128` uses RV64 guest instructions for `F128` multiplication,
//!   squaring, and product accumulation. Enable it on guests that implement
//!   `FMUL128` and `FMACC128`. On RV64 it is incompatible with `f128-external-mul`.
//! - `f128-external-mul` enables a linked provider for `F128`'s `Mul` and
//!   `MulAssign`. Define `#[unsafe(no_mangle)] pub extern "Rust" fn
//!   __jolt_f128_mul(a: u128, b: u128) -> u128` exactly once in each executable
//!   that uses these operations, including host executables that link this
//!   feature-enabled library through a dependency. In each argument and the
//!   result, bit `i` is the coefficient of `x^i`. The function must return the
//!   carry-less product reduced modulo `x^128 + x^7 + x^2 + x + 1`. It must be
//!   safe for all inputs and concurrent calls on the target CPU. It must never
//!   unwind or reenter the hook.
//! - `binary-mul-count` — enables process-wide `F128` operation counters.
//! - `asm` — opts into architecture-specific Fp128 assembly kernels on
//!   AArch64 and x86-64. Without it, Fp128 uses portable Rust.
//! - `parallel` — activates rayon behind the `cfg_*!` helper macros.
//! - `allocative` — `Allocative` derives on the concrete field types for
//!   memory profiling, and [`JoltField`] gains it as a supertrait so
//!   field-generic containers render through the native impls.
//!
//! The `binary` backend also provides `F8`, the AES polynomial field.
//! `From<F8>` embeds it into `F64` and `F128` by sending x to the smallest
//! raw root of x^8 + x^4 + x^3 + x + 1, and into `F192` through `F64`.
//!
//! Binary backend selection follows Cargo's target features. A per-crate
//! `cargo rustc` flag that disables a feature the build script selected can
//! cause a compile error. Set target features through Cargo's `RUSTFLAGS` or
//! `[target.<triple>].rustflags` configuration so the build script and rustc
//! use the same features.
//!
//! # Byte compatibility (hard invariants)
//!
//! Wire and transcript encodings are byte-identical to `jolt-field` at the
//! rebuild baseline for the fields that existed there. All backends follow
//! these encoding contracts:
//!
//! - Proof/wire serialization is serde + bincode over canonical
//!   little-endian bytes (see [`impl_serde_bytes!`]); deserialization
//!   rejects non-canonical encodings uniformly, via
//!   [`CanonicalEncoding::from_bytes_le_checked`] or, for `Fp128`, the
//!   equivalent check on two 64-bit words assembled from the same bytes.
//! - Fiat-Shamir transcript bytes use the explicit little-endian encoding
//!   ([`CanonicalBytes::to_bytes_le`]) and never go through a serialization
//!   library.
//!
//! Both invariants are enforced by differential tests against `jolt-field`
//! as the oracle (`tests/*_differential.rs`).

// In the jolt-verifier runtime closure: stricter panic discipline than the
// workspace lints (specs/verifier-closure-lints.md). The Solinas backend owns
// audited target-specific unsafe arithmetic, so this crate cannot inherit
// main's former crate-wide `forbid(unsafe_code)` rule.
#![deny(
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![deny(unsafe_op_in_unsafe_fn)]

mod accum;
#[cfg(any(
    feature = "bn254",
    feature = "bls12-381",
    feature = "solinas",
    feature = "binary"
))]
macro_rules! zeroed_field_vec {
    () => {
        #[inline]
        fn zeroed_vec(len: usize) -> Vec<Self> {
            jolt_utils::alloc::zeroed_vec(len)
        }

        #[inline]
        fn try_zeroed_vec(len: usize) -> Result<Vec<Self>, jolt_utils::alloc::ZeroAllocError> {
            jolt_utils::alloc::try_zeroed_vec(len)
        }
    };
}

mod algebra;
#[cfg(feature = "binary")]
mod binary;
#[cfg(feature = "bls12-381")]
pub mod bls12_381;
#[cfg(feature = "bn254")]
mod bn254;
#[cfg(all(
    feature = "spongefish",
    any(
        feature = "bn254",
        feature = "bls12-381",
        feature = "solinas",
        feature = "binary"
    )
))]
mod encoding;
mod extension;
#[cfg(feature = "solinas")]
mod fp128_accumulators;
mod limbs;
mod ops;
mod packed;
#[cfg(any(feature = "bn254", feature = "bls12-381"))]
mod prime_field;
mod schedules;
pub mod signed;
#[cfg(feature = "solinas")]
pub mod solinas;
mod unreduced;

pub use accum::reduce_signed_accum;
pub use algebra::{
    Accumulator, AdditiveGroup, CanonicalBytes, CanonicalEncoding, Field, JoltField,
    MaybeAllocative, MaybeEncoding, NaiveAccumulator, PseudoMersenne, Ring, WithAccumulator,
};
#[cfg(all(feature = "field-inline-guest", target_arch = "riscv64"))]
mod field_inline;

/// Prove that the field-inline unit computes in the field this guest's
/// selector names, so that a guest built for one field cannot run under a
/// tracer for the other. jolt-sdk's std runtime calls this once at boot,
/// before `main`. Without a selector, or off a RISC-V guest, it does nothing.
pub fn bind_field_inline_modulus() {
    #[cfg(all(
        feature = "field-inline-guest-bn254",
        feature = "bn254",
        target_arch = "riscv64"
    ))]
    field_inline::bind_modulus(&Fr::MODULUS_LIMBS);
    #[cfg(all(
        feature = "field-inline-guest-fp128",
        feature = "solinas",
        target_arch = "riscv64"
    ))]
    field_inline::bind_modulus(&Prime128Offset6A23801F::MODULUS_LIMBS);
}
#[cfg(all(
    feature = "field-inline-guest-bn254",
    feature = "field-inline-guest-fp128",
    target_arch = "riscv64"
))]
compile_error!(
    "the field-inline unit computes in one field: enable field-inline-guest-bn254 or \
     field-inline-guest-fp128, not both"
);
#[cfg(feature = "binary")]
pub use binary::{F128Accumulator, F128, F192, F64, F8};
#[cfg(all(test, feature = "f128-external-mul"))]
#[path = "../tests/support/f128_external_mul.rs"]
mod f128_external_mul;
#[cfg(feature = "bls12-381")]
pub use bls12_381::{Fq as Bls12381Fq, Fr as Bls12381Fr};
#[cfg(feature = "bn254")]
pub use bn254::{Fq, Fr, FrSignedProductAccumulator, FrSmallScalarAccumulator, WideAccumulator};
pub use extension::{Ext2Config, Ext2NonResidueKind, ExtField, MulBaseUnreduced, NegOneNr, TwoNr};
#[cfg(feature = "solinas")]
pub use fp128_accumulators::{Fp128Accumulator, Fp128SignedAccumulator, Fp128SumAccumulator};
pub use limbs::Limbs;
pub use num_traits::{One, Zero};
pub use packed::{NoPacking, Packed, WithPacking};
#[cfg(feature = "solinas")]
pub use solinas::{
    balanced_digit_lut, canonical_extension_basis, is_registered_prime_offset,
    pseudo_mersenne_modulus, registered_prime_offset_spec, solve_frobenius_moore,
    validate_canonical_frobenius_thetas, AccumPair, Ext2, FoldMatrixFp32, FoldMatrixFp64, Fp128,
    Fp128MulU64Accum, Fp128Packing, Fp128ProductAccum, Fp128x8i32, Fp32, Fp32Packing,
    Fp32ProductAccum, Fp32x2i32, Fp64, Fp64Packing, Fp64ProductAccum, Fp64x4i32, FpExt2,
    FpExt2Fp64ProductAccum, FpExt4, FpExt4Fp32ProductAccum, FpExt8, PackedFpExt2, PackedFpExt4,
    PackedFpExt8, Prime128Offset275, Prime128Offset6A23801F, Prime24Offset3, Prime30Offset35,
    Prime31Offset19, Prime32Offset99, Prime40Offset195, Prime48Offset59, Prime56Offset27,
    Prime64Offset59, PrimeOffsetSpec, PRIME_OFFSET_IMPLEMENTED_MAX_BITS, PRIME_OFFSET_MAX,
    PRIME_OFFSET_SPECS,
};
pub use unreduced::{Fold, Unreduced, WithCommitAccumulator};

/// Errors from fallible field and ring operations.
///
/// Every variant reports a rejected argument; none signals a failed internal
/// invariant.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AlgebraError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid size: expected {expected}, actual {actual}")]
    InvalidSize { expected: usize, actual: usize },
}
