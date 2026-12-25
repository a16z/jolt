//! Fixed-tape, little-endian challenge codecs for field elements and raw
//! bytes.
//!
//! Each call is one verifier message: all elements share a conventional total
//! variation (TV) budget of at most 2^-161. The soundness theorem charges twice
//! TV, hence at most 2^-160 per message. Rejection codecs return an explicit
//! failure with probability at most 2^-161; conditioned on success their output
//! is exactly uniform. Equivalently, replacing failure by any fixed output
//! gives TV at most that failure probability. Callers instead abort on failure.
//!
//! Extension implementations cover `Ext2` (the `TwoNr` configuration), `FpExt4`,
//! and `FpExt8` over the nine registered pseudo-Mersenne bases only. In particular,
//! there is no implementation for the non-field towers over `Prime128Offset6A23801F`
//! or for arbitrary quadratic configurations.
//!
//! A protocol's session/version must bind the field, message lengths, and codec
//! rules; changing any of these changes the Fiat-Shamir decoding map.

#[cfg(feature = "binary")]
use jolt_field::CanonicalBytes;
#[cfg(any(
    feature = "solinas",
    feature = "bn254",
    feature = "bls12-381",
    feature = "binary"
))]
use jolt_field::CanonicalEncoding;
#[cfg(feature = "bls12-381")]
use jolt_field::{Bls12381Fq, Bls12381Fr};
#[cfg(feature = "solinas")]
use jolt_field::{
    Ext2, ExtField, Fp128, Fp32, Fp64, FpExt4, FpExt8, Prime128Offset275, Prime24Offset3,
    Prime30Offset35, Prime31Offset19, Prime32Offset99, Prime40Offset195, Prime48Offset59,
    Prime56Offset27, Prime64Offset59, PseudoMersenne,
};
#[cfg(feature = "bn254")]
use jolt_field::{Fq, Fr};
#[cfg(feature = "binary")]
use jolt_field::{F128, F192, F64, F8};
#[cfg(feature = "transcript-keccak")]
use spongefish::instantiations::Keccak;
use spongefish::{DuplexSpongeInterface, VerificationError};

use crate::codec::WORD_BYTES;
#[cfg(feature = "transcript-blake2b")]
use crate::Blake2b512;
use crate::ChallengeSetSize;

use sealed::Sealed;

mod sealed {
    pub trait Sealed {}
}

/// Decodes a fixed-length uniform byte tape into one message of challenges:
/// field elements, or raw bytes for [`ChallengeBytes`].
///
/// Implementations must budget conventional TV ≤ 2^-161 for the entire message,
/// including rejection-pool exhaustion, rather than for each element separately.
/// No bytes are drawn adaptively. Scalar draws use `len == 1` of this same codec.
/// Empty messages consume zero bytes and decode to an empty vector.
///
/// # Pseudo-Mersenne fields (`solinas`)
///
/// Candidates have `NUM_BYTES` little-endian bytes, masked to `MODULUS_BITS`;
/// checked decoding accepts exactly the representatives below the prime.
/// Masking makes each candidate uniform on [0, 2^b); acceptance gives a
/// uniform element of [0, p). Accepted values are independent of acceptance
/// indicators, so the first `len` accepted values are jointly uniform even
/// conditioned on pool success.
///
/// With rejection probability ρ = c/2^b ≤ 2^-R, R = b - ceil(log2(c)),
/// failure among B = len+k candidates needs at least k+1 rejections. A union
/// bound gives Pr[fail] ≤ C(B,k+1) ρ^(k+1) ≤ 2^(-(k+1)(R-L)), where
/// L = ceil(log2(B)). Choose the least k with (k+1)(R-L) ≥ 161. Once L ≥ R,
/// increasing k cannot make the bound attainable. All arithmetic is integral.
///
/// Extensions use one base pool of `len * DEGREE` coordinates, grouped in the
/// canonical basis via `ExtField::from_base_fn`. Implementations cover `Ext2`
/// with `TwoNr`, `FpExt4`, and `FpExt8` over the nine registered bases only;
/// non-field towers over `Prime128Offset6A23801F` and arbitrary quadratic configs
/// have no implementation.
///
/// Every message is a whole number of eight-byte words, so each squeeze starts
/// and ends on a word boundary of the sponge's rate. A pool of four-byte
/// candidates is rounded up to an even count. Squeezing is prefix-consistent,
/// so the larger pool starts with the same candidates: its first `len`
/// accepted values are those of the smaller pool whenever that one succeeds,
/// and it runs out only if the smaller pool does. The extra candidate only
/// adds rejection reserve.
///
/// # BN254 (`bn254`)
///
/// `Fr` and `Fq` reduce each consecutive 56-byte little-endian chunk
/// independently, whatever the message length. For M = 2^448 and
/// r = M mod p, reduction has exact conventional TV
/// δ = r(p-r)/(pM) ≤ p/(4M) < 2^254 / 2^450 = 2^-196, since r(p-r) ≤ p²/4.
/// For len independent reductions, TV ≤ len·δ. The [`MAX_CHALLENGE_BYTES`]
/// cap allows at most 299,593 < 2^19 elements, so the whole message has
/// TV < 2^-177, within the 2^-161 budget; the width would meet the budget up
/// to 2^35 elements.
///
/// # BLS12-381 (`bls12-381`)
///
/// `Bls12381Fr` reduces 56 bytes per element and `Bls12381Fq` reduces 72
/// bytes per element. Both widths are whole words. The respective moduli
/// have 255 and 381 bits, leaving 193 and 195 bits of slack. By the same TV
/// bound as BN254, even a message of 2^19 elements has TV below 2^-176
/// for either field.
///
/// # Binary fields (`binary`)
///
/// `F8`, `F64`, `F128`, and `F192` decode consecutive `NUM_BYTES` chunks with
/// checked little-endian decoding. Every correctly sized pattern is canonical,
/// making the map a bijection with zero bias and no exhaustion. An `F8`
/// message squeezes `ceil(len / 8)` words and decodes its first `len` bytes.
///
/// # Bytes
///
/// [`ChallengeBytes<N>`] copies `N` squeezed bytes into each challenge. The
/// map is the identity, so it has zero bias and no exhaustion. A message of
/// `len` challenges squeezes `ceil(len·N / 8)` words and decodes its first
/// `len·N` bytes, as for `F8`.
///
/// The trait is sealed: every implementation lives in this module, next to
/// the argument for its TV bound.
///
/// # Use outside this crate
///
/// `ChallengeCodec` bounds the field of every `FieldTranscript<F>`
/// implementation on spongefish's prover and verifier states, so a protocol
/// that draws field challenges from them names it as a bound. Callers cannot
/// implement it. The widths and decodings above are part of the transcript's
/// wire format: changing one changes every proof that draws challenges in
/// that field.
pub trait ChallengeCodec: Sized + Sealed {
    /// `|Self|`, the number of values one challenge can take. Proof-of-work
    /// difficulties are priced from it ([`grind_bits_for_loss`]).
    ///
    /// [`grind_bits_for_loss`]: crate::grind_bits_for_loss
    const CHALLENGE_SET_SIZE: ChallengeSetSize;

    /// Bytes squeezed for `len` elements; depends only on the type and `len`.
    /// Returns `None` on arithmetic overflow or an unattainable rejection bound.
    fn challenge_bytes(len: usize) -> Option<usize>;

    /// Decodes exactly `challenge_bytes(len)` bytes in little-endian order.
    /// Returns `None` on a wrong/unsupported length or rejection-pool exhaustion.
    /// Allocates only the returned vector, with capacity `len`.
    fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>>;

    /// `decode_challenges(bytes, 1)`'s one element, without allocating.
    fn decode_challenge(bytes: &[u8]) -> Option<Self>;
}

/// A sponge whose squeezed bytes are uniform, up to the sponge's own
/// security. Field challenges are decoded from raw squeezed bytes, so the
/// codecs' TV bounds hold only on such a sponge.
///
/// `PoseidonSponge` is not one: each block it squeezes is the little-endian
/// encoding of a BN254 scalar, whose top bits are far from uniform.
///
/// It is public because it bounds the sponge of the public
/// `FieldTranscript<F>` implementations. Callers name it only as that bound
/// and cannot implement it.
pub trait UniformBytes: DuplexSpongeInterface<U = u8> + Sealed {}

#[cfg(feature = "transcript-keccak")]
impl Sealed for Keccak {}
#[cfg(feature = "transcript-keccak")]
impl UniformBytes for Keccak {}
#[cfg(feature = "transcript-blake2b")]
impl Sealed for Blake2b512 {}
#[cfg(feature = "transcript-blake2b")]
impl UniformBytes for Blake2b512 {}

/// Largest challenge message, in squeezed bytes. Larger requests are rejected
/// before touching the sponge, so a length taken from the input cannot make
/// the verifier allocate without bound. Callers can compare a length against
/// it before drawing.
pub const MAX_CHALLENGE_BYTES: usize = 1 << 24;

#[cfg(feature = "solinas")]
fn ceil_log2(n: u128) -> u32 {
    n.saturating_sub(1).bit_width()
}

#[cfg(feature = "solinas")]
#[expect(non_snake_case, reason = "R and L match the pooled-rejection bound")]
fn pool_bytes<F: PseudoMersenne>(len: usize) -> Option<usize> {
    if len == 0 {
        return Some(0);
    }
    let R = F::MODULUS_BITS.checked_sub(ceil_log2(F::OFFSET))?;
    let mut k = 0usize;
    loop {
        let candidates = len.checked_add(k)?;
        let L = ceil_log2(u128::try_from(candidates).ok()?);
        let margin = R.checked_sub(L).filter(|&margin| margin > 0)?;
        if k.checked_add(1)?
            .checked_mul(usize::try_from(margin).ok()?)?
            >= 161
        {
            // Whole words: candidates narrower than a word come in groups
            // that fill one. Registered bases have 4, 8 or 16 bytes.
            let per_word = (WORD_BYTES / F::NUM_BYTES).max(1);
            return candidates
                .checked_next_multiple_of(per_word)?
                .checked_mul(F::NUM_BYTES);
        }
        k = k.checked_add(1)?;
    }
}

/// The `len` challenges of a pooled message, in order; `None` if `bytes` is
/// not exactly that message. An item is `None` once the pool is exhausted.
#[cfg(feature = "solinas")]
fn pooled<F, E, const D: usize>(
    bytes: &[u8],
    len: usize,
) -> Option<impl Iterator<Item = Option<E>> + '_>
where
    F: PseudoMersenne,
    E: ExtField<F>,
{
    if D != E::DEGREE || bytes.len() != pool_bytes::<F>(len.checked_mul(D)?)? {
        return None;
    }
    let mask = u128::MAX.checked_shr(128u32.checked_sub(F::MODULUS_BITS)?)?;
    let mut accepted = bytes
        .chunks_exact(F::NUM_BYTES)
        .filter_map(move |candidate| {
            let mut word = [0u8; 16];
            word.get_mut(..F::NUM_BYTES)?.copy_from_slice(candidate);
            let masked = (u128::from_le_bytes(word) & mask).to_le_bytes();
            F::from_bytes_le_checked(masked.get(..F::NUM_BYTES)?)
        });
    Some((0..len).map(move |_| {
        let mut coordinates = [F::default(); D];
        for coordinate in &mut coordinates {
            *coordinate = accepted.next()?;
        }
        // ExtField::from_base_fn supplies exactly 0..DEGREE; D is checked above.
        Some(E::from_base_fn(|i| {
            coordinates.get(i).copied().unwrap_or_default()
        }))
    }))
}

#[cfg(feature = "solinas")]
fn decode_pool<F, E, const D: usize>(bytes: &[u8], len: usize) -> Option<Vec<E>>
where
    F: PseudoMersenne,
    E: ExtField<F>,
{
    let challenges = pooled::<F, E, D>(bytes, len)?;
    let mut result = Vec::with_capacity(len);
    for challenge in challenges {
        result.push(challenge?);
    }
    Some(result)
}

#[cfg(feature = "solinas")]
macro_rules! prime_codec {
    ($field:ident, $word:ty) => {
        impl<const P: $word> Sealed for $field<P> {}

        impl<const P: $word> ChallengeCodec for $field<P> {
            const CHALLENGE_SET_SIZE: ChallengeSetSize =
                ChallengeSetSize::from_limbs(<Self as CanonicalEncoding>::CHALLENGE_SET_LIMBS);

            fn challenge_bytes(len: usize) -> Option<usize> {
                pool_bytes::<Self>(len)
            }

            fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>> {
                decode_pool::<Self, Self, 1>(bytes, len)
            }

            fn decode_challenge(bytes: &[u8]) -> Option<Self> {
                pooled::<Self, Self, 1>(bytes, 1)?.next().flatten()
            }
        }
    };
}

#[cfg(feature = "solinas")]
prime_codec!(Fp32, u32);
#[cfg(feature = "solinas")]
prime_codec!(Fp64, u64);
#[cfg(feature = "solinas")]
prime_codec!(Fp128, u128);

// Registered bases have p ≡ ±3 (mod 8). This sealed list excludes
// Prime128Offset6A23801F from all towers, and the quadratic impl fixes TwoNr.
#[cfg(feature = "solinas")]
trait TowerBase: PseudoMersenne + CanonicalEncoding {}

#[cfg(feature = "solinas")]
macro_rules! tower_bases {
    ($($field:ty),+ $(,)?) => {$(impl TowerBase for $field {})+};
}

#[cfg(feature = "solinas")]
tower_bases!(
    Prime24Offset3,
    Prime30Offset35,
    Prime31Offset19,
    Prime32Offset99,
    Prime40Offset195,
    Prime48Offset59,
    Prime56Offset27,
    Prime64Offset59,
    Prime128Offset275,
);

#[cfg(feature = "solinas")]
macro_rules! extension_codec {
    ($extension:ident, $degree:literal) => {
        impl<F: TowerBase> Sealed for $extension<F> {}

        impl<F: TowerBase> ChallengeCodec for $extension<F> {
            const CHALLENGE_SET_SIZE: ChallengeSetSize =
                ChallengeSetSize::from_limbs(F::CHALLENGE_SET_LIMBS).pow(Self::DEGREE as u32);

            fn challenge_bytes(len: usize) -> Option<usize> {
                pool_bytes::<F>(len.checked_mul(Self::DEGREE)?)
            }

            fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>> {
                decode_pool::<F, Self, $degree>(bytes, len)
            }

            fn decode_challenge(bytes: &[u8]) -> Option<Self> {
                pooled::<F, Self, $degree>(bytes, 1)?.next().flatten()
            }
        }
    };
}

#[cfg(feature = "solinas")]
extension_codec!(Ext2, 2);
#[cfg(feature = "solinas")]
extension_codec!(FpExt4, 4);
#[cfg(feature = "solinas")]
extension_codec!(FpExt8, 8);

#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! reduction_codec {
    ($($field:ident => $width:literal),+ $(,)?) => {$(
        impl Sealed for $field {}

        impl ChallengeCodec for $field {
            const CHALLENGE_SET_SIZE: ChallengeSetSize =
                ChallengeSetSize::from_limbs(<Self as CanonicalEncoding>::CHALLENGE_SET_LIMBS);

            fn challenge_bytes(len: usize) -> Option<usize> {
                len.checked_mul($width)
            }

            fn decode_challenge(bytes: &[u8]) -> Option<Self> {
                (bytes.len() == $width).then(|| Self::from_bytes_le_reduced(bytes))
            }

            fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>> {
                if bytes.len() != Self::challenge_bytes(len)? {
                    return None;
                }
                let mut result = Vec::with_capacity(len);
                for chunk in bytes.chunks_exact($width) {
                    result.push(Self::from_bytes_le_reduced(chunk));
                }
                Some(result)
            }
        }
    )+};
}

#[cfg(feature = "bn254")]
reduction_codec!(Fr => 56, Fq => 56);

#[cfg(feature = "bls12-381")]
reduction_codec!(Bls12381Fr => 56, Bls12381Fq => 72);

// F8/F64/F128 checked decoding wraps the entire little-endian integer;
// F192 checked decoding accepts every 24-byte tuple of three F64 coordinates.
// Thus these maps are bijections and have zero bias (binary/{f8,f64,f128,f192}.rs).
#[cfg(feature = "binary")]
macro_rules! binary_codec {
    ($($field:ty),+ $(,)?) => {$(
        impl Sealed for $field {}

        impl ChallengeCodec for $field {
            const CHALLENGE_SET_SIZE: ChallengeSetSize =
                ChallengeSetSize::from_limbs(<Self as CanonicalEncoding>::CHALLENGE_SET_LIMBS);

            fn challenge_bytes(len: usize) -> Option<usize> {
                len.checked_mul(<Self as CanonicalBytes>::NUM_BYTES)?
                    .checked_next_multiple_of(WORD_BYTES)
            }

            fn decode_challenge(bytes: &[u8]) -> Option<Self> {
                if bytes.len() != Self::challenge_bytes(1)? {
                    return None;
                }
                let width = <Self as CanonicalBytes>::NUM_BYTES;
                Self::from_bytes_le_checked(bytes.get(..width)?)
            }

            fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>> {
                if bytes.len() != Self::challenge_bytes(len)? {
                    return None;
                }
                let width = <Self as CanonicalBytes>::NUM_BYTES;
                let decoded = bytes.get(..len.checked_mul(width)?)?;
                let mut result = Vec::with_capacity(len);
                for chunk in decoded.chunks_exact(width) {
                    result.push(Self::from_bytes_le_checked(chunk)?);
                }
                Some(result)
            }
        }
    )+};
}

#[cfg(feature = "binary")]
binary_codec!(F8, F64, F128, F192);

/// `N` uniform bytes as one challenge, for protocols whose verifier message
/// is a bit string rather than a field element: for example a proof-of-work
/// bit followed by a label that the protocol reads in its own alphabet.
///
/// Its codec is the identity on squeezed bytes ([`ChallengeCodec`], "Bytes"),
/// so every `N`-byte string is equally likely and the protocol can count bad
/// challenges exactly. It works with every [`FieldTranscript`] implementation,
/// like a field.
///
/// [`FieldTranscript`]: crate::FieldTranscript
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChallengeBytes<const N: usize>(pub [u8; N]);

impl<const N: usize> ChallengeBytes<N> {
    /// The challenges' total width in bytes, `len·N`.
    fn width(len: usize) -> Option<usize> {
        len.checked_mul(N)
    }
}

impl<const N: usize> Sealed for ChallengeBytes<N> {}

impl<const N: usize> ChallengeCodec for ChallengeBytes<N> {
    /// `2^(8N)`, saturating at `2^256 − 1` from `N = 32` on.
    const CHALLENGE_SET_SIZE: ChallengeSetSize =
        ChallengeSetSize::power_of_two(if N < 32 { 8 * N as u32 } else { 256 });

    fn challenge_bytes(len: usize) -> Option<usize> {
        Self::width(len)?.checked_next_multiple_of(WORD_BYTES)
    }

    fn decode_challenge(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::challenge_bytes(1)? {
            return None;
        }
        Some(Self(bytes.get(..N)?.try_into().ok()?))
    }

    fn decode_challenges(bytes: &[u8], len: usize) -> Option<Vec<Self>> {
        if bytes.len() != Self::challenge_bytes(len)? {
            return None;
        }
        let mut result = Vec::with_capacity(len);
        for index in 0..len {
            let start = Self::width(index)?;
            let chunk = bytes.get(start..start.checked_add(N)?)?;
            result.push(Self(chunk.try_into().ok()?));
        }
        Some(result)
    }
}

/// Bytes squeezed for a message of `len` elements of `F`.
///
/// # Errors
/// Returns `VerificationError` when `F` does not support `len` or the message
/// would exceed [`MAX_CHALLENGE_BYTES`].
pub(crate) fn message_bytes<F: ChallengeCodec>(len: usize) -> Result<usize, VerificationError> {
    F::challenge_bytes(len)
        .filter(|&bytes| bytes <= MAX_CHALLENGE_BYTES)
        .ok_or(VerificationError)
}

#[cfg(all(test, feature = "solinas"))]
mod tests {
    use super::{Prime64Offset59, Sealed, UniformBytes};
    use crate::{
        prover_transcript, verifier_transcript, BytesMsg, FieldTranscript, ProverTranscript,
    };
    use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

    /// A sponge whose output is all ones, so every pooled candidate is
    /// rejected. It lives here because `UniformBytes` is sealed.
    #[derive(Clone)]
    struct Saturated;

    impl DuplexSpongeInterface for Saturated {
        type U = u8;

        fn absorb(&mut self, _input: &[u8]) -> &mut Self {
            self
        }

        fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
            output.fill(0xff);
            self
        }
    }

    impl DuplexSpongeInit for Saturated {
        fn init(_session_id: &[u8; 32]) -> Self {
            Self
        }
    }

    impl Sealed for Saturated {}
    impl UniformBytes for Saturated {}

    const SESSION: [u8; 32] = crate::protocol_tag(b"jolt/challenge-codecs/v1");
    const INSTANCE: [u8; 32] = [0x42; 32];

    #[test]
    fn exhaustion_fails_on_both_sides_and_poisons_the_verifier() {
        let mut prover = prover_transcript::<Saturated>(&SESSION, &INSTANCE);
        assert!(FieldTranscript::<Prime64Offset59>::challenge_vector(&mut prover, 3).is_err());

        let mut prover = prover_transcript::<Saturated>(&SESSION, &INSTANCE);
        prover.send(&BytesMsg(b"after".to_vec()));
        let mut verifier =
            verifier_transcript::<Saturated>(&SESSION, &INSTANCE, prover.narg_string());
        assert!(FieldTranscript::<Prime64Offset59>::challenge_vector(&mut verifier, 3).is_err());
        assert!(verifier.prover_message::<BytesMsg>().is_err());
        assert!(verifier.check_eof().is_err());
    }

    #[test]
    fn scalar_exhaustion_fails_on_both_sides_and_poisons_the_verifier() {
        let mut prover = prover_transcript::<Saturated>(&SESSION, &INSTANCE);
        assert!(FieldTranscript::<Prime64Offset59>::challenge(&mut prover).is_err());

        let mut prover = prover_transcript::<Saturated>(&SESSION, &INSTANCE);
        prover.send(&BytesMsg(b"after".to_vec()));
        let mut verifier =
            verifier_transcript::<Saturated>(&SESSION, &INSTANCE, prover.narg_string());
        assert!(FieldTranscript::<Prime64Offset59>::challenge(&mut verifier).is_err());
        assert!(verifier.prover_message::<BytesMsg>().is_err());
        assert!(verifier.check_eof().is_err());
    }
}
