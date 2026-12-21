//! ML-DSA (FIPS 204) signature verification for all three parameter sets and
//! every verification interface of the standard (ML-DSA.Verify with a context,
//! HashML-DSA.Verify, ML-DSA.Verify_internal and external mu), written for the
//! Jolt guest over three interchangeable backends: [`verify_software`]
//! (RustCrypto SHAKE and a portable Montgomery NTT), [`verify_plain`] (no
//! inlines, with SHAKE, the NTT and the dot product written for the guest)
//! and [`verify_inlines`] (SHAKE over the Keccak-f[1600] inline, plus the
//! NTT256 and pointwise-dot inlines). Sampling, decoding and hints are shared,
//! so the cycle counts isolate what each backend saves.
//!
//! Verification reads the public key only through `tr = H(pk)`, the matrix
//! `A_hat = ExpandA(rho)` and `NTT(-t1 * 2^d)`. A relying party that trusts the
//! key can compute these once, natively, with [`expand_public_key`], and pass
//! them to the guest, which then verifies with [`verify_expanded_plain`] or
//! [`verify_expanded_inlines`] instead of sampling `A_hat` with SHAKE128.

#![cfg_attr(not(test), no_std)]

use jolt_inlines_keccak256::{
    Shake as InlineShake, Shake128 as InlineShake128, Shake256 as InlineShake256,
    ShakeReader as InlineShakeReader,
};
use jolt_inlines_ntt::{
    forward_ntt256, inverse_ntt256, pointwise_dot64x8, Ntt256Table, DEGREE as DOT_LANES,
    DOT8_PRODUCTS, NTT256_DEGREE as N,
};
use jolt_platform::{end_cycle_tracking, start_cycle_tracking};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha224, Sha256, Sha384, Sha512, Sha512_224, Sha512_256};
use sha3::{Sha3_224, Sha3_256, Sha3_384, Sha3_512};
use shake::{
    ExtendableOutput, Shake as SoftShake, Shake128 as SoftShake128, Shake256 as SoftShake256,
    ShakeReader as SoftShakeReader, Update, XofReader,
};

const Q: i32 = 8_380_417;
const D: u32 = 13;
const MAX_K: usize = 8;
const MAX_L: usize = 7;
const SHAKE256_RATE: usize = 136;
/// Largest `w1Encode` output: ML-DSA-87's eight rows of four-bit coefficients.
const MAX_W1_BYTES: usize = MAX_K * N * 4 / 8;

static TABLE: Ntt256Table = Ntt256Table::new(Q as u32, 1753);

/// The message input of one FIPS 204 verification algorithm.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Message<'a> {
    /// ML-DSA.Verify (Algorithm 3): `M' = 0 || |ctx| || ctx || msg`.
    Pure { ctx: &'a [u8], msg: &'a [u8] },
    /// HashML-DSA.Verify (Algorithm 5): `M' = 1 || |ctx| || ctx || OID ||
    /// PH(msg)`, with `PH(msg)` computed in the guest.
    PreHash {
        ctx: &'a [u8],
        hash: PreHash,
        msg: &'a [u8],
    },
    /// ML-DSA.Verify_internal (Algorithm 8) of an already formatted `M'`.
    Internal(&'a [u8]),
    /// Algorithm 8 with `mu = H(tr || M', 64)` supplied by the caller, who
    /// thereby takes responsibility for binding `mu` to `pk` and the message.
    ExternalMu(&'a [u8]),
}

/// The pre-hash functions NIST's ACVP tests for HashML-DSA (FIPS 204
/// Section 5.4).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum PreHash {
    Sha2_224,
    Sha2_256,
    Sha2_384,
    Sha2_512,
    Sha2_512_224,
    Sha2_512_256,
    Sha3_224,
    Sha3_256,
    Sha3_384,
    Sha3_512,
    /// SHAKE128 with 256-bit output.
    Shake128,
    /// SHAKE256 with 512-bit output.
    Shake256,
}

impl PreHash {
    /// DER encoding of the hash's OID, 2.16.840.1.101.3.4.2.x. FIPS 204
    /// Algorithms 4 and 5 print only the SHA-256, SHA-512 and SHAKE128 ones;
    /// the other arcs are from NIST's Computer Security Objects Register, and
    /// the sigGen ACVP fixture pins all twelve.
    fn oid(self) -> [u8; 11] {
        let arc = match self {
            Self::Sha2_256 => 1,
            Self::Sha2_384 => 2,
            Self::Sha2_512 => 3,
            Self::Sha2_224 => 4,
            Self::Sha2_512_224 => 5,
            Self::Sha2_512_256 => 6,
            Self::Sha3_224 => 7,
            Self::Sha3_256 => 8,
            Self::Sha3_384 => 9,
            Self::Sha3_512 => 10,
            Self::Shake128 => 11,
            Self::Shake256 => 12,
        };
        [
            0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, arc,
        ]
    }

    /// Writes `PH(msg)` to the front of `out` and returns its length.
    fn digest<B: Backend>(self, msg: &[u8], out: &mut [u8; 64]) -> usize {
        fn copy(out: &mut [u8; 64], digest: &[u8]) -> usize {
            out[..digest.len()].copy_from_slice(digest);
            digest.len()
        }
        match self {
            Self::Sha2_224 => copy(out, &Sha224::digest(msg)),
            Self::Sha2_256 => copy(out, &Sha256::digest(msg)),
            Self::Sha2_384 => copy(out, &Sha384::digest(msg)),
            Self::Sha2_512 => copy(out, &Sha512::digest(msg)),
            Self::Sha2_512_224 => copy(out, &Sha512_224::digest(msg)),
            Self::Sha2_512_256 => copy(out, &Sha512_256::digest(msg)),
            Self::Sha3_224 => copy(out, &Sha3_224::digest(msg)),
            Self::Sha3_256 => copy(out, &Sha3_256::digest(msg)),
            Self::Sha3_384 => copy(out, &Sha3_384::digest(msg)),
            Self::Sha3_512 => copy(out, &Sha3_512::digest(msg)),
            Self::Shake128 => {
                xof::<B::Shake128>(&[msg]).squeeze(&mut out[..32]);
                32
            }
            Self::Shake256 => {
                xof::<B::Shake256>(&[msg]).squeeze(out);
                64
            }
        }
    }
}

/// `mu` (FIPS 204 Algorithms 2/4 and 7 line 6) for `message` under `pk`, or
/// `None` when a context exceeds 255 bytes or an external `mu` is not 64
/// bytes, both of which make verification return false.
fn message_representative<B: Backend>(key: Key<'_>, message: &Message<'_>) -> Option<[u8; 64]> {
    let tr = || match key {
        Key::Encoded(pk) => h64::<B>(&[pk]),
        Key::Expanded(expanded) => {
            let mut tr = [0; 64];
            tr.copy_from_slice(&expanded[..64]);
            tr
        }
    };
    match *message {
        Message::Pure { ctx, msg } => {
            let ctx_len = u8::try_from(ctx.len()).ok()?;
            Some(h64::<B>(&[&tr(), &[0, ctx_len], ctx, msg]))
        }
        Message::PreHash { ctx, hash, msg } => {
            let ctx_len = u8::try_from(ctx.len()).ok()?;
            let mut digest = [0; 64];
            let len = hash.digest::<B>(msg, &mut digest);
            Some(h64::<B>(&[
                &tr(),
                &[1, ctx_len],
                ctx,
                &hash.oid(),
                &digest[..len],
            ]))
        }
        Message::Internal(m_prime) => Some(h64::<B>(&[&tr(), m_prime])),
        Message::ExternalMu(mu) => mu.try_into().ok(),
    }
}

/// FIPS 204 Table 1 parameters that verification uses.
#[derive(Clone, Copy)]
struct Params {
    k: usize,
    l: usize,
    tau: usize,
    beta: i32,
    gamma1_bits: u32,
    gamma2: i32,
    omega: usize,
    c_tilde_bytes: usize,
}

impl Params {
    const ML_DSA_44: Self = Self {
        k: 4,
        l: 4,
        tau: 39,
        beta: 78,
        gamma1_bits: 17,
        gamma2: (Q - 1) / 88,
        omega: 80,
        c_tilde_bytes: 32,
    };
    const ML_DSA_65: Self = Self {
        k: 6,
        l: 5,
        tau: 49,
        beta: 196,
        gamma1_bits: 19,
        gamma2: (Q - 1) / 32,
        omega: 55,
        c_tilde_bytes: 48,
    };
    const ML_DSA_87: Self = Self {
        k: 8,
        l: 7,
        tau: 60,
        beta: 120,
        gamma1_bits: 19,
        gamma2: (Q - 1) / 32,
        omega: 75,
        c_tilde_bytes: 64,
    };

    fn from_level(level: u8) -> Option<Self> {
        match level {
            44 => Some(Self::ML_DSA_44),
            65 => Some(Self::ML_DSA_65),
            87 => Some(Self::ML_DSA_87),
            _ => None,
        }
    }

    fn z_bits(&self) -> u32 {
        self.gamma1_bits + 1
    }

    fn w1_bits(&self) -> u32 {
        if self.gamma2 == (Q - 1) / 32 {
            4
        } else {
            6
        }
    }

    fn pk_len(&self) -> usize {
        32 + self.k * 320
    }

    /// Length of [`expand_public_key`]'s output.
    const fn expanded_len(&self) -> usize {
        64 + (self.k * self.l + self.k) * POLY_BYTES
    }

    fn sig_len(&self) -> usize {
        self.c_tilde_bytes + self.l * 32 * self.z_bits() as usize + self.omega + self.k
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Poly([i32; N]);

const ZERO: Poly = Poly([0; N]);

// `Poly::pairs` and `lanes_as_bytes` reinterpret little-endian lanes as
// smaller words.
const _: () = assert!(cfg!(target_endian = "little"));

impl Poly {
    /// Coefficients `2i` (low half) and `2i + 1` (high half) as one word, so
    /// guest code moves them with one doubleword access instead of two
    /// multi-row narrow ones.
    fn pairs(&self) -> &[u64; N / 2] {
        // SAFETY: `Poly` is `repr(C, align(8))` over 1024 bytes, every bit
        // pattern is valid for both types, and the borrow is carried over.
        unsafe { &*(self as *const Poly).cast::<[u64; N / 2]>() }
    }

    fn pairs_mut(&mut self) -> &mut [u64; N / 2] {
        // SAFETY: as in `pairs`, with the exclusive borrow carried over.
        unsafe { &mut *(self as *mut Poly).cast::<[u64; N / 2]>() }
    }

    /// The coefficients as little-endian `i32` words.
    fn as_bytes(&self) -> &[u8; POLY_BYTES] {
        // SAFETY: as in `pairs`; `u8` has no alignment requirement.
        unsafe { &*(self as *const Poly).cast::<[u8; POLY_BYTES]>() }
    }

    /// Overwrites the coefficients with little-endian `i32` words, copied
    /// with one `memcpy` whatever the alignment of `bytes`.
    fn load(&mut self, bytes: &[u8]) {
        // SAFETY: as in `as_bytes`, with the exclusive borrow carried over;
        // every bit pattern is a valid `i32`.
        unsafe { &mut *(self as *mut Poly).cast::<[u8; POLY_BYTES]>() }.copy_from_slice(bytes);
    }
}

const POLY_BYTES: usize = 4 * N;

fn pair(lo: i32, hi: i32) -> u64 {
    u64::from(lo as u32) | (u64::from(hi as u32) << 32)
}

fn lanes_as_bytes(lanes: &[u64]) -> &[u8] {
    // SAFETY: `u8` has no alignment or validity requirement, the length is
    // the lanes' byte length, and the borrow is carried over.
    unsafe { core::slice::from_raw_parts(lanes.as_ptr().cast(), core::mem::size_of_val(lanes)) }
}

/// Four little-endian `BITS`-bit fields per `GROUP = BITS / 2` bytes, in
/// the bit order of FIPS 204 SimpleBitPack and BitPack. Each group is read
/// with byte loads and constant shifts, which suits the guest better than a
/// general bit reader.
fn unpack4<const BITS: u32, const GROUP: usize>(
    bytes: &[u8],
) -> impl Iterator<Item = [u32; 4]> + '_ {
    const { assert!(4 * BITS as usize == 8 * GROUP && GROUP <= 16 && 3 * BITS < 64) };
    let mask = (1u64 << BITS) - 1;
    bytes.as_chunks::<GROUP>().0.iter().map(move |group| {
        let (low, high) = group.split_at(GROUP.min(8));
        let mut lo = 0u64;
        for (i, &byte) in low.iter().enumerate() {
            lo |= u64::from(byte) << (8 * i);
        }
        let mut hi = 0u64;
        for (i, &byte) in high.iter().enumerate() {
            hi |= u64::from(byte) << (8 * i);
        }
        [
            lo & mask,
            (lo >> BITS) & mask,
            (lo >> (2 * BITS)) & mask,
            ((lo >> (3 * BITS)) | (hi << (64 - 3 * BITS))) & mask,
        ]
        .map(|value| value as u32)
    })
}

/// Packs `bits`-wide values into little-endian lanes (FIPS 204 SimpleBitPack
/// order).
struct LanePacker<'a> {
    out: &'a mut [u64],
    len: usize,
    acc: u64,
    filled: u32,
}

impl LanePacker<'_> {
    fn push(&mut self, value: u64, bits: u32) {
        self.acc |= value << self.filled;
        self.filled += bits;
        if self.filled >= 64 {
            self.out[self.len] = self.acc;
            self.len += 1;
            self.filled -= 64;
            self.acc = if self.filled == 0 {
                0
            } else {
                value >> (bits - self.filled)
            };
        }
    }
}

trait Xof: Default {
    type Reader: Squeeze;
    fn absorb(&mut self, data: &[u8]);
    fn finish(self) -> Self::Reader;
}

trait Squeeze {
    fn squeeze(&mut self, out: &mut [u8]);
    /// The next whole rate block as little-endian lanes; only called on a
    /// fresh reader or after whole blocks.
    fn squeeze_lanes(&mut self) -> &[u64];
}

impl<const RATE: usize> Xof for InlineShake<RATE> {
    type Reader = InlineShakeReader<RATE>;
    fn absorb(&mut self, data: &[u8]) {
        self.update(data);
    }
    fn finish(self) -> Self::Reader {
        self.finalize_xof()
    }
}

impl<const RATE: usize> Squeeze for InlineShakeReader<RATE> {
    fn squeeze(&mut self, out: &mut [u8]) {
        InlineShakeReader::squeeze(self, out);
    }
    fn squeeze_lanes(&mut self) -> &[u64] {
        InlineShakeReader::squeeze_lanes(self)
    }
}

/// RustCrypto's SHAKE reader with a lane buffer for [`Squeeze::squeeze_lanes`].
struct SoftReader<const RATE: usize> {
    inner: SoftShakeReader<RATE>,
    lanes: [u64; 25],
}

impl<const RATE: usize> Xof for SoftShake<RATE> {
    type Reader = SoftReader<RATE>;
    fn absorb(&mut self, data: &[u8]) {
        self.update(data);
    }
    fn finish(self) -> Self::Reader {
        SoftReader {
            inner: self.finalize_xof(),
            lanes: [0; 25],
        }
    }
}

impl<const RATE: usize> Squeeze for SoftReader<RATE> {
    fn squeeze(&mut self, out: &mut [u8]) {
        self.inner.read(out);
    }
    fn squeeze_lanes(&mut self) -> &[u64] {
        let mut block = [0u8; 200];
        self.inner.read(&mut block[..RATE]);
        for (lane, bytes) in self.lanes.iter_mut().zip(block[..RATE].as_chunks::<8>().0) {
            *lane = u64::from_le_bytes(*bytes);
        }
        &self.lanes[..RATE / 8]
    }
}

/// The primitives the inlines replace.
trait Backend {
    type Shake128: Xof;
    type Shake256: Xof;
    /// Canonical FIPS 204 NTT of a polynomial with coefficients in `(-q, q)`.
    fn ntt(a: &mut Poly);
    /// `2^32 * NTT^-1` of canonical NTT-domain coefficients, canonical.
    fn inv_ntt(a: &mut Poly);
    /// Overwrites `acc` with `sum(lhs[j] * rhs[j]) * 2^-32 mod q`, canonical;
    /// inputs canonical, at most eight products.
    fn dot(acc: &mut Poly, lhs: &[&Poly], rhs: &[&Poly]);
}

/// The baseline: everything the inline backend does, in plain Rust and
/// without the inline crates' portable models, so its cycle count is what the
/// guest pays on `main`. The NTT reuses the inline's Montgomery table and
/// canonical output rather than the reference code's centered zetas, so that
/// both backends produce the same words.
struct Software;

fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(TABLE.pinv);
    ((a - i64::from(t) * i64::from(Q)) >> 32) as i32
}

fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}

impl Backend for Software {
    type Shake128 = SoftShake128;
    type Shake256 = SoftShake256;

    fn ntt(a: &mut Poly) {
        let a = &mut a.0;
        let mut k = 0;
        let mut len = N / 2;
        while len > 0 {
            for start in (0..N).step_by(2 * len) {
                k += 1;
                let zeta = i64::from(TABLE.zetas[k]);
                for j in start..start + len {
                    let t = montgomery_reduce(zeta * i64::from(a[j + len]));
                    a[j + len] = a[j] - t;
                    a[j] += t;
                }
            }
            len >>= 1;
        }
        let scale = i64::from(TABLE.forward_scale);
        for x in a.iter_mut() {
            *x = caddq(montgomery_reduce(scale * i64::from(*x)));
        }
    }

    fn inv_ntt(a: &mut Poly) {
        let a = &mut a.0;
        let mut k = N;
        let mut len = 1;
        while len < N {
            for start in (0..N).step_by(2 * len) {
                k -= 1;
                let zeta = i64::from(TABLE.zetas[k]);
                for j in start..start + len {
                    let diff = a[j + len] - a[j];
                    a[j] += a[j + len];
                    a[j + len] = montgomery_reduce(zeta * i64::from(diff));
                }
            }
            len <<= 1;
        }
        let scale = i64::from(TABLE.inverse_scale);
        for x in a.iter_mut() {
            *x = caddq(montgomery_reduce(scale * i64::from(*x)));
        }
    }

    fn dot(acc: &mut Poly, lhs: &[&Poly], rhs: &[&Poly]) {
        for (i, out) in acc.0.iter_mut().enumerate() {
            let sum = lhs.iter().zip(rhs).fold(0i64, |sum, (a, b)| {
                sum + i64::from(a.0[i]) * i64::from(b.0[i])
            });
            *out = caddq(montgomery_reduce(sum));
        }
    }
}

/// Plain Rust written for the guest's costs, with no inlines: the SHAKE
/// sponge of the Keccak inline crate over [`keccak_f1600_plain`], NTT layers
/// that load and store two coefficients per doubleword, and a dot product
/// over doublewords. It performs the same arithmetic as [`Software`] in the
/// same order, so the two backends produce the same words.
struct Plain;

/// Keccak-f[1600] round constants.
const KECCAK_RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// Keccak-f[1600] in plain Rust, with each round written out lane by lane so
/// that the compiler keeps the lanes in registers and the rotation amounts
/// are constants. `keccak` 0.2.2, which `sha3` and `shake` use here, runs
/// each round as loops over lane indices instead.
fn keccak_f1600_plain(state: &mut [u64; 25]) {
    let mut a = *state;
    for rc in KECCAK_RC {
        let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);
        let b0 = a[0] ^ d0;
        let b1 = (a[6] ^ d1).rotate_left(44);
        let b2 = (a[12] ^ d2).rotate_left(43);
        let b3 = (a[18] ^ d3).rotate_left(21);
        let b4 = (a[24] ^ d4).rotate_left(14);
        let b5 = (a[3] ^ d3).rotate_left(28);
        let b6 = (a[9] ^ d4).rotate_left(20);
        let b7 = (a[10] ^ d0).rotate_left(3);
        let b8 = (a[16] ^ d1).rotate_left(45);
        let b9 = (a[22] ^ d2).rotate_left(61);
        let b10 = (a[1] ^ d1).rotate_left(1);
        let b11 = (a[7] ^ d2).rotate_left(6);
        let b12 = (a[13] ^ d3).rotate_left(25);
        let b13 = (a[19] ^ d4).rotate_left(8);
        let b14 = (a[20] ^ d0).rotate_left(18);
        let b15 = (a[4] ^ d4).rotate_left(27);
        let b16 = (a[5] ^ d0).rotate_left(36);
        let b17 = (a[11] ^ d1).rotate_left(10);
        let b18 = (a[17] ^ d2).rotate_left(15);
        let b19 = (a[23] ^ d3).rotate_left(56);
        let b20 = (a[2] ^ d2).rotate_left(62);
        let b21 = (a[8] ^ d3).rotate_left(55);
        let b22 = (a[14] ^ d4).rotate_left(39);
        let b23 = (a[15] ^ d0).rotate_left(41);
        let b24 = (a[21] ^ d1).rotate_left(2);
        a[0] = b0 ^ (!b1 & b2);
        a[1] = b1 ^ (!b2 & b3);
        a[2] = b2 ^ (!b3 & b4);
        a[3] = b3 ^ (!b4 & b0);
        a[4] = b4 ^ (!b0 & b1);
        a[5] = b5 ^ (!b6 & b7);
        a[6] = b6 ^ (!b7 & b8);
        a[7] = b7 ^ (!b8 & b9);
        a[8] = b8 ^ (!b9 & b5);
        a[9] = b9 ^ (!b5 & b6);
        a[10] = b10 ^ (!b11 & b12);
        a[11] = b11 ^ (!b12 & b13);
        a[12] = b12 ^ (!b13 & b14);
        a[13] = b13 ^ (!b14 & b10);
        a[14] = b14 ^ (!b10 & b11);
        a[15] = b15 ^ (!b16 & b17);
        a[16] = b16 ^ (!b17 & b18);
        a[17] = b17 ^ (!b18 & b19);
        a[18] = b18 ^ (!b19 & b15);
        a[19] = b19 ^ (!b15 & b16);
        a[20] = b20 ^ (!b21 & b22);
        a[21] = b21 ^ (!b22 & b23);
        a[22] = b22 ^ (!b23 & b24);
        a[23] = b23 ^ (!b24 & b20);
        a[24] = b24 ^ (!b20 & b21);
        a[0] ^= rc;
    }
    *state = a;
}

/// Absorbing SHAKE state over [`keccak_f1600_plain`], the sponge of
/// `jolt_inlines_keccak256::Shake`.
struct PlainShake<const RATE: usize> {
    state: [u64; 25],
    offset: usize,
}

/// Squeezing state returned by [`Xof::finish`] on a [`PlainShake`].
struct PlainShakeReader<const RATE: usize> {
    state: [u64; 25],
    offset: usize,
}

impl<const RATE: usize> Default for PlainShake<RATE> {
    fn default() -> Self {
        const { assert!(RATE > 0 && RATE < 200 && RATE.is_multiple_of(8)) };
        Self {
            state: [0; 25],
            offset: 0,
        }
    }
}

impl<const RATE: usize> Xof for PlainShake<RATE> {
    type Reader = PlainShakeReader<RATE>;

    fn absorb(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let aligned = self.offset.is_multiple_of(8);
            if let Some((lane, rest)) = data.split_first_chunk::<8>().filter(|_| aligned) {
                self.state[self.offset / 8] ^= u64::from_le_bytes(*lane);
                self.offset += 8;
                data = rest;
            } else if let Some((&byte, rest)) = data.split_first() {
                self.state[self.offset / 8] ^= u64::from(byte) << (8 * (self.offset % 8));
                self.offset += 1;
                data = rest;
            }
            if self.offset == RATE {
                keccak_f1600_plain(&mut self.state);
                self.offset = 0;
            }
        }
    }

    fn finish(mut self) -> Self::Reader {
        self.state[self.offset / 8] ^= 0x1f << (8 * (self.offset % 8));
        self.state[(RATE - 1) / 8] ^= 0x80 << (8 * ((RATE - 1) % 8));
        keccak_f1600_plain(&mut self.state);
        PlainShakeReader {
            state: self.state,
            offset: 0,
        }
    }
}

impl<const RATE: usize> Squeeze for PlainShakeReader<RATE> {
    fn squeeze(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.offset == RATE {
                keccak_f1600_plain(&mut self.state);
                self.offset = 0;
            }
            let lane = self.state[self.offset / 8].to_le_bytes();
            let start = self.offset % 8;
            let count = (8 - start).min(RATE - self.offset).min(out.len());
            let (head, rest) = out.split_at_mut(count);
            head.copy_from_slice(&lane[start..start + count]);
            self.offset += count;
            out = rest;
        }
    }

    fn squeeze_lanes(&mut self) -> &[u64] {
        assert!(
            self.offset == 0 || self.offset == RATE,
            "squeeze_lanes requires a block boundary"
        );
        if self.offset == RATE {
            keccak_f1600_plain(&mut self.state);
        }
        self.offset = RATE;
        &self.state[..RATE / 8]
    }
}

/// The low and high coefficients of a [`Poly::pairs`] word.
fn halves(pair: u64) -> (i32, i32) {
    (pair as i32, (pair >> 32) as i32)
}

fn mont_mul(zeta: i64, a: i32) -> i32 {
    montgomery_reduce(zeta * i64::from(a))
}

impl Backend for Plain {
    type Shake128 = PlainShake<168>;
    type Shake256 = PlainShake<136>;

    /// [`Software::ntt`] over pairs. Down to distance 2 a butterfly pair
    /// spans two words; at distance 1 each word holds one butterfly, and the
    /// final scaling runs in the same pass.
    fn ntt(a: &mut Poly) {
        let pairs = a.pairs_mut();
        let mut k = 0;
        // `len` counts coefficients, so a block of `2 * len` of them is
        // `len` words.
        let mut len = N / 2;
        while len > 1 {
            for block in pairs.chunks_exact_mut(len) {
                k += 1;
                let zeta = i64::from(TABLE.zetas[k]);
                let (top, bottom) = block.split_at_mut(len / 2);
                for (x, y) in top.iter_mut().zip(bottom) {
                    let (x0, x1) = halves(*x);
                    let (y0, y1) = halves(*y);
                    let t0 = mont_mul(zeta, y0);
                    let t1 = mont_mul(zeta, y1);
                    *y = pair(x0 - t0, x1 - t1);
                    *x = pair(x0 + t0, x1 + t1);
                }
            }
            len >>= 1;
        }
        let scale = i64::from(TABLE.forward_scale);
        for word in pairs.iter_mut() {
            k += 1;
            let (a0, a1) = halves(*word);
            let t = mont_mul(i64::from(TABLE.zetas[k]), a1);
            *word = pair(
                caddq(mont_mul(scale, a0 + t)),
                caddq(mont_mul(scale, a0 - t)),
            );
        }
    }

    /// [`Software::inv_ntt`] over pairs, with the final scaling in the pass
    /// of the last layer.
    fn inv_ntt(a: &mut Poly) {
        let pairs = a.pairs_mut();
        let mut k = N;
        for word in pairs.iter_mut() {
            k -= 1;
            let (a0, a1) = halves(*word);
            *word = pair(a0 + a1, mont_mul(i64::from(TABLE.zetas[k]), a1 - a0));
        }
        let mut len = 2;
        while len < N / 2 {
            for block in pairs.chunks_exact_mut(len) {
                k -= 1;
                let zeta = i64::from(TABLE.zetas[k]);
                let (top, bottom) = block.split_at_mut(len / 2);
                for (x, y) in top.iter_mut().zip(bottom) {
                    let (x0, x1) = halves(*x);
                    let (y0, y1) = halves(*y);
                    *x = pair(x0 + y0, x1 + y1);
                    *y = pair(mont_mul(zeta, y0 - x0), mont_mul(zeta, y1 - x1));
                }
            }
            len <<= 1;
        }
        let zeta = i64::from(TABLE.zetas[k - 1]);
        let scale = i64::from(TABLE.inverse_scale);
        let (top, bottom) = pairs.split_at_mut(N / 4);
        for (x, y) in top.iter_mut().zip(bottom) {
            let (x0, x1) = halves(*x);
            let (y0, y1) = halves(*y);
            *x = pair(
                caddq(mont_mul(scale, x0 + y0)),
                caddq(mont_mul(scale, x1 + y1)),
            );
            *y = pair(
                caddq(mont_mul(scale, mont_mul(zeta, y0 - x0))),
                caddq(mont_mul(scale, mont_mul(zeta, y1 - x1))),
            );
        }
    }

    fn dot(acc: &mut Poly, lhs: &[&Poly], rhs: &[&Poly]) {
        for (i, out) in acc.pairs_mut().iter_mut().enumerate() {
            let (mut sum0, mut sum1) = (0i64, 0i64);
            for (a, b) in lhs.iter().zip(rhs) {
                let (a0, a1) = halves(a.pairs()[i]);
                let (b0, b1) = halves(b.pairs()[i]);
                sum0 += i64::from(a0) * i64::from(b0);
                sum1 += i64::from(a1) * i64::from(b1);
            }
            *out = pair(
                caddq(montgomery_reduce(sum0)),
                caddq(montgomery_reduce(sum1)),
            );
        }
    }
}

struct Inlines;

#[repr(align(8))]
struct Chunk([i32; DOT_LANES]);

static ZERO_CHUNK: Chunk = Chunk([0; DOT_LANES]);

/// Chunk `chunk` of `polys[j]`, or zeros past the end to pad the dot.
fn chunk_or_zero<'a>(polys: &[&'a Poly], j: usize, chunk: usize) -> &'a [i32; DOT_LANES] {
    polys
        .get(j)
        .map_or(&ZERO_CHUNK.0, |p| &p.0.as_chunks::<DOT_LANES>().0[chunk])
}

impl Backend for Inlines {
    type Shake128 = InlineShake128;
    type Shake256 = InlineShake256;

    fn ntt(a: &mut Poly) {
        forward_ntt256(&mut a.0, &TABLE);
    }

    fn inv_ntt(a: &mut Poly) {
        inverse_ntt256(&mut a.0, &TABLE);
    }

    /// `l + 1 <= 8` for every parameter set, so one zero-padded
    /// eight-product dot covers a row.
    fn dot(acc: &mut Poly, lhs: &[&Poly], rhs: &[&Poly]) {
        assert!(lhs.len() <= DOT8_PRODUCTS && rhs.len() == lhs.len());
        for (chunk, out) in acc.0.as_chunks_mut::<DOT_LANES>().0.iter_mut().enumerate() {
            let lhs = core::array::from_fn(|j| chunk_or_zero(lhs, j, chunk));
            let rhs = core::array::from_fn(|j| chunk_or_zero(rhs, j, chunk));
            pointwise_dot64x8(out, lhs, rhs, Q, TABLE.pinv);
        }
    }
}

fn xof<X: Xof>(parts: &[&[u8]]) -> X::Reader {
    let mut xof = X::default();
    for part in parts {
        xof.absorb(part);
    }
    xof.finish()
}

/// `H(parts, 64)` (FIPS 204 SHAKE256 to 64 bytes).
fn h64<B: Backend>(parts: &[&[u8]]) -> [u8; 64] {
    let mut out = [0; 64];
    xof::<B::Shake256>(parts).squeeze(&mut out);
    out
}

/// RejNTTPoly(rho || s || r) (FIPS 204 Algorithm 30). Three lanes hold
/// eight 3-byte candidates; a rate block holds 56, so none straddles blocks.
fn rej_ntt_poly<B: Backend>(rho: &[u8], s: u8, r: u8, out: &mut Poly) {
    let mut reader = xof::<B::Shake128>(&[rho, &[s, r]]);
    let pairs = out.pairs_mut();
    let mut count = 0;
    let mut low = 0u64;
    loop {
        for &[a, b, c] in reader.squeeze_lanes().as_chunks::<3>().0 {
            for candidate in [
                a,
                a >> 24,
                (a >> 48) | (b << 16),
                b >> 8,
                b >> 32,
                (b >> 56) | (c << 8),
                c >> 16,
                c >> 40,
            ] {
                let value = candidate & 0x7f_ffff;
                if value < Q as u64 {
                    if count % 2 == 0 {
                        low = value;
                    } else {
                        pairs[count / 2] = low | (value << 32);
                    }
                    count += 1;
                    if count == N {
                        return;
                    }
                }
            }
        }
    }
}

/// SampleInBall(c_tilde) (FIPS 204 Algorithm 29), canonical coefficients.
fn sample_in_ball<B: Backend>(c_tilde: &[u8], tau: usize) -> Poly {
    let mut reader = xof::<B::Shake256>(&[c_tilde]);
    let mut block = [0; SHAKE256_RATE];
    reader.squeeze(&mut block);
    let mut sign_bytes = [0; 8];
    sign_bytes.copy_from_slice(&block[..8]);
    let signs = u64::from_le_bytes(sign_bytes);
    let mut position = 8;
    let mut c = ZERO;
    for (bit, i) in (N - tau..N).enumerate() {
        let j = loop {
            if position == SHAKE256_RATE {
                reader.squeeze(&mut block);
                position = 0;
            }
            let j = usize::from(block[position]);
            position += 1;
            if j <= i {
                break j;
            }
        };
        c.0[i] = c.0[j];
        c.0[j] = if (signs >> bit) & 1 == 1 { Q - 1 } else { 1 };
    }
    c
}

/// HintBitUnpack (FIPS 204 Algorithm 21): per-row end offsets into the
/// sorted hint index list `y[..omega]`, or `None` when malformed.
fn hint_rows(y: &[u8], params: &Params) -> Option<[usize; MAX_K]> {
    let (indices, ends) = y.split_at(params.omega);
    let mut rows = [0; MAX_K];
    let mut index = 0;
    for (row, &end) in rows.iter_mut().zip(ends) {
        let end = usize::from(end);
        if end < index || end > params.omega {
            return None;
        }
        let first = index;
        while index < end {
            if index > first && indices[index - 1] >= indices[index] {
                return None;
            }
            index += 1;
        }
        *row = end;
    }
    indices[index..].iter().all(|&b| b == 0).then_some(rows)
}

/// HighBits (FIPS 204 Algorithm 37) of a canonical `a`, branch-free, via the
/// Dilithium reference Decompose.
fn high_bits(a: i32, gamma2: i32) -> i32 {
    let a1 = (a + 127) >> 7;
    if gamma2 == (Q - 1) / 32 {
        ((a1 * 1025 + (1 << 21)) >> 22) & 15
    } else {
        let a1 = (a1 * 11275 + (1 << 23)) >> 24;
        a1 ^ (((43 - a1) >> 31) & a1)
    }
}

/// UseHint (FIPS 204 Algorithm 40) of a canonical `a`.
fn use_hint(a: i32, hint: bool, gamma2: i32) -> i32 {
    let a1 = high_bits(a, gamma2);
    if !hint {
        return a1;
    }
    let mut a0 = a - a1 * 2 * gamma2;
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    let m = (Q - 1) / (2 * gamma2);
    if a0 > 0 {
        if a1 == m - 1 {
            0
        } else {
            a1 + 1
        }
    } else if a1 == 0 {
        m - 1
    } else {
        a1 - 1
    }
}

/// The public key as verification reads it.
#[derive(Clone, Copy)]
enum Key<'a> {
    /// The encoded key `rho || t1` (FIPS 204 pkEncode); verification samples
    /// `A_hat` and transforms `t1` itself.
    Encoded(&'a [u8]),
    /// The output of [`expand_public_key`].
    Expanded(&'a [u8]),
}

impl Key<'_> {
    fn len_ok(&self, params: &Params) -> bool {
        match *self {
            Key::Encoded(pk) => pk.len() == params.pk_len(),
            Key::Expanded(expanded) => expanded.len() == params.expanded_len(),
        }
    }
}

/// `NTT(-t1 * 2^d)` of one 320-byte row of the encoded `t1`. The input
/// `-(t1 * 2^d)` lies in `(-q, 0]`, inside the NTT's input domain.
fn t1_row_ntt<B: Backend>(t1_enc: &[u8], out: &mut Poly) {
    let pairs = out.pairs_mut().as_chunks_mut::<2>().0;
    for (pairs, values) in pairs.iter_mut().zip(unpack4::<10, 5>(t1_enc)) {
        let [a, b, c, d] = values.map(|t1| -((t1 as i32) << D));
        *pairs = [pair(a, b), pair(c, d)];
    }
    B::ntt(out);
}

/// Unpacks one polynomial of `z` (FIPS 204 BitUnpack with `a = gamma1 - 1`,
/// `b = gamma1`) and reports whether every coefficient satisfies
/// `|z| < gamma1 - beta`.
fn unpack_z<const BITS: u32, const GROUP: usize>(
    bytes: &[u8],
    poly: &mut Poly,
    gamma1: i32,
    bound: u32,
) -> bool {
    let mut in_range = true;
    let pairs = poly.pairs_mut().as_chunks_mut::<2>().0;
    for (pairs, values) in pairs.iter_mut().zip(unpack4::<BITS, GROUP>(bytes)) {
        let [a, b, c, d] = values.map(|value| gamma1 - value as i32);
        in_range &= (a.unsigned_abs() < bound)
            & (b.unsigned_abs() < bound)
            & (c.unsigned_abs() < bound)
            & (d.unsigned_abs() < bound);
        *pairs = [pair(a, b), pair(c, d)];
    }
    in_range
}

/// A decoded signature whose hint is well formed and whose `z` satisfies the
/// verifier's bound.
struct Signature<'a> {
    c_tilde: &'a [u8],
    z: [Poly; MAX_L],
    /// Sorted hint positions, row `r` spanning `hint_ends[r - 1]..hint_ends[r]`.
    hint_indices: &'a [u8],
    hint_ends: [usize; MAX_K],
}

/// sigDecode (FIPS 204 Algorithm 27) together with the `||z||_inf < gamma1 -
/// beta` check of Algorithm 8. `None` when the length is wrong, the hint is
/// malformed (Algorithm 21) or `z` is out of range; each of those makes
/// verification return false.
fn decode_signature<'a>(params: &Params, sig: &'a [u8]) -> Option<Signature<'a>> {
    if sig.len() != params.sig_len() {
        return None;
    }
    let (c_tilde, rest) = sig.split_at(params.c_tilde_bytes);
    let z_poly_bytes = 32 * params.z_bits() as usize;
    let (z_bytes, hint_bytes) = rest.split_at(params.l * z_poly_bytes);
    let hint_ends = hint_rows(hint_bytes, params)?;
    let gamma1 = 1 << params.gamma1_bits;
    let bound = (gamma1 - params.beta) as u32;
    let mut z = [ZERO; MAX_L];
    let mut in_range = true;
    for (poly, bytes) in z[..params.l]
        .iter_mut()
        .zip(z_bytes.chunks_exact(z_poly_bytes))
    {
        // FIPS 204 sets gamma1 to 2^17 (ML-DSA-44) or 2^19 (ML-DSA-65, -87).
        in_range &= if params.gamma1_bits == 17 {
            unpack_z::<18, 9>(bytes, poly, gamma1, bound)
        } else {
            unpack_z::<20, 10>(bytes, poly, gamma1, bound)
        };
    }
    in_range.then_some(Signature {
        c_tilde,
        z,
        hint_indices: &hint_bytes[..params.omega],
        hint_ends,
    })
}

/// FIPS 204 verification of `sig` on `message` under `key` (Algorithm 8
/// after the interface's `M'` formatting). `A_hat` is generated or loaded one
/// row at a time, so the working set is `l + 3` polynomials rather than the
/// `k * l` matrix.
fn verify<B: Backend>(params: &Params, key: Key<'_>, message: &Message<'_>, sig: &[u8]) -> bool {
    if !key.len_ok(params) {
        return false;
    }
    let (k, l) = (params.k, params.l);

    start_cycle_tracking("decode_and_hash");
    let Some(Signature {
        c_tilde,
        mut z,
        hint_indices,
        hint_ends,
    }) = decode_signature(params, sig)
    else {
        end_cycle_tracking("decode_and_hash");
        return false;
    };
    let Some(mu) = message_representative::<B>(key, message) else {
        end_cycle_tracking("decode_and_hash");
        return false;
    };
    let c = sample_in_ball::<B>(c_tilde, params.tau);
    end_cycle_tracking("decode_and_hash");

    start_cycle_tracking("ntt_z_c");
    for poly in &mut z[..l] {
        B::ntt(poly);
    }
    let mut c_hat = c;
    B::ntt(&mut c_hat);
    end_cycle_tracking("ntt_z_c");

    let bits = params.w1_bits();
    let mut w1 = [0u64; MAX_W1_BYTES / 8];
    let mut packer = LanePacker {
        out: &mut w1,
        len: 0,
        acc: 0,
        filled: 0,
    };
    let mut hint_start = 0;
    let mut a_row = [ZERO; MAX_L];
    let mut neg_t1_hat = ZERO;
    let mut w = ZERO;
    for r in 0..k {
        start_cycle_tracking("expand_a_row");
        match key {
            Key::Encoded(pk) => {
                for (s, poly) in a_row[..l].iter_mut().enumerate() {
                    rej_ntt_poly::<B>(&pk[..32], s as u8, r as u8, poly);
                }
            }
            Key::Expanded(expanded) => {
                let row = &expanded[64 + r * l * POLY_BYTES..];
                for (poly, bytes) in a_row[..l].iter_mut().zip(row.as_chunks::<POLY_BYTES>().0) {
                    poly.load(bytes);
                }
            }
        }
        end_cycle_tracking("expand_a_row");

        start_cycle_tracking("row_arithmetic");
        // A_hat * z_hat + c_hat * NTT(-t1 * 2^d) is one dot product.
        match key {
            Key::Encoded(pk) => {
                t1_row_ntt::<B>(&pk[32 + 320 * r..32 + 320 * (r + 1)], &mut neg_t1_hat)
            }
            Key::Expanded(expanded) => {
                let at = 64 + (k * l + r) * POLY_BYTES;
                neg_t1_hat.load(&expanded[at..at + POLY_BYTES]);
            }
        }
        let mut lhs = [&ZERO; MAX_L + 1];
        let mut rhs = [&ZERO; MAX_L + 1];
        for j in 0..l {
            lhs[j] = &a_row[j];
            rhs[j] = &z[j];
        }
        lhs[l] = &c_hat;
        rhs[l] = &neg_t1_hat;
        B::dot(&mut w, &lhs[..=l], &rhs[..=l]);
        B::inv_ntt(&mut w);
        end_cycle_tracking("row_arithmetic");

        start_cycle_tracking("use_hint_row");
        // UseHint without a hint is HighBits, and a row's hint indices are
        // strictly increasing (`hint_rows` rejects any other order), so the
        // loop takes the hint branch only at the next hinted index.
        let hint_end = hint_ends[r];
        let mut hints = hint_indices[hint_start..hint_end].iter();
        let mut next = hints.next().map_or(N, |&j| usize::from(j));
        hint_start = hint_end;
        for (i, &coefficients) in w.pairs().iter().enumerate() {
            let (lo, hi) = halves(coefficients);
            let mut w1_lo = high_bits(lo, params.gamma2);
            let mut w1_hi = high_bits(hi, params.gamma2);
            if next < 2 * i + 2 {
                if next == 2 * i {
                    w1_lo = use_hint(lo, true, params.gamma2);
                    next = hints.next().map_or(N, |&j| usize::from(j));
                }
                if next == 2 * i + 1 {
                    w1_hi = use_hint(hi, true, params.gamma2);
                    next = hints.next().map_or(N, |&j| usize::from(j));
                }
            }
            packer.push(w1_lo as u64 | ((w1_hi as u64) << bits), 2 * bits);
        }
        end_cycle_tracking("use_hint_row");
    }
    let w1_lanes = packer.len;

    start_cycle_tracking("challenge");
    let mut c_tilde_prime = [0u8; 64];
    xof::<B::Shake256>(&[&mu, lanes_as_bytes(&w1[..w1_lanes])])
        .squeeze(&mut c_tilde_prime[..params.c_tilde_bytes]);
    let accepted = c_tilde_prime[..params.c_tilde_bytes] == *c_tilde;
    end_cycle_tracking("challenge");
    accepted
}

/// Verifies `sig` on `message` under `pk` for ML-DSA-`level` (44, 65 or 87)
/// with the portable backend; any other `level` verifies false.
pub fn verify_software(level: u8, pk: &[u8], message: &Message<'_>, sig: &[u8]) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Software>(&params, Key::Encoded(pk), message, sig))
}

/// [`verify_software`] with the [`Plain`] backend: no inlines, with SHAKE,
/// the NTT and the dot product written for the guest.
pub fn verify_plain(level: u8, pk: &[u8], message: &Message<'_>, sig: &[u8]) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Plain>(&params, Key::Encoded(pk), message, sig))
}

/// [`verify_software`] with the inline backend. Off RISC-V the inlines run
/// their portable models; the Keccak inline needs its `host` feature there.
pub fn verify_inlines(level: u8, pk: &[u8], message: &Message<'_>, sig: &[u8]) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Inlines>(&params, Key::Encoded(pk), message, sig))
}

/// Size of the public issuer key in the ML-DSA-44 presentation guest.
pub const MLDSA44_EXPANDED_KEY_BYTES: usize = Params::ML_DSA_44.expanded_len();

/// Length of [`expand_public_key`]'s output for ML-DSA-`level`, or `None`
/// for an unknown level. ML-DSA-44 gives 20,544 bytes.
pub fn expanded_key_len(level: u8) -> Option<usize> {
    Params::from_level(level).map(|params| params.expanded_len())
}

/// Writes the parts of ML-DSA-`level` verification that depend only on the
/// public key `pk` to `out`: `tr = H(pk, 64)`, then `A_hat = ExpandA(rho)`
/// row by row, then `NTT(-t1 * 2^d)` row by row, each polynomial as 256
/// canonical coefficients in little-endian `i32` words. Returns false, and
/// leaves `out` unspecified, when the level is unknown or a length is wrong.
///
/// This runs natively, for a relying party that trusts `pk`. The guest takes
/// the result as public input and trusts it: an expanded key that did not
/// come from this function describes no valid key, so the relying party must
/// compute it from the key itself rather than accept it from the prover.
pub fn expand_public_key(level: u8, pk: &[u8], out: &mut [u8]) -> bool {
    let Some(params) = Params::from_level(level) else {
        return false;
    };
    if pk.len() != params.pk_len() || out.len() != params.expanded_len() {
        return false;
    }
    let (tr, polys) = out.split_at_mut(64);
    tr.copy_from_slice(&h64::<Software>(&[pk]));
    let (a_hat, t1_hat) = polys.split_at_mut(params.k * params.l * POLY_BYTES);
    let mut poly = ZERO;
    for (i, bytes) in a_hat.as_chunks_mut::<POLY_BYTES>().0.iter_mut().enumerate() {
        let (r, s) = (i / params.l, i % params.l);
        rej_ntt_poly::<Software>(&pk[..32], s as u8, r as u8, &mut poly);
        *bytes = *poly.as_bytes();
    }
    for (t1_enc, bytes) in pk[32..]
        .as_chunks::<320>()
        .0
        .iter()
        .zip(t1_hat.as_chunks_mut::<POLY_BYTES>().0)
    {
        t1_row_ntt::<Software>(t1_enc, &mut poly);
        *bytes = *poly.as_bytes();
    }
    true
}

/// [`verify_software`] against an expanded key from [`expand_public_key`].
pub fn verify_expanded_software(
    level: u8,
    expanded: &[u8],
    message: &Message<'_>,
    sig: &[u8],
) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Software>(&params, Key::Expanded(expanded), message, sig))
}

/// [`verify_plain`] against an expanded key from [`expand_public_key`].
pub fn verify_expanded_plain(
    level: u8,
    expanded: &[u8],
    message: &Message<'_>,
    sig: &[u8],
) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Plain>(&params, Key::Expanded(expanded), message, sig))
}

/// [`verify_inlines`] against an expanded key from [`expand_public_key`].
pub fn verify_expanded_inlines(
    level: u8,
    expanded: &[u8],
    message: &Message<'_>,
    sig: &[u8],
) -> bool {
    Params::from_level(level)
        .is_some_and(|params| verify::<Inlines>(&params, Key::Expanded(expanded), message, sig))
}

#[cfg(test)]
mod tests;
