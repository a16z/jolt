//! Message encodings for byte-oriented spongefish transcripts.
//!
//! Every absorbed message starts and ends on an eight-byte word boundary.
//! [`BytesMsg`] is a byte string absorbed as an eight-byte little-endian
//! length, the body, then zero padding to the next word. Its NARG form is
//! the length and the body with no padding: [`NargMessage`] sends it so.
//! Counts and other integers are bare `u64` words, which spongefish encodes
//! little-endian. [`protocol_tag`] pads a protocol name to the 32-byte tag
//! that opens a sub-protocol.

use jolt_field::{CanonicalBytes, CanonicalEncoding};
use spongefish::{Encoding, FromNarg, FromUniform, NargReader, VerificationError};

/// Bytes in one absorbed word.
pub const WORD_BYTES: usize = 8;

/// Bytes in a protocol tag: four words.
pub const TAG_BYTES: usize = 32;

/// Stack capacity, a whole number of words, for short absorbed messages.
pub(crate) const INLINE_BYTES: usize = 64;
const _: () = assert!(INLINE_BYTES.is_multiple_of(WORD_BYTES));

/// Zero bytes that pad `len` bytes to the next word.
#[must_use]
pub const fn word_padding(len: usize) -> usize {
    (WORD_BYTES - len % WORD_BYTES) % WORD_BYTES
}

/// `name` zero-padded to a 32-byte protocol tag.
///
/// A tag names a protocol and its version and opens that protocol's part of
/// the transcript. It has a fixed width, so it carries no length. Tags are
/// constants: a name longer than 32 bytes fails const evaluation.
///
/// The zero padding makes names that differ only in trailing NUL bytes, such
/// as `b"x"` and `b"x\0"`, the same tag. Pass a fixed constant name with no
/// NUL bytes; never build a tag from runtime or prover-supplied data.
#[must_use]
pub const fn protocol_tag(name: &[u8]) -> [u8; TAG_BYTES] {
    assert!(name.len() <= TAG_BYTES, "protocol tag exceeds 32 bytes");
    let mut tag = [0u8; TAG_BYTES];
    let mut i = 0;
    while i < name.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "i < name.len() <= 32 == tag.len(); const-evaluated, so an out-of-bounds index fails compilation"
        )]
        {
            tag[i] = name[i];
        }
        i += 1;
    }
    tag
}

/// Length-prefixed byte string, owned (`Vec<u8>`, the default) or borrowed.
///
/// Absorbed as an eight-byte LE length, the body, then zero padding to the
/// next word. The length keeps `BytesMsg(a) ; BytesMsg(b)` distinguishable
/// from `BytesMsg(a||b)` and fixes the number of padding bytes. In the NARG
/// string it is the length and the body, with no padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytesMsg<B = Vec<u8>>(pub B);

impl<B: AsRef<[u8]>> BytesMsg<B> {
    /// Returns the inner bytes.
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_ref()
    }
}

impl From<Vec<u8>> for BytesMsg {
    fn from(v: Vec<u8>) -> Self {
        Self(v)
    }
}

impl<B: AsRef<[u8]>> Encoding for BytesMsg<B> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let body = self.0.as_ref();
        let mut buf = PaddedBuffer::with_capacity(WORD_BYTES + body.len());
        buf.extend(&(body.len() as u64).to_le_bytes());
        buf.extend(body);
        buf.finish()
    }
}

/// Absorbed form of a word-padded message ([`BytesMsg`], [`FieldValues`], or
/// [`encode_values`]): its first `len` bytes on the stack, or a heap buffer
/// when it exceeds [`INLINE_BYTES`].
pub(crate) enum FramedBytes {
    Inline(AlignedBytes<INLINE_BYTES>, usize),
    Heap(Vec<u8>),
}

impl AsRef<[u8]> for FramedBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Inline(bytes, len) => bytes.0.split_at(*len).0,
            Self::Heap(bytes) => bytes,
        }
    }
}

impl Encoding for FramedBytes {
    fn encode(&self) -> impl AsRef<[u8]> {
        self
    }
}

/// Single owner of word-padded concatenation: writes unpadded bytes into an
/// inline stack buffer up to [`INLINE_BYTES`] (spilling to the heap if needed)
/// and zero-pads once at the end to [`WORD_BYTES`].
struct PaddedBuffer {
    inline: AlignedBytes<INLINE_BYTES>,
    len: usize,
    heap: Option<Vec<u8>>,
}

impl PaddedBuffer {
    fn new() -> Self {
        Self {
            inline: AlignedBytes::default(),
            len: 0,
            heap: None,
        }
    }

    fn with_capacity(body_len: usize) -> Self {
        let padded_len = body_len + word_padding(body_len);
        let heap = (padded_len > INLINE_BYTES).then(|| Vec::with_capacity(padded_len));
        Self {
            inline: AlignedBytes::default(),
            len: 0,
            heap,
        }
    }

    fn extend(&mut self, bytes: &[u8]) {
        if let Some(heap) = &mut self.heap {
            heap.extend_from_slice(bytes);
            return;
        }
        let end = self.len + bytes.len();
        if let Some(dst) = self.inline.0.get_mut(self.len..end) {
            dst.copy_from_slice(bytes);
            self.len = end;
        } else {
            let mut heap = Vec::with_capacity(end + word_padding(end));
            heap.extend_from_slice(self.inline.0.split_at(self.len).0);
            heap.extend_from_slice(bytes);
            self.heap = Some(heap);
        }
    }

    fn write_slice(&mut self, len: usize, write: impl FnOnce(&mut [u8])) {
        if let Some(heap) = &mut self.heap {
            let start = heap.len();
            heap.resize(start + len, 0);
            write(heap.split_at_mut(start).1);
            return;
        }
        let end = self.len + len;
        if let Some(dst) = self.inline.0.get_mut(self.len..end) {
            write(dst);
            self.len = end;
        } else {
            let mut heap = Vec::with_capacity(end + word_padding(end));
            heap.extend_from_slice(self.inline.0.split_at(self.len).0);
            let start = heap.len();
            heap.resize(start + len, 0);
            write(heap.split_at_mut(start).1);
            self.heap = Some(heap);
        }
    }

    fn finish(self) -> FramedBytes {
        match self.heap {
            Some(mut heap) => {
                heap.resize(heap.len() + word_padding(heap.len()), 0);
                FramedBytes::Heap(heap)
            }
            None => FramedBytes::Inline(self.inline, self.len + word_padding(self.len)),
        }
    }
}

/// Concatenates the [`Encoding`] of each element in `values` and zero-pads once
/// at the end to [`WORD_BYTES`].
pub(crate) fn encode_values<M: Encoding>(values: &[M]) -> FramedBytes {
    let mut buf = PaddedBuffer::new();
    for value in values {
        buf.extend(value.encode().as_ref());
    }
    buf.finish()
}

#[repr(align(8))]
pub(crate) struct AlignedBytes<const N: usize>(pub(crate) [u8; N]);

impl<const N: usize> Default for AlignedBytes<N> {
    fn default() -> Self {
        Self([0; N])
    }
}

impl<const N: usize> AsMut<[u8]> for AlignedBytes<N> {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl<const N: usize> FromUniform for AlignedBytes<N> {
    type Repr = Self;

    fn from_uniform(tape: Self) -> Self {
        tape
    }
}

impl FromNarg for BytesMsg {
    fn from_narg(reader: &mut NargReader<'_>) -> Result<Self, VerificationError> {
        reader.read_with(|reader| {
            let len_bytes = reader.take_array::<8>()?;
            let len =
                usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|_| VerificationError)?;
            let body = reader.take(len)?;
            Ok(BytesMsg(body.to_vec()))
        })
    }
}

/// A prover message: absorbed as its [`Encoding`], and written to the NARG
/// string by [`write_narg`](Self::write_narg).
///
/// The two forms differ only where the absorbed form pads to a word. The NARG
/// form must be the one the message's [`FromNarg`] reads, so the verifier
/// parses it and absorbs the same [`Encoding`] as the prover.
pub trait NargMessage: Encoding {
    /// Appends the message's NARG form to `narg`.
    fn write_narg(&self, narg: &mut Vec<u8>);
}

impl<B: AsRef<[u8]>> NargMessage for BytesMsg<B> {
    fn write_narg(&self, narg: &mut Vec<u8>) {
        let body = self.0.as_ref();
        narg.extend_from_slice(&(body.len() as u64).to_le_bytes());
        narg.extend_from_slice(body);
    }
}

impl NargMessage for u64 {
    fn write_narg(&self, narg: &mut Vec<u8>) {
        narg.extend_from_slice(&self.to_le_bytes());
    }
}

impl<const N: usize> NargMessage for [u8; N] {
    fn write_narg(&self, narg: &mut Vec<u8>) {
        narg.extend_from_slice(self);
    }
}

/// A run of canonical field elements whose count bound data fixes, as one
/// prover message: absorbed as their canonical little-endian bytes concatenated
/// and zero-padded once at the end to a word (matching
/// [`Transcript::append_values`](crate::Transcript::append_values)), and
/// written to the NARG string without padding.
pub(crate) struct FieldValues<'a, F>(pub(crate) &'a [F]);

impl<F: CanonicalBytes> Encoding for FieldValues<'_, F> {
    fn encode(&self) -> impl AsRef<[u8]> {
        const {
            assert!(
                F::NUM_BYTES > 0,
                "CanonicalBytes::NUM_BYTES must be positive"
            );
        };
        let body_len = self.0.len() * F::NUM_BYTES;
        let mut buf = PaddedBuffer::with_capacity(body_len);
        buf.write_slice(body_len, |out| {
            for (value, dst) in self.0.iter().zip(out.chunks_exact_mut(F::NUM_BYTES)) {
                value.to_bytes_le(dst);
            }
        });
        buf.finish()
    }
}

impl<F: CanonicalBytes> NargMessage for FieldValues<'_, F> {
    fn write_narg(&self, narg: &mut Vec<u8>) {
        const {
            assert!(
                F::NUM_BYTES > 0,
                "CanonicalBytes::NUM_BYTES must be positive"
            );
        };
        if self.0.is_empty() {
            return;
        }
        let start = narg.len();
        let extra = self.0.len() * F::NUM_BYTES;
        narg.resize(start + extra, 0);
        let (_, dst) = narg.split_at_mut(start);
        for (value, chunk) in self.0.iter().zip(dst.chunks_exact_mut(F::NUM_BYTES)) {
            value.to_bytes_le(chunk);
        }
    }
}

/// Parses `len` canonical field elements from `reader`.
///
/// Takes all `len * F::NUM_BYTES` bytes before allocating so a malformed `len`
/// cannot force an unbounded allocation.
pub(crate) fn read_values<F: CanonicalEncoding>(
    reader: &mut NargReader<'_>,
    len: usize,
) -> Result<Vec<F>, VerificationError> {
    const {
        assert!(
            F::NUM_BYTES > 0,
            "CanonicalEncoding::NUM_BYTES must be positive"
        );
    };
    let bytes = len.checked_mul(F::NUM_BYTES).ok_or(VerificationError)?;
    let wire = reader.take(bytes)?;
    wire.chunks_exact(F::NUM_BYTES)
        .map(|chunk| F::from_bytes_le_checked(chunk).ok_or(VerificationError))
        .collect()
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests index fixture data"
)]
mod tests {
    use super::*;
    use crate::transcript::sealed::Sealed;
    use crate::{
        verifier_transcript, ProverInit, ProverState, ProverTranscript, Shake128, Transcript,
        VerifierTranscript,
    };
    use jolt_field::{Prime31Offset19, Ring};

    #[test]
    fn bytes_msg_is_length_prefixed_and_word_padded() {
        let m = BytesMsg(vec![1, 2, 3, 4]);
        let enc = m.encode();
        let bytes = enc.as_ref();
        assert_eq!(bytes.len(), 8 + 8);
        assert_eq!(&bytes[..8], &4u64.to_le_bytes());
        assert_eq!(&bytes[8..12], &[1, 2, 3, 4]);
        assert_eq!(&bytes[12..], &[0; 4]);
        for len in (0usize..=17).chain(55..=65) {
            let body: Vec<u8> = (0..len).map(|i| i as u8 ^ 0xA5).collect();
            let encoded = BytesMsg(&body).encode().as_ref().to_vec();
            assert_eq!(encoded.len(), 8 + len.div_ceil(8) * 8, "length {len}");
            assert_eq!(&encoded[..8], &(len as u64).to_le_bytes());
            assert_eq!(&encoded[8..8 + len], &body[..]);
            assert!(encoded[8 + len..].iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn bytes_msg_narg_form_has_no_padding_and_round_trips() {
        let m = BytesMsg(vec![9u8, 8, 7]);
        let mut narg = Vec::new();
        m.write_narg(&mut narg);
        assert_eq!(narg.len(), 8 + 3);
        assert_eq!(&narg[..8], &3u64.to_le_bytes());
        assert_eq!(&narg[8..], &[9, 8, 7]);
        let mut reader = NargReader::new(&narg);
        assert_eq!(BytesMsg::from_narg(&mut reader).unwrap(), m);
        assert!(reader.read::<u8>().is_err());
    }

    #[test]
    fn borrowed_and_owned_bytes_encode_alike() {
        let owned = BytesMsg(vec![5u8, 6, 7]);
        let borrowed = BytesMsg(&[5u8, 6, 7][..]);
        assert_eq!(owned.encode().as_ref(), borrowed.encode().as_ref());
    }

    #[test]
    fn protocol_tags_pad_to_four_words() {
        let tag = protocol_tag(b"abc");
        assert_eq!(tag.len(), 32);
        assert_eq!(&tag[..3], b"abc");
        assert!(tag[3..].iter().all(|&byte| byte == 0));
        let full = [0x41u8; 32];
        assert_eq!(
            protocol_tag(&full),
            full,
            "a 32-byte name is passed through"
        );
        assert_eq!(word_padding(0), 0);
        assert_eq!(word_padding(1), 7);
        assert_eq!(word_padding(8), 0);
        assert_eq!(word_padding(13), 3);
    }

    #[test]
    fn bytes_msg_narg_rejects_truncation() {
        let m = BytesMsg(vec![9, 8, 7]);
        let mut narg: Vec<u8> = Vec::new();
        m.write_narg(&mut narg);
        let _ = narg.pop();
        let mut reader = NargReader::new(&narg);
        let result = BytesMsg::from_narg(&mut reader);
        assert!(result.is_err());
        assert!(reader.is_poisoned());
        assert!(reader.read::<u8>().is_err());
    }

    #[test]
    fn bytes_msg_narg_rejects_oversized_length() {
        let mut narg = Vec::new();
        narg.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut reader = NargReader::new(&narg);
        let result = BytesMsg::from_narg(&mut reader);
        assert!(result.is_err());
        assert!(reader.is_poisoned());
        assert!(reader.read::<u8>().is_err());
    }

    #[test]
    // A representable length that exceeds the remaining buffer must be
    // rejected by NargReader::take BEFORE the payload
    // copy — the allocation is bounded by the caller-supplied NARG size. If the
    // copy ever moves ahead of the bounds check, this test attempts a 1 TiB
    // allocation and aborts.
    fn rejects_huge_representable_length_without_allocating() {
        let mut narg = Vec::new();
        narg.extend_from_slice(&(1u64 << 40).to_le_bytes());
        narg.extend_from_slice(&[0u8; 16]);
        let mut reader = NargReader::new(&narg);
        assert!(BytesMsg::from_narg(&mut reader).is_err());
        assert!(reader.is_poisoned());
        assert!(reader.read::<u8>().is_err());
    }

    #[test]
    // On 32-bit this exercises the usize::try_from rejection path.
    // On 64-bit it exercises the length-vs-remaining rejection with a
    // length near usize::MAX.
    fn rejects_non_representable_lengths() {
        #[cfg(target_pointer_width = "32")]
        let len: u64 = (u32::MAX as u64) + 1;

        #[cfg(target_pointer_width = "64")]
        let len: u64 = u64::MAX;

        let mut narg = Vec::new();
        narg.extend_from_slice(&len.to_le_bytes());

        let mut reader = NargReader::new(&narg);
        assert!(BytesMsg::from_narg(&mut reader).is_err());
        assert!(reader.is_poisoned());
        assert!(reader.read::<u8>().is_err());
    }

    const SEED: [u8; 32] = [0x5Au8; 32];

    #[test]
    fn send_and_receive_values_round_trip_fp32_odd_length_and_heap() {
        const SESSION: [u8; TAG_BYTES] = protocol_tag(b"transcript/field-values");
        let statement = 42u64;

        let inline_cap = INLINE_BYTES / Prime31Offset19::NUM_BYTES;
        for count in [inline_cap - 1, inline_cap + 1] {
            let values: Vec<Prime31Offset19> = (0..count)
                .map(|i| Prime31Offset19::from_u64(0x1234_5000 + i as u64 * 17))
                .collect();
            let expected_narg: Vec<u8> = values
                .iter()
                .flat_map(CanonicalBytes::to_bytes_le_vec)
                .collect();
            let mut expected_absorbed = expected_narg.clone();
            expected_absorbed.resize(
                expected_absorbed.len() + word_padding(expected_absorbed.len()),
                0,
            );
            assert_eq!(FieldValues(&values).encode().as_ref(), expected_absorbed);

            let mut prover = ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED);
            prover.send_values(&values);
            assert_eq!(prover.narg_string(), expected_narg.as_slice());
            let prover_out = prover.squeeze_array::<32>();

            let mut reference = ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED);
            reference.append_values(&values);
            assert_eq!(prover_out, reference.squeeze_array::<32>());

            let mut verifier =
                verifier_transcript::<Shake128>(&SESSION, &statement, prover.narg_string());
            let received: Vec<Prime31Offset19> = verifier.receive_values(values.len()).unwrap();
            assert_eq!(received, values);
            assert_eq!(verifier.squeeze_array::<32>(), prover_out);
            verifier.check_eof().unwrap();
        }
    }

    #[test]
    fn send_and_receive_values_empty_slice_is_noop() {
        const SESSION: [u8; TAG_BYTES] = protocol_tag(b"transcript/field-values-empty");
        let statement = 7u64;

        let mut prover = ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED);
        let mut untouched = ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED);
        prover.send_values::<Prime31Offset19>(&[]);
        assert_eq!(prover.narg_string(), []);
        assert_eq!(
            prover.squeeze_array::<32>(),
            untouched.squeeze_array::<32>()
        );

        let mut verifier = verifier_transcript::<Shake128>(&SESSION, &statement, &[]);
        let mut untouched_v = verifier_transcript::<Shake128>(&SESSION, &statement, &[]);
        assert_eq!(
            verifier.receive_values::<Prime31Offset19>(0).unwrap(),
            Vec::new()
        );
        assert_eq!(
            verifier.squeeze_array::<32>(),
            untouched_v.squeeze_array::<32>()
        );
        verifier.check_eof().unwrap();
    }

    #[test]
    fn receive_values_rejects_and_poisons_on_malformed_inputs() {
        const SESSION: [u8; TAG_BYTES] = protocol_tag(b"transcript/field-values-err");
        let statement = 9u64;
        let values = [
            Prime31Offset19::from_u64(1),
            Prime31Offset19::from_u64(2),
            Prime31Offset19::from_u64(3),
        ];

        let mut prover = ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED);
        prover.send_values(&values);
        let valid_narg = prover.narg_string().to_vec();

        let mut truncated = verifier_transcript::<Shake128>(
            &SESSION,
            &statement,
            &valid_narg[..valid_narg.len() - 1],
        );
        assert!(truncated.receive_values::<Prime31Offset19>(3).is_err());
        assert!(truncated.receive_values::<Prime31Offset19>(0).is_err());
        assert!(truncated.check_eof().is_err());

        let mut non_canonical_narg = valid_narg.clone();
        non_canonical_narg[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut non_canonical =
            verifier_transcript::<Shake128>(&SESSION, &statement, &non_canonical_narg);
        assert!(non_canonical.receive_values::<Prime31Offset19>(3).is_err());
        assert!(non_canonical.receive_values::<Prime31Offset19>(0).is_err());
        assert!(non_canonical.check_eof().is_err());

        let mut overflow = verifier_transcript::<Shake128>(&SESSION, &statement, &valid_narg);
        assert!(overflow
            .receive_values::<Prime31Offset19>(usize::MAX)
            .is_err());
        assert!(overflow.receive_values::<Prime31Offset19>(0).is_err());
        assert!(overflow.check_eof().is_err());
    }
}
