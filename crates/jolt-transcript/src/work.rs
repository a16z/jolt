//! Work counters for tests that bound transcript and digest costs.

#[cfg(feature = "transcript-keccak")]
pub use counted_keccak::CountingKeccak;
use std::cell::RefCell;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::sync::Arc;

#[cfg(feature = "transcript-keccak")]
mod counted_keccak;

use shake::digest::{ExtendableOutput, Update, XofReader};
use shake::{Shake128 as Shake128Core, Shake128Reader};
use spongefish::instantiations::XofRate;

/// Work performed by one public sponge, for tests that bound transcript cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneWork {
    /// Calls to the session initializer (zero for `Default`).
    pub initializations: u64,
    /// Absorb calls, including empty calls and the session initializer.
    pub absorb_calls: u64,
    /// Empty absorb calls, which change no sponge state.
    pub empty_absorbs: u64,
    /// Bytes passed to the primitive's absorb operation.
    pub absorbed_bytes: u64,
    /// Squeeze calls, including empty calls.
    pub squeeze_calls: u64,
    /// Empty squeeze calls, which change no sponge state.
    pub empty_squeezes: u64,
    /// Bytes returned by the primitive's squeeze operation.
    pub squeezed_bytes: u64,
    /// Actual Keccak-f[1600] invocations on this instance.
    pub permutations: u64,
}

/// Actual digest work observed in a bounded scope on the current thread.
///
/// Tests can use this report to bound the cost of digesting statements and keys.
/// It includes `CountingDigestHasher`, public identity SHAKE128, and completed static
/// commitment transcripts on the current thread. Updates count eager full-block work
/// immediately. Finalization counts padding. Imported state and unfinished
/// lifetimes are reported explicitly, including clones and cross-scope use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DigestWork {
    /// Number of finalized digest invocations.
    pub finalized_hashes: u64,
    /// Distinct observed input lifetimes, including clones on their first action.
    pub started_hashes: u64,
    /// Observed input lifetimes without a finalization in this scope.
    /// Includes reset, abandoned and escaped hash states.
    pub unfinished_hashes: u64,
    /// Lifetimes first observed with nonempty inherited input (clone or cross-scope).
    pub imported_hashes: u64,
    /// Input bytes updated during the scope, including unfinished hashes.
    pub absorbed_bytes: u64,
    /// Actual eager full-block and final padding Keccak-f invocations.
    pub permutations: u64,
    /// Complete input lengths, in finalization order, to check how inputs were framed.
    pub input_lengths: Vec<u64>,
    /// Completed public identity SHAKE128 invocations.
    pub shake_hashes: u64,
    /// SHAKE input/reader lifetimes observed during the scope.
    pub shake_started_hashes: u64,
    /// Observed SHAKE lifetimes without reader completion in this scope.
    pub shake_unfinished_hashes: u64,
    /// SHAKE lifetimes first observed with inherited input or a finalized reader.
    pub shake_imported_hashes: u64,
    /// SHAKE input bytes updated in scope, including unfinished hashers.
    pub shake_absorbed_bytes: u64,
    /// SHAKE output bytes read in scope, including escaped readers.
    pub shake_squeezed_bytes: u64,
    /// SHAKE128's eager absorb and lazy squeeze Keccak-f invocations.
    pub shake_permutations: u64,
    /// Public identity SHAKE128 input/output lengths, in completion order.
    pub shake_lengths: Vec<(u64, u64)>,
    /// Work for completed static commitment transcripts, in recording order.
    /// These are separate from a proof's main transcript and include initialization.
    pub public_static_transcripts: Vec<LaneWork>,
}

/// A nested recording request failed because the current thread is already recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DigestRecordingActive;

impl Display for DigestRecordingActive {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str("digest recording is already active on this thread")
    }
}

impl Error for DigestRecordingActive {}

struct Recording {
    id: Arc<()>,
    work: DigestWork,
}

impl Recording {
    fn observe(&mut self, scope: &mut Option<Arc<()>>, inherited: bool, shake: bool) {
        if scope.as_ref().is_some_and(|old| Arc::ptr_eq(old, &self.id)) {
            return;
        }
        *scope = Some(self.id.clone());
        if shake {
            self.work.shake_started_hashes += 1;
            self.work.shake_imported_hashes += u64::from(inherited);
        } else {
            self.work.started_hashes += 1;
            self.work.imported_hashes += u64::from(inherited);
        }
    }
}

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

fn with_recording(run: impl FnOnce(&mut Recording)) {
    // A reader stored in thread-local storage can drop after the recorder.
    let _recorded = RECORDING.try_with(|recording| {
        if let Some(recording) = recording.borrow_mut().as_mut() {
            run(recording);
        }
    });
}

struct RecordingGuard;

impl Drop for RecordingGuard {
    fn drop(&mut self) {
        RECORDING.with(|recording| {
            let _ = recording.borrow_mut().take();
        });
    }
}

/// Execute `f` and report actual digest work on this thread during the call.
///
/// Nested scopes return an error without running `f` or disturbing their owner.
/// Unwinding clears the scope. Full-block work is recorded even if a hasher is
/// abandoned. Callers must inspect unfinished/imported lifetimes when requiring
/// a self-contained hash inventory.
pub fn record_digest_work<R>(
    f: impl FnOnce() -> R,
) -> Result<(R, DigestWork), DigestRecordingActive> {
    RECORDING.with(|recording| {
        let mut recording = recording.borrow_mut();
        if recording.is_some() {
            return Err(DigestRecordingActive);
        }
        *recording = Some(Recording {
            id: Arc::new(()),
            work: DigestWork::default(),
        });
        Ok(())
    })?;
    let _guard = RecordingGuard;
    let result = f();
    let mut work = RECORDING
        .with(|recording| recording.borrow_mut().take())
        .ok_or(DigestRecordingActive)?
        .work;
    work.unfinished_hashes = work.started_hashes - work.finalized_hashes;
    work.shake_unfinished_hashes = work.shake_started_hashes - work.shake_hashes;
    Ok((result, work))
}

/// Includes an independent commitment transcript in the active digest report.
/// Record its work after the commitment completes.
pub fn record_static_transcript(lane_work: LaneWork) {
    with_recording(|recording| recording.work.public_static_transcripts.push(lane_work));
}

pub(crate) fn record_digest_update(scope: &mut Option<Arc<()>>, before: u64, bytes: u64) {
    with_recording(|recording| {
        recording.observe(scope, before != 0, false);
        recording.work.absorbed_bytes += bytes;
        recording.work.permutations += (before + bytes) / 136 - before / 136;
    });
}

pub(crate) fn record_finalized_digest(scope: &mut Option<Arc<()>>, bytes: u64) {
    with_recording(|recording| {
        recording.observe(scope, bytes != 0, false);
        recording.work.finalized_hashes += 1;
        recording.work.permutations += 1;
        recording.work.input_lengths.push(bytes);
    });
}

fn record_identity_absorb(scope: &mut Option<Arc<()>>, before: u64, bytes: u64) {
    with_recording(|recording| {
        recording.observe(scope, before != 0, true);
        recording.work.shake_absorbed_bytes += bytes;
        recording.work.shake_permutations += (before + bytes) / 168 - before / 168;
    });
}

fn record_identity_read(scope: &mut Option<Arc<()>>, before: u64, bytes: u64) {
    with_recording(|recording| {
        recording.observe(scope, true, true);
        recording.work.shake_squeezed_bytes += bytes;
        recording.work.shake_permutations += (before + bytes).div_ceil(168) - before.div_ceil(168);
    });
}

fn record_identity_hash(scope: &mut Option<Arc<()>>, input_bytes: u64, output_bytes: u64) {
    with_recording(|recording| {
        recording.observe(scope, true, true);
        recording.work.shake_hashes += 1;
        recording
            .work
            .shake_lengths
            .push((input_bytes, output_bytes));
    });
}

/// SHAKE128 with work recording for public identifiers such as session IDs.
/// Tests use it in place of the ordinary SHAKE128 hasher to count the input
/// and output bytes and the permutations needed to derive those identifiers.
#[derive(Default)]
pub struct IdentityHasher {
    inner: Shake128Core,
    input_bytes: u64,
    scope: Option<Arc<()>>,
}

impl Clone for IdentityHasher {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            input_bytes: self.input_bytes,
            scope: None,
        }
    }
}

impl Update for IdentityHasher {
    fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
        record_identity_absorb(&mut self.scope, self.input_bytes, data.len() as u64);
        self.input_bytes += data.len() as u64;
    }
}

impl ExtendableOutput for IdentityHasher {
    type Reader = IdentityReader;

    fn finalize_xof(mut self) -> Self::Reader {
        // Finalization pads without permuting; an untouched reader can escape this scope.
        with_recording(|recording| {
            recording.observe(&mut self.scope, self.input_bytes != 0, true);
        });
        IdentityReader {
            inner: self.inner.finalize_xof(),
            input_bytes: self.input_bytes,
            output_bytes: 0,
            scope: self.scope,
        }
    }
}

impl XofRate for IdentityHasher {
    const RATE: usize = 168;
}

/// SHAKE128 reader that counts bytes as tests read them and records the
/// completed invocation on drop. A reader that crosses scopes is counted
/// as unfinished in its original scope.
pub struct IdentityReader {
    inner: Shake128Reader,
    input_bytes: u64,
    output_bytes: u64,
    scope: Option<Arc<()>>,
}

impl XofReader for IdentityReader {
    fn read(&mut self, output: &mut [u8]) {
        self.inner.read(output);
        record_identity_read(&mut self.scope, self.output_bytes, output.len() as u64);
        self.output_bytes += output.len() as u64;
    }
}

impl Drop for IdentityReader {
    fn drop(&mut self) {
        record_identity_hash(&mut self.scope, self.input_bytes, self.output_bytes);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use sha3::Digest;

    use super::*;
    use crate::{CountingDigestHasher, DigestHasher};

    #[test]
    fn identity_shake_counts_split_reads_and_preserves_fips_empty_vector() {
        use shake::digest::{ExtendableOutput, Update as ShakeUpdate, XofReader};

        let ((first, rest), work) = record_digest_work(|| {
            let mut hasher = IdentityHasher::default();
            ShakeUpdate::update(&mut hasher, &[]);
            let mut reader = hasher.finalize_xof();
            let mut first = [0; 32];
            let mut rest = [0; 137];
            reader.read(&mut first);
            reader.read(&mut rest);
            (first, rest)
        })
        .unwrap();
        assert_eq!(
            first,
            [
                0x7f, 0x9c, 0x2b, 0xa4, 0xe8, 0x8f, 0x82, 0x7d, 0x61, 0x60, 0x45, 0x50, 0x76, 0x05,
                0x85, 0x3e, 0xd7, 0x3b, 0x80, 0x93, 0xf6, 0xef, 0xbc, 0x88, 0xeb, 0x1a, 0x6e, 0xac,
                0xfa, 0x66, 0xef, 0x26,
            ]
        );
        assert_eq!(work.shake_hashes, 1);
        assert_eq!(work.shake_absorbed_bytes, 0);
        assert_eq!(work.shake_squeezed_bytes, 169);
        assert_eq!(work.shake_permutations, 2);
        assert_eq!(work.shake_lengths, [(0, 169)]);
        let mut direct = Shake128Core::default().finalize_xof();
        let mut whole = [0; 169];
        direct.read(&mut whole);
        assert_eq!(
            whole.as_slice(),
            [first.as_slice(), rest.as_slice()].concat()
        );
    }

    #[test]
    fn finalized_digest_work_includes_padding_and_rate_boundaries() {
        let ((), work) = record_digest_work(|| {
            for length in [0, 135, 136, 137, 271, 272] {
                let mut hash = CountingDigestHasher::new();
                Digest::update(&mut hash, vec![0; length]);
                assert_eq!(hash.finalize(), DigestHasher::digest(vec![0; length]));
            }
        })
        .unwrap();
        assert_eq!(work.finalized_hashes, 6);
        assert_eq!(work.absorbed_bytes, 951);
        assert_eq!(work.permutations, 11);
        assert_eq!(work.input_lengths, [0, 135, 136, 137, 271, 272]);
    }

    #[test]
    fn digest_scope_rejects_nesting_and_counts_unfinished_eager_work() {
        let ((), work) = record_digest_work(|| {
            let mut unfinished = CountingDigestHasher::new();
            Digest::update(&mut unfinished, [0; 200]);
            assert!(record_digest_work(|| CountingDigestHasher::digest([])).is_err());
            let _ = CountingDigestHasher::digest([0; 1]);
        })
        .unwrap();
        assert_eq!(work.input_lengths, [1]);
        assert_eq!(work.absorbed_bytes, 201);
        assert_eq!(work.permutations, 2);
        assert_eq!(work.started_hashes, 2);
        assert_eq!(work.unfinished_hashes, 1);
        let ((), empty) = record_digest_work(|| ()).unwrap();
        assert_eq!(empty, DigestWork::default());
    }

    #[test]
    fn digest_clones_resets_and_cross_scope_state_charge_only_actual_work() {
        let ((), work) = record_digest_work(|| {
            let mut hasher = CountingDigestHasher::new();
            Digest::update(&mut hasher, [0; 200]);
            let _ = Digest::finalize(hasher.clone());
            Digest::reset(&mut hasher);
            Digest::update(&mut hasher, [0; 1]);
            let _ = Digest::finalize_reset(&mut hasher);
            let _ = Digest::finalize_reset(&mut hasher);
        })
        .unwrap();
        assert_eq!(work.absorbed_bytes, 201);
        assert_eq!(work.permutations, 4);
        assert_eq!(work.input_lengths, [200, 1, 0]);
        assert_eq!(work.started_hashes, 4);
        assert_eq!(work.finalized_hashes, 3);
        assert_eq!(work.unfinished_hashes, 1);
        assert_eq!(work.imported_hashes, 1);

        let mut imported = CountingDigestHasher::new();
        Digest::update(&mut imported, [0; 136]);
        let ((), work) = record_digest_work(|| {
            Digest::update(&mut imported, [0; 1]);
            let _ = Digest::finalize(imported);
        })
        .unwrap();
        assert_eq!(work.absorbed_bytes, 1);
        assert_eq!(work.permutations, 1);
        assert_eq!(work.input_lengths, [137]);
        assert_eq!(work.imported_hashes, 1);
        assert_eq!(work.unfinished_hashes, 0);
    }

    #[test]
    fn unfinished_shake_hashers_and_escaped_readers_preserve_eager_work() {
        let ((), work) = record_digest_work(|| {
            let mut hasher = IdentityHasher::default();
            Update::update(&mut hasher, &[0; 200]);
        })
        .unwrap();
        assert_eq!(work.shake_absorbed_bytes, 200);
        assert_eq!(work.shake_permutations, 1);
        assert_eq!(work.shake_unfinished_hashes, 1);
        assert_eq!(work.shake_hashes, 0);

        let (mut reader, work) = record_digest_work(|| {
            let mut hasher = IdentityHasher::default();
            Update::update(&mut hasher, &[0; 200]);
            let mut reader = hasher.finalize_xof();
            reader.read(&mut [0; 1]);
            reader
        })
        .unwrap();
        assert_eq!(work.shake_permutations, 2);
        assert_eq!(work.shake_squeezed_bytes, 1);
        assert_eq!(work.shake_unfinished_hashes, 1);
        let ((), work) = record_digest_work(|| {
            reader.read(&mut [0; 168]);
            drop(reader);
        })
        .unwrap();
        assert_eq!(work.shake_absorbed_bytes, 0);
        assert_eq!(work.shake_squeezed_bytes, 168);
        assert_eq!(work.shake_permutations, 1);
        assert_eq!(work.shake_lengths, [(200, 169)]);
        assert_eq!(work.shake_imported_hashes, 1);
        assert_eq!(work.shake_unfinished_hashes, 0);
    }

    #[test]
    fn reader_can_outlive_the_thread_local_recorder() {
        thread_local! {
            static SAVED: RefCell<Option<IdentityReader>> = const { RefCell::new(None) };
        }

        std::thread::spawn(|| {
            SAVED.with(|saved| {
                let (reader, _) =
                    record_digest_work(|| IdentityHasher::default().finalize_xof()).unwrap();
                *saved.borrow_mut() = Some(reader);
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn untouched_finalized_shake_reader_is_unfinished_until_later_completion() {
        let (mut reader, work) =
            record_digest_work(|| IdentityHasher::default().finalize_xof()).unwrap();
        assert_eq!(work.shake_started_hashes, 1);
        assert_eq!(work.shake_unfinished_hashes, 1);
        assert_eq!(work.shake_imported_hashes, 0);
        assert_eq!(work.shake_hashes, 0);
        assert_eq!(work.shake_absorbed_bytes, 0);
        assert_eq!(work.shake_squeezed_bytes, 0);
        assert_eq!(work.shake_permutations, 0);
        assert_eq!(work.shake_lengths, [] as [(u64, u64); 0]);

        let (byte, work) = record_digest_work(|| {
            reader.read(&mut []);
            let mut first = [0; 1];
            reader.read(&mut first);
            drop(reader);
            first
        })
        .unwrap();
        assert_eq!(byte, [0x7f]);
        assert_eq!(work.shake_started_hashes, 1);
        assert_eq!(work.shake_unfinished_hashes, 0);
        assert_eq!(work.shake_imported_hashes, 1);
        assert_eq!(work.shake_hashes, 1);
        assert_eq!(work.shake_absorbed_bytes, 0);
        assert_eq!(work.shake_squeezed_bytes, 1);
        assert_eq!(work.shake_permutations, 1);
        assert_eq!(work.shake_lengths, [(0, 1)]);

        let (reader, _) = record_digest_work(|| IdentityHasher::default().finalize_xof()).unwrap();
        let ((), work) = record_digest_work(|| drop(reader)).unwrap();
        assert_eq!(work.shake_started_hashes, 1);
        assert_eq!(work.shake_unfinished_hashes, 0);
        assert_eq!(work.shake_imported_hashes, 1);
        assert_eq!(work.shake_hashes, 1);
        assert_eq!(work.shake_permutations, 0);
        assert_eq!(work.shake_lengths, [(0, 0)]);
    }
}
