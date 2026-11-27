//! Rayon-backed deterministic-error index-parallel collection.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

/// The parallel scatter grain of [`par_collect_windows`]: big enough to
/// amortize rayon dispatch, small enough to load-balance skewed work.
const COLLECT_PAR_CHUNK: usize = 1 << 12;

/// Deterministic error latch for index-parallel collectors: keeps the
/// failure at the LOWEST index, so a failing input reports the same error
/// the sequential walk would hit first, independent of thread timing.
///
/// Blocking lock throughout: contention exists only on error paths, which
/// never overlap the happy path's cost (each worker chunk stops at its first
/// failure).
pub struct FirstErrorLatch<E> {
    slot: Mutex<Option<(usize, E)>>,
}

#[expect(
    clippy::unwrap_used,
    reason = "no lock user can panic while holding the latch"
)]
impl<E> FirstErrorLatch<E> {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }

    /// Record `failure` at `index` if it precedes the held one.
    pub fn record(&self, index: usize, failure: E) {
        let mut guard = self.slot.lock().unwrap();
        if guard.as_ref().is_none_or(|(held, _)| index < *held) {
            *guard = Some((index, failure));
        }
    }

    /// The lowest-index failure, if any worker recorded one.
    pub fn take(self) -> Option<E> {
        self.slot.into_inner().unwrap().map(|(_, failure)| failure)
    }
}

impl<E> Default for FirstErrorLatch<E> {
    fn default() -> Self {
        Self::new()
    }
}

/// In-place parallel collection of `window(0..count)` into a fresh vector:
/// workers write straight into the destination's spare capacity — no
/// per-thread segment buffers or concatenation (rayon's `Result` collect
/// loses indexedness and stages every segment). The lowest-index error wins
/// (deterministic across runs); on error the partially-written buffer is
/// abandoned without drops — sound because `V: Copy` rules out drop
/// obligations by construction.
pub fn par_collect_windows<V: Copy + Send, E: Send>(
    count: usize,
    window: impl Fn(usize) -> Result<V, E> + Send + Sync,
) -> Result<Vec<V>, E> {
    par_collect_windows_with_room(count, 0, window)
}

/// [`par_collect_windows`] into a vector with capacity for `room` more
/// values, so a consumer that pads the collection does not reallocate it.
pub fn par_collect_windows_with_room<V: Copy + Send, E: Send>(
    count: usize,
    room: usize,
    window: impl Fn(usize) -> Result<V, E> + Send + Sync,
) -> Result<Vec<V>, E> {
    let mut out: Vec<V> = Vec::with_capacity(count.saturating_add(room));
    let spare = &mut out.spare_capacity_mut()[..count];
    let error = FirstErrorLatch::new();
    spare
        .par_chunks_mut(COLLECT_PAR_CHUNK)
        .enumerate()
        .for_each(|(chunk_index, destination)| {
            let base = chunk_index * COLLECT_PAR_CHUNK;
            for (offset, slot) in destination.iter_mut().enumerate() {
                match window(base + offset) {
                    Ok(value) => {
                        let _ = slot.write(value);
                    }
                    Err(failure) => {
                        error.record(base + offset, failure);
                        return;
                    }
                }
            }
        });
    if let Some(failure) = error.take() {
        return Err(failure);
    }
    // SAFETY: the error latch is empty, so every chunk ran to completion and
    // initialized all `count` slots of the spare capacity above.
    unsafe { out.set_len(count) };
    Ok(out)
}

/// Collects `value(index)` for `0..count` into an `Arc<[V]>` in index order.
/// Workers write directly into the shared allocation without an intermediate vector.
/// On success, `value` runs once per index, including for zero-sized elements.
#[expect(
    clippy::unwrap_used,
    reason = "the fresh allocation has no other strong or weak references"
)]
pub fn par_collect_arc<V: Copy + Send>(
    count: usize,
    value: impl Fn(usize) -> V + Send + Sync,
) -> Arc<[V]> {
    let mut out = Arc::<[V]>::new_uninit_slice(count);
    Arc::get_mut(&mut out)
        .unwrap()
        .par_chunks_mut(COLLECT_PAR_CHUNK)
        .enumerate()
        .for_each(|(chunk_index, destination)| {
            let base = chunk_index * COLLECT_PAR_CHUNK;
            for (offset, slot) in destination.iter_mut().enumerate() {
                let _ = slot.write(value(base + offset));
            }
        });
    // SAFETY: the parallel traversal writes every slot before returning. If
    // it panics, we drop the uninitialized slice, and Copy values need no drops.
    unsafe { out.assume_init() }
}

/// Concatenate `parts` in order with one parallel copy per part. Rayon's
/// unindexed `collect` (e.g. after `flat_map_iter` or `fold`) instead appends
/// every staged segment on the calling thread.
pub fn par_concat<V: Copy + Send + Sync>(parts: &[Vec<V>]) -> Vec<V> {
    let total = parts.iter().map(Vec::len).sum();
    let mut out: Vec<V> = Vec::with_capacity(total);
    let mut spare = &mut out.spare_capacity_mut()[..total];
    let mut slots = Vec::with_capacity(parts.len());
    for part in parts {
        let (slot, rest) = spare.split_at_mut(part.len());
        slots.push(slot);
        spare = rest;
    }
    slots.into_par_iter().zip(parts).for_each(|(slot, part)| {
        for (slot, &value) in slot.iter_mut().zip(part) {
            let _ = slot.write(value);
        }
    });
    // SAFETY: the slots partition the first `total` spare elements, each of
    // equal length to its part, and every slot was written above.
    unsafe { out.set_len(total) };
    out
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn par_collect_arc_preserves_index_order() {
        let count = COLLECT_PAR_CHUNK * 2 + 17;
        let sequence = par_collect_arc(count, |index| index);
        assert_eq!(sequence.as_ref(), (0..count).collect::<Vec<_>>());

        let calls = AtomicUsize::new(0);
        let zst = par_collect_arc(count, |_| {
            let _ = calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(zst.len(), count);
        assert_eq!(calls.load(Ordering::Relaxed), count);
    }

    #[test]
    fn par_concat_preserves_order() {
        let parts = vec![vec![1, 2, 3], vec![], vec![4], vec![5, 6]];
        assert_eq!(par_concat(&parts), parts.concat());
        assert_eq!(par_concat::<u8>(&[]), [] as [u8; 0]);
    }

    #[test]
    fn latch_keeps_lowest_index() {
        let latch = FirstErrorLatch::new();
        latch.record(7, "seven");
        latch.record(3, "three");
        latch.record(5, "five");
        assert_eq!(latch.take(), Some("three"));
        assert_eq!(FirstErrorLatch::<&str>::new().take(), None);
    }

    #[test]
    fn par_collect_windows_collects_in_order() {
        let count = COLLECT_PAR_CHUNK * 2 + 17;
        let out: Vec<usize> = par_collect_windows(count, Ok::<usize, ()>).unwrap();
        assert_eq!(out.len(), count);
        assert!(out.iter().enumerate().all(|(index, &value)| index == value));
    }

    #[test]
    fn par_collect_windows_reports_lowest_index_error() {
        let count = COLLECT_PAR_CHUNK * 4;
        let result: Result<Vec<usize>, usize> = par_collect_windows(count, |index| {
            if index % COLLECT_PAR_CHUNK == 13 {
                Err(index)
            } else {
                Ok(index)
            }
        });
        assert_eq!(result.unwrap_err(), 13);
    }
}
