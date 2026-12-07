//! Heap buffers of secret values that are zeroed when freed.
//!
//! Wiping is defense in depth, not a guarantee: callers can still read the
//! pads (`CommittedPads::pads`) and the prover's decoded auxiliary values
//! (`ValuesDomain::auxiliary`) in plain memory, and copies made outside a
//! [`SecretVec`] are not wiped.

use std::ops::{Deref, DerefMut};
use std::slice::Iter;

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use zeroize::Zeroize;

/// Elements per parallel job of [`wipe`].
#[cfg(feature = "parallel")]
const WIPE_CHUNK: usize = 1 << 16;

/// A fixed-length heap buffer of secret plain values, overwritten with zero
/// bytes over its whole capacity by [`wipe`] when dropped.
///
/// `zeroize::Zeroizing<Vec<T>>` needs `T: Zeroize`, which the generic field
/// types do not provide, and wipes on one thread. This wrapper derefs to a
/// slice only, so it never reallocates and leaves an unwiped copy behind, and
/// wipes large buffers in parallel under `parallel` when called from an active
/// Rayon worker outside unwinding; the `Vec` it is built from should not have
/// reallocated either.
pub struct SecretVec<T> {
    values: Vec<T>,
    /// [`wipe`] for `T`, taken where `T: Copy + Send` is known, so that
    /// neither this struct nor the generic structs that hold one need those
    /// bounds for `Drop`.
    wipe: fn(&mut Vec<T>),
}

impl<T: Copy + Send> From<Vec<T>> for SecretVec<T> {
    fn from(values: Vec<T>) -> Self {
        Self {
            values,
            wipe: wipe::<T>,
        }
    }
}

impl<T> Deref for SecretVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for SecretVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<'a, T> IntoIterator for &'a SecretVec<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<T> Drop for SecretVec<T> {
    fn drop(&mut self) {
        (self.wipe)(&mut self.values);
    }
}

/// Empties `values` and zeroes the full byte length of its spare capacity
/// (including any padding bytes in `T`), in parallel over chunks under
/// `parallel` when already executing on a Rayon worker thread and not
/// unwinding (falling back to a serial wipe otherwise so cleanup never
/// initializes the global thread pool or panics while unwinding). Because
/// parallel cleanup joins on the active Rayon pool (which can steal and run
/// queued tasks while waiting), callers on a Rayon worker must release any
/// lock needed by other pool tasks before calling `wipe` or dropping a
/// [`SecretVec`]. `T: Copy` excludes custom destructors and owned heap
/// allocations.
pub fn wipe<T: Copy + Send>(values: &mut Vec<T>) {
    values.clear();
    if std::mem::size_of::<T>() == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    {
        // Only fan out on an active Rayon pool and outside unwinding; driving
        // `par_chunks_mut` with `for_each` from an outside thread queries the
        // global pool and can initialize it (panicking under OS thread limits)
        // before zeroing.
        if !std::thread::panicking() && rayon::current_thread_index().is_some() {
            values
                .spare_capacity_mut()
                .par_chunks_mut(WIPE_CHUNK)
                .for_each(|chunk| chunk.zeroize());
        } else {
            values.spare_capacity_mut().zeroize();
        }
    }
    #[cfg(not(feature = "parallel"))]
    values.spare_capacity_mut().zeroize();
}

#[cfg(test)]
#[cfg_attr(
    feature = "parallel",
    expect(
        clippy::unwrap_used,
        reason = "tests fail if the Rayon test pool cannot start"
    )
)]
mod tests {
    #[cfg(feature = "parallel")]
    use rayon::ThreadPoolBuilder;

    use super::{wipe, SecretVec};

    #[test]
    fn wipe_and_drop_handle_zero_sized_elements() {
        let mut units = vec![(); 4];
        wipe(&mut units);
        assert_eq!(units, [] as [(); 0]);

        let secret = SecretVec::from(vec![(); 4]);
        assert_eq!(secret.len(), 4);
        drop(secret);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn wipe_handles_zero_sized_elements_inside_rayon_pool() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        pool.install(|| {
            let mut units = vec![(); 4];
            wipe(&mut units);
            assert_eq!(units, [] as [(); 0]);
        });
    }
}
