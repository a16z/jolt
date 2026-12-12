use std::ops::Index;

/// A logical table retaining one representative of its constant suffix.
#[derive(Debug)]
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), derive(Clone))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ConstantSuffix<T> {
    representatives: Vec<T>,
    len: usize,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[cfg_attr(feature = "allocative", allocative(skip))]
    on_drop: Option<fn(Vec<T>)>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<T: Clone> Clone for ConstantSuffix<T> {
    fn clone(&self) -> Self {
        Self {
            representatives: self.representatives.clone(),
            len: self.len,
            on_drop: None,
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<T> Drop for ConstantSuffix<T> {
    fn drop(&mut self) {
        if let Some(return_vec) = self.on_drop.take() {
            let mut vec = std::mem::take(&mut self.representatives);
            vec.clear();
            return_vec(vec);
        }
    }
}

impl<T: PartialEq> ConstantSuffix<T> {
    pub(crate) fn new(mut representatives: Vec<T>, len: usize) -> Self {
        assert!(representatives.len() <= len);
        assert_eq!(representatives.is_empty(), len == 0);
        if let Some(last) = representatives.last() {
            let prefix = representatives
                .iter()
                .rposition(|row| row != last)
                .map_or(0, |i| i + 1);
            representatives.truncate(prefix + 1);
            representatives.shrink_to_fit();
        }
        Self {
            representatives,
            len,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            on_drop: None,
        }
    }

    /// Retains backing capacity and returns the cleared vector to `on_drop` for reuse.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn new_pooled(mut representatives: Vec<T>, len: usize, on_drop: fn(Vec<T>)) -> Self {
        assert!(representatives.len() <= len);
        assert_eq!(representatives.is_empty(), len == 0);
        if let Some(last) = representatives.last() {
            let prefix = representatives
                .iter()
                .rposition(|row| row != last)
                .map_or(0, |i| i + 1);
            representatives.truncate(prefix + 1);
        }
        Self {
            representatives,
            len,
            on_drop: Some(on_drop),
        }
    }
}

impl<T> ConstantSuffix<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn prefix_len(&self) -> usize {
        self.representatives.len().saturating_sub(1)
    }

    pub(crate) fn representatives(&self) -> &[T] {
        &self.representatives
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn is_pooled(&self) -> bool {
        self.on_drop.is_some()
    }
}

impl<T: PartialEq> From<Vec<T>> for ConstantSuffix<T> {
    fn from(rows: Vec<T>) -> Self {
        let len = rows.len();
        Self::new(rows, len)
    }
}

impl<T> Index<usize> for ConstantSuffix<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &T {
        if let Some(value) = self.representatives.get(index) {
            return value;
        }
        assert!(index < self.len);
        &self.representatives[self.prefix_len()]
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests {
    use std::sync::{Mutex, PoisonError};

    use super::*;

    #[test]
    fn pooled_constant_suffix_retains_capacity_and_returns_once_on_drop() {
        static RETURNED: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
        let lock = || RETURNED.lock().unwrap_or_else(PoisonError::into_inner);
        fn recycle(vec: Vec<u64>) {
            RETURNED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(vec);
        }

        lock().clear();
        let mut backing = Vec::with_capacity(64);
        backing.extend([1u64, 2, 9, 9, 9]);
        let ptr = backing.as_ptr();
        let suffix = ConstantSuffix::new_pooled(backing, 16, recycle);
        assert_eq!((suffix.prefix_len(), suffix[0], suffix[15]), (2, 1, 9));

        drop(suffix.clone());
        assert_eq!(lock().len(), 0);

        drop(suffix);
        let returned = lock();
        assert_eq!(returned.len(), 1);
        assert_eq!(
            (
                returned[0].len(),
                returned[0].capacity(),
                returned[0].as_ptr()
            ),
            (0, 64, ptr)
        );
    }
}
