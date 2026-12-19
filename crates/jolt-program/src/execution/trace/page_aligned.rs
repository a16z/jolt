use std::{
    fmt::{Debug, Formatter, Result as FmtResult},
    mem::{align_of, size_of, ManuallyDrop, MaybeUninit},
    ops::Deref,
    ptr::NonNull,
    slice,
};

use jolt_riscv::JoltTraceRow;

/// Page granularity for zero-copy Metal trace mappings (16 KiB Apple Silicon pages).
pub const TRACE_ROW_PAGE_BYTES: usize = 16 * 1024;

const ROW_BYTES: usize = size_of::<JoltTraceRow>();
const ROWS_PER_PAGE: usize = TRACE_ROW_PAGE_BYTES / ROW_BYTES;

const fn assert_row_traits<T: Copy + Send + Sync>() {}

#[repr(C, align(16384))]
struct TraceRowPage([JoltTraceRow; ROWS_PER_PAGE]);

const _: () = {
    assert_row_traits::<JoltTraceRow>();
    assert!(TRACE_ROW_PAGE_BYTES.is_power_of_two() && ROW_BYTES > 0 && ROWS_PER_PAGE > 0);
    assert!(TRACE_ROW_PAGE_BYTES.is_multiple_of(ROW_BYTES));
    assert!(TRACE_ROW_PAGE_BYTES.is_multiple_of(align_of::<JoltTraceRow>()));
    assert!(size_of::<TraceRowPage>() == TRACE_ROW_PAGE_BYTES);
    assert!(align_of::<TraceRowPage>() == TRACE_ROW_PAGE_BYTES);
};

/// Contiguous `JoltTraceRow` buffer backed by a whole-page 16 KiB-aligned allocation.
pub struct TraceRowBuffer {
    /// Invariant: `pages.len() == len.div_ceil(ROWS_PER_PAGE)`.
    pages: Vec<MaybeUninit<TraceRowPage>>,
    len: usize,
}

impl TraceRowBuffer {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pages: Vec::with_capacity(capacity.div_ceil(ROWS_PER_PAGE)),
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub const fn capacity(&self) -> usize {
        self.pages.capacity() * ROWS_PER_PAGE
    }
    pub const fn allocation_bytes(&self) -> usize {
        self.pages.capacity() * TRACE_ROW_PAGE_BYTES
    }
    pub const fn as_ptr(&self) -> *const JoltTraceRow {
        self.pages.as_ptr().cast::<JoltTraceRow>()
    }

    #[inline]
    pub fn as_slice(&self) -> &[JoltTraceRow] {
        #[expect(
            unsafe_code,
            reason = "exposes initialized row prefix within page storage"
        )]
        // SAFETY: `self.len <= self.capacity()`, `TraceRowPage` has no padding, rows initialized.
        unsafe {
            slice::from_raw_parts(self.pages.as_ptr().cast::<JoltTraceRow>(), self.len)
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        let req = self
            .len
            .checked_add(additional)
            .map_or(usize::MAX, |r| r.div_ceil(ROWS_PER_PAGE));
        self.pages.reserve(req.saturating_sub(self.pages.len()));
    }

    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<JoltTraceRow>] {
        let spare = self.capacity() - self.len;
        let base = self.pages.as_mut_ptr().cast::<MaybeUninit<JoltTraceRow>>();
        #[expect(
            unsafe_code,
            reason = "exposes uninitialized row tail across spare pages"
        )]
        // SAFETY: `self.len + spare == self.capacity()`, provenance covers all pages.
        unsafe {
            slice::from_raw_parts_mut(base.add(self.len), spare)
        }
    }

    /// # Safety
    /// `new_len <= self.capacity()`, and `0..new_len` must be initialized.
    #[expect(unsafe_code, reason = "unsafe contract mirrors Vec::set_len")]
    pub unsafe fn set_len(&mut self, new_len: usize) {
        debug_assert!(new_len <= self.capacity());
        self.len = new_len;
        // SAFETY: `new_len.div_ceil(ROWS_PER_PAGE) <= self.pages.capacity()`.
        unsafe { self.pages.set_len(new_len.div_ceil(ROWS_PER_PAGE)) };
    }

    pub fn shrink_to_fit(&mut self) {
        self.pages.shrink_to_fit();
    }

    pub(crate) fn zero_tail_page(&mut self) {
        let used = self.len * ROW_BYTES;
        let page_end = self.pages.len() * TRACE_ROW_PAGE_BYTES;
        let tail = page_end - used;
        if tail > 0 {
            let base = self.pages.as_mut_ptr().cast::<u8>();
            #[expect(unsafe_code, reason = "zeroes unused owned tail bytes in last page")]
            // SAFETY: `used + tail == page_end <= self.allocation_bytes()`.
            unsafe {
                base.add(used).write_bytes(0, tail);
            };
        }
    }
}

impl Deref for TraceRowBuffer {
    type Target = [JoltTraceRow];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl Debug for TraceRowBuffer {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        self.as_slice().fmt(f)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StorageKind {
    StandardVec,
    PageAligned,
}

pub(crate) struct TraceRows {
    ptr: NonNull<JoltTraceRow>,
    len: usize,
    cap: usize,
    kind: StorageKind,
}

impl TraceRows {
    pub(crate) fn from_vec(rows: Vec<JoltTraceRow>) -> Self {
        let (ptr, len, cap) = rows.into_raw_parts();
        Self {
            ptr: NonNull::new(ptr).unwrap_or_else(NonNull::dangling),
            len,
            cap,
            kind: StorageKind::StandardVec,
        }
    }

    pub(crate) fn from_buffer(mut buffer: TraceRowBuffer) -> Self {
        buffer.zero_tail_page();
        let len = buffer.len;
        let (ptr, _pages_len, pages_cap) = buffer.pages.into_raw_parts();
        Self {
            ptr: NonNull::new(ptr.cast::<JoltTraceRow>()).unwrap_or_else(NonNull::dangling),
            len,
            cap: pages_cap * ROWS_PER_PAGE,
            kind: StorageKind::PageAligned,
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[JoltTraceRow] {
        #[expect(unsafe_code, reason = "exposes initialized owned row slice")]
        // SAFETY: `self.ptr` owns `self.len` initialized contiguous `JoltTraceRow`s.
        unsafe {
            slice::from_raw_parts(self.ptr.as_ptr(), self.len)
        }
    }

    /// Recovers the rows as a `Vec`. Storage from [`Self::from_vec`] is
    /// returned as the original allocation; page-aligned storage is copied.
    pub(crate) fn into_vec(self) -> Vec<JoltTraceRow> {
        match self.kind {
            StorageKind::StandardVec => {
                let rows = ManuallyDrop::new(self);
                #[expect(unsafe_code, reason = "reconstructs Vec from TraceRows::from_vec")]
                // SAFETY: `(ptr, len, cap)` came from `Vec::into_raw_parts`, and
                // `ManuallyDrop` keeps `Drop` from freeing the allocation again.
                unsafe {
                    Vec::from_raw_parts(rows.ptr.as_ptr(), rows.len, rows.cap)
                }
            }
            StorageKind::PageAligned => self.as_slice().to_vec(),
        }
    }

    #[inline]
    pub(crate) const fn capacity_bytes(&self) -> usize {
        self.cap * ROW_BYTES
    }

    pub(crate) const fn page_aligned_allocation(&self) -> Option<(*const JoltTraceRow, usize)> {
        if matches!(self.kind, StorageKind::PageAligned) {
            Some((self.ptr.as_ptr(), self.cap * ROW_BYTES))
        } else {
            None
        }
    }
}

impl Debug for TraceRows {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        self.as_slice().fmt(f)
    }
}

impl Drop for TraceRows {
    fn drop(&mut self) {
        match self.kind {
            StorageKind::StandardVec => {
                #[expect(unsafe_code, reason = "reconstructs Vec from TraceRows::from_vec")]
                // SAFETY: `(ptr, len, cap)` came from `Vec::into_raw_parts`.
                let _ = unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, self.cap) };
            }
            StorageKind::PageAligned => {
                #[expect(
                    unsafe_code,
                    reason = "reconstructs pages Vec from TraceRows::from_buffer"
                )]
                #[expect(
                    clippy::cast_ptr_alignment,
                    reason = "pointer came from 16 KiB-aligned TraceRowPage Vec"
                )]
                // SAFETY: pointer and capacities came from `Vec<MaybeUninit<TraceRowPage>>::into_raw_parts`.
                let _ = unsafe {
                    Vec::<MaybeUninit<TraceRowPage>>::from_raw_parts(
                        self.ptr.as_ptr().cast::<MaybeUninit<TraceRowPage>>(),
                        self.len.div_ceil(ROWS_PER_PAGE),
                        self.cap / ROWS_PER_PAGE,
                    )
                };
            }
        }
    }
}

#[expect(unsafe_code, reason = "TraceRows uniquely owns its storage")]
// SAFETY: `JoltTraceRow: Send` and `TraceRows` uniquely owns its allocation.
unsafe impl Send for TraceRows {}

#[expect(unsafe_code, reason = "TraceRows exposes only shared immutable reads")]
// SAFETY: `JoltTraceRow: Sync` and `&TraceRows` permits no interior mutation.
unsafe impl Sync for TraceRows {}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_riscv::{JoltInstructionRow, RamAccess, RegisterState};

    use super::*;
    use crate::execution::TraceData;

    fn sample_row(seed: usize) -> JoltTraceRow {
        let instruction = JoltInstructionRow {
            address: 0x8000_0000 + seed * 4,
            ..JoltInstructionRow::default()
        };
        JoltTraceRow::new(instruction, RegisterState::default(), RamAccess::NoOp, 0).unwrap()
    }

    #[test]
    fn page_aligned_buffer_grows_shrinks_and_zeroes_tail_page() {
        let rows: Vec<_> = (1..=3).map(sample_row).collect();
        assert!(TraceData::new(rows.clone())
            .page_aligned_proof_mapping()
            .is_none());

        let mut buffer = TraceRowBuffer::with_capacity(3);
        assert_eq!((buffer.as_ptr() as usize) % TRACE_ROW_PAGE_BYTES, 0);
        assert_eq!(buffer.allocation_bytes(), TRACE_ROW_PAGE_BYTES);
        #[expect(unsafe_code, reason = "test poisons unused tail bytes")]
        // SAFETY: `buffer` owns `TRACE_ROW_PAGE_BYTES` bytes.
        unsafe {
            buffer
                .pages
                .as_mut_ptr()
                .cast::<u8>()
                .write_bytes(0xA5, TRACE_ROW_PAGE_BYTES);
        }
        for (slot, &row) in buffer.spare_capacity_mut().iter_mut().zip(&rows) {
            let _ = slot.write(row);
        }
        #[expect(unsafe_code, reason = "test initialized 3 slots")]
        // SAFETY: 3 slots initialized above.
        unsafe {
            buffer.set_len(3);
        }
        buffer.reserve(ROWS_PER_PAGE * 3);
        assert_eq!((buffer.as_ptr() as usize) % TRACE_ROW_PAGE_BYTES, 0);
        buffer.shrink_to_fit();
        assert_eq!(buffer.allocation_bytes(), TRACE_ROW_PAGE_BYTES);

        let aligned = TraceData::from_buffer(buffer);
        assert_eq!(aligned.proof_rows(), rows.as_slice());
        let (ptr, mapped) = aligned.page_aligned_proof_mapping().unwrap();
        assert_eq!((ptr as usize) % TRACE_ROW_PAGE_BYTES, 0);
        assert_eq!(mapped, TRACE_ROW_PAGE_BYTES);
        #[expect(unsafe_code, reason = "test inspects owned zeroed tail bytes")]
        // SAFETY: bytes `3 * ROW_BYTES..mapped` lie within owned page.
        let tail = unsafe {
            slice::from_raw_parts(ptr.cast::<u8>().add(3 * ROW_BYTES), mapped - 3 * ROW_BYTES)
        };
        assert!(tail.iter().all(|&b| b == 0));
    }

    #[test]
    fn into_rows_reuses_vec_storage_and_copies_page_aligned_rows() {
        let mut rows: Vec<_> = (1..=3).map(sample_row).collect();
        rows.reserve(ROWS_PER_PAGE);
        let expected = rows.clone();
        let (ptr, capacity) = (rows.as_ptr(), rows.capacity());
        let recovered = TraceData::new(rows).into_rows();
        assert_eq!(recovered, expected);
        assert_eq!((recovered.as_ptr(), recovered.capacity()), (ptr, capacity));

        let mut buffer = TraceRowBuffer::with_capacity(3);
        for (slot, &row) in buffer.spare_capacity_mut().iter_mut().zip(&expected) {
            let _ = slot.write(row);
        }
        #[expect(unsafe_code, reason = "test initialized 3 slots")]
        // SAFETY: 3 slots initialized above.
        unsafe {
            buffer.set_len(3);
        }
        assert_eq!(TraceData::from_buffer(buffer).into_rows(), expected);
    }
}
