use jolt_riscv::JoltTraceRow;
#[cfg(feature = "serialization")]
use serde::{ser::SerializeSeq, Serialize, Serializer};

#[cfg(feature = "field-inline")]
use crate::execution::TraceError;
#[cfg(feature = "field-inline")]
use crate::field_inline::FieldInlineTraceData;

#[cfg(feature = "page-aligned-trace")]
use super::page_aligned::{TraceRowBuffer, TraceRows, TRACE_ROW_PAGE_BYTES};
#[cfg(not(feature = "page-aligned-trace"))]
pub type TraceRowBuffer = Vec<JoltTraceRow>;

#[cfg(feature = "field-inline")]
#[derive(Clone, Debug)]
pub struct FieldEvent {
    pub cycle: usize,
    pub data: FieldInlineTraceData,
}

/// Shared execution storage. The proof view omits canonical trailing padding
/// without reallocating or changing the execution row count.
#[derive(Debug)]
pub struct TraceData {
    #[cfg(feature = "page-aligned-trace")]
    rows: TraceRows,
    #[cfg(not(feature = "page-aligned-trace"))]
    rows: Vec<JoltTraceRow>,
    proof_len: usize,
    #[cfg(feature = "field-inline")]
    field_events: Vec<FieldEvent>,
}

fn compute_proof_len(rows: &[JoltTraceRow]) -> usize {
    rows.iter()
        .rposition(|row| *row != JoltTraceRow::default())
        .map_or(0, |index| index + 1)
}

impl TraceData {
    /// Takes ownership of collected rows. The proof prefix ends at the last
    /// row that is not canonical padding.
    pub fn new(rows: Vec<JoltTraceRow>) -> Self {
        let proof_len = compute_proof_len(&rows);
        Self {
            #[cfg(feature = "page-aligned-trace")]
            rows: TraceRows::from_vec(rows),
            #[cfg(not(feature = "page-aligned-trace"))]
            rows,
            proof_len,
            #[cfg(feature = "field-inline")]
            field_events: Vec::new(),
        }
    }

    /// Takes ownership of rows built in a [`TraceRowBuffer`]. When the
    /// `page-aligned-trace` feature is enabled, this preserves the whole-page,
    /// page-aligned allocation for zero-copy GPU mapping.
    pub fn from_buffer(rows: TraceRowBuffer) -> Self {
        let proof_len = compute_proof_len(&rows);
        Self {
            #[cfg(feature = "page-aligned-trace")]
            rows: TraceRows::from_buffer(rows),
            #[cfg(not(feature = "page-aligned-trace"))]
            rows,
            proof_len,
            #[cfg(feature = "field-inline")]
            field_events: Vec::new(),
        }
    }

    /// [`Self::new`] plus sparse field events, which must be strictly
    /// increasing in cycle and index existing rows. The proof prefix also
    /// covers the last event.
    #[cfg(feature = "field-inline")]
    pub fn from_parts(
        rows: Vec<JoltTraceRow>,
        field_events: Vec<FieldEvent>,
    ) -> Result<Self, TraceError> {
        let mut data = Self::new(rows);
        data.attach_field_events(field_events)?;
        Ok(data)
    }

    /// [`Self::from_buffer`] plus sparse field events.
    #[cfg(feature = "field-inline")]
    pub fn from_buffer_and_parts(
        rows: TraceRowBuffer,
        field_events: Vec<FieldEvent>,
    ) -> Result<Self, TraceError> {
        let mut data = Self::from_buffer(rows);
        data.attach_field_events(field_events)?;
        Ok(data)
    }

    #[cfg(feature = "field-inline")]
    fn attach_field_events(&mut self, field_events: Vec<FieldEvent>) -> Result<(), TraceError> {
        let row_len = self.len();
        let mut previous = None;
        for event in &field_events {
            if event.cycle >= row_len || previous.is_some_and(|cycle| cycle >= event.cycle) {
                return Err(TraceError::InvalidFieldEvent { cycle: event.cycle });
            }
            previous = Some(event.cycle);
        }
        if let Some(last) = field_events.last() {
            self.proof_len = self.proof_len.max(last.cycle + 1);
        }
        self.field_events = field_events;
        Ok(())
    }

    /// Recover all execution rows, including padding, for buffer reuse.
    /// Any field-event sidecar is discarded. Rows built in a page-aligned
    /// [`TraceRowBuffer`] are copied, since that allocation cannot back a `Vec`.
    pub fn into_rows(self) -> Vec<JoltTraceRow> {
        #[cfg(feature = "page-aligned-trace")]
        {
            self.rows.into_vec()
        }
        #[cfg(not(feature = "page-aligned-trace"))]
        {
            self.rows
        }
    }

    #[inline]
    pub fn rows(&self) -> &[JoltTraceRow] {
        #[cfg(feature = "page-aligned-trace")]
        {
            self.rows.as_slice()
        }
        #[cfg(not(feature = "page-aligned-trace"))]
        {
            &self.rows
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows().is_empty()
    }

    #[inline]
    pub fn proof_len(&self) -> usize {
        self.proof_len
    }

    /// Bytes the row and field-event buffers hold on the heap, at capacity.
    pub fn heap_bytes(&self) -> usize {
        #[cfg(feature = "field-inline")]
        let events = self.field_events.capacity() * size_of::<FieldEvent>();
        #[cfg(not(feature = "field-inline"))]
        let events = 0;
        #[cfg(feature = "page-aligned-trace")]
        let row_bytes = self.rows.capacity_bytes();
        #[cfg(not(feature = "page-aligned-trace"))]
        let row_bytes = self.rows.capacity() * size_of::<JoltTraceRow>();
        row_bytes + events
    }

    /// Returns `(ptr, mapped_bytes)` when `self` owns a [`TRACE_ROW_PAGE_BYTES`]-aligned
    /// whole-page allocation covering `proof_rows()` with no unowned leading or trailing bytes.
    #[cfg(feature = "page-aligned-trace")]
    pub fn page_aligned_proof_mapping(&self) -> Option<(*const JoltTraceRow, usize)> {
        let (ptr, alloc_bytes) = self.rows.page_aligned_allocation()?;
        if self.proof_len == 0 {
            return None;
        }
        let logical_bytes = self.proof_len.checked_mul(size_of::<JoltTraceRow>())?;
        let mapped_bytes = logical_bytes.checked_next_multiple_of(TRACE_ROW_PAGE_BYTES)?;
        if !(ptr as usize).is_multiple_of(TRACE_ROW_PAGE_BYTES) || mapped_bytes > alloc_bytes {
            return None;
        }
        Some((ptr, mapped_bytes))
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "private proof_len is bounded by rows at construction"
    )]
    #[inline]
    pub fn proof_rows(&self) -> &[JoltTraceRow] {
        &self.rows()[..self.proof_len]
    }

    #[cfg(feature = "field-inline")]
    pub fn field_events(&self) -> &[FieldEvent] {
        &self.field_events
    }

    #[cfg(feature = "field-inline")]
    pub fn field_inline(&self, cycle: usize) -> Option<&FieldInlineTraceData> {
        self.field_events
            .binary_search_by_key(&cycle, |event| event.cycle)
            .ok()
            .and_then(|index| self.field_events.get(index))
            .map(|event| &event.data)
    }
}

#[cfg(feature = "serialization")]
impl Serialize for TraceData {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(self.len()))?;
        #[cfg(feature = "field-inline")]
        let mut events = self.field_events.iter().peekable();
        for (cycle, row) in self.rows().iter().enumerate() {
            #[cfg(not(feature = "field-inline"))]
            let _ = cycle;
            #[derive(Serialize)]
            struct CycleRecord<'a> {
                row: &'a JoltTraceRow,
                #[cfg(feature = "field-inline")]
                field_inline: Option<&'a FieldInlineTraceData>,
            }
            let record = CycleRecord {
                row,
                #[cfg(feature = "field-inline")]
                field_inline: events
                    .next_if(|event| event.cycle == cycle)
                    .map(|event| &event.data),
            };
            sequence.serialize_element(&record)?;
        }
        sequence.end()
    }
}
