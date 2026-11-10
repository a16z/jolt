use bytemuck_derive::{Pod, Zeroable};
#[cfg(feature = "parallel")]
use jolt_utils::FirstErrorLatch;
use jolt_witness::RandomAccessRows;

use super::*;

/// Four raw values and three optional register indices. Every reserved byte is
/// initialized; the shader never observes Rust enum layout.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct NativeRow {
    values: [u64; 4],
    indices: [u8; 3],
    reserved: [u8; 5],
}
const _: () = assert!(size_of::<NativeRow>() == 40);

impl NativeRow {
    fn from_row(row: RegisterCycleRow) -> Self {
        Self {
            values: [
                row.rs1.map_or(0, |(_, value)| value),
                row.rs2.map_or(0, |(_, value)| value),
                row.rd.map_or(0, |(_, value, _)| value),
                row.rd.map_or(0, |(_, _, value)| value),
            ],
            indices: [
                row.rs1.map_or(u8::MAX, |(index, _)| index),
                row.rs2.map_or(u8::MAX, |(index, _)| index),
                row.rd.map_or(u8::MAX, |(index, ..)| index),
            ],
            reserved: [0; 5],
        }
    }
}

pub(super) struct NativeRows {
    pub values: DeviceBuffer<NativeRow>,
}

pub(super) struct MemoryPlan {
    pub additional_peak: usize,
    pub payload_bytes: usize,
    pub reused_increment_bytes: usize,
}

impl NativeRows {
    /// Additional peak, not a sum of disjoint phases. Exact GPU cell counts
    /// size the actual allocations; this bound permits CPU admission beforehand.
    pub(super) fn memory_plan(
        prefix: usize,
        log_t: usize,
        tail_entries: usize,
    ) -> Option<MemoryPlan> {
        let claims_and_carry = prefix.checked_mul(3 * size_of::<Option<u8>>() + 16)?;
        let mut geometry = 0usize;
        let mut rows = prefix.div_ceil(4);
        for _ in 2..=log_t {
            geometry = geometry
                .checked_add(rows.checked_mul(18)?)?
                .checked_add(rows.div_ceil(THREADS).checked_mul(8)?)?;
            rows = rows.div_ceil(2);
        }
        let base = claims_and_carry
            .checked_add(geometry)?
            .checked_add(64 << 20)?;
        let native = prefix.checked_mul(size_of::<NativeRow>())?;
        let mut peak = native.checked_add(prefix.checked_mul(16)?)?;
        let cells = |width: usize| -> Option<usize> {
            Some(
                prefix
                    .checked_mul(3)?
                    .min(prefix.div_ceil(width).checked_mul(128)?),
            )
        };
        peak = peak.max(
            native
                .checked_add(cells(4)?.checked_mul(36)?)?
                .checked_add(prefix.div_ceil(4).checked_mul(16)?)?,
        );
        let mut width = 4usize;
        for _ in 2..log_t {
            let next = width.checked_mul(2)?;
            let old_bytes = cells(width)?.checked_mul(if width < 16 { 36 } else { 64 })?;
            let next_bytes = cells(next)?.checked_mul(if next < 16 { 36 } else { 64 })?;
            let increments = prefix
                .div_ceil(width)
                .checked_add(prefix.div_ceil(next))?
                .checked_mul(16)?;
            peak = peak.max(old_bytes.checked_add(next_bytes)?.checked_add(increments)?);
            width = next;
        }
        // Direct handoff starts no earlier than width16. Entry count alone
        // does not bound the topology or increment prefixes. Charge old private
        // planes, exact shared copies and CPU reconstruction simultaneously;
        // shared offsets/bases and all queued geometry are already in base.
        let rows = prefix.div_ceil(16);
        let entries = cells(16)?.min(tail_entries.max(128));
        let handoff = entries
            .checked_mul(128usize.checked_add(size_of::<SparseEntry<F, F>>())?)?
            .checked_add(rows.checked_mul(64)?)?;
        Some(MemoryPlan {
            additional_peak: base.checked_add(peak.max(handoff))?,
            payload_bytes: peak,
            reused_increment_bytes: rows.checked_mul(size_of::<F>())?,
        })
    }

    pub(super) fn capture(
        gpu: &RegisterGpu,
        access: &RandomAccessRows,
        prefix: usize,
    ) -> Result<CollectRegisterEntries<Self>, KernelError<F>> {
        let span = tracing::info_span!(
            "metal_registers_native_capture",
            prefix,
            source_bytes = prefix * size_of::<NativeRow>()
        )
        .entered();
        let mut values = DeviceBuffer::<MaybeUninit<NativeRow>>::uninit(&gpu.device, prefix)
            .map_err(compute_error)?;
        let slots = values.write_uninit().map_err(compute_error)?;
        let mut rs1 = Vec::with_capacity(prefix);
        let mut rs2 = Vec::with_capacity(prefix);
        let mut rd = Vec::with_capacity(prefix);
        let mut inc = Vec::with_capacity(prefix);
        #[cfg(feature = "parallel")]
        {
            let error = FirstErrorLatch::new();
            (
                slots.par_chunks_mut(1 << 14),
                rs1.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rs2.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rd.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                inc.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk, (slots, rs1, rs2, rd, inc))| {
                    for offset in 0..slots.len() {
                        let index = (chunk << 14) + offset;
                        match access.window::<RegisterCycleRow>(index) {
                            Ok(row) => {
                                let _ = slots[offset].write(NativeRow::from_row(row));
                                let _ = rs1[offset].write(row.rs1.map(|(index, _)| index));
                                let _ = rs2[offset].write(row.rs2.map(|(index, _)| index));
                                let _ = rd[offset].write(row.rd.map(|(index, ..)| index));
                                let _ = inc[offset].write(row.write_increment());
                            }
                            Err(failure) => {
                                error.record(index, failure);
                                return;
                            }
                        }
                    }
                });
            if let Some(failure) = error.take() {
                return Err(failure.into());
            }
            // SAFETY: the joined disjoint writers initialized every slot of all
            // four CPU columns; an extraction failure returned before this point.
            unsafe {
                rs1.set_len(prefix);
                rs2.set_len(prefix);
                rd.set_len(prefix);
                inc.set_len(prefix);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (index, slot) in slots.iter_mut().enumerate() {
            let row = access.window::<RegisterCycleRow>(index)?;
            let _ = slot.write(NativeRow::from_row(row));
            rs1.push(row.rs1.map(|(index, _)| index));
            rs2.push(row.rs2.map(|(index, _)| index));
            rd.push(row.rd.map(|(index, ..)| index));
            inc.push(row.write_increment());
        }
        // SAFETY: every complete 40B row, including reserved bytes, was written
        // through the exclusive host slice before publication or any GPU access.
        let values = unsafe { values.assume_init() }.map_err(compute_error)?;
        drop(span);
        Ok(CollectRegisterEntries {
            entries: Self { values },
            rs1_indices: rs1,
            rs2_indices: rs2,
            rd_indices: rd,
            rd_inc: inc,
        })
    }
}
