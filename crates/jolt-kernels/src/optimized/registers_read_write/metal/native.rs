use crate::optimized::native_operands::{ForRegisters, NativeCore};
use bytemuck_derive::{Pod, Zeroable};
#[cfg(feature = "parallel")]
use jolt_utils::FirstErrorLatch;
use jolt_witness::RandomAccessRows;

use super::super::sparse::{increment_prefix, SeedIncrements};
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

/// Host staging or the final GPU allocation; the seed owns exactly one.
pub(super) enum NativeIncrements {
    Staged(Vec<i128>),
    Direct(DeviceBuffer<i128>),
}

impl SeedIncrements<F> for NativeIncrements {
    fn trim(self) -> Result<Self, KernelError<F>> {
        match self {
            Self::Staged(values) => Ok(Self::Staged(SeedIncrements::<F>::trim(values)?)),
            Self::Direct(mut values) => {
                let prefix = increment_prefix(values.read().map_err(compute_error)?);
                values.truncate(prefix).map_err(compute_error)?;
                Ok(Self::Direct(values))
            }
        }
    }
}

impl NativeIncrements {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Staged(values) => values.len(),
            Self::Direct(values) => values.len(),
        }
    }

    #[tracing::instrument(skip_all, name = "metal_registers_increment_handoff", fields(direct = matches!(&self, Self::Direct(_)), prefix = self.len()))]
    pub(super) fn into_device(self, device: &Device) -> Result<DeviceBuffer<i128>, MetalError> {
        match self {
            Self::Staged(values) => DeviceBuffer::from_slice(device, &values),
            Self::Direct(values) => Ok(values),
        }
    }
}

enum IncrementWriter {
    Staged(Vec<i128>),
    Direct(DeviceBuffer<MaybeUninit<i128>>),
}

impl IncrementWriter {
    fn new(device: &Device, prefix: usize) -> Result<Self, KernelError<F>> {
        if std::env::var("JOLT_METAL_REGISTERS_DIRECT_INCREMENT").as_deref() != Ok("0") {
            Ok(Self::Direct(
                DeviceBuffer::uninit(device, prefix).map_err(compute_error)?,
            ))
        } else {
            Ok(Self::Staged(Vec::with_capacity(prefix)))
        }
    }

    fn slots(&mut self, prefix: usize) -> Result<&mut [MaybeUninit<i128>], KernelError<F>> {
        match self {
            Self::Staged(values) => Ok(&mut values.spare_capacity_mut()[..prefix]),
            Self::Direct(values) => Ok(values.write_uninit().map_err(compute_error)?),
        }
    }

    /// Every slot in the prefix must have been initialized by the joined collector.
    unsafe fn finish(self, prefix: usize) -> Result<NativeIncrements, KernelError<F>> {
        match self {
            Self::Staged(mut values) => {
                // SAFETY: the caller initialized the complete prefix.
                unsafe { values.set_len(prefix) };
                Ok(NativeIncrements::Staged(values))
            }
            Self::Direct(values) => {
                // SAFETY: the caller initialized the complete allocation.
                Ok(NativeIncrements::Direct(
                    unsafe { values.assume_init() }.map_err(compute_error)?,
                ))
            }
        }
    }
}

/// The CPU index columns and write increments of the register rows. They
/// depend on the trace alone, so they can be built before stage 4.
pub(super) struct RegisterColumns {
    rs1: Vec<Option<u8>>,
    rs2: Vec<Option<u8>>,
    rd: Vec<Option<u8>>,
    rd_inc: NativeIncrements,
}

impl RegisterColumns {
    pub(super) fn len(&self) -> usize {
        self.rs1.len()
    }

    /// The columns of the trace's first `prefix` cycles.
    #[tracing::instrument(skip_all, name = "metal_registers_columns", fields(prefix))]
    pub(super) fn from_trace(
        device: &Device,
        access: &RandomAccessRows,
        prefix: usize,
    ) -> Result<Self, KernelError<F>> {
        Self::fill(device, prefix, |index| {
            access.window::<RegisterCycleRow>(index)
        })
    }

    /// One pass over the `prefix` rows `row_at` yields.
    fn fill<E: Into<KernelError<F>> + Send>(
        device: &Device,
        prefix: usize,
        row_at: impl Fn(usize) -> Result<RegisterCycleRow, E> + Sync,
    ) -> Result<Self, KernelError<F>> {
        let mut rs1 = Vec::with_capacity(prefix);
        let mut rs2 = Vec::with_capacity(prefix);
        let mut rd = Vec::with_capacity(prefix);
        let mut increments = IncrementWriter::new(device, prefix)?;
        let inc = increments.slots(prefix)?;
        #[cfg(feature = "parallel")]
        {
            let error = FirstErrorLatch::new();
            (
                rs1.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rs2.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rd.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                inc.par_chunks_mut(1 << 14),
            )
                .into_par_iter()
                .enumerate()
                .for_each(|(chunk, (rs1, rs2, rd, inc))| {
                    for offset in 0..inc.len() {
                        let index = (chunk << 14) + offset;
                        match row_at(index) {
                            Ok(row) => {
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
            // three index columns; a failed row returned before this point.
            unsafe {
                rs1.set_len(prefix);
                rs2.set_len(prefix);
                rd.set_len(prefix);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (index, inc) in inc.iter_mut().enumerate() {
            let row = row_at(index).map_err(Into::into)?;
            rs1.push(row.rs1.map(|(index, _)| index));
            rs2.push(row.rs2.map(|(index, _)| index));
            rd.push(row.rd.map(|(index, ..)| index));
            let _ = inc.write(row.write_increment());
        }
        Ok(Self {
            rs1,
            rs2,
            rd,
            // SAFETY: a failed row returned above; every increment slot of
            // the prefix was otherwise written.
            rd_inc: unsafe { increments.finish(prefix)? },
        })
    }
}

pub(super) enum NativeRows {
    Captured {
        values: DeviceBuffer<NativeRow>,
        unused_core: DeviceBuffer<NativeCore>,
    },
    Shared {
        values: DeviceBuffer<NativeCore>,
        rows: usize,
        unused_rows: DeviceBuffer<NativeRow>,
    },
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
        shared_bytes: Option<usize>,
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
        let native = shared_bytes.unwrap_or(prefix.checked_mul(size_of::<NativeRow>())?);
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
            additional_peak: base
                .checked_add(peak.max(handoff))?
                .checked_sub(shared_bytes.unwrap_or(0))?,
            payload_bytes: peak,
            reused_increment_bytes: rows.checked_mul(size_of::<F>())?,
        })
    }

    pub(super) fn take_shared(
        source: ForRegisters,
        device: &Device,
        access: &RandomAccessRows,
        cycles: usize,
        prefix: usize,
    ) -> Result<Option<Self>, KernelError<F>> {
        {
            let core = source
                .0
                .lock()
                .map_err(|_| compute_error(invalid("shared register source lock poisoned")))?;
            if core.cycles != cycles || core.prefix < prefix || !core.identity.same_source(access) {
                return Err(KernelError::InvariantViolation {
                    reason: "Registers received a different native source/domain",
                });
            }
        }
        // Earlier stage owners normally retire before stage4. If a replaced
        // slot retains one, decline before collecting any new claims or data.
        let Ok(source) = Arc::try_unwrap(source.0) else {
            return Ok(None);
        };
        let core = source
            .into_inner()
            .map_err(|_| compute_error(invalid("shared register source lock poisoned")))?;
        Ok(Some(Self::Shared {
            values: core.buffer,
            rows: prefix,
            unused_rows: DeviceBuffer::zeroed(device, 1).map_err(compute_error)?,
        }))
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Captured { values, .. } => values.len(),
            Self::Shared { rows, .. } => *rows,
        }
    }

    pub(super) fn binding(&self) -> Binding<'_> {
        match self {
            Self::Captured { values, .. } => Binding::buffer(values),
            Self::Shared { unused_rows, .. } => Binding::buffer(unused_rows),
        }
    }

    pub(super) fn core_binding(&self) -> Binding<'_> {
        match self {
            Self::Captured { unused_core, .. } => Binding::buffer(unused_core),
            Self::Shared { values, .. } => Binding::buffer(values),
        }
    }

    pub(super) fn shared_bytes(&self) -> Option<usize> {
        match self {
            Self::Captured { .. } => None,
            Self::Shared { values, .. } => Some(values.allocation_bytes()),
        }
    }

    pub(super) fn shared(&self) -> u32 {
        u32::from(matches!(self, Self::Shared { .. }))
    }

    /// `early` holds columns already built from the same trace; they are
    /// used when they cover exactly this prefix and rebuilt otherwise.
    #[tracing::instrument(skip_all, name = "metal_registers_shared_claims")]
    pub(super) fn collect_shared(
        mut self,
        device: &Device,
        early: Option<RegisterColumns>,
    ) -> Result<CollectRegisterEntries<Self, NativeIncrements>, KernelError<F>> {
        let Self::Shared { values, rows, .. } = &mut self else {
            return Err(KernelError::InvariantViolation {
                reason: "shared claims require native core rows",
            });
        };
        let columns = match early {
            Some(columns) if columns.len() == *rows => columns,
            _ => {
                let source = &values.read().map_err(compute_error)?[..*rows];
                RegisterColumns::fill(device, source.len(), |index| {
                    Ok::<_, KernelError<F>>(source[index].register_row())
                })?
            }
        };
        Ok(CollectRegisterEntries {
            entries: self,
            rs1_indices: columns.rs1,
            rs2_indices: columns.rs2,
            rd_indices: columns.rd,
            rd_inc: columns.rd_inc,
        })
    }

    pub(super) fn capture(
        gpu: &RegisterGpu,
        access: &RandomAccessRows,
        prefix: usize,
    ) -> Result<CollectRegisterEntries<Self, NativeIncrements>, KernelError<F>> {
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
        let mut increments = IncrementWriter::new(&gpu.device, prefix)?;
        let inc = increments.slots(prefix)?;
        #[cfg(feature = "parallel")]
        {
            let error = FirstErrorLatch::new();
            (
                slots.par_chunks_mut(1 << 14),
                rs1.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rs2.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                rd.spare_capacity_mut()[..prefix].par_chunks_mut(1 << 14),
                inc.par_chunks_mut(1 << 14),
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
            // three CPU index columns; extraction failure returned before this point.
            unsafe {
                rs1.set_len(prefix);
                rs2.set_len(prefix);
                rd.set_len(prefix);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (index, slot) in slots.iter_mut().enumerate() {
            let row = access.window::<RegisterCycleRow>(index)?;
            let _ = slot.write(NativeRow::from_row(row));
            rs1.push(row.rs1.map(|(index, _)| index));
            rs2.push(row.rs2.map(|(index, _)| index));
            rd.push(row.rd.map(|(index, ..)| index));
            let _ = inc[index].write(row.write_increment());
        }
        // SAFETY: every complete 40B row, including reserved bytes, was written
        // through the exclusive host slice before publication or any GPU access.
        let values = unsafe { values.assume_init() }.map_err(compute_error)?;
        drop(span);
        Ok(CollectRegisterEntries {
            entries: Self::Captured {
                values,
                unused_core: DeviceBuffer::zeroed(&gpu.device, 1).map_err(compute_error)?,
            },
            rs1_indices: rs1,
            rs2_indices: rs2,
            rd_indices: rd,
            // SAFETY: extraction failures return before publication; all joined
            // writers otherwise initialized the entire increment prefix.
            rd_inc: unsafe { increments.finish(prefix)? },
        })
    }
}
