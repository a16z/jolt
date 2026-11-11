use super::native::NativeRows;
use super::*;
use std::collections::VecDeque;

pub(super) struct Topology {
    pub rows: usize,
    pub entries: usize,
    pub masks: DeviceBuffer<u128>,
    pub offsets: DeviceBuffer<u16>,
    pub bases: DeviceBuffer<u32>,
}

struct PendingLevel {
    masks: DeviceBuffer<MaybeUninit<u128>>,
    offsets: DeviceBuffer<MaybeUninit<u16>>,
    counts: DeviceBuffer<MaybeUninit<u32>>,
    params: [u32; 3],
}

pub(super) enum TopologyQueue {
    Pending(PendingTopology),
    Ready(VecDeque<Topology>),
}

pub(super) struct PendingTopology {
    levels: Vec<PendingLevel>,
}

impl TopologyQueue {
    pub(super) fn new(
        gpu: &RegisterGpu,
        prefix: usize,
        log_t: usize,
        shared: u32,
    ) -> Result<Self, MetalError> {
        let mut levels = Vec::new();
        let mut input_rows = prefix;
        let mut rows = prefix.div_ceil(4);
        for _ in 2..=log_t {
            levels.push(PendingLevel {
                masks: DeviceBuffer::uninit_private(&gpu.device, rows)?,
                offsets: DeviceBuffer::uninit(&gpu.device, rows)?,
                counts: DeviceBuffer::uninit(&gpu.device, rows.div_ceil(THREADS))?,
                params: [
                    u32_shape(input_rows)?,
                    u32_shape(rows)?,
                    u32::from(levels.is_empty()) * (1 + shared),
                ],
            });
            input_rows = rows;
            rows = rows.div_ceil(2);
        }
        Ok(Self::Pending(PendingTopology { levels }))
    }

    pub(super) fn take_next(&mut self) -> Result<Topology, MetalError> {
        match self {
            Self::Ready(levels) => levels
                .pop_front()
                .ok_or_else(|| invalid("missing anticipated topology")),
            Self::Pending(_) => Err(invalid(
                "topology consumed before initial message completed",
            )),
        }
    }

    pub(super) fn encode<'a>(
        &'a self,
        gpu: &'a RegisterGpu,
        batch: &mut Batch<'a>,
        native: &'a NativeRows,
    ) -> Result<(), MetalError> {
        let Self::Pending(pending) = self else {
            return Err(invalid("topology encoded twice"));
        };
        for (index, level) in pending.levels.iter().enumerate() {
            // Geometry scans require all eight SIMD groups, including the
            // rounded final tile. Shader guards limit stores to logical rows.
            // First mode only reads native rows; the masks argument still needs
            // a full uint4 element. Its own pending output supplies that unused binding.
            let previous = if index == 0 {
                &level.masks
            } else {
                &pending.levels[index - 1].masks
            };
            gpu.encode(
                batch,
                "rw_native_geometry",
                &[
                    native.binding(),
                    Binding::buffer(previous),
                    Binding::buffer(&level.masks),
                    Binding::buffer(&level.offsets),
                    Binding::buffer(&level.counts),
                    Binding::value(&level.params),
                    native.core_binding(),
                ],
                (level.params[1] as usize)
                    .div_ceil(THREADS)
                    .checked_mul(THREADS)
                    .ok_or_else(|| invalid("topology grid size overflows"))?,
            )?;
        }
        Ok(())
    }

    /// Called only after the first message's tracked batch has completed.
    pub(super) unsafe fn complete(&mut self, gpu: &RegisterGpu) -> Result<(), MetalError> {
        let Self::Pending(pending) = std::mem::replace(self, Self::Ready(VecDeque::new())) else {
            return Err(invalid("topology completed twice"));
        };
        let span = tracing::info_span!("metal_registers_topology_counts").entered();
        let mut levels = VecDeque::new();
        for level in pending.levels {
            // SAFETY: each geometry dispatch writes every logical mask/local
            // offset and every group count; same-batch dependencies precede the wait.
            let (masks, offsets, mut counts) = unsafe {
                (
                    level.masks.assume_init()?,
                    level.offsets.assume_init()?,
                    level.counts.assume_init()?,
                )
            };
            let mut bases = Vec::with_capacity(counts.len());
            let mut entries = 0usize;
            for &count in counts.read()? {
                if count > 128 * THREADS as u32 {
                    return Err(invalid("topology tile exceeds 128 columns"));
                }
                bases.push(u32_shape(entries)?);
                entries = entries
                    .checked_add(count as usize)
                    .ok_or_else(|| invalid("topology count overflow"))?;
            }
            let _ = u32_shape(entries)?;
            levels.push_back(Topology {
                rows: masks.len(),
                entries,
                masks,
                offsets,
                bases: DeviceBuffer::from_slice(&gpu.device, &bases)?,
            });
        }
        *self = Self::Ready(levels);
        drop(span);
        Ok(())
    }
}
