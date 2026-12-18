use std::ops::Range;
use std::sync::mpsc;
use std::thread::{self, Builder};

use jolt_cuda::{Context, CudaError, DeviceBuffer, Lane, PinnedBuffer, Stream, Violation};
use jolt_riscv::JoltTraceRow;
use jolt_witness::RandomAccessRows;

use crate::packing::{Half, Packer, CHUNK};

/// Only [`Self::upload`] builds these buffers, so every live row has a
/// 32-byte slot block and an ID that indexes a 32-byte block of `tails`.
pub(crate) struct DeviceRows {
    values: DeviceBuffer<u8>,
    ids: DeviceBuffer<u32>,
    tails: DeviceBuffer<u8>,
}

impl DeviceRows {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn values(&self) -> &DeviceBuffer<u8> {
        &self.values
    }

    pub fn ids(&self) -> &DeviceBuffer<u32> {
        &self.ids
    }

    pub fn tails(&self) -> &DeviceBuffer<u8> {
        &self.tails
    }

    pub fn bytes(live: usize, entries: usize) -> usize {
        live * (size_of::<Half>() + size_of::<u32>()) + entries * size_of::<Half>()
    }

    pub(super) fn storage_bytes(&self) -> usize {
        Self::bytes(self.len(), self.tails.len() / size_of::<Half>())
    }

    pub fn upload(
        context: &Context,
        staging: &mut Option<Staging>,
        source: &RandomAccessRows,
        range: Range<usize>,
    ) -> Result<Self, CudaError> {
        let count = range.len();
        let rows = source
            .trace()
            .proof_rows()
            .get(range)
            .ok_or(CudaError::Contract {
                operation: "trace shard",
                violation: Violation::LengthMismatch {
                    from: source.physical_cycles(),
                    to: count,
                },
            })?;
        let stream = context.stream(Lane::Transfer);
        let mut values = DeviceBuffer::alloc(stream, count * size_of::<Half>())?;
        let mut ids = DeviceBuffer::alloc(stream, count)?;
        let mut packer = Packer::default();
        if !rows.is_empty() {
            let mut stage = match staging.take() {
                Some(stage) => stage,
                None => Staging::new(context, count)?,
            };
            stage.pack(rows, &mut packer, stream, &mut values, &mut ids)?;
            if stage.ids.len() == 2 * CHUNK {
                *staging = Some(stage);
            }
        }
        let data = bytemuck::must_cast_slice(packer.tails());
        let mut tails = DeviceBuffer::alloc(stream, data.len())?;
        tails.copy_in(stream, 0, data)?;
        values.hand_to(Lane::Compute)?;
        ids.hand_to(Lane::Compute)?;
        tails.hand_to(Lane::Compute)?;
        Ok(Self { values, ids, tails })
    }
}

pub(crate) struct Staging {
    values: PinnedBuffer<Half>,
    ids: PinnedBuffer<u32>,
}

impl Staging {
    fn new(context: &Context, count: usize) -> Result<Self, CudaError> {
        let capacity = if count <= CHUNK { count } else { 2 * CHUNK };
        Ok(Self {
            values: PinnedBuffer::zeroed(context, capacity)?,
            ids: PinnedBuffer::zeroed(context, capacity)?,
        })
    }

    fn pack(
        &mut self,
        rows: &[JoltTraceRow],
        packer: &mut Packer,
        stream: Stream<'_>,
        values: &mut DeviceBuffer<u8>,
        ids: &mut DeviceBuffer<u32>,
    ) -> Result<(), CudaError> {
        let mut copy = |offset, slots: &[Half], indices: &[u32]| {
            values.copy_in(
                stream,
                offset * size_of::<Half>(),
                bytemuck::must_cast_slice(slots),
            )?;
            ids.copy_in(stream, offset, indices)
        };
        if rows.len() <= CHUNK {
            let (slots, _) = self.values.split_at_mut(rows.len());
            let (indices, _) = self.ids.split_at_mut(rows.len());
            packer.pack(rows, slots, indices)?;
            return copy(0, slots, indices);
        }

        // Only the two borrowed halves cross threads. A half becomes writable
        // again once both synchronous copies have released it on the CUDA worker.
        thread::scope(|scope| {
            let (recycle, available) = mpsc::channel();
            let (submit, ready) = mpsc::channel();
            for half in self
                .values
                .chunks_mut(CHUNK)
                .zip(self.ids.chunks_mut(CHUNK))
            {
                recycle.send(half).map_err(|_| CudaError::WorkerStopped)?;
            }
            let producer = Builder::new()
                .spawn_scoped(scope, move || {
                    for chunk in rows.chunks(CHUNK) {
                        let (slots, indices) =
                            available.recv().map_err(|_| CudaError::WorkerStopped)?;
                        let (slots, _) = slots.split_at_mut(chunk.len());
                        let (indices, _) = indices.split_at_mut(chunk.len());
                        packer.pack(chunk, slots, indices)?;
                        submit
                            .send((slots, indices))
                            .map_err(|_| CudaError::WorkerStopped)?;
                    }
                    Ok(())
                })
                .map_err(|source| CudaError::WorkerSpawn { source })?;
            let mut offset = 0;
            for (slots, indices) in ready {
                copy(offset, slots, indices)?;
                offset += slots.len();
                let _ = recycle.send((slots, indices));
            }
            producer.join().map_err(|_| CudaError::WorkerStopped)?
        })
    }
}
