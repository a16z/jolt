//! Exact ordered bucket counts over already collected canonical columns.
use super::super::super::ram_val_check::metal::source::{Chunk, CHUNK};
use super::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Host bytes the count workers' per-address cursors may take together. The
/// fill scatters on the same workers, so this caps both passes' threads.
const COUNT_BYTES: usize = 144 << 20;
/// Addresses per task when the workers' counts are merged.
const MERGE: usize = 1 << 12;
struct Worker {
    start: usize,
    end: usize,
    addresses: Vec<u32>,
    tiles: Vec<u32>,
    increments: Vec<usize>,
}
pub(super) struct Layout {
    workers: Vec<Worker>,
    pub segments: Vec<Segment>,
    pub tiles: Vec<Segment>,
    pub bounded: Vec<u32>,
    pub hot: Vec<HotSegment>,
    pub chunks: Vec<HotChunk>,
    pub accesses: usize,
    pub union_rows: usize,
    pub hot_rows: usize,
    pub peak_bytes: usize,
    retain_increments: bool,
}
fn product(a: usize, b: usize) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("RAM source sizing overflow"))
}
fn sum(values: &[usize]) -> Result<usize, MetalError> {
    values.iter().try_fold(0usize, |total, value| {
        total
            .checked_add(*value)
            .ok_or_else(|| invalid("RAM source sizing overflow"))
    })
}
impl Layout {
    #[tracing::instrument(name = "metal_ram_rw_count", skip_all)]
    pub(super) fn new(
        device: &Device,
        columns: &RamAccessColumns,
        k: usize,
    ) -> Result<Option<Self>, MetalError> {
        let prefix = columns
            .addresses
            .prefix_len()
            .max(columns.value_prefix_len());
        if prefix == 0 {
            return Ok(None);
        }
        let max_buffer = device.limits().max_buffer_length;
        let max_eq = (1usize << columns.addresses.len().ilog2().div_ceil(2)) * size_of::<F>();
        if product(k, THREADS)? > u32::MAX as usize
            || product(k, 4 * size_of::<F>())? > max_buffer
            || product(prefix.div_ceil(TILE), 2 * size_of::<F>())? > max_buffer
            || max_eq > max_buffer
        {
            return Ok(None);
        }
        let per_worker = product(k, size_of::<u32>())?;
        if prefix > u32::MAX as usize || per_worker > COUNT_BYTES {
            return Ok(None);
        }
        #[cfg(feature = "parallel")]
        let workers = rayon::current_num_threads();
        #[cfg(not(feature = "parallel"))]
        let workers = 1;
        let workers = workers
            .min((COUNT_BYTES / per_worker.max(1)).max(1))
            .min(prefix.div_ceil(CHUNK).max(1));
        let stride = prefix.div_ceil(workers).div_ceil(CHUNK) * CHUNK;
        let count = |worker: usize| {
            let start = worker * stride;
            let end = (start + stride).min(prefix);
            let mut addresses = vec![0u32; k];
            let mut tiles = vec![0u32; (end - start).div_ceil(TILE)];
            let mut increments = vec![0usize; (end - start).div_ceil(CHUNK)];
            for row in start..end {
                let address = columns.addresses[row];
                let increment = columns.pre_value(row) != columns.post_value(row);
                if address != NO_ACCESS {
                    addresses[address as usize] += 1;
                }
                if address != NO_ACCESS || increment {
                    tiles[(row - start) / TILE] += 1;
                }
                if increment {
                    increments[(row - start) / CHUNK] += 1;
                }
            }
            Worker {
                start,
                end,
                addresses,
                tiles,
                increments,
            }
        };
        let count_workers = prefix.div_ceil(stride);
        #[cfg(feature = "parallel")]
        let mut workers: Vec<_> = (0..count_workers).into_par_iter().map(count).collect();
        #[cfg(not(feature = "parallel"))]
        let mut workers: Vec<_> = (0..count_workers).map(count).collect();
        // Three passes merge the workers' counts: per-address totals, the
        // running offsets with their descriptors, then every worker's first
        // slot at each address. Only the middle one is inherently serial.
        let total = |address: usize| -> u32 {
            workers.iter().map(|worker| worker.addresses[address]).sum()
        };
        #[cfg(feature = "parallel")]
        let totals: Vec<u32> = (0..k)
            .into_par_iter()
            .with_min_len(MERGE)
            .map(total)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let totals: Vec<u32> = (0..k).map(total).collect();
        let mut segments = Vec::with_capacity(k);
        let mut bounded = Vec::new();
        let mut hot = Vec::new();
        let mut chunks = Vec::new();
        let mut accesses = 0usize;
        let mut hot_rows = 0usize;
        for (address, &count) in totals.iter().enumerate() {
            let count = count as usize;
            let first = accesses;
            accesses = accesses
                .checked_add(count)
                .ok_or_else(|| invalid("RAM access count overflow"))?;
            let aux = hot_rows;
            if count > TILE {
                let index = hot.len();
                hot.push(HotSegment {
                    segment_index: u32_len(address)?,
                    first_chunk: u32_len(chunks.len())?,
                    chunk_count: u32_len(count.div_ceil(TILE))?,
                    aux_offset: u32_len(aux)?,
                });
                for part in 0..count.div_ceil(TILE) {
                    chunks.push(HotChunk {
                        hot_index: u32_len(index)?,
                        local_offset: u32_len(part * TILE)?,
                    });
                }
                hot_rows += count;
            } else if count > COLD {
                bounded.push(u32_len(address)?);
            }
            segments.push(Segment {
                offset: u32_len(first)?,
                length: u32_len(count)?,
                capacity: u32_len(count)?,
                aux_offset: u32_len(aux)?,
            });
        }
        drop(totals);
        // Offsets end at `accesses`, which fits `u32` with the prefix.
        let _ = u32_len(accesses)?;
        let mut parts: Vec<_> = workers
            .iter_mut()
            .map(|worker| worker.addresses.chunks_mut(MERGE))
            .collect();
        let cursors: Vec<Vec<&mut [u32]>> = (0..k.div_ceil(MERGE))
            .map(|_| parts.iter_mut().filter_map(Iterator::next).collect())
            .collect();
        let place = |(mut cursors, segments): (Vec<&mut [u32]>, &[Segment])| {
            for (index, segment) in segments.iter().enumerate() {
                let mut next = segment.offset;
                for worker in &mut cursors {
                    let count = worker[index];
                    worker[index] = next;
                    next += count;
                }
            }
        };
        #[cfg(feature = "parallel")]
        cursors
            .into_par_iter()
            .zip(segments.par_chunks(MERGE))
            .for_each(place);
        #[cfg(not(feature = "parallel"))]
        cursors
            .into_iter()
            .zip(segments.chunks(MERGE))
            .for_each(place);
        let mut tiles = Vec::with_capacity(prefix.div_ceil(TILE));
        let mut union_rows = 0usize;
        for worker in &workers {
            for &count in &worker.tiles {
                tiles.push(Segment {
                    offset: u32_len(union_rows)?,
                    length: count,
                    capacity: count,
                    aux_offset: 0,
                });
                union_rows += count as usize;
            }
        }
        let increments: usize = workers.iter().flat_map(|worker| &worker.increments).sum();
        let carry_bytes = sum(&[
            product(increments, size_of::<u32>() + size_of::<F>())?,
            product(prefix.div_ceil(CHUNK), size_of::<Chunk>())?,
        ])?;
        let retain_increments = carry_bytes <= CAPTURE_BYTES;
        let field_max = product(accesses.max(hot_rows).max(union_rows), size_of::<F>())?;
        if field_max > device.limits().max_buffer_length {
            return Ok(None);
        }
        let metadata = sum(&[
            product(k, size_of::<Segment>())?,
            product(tiles.len(), size_of::<Segment>())?,
            product(bounded.len(), size_of::<u32>())?,
            product(hot.len(), size_of::<HotSegment>())?,
            product(chunks.len(), size_of::<HotChunk>() + 2 * size_of::<u32>())?,
            product(hot.len(), size_of::<u32>())?,
        ])?;
        let resident = sum(&[
            product(accesses + hot_rows, 52)?,
            product(union_rows, 36)?,
            metadata,
        ])?;
        // Initial native host columns, exact count arenas, all resident planes and
        // bounded RamVal carry coexist during fill. Later roots/CPU conversion are
        // mutually exclusive with those host columns, not added to that phase.
        let shared_addresses = columns.addresses.retained_bytes();
        let host = sum(&[
            shared_addresses,
            product(
                columns.pre_values.capacity() + columns.post_values.capacity(),
                size_of::<u64>(),
            )?,
            product(k, size_of::<F>())?,
        ])?;
        let mut counts = product(workers.capacity(), size_of::<Worker>())?;
        for worker in &workers {
            counts = sum(&[
                counts,
                product(worker.addresses.capacity(), size_of::<u32>())?,
                product(worker.tiles.capacity(), size_of::<u32>())?,
                product(worker.increments.capacity(), size_of::<usize>())?,
            ])?;
        }
        // Host descriptors remain alive while Sequence::new copies each device
        // buffer. Count cursors are mutated in place, never cloned during fill.
        let host_metadata = sum(&[
            product(segments.capacity(), size_of::<Segment>())?,
            product(tiles.capacity(), size_of::<Segment>())?,
            product(bounded.capacity(), size_of::<u32>())?,
            product(hot.capacity(), size_of::<HotSegment>())?,
            product(chunks.capacity(), size_of::<HotChunk>())?,
            product(k, size_of::<u32>())?,
        ])?;
        // Flattening moves each Chunk's backing allocations, but old and new
        // Chunk headers coexist until the ordered append completes.
        let flatten = sum(&[
            product(prefix.div_ceil(CHUNK), size_of::<Chunk>())?,
            product(workers.len(), size_of::<Vec<Chunk>>())?,
        ])?;
        let carry = if retain_increments { carry_bytes } else { 0 };
        let initial = sum(&[
            resident,
            host,
            counts,
            host_metadata,
            flatten,
            carry,
            64 << 20,
        ])?;
        let partial_rows = sum(&[
            product(k, 3)?,
            product(chunks.len(), 2)?,
            product(tiles.len(), 3)?,
        ])?;
        let reduced_rows = sum(&[
            product(k.div_ceil(1024), 3)?,
            product(chunks.len().div_ceil(1024), 2)?,
            product(tiles.len().div_ceil(1024), 3)?,
        ])?;
        let round_scratch = sum(&[
            product(partial_rows + reduced_rows, size_of::<F>())?,
            product(tiles.len(), 4 * size_of::<F>())?,
        ])?;
        let final_roots = product(k, 4 * size_of::<F>() + size_of::<AddressMajorEntry<F>>())?;
        // RW val_init and the prepared RAF ra_folded/unmap tables coexist.
        let rounds = sum(&[
            resident,
            shared_addresses,
            product(k, 3 * size_of::<F>() + size_of::<u32>())?,
            round_scratch.max(final_roots),
            carry,
            64 << 20,
        ])?;
        let peak_bytes = initial.max(rounds);
        if let Err(error) = device.check_additional_peak(peak_bytes) {
            return match error {
                MetalError::CapacityExceeded { .. } => Ok(None),
                error => Err(error),
            };
        }
        Ok(Some(Self {
            workers,
            segments,
            tiles,
            bounded,
            hot,
            chunks,
            accesses,
            union_rows,
            hot_rows,
            peak_bytes,
            retain_increments,
        }))
    }
}

pub(super) struct Fields {
    pub blocks: DeviceBuffer<u32>,
    pub previous: DeviceBuffer<u64>,
    pub next: DeviceBuffer<u64>,
    pub values: DeviceBuffer<F>,
    pub ra: DeviceBuffer<F>,
}
pub(super) struct CycleFields {
    pub blocks: DeviceBuffer<u32>,
    pub h: DeviceBuffer<F>,
    pub inc: DeviceBuffer<F>,
}
struct PendingFields {
    blocks: DeviceBuffer<MaybeUninit<u32>>,
    previous: DeviceBuffer<MaybeUninit<u64>>,
    next: DeviceBuffer<MaybeUninit<u64>>,
    values: DeviceBuffer<MaybeUninit<F>>,
    ra: DeviceBuffer<MaybeUninit<F>>,
}
impl PendingFields {
    fn new(device: &Device, len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            blocks: DeviceBuffer::uninit(device, len)?,
            previous: DeviceBuffer::uninit(device, len)?,
            next: DeviceBuffer::uninit(device, len)?,
            values: DeviceBuffer::uninit(device, len)?,
            ra: DeviceBuffer::uninit(device, len)?,
        })
    }
    unsafe fn finish(self) -> Result<Fields, MetalError> {
        // SAFETY: caller completed the disjoint count-plan scatter over every slot.
        unsafe {
            Ok(Fields {
                blocks: self.blocks.assume_init()?,
                previous: self.previous.assume_init()?,
                next: self.next.assume_init()?,
                values: self.values.assume_init()?,
                ra: self.ra.assume_init()?,
            })
        }
    }
}
// A count plan gives each worker disjoint, bounded address and cycle ranges.
// The pointer never escapes the scoped parallel fill; buffer guards stay alive.
#[derive(Clone, Copy)]
struct Writer<T>(*mut MaybeUninit<T>);
// SAFETY: only the checked count-plan scatter uses this writer; no two workers
// write the same slot, and no reader exists until the fill has joined.
unsafe impl<T: Send> Send for Writer<T> {}
// SAFETY: see Send; shared access only writes disjoint preassigned slots.
unsafe impl<T: Send> Sync for Writer<T> {}
impl<T> Writer<T> {
    unsafe fn put(&self, index: usize, value: T) {
        // SAFETY: caller supplies a unique in-range slot from the prefix plan.
        unsafe {
            self.0.add(index).write(MaybeUninit::new(value));
        }
    }
}
impl Layout {
    #[tracing::instrument(name = "metal_ram_rw_native_fill", skip_all)]
    pub(super) fn fill(
        &mut self,
        device: &Device,
        columns: &RamAccessColumns,
        source: RandomAccessRows,
    ) -> Result<(Fields, CycleFields, Option<SparseSource>), MetalError> {
        let mut primary = PendingFields::new(device, self.accesses)?;
        let mut blocks = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, self.union_rows)?;
        let mut h = DeviceBuffer::<MaybeUninit<F>>::uninit(device, self.union_rows)?;
        let mut inc = DeviceBuffer::<MaybeUninit<F>>::uninit(device, self.union_rows)?;
        let ab = Writer(primary.blocks.write_uninit()?.as_mut_ptr());
        let ap = Writer(primary.previous.write_uninit()?.as_mut_ptr());
        let an = Writer(primary.next.write_uninit()?.as_mut_ptr());
        let av = Writer(primary.values.write_uninit()?.as_mut_ptr());
        // Every access starts with `ra = 1`, so that plane is filled in
        // order instead of scattered with the others.
        let ones = primary.ra.write_uninit()?;
        #[cfg(feature = "parallel")]
        ones.par_chunks_mut(1 << 16)
            .for_each(|ones| ones.fill(MaybeUninit::new(F::one())));
        #[cfg(not(feature = "parallel"))]
        ones.fill(MaybeUninit::new(F::one()));
        let cb = Writer(blocks.write_uninit()?.as_mut_ptr());
        let ch = Writer(h.write_uninit()?.as_mut_ptr());
        let ci = Writer(inc.write_uninit()?.as_mut_ptr());
        let tiles = &self.tiles;
        let retain = self.retain_increments;
        let fill = |worker: &mut Worker| {
            let mut chunks: Vec<_> = worker
                .increments
                .iter()
                .map(|&count| Chunk {
                    cycles: Vec::with_capacity(if retain { count } else { 0 }),
                    values: Vec::with_capacity(if retain { count } else { 0 }),
                })
                .collect();
            let mut cycle_cursor = tiles[worker.start / TILE].offset as usize;
            for row in worker.start..worker.end {
                let address = columns.addresses[row];
                let pre = columns.pre_value(row);
                let post = columns.post_value(row);
                let increment = columns.increment::<F>(row);
                // SAFETY: worker address cursors begin at ordered disjoint prefixes;
                // cycle rows cover its contiguous union range. The same immutable
                // columns supplied both counts and values, so every slot is filled once.
                unsafe {
                    if address != NO_ACCESS {
                        let cursor = &mut worker.addresses[address as usize];
                        let index = *cursor as usize;
                        *cursor += 1;
                        ab.put(index, row as u32);
                        ap.put(index, pre);
                        an.put(index, post);
                        av.put(index, F::from_u64(pre));
                    }
                    if address != NO_ACCESS || pre != post {
                        cb.put(cycle_cursor, row as u32);
                        ch.put(
                            cycle_cursor,
                            if address != NO_ACCESS {
                                F::one()
                            } else {
                                F::zero()
                            },
                        );
                        ci.put(cycle_cursor, increment);
                        cycle_cursor += 1;
                    }
                }
                if retain && pre != post {
                    let chunk = &mut chunks[(row - worker.start) / CHUNK];
                    chunk.cycles.push(row as u32);
                    chunk.values.push(increment);
                }
            }
            chunks
        };
        #[cfg(feature = "parallel")]
        let chunks: Vec<_> = self.workers.par_iter_mut().map(fill).collect();
        #[cfg(not(feature = "parallel"))]
        let chunks: Vec<_> = self.workers.iter_mut().map(fill).collect();
        let carry = if retain {
            let count = chunks.iter().map(Vec::len).sum();
            let mut ordered = Vec::with_capacity(count);
            for mut worker in chunks {
                ordered.append(&mut worker);
            }
            Some(SparseSource::from_chunks(columns, source, ordered))
        } else {
            None
        };
        // SAFETY: all workers joined; exact counts partition and initialize both planes.
        unsafe {
            Ok((
                primary.finish()?,
                CycleFields {
                    blocks: blocks.assume_init()?,
                    h: h.assume_init()?,
                    inc: inc.assume_init()?,
                },
                carry,
            ))
        }
    }
}
impl Fields {
    pub(super) fn zeroed(device: &Device, len: usize) -> Result<Self, MetalError> {
        Ok(Self {
            blocks: DeviceBuffer::zeroed(device, len)?,
            previous: DeviceBuffer::zeroed(device, len)?,
            next: DeviceBuffer::zeroed(device, len)?,
            values: DeviceBuffer::zeroed(device, len)?,
            ra: DeviceBuffer::zeroed(device, len)?,
        })
    }
}
