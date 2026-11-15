use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use jolt_field::Ring;
use jolt_poly::EqPolynomial;
#[cfg(test)]
use jolt_utils::unsafe_allocate_zero_vec;
use jolt_witness::RandomAccessRows;

use super::super::super::ram_trace::RamCycleRecords;
use super::*;

pub(crate) const CHUNK: usize = 1 << 14;
pub(crate) const CAPTURE_BYTES: usize = 512 << 20;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Chunk {
    pub(crate) cycles: Vec<u32>,
    pub(crate) values: Vec<F>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SparseSource {
    chunks: Vec<Chunk>,
    pub(super) addresses: Arc<RamAddresses>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(super) source: RandomAccessRows,
    pub(super) cycles: usize,
    pub(super) records: usize,
    pub(super) prefix: usize,
}

pub(super) struct UploadedIncrements {
    pub(super) cycles: DeviceBuffer<u32>,
    pub(super) values: DeviceBuffer<F>,
}

impl SparseSource {
    pub(crate) fn from_chunks(
        columns: &RamAccessColumns,
        source: RandomAccessRows,
        chunks: Vec<Chunk>,
    ) -> Self {
        let records = chunks.iter().map(|chunk| chunk.values.len()).sum();
        let prefix = chunks
            .iter()
            .rev()
            .find_map(|chunk| chunk.cycles.last())
            .map_or(0, |row| *row as usize + 1);
        Self {
            chunks,
            addresses: Arc::clone(&columns.addresses),
            source,
            cycles: columns.addresses.len(),
            records,
            prefix,
        }
    }
    pub(crate) fn from_records(source: &RamCycleRecords, cap: usize) -> Option<Self> {
        let prefix = source
            .increments()
            .last()
            .map_or(0, |(cycle, _)| *cycle as usize + 1);
        let count = source.increments().count();
        let chunks_len = prefix.div_ceil(CHUNK);
        let bytes = chunks_len
            .checked_mul(size_of::<Chunk>() + size_of::<usize>())?
            .checked_add(count.checked_mul(size_of::<u32>() + size_of::<F>())?)?;
        if bytes > cap {
            return None;
        }
        let mut counts = vec![0usize; chunks_len];
        for &(cycle, _) in source.increments() {
            counts[cycle as usize / CHUNK] += 1;
        }
        let mut chunks: Vec<_> = counts
            .iter()
            .map(|&count| Chunk {
                cycles: Vec::with_capacity(count),
                values: Vec::with_capacity(count),
            })
            .collect();
        for &(cycle, value) in source.increments() {
            let chunk = &mut chunks[cycle as usize / CHUNK];
            chunk.cycles.push(cycle);
            chunk.values.push(F::from_i128(value));
        }
        Some(Self {
            chunks,
            addresses: Arc::clone(&source.addresses),
            source: source.source.clone(),
            cycles: source.addresses.len(),
            records: count,
            prefix,
        })
    }
    #[tracing::instrument(name = "metal_ram_val_capture", skip_all, fields(records = tracing::field::Empty, admitted = tracing::field::Empty))]
    pub(crate) fn capture(
        columns: &RamAccessColumns,
        source: RandomAccessRows,
        cycles: usize,
        cap: usize,
    ) -> (Vec<F>, Option<Self>) {
        let len = columns.value_prefix_len();
        let metadata = len.div_ceil(CHUNK) * size_of::<Chunk>();
        if metadata > cap || len > u32::MAX as usize {
            return (map_indices(len, |cycle| columns.increment(cycle)), None);
        }
        let remaining = AtomicUsize::new(cap - metadata);
        let overflow = AtomicBool::new(false);
        let mut values = Vec::<F>::with_capacity(len);
        let destination = &mut values.spare_capacity_mut()[..len];
        let produce = |(chunk, output): (usize, &mut [MaybeUninit<F>])| {
            let first = chunk * CHUNK;
            let mut count = 0;
            for (offset, dst) in output.iter_mut().enumerate() {
                let value = columns.increment::<F>(first + offset);
                let _ = dst.write(value);
                count += usize::from(value != F::zero());
            }
            let bytes = count * (size_of::<u32>() + size_of::<F>());
            if overflow.load(Ordering::Relaxed)
                || remaining
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                        left.checked_sub(bytes)
                    })
                    .is_err()
            {
                overflow.store(true, Ordering::Relaxed);
                return Chunk {
                    cycles: Vec::new(),
                    values: Vec::new(),
                };
            }
            let mut records = Chunk {
                cycles: Vec::with_capacity(count),
                values: Vec::with_capacity(count),
            };
            for (offset, value) in output.iter().enumerate() {
                // SAFETY: the loop above initialized every output before this scan.
                let value = unsafe { value.assume_init() };
                if value != F::zero() {
                    records.cycles.push((first + offset) as u32);
                    records.values.push(value);
                }
            }
            records
        };
        #[cfg(feature = "parallel")]
        let chunks: Vec<_> = destination
            .par_chunks_mut(CHUNK)
            .enumerate()
            .map(produce)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let chunks: Vec<_> = destination
            .chunks_mut(CHUNK)
            .enumerate()
            .map(produce)
            .collect();
        // SAFETY: every disjoint chunk initialized all its entries even if capture failed.
        unsafe { values.set_len(len) };
        let admitted = !overflow.load(Ordering::Relaxed);
        let _ = tracing::Span::current().record("admitted", admitted);
        if !admitted {
            return (values, None);
        }
        let records = chunks.iter().map(|chunk| chunk.values.len()).sum();
        let prefix = chunks
            .iter()
            .rev()
            .find_map(|chunk| chunk.cycles.last())
            .map_or(0, |cycle| *cycle as usize + 1);
        let _ = tracing::Span::current().record("records", records);
        (
            values,
            Some(Self {
                chunks,
                addresses: Arc::clone(&columns.addresses),
                source,
                cycles,
                records,
                prefix,
            }),
        )
    }

    /// The nonzero increments as `(cycle, value)`, in increasing cycle order.
    pub(super) fn increments(&self) -> impl Iterator<Item = (u32, F)> + '_ {
        self.chunks.iter().flat_map(|chunk| {
            chunk
                .cycles
                .iter()
                .copied()
                .zip(chunk.values.iter().copied())
        })
    }

    pub(super) fn upload(&self, device: &Device) -> Result<UploadedIncrements, SumcheckError<F>> {
        let mut cycles = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, self.records)
            .map_err(compute_error)?;
        let mut values =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, self.records).map_err(compute_error)?;
        let mut cycle_output = cycles.write_uninit().map_err(compute_error)?;
        let mut value_output = values.write_uninit().map_err(compute_error)?;
        // One destination per chunk, so the chunks copy side by side.
        let mut parts = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            let (cycle_part, cycle_rest) = cycle_output.split_at_mut(chunk.cycles.len());
            let (value_part, value_rest) = value_output.split_at_mut(chunk.values.len());
            (cycle_output, value_output) = (cycle_rest, value_rest);
            parts.push((chunk, cycle_part, value_part));
        }
        let copy = |(chunk, cycle_part, value_part): (
            &Chunk,
            &mut [MaybeUninit<u32>],
            &mut [MaybeUninit<F>],
        )| {
            for (target, source) in cycle_part.iter_mut().zip(&chunk.cycles) {
                let _ = target.write(*source);
            }
            for (target, source) in value_part.iter_mut().zip(&chunk.values) {
                let _ = target.write(*source);
            }
        };
        #[cfg(feature = "parallel")]
        parts.into_par_iter().for_each(copy);
        #[cfg(not(feature = "parallel"))]
        parts.into_iter().for_each(copy);
        // SAFETY: ordered chunks partition both destinations and initialize all elements.
        unsafe {
            Ok(UploadedIncrements {
                cycles: cycles.assume_init().map_err(compute_error)?,
                values: values.assume_init().map_err(compute_error)?,
            })
        }
    }

    /// The increments bound at `weights`' width, on the host. Fixed source
    /// chunks align with every admitted binding width, so parallel writers
    /// remain disjoint.
    #[cfg(test)]
    pub(super) fn materialize(&self, weights: &[F]) -> Vec<F> {
        let width = weights.len();
        assert!(width.is_power_of_two() && width <= 16);
        let mut output = unsafe_allocate_zero_vec::<F>(self.prefix.div_ceil(width));
        let per_chunk = CHUNK / width;
        let fill = |(index, out): (usize, &mut [F])| {
            let chunk = &self.chunks[index];
            for (&cycle, &value) in chunk.cycles.iter().zip(&chunk.values) {
                let offset = cycle as usize % CHUNK;
                out[offset / width] += value * weights[offset % width];
            }
        };
        #[cfg(feature = "parallel")]
        output.par_chunks_mut(per_chunk).enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        for chunk in output.chunks_mut(per_chunk).enumerate() {
            fill(chunk);
        }
        output
    }
}

pub(super) fn branch_weights(challenges: &[F]) -> Vec<F> {
    EqPolynomial::evals(&challenges.iter().rev().copied().collect::<Vec<_>>(), None)
}
