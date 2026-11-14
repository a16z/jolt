//! Bounded raw RAM records collected beside the existing address column.
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use jolt_witness::witnesses::RamHammingWeight;
use jolt_witness::{RandomAccessRows, WitnessBundle};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::super::ram_hamming_booleanity::HammingBlocks;
use super::*;

const CHUNK: usize = 1 << 14;
pub(crate) const CAP: usize = 64 << 20;
#[derive(Clone, Copy, PartialEq, Eq, WitnessBundle)]
struct RecordBundle {
    address: RemappedRamAddress,
    pre: RamReadValue,
    post: RamWriteValue,
    weight: RamHammingWeight,
}
/// What the pass still reads once the records no longer fit their cap.
#[derive(Clone, Copy, PartialEq, Eq, WitnessBundle)]
struct AccessBundle {
    address: RemappedRamAddress,
    weight: RamHammingWeight,
}
#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct AccessRecord {
    pub cycle: u32,
    pub address: u32,
    pub pre: u64,
    pub post: u64,
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RecordChunk {
    pub accesses: Vec<AccessRecord>,
    pub increments: Vec<(u32, i128)>,
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamCycleRecords {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub source: RandomAccessRows,
    pub addresses: Arc<RamAddresses>,
    pub chunks: Vec<RecordChunk>,
    pub value_prefix: usize,
}
/// One trace's address column, its Hamming-weight blocks and, when they fit
/// [`CAP`], its raw records, collected but not yet parked in a session.
pub(crate) struct CollectedRam {
    pub(super) addresses: Arc<RamAddresses>,
    pub(super) records: Option<RamCycleRecords>,
    hamming: HammingBlocks,
}

impl CollectedRam {
    /// The idle job that collects the value columns stage 2 opens with, for
    /// a trace whose records did not fit their cap.
    #[cfg(all(feature = "metal", feature = "parallel"))]
    pub fn early_values<F: JoltField>(&self) -> Option<EarlyRamValues<F>> {
        self.records
            .is_none()
            .then(|| EarlyRamValues::idle(Arc::clone(&self.addresses), self.hamming.source()))
    }

    pub fn park(self, session: &mut ProofSession) {
        session.park(SharedRamAddresses(self.addresses));
        session.park(self.hamming);
        if let Some(records) = self.records {
            session.park(Arc::new(records));
        }
    }
}

#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RecordUsage {
    read_write: bool,
    raf: bool,
}
impl RamCycleRecords {
    pub fn prepare<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<(), KernelError<F>> {
        if let Some(records) = session.state::<Arc<Self>>() {
            return records.validate(witness, cycles);
        }
        if session.state::<SharedRamAddresses>().is_some() {
            return Ok(());
        }
        if let Some(collected) = Self::collect_from(witness, cycles)? {
            collected.park(session);
        }
        Ok(())
    }

    /// Collects without a session, so a caller can run it beside other work
    /// and park the result afterwards. `None` when the witness has no
    /// random-access source over `cycles`.
    pub fn collect_from<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Option<CollectedRam>, KernelError<F>> {
        let Some(source) = witness
            .random_access()
            .filter(|source| source.cycles() == cycles && cycles <= u32::MAX as usize)
        else {
            return Ok(None);
        };
        Ok(Some(collect::<F>(source, cycles, CAP)?))
    }
    /// The record owner is needed only through both stage-2 preparations.
    pub fn consumed(session: &mut ProofSession, read_write: bool) {
        let mut usage = session.take::<RecordUsage>().unwrap_or_default();
        if read_write {
            usage.read_write = true;
        } else {
            usage.raf = true;
        }
        if usage.read_write && usage.raf {
            drop(session.take::<Arc<Self>>());
        } else {
            session.park(usage);
        }
    }

    pub fn accesses(&self) -> impl Iterator<Item = &AccessRecord> {
        self.chunks.iter().flat_map(|chunk| &chunk.accesses)
    }
    pub fn increments(&self) -> impl Iterator<Item = &(u32, i128)> {
        self.chunks.iter().flat_map(|chunk| &chunk.increments)
    }
    pub fn heap_bytes(&self) -> usize {
        self.chunks.capacity() * size_of::<RecordChunk>()
            + self
                .chunks
                .iter()
                .map(|chunk| {
                    chunk.accesses.capacity() * size_of::<AccessRecord>()
                        + chunk.increments.capacity() * size_of::<(u32, i128)>()
                })
                .sum::<usize>()
    }
    pub fn validate<F: JoltField>(
        &self,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<(), KernelError<F>> {
        if self.addresses.len() != cycles
            || !witness
                .random_access()
                .is_some_and(|source| source.same_source(&self.source))
        {
            return Err(KernelError::InvariantViolation {
                reason: "RAM records belong to another source or domain",
            });
        }
        Ok(())
    }
}

#[tracing::instrument(name = "ram_cycle_records_collect", skip_all, fields(accesses = tracing::field::Empty, increments = tracing::field::Empty, bytes = tracing::field::Empty, admitted = tracing::field::Empty))]
pub(super) fn collect<F: JoltField>(
    source: RandomAccessRows,
    cycles: usize,
    cap: usize,
) -> Result<CollectedRam, KernelError<F>> {
    let prefix = source.constant_suffix_start::<RecordBundle>(cycles)?;
    let retained = if prefix < cycles {
        let tail = source.window::<RecordBundle>(prefix)?;
        if tail.address.0.is_none() && tail.pre.0 == 0 && tail.post.0 == 0 {
            prefix
        } else {
            cycles
        }
    } else {
        cycles
    };
    let metadata = retained
        .div_ceil(CHUNK)
        .saturating_mul(2 * size_of::<RecordChunk>());
    let remaining = AtomicUsize::new(cap.saturating_sub(metadata));
    let declined = AtomicBool::new(metadata > cap);
    let value_prefix = AtomicUsize::new(0);
    let mut addresses = Vec::<u32>::with_capacity(retained);
    let slots = &mut addresses.spare_capacity_mut()[..retained];
    const BLOCK: usize = HammingBlocks::CYCLES;
    const { assert!(CHUNK.is_multiple_of(BLOCK)) };
    let blocks = retained.div_ceil(BLOCK);
    let mut patterns = Vec::<u16>::with_capacity(blocks);
    let pattern_slots = &mut patterns.spare_capacity_mut()[..blocks];
    type Outputs<'a> = (&'a mut [MaybeUninit<u32>], &'a mut [MaybeUninit<u16>]);
    let fill =
        |(chunk, (output, patterns)): (usize, Outputs<'_>)| -> Result<RecordChunk, KernelError<F>> {
            let mut records = RecordChunk {
                accesses: Vec::new(),
                increments: Vec::new(),
            };
            let first = chunk * CHUNK;
            let length = output.len();
            let mut local_prefix = 0;
            let mut pattern = 0u16;
            for (offset, out) in output.iter_mut().enumerate() {
                let cycle = first + offset;
                let mut pack = |weight: RamHammingWeight| {
                    pattern |= u16::from(weight.0) << (offset % BLOCK);
                    if offset % BLOCK == BLOCK - 1 || offset + 1 == length {
                        let _ = patterns[offset / BLOCK].write(std::mem::take(&mut pattern));
                    }
                };
                if declined.load(Ordering::Relaxed) {
                    let row = source.window::<AccessBundle>(cycle)?;
                    let _ = out.write(encode_address::<F>(row.address.0)?);
                    pack(row.weight);
                    continue;
                }
                let row = source.window::<RecordBundle>(cycle)?;
                let address = encode_address::<F>(row.address.0)?;
                let _ = out.write(address);
                pack(row.weight);
                if row.pre.0 != 0 || row.post.0 != 0 {
                    local_prefix = cycle + 1;
                }
                let increment = i128::from(row.post.0) - i128::from(row.pre.0);
                if (address == NO_ACCESS && increment == 0) || declined.load(Ordering::Relaxed) {
                    continue;
                }
                if records.accesses.capacity() == 0 {
                    let bytes = length * (size_of::<AccessRecord>() + size_of::<(u32, i128)>());
                    if remaining
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                            left.checked_sub(bytes)
                        })
                        .is_err()
                    {
                        declined.store(true, Ordering::Relaxed);
                        continue;
                    }
                    records.accesses = Vec::with_capacity(length);
                    records.increments = Vec::with_capacity(length);
                }
                if address != NO_ACCESS {
                    records.accesses.push(AccessRecord {
                        cycle: cycle as u32,
                        address,
                        pre: row.pre.0,
                        post: row.post.0,
                    });
                }
                // An unremappable access may still have a nonzero committed increment.
                if increment != 0 {
                    records.increments.push((cycle as u32, increment));
                }
            }
            let _ = value_prefix.fetch_max(local_prefix, Ordering::Relaxed);
            Ok(records)
        };
    #[cfg(feature = "parallel")]
    let chunks = slots
        .par_chunks_mut(CHUNK)
        .zip(pattern_slots.par_chunks_mut(CHUNK / BLOCK))
        .enumerate()
        .map(fill)
        .collect::<Result<Vec<_>, _>>()?;
    #[cfg(not(feature = "parallel"))]
    let chunks = slots
        .chunks_mut(CHUNK)
        .zip(pattern_slots.chunks_mut(CHUNK / BLOCK))
        .enumerate()
        .map(fill)
        .collect::<Result<Vec<_>, _>>()?;
    // SAFETY: every disjoint destination slot was written before successful
    // collection: each address by its cycle, each pattern word by the last
    // cycle of its block within the chunk.
    unsafe {
        addresses.set_len(retained);
        patterns.set_len(blocks);
    }
    let hamming = HammingBlocks::new(patterns, retained, source.clone());
    let addresses = Arc::new(RamAddresses::new(addresses, cycles));
    let records = (!declined.load(Ordering::Relaxed)).then(|| RamCycleRecords {
        source,
        addresses: Arc::clone(&addresses),
        chunks,
        value_prefix: value_prefix.load(Ordering::Relaxed),
    });
    let span = tracing::Span::current();
    let _ = span.record("admitted", records.is_some());
    if let Some(records) = &records {
        let _ = span.record("accesses", records.accesses().count());
        let _ = span.record("increments", records.increments().count());
        let _ = span.record("bytes", records.heap_bytes());
    }
    Ok(CollectedRam {
        addresses,
        records,
        hamming,
    })
}
