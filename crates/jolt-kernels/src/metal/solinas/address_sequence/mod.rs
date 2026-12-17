use std::{
    any::Any,
    cmp::Reverse,
    mem::size_of,
    ops::Range,
    slice,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::{One, Prime128Offset6A23801F as AkitaField, Zero};
use jolt_lookup_tables::{tables::Suffixes, LookupTableKind, XLEN as RISCV_XLEN};
use metal::{
    objc::rc::autoreleasepool, Buffer, ComputePassDescriptor, ComputePipelineState,
    MTLDispatchType, MTLResourceOptions, MTLSize,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(test)]
use super::instruction_read_raf_claim_and_count_rank;
use super::{
    address_raf::AddressRafSums, address_suffix_full::AddressSuffixFullSums, allocate_buffer,
    buffer_from_slice, create_command_buffer, create_compute_encoder_with_descriptor,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, PendingFill, SolinasMetal,
    ADDRESS_RAF_BINS, ADDRESS_RAF_LANES, ADDRESS_SUFFIX_BINS, ADDRESS_SUFFIX_TABLES,
    INSTRUCTION_READ_RAF_SEGMENTS,
};

const RAF_PARTIAL_LANES: usize = 3;
const SUFFIX_MAX_SUFFIXES: usize = 5;
const SIMD_WIDTH: usize = 32;
const FUSED_CLASS_COUNT: usize = 6;
const FUSED_TILE_PIPELINES: [&str; FUSED_CLASS_COUNT] = [
    "solinas_address_fused_tile_simple",
    "solinas_address_fused_tile_range_check",
    "solinas_address_fused_tile_single_stream",
    "solinas_address_fused_tile_shiftw",
    "solinas_address_fused_tile_sign_extend_w",
    "solinas_address_fused_tile",
];
const FUSED_TILE_PHASE15_PIPELINE: &str = "solinas_address_fused_tile_phase15";
const FUSED_SUFFIX_FINALIZE_PIPELINE: &str = "solinas_address_fused_suffix_finalize";
const FUSED_RAF_FINALIZE_PIPELINE: &str = "solinas_address_fused_raf_finalize";
const FUSED_FIELDS: usize = (SUFFIX_MAX_SUFFIXES + RAF_PARTIAL_LANES) * ADDRESS_SUFFIX_BINS;
const FUSED_ACCUMULATOR_WORDS: usize = 4;
const FUSED_SOA5_WORDS: usize = 5;
const FUSED_SUFFIX_FINALIZE_GROUPS_PER_TABLE: usize = 8;
const FUSED_SUFFIX_FINALIZE_THREADS: usize = 256;
const FUSED_RAF_FINALIZE_GROUPS_PER_LANE: usize = 8;
const FUSED_RAF_FINALIZE_THREADS: usize = 256;
const FUSED_SMALL_TRACE_ROWS: usize = 20_000_000;
const FUSED_SMALL_TRACE_ROWS_PER_JOB: usize = 1 << 15;
const FUSED_SMALL_SEGMENT_MAX_ROWS: usize = 1 << 18;
const FUSED_SMALL_SEGMENT_ROWS_PER_JOB: usize = 1 << 13;
const FUSED_MEDIUM_SEGMENT_MAX_ROWS: usize = 1 << 20;
const FUSED_MEDIUM_SEGMENT_ROWS_PER_JOB: usize = 1 << 14;
const FUSED_LARGE_SEGMENT_MAX_ROWS: usize = 6_000_000;
const FUSED_LARGE_SEGMENT_ROWS_PER_JOB: usize = 1 << 15;
const FUSED_GENERIC_SUBSPLIT_MAX_ROWS: usize = 1 << 20;
const FUSED_GENERIC_SUBSPLIT_DIVISOR: usize = 8;
const FUSED_TILE_THREADS_CAP: usize = 512;
const FUSED_FULL_TG_MIN_JOBS: usize = 80;
const FUSED_NO_TABLE: u32 = u32::MAX;

// The opcodes must match `address_suffix_full_evaluate`, regardless of the Rust enum order.
const fn metal_suffix_kind(suffix: Suffixes) -> u8 {
    match suffix {
        Suffixes::One => 0,
        Suffixes::And => 1,
        Suffixes::AndNot => 2,
        Suffixes::Xor => 3,
        Suffixes::Or => 4,
        Suffixes::RightOperand => 5,
        Suffixes::RightOperandW => 6,
        Suffixes::UpperWord => 9,
        Suffixes::LowerWord => 10,
        Suffixes::LowerHalfWord => 11,
        Suffixes::LessThan => 12,
        Suffixes::GreaterThan => 13,
        Suffixes::Eq => 14,
        Suffixes::LeftOperandIsZero => 15,
        Suffixes::RightOperandIsZero => 16,
        Suffixes::Lsb => 17,
        Suffixes::DivByZero => 18,
        Suffixes::Pow2 => 19,
        Suffixes::Pow2W => 20,
        Suffixes::Rev8W => 21,
        Suffixes::RightShiftPadding => 22,
        Suffixes::RightShift => 23,
        Suffixes::RightShiftHelper => 24,
        Suffixes::SignExtension => 25,
        Suffixes::LeftShift => 26,
        Suffixes::SignExtensionUpperHalf => 28,
        Suffixes::SignExtensionRightOperand => 29,
        Suffixes::RightShiftW => 30,
        Suffixes::RightShiftWHelper => 31,
        Suffixes::LeftShiftWHelper => 32,
        Suffixes::LeftShiftW => 33,
        Suffixes::OverflowBitsZero => 34,
        Suffixes::XorRot16 => 35,
        Suffixes::XorRot24 => 36,
        Suffixes::XorRot32 => 37,
        Suffixes::XorRot63 => 38,
        Suffixes::XorRotW16 => 39,
        Suffixes::XorRotW12 => 40,
        Suffixes::XorRotW8 => 41,
        Suffixes::XorRotW7 => 42,
        Suffixes::Pow2OffsetW => 43,
        Suffixes::Pext => 44,
        Suffixes::PextHelper => 45,
        Suffixes::WindowSign => 46,
        Suffixes::WindowSignPow2 => 47,
        Suffixes::XorRotW22 => 48,
        Suffixes::XorRotW19 => 49,
        Suffixes::XorRotW6 => 50,
        Suffixes::SignExtensionW => 51,
        Suffixes::X31Y0 => 52,
        Suffixes::Pow2OffsetB => 53,
        Suffixes::Pow2OffsetH => 54,
        Suffixes::ShiftDataB => 56,
        Suffixes::ShiftDataH => 57,
        Suffixes::ShiftDataW => 58,
        Suffixes::OffsetScaleB => 59,
        Suffixes::OffsetScaleH => 60,
        Suffixes::OffsetScaleW => 61,
        Suffixes::XorRotL1Pairs => 62,
        Suffixes::TopYBit => 63,
        Suffixes::BottomXBit => 64,
        Suffixes::AddressOffsetB => 65,
        Suffixes::AddressOffsetH => 66,
        Suffixes::AddressOffsetW => 67,
        Suffixes::XorRot2 => 68,
        Suffixes::XorRot61 => 69,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AddressPhaseSequenceConfig {
    pub rows_per_threadgroup: usize,
    pub threads_per_threadgroup: Option<usize>,
}

impl Default for AddressPhaseSequenceConfig {
    fn default() -> Self {
        Self {
            rows_per_threadgroup: 1 << 16,
            threads_per_threadgroup: Some(1024),
        }
    }
}

pub(crate) const ADDRESS_PHASE_SUB_BUCKETS: usize = 3;
pub(crate) const ADDRESS_PHASE_SUB_SEGMENTS: usize =
    INSTRUCTION_READ_RAF_SEGMENTS * ADDRESS_PHASE_SUB_BUCKETS;

const fn suffix_kind_invariant_ge64(kind: u8) -> bool {
    !matches!(kind, 18 | 23 | 24 | 25 | 26 | 32 | 62 | 63)
}

fn table_invariant_ge64_mask() -> u64 {
    const _: () = assert!(ADDRESS_SUFFIX_TABLES < 64);
    static MASK: OnceLock<u64> = OnceLock::new();
    *MASK.get_or_init(|| {
        let mut mask = 0u64;
        for table in LookupTableKind::<RISCV_XLEN>::iter() {
            if table
                .suffixes()
                .iter()
                .all(|&suffix| suffix_kind_invariant_ge64(metal_suffix_kind(suffix)))
            {
                mask |= 1u64 << table.index();
            }
        }
        mask
    })
}

#[inline]
pub(crate) fn address_phase_invariant_table_mask() -> u64 {
    table_invariant_ge64_mask()
}

/// For a table invariant above 64 bits: bucket 0 if `hi == 0` (skip phases 1 through 7),
/// bucket 1 if `0 < hi < 255` (skip phases 1 through 6). All other rows use bucket 2.
/// Rows without a table use the same buckets as invariant tables.
#[inline(always)]
pub(crate) fn address_phase_upper_sub_bucket(
    lookup: u128,
    physical_rank: usize,
    invariant_mask: u64,
) -> usize {
    let hi = (lookup >> 64) as u64;
    if (hi >> 8) != 0 || hi == 0xff {
        return 2;
    }
    let invariant = if physical_rank < 2 * ADDRESS_SUFFIX_TABLES {
        ((invariant_mask >> (physical_rank >> 1)) & 1) != 0
    } else {
        true
    };
    if !invariant {
        2
    } else {
        usize::from(hi != 0)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SuffixParams {
    suffix_len: u32,
    job_count: u32,
    output_elements: u32,
    condense: u32,
    _pad: u32,
    phase: u32,
    skip_active: u32,
    skip_write_weights: u32,
    skip_scale: Fp128,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SuffixJob {
    start: u32,
    end: u32,
    table: u32,
    /// Bit 0 is `raf_flag`, bits 8..15 hold `skip_until` phase.
    raf_flag: u32,
}

#[derive(Clone, Copy, Default)]
struct FusedJobSlice {
    offset: usize,
    general_count: usize,
    skip7_count: usize,
    skip8_count: usize,
}

impl FusedJobSlice {
    const fn active_count(self, phase: u32, skip_active: bool) -> usize {
        if !skip_active || phase == 0 || phase >= 8 {
            self.general_count + self.skip7_count + self.skip8_count
        } else if phase == 7 {
            self.general_count + self.skip7_count
        } else {
            self.general_count
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RafFinalizeParams {
    raf0_offset: u32,
    raf0_count: u32,
    raf1_offset: u32,
    raf1_count: u32,
}

#[repr(usize)]
#[derive(Clone, Copy, Eq, PartialEq)]
enum FusedJobClass {
    Simple = 0,
    RangeCheck,
    SingleStream,
    ShiftW,
    SignExtendW,
    Generic,
}

#[derive(Clone, Copy, Default)]
struct FusedJobClasses {
    by_class: [FusedJobSlice; FUSED_CLASS_COUNT],
    raf0: FusedJobSlice,
    raf1: FusedJobSlice,
}

impl FusedJobClasses {
    const fn slice(&self, class: FusedJobClass) -> FusedJobSlice {
        self.by_class[class as usize]
    }
}

struct FusedPipelines {
    tiles: [ComputePipelineState; FUSED_CLASS_COUNT],
    tile_phase15: ComputePipelineState,
    suffix_finalize: ComputePipelineState,
    raf_finalize: ComputePipelineState,
    classes: FusedJobClasses,
    tile_threads: usize,
}

impl FusedPipelines {
    fn tile(&self, class: FusedJobClass) -> &ComputePipelineState {
        &self.tiles[class as usize]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SuffixTable {
    job_start: u32,
    job_end: u32,
    output_start: u32,
    suffix_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddressLookup {
    limbs: [u64; 2],
}

#[derive(Clone)]
pub(crate) struct ResidentLookupIndexPlane {
    lookups: Buffer,
    rows: usize,
    device_registry_id: u64,
    /// Retains any pooled buffer lease until the last clone drops.
    _owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl ResidentLookupIndexPlane {
    pub(super) fn from_buffer_with_owner(
        lookups: Buffer,
        rows: usize,
        device_registry_id: u64,
        owner: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Self {
        Self {
            lookups,
            rows,
            device_registry_id,
            _owner: owner,
        }
    }

    pub(super) fn owner(&self) -> Option<&Arc<dyn Any + Send + Sync>> {
        self._owner.as_ref()
    }

    copy_field_getters! { pub(crate), {
        len => rows: usize,
        device_registry_id: u64,
    }}
    ref_field_getters! { pub(crate), {
        lookups: Buffer,
    }}
}

#[cfg(feature = "allocative")]
impl Allocative for ResidentLookupIndexPlane {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_lookup_indices"),
            self.rows * size_of::<AddressLookup>(),
        );
        visitor.exit();
    }
}

struct AddressPhaseBuffers {
    lookups: Buffer,
    // Retain the scatter map until off-thread cycle handoff so its unmap does not block address preparation.
    _cycle_to_table_major: Buffer,
    weights: Buffer,
    previous_phase_table: Buffer,
    raf_output: Buffer,
    suffix_jobs: Buffer,
    class_job_indices: Buffer,
    suffix_tables: Buffer,
    suffix_kinds: Buffer,
    suffix_counts: Buffer,
    suffix_partials: Buffer,
    suffix_output: Buffer,
    suffix_params: Buffer,
}

struct PreparedAddressPhasePlanes {
    /// Declared ahead of `lookups` so an early drop drains the in-flight page
    /// touch before releasing the buffer.
    planes_touch: PendingFill,
    lookups: Buffer,
    cycle_to_table_major: Buffer,
    weights: Buffer,
    segment_ranges: [Range<usize>; INSTRUCTION_READ_RAF_SEGMENTS],
    segment_sub_ranges: [[Range<usize>; ADDRESS_PHASE_SUB_BUCKETS]; INSTRUCTION_READ_RAF_SEGMENTS],
    rows: usize,
}

struct ActiveSkipZero {
    next_suffix_len: u32,
    scale: AkitaField,
    skip7_suffix: Vec<AkitaField>,
    skip7_raf: [AkitaField; ADDRESS_RAF_LANES],
    skip8_suffix: Vec<AkitaField>,
    skip8_raf: [AkitaField; ADDRESS_RAF_LANES],
}

struct SkipJobEntry {
    job_idx: usize,
    table: u32,
    raf_flag: usize,
    skip_until: u8,
    start: usize,
    end: usize,
}

struct SkipZeroCache {
    jobs: Vec<SkipJobEntry>,
    suffix_kinds: Vec<u8>,
    suffix_counts: Vec<u8>,
    active: Option<ActiveSkipZero>,
}

pub(crate) struct AddressPhasePlanes(PreparedAddressPhasePlanes);

impl AddressPhasePlanes {
    pub(crate) fn selects_table(&self, table: usize) -> bool {
        (2 * (table + 1)..2 * (table + 2))
            .filter_map(|segment| self.0.segment_ranges.get(segment))
            .any(|range| !range.is_empty())
    }
}

pub struct AddressPhaseSequence {
    context: SolinasMetal,
    fused: FusedPipelines,
    buffers: AddressPhaseBuffers,
    rows: usize,
    suffix_jobs: usize,
    suffix_slots: usize,
    table_offsets: Vec<usize>,
    threads_per_threadgroup: usize,
    skip_cache: SkipZeroCache,
    weights_finalized: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddressPhaseSums {
    raf: AddressRafSums,
    suffix: AddressSuffixFullSums,
}

impl AddressPhaseSums {
    pub const fn raf(&self) -> &AddressRafSums {
        &self.raf
    }

    pub const fn suffix(&self) -> &AddressSuffixFullSums {
        &self.suffix
    }
}

impl SolinasMetal {
    /// Single-pass table-major plane construction over pre-counted blocks.
    pub(crate) fn prepare_address_phase_planes_from_blocks<B: Sync>(
        &self,
        blocks: &[B],
        block_counts: impl Fn(&B) -> &[u32; ADDRESS_PHASE_SUB_SEGMENTS],
        block_indices: impl Fn(&B) -> &[u32] + Sync,
        row_of: impl Fn(u32) -> Result<(u128, u8, usize), MetalError> + Sync,
    ) -> Result<AddressPhasePlanes, MetalError> {
        let invariant_mask = table_invariant_ge64_mask();
        let slot_counts: Vec<[u32; ADDRESS_PHASE_SUB_SEGMENTS]> =
            blocks.iter().map(|block| *block_counts(block)).collect();
        let mut totals = [0usize; ADDRESS_PHASE_SUB_SEGMENTS];
        let mut block_starts = Vec::with_capacity(blocks.len());
        let mut rows = 0usize;
        for counts in &slot_counts {
            block_starts.push(rows);
            let mut block_len = 0usize;
            for (total, &count) in totals.iter_mut().zip(counts) {
                let count = count as usize;
                *total += count;
                block_len += count;
            }
            rows += block_len;
        }
        if rows == 0 {
            return Err(MetalError::EmptyInput);
        }
        if u32::try_from(rows).is_err() {
            return Err(MetalError::InputTooLong(rows));
        }
        let mut starts = [0usize; ADDRESS_PHASE_SUB_SEGMENTS];
        let mut next = 0usize;
        for (start, total) in starts.iter_mut().zip(totals) {
            *start = next;
            next += total;
        }
        let physical_base = |logical: usize| {
            let physical = if logical < 2 {
                logical + INSTRUCTION_READ_RAF_SEGMENTS - 2
            } else {
                logical - 2
            };
            physical * ADDRESS_PHASE_SUB_BUCKETS
        };
        let segment_ranges = std::array::from_fn(|logical| {
            let base = physical_base(logical);
            starts[base]..starts[base] + totals[base] + totals[base + 1] + totals[base + 2]
        });
        let segment_sub_ranges = std::array::from_fn(|logical| {
            let base = physical_base(logical);
            std::array::from_fn(|sub| starts[base + sub]..starts[base + sub] + totals[base + sub])
        });
        let mut running = starts;
        let mut block_ranges = Vec::with_capacity(blocks.len());
        for counts in &slot_counts {
            let mut offsets = [0u32; ADDRESS_PHASE_SUB_SEGMENTS];
            let mut limits = [0u32; ADDRESS_PHASE_SUB_SEGMENTS];
            for (slot, &count) in counts.iter().enumerate() {
                let start =
                    u32::try_from(running[slot]).map_err(|_| MetalError::InputTooLong(rows))?;
                running[slot] += count as usize;
                let end =
                    u32::try_from(running[slot]).map_err(|_| MetalError::InputTooLong(rows))?;
                offsets[slot] = start;
                limits[slot] = end;
            }
            block_ranges.push((offsets, limits));
        }

        let lookup_bytes = byte_length::<u32>(rows.div_ceil(32) * 128)?;
        let lengths = [
            lookup_bytes,
            byte_length::<u32>(rows)?,
            byte_length::<Fp128>(rows)?,
        ];
        for requested in lengths {
            self.validate_buffer_length(requested)?;
        }
        let [lookup_bytes, inverse_bytes, weight_bytes] = lengths;
        let shared = MTLResourceOptions::StorageModeShared;
        let lookups = allocate_buffer(&self.device, lookup_bytes, shared)?;
        let cycle_to_table_major = allocate_buffer(&self.device, inverse_bytes, shared)?;
        let weights = allocate_buffer(&self.device, weight_bytes, shared)?;
        let lookups_address = lookups.contents() as usize;
        let inverse_address = cycle_to_table_major.contents() as usize;
        blocks
            .par_iter()
            .zip(block_ranges.into_par_iter())
            .zip(block_starts.into_par_iter())
            .try_for_each(|((block, (mut offsets, limits)), block_start)| {
                let indices = block_indices(block);
                let expected_len: usize = offsets
                    .iter()
                    .zip(&limits)
                    .map(|(&s, &e)| (e - s) as usize)
                    .sum();
                if indices.len() != expected_len {
                    return Err(MetalError::AddressPhaseLayoutLength {
                        expected: expected_len,
                        got: indices.len(),
                    });
                }
                for (local_idx, &index) in indices.iter().enumerate() {
                    let (lookup, _, rank) = row_of(index)?;
                    let sub = address_phase_upper_sub_bucket(lookup, rank, invariant_mask);
                    let slot = rank * ADDRESS_PHASE_SUB_BUCKETS + sub;
                    if rank >= INSTRUCTION_READ_RAF_SEGMENTS || offsets[slot] >= limits[slot] {
                        return Err(MetalError::InputTooLong(rank));
                    }
                    let position = offsets[slot] as usize;
                    offsets[slot] += 1;
                    let cycle = block_start + local_idx;
                    // SAFETY: `block_starts` and every block's `offsets..limits`
                    // come from the single `slot_counts` copy, so the ranges
                    // partition `0..rows` across blocks whatever `block_counts`
                    // returns. The checks above keep `position` inside this
                    // block's slot range and `cycle` inside
                    // `block_start..block_start + expected_len`.
                    unsafe {
                        let planes = lookups_address as *mut u32;
                        let base = ((position >> 5) << 7) | (position & 31);
                        planes.add(base).write(lookup as u32);
                        planes.add(base + 32).write((lookup >> 32) as u32);
                        planes.add(base + 64).write((lookup >> 64) as u32);
                        planes.add(base + 96).write((lookup >> 96) as u32);
                        (inverse_address as *mut u32)
                            .add(cycle)
                            .write(position as u32);
                    }
                }
                if offsets != limits {
                    return Err(MetalError::AddressPhaseLayoutLength {
                        expected: expected_len,
                        got: 0,
                    });
                }
                Ok::<(), MetalError>(())
            })?;
        let planes_touch =
            self.begin_touch_pages_pair_on_fill_queue(&lookups, lookups.length(), &lookups, 0)?;
        Ok(AddressPhasePlanes(PreparedAddressPhasePlanes {
            planes_touch,
            lookups,
            cycle_to_table_major,
            weights,
            segment_ranges,
            segment_sub_ranges,
            rows,
        }))
    }

    /// Scatters cycle-order block weights into table order, applying the scale returned by `fill_block`.
    pub(crate) fn prepare_address_phase_sequence_from_scaled_block_weights<B: Sync>(
        &self,
        planes: AddressPhasePlanes,
        config: AddressPhaseSequenceConfig,
        block_starts: &[usize],
        blocks: &[B],
        fill_block: impl Fn(usize, &B, &mut [AkitaField]) -> AkitaField + Sync,
    ) -> Result<AddressPhaseSequence, MetalError> {
        let AddressPhasePlanes(mut prepared) = planes;
        let rows = prepared.rows;
        if block_starts.len() != blocks.len() + 1
            || block_starts.first().copied() != Some(0)
            || block_starts.last().copied() != Some(rows)
            || block_starts.windows(2).any(|w| w[0] > w[1])
        {
            return Err(MetalError::AddressPhaseLayoutLength {
                expected: rows,
                got: block_starts.last().copied().unwrap_or(0),
            });
        }
        let max_block = block_starts
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let weights_address = prepared.weights.contents() as usize;
        // SAFETY: `prepare_address_phase_planes_from_blocks` initialized all `rows`
        // entries of the inverse as a permutation of `0..rows`, and nothing writes it afterwards.
        let inverse = unsafe {
            slice::from_raw_parts(prepared.cycle_to_table_major.contents().cast::<u32>(), rows)
        };
        blocks.par_iter().enumerate().for_each_init(
            || vec![AkitaField::zero(); max_block],
            |scratch, (block, block_data)| {
                let start = block_starts[block];
                let end = block_starts[block + 1];
                let sums = &mut scratch[..end - start];
                sums.fill(AkitaField::zero());
                let scale = fill_block(block, block_data, sums);
                if scale == AkitaField::one() {
                    for (&position, value) in inverse[start..end].iter().zip(sums.iter()) {
                        // SAFETY: `inverse` is a permutation of `0..rows` and `block_starts`
                        // partitions `0..rows`, so parallel blocks write disjoint slots.
                        unsafe {
                            (weights_address as *mut Fp128)
                                .add(position as usize)
                                .write(Fp128::from_jolt_field(value));
                        }
                    }
                } else {
                    for (&position, value) in inverse[start..end].iter().zip(sums.iter()) {
                        let scaled = *value * scale;
                        // SAFETY: `inverse` is a permutation of `0..rows` and `block_starts`
                        // partitions `0..rows`, so parallel blocks write disjoint slots.
                        unsafe {
                            (weights_address as *mut Fp128)
                                .add(position as usize)
                                .write(Fp128::from_jolt_field(&scaled));
                        }
                    }
                }
            },
        );
        self.touch_pages(&prepared.weights)?;
        prepared.planes_touch.wait_and_validate()?;
        self.prepare_address_phase_sequence_inner(prepared, config)
    }

    fn prepare_address_phase_sequence_inner(
        &self,
        prepared: PreparedAddressPhasePlanes,
        config: AddressPhaseSequenceConfig,
    ) -> Result<AddressPhaseSequence, MetalError> {
        let rows = prepared.rows;
        if rows == 0 {
            return Err(MetalError::EmptyInput);
        }
        if config.rows_per_threadgroup == 0 || config.rows_per_threadgroup > 1 << 16 {
            return Err(MetalError::InvalidAddressRafDirectRowsPerThreadgroup(
                config.rows_per_threadgroup,
            ));
        }

        let lookup_tables: Vec<_> = LookupTableKind::<RISCV_XLEN>::iter().collect();
        let mut suffix_kinds = vec![0u8; ADDRESS_SUFFIX_TABLES * SUFFIX_MAX_SUFFIXES];
        let mut suffix_counts = Vec::with_capacity(ADDRESS_SUFFIX_TABLES);
        let mut table_offsets = Vec::with_capacity(ADDRESS_SUFFIX_TABLES + 1);
        table_offsets.push(0usize);
        for table in &lookup_tables {
            let table_index = table.index();
            let suffixes = table.suffixes();
            if suffixes.len() > SUFFIX_MAX_SUFFIXES {
                return Err(MetalError::InvalidAddressSuffixCount {
                    table: table_index,
                    count: suffixes.len(),
                    maximum: SUFFIX_MAX_SUFFIXES,
                });
            }
            for (suffix, kind) in suffixes.iter().enumerate() {
                suffix_kinds[table_index * SUFFIX_MAX_SUFFIXES + suffix] = metal_suffix_kind(*kind);
            }
            suffix_counts.push(suffixes.len() as u8);
            table_offsets.push(table_offsets.last().copied().unwrap_or(0) + suffixes.len());
        }

        let (suffix_jobs, suffix_tables) = resident_suffix_schedule(
            rows,
            &prepared.segment_ranges,
            &prepared.segment_sub_ranges,
            config.rows_per_threadgroup,
            SuffixTableMeta {
                counts: &suffix_counts,
                kinds: &suffix_kinds,
                offsets: &table_offsets,
            },
        )?;
        let (class_job_indices, fused_classes) =
            classify_fused_jobs(&suffix_jobs, &suffix_counts, &suffix_kinds)?;

        let mut tiles = Vec::with_capacity(FUSED_CLASS_COUNT);
        for name in FUSED_TILE_PIPELINES {
            tiles.push(self.compile_named_pipeline(name)?);
        }
        let tiles: [ComputePipelineState; FUSED_CLASS_COUNT] = tiles
            .try_into()
            .map_err(|_| MetalError::InputTooLong(FUSED_CLASS_COUNT))?;
        let tile_phase15 = self.compile_named_pipeline(FUSED_TILE_PHASE15_PIPELINE)?;
        let phase15_limits = Self::limits(&tile_phase15);
        if phase15_limits.thread_execution_width != SIMD_WIDTH {
            return Err(MetalError::UnsupportedAddressRafExecutionWidth {
                pipeline: FUSED_TILE_PHASE15_PIPELINE,
                expected: SIMD_WIDTH,
                got: phase15_limits.thread_execution_width,
            });
        }
        let threads_per_threadgroup =
            Self::resolve_threadgroup_width(config.threads_per_threadgroup, phase15_limits)?;
        let tile_threads = threads_per_threadgroup.min(FUSED_TILE_THREADS_CAP);
        let fused = FusedPipelines {
            tiles,
            tile_phase15,
            suffix_finalize: self.compile_named_pipeline(FUSED_SUFFIX_FINALIZE_PIPELINE)?,
            raf_finalize: self.compile_named_pipeline(FUSED_RAF_FINALIZE_PIPELINE)?,
            classes: fused_classes,
            tile_threads,
        };

        let requested_tg_mem = (FUSED_FIELDS * FUSED_ACCUMULATOR_WORDS * size_of::<u32>()) as u64;
        let max_tg_mem = self.device.max_threadgroup_memory_length();
        if requested_tg_mem > max_tg_mem {
            return Err(MetalError::AddressSuffixThreadgroupMemory {
                requested: requested_tg_mem,
                maximum: max_tg_mem,
            });
        }
        for (pipeline, required_threads) in fused.tiles.iter().map(|p| (p, tile_threads)).chain([
            (&fused.suffix_finalize, FUSED_SUFFIX_FINALIZE_THREADS),
            (&fused.raf_finalize, FUSED_RAF_FINALIZE_THREADS),
        ]) {
            let limits = Self::limits(pipeline);
            if limits.thread_execution_width != SIMD_WIDTH
                || required_threads > limits.max_total_threads_per_threadgroup
            {
                return Err(MetalError::InvalidThreadgroupWidth {
                    requested: required_threads,
                    execution_width: limits.thread_execution_width,
                    maximum: limits.max_total_threads_per_threadgroup,
                });
            }
        }

        let suffix_slots = *table_offsets.last().unwrap_or(&0);
        let suffix_output_elements = suffix_slots
            .checked_mul(ADDRESS_SUFFIX_BINS)
            .ok_or(MetalError::InputTooLong(suffix_slots))?;
        let suffix_partial_elements = suffix_jobs
            .len()
            .checked_mul(FUSED_FIELDS)
            .ok_or(MetalError::InputTooLong(suffix_jobs.len()))?;
        let alloc_shared = |bytes: u64| -> Result<Buffer, MetalError> {
            self.validate_buffer_length(bytes)?;
            allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)
        };
        let upload_slice = |bytes: u64, make: &dyn Fn() -> Result<Buffer, MetalError>| {
            self.validate_buffer_length(bytes)?;
            make()
        };
        let suffix_params = SuffixParams {
            suffix_len: 120,
            job_count: to_u32(suffix_jobs.len())?,
            output_elements: to_u32(suffix_output_elements)?,
            condense: 0,
            _pad: 0,
            phase: 0,
            skip_active: 0,
            skip_write_weights: 0,
            skip_scale: Fp128::ONE,
        };
        let identity = [Fp128::ONE; ADDRESS_RAF_BINS];
        let skip_jobs: Vec<SkipJobEntry> = suffix_jobs
            .iter()
            .enumerate()
            .filter_map(|(job_idx, job)| {
                let skip_until = (job.raf_flag >> 8) as u8;
                matches!(skip_until, 7 | 8).then_some(SkipJobEntry {
                    job_idx,
                    table: job.table,
                    raf_flag: (job.raf_flag & 1) as usize,
                    skip_until,
                    start: job.start as usize,
                    end: job.end as usize,
                })
            })
            .collect();

        Ok(AddressPhaseSequence {
            context: self.clone(),
            fused,
            buffers: AddressPhaseBuffers {
                lookups: prepared.lookups,
                _cycle_to_table_major: prepared.cycle_to_table_major,
                weights: prepared.weights,
                previous_phase_table: upload_slice(
                    byte_length::<Fp128>(ADDRESS_RAF_BINS)?,
                    &|| buffer_from_slice(&self.device, &identity),
                )?,
                raf_output: alloc_shared(byte_length::<Fp128>(
                    ADDRESS_RAF_LANES * ADDRESS_RAF_BINS,
                )?)?,
                suffix_jobs: upload_slice(byte_length::<SuffixJob>(suffix_jobs.len())?, &|| {
                    buffer_from_slice(&self.device, &suffix_jobs)
                })?,
                class_job_indices: upload_slice(
                    byte_length::<u32>(class_job_indices.len())?,
                    &|| buffer_from_slice(&self.device, &class_job_indices),
                )?,
                suffix_tables: upload_slice(
                    byte_length::<SuffixTable>(suffix_tables.len())?,
                    &|| buffer_from_slice(&self.device, &suffix_tables),
                )?,
                suffix_kinds: upload_slice(byte_length::<u8>(suffix_kinds.len())?, &|| {
                    buffer_from_slice(&self.device, &suffix_kinds)
                })?,
                suffix_counts: upload_slice(byte_length::<u8>(suffix_counts.len())?, &|| {
                    buffer_from_slice(&self.device, &suffix_counts)
                })?,
                suffix_partials: alloc_shared(byte_length::<Fp128>(suffix_partial_elements)?)?,
                suffix_output: alloc_shared(byte_length::<Fp128>(suffix_output_elements)?)?,
                suffix_params: buffer_from_slice(&self.device, slice::from_ref(&suffix_params))?,
            },
            rows,
            suffix_jobs: suffix_jobs.len(),
            suffix_slots,
            table_offsets,
            threads_per_threadgroup,
            skip_cache: SkipZeroCache {
                jobs: skip_jobs,
                suffix_kinds,
                suffix_counts,
                active: None,
            },
            weights_finalized: false,
        })
    }
}

impl AddressPhaseSequence {
    fn materialize_deferred_skip_weights(&mut self) {
        let Some(active) = self.skip_cache.active.take() else {
            return;
        };
        if active.next_suffix_len >= 112 || active.scale == AkitaField::one() {
            return;
        }
        let last_completed_phase = ((120 - active.next_suffix_len) / 8).saturating_sub(1) as u8;
        let scale = active.scale;
        // SAFETY: `weights` holds `self.rows` elements and no command buffer is in flight.
        let weights = unsafe {
            slice::from_raw_parts_mut(self.buffers.weights.contents().cast::<Fp128>(), self.rows)
        };
        for job in &self.skip_cache.jobs {
            if job.skip_until > last_completed_phase {
                for slot in &mut weights[job.start..job.end] {
                    let scaled = slot.into_jolt_field::<AkitaField>() * scale;
                    *slot = Fp128::from_jolt_field(&scaled);
                }
            }
        }
    }

    pub fn phase(
        &mut self,
        suffix_len: u32,
        previous_phase_table: Option<&[Fp128; ADDRESS_RAF_BINS]>,
    ) -> Result<AddressPhaseSums, MetalError> {
        if suffix_len > 120 || !suffix_len.is_multiple_of(8) {
            return Err(MetalError::InvalidAddressRafSuffixLength(suffix_len));
        }
        if previous_phase_table.is_some() && suffix_len > 112 {
            return Err(MetalError::InvalidAddressRafCondensationSuffixLength(
                suffix_len,
            ));
        }
        if self.weights_finalized {
            return Err(MetalError::AddressPhaseWeightsFinalized);
        }
        if let Some(table) = previous_phase_table {
            self.context
                .validate_inputs("resident address condensation table", table)?;
            // SAFETY: `buffer_from_slice` made this buffer and `suffix_params`
            // as `StorageModeShared` Metal allocations, whose contents are
            // aligned beyond the 16 bytes `Fp128` and `SuffixParams` need; only
            // this sequence holds them, and `phase(&mut self)` waits for each
            // command it encodes.
            unsafe { write_buffer(&self.buffers.previous_phase_table, table)? };
        }
        let phase_idx = (120 - suffix_len) / 8;
        let (skip_active, next_scale, skip_scale) =
            match (previous_phase_table, &self.skip_cache.active) {
                (Some(prev_table), Some(active))
                    if suffix_len == active.next_suffix_len && phase_idx <= 8 =>
                {
                    let next_scale = active.scale * prev_table[0].into_jolt_field::<AkitaField>();
                    (true, Some(next_scale), Fp128::from_jolt_field(&next_scale))
                }
                _ => {
                    self.materialize_deferred_skip_weights();
                    (false, None, Fp128::ONE)
                }
            };
        let skip_write_weights = u32::from(suffix_len == 0 && previous_phase_table.is_some());

        let suffix_params = SuffixParams {
            suffix_len,
            job_count: self.suffix_jobs as u32,
            output_elements: (self.suffix_slots * ADDRESS_SUFFIX_BINS) as u32,
            condense: u32::from(previous_phase_table.is_some()),
            _pad: 0,
            phase: phase_idx,
            skip_active: u32::from(skip_active),
            skip_write_weights,
            skip_scale,
        };
        // SAFETY: as for `previous_phase_table` above.
        unsafe {
            write_buffer(&self.buffers.suffix_params, slice::from_ref(&suffix_params))?;
        }

        let fused = &self.fused;
        let raf_fin_params = RafFinalizeParams {
            raf0_offset: to_u32(fused.classes.raf0.offset)?,
            raf0_count: to_u32(fused.classes.raf0.active_count(phase_idx, skip_active))?,
            raf1_offset: to_u32(fused.classes.raf1.offset)?,
            raf1_count: to_u32(fused.classes.raf1.active_count(phase_idx, skip_active))?,
        };

        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let descriptor = ComputePassDescriptor::new();
            descriptor.set_dispatch_type(MTLDispatchType::Concurrent);
            let encoder = &create_compute_encoder_with_descriptor(&command_buffer, descriptor)?;
            let tg = MTLSize {
                width: fused.tile_threads as u64,
                height: 1,
                depth: 1,
            };
            let full_tg = MTLSize {
                width: self.threads_per_threadgroup as u64,
                height: 1,
                depth: 1,
            };
            let soa5_slot_bytes =
                (FUSED_SOA5_WORDS * ADDRESS_SUFFIX_BINS * size_of::<u32>()) as u64;
            let soa4_slot_bytes =
                (FUSED_ACCUMULATOR_WORDS * ADDRESS_SUFFIX_BINS * size_of::<u32>()) as u64;

            if suffix_len == 0 {
                encoder.set_compute_pipeline_state(&fused.tile_phase15);
                encoder.set_buffer(0, Some(&self.buffers.lookups), 0);
                encoder.set_buffer(1, Some(&self.buffers.weights), 0);
                encoder.set_buffer(2, Some(&self.buffers.suffix_jobs), 0);
                encoder.set_buffer(3, Some(&self.buffers.suffix_kinds), 0);
                encoder.set_buffer(4, Some(&self.buffers.suffix_counts), 0);
                encoder.set_buffer(5, Some(&self.buffers.previous_phase_table), 0);
                encoder.set_buffer(6, Some(&self.buffers.suffix_partials), 0);
                encoder.set_buffer(7, Some(&self.buffers.suffix_params), 0);
                encoder.set_threadgroup_memory_length(0, soa5_slot_bytes);
                encoder.dispatch_thread_groups(
                    MTLSize {
                        width: self.suffix_jobs as u64,
                        height: 1,
                        depth: 1,
                    },
                    if self.suffix_jobs >= FUSED_FULL_TG_MIN_JOBS {
                        full_tg
                    } else {
                        tg
                    },
                );
            } else {
                let classes = fused.classes;
                // Dispatch heaviest classes first so shorter jobs fill the tail wave.
                let rc_slots: u64 = if suffix_len <= 64 { 3 } else { 5 };
                let sew_slots: u64 = match suffix_len {
                    0..=24 => 2,
                    32 => 3,
                    40..=64 => 4,
                    _ => 5,
                };
                for (class, tg_mem, with_meta) in [
                    (FusedJobClass::Generic, 8 * soa4_slot_bytes, true),
                    (FusedJobClass::ShiftW, 6 * soa5_slot_bytes, true),
                    (FusedJobClass::SingleStream, 4 * soa5_slot_bytes, true),
                    (
                        FusedJobClass::SignExtendW,
                        sew_slots * soa5_slot_bytes,
                        false,
                    ),
                    (FusedJobClass::RangeCheck, rc_slots * soa5_slot_bytes, true),
                    (FusedJobClass::Simple, 4 * soa5_slot_bytes, true),
                ] {
                    let slice = classes.slice(class);
                    let count = slice.active_count(phase_idx, skip_active);
                    if count == 0 {
                        continue;
                    }
                    let byte_offset = (slice.offset * size_of::<u32>()) as u64;
                    encoder.set_compute_pipeline_state(fused.tile(class));
                    encoder.set_buffer(0, Some(&self.buffers.lookups), 0);
                    encoder.set_buffer(1, Some(&self.buffers.weights), 0);
                    encoder.set_buffer(2, Some(&self.buffers.suffix_jobs), 0);
                    encoder.set_buffer(3, Some(&self.buffers.class_job_indices), byte_offset);
                    if with_meta {
                        encoder.set_buffer(4, Some(&self.buffers.suffix_kinds), 0);
                        encoder.set_buffer(8, Some(&self.buffers.suffix_counts), 0);
                    }
                    encoder.set_buffer(5, Some(&self.buffers.previous_phase_table), 0);
                    encoder.set_buffer(6, Some(&self.buffers.suffix_partials), 0);
                    encoder.set_buffer(7, Some(&self.buffers.suffix_params), 0);
                    encoder.set_threadgroup_memory_length(0, tg_mem);
                    encoder.dispatch_thread_groups(
                        MTLSize {
                            width: count as u64,
                            height: 1,
                            depth: 1,
                        },
                        tg,
                    );
                }
            }

            encoder.memory_barrier_with_resources(&[&*self.buffers.suffix_partials]);

            encoder.set_compute_pipeline_state(&fused.suffix_finalize);
            encoder.set_buffer(0, Some(&self.buffers.suffix_partials), 0);
            encoder.set_buffer(1, Some(&self.buffers.suffix_tables), 0);
            encoder.set_buffer(2, Some(&self.buffers.suffix_output), 0);
            encoder.set_buffer(3, Some(&self.buffers.suffix_kinds), 0);
            encoder.set_buffer(4, Some(&self.buffers.suffix_jobs), 0);
            encoder.set_buffer(5, Some(&self.buffers.suffix_params), 0);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: (ADDRESS_SUFFIX_TABLES * FUSED_SUFFIX_FINALIZE_GROUPS_PER_TABLE) as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: FUSED_SUFFIX_FINALIZE_THREADS as u64,
                    height: 1,
                    depth: 1,
                },
            );

            encoder.set_compute_pipeline_state(&fused.raf_finalize);
            encoder.set_buffer(0, Some(&self.buffers.suffix_partials), 0);
            encoder.set_buffer(1, Some(&self.buffers.class_job_indices), 0);
            encoder.set_buffer(2, Some(&self.buffers.raf_output), 0);
            set_inline_bytes(encoder, 3, &raf_fin_params);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: (ADDRESS_RAF_LANES * FUSED_RAF_FINALIZE_GROUPS_PER_LANE) as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: FUSED_RAF_FINALIZE_THREADS as u64,
                    height: 1,
                    depth: 1,
                },
            );
            encoder.end_encoding();

            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<_, MetalError>(())
        })?;
        validate_completed_command(&command_buffer)?;

        let raf_elements = ADDRESS_RAF_LANES * ADDRESS_RAF_BINS;
        let suffix_elements = self.suffix_slots * ADDRESS_SUFFIX_BINS;
        // SAFETY: both shared output buffers have the stated capacities and
        // the command buffer completed before these reads.
        let raf_values = unsafe {
            slice::from_raw_parts(
                self.buffers.raf_output.contents().cast::<Fp128>(),
                raf_elements,
            )
        };
        // SAFETY: see the preceding output-buffer synchronization argument.
        let suffix_values = unsafe {
            slice::from_raw_parts(
                self.buffers.suffix_output.contents().cast::<Fp128>(),
                suffix_elements,
            )
        };
        self.context
            .validate_inputs("resident address RAF output", raf_values)?;
        self.context
            .validate_inputs("resident address suffix output", suffix_values)?;
        let mut raf_vec = raf_values.to_vec();
        let mut suffix_vec = suffix_values.to_vec();
        if skip_write_weights != 0 {
            self.weights_finalized = true;
        }
        if !self.skip_cache.jobs.is_empty() {
            if suffix_len == 120 && previous_phase_table.is_none() {
                const KIND_ONE: u8 = metal_suffix_kind(Suffixes::One);
                // SAFETY: `suffix_partials` holds `suffix_jobs * FUSED_FIELDS` elements and
                // the command buffer completed before these reads.
                let partials = unsafe {
                    slice::from_raw_parts(
                        self.buffers.suffix_partials.contents().cast::<Fp128>(),
                        self.suffix_jobs * FUSED_FIELDS,
                    )
                };
                let checked = |val: Fp128| -> Result<AkitaField, MetalError> {
                    self.context
                        .validate_inputs("resident address skip snapshot", slice::from_ref(&val))?;
                    Ok(val.into_jolt_field())
                };
                let (mut skip7_suffix, mut skip8_suffix) = (
                    vec![AkitaField::zero(); self.suffix_slots],
                    vec![AkitaField::zero(); self.suffix_slots],
                );
                let (mut skip7_raf, mut skip8_raf) = (
                    [AkitaField::zero(); ADDRESS_RAF_LANES],
                    [AkitaField::zero(); ADDRESS_RAF_LANES],
                );
                for job in &self.skip_cache.jobs {
                    let base = job.job_idx * FUSED_FIELDS;
                    let (dst_suffix, dst_raf) = if job.skip_until == 7 {
                        (&mut skip7_suffix, &mut skip7_raf)
                    } else {
                        (&mut skip8_suffix, &mut skip8_raf)
                    };
                    if job.table != FUSED_NO_TABLE {
                        let t = job.table as usize;
                        let out_start = self.table_offsets[t];
                        for slot in 0..usize::from(self.skip_cache.suffix_counts[t]) {
                            let src_slot = if self.skip_cache.suffix_kinds
                                [t * SUFFIX_MAX_SUFFIXES + slot]
                                == KIND_ONE
                            {
                                SUFFIX_MAX_SUFFIXES
                            } else {
                                slot
                            };
                            dst_suffix[out_start + slot] +=
                                checked(partials[base + src_slot * ADDRESS_SUFFIX_BINS])?;
                        }
                    }
                    for lane in 0..RAF_PARTIAL_LANES {
                        dst_raf[job.raf_flag * RAF_PARTIAL_LANES + lane] += checked(
                            partials[base + (SUFFIX_MAX_SUFFIXES + lane) * ADDRESS_SUFFIX_BINS],
                        )?;
                    }
                }
                self.skip_cache.active = Some(ActiveSkipZero {
                    next_suffix_len: 112,
                    scale: AkitaField::one(),
                    skip7_suffix,
                    skip7_raf,
                    skip8_suffix,
                    skip8_raf,
                });
            } else if let (true, Some(scale), Some(active)) =
                (skip_active, next_scale, self.skip_cache.active.as_mut())
            {
                active.scale = scale;
                if phase_idx <= 7 {
                    let include_skip7 = phase_idx <= 6;
                    let add_bin0 = |dst: &mut [Fp128], slot: usize, term: AkitaField| {
                        let delta = scale * term;
                        if !delta.is_zero() {
                            let idx = slot * ADDRESS_SUFFIX_BINS;
                            let sum = dst[idx].into_jolt_field::<AkitaField>() + delta;
                            dst[idx] = Fp128::from_jolt_field(&sum);
                        }
                    };
                    for s in 0..self.suffix_slots {
                        let term = if include_skip7 {
                            active.skip7_suffix[s] + active.skip8_suffix[s]
                        } else {
                            active.skip8_suffix[s]
                        };
                        add_bin0(&mut suffix_vec, s, term);
                    }
                    for g in 0..ADDRESS_RAF_LANES {
                        // At `suffix_len == 64` (phase 7), `upper_all_ones` (`g == 5`) equals
                        // `mass` (`g == 3`) for all `hi == 0` (`skip8`) rows.
                        let term = if include_skip7 {
                            active.skip7_raf[g] + active.skip8_raf[g]
                        } else if g == 5 {
                            active.skip8_raf[3]
                        } else {
                            active.skip8_raf[g]
                        };
                        add_bin0(&mut raf_vec, g, term);
                    }
                    active.next_suffix_len -= 8;
                } else {
                    self.skip_cache.active = None;
                }
            }
        }
        Ok(AddressPhaseSums {
            raf: AddressRafSums::from_values(raf_vec),
            suffix: AddressSuffixFullSums::from_values(suffix_vec, self.table_offsets.clone()),
        })
    }
}

fn classify_table_job(
    table: u32,
    raf_flag: u32,
    suffix_counts: &[u8],
    suffix_kinds: &[u8],
) -> FusedJobClass {
    use Suffixes as S;
    const fn k(s: S) -> u8 {
        metal_suffix_kind(s)
    }
    if table == FUSED_NO_TABLE {
        return FusedJobClass::Simple;
    }
    let t = table as usize;
    let sc = usize::from(suffix_counts[t]);
    let kinds = &suffix_kinds[t * SUFFIX_MAX_SUFFIXES..t * SUFFIX_MAX_SUFFIXES + sc];
    let eq =
        |exp: &[S]| kinds.len() == exp.len() && kinds.iter().zip(exp).all(|(&a, &b)| a == k(b));
    let non_one = kinds.iter().filter(|&&x| x != k(S::One)).count();
    if non_one == 0 {
        return FusedJobClass::Simple;
    }
    let raf = raf_flag != 0;
    if raf && (eq(&[S::One, S::LowerWord]) || eq(&[S::One, S::LowerWord, S::Lsb])) {
        return FusedJobClass::RangeCheck;
    }
    if non_one == 1 && sc <= 2 {
        let single = if sc == 2 && kinds[0] == k(S::One) {
            kinds[1]
        } else {
            kinds[0]
        };
        if matches!(single, 12..=16) || (!raf && matches!(single, 1..=4 | 39..=42 | 48..=50)) {
            return FusedJobClass::SingleStream;
        }
        return FusedJobClass::Simple;
    }
    if !raf
        && (eq(&[S::RightShiftWHelper, S::RightShiftW, S::LeftShiftW, S::One])
            || eq(&[S::RightShiftW, S::RightShiftWHelper, S::Lsb, S::X31Y0]))
    {
        return FusedJobClass::ShiftW;
    }
    if raf && eq(&[S::One, S::LowerHalfWord, S::SignExtensionUpperHalf]) {
        return FusedJobClass::SignExtendW;
    }
    FusedJobClass::Generic
}

fn classify_fused_jobs(
    jobs: &[SuffixJob],
    suffix_counts: &[u8],
    suffix_kinds: &[u8],
) -> Result<(Vec<u32>, FusedJobClasses), MetalError> {
    let mut buckets: [Vec<u32>; FUSED_CLASS_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut raf0 = Vec::new();
    let mut raf1 = Vec::new();

    for (index, job) in jobs.iter().enumerate() {
        let job_idx = u32::try_from(index).map_err(|_| MetalError::InputTooLong(index))?;
        if (job.raf_flag & 1) == 0 {
            raf0.push(job_idx);
        } else {
            raf1.push(job_idx);
        }
        let class = classify_table_job(job.table, job.raf_flag & 1, suffix_counts, suffix_kinds);
        buckets[class as usize].push(job_idx);
    }

    let mut indices = Vec::with_capacity(jobs.len() * 2);
    let mut pack = |bucket: Vec<u32>| -> FusedJobSlice {
        let mut general = Vec::new();
        let mut skip7 = Vec::new();
        let mut skip8 = Vec::new();
        for idx in bucket {
            match jobs[idx as usize].raf_flag >> 8 {
                7 => skip7.push(idx),
                8 => skip8.push(idx),
                _ => general.push(idx),
            }
        }
        for v in [&mut general, &mut skip7, &mut skip8] {
            v.sort_unstable_by_key(|&idx| {
                let j = jobs[idx as usize];
                Reverse(j.end - j.start)
            });
        }
        let offset = indices.len();
        let slice = FusedJobSlice {
            offset,
            general_count: general.len(),
            skip7_count: skip7.len(),
            skip8_count: skip8.len(),
        };
        indices.extend(general);
        indices.extend(skip7);
        indices.extend(skip8);
        slice
    };

    let classes = FusedJobClasses {
        by_class: buckets.map(&mut pack),
        raf0: pack(raf0),
        raf1: pack(raf1),
    };
    Ok((indices, classes))
}

fn push_segment_jobs(
    jobs: &mut Vec<SuffixJob>,
    range: &Range<usize>,
    sub_ranges: &[Range<usize>; ADDRESS_PHASE_SUB_BUCKETS],
    table: u32,
    raf_flag: bool,
    rows_per_threadgroup: usize,
) -> Result<(), MetalError> {
    let [skip8, skip7, general] = sub_ranges;
    let total = range.len();
    if total == 0 {
        return Ok(());
    }
    if skip8.len() == total {
        return push_flag_jobs(jobs, range, table, raf_flag, 8, rows_per_threadgroup);
    }
    if skip8.len() + skip7.len() == total {
        if total < 2 * rows_per_threadgroup || skip8.is_empty() || skip7.is_empty() {
            return push_flag_jobs(jobs, range, table, raf_flag, 7, rows_per_threadgroup);
        }
        push_flag_jobs(jobs, skip8, table, raf_flag, 8, rows_per_threadgroup)?;
        return push_flag_jobs(jobs, skip7, table, raf_flag, 7, rows_per_threadgroup);
    }
    if total < 2 * rows_per_threadgroup {
        return push_flag_jobs(jobs, range, table, raf_flag, 0, rows_per_threadgroup);
    }
    let min_split = (rows_per_threadgroup / 4).max(1);
    let mut s8 = skip8.clone();
    let mut s7 = skip7.clone();
    let mut gen = general.clone();
    if !s8.is_empty() && s8.len() < min_split {
        s7 = s8.start..s7.end;
        s8 = s8.start..s8.start;
    }
    if !s7.is_empty() && s7.len() < min_split {
        gen = s7.start..gen.end;
        s7 = s7.start..s7.start;
    }
    push_flag_jobs(jobs, &s8, table, raf_flag, 8, rows_per_threadgroup)?;
    push_flag_jobs(jobs, &s7, table, raf_flag, 7, rows_per_threadgroup)?;
    push_flag_jobs(jobs, &gen, table, raf_flag, 0, rows_per_threadgroup)
}

struct SuffixTableMeta<'a> {
    counts: &'a [u8],
    kinds: &'a [u8],
    offsets: &'a [usize],
}

fn fused_segment_stride(
    total_rows: usize,
    seg_len: usize,
    rows_per_threadgroup: usize,
    class: FusedJobClass,
) -> usize {
    let small_trace = total_rows <= FUSED_SMALL_TRACE_ROWS;
    let base = if small_trace {
        rows_per_threadgroup.min(FUSED_SMALL_TRACE_ROWS_PER_JOB)
    } else {
        rows_per_threadgroup
    }
    .max(1);
    if class == FusedJobClass::Generic && seg_len <= FUSED_GENERIC_SUBSPLIT_MAX_ROWS {
        return (rows_per_threadgroup / FUSED_GENERIC_SUBSPLIT_DIVISOR).max(1);
    }
    // Larger jobs reduce partials when a segment has enough work to occupy the GPU.
    if !small_trace
        && matches!(
            class,
            FusedJobClass::SingleStream | FusedJobClass::RangeCheck
        )
        && seg_len > FUSED_SMALL_SEGMENT_MAX_ROWS
    {
        return base;
    }
    if seg_len <= FUSED_SMALL_SEGMENT_MAX_ROWS {
        base.clamp(1, FUSED_SMALL_SEGMENT_ROWS_PER_JOB)
    } else if seg_len <= FUSED_MEDIUM_SEGMENT_MAX_ROWS {
        base.clamp(1, FUSED_MEDIUM_SEGMENT_ROWS_PER_JOB)
    } else if seg_len <= FUSED_LARGE_SEGMENT_MAX_ROWS {
        base.clamp(1, FUSED_LARGE_SEGMENT_ROWS_PER_JOB)
    } else {
        base
    }
}

fn resident_suffix_schedule(
    rows: usize,
    ranges: &[Range<usize>; INSTRUCTION_READ_RAF_SEGMENTS],
    sub_ranges: &[[Range<usize>; ADDRESS_PHASE_SUB_BUCKETS]; INSTRUCTION_READ_RAF_SEGMENTS],
    rows_per_threadgroup: usize,
    meta: SuffixTableMeta<'_>,
) -> Result<(Vec<SuffixJob>, Vec<SuffixTable>), MetalError> {
    let mut jobs = Vec::new();
    let mut tables = Vec::with_capacity(ADDRESS_SUFFIX_TABLES);
    for table in 0..ADDRESS_SUFFIX_TABLES {
        let false_seg = 2 * (table + 1);
        let true_seg = false_seg + 1;
        let false_range = &ranges[false_seg];
        let true_range = &ranges[true_seg];
        if false_range.end != true_range.start {
            return Err(MetalError::InvalidInstructionReadRafGrouped(
                "table flag ranges are not adjacent".to_owned(),
            ));
        }
        let job_start = to_u32(jobs.len())?;
        for (seg, range, raf_flag) in [
            (false_seg, false_range, false),
            (true_seg, true_range, true),
        ] {
            let class =
                classify_table_job(table as u32, u32::from(raf_flag), meta.counts, meta.kinds);
            let stride = fused_segment_stride(rows, range.len(), rows_per_threadgroup, class);
            push_segment_jobs(
                &mut jobs,
                range,
                &sub_ranges[seg],
                table as u32,
                raf_flag,
                stride,
            )?;
        }
        tables.push(SuffixTable {
            job_start,
            job_end: to_u32(jobs.len())?,
            output_start: to_u32(meta.offsets[table])?,
            suffix_count: u32::from(meta.counts[table]),
        });
    }
    if jobs.is_empty() {
        return Err(MetalError::EmptyAddressSuffixBuckets);
    }
    for (seg, range, raf_flag) in [(0, &ranges[0], false), (1, &ranges[1], true)] {
        let stride = fused_segment_stride(
            rows,
            range.len(),
            rows_per_threadgroup,
            FusedJobClass::Simple,
        );
        push_segment_jobs(
            &mut jobs,
            range,
            &sub_ranges[seg],
            FUSED_NO_TABLE,
            raf_flag,
            stride,
        )?;
    }
    if ranges.iter().any(|range| range.end > rows) {
        return Err(MetalError::InvalidInstructionReadRafGrouped(
            "suffix schedule exceeds the row domain".to_owned(),
        ));
    }
    Ok((jobs, tables))
}

fn push_flag_jobs(
    jobs: &mut Vec<SuffixJob>,
    range: &Range<usize>,
    table: u32,
    raf_flag: bool,
    skip_until: u8,
    rows_per_threadgroup: usize,
) -> Result<(), MetalError> {
    let encoded_flag = u32::from(raf_flag) | (u32::from(skip_until) << 8);
    for start in range.clone().step_by(rows_per_threadgroup) {
        let end = (start + rows_per_threadgroup).min(range.end);
        jobs.push(SuffixJob {
            start: to_u32(start)?,
            end: to_u32(end)?,
            table,
            raf_flag: encoded_flag,
        });
    }
    Ok(())
}

pub(super) fn to_u32(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| MetalError::InputTooLong(value))
}

/// # Safety
/// `buffer` must be shared storage whose host mapping is aligned for `T`, and
/// no GPU command or other host view may access it during this call.
unsafe fn write_buffer<T: Copy>(buffer: &Buffer, values: &[T]) -> Result<(), MetalError> {
    if byte_length::<T>(values.len())? > buffer.length() {
        return Err(MetalError::InputTooLong(values.len()));
    }
    // SAFETY: the buffer holds `values.len()` elements of `T` (checked above);
    // the caller's contract covers storage mode, alignment and exclusive access.
    let output = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<T>(), values.len()) };
    output.copy_from_slice(values);
    Ok(())
}

pub(super) fn byte_length<T>(elements: usize) -> Result<u64, MetalError> {
    elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(MetalError::InputTooLong(elements))
}

const _: () = assert!(size_of::<SuffixParams>() == 48);
const _: () = assert!(size_of::<SuffixJob>() == 16);
const _: () = assert!(size_of::<SuffixTable>() == 16);
const _: () = assert!(size_of::<AddressLookup>() == 16);
const _: () = assert!(size_of::<RafFinalizeParams>() == 16);

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "test setup fails loudly")]
    #![expect(clippy::unwrap_used, reason = "test module")]

    use jolt_field::Ring as _;
    use jolt_lookup_tables::LookupBits;

    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;

    fn test_phase_table(seed: AkitaField) -> [Fp128; ADDRESS_RAF_BINS] {
        std::array::from_fn(|i| {
            Fp128::from_jolt_field(&(AkitaField::from_u64(i as u64 * 19 + 3) + seed))
        })
    }

    fn interleave_xy(x: u64, y: u64) -> u128 {
        (0..64).fold(0u128, |out, b| {
            out | (u128::from((y >> b) & 1) << (2 * b)) | (u128::from((x >> b) & 1) << (2 * b + 1))
        })
    }

    fn boundary_lookups() -> Vec<u128> {
        let mut out = vec![
            0,
            1,
            u128::MAX,
            u64::MAX as u128,
            (u64::MAX as u128) << 64,
            1 << 31,
            1 << 32,
            1 << 63,
            1 << 64,
            (7u128 << 64) | 0x11,
            (0xffu128 << 64) | 0x31,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0xa55a_3cc3_f00f_6996_9669_0ff0_c33c_5aa5,
        ];
        for (x, y) in [
            (0, 0),
            (0, u64::MAX),
            (u64::MAX, 0),
            (u64::MAX, u64::MAX),
            (1 << 31, 1),
            (0x8000_0000, 0xffff_ffff),
            (0xdead_beef_cafe_babe, 0x1234_5678_9abc_def0),
        ] {
            out.push(interleave_xy(x, y));
        }
        out
    }

    #[derive(Clone, Copy)]
    struct ScanRow {
        lookup: u128,
        table: Option<usize>,
        raf: bool,
    }

    type TestBlock = (Vec<u32>, [u32; ADDRESS_PHASE_SUB_SEGMENTS]);

    fn build_blocks(
        block_lens: &[usize],
        classify: impl Fn(u32) -> Result<(u128, u8, usize), MetalError>,
    ) -> Result<(Vec<TestBlock>, Vec<usize>), MetalError> {
        let mask = table_invariant_ge64_mask();
        let (mut blocks, mut starts, mut cursor) = (Vec::new(), Vec::new(), 0usize);
        for &len in block_lens {
            starts.push(cursor);
            let ids: Vec<u32> = (cursor as u32..(cursor + len) as u32).collect();
            let mut counts = [0u32; ADDRESS_PHASE_SUB_SEGMENTS];
            for &idx in &ids {
                let (lookup, _, rank) = classify(idx)?;
                counts[rank * ADDRESS_PHASE_SUB_BUCKETS
                    + address_phase_upper_sub_bucket(lookup, rank, mask)] += 1;
            }
            blocks.push((ids, counts));
            cursor += len;
        }
        starts.push(cursor);
        Ok((blocks, starts))
    }

    fn prepare_blocks_sequence(
        context: &SolinasMetal,
        sources: &[(ScanRow, Fp128)],
        config: AddressPhaseSequenceConfig,
    ) -> Result<AddressPhaseSequence, MetalError> {
        let classify = |idx: u32| -> Result<(u128, u8, usize), MetalError> {
            let s = sources[idx as usize].0;
            let tp1 = s.table.map_or(0, |t| t + 1);
            let (packed, rank) = u8::try_from(tp1)
                .ok()
                .and_then(|t| instruction_read_raf_claim_and_count_rank(t, s.raf))
                .ok_or(MetalError::InputTooLong(tp1))?;
            Ok((s.lookup, packed, rank))
        };
        let (blocks, starts) = build_blocks(&[sources.len()], classify)?;
        let planes = context.prepare_address_phase_planes_from_blocks(
            &blocks,
            |(_, c)| c,
            |(ids, _)| ids.as_slice(),
            classify,
        )?;
        context.prepare_address_phase_sequence_from_scaled_block_weights(
            planes,
            config,
            &starts,
            &blocks,
            |_, _, sums| {
                for (slot, (_, w)) in sums.iter_mut().zip(sources) {
                    *slot = w.into_jolt_field();
                }
                AkitaField::one()
            },
        )
    }

    fn assert_phase_matches_cpu_oracle(
        label: &str,
        sources: &[(ScanRow, Fp128)],
        tables: &[LookupTableKind<RISCV_XLEN>],
        host_weights: &[AkitaField],
        suffix_len: u32,
        actual: &AddressPhaseSums,
    ) {
        let mut expected_raf = vec![AkitaField::zero(); ADDRESS_RAF_LANES * ADDRESS_RAF_BINS];
        let mut table_rows = vec![Vec::new(); ADDRESS_SUFFIX_TABLES];
        let suffix_mask = if suffix_len == 0 {
            0u128
        } else {
            (1u128 << suffix_len) - 1
        };
        let upper_mask = if suffix_len > 64 {
            (1u64 << (suffix_len - 64)) - 1
        } else {
            0u64
        };
        for (row, (scan, _)) in sources.iter().enumerate() {
            if let Some(t) = scan.table {
                table_rows[t].push(row);
            }
            let chunk = ((scan.lookup >> suffix_len) as usize) & (ADDRESS_RAF_BINS - 1);
            let masked = scan.lookup & suffix_mask;
            let w = host_weights[row];
            if !scan.raf {
                let (x, y) = LookupBits::new(scan.lookup, suffix_len as usize).uninterleave();
                expected_raf[chunk] += w;
                expected_raf[ADDRESS_RAF_BINS + chunk] += w * AkitaField::from_u64(u64::from(x));
                expected_raf[2 * ADDRESS_RAF_BINS + chunk] +=
                    w * AkitaField::from_u64(u64::from(y));
            } else {
                expected_raf[3 * ADDRESS_RAF_BINS + chunk] += w;
                expected_raf[4 * ADDRESS_RAF_BINS + chunk] += w * AkitaField::from_u128(masked);
                if suffix_len <= 64 || ((masked >> 64) as u64) == upper_mask {
                    expected_raf[5 * ADDRESS_RAF_BINS + chunk] += w;
                }
            }
        }
        let raf_fp: Vec<_> = expected_raf.iter().map(Fp128::from_jolt_field).collect();
        let raf = actual.raf();
        for (i, lane) in [
            raf.shift_half(),
            raf.left(),
            raf.right(),
            raf.shift_full(),
            raf.identity(),
            raf.upper_all_ones(),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                lane,
                &raf_fp[i * ADDRESS_RAF_BINS..(i + 1) * ADDRESS_RAF_BINS],
                "{label} raf[{i}] @ {suffix_len}"
            );
        }
        for table in tables {
            let actual_tbl = actual.suffix().table(table.index()).unwrap();
            let mut expected = vec![AkitaField::zero(); actual_tbl.len()];
            for &row in &table_rows[table.index()] {
                let lookup = sources[row].0.lookup;
                let chunk = ((lookup >> suffix_len) as usize) & (ADDRESS_SUFFIX_BINS - 1);
                let bits = LookupBits::new(lookup, suffix_len as usize);
                for (s, suffix) in table.suffixes().iter().enumerate() {
                    expected[s * ADDRESS_SUFFIX_BINS + chunk] +=
                        host_weights[row] * AkitaField::from_u64(suffix.suffix_mle(bits));
                }
            }
            let expected_fp: Vec<_> = expected.iter().map(Fp128::from_jolt_field).collect();
            assert_eq!(actual_tbl, expected_fp, "{label} {table:?} @ {suffix_len}");
        }
    }

    fn run_16_phases(
        label: &str,
        seq: &mut AddressPhaseSequence,
        sources: &[(ScanRow, Fp128)],
        tables: &[LookupTableKind<RISCV_XLEN>],
        seed_mul: u64,
        seed_add: u64,
    ) {
        let mut weights: Vec<AkitaField> =
            sources.iter().map(|(_, w)| w.into_jolt_field()).collect();
        for phase in 0..16u32 {
            let suffix_len = 120 - 8 * phase;
            let prev = (phase > 0).then(|| {
                let table =
                    test_phase_table(AkitaField::from_u64(u64::from(phase) * seed_mul + seed_add));
                for (row, (scan, _)) in sources.iter().enumerate() {
                    weights[row] *= table[((scan.lookup >> (suffix_len + 8)) as usize) & 0xff]
                        .into_jolt_field::<AkitaField>();
                }
                table
            });
            let actual = seq.phase(suffix_len, prev.as_ref()).unwrap();
            assert_phase_matches_cpu_oracle(label, sources, tables, &weights, suffix_len, &actual);
        }
    }

    #[test]
    fn latest_suffix_abi_and_all_specializations_match_cpu_oracle() {
        let tables: Vec<_> = LookupTableKind::<RISCV_XLEN>::iter().collect();
        let lookups = boundary_lookups();
        let mut sources = Vec::new();
        for table in &tables {
            for raf in [false, true] {
                for (i, &lookup) in lookups.iter().enumerate() {
                    let w = AkitaField::from_u64(
                        (table.index() as u64 + 1) * 131 + i as u64 * 17 + u64::from(raf) * 7 + 1,
                    );
                    sources.push((
                        ScanRow {
                            lookup,
                            table: Some(table.index()),
                            raf,
                        },
                        Fp128::from_jolt_field(&w),
                    ));
                }
            }
        }
        for (i, &lookup) in lookups.iter().take(6).enumerate() {
            let w = AkitaField::from_u64(997 + i as u64 * 13);
            sources.push((
                ScanRow {
                    lookup,
                    table: None,
                    raf: i % 2 == 1,
                },
                Fp128::from_jolt_field(&w),
            ));
        }
        let context = SolinasMetal::for_akita().expect("Metal context");
        let cfg = AddressPhaseSequenceConfig {
            rows_per_threadgroup: 8,
            ..Default::default()
        };
        let mut seq = prepare_blocks_sequence(&context, &sources, cfg).unwrap();
        run_16_phases("all-tables", &mut seq, &sources, &tables, 29, 5);
        assert!(matches!(
            seq.phase(0, None),
            Err(MetalError::AddressPhaseWeightsFinalized)
        ));

        // Non-sequential phase jump deactivates skip cache and materializes deferred weights.
        let mut seq2 = prepare_blocks_sequence(&context, &sources, cfg).unwrap();
        let mut weights2: Vec<AkitaField> =
            sources.iter().map(|(_, w)| w.into_jolt_field()).collect();
        let _ = seq2.phase(120, None).unwrap();
        for (suffix_len, seed) in [(112u32, 41u64), (104, 73)] {
            let t = test_phase_table(AkitaField::from_u64(seed));
            for (row, (scan, _)) in sources.iter().enumerate() {
                weights2[row] *= t[((scan.lookup >> (suffix_len + 8)) as usize) & 0xff]
                    .into_jolt_field::<AkitaField>();
            }
            let _ = seq2.phase(suffix_len, Some(&t)).unwrap();
        }
        let actual_jump = seq2.phase(48, None).unwrap();
        assert_phase_matches_cpu_oracle(
            "upper-zero-deact",
            &sources,
            &tables,
            &weights2,
            48,
            &actual_jump,
        );
    }

    #[test]
    fn fused_soa5_maximal_carry_and_in_loop_flush_match_cpu_oracle() {
        let context = SolinasMetal::for_akita().expect("Metal context");
        let tables: Vec<_> = LookupTableKind::<RISCV_XLEN>::iter().collect();
        let near_max = AkitaField::zero() - AkitaField::one();
        let near_max_fp = Fp128::from_jolt_field(&near_max);
        let rows = 1usize << 16;
        let sources: Vec<_> = (0..rows)
            .map(|i| {
                let lookup = if i < rows - 256 {
                    0x00ff_ffff_ffff_ffffu128
                } else {
                    (u128::from((i & 0xff) as u64) << 120) | 0x00ab_cdef_1234_5678u128
                };
                (
                    ScanRow {
                        lookup,
                        table: Some(0),
                        raf: true,
                    },
                    near_max_fp,
                )
            })
            .collect();
        let mut seq =
            prepare_blocks_sequence(&context, &sources, AddressPhaseSequenceConfig::default())
                .unwrap();
        let host_weights = vec![near_max; rows];
        for suffix_len in [120u32, 64, 56, 0] {
            let actual = seq.phase(suffix_len, None).unwrap();
            assert_phase_matches_cpu_oracle(
                "soa5-carry",
                &sources,
                &tables[..1],
                &host_weights,
                suffix_len,
                &actual,
            );
        }
    }

    #[test]
    fn address_phase_plane_and_weight_touches_propagate_failed_commands() {
        let context = SolinasMetal::for_akita().expect("Metal context");
        let classify = |idx: u32| -> Result<(u128, u8, usize), MetalError> {
            let (packed, rank) =
                instruction_read_raf_claim_and_count_rank(1, idx.is_multiple_of(2)).unwrap();
            Ok((idx as u128, packed, rank))
        };
        let (blocks, starts) = build_blocks(&[256], classify).unwrap();
        for fail_at in [1usize, 2] {
            let fail = FailNextCommitGuard::fail_at(&context, fail_at);
            let planes = context
                .prepare_address_phase_planes_from_blocks(
                    &blocks,
                    |(_, c)| c,
                    |(ids, _)| ids.as_slice(),
                    classify,
                )
                .expect("planes");
            let err = context
                .prepare_address_phase_sequence_from_scaled_block_weights(
                    planes,
                    AddressPhaseSequenceConfig::default(),
                    &starts,
                    &blocks,
                    |_, _, sums| {
                        sums.fill(AkitaField::one());
                        AkitaField::one()
                    },
                )
                .err()
                .expect("CommandFailed");
            assert!(matches!(err, MetalError::CommandFailed(_)), "got {err:?}");
            assert_eq!(fail.injected_count(), 1);
        }
    }

    #[test]
    fn scaled_block_weights_match_unscaled_block_weights() -> Result<(), MetalError> {
        let context = SolinasMetal::for_akita()?;
        let classify = |idx: u32| -> Result<(u128, u8, usize), MetalError> {
            let tp1 = ((idx % 5) + 1) as u8;
            let (packed, rank) =
                instruction_read_raf_claim_and_count_rank(tp1, idx.is_multiple_of(3))
                    .ok_or(MetalError::InputTooLong(usize::from(tp1)))?;
            Ok((
                (u128::from(idx) << 40) | u128::from(idx.wrapping_mul(17)),
                packed,
                rank,
            ))
        };
        let (blocks, starts) = build_blocks(&[96, 64, 96], classify)?;
        let scales = [
            AkitaField::from_u64(0x1234_5678_9abc_def1),
            AkitaField::one(),
            AkitaField::zero(),
        ];
        let build = |return_scale: bool| -> Result<AddressPhaseSequence, MetalError> {
            let planes = context.prepare_address_phase_planes_from_blocks(
                &blocks,
                |(_, c)| c,
                |(ids, _)| ids.as_slice(),
                classify,
            )?;
            context.prepare_address_phase_sequence_from_scaled_block_weights(
                planes,
                AddressPhaseSequenceConfig::default(),
                &starts,
                &blocks,
                |block, _, sums| {
                    let mul = if return_scale {
                        AkitaField::one()
                    } else {
                        scales[block]
                    };
                    for (slot, dst) in sums.iter_mut().enumerate() {
                        *dst =
                            AkitaField::from_u64((block as u64 + 1) * 31 + slot as u64 + 3) * mul;
                    }
                    if return_scale {
                        scales[block]
                    } else {
                        AkitaField::one()
                    }
                },
            )
        };
        assert_eq!(build(true)?.phase(8, None)?, build(false)?.phase(8, None)?);
        Ok(())
    }
}
