use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{Builder, JoinHandle, ScopedJoinHandle};

use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use jolt_field::{CanonicalEncoding, PseudoMersenne};
use jolt_metal::runtime::{
    Batch, Binding, BorrowedReadOnlyBuffer, BufferResidency, Device, DeviceBuffer, Grid,
    LibrarySpec, Pipeline, ShaderLibrary,
};
use jolt_metal::MetalError;
use libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE;
use rayon::prelude::*;

use crate::metal::capacity::{compile_metal_library, recycle_bounded};
use crate::metal::cyclic_quotient::MetalCyclicQuotient;
use crate::metal::decompose_fold::MetalDecomposeFold;
use crate::metal::matvec::{mul_mod, pow_mod, MetalDigitMatVec};
use crate::metal::packing_dense::MetalCoefficientPacking;
use crate::metal::stage3::MetalStage3;
use crate::trace_onehot::ntt_commit::PreparedNttCommit;
use crate::trace_onehot::source::{PackedK16Layout, TraceOneHotColumn};
use crate::AkitaField;

pub(in crate::trace_onehot) const RING_D: usize = 512;
pub(in crate::trace_onehot) const ONE_HOT_K: usize = 16;
pub(super) const ROWS_PER_RING: usize = RING_D / ONE_HOT_K;
const DIGIT_LIMBS: usize = 8;
const DIGIT_BITS: usize = 16;
/// 30-bit NTT prime (`1024 | COMMIT_Q - 1`, g = 13): balanced base-2^16 digits
/// (`|d| <= 32768`) satisfy `256 * 32 * 32768 < COMMIT_Q / 2` and `7 * COMMIT_Q < 2^32`.
pub(super) const COMMIT_Q: u32 = 539_489_281;
const COMMIT_GENERATOR: u32 = 13;
const CHUNK_POSITIONS: usize = 256;
const CHUNKS_PER_DISPATCH: usize = 32;
const MAX_DISPATCH_GROUPS: usize = 16;
const SWEEP_SLOTS_PER_BLOCK: usize = CHUNKS_PER_DISPATCH / MAX_DISPATCH_GROUPS;
const SWEEP_FINISH_THREADS: usize = 8;
const REDUCE_THREADS: usize = 256;
const LANES: usize = 4;
const BALANCED_DIGIT_MAX: usize = 1 << (DIGIT_BITS - 1);
const _: () = assert!(<AkitaField as PseudoMersenne>::OFFSET == 0x6a23_801f);
const _: () =
    assert!((CHUNK_POSITIONS * ROWS_PER_RING * BALANCED_DIGIT_MAX) < (COMMIT_Q / 2) as usize);

const PACKED_COMMIT_THREADS: usize = RING_D;
const PACKED_COLUMNS_PER_TG: usize = 4;
const PACKED_PLANES: usize = 4;

const SHADER: &str = include_str!("commit.metal");
const PACKED_KERNEL: &str = "jolt_trace_onehot_ntt_commit_packed";
const REDUCE_KERNEL: &str = "jolt_trace_onehot_ntt_reduce";
const MATRIX_KERNEL: &str = "jolt_trace_onehot_matrix_ntt";

/// Per chunk `[first matrix position, positions]`.
type ChunkSlots = [[u32; 2]; CHUNKS_PER_DISPATCH];
/// Per reduced output group `[first chunk, chunks]`.
type ChunkGroups = [[u32; 2]; MAX_DISPATCH_GROUPS];
type Part<const D: usize> = Vec<CyclotomicRing<AkitaField, D>>;

struct SweepSlot {
    block: usize,
    block_start: usize,
    rings: Range<usize>,
    tasks: Range<usize>,
}

struct SweepPipelines {
    layout: PackedK16Layout,
    packed: &'static Pipeline,
    reduce: &'static Pipeline,
}

struct PackedDispatch<'a> {
    num_chunks: usize,
    params: &'a [u32; 6],
    slots: &'a ChunkSlots,
    reduce_params: &'a [u32; 2],
    groups: &'a ChunkGroups,
}

fn packed_pipeline_supported(pipeline: &Pipeline) -> bool {
    pipeline.thread_execution_width() == ROWS_PER_RING
        && pipeline.max_total_threads_per_threadgroup() >= PACKED_COMMIT_THREADS
}

pub(super) fn valid_packed_layout(
    layout: PackedK16Layout,
    num_columns: usize,
) -> Option<PackedK16Layout> {
    layout.is_valid(num_columns).then_some(layout)
}

#[inline]
fn reduce_wide_i64(lanes: &[i64; DIGIT_LIMBS]) -> AkitaField {
    let mut carry = 0i64;
    let mut digits = [0u64; DIGIT_LIMBS];
    for (digit, &lane) in digits.iter_mut().zip(lanes) {
        let v = lane + carry;
        *digit = (v & 0xFFFF) as u64;
        carry = v >> 16;
    }
    let lo = digits[0] | (digits[1] << 16) | (digits[2] << 32) | (digits[3] << 48);
    let hi = digits[4] | (digits[5] << 16) | (digits[6] << 32) | (digits[7] << 48);
    let base = AkitaField::from_u128_reduced(u128::from(lo) | (u128::from(hi) << 64));
    let corr = AkitaField::from_u128_reduced(
        u128::from(carry.unsigned_abs()) * <AkitaField as PseudoMersenne>::OFFSET,
    );
    if carry >= 0 {
        base + corr
    } else {
        base - corr
    }
}

fn to_mont(value: u32) -> u32 {
    ((u64::from(value) << 32) % u64::from(COMMIT_Q)) as u32
}

/// Builds the 2,561-word `tables` buffer expected by `commit.metal`.
fn commit_kernel_tables() -> Vec<u32> {
    let q = COMMIT_Q;
    let psi_root = pow_mod(COMMIT_GENERATOR, (q - 1) / (2 * RING_D as u32), q);
    let psi_inv_root = pow_mod(psi_root, q - 2, q);
    let d_inv = pow_mod(RING_D as u32, q - 2, q);
    let powers = |root: u32| {
        let mut v = 1;
        (0..2 * RING_D)
            .map(|_| {
                let cur = v;
                v = mul_mod(v, root, q);
                cur
            })
            .collect::<Vec<_>>()
    };
    let (psi, psi_inv) = (powers(psi_root), powers(psi_inv_root));
    let mut tables = psi.clone();
    tables.extend((0..RING_D / 2).map(|e| to_mont(psi_inv[2 * e])));
    tables.extend((0..RING_D).map(|j| to_mont(mul_mod(psi_inv[j], d_inv, q))));
    tables.extend((0..RING_D).map(|j| to_mont(to_mont(psi[j]))));
    tables.extend((0..RING_D / 2).map(|e| to_mont(psi[2 * e])));
    tables.push(to_mont(psi[RING_D / 2]));
    tables
}

pub(super) fn metal_error(error: MetalError) -> AkitaError {
    crate::metal::capacity::metal_error("Metal trace commitment", error)
}

pub(super) struct Runtime {
    pub(super) device: Device,
    pub(super) library: ShaderLibrary,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

pub(in crate::trace_onehot) fn library_spec() -> LibrarySpec {
    LibrarySpec::new()
        .source("trace_onehot/metal/commit.metal", SHADER)
        .kernel(PACKED_KERNEL)
        .kernel(REDUCE_KERNEL)
        .kernel(MATRIX_KERNEL)
}

pub(super) fn runtime() -> Result<&'static Runtime, AkitaError> {
    RUNTIME
        .get_or_init(|| {
            let (device, library) = compile_metal_library(&library_spec())?;
            Ok(Runtime { device, library })
        })
        .as_ref()
        .map_err(|e| crate::metal::capacity::metal_error("Metal trace commitment", e))
}

static BACKGROUND_SHADER_PREWARM: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
static BACKGROUND_SHADER_PREWARM_STARTED: OnceLock<()> = OnceLock::new();

pub(crate) fn spawn_background_prewarm() {
    if !enabled() {
        return;
    }
    let () = BACKGROUND_SHADER_PREWARM_STARTED.get_or_init(|| {
        let run_background = || {
            MetalDigitMatVec::prewarm_all();
            super::packing::prewarm();
            super::fold::prewarm();
            MetalCoefficientPacking::prewarm();
            MetalCoefficientPacking::offer_to_coefficient_packing();
            MetalDecomposeFold::prewarm();
            MetalDecomposeFold::offer_to_decompose_fold();
            MetalStage3::prewarm();
            MetalStage3::offer_to_stage3();
            MetalCyclicQuotient::offer_to_relation_quotient();
            crate::metal::digit_range::prewarm();
            crate::metal::relation_prefix::prewarm();
        };
        match Builder::new()
            .name("jolt-akita-shader-prewarm".to_owned())
            .spawn(run_background)
        {
            Ok(handle) => {
                if let Ok(mut slot) = BACKGROUND_SHADER_PREWARM.lock() {
                    *slot = Some(handle);
                }
            }
            Err(_) => run_background(),
        }
    });
}

pub(crate) fn join_background_prewarm() {
    spawn_background_prewarm();
    let handle = BACKGROUND_SHADER_PREWARM
        .lock()
        .ok()
        .and_then(|mut slot| slot.take());
    if let Some(handle) = handle {
        if handle.join().is_err() {
            tracing::warn!("Metal shader prewarm thread panicked");
        }
    }
}

/// Turns on Akita's Metal kernels for commitments and openings (stages 0 and
/// 8) for the rest of the process when a usable Metal runtime exists;
/// otherwise it logs a warning and leaves them on the CPU. Jolt's trace
/// kernels and Akita's digit mat-vec switch at once; Akita's other device
/// hooks are installed during the next trace commitment or trace opening.
///
/// Nothing turns them off again: Akita keeps its device hooks in set-once
/// `OnceLock`s (a16z/jolt#2604), so make CPU reference proofs in another
/// process. Akita allocates page-aligned, Metal-mappable buffers only after
/// this call, so call it before Akita setup and proving.
pub fn enable_metal_pcs() {
    match runtime() {
        Ok(_) => {
            MetalDigitMatVec::offer_to_witness_commitment();
            akita_pcs::custom_source::set_device_shared_buffers(true);
            ENABLED.store(true, Ordering::Relaxed);
        }
        Err(error) => {
            tracing::warn!(%error, "Metal unavailable; Akita commitment and opening stay on the CPU");
        }
    }
}

/// `true` calls [`enable_metal_pcs`]; `false` clears only the switch that the
/// trace-onehot Metal kernels read per call and Akita's page-aligned
/// allocation, and leaves every installed Akita hook in place.
#[cfg(test)]
pub(in crate::trace_onehot) fn set_enabled_for_test(enabled: bool) {
    if enabled {
        enable_metal_pcs();
    } else {
        akita_pcs::custom_source::set_device_shared_buffers(false);
        ENABLED.store(false, Ordering::Relaxed);
    }
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub(in crate::trace_onehot) fn raise_lane_priority() {
    // SAFETY: changes only the calling thread's own QoS class.
    #[expect(unsafe_code, reason = "pthread call on the calling thread")]
    let _ = unsafe { libc::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
}

pub(super) struct Lane {
    max_columns: usize,
    packed_words: DeviceBuffer<u64>,
    chunk_out: DeviceBuffer<i32>,
    out: DeviceBuffer<i64>,
}

pub(in crate::trace_onehot) struct MetalNttCommit {
    residency: OnceLock<Result<Option<BufferResidency>, MetalError>>,
    runtime: &'static Runtime,
    constants: [DeviceBuffer<u32>; 2],
    positions: usize,
    spare_lanes: Mutex<Vec<Lane>>,
}

impl MetalNttCommit {
    pub(in crate::trace_onehot) fn prepare<const D: usize>(
        matrix_row: &[CyclotomicRing<AkitaField, D>],
    ) -> Result<Self, AkitaError> {
        if D != RING_D {
            return Err(AkitaError::InvalidInput(format!(
                "Metal trace commitment requires D={RING_D}, got {D}"
            )));
        }
        let _span = tracing::info_span!("trace_onehot_commit_metal_prepare").entered();
        let positions = matrix_row.len();
        if u32::try_from(positions).is_err() {
            return Err(AkitaError::InvalidInput(
                "Metal trace commitment matrix positions exceed u32".into(),
            ));
        }
        let runtime = runtime()?;
        let flat_u64_len = positions * RING_D * 2;
        let flat_bytes = flat_u64_len * std::mem::size_of::<u64>();
        let page_size = BorrowedReadOnlyBuffer::<u64>::page_size();
        let matrix_ptr = matrix_row.as_ptr().cast::<u64>();
        let borrowed = (std::mem::size_of::<CyclotomicRing<AkitaField, D>>()
            == RING_D * 2 * std::mem::size_of::<u64>()
            && (matrix_ptr as usize).is_multiple_of(page_size)
            && flat_bytes.is_multiple_of(page_size))
        .then(|| {
            #[expect(
                unsafe_code,
                reason = "zero-copy Metal mapping of page-aligned matrix row"
            )]
            // SAFETY: `CyclotomicRing<AkitaField, 512>` is 512 contiguous 2-word field
            // elements, page-aligned with page-multiple length, immutable during dispatch;
            // the handle drops, never leaked, before `prepare` returns.
            unsafe {
                let words = std::slice::from_raw_parts(matrix_ptr, flat_u64_len);
                BorrowedReadOnlyBuffer::from_page_aligned_slice(&runtime.device, words, flat_bytes)
            }
            .ok()
        })
        .flatten();
        let copied = if borrowed.is_none() {
            let mut digits = DeviceBuffer::<u64>::zeroed_unfaulted(&runtime.device, flat_u64_len)
                .map_err(metal_error)?;
            digits
                .write()
                .map_err(metal_error)?
                .par_chunks_exact_mut(RING_D * 2)
                .zip(matrix_row)
                .for_each(|(dst, ring)| dst.copy_from_slice(bytemuck::cast_slice(&ring.coeffs)));
            Some(digits)
        } else {
            None
        };
        let matrix = DeviceBuffer::<u32>::zeroed_unfaulted(
            &runtime.device,
            positions * RING_D * DIGIT_LIMBS,
        )
        .map_err(metal_error)?;
        let tables = DeviceBuffer::from_slice(&runtime.device, &commit_kernel_tables())
            .map_err(metal_error)?;
        let pipeline = runtime
            .library
            .pipeline(MATRIX_KERNEL)
            .map_err(metal_error)?;
        let mut batch = Batch::new(&runtime.device).map_err(metal_error)?;
        let digits_binding = borrowed.as_ref().map_or_else(
            || Binding::read_only_buffer(copied.as_ref().unwrap_or_else(|| unreachable!())),
            Binding::read_only_borrowed,
        );
        let bindings = [
            Binding::buffer(&tables),
            digits_binding,
            Binding::buffer(&matrix),
        ];
        // SAFETY: threadgroup `position * 8 + limb` reads `positions * 512 * 2` words,
        // writes `positions * 512 * 8` elements, and reads 2,561-entry `tables`.
        #[expect(unsafe_code, reason = "Metal dispatch; bounds argued above")]
        unsafe {
            batch.dispatch_unchecked(
                pipeline,
                &bindings,
                Grid::linear(positions * DIGIT_LIMBS * RING_D, RING_D),
            )
        }
        .map_err(metal_error)?;
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        Ok(Self {
            residency: OnceLock::new(),
            constants: [tables, matrix],
            positions,
            spare_lanes: Mutex::new(Vec::new()),
            runtime,
        })
    }

    /// # Safety
    ///
    /// Caller must validate that column, chunk, group, slot, and plane-stride
    /// bounds fit `self.constants` and `lane` buffers.
    #[expect(unsafe_code, reason = "dispatch bounds validated by callers")]
    unsafe fn encode_packed_and_reduce<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        pipelines: &SweepPipelines,
        lane: &'a Lane,
        num_columns: usize,
        dispatch: PackedDispatch<'a>,
    ) -> Result<(), AkitaError> {
        let PackedDispatch {
            num_chunks,
            params,
            slots,
            reduce_params,
            groups,
        } = dispatch;
        let col_groups = num_columns.div_ceil(PACKED_COLUMNS_PER_TG);
        let commit_bindings = [
            Binding::read_only_buffer(&self.constants[0]),
            Binding::read_only_buffer(&self.constants[1]),
            Binding::buffer(&lane.packed_words),
            Binding::buffer(&lane.chunk_out),
            Binding::value(params),
            Binding::value(slots),
        ];
        let reduce_threads = (reduce_params[1] as usize)
            .checked_mul(num_columns)
            .and_then(|n| n.checked_mul(RING_D * DIGIT_LIMBS))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| {
                AkitaError::InvalidInput("Metal trace reduction grid exceeds u32".into())
            })?;
        let reduce_bindings = [
            Binding::buffer(&lane.chunk_out),
            Binding::buffer(&lane.out),
            Binding::value(reduce_params),
            Binding::value(groups),
        ];
        // SAFETY: caller validated chunk/group/slot/plane_stride/column bounds.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipelines.packed,
                    &commit_bindings,
                    Grid::linear(
                        num_chunks * col_groups * PACKED_COMMIT_THREADS,
                        PACKED_COMMIT_THREADS,
                    ),
                )
                .map_err(metal_error)?;
            batch
                .dispatch_unchecked(
                    pipelines.reduce,
                    &reduce_bindings,
                    Grid::linear(reduce_threads, REDUCE_THREADS),
                )
                .map_err(metal_error)
        }
    }

    pub(in crate::trace_onehot) fn reserve_lanes(
        &self,
        num_columns: usize,
    ) -> Result<(), AkitaError> {
        let packed_pipeline = self
            .runtime
            .library
            .pipeline(PACKED_KERNEL)
            .map_err(metal_error)?;
        let reduce_pipeline = self
            .runtime
            .library
            .pipeline(REDUCE_KERNEL)
            .map_err(metal_error)?;
        let dummy_layout = PackedK16Layout {
            instruction_cols: num_columns.min(32),
            bytecode_cols: num_columns.saturating_sub(32).min(16),
            ram_cols: num_columns.saturating_sub(48).min(15),
        };
        let mut lanes = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            lanes.push(self.allocate_lane(num_columns)?);
        }
        if packed_pipeline_supported(packed_pipeline) && dummy_layout.is_valid(num_columns) {
            let pipelines = SweepPipelines {
                layout: dummy_layout,
                packed: packed_pipeline,
                reduce: reduce_pipeline,
            };
            let mut slots: ChunkSlots = [[0; 2]; CHUNKS_PER_DISPATCH];
            slots[0] = [0, CHUNK_POSITIONS.min(self.positions) as u32];
            let mut groups: ChunkGroups = [[0; 2]; MAX_DISPATCH_GROUPS];
            groups[0] = [0, 1];
            let params = [
                num_columns as u32,
                CHUNK_POSITIONS as u32,
                (CHUNK_POSITIONS * ROWS_PER_RING) as u32,
                dummy_layout.instruction_cols as u32,
                dummy_layout.bytecode_cols as u32,
                dummy_layout.ram_cols as u32,
            ];
            let reduce_params = [num_columns as u32, 1u32];
            let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
            for lane in &lanes {
                #[expect(
                    unsafe_code,
                    reason = "single-chunk reserve dispatch within lane bounds"
                )]
                // SAFETY: `slots[0] = [0, min(256, self.positions)]`, 1 group, `num_columns <= lane.max_columns`.
                unsafe {
                    self.encode_packed_and_reduce(
                        &mut batch,
                        &pipelines,
                        lane,
                        num_columns,
                        PackedDispatch {
                            num_chunks: 1,
                            params: &params,
                            slots: &slots,
                            reduce_params: &reduce_params,
                            groups: &groups,
                        },
                    )?;
                }
            }
            let _span = tracing::info_span!("trace_onehot_commit_metal_reserve_batch").entered();
            let _ = batch.commit_and_wait().map_err(metal_error)?;
        }
        if let Ok(mut spare) = self.spare_lanes.lock() {
            *spare = lanes;
        }
        Ok(())
    }

    pub(super) fn lane(&self, num_columns: usize) -> Result<Lane, AkitaError> {
        let spare = self.spare_lanes.lock().ok().and_then(|mut spare| {
            let idx = spare.iter().rposition(|l| l.max_columns >= num_columns)?;
            Some(spare.swap_remove(idx))
        });
        match spare {
            Some(lane) => Ok(lane),
            None => self.allocate_lane(num_columns),
        }
    }

    fn allocate_lane(&self, num_columns: usize) -> Result<Lane, AkitaError> {
        let device = &self.runtime.device;
        let positions = CHUNKS_PER_DISPATCH * CHUNK_POSITIONS;
        // Round up to multiple of 16 so nearby column counts (39/40/41) reuse lanes.
        let max_columns = num_columns.max(1).next_multiple_of(16);
        Ok(Lane {
            max_columns,
            packed_words: DeviceBuffer::zeroed_unfaulted(
                device,
                PACKED_PLANES * positions * ROWS_PER_RING,
            )
            .map_err(metal_error)?,
            chunk_out: DeviceBuffer::zeroed_unfaulted(
                device,
                CHUNKS_PER_DISPATCH * max_columns * RING_D * DIGIT_LIMBS,
            )
            .map_err(metal_error)?,
            out: DeviceBuffer::zeroed_unfaulted(
                device,
                MAX_DISPATCH_GROUPS * max_columns * RING_D * DIGIT_LIMBS,
            )
            .map_err(metal_error)?,
        })
    }

    fn sweep_pipelines(&self, source: &TraceOneHotColumn) -> Option<SweepPipelines> {
        let num_columns = source.rows.num_columns();
        let layout = source
            .rows
            .packed_k16_layout()
            .filter(|l| l.is_valid(num_columns))?;
        let packed = self
            .runtime
            .library
            .pipeline(PACKED_KERNEL)
            .ok()
            .filter(|p| packed_pipeline_supported(p))?;
        let reduce = self.runtime.library.pipeline(REDUCE_KERNEL).ok()?;
        Some(SweepPipelines {
            layout,
            packed,
            reduce,
        })
    }

    fn commit_sweep(
        &self,
        lane: &mut Lane,
        source: &TraceOneHotColumn,
        pipelines: &SweepPipelines,
        slots: &[SweepSlot],
        mut accumulate_block_sums: impl FnMut(usize, &[i64]),
    ) -> Result<(), AkitaError> {
        let num_columns = source.rows.num_columns();
        let num_chunks = slots.len();
        let plane_stride = num_chunks * CHUNK_POSITIONS * ROWS_PER_RING;
        let misfit = || {
            AkitaError::InvalidInput(
                "Metal trace commitment slots do not fit their prepared buffers".into(),
            )
        };
        if num_chunks == 0
            || num_chunks > CHUNKS_PER_DISPATCH
            || lane.max_columns < num_columns
            || lane.packed_words.len() < PACKED_PLANES * plane_stride
            || lane.chunk_out.len() < CHUNKS_PER_DISPATCH * num_columns * RING_D * DIGIT_LIMBS
            || lane.out.len() < MAX_DISPATCH_GROUPS * num_columns * RING_D * DIGIT_LIMBS
        {
            return Err(misfit());
        }
        let mut chunk_slots: ChunkSlots = [[0; 2]; CHUNKS_PER_DISPATCH];
        let mut groups: ChunkGroups = [[0; 2]; MAX_DISPATCH_GROUPS];
        let mut group_blocks = [0usize; MAX_DISPATCH_GROUPS];
        let mut num_groups = 0;
        for (chunk, (slot, chunk_slot)) in slots.iter().zip(&mut chunk_slots).enumerate() {
            let matrix_start = slot.rings.start.checked_sub(slot.block_start);
            if slot.rings.is_empty()
                || slot.rings.len() > CHUNK_POSITIONS
                || matrix_start.is_none_or(|start| start + slot.rings.len() > self.positions)
            {
                return Err(misfit());
            }
            *chunk_slot = [
                (slot.rings.start - slot.block_start) as u32,
                slot.rings.len() as u32,
            ];
            if num_groups > 0 && group_blocks[num_groups - 1] == slot.block {
                groups[num_groups - 1][1] += 1;
            } else {
                if num_groups == MAX_DISPATCH_GROUPS {
                    return Err(misfit());
                }
                groups[num_groups] = [chunk as u32, 1];
                group_blocks[num_groups] = slot.block;
                num_groups += 1;
            }
        }
        let prefix_rows = source.rows.nonzero_prefix_len();
        {
            let _fill = tracing::info_span!("trace_onehot_commit_metal_fill").entered();
            let words = lane.packed_words.write().map_err(metal_error)?;
            let (p0, rest) = words[..PACKED_PLANES * plane_stride].split_at_mut(plane_stride);
            let (p1, rest) = rest.split_at_mut(plane_stride);
            let (p2, p3) = rest.split_at_mut(plane_stride);
            for (chunk, slot) in slots.iter().enumerate() {
                let row_start = slot.rings.start * ROWS_PER_RING;
                let num_rows = slot.rings.len() * ROWS_PER_RING;
                let populated = prefix_rows.saturating_sub(row_start).min(num_rows);
                let base = chunk * CHUNK_POSITIONS * ROWS_PER_RING;
                let (filled, empty) = (base..base + populated, base + populated..base + num_rows);
                if populated > 0 {
                    source.rows.fill_packed_k16_planes(
                        row_start,
                        &mut p0[filled.clone()],
                        &mut p1[filled.clone()],
                        &mut p2[filled.clone()],
                        &mut p3[filled],
                    );
                }
                for plane in [&mut *p0, &mut *p1, &mut *p2, &mut *p3] {
                    plane[empty.clone()].fill(0);
                }
            }
        }
        {
            let _disp = tracing::info_span!(
                "trace_onehot_commit_metal_dispatch",
                chunks = num_chunks,
                groups = num_groups,
                positions = chunk_slots[..num_chunks]
                    .iter()
                    .map(|&[_, n]| n as usize)
                    .sum::<usize>(),
            )
            .entered();
            let params = [
                num_columns as u32,
                CHUNK_POSITIONS as u32,
                plane_stride as u32,
                pipelines.layout.instruction_cols as u32,
                pipelines.layout.bytecode_cols as u32,
                pipelines.layout.ram_cols as u32,
            ];
            let reduce_params = [num_columns as u32, num_groups as u32];
            let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
            #[expect(unsafe_code, reason = "Metal dispatch; bounds checked above")]
            // SAFETY: chunk/group/slot/plane_stride/column bounds validated above.
            unsafe {
                self.encode_packed_and_reduce(
                    &mut batch,
                    pipelines,
                    lane,
                    num_columns,
                    PackedDispatch {
                        num_chunks,
                        params: &params,
                        slots: &chunk_slots,
                        reduce_params: &reduce_params,
                        groups: &groups,
                    },
                )?;
            }
            let _dev = tracing::info_span!("trace_onehot_commit_metal_device").entered();
            let _ = batch.commit_and_wait().map_err(metal_error)?;
        }
        let _read = tracing::info_span!("trace_onehot_commit_metal_readback").entered();
        let out = lane.out.read().map_err(metal_error)?;
        let stride = num_columns * RING_D * DIGIT_LIMBS;
        for (group, &block) in group_blocks[..num_groups].iter().enumerate() {
            accumulate_block_sums(block, &out[group * stride..][..stride]);
        }
        Ok(())
    }
}

fn limb_sums_to_part<const D: usize>(sums: &[i64]) -> Part<D> {
    sums.chunks_exact(D * DIGIT_LIMBS)
        .map(|column| {
            let mut ring = CyclotomicRing::zero();
            for (coeff, limbs) in ring
                .coeffs
                .iter_mut()
                .zip(column.as_chunks::<DIGIT_LIMBS>().0)
            {
                *coeff = reduce_wide_i64(limbs);
            }
            ring
        })
        .collect()
}

fn sweep_slot_parts(
    num_tasks: usize,
    parts_per_block: usize,
    task_rings: impl Fn(usize) -> (usize, Range<usize>),
) -> Option<Vec<Range<usize>>> {
    if parts_per_block == 0 || !num_tasks.is_multiple_of(parts_per_block) {
        return None;
    }
    let mut slots = Vec::new();
    let (mut start, mut positions) = (0, 0);
    for part in 0..parts_per_block {
        let part_positions = task_rings(part).1.len();
        if part_positions > CHUNK_POSITIONS {
            return None;
        }
        if part > start
            && (positions + part_positions > CHUNK_POSITIONS
                || part - start == 2 * CHUNKS_PER_DISPATCH)
        {
            slots.push(start..part);
            (start, positions) = (part, 0);
        }
        positions += part_positions;
    }
    slots.push(start..parts_per_block);
    Some(slots)
}

#[cfg(test)]
pub(in crate::trace_onehot) static SWEPT_TASKS: AtomicUsize = AtomicUsize::new(0);

pub(in crate::trace_onehot) fn commit_tasks_shared<'a, const D: usize>(
    source: &TraceOneHotColumn,
    device: ScopedJoinHandle<'_, Result<Arc<MetalNttCommit>, AkitaError>>,
    num_tasks: usize,
    parts_per_block: usize,
    task_rings: impl Fn(usize) -> (usize, Range<usize>) + Sync,
    host_prepare: impl FnOnce() -> Option<PreparedNttCommit<'a, D>>,
) -> Result<Vec<Option<Part<D>>>, AkitaError> {
    #[cfg(test)]
    let swept_before = SWEPT_TASKS.load(Ordering::Acquire);
    let num_columns = source.rows.num_columns();
    let claimed: Vec<_> = (0..num_tasks).map(|_| AtomicBool::new(false)).collect();
    let host_done: Vec<_> = (0..num_tasks).map(|_| AtomicBool::new(false)).collect();
    let device_done: Vec<_> = (0..num_tasks).map(|_| AtomicBool::new(false)).collect();
    let next_front = AtomicUsize::new(0);
    let claim = |task: usize| !claimed[task].swap(true, Ordering::Relaxed);

    let num_blocks = num_tasks.checked_div(parts_per_block).unwrap_or(0);
    let slot_parts = sweep_slot_parts(num_tasks, parts_per_block, &task_rings);
    let device_sums: Vec<_> = (0..num_blocks)
        .map(|_| Mutex::new(None::<Vec<i64>>))
        .collect();
    let device_first: Vec<_> = (0..num_blocks)
        .map(|_| AtomicUsize::new(usize::MAX))
        .collect();
    let sweep_cursor = Mutex::new(0usize);
    let pop_sweep = |slot_parts: &[Range<usize>]| -> Option<(Vec<SweepSlot>, Vec<usize>)> {
        let mut cursor = sweep_cursor.lock().ok()?;
        let candidates =
            slot_parts.len().div_ceil(SWEEP_SLOTS_PER_BLOCK) * num_blocks * SWEEP_SLOTS_PER_BLOCK;
        let (mut slots, mut empty, mut groups) = (Vec::<SweepSlot>::new(), Vec::new(), 0);
        while *cursor < candidates {
            let step = *cursor / (num_blocks * SWEEP_SLOTS_PER_BLOCK);
            let block = num_blocks - 1 - (*cursor / SWEEP_SLOTS_PER_BLOCK) % num_blocks;
            let slot = step * SWEEP_SLOTS_PER_BLOCK + *cursor % SWEEP_SLOTS_PER_BLOCK;
            let Some(parts) = slot_parts.get(slot) else {
                *cursor += 1;
                continue;
            };
            let new_group = slots.last().is_none_or(|last| last.block != block);
            if slots.len() + parts.len().div_ceil(2) > CHUNKS_PER_DISPATCH
                || (new_group && groups == MAX_DISPATCH_GROUPS)
            {
                break;
            }
            *cursor += 1;
            let first_slot = slots.len();
            let mut run: Option<SweepSlot> = None;
            for task in block * parts_per_block + parts.start..block * parts_per_block + parts.end {
                if !claim(task) {
                    slots.extend(run.take());
                    continue;
                }
                let (block_start, rings) = task_rings(task);
                if rings.is_empty() {
                    empty.push(task);
                    continue;
                }
                match run.as_mut() {
                    Some(cur) if cur.rings.end == rings.start => {
                        cur.rings.end = rings.end;
                        cur.tasks.end = task + 1;
                    }
                    _ => slots.extend(run.replace(SweepSlot {
                        block,
                        block_start,
                        rings,
                        tasks: task..task + 1,
                    })),
                }
            }
            slots.extend(run);
            if new_group && slots.len() > first_slot {
                groups += 1;
            }
        }
        (!slots.is_empty() || !empty.is_empty()).then_some((slots, empty))
    };

    let run_sweep_lane = |_lane_id: usize,
                          metal: &MetalNttCommit,
                          pipelines: &SweepPipelines,
                          slot_parts: &[Range<usize>]| {
        raise_lane_priority();
        let mut failed = Vec::new();
        let mut lane = match metal.lane(num_columns) {
            Ok(lane) => lane,
            Err(error) => {
                tracing::warn!(%error, "Metal trace commitment lane unavailable");
                return failed;
            }
        };
        while let Some((slots, empty)) = pop_sweep(slot_parts) {
            for &task in &empty {
                device_done[task].store(true, Ordering::Relaxed);
            }
            if slots.is_empty() {
                continue;
            }
            let swept = metal.commit_sweep(&mut lane, source, pipelines, &slots, |block, sums| {
                let mut guard = device_sums[block]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let acc = guard.get_or_insert_with(|| vec![0; sums.len()]);
                for (dst, src) in acc.iter_mut().zip(sums) {
                    *dst += src;
                }
            });
            match swept {
                Ok(()) => {
                    #[cfg(test)]
                    let _ = SWEPT_TASKS.fetch_add(
                        slots.iter().map(|slot| slot.tasks.len()).sum(),
                        Ordering::AcqRel,
                    );
                    for slot in &slots {
                        let _ =
                            device_first[slot.block].fetch_min(slot.tasks.start, Ordering::Relaxed);
                        for task in slot.tasks.clone() {
                            device_done[task].store(true, Ordering::Relaxed);
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "Metal trace commitment failed; using the host");
                    failed.extend(slots.iter().flat_map(|s| s.tasks.clone()));
                    break;
                }
            }
        }
        if failed.is_empty() {
            recycle_bounded(&metal.spare_lanes, lane, LANES, |e| e.max_columns);
        }
        failed
    };

    std::thread::scope(|scope| {
        let device = scope.spawn(|| {
            let _span = tracing::info_span!("trace_onehot_commit_metal").entered();
            let metal = match device.join() {
                Ok(Ok(metal)) => metal,
                Ok(Err(error)) => {
                    tracing::warn!(%error, "Metal trace commitment unavailable");
                    return (Vec::new(), false);
                }
                Err(_) => {
                    tracing::warn!("Metal trace commitment preparation panicked");
                    return (Vec::new(), false);
                }
            };
            let Some((pipelines, slot_parts)) = slot_parts
                .as_deref()
                .filter(|_| D == RING_D)
                .and_then(|slots| Some((metal.sweep_pipelines(source)?, slots)))
            else {
                return (Vec::new(), false);
            };
            // Attach residency on the first real proof rather than during setup dry-run.
            if let Err(error) = metal
                .residency
                .get_or_init(|| metal.constants[1].attach_residency(&metal.runtime.device))
            {
                tracing::warn!(%error, "Metal trace matrix residency unavailable; using the host");
                return (Vec::new(), false);
            }
            let (metal_ref, pipelines_ref, run_ref) = (&*metal, &pipelines, &run_sweep_lane);
            std::thread::scope(|lanes| {
                let handles: Vec<_> = (0..LANES)
                    .map(|id| {
                        lanes.spawn(move || run_ref(id, metal_ref, pipelines_ref, slot_parts))
                    })
                    .collect();
                let (mut failed, mut panicked) = (Vec::new(), false);
                for h in handles {
                    match h.join() {
                        Ok(f) => failed.extend(f),
                        Err(_) => panicked = true,
                    }
                }
                (failed, panicked)
            })
        });
        // Test builds let the device sweep first, so a parity test cannot pass on host work alone.
        #[cfg(test)]
        while SWEPT_TASKS.load(Ordering::Acquire) == swept_before && !device.is_finished() {
            std::thread::yield_now();
        }
        let host = host_prepare()
            .ok_or_else(|| AkitaError::InvalidSetup("NTT trace commitment unavailable".into()))?;
        let host_runs: Result<Vec<Vec<(usize, Part<D>)>>, AkitaError> = (0
            ..rayon::current_num_threads().max(1))
            .into_par_iter()
            .map(|_| {
                let mut scratch = host.new_scratch(source);
                let mut finished: Vec<(usize, Part<D>)> = Vec::new();
                let mut current: Option<(usize, usize, Part<D>)> = None;
                loop {
                    let task = next_front.fetch_add(1, Ordering::Relaxed);
                    if task >= num_tasks {
                        break;
                    }
                    if !claim(task) {
                        continue;
                    }
                    let (block_start, rings) = task_rings(task);
                    if !rings.is_empty() {
                        if current
                            .as_ref()
                            .is_some_and(|(cur, _, _)| *cur != block_start)
                        {
                            if let Some((_, first, mut acc)) = current.take() {
                                host.finish_block(&mut scratch, &mut acc);
                                finished.push((first, acc));
                            }
                        }
                        let (_, _, acc) = current.get_or_insert_with(|| {
                            (block_start, task, vec![CyclotomicRing::zero(); num_columns])
                        });
                        host.commit_part_into(&mut scratch, source, block_start, rings, acc)?;
                    }
                    host_done[task].store(true, Ordering::Relaxed);
                }
                if let Some((_, first, mut acc)) = current.take() {
                    host.finish_block(&mut scratch, &mut acc);
                    finished.push((first, acc));
                }
                Ok(finished)
            })
            .collect();
        let (failed, panicked) = device
            .join()
            .map_err(|_| AkitaError::InvalidSetup("Metal trace commitment panicked".into()))?;
        let mut partials: Vec<Option<Part<D>>> = vec![None; num_tasks];
        for (first, part) in host_runs?.into_iter().flatten() {
            partials[first] = Some(part);
        }
        // Finish on dedicated threads: the Rayon pool runs later stages' head starts by now.
        let swept_blocks: Vec<_> = (0..num_blocks)
            .filter(|&b| device_first[b].load(Ordering::Relaxed) < num_tasks)
            .collect();
        let per_thread = swept_blocks.len().div_ceil(SWEEP_FINISH_THREADS).max(1);
        let swept_parts = std::thread::scope(|finish| {
            let threads: Vec<_> = swept_blocks
                .chunks(per_thread)
                .map(|blocks| {
                    let (sums_ref, first_ref) = (&device_sums, &device_first);
                    finish.spawn(move || {
                        blocks
                            .iter()
                            .filter_map(|&b| {
                                let guard =
                                    sums_ref[b].lock().unwrap_or_else(PoisonError::into_inner);
                                Some((
                                    first_ref[b].load(Ordering::Relaxed),
                                    limb_sums_to_part::<D>(guard.as_ref()?),
                                ))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|t| {
                    t.join().map_err(|_| {
                        AkitaError::Internal("a swept commitment finishing thread panicked".into())
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for (first, part) in swept_parts.into_iter().flatten() {
            partials[first] = Some(part);
        }
        if !failed.is_empty() || panicked {
            let mut covered: Vec<bool> = host_done
                .iter()
                .zip(&device_done)
                .map(|(h, d)| h.load(Ordering::Relaxed) || d.load(Ordering::Relaxed))
                .collect();
            let mut scratch = host.new_scratch(source);
            let mut run_host = |task: usize,
                                slot: &mut Option<Part<D>>|
             -> Result<(), AkitaError> {
                let (block_start, rings) = task_rings(task);
                if !rings.is_empty() {
                    let acc = slot.get_or_insert_with(|| vec![CyclotomicRing::zero(); num_columns]);
                    host.commit_part_into(&mut scratch, source, block_start, rings, acc)?;
                    host.finish_block(&mut scratch, acc);
                }
                Ok(())
            };
            for task in failed {
                covered[task] = true;
                run_host(task, &mut partials[task])?;
            }
            if panicked {
                tracing::warn!("a Metal trace commitment lane panicked; using the host");
                for (task, partial) in partials.iter_mut().enumerate() {
                    if !covered[task] {
                        run_host(task, partial)?;
                    }
                }
            }
        }
        Ok(partials)
    })
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "unit test assertions")]
mod tests {
    use akita_pcs::custom_source::CommitInnerPlan;
    use jolt_field::{Fp128x8i32, Unreduced, Zero};

    use super::*;
    use crate::trace_onehot::ntt_commit::NttDispatch;
    use crate::trace_onehot::tests::PackedTestRows;

    fn test_plan(positions: usize, blocks: usize) -> CommitInnerPlan {
        CommitInnerPlan {
            ring_dimension: RING_D,
            n_a: 1,
            num_positions_per_block: positions,
            num_live_blocks: blocks,
            num_digits_inner: 1,
            log_basis_inner: 1,
        }
    }

    fn synthetic_matrix(positions: usize, mut rng: u64) -> Vec<CyclotomicRing<AkitaField, RING_D>> {
        let mut next = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };
        (0..positions)
            .map(|_| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|_| {
                    let lo = next();
                    AkitaField::from_u128_reduced(u128::from(lo) | (u128::from(next()) << 64))
                }))
            })
            .collect()
    }

    fn sweep_range(
        metal: &MetalNttCommit,
        lane: &mut Lane,
        source: &TraceOneHotColumn,
        range: Range<usize>,
    ) -> Part<RING_D> {
        let pipelines = metal.sweep_pipelines(source).expect("packed pipelines");
        let slots: Vec<SweepSlot> = range
            .clone()
            .step_by(CHUNK_POSITIONS)
            .enumerate()
            .map(|(i, start)| SweepSlot {
                block: 0,
                block_start: 0,
                rings: start..(start + CHUNK_POSITIONS).min(range.end),
                tasks: i..i + 1,
            })
            .collect();
        let mut sums = Vec::new();
        metal
            .commit_sweep(lane, source, &pipelines, &slots, |_, s| sums = s.to_vec())
            .expect("commit_sweep");
        limb_sums_to_part::<RING_D>(&sums)
    }

    fn cpu_commit(
        source: &TraceOneHotColumn,
        matrix: &[CyclotomicRing<AkitaField, RING_D>],
        range: Range<usize>,
    ) -> Part<RING_D> {
        let a_rows = [matrix];
        let prepared = PreparedNttCommit::<RING_D>::new(
            source,
            test_plan(matrix.len(), 1),
            &a_rows,
            NttDispatch::AnyEligible,
        )
        .expect("admitted");
        prepared.commit_part(source, 0, range).expect("cpu commit")
    }

    #[test]
    fn reduce_wide_i64_matches_chunked_fp128x8i32_reduction() {
        let max_mag = (COMMIT_Q / 2) as i32 - 1;
        for chunks in [
            vec![[0; DIGIT_LIMBS]; 4],
            vec![[max_mag; DIGIT_LIMBS]; 1 << 14],
            vec![[-max_mag; DIGIT_LIMBS]; 1 << 14],
            (0..CHUNKS_PER_DISPATCH)
                .map(|c| std::array::from_fn(|l| if (c + l) % 2 == 0 { max_mag } else { -max_mag }))
                .collect(),
        ] {
            let expected: AkitaField = chunks
                .iter()
                .map(|&l| AkitaField::reduce_wide(Fp128x8i32(l)))
                .fold(AkitaField::zero(), |a, x| a + x);
            let mut wide = [0i64; DIGIT_LIMBS];
            for l in &chunks {
                for (acc, &v) in wide.iter_mut().zip(l) {
                    *acc += i64::from(v);
                }
            }
            assert_eq!(reduce_wide_i64(&wide), expected);
        }
    }

    #[test]
    fn swept_packed_commit_matches_cpu() {
        const BLOCK_POS: usize = 2048;
        const NUM_BLOCKS: usize = 4;
        const TASK_POS: usize = 128;
        const PARTS: usize = BLOCK_POS / TASK_POS;
        let prefix_rows = (2 * BLOCK_POS + 500) * ROWS_PER_RING - 53;
        let prefix_rings = prefix_rows.div_ceil(ROWS_PER_RING);
        let layout = PackedK16Layout {
            instruction_cols: 17,
            bytecode_cols: 3,
            ram_cols: 6,
        };
        let matrix = synthetic_matrix(BLOCK_POS, 0x5eed_0f5e_7a11_0001);
        let metal = Arc::new(MetalNttCommit::prepare(&matrix).expect("Metal device required"));
        let rows = Arc::new(PackedTestRows::new_seeded(
            layout,
            NUM_BLOCKS * BLOCK_POS * ROWS_PER_RING,
            prefix_rows,
            0x0bad_cafe_f00d_d00d,
        ));
        let source = TraceOneHotColumn::new(ONE_HOT_K, RING_D, rows as _)
            .expect("valid")
            .remove(0);
        let num_columns = source.rows.num_columns();
        let plan = test_plan(BLOCK_POS, NUM_BLOCKS);
        let a_rows = [matrix.as_slice()];
        let prepared =
            PreparedNttCommit::<RING_D>::new(&source, plan, &a_rows, NttDispatch::AnyEligible)
                .expect("admitted");
        let block_rings = |b: usize, s: usize, e: usize| {
            let bs = b * BLOCK_POS;
            (bs, (bs + s).min(prefix_rings)..(bs + e).min(prefix_rings))
        };
        let task_rings = |t: usize| {
            block_rings(
                t / PARTS,
                (t % PARTS) * TASK_POS,
                ((t % PARTS) + 1) * TASK_POS,
            )
        };
        let expected: Vec<_> = (0..NUM_BLOCKS)
            .map(|b| {
                let (bs, rings) = block_rings(b, 0, BLOCK_POS);
                if rings.is_empty() {
                    vec![CyclotomicRing::zero(); num_columns]
                } else {
                    prepared.commit_part(&source, bs, rings).expect("cpu")
                }
            })
            .collect();
        let swept_before = SWEPT_TASKS.load(Ordering::Acquire);
        let partials = std::thread::scope(|scope| {
            let dev_metal = Arc::clone(&metal);
            let device = scope.spawn(move || Ok(dev_metal));
            commit_tasks_shared::<RING_D>(
                &source,
                device,
                NUM_BLOCKS * PARTS,
                PARTS,
                task_rings,
                || {
                    PreparedNttCommit::<RING_D>::new(
                        &source,
                        plan,
                        &a_rows,
                        NttDispatch::AnyEligible,
                    )
                },
            )
        })
        .expect("shared commitment");
        assert!(
            SWEPT_TASKS.load(Ordering::Acquire) > swept_before,
            "device lanes never swept"
        );
        let mut swept = vec![vec![CyclotomicRing::zero(); num_columns]; NUM_BLOCKS];
        for (task, part) in partials.into_iter().enumerate() {
            for (dst, src) in swept[task / PARTS]
                .iter_mut()
                .zip(part.into_iter().flatten())
            {
                *dst += src;
            }
        }
        assert_eq!(swept, expected);
    }

    #[test]
    fn packed_metal_commit_edges_extrema_and_lane_reuse_match_cpu() {
        let (positions, num_rows) = (260usize, 512 * ROWS_PER_RING);
        let matrix = synthetic_matrix(positions, 0xfeed_face_cafe_beef);
        let metal = MetalNttCommit::prepare(&matrix).expect("Metal device required");
        let make_src = |rows: PackedTestRows| {
            TraceOneHotColumn::new(ONE_HOT_K, RING_D, Arc::new(rows) as _)
                .expect("valid")
                .remove(0)
        };
        let mut lane = metal.lane(41).expect("lane");
        for ((inst, bc, ram), seed) in [((32, 4, 5), 0xaaaa_0041u64), ((10, 3, 3), 0xcccc_0016)] {
            let layout = PackedK16Layout {
                instruction_cols: inst,
                bytecode_cols: bc,
                ram_cols: ram,
            };
            let src = make_src(PackedTestRows::new_seeded(
                layout,
                num_rows,
                positions * ROWS_PER_RING - 53,
                seed,
            ));
            assert_eq!(
                sweep_range(&metal, &mut lane, &src, 0..positions),
                cpu_commit(&src, &matrix, 0..positions)
            );
        }
        let max_layout = PackedK16Layout {
            instruction_cols: 32,
            bytecode_cols: 16,
            ram_cols: 15,
        };
        let mut lane63 = metal.lane(63).expect("lane63");
        let dirty = make_src(PackedTestRows::from_planes(
            max_layout,
            vec![0x0FFF_0FFF_0FFF_0FFFu64; num_rows],
            vec![0x0FFF_0FFF_0FFF_0FFFu64; num_rows],
            vec![0x0FFF_0FFF_0FFF_0FFFu64; num_rows],
            vec![0x8FFF_FFFF_FFFF_FFFFu64; num_rows],
            num_rows,
        ));
        assert_eq!(
            sweep_range(&metal, &mut lane63, &dirty, 0..positions),
            cpu_commit(&dirty, &matrix, 0..positions)
        );
        let empty = make_src(PackedTestRows::from_planes(
            max_layout,
            vec![0; num_rows],
            vec![0; num_rows],
            vec![0; num_rows],
            vec![0; num_rows],
            num_rows,
        ));
        assert!(sweep_range(&metal, &mut lane63, &empty, 0..positions)
            .iter()
            .all(|r| *r == CyclotomicRing::zero()));

        let (ext_pos, ext_rows) = (260usize, 512 * ROWS_PER_RING);
        let (mut lhi, mut llo, mut bc, mut ram) = (
            vec![0; ext_rows],
            vec![0; ext_rows],
            vec![0; ext_rows],
            vec![0; ext_rows],
        );
        for pos in 0..ext_pos {
            let rep = ((pos % 15) + 1) as u64 * 0x1111_1111_1111_1111u64;
            let ram_rep = ((pos % 16) as u64 * 0x0111_1111_1111_1111u64) | (1u64 << 63);
            for r in 0..ROWS_PER_RING {
                if match pos % 5 {
                    0 => r == 0,
                    1 => r == 31,
                    2 => r != 0,
                    _ => true,
                } {
                    let row = pos * ROWS_PER_RING + r;
                    (lhi[row], llo[row], bc[row], ram[row]) = (rep, rep, rep, ram_rep);
                }
            }
        }
        let ext_source = make_src(PackedTestRows::from_planes(
            max_layout, lhi, llo, bc, ram, ext_rows,
        ));
        for val in [
            0x7FFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFFu128,
            0x8000_0000_0000_0000_0000_0000_0000_0000u128,
            0x0000_8000_8000_8000_8000_8000_8000_8000u128,
            u128::MAX - <AkitaField as PseudoMersenne>::OFFSET,
        ] {
            let ext_mat =
                vec![
                    CyclotomicRing::from_coefficients([AkitaField::from_u128_reduced(val); RING_D]);
                    ext_pos
                ];
            let ext_metal = MetalNttCommit::prepare(&ext_mat).expect("ext metal");
            let mut ext_lane = ext_metal.lane(63).expect("ext lane");
            for range in [0..1, 0..3, 0..256, 0..257] {
                assert_eq!(
                    sweep_range(&ext_metal, &mut ext_lane, &ext_source, range.clone()),
                    cpu_commit(&ext_source, &ext_mat, range)
                );
            }
        }
    }
}
