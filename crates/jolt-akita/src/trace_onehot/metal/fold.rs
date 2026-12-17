use std::mem::size_of;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::Builder;
use std::time::Duration;

use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use bytemuck::Pod;
use jolt_metal::runtime::{
    Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, PinnedReadOnlyBuffer, ShaderLibrary,
};
use jolt_metal::MetalError;

use super::commit::{
    metal_error, raise_lane_priority, runtime, valid_packed_layout, Runtime, ONE_HOT_K, RING_D,
    ROWS_PER_RING,
};
use crate::metal::capacity::{
    begin_prewire_job, ensure_pooled_u64_pin, release_pooled_cycle_rows_pin, signal_prewire_done,
    wait_prewire_job, wrap_u64_slice, PrewireDone,
};
use crate::metal::relation_prefix::{alloc_opt as shared_alloc_opt, U64_FROM_HALVES_MSL};
use crate::trace_onehot::source::{PooledCycleRows, TraceOneHotColumn};

const CONTEXT: &str = "Metal compact trace fold";

const MAX_COLUMNS: usize = 64;
const EXPAND_SUBRING_S4_U4_THREADS: usize = 128;
const ZERO_I32_THREADS: usize = 256;
const CYCLE_ROWS_S4_THREADS: usize = ROWS_PER_RING;
/// Caps per-segment `i16` sums to `15 * 64 * 32 = 30720 <= i16::MAX` for unit challenges.
const CYCLE_ROWS_S4_U4_MAX_BPS: usize = 15;
const _: () = assert!(CYCLE_ROWS_S4_U4_MAX_BPS * MAX_COLUMNS * ROWS_PER_RING <= i16::MAX as usize);
const CYCLE_ROWS_S4_MAX_OUT_ELEMS: usize = 16 * 1024 * 1024;
const PREWIRE_MIN_BYTES: usize = 64 * 1024 * 1024;

const EXPAND_SUBRING_S4_U4_KERNEL: &str = "trace_onehot_expand_subring_s4_u4";
const ZERO_I32_KERNEL: &str = "trace_onehot_zero_i32";
const CYCLE_ROWS_S4_U4_FOLD_KERNEL: &str = "trace_onehot_subring_fold_cycle_rows_s4_u4";
const PREWIRE_U64_KERNEL: &str = "trace_onehot_prewire_u64";

pub(in crate::trace_onehot) fn compact_library_spec() -> LibrarySpec {
    LibrarySpec::new()
        .source("akita_u64.metal", U64_FROM_HALVES_MSL)
        .source(
            "trace_onehot/metal/subring_fold.metal",
            include_str!("subring_fold.metal"),
        )
        .kernel(EXPAND_SUBRING_S4_U4_KERNEL)
        .kernel(ZERO_I32_KERNEL)
        .kernel(CYCLE_ROWS_S4_U4_FOLD_KERNEL)
        .kernel(PREWIRE_U64_KERNEL)
}

fn compact_library(runtime: &'static Runtime) -> Result<&'static ShaderLibrary, AkitaError> {
    static LIBRARY: OnceLock<Result<ShaderLibrary, String>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            ShaderLibrary::compile(&runtime.device, &compact_library_spec())
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| AkitaError::InvalidSetup(format!("{CONTEXT}: {error}")))
}

pub(super) fn prewarm() {
    if let Ok(runtime) = runtime() {
        if let Err(error) = compact_library(runtime) {
            tracing::warn!(%error, "Metal subring fold unavailable");
        }
        let _ = prewire_sender(runtime);
    }
}

struct PrewireTask {
    pin: Arc<PinnedReadOnlyBuffer<u64>>,
    out_buf: Option<DeviceBuffer<i32>>,
    done: PrewireDone,
}

struct PrewireSignalGuard {
    out_buf: Option<DeviceBuffer<i32>>,
    recycle_out_buf: bool,
    done: PrewireDone,
}

static SPARE_S4_U4_BUF: Mutex<Option<DeviceBuffer<u16>>> = Mutex::new(None);
static SPARE_CYCLE_ROWS_OUT_BUF: Mutex<Option<DeviceBuffer<i32>>> = Mutex::new(None);

fn alloc_opt<T>(f: impl FnOnce() -> Result<T, MetalError>) -> Result<Option<T>, AkitaError> {
    shared_alloc_opt(CONTEXT, f)
}

fn recycle_buf<T>(pool: &Mutex<Option<DeviceBuffer<T>>>, buf: DeviceBuffer<T>) {
    if let Ok(mut slot) = pool.lock() {
        if slot.as_ref().is_none_or(|prev| buf.len() >= prev.len()) {
            *slot = Some(buf);
        }
    }
}

fn take_or_alloc<T: Pod>(
    pool: &Mutex<Option<DeviceBuffer<T>>>,
    device: &Device,
    min_len: usize,
) -> Result<Option<DeviceBuffer<T>>, AkitaError> {
    if let Some(buf) = pool
        .lock()
        .ok()
        .and_then(|mut slot| slot.take())
        .filter(|buf| buf.len() >= min_len)
    {
        return Ok(Some(buf));
    }
    alloc_opt(|| DeviceBuffer::<T>::zeroed_unfaulted(device, min_len))
}

#[cfg(test)]
pub(in crate::trace_onehot) fn clear_test_pools() {
    if let Ok(mut slot) = SPARE_S4_U4_BUF.lock() {
        *slot = None;
    }
    if let Ok(mut slot) = SPARE_CYCLE_ROWS_OUT_BUF.lock() {
        *slot = None;
    }
    crate::metal::capacity::clear_pooled_cycle_rows_pin_for_test();
}

impl Drop for PrewireSignalGuard {
    fn drop(&mut self) {
        if let Some(out_buf) = self.out_buf.take() {
            if self.recycle_out_buf {
                recycle_buf(&SPARE_CYCLE_ROWS_OUT_BUF, out_buf);
            }
        }
        signal_prewire_done(&self.done);
    }
}

fn finish_prewire_commit(
    commit_result: Result<Duration, MetalError>,
    used_fallback_sink: bool,
    guard: &mut PrewireSignalGuard,
    fallback_sink: &mut Option<DeviceBuffer<i32>>,
) {
    match commit_result {
        Ok(_) => guard.recycle_out_buf = true,
        Err(error) => {
            tracing::warn!(%error, "Metal cycle-row prewire commit failed; dropping bound scratch buffer");
            guard.recycle_out_buf = false;
            if used_fallback_sink {
                *fallback_sink = None;
            }
        }
    }
}

// Prewire is an optimisation: without its pipeline or a device it is skipped.
// `prewarm` reports a library that fails to compile.
fn prewire_sender(runtime: &'static Runtime) -> Option<&'static SyncSender<PrewireTask>> {
    static SENDER: OnceLock<Option<SyncSender<PrewireTask>>> = OnceLock::new();
    SENDER
        .get_or_init(|| {
            let pipeline = compact_library(runtime)
                .ok()?
                .pipeline(PREWIRE_U64_KERNEL)
                .ok()?;
            let device = Device::system_default().ok()?;
            let mut fallback_sink = DeviceBuffer::<i32>::zeroed_unfaulted(&device, 1).ok();
            let (tx, rx) = mpsc::sync_channel::<PrewireTask>(1);
            Builder::new()
                .name("jolt-akita-prewire".to_owned())
                .spawn(move || {
                    raise_lane_priority();
                    for task in rx {
                        // Drop `pin` before `guard` signals completion so `release_pooled_cycle_rows_pin` never sees a live handle.
                        let mut guard = PrewireSignalGuard {
                            out_buf: task.out_buf,
                            recycle_out_buf: false,
                            done: task.done,
                        };
                        let pin = task.pin;
                        let used_fallback_sink = guard.out_buf.is_none();
                        if used_fallback_sink && fallback_sink.is_none() {
                            fallback_sink = DeviceBuffer::<i32>::zeroed_unfaulted(&device, 1).ok();
                        }
                        match Batch::new(&device) {
                            Ok(mut batch) => {
                                if let Some(sink) =
                                    guard.out_buf.as_mut().or(fallback_sink.as_mut())
                                {
                                    let bindings =
                                        [Binding::read_only_pinned(&pin), Binding::buffer(sink)];
                                    #[expect(
                                        unsafe_code,
                                        reason = "1-thread prewire touch; bounds verified above"
                                    )]
                                    // SAFETY: `pin` holds >= 1 page of u64s, `sink` >= 1 i32; 1 thread touches index 0.
                                    match unsafe {
                                        batch.dispatch_unchecked(
                                            pipeline,
                                            &bindings,
                                            Grid::linear(1, 1),
                                        )
                                    } {
                                        Ok(()) => finish_prewire_commit(
                                            batch.commit_and_wait(),
                                            used_fallback_sink,
                                            &mut guard,
                                            &mut fallback_sink,
                                        ),
                                        Err(error) => {
                                            tracing::warn!(%error, "Metal cycle-row prewire dispatch failed");
                                            if used_fallback_sink {
                                                fallback_sink = None;
                                            }
                                        }
                                    }
                                }
                            }
                            Err(error) => {
                                tracing::warn!(%error, "Metal cycle-row prewire batch creation failed");
                                guard.recycle_out_buf = true;
                            }
                        }
                        drop(pin);
                        drop(guard);
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

pub(in crate::trace_onehot) fn prewire_cycle_rows_for_fold<const D: usize>(
    source: &TraceOneHotColumn,
) {
    prewire_cycle_rows_with_min_bytes::<D>(source, PREWIRE_MIN_BYTES);
}

pub(in crate::trace_onehot) fn prewire_cycle_rows_with_min_bytes<const D: usize>(
    source: &TraceOneHotColumn,
    min_bytes: usize,
) {
    if D != RING_D || source.one_hot_k != ONE_HOT_K {
        return;
    }
    let Some(cycle_rows) = source.rows.packed_cycle_rows() else {
        return;
    };
    let Some(backing_ptr) = cycle_rows.pooled.map(PooledCycleRows::backing_ptr) else {
        return;
    };
    let Some(used_words) = cycle_rows.num_reps.checked_mul(cycle_rows.stride_u64) else {
        return;
    };
    if cycle_rows.words.len() < used_words
        || used_words.saturating_mul(size_of::<u64>()) < min_bytes
    {
        return;
    }
    let Ok(runtime) = runtime() else {
        return;
    };
    let Some(tx) = prewire_sender(runtime) else {
        return;
    };
    // Claim the single active prewire slot before replacing the cached pin so two
    // large pins never coexist in Metal working-set accounting.
    let done = begin_prewire_job(backing_ptr);
    struct CancelOnEarlyReturn(Option<PrewireDone>);
    impl Drop for CancelOnEarlyReturn {
        fn drop(&mut self) {
            if let Some(done) = self.0.take() {
                signal_prewire_done(&done);
            }
        }
    }
    let mut cancel_guard = CancelOnEarlyReturn(Some(Arc::clone(&done)));

    #[expect(
        unsafe_code,
        reason = "upholds the PooledCycleRows::new release contract"
    )]
    // SAFETY: `backing_ptr` comes from `PooledCycleRows::new`: the owner of the allocation it
    // starts releases the pin strictly before mutating, freeing or reallocating it.
    let Ok(Some(pin)) = (unsafe {
        ensure_pooled_u64_pin(
            &runtime.device,
            &cycle_rows.words[..used_words],
            backing_ptr,
        )
    }) else {
        return;
    };
    let out_buf = SPARE_CYCLE_ROWS_OUT_BUF
        .lock()
        .ok()
        .and_then(|mut slot| slot.take());
    match tx.try_send(PrewireTask { pin, out_buf, done }) {
        Ok(()) => cancel_guard.0 = None,
        Err(TrySendError::Full(task) | TrySendError::Disconnected(task)) => {
            drop(task.pin);
            if let Some(buf) = task.out_buf {
                recycle_buf(&SPARE_CYCLE_ROWS_OUT_BUF, buf);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::trace_onehot) struct FoldShape {
    pub(in crate::trace_onehot) blocks: usize,
    pub(in crate::trace_onehot) block_positions: usize,
    pub(in crate::trace_onehot) num_chunks: usize,
}

fn pack_subring_s4_u4_challenges(
    challenges: &[SparseChallenge],
    num_columns: usize,
    shape: FoldShape,
    live_blocks: usize,
) -> Option<(Vec<u32>, Vec<u16>)> {
    let blocks_per_chunk = shape.blocks / shape.num_chunks.max(1);
    if num_columns == 0
        || num_columns > MAX_COLUMNS
        || shape.blocks == 0
        || shape.block_positions == 0
        || blocks_per_chunk * shape.num_chunks != shape.blocks
        || shape.blocks.checked_mul(num_columns) != Some(challenges.len())
        || live_blocks > shape.blocks
        || blocks_per_chunk
            .checked_mul(num_columns)?
            .checked_mul(ROWS_PER_RING)?
            > i32::MAX as usize
    {
        return None;
    }
    let num_entries = live_blocks.checked_mul(num_columns)?;
    let _ = u32::try_from(num_entries).ok()?;
    let mut offsets = Vec::with_capacity(num_entries + 1);
    let mut terms = Vec::with_capacity(num_entries.saturating_mul(32));
    offsets.push(0u32);
    let (mut acc, mut touched) = ([0i16; 128], [0u8; 128]);
    for block in 0..live_blocks {
        for column in 0..num_columns {
            let ch = &challenges[column * shape.blocks + block];
            if ch.positions.len() != ch.coeffs.len() {
                return None;
            }
            let mut n_touched = 0usize;
            for (&position, &coeff) in ch.positions.iter().zip(&ch.coeffs) {
                let pos = position as usize;
                if pos >= RING_D || (pos & 3) != 0 {
                    return None;
                }
                let sub = pos >> 2;
                let prev = acc[sub];
                if prev == 0 && !touched[..n_touched].contains(&(sub as u8)) {
                    touched[n_touched] = sub as u8;
                    n_touched += 1;
                }
                acc[sub] = prev.checked_add(i16::from(coeff))?;
            }
            let mut ok = true;
            for &sub_u8 in &touched[..n_touched] {
                let val = std::mem::take(&mut acc[usize::from(sub_u8)]);
                if !(-1..=1).contains(&val) {
                    ok = false;
                } else if val != 0 {
                    terms.push(u16::from(sub_u8) | (u16::from((val as i8) as u8) << 8));
                }
            }
            if !ok {
                return None;
            }
            offsets.push(u32::try_from(terms.len()).ok()?);
        }
    }
    if terms.is_empty() {
        terms.push(0u16);
    }
    Some((offsets, terms))
}

fn copy_i32_parallel(dst: &mut [i32], src: &[i32]) -> Result<(), AkitaError> {
    debug_assert_eq!(dst.len(), src.len());
    if dst.len() < (1 << 20) {
        dst.copy_from_slice(src);
        return Ok(());
    }
    let chunk = dst.len().div_ceil(4);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut spawn_err = None;
        for (d, s) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            match Builder::new().spawn_scoped(scope, move || {
                raise_lane_priority();
                d.copy_from_slice(s);
            }) {
                Ok(h) => handles.push(h),
                Err(error) => {
                    spawn_err = Some(AkitaError::Internal(format!(
                        "{CONTEXT} readback copy spawn failed: {error}"
                    )));
                    break;
                }
            }
        }
        let mut panic_payload = None;
        for handle in handles {
            if let Err(payload) = handle.join() {
                panic_payload = panic_payload.or(Some(payload));
            }
        }
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        match spawn_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

/// Zero-copy direct `InstructionCycleRow` subring fold (`Y = X^4`, unit challenges).
/// Returns `Ok(None)` cleanly on any shape/layout mismatch or capacity refusal,
/// leaving `compressed_flat` untouched.
pub(in crate::trace_onehot) fn try_fold_all_cycle_rows_direct(
    source: &TraceOneHotColumn,
    challenges: &[SparseChallenge],
    shape: FoldShape,
    compressed_flat: &mut [i32],
) -> Result<Option<()>, AkitaError> {
    let expected_len = shape
        .block_positions
        .checked_mul(shape.num_chunks)
        .and_then(|rings| rings.checked_mul(RING_D))
        .ok_or_else(|| {
            AkitaError::InvalidInput("direct Metal fold output length overflow".into())
        })?;
    if compressed_flat.len() != expected_len {
        return Err(AkitaError::InvalidInput(
            "direct Metal fold output slice disagrees with shape".into(),
        ));
    }
    let num_columns = source.rows.num_columns();
    let Some(layout) = source
        .rows
        .packed_k16_layout()
        .and_then(|l| valid_packed_layout(l, num_columns))
    else {
        return Ok(None);
    };
    let Some(cycle_rows) = source.rows.packed_cycle_rows() else {
        return Ok(None);
    };
    struct ReleasePinOnDrop(Option<usize>);
    impl Drop for ReleasePinOnDrop {
        fn drop(&mut self) {
            if let Some(ptr) = self.0 {
                release_pooled_cycle_rows_pin(ptr);
            }
        }
    }
    let pooled_backing_ptr = cycle_rows.pooled.map(PooledCycleRows::backing_ptr);
    let _release_pin = ReleasePinOnDrop(pooled_backing_ptr);

    let (stride_u64, num_reps) = (cycle_rows.stride_u64, cycle_rows.num_reps);
    let Some(used_words) = num_reps.checked_mul(stride_u64) else {
        return Ok(None);
    };
    if stride_u64 == 0
        || num_reps == 0
        || cycle_rows.lookup_hi_off >= stride_u64
        || cycle_rows.lookup_lo_off >= stride_u64
        || cycle_rows.bytecode_off >= stride_u64
        || cycle_rows.ram_plus_one_off >= stride_u64
        || cycle_rows.words.len() < used_words
    {
        return Ok(None);
    }
    let blocks_per_chunk = shape.blocks / shape.num_chunks.max(1);
    let prefix_rows = source.rows.nonzero_prefix_len();
    let Some(block_rows) = shape.block_positions.checked_mul(ROWS_PER_RING) else {
        return Ok(None);
    };
    let live_blocks = prefix_rows.div_ceil(block_rows).min(shape.blocks);
    let fits_u32 = [
        stride_u64,
        cycle_rows.lookup_hi_off,
        cycle_rows.lookup_lo_off,
        cycle_rows.bytecode_off,
        cycle_rows.ram_plus_one_off,
        shape.block_positions,
        shape.num_chunks,
        shape.blocks,
        challenges.len(),
        blocks_per_chunk,
        live_blocks,
    ]
    .into_iter()
    .all(|v| u32::try_from(v).is_ok());
    if !fits_u32 {
        return Ok(None);
    }

    let Ok(runtime) = runtime() else {
        return Ok(None);
    };
    let Ok(lib) = compact_library(runtime) else {
        return Ok(None);
    };
    let expand_pipeline = lib
        .pipeline(EXPAND_SUBRING_S4_U4_KERNEL)
        .map_err(metal_error)?;
    let zero_pipeline = lib.pipeline(ZERO_I32_KERNEL).map_err(metal_error)?;
    let fold_pipeline = lib
        .pipeline(CYCLE_ROWS_S4_U4_FOLD_KERNEL)
        .map_err(metal_error)?;
    if expand_pipeline.max_total_threads_per_threadgroup() < EXPAND_SUBRING_S4_U4_THREADS
        || zero_pipeline.max_total_threads_per_threadgroup() < ZERO_I32_THREADS
        || fold_pipeline.thread_execution_width() != ROWS_PER_RING
        || fold_pipeline.max_total_threads_per_threadgroup() < CYCLE_ROWS_S4_THREADS
    {
        return Ok(None);
    }
    raise_lane_priority();

    let Some((offsets, terms)) =
        pack_subring_s4_u4_challenges(challenges, num_columns, shape, live_blocks)
    else {
        return Ok(None);
    };
    if live_blocks == 0 {
        #[cfg(test)]
        LAST_CYCLE_ROWS_USED_U4.store(true, Ordering::Release);
        compressed_flat.fill(0);
        return Ok(Some(()));
    }

    let Some((offsets_buf, terms_buf)) = alloc_opt(|| {
        Ok((
            DeviceBuffer::from_slice(&runtime.device, &offsets)?,
            DeviceBuffer::from_slice(&runtime.device, &terms)?,
        ))
    })?
    else {
        return Ok(None);
    };

    // Wait for background pre-wire after host packing and small uploads to maximize overlap.
    wait_prewire_job(pooled_backing_ptr);

    #[expect(
        unsafe_code,
        reason = "upholds the PooledCycleRows::new release contract"
    )]
    // SAFETY: `pooled_backing_ptr`, when `Some`, comes from `PooledCycleRows::new`: the owner of
    // the allocation it starts releases the pin strictly before mutating, freeing or
    // reallocating it. `_release_pin` drops strictly after `wrapped_words`.
    let Some(wrapped_words) = (unsafe {
        wrap_u64_slice(
            &runtime.device,
            &cycle_rows.words[..used_words],
            pooled_backing_ptr,
        )
    })
    .map_err(metal_error)?
    else {
        return Ok(None);
    };

    let _span = tracing::info_span!(
        "trace_onehot_decompose_metal_cycle_rows",
        num_columns,
        live_blocks,
        block_positions = shape.block_positions,
        num_chunks = shape.num_chunks,
        num_reps,
        zero_copy = wrapped_words.is_zero_copy(),
    )
    .entered();

    let num_entries = live_blocks * num_columns;
    let Some(win_u16_len) = num_entries.checked_mul(512) else {
        return Ok(None);
    };
    let Some(win_buf) = take_or_alloc(&SPARE_S4_U4_BUF, &runtime.device, win_u16_len)? else {
        return Ok(None);
    };
    let chunk_stride_elems = shape.num_chunks * RING_D;
    let max_positions_per_dispatch = (CYCLE_ROWS_S4_MAX_OUT_ELEMS / chunk_stride_elems)
        .max(1)
        .min(shape.block_positions);
    let out_buf_elems = max_positions_per_dispatch * chunk_stride_elems;
    let Some(mut out_buf) =
        take_or_alloc(&SPARE_CYCLE_ROWS_OUT_BUF, &runtime.device, out_buf_elems)?
    else {
        recycle_buf(&SPARE_S4_U4_BUF, win_buf);
        return Ok(None);
    };

    let max_chunk_live = live_blocks.min(blocks_per_chunk);
    let blocks_per_seg = if max_chunk_live >= 10 {
        5usize
    } else if max_chunk_live >= 4 {
        2usize
    } else {
        1usize
    };
    debug_assert!(blocks_per_seg <= CYCLE_ROWS_S4_U4_MAX_BPS);
    let segs_per_chunk = max_chunk_live.div_ceil(blocks_per_seg).max(1);
    let Ok(segs_per_chunk_u32) = u32::try_from(segs_per_chunk) else {
        recycle_buf(&SPARE_S4_U4_BUF, win_buf);
        recycle_buf(&SPARE_CYCLE_ROWS_OUT_BUF, out_buf);
        return Ok(None);
    };

    let packed_format =
        (layout.instruction_cols | (layout.bytecode_cols << 8) | (layout.ram_cols << 16)) as u32;
    let (nonzero_u64, num_reps_u64) = (prefix_rows as u64, num_reps as u64);
    let (aligned_start, aligned_end) = (
        wrapped_words.aligned_start as u64,
        wrapped_words.aligned_end as u64,
    );
    let num_entries_u32 = num_entries as u32;

    let mut written_elems = 0usize;
    let run_result: Result<(), AkitaError> = (|| {
        let mut expanded = false;
        for pos_start in (0..shape.block_positions).step_by(max_positions_per_dispatch) {
            let count = max_positions_per_dispatch.min(shape.block_positions - pos_start);
            let out_elems = count * chunk_stride_elems;
            let num_vec4 = out_elems / 4;
            let num_vec4_u32 = u32::try_from(num_vec4).map_err(|_| {
                AkitaError::InvalidInput("Metal cycle-row zero grid exceeds u32".into())
            })?;
            let total_threads = count
                .checked_mul(segs_per_chunk)
                .and_then(|g| g.checked_mul(shape.num_chunks))
                .and_then(|g| g.checked_mul(CYCLE_ROWS_S4_THREADS))
                .filter(|&threads| u32::try_from(threads).is_ok())
                .ok_or_else(|| {
                    AkitaError::InvalidInput("Metal cycle-row subring fold grid exceeds u32".into())
                })?;
            let mut batch = Batch::new(&runtime.device).map_err(metal_error)?;
            if !expanded {
                let expand_threads = num_entries
                    .checked_mul(EXPAND_SUBRING_S4_U4_THREADS)
                    .filter(|&threads| u32::try_from(threads).is_ok())
                    .ok_or_else(|| {
                        AkitaError::InvalidInput(
                            "Metal cycle-row challenge expand grid exceeds u32".into(),
                        )
                    })?;
                // SAFETY: `offsets_buf` bounds `terms_buf`; `win_buf` holds `num_entries * 512` u16s.
                #[expect(unsafe_code, reason = "Metal dispatch; bounds verified above")]
                unsafe {
                    batch.dispatch_unchecked(
                        expand_pipeline,
                        &[
                            Binding::read_only_buffer(&offsets_buf),
                            Binding::read_only_buffer(&terms_buf),
                            Binding::buffer(&win_buf),
                            Binding::value(&num_entries_u32),
                        ],
                        Grid::linear(expand_threads, EXPAND_SUBRING_S4_U4_THREADS),
                    )
                }
                .map_err(metal_error)?;
                expanded = true;
            }
            // SAFETY: `out_elems` is a multiple of `RING_D == 512`, so `4 * num_vec4 <= out_buf.len()`.
            #[expect(unsafe_code, reason = "Metal dispatch; bounds verified above")]
            unsafe {
                batch.dispatch_unchecked(
                    zero_pipeline,
                    &[Binding::buffer(&out_buf), Binding::value(&num_vec4_u32)],
                    Grid::linear(num_vec4, ZERO_I32_THREADS),
                )
            }
            .map_err(metal_error)?;
            let params: [u32; 25] = [
                num_columns as u32,
                pos_start as u32,
                count as u32,
                shape.block_positions as u32,
                live_blocks as u32,
                shape.num_chunks as u32,
                blocks_per_chunk as u32,
                segs_per_chunk_u32,
                blocks_per_seg as u32,
                packed_format,
                stride_u64 as u32,
                cycle_rows.lookup_hi_off as u32,
                cycle_rows.lookup_lo_off as u32,
                cycle_rows.bytecode_off as u32,
                cycle_rows.ram_plus_one_off as u32,
                nonzero_u64 as u32,
                (nonzero_u64 >> 32) as u32,
                num_reps_u64 as u32,
                (num_reps_u64 >> 32) as u32,
                cycle_rows.bytecode_mask as u32,
                (cycle_rows.bytecode_mask >> 32) as u32,
                aligned_start as u32,
                (aligned_start >> 32) as u32,
                aligned_end as u32,
                (aligned_end >> 32) as u32,
            ];
            // SAFETY: word accesses clamp `rep < num_reps` and `off < stride_u64`; `win_buf`/`out_buf` match `params`.
            #[expect(unsafe_code, reason = "Metal dispatch; bounds verified above")]
            unsafe {
                batch.dispatch_unchecked(
                    fold_pipeline,
                    &[
                        wrapped_words.binding(),
                        Binding::read_only_buffer(&wrapped_words.edge_buf),
                        Binding::read_only_buffer(&win_buf),
                        Binding::buffer(&out_buf),
                        Binding::value(&params),
                    ],
                    Grid::linear(total_threads, CYCLE_ROWS_S4_THREADS),
                )
            }
            .map_err(metal_error)?;
            {
                let _cyc_prewire = (used_words * size_of::<u64>() >= PREWIRE_MIN_BYTES)
                    .then(crate::metal::cyclic_quotient::begin_prewire_cached_matrices);
                let _dev_span =
                    tracing::info_span!("trace_onehot_decompose_metal_device").entered();
                #[cfg(test)]
                if FAIL_NEXT_CYCLE_ROWS_COMMIT.swap(false, Ordering::AcqRel) {
                    return Err(metal_error(MetalError::BufferUnavailable {
                        operation: "injected commit failure",
                    }));
                }
                let _ = batch.commit_and_wait().map_err(metal_error)?;
            }
            #[cfg(test)]
            LAST_CYCLE_ROWS_USED_U4.store(true, Ordering::Release);
            let src = &out_buf.read().map_err(metal_error)?[..out_elems];
            let dst_start = pos_start * chunk_stride_elems;
            copy_i32_parallel(&mut compressed_flat[dst_start..dst_start + out_elems], src)?;
            written_elems = dst_start + out_elems;
        }
        Ok(())
    })();

    match run_result {
        Ok(()) => {
            recycle_buf(&SPARE_S4_U4_BUF, win_buf);
            recycle_buf(&SPARE_CYCLE_ROWS_OUT_BUF, out_buf);
            Ok(Some(()))
        }
        Err(error) => {
            // Do not recycle buffers from uncertain commits (`BufferUnavailable`).
            drop((win_buf, out_buf));
            if written_elems > 0 {
                compressed_flat[..written_elems].fill(0);
            }
            Err(error)
        }
    }
}

#[cfg(test)]
static FAIL_NEXT_CYCLE_ROWS_COMMIT: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
pub(in crate::trace_onehot) static LAST_CYCLE_ROWS_USED_U4: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "test module")]
mod tests {
    use std::sync::{Arc, Condvar, Mutex, PoisonError};

    use akita_challenges::{
        SparseChallenge, SparseChallengeCoefficients, SparseChallengePositions,
    };

    use super::*;
    use crate::metal::capacity::POOLED_PIN_TEST_LOCK;
    use crate::trace_onehot::source::{
        PackedCycleRowsView, PackedK16Layout, TraceOneHotColumn, TraceOneHotRows,
    };

    #[test]
    fn prewire_guard_and_commit_error_drop_bound_buffers() {
        let _lock = POOLED_PIN_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Ok(rt) = runtime() else {
            return;
        };
        clear_test_pools();
        let make_done = || -> PrewireDone { Arc::new((Mutex::new(false), Condvar::new())) };

        let done = make_done();
        drop(PrewireSignalGuard {
            out_buf: Some(DeviceBuffer::<i32>::zeroed(&rt.device, 16).unwrap()),
            recycle_out_buf: false,
            done: Arc::clone(&done),
        });
        assert!(*done.0.lock().unwrap());
        assert!(SPARE_CYCLE_ROWS_OUT_BUF.lock().unwrap().is_none());

        let mut fallback = Some(DeviceBuffer::<i32>::zeroed(&rt.device, 1).unwrap());
        for (has_out, used_fb, expect_fb_some) in [(true, false, true), (false, true, false)] {
            let mut guard = PrewireSignalGuard {
                out_buf: has_out.then(|| DeviceBuffer::<i32>::zeroed(&rt.device, 16).unwrap()),
                recycle_out_buf: false,
                done: make_done(),
            };
            finish_prewire_commit(
                Err(MetalError::BufferUnavailable { operation: "test" }),
                used_fb,
                &mut guard,
                &mut fallback,
            );
            drop(guard);
            assert!(SPARE_CYCLE_ROWS_OUT_BUF.lock().unwrap().is_none());
            assert_eq!(fallback.is_some(), expect_fb_some);
        }
    }

    #[test]
    fn try_fold_all_cycle_rows_direct_drops_pooled_buffers_on_commit_error() {
        struct SimpleRows {
            words: Vec<u64>,
            num_reps: usize,
        }
        impl TraceOneHotRows for SimpleRows {
            fn num_columns(&self) -> usize {
                16
            }
            fn num_rows(&self) -> usize {
                self.num_reps
            }
            fn nonzero_prefix_len(&self) -> usize {
                self.num_reps
            }
            fn fill_row(&self, _row: usize, selected_rows: &mut [u8]) {
                selected_rows.fill(1);
            }
            fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
                Some(PackedK16Layout {
                    instruction_cols: 16,
                    bytecode_cols: 0,
                    ram_cols: 0,
                })
            }
            fn packed_cycle_rows(&self) -> Option<PackedCycleRowsView<'_>> {
                Some(PackedCycleRowsView {
                    words: &self.words,
                    stride_u64: 4,
                    lookup_hi_off: 0,
                    lookup_lo_off: 1,
                    bytecode_off: 2,
                    bytecode_mask: 0,
                    ram_plus_one_off: 3,
                    num_reps: self.num_reps,
                    pooled: None,
                })
            }
        }

        let _lock = POOLED_PIN_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if runtime().is_err() {
            return;
        }
        clear_test_pools();
        let (blocks, block_positions) = (2usize, 4usize);
        let num_reps = blocks * block_positions * ROWS_PER_RING;
        let rows: Arc<dyn TraceOneHotRows> = Arc::new(SimpleRows {
            words: vec![0x1111_1111_1111_1111u64; num_reps * 4],
            num_reps,
        });
        let columns = TraceOneHotColumn::new(ONE_HOT_K, RING_D, rows).unwrap();
        let mut positions = SparseChallengePositions::new();
        let mut coeffs = SparseChallengeCoefficients::new();
        positions.push(0);
        coeffs.push(1);
        let challenges = vec![SparseChallenge { positions, coeffs }; 16 * blocks];
        let shape = FoldShape {
            blocks,
            block_positions,
            num_chunks: 1,
        };
        let mut out = vec![0i32; block_positions * RING_D];

        assert!(
            try_fold_all_cycle_rows_direct(&columns[0], &challenges, shape, &mut out)
                .unwrap()
                .is_some()
        );
        assert!(SPARE_S4_U4_BUF.lock().unwrap().is_some());
        assert!(SPARE_CYCLE_ROWS_OUT_BUF.lock().unwrap().is_some());

        FAIL_NEXT_CYCLE_ROWS_COMMIT.store(true, Ordering::Release);
        assert!(try_fold_all_cycle_rows_direct(&columns[0], &challenges, shape, &mut out).is_err());
        assert!(SPARE_S4_U4_BUF.lock().unwrap().is_none());
        assert!(SPARE_CYCLE_ROWS_OUT_BUF.lock().unwrap().is_none());

        assert!(
            try_fold_all_cycle_rows_direct(&columns[0], &challenges, shape, &mut out)
                .unwrap()
                .is_some()
        );
        clear_test_pools();
    }
}
