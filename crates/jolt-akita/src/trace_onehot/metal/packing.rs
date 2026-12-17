use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::Builder;

use akita_error::AkitaError;
use jolt_field::{ExtField, Zero};
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid, LibrarySpec};
use jolt_metal::MetalError;
use rayon::prelude::*;

use super::commit::{enabled as metal_commit_enabled, raise_lane_priority};
use crate::metal::relation_prefix::{
    alloc_opt, field_library_spec, get_field_runtime, metal_error_for, FieldRuntime,
};
use crate::trace_onehot::source::TraceOneHotColumn;
use crate::AkitaField;

const RING_D: usize = 512;
const ONE_HOT_K: usize = 16;
const ROWS_PER_RING: usize = RING_D / ONE_HOT_K;
const COMPACT_BYTES_PER_ROW: usize = size_of::<[u64; 4]>();
const SEGMENT_POSITIONS: usize = 2048;
const LANES: usize = 8;
const CONTEXT: &str = "Metal coefficient packing";
const SHADER: &str = include_str!("packing.metal");
const KERNELS: [&str; 2] = [
    "jolt_trace_onehot_packing_compact",
    "jolt_trace_onehot_packing_reduce",
];

type Runtime = FieldRuntime<2>;

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();
static SPARE_LANES: Mutex<Vec<ActiveLane>> = Mutex::new(Vec::new());

pub(in crate::trace_onehot) fn library_spec() -> LibrarySpec {
    field_library_spec("trace_onehot/metal/packing.metal", SHADER, &KERNELS)
}

fn runtime() -> Result<&'static Runtime, AkitaError> {
    get_field_runtime(&RUNTIME, CONTEXT, library_spec, KERNELS)
}

pub(super) fn prewarm() {
    if let Err(error) = runtime() {
        tracing::warn!(%error, "Metal coefficient packing unavailable");
    }
}

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn invalid_input(reason: &str) -> AkitaError {
    AkitaError::InvalidInput(format!("{CONTEXT} {reason}"))
}

pub(in crate::trace_onehot) struct PositionWeights {
    buffer: DeviceBuffer<AkitaField>,
    len: usize,
}

impl PositionWeights {
    pub(in crate::trace_onehot) fn new(weights: &[AkitaField]) -> Result<Option<Self>, AkitaError> {
        if u32::try_from(weights.len()).is_err() {
            return Err(invalid_input("position offset exceeds u32"));
        }
        let Ok(runtime) = runtime() else {
            return Ok(None);
        };
        let Some(buffer) = alloc_opt(CONTEXT, || {
            DeviceBuffer::from_slice(&runtime.device, weights)
        })?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            buffer,
            len: weights.len(),
        }))
    }
}

struct ActiveLane {
    runtime: &'static Runtime,
    positions: usize,
    num_columns: usize,
    hot: DeviceBuffer<u8>,
    out: DeviceBuffer<AkitaField>,
}

pub(in crate::trace_onehot) struct Lane {
    inner: Option<ActiveLane>,
}

impl ActiveLane {
    fn take_from_pool(
        spare: &mut Vec<Self>,
        positions: usize,
        num_columns: usize,
        required_hot: usize,
        expected_out: usize,
    ) -> Option<Self> {
        let idx = spare.iter().rposition(|lane| {
            lane.positions >= positions
                && lane.hot.len() >= required_hot
                && lane.out.len() >= expected_out
        })?;
        let mut lane = spare.swap_remove(idx);
        lane.num_columns = num_columns;
        Some(lane)
    }

    fn recycle_into_pool(spare: &mut Vec<Self>, lane: Self, max_lanes: usize) -> Option<Self> {
        if spare.len() < max_lanes {
            spare.push(lane);
            None
        } else if let Some(slot) = spare
            .iter_mut()
            .min_by_key(|e| (e.hot.len(), e.out.len()))
            .filter(|s| (lane.hot.len(), lane.out.len()) > (s.hot.len(), s.out.len()))
        {
            Some(std::mem::replace(slot, lane))
        } else {
            Some(lane)
        }
    }
}

impl Lane {
    #[cfg(test)]
    pub(super) fn new(positions: usize, num_columns: usize) -> Result<Self, AkitaError> {
        Self::new_for_source(positions, num_columns, true)
    }

    pub(in crate::trace_onehot) fn new_for_source(
        positions: usize,
        num_columns: usize,
        _compact: bool,
    ) -> Result<Self, AkitaError> {
        let runtime = runtime()?;
        if num_columns > u64::BITS as usize || u32::try_from(positions).is_err() {
            return Err(invalid_input("exceeds the device geometry"));
        }
        let segments = positions.div_ceil(SEGMENT_POSITIONS);
        let required_hot = positions
            .checked_mul(ROWS_PER_RING)
            .and_then(|rows| rows.checked_mul(COMPACT_BYTES_PER_ROW))
            .ok_or_else(|| invalid_input("staging size overflows"))?;
        let expected_out = segments
            .checked_mul(num_columns)
            .and_then(|cols| cols.checked_mul(RING_D))
            .ok_or_else(|| invalid_input("output size overflows"))?;
        if let Some(lane) = SPARE_LANES.lock().ok().and_then(|mut spare| {
            ActiveLane::take_from_pool(
                &mut spare,
                positions,
                num_columns,
                required_hot,
                expected_out,
            )
        }) {
            return Ok(Self { inner: Some(lane) });
        }
        let cap_positions = positions
            .checked_next_power_of_two()
            .filter(|&p| u32::try_from(p).is_ok())
            .unwrap_or(positions);
        // Round column capacity to a power of two (<= 64) for cross-guest warm buffer reuse.
        let cap_columns = num_columns
            .max(1)
            .next_power_of_two()
            .min(u64::BITS as usize);
        let cap_hot = cap_positions * ROWS_PER_RING * COMPACT_BYTES_PER_ROW;
        let cap_out = cap_positions.div_ceil(SEGMENT_POSITIONS) * cap_columns * RING_D;
        let Some(hot) = alloc_opt(CONTEXT, || {
            DeviceBuffer::zeroed_unfaulted(&runtime.device, cap_hot)
        })?
        else {
            return Ok(Self { inner: None });
        };
        let Some(out) = alloc_opt(CONTEXT, || {
            DeviceBuffer::zeroed_unfaulted(&runtime.device, cap_out)
        })?
        else {
            return Ok(Self { inner: None });
        };
        Ok(Self {
            inner: Some(ActiveLane {
                runtime,
                positions: cap_positions,
                num_columns,
                hot,
                out,
            }),
        })
    }

    fn recycle(self) {
        let Some(lane) = self.inner else {
            return;
        };
        let evicted = if let Ok(mut spare) = SPARE_LANES.lock() {
            ActiveLane::recycle_into_pool(&mut spare, lane, LANES)
        } else {
            Some(lane)
        };
        // Drop evicted buffers outside `SPARE_LANES` so VM teardown never stalls sibling lanes.
        drop(evicted);
    }

    pub(in crate::trace_onehot) fn pack_into<E: ExtField<AkitaField>>(
        &mut self,
        source: &TraceOneHotColumn,
        rings: Range<usize>,
        first_position: usize,
        weights: &PositionWeights,
        packing_weights: &[E],
        subring_dimension: usize,
    ) -> Result<Vec<E>, AkitaError> {
        let Some(lane) = self.inner.as_mut() else {
            return Err(invalid_input("lane has no allocated device buffers"));
        };
        let (num_columns, num_positions, stride) =
            (lane.num_columns, rings.len(), packing_weights.len());
        let segments = num_positions.div_ceil(SEGMENT_POSITIONS);
        let packed_format = source
            .packed_staging_format(num_columns)
            .ok_or_else(|| invalid_input("requires compact staging"))?;
        let num_rows = num_positions
            .checked_mul(ROWS_PER_RING)
            .ok_or_else(|| invalid_input("row count overflows"))?;
        let required_hot = num_rows
            .checked_mul(COMPACT_BYTES_PER_ROW)
            .ok_or_else(|| invalid_input("staging size overflows"))?;
        let required_out = segments
            .checked_mul(num_columns)
            .and_then(|cols| cols.checked_mul(RING_D))
            .ok_or_else(|| invalid_input("output size overflows"))?;
        if num_positions > lane.positions
            || required_hot > lane.hot.len()
            || required_out > lane.out.len()
            || source.rows.num_columns() != num_columns
            || first_position
                .checked_add(num_positions)
                .is_none_or(|end| end > weights.len)
            || stride * subring_dimension != RING_D
        {
            return Err(invalid_input("range does not fit its prepared buffers"));
        }
        let mut blocks = vec![E::zero(); num_columns * subring_dimension];
        let row_start = rings.start * ROWS_PER_RING;
        let populated = source
            .rows
            .nonzero_prefix_len()
            .saturating_sub(row_start)
            .min(num_rows);
        if populated == 0 || segments == 0 {
            return Ok(blocks);
        }
        {
            let _span = tracing::info_span!("trace_onehot_packing_metal_fill").entered();
            let hot_slice = lane.hot.write().map_err(metal_error)?;
            if source
                .fill_packed_staging(
                    &mut hot_slice[..required_hot],
                    num_rows,
                    std::iter::once(row_start),
                )
                .is_none()
            {
                return Err(invalid_input("compact staging failed"));
            }
        }
        let params: [u32; 6] = [
            num_columns as u32,
            SEGMENT_POSITIONS as u32,
            num_positions as u32,
            first_position as u32,
            segments as u32,
            packed_format,
        ];
        let device_span = tracing::info_span!("trace_onehot_packing_metal_device").entered();
        let pipeline = lane
            .runtime
            .library
            .pipeline(&lane.runtime.kernels[0])
            .map_err(metal_error)?;
        let max_group = pipeline.max_total_threads_per_threadgroup();
        let tg_size = if max_group >= RING_D {
            RING_D
        } else if max_group >= ROWS_PER_RING {
            max_group - (max_group % ROWS_PER_RING)
        } else {
            return Err(AkitaError::InvalidSetup(format!(
                "{CONTEXT} threadgroup limit {max_group} < {ROWS_PER_RING}"
            )));
        };
        let total_threads = segments
            .checked_mul(num_columns)
            .and_then(|groups| groups.checked_mul(tg_size))
            .filter(|&threads| u32::try_from(threads).is_ok())
            .ok_or_else(|| AkitaError::InvalidInput(format!("{CONTEXT} grid exceeds u32")))?;
        let mut batch = Batch::new(&lane.runtime.device).map_err(metal_error)?;
        // SAFETY: `hot`, `weights`, and `out` extents match `params` and `Grid::linear(total_threads, tg_size)`.
        #[expect(unsafe_code, reason = "Metal dispatch; bounds verified above")]
        unsafe {
            batch.dispatch_unchecked(
                pipeline,
                &[
                    Binding::buffer(&lane.hot),
                    Binding::read_only_buffer(&weights.buffer),
                    Binding::buffer(&lane.out),
                    Binding::value(&params),
                ],
                Grid::linear(total_threads, tg_size),
            )
        }
        .map_err(metal_error)?;
        if segments > 1 {
            let reduce_pipeline = lane
                .runtime
                .library
                .pipeline(&lane.runtime.kernels[1])
                .map_err(metal_error)?;
            let reduce_threads = num_columns.checked_mul(RING_D).ok_or_else(|| {
                AkitaError::InvalidInput(format!("{CONTEXT} reduce grid overflows"))
            })?;
            let reduce_tg = reduce_pipeline
                .max_total_threads_per_threadgroup()
                .min(RING_D);
            // SAFETY: `gid < num_columns * 512` reduces `segments` slices within `lane.out`.
            #[expect(unsafe_code, reason = "Metal dispatch; bounds verified above")]
            unsafe {
                batch.dispatch_unchecked(
                    reduce_pipeline,
                    &[Binding::buffer(&lane.out), Binding::value(&params)],
                    Grid::linear(reduce_threads, reduce_tg),
                )
            }
            .map_err(metal_error)?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        drop(device_span);
        let out = &lane.out.read().map_err(metal_error)?[..num_columns * RING_D];
        for (column_sums, column_blocks) in out
            .as_chunks::<RING_D>()
            .0
            .iter()
            .zip(blocks.chunks_exact_mut(subring_dimension))
        {
            for (coefficient, &sum) in column_sums.iter().enumerate() {
                if !sum.is_zero() {
                    column_blocks[coefficient / stride] +=
                        packing_weights[coefficient % stride].mul_base(sum);
                }
            }
        }
        Ok(blocks)
    }
}

pub(in crate::trace_onehot) fn supports(source: &TraceOneHotColumn, ring_d: usize) -> bool {
    let num_columns = source.rows.num_columns();
    ring_d == RING_D
        && source.one_hot_k == ONE_HOT_K
        && num_columns <= u64::BITS as usize
        && source.packed_staging_format(num_columns).is_some()
        && metal_commit_enabled()
}

pub(in crate::trace_onehot) const DEVICE_BATCH_TASKS: usize = 32;

pub(in crate::trace_onehot) trait SharedHostPacking: Sync {
    type Worker;
    type Output: Send;

    fn new_worker(&self) -> Self::Worker;
    fn accumulate(&self, worker: &mut Self::Worker, task: usize) -> Result<(), AkitaError>;
    fn flush(&self, worker: &mut Self::Worker, group: usize) -> Result<Self::Output, AkitaError>;
}

pub(in crate::trace_onehot) fn tasks_shared_batched<H: SharedHostPacking>(
    num_tasks: usize,
    group: impl Fn(usize) -> usize + Sync,
    new_lane: impl Fn() -> Result<Lane, AkitaError> + Sync,
    device_tasks: impl Fn(&mut Lane, Range<usize>) -> Result<H::Output, AkitaError> + Sync,
    host: &H,
) -> Result<Vec<H::Output>, AkitaError> {
    if num_tasks == 0 {
        return Ok(Vec::new());
    }
    let claimed: Vec<_> = (0..num_tasks).map(|_| AtomicBool::new(false)).collect();
    let claim = |task: usize| !claimed[task].swap(true, Ordering::Relaxed);
    let next_front = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let run_lane = || -> Result<Vec<H::Output>, AkitaError> {
        let mut results = Vec::new();
        let mut lane = match new_lane() {
            Ok(lane) => lane,
            Err(error) => {
                abort.store(true, Ordering::Relaxed);
                return Err(error);
            }
        };
        if lane.inner.is_none() {
            return Ok(results);
        }
        for last in (0..num_tasks).rev() {
            if abort.load(Ordering::Relaxed) {
                break;
            }
            if !claim(last) {
                continue;
            }
            let last_group = group(last);
            let mut first = last;
            while first > 0
                && last - first + 1 < DEVICE_BATCH_TASKS
                && group(first - 1) == last_group
                && claim(first - 1)
            {
                first -= 1;
            }
            match device_tasks(&mut lane, first..last + 1) {
                Ok(result) => results.push(result),
                Err(error) => {
                    abort.store(true, Ordering::Relaxed);
                    return Err(error);
                }
            }
        }
        lane.recycle();
        Ok(results)
    };
    std::thread::scope(|scope| {
        let mut lanes = Vec::with_capacity(LANES);
        for _ in 0..LANES {
            match Builder::new().spawn_scoped(scope, || {
                raise_lane_priority();
                let _span = tracing::info_span!("trace_onehot_packing_metal").entered();
                run_lane()
            }) {
                Ok(handle) => lanes.push(handle),
                Err(error) => {
                    abort.store(true, Ordering::Relaxed);
                    let mut panic_payload = None;
                    for lane in lanes {
                        if let Err(payload) = lane.join() {
                            panic_payload = panic_payload.or(Some(payload));
                        }
                    }
                    if let Some(payload) = panic_payload {
                        std::panic::resume_unwind(payload);
                    }
                    return Err(AkitaError::Internal(format!(
                        "{CONTEXT} thread spawn failed: {error}"
                    )));
                }
            }
        }
        let host_results: Result<Vec<Vec<H::Output>>, AkitaError> = (0
            ..rayon::current_num_threads().max(1))
            .into_par_iter()
            .map(|_| {
                let mut worker = host.new_worker();
                let mut current_group: Option<usize> = None;
                let mut outputs = Vec::new();
                loop {
                    let task = next_front.fetch_add(1, Ordering::Relaxed);
                    if task >= num_tasks {
                        break;
                    }
                    if !claim(task) {
                        continue;
                    }
                    let task_group = group(task);
                    if let Some(prev) = current_group.filter(|&prev| prev != task_group) {
                        outputs.push(host.flush(&mut worker, prev)?);
                    }
                    current_group = Some(task_group);
                    host.accumulate(&mut worker, task)?;
                }
                if let Some(prev) = current_group {
                    outputs.push(host.flush(&mut worker, prev)?);
                }
                Ok(outputs)
            })
            .collect();
        let mut combined = Vec::new();
        let mut lane_error: Option<AkitaError> = None;
        let mut panic_payload = None;
        for lane in lanes {
            match lane.join() {
                Ok(Ok(lane_results)) => combined.extend(lane_results),
                Ok(Err(error)) => lane_error = lane_error.or(Some(error)),
                Err(payload) => panic_payload = panic_payload.or(Some(payload)),
            }
        }
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        if let Some(error) = lane_error {
            return Err(error);
        }
        for worker_outputs in host_results? {
            combined.extend(worker_outputs);
        }
        Ok(combined)
    })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests unwrap valid Metal fixtures and index bounded slices"
)]
mod tests {
    use std::sync::Arc;

    use jolt_field::{CanonicalEncoding, One, Ring, Zero};

    use super::*;
    use crate::trace_onehot::source::{PackedCycleRowsView, PackedK16Layout, TraceOneHotRows};
    use crate::trace_onehot::tests::PackedTestRows;
    use crate::trace_onehot::traversal::{pack_cycle_rows_deferred, DeferredCycleRowsInput};

    const BYTECODE_MASK: u64 = (1u64 << 56) - 1;

    struct SyntheticCycleRows {
        layout: PackedK16Layout,
        num_rows: usize,
        nonzero_prefix: usize,
        words: Vec<u64>,
        num_reps: usize,
    }

    impl SyntheticCycleRows {
        fn build(
            layout: PackedK16Layout,
            num_rows: usize,
            nonzero_prefix: usize,
            num_reps: usize,
        ) -> Arc<dyn TraceOneHotRows> {
            let mut words = Vec::with_capacity(num_reps * 5);
            for i in 0..num_reps {
                let idx = i as u64;
                let x = idx.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
                let y = idx.wrapping_mul(0xd1b5_4a32_d192_ed03) ^ 0xfedc_ba98_7654_3210;
                let ram_p1 = match i % 5 {
                    0 => 0,
                    1 => 1,
                    _ => (x & ((1u64 << 20) - 1)) + 1,
                };
                words.extend_from_slice(&[
                    x,
                    y,
                    ram_p1,
                    0xdead_beef,
                    (y & BYTECODE_MASK) | ((idx & 0xff) << 56),
                ]);
            }
            Arc::new(Self {
                layout,
                num_rows,
                nonzero_prefix,
                words,
                num_reps,
            })
        }

        fn rep(&self, row: usize) -> &[u64] {
            let r = row.min(self.num_reps - 1);
            &self.words[r * 5..(r + 1) * 5]
        }
    }

    impl TraceOneHotRows for SyntheticCycleRows {
        fn num_rows(&self) -> usize {
            self.num_rows
        }
        fn nonzero_prefix_len(&self) -> usize {
            self.nonzero_prefix
        }
        fn num_columns(&self) -> usize {
            self.layout.instruction_cols + self.layout.bytecode_cols + self.layout.ram_cols
        }
        fn fill_row(&self, row: usize, selected_rows: &mut [u8]) {
            if row >= self.nonzero_prefix {
                selected_rows.fill(0);
                return;
            }
            let w = self.rep(row);
            let vals = [
                u128::from(w[0]) | (u128::from(w[1]) << 64),
                u128::from(w[4] & BYTECODE_MASK),
                u128::from(w[2].saturating_sub(1) & ((1u64 << 60) - 1)),
            ];
            let counts = [
                self.layout.instruction_cols,
                self.layout.bytecode_cols,
                self.layout.ram_cols,
            ];
            let mut off = 0;
            for (val, cnt) in vals.into_iter().zip(counts) {
                for i in 0..cnt {
                    selected_rows[off + i] = ((val >> (4 * (cnt - 1 - i))) & 0xf) as u8;
                }
                off += cnt;
            }
        }
        fn committed_digit_zero_mask(&self, row: usize) -> u64 {
            if row < self.nonzero_prefix && self.rep(row)[2] != 0 {
                ((1u64 << self.layout.ram_cols) - 1)
                    << (self.layout.instruction_cols + self.layout.bytecode_cols)
            } else {
                0
            }
        }
        fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
            Some(self.layout)
        }
        fn packed_cycle_rows(&self) -> Option<PackedCycleRowsView<'_>> {
            Some(PackedCycleRowsView {
                words: &self.words,
                stride_u64: 5,
                lookup_hi_off: 1,
                lookup_lo_off: 0,
                bytecode_off: 4,
                bytecode_mask: BYTECODE_MASK,
                ram_plus_one_off: 2,
                num_reps: self.num_reps,
                pooled_backing_ptr: None,
            })
        }
        fn fill_packed_k16_planes(
            &self,
            row_start: usize,
            lookup_hi: &mut [u64],
            lookup_lo: &mut [u64],
            bytecode: &mut [u64],
            ram: &mut [u64],
        ) {
            for i in 0..lookup_hi.len() {
                let row = row_start + i;
                if row >= self.nonzero_prefix {
                    (lookup_hi[i], lookup_lo[i], bytecode[i], ram[i]) = (0, 0, 0, 0);
                } else {
                    let w = self.rep(row);
                    lookup_hi[i] = w[1];
                    lookup_lo[i] = w[0];
                    bytecode[i] = w[4] & BYTECODE_MASK;
                    ram[i] = if w[2] != 0 {
                        ((w[2] - 1) & ((1u64 << 60) - 1)) | (1u64 << 63)
                    } else {
                        0
                    };
                }
            }
        }
    }

    fn cpu_pack_ref(
        source: &TraceOneHotColumn,
        rings: Range<usize>,
        positions_per_block: usize,
        pos_weights: &[AkitaField],
        pack_weights: &[AkitaField],
        subring_dim: usize,
    ) -> Vec<AkitaField> {
        let (num_columns, stride, nonzero_prefix) = (
            source.num_columns,
            RING_D / subring_dim,
            source.rows.nonzero_prefix_len(),
        );
        let (mut expected, mut selected) = (
            vec![AkitaField::zero(); num_columns * subring_dim],
            vec![0u8; num_columns],
        );
        for ring in rings {
            let w_pos = pos_weights[ring % positions_per_block];
            for r in 0..ROWS_PER_RING {
                let row = ring * ROWS_PER_RING + r;
                if row >= nonzero_prefix {
                    break;
                }
                source.rows.fill_row(row, &mut selected);
                let mask = source.rows.committed_digit_zero_mask(row);
                for (col, &hot) in selected.iter().enumerate() {
                    if hot != 0 || ((mask >> col) & 1) != 0 {
                        let coeff = r * ONE_HOT_K + usize::from(hot);
                        expected[col * subring_dim + coeff / stride] +=
                            w_pos * pack_weights[coeff % stride];
                    }
                }
            }
        }
        expected
    }

    #[test]
    fn tasks_shared_batched_propagates_errors_and_handles_capacity_refusal() {
        struct TestHost<'a>(Option<&'a AtomicBool>);
        impl SharedHostPacking for TestHost<'_> {
            type Worker = Vec<usize>;
            type Output = (usize, Vec<usize>);
            fn new_worker(&self) -> Self::Worker {
                Vec::new()
            }
            fn accumulate(&self, worker: &mut Self::Worker, task: usize) -> Result<(), AkitaError> {
                if let Some(gate) = self.0 {
                    while !gate.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                } else {
                    worker.push(task);
                }
                Ok(())
            }
            fn flush(
                &self,
                worker: &mut Self::Worker,
                group: usize,
            ) -> Result<Self::Output, AkitaError> {
                Ok((group, std::mem::take(worker)))
            }
        }
        let sum_host = TestHost(None);

        #[expect(
            clippy::panic,
            reason = "tests panic propagation across scoped worker lanes"
        )]
        let panicked = std::panic::catch_unwind(|| {
            drop(tasks_shared_batched(
                8,
                |_| 0,
                || -> Result<Lane, AkitaError> { panic!("injected packing lane panic") },
                |_lane, tasks| Ok((0, tasks.collect())),
                &sum_host,
            ));
        });
        assert!(panicked.is_err());

        let init_failed = tasks_shared_batched(
            8,
            |_| 0,
            || Err(AkitaError::InvalidSetup("injected init failure".into())),
            |_lane, tasks| Ok((0, tasks.collect())),
            &sum_host,
        );
        assert!(matches!(init_failed, Err(AkitaError::InvalidSetup(_))));

        let device_entered = AtomicBool::new(false);
        let dispatch_failed = tasks_shared_batched(
            64,
            |task| task / 16,
            || {
                let res = Lane::new(1, 1);
                if res.as_ref().is_err() || res.as_ref().is_ok_and(|l| l.inner.is_none()) {
                    device_entered.store(true, Ordering::Release);
                }
                res
            },
            |_lane, _tasks| {
                device_entered.store(true, Ordering::Release);
                Err(AkitaError::Internal("injected dispatch failure".into()))
            },
            &TestHost(Some(&device_entered)),
        );
        assert!(matches!(dispatch_failed, Err(AkitaError::Internal(_))));

        let (num_tasks, parts_per_group) = (256usize, 64usize);
        let lane_counter = AtomicUsize::new(0);
        let outputs = tasks_shared_batched(
            num_tasks,
            |task| task / parts_per_group,
            || {
                if lane_counter
                    .fetch_add(1, Ordering::Relaxed)
                    .is_multiple_of(2)
                {
                    Ok(Lane { inner: None })
                } else {
                    Lane::new(1, 1)
                }
            },
            |_lane, tasks| Ok((tasks.start / parts_per_group, tasks.collect())),
            &sum_host,
        )
        .unwrap();
        let mut seen = vec![0usize; num_tasks];
        for (grp, tasks) in outputs {
            for task in tasks {
                assert_eq!(task / parts_per_group, grp);
                seen[task] += 1;
            }
        }
        assert!(seen.iter().all(|&count| count == 1));
    }

    #[test]
    fn compact_lane_and_deferred_host_match_cpu() {
        let layout = PackedK16Layout {
            instruction_cols: 32,
            bytecode_cols: 4,
            ram_cols: 5,
        };
        let (num_columns, nonzero_prefix) = (41usize, 70_003usize);
        let rows = SyntheticCycleRows::build(layout, 1 << 17, nonzero_prefix, 50_017);
        let cols = TraceOneHotColumn::new(ONE_HOT_K, RING_D, rows).unwrap();
        let source = &cols[0];
        let cycle_rows = source.rows.packed_cycle_rows().unwrap();
        let p_minus_1 = AkitaField::zero() - AkitaField::one();

        for &(positions_per_block, subring_dim) in &[(2048usize, 64usize), (512, 1)] {
            let stride = RING_D / subring_dim;
            let pos_weights: Vec<_> = (0..positions_per_block)
                .map(|p| {
                    if p % 13 == 0 {
                        p_minus_1
                    } else {
                        AkitaField::from_u128_reduced(
                            (p as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                | ((p as u128 + 7) << 64),
                        )
                    }
                })
                .collect();
            let pack_weights: Vec<_> = (0..stride)
                .map(|j| {
                    if j == 0 {
                        p_minus_1
                    } else {
                        AkitaField::from_u64(j as u64 * 977 + 13)
                    }
                })
                .collect();
            let rings = positions_per_block..(2 * positions_per_block);
            let expected = cpu_pack_ref(
                source,
                rings.clone(),
                positions_per_block,
                &pos_weights,
                &pack_weights,
                subring_dim,
            );
            let device_weights = PositionWeights::new(&pos_weights).unwrap().unwrap();
            let mut lane = Lane::new(positions_per_block, num_columns).unwrap();
            let got_gpu = lane
                .pack_into(
                    source,
                    rings.clone(),
                    rings.start % positions_per_block,
                    &device_weights,
                    &pack_weights,
                    subring_dim,
                )
                .unwrap();
            lane.recycle();
            assert_eq!(got_gpu, expected);
            let got_cpu = pack_cycle_rows_deferred::<RING_D, AkitaField>(
                &DeferredCycleRowsInput {
                    cycle_rows,
                    layout,
                    nonzero_rows: nonzero_prefix,
                    positions_per_block,
                    base_pos_weights: &pos_weights,
                },
                rings,
                num_columns,
                &pack_weights,
                subring_dim,
            )
            .unwrap();
            assert_eq!(got_cpu, expected);
        }
    }

    #[test]
    fn spare_lane_reuses_dirty_buffers_and_rejects_non_compact() {
        struct NonCompactRows;
        impl TraceOneHotRows for NonCompactRows {
            fn num_rows(&self) -> usize {
                ROWS_PER_RING
            }
            fn num_columns(&self) -> usize {
                4
            }
            fn fill_row(&self, _row: usize, selected_rows: &mut [u8]) {
                selected_rows.fill(1);
            }
        }

        let make_weights = |n: usize, mul: u64| -> Vec<AkitaField> {
            (0..n)
                .map(|i| AkitaField::from_u64((i as u64).wrapping_mul(mul) + 7))
                .collect()
        };
        let subring_dim = 64usize;
        let pack_weights = make_weights(RING_D / subring_dim, 131);
        let mut pool = Vec::new();
        let mut initial = Lane::new(1024, 42).unwrap().inner.unwrap();
        let (hot_ptr, out_ptr) = (
            initial.hot.read().unwrap().as_ptr(),
            initial.out.read().unwrap().as_ptr(),
        );
        assert!(ActiveLane::recycle_into_pool(&mut pool, initial, 1).is_none());

        for &(positions, bc, ram, prefix_rings, seed) in &[
            (1024usize, 4usize, 6usize, 1024usize, 1u64),
            (512, 8, 10, 123, 11),
            (512, 2, 2, 0, 0),
        ] {
            let num_columns = 32 + bc + ram;
            let mut active = ActiveLane::take_from_pool(
                &mut pool,
                positions,
                num_columns,
                positions * ROWS_PER_RING * COMPACT_BYTES_PER_ROW,
                positions.div_ceil(SEGMENT_POSITIONS) * num_columns * RING_D,
            )
            .unwrap();
            assert_eq!(
                (
                    active.hot.read().unwrap().as_ptr(),
                    active.out.read().unwrap().as_ptr()
                ),
                (hot_ptr, out_ptr)
            );
            let mut lane = Lane {
                inner: Some(active),
            };
            let layout = PackedK16Layout {
                instruction_cols: 32,
                bytecode_cols: bc,
                ram_cols: ram,
            };
            let rows: Arc<dyn TraceOneHotRows> = Arc::new(PackedTestRows::new_seeded(
                layout,
                positions * ROWS_PER_RING,
                prefix_rings * ROWS_PER_RING,
                seed + 1,
            ));
            let cols = TraceOneHotColumn::new(ONE_HOT_K, RING_D, rows).unwrap();
            let pos_w = make_weights(positions, 53 + seed);
            let dev_w = PositionWeights::new(&pos_w).unwrap().unwrap();
            let got = lane
                .pack_into(
                    &cols[0],
                    0..positions,
                    0,
                    &dev_w,
                    &pack_weights,
                    subring_dim,
                )
                .unwrap();
            assert_eq!(
                got,
                cpu_pack_ref(
                    &cols[0],
                    0..positions,
                    positions,
                    &pos_w,
                    &pack_weights,
                    subring_dim
                )
            );
            assert!(ActiveLane::recycle_into_pool(&mut pool, lane.inner.unwrap(), 1).is_none());
        }
        let mut lane_big = Lane::new(pool[0].positions.max(1024) * 2, 36)
            .unwrap()
            .inner
            .unwrap();
        let big_hot_ptr = lane_big.hot.read().unwrap().as_ptr();
        let mut evicted = ActiveLane::recycle_into_pool(&mut pool, lane_big, 1).unwrap();
        assert_eq!(
            (
                evicted.hot.read().unwrap().as_ptr(),
                pool[0].hot.read().unwrap().as_ptr()
            ),
            (hot_ptr, big_hot_ptr)
        );

        let nc = TraceOneHotColumn::new(ONE_HOT_K, RING_D, Arc::new(NonCompactRows)).unwrap();
        assert!(!supports(&nc[0], RING_D));
        let dev_w = PositionWeights::new(&make_weights(1, 1)).unwrap().unwrap();
        let mut small = Lane::new(1, 4).unwrap();
        assert!(matches!(
            small.pack_into(&nc[0], 0..1, 0, &dev_w, &pack_weights, subring_dim),
            Err(AkitaError::InvalidInput(_))
        ));
    }
}
