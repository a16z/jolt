use std::{
    fmt,
    ops::Range,
    sync::{Arc, Mutex, Weak},
    thread::Builder,
};

use akita_error::{checked, AkitaError};
use akita_metal::onehot::{DeviceK16Sources, DeviceK256Sources, OneHotCommitShape, OneHotSources};
use akita_metal::onehot_fold::{OneHotFoldChallenge, OneHotFoldShape, OneHotFoldWorkspace};
use akita_metal::onehot_native::{DeviceNativeK16Sources, NativeK16Column, NativeK16Mode};
use akita_metal::onehot_ntt::{DeviceOneHotNttKey, OneHotNttWorkspace, SharedKeyNttWorkspace};
use akita_metal::onehot_packing::{OneHotPackingShape, OneHotPackingWorkspace};
use akita_metal::onehot_panel::{self, OneHotPanelWorkspace, RawDeviceOneHotPanelKey};
use akita_metal::{AkitaMetal, AkitaMetalError};
use akita_pcs::custom_source::{CommitInnerPlan, PackedDigitCommitKernel};
use akita_types::{AkitaExpandedSetup, RingVec};
use jolt_akita::{
    AkitaField, AkitaOneHotFamily, DenseCommitKernel, TraceOneHotComputeKernel,
    TraceOneHotFoldPlan, TraceOneHotPackingPlan, TraceOneHotRows,
};
use jolt_field::Zero;
use jolt_metal::runtime::DeviceBuffer;

mod dense;
mod timestamps;
mod windows;
use dense::{DenseCompute, PackedCompute};
use timestamps::CommitSampling;
use windows::WindowStream;

// Target logical window size. Source initialization uses bounded worker scratch.
const STAGING_BYTES: usize = 1 << 28;
// At most 1/16 of the device's recommended working set, capped at 8 GiB.
// This limits proof-lived selectors separately from transient packing buffers.
const MAX_RETAINED_SOURCE_BYTES: u64 = 8 << 30;

/// Trace arithmetic attached to an exact commitment setup owner. The Akita
/// CPU backend retains the source and opening handles.
pub struct MetalTraceCompute {
    shared: Arc<MetalTraceSetup>,
    source: Option<ProofTraceSources>,
}

struct MetalTraceSetup {
    expanded: Arc<AkitaExpandedSetup<AkitaField>>,
    metal: AkitaMetal,
    family: AkitaOneHotFamily,
    key: Mutex<Option<PreparedTraceKey>>,
}

struct ProofTraceSources {
    owner: Weak<dyn TraceOneHotRows>,
    retained_bytes: Option<usize>,
    retention_limit: usize,
    windows: Mutex<Option<RetainedWindows>>,
}

enum TraceSources {
    K16(DeviceK16Sources),
    NativeK16(DeviceNativeK16Sources),
    K256(DeviceK256Sources),
}

impl TraceSources {
    fn view(&self) -> OneHotSources<'_> {
        match self {
            Self::K16(source) => source.into(),
            Self::NativeK16(source) => source.into(),
            Self::K256(source) => source.into(),
        }
    }
}

enum PreparedKey {
    Ntt(DeviceOneHotNttKey),
    Raw(DeviceBuffer<AkitaField>),
}

/// Ring degree of the K16 family's trace commitment.
const K16_DEGREE: usize = 512;
/// Coefficients of the key prepared with the setup: the 2^16 positions of
/// the largest K16 trace commitment, a gigabyte once transformed.
const SETUP_KEY_COEFFICIENTS: usize = K16_DEGREE << 16;

struct PreparedTraceKey {
    len: usize,
    degree: usize,
    key: PreparedKey,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SourceGeometry {
    k: usize,
    degree: usize,
    positions: usize,
    blocks: usize,
}

impl SourceGeometry {
    fn rows_per_block(self) -> Result<usize, AkitaError> {
        checked::product([self.positions, self.degree])
            .and_then(|fields| checked::exact_div(fields, self.k))
            .filter(|rows| *rows > 0)
            .ok_or_else(|| compute_error("source block rows overflow or are fractional"))
    }
}

struct RetainedWindows {
    geometry: SourceGeometry,
    windows: Vec<(usize, TraceSources)>,
}

impl ProofTraceSources {
    fn new(rows: &Arc<dyn TraceOneHotRows>, k: usize, limit: usize) -> Result<Self, AkitaError> {
        let prefix = rows.nonzero_prefix_len();
        let columns = rows.num_columns();
        let native = k == 16 && rows.compact_k16_source().is_some();
        let bytes = if native {
            // Per-window descriptors are charged once geometry is known.
            checked::product([prefix, size_of::<[u64; 4]>()])
        } else {
            checked::product([prefix, columns]).and_then(|hot| {
                let metadata = if k == 256 {
                    checked::product([prefix, size_of::<u64>()])
                } else {
                    checked::product([prefix.div_ceil(32), columns])
                };
                metadata.and_then(|metadata| checked::sum([hot, metadata]))
            })
        }
        .ok_or_else(|| compute_error("retained selector size overflows"))?;
        let retained_bytes = (bytes <= limit).then_some(bytes);
        tracing::info!(
            bytes,
            limit,
            retain = retained_bytes.is_some(),
            "Metal trace source retention"
        );
        Ok(Self {
            owner: Arc::downgrade(rows),
            retained_bytes,
            retention_limit: limit,
            windows: Mutex::new(None),
        })
    }

    fn check_owner(&self, rows: &dyn TraceOneHotRows) -> Result<(), AkitaError> {
        let owner = self
            .owner
            .upgrade()
            .ok_or_else(|| compute_error("trace source owner expired"))?;
        if !std::ptr::eq(owner.as_ref(), rows) {
            return Err(compute_error(
                "trace compute kernel belongs to another source",
            ));
        }
        Ok(())
    }
}

impl fmt::Debug for MetalTraceCompute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTraceCompute").finish_non_exhaustive()
    }
}

impl MetalTraceCompute {
    pub fn new(
        expanded: Arc<AkitaExpandedSetup<AkitaField>>,
        family: AkitaOneHotFamily,
    ) -> Result<Self, AkitaError> {
        let metal = AkitaMetal::new().map_err(compute_error)?;
        let key = Self::setup_key(&metal, &expanded, family)?;
        Ok(Self {
            shared: Arc::new(MetalTraceSetup {
                expanded,
                family,
                metal,
                key: Mutex::new(key),
            }),
            source: None,
        })
    }

    /// The K16 family's device key over the setup's leading rings. It
    /// depends on the setup alone and a commitment views any prefix of it,
    /// so it is transformed here and not in front of a proof's first
    /// commitment window. A commitment that needs more rings prepares its
    /// own.
    fn setup_key(
        metal: &AkitaMetal,
        expanded: &AkitaExpandedSetup<AkitaField>,
        family: AkitaOneHotFamily,
    ) -> Result<Option<PreparedTraceKey>, AkitaError> {
        if !matches!(family, AkitaOneHotFamily::K16) {
            return Ok(None);
        }
        let matrix = expanded.shared_matrix().as_field_slice();
        let len = (matrix.len() / K16_DEGREE * K16_DEGREE).min(SETUP_KEY_COEFFICIENTS);
        let Some(coefficients) = matrix.get(..len).filter(|key| !key.is_empty()) else {
            return Ok(None);
        };
        let _span = tracing::info_span!("metal_trace_setup_key", coefficients = len).entered();
        Ok(Some(PreparedTraceKey {
            len,
            degree: K16_DEGREE,
            key: PreparedKey::Ntt(
                DeviceOneHotNttKey::new(metal, coefficients).map_err(compute_error)?,
            ),
        }))
    }

    fn supports(&self, k: usize, degree: usize) -> bool {
        k == self.shared.family.k()
            && matches!(
                (self.shared.family, degree),
                (AkitaOneHotFamily::K16, 512)
                    | (AkitaOneHotFamily::K256, 256 | 512)
                    | (AkitaOneHotFamily::K256SmallRing, 128)
            )
    }

    fn pack_rows(
        &self,
        rows: &dyn TraceOneHotRows,
        first_row: usize,
        window_rows: usize,
    ) -> Result<TraceSources, AkitaError> {
        let columns = rows.num_columns();
        let stored_rows = rows
            .nonzero_prefix_len()
            .saturating_sub(first_row)
            .min(window_rows);
        if self.shared.family.k() == 16 {
            if let Some(compact) = rows.compact_k16_source() {
                let groups = compact.column_groups();
                if groups[0] > 32
                    || groups[1] > 14
                    || groups[2] > 16
                    || checked::sum(groups) != Some(columns)
                {
                    return Err(compute_error(
                        "packed trace column groups disagree with source",
                    ));
                }
                let mut descriptors = Vec::with_capacity(columns);
                for (group, count) in groups.into_iter().enumerate() {
                    for column in 0..count {
                        let (word, shift, mode) = match group {
                            0 => {
                                let bit = (count - 1 - column) * 4;
                                (bit / 64, bit % 64, NativeK16Mode::Raw64)
                            }
                            1 => (2, (count - 1 - column) * 4, NativeK16Mode::Low56),
                            _ => (
                                3,
                                (count - 1 - column) * 4,
                                NativeK16Mode::OptionalPlusOne64,
                            ),
                        };
                        descriptors.push(
                            NativeK16Column::new(word as u32, shift as u32, mode)
                                .map_err(compute_error)?,
                        );
                    }
                }
                return DeviceNativeK16Sources::from_row_major_producer(
                    &self.shared.metal,
                    &descriptors,
                    stored_rows,
                    window_rows,
                    |offset, destination| {
                        let first = checked::sum([first_row, offset]).ok_or_else(|| {
                            AkitaMetalError::Shape("packed trace offset overflows".into())
                        })?;
                        compact
                            .fill_rows(first, destination)
                            .map_err(|error| AkitaMetalError::Shape(error.to_string()))
                    },
                )
                .map(TraceSources::NativeK16)
                .map_err(compute_error);
            }
        }
        let fill = |offset, selected: &mut [u8], masks: &mut [u64]| {
            let row = checked::sum([first_row, offset])
                .ok_or_else(|| AkitaMetalError::Shape("trace row offset overflows".into()))?;
            rows.fill_rows_with_masks(row, selected, masks);
            Ok(())
        };
        match self.shared.family.k() {
            16 => DeviceK16Sources::from_row_major_producer(
                &self.shared.metal,
                columns,
                stored_rows,
                window_rows,
                fill,
            )
            .map(TraceSources::K16),
            256 => DeviceK256Sources::from_row_major_producer(
                &self.shared.metal,
                columns,
                stored_rows,
                window_rows,
                fill,
            )
            .map(TraceSources::K256),
            _ => return Err(compute_error("unsupported setup one-hot family")),
        }
        .map_err(compute_error)
    }
}

impl TraceOneHotComputeKernel for MetalTraceCompute {
    fn dense_commit_kernel(self: Arc<Self>) -> Option<Arc<dyn DenseCommitKernel>> {
        Some(Arc::new(DenseCompute {
            shared: Arc::clone(&self.shared),
        }))
    }

    fn packed_digit_commit_kernel(
        self: Arc<Self>,
    ) -> Option<Arc<dyn PackedDigitCommitKernel<AkitaField>>> {
        Some(Arc::new(PackedCompute {
            shared: Arc::clone(&self.shared),
        }))
    }

    fn bind_source(
        self: Arc<Self>,
        rows: Arc<dyn TraceOneHotRows>,
    ) -> Result<Arc<dyn TraceOneHotComputeKernel>, AkitaError> {
        let device_limit = self
            .shared
            .metal
            .device()
            .limits()
            .recommended_max_working_set_size
            / 16;
        let limit =
            usize::try_from(MAX_RETAINED_SOURCE_BYTES.min(device_limit)).unwrap_or(usize::MAX);
        Ok(Arc::new(Self {
            source: Some(ProofTraceSources::new(
                &rows,
                self.shared.family.k(),
                limit,
            )?),
            shared: Arc::clone(&self.shared),
        }))
    }

    fn coefficient_packing(
        &self,
        rows: &dyn TraceOneHotRows,
        one_hot_k: usize,
        plan: TraceOneHotPackingPlan<'_>,
    ) -> Result<Option<Vec<Vec<AkitaField>>>, AkitaError> {
        let Some(source) = &self.source else {
            return Ok(None);
        };
        source.check_owner(rows)?;
        let shape = OneHotPackingShape {
            one_hot_k,
            ring_dimension: plan.ring_dimension(),
            num_positions: plan.num_positions(),
            blocks_per_column: plan.blocks_per_column(),
            num_columns: rows.num_columns(),
            subring_dimension: plan.subring_dimension(),
        };
        if !self.supports(one_hot_k, plan.ring_dimension())
            || !shape.is_supported()
            || plan.segment_rings() < plan.num_positions()
            || !plan.segment_rings().is_multiple_of(plan.num_positions())
        {
            return Ok(None);
        }
        let geometry = SourceGeometry {
            k: one_hot_k,
            degree: plan.ring_dimension(),
            positions: plan.num_positions(),
            blocks: plan.blocks_per_column(),
        };
        let cache = source
            .windows
            .lock()
            .map_err(|_| compute_error("source cache lock poisoned"))?;
        let Some(retained) = cache.as_ref().filter(|cache| cache.geometry == geometry) else {
            return Ok(None);
        };
        let _span = tracing::info_span!(
            "metal_trace_coefficient_packing",
            resident_windows = retained.windows.len(),
            one_hot_k,
            ring_dimension = plan.ring_dimension(),
            positions = plan.num_positions(),
            blocks = plan.blocks_per_column()
        )
        .entered();
        let mut workspace = OneHotPackingWorkspace::new(
            &self.shared.metal,
            shape,
            plan.position_weights(),
            plan.packing_weights(),
        )
        .map_err(compute_error)?;
        // Borrow, rather than consume, the exact proof-owned selectors. The
        // root-fold challenge arrives later and still needs these same windows.
        for (first_block, sources) in &retained.windows {
            let dispatch = tracing::info_span!(
                "metal_trace_packing_dispatch",
                gpu_s = tracing::field::Empty
            );
            let _dispatch = dispatch.enter();
            let gpu_time = workspace
                .accumulate(sources.view(), *first_block)
                .map_err(compute_error)?;
            let _ = dispatch.record("gpu_s", gpu_time.as_secs_f64());
        }
        let per_column = checked::product([plan.blocks_per_column(), plan.subring_dimension()])
            .ok_or_else(|| compute_error("packing output column width overflows"))?;
        let output = workspace.read().map_err(compute_error)?;
        Ok(Some(
            output
                .chunks_exact(per_column)
                .map(<[AkitaField]>::to_vec)
                .collect(),
        ))
    }

    fn host_fold_blocks(
        &self,
        rows: &dyn TraceOneHotRows,
        one_hot_k: usize,
        plan: TraceOneHotFoldPlan<'_>,
    ) -> Range<usize> {
        let none = 0..0;
        if !self.supports(one_hot_k, plan.ring_dimension())
            || plan.segment_rings() < plan.num_positions()
            || !plan.segment_rings().is_multiple_of(plan.num_positions())
        {
            return none;
        }
        let geometry = SourceGeometry {
            k: one_hot_k,
            degree: plan.ring_dimension(),
            positions: plan.num_positions(),
            blocks: plan.blocks_per_column(),
        };
        let Ok(rows_per_block) = geometry.rows_per_block() else {
            return none;
        };
        let Ok(blocks_per_window) = staging_blocks(
            rows_per_block,
            rows.num_columns(),
            self.shared.family.k() == 16 && rows.compact_k16_source().is_some(),
        ) else {
            return none;
        };
        let active_blocks = rows.nonzero_prefix_len().div_ceil(rows_per_block);
        let windows = active_blocks.div_ceil(blocks_per_window);
        let host_windows = host_fold_windows(windows);
        if host_windows == 0 || host_windows >= windows {
            return none;
        }
        (windows - host_windows) * blocks_per_window..active_blocks
    }

    fn decompose_fold(
        &self,
        rows: &dyn TraceOneHotRows,
        one_hot_k: usize,
        plan: TraceOneHotFoldPlan<'_>,
    ) -> Result<Option<Vec<i32>>, AkitaError> {
        if let Some(source) = &self.source {
            source.check_owner(rows)?;
        }
        if !self.supports(one_hot_k, plan.ring_dimension())
            || plan.segment_rings() < plan.num_positions()
            || !plan.segment_rings().is_multiple_of(plan.num_positions())
        {
            return Ok(None);
        }
        let columns = rows.num_columns();
        let prefix = rows.nonzero_prefix_len();
        if !(1..=64).contains(&columns) || prefix > rows.num_rows() {
            return Err(compute_error("invalid trace row extent"));
        }
        if plan.challenges().len() >= 1 << 26 {
            return Ok(None);
        }
        // A fixed output coefficient receives each challenge term at most
        // once: the one-hot source exponents within a ring are distinct.
        for range in plan.chunk_ranges() {
            let mut bound = 0u64;
            for column in plan.challenges().chunks_exact(plan.blocks_per_column()) {
                let challenges = column
                    .get(range.clone())
                    .ok_or_else(|| compute_error("validated fold range exceeds column"))?;
                for challenge in challenges {
                    bound += challenge
                        .coeffs
                        .iter()
                        .map(|coefficient| u64::from(coefficient.unsigned_abs()))
                        .sum::<u64>();
                }
            }
            if bound > i32::MAX as u64 {
                return Ok(None);
            }
        }
        let _span = tracing::info_span!(
            "metal_trace_decompose_fold",
            one_hot_k,
            ring_dimension = plan.ring_dimension(),
            positions = plan.num_positions(),
            blocks = plan.blocks_per_column()
        )
        .entered();
        let challenges: Vec<_> = plan
            .challenges()
            .iter()
            .map(|challenge| OneHotFoldChallenge {
                positions: &challenge.positions,
                coefficients: &challenge.coeffs,
            })
            .collect();
        let shape = OneHotFoldShape {
            one_hot_k,
            ring_dimension: plan.ring_dimension(),
            num_positions: plan.num_positions(),
            blocks_per_column: plan.blocks_per_column(),
            num_columns: columns,
        };
        let geometry = SourceGeometry {
            k: one_hot_k,
            degree: plan.ring_dimension(),
            positions: plan.num_positions(),
            blocks: plan.blocks_per_column(),
        };
        let rows_per_block = geometry.rows_per_block()?;
        let retained = self
            .source
            .as_ref()
            .map(|source| {
                source
                    .windows
                    .lock()
                    .map(|mut cache| cache.take())
                    .map_err(|_| compute_error("source cache lock poisoned"))
            })
            .transpose()?
            .flatten()
            .filter(|cache| cache.geometry == geometry);
        let blocks_per_window = staging_blocks(
            rows_per_block,
            columns,
            self.shared.family.k() == 16 && rows.compact_k16_source().is_some(),
        )?;
        // The caller folds the blocks from `device_blocks` on; a window holds
        // blocks of one side only.
        let device_blocks = plan.device_blocks();
        let active_blocks = prefix.div_ceil(rows_per_block).min(device_blocks);
        if device_blocks < plan.blocks_per_column()
            && !device_blocks.is_multiple_of(blocks_per_window)
        {
            return Err(compute_error("fold split is inside a source window"));
        }
        let mut workspace =
            OneHotFoldWorkspace::new(&self.shared.metal, shape, &challenges, plan.chunk_ranges())
                .map_err(compute_error)?;
        let mut accumulate = |sources: &TraceSources, first_block| {
            let dispatch =
                tracing::info_span!("metal_trace_fold_dispatch", gpu_s = tracing::field::Empty);
            let _dispatch = dispatch.enter();
            let gpu_time = workspace
                .accumulate(sources.view(), first_block)
                .map_err(compute_error)?;
            let _ = dispatch.record("gpu_s", gpu_time.as_secs_f64());
            Ok::<_, AkitaError>(())
        };
        if let Some(retained) = retained {
            tracing::info!(
                resident_windows = retained.windows.len(),
                "Metal trace fold reuse"
            );
            // Each window drops after its completed dispatch. The setup never
            // owns these buffers; an unopened source also releases them on drop.
            for (first_block, sources) in retained.windows {
                if first_block < device_blocks {
                    accumulate(&sources, first_block)?;
                }
            }
        } else {
            for first_block in (0..active_blocks).step_by(blocks_per_window) {
                let blocks = blocks_per_window.min(active_blocks - first_block);
                let first_row = first_block * rows_per_block;
                let window_rows = (blocks * rows_per_block).min(rows.num_rows() - first_row);
                let pack = tracing::info_span!("metal_trace_fold_pack").entered();
                let sources = self.pack_rows(rows, first_row, window_rows)?;
                drop(pack);
                accumulate(&sources, first_block)?;
            }
        }
        workspace.read().map(Some).map_err(compute_error)
    }

    fn commit(
        &self,
        expanded: &AkitaExpandedSetup<AkitaField>,
        rows: &dyn TraceOneHotRows,
        one_hot_k: usize,
        plan: CommitInnerPlan,
    ) -> Result<Option<Vec<RingVec<AkitaField>>>, AkitaError> {
        if let Some(source) = &self.source {
            source.check_owner(rows)?;
        }
        // Retained sources may be imported by another backend. Only this
        // owner may use the cached key; all other owners use their CPU path.
        if !std::ptr::eq(expanded, self.shared.expanded.as_ref())
            || !self.supports(one_hot_k, plan.ring_dimension)
        {
            return Ok(None);
        }
        let sampling = CommitSampling::from_env(one_hot_k)?;
        let _span = tracing::info_span!(
            "metal_trace_commitment",
            columns = rows.num_columns(),
            one_hot_k,
            ring_dimension = plan.ring_dimension,
            logical_rows = rows.num_rows(),
            prefix_rows = rows.nonzero_prefix_len(),
            positions = plan.num_positions_per_block,
            blocks = plan.num_live_blocks,
            n_a = plan.n_a,
            digits = plan.num_digits_inner,
        )
        .entered();
        let columns = rows.num_columns();
        let logical_rows = rows.num_rows();
        let prefix = rows.nonzero_prefix_len();
        if !(1..=64).contains(&columns)
            || prefix > logical_rows
            || checked::product([logical_rows, one_hot_k])
                .is_none_or(|fields| !fields.is_multiple_of(plan.ring_dimension))
            || !plan.num_positions_per_block.is_power_of_two()
            || plan.n_a == 0
            || plan.num_digits_inner == 0
        {
            return Err(AkitaError::InvalidInput(
                "invalid Metal trace commitment geometry".into(),
            ));
        }
        let geometry = SourceGeometry {
            k: one_hot_k,
            degree: plan.ring_dimension,
            positions: plan.num_positions_per_block,
            blocks: plan.num_live_blocks,
        };
        let rows_per_block = geometry.rows_per_block()?;
        if logical_rows.div_ceil(rows_per_block) != plan.num_live_blocks {
            return Err(AkitaError::InvalidInput(
                "trace commitment live-block extent disagrees with its columns".into(),
            ));
        }
        let active_a_cols = checked::product([plan.num_positions_per_block, plan.num_digits_inner])
            .ok_or_else(|| AkitaError::InvalidSetup("active A width overflows".into()))?;
        let key_len = checked::product([plan.n_a, active_a_cols, plan.ring_dimension])
            .ok_or_else(|| AkitaError::InvalidSetup("active A prefix overflows".into()))?;
        let key_coefficients = expanded
            .shared_matrix()
            .as_field_slice()
            .get(..key_len)
            .ok_or_else(|| AkitaError::InvalidSetup("active A prefix exceeds setup".into()))?;
        let shape = OneHotCommitShape {
            n_a: plan.n_a,
            active_a_cols,
            num_digits_inner: plan.num_digits_inner,
        };
        let block_coefficients = checked::product([plan.n_a, plan.ring_dimension])
            .ok_or_else(|| AkitaError::InvalidInput("commitment block size overflows".into()))?;
        let output_len = checked::product([plan.num_live_blocks, block_coefficients])
            .ok_or_else(|| AkitaError::InvalidInput("commitment output size overflows".into()))?;
        let mut output = vec![vec![AkitaField::zero(); output_len]; columns];
        let mut retained_cache = self
            .source
            .as_ref()
            .map(|source| {
                source
                    .windows
                    .lock()
                    .map_err(|_| compute_error("source cache lock poisoned"))
            })
            .transpose()?;
        if let Some(cache) = &mut retained_cache {
            **cache = None;
        }
        let blocks_per_window = staging_blocks(
            rows_per_block,
            columns,
            self.shared.family.k() == 16 && rows.compact_k16_source().is_some(),
        )?;
        let active_blocks = prefix.div_ceil(rows_per_block);
        let descriptor_bytes = if one_hot_k == 16 && rows.compact_k16_source().is_some() {
            checked::product([
                active_blocks.div_ceil(blocks_per_window),
                columns,
                size_of::<[u32; 2]>(),
            ])
            .ok_or_else(|| compute_error("retained descriptor size overflows"))?
        } else {
            0
        };
        let mut retained = self
            .source
            .as_ref()
            .and_then(|source| {
                source
                    .retained_bytes
                    .and_then(|bytes| checked::sum([bytes, descriptor_bytes]))
                    .filter(|&bytes| bytes <= source.retention_limit)
            })
            .map(|_| RetainedWindows {
                geometry,
                windows: Vec::new(),
            });
        let mut cached = self
            .shared
            .key
            .lock()
            .map_err(|_| compute_error("key cache lock poisoned"))?;
        if one_hot_k == 256 && !onehot_panel::supports_shape(plan.ring_dimension, shape) {
            return Ok(None);
        }
        // A transformed key serves every prefix of itself.
        let stale = cached.as_ref().is_none_or(|cached| {
            cached.degree != plan.ring_dimension
                || match cached.key {
                    PreparedKey::Ntt(_) => cached.len < key_len,
                    PreparedKey::Raw(_) => cached.len != key_len,
                }
        });
        let prepare_key = || {
            let _prepare = tracing::info_span!("metal_trace_commit_prepare_key").entered();
            let key = if one_hot_k == 16 {
                PreparedKey::Ntt(
                    DeviceOneHotNttKey::new(&self.shared.metal, key_coefficients)
                        .map_err(compute_error)?,
                )
            } else {
                PreparedKey::Raw(
                    DeviceBuffer::from_slice(self.shared.metal.device(), key_coefficients)
                        .map_err(compute_error)?,
                )
            };
            Ok::<_, AkitaError>(PreparedTraceKey {
                len: key_len,
                degree: plan.ring_dimension,
                key,
            })
        };
        let mut workspace = OneHotNttWorkspace::new(&self.shared.metal);
        let mut shared_workspace = SharedKeyNttWorkspace::new(&self.shared.metal);
        let mut panel_workspace = OneHotPanelWorkspace::new(&self.shared.metal);
        let windows = (0..active_blocks)
            .step_by(blocks_per_window)
            .map(|first_block| {
                let blocks = blocks_per_window.min(active_blocks - first_block);
                let first_row = first_block * rows_per_block;
                let window_rows = (blocks * rows_per_block).min(logical_rows - first_row);
                let _pack = tracing::info_span!("metal_trace_commit_pack").entered();
                self.pack_rows(rows, first_row, window_rows)
                    .map(|sources| (first_block, blocks, sources))
            });
        let pipelined = std::env::var("JOLT_METAL_COMMIT_PIPELINE").as_deref() != Ok("0")
            && active_blocks > blocks_per_window;
        let parent = tracing::Span::current();
        let completed = std::thread::scope(|scope| {
            // The key uploads on a thread of its own while the first window is
            // packed; the first dispatch collects it.
            let mut preparing = stale
                .then(|| {
                    Builder::new()
                        .name("jolt-commit-key".into())
                        .spawn_scoped(scope, move || parent.in_scope(prepare_key))
                        .map_err(|error| {
                            compute_error(format!("key preparation could not start: {error}"))
                        })
                })
                .transpose()?;
            WindowStream::new(windows).visit(pipelined, |(first_block, blocks, sources)| {
                if let Some(preparing) = preparing.take() {
                    *cached = Some(
                        preparing
                            .join()
                            .map_err(|_| compute_error("key preparation panicked"))??,
                    );
                }
                let key = &cached
                    .as_ref()
                    .ok_or_else(|| compute_error("missing prepared key"))?
                    .key;
                let dispatch = tracing::info_span!(
                    "metal_trace_commit_dispatch",
                    first_block,
                    one_hot_k,
                    ring_dimension = plan.ring_dimension,
                    positions = plan.num_positions_per_block,
                    columns,
                    window_blocks = blocks,
                    algorithm = tracing::field::Empty,
                    panel_tasks_per_group = tracing::field::Empty,
                    gpu_s = tracing::field::Empty
                );
                let _dispatch = dispatch.enter();
                let (result, gpu_time, algorithm) = match (key, &sources) {
                    (
                        PreparedKey::Ntt(key),
                        source @ (TraceSources::K16(_) | TraceSources::NativeK16(_)),
                    ) => {
                        if let Some((result, timings)) = shared_workspace
                            .try_commit(key, source.view(), shape, sampling.mode())
                            .map_err(compute_error)?
                        {
                            sampling.report(first_block, blocks, &timings)?;
                            let algorithm = if matches!(source, TraceSources::NativeK16(_)) {
                                "shared_key_native"
                            } else {
                                "shared_key"
                            };
                            (result, timings.gpu_time, algorithm)
                        } else {
                            if sampling.mode().is_some() {
                                return Err(compute_error(
                                    "requested K16 sampling requires shared-key admission",
                                ));
                            }
                            let TraceSources::K16(byte_sources) = source else {
                                return Ok(false);
                            };
                            let (result, gpu_time) = workspace
                                .commit(key, byte_sources, shape)
                                .map_err(compute_error)?;
                            (result, gpu_time, "fused_ntt")
                        }
                    }
                    (PreparedKey::Raw(key), TraceSources::K256(sources)) => {
                        let key = RawDeviceOneHotPanelKey::new(key, plan.ring_dimension)
                            .map_err(compute_error)?;
                        let Some((result, gpu_time)) = panel_workspace
                            .try_commit(&key, sources, shape)
                            .map_err(compute_error)?
                        else {
                            return Ok(false);
                        };
                        (result, gpu_time, "k256_radix26_panel")
                    }
                    _ => return Err(compute_error("prepared key and source family disagree")),
                };
                let _ = dispatch.record("algorithm", algorithm);
                let _ = dispatch.record("gpu_s", gpu_time.as_secs_f64());
                let result = result.read().map_err(compute_error)?;
                let per_column = blocks * block_coefficients;
                if result.len() != per_column * columns {
                    return Err(compute_error(
                        "commitment output length disagrees with plan",
                    ));
                }
                let offset = first_block * block_coefficients;
                for (column, coefficients) in output.iter_mut().zip(result.chunks_exact(per_column))
                {
                    let destination = column
                        .get_mut(offset..offset + per_column)
                        .ok_or_else(|| compute_error("commitment output window exceeds plan"))?;
                    destination.copy_from_slice(coefficients);
                }
                if one_hot_k == 256 {
                    let _ =
                        dispatch.record("panel_tasks_per_group", panel_workspace.tasks_per_group());
                }
                if let Some(retained) = &mut retained {
                    retained.windows.push((first_block, sources));
                }
                Ok(true)
            })
        })?;
        if !completed {
            return Ok(None);
        }
        let output = output
            .into_iter()
            .map(|coefficients| {
                RingVec::from_coeffs_with_ring_dim(coefficients, plan.ring_dimension)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(cache) = &mut retained_cache {
            **cache = retained;
        }
        Ok(Some(output))
    }
}

/// Trailing source windows of a fold left to the host, which is otherwise
/// idle while the device folds. On an M5 Max the device folds a window of a
/// 2^27-cycle trace in 10 ms and eighteen host cores in 66 ms, so the two
/// shares end together when the host takes two windows in fifteen.
/// `JOLT_METAL_FOLD_HOST_WINDOWS` overrides the count; zero keeps the whole
/// fold on the device.
fn host_fold_windows(windows: usize) -> usize {
    const MIN_WINDOWS: usize = 8;
    std::env::var("JOLT_METAL_FOLD_HOST_WINDOWS")
        .ok()
        .and_then(|count| count.trim().parse().ok())
        .unwrap_or(if windows < MIN_WINDOWS {
            0
        } else {
            (2 * windows + 7) / 15
        })
}

fn staging_blocks(
    rows_per_block: usize,
    columns: usize,
    native: bool,
) -> Result<usize, AkitaError> {
    let row_bytes = if native {
        size_of::<[u64; 4]>()
    } else {
        columns + size_of::<u64>()
    };
    let budget = if native { 128 << 20 } else { STAGING_BYTES };
    let bytes_per_block = checked::product([rows_per_block, row_bytes])
        .ok_or_else(|| compute_error("trace staging size overflows"))?;
    Ok((budget / bytes_per_block).max(1))
}

fn compute_error(error: impl fmt::Display) -> AkitaError {
    AkitaError::InvalidInput(format!("Metal trace arithmetic: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rows;

    impl TraceOneHotRows for Rows {
        fn num_rows(&self) -> usize {
            64
        }
        fn num_columns(&self) -> usize {
            1
        }
        fn nonzero_prefix_len(&self) -> usize {
            33
        }
        fn fill_row(&self, _row: usize, selected: &mut [u8]) {
            selected.fill(0);
        }
    }

    #[test]
    fn residency_checks_exact_source_and_bounds_retention() -> Result<(), AkitaError> {
        let rows: Arc<dyn TraceOneHotRows> = Arc::new(Rows);
        let other: Arc<dyn TraceOneHotRows> = Arc::new(Rows);
        // 33 selectors and two ring kinds; the implicit suffix costs no bytes.
        let retained = ProofTraceSources::new(&rows, 16, 35)?;
        assert_eq!(retained.retained_bytes, Some(35));
        assert!(retained.check_owner(rows.as_ref()).is_ok());
        assert!(retained.check_owner(other.as_ref()).is_err());
        assert!(ProofTraceSources::new(&rows, 16, 34)?
            .retained_bytes
            .is_none());
        drop(rows);
        assert!(retained.owner.upgrade().is_none());
        Ok(())
    }
}
