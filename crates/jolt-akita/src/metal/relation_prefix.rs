use std::mem::{self, size_of};
use std::sync::{Arc, Mutex, OnceLock};

use akita_error::AkitaError;
use akita_pcs::custom_source::{
    PackedDigitsBacking, PageAlignedBuffer, PrefixDevice, PrefixScanOutput, PrefixSourceSegment,
};
use bytemuck::Pod;
use jolt_field::{One, Zero};
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
use rayon::prelude::*;

use crate::adapters::AkitaBackend;
use crate::metal::capacity::{cached_pinned_u8, optional_allocation};
use crate::AkitaField;

const FIELD_SHADER: &str = include_str!("../../../jolt-kernels/src/metal/solinas/fp128.metal");
const SHADER: &str = include_str!("relation_prefix.metal");
const LOOKUP_KERNELS: [&str; 4] = [
    "akita_prefix_norm_1",
    "akita_prefix_norm_2",
    "akita_prefix_norm_4",
    "akita_prefix_norm_8",
];
const BIND_KERNEL: &str = "akita_prefix_last_bind";
const NORM_GRID_KERNEL: &str = "akita_prefix_norm_grid";
const ALPHA_MASS_64_KERNEL: &str = "akita_prefix_alpha_mass_64";
const ALPHA_MASS_128_KERNEL: &str = "akita_prefix_alpha_mass_128";
const SOURCE_MASS_64_KERNEL: &str = "akita_prefix_source_mass_64";
const SOURCE_MASS_128_KERNEL: &str = "akita_prefix_source_mass_128";
const REDUCE_ROWS_KERNEL: &str = "akita_prefix_reduce_rows";
const REDUCE_TERMS_KERNEL: &str = "akita_prefix_reduce_terms";
const LANE_ROUND_KERNEL: &str = "akita_prefix_lane_round";
const FOLD_TAIL_KERNEL: &str = "akita_prefix_fold_tail";
const THREADS: usize = 128;
const GRID_THREADS: usize = 96;
const MASS_THREADS: usize = 256;
const REDUCE_THREADS: usize = 256;
const MAX_NORM_TILE: usize = 2048;
const CLASSES: usize = 4096;
const GRID_POINTS: usize = 9;
const MAX_DEVICE_SOURCE_BLOCKS: usize = 256;
const MAX_SOURCE_SEGMENT_LANES: u64 = 1 << 28;
const MIN_DIGITS: usize = 1 << 24;
const COPY_BYTES: usize = 1 << 20;

pub(crate) const U64_FROM_HALVES_MSL: &str = "\
static inline __attribute__((always_inline)) ulong akita_u64(uint lo, uint hi) {\n\
    return (ulong)lo | ((ulong)hi << 32ul);\n\
}\n";

pub(crate) const SOLINAS_COMMON_MSL: &str = "\
SOLINAS_INLINE SolinasFp128 akita_simd_sum(SolinasFp128 value) {\n\
    #pragma unroll\n\
    for (ushort step = 16; step != 0; step >>= 1u) {\n\
        value = solinas_add(value, SolinasFp128{simd_shuffle_down(value.limb, step)});\n\
    }\n\
    return value;\n\
}\n\
SOLINAS_INLINE SolinasFp128 akita_fold(SolinasFp128 a, SolinasFp128 b, SolinasFp128 r) {\n\
    return solinas_add(a, solinas_mul_wide(r, solinas_sub(b, a)));\n\
}\n";

pub(crate) fn solinas_library_spec(path: &str, shader: &str, kernels: &[&str]) -> LibrarySpec {
    let spec = LibrarySpec::new()
        .source("solinas_prime", "#define SOLINAS_OFFSET 0x6a23801fu")
        .source("solinas/fp128.metal", FIELD_SHADER)
        .source("akita_solinas_common.metal", SOLINAS_COMMON_MSL)
        .source(path, shader);
    kernels.iter().fold(spec, |spec, &k| spec.kernel(k))
}

pub(crate) fn library_spec() -> LibrarySpec {
    let kernels = [
        LOOKUP_KERNELS[0],
        LOOKUP_KERNELS[1],
        LOOKUP_KERNELS[2],
        LOOKUP_KERNELS[3],
        BIND_KERNEL,
        NORM_GRID_KERNEL,
        ALPHA_MASS_64_KERNEL,
        ALPHA_MASS_128_KERNEL,
        SOURCE_MASS_64_KERNEL,
        SOURCE_MASS_128_KERNEL,
        REDUCE_ROWS_KERNEL,
        REDUCE_TERMS_KERNEL,
        LANE_ROUND_KERNEL,
        FOLD_TAIL_KERNEL,
    ];
    solinas_library_spec("metal/relation_prefix.metal", SHADER, &kernels)
}

pub(crate) fn field_library_spec(path: &str, shader: &str, kernels: &[&str]) -> LibrarySpec {
    let spec = FIELD_HEADERS
        .iter()
        .fold(LibrarySpec::new(), |spec, (name, text)| {
            spec.source(name, text)
        })
        .source("akita_u64.metal", U64_FROM_HALVES_MSL)
        .source(path, shader);
    kernels
        .iter()
        .fold(spec, |spec, &k| spec.instantiate::<AkitaField>(k))
}

pub(crate) struct FieldRuntime<const N: usize> {
    pub(crate) device: Device,
    pub(crate) library: ShaderLibrary,
    pub(crate) kernels: [String; N],
}

pub(crate) fn get_field_runtime<const N: usize>(
    slot: &'static OnceLock<Result<FieldRuntime<N>, String>>,
    context: &str,
    spec: impl FnOnce() -> LibrarySpec,
    kernels: [&str; N],
) -> Result<&'static FieldRuntime<N>, AkitaError> {
    slot.get_or_init(|| {
        let device = Device::system_default().map_err(|e| e.to_string())?;
        let library = ShaderLibrary::compile(&device, &spec()).map_err(|e| e.to_string())?;
        let names = kernels.map(host_name::<AkitaField>);
        for name in &names {
            let _ = library.pipeline(name).map_err(|e| e.to_string())?;
        }
        Ok(FieldRuntime {
            device,
            library,
            kernels: names,
        })
    })
    .as_ref()
    .map_err(|e| AkitaError::InvalidSetup(format!("{context}: {e}")))
}

pub(crate) fn metal_error_for(context: &str, error: MetalError) -> AkitaError {
    AkitaError::Internal(format!("{context}: {error}"))
}

pub(crate) fn invalid_shape_for(context: &str) -> AkitaError {
    AkitaError::Internal(format!("{context} does not match its packed geometry"))
}

pub(crate) fn alloc_opt<T>(
    context: &str,
    f: impl FnOnce() -> Result<T, MetalError>,
) -> Result<Option<T>, AkitaError> {
    optional_allocation(f).map_err(|e| metal_error_for(context, e))
}

pub(crate) type FieldBits = [u64; 2];
type LaneRoundTotals = ([AkitaField; 3], [AkitaField; 2]);

pub(crate) fn verify_simd32(
    library: &ShaderLibrary,
    kernels: &[&str],
    reason: &'static str,
) -> Result<(), MetalError> {
    for &kernel in kernels {
        if library.pipeline(kernel)?.thread_execution_width() != 32 {
            return Err(MetalError::InvalidBatch { reason });
        }
    }
    Ok(())
}

pub(crate) fn ensure_buf<T: Pod>(
    device: &Device,
    buf: &mut DeviceBuffer<T>,
    len: usize,
    pad_eighth: bool,
) -> Result<(), MetalError> {
    if buf.len() < len {
        let cap = if pad_eighth {
            len + len.div_ceil(8)
        } else {
            len
        };
        *buf = DeviceBuffer::zeroed_unfaulted(device, cap)?;
    }
    Ok(())
}

fn ensure_opt_buf<T: Pod>(
    device: &Device,
    buf: &mut Option<DeviceBuffer<T>>,
    len: usize,
    pad_eighth: bool,
) -> Result<(), MetalError> {
    if let Some(existing) = buf.as_mut() {
        ensure_buf(device, existing, len, pad_eighth)
    } else {
        let cap = if pad_eighth {
            len + len.div_ceil(8)
        } else {
            len
        };
        *buf = Some(DeviceBuffer::zeroed_unfaulted(device, cap)?);
        Ok(())
    }
}

pub(crate) fn recycle_slot<T>(slot: &Mutex<Option<T>>, value: T) {
    if let Ok(mut spare) = slot.lock() {
        if spare.is_none() {
            *spare = Some(value);
        }
    }
}

pub(crate) fn validate_eq_split(
    pairs: usize,
    first: &[AkitaField],
    second: &[AkitaField],
) -> Result<u32, AkitaError> {
    if !first.len().is_power_of_two()
        || first.len().trailing_zeros() >= 31
        || pairs > first.len().saturating_mul(second.len())
    {
        return Err(invalid_shape());
    }
    Ok(first.len().trailing_zeros())
}

pub(crate) fn write_fields(
    buf: &mut DeviceBuffer<FieldBits>,
    src: &[AkitaField],
) -> Result<(), AkitaError> {
    buf.write()
        .map_err(metal_error)?
        .get_mut(..src.len())
        .ok_or_else(invalid_shape)?
        .copy_from_slice(bytemuck::cast_slice(src));
    Ok(())
}

fn write_fields_parallel(
    buf: &mut DeviceBuffer<FieldBits>,
    src: &[AkitaField],
) -> Result<(), AkitaError> {
    let bits: &[FieldBits] = bytemuck::cast_slice(src);
    let dst = buf
        .write()
        .map_err(metal_error)?
        .get_mut(..src.len())
        .ok_or_else(invalid_shape)?;
    let chunk = COPY_BYTES / size_of::<FieldBits>();
    dst.par_chunks_mut(chunk)
        .zip(bits.par_chunks(chunk))
        .for_each(|(out, inp)| out.copy_from_slice(inp));
    Ok(())
}

pub(crate) fn read_small_fields(
    buf: &mut DeviceBuffer<FieldBits>,
    len: usize,
    label: &str,
) -> Result<Vec<AkitaField>, AkitaError> {
    let raw = buf
        .read()
        .map_err(metal_error)?
        .get(..len)
        .ok_or_else(invalid_shape)?;
    bytemuck::checked::try_cast_slice(raw)
        .map(<[AkitaField]>::to_vec)
        .map_err(|e| AkitaError::Internal(format!("{label}: {e}")))
}

pub(crate) fn read_device_fields(
    buffer: &mut DeviceBuffer<FieldBits>,
    len: usize,
    err_label: &str,
) -> Result<Vec<AkitaField>, AkitaError> {
    let prefix = buffer
        .read()
        .map_err(metal_error)?
        .get(..len)
        .ok_or_else(invalid_shape)?;
    let chunk = COPY_BYTES / size_of::<FieldBits>();
    let mut values: Vec<AkitaField> = Vec::with_capacity(len);
    values
        .spare_capacity_mut()
        .get_mut(..len)
        .ok_or_else(invalid_shape)?
        .par_chunks_mut(chunk)
        .zip(prefix.par_chunks(chunk))
        .try_for_each(|(out, raw)| {
            let checked: &[AkitaField] = bytemuck::checked::try_cast_slice(raw)
                .map_err(|e| AkitaError::Internal(format!("{err_label}: {e}")))?;
            for (dst, &src) in out.iter_mut().zip(checked) {
                let _ = dst.write(src);
            }
            Ok::<(), AkitaError>(())
        })?;
    #[expect(
        unsafe_code,
        reason = "every slot in 0..len was written by the parallel copy above"
    )]
    // SAFETY: `try_for_each` succeeded across disjoint chunks covering all `len` elements.
    unsafe {
        values.set_len(len);
    }
    Ok(values)
}

pub(crate) fn try_pin_packed<'a>(
    device: &Device,
    buf: &'a PageAlignedBuffer<u8>,
) -> Result<Option<Binding<'a>>, MetalError> {
    #[expect(
        unsafe_code,
        reason = "cached zero-copy view tied to PageAlignedBuffer drop order"
    )]
    // SAFETY: `PageAlignedBuffer<u8>` guarantees 16 KiB alignment, immutability, and drop order.
    let pinned = unsafe {
        cached_pinned_u8(
            device,
            buf.as_slice(),
            buf.backing_bytes(),
            buf.device_cache(),
        )
    }?;
    Ok(pinned.map(Binding::read_only_pinned))
}

pub(crate) fn pinned_packed_binding<'a>(
    device: &Device,
    buf: &'a PageAlignedBuffer<u8>,
) -> Result<Binding<'a>, AkitaError> {
    try_pin_packed(device, buf)
        .map_err(metal_error)?
        .ok_or_else(invalid_shape)
}

/// # Safety
/// Caller must ensure `bindings` and `grid` match `kernel`'s ABI and validated buffer extents.
#[expect(
    unsafe_code,
    reason = "caller validates kernel bindings and grid bounds"
)]
pub(crate) unsafe fn dispatch_kernel<'a>(
    batch: &mut Batch<'a>,
    library: &ShaderLibrary,
    kernel: &str,
    bindings: &[Binding<'a>],
    grid: Grid,
) -> Result<(), AkitaError> {
    let pipeline = library.pipeline(kernel).map_err(metal_error)?;
    // SAFETY: caller validated all buffer extents and grid geometry for `kernel`.
    unsafe { batch.dispatch_unchecked(pipeline, bindings, grid) }.map_err(metal_error)
}

/// # Safety
/// Caller must ensure `partials.len() >= shape[0] * shape[1]` and `out.len() >= shape[0]`.
#[expect(
    unsafe_code,
    reason = "caller validates partial/output buffer extents for row reduction"
)]
unsafe fn dispatch_reduce_rows<'a>(
    batch: &mut Batch<'a>,
    library: &ShaderLibrary,
    partials: &'a DeviceBuffer<FieldBits>,
    out: &'a DeviceBuffer<FieldBits>,
    shape: &'a [u32; 2],
) -> Result<(), AkitaError> {
    // SAFETY: caller validated `partials.len() >= groups * row_len` and `out.len() >= row_len`.
    unsafe {
        dispatch_kernel(
            batch,
            library,
            REDUCE_ROWS_KERNEL,
            &[
                Binding::read_only_buffer(partials),
                Binding::buffer(out),
                Binding::value(shape),
            ],
            Grid::linear((shape[0] as usize).div_ceil(THREADS) * THREADS, THREADS),
        )
    }
}

pub(crate) struct FieldPair {
    pub(crate) live: DeviceBuffer<FieldBits>,
    pub(crate) next: DeviceBuffer<FieldBits>,
}

impl FieldPair {
    pub(crate) fn acquire(
        slot: &Mutex<Option<Self>>,
        device: &Device,
        live_min: usize,
        next_min: usize,
        next_pad: usize,
    ) -> Result<Self, MetalError> {
        if let Some(pair) = slot.lock().ok().and_then(|mut s| {
            s.as_ref()
                .is_some_and(|p| p.live.len() >= live_min && p.next.len() >= next_min)
                .then(|| s.take())
                .flatten()
        }) {
            return Ok(pair);
        }
        let cap = live_min + live_min.div_ceil(8);
        Ok(Self {
            live: DeviceBuffer::zeroed_unfaulted(device, cap.max(2))?,
            next: DeviceBuffer::zeroed_unfaulted(device, (cap.div_ceil(2) + next_pad).max(2))?,
        })
    }

    pub(crate) fn recycle(mut self, slot: &Mutex<Option<Self>>, swap_if_smaller: bool) {
        if swap_if_smaller && self.live.len() < self.next.len() {
            mem::swap(&mut self.live, &mut self.next);
        }
        if let Ok(mut spare) = slot.lock() {
            if spare
                .as_ref()
                .is_none_or(|b| b.live.len() < self.live.len())
            {
                *spare = Some(self);
            }
        }
    }
}

struct ScanScratch {
    eq_low_even: DeviceBuffer<FieldBits>,
    eq_low_odd: DeviceBuffer<FieldBits>,
    eq_high: DeviceBuffer<FieldBits>,
    grid_partials: DeviceBuffer<FieldBits>,
    grid_out: DeviceBuffer<FieldBits>,
    lane_weights: DeviceBuffer<FieldBits>,
    alpha_partials: DeviceBuffer<FieldBits>,
    alpha_mass: DeviceBuffer<FieldBits>,
    seg_meta: Option<DeviceBuffer<[u32; 2]>>,
    seg_factor: Option<DeviceBuffer<FieldBits>>,
    seg_lane: Option<DeviceBuffer<u32>>,
    source_partials: Option<DeviceBuffer<FieldBits>>,
    source_mass: Option<DeviceBuffer<FieldBits>>,
}

struct ScanShape {
    eq_low: usize,
    eq_high: usize,
    grid_partials: usize,
    live_lanes: usize,
    alpha_partials: usize,
    coeff_count: usize,
    seg_count: usize,
    source_partials: usize,
    source_mass: usize,
}

impl ScanScratch {
    fn acquire(runtime: &Runtime, sh: &ScanShape) -> Result<Self, MetalError> {
        let d = &runtime.device;
        let mut s = if let Some(mut s) = runtime.spare_scan.lock().ok().and_then(|mut g| g.take()) {
            ensure_buf(d, &mut s.eq_low_even, sh.eq_low, false)?;
            ensure_buf(d, &mut s.eq_low_odd, sh.eq_low, false)?;
            ensure_buf(d, &mut s.eq_high, sh.eq_high, false)?;
            ensure_buf(d, &mut s.grid_partials, sh.grid_partials, false)?;
            ensure_buf(d, &mut s.lane_weights, sh.live_lanes, true)?;
            ensure_buf(d, &mut s.alpha_partials, sh.alpha_partials, false)?;
            ensure_buf(d, &mut s.alpha_mass, sh.coeff_count, false)?;
            s
        } else {
            let lw_cap = sh.live_lanes + sh.live_lanes.div_ceil(8);
            Self {
                eq_low_even: DeviceBuffer::zeroed_unfaulted(d, sh.eq_low.max(1))?,
                eq_low_odd: DeviceBuffer::zeroed_unfaulted(d, sh.eq_low.max(1))?,
                eq_high: DeviceBuffer::zeroed_unfaulted(d, sh.eq_high.max(1))?,
                grid_partials: DeviceBuffer::zeroed_unfaulted(
                    d,
                    sh.grid_partials.max(GRID_POINTS),
                )?,
                grid_out: DeviceBuffer::zeroed_unfaulted(d, GRID_POINTS)?,
                lane_weights: DeviceBuffer::zeroed_unfaulted(d, lw_cap.max(1))?,
                alpha_partials: DeviceBuffer::zeroed_unfaulted(d, sh.alpha_partials.max(128))?,
                alpha_mass: DeviceBuffer::zeroed_unfaulted(d, sh.coeff_count.max(128))?,
                seg_meta: None,
                seg_factor: None,
                seg_lane: None,
                source_partials: None,
                source_mass: None,
            }
        };
        if sh.seg_count > 0 {
            ensure_opt_buf(d, &mut s.seg_meta, sh.seg_count, true)?;
            ensure_opt_buf(d, &mut s.seg_factor, sh.seg_count, true)?;
            ensure_opt_buf(d, &mut s.seg_lane, sh.seg_count, true)?;
            ensure_opt_buf(d, &mut s.source_partials, sh.source_partials, true)?;
            ensure_opt_buf(d, &mut s.source_mass, sh.source_mass, false)?;
        }
        Ok(s)
    }
}

struct NormScratch {
    lookups: DeviceBuffer<FieldBits>,
    first: DeviceBuffer<FieldBits>,
    second: DeviceBuffer<FieldBits>,
    partials: DeviceBuffer<FieldBits>,
    totals: DeviceBuffer<FieldBits>,
}

impl NormScratch {
    fn acquire(
        runtime: &Runtime,
        lookups: usize,
        first: usize,
        second: usize,
        partials: usize,
    ) -> Result<Self, MetalError> {
        let d = &runtime.device;
        if let Some(mut s) = runtime.spare_norm.lock().ok().and_then(|mut g| g.take()) {
            ensure_buf(d, &mut s.lookups, lookups, false)?;
            s.fit(d, first, second, partials)?;
            return Ok(s);
        }
        Ok(Self {
            lookups: DeviceBuffer::zeroed_unfaulted(d, lookups.max(CLASSES * 8))?,
            first: DeviceBuffer::zeroed_unfaulted(d, first.max(1))?,
            second: DeviceBuffer::zeroed_unfaulted(d, second.max(1))?,
            partials: DeviceBuffer::zeroed_unfaulted(d, (partials + partials.div_ceil(8)).max(5))?,
            totals: DeviceBuffer::zeroed_unfaulted(d, 5)?,
        })
    }

    fn fit(
        &mut self,
        device: &Device,
        first: usize,
        second: usize,
        partials: usize,
    ) -> Result<(), MetalError> {
        ensure_buf(device, &mut self.first, first, false)?;
        ensure_buf(device, &mut self.second, second, false)?;
        ensure_buf(device, &mut self.partials, partials, true)
    }
}

/// The norm scratch one prefix device holds for all its rounds, so a capacity
/// refusal declines the device in its factory instead of failing a round.
struct ResidentNormScratch {
    runtime: &'static Runtime,
    scratch: Option<NormScratch>,
}

impl ResidentNormScratch {
    fn fit(
        &mut self,
        first: usize,
        second: usize,
        partials: usize,
    ) -> Result<&mut NormScratch, AkitaError> {
        let scratch = self.scratch.as_mut().ok_or_else(invalid_shape)?;
        scratch
            .fit(&self.runtime.device, first, second, partials)
            .map_err(metal_error)?;
        Ok(scratch)
    }
}

impl Drop for ResidentNormScratch {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            recycle_slot(&self.runtime.spare_norm, scratch);
        }
    }
}

struct ResidentLaneWeights {
    runtime: &'static Runtime,
    weights: Option<FieldPair>,
}

impl ResidentLaneWeights {
    fn set(&mut self, weights: FieldPair) {
        if let Some(prev) = self.weights.replace(weights) {
            prev.recycle(&self.runtime.spare_lane_weights, true);
        }
    }
}

impl Drop for ResidentLaneWeights {
    fn drop(&mut self) {
        if let Some(weights) = self.weights.take() {
            weights.recycle(&self.runtime.spare_lane_weights, true);
        }
    }
}

struct Runtime {
    device: Device,
    library: ShaderLibrary,
    spare: Mutex<Option<FieldPair>>,
    spare_scan: Mutex<Option<ScanScratch>>,
    spare_norm: Mutex<Option<NormScratch>>,
    spare_lane_weights: Mutex<Option<FieldPair>>,
}

static RUNTIME: OnceLock<Result<Runtime, MetalError>> = OnceLock::new();

fn runtime() -> Result<&'static Runtime, &'static MetalError> {
    RUNTIME
        .get_or_init(|| {
            let device = Device::system_default()?;
            let library = ShaderLibrary::compile(&device, &library_spec())?;
            let simd_kernels: Vec<&str> = LOOKUP_KERNELS
                .into_iter()
                .chain([
                    NORM_GRID_KERNEL,
                    ALPHA_MASS_64_KERNEL,
                    ALPHA_MASS_128_KERNEL,
                    SOURCE_MASS_64_KERNEL,
                    SOURCE_MASS_128_KERNEL,
                    REDUCE_TERMS_KERNEL,
                    LANE_ROUND_KERNEL,
                ])
                .collect();
            verify_simd32(
                &library,
                &simd_kernels,
                "Metal Akita relation prefix requires 32-lane simdgroups",
            )?;
            Ok(Runtime {
                device,
                library,
                spare: Mutex::new(None),
                spare_scan: Mutex::new(None),
                spare_norm: Mutex::new(None),
                spare_lane_weights: Mutex::new(None),
            })
        })
        .as_ref()
}

pub(crate) fn prewarm() {
    if let Err(error) = runtime() {
        tracing::warn!(%error, "Metal Akita relation prefix unavailable");
    }
}

pub(crate) fn offer(backend: &AkitaBackend) {
    if crate::trace_onehot::metal::commit::enabled() || runtime().is_ok() {
        backend.offer_prefix_device(MetalPrefix::from_digits);
    } else if let Err(error) = runtime() {
        tracing::warn!(%error, "Metal Akita relation prefix unavailable");
    }
}

const CONTEXT: &str = "Metal Akita relation prefix";

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn invalid_shape() -> AkitaError {
    invalid_shape_for(CONTEXT)
}

fn opt_write_slice<T: Pod>(
    buf: &mut Option<DeviceBuffer<T>>,
    n: usize,
) -> Result<&mut [T], AkitaError> {
    buf.as_mut()
        .ok_or_else(invalid_shape)?
        .write()
        .map_err(metal_error)?
        .get_mut(..n)
        .ok_or_else(invalid_shape)
}

struct MetalPrefix {
    runtime: &'static Runtime,
    packed: Arc<PageAlignedBuffer<u8>>,
    witness: FieldPair,
    live_digits: usize,
    coefficient_bits: usize,
    round: usize,
    last_bound: bool,
    witness_in_bound: bool,
    lane_live: usize,
    lane_weight_len: usize,
    lane_weights: ResidentLaneWeights,
    norm: ResidentNormScratch,
}

impl MetalPrefix {
    fn from_digits_with_min(
        backing: PackedDigitsBacking<'_>,
        live_digits: usize,
        coefficient_bits: usize,
        min_digits: usize,
    ) -> Result<Option<Box<dyn PrefixDevice<AkitaField>>>, AkitaError> {
        let encoded = backing.encoded;
        if live_digits < min_digits || !matches!(coefficient_bits, 6 | 7) {
            return Ok(None);
        }
        if !live_digits.is_multiple_of(1usize << coefficient_bits)
            || (live_digits / 8).checked_mul(3) != Some(encoded.len())
        {
            return Err(invalid_shape());
        }
        if u32::try_from(live_digits).is_err() {
            return Ok(None);
        }
        let Some(buf) = backing.page_aligned else {
            return Ok(None);
        };
        if buf.as_ptr() != encoded.as_ptr() || buf.len() < encoded.len() {
            return Err(invalid_shape());
        }
        let runtime = runtime()
            .map_err(|e| AkitaError::Internal(format!("Metal Akita relation prefix: {e}")))?;
        if try_pin_packed(&runtime.device, &buf)
            .map_err(metal_error)?
            .is_none()
        {
            return Ok(None);
        }
        // Split-eq tables of an n-variable domain hold at most 2^ceil((n - 1) / 2)
        // entries; a domain padded past the live digits grows them per round.
        let n = live_digits.next_power_of_two().trailing_zeros() as usize;
        let eq_len = 1usize << n.saturating_sub(1).div_ceil(2);
        let partials = (3 * (live_digits / 8).div_ceil(MAX_NORM_TILE))
            .max(5 * (live_digits / 64).div_ceil(2).div_ceil(MAX_NORM_TILE));
        let Some(norm) = optional_allocation(|| {
            NormScratch::acquire(runtime, CLASSES * 8, eq_len, eq_len, partials)
        })
        .map_err(metal_error)?
        else {
            return Ok(None);
        };
        let norm = ResidentNormScratch {
            runtime,
            scratch: Some(norm),
        };
        let Some(witness) = optional_allocation(|| {
            FieldPair::acquire(
                &runtime.spare,
                &runtime.device,
                live_digits / 32,
                live_digits / 64,
                0,
            )
        })
        .map_err(metal_error)?
        else {
            return Ok(None);
        };
        Ok(Some(Box::new(Self {
            runtime,
            packed: buf,
            witness,
            live_digits,
            coefficient_bits,
            round: 0,
            last_bound: false,
            witness_in_bound: false,
            lane_live: 0,
            lane_weight_len: 0,
            lane_weights: ResidentLaneWeights {
                runtime,
                weights: None,
            },
            norm,
        })))
    }

    fn from_digits(
        backing: PackedDigitsBacking<'_>,
        live_digits: usize,
        coefficient_bits: usize,
    ) -> Result<Option<Box<dyn PrefixDevice<AkitaField>>>, AkitaError> {
        Self::from_digits_with_min(backing, live_digits, coefficient_bits, MIN_DIGITS)
    }

    fn run_last_bind(&self, challenge: AkitaField, len: usize) -> Result<(), AkitaError> {
        let length = u32::try_from(len).map_err(|_| invalid_shape())?;
        let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
        #[expect(unsafe_code, reason = "last bind checks output index against length")]
        // SAFETY: every thread below `len` reads `live[2*i..2*i+2]` and writes `next[i]`.
        unsafe {
            dispatch_kernel(
                &mut batch,
                &self.runtime.library,
                BIND_KERNEL,
                &[
                    Binding::read_only_buffer(&self.witness.live),
                    Binding::buffer(&self.witness.next),
                    Binding::value(&challenge),
                    Binding::value(&length),
                ],
                Grid::linear(len.div_ceil(THREADS) * THREADS, THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        Ok(())
    }

    fn active_witness_mut(&mut self) -> &mut DeviceBuffer<FieldBits> {
        if self.witness_in_bound {
            &mut self.witness.next
        } else {
            &mut self.witness.live
        }
    }
}

impl PrefixDevice<AkitaField> for MetalPrefix {
    #[tracing::instrument(skip_all, name = "akita_metal_prefix_initial_scan")]
    fn initial_scan(
        &mut self,
        lane_weights: &[AkitaField],
        source_segments: &[PrefixSourceSegment<AkitaField>],
        source_block_count: usize,
        eq_low: &[AkitaField],
        eq_high: &[AkitaField],
        tau2: AkitaField,
    ) -> Result<Option<PrefixScanOutput<AkitaField>>, AkitaError> {
        let coeff_count = 1usize << self.coefficient_bits;
        let (live_lanes, quad_pairs) = (self.live_digits / coeff_count, self.live_digits / 8);
        if lane_weights.len() != live_lanes {
            return Err(invalid_shape());
        }
        let low_bits = validate_eq_split(quad_pairs, eq_low, eq_high)?;
        if source_block_count > MAX_DEVICE_SOURCE_BLOCKS {
            return Ok(None);
        }
        let (Ok(pairs_u32), Ok(live_lanes_u32), Ok(seg_count_u32)) = (
            u32::try_from(quad_pairs),
            u32::try_from(live_lanes),
            u32::try_from(source_segments.len()),
        ) else {
            return Ok(None);
        };
        let mut total_seg_lanes = 0u64;
        for seg in source_segments {
            let t_end = seg
                .target_lane_start
                .checked_add(seg.lane_count)
                .ok_or_else(invalid_shape)?;
            let b_end = seg
                .source_block_start
                .checked_add(seg.lane_count)
                .ok_or_else(invalid_shape)?;
            if t_end as usize > live_lanes || b_end as usize > source_block_count {
                return Err(invalid_shape());
            }
            total_seg_lanes = total_seg_lanes.saturating_add(u64::from(seg.lane_count));
        }
        if total_seg_lanes >= MAX_SOURCE_SEGMENT_LANES {
            return Ok(None);
        }
        let pair_tile = eq_low.len().min(8192);
        let total_tiles = quad_pairs.div_ceil(pair_tile).max(1);
        let tiles_per_group = total_tiles.div_ceil(total_tiles.clamp(1, 1024));
        let grid_groups = total_tiles.div_ceil(tiles_per_group);
        let lanes_per_group = live_lanes.div_ceil(live_lanes.clamp(1, 512));
        let alpha_groups = live_lanes.div_ceil(lanes_per_group);
        let has_source = source_block_count > 0 && !source_segments.is_empty();
        let source_mass_len = source_block_count * coeff_count;
        let (source_groups, segs_per_group, source_partials_len) = if has_source {
            let tg = (512 / source_block_count.max(1)).clamp(1, 64);
            let spg = source_segments
                .len()
                .div_ceil(source_segments.len().clamp(1, tg));
            let ag = source_segments.len().div_ceil(spg);
            (ag, spg, ag * source_mass_len)
        } else {
            (0, 0, 0)
        };
        let sh = ScanShape {
            eq_low: eq_low.len(),
            eq_high: eq_high.len(),
            grid_partials: grid_groups * GRID_POINTS,
            live_lanes,
            alpha_partials: alpha_groups * coeff_count,
            coeff_count,
            seg_count: if has_source { source_segments.len() } else { 0 },
            source_partials: source_partials_len,
            source_mass: source_mass_len,
        };
        let Some(mut scratch) =
            optional_allocation(|| ScanScratch::acquire(self.runtime, &sh)).map_err(metal_error)?
        else {
            return Ok(None);
        };
        // Pre-scale `eq_low` by `(1 - tau2)` and `tau2` so `norm_grid` avoids field muls in its inner loop.
        {
            let one_minus_tau2 = AkitaField::one() - tau2;
            let even = scratch
                .eq_low_even
                .write()
                .map_err(metal_error)?
                .get_mut(..eq_low.len())
                .ok_or_else(invalid_shape)?;
            let odd = scratch
                .eq_low_odd
                .write()
                .map_err(metal_error)?
                .get_mut(..eq_low.len())
                .ok_or_else(invalid_shape)?;
            for ((e, o), &el) in even.iter_mut().zip(odd.iter_mut()).zip(eq_low) {
                *e = bytemuck::cast(el * one_minus_tau2);
                *o = bytemuck::cast(el * tau2);
            }
            write_fields(&mut scratch.eq_high, eq_high)?;
        }
        write_fields_parallel(&mut scratch.lane_weights, lane_weights)?;
        if has_source {
            let n = source_segments.len();
            let meta = opt_write_slice(&mut scratch.seg_meta, n)?;
            let factor = opt_write_slice(&mut scratch.seg_factor, n)?;
            let lane = opt_write_slice(&mut scratch.seg_lane, n)?;
            meta.par_chunks_mut(16_384)
                .zip(factor.par_chunks_mut(16_384))
                .zip(lane.par_chunks_mut(16_384))
                .zip(source_segments.par_chunks(16_384))
                .for_each(|(((m_out, f_out), l_out), segs)| {
                    for (((m, f), l), s) in m_out.iter_mut().zip(f_out).zip(l_out).zip(segs) {
                        *m = [s.source_block_start, s.lane_count];
                        *f = bytemuck::cast(s.factor);
                        *l = s.target_lane_start;
                    }
                });
        }
        let grid_shape = [
            pairs_u32,
            pair_tile as u32,
            low_bits,
            total_tiles as u32,
            tiles_per_group as u32,
        ];
        let alpha_shape = [live_lanes_u32, lanes_per_group as u32];
        let src_shape = [
            seg_count_u32,
            segs_per_group as u32,
            source_block_count as u32,
            source_groups as u32,
        ];
        let reduce_grid = [GRID_POINTS as u32, grid_groups as u32];
        let reduce_alpha = [coeff_count as u32, alpha_groups as u32];
        let reduce_src = [source_mass_len as u32, source_groups as u32];
        let (device, lib) = (&self.runtime.device, &self.runtime.library);
        let mut batch = Batch::new(device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "initial prefix scan geometry and segment bounds are validated above"
        )]
        // SAFETY: shapes, segment lane/block bounds, and buffer extents are validated above.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                NORM_GRID_KERNEL,
                &[
                    pinned_packed_binding(device, &self.packed)?,
                    Binding::read_only_buffer(&scratch.eq_low_even),
                    Binding::read_only_buffer(&scratch.eq_low_odd),
                    Binding::read_only_buffer(&scratch.eq_high),
                    Binding::buffer(&scratch.grid_partials),
                    Binding::value(&grid_shape),
                ],
                Grid::linear(grid_groups * GRID_THREADS, GRID_THREADS),
            )?;
            dispatch_reduce_rows(
                &mut batch,
                lib,
                &scratch.grid_partials,
                &scratch.grid_out,
                &reduce_grid,
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                if coeff_count == 64 {
                    ALPHA_MASS_64_KERNEL
                } else {
                    ALPHA_MASS_128_KERNEL
                },
                &[
                    pinned_packed_binding(device, &self.packed)?,
                    Binding::read_only_buffer(&scratch.lane_weights),
                    Binding::buffer(&scratch.alpha_partials),
                    Binding::value(&alpha_shape),
                ],
                Grid::linear(alpha_groups * MASS_THREADS, MASS_THREADS),
            )?;
            dispatch_reduce_rows(
                &mut batch,
                lib,
                &scratch.alpha_partials,
                &scratch.alpha_mass,
                &reduce_alpha,
            )?;
            if has_source {
                let sp = scratch.source_partials.as_ref().ok_or_else(invalid_shape)?;
                let sm = scratch.source_mass.as_ref().ok_or_else(invalid_shape)?;
                dispatch_kernel(
                    &mut batch,
                    lib,
                    if coeff_count == 64 {
                        SOURCE_MASS_64_KERNEL
                    } else {
                        SOURCE_MASS_128_KERNEL
                    },
                    &[
                        pinned_packed_binding(device, &self.packed)?,
                        Binding::read_only_buffer(
                            scratch.seg_meta.as_ref().ok_or_else(invalid_shape)?,
                        ),
                        Binding::read_only_buffer(
                            scratch.seg_factor.as_ref().ok_or_else(invalid_shape)?,
                        ),
                        Binding::read_only_buffer(
                            scratch.seg_lane.as_ref().ok_or_else(invalid_shape)?,
                        ),
                        Binding::buffer(sp),
                        Binding::value(&src_shape),
                    ],
                    Grid::linear(
                        source_groups * source_block_count * MASS_THREADS,
                        MASS_THREADS,
                    ),
                )?;
                dispatch_reduce_rows(&mut batch, lib, sp, sm, &reduce_src)?;
            }
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        let norm_grid: [AkitaField; GRID_POINTS] = read_small_fields(
            &mut scratch.grid_out,
            GRID_POINTS,
            "noncanonical prefix norm grid",
        )?
        .try_into()
        .map_err(|_| invalid_shape())?;
        let alpha_mass = read_small_fields(
            &mut scratch.alpha_mass,
            coeff_count,
            "noncanonical prefix alpha mass",
        )?;
        let source_mass = if has_source {
            read_small_fields(
                scratch.source_mass.as_mut().ok_or_else(invalid_shape)?,
                source_mass_len,
                "noncanonical prefix source mass",
            )?
        } else {
            vec![AkitaField::zero(); source_mass_len]
        };
        recycle_slot(&self.runtime.spare_scan, scratch);
        Ok(Some(PrefixScanOutput {
            norm_grid,
            alpha_mass,
            source_mass,
        }))
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_norm", fields(lookup_round = self.round))]
    fn norm_round(
        &mut self,
        lookups: &[AkitaField],
        first: &[AkitaField],
        second: &[AkitaField],
        needs_linear: bool,
    ) -> Result<[AkitaField; 3], AkitaError> {
        let kernel = *LOOKUP_KERNELS.get(self.round).ok_or_else(invalid_shape)?;
        let group = 1usize << self.round;
        let pairs = (self.live_digits / 8) / group;
        if lookups.len() != CLASSES * group {
            return Err(invalid_shape());
        }
        let low_bits = validate_eq_split(pairs, first, second)?;
        let groups = pairs.div_ceil(MAX_NORM_TILE);
        let shape = [
            pairs as u32,
            low_bits,
            MAX_NORM_TILE as u32,
            u32::from(needs_linear),
        ];
        let reduce_shape = [u32::try_from(groups).map_err(|_| invalid_shape())?, 3u32];
        let scratch = self.norm.fit(first.len(), second.len(), 3 * groups)?;
        write_fields(&mut scratch.lookups, lookups)?;
        write_fields(&mut scratch.first, first)?;
        write_fields(&mut scratch.second, second)?;
        let (device, lib) = (&self.runtime.device, &self.runtime.library);
        let mut batch = Batch::new(device).map_err(metal_error)?;
        #[expect(unsafe_code, reason = "norm geometry and buffer extents checked above")]
        // SAFETY: `pairs <= first.len() * second.len()`, round 3 writes `live_digits / 32` witness entries.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                kernel,
                &[
                    pinned_packed_binding(device, &self.packed)?,
                    Binding::read_only_buffer(&scratch.lookups),
                    Binding::read_only_buffer(&scratch.first),
                    Binding::read_only_buffer(&scratch.second),
                    Binding::buffer(&scratch.partials),
                    Binding::buffer(&self.witness.live),
                    Binding::value(&shape),
                ],
                Grid::linear(groups * THREADS, THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                REDUCE_TERMS_KERNEL,
                &[
                    Binding::read_only_buffer(&scratch.partials),
                    Binding::buffer(&scratch.totals),
                    Binding::value(&reduce_shape),
                ],
                Grid::linear(REDUCE_THREADS, REDUCE_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        let totals: [AkitaField; 3] =
            read_small_fields(&mut scratch.totals, 3, "noncanonical prefix norm total")?
                .try_into()
                .map_err(|_| invalid_shape())?;
        self.round += 1;
        Ok(totals)
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_readback")]
    fn into_values(mut self: Box<Self>) -> Result<Vec<AkitaField>, AkitaError> {
        if self.round != LOOKUP_KERNELS.len() {
            return Err(invalid_shape());
        }
        let len = if self.last_bound {
            self.lane_live
        } else {
            self.live_digits / 32
        };
        let values = read_device_fields(
            self.active_witness_mut(),
            len,
            "noncanonical relation witness",
        )?;
        self.witness.recycle(&self.runtime.spare, false);
        Ok(values)
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_bind_for_lane")]
    fn bind_last_for_lane(&mut self, challenge: AkitaField) -> Result<(), AkitaError> {
        if self.round != LOOKUP_KERNELS.len() || self.last_bound {
            return Err(invalid_shape());
        }
        let len = self.live_digits / 64;
        self.run_last_bind(challenge, len)?;
        self.last_bound = true;
        self.witness_in_bound = true;
        self.lane_live = len;
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_enter_lane")]
    fn enter_lane_phase(&mut self, weights: &[AkitaField]) -> Result<bool, AkitaError> {
        if !self.last_bound || self.lane_live == 0 || weights.is_empty() {
            return Ok(false);
        }
        let Some(mut lw) = optional_allocation(|| {
            FieldPair::acquire(
                &self.runtime.spare_lane_weights,
                &self.runtime.device,
                weights.len(),
                weights.len().div_ceil(2) + 2,
                2,
            )
        })
        .map_err(metal_error)?
        else {
            return Ok(false);
        };
        write_fields_parallel(&mut lw.live, weights)?;
        self.lane_weights.set(lw);
        self.lane_weight_len = weights.len();
        Ok(true)
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_lane_round", fields(fold = challenge.is_some(), live = self.lane_live))]
    fn lane_round(
        &mut self,
        challenge: Option<AkitaField>,
        first: &[AkitaField],
        second: &[AkitaField],
        needs_linear: bool,
    ) -> Result<LaneRoundTotals, AkitaError> {
        if !self.last_bound || self.lane_live == 0 {
            return Err(invalid_shape());
        }
        let fold = challenge.is_some();
        let next_live = if fold {
            self.lane_live.div_ceil(2)
        } else {
            self.lane_live
        };
        let pairs = next_live.div_ceil(2);
        let next_wlen = if fold {
            self.lane_weight_len.div_ceil(2).max(2 * pairs)
        } else {
            self.lane_weight_len
        };
        if pairs == 0 {
            return Err(invalid_shape());
        }
        let low_bits = validate_eq_split(pairs, first, second)?;
        let groups = pairs.div_ceil(MAX_NORM_TILE);
        let to_u32 = |value: usize| u32::try_from(value).map_err(|_| invalid_shape());
        let (g_u32, p_u32, il_u32, iw_u32, ol_u32, ow_u32) = (
            to_u32(groups)?,
            to_u32(pairs)?,
            to_u32(self.lane_live)?,
            to_u32(self.lane_weight_len)?,
            to_u32(next_live)?,
            to_u32(next_wlen)?,
        );
        let scratch = self.norm.fit(first.len(), second.len(), 5 * groups)?;
        let mut lw = self.lane_weights.weights.take().ok_or_else(invalid_shape)?;
        if fold && lw.next.len() < next_wlen {
            self.lane_weights.set(lw);
            return Err(invalid_shape());
        }
        write_fields(&mut scratch.first, first)?;
        write_fields(&mut scratch.second, second)?;
        let shape = [
            p_u32,
            low_bits,
            MAX_NORM_TILE as u32,
            u32::from(needs_linear),
            il_u32,
            iw_u32,
            ol_u32,
            ow_u32,
            u32::from(fold),
        ];
        let reduce_shape = [g_u32, 5u32];
        let tail_bounds = [(2 * pairs) as u32, ow_u32, iw_u32];
        let r = challenge.unwrap_or_else(AkitaField::zero);
        let (w_in, w_out) = if self.witness_in_bound {
            (&self.witness.next, &self.witness.live)
        } else {
            (&self.witness.live, &self.witness.next)
        };
        let lib = &self.runtime.library;
        let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "lane round geometry and ping-pong buffer capacities checked above"
        )]
        // SAFETY: disjoint ping-pong witness/weight buffers cover live and output lengths.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                LANE_ROUND_KERNEL,
                &[
                    Binding::read_only_buffer(w_in),
                    Binding::read_only_buffer(&lw.live),
                    Binding::buffer(w_out),
                    Binding::buffer(&lw.next),
                    Binding::read_only_buffer(&scratch.first),
                    Binding::read_only_buffer(&scratch.second),
                    Binding::buffer(&scratch.partials),
                    Binding::value(&shape),
                    Binding::value(&r),
                ],
                Grid::linear(groups * THREADS, THREADS),
            )?;
            if fold && next_wlen > 2 * pairs {
                let tail_len = next_wlen - 2 * pairs;
                dispatch_kernel(
                    &mut batch,
                    lib,
                    FOLD_TAIL_KERNEL,
                    &[
                        Binding::read_only_buffer(&lw.live),
                        Binding::buffer(&lw.next),
                        Binding::value(&r),
                        Binding::value(&tail_bounds),
                    ],
                    Grid::linear(tail_len.div_ceil(THREADS) * THREADS, THREADS),
                )?;
            }
            dispatch_kernel(
                &mut batch,
                lib,
                REDUCE_TERMS_KERNEL,
                &[
                    Binding::read_only_buffer(&scratch.partials),
                    Binding::buffer(&scratch.totals),
                    Binding::value(&reduce_shape),
                ],
                Grid::linear(REDUCE_THREADS, REDUCE_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        let totals = read_small_fields(&mut scratch.totals, 5, "noncanonical prefix lane total")?;
        let &[n0, n1, n2, r0, r1] = totals.as_slice() else {
            return Err(invalid_shape());
        };
        if fold {
            self.witness_in_bound = !self.witness_in_bound;
            mem::swap(&mut lw.live, &mut lw.next);
            self.lane_live = next_live;
            self.lane_weight_len = next_wlen;
        }
        self.lane_weights.set(lw);
        Ok(([n0, n1, n2], [r0, r1]))
    }

    fn gather_lane_witness(
        &mut self,
        indices: &[usize],
        out: &mut Vec<AkitaField>,
    ) -> Result<(), AkitaError> {
        if !self.last_bound {
            return Err(invalid_shape());
        }
        let live = self.lane_live;
        let raw = self
            .active_witness_mut()
            .read()
            .map_err(metal_error)?
            .get(..live)
            .ok_or_else(invalid_shape)?;
        out.clear();
        out.reserve(indices.len());
        for &idx in indices {
            let val = match raw.get(idx) {
                Some(bits) => {
                    *bytemuck::checked::try_from_bytes::<AkitaField>(bytemuck::bytes_of(bits))
                        .map_err(|e| {
                            AkitaError::Internal(format!(
                                "noncanonical sparse lane witness entry: {e}"
                            ))
                        })?
                }
                None => AkitaField::zero(),
            };
            out.push(val);
        }
        Ok(())
    }

    #[tracing::instrument(skip_all, name = "akita_metal_prefix_lane_readback")]
    fn into_lane_values(
        mut self: Box<Self>,
    ) -> Result<(Vec<AkitaField>, Vec<AkitaField>), AkitaError> {
        let mut lw = self.lane_weights.weights.take().ok_or_else(invalid_shape)?;
        let live = self.lane_live;
        let witness =
            read_device_fields(self.active_witness_mut(), live, "noncanonical lane witness")?;
        let weights = read_device_fields(
            &mut lw.live,
            self.lane_weight_len,
            "noncanonical lane weight",
        )?;
        lw.recycle(&self.runtime.spare_lane_weights, true);
        self.witness.recycle(&self.runtime.spare, false);
        Ok((witness, weights))
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests unwrap valid Metal fixtures and index bounded test slices"
    )]

    use super::*;
    use crate::trace_onehot::tests::test_backend;
    use jolt_field::{One, Ring};

    static POOL_TEST: Mutex<()> = Mutex::new(());

    fn aligned_dev(
        encoded: &[u8],
        live_digits: usize,
        coeff_bits: usize,
        min_digits: usize,
    ) -> Result<Option<Box<dyn PrefixDevice<AkitaField>>>, AkitaError> {
        let buf = Arc::new(PageAlignedBuffer::from_slice(encoded).unwrap());
        let backing = PackedDigitsBacking {
            encoded: &buf,
            page_aligned: Some(Arc::clone(&buf)),
        };
        MetalPrefix::from_digits_with_min(backing, live_digits, coeff_bits, min_digits)
    }

    fn cpu_reference_scan(
        encoded: &[u8],
        dims: [usize; 3],
        lane_weights: &[AkitaField],
        segments: &[PrefixSourceSegment<AkitaField>],
        eq: (&[AkitaField], &[AkitaField]),
        tau2: AkitaField,
    ) -> PrefixScanOutput<AkitaField> {
        let [live_lanes, coeff_count, source_block_count] = dims;
        let (eq_low, eq_high) = eq;
        let decode = |idx: usize| -> i64 {
            let bit = 3 * idx;
            let raw = ((u16::from(encoded[bit / 8])
                | (u16::from(encoded.get(bit / 8 + 1).copied().unwrap_or(0)) << 8))
                >> (bit % 8))
                & 7;
            if raw < 4 {
                i64::from(raw)
            } else {
                i64::from(raw) - 8
            }
        };
        let (mut even_h, mut odd_h) = (
            vec![AkitaField::zero(); CLASSES],
            vec![AkitaField::zero(); CLASSES],
        );
        let (low_mask, low_bits) = (eq_low.len() - 1, eq_low.len().trailing_zeros());
        for p in 0..(live_lanes * coeff_count) / 8 {
            let b = 3 * p;
            let word = u32::from(encoded[b])
                | (u32::from(encoded[b + 1]) << 8)
                | (u32::from(encoded[b + 2]) << 16);
            let w = eq_low[p & low_mask] * eq_high[p >> low_bits];
            even_h[((word & 4095) ^ 0x924) as usize] += w;
            odd_h[((word >> 12) ^ 0x924) as usize] += w;
        }
        let mut norm_grid = [AkitaField::zero(); GRID_POINTS];
        for (cls, (&e, &o)) in even_h.iter().zip(&odd_h).enumerate() {
            let weight = e + tau2 * (o - e);
            if weight.is_zero() {
                continue;
            }
            let q: [i64; 4] = std::array::from_fn(|i| ((cls >> (3 * i)) & 7) as i64 - 4);
            let vals = [
                q[0] * (q[0] + 1),
                q[2] * (q[2] + 1),
                (q[2] - q[0]).pow(2),
                q[1] * (q[1] + 1),
                q[3] * (q[3] + 1),
                (q[3] - q[1]).pow(2),
                (q[1] - q[0]).pow(2),
                (q[3] - q[2]).pow(2),
                (q[3] - q[1] - q[2] + q[0]).pow(2),
            ];
            for (acc, v) in norm_grid.iter_mut().zip(vals) {
                *acc += weight * AkitaField::from_i64(v);
            }
        }
        let mut alpha_mass = vec![AkitaField::zero(); coeff_count];
        for (lane, &lw) in lane_weights.iter().enumerate() {
            for (c, dst) in alpha_mass.iter_mut().enumerate() {
                *dst += lw * AkitaField::from_i64(decode(lane * coeff_count + c));
            }
        }
        let mut source_mass = vec![AkitaField::zero(); source_block_count * coeff_count];
        for seg in segments {
            for off in 0..seg.lane_count as usize {
                let (lane, block) = (
                    seg.target_lane_start as usize + off,
                    seg.source_block_start as usize + off,
                );
                let row = &mut source_mass[block * coeff_count..(block + 1) * coeff_count];
                for (c, dst) in row.iter_mut().enumerate() {
                    *dst += seg.factor * AkitaField::from_i64(decode(lane * coeff_count + c));
                }
            }
        }
        PrefixScanOutput {
            norm_grid,
            alpha_mass,
            source_mass,
        }
    }

    #[test]
    fn prefix_admission_and_capacity_refusals_decline_cleanly() {
        let _pool = POOL_TEST.lock().unwrap();
        offer(&test_backend());
        let rt = RUNTIME.get().unwrap().as_ref().unwrap();
        let unaligned = vec![0u8; MIN_DIGITS * 3 / 8];
        let unaligned_backing = PackedDigitsBacking {
            encoded: &unaligned,
            page_aligned: None,
        };
        assert!(MetalPrefix::from_digits(unaligned_backing, MIN_DIGITS, 6)
            .unwrap()
            .is_none());
        let aligned = Arc::new(PageAlignedBuffer::zeroed_u8(MIN_DIGITS * 3 / 8).unwrap());
        let backing = || PackedDigitsBacking {
            encoded: &aligned,
            page_aligned: Some(Arc::clone(&aligned)),
        };
        drop(rt.spare.lock().unwrap().take());
        assert!(
            Device::with_test_allocation_limit(32 << 10, || MetalPrefix::from_digits(
                backing(),
                MIN_DIGITS,
                6
            ))
            .unwrap()
            .is_none()
        );

        let mut warm = MetalPrefix::from_digits(backing(), MIN_DIGITS, 6)
            .unwrap()
            .unwrap();
        let second = vec![AkitaField::zero(); 512];
        let run_zero = |dev: &mut dyn PrefixDevice<AkitaField>, round: usize| {
            dev.norm_round(
                &vec![AkitaField::zero(); CLASSES << round],
                &vec![AkitaField::zero(); 4096 >> round],
                &second,
                false,
            )
            .unwrap()
        };
        for round in 0..4 {
            let _ = run_zero(warm.as_mut(), round);
        }
        assert_eq!(warm.into_values().unwrap().len(), MIN_DIGITS / 32);

        let mut reused = Device::with_test_allocation_limit(32 << 10, || {
            MetalPrefix::from_digits(backing(), MIN_DIGITS, 6)
        })
        .unwrap()
        .unwrap();
        for round in 0..4 {
            let _ = run_zero(reused.as_mut(), round);
        }
        assert_eq!(reused.into_values().unwrap().len(), MIN_DIGITS / 32);
        drop(rt.spare_norm.lock().unwrap().take());
        assert!(Device::with_test_allocation_limit(32 << 10, || {
            MetalPrefix::from_digits(backing(), MIN_DIGITS, 6)
        })
        .unwrap()
        .is_none());

        let mut small = aligned_dev(&vec![0u8; 64 * 64 * 3 / 8], 64 * 64, 6, 64)
            .unwrap()
            .unwrap();
        drop(rt.spare_scan.lock().unwrap().take());
        assert!(Device::with_test_allocation_limit(4 << 10, || {
            small.initial_scan(
                &vec![AkitaField::one(); 64],
                &[],
                4,
                &vec![AkitaField::one(); 64],
                &vec![AkitaField::one(); 16],
                AkitaField::one(),
            )
        })
        .unwrap()
        .is_none());
    }

    #[test]
    fn metal_prefix_initial_scan_matches_cpu_across_widths_extremes_and_multibatch() {
        let _pool = POOL_TEST.lock().unwrap();
        offer(&test_backend());
        let assert_scan = |label: &str,
                           enc: &[u8],
                           dims: [usize; 3],
                           lw: &[AkitaField],
                           segs: &[PrefixSourceSegment<AkitaField>],
                           eq: (&[AkitaField], &[AkitaField]),
                           tau2: AkitaField| {
            let [lanes, bits, blocks] = dims;
            let cc = 1usize << bits;
            let exp = cpu_reference_scan(enc, [lanes, cc, blocks], lw, segs, eq, tau2);
            let mut dev = aligned_dev(enc, lanes * cc, bits, 64).unwrap().unwrap();
            let act = dev
                .initial_scan(lw, segs, blocks, eq.0, eq.1, tau2)
                .unwrap()
                .unwrap();
            assert_eq!(
                (act.norm_grid, act.alpha_mass, act.source_mass),
                (exp.norm_grid, exp.alpha_mass, exp.source_mass),
                "{label}"
            );
        };
        for bits in [6usize, 7] {
            let (cc, live_lanes, blocks) =
                (1usize << bits, 512 * 130 + 7, MAX_DEVICE_SOURCE_BLOCKS);
            let live_digits = live_lanes * cc;
            let enc: Vec<u8> = (0..live_digits * 3 / 8)
                .map(|i| ((i.wrapping_mul(173) ^ (i >> 3).wrapping_mul(41)) & 0xff) as u8)
                .collect();
            let lw: Vec<_> = (0..live_lanes)
                .map(|l| match l % 5 {
                    0 => -AkitaField::one(),
                    1 => AkitaField::one(),
                    2 => AkitaField::from_u64((l as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) + 3),
                    3 => -AkitaField::from_u64(l as u64 * 17 + 9),
                    _ => AkitaField::zero(),
                })
                .collect();
            let segs: Vec<_> = (0..620usize)
                .map(|s| {
                    let b0 = if s % 5 == 0 { (s * 11) % blocks } else { 0 };
                    let cnt = ((s % (blocks - b0).min(16)) + 1).min(live_lanes - 1);
                    PrefixSourceSegment {
                        factor: if s % 3 == 0 {
                            -AkitaField::one()
                        } else {
                            AkitaField::from_u64((s as u64 + 1) * 97)
                        },
                        target_lane_start: ((s * 97) % (live_lanes - cnt)) as u32,
                        source_block_start: b0 as u32,
                        lane_count: cnt as u32,
                    }
                })
                .collect();
            let elo: Vec<_> = (0..128)
                .map(|i| {
                    if i % 3 == 0 {
                        -AkitaField::one()
                    } else {
                        AkitaField::from_u64(i as u64 * 73 + 11)
                    }
                })
                .collect();
            let ehi: Vec<_> = (0..(live_digits / 8).div_ceil(128).next_power_of_two())
                .map(|i| -AkitaField::from_u64(i as u64 * 19 + 5))
                .collect();
            let tau2 = AkitaField::from_u64(0x1234_5678_9abc_def1);
            assert_scan(
                "multibatch",
                &enc,
                [live_lanes, bits, blocks],
                &lw,
                &segs,
                (&elo, &ehi),
                tau2,
            );
            assert_scan(
                "zero-blocks",
                &enc,
                [live_lanes, bits, 0],
                &lw,
                &[],
                (&elo, &ehi),
                tau2,
            );
            assert!(aligned_dev(&enc, live_digits, bits, 64)
                .unwrap()
                .unwrap()
                .initial_scan(&lw, &[], blocks + 1, &elo, &ehi, tau2)
                .unwrap()
                .is_none());

            let (sm_lanes, sm_lw) = (67usize, vec![-AkitaField::one(); 67]);
            let sm_elo = vec![AkitaField::from_u64(7); 32];
            let sm_ehi = vec![
                AkitaField::from_u64(13);
                (sm_lanes * cc / 8).div_ceil(32).next_power_of_two()
            ];
            for (lbl, pat) in [
                ("all-zero", [0u8; 3]),
                ("all-pos3", [0x6du8, 0xb6, 0xdb]),
                ("all-neg4", [0x92u8, 0x49, 0x24]),
            ] {
                let e: Vec<u8> = (0..sm_lanes * cc * 3 / 8).map(|i| pat[i % 3]).collect();
                assert_scan(
                    lbl,
                    &e,
                    [sm_lanes, bits, 4],
                    &sm_lw,
                    &[],
                    (&sm_elo, &sm_ehi),
                    -AkitaField::one(),
                );
            }
            let mut single = vec![0u8; cc * 3 / 8];
            let bit = (cc - 3) * 3;
            let shifted = 0b100u16 << (bit % 8);
            single[bit / 8] |= (shifted & 0xff) as u8;
            if bit % 8 > 5 {
                single[bit / 8 + 1] |= (shifted >> 8) as u8;
            }
            assert_scan(
                "single-lane",
                &single,
                [1, bits, 1],
                &[AkitaField::from_u64(0xfeed_face)],
                &[PrefixSourceSegment {
                    factor: -AkitaField::from_u64(42),
                    target_lane_start: 0,
                    source_block_start: 0,
                    lane_count: 1,
                }],
                (
                    &[AkitaField::from_u64(7); 8],
                    &vec![AkitaField::from_u64(13); (cc / 8).div_ceil(8).next_power_of_two()],
                ),
                AkitaField::from_u64(29),
            );
        }
    }

    #[test]
    fn prefix_lane_phase_matches_cpu_with_odd_live_tail_weights_and_gather() {
        let _pool = POOL_TEST.lock().unwrap();
        offer(&test_backend());
        let (live_lanes, live_digits) = (103usize, 103 * 64);
        let enc: Vec<u8> = (0..live_digits * 3 / 8)
            .map(|i: usize| ((i.wrapping_mul(97) ^ (i >> 2).wrapping_mul(29)) & 0xff) as u8)
            .collect();
        let make_dev = || {
            let mut d = aligned_dev(&enc, live_digits, 6, 64).unwrap().unwrap();
            for round in 0..4usize {
                let g = 1usize << round;
                let lk: Vec<_> = (0..CLASSES * g)
                    .map(|i| AkitaField::from_u64((i as u64).wrapping_mul(13) + round as u64 + 1))
                    .collect();
                let _ = d
                    .norm_round(
                        &lk,
                        &vec![AkitaField::from_u64(3); 32],
                        &vec![AkitaField::from_u64(5); ((live_digits / 8) / g).div_ceil(32)],
                        true,
                    )
                    .unwrap();
            }
            d
        };
        let r5 = AkitaField::from_u64(0x1234_5678);
        let mut bound = make_dev();
        bound.bind_last_for_lane(r5).unwrap();
        let mut cpu_w = bound.into_values().unwrap();
        let mut cpu_q: Vec<_> = (0..live_lanes + 37)
            .map(|i| AkitaField::from_u64((i as u64).wrapping_mul(0x9e37_79b9) + 7))
            .collect();
        let get = |v: &[AkitaField], i: usize| v.get(i).copied().unwrap_or_else(AkitaField::zero);
        let cpu_round =
            |w: &[AkitaField], q: &[AkitaField], f: &[AkitaField], s: &[AkitaField], lin: bool| {
                let (mask, bits) = (f.len() - 1, f.len().trailing_zeros());
                let (mut norm, mut rel) = ([AkitaField::zero(); 3], [AkitaField::zero(); 2]);
                for i in 0..w.len().div_ceil(2) {
                    let (w0, w1, q0, q1) = (
                        w[2 * i],
                        get(w, 2 * i + 1),
                        get(q, 2 * i),
                        get(q, 2 * i + 1),
                    );
                    let (dw, eq) = (w1 - w0, f[i & mask] * s[i >> bits]);
                    norm[0] += eq * (w0 * w0 + w0);
                    if lin {
                        norm[1] += eq * (dw * (w0 + w0 + AkitaField::one()));
                    }
                    norm[2] += eq * (dw * dw);
                    rel[0] += w1 * q1;
                    rel[1] += dw * (q1 - q0);
                }
                (norm, rel)
            };
        let cpu_fold = |v: &[AkitaField], len: usize, r: AkitaField| -> Vec<_> {
            (0..len)
                .map(|i| get(v, 2 * i) + r * (get(v, 2 * i + 1) - get(v, 2 * i)))
                .collect()
        };

        let mut dev = make_dev();
        dev.bind_last_for_lane(r5).unwrap();
        let rt = RUNTIME.get().unwrap().as_ref().unwrap();
        drop(rt.spare_lane_weights.lock().unwrap().take());
        assert!(!Device::with_test_allocation_limit(1, || dev.enter_lane_phase(&cpu_q)).unwrap());
        assert!(dev.enter_lane_phase(&cpu_q).unwrap());

        let first: Vec<_> = (0..16)
            .map(|i| AkitaField::from_u64(i as u64 * 17 + 3))
            .collect();
        let second: Vec<_> = (0..16)
            .map(|i| -AkitaField::from_u64(i as u64 * 19 + 11))
            .collect();
        let f_wide: Vec<_> = (0..MAX_NORM_TILE)
            .map(|i| AkitaField::from_u64(i as u64 * 23 + 5))
            .collect();
        for (f, s) in [
            (&first[..], &second[..]),
            (&f_wide[..], &[AkitaField::from_u64(41)][..]),
        ] {
            assert_eq!(
                dev.lane_round(None, f, s, true).unwrap(),
                cpu_round(&cpu_w, &cpu_q, f, s, true)
            );
        }

        let mut gathered = Vec::new();
        let idx = [0, 1, 17, live_lanes - 1, live_lanes, live_lanes + 5];
        dev.gather_lane_witness(&idx, &mut gathered).unwrap();
        assert_eq!(
            gathered,
            idx.iter().map(|&i| get(&cpu_w, i)).collect::<Vec<_>>()
        );

        for (r_u64, lin) in [(101u64, false), (211u64, true), (307u64, false)] {
            let r = AkitaField::from_u64(r_u64);
            let nl = cpu_w.len().div_ceil(2);
            let nw = cpu_q.len().div_ceil(2).max(2 * nl.div_ceil(2));
            cpu_w = cpu_fold(&cpu_w, nl, r);
            cpu_q = cpu_fold(&cpu_q, nw, r);
            assert_eq!(
                dev.lane_round(Some(r), &first, &second, lin).unwrap(),
                cpu_round(&cpu_w, &cpu_q, &first, &second, lin)
            );
        }
        assert_eq!(dev.into_lane_values().unwrap(), (cpu_w, cpu_q));
    }
}
