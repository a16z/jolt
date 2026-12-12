use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::{Arc, OnceLock};

use akita_error::AkitaError;
use akita_pcs::{
    CoefficientPackingDevice, DensePackingInput, PackedDigitsPackingInput,
    COEFFICIENT_PACKING_DEVICE,
};
use jolt_field::Zero;
use jolt_metal::runtime::{
    Batch, Binding, BorrowedReadOnlyBuffer, DeviceBuffer, Grid, LibrarySpec, PinnedReadOnlyBuffer,
    Pipeline,
};
use jolt_metal::MetalError;

use crate::metal_capacity::{cached_pinned_u8, wrap_field_slice};
use crate::metal_relation_prefix::{
    alloc_opt as shared_alloc_opt, field_library_spec, get_field_runtime, metal_error_for,
    FieldRuntime,
};
use crate::AkitaField;

const SHADER: &str = include_str!("metal_packing_dense.metal");
const KERNELS: [&str; 3] = [
    "jolt_dense_coeff_packing",
    "jolt_packed_digits_coeff_packing",
    "jolt_dense_coeff_packing_reduce",
];
const MIN_DENSE_OFFLOAD_COEFFS: usize = 1 << 14;
const MIN_PACKED_DIGITS_OFFLOAD_COEFFS: usize = 1 << 16;

fn encode_params(
    geom: &DispatchGeometry,
    shape: [usize; 5],
    bit_width: u32,
    ranges: [u64; 4],
) -> [u32; 18] {
    let [ring_d, subring_dim, positions_per_block, num_live_blocks, num_live_positions] = shape;
    let [live_coeff_len, storage_bytes, aligned_start, aligned_end] = ranges;
    [
        ring_d as u32,
        subring_dim as u32,
        geom.stride as u32,
        positions_per_block as u32,
        num_live_blocks as u32,
        num_live_positions as u32,
        geom.seg_positions as u32,
        geom.segments_per_block as u32,
        geom.coeff_tiles as u32,
        bit_width,
        live_coeff_len as u32,
        (live_coeff_len >> 32) as u32,
        storage_bytes as u32,
        (storage_bytes >> 32) as u32,
        aligned_start as u32,
        (aligned_start >> 32) as u32,
        aligned_end as u32,
        (aligned_end >> 32) as u32,
    ]
}

const CONTEXT: &str = "Metal dense coefficient packing";
type Runtime = FieldRuntime<3>;

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

pub(crate) fn library_spec() -> LibrarySpec {
    field_library_spec("metal_packing_dense.metal", SHADER, &KERNELS)
}

fn runtime() -> Result<&'static Runtime, AkitaError> {
    get_field_runtime(&RUNTIME, CONTEXT, library_spec, KERNELS)
}

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn alloc_opt<T>(f: impl FnOnce() -> Result<T, MetalError>) -> Result<Option<T>, AkitaError> {
    shared_alloc_opt(CONTEXT, f)
}

enum ByteInput<'a> {
    Cached(&'a PinnedReadOnlyBuffer<u8>),
    Borrowed(BorrowedReadOnlyBuffer<'a, u8>),
}

impl ByteInput<'_> {
    fn binding(&self) -> Binding<'_> {
        match self {
            Self::Cached(buf) => Binding::read_only_pinned(buf),
            Self::Borrowed(buf) => Binding::read_only_borrowed(buf),
        }
    }
}

struct DispatchGeometry {
    tg_size: usize,
    coeff_tiles: usize,
    seg_positions: usize,
    segments_per_block: usize,
    total_threads: usize,
    partial_len: usize,
    output_len: usize,
    stride: usize,
}

fn compute_geometry(
    ring_d: usize,
    subring_dimension: usize,
    positions_per_block: usize,
    num_live_blocks: usize,
    num_live_positions: usize,
    max_tg: usize,
) -> Option<DispatchGeometry> {
    if ring_d < 32
        || !ring_d.is_power_of_two()
        || subring_dimension == 0
        || !ring_d.is_multiple_of(subring_dimension)
        || positions_per_block == 0
        || num_live_blocks == 0
        || num_live_positions == 0
    {
        return None;
    }
    let stride = ring_d / subring_dimension;
    let mut tg_size = ring_d.min(256).min(max_tg);
    tg_size = (tg_size.next_power_of_two() >> usize::from(!tg_size.is_power_of_two())).min(ring_d);
    if tg_size < 32 || !ring_d.is_multiple_of(tg_size) {
        return None;
    }
    let coeff_tiles = ring_d / tg_size;
    let want_segs = 1024usize
        .div_ceil(num_live_blocks.saturating_mul(coeff_tiles).max(1))
        .clamp(1, 64);
    let seg_positions = positions_per_block
        .div_ceil(want_segs)
        .max(64)
        .min(positions_per_block);
    let segments_per_block = positions_per_block.div_ceil(seg_positions).max(1);
    let total_tgs = num_live_blocks
        .checked_mul(segments_per_block)?
        .checked_mul(coeff_tiles)?;
    let total_threads = total_tgs.checked_mul(tg_size)?;
    let partial_len = num_live_blocks
        .checked_mul(segments_per_block)?
        .checked_mul(ring_d)?;
    let output_len = num_live_blocks.checked_mul(subring_dimension)?;
    // Guard `uint first_pos = block * params.positions_per_block` in MSL against u32 wrap.
    let block_pos_span = num_live_blocks.checked_mul(positions_per_block)?;
    let fits_u32 = [
        block_pos_span,
        total_threads,
        ring_d,
        subring_dimension,
        stride,
        positions_per_block,
        num_live_blocks,
        num_live_positions,
        seg_positions,
        segments_per_block,
        coeff_tiles,
        output_len,
    ]
    .into_iter()
    .all(|v| u32::try_from(v).is_ok());
    if num_live_blocks > num_live_positions.div_ceil(positions_per_block) || !fits_u32 {
        return None;
    }
    Some(DispatchGeometry {
        tg_size,
        coeff_tiles,
        seg_positions,
        segments_per_block,
        total_threads,
        partial_len,
        output_len,
        stride,
    })
}

pub(crate) struct MetalCoefficientPacking {
    runtime: &'static Runtime,
}

impl Debug for MetalCoefficientPacking {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MetalCoefficientPacking").finish()
    }
}

impl MetalCoefficientPacking {
    pub(crate) fn prewarm() {
        if let Err(error) = runtime() {
            tracing::warn!(%error, "Metal dense coefficient packing unavailable");
        }
    }

    pub(crate) fn offer_to_coefficient_packing() {
        if COEFFICIENT_PACKING_DEVICE.get().is_some() {
            return;
        }
        match runtime() {
            Ok(runtime) => {
                let _offered = COEFFICIENT_PACKING_DEVICE
                    .set(Arc::new(Self { runtime }) as Arc<dyn CoefficientPackingDevice>);
            }
            Err(error) => tracing::warn!(%error, "Metal dense coefficient packing unavailable"),
        }
    }

    fn resolve_stages(
        &self,
        stage1_kernel: &str,
        shape: [usize; 5],
    ) -> Result<Option<(&Pipeline, &Pipeline, DispatchGeometry)>, AkitaError> {
        let stage1 = self
            .runtime
            .library
            .pipeline(stage1_kernel)
            .map_err(metal_error)?;
        let stage2 = self
            .runtime
            .library
            .pipeline(&self.runtime.kernels[2])
            .map_err(metal_error)?;
        let geom = compute_geometry(
            shape[0],
            shape[1],
            shape[2],
            shape[3],
            shape[4],
            stage1.max_total_threads_per_threadgroup(),
        );
        Ok(geom.map(|g| (stage1, stage2, g)))
    }

    /// # Safety
    /// Caller must ensure `primary` and `edge` match `params` and the validated extents in `geom`.
    #[expect(
        unsafe_code,
        reason = "Metal dispatch; caller guarantees stage1 primary/edge buffers match params"
    )]
    unsafe fn execute_stages(
        &self,
        pipelines: (&Pipeline, &Pipeline),
        primary: Binding<'_>,
        edge: Option<Binding<'_>>,
        weights: (&[AkitaField], &[AkitaField]),
        geom: &DispatchGeometry,
        params: &[u32; 18],
    ) -> Result<Option<Vec<AkitaField>>, AkitaError> {
        let dev = &self.runtime.device;
        let (stage1, stage2) = pipelines;
        let (position_weights, packing_weights) = weights;
        let Some((pos_w_buf, pack_w_buf, partial_buf, mut out_buf)) = alloc_opt(|| {
            Ok((
                DeviceBuffer::from_slice(dev, position_weights)?,
                DeviceBuffer::from_slice(dev, packing_weights)?,
                DeviceBuffer::<AkitaField>::zeroed_unfaulted(dev, geom.partial_len)?,
                DeviceBuffer::<AkitaField>::zeroed_unfaulted(dev, geom.output_len)?,
            ))
        })?
        else {
            return Ok(None);
        };
        let mut batch = Batch::new(dev).map_err(metal_error)?;
        let stage1_grid = Grid::linear(geom.total_threads, geom.tg_size);
        let pos_b = Binding::read_only_buffer(&pos_w_buf);
        let partial_b = Binding::buffer(&partial_buf);
        let params_b = Binding::value(params);
        // SAFETY: caller verified `primary`/`edge` bounds against `params`; buffers match `geom`.
        unsafe {
            match edge {
                Some(edge_b) => batch.dispatch_unchecked(
                    stage1,
                    &[primary, pos_b, partial_b, params_b, edge_b],
                    stage1_grid,
                ),
                None => batch.dispatch_unchecked(
                    stage1,
                    &[primary, pos_b, partial_b, params_b],
                    stage1_grid,
                ),
            }
        }
        .map_err(metal_error)?;

        let reduce_tg = stage2.max_total_threads_per_threadgroup().min(256);
        let stage2_bindings = [
            Binding::read_only_buffer(&partial_buf),
            Binding::read_only_buffer(&pack_w_buf),
            Binding::buffer(&out_buf),
            Binding::value(params),
        ];
        // SAFETY: `gid < geom.output_len`, `j < geom.stride`, `partial_buf` matches `geom.partial_len`.
        unsafe {
            batch.dispatch_unchecked(
                stage2,
                &stage2_bindings,
                Grid::linear(geom.output_len, reduce_tg),
            )
        }
        .map_err(metal_error)?;
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        Ok(Some(out_buf.read().map_err(metal_error)?.to_vec()))
    }

    /// # Safety
    /// Caller must uphold `DensePackingInput::device_cache`'s backing lifetime and immutability contract.
    #[expect(
        unsafe_code,
        reason = "upholds DensePackingInput::device_cache lifetime contract"
    )]
    unsafe fn run_dense_unchecked(
        &self,
        input: &DensePackingInput<'_>,
        min_coeffs: usize,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        if input.live_coeff_len == 0 {
            return Some(Ok(vec![
                AkitaField::zero();
                input
                    .num_live_blocks
                    .checked_mul(input.subring_dimension)?
            ]));
        }
        if input.live_coeff_len < min_coeffs
            || input.live_coeff_len > input.coeffs.len()
            || input.position_weights.len() != input.positions_per_block
            || input
                .packing_weights
                .len()
                .checked_mul(input.subring_dimension)
                != Some(input.ring_d)
        {
            return None;
        }
        let shape = [
            input.ring_d,
            input.subring_dimension,
            input.positions_per_block,
            input.num_live_blocks,
            input.num_live_positions,
        ];
        let _span = tracing::info_span!(
            "metal_dense_coeff_packing",
            live_coeffs = input.live_coeff_len,
            ring_d = input.ring_d,
            blocks = input.num_live_blocks,
        )
        .entered();
        (|| -> Result<Option<Vec<AkitaField>>, AkitaError> {
            let Some((stage1, stage2, geom)) =
                self.resolve_stages(&self.runtime.kernels[0], shape)?
            else {
                return Ok(None);
            };
            // Cache the pin only for rings of at most 512 coefficients, so the GPU decomposition fold can reuse it.
            let pin_cache = (input.ring_d <= 512)
                .then_some(input.device_cache)
                .flatten();
            // SAFETY: Caller upholds `DensePackingInput::device_cache` lifetime contract.
            let Some(coeffs_buf) =
                unsafe { wrap_field_slice(&self.runtime.device, input.coeffs, pin_cache) }
                    .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let params = encode_params(
                &geom,
                shape,
                0,
                [
                    input.live_coeff_len as u64,
                    0,
                    coeffs_buf.aligned_start as u64,
                    coeffs_buf.aligned_end as u64,
                ],
            );
            // SAFETY: `coeffs_buf` maps `[aligned_start..aligned_end)` and `edge_buf` holds edges.
            unsafe {
                self.execute_stages(
                    (stage1, stage2),
                    coeffs_buf.binding(),
                    Some(Binding::read_only_buffer(&coeffs_buf.edge_buf)),
                    (input.position_weights, input.packing_weights),
                    &geom,
                    &params,
                )
            }
        })()
        .transpose()
    }

    /// # Safety
    /// Caller must uphold `PackedDigitsPackingInput`'s page alignment, `backing_bytes`, and cache drop order.
    #[expect(
        unsafe_code,
        reason = "zero-copy wrap upholds caller's PackedDigitsPackingInput contract"
    )]
    unsafe fn run_packed_digits_unchecked(
        &self,
        input: &PackedDigitsPackingInput<'_>,
        min_coeffs: usize,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        if input.live_coeff_len == 0 {
            return Some(Ok(vec![
                AkitaField::zero();
                input
                    .num_live_blocks
                    .checked_mul(input.subring_dimension)?
            ]));
        }
        if input.live_coeff_len < min_coeffs
            || !(1..=8).contains(&input.bit_width)
            || input.position_weights.len() != input.positions_per_block
            || input
                .packing_weights
                .len()
                .checked_mul(input.subring_dimension)
                != Some(input.ring_d)
        {
            return None;
        }
        let required_bytes = input
            .live_coeff_len
            .checked_mul(usize::from(input.bit_width))?
            .div_ceil(8);
        let page = BorrowedReadOnlyBuffer::<u8>::page_size();
        if required_bytes > input.storage.len()
            || input.backing_bytes < input.storage.len()
            || input.backing_bytes == 0
            || !input.backing_bytes.is_multiple_of(page)
            || !(input.storage.as_ptr() as usize).is_multiple_of(page)
        {
            return None;
        }
        let shape = [
            input.ring_d,
            input.subring_dimension,
            input.positions_per_block,
            input.num_live_blocks,
            input.num_live_positions,
        ];
        let _span = tracing::info_span!(
            "metal_packed_digits_coeff_packing",
            live_coeffs = input.live_coeff_len,
            bit_width = input.bit_width,
            ring_d = input.ring_d,
            blocks = input.num_live_blocks,
        )
        .entered();
        (|| -> Result<Option<Vec<AkitaField>>, AkitaError> {
            let Some((stage1, stage2, geom)) =
                self.resolve_stages(&self.runtime.kernels[1], shape)?
            else {
                return Ok(None);
            };
            let byte_input = if let Some(cache) = input.device_cache {
                // SAFETY: Caller guarantees 16 KiB alignment, `backing_bytes`, and cache drop order.
                let Some(pinned) = unsafe {
                    cached_pinned_u8(
                        &self.runtime.device,
                        input.storage,
                        input.backing_bytes,
                        cache,
                    )
                }
                .map_err(metal_error)?
                else {
                    return Ok(None);
                };
                ByteInput::Cached(pinned)
            } else {
                // SAFETY: Caller guarantees 16 KiB alignment and `backing_bytes` initialized bytes.
                let Some(borrowed) = alloc_opt(|| unsafe {
                    BorrowedReadOnlyBuffer::from_page_aligned_slice(
                        &self.runtime.device,
                        input.storage,
                        input.backing_bytes,
                    )
                })?
                else {
                    return Ok(None);
                };
                ByteInput::Borrowed(borrowed)
            };
            let params = encode_params(
                &geom,
                shape,
                u32::from(input.bit_width),
                [
                    input.live_coeff_len as u64,
                    input.storage.len() as u64,
                    0,
                    0,
                ],
            );
            // SAFETY: Stage 1 bounds-checks `byte_idx < storage_bytes <= backing_bytes`.
            unsafe {
                self.execute_stages(
                    (stage1, stage2),
                    byte_input.binding(),
                    None,
                    (input.position_weights, input.packing_weights),
                    &geom,
                    &params,
                )
            }
        })()
        .transpose()
    }
}

impl CoefficientPackingDevice for MetalCoefficientPacking {
    /// # Safety
    /// See `CoefficientPackingDevice::dense_fp128_partials`.
    #[expect(
        unsafe_code,
        reason = "implements unsafe CoefficientPackingDevice::dense_fp128_partials"
    )]
    unsafe fn dense_fp128_partials(
        &self,
        input: &DensePackingInput<'_>,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        // SAFETY: Caller upholds `CoefficientPackingDevice::dense_fp128_partials` contract.
        unsafe { self.run_dense_unchecked(input, MIN_DENSE_OFFLOAD_COEFFS) }
    }

    /// # Safety
    /// See `CoefficientPackingDevice::packed_digits_fp128_partials`.
    #[expect(
        unsafe_code,
        reason = "implements unsafe CoefficientPackingDevice::packed_digits_fp128_partials"
    )]
    unsafe fn packed_digits_fp128_partials(
        &self,
        input: &PackedDigitsPackingInput<'_>,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        // SAFETY: Caller upholds `CoefficientPackingDevice::packed_digits_fp128_partials` contract.
        unsafe { self.run_packed_digits_unchecked(input, MIN_PACKED_DIGITS_OFFLOAD_COEFFS) }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    unsafe_code,
    reason = "tests validate Metal coefficient packing against CPU reference"
)]
mod tests {
    use std::any::Any;
    use std::mem::size_of;

    use akita_pcs::custom_source::PageAlignedBuffer;
    use jolt_field::{CanonicalEncoding, One, PseudoMersenne, Ring};
    use jolt_metal::runtime::Device;

    use super::*;

    fn cpu_reference_dense(input: &DensePackingInput<'_>) -> Vec<AkitaField> {
        let stride = input.ring_d / input.subring_dimension;
        let mut out = vec![AkitaField::zero(); input.num_live_blocks * input.subring_dimension];
        for block in 0..input.num_live_blocks {
            let first_pos = block * input.positions_per_block;
            let live_in_block = input
                .num_live_positions
                .saturating_sub(first_pos)
                .min(input.positions_per_block);
            for p in 0..live_in_block {
                let (pos, w_pos) = (first_pos + p, input.position_weights[p]);
                for sub in 0..input.subring_dimension {
                    for j in 0..stride {
                        let flat_idx = pos * input.ring_d + sub * stride + j;
                        if flat_idx < input.live_coeff_len {
                            out[block * input.subring_dimension + sub] +=
                                (w_pos * input.packing_weights[j]) * input.coeffs[flat_idx];
                        }
                    }
                }
            }
        }
        out
    }

    fn pack_signed_digits(digits: &[i8], bit_width: u8) -> Vec<u8> {
        let mut bytes = vec![0u8; (digits.len() * usize::from(bit_width)).div_ceil(8)];
        let mask = (1u16 << bit_width) - 1;
        for (i, &d) in digits.iter().enumerate() {
            let bit_pos = i * usize::from(bit_width);
            let shifted = ((d as i16 as u16) & mask) << (bit_pos % 8);
            bytes[bit_pos / 8] |= (shifted & 0xff) as u8;
            if bit_pos / 8 + 1 < bytes.len() {
                bytes[bit_pos / 8 + 1] |= (shifted >> 8) as u8;
            }
        }
        bytes
    }

    fn dense_input<'a>(
        coeffs: &'a [AkitaField],
        device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
        shape: [usize; 5],
        weights: (&'a [AkitaField], &'a [AkitaField]),
    ) -> DensePackingInput<'a> {
        let [ring_d, subring_dimension, positions_per_block, num_live_positions, live_coeff_len] =
            shape;
        DensePackingInput {
            coeffs,
            device_cache,
            live_coeff_len,
            num_live_positions,
            ring_d,
            subring_dimension,
            positions_per_block,
            num_live_blocks: num_live_positions.div_ceil(positions_per_block),
            position_weights: weights.0,
            packing_weights: weights.1,
        }
    }

    fn packed_input<'a>(
        buf: &'a PageAlignedBuffer<u8>,
        cached: bool,
        bit_width: u8,
        shape: [usize; 5],
        weights: (&'a [AkitaField], &'a [AkitaField]),
    ) -> PackedDigitsPackingInput<'a> {
        let [ring_d, subring_dimension, positions_per_block, num_live_positions, live_coeff_len] =
            shape;
        PackedDigitsPackingInput {
            storage: buf.as_slice(),
            backing_bytes: buf.backing_bytes(),
            device_cache: cached.then(|| buf.device_cache()),
            bit_width,
            live_coeff_len,
            num_live_positions,
            ring_d,
            subring_dimension,
            positions_per_block,
            num_live_blocks: num_live_positions.div_ceil(positions_per_block),
            position_weights: weights.0,
            packing_weights: weights.1,
        }
    }

    #[test]
    fn metal_dense_packing_matches_cpu_across_shapes_extremes_and_zero_copy() {
        let device = MetalCoefficientPacking {
            runtime: runtime().unwrap(),
        };
        let (p_minus_1, max_offset) = (
            AkitaField::zero() - AkitaField::one(),
            AkitaField::from_u128_reduced(<AkitaField as PseudoMersenne>::OFFSET),
        );
        for shape in [
            [64usize, 32, 128, 300, 300 * 64 - 17],
            [512, 64, 1024, 1500, 1500 * 512 - 113],
            [512, 512, 64, 128, 128 * 512],
            [128, 1, 64, 90, 0],
        ] {
            let [ring_d, subring_dim, pos_per_block, live_pos, _] = shape;
            let coeffs: Vec<_> = (0..live_pos * ring_d)
                .map(|i| match i % 7 {
                    0 => AkitaField::zero(),
                    1 => p_minus_1,
                    2 => AkitaField::one(),
                    3 => max_offset,
                    4 => -AkitaField::from_u64((i as u64).wrapping_mul(97) + 1),
                    _ => AkitaField::from_u128_reduced(
                        (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            ^ (u128::from(i as u64) << 64),
                    ),
                })
                .collect();
            let pos_w: Vec<_> = (0..pos_per_block)
                .map(|i| {
                    if i % 11 == 0 {
                        p_minus_1
                    } else {
                        AkitaField::from_u128_reduced(
                            (i as u128 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03)
                                | ((i as u128).wrapping_mul(0x1234_5678) << 64),
                        )
                    }
                })
                .collect();
            let pack_w: Vec<_> = (0..ring_d / subring_dim)
                .map(|j| {
                    if j == 0 {
                        p_minus_1
                    } else {
                        AkitaField::from_u64(j as u64 * 31337 + 19)
                    }
                })
                .collect();
            let input = dense_input(&coeffs, None, shape, (&pos_w, &pack_w));
            // SAFETY: `device_cache` is `None`.
            let got = unsafe { device.run_dense_unchecked(&input, 1) }
                .unwrap()
                .unwrap();
            assert_eq!(got, cpu_reference_dense(&input));
        }

        for (ring_d, expect_pin) in [(512usize, true), (1024, false)] {
            let (subring_dim, pos_per_block, live_pos) = (64, 32, 45);
            let n = live_pos * ring_d;
            let vals: Vec<_> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        p_minus_1
                    } else {
                        AkitaField::from_u64(i as u64 * 17 + 3)
                    }
                })
                .collect();
            let aligned = PageAlignedBuffer::<AkitaField>::from_slice(&vals).unwrap();
            let pos_w: Vec<_> = (0..pos_per_block)
                .map(|i| AkitaField::from_u64(i as u64 * 13 + 7))
                .collect();
            let pack_w: Vec<_> = (0..ring_d / subring_dim)
                .map(|j| AkitaField::from_u64(j as u64 * 29 + 5))
                .collect();
            let input = dense_input(
                aligned.as_slice(),
                Some(aligned.device_cache()),
                [ring_d, subring_dim, pos_per_block, live_pos, n - 19],
                (&pos_w, &pack_w),
            );
            let expected = cpu_reference_dense(&input);
            for _ in 0..2 {
                // SAFETY: `PageAlignedBuffer` drops `device_cache` before its backing storage.
                let got = unsafe { device.run_dense_unchecked(&input, 1) }
                    .unwrap()
                    .unwrap();
                assert_eq!(got, expected);
            }
            assert_eq!(aligned.device_cache().get().is_some(), expect_pin);
        }

        let page_elems =
            BorrowedReadOnlyBuffer::<AkitaField>::page_size() / size_of::<AkitaField>();
        let backing: Vec<_> = (0..4 * page_elems)
            .map(|i| AkitaField::from_u64(i as u64 * 6_364_136_223 + 17))
            .collect();
        let aligned = PageAlignedBuffer::<AkitaField>::from_slice(&backing).unwrap();
        let (head_skip, live_len) = (17usize, 2 * page_elems + 313);
        let unaligned = &aligned.as_slice()[head_skip..head_skip + live_len];
        // SAFETY: `device_cache` is `None`.
        let wrapped = unsafe { wrap_field_slice(&device.runtime.device, unaligned, None) }
            .unwrap()
            .unwrap();
        assert!(
            wrapped.is_zero_copy()
                && (wrapped.aligned_start, wrapped.aligned_end)
                    == (page_elems - head_skip, 2 * page_elems - head_skip)
        );
        let (pos_w, pack_w, cache) = (
            vec![p_minus_1; 7],
            vec![AkitaField::from_u64(19); 4],
            OnceLock::new(),
        );
        let input = dense_input(
            unaligned,
            Some(&cache),
            [128, 32, 7, live_len.div_ceil(128), live_len],
            (&pos_w, &pack_w),
        );
        // SAFETY: `cache` is dropped below before `aligned` / `unaligned`.
        let got = unsafe { device.run_dense_unchecked(&input, 1) }
            .unwrap()
            .unwrap();
        let expected = cpu_reference_dense(&input);
        drop(cache);
        assert_eq!(got, expected);
    }

    #[test]
    fn metal_packed_digits_packing_matches_cpu_across_bit_widths_and_cache() {
        let device = MetalCoefficientPacking {
            runtime: runtime().unwrap(),
        };
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let shape = [128, 64, 128, 270, 270 * 128 - 23];
        let pos_w: Vec<_> = (0..shape[2])
            .map(|i| {
                if i % 9 == 0 {
                    p_minus_1
                } else {
                    AkitaField::from_u128_reduced(
                        (i as u128 + 3).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            | ((i as u128 + 1) << 65),
                    )
                }
            })
            .collect();
        let pack_w = [p_minus_1, AkitaField::from_u64(52)];

        for bit_width in [1u8, 3, 4, 7, 8] {
            let (lo, hi) = (-(1i16 << (bit_width - 1)), (1i16 << (bit_width - 1)) - 1);
            let span = (hi - lo + 1) as usize;
            let digits: Vec<i8> = (0..shape[4])
                .map(|i| match i % 7 {
                    0 => lo as i8,
                    1 => hi as i8,
                    2 => 0,
                    3 => -1,
                    _ => (lo + ((i * 19 + 5) % span) as i16) as i8,
                })
                .collect();
            let aligned =
                PageAlignedBuffer::<u8>::from_slice(&pack_signed_digits(&digits, bit_width))
                    .unwrap();
            let dense_coeffs: Vec<_> = digits
                .iter()
                .map(|&d| AkitaField::from_i64(i64::from(d)))
                .collect();
            let expected =
                cpu_reference_dense(&dense_input(&dense_coeffs, None, shape, (&pos_w, &pack_w)));
            for cached in [true, true, false] {
                let inp = packed_input(&aligned, cached, bit_width, shape, (&pos_w, &pack_w));
                // SAFETY: `PageAlignedBuffer` upholds alignment, `backing_bytes`, and cache drop order.
                let got = unsafe { device.run_packed_digits_unchecked(&inp, 1) }
                    .unwrap()
                    .unwrap();
                assert_eq!(got, expected);
                if cached {
                    assert!(aligned.device_cache().get().is_some());
                }
            }
        }

        let mut aligned =
            PageAlignedBuffer::<u8>::from_slice(&pack_signed_digits(&vec![1i8; 4096], 4)).unwrap();
        let (ones_p, ones_k, small) = (
            vec![AkitaField::one(); 64],
            [AkitaField::one(); 2],
            [64, 32, 64, 64, 4096],
        );
        let inp = packed_input(&aligned, true, 4, small, (&ones_p, &ones_k));
        // SAFETY: `PageAlignedBuffer` upholds alignment, `backing_bytes`, and cache drop order.
        let before = unsafe { device.run_packed_digits_unchecked(&inp, 1) }
            .unwrap()
            .unwrap();
        let bad = PackedDigitsPackingInput {
            backing_bytes: aligned.backing_bytes() - 1,
            ..inp
        };
        // SAFETY: `run_packed_digits_unchecked` validates `backing_bytes` before wrapping.
        assert!(unsafe { device.run_packed_digits_unchecked(&bad, 1) }.is_none());
        aligned.as_mut_slice().fill(0);
        assert!(aligned.device_cache().get().is_none());
        let inp_after = packed_input(&aligned, true, 4, small, (&ones_p, &ones_k));
        // SAFETY: `PageAlignedBuffer` upholds alignment, `backing_bytes`, and cache drop order.
        let after = unsafe { device.run_packed_digits_unchecked(&inp_after, 1) }
            .unwrap()
            .unwrap();
        assert_ne!(before, after);
        assert!(after.iter().all(|v| *v == AkitaField::zero()));
    }

    #[test]
    fn metal_packing_dense_covers_capacity_refusal_and_geometry_guards() {
        let device = MetalCoefficientPacking {
            runtime: runtime().unwrap(),
        };
        let (small, ones_c, ones_p, ones_k) = (
            [64, 32, 64, 64, 4096],
            vec![AkitaField::one(); 4096],
            vec![AkitaField::one(); 64],
            [AkitaField::one(); 2],
        );
        let dense_inp = dense_input(&ones_c, None, small, (&ones_p, &ones_k));
        let aligned =
            PageAlignedBuffer::<u8>::from_slice(&pack_signed_digits(&vec![1i8; 4096], 3)).unwrap();
        let packed_inp = packed_input(&aligned, false, 3, small, (&ones_p, &ones_k));
        Device::with_test_allocation_limit(0, || {
            // SAFETY: `device_cache` is `None` and `aligned` upholds backing invariants.
            assert!(unsafe { device.run_dense_unchecked(&dense_inp, 1) }.is_none());
            // SAFETY: `aligned` upholds alignment and `backing_bytes`.
            assert!(unsafe { device.run_packed_digits_unchecked(&packed_inp, 1) }.is_none());
        });

        assert!(compute_geometry(64, 32, 1 << 20, 4097, 4097usize * (1 << 20), 256).is_none());
        assert!(compute_geometry(64, 32, 64, 3, 128, 256).is_none());
    }
}
