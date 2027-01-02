use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::{Arc, OnceLock};

use akita_algebra::ring::cyclotomic::decompose_centering_threshold;
use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_pcs::custom_source::{
    DecomposeFoldDevice, DenseDecomposeFoldInput, DECOMPOSE_FOLD_DEVICE,
};
use jolt_field::{CanonicalEncoding, One};
use jolt_metal::runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary};
use jolt_metal::MetalError;

use crate::metal::capacity::wrap_field_slice;
use crate::metal::relation_prefix::{
    alloc_opt as shared_alloc_opt, metal_error_for, U64_FROM_HALVES_MSL,
};
use crate::AkitaField;

const CONTEXT: &str = "Metal decompose_fold";
const SHADER: &str = include_str!("decompose_fold.metal");
const DENSE_KERNEL: &str = "jolt_dense_fp128_decompose_fold";
const BAND_SIZE: usize = 8;
const MIN_DENSE_OFFLOAD_COEFFS: usize = 1 << 17;
/// Bounded by `dig_buf0[512]`/`dig_buf1[512]` in `decompose_fold.metal`, which the
/// `ring_d`-wide threadgroup indexes by thread id.
const MAX_DENSE_OFFLOAD_RING_D: usize = 512;

struct Runtime {
    device: Device,
    library: ShaderLibrary,
}

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

pub(crate) fn library_spec() -> LibrarySpec {
    LibrarySpec::new()
        .source("akita_u64.metal", U64_FROM_HALVES_MSL)
        .source("metal/decompose_fold.metal", SHADER)
        .kernel(DENSE_KERNEL)
}

fn runtime() -> Result<&'static Runtime, AkitaError> {
    RUNTIME
        .get_or_init(|| {
            let device = Device::system_default().map_err(|e| e.to_string())?;
            let library =
                ShaderLibrary::compile(&device, &library_spec()).map_err(|e| e.to_string())?;
            let _ = library.pipeline(DENSE_KERNEL).map_err(|e| e.to_string())?;
            Ok(Runtime { device, library })
        })
        .as_ref()
        .map_err(|e| AkitaError::InvalidSetup(format!("{CONTEXT}: {e}")))
}

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn compute_block_segs(max_chunk_blocks: usize, base_tgs: usize) -> usize {
    if max_chunk_blocks >= 16 && base_tgs < 512 {
        512usize
            .div_ceil(base_tgs.max(1))
            .min(max_chunk_blocks / 8)
            .clamp(1, 8)
    } else {
        1
    }
}

fn pack_challenges(
    challenges: &[SparseChallenge],
    ring_d: usize,
) -> Option<(Vec<u32>, Vec<u32>, Vec<u64>)> {
    let mut offsets = Vec::with_capacity(challenges.len() + 1);
    let mut terms = Vec::new();
    let mut block_l1 = Vec::with_capacity(challenges.len());
    offsets.push(0u32);
    for ch in challenges {
        if ch.positions.len() != ch.coeffs.len() {
            return None;
        }
        let mut l1 = 0u64;
        for (&pos, &coeff) in ch.positions.iter().zip(ch.coeffs.iter()) {
            if pos as usize >= ring_d || pos > u32::from(u16::MAX) {
                return None;
            }
            l1 = l1.checked_add(i64::from(coeff).unsigned_abs())?;
            terms.push((pos & 0xffff) | ((u32::from(i16::from(coeff) as u16)) << 16));
        }
        block_l1.push(l1);
        offsets.push(u32::try_from(terms.len()).ok()?);
    }
    if terms.is_empty() {
        terms.push(0);
    }
    Some((offsets, terms, block_l1))
}

fn fp128_modulus() -> u128 {
    (-AkitaField::one())
        .to_u128_checked()
        .and_then(|m| m.checked_add(1))
        .unwrap_or(0)
}

fn compute_fp128_decomp_params(
    num_digits: usize,
    log_basis: u32,
) -> Option<([u32; 4], [u32; 6], [u32; 6])> {
    if log_basis == 0 || log_basis > 16 || num_digits == 0 {
        return None;
    }
    let level_count = u32::try_from(num_digits).ok()?;
    let q = fp128_modulus();
    let field_bits = 128 - q.saturating_sub(1).leading_zeros();
    if q == 0
        || level_count.saturating_mul(log_basis) > 128 + log_basis
        || (log_basis == 1 && level_count > field_bits)
    {
        return None;
    }

    let mut bias_nonneg = [0u64; 3];
    for level in 0..level_count {
        let bit = level * log_basis + log_basis - 1;
        *bias_nonneg.get_mut((bit / 64) as usize)? |= 1u64 << (bit % 64);
    }
    let (neg0, borrow0) = bias_nonneg[0].overflowing_sub(q as u64);
    let (partial1, borrow1a) = bias_nonneg[1].overflowing_sub((q >> 64) as u64);
    let (neg1, borrow1b) = partial1.overflowing_sub(u64::from(borrow0));
    let neg2 = bias_nonneg[2].wrapping_sub(u64::from(borrow1a | borrow1b));

    let threshold = decompose_centering_threshold(num_digits, log_basis, q);
    let split64 = |w: [u64; 3]| {
        [
            w[0] as u32,
            (w[0] >> 32) as u32,
            w[1] as u32,
            (w[1] >> 32) as u32,
            w[2] as u32,
            (w[2] >> 32) as u32,
        ]
    };
    Some((
        [
            threshold as u32,
            (threshold >> 32) as u32,
            (threshold >> 64) as u32,
            (threshold >> 96) as u32,
        ],
        split64(bias_nonneg),
        split64([neg0, neg1, neg2]),
    ))
}

pub(crate) struct MetalDecomposeFold {
    runtime: &'static Runtime,
}

impl Debug for MetalDecomposeFold {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MetalDecomposeFold").finish()
    }
}

impl MetalDecomposeFold {
    pub(crate) fn prewarm() {
        if let Err(error) = runtime() {
            tracing::warn!(%error, "Metal decompose_fold unavailable");
        }
    }

    pub(crate) fn offer_to_decompose_fold() {
        if DECOMPOSE_FOLD_DEVICE.get().is_some() {
            return;
        }
        match runtime() {
            Ok(runtime) => {
                let _offered = DECOMPOSE_FOLD_DEVICE
                    .set(Arc::new(Self { runtime }) as Arc<dyn DecomposeFoldDevice>);
            }
            Err(error) => tracing::warn!(%error, "Metal decompose_fold unavailable"),
        }
    }

    /// # Safety
    /// Caller must uphold `DenseDecomposeFoldInput::device_cache`'s backing lifetime and immutability contract.
    #[expect(
        unsafe_code,
        reason = "upholds DenseDecomposeFoldInput::device_cache lifetime contract"
    )]
    unsafe fn run_dense_unchecked(
        &self,
        input: &DenseDecomposeFoldInput<'_>,
        out_chunks: &mut [&mut [i32]],
        min_coeffs: usize,
    ) -> Option<Result<(), AkitaError>> {
        let total_coeffs = input.live_ring_elems.checked_mul(input.ring_d)?;
        let chunk_out_len = input
            .positions_per_block
            .checked_mul(input.num_digits)?
            .checked_mul(input.ring_d)?;
        if total_coeffs < min_coeffs
            || total_coeffs > input.coeffs.len()
            || !(64..=MAX_DENSE_OFFLOAD_RING_D).contains(&input.ring_d)
            || !input.ring_d.is_power_of_two()
            || input.positions_per_block == 0
            || input.num_digits == 0
            || input.chunk_ranges.is_empty()
            || out_chunks.len() != input.chunk_ranges.len()
            || out_chunks.iter().any(|s| s.len() != chunk_out_len)
        {
            return None;
        }
        let (th_u32, nonneg_u32, neg_u32) =
            compute_fp128_decomp_params(input.num_digits, input.log_basis)?;
        let (offsets, terms, block_l1) = pack_challenges(input.challenges, input.ring_d)?;
        let max_digit_abs = 1u64 << (input.log_basis - 1);
        let mut chunk_bounds = Vec::with_capacity(input.chunk_ranges.len() * 2);
        let mut max_chunk_blocks = 0usize;
        for range in input.chunk_ranges {
            if range.start > range.end || range.end > input.challenges.len() {
                return None;
            }
            // Guard `uint ring_idx = b * params.positions_per_block + pos` in MSL against u32 wrap.
            let _ = u32::try_from(range.end.checked_mul(input.positions_per_block)?).ok()?;
            // Each Metal accumulator fits in i32 when the chunk's challenge L1 norm times the maximum digit magnitude does.
            let chunk_l1 = block_l1
                .get(range.start..range.end)?
                .iter()
                .try_fold(0u64, |acc, &l1| acc.checked_add(l1))?;
            if chunk_l1.checked_mul(max_digit_abs)? > i32::MAX as u64 {
                return None;
            }
            max_chunk_blocks = max_chunk_blocks.max(range.end - range.start);
            chunk_bounds.push(u32::try_from(range.start).ok()?);
            chunk_bounds.push(u32::try_from(range.end).ok()?);
        }
        let total_out_len = input.chunk_ranges.len().checked_mul(chunk_out_len)?;
        let digit_bands = input.num_digits.div_ceil(BAND_SIZE);
        let base_tgs = input
            .chunk_ranges
            .len()
            .checked_mul(input.positions_per_block)?
            .checked_mul(digit_bands)?;
        let block_segs = compute_block_segs(max_chunk_blocks, base_tgs);
        let total_tgs = base_tgs.checked_mul(block_segs)?;
        let total_threads = total_tgs.checked_mul(input.ring_d)?;
        let header = [
            u32::try_from(input.ring_d).ok()?,
            u32::try_from(input.positions_per_block).ok()?,
            u32::try_from(input.chunk_ranges.len()).ok()?,
            u32::try_from(input.num_digits).ok()?,
            input.log_basis,
            u32::try_from(input.live_ring_elems).ok()?,
            u32::try_from(block_segs).ok()?,
            u32::try_from(digit_bands).ok()?,
        ];
        let _ = (
            u32::try_from(total_tgs).ok()?,
            u32::try_from(total_threads).ok()?,
        );

        (|| -> Result<Option<()>, AkitaError> {
            let dev = &self.runtime.device;
            let pipeline = self
                .runtime
                .library
                .pipeline(DENSE_KERNEL)
                .map_err(metal_error)?;
            if pipeline.max_total_threads_per_threadgroup() < input.ring_d {
                return Ok(None);
            }
            // Pass full `input.coeffs` so `device_cache` reuses the interior mapping with `prepare_openings`.
            // SAFETY: caller upholds `DenseDecomposeFoldInput::device_cache` lifetime contract.
            let Some(coeffs_input) =
                unsafe { wrap_field_slice(dev, input.coeffs, input.device_cache) }
                    .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let _span = tracing::info_span!(
                "metal_dense_fp128_decompose_fold",
                live_coeffs = total_coeffs,
                ring_d = input.ring_d,
                positions = input.positions_per_block,
                num_digits = input.num_digits,
                block_segs,
            )
            .entered();
            let Some((offsets_buf, terms_buf, bounds_buf, mut out_buf)) =
                shared_alloc_opt(CONTEXT, || {
                    Ok((
                        DeviceBuffer::from_slice(dev, &offsets)?,
                        DeviceBuffer::from_slice(dev, &terms)?,
                        DeviceBuffer::from_slice(dev, &chunk_bounds)?,
                        DeviceBuffer::<i32>::zeroed_unfaulted(dev, total_out_len)?,
                    ))
                })?
            else {
                return Ok(None);
            };
            let (a_start, a_end) = (
                coeffs_input.aligned_start as u64,
                coeffs_input.aligned_end as u64,
            );
            let params = [
                header[0],
                header[1],
                header[2],
                header[3],
                header[4],
                header[5],
                header[6],
                header[7],
                a_start as u32,
                (a_start >> 32) as u32,
                a_end as u32,
                (a_end >> 32) as u32,
                th_u32[0],
                th_u32[1],
                th_u32[2],
                th_u32[3],
                nonneg_u32[0],
                nonneg_u32[1],
                nonneg_u32[2],
                nonneg_u32[3],
                nonneg_u32[4],
                nonneg_u32[5],
                neg_u32[0],
                neg_u32[1],
                neg_u32[2],
                neg_u32[3],
                neg_u32[4],
                neg_u32[5],
            ];

            let mut batch = Batch::new(dev).map_err(metal_error)?;
            // SAFETY: buffer extents, aligned interior ranges, and challenge bounds verified above;
            // `ring_d <= MAX_DENSE_OFFLOAD_RING_D` (checked above) keeps the thread-id indices of
            // the kernel's threadgroup digit buffers in bounds.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[
                        coeffs_input.binding(),
                        Binding::read_only_buffer(&coeffs_input.edge_buf),
                        Binding::read_only_buffer(&offsets_buf),
                        Binding::read_only_buffer(&terms_buf),
                        Binding::read_only_buffer(&bounds_buf),
                        Binding::buffer(&out_buf),
                        Binding::value(&params),
                    ],
                    Grid::linear(total_threads, input.ring_d),
                )
            }
            .map_err(metal_error)?;
            let _ = batch.commit_and_wait().map_err(metal_error)?;
            let read = out_buf.read().map_err(metal_error)?;
            for (dst, src) in out_chunks.iter_mut().zip(read.chunks_exact(chunk_out_len)) {
                dst.copy_from_slice(src);
            }
            Ok(Some(()))
        })()
        .transpose()
    }
}

impl DecomposeFoldDevice for MetalDecomposeFold {
    #[expect(
        unsafe_code,
        reason = "implements unsafe DecomposeFoldDevice::dense_fp128_decompose_fold"
    )]
    unsafe fn dense_fp128_decompose_fold(
        &self,
        input: &DenseDecomposeFoldInput<'_>,
        out_chunks: &mut [&mut [i32]],
    ) -> Option<Result<(), AkitaError>> {
        if input.ring_d > MAX_DENSE_OFFLOAD_RING_D {
            return None;
        }
        // SAFETY: caller upholds `DecomposeFoldDevice::dense_fp128_decompose_fold` contract.
        unsafe { self.run_dense_unchecked(input, out_chunks, MIN_DENSE_OFFLOAD_COEFFS) }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    unsafe_code,
    reason = "tests validate Metal decompose_fold against CPU reference"
)]
mod tests {
    use std::array::from_fn;
    use std::ops::Range;
    use std::slice::from_ref;

    use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
    use akita_algebra::CyclotomicRing;
    use akita_pcs::custom_source::PageAlignedBuffer;
    use jolt_field::{PseudoMersenne, Zero};

    use super::*;

    fn make_challenges(num_blocks: usize, ring_d: usize, mut seed: u64) -> Vec<SparseChallenge> {
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };
        (0..num_blocks)
            .map(|b| {
                let (mut positions, mut coeffs, mut used) =
                    (Vec::new(), Vec::new(), vec![false; ring_d]);
                while positions.len() < 1 + (b % 7) {
                    let p = (next() as usize) % ring_d;
                    if !used[p] {
                        used[p] = true;
                        positions.push(p as u32);
                        let raw = ((next() % 7) as i8) - 3;
                        coeffs.push(if raw == 0 { 1 } else { raw });
                    }
                }
                SparseChallenge {
                    positions: positions.into(),
                    coeffs: coeffs.into(),
                }
            })
            .collect()
    }

    fn cpu_dense_decompose_fold<const D: usize>(
        coeffs: &[AkitaField],
        dims: [usize; 3],
        log_basis: u32,
        challenges: &[SparseChallenge],
        chunk_ranges: &[Range<usize>],
    ) -> Vec<Vec<i32>> {
        let [live_ring_elems, positions_per_block, num_digits] = dims;
        let params = BalancedDecomposePow2Params::<AkitaField>::new(num_digits, log_basis);
        chunk_ranges
            .iter()
            .map(|range| {
                let mut out = vec![0i32; positions_per_block * num_digits * D];
                for b in range.clone() {
                    let ch = &challenges[b];
                    for pos in 0..positions_per_block {
                        let ring_idx = b * positions_per_block + pos;
                        if ring_idx >= live_ring_elems {
                            break;
                        }
                        let ring =
                            CyclotomicRing::<AkitaField, D>::from_coefficients(from_fn(|i| {
                                coeffs[ring_idx * D + i]
                            }));
                        let mut planes = vec![[0i16; D]; num_digits];
                        ring.balanced_decompose_pow2_i16_into(&mut planes, &params);
                        for (&exp, &coeff) in ch.positions.iter().zip(ch.coeffs.iter()) {
                            let (exp, coeff) = (exp as usize, i32::from(coeff));
                            for (d_idx, plane) in planes.iter().enumerate() {
                                for c in 0..D {
                                    let (src_c, sign) = if c >= exp {
                                        (c - exp, coeff)
                                    } else {
                                        (c + D - exp, -coeff)
                                    };
                                    out[(pos * num_digits + d_idx) * D + c] +=
                                        i32::from(plane[src_c]) * sign;
                                }
                            }
                        }
                    }
                }
                out
            })
            .collect()
    }

    fn run_and_check_dense<const D: usize>(
        coeffs_slice: &[AkitaField],
        dims: [usize; 3],
        log_basis: u32,
        challenges: &[SparseChallenge],
        ranges: &[Range<usize>],
        with_cache_hit: bool,
    ) {
        let [live_ring_elems, positions_per_block, num_digits] = dims;
        let device = MetalDecomposeFold {
            runtime: runtime().unwrap(),
        };
        let expected =
            cpu_dense_decompose_fold::<D>(coeffs_slice, dims, log_basis, challenges, ranges);
        let cache = OnceLock::new();
        let input = DenseDecomposeFoldInput {
            coeffs: coeffs_slice,
            device_cache: Some(&cache),
            live_ring_elems,
            ring_d: D,
            positions_per_block,
            num_digits,
            log_basis,
            challenges,
            chunk_ranges: ranges,
        };
        for pass in 0..if with_cache_hit { 2 } else { 1 } {
            let mut gpu_chunks: Vec<Vec<i32>> = ranges
                .iter()
                .map(|_| vec![0x5a5a_5a5a_i32; positions_per_block * num_digits * D])
                .collect();
            let mut out_slices: Vec<&mut [i32]> =
                gpu_chunks.iter_mut().map(Vec::as_mut_slice).collect();
            // SAFETY: `cache` is dropped below before `coeffs_slice`.
            unsafe {
                device
                    .run_dense_unchecked(&input, &mut out_slices, 1)
                    .unwrap()
                    .unwrap();
            }
            if with_cache_hit {
                assert!(cache.get().is_some());
            }
            assert_eq!(
                gpu_chunks, expected,
                "D={D} digits={num_digits} basis={log_basis} pass={pass}"
            );
        }
        drop(cache);
    }

    fn check_dense_for_dim<const D: usize>(
        positions_per_block: usize,
        live_ring_elems: usize,
        num_digits: usize,
        log_basis: u32,
        unaligned_interior: bool,
    ) {
        let threshold = decompose_centering_threshold(num_digits, log_basis, fp128_modulus());
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let max_offset = AkitaField::from_u128_reduced(<AkitaField as PseudoMersenne>::OFFSET);
        let mut seed = 0xcafe_babe_1234_5678u64 ^ (D as u64) ^ (u64::from(log_basis) << 20);
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };
        let total = live_ring_elems * D;
        let raw: Vec<_> = (0..total)
            .map(|i| match i % 11 {
                0 => AkitaField::zero(),
                1 => AkitaField::one(),
                2 => p_minus_1,
                3 => AkitaField::from_u128_reduced(threshold),
                4 => AkitaField::from_u128_reduced(threshold + 1),
                5 => max_offset,
                _ => {
                    let lo = next();
                    AkitaField::from_u128_reduced((u128::from(next()) << 64) | u128::from(lo))
                }
            })
            .collect();
        let backing;
        let coeffs = if unaligned_interior {
            let mut padded = vec![AkitaField::zero(); 19 + total + 31];
            padded[19..19 + total].copy_from_slice(&raw);
            backing = PageAlignedBuffer::<AkitaField>::from_slice(&padded).unwrap();
            &backing.as_slice()[19..19 + total]
        } else {
            &raw[..]
        };
        let num_blocks = live_ring_elems.div_ceil(positions_per_block);
        let challenges = make_challenges(num_blocks, D, 0xface_0007 ^ (D as u64));
        let ranges: Vec<Range<usize>> = if num_blocks >= 2 {
            vec![0..(num_blocks / 2), (num_blocks / 2)..num_blocks, 0..0]
        } else {
            std::iter::once(0..num_blocks).collect()
        };
        run_and_check_dense::<D>(
            coeffs,
            [live_ring_elems, positions_per_block, num_digits],
            log_basis,
            &challenges,
            &ranges,
            unaligned_interior,
        );
    }

    #[test]
    fn metal_dense_fp128_decompose_fold_matches_cpu_across_dims_bases_and_atomics() {
        check_dense_for_dim::<64>(4, 75, 16, 8, true);
        // The 63 live rings below form 16-block chunks that exercise the atomic merge.
        assert!(compute_block_segs(32, 2 * 16usize.div_ceil(BAND_SIZE)) > 1);
        check_dense_for_dim::<128>(2, 63, 16, 4, true);
        check_dense_for_dim::<512>(4, 80, 16, 8, true);
        check_dense_for_dim::<512>(2, 9, 13, 10, false);
        check_dense_for_dim::<64>(2, 17, 128, 1, false);
        check_dense_for_dim::<64>(2, 13, 8, 16, false);

        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let empty_ch = vec![
            SparseChallenge {
                positions: Vec::new().into(),
                coeffs: Vec::new().into()
            };
            4
        ];
        run_and_check_dense::<64>(
            &vec![p_minus_1; 8 * 64],
            [8, 2, 16],
            8,
            &empty_ch,
            from_ref(&(0..4)),
            false,
        );
    }

    #[test]
    fn metal_dense_fp128_decompose_fold_declines_on_capacity_and_guards() {
        let device = MetalDecomposeFold {
            runtime: runtime().unwrap(),
        };
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let check_declined = |coeffs: &[AkitaField],
                              dims: [usize; 4],
                              log_basis: u32,
                              challenges: &[SparseChallenge],
                              range: Range<usize>,
                              limit: Option<usize>| {
            let [live_ring_elems, ring_d, positions_per_block, num_digits] = dims;
            let ranges = [range];
            let input = DenseDecomposeFoldInput {
                coeffs,
                device_cache: None,
                live_ring_elems,
                ring_d,
                positions_per_block,
                num_digits,
                log_basis,
                challenges,
                chunk_ranges: &ranges,
            };
            let mut out = vec![0i32; positions_per_block * num_digits * ring_d];
            let mut call = || {
                // SAFETY: `device_cache` is `None`.
                unsafe { device.run_dense_unchecked(&input, &mut [&mut out], 1) }
            };
            let got = if let Some(b) = limit {
                Device::with_test_allocation_limit(b, call)
            } else {
                call()
            };
            assert!(got.is_none());
        };

        let ch64 = make_challenges(2, 64, 0x5555_6666);
        let coeffs64 = vec![p_minus_1; 4 * 64];
        check_declined(&coeffs64, [4, 64, 2, 16], 8, &ch64, 0..2, Some(0));
        let ch1024 = make_challenges(1, 1024, 0x7777);
        check_declined(
            &vec![AkitaField::one(); 1024],
            [1, 1024, 1, 16],
            8,
            &ch1024,
            0..1,
            None,
        );
        // Signed i32 accumulator overflow (`512 * 255 * 32768 > i32::MAX`) declines cleanly.
        let heavy_ch = vec![
            SparseChallenge {
                positions: vec![0, 1].into(),
                coeffs: vec![127, -128].into()
            };
            512
        ];
        check_declined(
            &vec![p_minus_1; 512 * 64],
            [512, 64, 1, 8],
            16,
            &heavy_ch,
            0..512,
            None,
        );
        // `range.end * positions_per_block > u32::MAX` declines cleanly before dispatch.
        let n_blocks = (1usize << 16) + 1;
        let wrap_ch = vec![
            SparseChallenge {
                positions: Vec::new().into(),
                coeffs: Vec::new().into()
            };
            n_blocks
        ];
        check_declined(
            &coeffs64,
            [4, 64, 1 << 16, 1],
            8,
            &wrap_ch,
            0..n_blocks,
            None,
        );
    }
}
