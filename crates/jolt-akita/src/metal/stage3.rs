use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use akita_error::AkitaError;
use akita_pcs::custom_source::{
    Stage3ContractCoeffsInput, Stage3ContractIndicesInput, Stage3SetupDevice, STAGE3_SETUP_DEVICE,
};
use akita_types::AkitaExpandedSetup;
use jolt_metal::runtime::{Batch, Binding, DeviceBuffer, Grid, LibrarySpec};
use jolt_metal::MetalError;

use crate::metal::capacity::wrap_field_slice;
use crate::metal::relation_prefix::{
    alloc_opt as shared_alloc_opt, field_library_spec, get_field_runtime, invalid_shape_for,
    metal_error_for, FieldRuntime,
};
use crate::AkitaField;

const CONTEXT: &str = "Metal stage3";
const SHADER: &str = include_str!("stage3.metal");
const KERNELS: [&str; 3] = [
    "jolt_stage3_contract_coeffs",
    "jolt_stage3_contract_coeffs_reduce",
    "jolt_stage3_contract_indices",
];
/// Bounded by `tg_eq[1024]` in `stage3.metal`.
const MAX_COEFF_LEN: usize = 1024;
const MIN_OFFLOAD_ELEMS: usize = 1 << 17;

type Runtime = FieldRuntime<3>;

static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

pub(crate) fn library_spec() -> LibrarySpec {
    field_library_spec("metal/stage3.metal", SHADER, &KERNELS)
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

fn encode_params(fields: [usize; 6], aligned: [u64; 2]) -> Option<[u32; 10]> {
    Some([
        u32::try_from(fields[0]).ok()?,
        u32::try_from(fields[1]).ok()?,
        u32::try_from(fields[2]).ok()?,
        u32::try_from(fields[3]).ok()?,
        u32::try_from(fields[4]).ok()?,
        u32::try_from(fields[5]).ok()?,
        aligned[0] as u32,
        (aligned[0] >> 32) as u32,
        aligned[1] as u32,
        (aligned[1] >> 32) as u32,
    ])
}

/// Device pin of one setup's shared matrix. The cache is declared first, so it
/// drops before the owner that keeps the immutable matrix alive.
struct SetupPin {
    cache: OnceLock<Box<dyn Any + Send + Sync>>,
    owner: Arc<AkitaExpandedSetup<AkitaField>>,
}

pub(crate) struct MetalStage3 {
    runtime: &'static Runtime,
    /// The last setup's pin, reused while Stage 3 keeps naming that setup.
    last_pin: Mutex<Option<Arc<SetupPin>>>,
}

impl MetalStage3 {
    fn new(runtime: &'static Runtime) -> Self {
        Self {
            runtime,
            last_pin: Mutex::new(None),
        }
    }

    pub(crate) fn prewarm() {
        if let Err(error) = runtime() {
            tracing::warn!(%error, "Metal stage3 unavailable");
        }
    }

    pub(crate) fn offer_to_stage3() {
        if STAGE3_SETUP_DEVICE.get().is_some() {
            return;
        }
        match runtime() {
            Ok(runtime) => {
                let _offered = STAGE3_SETUP_DEVICE
                    .set(Arc::new(Self::new(runtime)) as Arc<dyn Stage3SetupDevice>);
            }
            Err(error) => tracing::warn!(%error, "Metal stage3 unavailable"),
        }
    }

    /// The pin of `setup_coeffs` when it is the whole shared matrix of `owner`.
    fn setup_pin(
        &self,
        setup_coeffs: &[AkitaField],
        owner: Option<&Arc<AkitaExpandedSetup<AkitaField>>>,
    ) -> Option<Arc<SetupPin>> {
        let owner = owner?;
        let matrix = owner.shared_matrix().as_field_slice();
        if matrix.as_ptr() != setup_coeffs.as_ptr() || matrix.len() != setup_coeffs.len() {
            return None;
        }
        let mut slot = self.last_pin.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pin) = slot.as_ref().filter(|pin| Arc::ptr_eq(&pin.owner, owner)) {
            return Some(Arc::clone(pin));
        }
        let pin = Arc::new(SetupPin {
            cache: OnceLock::new(),
            owner: Arc::clone(owner),
        });
        *slot = Some(Arc::clone(&pin));
        Some(pin)
    }

    #[expect(
        unsafe_code,
        reason = "wraps the setup matrix and dispatches validated kernels"
    )]
    fn run_contract_coeffs(
        &self,
        input: &Stage3ContractCoeffsInput<'_>,
        min_elems: usize,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        let total_elems = input.required_rows.checked_mul(input.coefficient_len)?;
        if total_elems < min_elems
            || input.required_rows == 0
            || input.coefficient_len == 0
            || input.coefficient_len > MAX_COEFF_LEN
            || !input.coefficient_len.is_power_of_two()
            || input.index_weights.len() < input.required_rows
            || input.setup_coeffs.len() < total_elems
        {
            return None;
        }
        (|| -> Result<Option<Vec<AkitaField>>, AkitaError> {
            let dev = &self.runtime.device;
            let stage1 = self
                .runtime
                .library
                .pipeline(&self.runtime.kernels[0])
                .map_err(metal_error)?;
            let stage2 = self
                .runtime
                .library
                .pipeline(&self.runtime.kernels[1])
                .map_err(metal_error)?;

            let mut tg_size = input
                .coefficient_len
                .min(256)
                .min(stage1.max_total_threads_per_threadgroup());
            tg_size = (tg_size.next_power_of_two() >> usize::from(!tg_size.is_power_of_two()))
                .min(input.coefficient_len);
            let reduce_tg = stage2
                .max_total_threads_per_threadgroup()
                .min(256)
                .min(input.coefficient_len);
            if tg_size == 0 || reduce_tg == 0 || !input.coefficient_len.is_multiple_of(tg_size) {
                return Ok(None);
            }
            let coeff_tiles = input.coefficient_len / tg_size;
            let want_segs = 1024usize.div_ceil(coeff_tiles.max(1)).clamp(1, 512);
            let seg_rows = input
                .required_rows
                .div_ceil(want_segs)
                .max(64)
                .min(input.required_rows);
            let num_segments = input.required_rows.div_ceil(seg_rows).max(1);
            let (Some(total_tgs), Some(partial_len), Some(seg_span)) = (
                num_segments.checked_mul(coeff_tiles),
                num_segments.checked_mul(input.coefficient_len),
                seg_rows.checked_mul(num_segments),
            ) else {
                return Ok(None);
            };
            let Some(total_threads) = total_tgs.checked_mul(tg_size) else {
                return Ok(None);
            };
            if ![total_tgs, total_threads, input.required_rows, seg_span]
                .into_iter()
                .all(|v| u32::try_from(v).is_ok())
            {
                return Ok(None);
            }

            let pin = self.setup_pin(input.setup_coeffs, input.owner);
            // SAFETY: a pin's cache belongs to its owner's shared matrix, which is
            // `setup_coeffs`; the owner keeps that immutable matrix alive and drops
            // after the cache.
            let Some(setup_buf) = unsafe {
                wrap_field_slice(dev, input.setup_coeffs, pin.as_ref().map(|pin| &pin.cache))
            }
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let _span = tracing::info_span!(
                "metal_stage3_contract_coeffs",
                rows = input.required_rows,
                coeff_len = input.coefficient_len,
                segments = num_segments,
                zero_copy = setup_buf.is_zero_copy(),
            )
            .entered();

            let weights = input
                .index_weights
                .get(..input.required_rows)
                .ok_or_else(|| invalid_shape_for(CONTEXT))?;
            let Some((weights_buf, partial_buf, mut out_buf)) = alloc_opt(|| {
                Ok((
                    DeviceBuffer::from_slice(dev, weights)?,
                    DeviceBuffer::<AkitaField>::zeroed_unfaulted(dev, partial_len)?,
                    DeviceBuffer::<AkitaField>::zeroed_unfaulted(dev, input.coefficient_len)?,
                ))
            })?
            else {
                return Ok(None);
            };
            let Some(params) = encode_params(
                [
                    input.coefficient_len,
                    input.required_rows,
                    seg_rows,
                    num_segments,
                    coeff_tiles,
                    1,
                ],
                [setup_buf.aligned_start as u64, setup_buf.aligned_end as u64],
            ) else {
                return Ok(None);
            };

            let mut batch = Batch::new(dev).map_err(metal_error)?;
            // SAFETY: Buffer lengths, aligned interior ranges, and grid bounds are verified above.
            unsafe {
                batch
                    .dispatch_unchecked(
                        stage1,
                        &[
                            setup_buf.binding(),
                            Binding::read_only_buffer(&setup_buf.edge_buf),
                            Binding::read_only_buffer(&weights_buf),
                            Binding::buffer(&partial_buf),
                            Binding::value(&params),
                        ],
                        Grid::linear(total_threads, tg_size),
                    )
                    .map_err(metal_error)?;
                batch
                    .dispatch_unchecked(
                        stage2,
                        &[
                            Binding::read_only_buffer(&partial_buf),
                            Binding::buffer(&out_buf),
                            Binding::value(&params),
                        ],
                        Grid::linear(input.coefficient_len, reduce_tg),
                    )
                    .map_err(metal_error)?;
            }
            let _ = batch.commit_and_wait().map_err(metal_error)?;
            Ok(Some(out_buf.read().map_err(metal_error)?.to_vec()))
        })()
        .transpose()
    }

    #[expect(
        unsafe_code,
        reason = "wraps the setup matrix and dispatches validated kernels"
    )]
    fn run_contract_indices(
        &self,
        input: &Stage3ContractIndicesInput<'_>,
        min_elems: usize,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        let total_elems = input.rows.checked_mul(input.coefficient_len)?;
        if total_elems < min_elems
            || input.rows == 0
            || input.coefficient_len == 0
            || input.coefficient_len > MAX_COEFF_LEN
            || !input.coefficient_len.is_power_of_two()
            || input.coefficient_eq.len() != input.coefficient_len
            || input.setup_coeffs.len() < total_elems
        {
            return None;
        }
        (|| -> Result<Option<Vec<AkitaField>>, AkitaError> {
            let dev = &self.runtime.device;
            let pipeline = self
                .runtime
                .library
                .pipeline(&self.runtime.kernels[2])
                .map_err(metal_error)?;
            let max_tg = pipeline.max_total_threads_per_threadgroup().min(256);
            let tg_size = max_tg.next_power_of_two() >> usize::from(!max_tg.is_power_of_two());
            let group_threads = input.coefficient_len.min(64).min(tg_size);
            if tg_size == 0
                || group_threads == 0
                || !tg_size.is_multiple_of(group_threads)
                || !input.coefficient_len.is_multiple_of(group_threads)
            {
                return Ok(None);
            }
            let rows_per_tg = tg_size / group_threads;
            let num_tgs = input.rows.div_ceil(rows_per_tg);
            let (Some(total_threads), Some(row_span)) = (
                num_tgs.checked_mul(tg_size),
                num_tgs.checked_mul(rows_per_tg),
            ) else {
                return Ok(None);
            };
            if ![input.rows, num_tgs, total_threads, row_span]
                .into_iter()
                .all(|v| u32::try_from(v).is_ok())
            {
                return Ok(None);
            }

            let pin = self.setup_pin(input.setup_coeffs, input.owner);
            // SAFETY: as in `run_contract_coeffs`.
            let Some(setup_buf) = unsafe {
                wrap_field_slice(dev, input.setup_coeffs, pin.as_ref().map(|pin| &pin.cache))
            }
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let _span = tracing::info_span!(
                "metal_stage3_contract_indices",
                rows = input.rows,
                coeff_len = input.coefficient_len,
                group_threads,
                zero_copy = setup_buf.is_zero_copy(),
            )
            .entered();

            let Some((eq_buf, mut out_buf)) = alloc_opt(|| {
                Ok((
                    DeviceBuffer::from_slice(dev, input.coefficient_eq)?,
                    DeviceBuffer::<AkitaField>::zeroed_unfaulted(dev, input.rows)?,
                ))
            })?
            else {
                return Ok(None);
            };
            let Some(params) = encode_params(
                [input.coefficient_len, input.rows, 1, 1, 1, group_threads],
                [setup_buf.aligned_start as u64, setup_buf.aligned_end as u64],
            ) else {
                return Ok(None);
            };

            let mut batch = Batch::new(dev).map_err(metal_error)?;
            // SAFETY: Buffer lengths, aligned interior ranges, and grid bounds are verified above.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[
                        setup_buf.binding(),
                        Binding::read_only_buffer(&setup_buf.edge_buf),
                        Binding::read_only_buffer(&eq_buf),
                        Binding::buffer(&out_buf),
                        Binding::value(&params),
                    ],
                    Grid::linear(total_threads, tg_size),
                )
            }
            .map_err(metal_error)?;
            let _ = batch.commit_and_wait().map_err(metal_error)?;
            Ok(Some(out_buf.read().map_err(metal_error)?.to_vec()))
        })()
        .transpose()
    }
}

impl Stage3SetupDevice for MetalStage3 {
    fn contract_coefficients(
        &self,
        input: &Stage3ContractCoeffsInput<'_>,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        self.run_contract_coeffs(input, MIN_OFFLOAD_ELEMS)
    }

    fn contract_indices(
        &self,
        input: &Stage3ContractIndicesInput<'_>,
    ) -> Option<Result<Vec<AkitaField>, AkitaError>> {
        self.run_contract_indices(input, MIN_OFFLOAD_ELEMS)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests validate Metal stage3 contractions against CPU reference"
)]
mod tests {
    use akita_params::SetupMatrixCapacity;
    use akita_pcs::custom_source::PageAlignedBuffer;
    use akita_pcs::AkitaProverSetup;
    use jolt_field::{CanonicalEncoding, One, PseudoMersenne, Ring, Zero};
    use jolt_metal::runtime::Device;

    use super::*;

    fn cpu_contract_coeffs(
        setup: &[AkitaField],
        coeff_len: usize,
        required_rows: usize,
        weights: &[AkitaField],
    ) -> Vec<AkitaField> {
        let mut out = vec![AkitaField::zero(); coeff_len];
        for (r, &w) in weights.iter().enumerate().take(required_rows) {
            for (dst, &s) in out
                .iter_mut()
                .zip(&setup[r * coeff_len..(r + 1) * coeff_len])
            {
                *dst += w * s;
            }
        }
        out
    }

    fn cpu_contract_indices(
        setup: &[AkitaField],
        coeff_len: usize,
        rows: usize,
        eq: &[AkitaField],
    ) -> Vec<AkitaField> {
        (0..rows)
            .map(|r| {
                setup[r * coeff_len..(r + 1) * coeff_len]
                    .iter()
                    .zip(eq)
                    .fold(AkitaField::zero(), |acc, (&s, &e)| acc + s * e)
            })
            .collect()
    }

    #[test]
    fn metal_stage3_contractions_match_cpu_across_dims_and_extremes() {
        let device = MetalStage3::new(runtime().unwrap());
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let max_offset = AkitaField::from_u128_reduced(<AkitaField as PseudoMersenne>::OFFSET);
        let mut seed = 0x51a3_0001_u64;
        let mut next_f = || {
            let mut step = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                seed
            };
            let lo = step();
            AkitaField::from_u128_reduced((u128::from(step()) << 64) | u128::from(lo))
        };

        for &(coeff_len, rows, required_rows, unaligned_interior) in &[
            (1usize, 300usize, 197usize, false),
            (4, 333, 197, false),
            (64, 1, 1, false),
            (128, 300, 250, true),
            (512, 160, 137, true),
            (1024, 64, 51, true),
        ] {
            let total = rows * coeff_len;
            let raw_setup: Vec<_> = (0..total)
                .map(|i| match i % 11 {
                    0 => AkitaField::zero(),
                    1 => AkitaField::one(),
                    2 => p_minus_1,
                    3 => max_offset,
                    _ => next_f(),
                })
                .collect();
            let weights: Vec<_> = (0..rows)
                .map(|i| match i % 7 {
                    0 => AkitaField::zero(),
                    1 => p_minus_1,
                    _ => next_f(),
                })
                .collect();
            let eq: Vec<_> = (0..coeff_len)
                .map(|i| match i % 5 {
                    0 => AkitaField::zero(),
                    1 => p_minus_1,
                    _ => next_f(),
                })
                .collect();
            let aligned_backing;
            let setup_slice = if unaligned_interior {
                let mut padded = vec![AkitaField::zero(); 23 + total + 29];
                padded[23..23 + total].copy_from_slice(&raw_setup);
                aligned_backing = PageAlignedBuffer::<AkitaField>::from_slice(&padded).unwrap();
                &aligned_backing.as_slice()[23..23 + total]
            } else {
                &raw_setup[..]
            };
            let coeff_input = Stage3ContractCoeffsInput {
                setup_coeffs: setup_slice,
                owner: None,
                coefficient_len: coeff_len,
                required_rows,
                index_weights: &weights,
            };
            let idx_input = Stage3ContractIndicesInput {
                setup_coeffs: setup_slice,
                owner: None,
                coefficient_len: coeff_len,
                rows,
                coefficient_eq: &eq,
            };
            let (exp_c, exp_i) = (
                cpu_contract_coeffs(setup_slice, coeff_len, required_rows, &weights),
                cpu_contract_indices(setup_slice, coeff_len, rows, &eq),
            );
            assert_eq!(
                device
                    .run_contract_coeffs(&coeff_input, 1)
                    .unwrap()
                    .unwrap(),
                exp_c
            );
            assert_eq!(
                device.run_contract_indices(&idx_input, 1).unwrap().unwrap(),
                exp_i
            );
        }
    }

    #[test]
    fn metal_stage3_pins_an_owned_setup_once() {
        let device = MetalStage3::new(runtime().unwrap());
        let setup = AkitaProverSetup::<AkitaField>::generate_with_capacity(
            1,
            1,
            SetupMatrixCapacity {
                num_field_elements: 1 << 13,
            },
        )
        .unwrap();
        let owner = Some(&setup.expanded);
        let matrix = setup.expanded.shared_matrix().as_field_slice();
        let (coeff_len, rows) = (64, matrix.len() / 64);
        let weights: Vec<_> = (0..rows)
            .map(|i| AkitaField::from_u64(3 * i as u64 + 1))
            .collect();
        let eq: Vec<_> = (0..coeff_len)
            .map(|i| AkitaField::from_u64(5 * i as u64 + 2))
            .collect();
        let pinned = || device.last_pin.lock().unwrap().clone().unwrap();

        let coeff_input = Stage3ContractCoeffsInput {
            setup_coeffs: matrix,
            owner,
            coefficient_len: coeff_len,
            required_rows: rows,
            index_weights: &weights,
        };
        assert_eq!(
            device
                .run_contract_coeffs(&coeff_input, 1)
                .unwrap()
                .unwrap(),
            cpu_contract_coeffs(matrix, coeff_len, rows, &weights)
        );
        let pin = pinned();
        assert!(pin.cache.get().is_some());

        let idx_input = Stage3ContractIndicesInput {
            setup_coeffs: matrix,
            owner,
            coefficient_len: coeff_len,
            rows,
            coefficient_eq: &eq,
        };
        assert_eq!(
            device.run_contract_indices(&idx_input, 1).unwrap().unwrap(),
            cpu_contract_indices(matrix, coeff_len, rows, &eq)
        );
        assert!(Arc::ptr_eq(&pin, &pinned()));
        assert!(device.setup_pin(&matrix[1..], owner).is_none());
    }

    #[test]
    fn metal_stage3_handles_uniform_extremes_capacity_refusal_and_invalid_shapes() {
        let device = MetalStage3::new(runtime().unwrap());
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        fn make_inputs<'a>(
            setup: &'a [AkitaField],
            coeff_len: usize,
            rows: usize,
            weights: &'a [AkitaField],
            eq: &'a [AkitaField],
        ) -> (
            Stage3ContractCoeffsInput<'a>,
            Stage3ContractIndicesInput<'a>,
        ) {
            (
                Stage3ContractCoeffsInput {
                    setup_coeffs: setup,
                    owner: None,
                    coefficient_len: coeff_len,
                    required_rows: rows,
                    index_weights: weights,
                },
                Stage3ContractIndicesInput {
                    setup_coeffs: setup,
                    owner: None,
                    coefficient_len: coeff_len,
                    rows,
                    coefficient_eq: eq,
                },
            )
        }

        let (weights, eq) = (vec![p_minus_1; 130], vec![p_minus_1; 128]);
        for val in [AkitaField::zero(), p_minus_1] {
            let setup = vec![val; 130 * 128];
            let (ci, ii) = make_inputs(&setup, 128, 130, &weights, &eq);
            assert_eq!(
                device.run_contract_coeffs(&ci, 1).unwrap().unwrap(),
                cpu_contract_coeffs(&setup, 128, 130, &weights)
            );
            assert_eq!(
                device.run_contract_indices(&ii, 1).unwrap().unwrap(),
                cpu_contract_indices(&setup, 128, 130, &eq)
            );
        }

        let setup = vec![AkitaField::from_u64(5); 64 * 64];
        let (ci, ii) = make_inputs(&setup, 64, 64, &weights[..64], &eq[..64]);
        Device::with_test_allocation_limit(0, || {
            assert!(device.run_contract_coeffs(&ci, 1).is_none());
            assert!(device.run_contract_indices(&ii, 1).is_none());
        });

        for bad_len in [2048usize, 96usize] {
            let (bad_setup, bad_eq) = (
                vec![AkitaField::one(); bad_len],
                vec![AkitaField::one(); bad_len],
            );
            let (bad_ci, bad_ii) = make_inputs(&bad_setup, bad_len, 1, &weights[..1], &bad_eq);
            assert!(device.run_contract_coeffs(&bad_ci, 1).is_none());
            assert!(device.run_contract_indices(&bad_ii, 1).is_none());
        }
    }
}
