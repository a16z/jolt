//! Shared donor histogram preparation; current CPU kernels own all rounds/claims.
use std::mem::MaybeUninit;
use std::sync::Arc;

use bytemuck_derive::NoUninit;
use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
use jolt_poly::EqPolynomial;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::HammingWeightClaimReduction;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};

use super::booleanity::OptimizedBooleanityAddress;
use super::hamming_weight_claim_reduction::OptimizedHammingWeightClaimReduction;
use super::metal_rows::ResidentInstructionRows;
use super::one_hot_histograms::{add_tail, HistogramInput, HistogramRow};
use crate::instruction_rows::InstructionCycleRow;
use crate::{KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

type F = AkitaField;
const THREADS: usize = 256;
const RADIX: usize = 256;
/// Byte columns one pass over the rows accumulates: 6 * 256 bins of five
/// words are 30,720 bytes of threadgroup memory.
const TILE: usize = 6;
const MAX_BLOCKS: usize = 4096;
/// Covers the partials of a full tile over `MAX_BLOCKS` blocks (96 MiB).
const BUDGET: usize = 112 << 20;
const MIN_PREFIX: usize = 1 << 16;
const KERNELS: [&str; 2] = ["onehot_histogram_tile", "onehot_histogram_finalize"];

/// Accumulate adjacent four-bit selectors together, as the CPU paired
/// histogram does. Project the small completed byte tables back to the
/// original column order instead of doubling the GPU's atomic updates.
struct HistogramColumns {
    physical: Vec<[u32; 2]>,
    logical: Vec<(usize, u32, bool)>,
}

impl HistogramColumns {
    fn new(input: &HistogramInput<'_, F>) -> Option<Self> {
        let bits = match input.radix {
            16 => 4,
            256 => 8,
            _ => return None,
        };
        let mut physical = Vec::new();
        let mut logical = Vec::new();
        for selector in input.selectors.ordered() {
            let [word, shift] = selector.metal(bits)?;
            if shift % bits as u32 != 0 {
                return None;
            }
            let byte = [word, shift & !7];
            let index = physical
                .iter()
                .position(|value| *value == byte)
                .unwrap_or_else(|| {
                    physical.push(byte);
                    physical.len() - 1
                });
            logical.push((index, shift & 7, word == 3));
        }
        (!logical.is_empty()).then_some(Self { physical, logical })
    }

    fn project(&self, bytes: &[F], radix: usize) -> Vec<Vec<F>> {
        self.logical
            .iter()
            .map(|&(index, shift, keep_zero)| {
                let byte = &bytes[index * RADIX..(index + 1) * RADIX];
                if radix == RADIX {
                    return byte.to_vec();
                }
                let mut output = vec![F::zero(); radix];
                for (digit, &weight) in byte.iter().enumerate() {
                    let digit = (digit >> shift) & (radix - 1);
                    if digit != 0 || keep_zero {
                        output[digit] += weight;
                    }
                }
                output
            })
            .collect()
    }
}

pub(crate) struct MetalHistogramAddress(Arc<HistogramGpu>);
pub(crate) struct MetalHistogramHamming(Arc<HistogramGpu>);
struct HistogramGpu {
    device: Device,
    library: ShaderLibrary,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct TerminalRows {
    owner: Arc<ResidentInstructionRows>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: RandomAccessRows,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    tail: HistogramRow,
    prefix: usize,
    cycles: usize,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Params {
    prefix: u32,
    blocks: u32,
    inner: u32,
    columns: u32,
    first: u32,
}

impl MetalHistogramAddress {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec
            .source("one_hot_atomic.metal", include_str!("one_hot_atomic.metal"))
            .source(
                "one_hot_selectors.metal",
                include_str!("one_hot_selectors.metal"),
            )
            .source("histogram_tile", &format!("#define HISTOGRAM_TILE {TILE}"))
            .source(
                "metal_histograms.metal",
                include_str!("metal_histograms.metal"),
            );
        for name in KERNELS {
            spec = spec.instantiate::<F>(name);
        }
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self(Arc::new(HistogramGpu { device, library })))
    }
    pub(crate) fn hamming(&self) -> MetalHistogramHamming {
        MetalHistogramHamming(Arc::clone(&self.0))
    }
}

impl PrepareKernel<F, BooleanityAddressPhase<F>> for MetalHistogramAddress {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        OptimizedBooleanityAddress::prepare_with_histogram(
            session,
            witness,
            inputs,
            |session, witness, input| {
                if !self.0.admits(input).map_err(compute_error)? {
                    return Ok(None);
                }
                let Some(source) = witness.random_access() else {
                    return Ok(None);
                };
                let cycles = 1usize << input.point.len();
                let Some(rows) = InstructionCycleRow::cached(session, witness, cycles) else {
                    return Ok(None);
                };
                if rows.prefix_len() < MIN_PREFIX {
                    return Ok(None);
                }
                let owner = ResidentInstructionRows::shared(session, &rows)?;
                let terminal = TerminalRows {
                    owner,
                    source,
                    cycles,
                    prefix: rows.prefix_len(),
                    tail: HistogramRow::from(&rows[rows.prefix_len()]),
                };
                let masses = self
                    .0
                    .run(&terminal.owner, terminal.prefix, &terminal.tail, input)
                    .map_err(compute_error)?;
                if masses.is_some() {
                    session.park(terminal);
                }
                Ok(masses)
            },
        )
    }
}
impl PrepareKernel<F, HammingWeightClaimReduction<F>> for MetalHistogramHamming {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, HammingWeightClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = HammingWeightClaimReduction<F>>>, KernelError<F>>
    {
        // Consume even on CPU fallback: no orphan retention to the proof end.
        let terminal = session.take::<TerminalRows>();
        OptimizedHammingWeightClaimReduction::prepare_with_histogram(
            session,
            witness,
            inputs,
            |_, witness, input| {
                let Some(terminal) = terminal else {
                    return Ok(None);
                };
                let Some(source) = witness.random_access() else {
                    return Ok(None);
                };
                if !source.same_source(&terminal.source)
                    || terminal.cycles != 1usize << input.point.len()
                {
                    return Err(KernelError::InvariantViolation {
                        reason: "histogram carry changed trace/preprocessing/domain",
                    });
                }
                if !self.0.admits(input).map_err(compute_error)? {
                    return Ok(None);
                }
                self.0
                    .run(&terminal.owner, terminal.prefix, &terminal.tail, input)
                    .map_err(|error| compute_error(error).into())
            },
        )
    }
}

impl HistogramGpu {
    fn admits(&self, input: &HistogramInput<'_, F>) -> Result<bool, MetalError> {
        if input.point.len() > 27 || input.point.is_empty() {
            return Ok(false);
        }
        if HistogramColumns::new(input).is_none() {
            return Ok(false);
        }
        for name in KERNELS {
            let p = self.library.pipeline(&host_name::<F>(name))?;
            if p.thread_execution_width() != 32
                || p.max_total_threads_per_threadgroup() < THREADS
                || p.static_threadgroup_memory_length()
                    > self.device.limits().max_threadgroup_memory_length
            {
                return Ok(false);
            }
        }
        match self.device.check_additional_peak(BUDGET) {
            Ok(()) => Ok(true),
            Err(MetalError::CapacityExceeded { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }
    fn run(
        &self,
        owner: &ResidentInstructionRows,
        prefix: usize,
        tail: &HistogramRow,
        input: &HistogramInput<'_, F>,
    ) -> Result<Option<Vec<Vec<F>>>, MetalError> {
        let guard = owner.resident_only()?;
        let Some(rows) = guard.as_ref() else {
            return Ok(None);
        };
        if rows.prefix.len() != prefix {
            return Err(invalid("histogram resident prefix changed"));
        }
        let inner_log = input.point.len().min(15);
        let split = input.point.len() - inner_log;
        let inner = 1usize << inner_log;
        let blocks = prefix.div_ceil(inner);
        if blocks > MAX_BLOCKS {
            return Ok(None);
        }
        let projection =
            HistogramColumns::new(input).ok_or_else(|| invalid("invalid histogram selector"))?;
        let columns = projection.physical.len();
        let partial_len = blocks * TILE * RADIX;
        let output_len = columns
            .checked_mul(RADIX)
            .ok_or_else(|| invalid("histogram output overflow"))?;
        let bytes = (partial_len + output_len + inner + (1 << split))
            .checked_mul(size_of::<F>())
            .and_then(|n| n.checked_add(columns * size_of::<[u32; 2]>()))
            .ok_or_else(|| invalid("histogram allocation overflow"))?;
        if bytes > BUDGET {
            return Ok(None);
        }
        let _span = tracing::info_span!(
            "metal_onehot_histogram",
            prefix = prefix,
            columns,
            radix = input.radix,
            logical_columns = projection.logical.len(),
            blocks,
            row_upload_bytes = 0,
            workspace_bytes = bytes,
            retained_row_bytes = rows.prefix.len() * 32
        )
        .entered();
        let e_in = DeviceBuffer::from_slice(
            &self.device,
            &EqPolynomial::<F>::evals(&input.point[split..], None),
        )?;
        let e_out = DeviceBuffer::from_slice(
            &self.device,
            &EqPolynomial::<F>::evals(&input.point[..split], None),
        )?;
        let selectors = DeviceBuffer::from_slice(&self.device, &projection.physical)?;
        let partials = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.device, partial_len)?;
        let output = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.device, output_len)?;
        let params: Vec<_> = (0..columns)
            .step_by(TILE)
            .map(|first| {
                Ok(Params {
                    prefix: u32::try_from(prefix)
                        .map_err(|_| invalid("histogram prefix overflow"))?,
                    blocks: blocks as u32,
                    inner: inner as u32,
                    columns: u32::try_from(columns)
                        .map_err(|_| invalid("histogram column overflow"))?,
                    first: first as u32,
                })
            })
            .collect::<Result<_, MetalError>>()?;
        let tile = self.library.pipeline(&host_name::<F>(KERNELS[0]))?;
        let finalize = self.library.pipeline(&host_name::<F>(KERNELS[1]))?;
        let mut batch = Batch::new(&self.device)?;
        for p in &params {
            if blocks != 0 {
                // SAFETY: full threadgroups initialize all bins and every partial;
                // prefix guards prevent padded source reads. Params and owners outlive Batch.
                unsafe {
                    batch.dispatch_unchecked(
                        tile,
                        &[
                            Binding::buffer(&rows.prefix),
                            Binding::buffer(&selectors),
                            Binding::buffer(&e_in),
                            Binding::buffer(&e_out),
                            Binding::buffer(&partials),
                            Binding::value(p),
                        ],
                        Grid::linear(blocks * THREADS, THREADS),
                    )?;
                }
            }
            // SAFETY: all consumed partials were written by the preceding dispatch.
            // Each output bin has exactly one writer; zero blocks read no partials.
            unsafe {
                batch.dispatch_unchecked(
                    finalize,
                    &[
                        Binding::buffer(&partials),
                        Binding::buffer(&output),
                        Binding::value(p),
                    ],
                    Grid::linear((columns - p.first as usize).min(TILE) * THREADS, THREADS),
                )?;
            }
        }
        let _ = batch.commit_and_wait()?;
        // SAFETY: every column/bin was written once by finalize, after successful completion.
        let mut output = unsafe { output.assume_init()? };
        let mut masses = projection.project(output.read()?, input.radix);
        add_tail(
            &mut masses,
            tail,
            input.point,
            prefix,
            input.selectors,
            true,
        );
        Ok(Some(masses))
    }
}
fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "onehot histogram".into(),
        reason: reason.into(),
    }
}

fn compute_error(error: MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: "Metal onehot histograms",
        reason: error.to_string(),
    }
}

#[cfg(all(test, target_os = "macos"))]
impl MetalHistogramAddress {
    /// Existing independent histogram oracle supplies the dense expected table.
    pub(super) fn masses_for_test(
        &self,
        values: Vec<InstructionCycleRow>,
        input: &HistogramInput<'_, F>,
    ) -> Result<Vec<Vec<F>>, KernelError<F>> {
        use super::metal_rows::UploadedRows;
        use crate::constant_suffix::ConstantSuffix;
        let rows: Arc<ConstantSuffix<_>> = Arc::new(values.into());
        let weak = Arc::downgrade(&rows);
        let mut session = ProofSession::default();
        let owner = ResidentInstructionRows::shared(&mut session, &rows)?;
        let prefix = rows.prefix_len();
        let tail = HistogramRow::from(&rows[prefix]);
        let packed: Vec<_> = (0..prefix)
            .map(|i| InstructionCycleRow::compact_selectors(&rows[i]))
            .collect();
        owner
            .initialize(UploadedRows {
                prefix: DeviceBuffer::from_slice(&self.0.device, &packed).map_err(compute_error)?,
                tail: InstructionCycleRow::compact_selectors(&rows[prefix]),
            })
            .map_err(compute_error)?;
        drop(rows);
        assert!(
            weak.upgrade().is_none(),
            "stage7 must not require CPU projection retention"
        );
        assert!(self.0.admits(input).map_err(compute_error)?);
        self.0
            .run(&owner, prefix, &tail, input)
            .map_err(compute_error)?
            .ok_or(KernelError::InvariantViolation {
                reason: "test histogram declined",
            })
    }
}
