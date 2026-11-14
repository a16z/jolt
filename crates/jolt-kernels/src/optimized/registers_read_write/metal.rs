//! Sparse cycle arithmetic. The CPU kernel owns relation progress and claims.

use std::{
    mem::MaybeUninit,
    sync::{Arc, Mutex},
};

use bytemuck_derive::{Pod, Zeroable};

use crate::metal::ProofScratch;
use crate::optimized::native_operands::{ForRegisters, SharedCore, SOURCE_HEADER};
use jolt_akita::AkitaField as F;
use jolt_field::Zero;
use jolt_metal::runtime::BufferHeap;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;

use super::sparse::layout::{SparseEntry, RA_RS1, RA_RS2, WA_HOT};
use super::sparse::CoeffLut;
use super::*;

mod message;
mod native;
mod topology;
use native::{NativeRows, RegisterColumns};
mod state;
use message::RoundWeights;
use state::DeviceCycle;

const MIN_GPU_ROWS: usize = 1 << 16;
const CPU_TAIL_ENTRIES: usize = 1 << 16;
const THREADS: usize = 256;
const PAIRS_PER_GROUP: usize = THREADS * 4;

pub(crate) struct MetalRegistersReadWrite {
    gpu: Arc<RegisterGpu>,
    min_rows: usize,
    tail_entries: usize,
    retain_value_source: bool,
}

impl MetalRegistersReadWrite {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Arc::new(Device::system_default()?);
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec.source("registers_codes", &format!(
            "#define REGISTER_RA_RS1 {RA_RS1}u\n#define REGISTER_RA_RS2 {RA_RS2}u\n#define REGISTER_WA_HOT {WA_HOT}u"
        ));
        spec = spec.source("native_operands.metal", SOURCE_HEADER);
        spec = spec.source("registers_sparse.metal", include_str!("metal/sparse.metal"));
        spec = spec
            .instantiate_with_bool::<F>("rw_native_message", "rw_native_message", false)
            .instantiate_with_bool::<F>("rw_native_message", "rw_native_message_one", true);
        for name in [
            "rw_native_geometry",
            "rw_native_bind_message",
            "rw_sparse_message",
            "rw_sparse_bind",
            "rw_sparse_bind_message_cooperative",
            "rw_operand_claims",
        ] {
            spec = spec.instantiate::<F>(name);
        }
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self {
            gpu: Arc::new(RegisterGpu { device, library }),
            min_rows: MIN_GPU_ROWS,
            tail_entries: CPU_TAIL_ENTRIES,
            retain_value_source: false,
        })
    }
}

/// Builds the register columns of a trace before stage 4 asks for them: they
/// depend on the trace alone, the native core rows Outer captures beside the
/// trace commitment already hold them, and the host is mostly idle then.
#[derive(Clone)]
pub(crate) struct EarlyRegisterColumns {
    gpu: Arc<RegisterGpu>,
    min_rows: usize,
}

/// Columns built by [`EarlyRegisterColumns`], with the trace and domain they
/// were built from.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ParkedRegisterColumns {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    columns: RegisterColumns,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: jolt_witness::RandomAccessRows,
    cycles: usize,
}

impl EarlyRegisterColumns {
    /// The columns of `core`'s rows. `None` when stage 4 would not take the
    /// native path over these rows, or `JOLT_METAL_EARLY_REGISTERS=0` turns
    /// the early build off.
    pub(crate) fn collect(
        &self,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
        core: &SharedCore,
    ) -> Result<Option<ParkedRegisterColumns>, KernelError<F>> {
        if std::env::var("JOLT_METAL_EARLY_REGISTERS").as_deref() == Ok("0") {
            return Ok(None);
        }
        let prefix = CollectRegisterEntries::retained_cycles(witness, cycles)?;
        let mut core = core
            .lock()
            .map_err(|_| compute_error(invalid("shared register source lock poisoned")))?;
        if prefix == 0 || prefix < self.min_rows || core.cycles != cycles || core.prefix < prefix {
            return Ok(None);
        }
        let source = core.identity.clone();
        let rows = core.buffer.read().map_err(compute_error)?;
        let columns = RegisterColumns::from_core(&self.gpu.device, &rows[..prefix])?;
        Ok(Some(ParkedRegisterColumns {
            columns,
            source,
            cycles,
        }))
    }
}

impl ParkedRegisterColumns {
    /// The columns, if they were built from `access` over `cycles` cycles.
    fn matching(
        self,
        access: Option<&jolt_witness::RandomAccessRows>,
        cycles: usize,
    ) -> Option<RegisterColumns> {
        (self.cycles == cycles && access.is_some_and(|access| self.source.same_source(access)))
            .then_some(self.columns)
    }
}

impl MetalRegistersReadWrite {
    pub(crate) fn early_columns(&self) -> EarlyRegisterColumns {
        EarlyRegisterColumns {
            gpu: Arc::clone(&self.gpu),
            min_rows: self.min_rows,
        }
    }
}

/// The immutable seed allocation already used in stage4; stage5 consumes it once.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SharedRdIncrements {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) values: Arc<Mutex<DeviceBuffer<i128>>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) source: jolt_witness::RandomAccessRows,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pub(crate) device: Arc<Device>,
    pub(crate) cycles: usize,
}

impl MetalRegistersReadWrite {
    pub(crate) fn value_evaluation(
        &mut self,
    ) -> Result<super::super::registers_val_evaluation::metal::MetalRegistersVal, MetalError> {
        let value = super::super::registers_val_evaluation::metal::MetalRegistersVal::new(
            Arc::clone(&self.gpu.device),
        )?;
        self.retain_value_source = true;
        Ok(value)
    }
}

struct RegisterGpu {
    device: Arc<Device>,
    library: ShaderLibrary,
}

impl PrepareKernel<F, RegistersReadWriteChecking<F>> for MetalRegistersReadWrite {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersReadWriteChecking<F>>>, KernelError<F>>
    {
        let dimensions = inputs.relation.register_dimensions();
        let cycles = 1usize << dimensions.log_t();
        let access = witness.random_access();
        let prefix = CollectRegisterEntries::retained_cycles(witness, cycles)?;
        let early = session
            .take::<ParkedRegisterColumns>()
            .and_then(|parked| parked.matching(access.as_ref(), cycles));
        let shared = match (session.take::<ForRegisters>(), access.as_ref()) {
            (Some(source), Some(access)) => {
                NativeRows::take_shared(source, &self.gpu.device, access, cycles, prefix)?
            }
            (Some(_), None) => {
                return Err(KernelError::InvariantViolation {
                    reason: "shared Registers source has no random-access witness",
                })
            }
            (None, _) => None,
        };
        let plan = NativeRows::memory_plan(
            prefix,
            dimensions.log_t(),
            self.tail_entries,
            shared.as_ref().and_then(NativeRows::shared_bytes),
        );
        let peak = plan.as_ref().map(|plan| plan.additional_peak);
        let admit = (5..=32).contains(&dimensions.log_t())
            && prefix
                .checked_mul(3)
                .is_some_and(|cells| u32::try_from(cells).is_ok())
            && (1usize << dimensions.log_k()) <= 128
            && ReadWriteOrder::new::<F>(dimensions)? == ReadWriteOrder::CycleFirst
            && access
                .as_ref()
                .is_some_and(|source| source.cycles() >= cycles)
            && prefix > 0
            && prefix >= self.min_rows
            && peak.is_some();
        let capacity = if admit {
            match self
                .gpu
                .device
                .check_additional_peak(peak.unwrap_or(usize::MAX))
            {
                Ok(()) => true,
                Err(MetalError::CapacityExceeded { .. }) => false,
                Err(error) => return Err(compute_error(error).into()),
            }
        } else {
            false
        };
        tracing::info!(
            native_registers = capacity,
            shared_core = shared.is_some(),
            prefix,
            additional_peak_bytes = peak,
            "Metal registers source admission"
        );
        if !capacity {
            drop(shared);
            return OptimizedRegistersReadWrite.prepare(session, witness, inputs);
        }
        let access = access.ok_or_else(|| compute_error(invalid("native source disappeared")))?;
        let mut operands = None;
        let prepared = OptimizedRegistersReadWrite::prepare_with_collector(
            session,
            witness,
            inputs,
            |_, _| {
                let collected = match shared {
                    Some(rows) => rows.collect_shared(&self.gpu.device, early),
                    None => NativeRows::capture(&self.gpu, &access, prefix),
                }?;
                operands = Some(collected.operands);
                Ok(collected.entries)
            },
        )?;
        let (cpu, seed) = match prepared {
            PreparedReadWrite::Cycle { kernel, seed } => (kernel, seed),
            PreparedReadWrite::Address(cpu) => return Ok(Box::new(cpu)),
        };
        let operands =
            operands.ok_or_else(|| compute_error(invalid("register operand column missing")))?;
        let memory =
            plan.ok_or_else(|| compute_error(invalid("admitted memory plan disappeared")))?;
        let state::PreparedDeviceCycle {
            cycle: device,
            increments,
        } = DeviceCycle::prepare(
            &self.gpu,
            seed,
            dimensions.log_t(),
            memory,
            ProofScratch::for_session(session, &self.gpu.device, dimensions.log_t())
                .map_err(compute_error)?,
        )
        .map_err(compute_error)?;
        let increment_bytes = increments
            .lock()
            .map_err(|_| compute_error(invalid("increment source lock poisoned")))?
            .allocation_bytes();
        if self.retain_value_source && increment_bytes <= 2usize << 30 {
            if let Some(source) = witness.random_access() {
                session.park(SharedRdIncrements {
                    values: increments,
                    source,
                    device: Arc::clone(&self.gpu.device),
                    cycles: 1usize << dimensions.log_t(),
                });
            }
        }
        Ok(Box::new(MetalRegisterKernel {
            cpu,
            device: Some(device),
            gpu: Arc::clone(&self.gpu),
            tail_entries: self.tail_entries,
            operands,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalRegisterKernel {
    cpu: Box<ReadWriteKernel<F>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    device: Option<DeviceCycle>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<RegisterGpu>,
    tail_entries: usize,
    /// Each cycle's two read-operand registers, for the output claims.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    operands: DeviceBuffer<u16>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OperandParams {
    cycles: u32,
    cycle_bits: u32,
    address_bits: u32,
}

impl RegisterGpu {
    /// `Σ_j [index_j hot] · eq(r_address, index_j) · eq(r_cycle, j)` for the
    /// two read operands: [`OperandEq`]'s split, one device thread per block
    /// of low cycle bits.
    #[tracing::instrument(skip_all, name = "metal_registers_operand_claims")]
    fn operand_claims(
        &self,
        operands: &DeviceBuffer<u16>,
        r_address: &[F],
        r_cycle: &[F],
    ) -> Result<(F, F), MetalError> {
        let eq = OperandEq::new(r_address, r_cycle);
        let cycles = operands.len();
        let blocks = cycles.div_ceil(1 << eq.cycle_bits_in_lo);
        if blocks > eq.hi.len() || eq.lo.len() != 1 << (eq.cycle_bits_in_lo + eq.addr_bits) {
            return Err(invalid("register operand columns exceed the opening point"));
        }
        let params = OperandParams {
            cycles: u32_shape(cycles)?,
            cycle_bits: u32_shape(eq.cycle_bits_in_lo)?,
            address_bits: u32_shape(eq.addr_bits)?,
        };
        let lo = DeviceBuffer::from_slice(&self.device, &eq.lo)?;
        let hi = DeviceBuffer::from_slice(&self.device, &eq.hi)?;
        let partials = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.device, 2 * blocks)?;
        self.dispatch(
            "rw_operand_claims",
            &[
                Binding::buffer(operands),
                Binding::buffer(&lo),
                Binding::buffer(&hi),
                Binding::buffer(&partials),
                Binding::value(&params),
            ],
            blocks.next_multiple_of(THREADS),
        )?;
        // SAFETY: the completed dispatch wrote both partials of every block.
        let mut partials = unsafe { partials.assume_init() }?;
        let mut claims = (F::zero(), F::zero());
        for [rs1, rs2] in partials.read()?.as_chunks::<2>().0 {
            claims.0 += *rs1;
            claims.1 += *rs2;
        }
        Ok(claims)
    }
}

impl ProveRounds<F> for MetalRegisterKernel {
    fn concurrent(&mut self) -> Option<&mut (dyn ProveRounds<F> + Send)> {
        (self.device.is_some()).then_some(self)
    }

    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let mut fused_message = None;
        if let Some(r) = bind {
            if let Some(device) = self.device.take() {
                let final_cycle = self.cpu.challenges.bound() + 1 == self.cpu.dimensions.log_t();
                if !final_cycle {
                    // Fused messages use the equality state after this bind.
                    self.cpu.advance_cycle(r)?;
                }
                let weights = (!final_cycle).then(|| RoundWeights::new(&self.cpu.gruen));
                let bound = device
                    .bind(&self.gpu, r, weights, self.tail_entries)
                    .map_err(compute_error)?;
                fused_message = bound.message;
                if bound.cycle.ready_for_cpu(self.tail_entries) || final_cycle {
                    self.cpu.cycle = Some(bound.cycle.restore(&self.gpu).map_err(compute_error)?);
                } else {
                    self.device = Some(bound.cycle);
                }
                if final_cycle {
                    self.cpu.advance_cycle(r)?;
                }
            } else {
                self.cpu.bind(r)?;
            }
        }
        let message = match (fused_message, self.device.as_mut()) {
            (Some(message), _) => Some(message),
            (None, Some(device)) => Some(
                device
                    .message(&self.gpu, RoundWeights::new(&self.cpu.gruen))
                    .map_err(compute_error)?,
            ),
            (None, None) => None,
        };
        match message {
            Some([q0, leading, q1]) => self
                .cpu
                .gruen
                .round()
                .ok_or(SumcheckError::InvalidEqRoundState { round })?
                .checked_cubic(q0, leading, claim, round, || q1),
            None => self.cpu.prove_round(None, round, claim),
        }
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<F> for MetalRegisterKernel {
    type Relation = RegistersReadWriteChecking<F>;
    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersReadWriteOutputClaims<F>, SumcheckKernelError<F>> {
        self.cpu.output_claims_with(|_, r_address, r_cycle| {
            self.gpu
                .operand_claims(&self.operands, r_address, r_cycle)
                .map_err(|_| SumcheckKernelError::InvariantViolation {
                    reason: "Metal register operand claims failed",
                })
        })
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.cpu
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }
}

fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "registers_sparse".into(),
        reason: reason.into(),
    }
}
fn u32_shape(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid("sparse extent exceeds 32-bit indexing"))
}
fn compute_error(error: MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: "Metal registers read/write",
        reason: error.to_string(),
    }
}

#[cfg(all(test, target_os = "macos"))]
#[expect(clippy::unwrap_used, reason = "reference parity test")]
mod tests;
