use std::any::Any;
use std::sync::Arc;
use std::{ffi::c_void, mem::size_of, slice};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::Prime128Offset6A23801F as AkitaField;
use jolt_field::{One as _, Zero as _};
use jolt_riscv::TraceRowDeviceLayout;
use metal::{
    objc::rc::autoreleasepool, Buffer, ComputeCommandEncoderRef, ComputePipelineState,
    MTLResourceOptions, MTLSize,
};

use super::{
    allocate_buffer, create_command_buffer, create_compute_encoder, encode_column_reductions,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, PipelineLimits,
    ReductionBuffer, SolinasMetal, SpareBuffer, TracePlane,
};

const INSTRUCTION_INPUT_TABLES: usize = 10;
const INSTRUCTION_INPUT_COEFFICIENTS: usize = 2;
const SIMD_WIDTH: usize = 32;

const DISPATCH_PIPELINES: [&str; 8] = [
    "solinas_instruction_input_native_message_q2",
    "solinas_instruction_input_native_bound_message_2_q2",
    "solinas_instruction_input_native_materialize_4_packed_q2",
    "solinas_instruction_input_packed4_to_packed8_q2",
    "solinas_instruction_input_packed8_to_packed16_q2",
    "solinas_instruction_input_packed16_to_dense_q2",
    "solinas_instruction_input_dense_transition_q2",
    "solinas_instruction_input_dense_transition_flat_q2",
];
const REDUCTION_PIPELINE: &str = "solinas_instruction_claim_reduce";

#[derive(Clone)]
pub struct InstructionInputRows {
    buffer: Buffer,
    _trace_plane: Option<TracePlane>,
    len: usize,
    device_registry_id: u64,
    source: InstructionInputSource,
}

/// Layout matches `InstructionInputSource` in `instruction_input/shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct InstructionInputSource {
    reserved0: u32,
    physical_rows: u32,
    load_bit: u32,
    store_bit: u32,
    imm_negative_bit: u32,
    flag_bits: [u32; 5],
    reserved: [u32; 2],
    padding: [u64; TraceRowDeviceLayout::WORDS],
}

impl InstructionInputSource {
    // Only an all-zero suffix across operands (words 0, 1, 3, 4, 5) and the
    // five flag bits in word 6 can be elided.
    fn has_zero_padding(&self) -> bool {
        [0, 1, 3, 4, 5]
            .into_iter()
            .all(|word| self.padding[word] == 0)
            && self
                .flag_bits
                .iter()
                .all(|&bit| (self.padding[6] >> bit) & 1 == 0)
    }
}

impl InstructionInputRows {
    copy_field_getters! { pub(crate), {
        len: usize,
        device_registry_id: u64,
    }}

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub(crate) fn from_trace_plane(
        plane: &TracePlane,
        cycles: usize,
        flag_bits: [u32; 5],
    ) -> Result<Self, MetalError> {
        if plane.physical_rows() > cycles {
            return Err(MetalError::InvalidInstructionInputRows(cycles));
        }
        Ok(Self {
            buffer: plane.buffer().clone(),
            _trace_plane: Some(plane.clone()),
            len: cycles,
            device_registry_id: plane.device_registry_id(),
            source: InstructionInputSource {
                reserved0: 0,
                physical_rows: u32::try_from(plane.physical_rows())
                    .map_err(|_| MetalError::InputTooLong(plane.physical_rows()))?,
                load_bit: TraceRowDeviceLayout::LOAD_BIT,
                store_bit: TraceRowDeviceLayout::STORE_BIT,
                imm_negative_bit: TraceRowDeviceLayout::IMM_NEGATIVE_BIT,
                flag_bits,
                reserved: [0; 2],
                padding: TracePlane::padding_words(),
            },
        })
    }
}

#[cfg(feature = "allocative")]
impl Allocative for InstructionInputRows {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(Key::new("device_rows"), self.buffer.length() as usize);
        visitor.exit();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionInputSequenceConfig {
    pub native_message_threads_per_threadgroup: Option<usize>,
    pub dense_transition_threads_per_threadgroup: Option<usize>,
}

impl Default for InstructionInputSequenceConfig {
    fn default() -> Self {
        Self {
            native_message_threads_per_threadgroup: Some(256),
            dense_transition_threads_per_threadgroup: Some(128),
        }
    }
}

pub(crate) fn instruction_input_dense_bytes(rows: usize) -> [u64; 2] {
    let table = (INSTRUCTION_INPUT_TABLES * size_of::<Fp128>()) as u64;
    [table * (rows / 2) as u64, table * (rows / 4) as u64]
}

pub(crate) fn instruction_input_weight_capacities(
    rows: usize,
) -> Result<(usize, usize), MetalError> {
    if rows < 4 || !rows.is_power_of_two() {
        return Err(MetalError::InvalidInstructionInputRows(rows));
    }
    let e_out_capacity = 1usize << (rows.ilog2() / 2);
    let e_in_capacity = (rows / 2) / e_out_capacity;
    Ok((e_in_capacity, e_out_capacity))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InstructionInputParams {
    source_elements: u32,
    e_in_length: u32,
    e_out_length: u32,
    active_pairs: u32,
}

fn expand_tensor_weights<const N: usize>(challenges: &[AkitaField]) -> [AkitaField; N] {
    let mut weights = [AkitaField::zero(); N];
    weights[0] = AkitaField::one();
    for (bit, &challenge) in challenges.iter().enumerate() {
        let one_minus = AkitaField::one() - challenge;
        let stride = 1usize << bit;
        for index in (0..stride).rev() {
            let base = weights[index];
            weights[index + stride] = base * challenge;
            weights[index] = base * one_minus;
        }
    }
    weights
}

fn nibble_lut(weights: &[AkitaField]) -> [Fp128; 16] {
    std::array::from_fn(|mask| {
        let mut sum = AkitaField::zero();
        for (bit, &weight) in weights.iter().take(4).enumerate() {
            if (mask >> bit) & 1 != 0 {
                sum += weight;
            }
        }
        Fp128::from_jolt_field(&sum)
    })
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct InstructionInputNativeWeights {
    w: [Fp128; 8],
    w_neg: [Fp128; 8],
    flag_lut_lo: [Fp128; 16],
    flag_lut_hi: [Fp128; 16],
}

impl InstructionInputNativeWeights {
    fn from_challenges(challenges: &[AkitaField]) -> Self {
        debug_assert!(!challenges.is_empty() && challenges.len() <= 3);
        let weights = expand_tensor_weights::<8>(challenges);
        Self {
            w: weights.map(|value| Fp128::from_jolt_field(&value)),
            w_neg: weights.map(|value| Fp128::from_jolt_field(&(-value))),
            flag_lut_lo: nibble_lut(&weights[..4]),
            flag_lut_hi: nibble_lut(&weights[4..]),
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct InstructionInputBilinearCoopWeights {
    q0_r: [[Fp128; 4]; 2],
    q0_r_neg: [[Fp128; 4]; 2],
    q0_l: [[Fp128; 4]; 2],
    q2_r: [[Fp128; 9]; 2],
    q2_l: [[Fp128; 9]; 2],
}

impl InstructionInputBilinearCoopWeights {
    fn from_challenge(challenge: AkitaField, gamma: AkitaField) -> Self {
        let w0 = AkitaField::one() - challenge;
        let w1 = challenge;
        let zero = AkitaField::zero();
        let w0w0 = w0 * w0;
        let w0w1 = w0 * w1;
        let w1w1 = w1 * w1;

        let q0_r_field = [[zero, w0w0, w0w1, w0], [zero, w0w1, w1w1, w1]];
        let q0_r = q0_r_field.map(|row| row.map(|v| Fp128::from_jolt_field(&v)));
        let q0_r_neg = q0_r_field.map(|row| row.map(|v| Fp128::from_jolt_field(&(-v))));
        let q0_l = q0_r_field.map(|row| row.map(|v| Fp128::from_jolt_field(&(gamma * v))));

        let mut q2_r = [[Fp128::ZERO; 9]; 2];
        let mut q2_l = [[Fp128::ZERO; 9]; 2];
        let signs = [-AkitaField::one(), zero, AkitaField::one()];
        for (d0_idx, &d0) in signs.iter().enumerate() {
            for (d1_idx, &d1) in signs.iter().enumerate() {
                let idx = d0_idx * 3 + d1_idx;
                let da = d0 * w0 + d1 * w1;
                let r0 = w0 * da;
                let r1 = w1 * da;
                q2_r[0][idx] = Fp128::from_jolt_field(&r0);
                q2_r[1][idx] = Fp128::from_jolt_field(&r1);
                q2_l[0][idx] = Fp128::from_jolt_field(&(gamma * r0));
                q2_l[1][idx] = Fp128::from_jolt_field(&(gamma * r1));
            }
        }
        Self {
            q0_r,
            q0_r_neg,
            q0_l,
            q2_r,
            q2_l,
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct InstructionInputPacked16Luts {
    lut: [[Fp128; 16]; 4],
}

impl InstructionInputPacked16Luts {
    fn from_challenges(challenges: [AkitaField; 4]) -> Self {
        let weights = expand_tensor_weights::<16>(&challenges);
        Self {
            lut: std::array::from_fn(|group| nibble_lut(&weights[group * 4..])),
        }
    }

    fn eval_field(&self, mask16: u16) -> AkitaField {
        let m = mask16 as usize;
        self.lut[0][m & 15].into_jolt_field::<AkitaField>()
            + self.lut[1][(m >> 4) & 15].into_jolt_field::<AkitaField>()
            + self.lut[2][(m >> 8) & 15].into_jolt_field::<AkitaField>()
            + self.lut[3][(m >> 12) & 15].into_jolt_field::<AkitaField>()
    }
}

struct BufferRegion {
    buffer: Buffer,
    length_bytes: u64,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl BufferRegion {
    fn whole(buffer: Buffer) -> Self {
        let length_bytes = buffer.length();
        Self {
            buffer,
            length_bytes,
            owner: None,
        }
    }

    fn from_spare(spare: SpareBuffer, length_bytes: u64) -> Result<Self, MetalError> {
        let (buffer, owner) = spare.into_parts();
        if length_bytes > buffer.length() {
            return Err(MetalError::InvalidInstructionInputState(
                "dense buffer range is out of bounds",
            ));
        }
        Ok(Self {
            buffer,
            length_bytes,
            owner,
        })
    }

    fn contents(&self) -> *mut c_void {
        self.buffer.contents()
    }

    fn bind(&self, encoder: &ComputeCommandEncoderRef, index: u64) {
        encoder.set_buffer(index, Some(&self.buffer), 0);
    }

    fn bind_at(
        &self,
        encoder: &ComputeCommandEncoderRef,
        index: u64,
        offset_bytes: u64,
    ) -> Result<(), MetalError> {
        if offset_bytes > self.length_bytes {
            return Err(MetalError::InvalidInstructionInputState(
                "dense buffer sub-offset out of bounds",
            ));
        }
        encoder.set_buffer(index, Some(&self.buffer), offset_bytes);
        Ok(())
    }
}

impl ReductionBuffer for BufferRegion {
    fn bind_reduction(&self, encoder: &ComputeCommandEncoderRef, index: u64) {
        self.bind(encoder, index);
    }
}

struct Buffers {
    dense_a: BufferRegion,
    dense_b: BufferRegion,
    e_in: BufferRegion,
    e_out: BufferRegion,
    partial_a: BufferRegion,
    partial_b: BufferRegion,
}

pub(crate) struct InstructionInputSequenceStorage {
    context: SolinasMetal,
    pipelines: [ComputePipelineState; 8],
    reduction: ComputePipelineState,
    reduction_limits: PipelineLimits,
    buffers: Buffers,
    rows: usize,
    e_in_capacity: usize,
    e_out_capacity: usize,
    native_message_threads: usize,
    dense_transition_threads: usize,
    config: InstructionInputSequenceConfig,
    #[cfg(feature = "allocative")]
    owned_bytes: u64,
}

#[cfg(feature = "allocative")]
impl Allocative for InstructionInputSequenceStorage {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(Key::new("device_storage"), self.owned_bytes as usize);
        visitor.exit();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SequencePhase {
    BeforeMessage,
    Native {
        bound: usize,
        challenge0: AkitaField,
    },
    Packed4 {
        challenges: [AkitaField; 2],
    },
    Packed8 {
        challenges: [AkitaField; 3],
    },
    Packed16 {
        challenges: [AkitaField; 4],
    },
    Dense,
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DispatchKind {
    NativeMessage = 0,
    NativeBoundMessage2 = 1,
    NativeMaterialize4Packed = 2,
    Packed4ToPacked8 = 3,
    Packed8ToPacked16 = 4,
    Packed16ToDense = 5,
    DenseTransition = 6,
    DenseTransitionFlat = 7,
}

impl DispatchKind {
    const fn is_native(self) -> bool {
        (self as usize) <= Self::NativeMaterialize4Packed as usize
    }
}

struct DispatchRequest<'a> {
    kind: DispatchKind,
    challenge: Option<AkitaField>,
    native_challenges: &'a [AkitaField],
    packed16_challenges: Option<[AkitaField; 4]>,
    gamma: AkitaField,
    e_in: &'a [AkitaField],
    e_out: &'a [AkitaField],
    e_out_unchanged: bool,
}

pub struct InstructionInputSequence {
    storage: InstructionInputSequenceStorage,
    resident_rows: InstructionInputRows,
    phase: SequencePhase,
    dense_elements: usize,
    dense_prefix: usize,
    dense_in_a: bool,
    uploaded_e_out_count: usize,
}

#[cfg(feature = "allocative")]
impl Allocative for InstructionInputSequence {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_field(Key::new("storage"), &self.storage);
        visitor.visit_field(Key::new("resident_rows"), &self.resident_rows);
        visitor.exit();
    }
}

impl SolinasMetal {
    pub(crate) fn prepare_instruction_input_sequence_storage(
        &self,
        rows: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: InstructionInputSequenceConfig,
    ) -> Result<InstructionInputSequenceStorage, MetalError> {
        self.prepare_instruction_input_sequence_storage_on(
            rows,
            e_in_capacity,
            e_out_capacity,
            config,
            [None, None],
        )
    }

    pub(crate) fn prepare_instruction_input_sequence_storage_on(
        &self,
        rows: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: InstructionInputSequenceConfig,
        spare: [Option<SpareBuffer>; 2],
    ) -> Result<InstructionInputSequenceStorage, MetalError> {
        if rows < 8 || !rows.is_power_of_two() {
            return Err(MetalError::InvalidInstructionInputRows(rows));
        }
        let covered = e_in_capacity
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(rows))?;
        if e_in_capacity == 0 || e_out_capacity == 0 || covered != rows / 2 {
            return Err(MetalError::InstructionInputWeightShape {
                expected: rows / 2,
                covered,
            });
        }
        let dense_a_elements = INSTRUCTION_INPUT_TABLES
            .checked_mul(rows / 2)
            .ok_or(MetalError::InputTooLong(rows))?;
        let dense_b_elements = INSTRUCTION_INPUT_TABLES
            .checked_mul(rows / 4)
            .ok_or(MetalError::InputTooLong(rows))?;
        let partial_elements = INSTRUCTION_INPUT_COEFFICIENTS
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(e_out_capacity))?;
        for elements in [
            rows,
            e_in_capacity,
            e_out_capacity,
            dense_a_elements,
            dense_b_elements,
            partial_elements,
        ] {
            let _ = u32::try_from(elements).map_err(|_| MetalError::InputTooLong(elements))?;
        }
        let buffer_bytes = [
            byte_length::<Fp128>(dense_a_elements)?,
            byte_length::<Fp128>(dense_b_elements)?,
            byte_length::<Fp128>(e_in_capacity)?,
            byte_length::<Fp128>(e_out_capacity)?,
            byte_length::<Fp128>(partial_elements)?,
            byte_length::<Fp128>(partial_elements)?,
        ];
        let total_bytes = buffer_bytes.iter().try_fold(0u64, |acc, &b| {
            acc.checked_add(b).ok_or(MetalError::InputTooLong(rows))
        })?;
        let [spare_a, spare_b] = spare;
        let spare_a = spare_a.filter(|b| b.length() >= buffer_bytes[0]);
        let spare_b = spare_b.filter(|b| b.length() >= buffer_bytes[1]);
        let spared_bytes = spare_a.as_ref().map_or(0, |_| buffer_bytes[0])
            + spare_b.as_ref().map_or(0, |_| buffer_bytes[1]);

        let compile_checked =
            |name: &'static str| -> Result<(ComputePipelineState, PipelineLimits), MetalError> {
                let pipeline = self.compile_named_pipeline(name)?;
                let limits = Self::limits(&pipeline);
                if limits.thread_execution_width != SIMD_WIDTH {
                    return Err(MetalError::UnsupportedInstructionInputExecutionWidth {
                        pipeline: name,
                        expected: SIMD_WIDTH,
                        got: limits.thread_execution_width,
                    });
                }
                Ok((pipeline, limits))
            };
        let min_limits = |items: &[PipelineLimits]| PipelineLimits {
            max_total_threads_per_threadgroup: items
                .iter()
                .map(|l| l.max_total_threads_per_threadgroup)
                .min()
                .unwrap_or(items[0].max_total_threads_per_threadgroup),
            ..items[0]
        };

        let mut compiled = Vec::with_capacity(DISPATCH_PIPELINES.len());
        let mut limits = Vec::with_capacity(DISPATCH_PIPELINES.len());
        for name in DISPATCH_PIPELINES {
            let (p, l) = compile_checked(name)?;
            compiled.push(p);
            limits.push(l);
        }
        let pipelines: [ComputePipelineState; 8] = compiled
            .try_into()
            .map_err(|_| MetalError::InvalidInstructionInputState("pipeline count mismatch"))?;
        let (reduction, reduction_limits) = compile_checked(REDUCTION_PIPELINE)?;

        let native_message_threads = Self::resolve_threadgroup_width(
            config.native_message_threads_per_threadgroup,
            min_limits(&limits[..3]),
        )?;
        let dense_transition_threads = Self::resolve_threadgroup_width(
            config.dense_transition_threads_per_threadgroup,
            min_limits(&limits[3..]),
        )?;

        let owned_bytes = total_bytes.saturating_sub(spared_bytes);
        self.validate_additional_working_set(owned_bytes)?;

        let dense_a = match spare_a {
            Some(buffer) => BufferRegion::from_spare(buffer, buffer_bytes[0])?,
            None => new_buffer(self, dense_a_elements)?,
        };
        let dense_b = match spare_b {
            Some(buffer) => BufferRegion::from_spare(buffer, buffer_bytes[1])?,
            None => new_buffer(self, dense_b_elements)?,
        };
        let buffers = Buffers {
            dense_a,
            dense_b,
            e_in: new_buffer(self, e_in_capacity)?,
            e_out: new_buffer(self, e_out_capacity)?,
            partial_a: new_buffer(self, partial_elements)?,
            partial_b: new_buffer(self, partial_elements)?,
        };

        Ok(InstructionInputSequenceStorage {
            context: self.clone(),
            pipelines,
            reduction,
            reduction_limits,
            buffers,
            rows,
            e_in_capacity,
            e_out_capacity,
            native_message_threads,
            dense_transition_threads,
            config,
            #[cfg(feature = "allocative")]
            owned_bytes,
        })
    }
}

impl InstructionInputSequenceStorage {
    pub(crate) fn matches(
        &self,
        context: &SolinasMetal,
        rows: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: InstructionInputSequenceConfig,
    ) -> bool {
        self.context.device_registry_id() == context.device_registry_id()
            && self.rows == rows
            && self.e_in_capacity == e_in_capacity
            && self.e_out_capacity == e_out_capacity
            && self.config == config
    }

    pub(crate) fn attach(
        self,
        resident_rows: InstructionInputRows,
    ) -> Result<InstructionInputSequence, MetalError> {
        if resident_rows.len() != self.rows {
            return Err(MetalError::InvalidInstructionInputRows(resident_rows.len()));
        }
        if resident_rows.device_registry_id() != self.context.device_registry_id() {
            return Err(MetalError::InstructionInputRowsDevice {
                expected: self.context.device_registry_id(),
                got: resident_rows.device_registry_id(),
            });
        }
        Ok(InstructionInputSequence {
            storage: self,
            resident_rows,
            phase: SequencePhase::BeforeMessage,
            dense_elements: 0,
            dense_prefix: 0,
            dense_in_a: true,
            uploaded_e_out_count: 0,
        })
    }
}

impl InstructionInputSequence {
    pub(crate) fn has_leased_dense(&self) -> bool {
        self.storage.buffers.dense_a.owner.is_some() && self.storage.buffers.dense_b.owner.is_some()
    }

    pub(crate) fn message_quadratic(
        &mut self,
        gamma: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        e_out_unchanged: bool,
    ) -> Result<[AkitaField; INSTRUCTION_INPUT_COEFFICIENTS], MetalError> {
        if self.phase != SequencePhase::BeforeMessage {
            return Err(MetalError::InvalidInstructionInputState(
                "native message may execute only once",
            ));
        }
        self.execute(DispatchRequest {
            kind: DispatchKind::NativeMessage,
            challenge: None,
            native_challenges: &[],
            packed16_challenges: None,
            gamma,
            e_in,
            e_out,
            e_out_unchanged,
        })
    }

    pub(crate) fn bind_and_message_quadratic(
        &mut self,
        challenge: AkitaField,
        gamma: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        e_out_unchanged: bool,
    ) -> Result<[AkitaField; INSTRUCTION_INPUT_COEFFICIENTS], MetalError> {
        let (kind, native_challenges, native_len, packed16_challenges) = match self.phase {
            SequencePhase::BeforeMessage => {
                return Err(MetalError::InvalidInstructionInputState(
                    "the native message must precede the first bind",
                ));
            }
            SequencePhase::Native { bound: 0, .. } => (
                DispatchKind::NativeBoundMessage2,
                [challenge, AkitaField::zero(), AkitaField::zero()],
                1,
                None,
            ),
            SequencePhase::Native {
                bound: 1,
                challenge0,
            } => (
                DispatchKind::NativeMaterialize4Packed,
                [challenge0, challenge, AkitaField::zero()],
                2,
                None,
            ),
            SequencePhase::Native { .. } => {
                return Err(MetalError::InvalidInstructionInputState(
                    "instruction input native phase exceeded materialization depth",
                ));
            }
            SequencePhase::Packed4 { challenges } => (
                DispatchKind::Packed4ToPacked8,
                [challenges[0], challenges[1], challenge],
                3,
                None,
            ),
            SequencePhase::Packed8 { challenges } => (
                DispatchKind::Packed8ToPacked16,
                [AkitaField::zero(); 3],
                0,
                Some([challenges[0], challenges[1], challenges[2], challenge]),
            ),
            SequencePhase::Packed16 { challenges } => (
                DispatchKind::Packed16ToDense,
                [AkitaField::zero(); 3],
                0,
                Some(challenges),
            ),
            SequencePhase::Dense => {
                let use_flat = e_in.len() < self.storage.dense_transition_threads
                    && e_in.len().is_power_of_two();
                let kind = if use_flat {
                    DispatchKind::DenseTransitionFlat
                } else {
                    DispatchKind::DenseTransition
                };
                (kind, [AkitaField::zero(); 3], 0, None)
            }
        };
        self.execute(DispatchRequest {
            kind,
            challenge: Some(challenge),
            native_challenges: &native_challenges[..native_len],
            packed16_challenges,
            gamma,
            e_in,
            e_out,
            e_out_unchanged,
        })
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "Metal buffer base is page-aligned and packed flag offsets are 16-byte aligned"
    )]
    pub(crate) fn read_current_tables_prefix(
        &self,
    ) -> Result<(usize, Vec<Vec<AkitaField>>), MetalError> {
        let prefix = self.dense_prefix;
        let stride = self.dense_elements;
        let raw_base = self.dense_source_buffer().contents();
        let base_bytes = raw_base.cast::<u8>();
        let vals_ptr = raw_base.cast::<Fp128>();
        let read_column =
            |start: usize, label: &'static str| -> Result<Vec<AkitaField>, MetalError> {
                // SAFETY: previous completed GPU command initialized `start..start+prefix`
                // in this exclusively owned shared buffer.
                let values = unsafe { slice::from_raw_parts(vals_ptr.add(start), prefix) };
                self.storage.context.validate_inputs_serial(label, values)?;
                Ok(values.iter().copied().map(Fp128::into_jolt_field).collect())
            };
        let read_packed = |label: &'static str,
                           flag_col: &dyn Fn(usize) -> Vec<AkitaField>|
         -> Result<(usize, Vec<Vec<AkitaField>>), MetalError> {
            let mut tables = Vec::with_capacity(INSTRUCTION_INPUT_TABLES);
            for t in 0..5 {
                tables.push(flag_col(t));
                tables.push(read_column(t * stride, label)?);
            }
            Ok((prefix, tables))
        };
        let flag_slice = |off: u64| base_bytes.wrapping_add(off as usize);
        match self.phase {
            SequencePhase::BeforeMessage | SequencePhase::Native { .. } => {
                Err(MetalError::InvalidInstructionInputState(
                    "native rows cannot be read as dense tables",
                ))
            }
            SequencePhase::Dense => (0..INSTRUCTION_INPUT_TABLES)
                .map(|c| read_column(c * stride, "instruction input dense tables"))
                .collect::<Result<Vec<_>, _>>()
                .map(|tables| (prefix, tables)),
            SequencePhase::Packed4 { challenges } => {
                let weights = InstructionInputNativeWeights::from_challenges(&challenges);
                // SAFETY: offset is 16-byte aligned and inside `dense_source_buffer`.
                let flags = unsafe {
                    slice::from_raw_parts(
                        flag_slice(packed_flags_offset_bytes(stride)?).cast::<u32>(),
                        prefix,
                    )
                };
                read_packed("instruction input packed4 tables", &|t| {
                    flags
                        .iter()
                        .map(|&w| {
                            weights.flag_lut_lo[((w >> (4 * t)) & 0xf) as usize].into_jolt_field()
                        })
                        .collect()
                })
            }
            SequencePhase::Packed8 { challenges } => {
                let weights = InstructionInputNativeWeights::from_challenges(&challenges);
                // SAFETY: offset is 16-byte aligned and inside `dense_source_buffer`.
                let flags = unsafe {
                    slice::from_raw_parts(
                        flag_slice(packed_flags_offset_bytes(stride)?).cast::<u64>(),
                        prefix,
                    )
                };
                read_packed("instruction input packed8 tables", &|t| {
                    flags
                        .iter()
                        .map(|&w| {
                            let mask = ((w >> (8 * t)) & 0xff) as usize;
                            weights.flag_lut_lo[mask & 15].into_jolt_field::<AkitaField>()
                                + weights.flag_lut_hi[mask >> 4].into_jolt_field::<AkitaField>()
                        })
                        .collect()
                })
            }
            SequencePhase::Packed16 { challenges } => {
                let luts = InstructionInputPacked16Luts::from_challenges(challenges);
                let lo_off = packed_flags_offset_bytes(stride)?;
                let hi_off = packed16_flags_hi_offset_bytes(stride)?;
                // SAFETY: offsets are aligned and within `dense_source_buffer`.
                let (flags_lo, flags_hi) = unsafe {
                    (
                        slice::from_raw_parts(flag_slice(lo_off).cast::<u64>(), prefix),
                        slice::from_raw_parts(flag_slice(hi_off).cast::<u16>(), prefix),
                    )
                };
                read_packed("instruction input packed16 tables", &|t| {
                    if t < 4 {
                        flags_lo
                            .iter()
                            .map(|&w| luts.eval_field(((w >> (16 * t)) & 0xffff) as u16))
                            .collect()
                    } else {
                        flags_hi.iter().map(|&m| luts.eval_field(m)).collect()
                    }
                })
            }
        }
    }

    #[cfg(test)]
    fn read_current_tables(&self, output: &mut [AkitaField]) -> Result<(), MetalError> {
        let (prefix, tables) = self.read_current_tables_prefix()?;
        for (dst, src) in output.chunks_exact_mut(self.dense_elements).zip(&tables) {
            dst[..prefix].copy_from_slice(src);
            dst[prefix..].fill(AkitaField::zero());
        }
        Ok(())
    }

    pub const fn current_elements(&self) -> usize {
        match self.phase {
            SequencePhase::BeforeMessage => self.storage.rows,
            SequencePhase::Native { bound, .. } => self.storage.rows >> bound,
            SequencePhase::Packed4 { .. }
            | SequencePhase::Packed8 { .. }
            | SequencePhase::Packed16 { .. }
            | SequencePhase::Dense => self.dense_elements,
        }
    }

    pub const fn is_dense(&self) -> bool {
        matches!(
            self.phase,
            SequencePhase::Packed4 { .. }
                | SequencePhase::Packed8 { .. }
                | SequencePhase::Packed16 { .. }
                | SequencePhase::Dense
        )
    }

    fn advance_phase(
        &mut self,
        kind: DispatchKind,
        challenge: Option<AkitaField>,
        active_pairs: usize,
    ) {
        let ch = challenge.unwrap_or_else(AkitaField::zero);
        self.phase = match (kind, self.phase) {
            (DispatchKind::NativeMessage, _) => SequencePhase::Native {
                bound: 0,
                challenge0: AkitaField::zero(),
            },
            (DispatchKind::NativeBoundMessage2, _) => SequencePhase::Native {
                bound: 1,
                challenge0: ch,
            },
            (DispatchKind::NativeMaterialize4Packed, SequencePhase::Native { challenge0, .. }) => {
                self.dense_elements = self.storage.rows / 4;
                self.dense_prefix = 2 * active_pairs;
                self.dense_in_a = true;
                return self.phase = SequencePhase::Packed4 {
                    challenges: [challenge0, ch],
                };
            }
            (
                DispatchKind::Packed4ToPacked8,
                SequencePhase::Packed4 {
                    challenges: [c0, c1],
                },
            ) => SequencePhase::Packed8 {
                challenges: [c0, c1, ch],
            },
            (
                DispatchKind::Packed8ToPacked16,
                SequencePhase::Packed8 {
                    challenges: [c0, c1, c2],
                },
            ) => SequencePhase::Packed16 {
                challenges: [c0, c1, c2, ch],
            },
            (
                DispatchKind::Packed16ToDense
                | DispatchKind::DenseTransition
                | DispatchKind::DenseTransitionFlat,
                _,
            ) => SequencePhase::Dense,
            _ => return,
        };
        if !kind.is_native() {
            self.dense_elements /= 2;
            self.dense_prefix = 2 * active_pairs;
            self.dense_in_a = !self.dense_in_a;
        }
    }

    fn zero_padding_tail(&self, kind: DispatchKind, target_end: usize) -> Result<(), MetalError> {
        let raw_base = self.dense_source_buffer().contents();
        let base = raw_base.cast::<u8>();
        let vals = raw_base.cast::<Fp128>();
        let cols = match kind {
            DispatchKind::Packed4ToPacked8
            | DispatchKind::Packed8ToPacked16
            | DispatchKind::Packed16ToDense => 5,
            DispatchKind::DenseTransition | DispatchKind::DenseTransitionFlat => {
                INSTRUCTION_INPUT_TABLES
            }
            _ => return Ok(()),
        };
        let tail = self.dense_prefix..target_end;
        // SAFETY: shared buffer holds `cols` value columns of stride `dense_elements`;
        // the previous command has completed and `target_end <= dense_elements`.
        unsafe {
            for col in 0..cols {
                for row in tail.clone() {
                    vals.add(col * self.dense_elements + row).write(Fp128::ZERO);
                }
            }
        }
        let zero_plane = |offset: u64, elem_size: usize| {
            // SAFETY: aligned flag plane within `dense_source_buffer`, exclusive access after completion.
            unsafe {
                let start = base.add(offset as usize + tail.start * elem_size);
                std::ptr::write_bytes(start, 0, tail.len() * elem_size);
            }
        };
        let flags_off = packed_flags_offset_bytes(self.dense_elements)?;
        match kind {
            DispatchKind::Packed4ToPacked8 => zero_plane(flags_off, size_of::<u32>()),
            DispatchKind::Packed8ToPacked16 => zero_plane(flags_off, size_of::<u64>()),
            DispatchKind::Packed16ToDense => {
                zero_plane(flags_off, size_of::<u64>());
                zero_plane(
                    packed16_flags_hi_offset_bytes(self.dense_elements)?,
                    size_of::<u16>(),
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn execute(
        &mut self,
        request: DispatchRequest<'_>,
    ) -> Result<[AkitaField; INSTRUCTION_INPUT_COEFFICIENTS], MetalError> {
        let DispatchRequest {
            kind,
            challenge,
            native_challenges,
            packed16_challenges,
            gamma,
            e_in,
            e_out,
            e_out_unchanged,
        } = request;
        let source_elements = match kind {
            DispatchKind::NativeMessage
            | DispatchKind::NativeBoundMessage2
            | DispatchKind::NativeMaterialize4Packed => self.storage.rows,
            _ => self.dense_elements,
        };
        let pair_divisor = match kind {
            DispatchKind::NativeMessage => 2,
            DispatchKind::NativeMaterialize4Packed => 8,
            _ => 4,
        };
        if source_elements < pair_divisor || !source_elements.is_power_of_two() {
            return Err(MetalError::InvalidInstructionInputRows(source_elements));
        }
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(source_elements))?;
        let expected = source_elements / pair_divisor;
        if e_in.is_empty()
            || e_out.is_empty()
            || e_in.len() > self.storage.e_in_capacity
            || e_out.len() > self.storage.e_out_capacity
            || covered != expected
        {
            return Err(MetalError::InstructionInputWeightShape { expected, covered });
        }
        let active_pairs = if self.resident_rows.source.has_zero_padding() {
            let rows_per_pair = self.storage.rows / expected;
            (self.resident_rows.source.physical_rows as usize).div_ceil(rows_per_pair)
        } else {
            expected
        };
        if active_pairs == 0 {
            self.advance_phase(kind, challenge, 0);
            return Ok([AkitaField::zero(); INSTRUCTION_INPUT_COEFFICIENTS]);
        }
        let active_outer = active_pairs.div_ceil(e_in.len());
        if 4 * active_pairs > self.dense_prefix {
            self.zero_padding_tail(kind, 4 * active_pairs)?;
        }
        write_fields(&self.storage.buffers.e_in, self.storage.e_in_capacity, e_in)?;
        if !e_out_unchanged || active_outer > self.uploaded_e_out_count {
            write_fields(
                &self.storage.buffers.e_out,
                self.storage.e_out_capacity,
                &e_out[..active_outer],
            )?;
            self.uploaded_e_out_count = active_outer;
        }

        let pipeline = &self.storage.pipelines[kind as usize];
        let threads = if kind.is_native() {
            self.storage.native_message_threads
        } else {
            self.storage.dense_transition_threads
        };
        let dispatch_groups = match kind {
            DispatchKind::DenseTransitionFlat => {
                let groups = active_pairs.div_ceil(threads);
                if groups > self.storage.e_out_capacity {
                    return Err(MetalError::InstructionInputStorageLength {
                        expected: self.storage.e_out_capacity,
                        got: groups,
                    });
                }
                groups
            }
            _ => active_outer,
        };
        let params = InstructionInputParams {
            source_elements: u32::try_from(source_elements)
                .map_err(|_| MetalError::InputTooLong(source_elements))?,
            e_in_length: u32::try_from(e_in.len())
                .map_err(|_| MetalError::InputTooLong(e_in.len()))?,
            e_out_length: u32::try_from(dispatch_groups)
                .map_err(|_| MetalError::InputTooLong(dispatch_groups))?,
            active_pairs: u32::try_from(active_pairs)
                .map_err(|_| MetalError::InputTooLong(active_pairs))?,
        };
        let gamma_fp = Fp128::from_jolt_field(&gamma);
        let challenge_fp = challenge.map(|value| Fp128::from_jolt_field(&value));
        let bilinear_coop_weights = matches!(kind, DispatchKind::NativeBoundMessage2)
            .then(|| {
                challenge.map(|c| InstructionInputBilinearCoopWeights::from_challenge(c, gamma))
            })
            .flatten();
        let native_weights = (!native_challenges.is_empty()
            && !matches!(kind, DispatchKind::NativeBoundMessage2))
        .then(|| InstructionInputNativeWeights::from_challenges(native_challenges));
        let packed16_luts = packed16_challenges.map(InstructionInputPacked16Luts::from_challenges);

        let queue = self.storage.context.queue.clone();
        let command_buffer = create_command_buffer(&queue)?;
        let final_in_a = autoreleasepool(|| {
            let encoder = &create_compute_encoder(&command_buffer)?;
            encoder.set_compute_pipeline_state(pipeline);
            let mut slot;
            let bind_weights_and_partials = |slot: &mut u64| {
                self.storage.buffers.e_in.bind(encoder, *slot);
                self.storage.buffers.e_out.bind(encoder, *slot + 1);
                self.storage.buffers.partial_a.bind(encoder, *slot + 2);
                *slot += 3;
            };
            fn need<'a, T>(opt: Option<&'a T>, msg: &'static str) -> Result<&'a T, MetalError> {
                opt.ok_or(MetalError::InvalidInstructionInputState(msg))
            }
            if kind.is_native() {
                encoder.set_buffer(0, Some(self.resident_rows.buffer()), 0);
                slot = 1;
                if kind == DispatchKind::NativeMaterialize4Packed {
                    let flags_off = packed_flags_offset_bytes(source_elements / 4)?;
                    self.storage.buffers.dense_a.bind(encoder, 1);
                    self.storage
                        .buffers
                        .dense_a
                        .bind_at(encoder, 2, flags_off)?;
                    slot = 3;
                }
                bind_weights_and_partials(&mut slot);
                match kind {
                    DispatchKind::NativeMessage => set_inline_bytes(encoder, slot, &gamma_fp),
                    DispatchKind::NativeBoundMessage2 => set_inline_bytes(
                        encoder,
                        slot,
                        need(bilinear_coop_weights.as_ref(), "missing bilinear weights")?,
                    ),
                    _ => {
                        set_inline_bytes(
                            encoder,
                            slot,
                            need(native_weights.as_ref(), "missing native weights")?,
                        );
                        slot += 1;
                        set_inline_bytes(encoder, slot, &gamma_fp);
                    }
                }
                set_inline_bytes(encoder, slot + 1, &params);
                set_inline_bytes(encoder, slot + 2, &self.resident_rows.source);
            } else {
                let (src, dst) = (self.dense_source_buffer(), self.dense_destination_buffer());
                src.bind(encoder, 0);
                slot = 1;
                if matches!(
                    kind,
                    DispatchKind::Packed4ToPacked8
                        | DispatchKind::Packed8ToPacked16
                        | DispatchKind::Packed16ToDense
                ) {
                    src.bind_at(encoder, slot, packed_flags_offset_bytes(source_elements)?)?;
                    slot += 1;
                }
                if kind == DispatchKind::Packed16ToDense {
                    src.bind_at(
                        encoder,
                        slot,
                        packed16_flags_hi_offset_bytes(source_elements)?,
                    )?;
                    slot += 1;
                }
                dst.bind(encoder, slot);
                slot += 1;
                if matches!(
                    kind,
                    DispatchKind::Packed4ToPacked8 | DispatchKind::Packed8ToPacked16
                ) {
                    let dst_stride = source_elements / 2;
                    dst.bind_at(encoder, slot, packed_flags_offset_bytes(dst_stride)?)?;
                    slot += 1;
                    if kind == DispatchKind::Packed8ToPacked16 {
                        dst.bind_at(encoder, slot, packed16_flags_hi_offset_bytes(dst_stride)?)?;
                        slot += 1;
                    }
                }
                bind_weights_and_partials(&mut slot);
                set_inline_bytes(
                    encoder,
                    slot,
                    need(challenge_fp.as_ref(), "transition is missing its challenge")?,
                );
                set_inline_bytes(encoder, slot + 1, &gamma_fp);
                slot += 2;
                match kind {
                    DispatchKind::Packed4ToPacked8 => {
                        set_inline_bytes(
                            encoder,
                            slot,
                            need(native_weights.as_ref(), "missing packed4 weights")?,
                        );
                        slot += 1;
                    }
                    DispatchKind::Packed8ToPacked16 | DispatchKind::Packed16ToDense => {
                        set_inline_bytes(
                            encoder,
                            slot,
                            need(packed16_luts.as_ref(), "missing packed16 lookup tables")?,
                        );
                        slot += 1;
                    }
                    _ => {}
                }
                set_inline_bytes(encoder, slot, &params);
            }
            let simdgroups = threads / SIMD_WIDTH;
            encoder.set_threadgroup_memory_length(
                0,
                (INSTRUCTION_INPUT_COEFFICIENTS * simdgroups * size_of::<Fp128>()) as u64,
            );
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: dispatch_groups as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: threads as u64,
                    height: 1,
                    depth: 1,
                },
            );
            let final_in_a = encode_column_reductions(
                encoder,
                &self.storage.reduction,
                &self.storage.buffers.partial_a,
                &self.storage.buffers.partial_b,
                dispatch_groups,
                INSTRUCTION_INPUT_COEFFICIENTS,
                self.storage.reduction_limits.thread_execution_width,
            )?;
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<bool, MetalError>(final_in_a)
        })?;

        validate_completed_command(&command_buffer)?;
        let final_buffer = if final_in_a {
            &self.storage.buffers.partial_a
        } else {
            &self.storage.buffers.partial_b
        };
        // SAFETY: completed reduction wrote `INSTRUCTION_INPUT_COEFFICIENTS` canonical fields at start.
        let values = unsafe {
            slice::from_raw_parts(
                final_buffer.contents().cast::<Fp128>(),
                INSTRUCTION_INPUT_COEFFICIENTS,
            )
        };
        self.storage
            .context
            .validate_inputs_serial("instruction input message", values)?;
        let message = [values[0].into_jolt_field(), values[1].into_jolt_field()];
        self.advance_phase(kind, challenge, active_pairs);
        Ok(message)
    }

    fn dense_source_buffer(&self) -> &BufferRegion {
        if self.dense_in_a {
            &self.storage.buffers.dense_a
        } else {
            &self.storage.buffers.dense_b
        }
    }

    fn dense_destination_buffer(&self) -> &BufferRegion {
        if self.dense_in_a {
            &self.storage.buffers.dense_b
        } else {
            &self.storage.buffers.dense_a
        }
    }
}

fn write_fields(
    buffer: &BufferRegion,
    capacity: usize,
    values: &[AkitaField],
) -> Result<(), MetalError> {
    if values.len() > capacity {
        return Err(MetalError::InstructionInputStorageLength {
            expected: capacity,
            got: values.len(),
        });
    }
    // SAFETY: shared buffer holds `capacity` fields and no GPU command reads it concurrently.
    let output = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), capacity) };
    for (output, value) in output.iter_mut().zip(values) {
        *output = Fp128::from_jolt_field(value);
    }
    Ok(())
}

fn new_buffer(context: &SolinasMetal, elements: usize) -> Result<BufferRegion, MetalError> {
    let bytes = byte_length::<Fp128>(elements)?;
    context.validate_buffer_length(bytes)?;
    Ok(BufferRegion::whole(allocate_buffer(
        &context.device,
        bytes,
        MTLResourceOptions::StorageModeShared,
    )?))
}

fn byte_length<T>(elements: usize) -> Result<u64, MetalError> {
    let bytes = elements
        .checked_mul(size_of::<T>())
        .ok_or(MetalError::InputTooLong(elements))?;
    u64::try_from(bytes).map_err(|_| MetalError::InputTooLong(elements))
}

fn packed_flags_offset_bytes(stride: usize) -> Result<u64, MetalError> {
    let vals = 5usize
        .checked_mul(stride)
        .ok_or(MetalError::InputTooLong(stride))?;
    byte_length::<Fp128>(vals)
}

fn packed16_flags_hi_offset_bytes(stride: usize) -> Result<u64, MetalError> {
    let lo_off = packed_flags_offset_bytes(stride)?;
    let lo_bytes = byte_length::<u64>(stride)?;
    let padded_lo_bytes = lo_bytes
        .checked_add(15)
        .map(|value| value & !15u64)
        .ok_or(MetalError::InputTooLong(stride))?;
    lo_off
        .checked_add(padded_lo_bytes)
        .ok_or(MetalError::InputTooLong(stride))
}

const _: () = {
    assert!(size_of::<InstructionInputParams>() == 16);
    assert!(size_of::<InstructionInputNativeWeights>() == 768);
    assert!(std::mem::align_of::<InstructionInputNativeWeights>() == 16);
    assert!(size_of::<InstructionInputBilinearCoopWeights>() == 960);
    assert!(std::mem::align_of::<InstructionInputBilinearCoopWeights>() == 16);
    assert!(size_of::<InstructionInputPacked16Luts>() == 1024);
    assert!(std::mem::align_of::<InstructionInputPacked16Luts>() == 16);
};

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::expect_used, reason = "test module")]
mod tests {
    use std::sync::Arc;

    use jolt_field::{One as _, Ring as _, Zero as _};
    use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};
    use jolt_program::execution::TraceData;
    use jolt_riscv::{
        InstructionFlags, JoltInstructionKind, JoltInstructionRow, JoltTraceRow,
        NormalizedOperands, RamAccess, RamRead, RamWrite, RegisterRead, RegisterState,
        RegisterWrite, TraceRowDeviceLayout,
    };

    use super::{
        instruction_input_weight_capacities, AkitaField, InstructionInputRows,
        InstructionInputSequenceConfig, SolinasMetal, INSTRUCTION_INPUT_TABLES,
    };

    fn relation(v: &[AkitaField; INSTRUCTION_INPUT_TABLES], gamma: AkitaField) -> AkitaField {
        v[4] * v[5] + v[6] * v[7] + v[8] * v[9] + gamma * (v[0] * v[1] + v[2] * v[3])
    }

    fn descriptors_q2(
        tables: &[AkitaField],
        elements: usize,
        gamma: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> [AkitaField; 2] {
        let mut output = [AkitaField::zero(); 2];
        for (x_out, outer) in e_out.iter().enumerate() {
            for (x_in, inner) in e_in.iter().enumerate() {
                let pair = x_out * e_in.len() + x_in;
                let at_0 = std::array::from_fn(|t| tables[t * elements + 2 * pair]);
                let step = std::array::from_fn(|t| tables[t * elements + 2 * pair + 1] - at_0[t]);
                let weight = *outer * *inner;
                output[0] += weight * relation(&at_0, gamma);
                output[1] += weight * relation(&step, gamma);
            }
        }
        output
    }

    fn bind_tables(tables: &[AkitaField], elements: usize, ch: AkitaField) -> Vec<AkitaField> {
        (0..INSTRUCTION_INPUT_TABLES)
            .flat_map(|t| {
                (0..elements / 2).map(move |pair| {
                    let lo = tables[t * elements + 2 * pair];
                    lo + ch * (tables[t * elements + 2 * pair + 1] - lo)
                })
            })
            .collect()
    }

    fn worst_case_trace_row(index: usize) -> JoltTraceRow {
        let slot = match (index / 16) % 7 {
            s @ 0..=5 => s,
            _ => index % 6,
        };
        if slot == 5 {
            return JoltTraceRow::default();
        }
        let i = index as u64;
        let (rs1, pc, rs2, imm, rd) = match index % 5 {
            0 => (u64::MAX, u64::MAX, u64::MAX, -(u64::MAX as i128), u64::MAX),
            1 => (0, 1, u64::MAX - 1, u64::MAX as i128, 1),
            2 => (
                u64::MAX ^ i,
                0x8000_0000_0000_0000u64.wrapping_add(i),
                0,
                -(i as i128 * 1_000_003 + 1),
                u64::MAX - 7,
            ),
            3 => (1, 0, 1, 0, 0),
            _ => (
                0xdead_beef_cafe_babeu64.wrapping_mul(i | 1),
                u64::MAX,
                0x1234_5678_9abc_def0u64.wrapping_add(i),
                i as i128 * 97 - 511,
                u64::MAX.wrapping_sub(i),
            ),
        };
        let addr = 0x8000_0000 + (i & 0xff) * 8;
        let (kind, has_rs1, has_rs2, has_rd, row_imm, ram) = match slot {
            0 => (
                JoltInstructionKind::ADD,
                true,
                true,
                true,
                0,
                RamAccess::NoOp,
            ),
            1 => (
                JoltInstructionKind::ADDI,
                true,
                false,
                true,
                imm,
                RamAccess::NoOp,
            ),
            2 => (
                JoltInstructionKind::AUIPC,
                false,
                false,
                true,
                imm,
                RamAccess::NoOp,
            ),
            3 => (
                JoltInstructionKind::LD,
                true,
                false,
                true,
                imm,
                RamAccess::Read(RamRead {
                    address: addr,
                    value: rd,
                }),
            ),
            _ => (
                JoltInstructionKind::SD,
                true,
                true,
                false,
                imm,
                RamAccess::Write(RamWrite {
                    address: addr,
                    pre_value: rs1,
                    post_value: rs2,
                }),
            ),
        };
        JoltTraceRow::new(
            JoltInstructionRow {
                instruction_kind: kind,
                address: pc as usize,
                operands: NormalizedOperands {
                    rs1: has_rs1.then_some(1),
                    rs2: has_rs2.then_some(2),
                    rd: has_rd.then_some(3),
                    imm: row_imm,
                },
                virtual_sequence_remaining: None,
                is_first_in_sequence: false,
                is_compressed: false,
            },
            RegisterState {
                rs1: has_rs1.then_some(RegisterRead {
                    register: 1,
                    value: rs1,
                }),
                rs2: has_rs2.then_some(RegisterRead {
                    register: 2,
                    value: rs2,
                }),
                rd: has_rd.then_some(RegisterWrite {
                    register: 3,
                    pre_value: 0,
                    post_value: rd,
                }),
            },
            ram,
            1 + (index as u32 % 4096),
        )
        .expect("valid trace row")
    }

    fn reference_fields_from_trace(
        row: &JoltTraceRow,
        all_five_from_rs1: bool,
    ) -> [AkitaField; INSTRUCTION_INPUT_TABLES] {
        let fset = row.instruction_flags();
        let flags = if all_five_from_rs1 {
            [fset.get(InstructionFlags::LeftOperandIsRs1Value); 5]
        } else {
            [
                fset.get(InstructionFlags::LeftOperandIsRs1Value),
                fset.get(InstructionFlags::LeftOperandIsPC),
                fset.get(InstructionFlags::RightOperandIsRs2Value),
                fset.get(InstructionFlags::RightOperandIsImm),
                fset.get(InstructionFlags::RightOperandIsRdWriteValue),
            ]
        };
        let imm_val = row.imm();
        let imm_abs = AkitaField::from_u64(u64::try_from(imm_val.unsigned_abs()).unwrap());
        let imm = if imm_val >= 0 { imm_abs } else { -imm_abs };
        let f = |b: bool| AkitaField::from_u64(u64::from(b));
        let u = AkitaField::from_u64;
        [
            f(flags[0]),
            u(row.rs1_read().map_or(0, |r| r.value)),
            f(flags[1]),
            u(row.unexpanded_pc()),
            f(flags[2]),
            u(if row.is_load() {
                0
            } else {
                row.rs2_read().map_or(0, |r| r.value)
            }),
            f(flags[3]),
            imm,
            f(flags[4]),
            u(if row.is_store() {
                0
            } else {
                row.rd_write().map_or(0, |w| w.post_value)
            }),
        ]
    }

    #[test]
    fn packed8_packed16_and_flat_dense_cover_all_five_flags_extreme_values_and_edges() {
        let context = SolinasMetal::for_akita().expect("Akita Metal context should compile");
        let (zero, one, p_minus_1) = (AkitaField::zero(), AkitaField::one(), -AkitaField::one());
        let (log_t, rows_len, physical_rows) = (9usize, 1usize << 9, 389usize);
        let trace_rows: Vec<JoltTraceRow> = (0..physical_rows).map(worst_case_trace_row).collect();
        let trace = Arc::new(TraceData::new(trace_rows.clone()));
        let plane = context.trace_plane(&trace).expect("trace plane");
        let real_bits = [
            InstructionFlags::LeftOperandIsRs1Value,
            InstructionFlags::LeftOperandIsPC,
            InstructionFlags::RightOperandIsRs2Value,
            InstructionFlags::RightOperandIsImm,
            InstructionFlags::RightOperandIsRdWriteValue,
        ]
        .map(|flag| TraceRowDeviceLayout::instruction_flag_bit(flag).unwrap());

        let r_product = [
            zero,
            one,
            p_minus_1,
            AkitaField::from_u64(7),
            p_minus_1,
            AkitaField::from_u64(13),
            zero,
            AkitaField::from_u64(29),
            one,
        ];
        let challenge_sets = [
            [
                zero, one, p_minus_1, zero, one, p_minus_1, p_minus_1, one, zero,
            ],
            [
                p_minus_1,
                p_minus_1,
                zero,
                one,
                p_minus_1,
                zero,
                one,
                p_minus_1,
                AkitaField::from_u64(41),
            ],
            [3, 5, 11, 17, 19, 23, 31, 37, 43].map(AkitaField::from_u64),
        ];
        let cases = [
            (zero, real_bits, false),
            (one, real_bits, false),
            (p_minus_1, [real_bits[0]; 5], true),
        ];

        let (e_in_cap, e_out_cap) = instruction_input_weight_capacities(rows_len).unwrap();
        for (case_idx, (&(gamma, flag_bits, all_five), challenges)) in
            cases.iter().zip(&challenge_sets).enumerate()
        {
            let row_fields: Vec<_> = (0..rows_len)
                .map(|i| {
                    reference_fields_from_trace(
                        &trace_rows.get(i).copied().unwrap_or_default(),
                        all_five,
                    )
                })
                .collect();
            let mut tables: Vec<AkitaField> = (0..INSTRUCTION_INPUT_TABLES)
                .flat_map(|t| row_fields.iter().map(move |row| row[t]))
                .collect();
            let resident =
                InstructionInputRows::from_trace_plane(&plane, rows_len, flag_bits).unwrap();
            let storage = context
                .prepare_instruction_input_sequence_storage(
                    rows_len,
                    e_in_cap,
                    e_out_cap,
                    InstructionInputSequenceConfig::default(),
                )
                .unwrap();
            let mut sequence = storage.attach(resident).unwrap();
            let mut gruen = GruenSplitEqPolynomial::new(&r_product, BindingOrder::LowToHigh);
            let mut elements = rows_len;
            let mut saw_e_in_one = false;
            let mut last_e_out_len = None;

            for round in 0..log_t {
                if round > 0 {
                    let ch = challenges[round - 1];
                    gruen.round_mut().unwrap().bind(ch);
                    tables = bind_tables(&tables, elements, ch);
                    elements /= 2;
                    saw_e_in_one |= gruen.e_in_current().len() == 1;
                }
                let e_out_unchanged = last_e_out_len == Some(gruen.e_out_current().len());
                last_e_out_len = Some(gruen.e_out_current().len());
                let (e_in, e_out) = (gruen.e_in_current(), gruen.e_out_current());
                let actual = if round == 0 {
                    sequence.message_quadratic(gamma, e_in, e_out, e_out_unchanged)
                } else {
                    sequence.bind_and_message_quadratic(
                        challenges[round - 1],
                        gamma,
                        e_in,
                        e_out,
                        e_out_unchanged,
                    )
                }
                .unwrap();
                assert_eq!(
                    actual,
                    descriptors_q2(&tables, elements, gamma, e_in, e_out),
                    "case {case_idx} round {round} q2 mismatch"
                );
                if round >= 2 {
                    let mut readback = vec![AkitaField::zero(); tables.len()];
                    sequence.read_current_tables(&mut readback).unwrap();
                    assert_eq!(
                        readback, tables,
                        "case {case_idx} round {round} q2 readback"
                    );
                }
            }
            assert!(saw_e_in_one, "test must exercise e_in.len() == 1");
        }
    }
}
