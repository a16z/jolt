//! Metal runtime, 128-bit Solinas-field shader arithmetic and the device sumcheck kernels
//! behind `JoltBackend::metal`.

use jolt_field::{CanonicalBytes, CanonicalEncoding};
use metal::MTLCommandBufferStatus;
use thiserror::Error;

macro_rules! copy_field_getters {
    ($visibility:vis, { $($method:ident $(=> $field:ident)?: $type:ty),* $(,)? }) => {
        $(
            $visibility const fn $method(&self) -> $type {
                copy_field_getters!(@get self, $method $(=> $field)?)
            }
        )*
    };
    (@get $self:ident, $method:ident) => { $self.$method };
    (@get $self:ident, $method:ident => $field:ident) => { $self.$field };
}

macro_rules! ref_field_getters {
    ($visibility:vis, { $($method:ident $(=> $field:ident)?: $type:ty),* $(,)? }) => {
        $(
            $visibility fn $method(&self) -> &$type {
                ref_field_getters!(@get self, $method $(=> $field)?)
            }
        )*
    };
    (@get $self:ident, $method:ident) => { &$self.$method };
    (@get $self:ident, $method:ident => $field:ident) => { &$self.$field };
}

mod address_raf;
mod address_sequence;
mod address_suffix_full;
mod booleanity;
mod booleanity_address;
pub(crate) mod bytecode_read_raf_address;
mod instruction_input;
mod instruction_ra_sequence;
mod instruction_read_raf;
mod prewarm;
mod product_sequence;
mod ram_cycle_prefix;
mod ram_val_sequence;
pub mod registers_claim_reduction;
pub(crate) mod registers_read_write;
mod runtime;
mod source;
mod stage3_fold;
mod trace_plane;

pub(super) use runtime::allocate_buffer;
#[cfg(test)]
pub(crate) use runtime::fault_injection;
use runtime::PipelineConstant;
use runtime::{
    allocate_no_copy_buffer, buffer_from_slice, commit_command_buffer, create_blit_encoder,
    create_command_buffer, create_command_queue, create_compute_encoder,
    create_compute_encoder_with_descriptor, create_compute_encoder_with_dispatch_type,
    encode_column_reductions, validate_completed_command, InFlightCommands, PendingFill,
    ReductionBuffer,
};
pub(crate) use runtime::{
    set_inline_bytes, validate_working_set, DeviceKeepAlive, SpareBuffer, SpareFieldBuffers,
};
pub use runtime::{PipelineLimits, SolinasMetal};

pub use address_raf::{AddressRafSums, ADDRESS_RAF_BINS, ADDRESS_RAF_LANES};
pub(crate) use address_sequence::{
    address_phase_invariant_table_mask, address_phase_upper_sub_bucket, AddressPhasePlanes,
    ResidentLookupIndexPlane, ADDRESS_PHASE_SUB_BUCKETS, ADDRESS_PHASE_SUB_SEGMENTS,
};
pub use address_sequence::{AddressPhaseSequence, AddressPhaseSequenceConfig, AddressPhaseSums};
pub use address_suffix_full::{AddressSuffixFullSums, ADDRESS_SUFFIX_BINS, ADDRESS_SUFFIX_TABLES};
pub use booleanity::BooleanityRows;
pub(crate) use booleanity::{
    BlockClaims, BooleanityRelation, BooleanityRowsFill, BOOLEANITY_SOURCE_WORDS,
};
pub use booleanity::{
    BooleanityRow, BooleanitySelector, BooleanitySequence, BooleanitySequenceConfig,
};
pub use booleanity_address::{BooleanityAddressPushforward, BooleanityAddressPushforwardConfig};
pub(crate) use instruction_input::{
    instruction_input_dense_bytes, instruction_input_weight_capacities,
    InstructionInputSequenceStorage,
};
pub use instruction_input::{
    InstructionInputRows, InstructionInputSequence, InstructionInputSequenceConfig,
};
pub(crate) use instruction_ra_sequence::{
    InstructionRaGroupDispatch, InstructionRaLookupWords, InstructionRaSequenceStorage,
    PendingInstructionRaGroupMessages, INSTRUCTION_RA_MATERIALIZE_WIDTH,
};
pub use instruction_ra_sequence::{InstructionRaSequence, InstructionRaSequenceConfig};
pub(crate) use instruction_read_raf::{
    instruction_read_raf_claim_and_count_rank, INSTRUCTION_READ_RAF_SEGMENTS,
};
#[cfg(not(feature = "field-inline"))]
pub(crate) use product_sequence::STAGE2_UNISKIP_SUM_LANES;
pub(crate) use product_sequence::{
    bind_column_pair_lease, ColumnSource, FusedColumns, FusedEqTerms, GatherClaimBytes,
    GatheredProductInput, PrefaultedProductTables, ProductTablesPool, SpareProductTables,
    Stage1ColumnRow, Stage1Columns, Stage1OpeningBlocks, Stage2ColumnPair, Stage2ColumnRow,
    Stage2Columns, Stage2OpeningBlocks, STAGE1_CIRCUIT_FLAG_SHIFT, STAGE1_IMMEDIATE_NEGATIVE,
    STAGE1_LEADING_BOOL_LANES, STAGE1_NEXT_IS_FIRST_IN_SEQUENCE, STAGE1_NEXT_IS_VIRTUAL,
    STAGE1_SHOULD_BRANCH, STAGE1_WORD_LANES, STAGE2_BRANCH, STAGE2_IS_NOOP,
    STAGE2_LEFT_OPERAND_IS_INPUT, STAGE2_NEXT_IS_NOOP, STAGE2_NOOP_STEP_DOWN, STAGE2_NOOP_STEP_UP,
    STAGE2_RIGHT_INPUT_NEGATIVE,
};
pub use product_sequence::{ProductSequence, ProductSequenceConfig};
pub(crate) use ram_cycle_prefix::{
    BuiltRamCyclePrefix, IncSubBlock, PrefixBuildConfig, PrefixFillBatch, PrefixGroup,
    RamCycleHandoff, RamCyclePrefix, RamCycleSecondLevel, ValChunk,
    RAM_CYCLE_PREFIX_MAX_BLOCK_BITS, VAL_CHUNK_TARGET,
};
pub(crate) use ram_val_sequence::{RamValIncrementChunk, RamValSequence, RamValSequenceInput};
pub(crate) use stage3_fold::{EarlyStage3FoldsShare, Stage3FoldShare};
pub(crate) use trace_plane::TracePlane;

pub const AKITA_OFFSET_6A23801F: u32 = 0x6a23_801f;

/// Little-endian limbs shared by Rust and Metal buffers.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Fp128 {
    limbs: [u32; 4],
}

impl Fp128 {
    pub const ZERO: Self = Self::from_u128(0);
    pub const ONE: Self = Self::from_u128(1);

    pub const fn from_limbs(limbs: [u32; 4]) -> Self {
        Self { limbs }
    }

    pub const fn from_u128(value: u128) -> Self {
        Self {
            limbs: [
                value as u32,
                (value >> 32) as u32,
                (value >> 64) as u32,
                (value >> 96) as u32,
            ],
        }
    }

    copy_field_getters! { pub, { limbs: [u32; 4] }}

    pub const fn to_u128(self) -> u128 {
        (self.limbs[0] as u128)
            | ((self.limbs[1] as u128) << 32)
            | ((self.limbs[2] as u128) << 64)
            | ((self.limbs[3] as u128) << 96)
    }

    pub const fn is_canonical(self, offset: u32) -> bool {
        offset != 0 && self.to_u128() <= u128::MAX - offset as u128
    }

    pub fn from_jolt_field<F: CanonicalBytes>(value: &F) -> Self {
        debug_assert_eq!(F::NUM_BYTES, 16);
        let mut bytes = [0u8; 16];
        value.to_bytes_le(&mut bytes);
        Self::from_u128(u128::from_le_bytes(bytes))
    }

    pub fn into_jolt_field<F: CanonicalEncoding>(self) -> F {
        F::from_bytes_le_reduced(&self.to_u128().to_le_bytes())
    }
}

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("no Metal device is available")]
    DeviceUnavailable,
    #[error("Solinas offset must be nonzero")]
    InvalidOffset,
    #[error("kernel requires Solinas offset {expected:#x}, got {got:#x}")]
    UnexpectedSolinasOffset { expected: u32, got: u32 },
    #[error("Solinas Metal library compilation failed: {0}")]
    LibraryCompilation(String),
    #[error("Metal entry point `{name}` not found: {message}")]
    FunctionLookup { name: &'static str, message: String },
    #[error("Metal entry point `{name}` compile failed: {message}")]
    PipelineCompilation { name: &'static str, message: String },
    #[error("Metal pipeline cache poisoned")]
    PipelineCachePoisoned,
    #[error("Metal no-copy buffer cache poisoned")]
    NoCopyBufferCachePoisoned,
    #[error("dispatch requires at least one element")]
    EmptyInput,
    #[error("input length {0} exceeds 32-bit element count")]
    InputTooLong(usize),
    #[error("buffer needs {requested}B, limit {maximum}B")]
    BufferTooLong { requested: u64, maximum: u64 },
    #[error("Metal refused to allocate a {requested}B buffer")]
    BufferAllocationRefused { requested: u64 },
    #[error("Metal buffer allocation message failed: {0}")]
    BufferAllocationMessage(String),
    #[error("working set {current}+{additional}B exceeds {maximum}B")]
    WorkingSetTooLarge {
        current: u64,
        additional: u64,
        maximum: u64,
    },
    #[error("input {side}[{index}] non-canonical for 2^128 - {offset}")]
    NonCanonicalInput {
        side: &'static str,
        index: usize,
        offset: u32,
    },
    #[error("input lengths differ: lhs={lhs}, rhs={rhs}")]
    LengthMismatch { lhs: usize, rhs: usize },
    #[error("output[{index}] non-canonical for 2^128 - {offset}")]
    NonCanonicalOutput { index: usize, offset: u32 },
    #[error("Spartan outer uni-skip shape mismatch: rows={rows}, e_in={e_in}, e_out={e_out}")]
    SpartanOuterUniskipShape {
        rows: usize,
        e_in: usize,
        e_out: usize,
    },
    #[error("Spartan outer `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedSpartanOuterExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid address RAF suffix length {0}")]
    InvalidAddressRafSuffixLength(u32),
    #[error("invalid address RAF condensation suffix length {0}")]
    InvalidAddressRafCondensationSuffixLength(u32),
    #[error("address phase weights finalized by terminal phase 15")]
    AddressPhaseWeightsFinalized,
    #[error("invalid address RAF direct rows per threadgroup {0}")]
    InvalidAddressRafDirectRowsPerThreadgroup(usize),
    #[error("address suffix scan requires non-empty buckets")]
    EmptyAddressSuffixBuckets,
    #[error("address phase layout length {got} != {expected}")]
    AddressPhaseLayoutLength { expected: usize, got: usize },
    #[error("invalid grouped InstructionReadRaf state: {0}")]
    InvalidInstructionReadRafGrouped(String),
    #[error("{0}")]
    BytecodeColumnsSpawn(String),
    #[error("lookup table {table} has {count} suffixes (max {maximum})")]
    InvalidAddressSuffixCount {
        table: usize,
        count: usize,
        maximum: usize,
    },
    #[error("address suffix threadgroup memory {requested}B > {maximum}B")]
    AddressSuffixThreadgroupMemory { requested: u64, maximum: u64 },
    #[error("address RAF `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedAddressRafExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid Instruction RA rows {0}")]
    InvalidInstructionRaRows(usize),
    #[error("Instruction RA storage length {got} != {expected}")]
    InstructionRaStorageLength { expected: usize, got: usize },
    #[error("Instruction RA weights cover {covered} != {expected}")]
    InstructionRaWeightShape { expected: usize, covered: usize },
    #[error("Instruction RA `{name}` buffer {got}B != {expected}B")]
    InstructionRaPlaneLength {
        name: &'static str,
        expected: u64,
        got: u64,
    },
    #[error("Instruction RA plane device {got} != {expected}")]
    InstructionRaPlaneDevice { expected: u64, got: u64 },
    #[error("Instruction RA `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedInstructionRaExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid RAM RA rows {0}")]
    InvalidRamRaRows(usize),
    #[error("RAM RA storage length {got} != {expected}")]
    RamRaStorageLength { expected: usize, got: usize },
    #[error("RAM RA `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedRamRaExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid registers read-write state: {0}")]
    InvalidRegistersReadWriteState(&'static str),
    #[error("registers read-write SIMD width {got} != {expected}")]
    UnsupportedRegistersReadWriteExecutionWidth { expected: usize, got: usize },
    #[error("invalid Instruction RA state: {0}")]
    InvalidInstructionRaState(&'static str),
    #[error("invalid RAM RA state: {0}")]
    InvalidRamRaState(&'static str),
    #[error("invalid InstructionInput rows {0}")]
    InvalidInstructionInputRows(usize),
    #[error("InstructionInput storage length {got} != {expected}")]
    InstructionInputStorageLength { expected: usize, got: usize },
    #[error("InstructionInput weights cover {covered} != {expected}")]
    InstructionInputWeightShape { expected: usize, covered: usize },
    #[error("InstructionInput rows device {got} != {expected}")]
    InstructionInputRowsDevice { expected: u64, got: u64 },
    #[error("InstructionInput `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedInstructionInputExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid InstructionInput state: {0}")]
    InvalidInstructionInputState(&'static str),
    #[error("product table length {got} invalid (min {minimum})")]
    InvalidProductSequenceTableLength { minimum: usize, got: usize },
    #[error("unsupported product factor count {got}")]
    UnsupportedProductFactorCount { got: usize },
    #[error("product storage length {got} != {expected}")]
    ProductSequenceStorageLength { expected: usize, got: usize },
    #[error("product weights cover {covered} != {expected}")]
    ProductSequenceWeightShape { expected: usize, covered: usize },
    #[error("product `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedProductSequenceExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid booleanity row")]
    InvalidBooleanityRow,
    #[error("invalid booleanity rows {0}")]
    InvalidBooleanityRows(usize),
    #[error("invalid booleanity chunk size {0}")]
    InvalidBooleanityK(usize),
    #[error("invalid booleanity materialize width {0}")]
    InvalidBooleanityMaterializeWidth(usize),
    #[error("booleanity selector out of bounds")]
    InvalidBooleanitySelector,
    #[error("booleanity `{name}` storage length {got} != {expected}")]
    BooleanityStorageLength {
        name: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("booleanity rows device {got} != {expected}")]
    BooleanityRowsDevice { expected: u64, got: u64 },
    #[error("booleanity weights cover {covered} != {expected}")]
    BooleanityWeightShape { expected: usize, covered: usize },
    #[error("invalid booleanity address inner log2 {0}")]
    InvalidBooleanityAddressInnerLog2(usize),
    #[error("invalid booleanity address finalize width {0}")]
    InvalidBooleanityAddressFinalizeWidth(usize),
    #[error("booleanity address threadgroup memory {requested}B > {maximum}B")]
    BooleanityAddressThreadgroupMemory { requested: u64, maximum: u64 },
    #[error("booleanity `{pipeline}` SIMD width {got} != {expected}")]
    UnsupportedBooleanityExecutionWidth {
        pipeline: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("invalid booleanity state: {0}")]
    InvalidBooleanityState(&'static str),
    #[error("threadgroup width {requested} invalid (simd {execution_width}, max {maximum})")]
    InvalidThreadgroupWidth {
        requested: usize,
        execution_width: usize,
        maximum: usize,
    },
    #[error("Metal returned nil from {selector}")]
    NilMetalObject { selector: String },
    #[error("Metal object creation message {selector} failed: {message}")]
    MetalObjectMessage { selector: String, message: String },
    #[error("Metal command buffer finished with status {0:?}")]
    CommandFailed(MTLCommandBufferStatus),
    #[error("execute invocation before reading output")]
    NotExecuted,
}

impl MetalError {
    pub(crate) fn is_capacity_error(&self) -> bool {
        matches!(
            self,
            Self::InputTooLong(_)
                | Self::BufferTooLong { .. }
                | Self::BufferAllocationRefused { .. }
                | Self::WorkingSetTooLarge { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::{validate_working_set, Fp128, MetalError};

    #[test]
    fn fp128_layout_endianness_canonicality_and_working_set_limits() {
        assert_eq!((size_of::<Fp128>(), align_of::<Fp128>()), (16, 16));
        let value = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        let encoded = Fp128::from_u128(value);
        assert_eq!(encoded.to_u128(), value);
        assert_eq!(
            encoded.limbs(),
            [0x7654_3210, 0xfedc_ba98, 0x89ab_cdef, 0x0123_4567]
        );

        const OFFSET_275: u32 = 275;
        let max_valid = u128::MAX - OFFSET_275 as u128;
        assert!(Fp128::from_u128(max_valid).is_canonical(OFFSET_275));
        assert!(!Fp128::from_u128(max_valid + 1).is_canonical(OFFSET_275));
        assert!(!Fp128::ZERO.is_canonical(0));

        assert!(validate_working_set(40, 60, 100).is_ok());
        assert!(validate_working_set(40, 61, 100).is_err_and(|e| e.is_capacity_error()));
        assert!(validate_working_set(u64::MAX, 1, u64::MAX).is_err());
        assert!(MetalError::InputTooLong(usize::MAX).is_capacity_error());
        assert!(MetalError::BufferTooLong {
            requested: 2,
            maximum: 1
        }
        .is_capacity_error());
        assert!(!MetalError::EmptyInput.is_capacity_error());
    }
}
