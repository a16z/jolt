//! Proof-facing materialized trace row (`JoltTraceRow`).
//!
//! `JoltTraceRow` is a compact, `Copy` row shared by execution and proving after
//! final bytecode expansion. Its **logical proof columns** are
//! exposed through accessors, while the **physical storage** is private and free
//! to alias mutually-exclusive or equal values for final memory rows.
//!
//! # Value slots
//!
//! The per-cycle witness values occupy four 64-bit slots whose meaning depends
//! on the final row class (non-memory / load / store). The constructor checks
//! equalities between logical register and RAM observations, then stores one
//! value per alias: a load's `RamReadValue`, `RamWriteValue`, and
//! `RdWriteValue` are one slot, and a store's `RamWriteValue` and `Rs2Value`
//! are one slot. The cached `Load`/`Store` circuit flags determine the class on
//! read, so storage stays flat (no separate discriminant).
//!
//! # Crate boundaries
//!
//! This type lives in `jolt-riscv` and depends only on `jolt-riscv`-native
//! types. Producers supply logical register and RAM observations to the checked
//! constructor, which owns the final memory-row contract. The
//! lookup-table accessor lives in `jolt-lookup-tables`.
//!
//! # Logical vs physical
//!
//! Proof code must depend on the logical accessors (`rs1_value`, `ram_address`,
//! ...), never on the private storage slots, so the physical layout stays
//! swappable.

use crate::{
    CircuitFlagSet, CircuitFlags, Flags, InstructionFlagSet, InstructionFlags, JoltInstruction,
    JoltInstructionKind, JoltInstructionRow, JoltInstructionTag, NormalizedOperands,
    NUM_CIRCUIT_FLAGS, NUM_INSTRUCTION_FLAGS,
};
#[cfg(feature = "serialization")]
use serde::{Deserialize, Serialize, Serializer};

/// Largest register id storable in a register-id byte. `0xFF` is reserved as the
/// `None` sentinel, so ids must be `<= 254`. Jolt's register file
/// (`REGISTER_COUNT = 128`) sits well within this bound; the limit is a
/// storage-format detail, not a protocol fact.
const MAX_REGISTER_ID: u8 = u8::MAX - 1;

const REGISTER_NONE: u8 = u8::MAX;

/// The meta word holds the circuit flags in its low `NUM_CIRCUIT_FLAGS` bits (16
/// in base builds, 26 with field-inline), then the instruction flags without
/// `IsNoop`: the flags below `IsNoop` keep their bit and the ones above it move
/// down one. `IsNoop` is derived from `bytecode_pc == NOOP_PC`, and the
/// immediate's sign is control bit 7.
const META_INSTRUCTION_FLAGS_SHIFT: u32 = NUM_CIRCUIT_FLAGS as u32;
const META_CIRCUIT_FLAGS_MASK: u32 = (1 << META_INSTRUCTION_FLAGS_SHIFT) - 1;
const IS_NOOP_BIT: u32 = InstructionFlags::IsNoop as u32;
const META_LOW_INSTRUCTION_FLAGS: u32 = (1 << IS_NOOP_BIT) - 1;
const META_STORED_INSTRUCTION_FLAG_BITS: u32 = NUM_INSTRUCTION_FLAGS as u32 - 1;
const META_STORED_INSTRUCTION_FLAGS_MASK: u32 = (1 << META_STORED_INSTRUCTION_FLAG_BITS) - 1;

const CAPTURE_RS1: u8 = 1;
const CAPTURE_RS2: u8 = 1 << 1;
const CAPTURE_RD: u8 = 1 << 2;
const VIRTUAL_SEQUENCE_PRESENT: u8 = 1 << 3;
const INTEGER_RS1: u8 = 1 << 4;
const INTEGER_RS2: u8 = 1 << 5;
const INTEGER_RD: u8 = 1 << 6;

const _: () = {
    assert!(META_INSTRUCTION_FLAGS_SHIFT + META_STORED_INSTRUCTION_FLAG_BITS <= u32::BITS);
    let instruction_mask = META_STORED_INSTRUCTION_FLAGS_MASK << META_INSTRUCTION_FLAGS_SHIFT;
    assert!(META_CIRCUIT_FLAGS_MASK & instruction_mask == 0);
    let capture_mask = CAPTURE_RS1 | CAPTURE_RS2 | CAPTURE_RD;
    let integer_mask = INTEGER_RS1 | INTEGER_RS2 | INTEGER_RD;
    assert!(capture_mask.count_ones() == 3);
    assert!(integer_mask.count_ones() == 3);
    assert!(capture_mask & integer_mask == 0);
    assert!((capture_mask | integer_mask) & VIRTUAL_SEQUENCE_PRESENT == 0);
    assert!(capture_mask | integer_mask | VIRTUAL_SEQUENCE_PRESENT | IMM_NEGATIVE == u8::MAX);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub struct RegisterRead {
    pub register: u8,
    pub value: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub struct RegisterWrite {
    pub register: u8,
    pub pre_value: u64,
    pub post_value: u64,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub struct RegisterState {
    pub rs1: Option<RegisterRead>,
    pub rs2: Option<RegisterRead>,
    pub rd: Option<RegisterWrite>,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub struct RamRead {
    pub address: u64,
    pub value: u64,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub struct RamWrite {
    pub address: u64,
    pub pre_value: u64,
    pub post_value: u64,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serialization", derive(Serialize, Deserialize))]
pub enum RamAccess {
    Read(RamRead),
    Write(RamWrite),
    #[default]
    NoOp,
}

impl From<RamRead> for RamAccess {
    fn from(read: RamRead) -> Self {
        Self::Read(read)
    }
}

impl From<RamWrite> for RamAccess {
    fn from(write: RamWrite) -> Self {
        Self::Write(write)
    }
}

impl From<()> for RamAccess {
    fn from((): ()) -> Self {
        Self::NoOp
    }
}

/// A final row violates its representation or observation contract.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TraceRowError {
    #[error("immediate |{imm}| does not fit the u64 magnitude encoding")]
    ImmTooWide { imm: i128 },
    /// A register id does not fit the compact `u8` storage (with `0xFF`
    /// reserved as the `None` sentinel).
    #[error("register id {id} exceeds the compact storage bound (max {max})", max = MAX_REGISTER_ID)]
    RegisterIdTooWide { id: u8 },
    #[error("captured {operand} register {actual} does not match integer operand {expected:?}")]
    RegisterMismatch {
        operand: &'static str,
        expected: Option<u8>,
        actual: u8,
    },
    #[error("RAM access does not match final instruction {kind:?}")]
    RamAccessMismatch { kind: JoltInstructionKind },
    #[error("memory values or register captures do not match final instruction {kind:?}")]
    MemoryValueMismatch { kind: JoltInstructionKind },
    #[error("no-op rows cannot capture register or RAM effects")]
    NoOpEffects,
    #[error("bytecode PC {pc} is invalid for {kind:?}: only no-ops occupy slot zero")]
    InvalidBytecodePc { kind: JoltInstructionKind, pc: u32 },
    #[error("no-op rows cannot be compressed or first in a virtual sequence")]
    NoOpMetadata,
}

/// Four aliased 64-bit value slots. Their logical meaning depends on the row's
/// class (derived from the cached `Load`/`Store` circuit flags):
/// [`JoltTraceRow::new`] packs them and the [`JoltTraceRow`] accessors read
/// them back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::NoUninit))]
#[repr(C)]
struct TraceValueSlots {
    slot0: u64,
    slot1: u64,
    slot2: u64,
    slot3: u64,
}

/// Compact, copyable proof-facing trace row (balanced packed, 64 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::NoUninit))]
#[repr(C)]
pub struct JoltTraceRow {
    values: TraceValueSlots,
    unexpanded_pc: u64,
    imm_abs: u64,
    bytecode_pc: u32,
    meta: u32,
    /// Final Jolt instruction tag (stable identity, not a dense index). The
    /// lookup-table routing is derived from this in `jolt-lookup-tables`.
    jolt_tag: u16,
    virtual_sequence_remaining: u16,
    /// Full encoded operand ids, including field registers, or `0xFF` (None).
    rs1_id: u8,
    rs2_id: u8,
    rd_id: u8,
    control: u8,
}

use layout::{IMM_NEGATIVE, LOAD, NOOP_PC, STORE};

/// Physical offsets in the row and the logical decoding shared by native
/// accessors and device header generators. No instruction sets both Load and
/// Store (the `load_store_exclusive` test in `instructions` pins the flag
/// table), so a decoder may test the two flags in either order.
#[doc(hidden)]
pub mod layout {
    use super::{
        pack_meta, CircuitFlags, InstructionFlagSet, InstructionFlags, JoltTraceRow,
        TraceValueSlots, INTEGER_RD, INTEGER_RS1, INTEGER_RS2, IS_NOOP_BIT,
        META_INSTRUCTION_FLAGS_SHIFT,
    };
    use core::mem::offset_of;

    pub const SIZE: usize = size_of::<JoltTraceRow>();
    pub const IMM_NEGATIVE: u8 = 1 << 7;
    pub const INTEGER_MASKS: [u8; 3] = [INTEGER_RS1, INTEGER_RS2, INTEGER_RD];
    pub const INSTRUCTION_SHIFT: u32 = META_INSTRUCTION_FLAGS_SHIFT;

    /// Bit after removing the profile-dependent offset. IsNoop is not stored.
    pub fn instruction_mask(flag: InstructionFlags) -> u32 {
        pack_meta(Default::default(), InstructionFlagSet::default().set(flag)) >> INSTRUCTION_SHIFT
    }

    pub const LOAD: u32 = 1 << CircuitFlags::Load as u32;
    pub const STORE: u32 = 1 << CircuitFlags::Store as u32;
    pub const VIRTUAL: u32 = 1 << CircuitFlags::VirtualInstruction as u32;
    pub const FIRST: u32 = 1 << CircuitFlags::IsFirstInSequence as u32;
    pub const WRITE_LOOKUP_OUTPUT: u32 = 1 << CircuitFlags::WriteLookupOutputToRD as u32;
    pub const NOOP_PC: u32 = 0;

    /// The row as the `u64` words a little-endian device reads in place. A
    /// flag's bit below is its position in the word that holds its field,
    /// word `offset / 8`.
    pub const WORDS: usize = SIZE / size_of::<u64>();

    const fn shift_in_word(offset: usize) -> u32 {
        (offset % size_of::<u64>()) as u32 * u8::BITS
    }

    const META_SHIFT: u32 = shift_in_word(offset_of!(JoltTraceRow, meta));
    pub const LOAD_BIT: u32 = META_SHIFT + LOAD.trailing_zeros();
    pub const STORE_BIT: u32 = META_SHIFT + STORE.trailing_zeros();
    pub const IMM_NEGATIVE_BIT: u32 =
        shift_in_word(offset_of!(JoltTraceRow, control)) + IMM_NEGATIVE.trailing_zeros();

    pub const fn circuit_flag_bit(flag: CircuitFlags) -> u32 {
        META_SHIFT + flag as u32
    }

    /// `None` for `IsNoop`, which the row does not store.
    pub const fn instruction_flag_bit(flag: InstructionFlags) -> Option<u32> {
        let bit = flag as u32;
        if bit == IS_NOOP_BIT {
            None
        } else if bit < IS_NOOP_BIT {
            Some(META_SHIFT + META_INSTRUCTION_FLAGS_SHIFT + bit)
        } else {
            Some(META_SHIFT + META_INSTRUCTION_FLAGS_SHIFT + bit - 1)
        }
    }

    #[cfg(feature = "bytemuck")]
    pub fn words(row: &JoltTraceRow) -> [u64; WORDS] {
        bytemuck::must_cast(*row)
    }

    macro_rules! fields {
        ($($field:ident),*) => {
            pub const FIELDS: &[(&str, usize)] = &[
                $((stringify!($field), offset_of!(JoltTraceRow, $field)),)*
            ];
        };
    }

    fields!(
        values,
        unexpanded_pc,
        imm_abs,
        bytecode_pc,
        meta,
        jolt_tag,
        virtual_sequence_remaining,
        rs1_id,
        rs2_id,
        rd_id,
        control
    );

    #[derive(Clone, Copy)]
    pub struct Value {
        pub name: &'static str,
        pub load: Option<usize>,
        pub store: Option<usize>,
        pub other: Option<usize>,
    }

    macro_rules! offset {
        (zero) => {
            None
        };
        ($slot:ident) => {
            Some(offset_of!(JoltTraceRow, values) + offset_of!(TraceValueSlots, $slot))
        };
    }
    macro_rules! read {
        ($row:ident, zero) => {
            0
        };
        ($row:ident, $slot:ident) => {
            $row.values.$slot
        };
    }

    macro_rules! values {
        ($($name:ident: $load:ident, $store:ident, $other:ident;)*) => {
            pub const VALUES: &[Value] = &[$(Value {
                name: stringify!($name),
                load: offset!($load),
                store: offset!($store),
                other: offset!($other),
            }),*];

            impl JoltTraceRow {
                $(
                    #[inline(always)]
                    pub fn $name(&self) -> u64 {
                        if self.is_load() {
                            read!(self, $load)
                        } else if self.is_store() {
                            read!(self, $store)
                        } else {
                            read!(self, $other)
                        }
                    }
                )*
            }
        };
    }

    values! {
        //                 Load   Store  Other
        rs1_value:         slot0, slot0, slot0;
        rs2_value:         zero,  slot1, slot1;
        rd_pre_value:      slot2, zero,  slot2;
        rd_write_value:    slot3, zero,  slot3;
        ram_address:       slot1, slot3, zero;
        ram_read_value:    slot3, slot2, zero;
        ram_write_value:   slot3, slot1, zero;
    }
}

#[cfg(feature = "serialization")]
#[derive(Serialize)]
struct TraceRowWire {
    instruction: JoltInstructionRow,
    registers: RegisterState,
    ram_access: RamAccess,
    bytecode_pc: u32,
}

#[cfg(feature = "serialization")]
impl Serialize for JoltTraceRow {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        TraceRowWire {
            instruction: self.instruction(),
            registers: self.registers(),
            ram_access: self.ram_access(),
            bytecode_pc: self.bytecode_pc,
        }
        .serialize(serializer)
    }
}

const _: () = assert!(
    core::mem::size_of::<JoltTraceRow>() == 64,
    "JoltTraceRow must stay 64 bytes; any size change should be intentional and reviewed"
);

impl Default for JoltTraceRow {
    /// The canonical no-op/padding row, whose logical accessors match a
    /// `NoOp` cycle (in particular `IsNoop` is set).
    #[expect(
        clippy::expect_used,
        reason = "the canonical no-op satisfies the checked row contract"
    )]
    fn default() -> Self {
        Self::new(
            JoltInstructionRow::default(),
            RegisterState::default(),
            RamAccess::NoOp,
            NOOP_PC,
        )
        .expect("the canonical no-op satisfies the checked row contract")
    }
}

impl JoltTraceRow {
    /// Build a final row from logical observations and an already resolved PC.
    ///
    /// This checks slot aliasing, captured integer-register identities, storage
    /// bounds, and the reserved no-op PC. Accepted instruction metadata is
    /// reconstructed exactly. No-ops cannot be compressed or first in a
    /// sequence: their proof flags do not retain those booleans. The producer's
    /// program mapper must establish that the PC identifies this instruction
    /// in its bytecode.
    pub fn new(
        instruction: JoltInstructionRow,
        registers: RegisterState,
        ram_access: RamAccess,
        bytecode_pc: u32,
    ) -> Result<Self, TraceRowError> {
        let kind = instruction.instruction_kind;
        let lowered = JoltInstruction::from(instruction);
        let circuit_flags = lowered.circuit_flags();
        let instruction_flags = lowered.instruction_flags();
        let is_noop = instruction_flags.get(InstructionFlags::IsNoop);
        // `is_noop` and `instruction_flags` derive `IsNoop` from `bytecode_pc == NOOP_PC`,
        // which this check makes exact; `new` is the only constructor (`Default`
        // calls it).
        if is_noop != (bytecode_pc == NOOP_PC) {
            return Err(TraceRowError::InvalidBytecodePc {
                kind,
                pc: bytecode_pc,
            });
        }
        if is_noop && (instruction.is_first_in_sequence || instruction.is_compressed) {
            return Err(TraceRowError::NoOpMetadata);
        }
        if is_noop && (registers != RegisterState::default() || ram_access != RamAccess::NoOp) {
            return Err(TraceRowError::NoOpEffects);
        }

        let integer_operands = instruction.integer_operands();
        for (operand, expected, actual) in [
            (
                "rs1",
                integer_operands.rs1,
                registers.rs1.map(|read| read.register),
            ),
            (
                "rs2",
                integer_operands.rs2,
                registers.rs2.map(|read| read.register),
            ),
            (
                "rd",
                integer_operands.rd,
                registers.rd.map(|write| write.register),
            ),
        ] {
            if let Some(actual) = actual {
                if expected != Some(actual) {
                    return Err(TraceRowError::RegisterMismatch {
                        operand,
                        expected,
                        actual,
                    });
                }
            }
        }

        let rs1_value = registers.rs1.map_or(0, |read| read.value);
        let rs2_value = registers.rs2.map_or(0, |read| read.value);
        let rd_pre_value = registers.rd.map_or(0, |write| write.pre_value);
        let rd_write_value = registers.rd.map_or(0, |write| write.post_value);
        let values = if circuit_flags.get(CircuitFlags::Load) {
            let RamAccess::Read(read) = ram_access else {
                return Err(TraceRowError::RamAccessMismatch { kind });
            };
            if registers.rs2.is_some() || read.value != rd_write_value {
                return Err(TraceRowError::MemoryValueMismatch { kind });
            }
            TraceValueSlots {
                slot0: rs1_value,
                slot1: read.address,
                slot2: rd_pre_value,
                slot3: rd_write_value,
            }
        } else if circuit_flags.get(CircuitFlags::Store) {
            let RamAccess::Write(write) = ram_access else {
                return Err(TraceRowError::RamAccessMismatch { kind });
            };
            if registers.rd.is_some() || write.post_value != rs2_value {
                return Err(TraceRowError::MemoryValueMismatch { kind });
            }
            TraceValueSlots {
                slot0: rs1_value,
                slot1: rs2_value,
                slot2: write.pre_value,
                slot3: write.address,
            }
        } else {
            if ram_access != RamAccess::NoOp {
                return Err(TraceRowError::RamAccessMismatch { kind });
            }
            TraceValueSlots {
                slot0: rs1_value,
                slot1: rs2_value,
                slot2: rd_pre_value,
                slot3: rd_write_value,
            }
        };

        let imm = instruction.operands.imm;
        let imm_magnitude = imm.unsigned_abs();
        if imm_magnitude > u64::MAX as u128 {
            return Err(TraceRowError::ImmTooWide { imm });
        }

        let control = (u8::from(registers.rs1.is_some()) * CAPTURE_RS1)
            | (u8::from(registers.rs2.is_some()) * CAPTURE_RS2)
            | (u8::from(registers.rd.is_some()) * CAPTURE_RD)
            | (u8::from(instruction.virtual_sequence_remaining.is_some())
                * VIRTUAL_SEQUENCE_PRESENT)
            | (u8::from(integer_operands.rs1.is_some()) * INTEGER_RS1)
            | (u8::from(integer_operands.rs2.is_some()) * INTEGER_RS2)
            | (u8::from(integer_operands.rd.is_some()) * INTEGER_RD)
            | (u8::from(imm < 0) * IMM_NEGATIVE);

        Ok(Self {
            values,
            unexpanded_pc: instruction.address as u64,
            imm_abs: imm_magnitude as u64,
            bytecode_pc,
            meta: pack_meta(circuit_flags, instruction_flags),
            jolt_tag: kind.tag().0,
            virtual_sequence_remaining: instruction.virtual_sequence_remaining.unwrap_or(0),
            rs1_id: checked_register_id(instruction.operands.rs1)?,
            rs2_id: checked_register_id(instruction.operands.rs2)?,
            rd_id: checked_register_id(instruction.operands.rd)?,
            control,
        })
    }

    /// Expanded PC (local bytecode index) as a raw integer.
    #[inline(always)]
    pub fn pc(&self) -> u64 {
        self.bytecode_pc as u64
    }

    /// Source RV64 instruction address.
    #[inline(always)]
    pub fn unexpanded_pc(&self) -> u64 {
        self.unexpanded_pc
    }

    #[inline]
    pub fn virtual_sequence_remaining(&self) -> Option<u16> {
        (self.control & VIRTUAL_SEQUENCE_PRESENT != 0).then_some(self.virtual_sequence_remaining)
    }

    /// Reconstruct the full encoded instruction, including field operands.
    #[inline]
    #[expect(
        clippy::expect_used,
        reason = "the private instruction tag is stored only by the checked constructor"
    )]
    pub fn instruction(&self) -> JoltInstructionRow {
        JoltInstructionRow {
            instruction_kind: self.instruction_kind().expect("checked instruction tag"),
            address: self.unexpanded_pc as usize,
            operands: NormalizedOperands {
                rs1: register_index(self.rs1_id),
                rs2: register_index(self.rs2_id),
                rd: register_index(self.rd_id),
                imm: self.imm(),
            },
            virtual_sequence_remaining: self.virtual_sequence_remaining(),
            is_first_in_sequence: self.circuit_flags().get(CircuitFlags::IsFirstInSequence),
            is_compressed: self.circuit_flags().get(CircuitFlags::IsCompressed),
        }
    }

    #[inline(always)]
    pub fn imm(&self) -> i128 {
        let magnitude = self.imm_abs as i128;
        if self.control & IMM_NEGATIVE != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    #[inline(always)]
    pub fn rs1_index(&self) -> Option<u8> {
        (self.control & INTEGER_RS1 != 0).then_some(self.rs1_id)
    }

    #[inline(always)]
    pub fn rs2_index(&self) -> Option<u8> {
        (self.control & INTEGER_RS2 != 0).then_some(self.rs2_id)
    }

    #[inline(always)]
    pub fn rd_index(&self) -> Option<u8> {
        (self.control & INTEGER_RD != 0).then_some(self.rd_id)
    }

    #[inline]
    pub fn rs1_read(&self) -> Option<RegisterRead> {
        (self.control & CAPTURE_RS1 != 0).then_some(RegisterRead {
            register: self.rs1_id,
            value: self.values.slot0,
        })
    }

    #[inline]
    pub fn rs2_read(&self) -> Option<RegisterRead> {
        (self.control & CAPTURE_RS2 != 0).then_some(RegisterRead {
            register: self.rs2_id,
            value: self.values.slot1,
        })
    }

    #[inline]
    pub fn rd_write(&self) -> Option<RegisterWrite> {
        (self.control & CAPTURE_RD != 0).then_some(RegisterWrite {
            register: self.rd_id,
            pre_value: self.values.slot2,
            post_value: self.values.slot3,
        })
    }

    #[inline]
    pub fn registers(&self) -> RegisterState {
        RegisterState {
            rs1: self.rs1_read(),
            rs2: self.rs2_read(),
            rd: self.rd_write(),
        }
    }

    #[inline]
    pub fn ram_access(&self) -> RamAccess {
        if self.is_load() {
            RamAccess::Read(RamRead {
                address: self.ram_address(),
                value: self.ram_read_value(),
            })
        } else if self.is_store() {
            RamAccess::Write(RamWrite {
                address: self.ram_address(),
                pre_value: self.ram_read_value(),
                post_value: self.ram_write_value(),
            })
        } else {
            RamAccess::NoOp
        }
    }

    #[inline(always)]
    pub fn circuit_flags(&self) -> CircuitFlagSet {
        CircuitFlagSet::from_bits(self.meta & META_CIRCUIT_FLAGS_MASK)
    }

    #[inline(always)]
    pub fn instruction_flags(&self) -> InstructionFlagSet {
        let stored =
            (self.meta >> META_INSTRUCTION_FLAGS_SHIFT) & META_STORED_INSTRUCTION_FLAGS_MASK;
        let bits = (stored & META_LOW_INSTRUCTION_FLAGS)
            | ((stored & !META_LOW_INSTRUCTION_FLAGS) << 1)
            | (u32::from(self.is_noop()) << IS_NOOP_BIT);
        InstructionFlagSet::from_bits(bits as u8)
    }

    #[inline(always)]
    pub fn is_load(&self) -> bool {
        self.meta & LOAD != 0
    }

    #[inline(always)]
    pub fn is_store(&self) -> bool {
        self.meta & STORE != 0
    }

    #[inline(always)]
    pub fn is_noop(&self) -> bool {
        self.bytecode_pc == NOOP_PC
    }

    /// Stable final-row identity, reconstructed from the cached tag.
    #[inline]
    pub fn instruction_kind(&self) -> Option<JoltInstructionKind> {
        JoltInstructionKind::from_tag(JoltInstructionTag(self.jolt_tag))
    }
}

#[inline]
fn pack_meta(circuit_flags: CircuitFlagSet, instruction_flags: InstructionFlagSet) -> u32 {
    let bits = u32::from(instruction_flags.bits());
    let stored = (bits & META_LOW_INSTRUCTION_FLAGS) | ((bits >> 1) & !META_LOW_INSTRUCTION_FLAGS);
    circuit_flags.bits() | (stored << META_INSTRUCTION_FLAGS_SHIFT)
}

#[inline(always)]
fn checked_register_id(id: Option<u8>) -> Result<u8, TraceRowError> {
    match id {
        None => Ok(REGISTER_NONE),
        Some(id) if id <= MAX_REGISTER_ID => Ok(id),
        Some(id) => Err(TraceRowError::RegisterIdTooWide { id }),
    }
}

#[inline(always)]
fn register_index(id: u8) -> Option<u8> {
    (id != REGISTER_NONE).then_some(id)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use super::*;
    use crate::CIRCUIT_FLAGS;

    fn instruction(kind: JoltInstructionKind, operands: NormalizedOperands) -> JoltInstructionRow {
        JoltInstructionRow {
            instruction_kind: kind,
            address: 0x8000_0000,
            operands,
            virtual_sequence_remaining: None,
            is_first_in_sequence: false,
            is_compressed: false,
        }
    }

    #[test]
    fn default_is_canonical_no_op() {
        let row = JoltTraceRow::default();
        assert_eq!(row.instruction(), JoltInstructionRow::default());
        assert_eq!(row.registers(), RegisterState::default());
        assert_eq!(row.ram_access(), RamAccess::NoOp);
        assert_eq!(row.pc(), 0);
        assert_eq!(row.unexpanded_pc(), 0);
        assert_eq!(row.imm(), 0);
        assert_eq!(row.rs1_index(), None);
        assert!(row.is_noop());
        assert!(!row.is_load() && !row.is_store());
        for value in [
            row.rs1_value(),
            row.rs2_value(),
            row.rd_pre_value(),
            row.rd_write_value(),
            row.ram_address(),
            row.ram_read_value(),
            row.ram_write_value(),
        ] {
            assert_eq!(value, 0);
        }
        let instruction = JoltInstructionRow {
            address: 0x8000_0000,
            operands: NormalizedOperands {
                rs1: Some(2),
                rs2: Some(3),
                rd: Some(4),
                imm: -7,
            },
            virtual_sequence_remaining: Some(3),
            ..Default::default()
        };
        let source_noop =
            JoltTraceRow::new(instruction, RegisterState::default(), RamAccess::NoOp, 0).unwrap();
        assert_eq!(source_noop.instruction(), instruction);
        assert_ne!(source_noop, row);
    }

    #[test]
    fn instruction_and_capture_presence_round_trip_independently() {
        for remaining in [None, Some(0), Some(u16::MAX)] {
            let mut source = instruction(
                JoltInstructionKind::ADDI,
                NormalizedOperands {
                    rs1: Some(2),
                    rs2: None,
                    rd: Some(1),
                    imm: -i128::from(u64::MAX),
                },
            );
            source.virtual_sequence_remaining = remaining;
            source.is_first_in_sequence = true;
            source.is_compressed = true;
            for read in [
                None,
                Some(RegisterRead {
                    register: 2,
                    value: 0,
                }),
            ] {
                let registers = RegisterState {
                    rs1: read,
                    ..Default::default()
                };
                let row = JoltTraceRow::new(source, registers, RamAccess::NoOp, 7).unwrap();
                assert_eq!(row.instruction(), source);
                assert_eq!(row.registers(), registers);
                assert_eq!(row.rs1_value(), 0);
                assert_eq!(row.rs1_index(), Some(2));
                assert_eq!(row.rd_index(), Some(1));
                assert_eq!(row.rd_write(), None);
            }
        }
    }

    #[test]
    fn non_memory_row_round_trips_columns() {
        let source = instruction(
            JoltInstructionKind::ADD,
            NormalizedOperands {
                rs1: Some(2),
                rs2: Some(3),
                rd: Some(1),
                imm: 0,
            },
        );
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 2,
                value: 11,
            }),
            rs2: Some(RegisterRead {
                register: 3,
                value: 22,
            }),
            rd: Some(RegisterWrite {
                register: 1,
                pre_value: 33,
                post_value: 44,
            }),
        };
        let row = JoltTraceRow::new(source, registers, RamAccess::NoOp, 7).unwrap();
        assert_eq!(row.registers(), registers);
        assert_eq!(row.ram_access(), RamAccess::NoOp);
        assert_eq!(row.rs1_value(), 11);
        assert_eq!(row.rs2_value(), 22);
        assert_eq!(row.rd_pre_value(), 33);
        assert_eq!(row.rd_write_value(), 44);
        assert_eq!(row.ram_address(), 0);
        assert_eq!(row.ram_read_value(), 0);
        assert_eq!(row.ram_write_value(), 0);
    }

    #[test]
    fn load_row_preserves_distinct_execution_and_proof_ram_views() {
        let source = instruction(
            JoltInstructionKind::LD,
            NormalizedOperands {
                rs1: Some(10),
                rs2: None,
                rd: Some(11),
                imm: 8,
            },
        );
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 10,
                value: 0x1000,
            }),
            rd: Some(RegisterWrite {
                register: 11,
                pre_value: 5,
                post_value: 0xdead_beef,
            }),
            ..Default::default()
        };
        let ram = RamAccess::Read(RamRead {
            address: 0x1008,
            value: 0xdead_beef,
        });
        let row = JoltTraceRow::new(source, registers, ram, 3).unwrap();
        assert_eq!(row.registers(), registers);
        assert_eq!(row.ram_access(), ram);
        assert_eq!(row.rs1_value(), 0x1000);
        assert_eq!(row.rs2_value(), 0);
        assert_eq!(row.rd_pre_value(), 5);
        assert_eq!(row.rd_write_value(), 0xdead_beef);
        assert_eq!(row.ram_address(), 0x1008);
        assert_eq!(row.ram_read_value(), 0xdead_beef);
        assert_eq!(row.ram_write_value(), 0xdead_beef);
    }

    #[test]
    fn store_row_round_trips_aliased_values() {
        let source = instruction(
            JoltInstructionKind::SD,
            NormalizedOperands {
                rs1: Some(10),
                rs2: Some(12),
                rd: None,
                imm: -4,
            },
        );
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 10,
                value: 0x3000,
            }),
            rs2: Some(RegisterRead {
                register: 12,
                value: 0x1234,
            }),
            rd: None,
        };
        let ram = RamAccess::Write(RamWrite {
            address: 0x2ffc,
            pre_value: 0x5678,
            post_value: 0x1234,
        });
        let row = JoltTraceRow::new(source, registers, ram, 9).unwrap();
        assert_eq!(row.registers(), registers);
        assert_eq!(row.ram_access(), ram);
        assert_eq!(row.rs1_value(), 0x3000);
        assert_eq!(row.rs2_value(), 0x1234);
        assert_eq!(row.rd_pre_value(), 0);
        assert_eq!(row.rd_write_value(), 0);
        assert_eq!(row.ram_address(), 0x2ffc);
        assert_eq!(row.ram_read_value(), 0x5678);
        assert_eq!(row.ram_write_value(), 0x1234);
    }

    #[test]
    fn malformed_register_and_memory_observations_are_rejected() {
        let source = instruction(
            JoltInstructionKind::ADDI,
            NormalizedOperands {
                rs1: Some(2),
                rs2: None,
                rd: Some(1),
                imm: 0,
            },
        );
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 200,
                value: 0,
            }),
            ..Default::default()
        };
        assert!(matches!(
            JoltTraceRow::new(source, registers, RamAccess::NoOp, 1),
            Err(TraceRowError::RegisterMismatch { .. })
        ));
        for (kind, ram) in [
            (
                JoltInstructionKind::ADD,
                RamAccess::Read(RamRead::default()),
            ),
            (
                JoltInstructionKind::ADD,
                RamAccess::Write(RamWrite::default()),
            ),
            (JoltInstructionKind::LD, RamAccess::NoOp),
            (
                JoltInstructionKind::LD,
                RamAccess::Write(RamWrite::default()),
            ),
            (JoltInstructionKind::SD, RamAccess::NoOp),
            (JoltInstructionKind::SD, RamAccess::Read(RamRead::default())),
        ] {
            let source = instruction(kind, NormalizedOperands::default());
            assert!(matches!(
                JoltTraceRow::new(source, RegisterState::default(), ram, 1),
                Err(TraceRowError::RamAccessMismatch { .. })
            ));
        }
        for (kind, ram) in [
            (
                JoltInstructionKind::LD,
                RamAccess::Read(RamRead {
                    address: 8,
                    value: 1,
                }),
            ),
            (
                JoltInstructionKind::SD,
                RamAccess::Write(RamWrite {
                    address: 8,
                    pre_value: 0,
                    post_value: 1,
                }),
            ),
        ] {
            let source = instruction(kind, NormalizedOperands::default());
            assert!(matches!(
                JoltTraceRow::new(source, RegisterState::default(), ram, 1),
                Err(TraceRowError::MemoryValueMismatch { .. })
            ));
        }
    }

    #[test]
    fn reserved_pc_and_noop_effects_are_rejected() {
        for (kind, pc) in [
            (JoltInstructionKind::NoOp, 1),
            (JoltInstructionKind::ADD, 0),
        ] {
            let source = instruction(kind, NormalizedOperands::default());
            assert!(matches!(
                JoltTraceRow::new(source, RegisterState::default(), RamAccess::NoOp, pc),
                Err(TraceRowError::InvalidBytecodePc { .. })
            ));
        }
        let captured_zero = RegisterState {
            rs1: Some(RegisterRead {
                register: 0,
                value: 0,
            }),
            ..Default::default()
        };
        assert!(matches!(
            JoltTraceRow::new(
                JoltInstructionRow::default(),
                captured_zero,
                RamAccess::NoOp,
                0
            ),
            Err(TraceRowError::NoOpEffects)
        ));
        for (is_first_in_sequence, is_compressed) in [(true, false), (false, true)] {
            let source = JoltInstructionRow {
                is_first_in_sequence,
                is_compressed,
                ..Default::default()
            };
            assert!(matches!(
                JoltTraceRow::new(source, RegisterState::default(), RamAccess::NoOp, 0),
                Err(TraceRowError::NoOpMetadata)
            ));
        }
    }

    #[test]
    fn storage_overflows_are_rejected() {
        let too_wide = instruction(
            JoltInstructionKind::ADDI,
            NormalizedOperands {
                imm: i128::MAX,
                ..Default::default()
            },
        );
        assert!(matches!(
            JoltTraceRow::new(too_wide, RegisterState::default(), RamAccess::NoOp, 1),
            Err(TraceRowError::ImmTooWide { .. })
        ));
        let reserved = instruction(
            JoltInstructionKind::ADD,
            NormalizedOperands {
                rs1: Some(REGISTER_NONE),
                ..Default::default()
            },
        );
        assert!(matches!(
            JoltTraceRow::new(reserved, RegisterState::default(), RamAccess::NoOp, 1),
            Err(TraceRowError::RegisterIdTooWide { .. })
        ));
    }

    #[test]
    fn flags_round_trip_through_meta() {
        let stored_flags = (0..NUM_INSTRUCTION_FLAGS as u8)
            .filter(|&bit| bit != InstructionFlags::IsNoop as u8)
            .map(|bit| InstructionFlagSet::from_bits(1 << bit));
        for circuit_flag in CIRCUIT_FLAGS {
            let circuit_flags = CircuitFlagSet::default().set(circuit_flag);
            for instruction_flags in stored_flags.clone() {
                for imm_negative in [false, true] {
                    for bytecode_pc in [0, 1] {
                        let row = JoltTraceRow {
                            meta: pack_meta(circuit_flags, instruction_flags),
                            control: if imm_negative { IMM_NEGATIVE } else { 0 },
                            imm_abs: 7,
                            bytecode_pc,
                            ..JoltTraceRow::default()
                        };
                        let expected = if bytecode_pc == 0 {
                            instruction_flags.set(InstructionFlags::IsNoop)
                        } else {
                            instruction_flags
                        };
                        assert_eq!(row.circuit_flags(), circuit_flags);
                        assert_eq!(row.instruction_flags(), expected);
                        assert_eq!(row.imm(), if imm_negative { -7 } else { 7 });
                    }
                }
            }
        }
    }

    /// Every final kind's row reports the flags its decoded instruction declares,
    /// including the halts' `Halt`/`HaltPanic` and the sequence and compression
    /// flags the row metadata contributes.
    #[test]
    fn trace_row_flags_match_the_decoded_instruction() {
        for &kind in JoltInstructionKind::ALL {
            let noop = kind == JoltInstructionKind::NoOp;
            let plain = instruction(
                kind,
                NormalizedOperands {
                    imm: -3,
                    ..Default::default()
                },
            );
            let sequenced = JoltInstructionRow {
                virtual_sequence_remaining: Some(0),
                is_first_in_sequence: true,
                is_compressed: true,
                ..plain
            };
            let sources = if noop {
                vec![plain]
            } else {
                vec![plain, sequenced]
            };
            for source in sources {
                let flags = JoltInstruction::from(source).circuit_flags();
                let ram = if flags.get(CircuitFlags::Load) {
                    RamAccess::Read(RamRead::default())
                } else if flags.get(CircuitFlags::Store) {
                    RamAccess::Write(RamWrite::default())
                } else {
                    RamAccess::NoOp
                };
                let row =
                    JoltTraceRow::new(source, RegisterState::default(), ram, u32::from(!noop))
                        .unwrap();
                let decoded = JoltInstruction::from(row.instruction());
                assert_eq!(row.circuit_flags(), decoded.circuit_flags(), "{kind:?}");
                assert_eq!(
                    row.instruction_flags(),
                    decoded.instruction_flags(),
                    "{kind:?}"
                );
                assert_eq!(row.is_noop(), noop, "{kind:?}");
                assert_eq!(row.imm(), -3, "{kind:?}");
            }
        }
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn field_operands_round_trip_while_integer_indices_use_the_canonical_projection() {
        for &kind in JoltInstructionKind::ALL {
            if crate::field_inline_operand_shape(kind).is_none() {
                continue;
            }
            let source = instruction(
                kind,
                NormalizedOperands {
                    rs1: Some(2),
                    rs2: Some(3),
                    rd: Some(4),
                    imm: 0,
                },
            );
            let expected = source.integer_operands();
            for (encoded, integer) in [
                (source.operands.rs1, expected.rs1),
                (source.operands.rs2, expected.rs2),
                (source.operands.rd, expected.rd),
            ] {
                assert!(integer.is_none() || integer == encoded);
            }
            let flags = JoltInstruction::from(source).circuit_flags();
            let ram = if flags.get(CircuitFlags::Load) {
                RamAccess::Read(RamRead::default())
            } else {
                RamAccess::NoOp
            };
            let row = JoltTraceRow::new(source, RegisterState::default(), ram, 1).unwrap();
            assert_eq!(row.instruction(), source);
            assert_eq!(row.rs1_index(), expected.rs1);
            assert_eq!(row.rs2_index(), expected.rs2);
            assert_eq!(row.rd_index(), expected.rd);
            assert_eq!(row.registers(), RegisterState::default());
        }
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn memory_accumulation_keeps_field_rs2_out_of_integer_captures() {
        let source = instruction(
            JoltInstructionKind::FIELD_LOAD_ACCUMULATE_FROM_MEMORY,
            NormalizedOperands {
                rs1: Some(2),
                rs2: Some(3),
                rd: Some(4),
                imm: 8,
            },
        );
        let registers = RegisterState {
            rs1: Some(RegisterRead {
                register: 2,
                value: 0x1000,
            }),
            rd: Some(RegisterWrite {
                register: 4,
                pre_value: 9,
                post_value: 23,
            }),
            ..Default::default()
        };
        let ram = RamAccess::Read(RamRead {
            address: 0x1008,
            value: 23,
        });
        let row = JoltTraceRow::new(source, registers, ram, 1).unwrap();
        assert_eq!(row.instruction(), source);
        assert_eq!(row.rs1_index(), Some(2));
        assert_eq!(row.rs2_index(), None);
        assert_eq!(row.rd_index(), Some(4));
        assert_eq!(row.ram_read_value(), 23);
        assert_eq!(row.rd_write_value(), 23);
        let illegal = RegisterState {
            rs2: Some(RegisterRead {
                register: 3,
                value: 0,
            }),
            ..registers
        };
        assert!(matches!(
            JoltTraceRow::new(source, illegal, ram, 1),
            Err(TraceRowError::RegisterMismatch {
                operand: "rs2",
                expected: None,
                ..
            })
        ));
    }
}
