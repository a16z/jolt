//! Proof-scoped native operands for the paired Product, ICR and Input slots.
mod terms;
pub(crate) use terms::InputTerms;

use super::instruction_input::InstructionInputRow;
use super::registers_read_write::RegisterCycleRow;
use crate::KernelError;
use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_claims::protocols::jolt::JoltPolynomialId;
use jolt_field::{Ring, Zero};
use jolt_metal::runtime::{Device, DeviceBuffer};
use jolt_metal::{ErrorClass, MetalError};
use jolt_riscv::{CircuitFlags, InstructionFlags, JoltTraceRow};
use jolt_sumcheck::SumcheckError;
use jolt_witness::witnesses::{lookup_values, Extract, NextIsNoop, WitnessEnv};
use jolt_witness::{RandomAccessRows, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex};
use tracing::Span;

pub(crate) const SOURCE_HEADER: &str = include_str!("native.metal");
const IMM_NEGATIVE: u32 = 31;
/// Bit of [`NativeCore::flags`] holding `NextIsNoop`: product flag 3, after
/// the five instruction-input flags.
pub(crate) const NEXT_IS_NOOP_FLAG: u32 = 8;
const SOURCE_CAP: usize = 12 << 30;
const SCRATCH_CAP: usize = 64 << 20;
const _: () = assert!(size_of::<NativeCore>() == 64 && size_of::<NativeLookup>() == 24);
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct NativeCore {
    pub(crate) rs1: u64,
    pub(crate) pc: u64,
    pub(crate) rs2: u64,
    pub(crate) rd: u64,
    pub(crate) imm_abs: u64,
    pub(crate) rd_pre: u64,
    pub(crate) lookup: u64,
    pub(crate) flags: u32,
    registers: u32,
}
impl NativeCore {
    pub(crate) fn pack(
        input: &InstructionInputRow,
        lookup: u64,
        product_flags: [bool; 5],
        registers: RegisterCycleRow,
    ) -> Result<Self, WitnessError> {
        let flags = input
            .flags()
            .into_iter()
            .chain(product_flags)
            .enumerate()
            .fold(0, |bits, (index, value)| bits | (u32::from(value) << index));
        // JoltTraceRow checks this magnitude at construction. Keep the check
        // here too: this adapter must never truncate a wider immediate.
        let imm_abs = u64::try_from(input.imm.0.unsigned_abs()).map_err(|_| {
            WitnessError::InvalidWitnessData {
                label: "native Metal operands",
                reason: "immediate magnitude exceeds the trace's u64 representation".into(),
            }
        })?;
        let indices = [
            registers.rs1.map_or(u8::MAX, |(index, _)| index),
            registers.rs2.map_or(u8::MAX, |(index, _)| index),
            registers.rd.map_or(u8::MAX, |(index, ..)| index),
            0,
        ];
        Ok(Self {
            rs1: input.rs1_value.0,
            pc: input.unexpanded_pc.0,
            rs2: input.rs2_value.0,
            rd: input.rd_write_value.0,
            imm_abs,
            rd_pre: registers.rd.map_or(0, |(_, pre, _)| pre),
            lookup,
            flags: flags | (u32::from(input.imm.0 < 0) << IMM_NEGATIVE),
            registers: u32::from_le_bytes(indices),
        })
    }
    pub(crate) fn operand(&self, column: u32) -> F {
        match column {
            0 => F::from_u64(self.rs1),
            1 => F::from_u64(self.pc),
            2 => F::from_u64(self.rs2),
            3 => {
                let value = i128::from(self.imm_abs);
                F::from_i128(if self.flags & (1 << IMM_NEGATIVE) != 0 {
                    -value
                } else {
                    value
                })
            }
            _ => F::from_u64(self.rd),
        }
    }
    pub(crate) fn product_flag(&self, index: usize) -> F {
        F::from_bool(self.flags & (1 << (index + 5)) != 0)
    }
    pub(crate) fn register_row(&self) -> RegisterCycleRow {
        let [rs1, rs2, rd, _] = self.registers.to_le_bytes();
        RegisterCycleRow {
            rs1: (rs1 != u8::MAX).then_some((rs1, self.rs1)),
            rs2: (rs2 != u8::MAX).then_some((rs2, self.rs2)),
            rd: (rd != u8::MAX).then_some((rd, self.rd_pre, self.rd)),
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct NativeLookup {
    pub(crate) left: u64,
    pub(crate) right_lo: u64,
    pub(crate) right_hi: u64,
}
impl NativeLookup {
    pub(crate) fn right(&self) -> F {
        F::from_u128(u128::from(self.right_lo) | (u128::from(self.right_hi) << 64))
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct NativeBundle {
    core: NativeCore,
    lookup: NativeLookup,
}
impl WitnessBundle for NativeBundle {
    fn from_row(
        row: &JoltTraceRow,
        next: Option<&JoltTraceRow>,
        env: &WitnessEnv<'_>,
    ) -> Result<Self, WitnessError> {
        let input = InstructionInputRow::from_row(row, next, env)?;
        let (_, (left, right), output) = lookup_values(row);
        let instruction = row.instruction_flags();
        let circuit = row.circuit_flags();
        let product_flags = [
            circuit[CircuitFlags::Jump],
            circuit[CircuitFlags::WriteLookupOutputToRD],
            instruction[InstructionFlags::Branch],
            NextIsNoop::extract(row, next, env)?.0,
            circuit[CircuitFlags::VirtualInstruction],
        ];
        Ok(Self {
            core: NativeCore::pack(
                &input,
                output,
                product_flags,
                RegisterCycleRow::from_row(row, next, env)?,
            )?,
            lookup: NativeLookup {
                left,
                right_lo: right as u64,
                right_hi: (right >> 64) as u64,
            },
        })
    }
    fn annotated_ids() -> Vec<JoltPolynomialId> {
        Vec::new()
    }
}
pub(crate) struct CoreSource {
    pub(crate) buffer: DeviceBuffer<NativeCore>,
    pub(crate) identity: RandomAccessRows,
    pub(crate) prefix: usize,
    pub(crate) cycles: usize,
    pub(crate) tail: NativeCore,
}
pub(crate) type SharedCore = Arc<Mutex<CoreSource>>;
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForRegisters(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) SharedCore,
);
/// The stage-3 registers claim reduction's view of the core rows.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForRegistersClaim(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) SharedCore,
);
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForInput(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) SharedCore,
);
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForClaimReduction(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) Arc<Stage2Source>,
);
/// Fully initialized stage-1 projection, consumed only by the paired Product slot.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForProduct(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) Arc<Stage2Source>,
);
pub(crate) struct OpeningClaims {
    pub(crate) point: Vec<F>,
    pub(crate) values: [F; 10],
}
pub(crate) struct Stage2Source {
    pub(crate) core: SharedCore,
    pub(crate) lookup: Mutex<DeviceBuffer<NativeLookup>>,
    pub(crate) tail_lookup: NativeLookup,
    pub(crate) claims: Mutex<Option<OpeningClaims>>,
}
impl Stage2Source {
    /// Preflight reserves nothing. Capacity failure declines before publication;
    /// every actual allocation still checks the current working set.
    #[tracing::instrument(name = "metal_native_operands_capture", skip_all, fields(prefix = tracing::field::Empty, bytes = tracing::field::Empty))]
    pub(crate) fn capture(
        device: &Device,
        identity: RandomAccessRows,
        cycles: usize,
        min_prefix: usize,
    ) -> Result<Option<Arc<Self>>, KernelError<F>> {
        if identity.cycles() != cycles {
            return Ok(None);
        }
        let prefix = identity.constant_suffix_start::<NativeBundle>(cycles)?;
        let Some(bytes) = prefix.checked_add(1).and_then(|n| n.checked_mul(88)) else {
            return Ok(None);
        };
        let Some(peak) = prefix
            .checked_add(2)
            .and_then(|n| n.checked_mul(152))
            .and_then(|n| n.checked_add(SCRATCH_CAP))
        else {
            return Ok(None);
        };
        if prefix < min_prefix
            || prefix >= u32::MAX as usize
            || bytes > SOURCE_CAP
            || (prefix + 1) * 64 > device.limits().max_buffer_length
        {
            return Ok(None);
        }
        if let Err(error) = device.check_additional_peak(peak) {
            if error.class() == ErrorClass::Capacity {
                return Ok(None);
            }
            return Err(compute_error(error).into());
        }
        let _ = Span::current().record("prefix", prefix);
        let _ = Span::current().record("bytes", bytes);
        let stored = prefix + 1;
        let allocate = || -> Result<_, MetalError> {
            Ok((
                DeviceBuffer::<MaybeUninit<NativeCore>>::uninit(device, stored)?,
                DeviceBuffer::<MaybeUninit<NativeLookup>>::uninit(device, stored)?,
            ))
        };
        let (mut core, mut lookup) = match allocate() {
            Ok(buffers) => buffers,
            Err(error) if error.class() == ErrorClass::Capacity => return Ok(None),
            Err(error) => return Err(compute_error(error).into()),
        };
        // One extra row supplies odd endpoints without materializing the suffix.
        let tail = identity.window::<NativeBundle>(prefix.min(cycles - 1))?;
        let fill = |(index, (core, lookup)): (
            usize,
            (&mut MaybeUninit<NativeCore>, &mut MaybeUninit<NativeLookup>),
        )|
         -> Result<(), WitnessError> {
            let row = if index < prefix {
                identity.window::<NativeBundle>(index)?
            } else {
                tail
            };
            let _ = core.write(row.core);
            let _ = lookup.write(row.lookup);
            Ok(())
        };
        let core_out = core.write_uninit().map_err(compute_error)?;
        let lookup_out = lookup.write_uninit().map_err(compute_error)?;
        #[cfg(feature = "parallel")]
        core_out
            .par_iter_mut()
            .zip(lookup_out.par_iter_mut())
            .enumerate()
            .try_for_each(fill)?;
        #[cfg(not(feature = "parallel"))]
        for pair in core_out.iter_mut().zip(lookup_out).enumerate() {
            fill(pair)?;
        }
        // SAFETY: all indexed outputs and reserved bytes were written, including
        // the tail representative. No GPU work has borrowed these buffers.
        let (core, lookup) = unsafe {
            (
                core.assume_init().map_err(compute_error)?,
                lookup.assume_init().map_err(compute_error)?,
            )
        };
        Ok(Some(Arc::new(Self {
            core: Arc::new(Mutex::new(CoreSource {
                buffer: core,
                identity,
                prefix,
                cycles,
                tail: tail.core,
            })),
            lookup: Mutex::new(lookup),
            tail_lookup: tail.lookup,
            claims: Mutex::new(None),
        })))
    }
}
pub(crate) fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "shared native operands".into(),
        reason: reason.into(),
    }
}
pub(crate) fn compute_error(error: MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: "Metal native operands",
        reason: error.to_string(),
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "native encoding boundary oracle")]
mod tests {
    use super::*;
    use jolt_field::One;
    use jolt_witness::witnesses::{
        Imm, InstructionFlag, RdWriteValue, Rs1Value, Rs2Value, UnexpandedPc,
    };

    #[test]
    fn shared_core_preserves_immediate_and_register_boundaries() {
        let registers = RegisterCycleRow {
            rs1: Some((127, u64::MAX)),
            rs2: None,
            rd: Some((0, u64::MAX, 0)),
        };
        let mut input = InstructionInputRow {
            is_rs1: InstructionFlag(true),
            rs1_value: Rs1Value(u64::MAX),
            is_pc: InstructionFlag(false),
            unexpanded_pc: UnexpandedPc(1),
            is_rs2: InstructionFlag(false),
            rs2_value: Rs2Value(0),
            is_imm: InstructionFlag(true),
            imm: Imm(0),
            is_rd: InstructionFlag(true),
            rd_write_value: RdWriteValue(0),
        };
        for imm in [0, 1, -1, i128::from(u64::MAX), -i128::from(u64::MAX)] {
            input.imm = Imm(imm);
            let core = NativeCore::pack(&input, 37, [true; 5], registers).unwrap();
            assert_eq!(core.operand(3), F::from_i128(imm));
            assert_eq!(core.register_row(), registers);
            for index in 0..5 {
                assert_eq!(core.product_flag(index), F::one());
            }
        }
        for imm in [i128::MIN, i128::MAX, i128::from(u64::MAX) + 1] {
            input.imm = Imm(imm);
            assert!(NativeCore::pack(&input, 37, [true; 5], registers).is_err());
        }
    }
}
