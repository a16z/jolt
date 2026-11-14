//! One canonical extraction for Outer, Product, ICR and Input.
use super::super::instruction_input::InstructionInputRow;
use super::super::native_operands::{
    compute_error, invalid, CoreSource, NativeCore, NativeLookup, Stage2Source,
};
use super::super::registers_read_write::RegisterCycleRow;
use super::*;
use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::JoltVirtualPolynomial;
use jolt_metal::runtime::{Device, DeviceBuffer};
use jolt_metal::{ErrorClass, MetalError};
use jolt_witness::witnesses::{Extract, NextIsNoop};
use jolt_witness::RandomAccessRows;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tracing::Span;

pub(super) const SCRATCH_BYTES: usize = 64 << 20;
const SOURCE_BYTES: usize = 18 << 30;
const PRODUCT_NEGATIVE: u32 = 25;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub(super) struct OuterExtra {
    pub(super) pc: u64,
    ram_address: u64,
    ram_read: u64,
    ram_write: u64,
    product_lo: u64,
    product_hi: u64,
}
const _: () = assert!(size_of::<OuterExtra>() == 48);

/// Hardware column locations, not a second ordering of protocol openings.
/// The factory lowers the canonical opening declaration to these locations.
pub(super) fn column(variable: JoltVirtualPolynomial) -> Option<u32> {
    use JoltVirtualPolynomial as V;
    let scalar = match variable {
        V::LeftInstructionInput => 0,
        V::RightInstructionInput => 1,
        V::Product => 2,
        V::PC => 3,
        V::UnexpandedPC => 4,
        V::Imm => 5,
        V::RamAddress => 6,
        V::Rs1Value => 7,
        V::Rs2Value => 8,
        V::RdWriteValue => 9,
        V::RamReadValue => 10,
        V::RamWriteValue => 11,
        V::LeftLookupOperand => 12,
        V::RightLookupOperand => 13,
        V::NextUnexpandedPC => 14,
        V::NextPC => 15,
        V::LookupOutput => 16,
        _ => return flag_bit(variable).map(|bit| 32 + bit),
    };
    Some(scalar)
}
/// How wide a column location's values are: `outer.metal` multiplies an
/// opening weight only as wide as the column (its `outer_is_wide` names the
/// same wide locations).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ColumnWidth {
    Flag,
    Word,
    Wide,
}
impl ColumnWidth {
    pub(super) const ALL: [Self; 3] = [Self::Flag, Self::Word, Self::Wide];

    pub(super) fn of(location: u32) -> Self {
        match location {
            32.. => Self::Flag,
            0..=2 | 5 | 13 => Self::Wide,
            _ => Self::Word,
        }
    }
}
fn flag_bit(variable: JoltVirtualPolynomial) -> Option<u32> {
    use JoltVirtualPolynomial as V;
    Some(match variable {
        V::ShouldBranch => 10,
        V::NextIsVirtual => 11,
        V::NextIsFirstInSequence => 12,
        V::ShouldJump => 13,
        V::OpFlags(CircuitFlags::AddOperands) => 14,
        V::OpFlags(CircuitFlags::SubtractOperands) => 15,
        V::OpFlags(CircuitFlags::MultiplyOperands) => 16,
        V::OpFlags(CircuitFlags::Load) => 17,
        V::OpFlags(CircuitFlags::Store) => 18,
        V::OpFlags(CircuitFlags::Jump) => 5,
        V::OpFlags(CircuitFlags::WriteLookupOutputToRD) => 6,
        V::OpFlags(CircuitFlags::VirtualInstruction) => 9,
        V::OpFlags(CircuitFlags::Assert) => 19,
        V::OpFlags(CircuitFlags::DoNotUpdateUnexpandedPC) => 20,
        V::OpFlags(CircuitFlags::Advice) => 21,
        V::OpFlags(CircuitFlags::IsCompressed) => 22,
        V::OpFlags(CircuitFlags::IsFirstInSequence) => 23,
        V::OpFlags(CircuitFlags::IsLastInSequence) => 24,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Projection {
    core: NativeCore,
    lookup: NativeLookup,
    extra: OuterExtra,
    category: u16,
    // Lookahead participates in constant-suffix detection. The device reads
    // successor PCs from source rows instead of storing two additional words.
    next_pc: u64,
    next_upc: u64,
}
impl WitnessBundle for Projection {
    fn from_row(
        row: &TraceRow,
        next: Option<&TraceRow>,
        env: &WitnessEnv<'_>,
    ) -> Result<Self, WitnessError> {
        let outer = SpartanOuterRow::from_row(row, next, env)?;
        let input = InstructionInputRow::from_row(row, next, env)?;
        let mut core = NativeCore::pack(
            &input,
            outer.lookup_output.0,
            [
                outer.circuit_flags[CircuitFlags::Jump],
                outer.circuit_flags[CircuitFlags::WriteLookupOutputToRD],
                row.instruction_flags()[InstructionFlags::Branch],
                NextIsNoop::extract(row, next, env)?.0,
                outer.circuit_flags[CircuitFlags::VirtualInstruction],
            ],
            RegisterCycleRow::from_row(row, next, env)?,
        )?;
        outer.visit_claims(
            |index, value| {
                if let Some(bit) = flag_bit(SPARTAN_OUTER_R1CS_INPUTS[index]) {
                    core.flags |= u32::from(value) << bit;
                }
            },
            |_, _, _| {},
        );
        core.flags |= u32::from(!outer.product.0.is_positive) << PRODUCT_NEGATIVE;
        let [product_lo, product_hi] = outer.product.0.magnitude_limbs();
        Ok(Self {
            core,
            lookup: NativeLookup {
                left: outer.left_lookup_operand.0,
                right_lo: outer.right_lookup_operand.0 as u64,
                right_hi: (outer.right_lookup_operand.0 >> 64) as u64,
            },
            extra: OuterExtra {
                pc: outer.pc.0,
                ram_address: outer.ram_address.0,
                ram_read: outer.ram_read_value.0,
                ram_write: outer.ram_write_value.0,
                product_lo,
                product_hi,
            },
            category: GuardInputs::from_row(&outer).category(),
            next_pc: outer.next_pc.0,
            next_upc: outer.next_unexpanded_pc.0,
        })
    }
    fn annotated_ids() -> Vec<JoltPolynomialId> {
        Vec::new()
    }
}

type ProjectionOutputs<'a> = (
    (
        (
            &'a mut MaybeUninit<NativeCore>,
            &'a mut MaybeUninit<NativeLookup>,
        ),
        &'a mut MaybeUninit<OuterExtra>,
    ),
    &'a mut MaybeUninit<u16>,
);
pub(super) struct OuterSource {
    pub(super) shared: Arc<Stage2Source>,
    pub(super) extra: Mutex<Option<DeviceBuffer<OuterExtra>>>,
    pub(super) categories: Mutex<Option<DeviceBuffer<u16>>>,
    pub(super) tail: SpartanOuterRow,
    /// Set while a stage-3 shift consumer still needs `extra`.
    retain_extra: AtomicBool,
}
struct CaptureSizing {
    stored: usize,
    source: usize,
    retained: usize,
    peak: usize,
}
impl CaptureSizing {
    fn new(prefix: usize) -> Option<Self> {
        let source_row =
            size_of::<NativeCore>() + size_of::<NativeLookup>() + size_of::<OuterExtra>();
        let retained_row = source_row + size_of::<u16>();
        // Grouping metadata drops before B-pair and collapsed A/B coexist.
        let peak_row = retained_row + 4 * size_of::<AkitaField>();
        let stored = prefix.checked_add(1)?;
        Some(Self {
            stored,
            source: stored.checked_mul(source_row)?,
            retained: stored.checked_mul(retained_row)?,
            peak: prefix
                .checked_add(2)?
                .checked_mul(peak_row)?
                .checked_add(SCRATCH_BYTES)?,
        })
    }
}
impl OuterSource {
    #[tracing::instrument(name="metal_outer_native_capture", skip_all, fields(prefix=tracing::field::Empty, bytes=tracing::field::Empty, peak_bytes=tracing::field::Empty))]
    pub(super) fn capture(
        device: &Device,
        identity: RandomAccessRows,
        cycles: usize,
        min_prefix: usize,
    ) -> Result<Option<Arc<Self>>, KernelError<AkitaField>> {
        if identity.cycles() != cycles {
            return Ok(None);
        }
        let prefix = identity.constant_suffix_start::<Projection>(cycles)?;
        let Some(sizing) = CaptureSizing::new(prefix) else {
            return Ok(None);
        };
        let CaptureSizing {
            stored,
            source: bytes,
            peak,
            ..
        } = sizing;
        if prefix < min_prefix
            || prefix >= u32::MAX as usize
            || bytes > SOURCE_BYTES
            || stored * 64 > device.limits().max_buffer_length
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
        let _ = Span::current().record("peak_bytes", peak);
        let allocate = || -> Result<_, MetalError> {
            Ok((
                DeviceBuffer::<MaybeUninit<NativeCore>>::uninit(device, stored)?,
                DeviceBuffer::<MaybeUninit<NativeLookup>>::uninit(device, stored)?,
                DeviceBuffer::<MaybeUninit<OuterExtra>>::uninit(device, stored)?,
                DeviceBuffer::<MaybeUninit<u16>>::uninit(device, stored)?,
            ))
        };
        let (mut core, mut lookup, mut extra, mut categories) = match allocate() {
            Ok(buffers) => buffers,
            Err(error) if error.class() == ErrorClass::Capacity => return Ok(None),
            Err(error) => return Err(compute_error(error).into()),
        };
        let tail_index = prefix.min(cycles - 1);
        let tail_projection = identity.window::<Projection>(tail_index)?;
        let tail = identity.window::<SpartanOuterRow>(tail_index)?;
        let core_out = core.write_uninit().map_err(compute_error)?;
        let lookup_out = lookup.write_uninit().map_err(compute_error)?;
        let extra_out = extra.write_uninit().map_err(compute_error)?;
        let categories_out = categories.write_uninit().map_err(compute_error)?;
        let fill = |(index, (((core, lookup), extra), category)): (
            usize,
            ProjectionOutputs<'_>,
        )|
         -> Result<(), WitnessError> {
            let row = if index < prefix {
                identity.window::<Projection>(index)?
            } else {
                tail_projection
            };
            let _ = core.write(row.core);
            let _ = lookup.write(row.lookup);
            let _ = extra.write(row.extra);
            let _ = category.write(row.category);
            Ok(())
        };
        #[cfg(feature = "parallel")]
        core_out
            .par_iter_mut()
            .zip(lookup_out.par_iter_mut())
            .zip(extra_out.par_iter_mut())
            .zip(categories_out.par_iter_mut())
            .enumerate()
            .try_for_each(fill)?;
        #[cfg(not(feature = "parallel"))]
        for row in core_out
            .iter_mut()
            .zip(lookup_out)
            .zip(extra_out)
            .zip(categories_out)
            .enumerate()
        {
            fill(row)?;
        }
        // SAFETY: all four disjoint destinations, padding/reserved bytes and the
        // tail representative were initialized before any source is published.
        let (core, lookup, extra, categories) = unsafe {
            (
                core.assume_init().map_err(compute_error)?,
                lookup.assume_init().map_err(compute_error)?,
                extra.assume_init().map_err(compute_error)?,
                categories.assume_init().map_err(compute_error)?,
            )
        };
        Ok(Some(Arc::new(Self {
            shared: Arc::new(Stage2Source {
                core: Arc::new(Mutex::new(CoreSource {
                    buffer: core,
                    identity,
                    prefix,
                    cycles,
                    tail: tail_projection.core,
                })),
                lookup: Mutex::new(lookup),
                tail_lookup: tail_projection.lookup,
                claims: Mutex::new(None),
            }),
            extra: Mutex::new(Some(extra)),
            categories: Mutex::new(Some(categories)),
            tail,
            retain_extra: AtomicBool::new(false),
        })))
    }
    pub(super) fn admit_continuation(&self, device: &Device) -> Result<bool, MetalError> {
        let prefix = self
            .shared
            .core
            .lock()
            .map_err(|_| invalid("Outer core lock poisoned"))?
            .prefix;
        let sizing =
            CaptureSizing::new(prefix).ok_or_else(|| invalid("Outer capture sizing overflow"))?;
        let remaining = sizing
            .peak
            .checked_sub(sizing.retained)
            .ok_or_else(|| invalid("Outer retained allocation exceeds its peak"))?;
        match device.check_additional_peak(remaining) {
            Ok(()) => Ok(true),
            Err(error) if error.class() == ErrorClass::Capacity => Ok(false),
            Err(error) => Err(error),
        }
    }
    /// Keeps the extra rows past [`Self::release_outer`] until
    /// [`Self::release_extra`].
    pub(super) fn retain_extra(&self) {
        self.retain_extra.store(true, Ordering::Release);
    }
    pub(super) fn release_extra(&self) {
        self.retain_extra.store(false, Ordering::Release);
        if let Ok(mut extra) = self.extra.lock() {
            let _ = extra.take();
        }
    }
    pub(super) fn release_outer(&self) -> Result<(), MetalError> {
        if !self.retain_extra.load(Ordering::Acquire) {
            let _ = self
                .extra
                .lock()
                .map_err(|_| invalid("Outer extra lock poisoned"))?
                .take();
        }
        let _ = self
            .categories
            .lock()
            .map_err(|_| invalid("Outer category lock poisoned"))?
            .take();
        Ok(())
    }
}
