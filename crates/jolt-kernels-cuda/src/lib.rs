#![deny(
    unsafe_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::unreachable
)]
#[doc(hidden)]
pub mod abi;

mod booleanity;
mod bytecode;
mod bytecode_cycle;
mod claim_reduction;
mod hot;
mod inc;
mod initial;
mod input;
mod instruction;
mod lookup;
mod one_hot;
#[cfg(not(feature = "field-inline"))]
mod outer;
mod output;
mod packing;
mod precommitted;
mod prefix;
#[cfg(not(feature = "field-inline"))]
mod product;
mod ra;
mod raf;
mod ram;
mod ram_ra;
mod ram_rw;
mod read_raf;
mod reg_rw;
mod registers;
mod resident;
mod rounds;
mod shift;
mod slot;
#[cfg(not(feature = "field-inline"))]
mod spartan;
#[cfg(test)]
mod tests;
#[cfg(not(feature = "field-inline"))]
mod uniskip;
mod value;

use std::sync::Arc;

use jolt_cuda::{
    ComputeCapability, Context, ContextOptions, CudaError, Device, DeviceDescriptor, DeviceGang,
};
#[cfg(feature = "akita")]
use jolt_field::solinas::Prime128Offset6A23801F as Scalar;
#[cfg(not(feature = "akita"))]
use jolt_field::Fr as Scalar;
use jolt_kernels::{JoltBackend, PrepareKernel};
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::relations::ConcreteSumcheck;

use booleanity::{BooleanityAddress, BooleanityCycle, CudaHamming};
use bytecode::Bytecode;
use bytecode_cycle::BytecodeCycle;
use claim_reduction::IMAGE;
use inc::Inc;
use input::Input;
use instruction::Instruction;
#[cfg(not(feature = "field-inline"))]
use outer::CudaOuter;
use output::Output;
use precommitted::{PrecommittedAddressSlot, PrecommittedCycleSlot};
#[cfg(not(feature = "field-inline"))]
use product::CudaProduct;
use ra::{CudaInstructionRa, CudaRamRaVirtualization};
use raf::Raf;
use ram_ra::RamRa;
use ram_rw::RamRw;
use read_raf::ReadRaf;
use reg_rw::RegRw;
use registers::Registers;
use resident::Runtime;
use shift::{Shift, IMAGE as SHIFT_IMAGE};
use slot::{DeviceKernel, DeviceSlot};
use value::{RamVal, RegVal};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Fallback,
    Strict,
}

#[derive(Debug, Clone)]
pub struct CudaConfig {
    /// Device ordinals in worker order. Repeated ordinals share a memory budget.
    pub devices: Vec<u32>,
    pub policy: Policy,
    /// Bytes to leave free on each physical device at admission.
    pub reserve_bytes: u64,
    pub pool_release_threshold: Option<u64>,
    pub debug_poison: bool,
}

impl Default for CudaConfig {
    fn default() -> Self {
        Self {
            devices: vec![0],
            policy: Policy::Fallback,
            reserve_bytes: 0,
            pool_release_threshold: None,
            debug_poison: false,
        }
    }
}

/// Preloaded workers for the compiled protocol (BN254 Fr or Akita Fp128).
pub struct CudaBackend {
    config: CudaConfig,
    descriptors: Vec<DeviceDescriptor>,
    runtime: Arc<Runtime>,
}

impl CudaBackend {
    pub fn new(config: CudaConfig) -> Result<Self, CudaError> {
        DeviceGang::<Context>::validate_size(config.devices.len())?;
        if IMAGE.is_empty() || SHIFT_IMAGE.is_empty() {
            return Err(CudaError::NoDeviceCode);
        }
        let options = ContextOptions {
            pool_release_threshold: config.pool_release_threshold,
            debug_poison: config.debug_poison,
        };
        let descriptors = config
            .devices
            .iter()
            .map(|&ordinal| {
                let device = Device::open(ordinal)?;
                let descriptor = device.descriptor();
                let capability = descriptor.compute_capability;
                if capability < ComputeCapability::FLOOR {
                    return Err(CudaError::UnsupportedDevice {
                        ordinal,
                        capability,
                    });
                }
                Ok(descriptor.clone())
            })
            .collect::<Result<_, _>>()?;
        let runtime = Arc::new(Runtime::new(&config.devices, &options)?);
        Ok(Self {
            config,
            descriptors,
            runtime,
        })
    }

    pub fn descriptors(&self) -> &[DeviceDescriptor] {
        &self.descriptors
    }

    /// Wrap each supported slot, preserving its previous factory for declines.
    pub fn install<PCS: CommitmentScheme<Field = Scalar>>(
        &self,
        mut backend: JoltBackend<Scalar, PCS>,
    ) -> JoltBackend<Scalar, PCS> {
        backend.bytecode_read_raf_cycle = self.slot(BytecodeCycle, backend.bytecode_read_raf_cycle);
        backend.bytecode_read_raf_address = self.slot(Bytecode, backend.bytecode_read_raf_address);
        backend.trusted_advice_cycle =
            self.slot(PrecommittedCycleSlot, backend.trusted_advice_cycle);
        backend.untrusted_advice_cycle =
            self.slot(PrecommittedCycleSlot, backend.untrusted_advice_cycle);
        backend.bytecode_reduction_cycle =
            self.slot(PrecommittedCycleSlot, backend.bytecode_reduction_cycle);
        backend.program_image_reduction_cycle =
            self.slot(PrecommittedCycleSlot, backend.program_image_reduction_cycle);
        backend.trusted_advice_address =
            self.slot(PrecommittedAddressSlot, backend.trusted_advice_address);
        backend.untrusted_advice_address =
            self.slot(PrecommittedAddressSlot, backend.untrusted_advice_address);
        backend.bytecode_reduction_address =
            self.slot(PrecommittedAddressSlot, backend.bytecode_reduction_address);
        backend.program_image_reduction_address = self.slot(
            PrecommittedAddressSlot,
            backend.program_image_reduction_address,
        );
        backend.inc_claim_reduction = self.slot(Inc, backend.inc_claim_reduction);
        backend.ram_ra_claim_reduction = self.slot(RamRa, backend.ram_ra_claim_reduction);
        backend.hamming_weight_claim_reduction =
            self.slot(CudaHamming, backend.hamming_weight_claim_reduction);
        backend.booleanity_address = self.slot(BooleanityAddress, backend.booleanity_address);
        backend.ram_ra_virtualization =
            self.slot(CudaRamRaVirtualization, backend.ram_ra_virtualization);
        backend.instruction_ra_virtualization =
            self.slot(CudaInstructionRa, backend.instruction_ra_virtualization);
        backend.booleanity_cycle = self.slot(BooleanityCycle, backend.booleanity_cycle);
        backend.instruction_read_raf = self.slot(ReadRaf, backend.instruction_read_raf);
        backend.ram_val_check = self.slot(RamVal, backend.ram_val_check);
        backend.registers_val_evaluation = self.slot(RegVal, backend.registers_val_evaluation);
        backend.registers_read_write = self.slot(RegRw, backend.registers_read_write);
        backend.ram_read_write = self.slot(RamRw, backend.ram_read_write);
        backend.ram_output_check = self.slot(Output, backend.ram_output_check);
        backend.ram_initial_openings = self.initial(backend.ram_initial_openings);
        backend.instruction_input = self.slot(Input, backend.instruction_input);
        backend.instruction_claim_reduction =
            self.slot(Instruction, backend.instruction_claim_reduction);
        #[cfg(not(feature = "field-inline"))]
        {
            (
                backend.spartan_outer_uniskip,
                backend.spartan_outer_remainder,
            ) = self.paired::<CudaOuter>(
                backend.spartan_outer_uniskip,
                backend.spartan_outer_remainder,
            );
            (
                backend.spartan_product_uniskip,
                backend.spartan_product_remainder,
            ) = self.paired::<CudaProduct>(
                backend.spartan_product_uniskip,
                backend.spartan_product_remainder,
            );
        }
        backend.ram_raf_evaluation = self.slot(Raf, backend.ram_raf_evaluation);
        backend.spartan_shift = self.slot(Shift, backend.spartan_shift);
        backend.registers_claim_reduction = self.slot(Registers, backend.registers_claim_reduction);
        backend
    }

    fn slot<R: ConcreteSumcheck<Scalar> + 'static>(
        &self,
        device: impl DeviceKernel<R> + 'static,
        fallback: Box<dyn PrepareKernel<Scalar, R>>,
    ) -> Box<dyn PrepareKernel<Scalar, R>> {
        Box::new(DeviceSlot {
            device,
            fallback,
            config: self.config.clone(),
            runtime: Arc::clone(&self.runtime),
        })
    }
}
