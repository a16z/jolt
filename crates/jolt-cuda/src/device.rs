use std::ffi::c_int;
use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::error::CudaError;
use crate::sys::{self, CUdevice, DeviceAttribute, Driver, CU_COMPUTEMODE_PROHIBITED};

/// Drivers before CUDA 11.2 reject the memory-pool support query.
const MEMORY_POOLS_DRIVER: DriverVersion = DriverVersion {
    major: 11,
    minor: 2,
};

/// A CUDA device, with the [`DeviceDescriptor`] read when it was opened.
///
/// A `Device` is `Send` and `Sync`; each [`Context`](crate::Context) on it
/// belongs to one thread.
pub struct Device {
    pub(crate) driver: &'static Driver,
    pub(crate) handle: CUdevice,
    descriptor: DeviceDescriptor,
}

impl Device {
    /// The number of devices the driver exposes.
    ///
    /// The first call into this crate loads `libcuda.so.1` and initializes
    /// the driver. If either fails, this and every later call return the
    /// same error.
    pub fn count() -> Result<u32, CudaError> {
        let count = sys::driver()?.device_count()?;
        Ok(u32::try_from(count).unwrap_or(0))
    }

    /// Opens the device with ordinal `ordinal` and reads its descriptor.
    pub fn open(ordinal: u32) -> Result<Self, CudaError> {
        let count = Self::count()?;
        if ordinal >= count {
            return Err(CudaError::NoDevice { ordinal, count });
        }
        let driver = sys::driver()?;
        let handle = driver.device(ordinal as c_int)?;
        let attribute = |attribute| {
            driver
                .device_attribute(handle, attribute)
                .map(|value| value as u32)
        };
        let driver_version = DriverVersion::from_raw(driver.driver_version()?);
        let memory_pools_supported = driver_version >= MEMORY_POOLS_DRIVER
            && attribute(DeviceAttribute::MemoryPoolsSupported)? != 0;
        let descriptor = DeviceDescriptor {
            ordinal,
            name: driver.device_name(handle)?,
            compute_capability: ComputeCapability {
                major: attribute(DeviceAttribute::ComputeCapabilityMajor)?,
                minor: attribute(DeviceAttribute::ComputeCapabilityMinor)?,
            },
            sm_count: attribute(DeviceAttribute::SmCount)?,
            total_memory: driver.device_total_memory(handle)? as u64,
            pci: PciAddress {
                domain: attribute(DeviceAttribute::PciDomainId)?,
                bus: attribute(DeviceAttribute::PciBusId)?,
                device: attribute(DeviceAttribute::PciDeviceId)?,
            },
            memory_pools_supported,
            driver_version,
        };
        Ok(Self {
            driver,
            handle,
            descriptor,
        })
    }

    pub fn descriptor(&self) -> &DeviceDescriptor {
        &self.descriptor
    }

    /// Whether the device's compute mode is currently
    /// `CU_COMPUTEMODE_PROHIBITED`; `false` if the query fails.
    pub(crate) fn compute_mode_prohibited(&self) -> bool {
        self.driver
            .device_attribute(self.handle, DeviceAttribute::ComputeMode)
            .is_ok_and(|mode| mode == CU_COMPUTEMODE_PROHIBITED)
    }
}

/// What the driver reports about a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub ordinal: u32,
    /// The driver's name for the device, e.g. `Tesla T4`.
    pub name: String,
    pub compute_capability: ComputeCapability,
    /// Streaming multiprocessors.
    pub sm_count: u32,
    /// Device memory, in bytes.
    pub total_memory: u64,
    pub pci: PciAddress,
    /// Whether the device supports stream-ordered memory pools
    /// (`CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`).
    pub memory_pools_supported: bool,
    /// The CUDA version of the installed driver, which is the same for every
    /// device.
    pub driver_version: DriverVersion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeCapability {
    pub major: u32,
    pub minor: u32,
}

impl Display for ComputeCapability {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// A device's PCI location, displayed as `domain:bus:device` in hex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
}

impl Display for PciAddress {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}",
            self.domain, self.bus, self.device
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DriverVersion {
    pub major: u32,
    pub minor: u32,
}

impl DriverVersion {
    /// Decodes `cuDriverGetVersion`'s `1000 × major + 10 × minor`.
    fn from_raw(version: c_int) -> Self {
        let version = version as u32;
        Self {
            major: version / 1000,
            minor: version % 1000 / 10,
        }
    }
}

impl Display for DriverVersion {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{}.{}", self.major, self.minor)
    }
}
