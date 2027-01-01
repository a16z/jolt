use bytemuck::{CheckedBitPattern, Pod, Zeroable};
use jolt_field::solinas::Prime128Offset6A23801F as Fp128;
use jolt_field::{Field, Fr};

use crate::{AbiType, CudaError};

/// A field with matching arithmetic under `include/jolt/field`.
///
/// Use [`AbiType::to_device`] on upload. Read [`DeviceBuffer::copy_out_bits`](crate::DeviceBuffer::copy_out_bits)
/// results with [`Self::read`], which rejects noncanonical residues.
pub trait CudaField: Field + AbiType<Device: CheckedBitPattern<Bits: Pod>> {
    /// The suffix after `__` in a field-generic kernel's exported name.
    const SUFFIX: &'static str;

    fn read(bits: <Self::Device as CheckedBitPattern>::Bits) -> Result<Self, CudaError>;
}

/// Little-endian Montgomery limbs. The layout of arkworks' storage inside
/// [`Fr`] is unspecified, so only the limbs cross the device boundary.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Bn254FrLimbs(pub [u64; 4]);

impl AbiType for Fr {
    type Device = Bn254FrLimbs;
    const CUDA_NAME: &'static str = "jolt::Bn254Fr";

    fn to_device(self) -> Self::Device {
        Bn254FrLimbs(self.inner_limbs())
    }
}

impl CudaField for Fr {
    const SUFFIX: &'static str = "bn254_fr";

    fn read(bits: Bn254FrLimbs) -> Result<Self, CudaError> {
        Self::from_montgomery_limbs(bits.0).ok_or(CudaError::InvalidReadback {
            field: Self::CUDA_NAME,
        })
    }
}

impl AbiType for Fp128 {
    type Device = Self;
    const CUDA_NAME: &'static str = "jolt::Fp128";

    fn to_device(self) -> Self {
        self
    }
}

impl CudaField for Fp128 {
    const SUFFIX: &'static str = "fp128";

    fn read(bits: [u64; 2]) -> Result<Self, CudaError> {
        bytemuck::checked::try_cast(bits).map_err(|_| CudaError::InvalidReadback {
            field: Self::CUDA_NAME,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid transfers")]
mod tests {
    use jolt_field::Ring;

    use super::*;
    use crate::ErrorClass;

    #[test]
    fn canonical_readback() {
        let x = Fr::from_u64(1);
        assert_eq!(Fr::read(x.to_device()).unwrap(), x);
        let mut largest = Fr::MODULUS_LIMBS;
        largest[0] -= 1;
        assert_eq!(
            Fr::read(Bn254FrLimbs(largest)).unwrap().inner_limbs(),
            largest
        );
        for limbs in [Fr::MODULUS_LIMBS, [u64::MAX; 4]] {
            assert_eq!(
                Fr::read(Bn254FrLimbs(limbs)).unwrap_err().class(),
                ErrorClass::Fault
            );
        }
        let y = -Fp128::from_u64(1);
        assert_eq!(Fp128::read(bytemuck::cast(y.to_device())).unwrap(), y);
        for limbs in [Fp128::MODULUS_LIMBS, [u64::MAX; 2]] {
            assert_eq!(Fp128::read(limbs).unwrap_err().class(), ErrorClass::Fault);
        }
    }
}
