use std::collections::HashMap;

use jolt_cuda::{Context, CudaError, Lane, Violation};
use jolt_poly::TensorEqTable;

use crate::rounds::{upload, Buffer};
use crate::Scalar;

/// Inner variables of the RAM address equality table that the value scan
/// splits on the host and indexes on the device.
pub(crate) fn address_log_width(log_k: usize) -> usize {
    log_k.div_ceil(2)
}

pub(crate) fn address_eq_fields(log_k: usize) -> usize {
    let log_width = address_log_width(log_k);
    (1usize << log_width) + (1usize << (log_k - log_width))
}

pub(crate) fn address_eq_weights(eq: &TensorEqTable<Scalar>) -> impl Iterator<Item = Scalar> + '_ {
    eq.e_in().iter().chain(eq.e_out()).copied()
}

/// Worker zero's immutable final RAM image. RAM read/write checking reads it
/// once it binds its last cycle variable, and the RAM output check's
/// projection reuses it while it is stored.
#[derive(Default)]
pub(crate) struct RamFinal(HashMap<u64, Buffer>);

impl RamFinal {
    pub(crate) fn upload(
        &mut self,
        context: &Context,
        id: u64,
        values: &[Scalar],
    ) -> Result<(), CudaError> {
        let image = upload(context.stream(Lane::Compute), values)?;
        let _ = self.0.insert(id, image);
        Ok(())
    }

    pub(crate) fn for_output<T>(
        &self,
        context: &Context,
        id: u64,
        values: &[Scalar],
        use_image: impl FnOnce(&Buffer) -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        if let Some(image) = self.0.get(&id) {
            if image.len() != values.len() {
                return Err(CudaError::Contract {
                    operation: "output RAM image",
                    violation: Violation::LengthMismatch {
                        from: image.len(),
                        to: values.len(),
                    },
                });
            }
            use_image(image)
        } else {
            let image = upload(context.stream(Lane::Compute), values)?;
            use_image(&image)
        }
    }

    pub(crate) fn get(&self, id: u64) -> Result<&Buffer, CudaError> {
        self.0.get(&id).ok_or(CudaError::Contract {
            operation: "final RAM image",
            violation: Violation::MissingAllocation,
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.0.remove(&id);
    }
}
