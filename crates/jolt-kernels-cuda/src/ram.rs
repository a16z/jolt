use std::collections::hash_map::Entry;
use std::collections::HashMap;

use jolt_cuda::{Context, CudaError, Lane, Violation};
use jolt_poly::TensorEqTable;

use crate::rounds::{upload, Buffer};
use crate::Scalar;

pub(crate) fn address_eq_fields(log_k: usize) -> usize {
    (1usize << (log_k / 2)) + (1usize << log_k.div_ceil(2))
}

pub(crate) fn address_eq_weights(eq: &TensorEqTable<Scalar>) -> impl Iterator<Item = Scalar> + '_ {
    eq.e_in().iter().chain(eq.e_out()).copied()
}

/// Worker zero owns the immutable final image for both stage 2 RAM checks.
#[derive(Default)]
pub(crate) struct RamFinal(HashMap<u64, Buffer>);

impl RamFinal {
    pub(crate) fn upload(
        &mut self,
        context: &Context,
        id: u64,
        values: &[Scalar],
    ) -> Result<(), CudaError> {
        match self.0.entry(id) {
            Entry::Vacant(entry) => {
                let _ = entry.insert(upload(context.stream(Lane::Compute), values)?);
            }
            Entry::Occupied(entry) if entry.get().len() != values.len() => {
                return Err(CudaError::Contract {
                    operation: "final RAM image",
                    violation: Violation::LengthMismatch {
                        from: entry.get().len(),
                        to: values.len(),
                    },
                });
            }
            Entry::Occupied(_) => {}
        }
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
