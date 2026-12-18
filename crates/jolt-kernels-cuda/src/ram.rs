use std::collections::HashMap;

use jolt_cuda::{Context, CudaError, Lane, Violation};

use crate::rounds::{upload, Buffer};
use crate::Scalar;

/// Worker zero's immutable final RAM image, read once RAM read/write checking
/// binds its last cycle variable.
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
