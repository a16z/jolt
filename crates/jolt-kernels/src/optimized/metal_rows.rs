use std::sync::{Arc, Mutex, MutexGuard, Weak};

use jolt_akita::AkitaField;
use jolt_metal::runtime::{Device, DeviceBuffer};
use jolt_metal::MetalError;

use super::support::map_indices;
use crate::constant_suffix::ConstantSuffix;
use crate::instruction_rows::InstructionCycleRow;
use crate::{KernelError, ProofSession};

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct SharedMetalRows(Weak<ResidentInstructionRows>);

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct NextMetalRows(Arc<ResidentInstructionRows>);

/// Proof-owned compact selectors. The session retains only a weak reference;
/// a producer may carry it to the next stage; consumers release it after materialization.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ResidentInstructionRows {
    source: Weak<ConstantSuffix<InstructionCycleRow>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    uploaded: Mutex<Option<UploadedRows>>,
}

pub(crate) struct UploadedRows {
    /// Lookup limbs, PC in low 56 bits plus claim byte in high 8 bits,
    /// then RAM-address-plus-one. PC consumers must mask off the claim byte.
    pub(crate) prefix: DeviceBuffer<[u64; 4]>,
    pub(crate) tail: [u64; 4],
}

impl ResidentInstructionRows {
    pub(crate) fn shared(
        session: &mut ProofSession,
        rows: &Arc<ConstantSuffix<InstructionCycleRow>>,
    ) -> Result<Arc<Self>, KernelError<AkitaField>> {
        let source = Arc::downgrade(rows);
        if let Some(carry) = session.take::<NextMetalRows>() {
            if !Weak::ptr_eq(&carry.0.source, &source) {
                return Err(KernelError::InvariantViolation {
                    reason: "Metal next-stage rows changed source owner",
                });
            }
            session.park(SharedMetalRows(Arc::downgrade(&carry.0)));
            return Ok(carry.0);
        }
        if let Some(owner) = session
            .state::<SharedMetalRows>()
            .and_then(|carry| carry.0.upgrade())
        {
            if !Weak::ptr_eq(&owner.source, &source) {
                return Err(KernelError::InvariantViolation {
                    reason: "Metal RA kernels received different instruction-row owners",
                });
            }
            return Ok(owner);
        }
        let owner = Self::detached(rows);
        session.park(SharedMetalRows(Arc::downgrade(&owner)));
        Ok(owner)
    }

    /// An owner no session knows of. A producer that builds its projection
    /// away from the session publishes it with [`Self::carry_to_next_stage`].
    pub(crate) fn detached(rows: &Arc<ConstantSuffix<InstructionCycleRow>>) -> Arc<Self> {
        Arc::new(Self {
            source: Arc::downgrade(rows),
            uploaded: Mutex::new(None),
        })
    }

    /// Publish a completed projection of this exact source owner. The CPU
    /// rows remain available to consumers that need their additional fields.
    pub(crate) fn initialize(&self, values: UploadedRows) -> Result<(), MetalError> {
        let invalid = |reason: &str| MetalError::InvalidDispatch {
            pipeline: "compact RA rows".into(),
            reason: reason.into(),
        };
        let rows = self
            .source
            .upgrade()
            .ok_or_else(|| invalid("instruction source expired"))?;
        if values.prefix.len() != rows.prefix_len()
            || rows
                .representatives()
                .last()
                .map(InstructionCycleRow::compact_selectors)
                != Some(values.tail)
        {
            return Err(invalid(
                "instruction projection disagrees with source prefix/tail",
            ));
        }
        let mut uploaded = self
            .uploaded
            .lock()
            .map_err(|_| invalid("row cache lock poisoned"))?;
        if uploaded.is_some() {
            return Err(invalid("instruction projection was already initialized"));
        }
        *uploaded = Some(values);
        Ok(())
    }

    pub(crate) fn carry_to_next_stage(self: Arc<Self>, session: &mut ProofSession) {
        session.park(NextMetalRows(self));
    }

    /// Borrow an already completed upload without recollecting an expired CPU source.
    pub(crate) fn resident_only(&self) -> Result<MutexGuard<'_, Option<UploadedRows>>, MetalError> {
        self.uploaded
            .lock()
            .map_err(|_| MetalError::InvalidDispatch {
                pipeline: "compact RA rows".into(),
                reason: "row cache lock poisoned".into(),
            })
    }

    pub(crate) fn resident(
        &self,
        device: &Device,
    ) -> Result<MutexGuard<'_, Option<UploadedRows>>, MetalError> {
        let invalid = |reason: &str| MetalError::InvalidDispatch {
            pipeline: "compact RA rows".into(),
            reason: reason.into(),
        };
        let mut uploaded = self
            .uploaded
            .lock()
            .map_err(|_| invalid("row cache lock poisoned"))?;
        if uploaded.is_none() {
            let _span = tracing::info_span!("metal_ra_rows_upload").entered();
            let rows = self
                .source
                .upgrade()
                .ok_or_else(|| invalid("instruction rows were released before upload"))?;
            let tail = rows
                .representatives()
                .last()
                .ok_or_else(|| invalid("empty instruction domain"))?;
            let values = map_indices(rows.prefix_len(), |row| {
                InstructionCycleRow::compact_selectors(&rows[row])
            });
            *uploaded = Some(UploadedRows {
                prefix: DeviceBuffer::from_slice(device, &values)?,
                tail: InstructionCycleRow::compact_selectors(tail),
            });
        }
        Ok(uploaded)
    }
}
