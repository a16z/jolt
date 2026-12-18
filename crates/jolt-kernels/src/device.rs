//! The decline policy shared by every slot that a device kernel serves.
//!
//! A device kernel serves a batch member or declines it with a typed reason.
//! [`DeviceSlot`] turns a decline into the wrapped CPU kernel.
//! [`Policy::decline`] is the one place that records a decline on the
//! member's prepare span and, under [`Policy::Strict`], turns it into an
//! error. A front that is not a batch member calls it directly.

use jolt_field::JoltField;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_witness::JoltWitnessPlane;
use tracing::{field, Span};

use crate::{KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

/// What a [`DeviceSlot`] does with a member its device kernel declines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Policy {
    /// Prepare the CPU kernel the slot wraps.
    #[default]
    Fallback,
    /// Fail the proof with [`KernelError::Unsupported`].
    Strict,
}

impl Policy {
    /// Records `decline` on the current span. `Ok` leaves the member to the
    /// CPU kernel.
    pub fn decline<F: JoltField>(self, decline: Decline) -> Result<(), KernelError<F>> {
        let _ = Span::current().record("declined", field::debug(decline));
        match self {
            Self::Strict => Err(KernelError::Unsupported {
                reason: decline.reason(),
            }),
            Self::Fallback => Ok(()),
        }
    }
}

/// Why a device kernel leaves a member to the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub enum Decline {
    BelowMinimumSize,
    /// The plan needs more device memory than is free.
    Capacity {
        needed: u64,
        free: u64,
    },
    /// The device refused a buffer or dispatch size the member needs. A kernel
    /// learns this by asking, so this decline can follow device work, which it
    /// discards.
    DeviceLimit,
    UnsupportedShape(&'static str),
}

impl Decline {
    pub const fn reason(self) -> &'static str {
        match self {
            Self::BelowMinimumSize => "below the device kernel's minimum size",
            Self::Capacity { .. } => "insufficient free device memory",
            Self::DeviceLimit => "the device refused a buffer or dispatch size",
            Self::UnsupportedShape(reason) => reason,
        }
    }
}

/// The kernel a device built for a member, or the reason it built none.
pub type Admission<F, R> = Result<Box<dyn SumcheckKernel<F, Relation = R>>, Decline>;

/// The device implementation of one slot.
pub trait AdmitKernel<F, R>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    /// `Ok(Err(decline))` leaves the member to the slot's CPU kernel, which
    /// prepares it from the session as this call left it. `Err` fails the
    /// proof.
    fn admit(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, R>,
    ) -> Result<Admission<F, R>, KernelError<F>>;
}

/// A slot's device kernel in front of the CPU kernel it replaces.
pub struct DeviceSlot<K, F, R>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    pub device: K,
    pub fallback: Box<dyn PrepareKernel<F, R>>,
    pub policy: Policy,
}

impl<K, F, R> PrepareKernel<F, R> for DeviceSlot<K, F, R>
where
    K: AdmitKernel<F, R>,
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, R>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>> {
        match self.device.admit(session, witness, inputs)? {
            Ok(kernel) => Ok(kernel),
            Err(decline) => {
                self.policy.decline(decline)?;
                self.fallback.prepare(session, witness, inputs)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use jolt_field::Fr;

    use super::*;

    #[test]
    fn strict_fails_a_decline_with_its_reason_and_fallback_passes_it() {
        let decline = Decline::UnsupportedShape("no shared trace rows");
        assert!(matches!(
            Policy::Strict.decline::<Fr>(decline),
            Err(KernelError::Unsupported {
                reason: "no shared trace rows"
            })
        ));
        assert!(Policy::Fallback.decline::<Fr>(decline).is_ok());
    }
}
