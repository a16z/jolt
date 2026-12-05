use crate::SumcheckKernelError;
use jolt_claims::protocols::composed::ComposedOpeningId;
use jolt_claims::protocols::jolt::JoltOpeningId;
use jolt_claims::MissingOpeningValue;
use jolt_field::Field;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::ids::{VerifierChallengeId, VerifierDerivedId};
use jolt_verifier::VerifierError;
use jolt_witness::WitnessError;
use std::error::Error as StdError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelError<F: Field> {
    #[error(transparent)]
    Witness(#[from] WitnessError),

    #[error(transparent)]
    Openings(#[from] jolt_openings::OpeningsError),

    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F>),

    /// Relation-level failures (claim wiring, point derivation): kernels run
    /// the verifier's own relation methods as hard self-checks, so their
    /// errors are kernel errors here.
    #[error(transparent)]
    Verifier(#[from] VerifierError),

    #[error(transparent)]
    MissingOpeningValue(#[from] MissingOpeningValue<JoltOpeningId>),

    /// Extraction/self-check failures from the typed kernel seam
    /// (`SumcheckKernel::{output_claims, validate_derived_tables}`).
    #[error(transparent)]
    SumcheckKernel(#[from] SumcheckKernelError<F>),

    #[error(transparent)]
    CenteredDomain(#[from] jolt_poly::lagrange::CenteredIntegerDomainError),

    #[error(transparent)]
    ConstraintMatrix(#[from] jolt_r1cs::constraint::ConstraintMatrixEvalError),

    /// A polynomial's dimensions are incompatible with the commitment grid.
    #[error("invalid commitment geometry: {reason}")]
    InvalidGeometry { reason: String },

    /// A stream produced a chunk the kernel cannot place in the grid.
    #[error("unsupported polynomial chunk: {reason}")]
    UnsupportedChunk { reason: String },

    /// A relation's output expression references an opening with no table.
    #[error("no table for opening {id:?}")]
    MissingOpeningTable { id: ComposedOpeningId },

    /// A relation's output expression references a derived term with no table.
    #[error("no table for derived term {id:?}")]
    MissingDerivedTable { id: VerifierDerivedId },

    /// A relation's output expression references a challenge the drawn
    /// `Challenges` struct does not carry.
    #[error("no drawn challenge for {id:?}")]
    MissingChallenge { id: VerifierChallengeId },

    /// A leaf table's evaluation count disagrees with the relation's rounds.
    #[error("table for {table} has {got} evaluations, expected {expected}")]
    TableSizeMismatch {
        /// The offending table's opening or derived id, debug-formatted.
        table: String,
        expected: usize,
        got: usize,
    },

    /// A caller-supplied opening table keyed by a consumed input claim's id.
    /// A consumed id's wire value must be the claim echoed back at extraction
    /// (the dual-role inference), but tables win the extraction fallback, so
    /// the table's bound value — an evaluation at the wrong point — would
    /// reach the wire instead. Covers the id-as-summand-leaf case too: a leaf
    /// requires a table, which lands here.
    #[error("table supplied for consumed input claim {id:?}")]
    ConsumedClaimShadowed { id: ComposedOpeningId },

    /// A capability the kernel does not implement yet. Recoverable in
    /// principle: a caller may retry the slot against a different backend.
    #[error("unsupported: {reason}")]
    Unsupported { reason: &'static str },

    /// A contract the kernel's inputs must uphold (witness shape, point
    /// geometry, internal state) was violated — a bug, never a capability
    /// gap, so never worth retrying against another backend.
    #[error("kernel invariant violated: {reason}")]
    InvariantViolation { reason: &'static str },

    /// A backend operation failed. The owned cause can cross threads and callers
    /// can downcast it through `Error::source`.
    #[error("backend failure: {source}")]
    Backend {
        /// The original backend error.
        #[source]
        source: Box<dyn StdError + Send + Sync>,
    },

    /// A prover resource could not be accessed in its current state.
    #[error("{resource}: {violation}")]
    Lifecycle {
        /// A stable name that identifies the resource in diagnostics.
        resource: &'static str,
        /// The condition that prevented access.
        violation: LifecycleViolation,
    },
}

/// Identifies which precondition failed when a kernel accessed a prover resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum LifecycleViolation {
    /// The resource has yet to be initialized.
    #[error("read before it was written")]
    Unwritten,
    /// The resource was already consumed or released.
    #[error("already taken or released")]
    AlreadyTaken,
    /// Another handle still holds the resource.
    #[error("still held by another handle")]
    InUse,
    /// The stored value belongs to a different evaluation point.
    #[error("requested at a different point than the one held")]
    PointMismatch,
    /// A thread panicked while holding the resource's lock.
    #[error("lock poisoned by a panicking holder")]
    Poisoned,
}

impl<F: Field> KernelError<F> {
    /// Preserves the concrete backend error as the immediate source for diagnostics.
    pub fn backend<E: StdError + Send + Sync + 'static>(source: E) -> Self {
        Self::Backend {
            source: Box::new(source),
        }
    }

    /// Reports incompatible commitment dimensions with a diagnostic message.
    pub fn geometry(reason: impl Into<String>) -> Self {
        Self::InvalidGeometry {
            reason: reason.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KernelError;
    use crate::SumcheckKernelError;
    use jolt_field::Fr;
    use std::error::Error as StdError;
    use thiserror::Error;

    #[derive(Debug, Error)]
    #[error("test backend fault {code}")]
    struct TestBackendError {
        code: u32,
    }

    fn code(error: &dyn StdError) -> Option<u32> {
        error
            .source()?
            .downcast_ref::<TestBackendError>()
            .map(|fault| fault.code)
    }

    #[test]
    fn backend_constructors_keep_the_cause_as_immediate_source() {
        let kernel = KernelError::<Fr>::backend(TestBackendError { code: 7 });
        assert!(matches!(kernel, KernelError::Backend { .. }));
        assert_eq!(code(&kernel), Some(7));
        let extraction = SumcheckKernelError::<Fr>::backend(TestBackendError { code: 11 });
        assert!(matches!(extraction, SumcheckKernelError::Backend { .. }));
        assert_eq!(code(&extraction), Some(11));
    }
}
