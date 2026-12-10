use common::jolt_device::MemoryLayoutError;
use jolt_field::JoltField;
use jolt_kernels::{KernelError, SumcheckKernelError};
use jolt_openings::OpeningsError;
use jolt_program::preprocess::PreprocessingError as ProgramPreprocessingError;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::VerifierError;
#[cfg(feature = "zk")]
use jolt_zk::ProverError as BlindFoldProverError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PreprocessingError {
    #[error(transparent)]
    Program(#[from] ProgramPreprocessingError),

    #[error(transparent)]
    Openings(#[from] OpeningsError),

    #[error("invalid program preprocessing: {reason}")]
    InvalidProgram { reason: String },

    #[error("invalid committed program: {reason}")]
    InvalidCommittedProgram { reason: String },

    #[error("invalid prover configuration: {reason}")]
    InvalidConfiguration { reason: String },

    #[error("invalid advice: {reason}")]
    InvalidAdvice { reason: String },

    /// The verifier-side preprocessing rejected the program view, e.g. its
    /// digest could not be computed.
    #[error(transparent)]
    Verifier(#[from] VerifierError),

    #[error(transparent)]
    MemoryLayout(#[from] MemoryLayoutError),
}

/// Errors surfaced while proving. The engine-level failures come through
/// [`SumcheckError`], compute failures through [`KernelError`], and
/// relation-level failures (claim wiring, point derivation) through
/// [`VerifierError`] — the prover runs the verifier's own relation methods as
/// hard self-checks, so their errors are prover errors here.
#[derive(Debug, Error)]
pub enum ProverError<F: JoltField> {
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F>),

    #[error(transparent)]
    Verifier(#[from] VerifierError),

    #[error(transparent)]
    Kernel(#[from] KernelError<F>),

    #[error(transparent)]
    Witness(#[from] jolt_witness::WitnessError),

    /// A capability the modular prover does not implement yet, or an input
    /// regime it rejects up front. Recoverable in principle: the caller may
    /// fall back to another prover.
    #[error("unsupported: {reason}")]
    Unsupported { reason: &'static str },

    /// An explicit [`MemoryBudget`](crate::MemoryBudget) is below the
    /// `required` total its checks reserve
    /// ([`MemoryBudget::reserve`](crate::MemoryBudget::reserve)), such as the
    /// optimized prover's known eager allocations
    /// ([`MemoryBudget::check_known_eager`](crate::MemoryBudget::check_known_eager)),
    /// raised after tracing and before proving.
    #[error("memory budget of {budget} bytes is below the {required} bytes its checks reserve")]
    MemoryBudgetExceeded { budget: usize, required: usize },

    /// The bytes a [`MemoryBudget`](crate::MemoryBudget)'s checks reserve
    /// exceed `usize::MAX`, so no budget covers them
    /// ([`MemoryBudget::reserve`](crate::MemoryBudget::reserve)).
    #[error("the reservation exceeds usize::MAX bytes, so the memory budget of {budget} bytes cannot cover it")]
    MemoryReservationOverflow { budget: usize },

    /// The trace is empty or its last row is not a halt (`jolt.success` or
    /// EBREAK). The last row's successor is a padding no-op, or is absent when
    /// the trace fills its domain (the shift boundary treats it as a no-op),
    /// and only a halt may precede padding: the R1CS rejects any other final
    /// row, so the honest witness would fail.
    #[error("trace is empty or does not end at a halt (jolt.success or ebreak)")]
    TraceDoesNotEndInHalt,

    /// A cross-stage carry or kernel contract the prover itself must uphold
    /// was violated — a prover bug, never a capability gap, so never worth
    /// retrying with different inputs or another backend.
    #[error("prover invariant violated: {reason}")]
    InvariantViolation { reason: &'static str },

    /// The BlindFold tail failed: witness assembly or the folding proof
    /// itself.
    #[cfg(feature = "zk")]
    #[error(transparent)]
    BlindFold(#[from] BlindFoldProverError<F>),
}

/// Route the typed kernel seam's extraction/self-check failures through
/// [`ProverError::Kernel`] — [`KernelError`] already wraps
/// [`SumcheckKernelError`] transparently, so a dedicated variant would surface
/// the same failure under two names depending on path.
impl<F: JoltField> From<SumcheckKernelError<F>> for ProverError<F> {
    fn from(error: SumcheckKernelError<F>) -> Self {
        match error {
            SumcheckKernelError::Sumcheck(error) => Self::Sumcheck(error),
            other => Self::Kernel(other.into()),
        }
    }
}
