//! Modular prover for the Jolt zkVM: a pure consumer of the
//! `SymbolicSumcheck` / `ConcreteSumcheck` / `SumcheckBatch` abstraction stack.
//!
//! `jolt-claims` defines the algebra, `jolt-verifier`'s relations and generated
//! stage drivers define the protocol structure, `jolt-sumcheck` runs the round
//! loop, and `jolt-kernels` owns every field-element crunch (including the
//! naive reference tier). This crate is orchestration only: config and
//! preprocessing, transcript sequencing, kernel invocation, typed claim
//! assembly, and proof assembly. See `specs/clean-slate-prover.md`.
//!
//! Two parallel prover paths share that orchestration ([`config`],
//! [`preprocessing`], [`driver`], [`error`], [`recorder`]):
//!
//! - `dory` — the homomorphic pipeline over an elliptic-curve PCS:
//!   streaming per-polynomial witness commitments, the stage 0–8 recipes,
//!   and the RLC-batched joint opening (`dory::prove`), in the compiled
//!   proof mode (transparent, or BlindFold ZK under the `zk` feature);
//! - `akita` — the Akita pipeline over the lattice PCS: one native
//!   `OneHotTrace` commitment group, the fused-increment relation changes,
//!   and one native grouped opening (`akita::prove`).
//!
//! Like `jolt-verifier`, one compiled prover proves exactly one protocol:
//! the `akita` feature swaps the shared wire types to the Akita envelope,
//! so exactly one of the two path modules compiles into any given build,
//! and the `zk` feature swaps the shared recorders to the committed flavor.
//!
//! [`config`]: ProverConfig
//! [`preprocessing`]: JoltProverPreprocessing
//! [`driver`]: StageProver
//! [`error`]: ProverError
//! [`recorder`]: ProofMode

// The Akita protocol is transparent-only: its native openings have no
// hiding mode and the BlindFold tail has no Akita plumbing (the same
// exclusion enforced by the public prover configuration).
#[cfg(all(feature = "akita", feature = "zk"))]
compile_error!("the `akita` and `zk` features are mutually exclusive");

#[cfg(feature = "akita")]
pub mod akita;
#[cfg(feature = "zk")]
mod blindfold;
mod boundary;
mod config;
#[cfg(not(feature = "akita"))]
pub mod dory;
pub mod driver;
mod error;
mod memory_budget;
mod preprocessing;
#[cfg(feature = "profiling")]
pub mod profile;
mod recorder;
pub mod stages;

#[cfg(feature = "akita")]
pub use akita::prove;
pub use config::{CommittedProgramCandidates, ProverConfig};
#[cfg(not(feature = "akita"))]
pub use dory::prove;
pub use driver::{KernelSource, Proved, StageProver};
pub use error::{PreprocessingError, ProverError};
pub use jolt_kernels::{JoltBackend, ProofSession};
pub use memory_budget::MemoryBudget;
pub use preprocessing::{
    CommittedProgramProverData, JoltProverPreprocessing, JoltSharedPreprocessing,
};
pub use recorder::{ModeRecorder, ProofMode, ProvedUniskipMode};

#[doc(hidden)]
pub mod __private {
    pub use jolt_field::JoltField;
    pub use jolt_kernels::{
        BoxedSumcheckGroup, JoltPlane, KernelContext, PrepareKernelWithPlane, ProofSession,
        SumcheckKernel, WitnessPlane,
    };
    pub use jolt_sumcheck::{
        prove_batch_with_groups, ProveRounds, RoundGroup, RoundLabels, RoundMember, RoundScheduler,
        SumcheckRecorder,
    };
    pub use jolt_transcript::{FieldTranscript, ProverTranscript};
    pub use jolt_verifier::VerifierError;
    pub use tracing;
}
