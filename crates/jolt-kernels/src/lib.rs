//! Compute kernels for the modular Jolt prover: all heavy, transcript-free
//! compute behind the backend seam, so implementations swap without touching
//! protocol structure. `jolt-prover` holds orchestration only — every
//! field-element crunch lives here, behind a slot of the [`JoltBackend`]
//! registry it proves against.
//! Bind execution data once with [`JoltBackend::with_witness`]. The coordinator
//! uses [`KernelContext`] and the backend's commitment/opening methods without
//! a witness argument; the backend supplies its private view to concrete kernels.
//!
//! Kernel APIs consume witness oracles, field elements, and PCS setups —
//! never a transcript, never Fiat-Shamir — and return canonical values.
//! Sumcheck kernels implement the fused `jolt_sumcheck::ProveRounds` round
//! contract and are minted per relation through ONE universal trait,
//! [`PrepareKernel`]: its typed request is the relation instance itself
//! (inside a `ProverInputs` bundle), so kernels read geometry off relation
//! accessors instead of restated constructor arguments. Non-oracle data
//! reaches a kernel through the two other channels `prepare` receives:
//! typed witness rows and the full-program view off the
//! [`JoltWitnessPlane`](jolt_witness::JoltWitnessPlane)
//! accessors, and [`ProofSession`] carries (cross-stage kernel state, parked
//! by `SumcheckKernel::park_residue` after extraction — the two-batch
//! precommitted reduction family in [`precommitted_reduction`] is the
//! carrier). Only the bespoke slots keep hand-shaped trait modules at the
//! crate root: the uni-skip fronts ([`uniskip`]), commitment streaming, and
//! the joint opening. Reference implementations live under [`mod@reference`].
//! The [`NaiveSumcheckProver`] is the reference tier: once a caller supplies
//! opening tables, derived tables, and a binding order, it interprets a
//! relation's output `FactoredExpr` to run the sumcheck rounds at harness scale
//! without relation-specific round code; optimized kernels are
//! equivalence-tested against it. Relations whose output `FactoredExpr` is only
//! a bare staged claim (the booleanity and bytecode read-RAF address phases)
//! and the uni-skip first-round polynomials (single univariate rounds over a
//! centered integer domain, outside the sumcheck round model entirely) use
//! hand-written reference kernels instead. See [`reference::naive`] for the
//! interpreter contract (and the historical design note in
//! `specs/clean-slate-prover.md`, "The backend seam").
//!
//! The commitment slot follows the compiled protocol: streamed per-polynomial
//! commitments for Dory, or one packed witness commitment for Akita.

#[cfg(feature = "akita")]
pub mod akita;
mod backend;
mod commitment;
pub mod committed_program;
mod device;
mod error;
#[cfg(feature = "field-inline")]
pub mod field_inline;
mod kernel;
pub mod mem;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
pub mod opening;
pub mod optimized;
pub mod precommitted_reduction;
pub mod reference;
#[cfg(any(not(feature = "akita"), feature = "field-inline"))]
mod trace_column;
pub mod uniskip;

#[cfg(feature = "akita")]
pub use akita::commitment::{CommitWitness, WitnessCommitRequest, WitnessCommitment};
pub use backend::{
    BuildRoundScheduler, JoltBackend, KernelContext, MaybeAllocative, PrepareKernel, ProofSession,
};
#[cfg(not(feature = "akita"))]
pub use commitment::finish_streamed;
pub use commitment::CommitmentGrid;
#[cfg(all(feature = "field-inline", not(feature = "akita")))]
pub use commitment::FieldInlineWitnessCommitment;
#[cfg(not(feature = "akita"))]
pub use commitment::{CommitWitness, ModeStreamingCommitment, WitnessCommitment};
pub use error::KernelError;
pub use jolt_kernels_derive::KernelSlots;
pub use kernel::{ProverInputs, SumcheckKernel, SumcheckKernelError};
pub use optimized::OptimizedBackend;
pub use reference::naive::NaiveSumcheckProver;
pub use reference::ReferenceBackend;

#[doc(hidden)]
pub mod __device {
    pub use crate::device::{Admission, AdmitKernel, Decline, DeviceSlot, Policy};
    pub use crate::optimized::booleanity::{
        BooleanityCycleScan, BooleanityCycleScanner, OptimizedBooleanityAddress,
        OptimizedBooleanityCycle,
    };
    pub use crate::optimized::bytecode_read_raf::address::{
        BytecodeAddressInput, BytecodeAddressScanner,
    };
    pub use crate::optimized::bytecode_read_raf::cycle::{BytecodeCycleScanner, BytecodeCycleStep};
    pub use crate::optimized::bytecode_read_raf::BytecodeCycleInput;
    pub use crate::optimized::claim_reduction::{
        suffix_vars as claim_reduction_suffix_vars, ClaimReductionScanner,
    };
    pub use crate::optimized::cycle_reduction::{cycle_prefix_vars, CycleScanner};
    pub use crate::optimized::hamming_weight_claim_reduction::OptimizedHammingWeightClaimReduction;
    pub use crate::optimized::inc_claim_reduction::OptimizedIncClaimReduction;
    pub use crate::optimized::instruction_claim_reduction::OptimizedInstructionClaimReduction;
    pub use crate::optimized::instruction_input::streaming::{
        InstructionInputScan, InstructionInputScanner, InstructionInputTables,
        StreamingInstructionInput,
    };
    pub use crate::optimized::instruction_ra_virtualization::OptimizedInstructionRaVirtualizationKernel;
    pub use crate::optimized::instruction_read_raf::claim_byte as read_raf_claim_byte;
    pub use crate::optimized::instruction_read_raf::device::{
        ReadRafCycle, ReadRafPhase, ReadRafScanner, ReadRafStep, READ_RAF_CHUNK,
    };
    pub use crate::optimized::lazy_ra::LazyBind;
    pub use crate::optimized::one_hot_histograms::OneHotScanner;
    pub use crate::optimized::precommitted_reduction::{InitialValue, PrecommittedCycle};
    pub use crate::optimized::prefix_product::SpartanRound;
    pub use crate::optimized::ra_scanner::{RaScanner, RaStep};
    pub use crate::optimized::ram_output_check::{RamOutputColumns, RamOutputScanner};
    pub use crate::optimized::ram_ra_claim_reduction::StreamingRamRaClaimReduction;
    pub use crate::optimized::ram_ra_virtualization::RamRaVirtualizationKernel;
    pub use crate::optimized::ram_raf_evaluation::RamRafScanner;
    pub use crate::optimized::ram_read_write::device::{
        DeviceRamReadWrite, RamAddressBind, RamReadWriteScanner,
    };
    pub use crate::optimized::registers_claim_reduction::{
        CpuRegistersScanner, OptimizedRegistersClaimReduction,
    };
    pub use crate::optimized::registers_read_write::{
        BoundRegister, OptimizedRegistersReadWrite, RegisterDestinations, RegisterGroup,
        RegisterScan, RegisterScanner,
    };
    #[cfg(not(feature = "field-inline"))]
    pub use crate::optimized::spartan_outer::device::OuterScanner;
    pub use crate::optimized::spartan_outer::{OptimizedOuterRemainder, OptimizedOuterUniskip};
    #[cfg(not(feature = "field-inline"))]
    pub use crate::optimized::spartan_product::device::ProductScanner;
    pub use crate::optimized::spartan_product::{
        OptimizedProductRemainder, OptimizedProductUniskip,
    };
    pub use crate::optimized::spartan_shift::{
        CpuShiftScanner, OptimizedSpartanShift, ShiftScanner,
    };
    pub use crate::optimized::value_scan::{ValueScanner, ValueStep};
    pub use crate::precommitted_reduction::device::{PrecommittedScanner, PrecommittedStep};
}
