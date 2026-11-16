//! The reference backend: every [`JoltBackend`] slot served by the naive
//! tier, plus the hand-written kernels the naive interpreter cannot express
//! (post-uni-skip stream rounds, prefix–suffix decompositions, staged
//! intermediates hiding product-of-multilinear summands).
//!
//! Each module here fills its [`JoltBackend`] slot — a
//! [`PrepareKernel`](crate::PrepareKernel) impl per sumcheck relation,
//! resolved through the slot's delegating [`PrepareKernel`](crate::PrepareKernel) impl, or a bespoke slot trait
//! impl; the seam (the traits, [`JoltBackend`], `ProofSession`, the wire
//! types) never depends on this directory. The reference tier is the
//! equivalence anchor optimized backends are tested against and the
//! fallback partial backends compose over. Its eager-dense compute-slot
//! implementations are test oracles at harness scale, and
//! `JoltBackend::optimized` replaces every one of them.
//!
//! Other reference code runs in production proofs, so its cost matters:
//!
//! - `reference/akita/` serves the commit slot under the `akita` feature,
//!   which `JoltBackend::optimized` keeps.
//! - The round scheduler stays `ReferenceBackend` in every mode.
//! - `NaiveSumcheckProver` drives the optimized RAM RAF-evaluation kernel.
//! - Optimized kernels call helpers in `views`, such as `eq_table`.
//! - Without `akita`, the optimized commit and joint-opening slots derive
//!   every trace column through `ColumnKind` in `reference/commitment.rs`.
//!   The commit slot also delegates advice commits, field-inline witness
//!   commits, and address-major or widened grids to
//!   `reference/commitment.rs`, and the field-inline opening delegates to
//!   `reference/opening.rs`.
//! - Dory stage 0 requests the `annotated_ids` of the
//!   `InstructionReadRafWitness` and `BytecodeReadRafWitness` types.

#[cfg(feature = "akita")]
use jolt_akita::TraceOneHotCommitment;
use jolt_field::JoltField;
use jolt_openings::CommitmentScheme;
#[cfg(feature = "akita")]
use jolt_openings::{GroupSetupMetadata, TransparentObjectSetup};

use jolt_sumcheck::RoundScheduler;
#[cfg(not(feature = "parallel"))]
use jolt_sumcheck::SequentialRounds;

use crate::backend::{BuildRoundScheduler, ProofSession};
#[cfg(not(feature = "akita"))]
use crate::commitment::ModeStreamingCommitment;
#[cfg(feature = "parallel")]
use crate::parallel_rounds::ParallelRounds;
use crate::{CommitWitness, JoltBackend};

use self::precommitted_reduction::ReferencePrecommittedAddress;
use self::spartan_outer::ReferenceOuterRemainder;
use self::spartan_product::ReferenceProductRemainder;

pub mod advice_claim_reduction;
#[cfg(feature = "akita")]
pub mod akita;
pub mod booleanity;
pub mod bytecode_claim_reduction;
pub mod bytecode_read_raf;
#[cfg(not(feature = "akita"))]
pub mod commitment;
#[cfg(feature = "field-inline")]
pub mod field_registers_claim_reduction;
#[cfg(feature = "field-inline")]
pub mod field_registers_inc_claim_reduction;
#[cfg(feature = "field-inline")]
pub mod field_registers_read_write_checking;
#[cfg(feature = "field-inline")]
pub mod field_registers_val_evaluation;
pub mod hamming_weight_claim_reduction;
pub mod inc_claim_reduction;
pub mod instruction_claim_reduction;
pub mod instruction_input;
pub mod instruction_ra_virtualization;
pub mod instruction_read_raf;
pub mod naive;
#[cfg(not(feature = "akita"))]
pub mod opening;
pub mod precommitted_reduction;
pub mod program_image_claim_reduction;
pub mod ram_hamming_booleanity;
pub mod ram_output_check;
pub mod ram_ra_claim_reduction;
pub mod ram_ra_virtualization;
pub mod ram_raf_evaluation;
pub mod ram_read_write;
pub mod ram_val_check;
mod read_write;
pub mod registers_claim_reduction;
pub mod registers_read_write;
pub mod registers_val_evaluation;
pub mod spartan_outer;
pub mod spartan_product;
pub mod spartan_shift;
pub(crate) mod views;

/// The reference implementations' marker type: implements every slot trait
/// (each module here hosts its impl next to the kernel it wraps).
pub struct ReferenceBackend;

/// Whether the active jolt-claims protocol shape is the packed (lattice)
/// one: the lattice build folds the store val stage into
/// `NUM_BYTECODE_VAL_STAGES`, so equality with `LATTICE_BYTECODE_VAL_STAGES`
/// discriminates the shape at runtime. Dependency feature unification can
/// select this shape without enabling this crate's `akita` feature, so
/// mode-agnostic relations (the booleanity address phase) branch on this.
pub(crate) fn lattice_shape() -> bool {
    jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::NUM_BYTECODE_VAL_STAGES
        == jolt_claims::protocols::jolt::lattice::LATTICE_BYTECODE_VAL_STAGES
}

impl<F: JoltField> BuildRoundScheduler<F> for ReferenceBackend {
    fn build(&self, _session: &mut ProofSession) -> Box<dyn RoundScheduler<F>> {
        #[cfg(feature = "parallel")]
        return Box::new(ParallelRounds);
        #[cfg(not(feature = "parallel"))]
        Box::new(SequentialRounds)
    }
}

impl<F, PCS> JoltBackend<F, PCS>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
{
    /// The always-present reference backend: every slot served by the naive
    /// tier. It is the equivalence anchor optimized backends are tested
    /// against, and the fallback partial backends compose over. Its commit
    /// slot streams, hence the [`ModeStreamingCommitment`] bound — a
    /// reference-implementation requirement, not a seam one.
    #[cfg(not(feature = "akita"))]
    pub fn reference() -> Self
    where
        PCS: ModeStreamingCommitment,
    {
        Self::reference_kernels(ReferenceBackend)
    }

    /// Reference compute kernels with native packed witness commitment.
    #[cfg(feature = "akita")]
    pub fn reference() -> Self
    where
        PCS: TraceOneHotCommitment + TransparentObjectSetup,
        PCS::ProverSetup: GroupSetupMetadata,
    {
        Self::reference_kernels(ReferenceBackend)
    }

    /// Reference compute kernels with a caller-supplied commitment implementation.
    /// Commitment selection is independent of the compute slots.
    pub fn reference_kernels(commit: impl CommitWitness<F, PCS> + 'static) -> Self {
        Self {
            commit: Box::new(commit),
            round_scheduler: Box::new(ReferenceBackend),
            spartan_outer_uniskip: Box::new(ReferenceBackend),
            spartan_outer_remainder: Box::new(ReferenceOuterRemainder),
            spartan_product_uniskip: Box::new(ReferenceBackend),
            spartan_product_remainder: Box::new(ReferenceProductRemainder),
            ram_read_write: Box::new(ReferenceBackend),
            instruction_claim_reduction: Box::new(ReferenceBackend),
            #[cfg(feature = "field-inline")]
            field_registers_claim_reduction: Box::new(ReferenceBackend),
            ram_raf_evaluation: Box::new(ReferenceBackend),
            ram_output_check: Box::new(ReferenceBackend),
            spartan_shift: Box::new(ReferenceBackend),
            instruction_input: Box::new(ReferenceBackend),
            registers_claim_reduction: Box::new(ReferenceBackend),
            registers_read_write: Box::new(ReferenceBackend),
            #[cfg(feature = "field-inline")]
            field_registers_read_write: Box::new(ReferenceBackend),
            ram_val_check: Box::new(ReferenceBackend),
            ram_initial_openings: Box::new(ReferenceBackend),
            instruction_read_raf: Box::new(ReferenceBackend),
            ram_ra_claim_reduction: Box::new(ReferenceBackend),
            registers_val_evaluation: Box::new(ReferenceBackend),
            #[cfg(feature = "field-inline")]
            field_registers_val_evaluation: Box::new(ReferenceBackend),
            bytecode_read_raf_address: Box::new(ReferenceBackend),
            booleanity_address: Box::new(ReferenceBackend),
            bytecode_read_raf_cycle: Box::new(ReferenceBackend),
            booleanity_cycle: Box::new(ReferenceBackend),
            ram_hamming_booleanity: Box::new(ReferenceBackend),
            ram_ra_virtualization: Box::new(ReferenceBackend),
            instruction_ra_virtualization: Box::new(ReferenceBackend),
            inc_claim_reduction: Box::new(ReferenceBackend),
            #[cfg(feature = "field-inline")]
            field_registers_inc_claim_reduction: Box::new(ReferenceBackend),
            trusted_advice_cycle: Box::new(ReferenceBackend),
            untrusted_advice_cycle: Box::new(ReferenceBackend),
            bytecode_reduction_cycle: Box::new(ReferenceBackend),
            program_image_reduction_cycle: Box::new(ReferenceBackend),
            hamming_weight_claim_reduction: Box::new(ReferenceBackend),
            trusted_advice_address: Box::new(ReferencePrecommittedAddress::new(
                "stage 6b parked no trusted-advice reduction state for the scheduled address phase",
            )),
            untrusted_advice_address: Box::new(ReferencePrecommittedAddress::new(
                "stage 6b parked no untrusted-advice reduction state for the scheduled address phase",
            )),
            bytecode_reduction_address: Box::new(ReferencePrecommittedAddress::new(
                "stage 6b parked no bytecode reduction state for the scheduled address phase",
            )),
            program_image_reduction_address: Box::new(ReferencePrecommittedAddress::new(
                "stage 6b parked no program-image reduction state for the scheduled address phase",
            )),
            #[cfg(not(feature = "akita"))]
            joint_opening: Box::new(ReferenceBackend),
        }
    }
}
