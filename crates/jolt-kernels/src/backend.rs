//! The runtime seam: [`JoltBackend`] is the reusable kernel registry,
//! bound to execution data through [`KernelContext`], and
//! [`ProofSession`] is the backend-owned state with proof lifetime. Swapping
//! a kernel implementation, mixing implementations per slot, running two
//! backends side by side, and choosing a configuration from the hardware are
//! value construction within the compiled protocol (Akita or Dory). See
//! `specs/clean-slate-prover.md`, "The backend seam".

use std::any::{Any, TypeId};

#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::metal::MetalBackend;
use std::collections::HashMap;
#[cfg(all(feature = "allocative", feature = "field-inline"))]
use std::sync::Arc;
use tracing::Span;

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
#[cfg(all(feature = "field-inline", not(feature = "akita")))]
use jolt_claims::protocols::field_inline::FieldInlineCommittedPolynomial;
#[cfg(not(feature = "akita"))]
use jolt_claims::protocols::jolt::JoltCommittedPolynomial;
use jolt_claims::protocols::jolt::JoltPolynomialId;
use jolt_field::JoltField;
use jolt_kernels_derive::KernelSlots;
use jolt_openings::CommitmentScheme;
#[cfg(not(feature = "akita"))]
use jolt_poly::MultilinearPoly;
#[cfg(feature = "allocative")]
use jolt_poly::Polynomial;
use jolt_poly::UnivariatePoly;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage2::field_registers_claim_reduction::FieldRegistersClaimReduction;
use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_verifier::stages::stage2::ram_output_check::RamOutputCheck;
use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
use jolt_verifier::stages::stage2::ram_read_write_checking::RamReadWriteChecking;
use jolt_verifier::stages::stage3::outputs::{
    InstructionInput, RegistersClaimReduction, SpartanShift,
};
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage4::field_registers_read_write_checking::FieldRegistersReadWriteChecking;
use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
use jolt_verifier::stages::stage4::registers_read_write_checking::RegistersReadWriteChecking;
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage5::field_registers_val_evaluation::FieldRegistersValEvaluation;
use jolt_verifier::stages::stage5::ram_ra_claim_reduction::RamRaClaimReduction;
use jolt_verifier::stages::stage5::registers_val_evaluation::RegistersValEvaluation;
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeReadRafAddressPhase;
use jolt_verifier::stages::stage6b::booleanity::Booleanity;
use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
use jolt_verifier::stages::stage6b::committed_reduction_cycle_phase::{
    BytecodeReductionCyclePhase, ProgramImageReductionCyclePhase, TrustedAdviceCyclePhase,
    UntrustedAdviceCyclePhase,
};
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage6b::field_registers_inc_claim_reduction::FieldRegistersIncClaimReduction;
use jolt_verifier::stages::stage6b::inc_claim_reduction::IncClaimReduction;
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
use jolt_verifier::stages::stage6b::ram_ra_virtualization::RamRaVirtualization;
use jolt_verifier::stages::stage7::advice_address_phase::{
    TrustedAdviceAddressPhase, UntrustedAdviceAddressPhase,
};
use jolt_verifier::stages::stage7::committed_reduction_address_phase::{
    BytecodeReductionAddressPhase, ProgramImageReductionAddressPhase,
};
use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::HammingWeightClaimReduction;
use jolt_witness::{JoltWitnessPlane, WitnessError};

use jolt_sumcheck::RoundScheduler;

#[cfg(feature = "akita")]
use crate::akita::commitment::WitnessCommitRequest;
use crate::kernel::{ProverInputs, SumcheckKernel, SumcheckKernelError};
#[cfg(not(feature = "akita"))]
use crate::opening::JointOpeningPolynomials;
use crate::opening::{RamInitialOpening, RamInitialOpeningEvaluation};
use crate::uniskip::{ProductUniskipUpstream, UniskipKernel};
#[cfg(all(feature = "field-inline", not(feature = "akita")))]
use crate::FieldInlineWitnessCommitment;
#[cfg(not(feature = "akita"))]
use crate::{opening::PrecommittedOpeningTables, CommitmentGrid};
use crate::{CommitWitness, KernelError, WitnessCommitment};

/// Factory behind [`JoltBackend::round_scheduler`]: stage fronts mint one
/// scheduler per stage via `build`. Takes [`ProofSession`] so a device
/// traversal shares the carry its kernels park in `prepare`, and so
/// per-proof state cannot leak onto the long-lived backend.
pub trait BuildRoundScheduler<F: JoltField> {
    fn build(
        &self,
        session: &mut ProofSession,
    ) -> Box<dyn RoundScheduler<F, SumcheckKernelError<F>>>;
}

/// The universal backend trait behind [`JoltBackend`]'s naive-served slots:
/// mint the [`SumcheckKernel`] that proves `R`, from the proof session, the
/// witness plane, and the member's protocol inputs. The relation instance
/// inside [`ProverInputs`] IS the typed request — kernels read
/// dimensions/points off its accessors instead of receiving them as restated
/// constructor arguments, so batch/kernel geometry divergence is
/// unrepresentable.
///
/// Named after std's `BuildHasher` shape: the stored verb-phrase trait mints
/// the worker that does the compute — platform ([`JoltBackend`]) → operation
/// (`PrepareKernel`) → execution ([`SumcheckKernel`]). Bespoke slots (uni-skip
/// fronts, typed-row witnesses, precommitted phase spans, commit, joint
/// opening) keep hand-shaped traits in their own modules.
///
/// The internal registry seam: the coordinator uses [`KernelContext`],
/// and [`KernelContext`] supplies its bound witness to these slots. Never implemented by
/// hand for [`JoltBackend`]: `#[derive(KernelSlots)]` emits one impl per
/// `Box<dyn PrepareKernel<F, R>>` field, delegating to that field, so the
/// field's own type is the relation→slot mapping and registry and resolution
/// cannot diverge. A field that names `PrepareKernel` in any other shape
/// (an extra bound such as `+ Send`, a wrapper, a wrong argument count) is a
/// derive error at that field. A relation with no slot, or a slot spelled
/// through a type alias, is a missing-`PrepareKernel` bound error at the
/// consuming stage impl.
// No claim-trait where-clauses: `R: ConcreteSumcheck<F>` already implies them
// (the ConcreteSumcheck where-clauses are elaborated at every use site), and
// the relation-family-generic spellings would restate them for nothing.
pub trait PrepareKernel<F, R>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, R>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>>;
}

/// The kernel registry: one independently swappable slot per kernel entry.
///
/// The `akita` feature selects packed witness commitment;
/// otherwise commitment streams per polynomial and uses the joint-opening slot.
/// Both protocols share the same compute slots and reference/optimized constructors.
/// Bind one execution with [`Self::with_witness`] before proving. The binding
/// borrows this registry, which can be reused across independent proofs.
///
/// `F` and `PCS` are deployment constants, not swap targets — the PCS traits
/// are structurally non-object-safe and their associated types are wire
/// types, so they stay type parameters. Every batch member's slot is a
/// `Box<dyn PrepareKernel<F, R>>`, reached by type through the
/// `#[derive(KernelSlots)]`-emitted delegating [`PrepareKernel`] impls; the
/// remaining slots are the bespoke non-sumcheck duties (commit streaming, the
/// uni-skip fronts, the advice opening evaluation, the joint opening, and the
/// round-traversal factory).
#[derive(KernelSlots)]
#[kernel_slots(crate = "crate")]
pub struct JoltBackend<F, PCS>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
{
    pub commit: Box<dyn CommitWitness<F, PCS>>,
    pub round_scheduler: Box<dyn BuildRoundScheduler<F>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) metal: Option<MetalBackend>,
    pub spartan_outer_uniskip: Box<dyn UniskipKernel<F, OuterRemainder<F>>>,
    pub spartan_outer_remainder: Box<dyn PrepareKernel<F, OuterRemainder<F>>>,
    pub spartan_product_uniskip:
        Box<dyn UniskipKernel<F, ProductRemainder<F>, ProductUniskipUpstream<F>>>,
    pub spartan_product_remainder: Box<dyn PrepareKernel<F, ProductRemainder<F>>>,
    pub ram_read_write: Box<dyn PrepareKernel<F, RamReadWriteChecking<F>>>,
    pub instruction_claim_reduction: Box<dyn PrepareKernel<F, InstructionClaimReduction<F>>>,
    #[cfg(feature = "field-inline")]
    pub field_registers_claim_reduction: Box<dyn PrepareKernel<F, FieldRegistersClaimReduction<F>>>,
    pub ram_raf_evaluation: Box<dyn PrepareKernel<F, RamRafEvaluation<F>>>,
    pub ram_output_check: Box<dyn PrepareKernel<F, RamOutputCheck<F>>>,
    pub spartan_shift: Box<dyn PrepareKernel<F, SpartanShift<F>>>,
    pub instruction_input: Box<dyn PrepareKernel<F, InstructionInput<F>>>,
    pub registers_claim_reduction: Box<dyn PrepareKernel<F, RegistersClaimReduction<F>>>,
    pub registers_read_write: Box<dyn PrepareKernel<F, RegistersReadWriteChecking<F>>>,
    #[cfg(feature = "field-inline")]
    pub field_registers_read_write: Box<dyn PrepareKernel<F, FieldRegistersReadWriteChecking<F>>>,
    pub ram_val_check: Box<dyn PrepareKernel<F, RamValCheck<F>>>,
    pub ram_initial_openings: Box<dyn RamInitialOpeningEvaluation<F>>,
    pub instruction_read_raf: Box<dyn PrepareKernel<F, InstructionReadRaf<F>>>,
    pub ram_ra_claim_reduction: Box<dyn PrepareKernel<F, RamRaClaimReduction<F>>>,
    pub registers_val_evaluation: Box<dyn PrepareKernel<F, RegistersValEvaluation<F>>>,
    #[cfg(feature = "field-inline")]
    pub field_registers_val_evaluation: Box<dyn PrepareKernel<F, FieldRegistersValEvaluation<F>>>,
    pub bytecode_read_raf_address: Box<dyn PrepareKernel<F, BytecodeReadRafAddressPhase<F>>>,
    pub booleanity_address: Box<dyn PrepareKernel<F, BooleanityAddressPhase<F>>>,
    pub bytecode_read_raf_cycle: Box<dyn PrepareKernel<F, BytecodeReadRafCycle<F>>>,
    pub booleanity_cycle: Box<dyn PrepareKernel<F, Booleanity<F>>>,
    pub ram_ra_virtualization: Box<dyn PrepareKernel<F, RamRaVirtualization<F>>>,
    pub instruction_ra_virtualization: Box<dyn PrepareKernel<F, InstructionRaVirtualization<F>>>,
    pub inc_claim_reduction: Box<dyn PrepareKernel<F, IncClaimReduction<F>>>,
    #[cfg(feature = "field-inline")]
    pub field_registers_inc_claim_reduction:
        Box<dyn PrepareKernel<F, FieldRegistersIncClaimReduction<F>>>,
    pub trusted_advice_cycle: Box<dyn PrepareKernel<F, TrustedAdviceCyclePhase<F>>>,
    pub untrusted_advice_cycle: Box<dyn PrepareKernel<F, UntrustedAdviceCyclePhase<F>>>,
    pub bytecode_reduction_cycle: Box<dyn PrepareKernel<F, BytecodeReductionCyclePhase<F>>>,
    pub program_image_reduction_cycle:
        Box<dyn PrepareKernel<F, ProgramImageReductionCyclePhase<F>>>,
    pub hamming_weight_claim_reduction: Box<dyn PrepareKernel<F, HammingWeightClaimReduction<F>>>,
    pub trusted_advice_address: Box<dyn PrepareKernel<F, TrustedAdviceAddressPhase<F>>>,
    pub untrusted_advice_address: Box<dyn PrepareKernel<F, UntrustedAdviceAddressPhase<F>>>,
    pub bytecode_reduction_address: Box<dyn PrepareKernel<F, BytecodeReductionAddressPhase<F>>>,
    pub program_image_reduction_address:
        Box<dyn PrepareKernel<F, ProgramImageReductionAddressPhase<F>>>,
    #[cfg(not(feature = "akita"))]
    pub joint_opening: Box<dyn JointOpeningPolynomials<F>>,
}

/// A reusable kernel registry bound to one execution. The coordinator borrows
/// this context mutably; its working session stays bound to the witness.
/// The witness is mandatory and private; only kernel implementations receive it.
/// Full proving consumes this binding and its session; the registry remains
/// reusable across independent executions.
pub struct KernelContext<'a, F: JoltField, B: ?Sized> {
    registry: &'a B,
    witness: Box<dyn JoltWitnessPlane<F> + 'a>,
    session: ProofSession,
    release_witness_before_opening: bool,
}

impl<'a, F: JoltField, B: ?Sized> KernelContext<'a, F, B> {
    /// Bind execution data and its initial state without copying trace rows.
    /// The caller must supply state belonging to this witness. After binding,
    /// dispatch uses only this session, which cannot be replaced or extracted.
    pub fn new(
        registry: &'a B,
        witness: impl JoltWitnessPlane<F> + 'a,
        session: ProofSession,
    ) -> Self {
        Self {
            registry,
            witness: Box::new(witness),
            session,
            release_witness_before_opening: false,
        }
    }

    /// Inspect proof-local state without detaching it from this execution.
    pub fn session(&self) -> &ProofSession {
        &self.session
    }

    /// Park a cross-stage carry in the proof session ([`ProofSession::park`])
    /// from a stage front.
    pub fn park<T: Any + MaybeAllocative + Send>(&mut self, value: T) {
        self.session.park(value);
    }

    /// Release the completed execution, dropping retained kernel state in the background.
    pub fn finish(self) {
        crate::mem::drop_in_background_thread(self.session);
    }

    /// Makes [`Self::open_and_finish`] drop the bound witness before the
    /// opening runs; [`Self::finish`] ignores it.
    pub fn release_witness_before_opening(mut self) -> Self {
        self.release_witness_before_opening = true;
        self
    }

    /// The opening owns its committed sources; it does not borrow the bound witness.
    pub fn open_and_finish<T, E>(
        self,
        open: impl FnOnce(&ProofSession) -> Result<T, E>,
    ) -> Result<T, E> {
        if !self.release_witness_before_opening {
            let proof = open(&self.session)?;
            self.finish();
            return Ok(proof);
        }

        let Self {
            witness, session, ..
        } = self;
        drop(witness);
        let proof = open(&session)?;
        crate::mem::drop_in_background_thread(session);
        Ok(proof)
    }

    pub fn park_residue<R: ConcreteSumcheck<F> + 'static>(
        &mut self,
        kernel: Box<dyn SumcheckKernel<F, Relation = R>>,
    ) {
        kernel.park_residue(&mut self.session);
    }

    /// Check the bound witness's declared polynomial support before dispatch.
    /// This queries shapes only, without requesting polynomial tables or trace rows.
    pub fn validate_servable(
        &self,
        ids: impl IntoIterator<Item = JoltPolynomialId>,
    ) -> Result<(), WitnessError> {
        jolt_witness::validate_servable(self.witness.as_ref(), ids)
    }

    /// Prepare a kernel using this proof's execution data.
    pub fn prepare<R>(
        &mut self,
        inputs: ProverInputs<'_, F, R>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>>
    where
        R: ConcreteSumcheck<F>,
        B: PrepareKernel<F, R>,
    {
        self.registry
            .prepare(&mut self.session, self.witness.as_ref(), inputs)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField, PCS: CommitmentScheme<Field = F>> KernelContext<'_, F, JoltBackend<F, PCS>> {
    /// Lets the installed Metal routes begin trace-only preparation of later
    /// stages; call it ahead of stage 0.
    pub fn begin_metal_head_starts(&mut self) {
        if let Some(metal) = &self.registry.metal {
            crate::metal::begin_head_starts(metal, &mut self.session, self.witness.random_access());
        }
    }

    /// Publishes the checked write-protected RAM word intervals to any
    /// in-flight Metal RAM prefix head start so it can mark protected accesses
    /// during its single fill pass without a stage-2 patch scan.
    pub fn publish_metal_write_protected_intervals(&mut self, intervals: &[(usize, usize)]) {
        if self.registry.metal.is_some() {
            crate::metal::publish_write_protected_intervals(&self.session, intervals);
        }
    }

    /// Lets the installed Metal routes begin what stage 3's points allow;
    /// call it after parking them, ahead of stage 4.
    pub fn begin_metal_stage4_head_starts(&mut self) {
        if let Some(metal) = &self.registry.metal {
            crate::metal::begin_stage4_head_starts(metal, &mut self.session);
        }
    }
}

impl<F: JoltField, PCS: CommitmentScheme<Field = F>> JoltBackend<F, PCS> {
    /// Borrow the registry for a proof with owned or borrowed execution data.
    pub fn with_witness<'a>(
        &'a self,
        witness: impl JoltWitnessPlane<F> + 'a,
    ) -> KernelContext<'a, F, Self> {
        KernelContext::new(self, witness, ProofSession::default())
    }
}

impl<F: JoltField, PCS: CommitmentScheme<Field = F>> KernelContext<'_, F, JoltBackend<F, PCS>> {
    pub fn build_round_scheduler(&mut self) -> Box<dyn RoundScheduler<F, SumcheckKernelError<F>>> {
        self.registry.round_scheduler.build(&mut self.session)
    }

    pub fn outer_uniskip_poly(&mut self) -> Result<UnivariatePoly<F>, KernelError<F>> {
        self.registry
            .spartan_outer_uniskip
            .first_round_poly(&mut self.session, &[], &())
    }

    pub fn product_uniskip_poly(
        &mut self,
        late_tau: &[F],
        upstream: &ProductUniskipUpstream<F>,
    ) -> Result<UnivariatePoly<F>, KernelError<F>> {
        self.registry.spartan_product_uniskip.first_round_poly(
            &mut self.session,
            late_tau,
            upstream,
        )
    }

    pub fn prepare_outer_uniskip(&mut self, log_t: usize, tau: &[F]) -> Result<(), KernelError<F>> {
        let front = &self.registry.spartan_outer_uniskip;
        front.prepare(&mut self.session, log_t, tau, self.witness.as_ref())?;
        let _ = Span::current().record(
            "kernel",
            tracing::field::display(front.implementation(&self.session)),
        );
        Ok(())
    }

    pub fn prepare_product_uniskip(
        &mut self,
        log_t: usize,
        tau: &[F],
    ) -> Result<(), KernelError<F>> {
        let front = &self.registry.spartan_product_uniskip;
        front.prepare(&mut self.session, log_t, tau, self.witness.as_ref())?;
        let _ = Span::current().record(
            "kernel",
            tracing::field::display(front.implementation(&self.session)),
        );
        Ok(())
    }

    pub fn evaluate_ram_initial_openings(
        &mut self,
        openings: &[RamInitialOpening<'_, F>],
    ) -> Result<Vec<F>, KernelError<F>> {
        let (values, implementation) = self
            .registry
            .ram_initial_openings
            .evaluate_with_implementation(&mut self.session, openings, self.witness.as_ref())?;
        let _ = Span::current().record("kernel", tracing::field::display(implementation));
        Ok(values)
    }

    #[cfg(feature = "akita")]
    pub fn commit_witness(
        &mut self,
        request: WitnessCommitRequest<'_, PCS>,
    ) -> Result<WitnessCommitment<PCS>, KernelError<F>> {
        self.registry
            .commit
            .commit_witness(&mut self.session, self.witness.as_ref(), request)
    }

    #[cfg(not(feature = "akita"))]
    pub fn commit_witness(
        &mut self,
        ids: &[JoltCommittedPolynomial],
        grid: CommitmentGrid,
        setup: &PCS::ProverSetup,
    ) -> Result<Vec<WitnessCommitment<PCS>>, KernelError<F>> {
        self.registry.commit.commit_witness(
            &mut self.session,
            self.witness.as_ref(),
            ids,
            grid,
            setup,
        )
    }

    #[cfg(all(feature = "field-inline", not(feature = "akita")))]
    pub fn commit_field_inline_witness(
        &mut self,
        ids: &[FieldInlineCommittedPolynomial],
        grid: CommitmentGrid,
        setup: &PCS::ProverSetup,
    ) -> Result<Vec<FieldInlineWitnessCommitment<PCS>>, KernelError<F>> {
        self.registry.commit.commit_field_inline_witness(
            &mut self.session,
            self.witness.as_ref(),
            ids,
            grid,
            setup,
        )
    }

    #[cfg(not(feature = "akita"))]
    pub fn commit_advice(
        &mut self,
        id: JoltCommittedPolynomial,
        grid: CommitmentGrid,
        setup: &PCS::ProverSetup,
    ) -> Result<WitnessCommitment<PCS>, KernelError<F>> {
        self.registry.commit.commit_advice(
            &mut self.session,
            self.witness.as_ref(),
            id,
            grid,
            setup,
        )
    }

    #[cfg(all(feature = "field-inline", not(feature = "akita")))]
    pub fn prepare_field_inline_opening(
        &mut self,
        grid: CommitmentGrid,
    ) -> Result<Box<dyn MultilinearPoly<F>>, KernelError<F>> {
        self.registry.joint_opening.prepare_field_inline(
            &mut self.session,
            self.witness.as_ref(),
            grid,
        )
    }

    #[cfg(not(feature = "akita"))]
    pub fn prepare_joint_opening(
        &mut self,
        polynomials: &[JoltCommittedPolynomial],
        precommitted_tables: PrecommittedOpeningTables<'_, F>,
        grid: CommitmentGrid,
    ) -> Result<Vec<Box<dyn MultilinearPoly<F>>>, KernelError<F>> {
        self.registry.joint_opening.prepare(
            &mut self.session,
            self.witness.as_ref(),
            polynomials,
            precommitted_tables,
            grid,
        )
    }
}

/// [`Allocative`] when the `allocative` feature is on, vacuous otherwise.
/// Everything stored in a [`ProofSession`] must be heap-measurable so the
/// profile harness's per-stage flamegraphs can attribute the cross-stage
/// carries — the dominant retained memory — rather than an opaque
/// `Box<dyn Any>`.
#[cfg(feature = "allocative")]
pub trait MaybeAllocative: Allocative {}
#[cfg(feature = "allocative")]
impl<T: Allocative + ?Sized> MaybeAllocative for T {}
/// [`Allocative`](https://docs.rs/allocative) when the `allocative` feature
/// is on, vacuous otherwise.
#[cfg(not(feature = "allocative"))]
pub trait MaybeAllocative {}
#[cfg(not(feature = "allocative"))]
impl<T: ?Sized> MaybeAllocative for T {}

/// One session entry: the erased value plus, under the `allocative` feature,
/// a monomorphized visitor captured at insertion — where the concrete type
/// is still known — so heap flamegraphs can see through the `dyn Any`.
struct Carry {
    value: Box<dyn Any + Send>,
    #[cfg(feature = "allocative")]
    visit: fn(&dyn Any, &mut Visitor<'_>),
}

impl Carry {
    fn new<T: Any + MaybeAllocative + Send>(value: T) -> Self {
        Self {
            value: Box::new(value),
            #[cfg(feature = "allocative")]
            visit: visit_carry::<T>,
        }
    }
}

#[cfg(feature = "allocative")]
fn visit_carry<T: Any + Allocative>(value: &dyn Any, visitor: &mut Visitor<'_>) {
    if let Some(value) = value.downcast_ref::<T>() {
        visitor.visit_field(Key::new(std::any::type_name::<T>()), value);
    }
}

/// Bytes an element table reserved, for element types that own no heap but
/// carry no `Allocative` impl: the witness rows, selectors, opening ids, and
/// prefix evaluations owned by jolt-claims, jolt-lookup-tables, and
/// jolt-witness. Deriving `Allocative` across those crates to reach a handful
/// of flat tables buys nothing the arithmetic does not.
///
/// Scalar tables need none of this — `F: JoltField` implies `F: Allocative`,
/// so `Vec<F>` renders through the native impl.
#[cfg(feature = "allocative")]
pub(crate) fn visit_heap_free_elements<T>(values: &Vec<T>, visitor: &mut Visitor<'_>) {
    const { assert!(!std::mem::needs_drop::<T>()) };
    visitor.visit_simple(Key::new("elements"), values.capacity() * size_of::<T>());
}

/// [`visit_heap_free_elements`] through an `Arc`: the shared buffer's bytes are
/// reported by whichever holder the visitor reaches. Used by the session-shared field
/// register rows.
#[cfg(all(feature = "allocative", feature = "field-inline"))]
pub(crate) fn visit_shared_heap_free_elements<T>(values: &Arc<Vec<T>>, visitor: &mut Visitor<'_>) {
    visit_heap_free_elements(values, visitor);
}

/// [`visit_heap_free_elements`] for a table keyed by a foreign type.
///
/// Sized arithmetically from `capacity()`; the key's own bytes ride along
/// with the tuple spine.
#[cfg(feature = "allocative")]
pub(crate) fn visit_keyed_polys<K, T>(
    tables: &Vec<(K, Vec<Polynomial<T>>)>,
    visitor: &mut Visitor<'_>,
) {
    visitor.visit_simple(
        Key::new("spine"),
        tables.capacity() * size_of::<(K, Vec<Polynomial<T>>)>(),
    );
    visitor.visit_simple(
        Key::new("tables"),
        tables
            .iter()
            .map(|(_, polys)| {
                polys.capacity() * size_of::<Polynomial<T>>()
                    + polys
                        .iter()
                        .map(|poly| poly.len() * size_of::<T>())
                        .sum::<usize>()
            })
            .sum(),
    );
}

/// Backend-owned state with proof lifetime, opaque to orchestration.
///
/// Slots stash and share private state keyed by a backend-private type, so
/// per-slot mixing of backend families cannot collide: witness-upload
/// residency, cross-member shared tables, and cross-stage carries all live
/// here; the execution context supplies the session to each slot.
///
/// Inserted state must be [`MaybeAllocative`]: under the `allocative`
/// feature the session captures a per-entry visitor, so per-stage heap
/// flamegraphs attribute the carries' real contents.
#[derive(Default)]
pub struct ProofSession {
    state: HashMap<TypeId, Carry>,
}

impl ProofSession {
    /// The calling backend's private state, created by `init` on first
    /// access. `T` is the backend-private key: choose one type per backend
    /// family.
    #[expect(
        clippy::expect_used,
        reason = "the map entry is keyed by T's TypeId, so the downcast is infallible"
    )]
    pub fn state_or_insert_with<T: Any + MaybeAllocative + Send>(
        &mut self,
        init: impl FnOnce() -> T,
    ) -> &mut T {
        self.state
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Carry::new(init()))
            .value
            .downcast_mut::<T>()
            .expect("ProofSession state entry keyed by its own TypeId")
    }

    /// The calling backend's private state, if any slot created it yet.
    pub fn state<T: Any>(&self) -> Option<&T> {
        self.state
            .get(&TypeId::of::<T>())
            .and_then(|carry| carry.value.downcast_ref::<T>())
    }

    /// Park `value` as a cross-stage carry, replacing any previous carry of
    /// the same type. The producing side (a stage front, a backend slot's
    /// `prepare`, or a kernel's post-extraction
    /// [`park_residue`](crate::SumcheckKernel::park_residue)) parks; the
    /// consuming kernel's `prepare` reclaims with [`take`](Self::take) — a
    /// missing or stale carry is a proof-time
    /// [`KernelError`](crate::KernelError), the accepted cost of keeping
    /// every batch member uniform.
    pub fn park<T: Any + MaybeAllocative + Send>(&mut self, value: T) {
        let _ = self.state.insert(TypeId::of::<T>(), Carry::new(value));
    }

    /// Reclaim (remove and return) a parked carry, if present.
    #[expect(
        clippy::expect_used,
        reason = "the map entry is keyed by T's TypeId, so the downcast is infallible"
    )]
    pub fn take<T: Any>(&mut self) -> Option<T> {
        self.state.remove(&TypeId::of::<T>()).map(|carry| {
            *carry
                .value
                .downcast::<T>()
                .expect("ProofSession state entry keyed by its own TypeId")
        })
    }
}

/// Deep visitation: each entry's monomorphized visitor (captured at
/// insertion) sees through the `Box<dyn Any>`, so per-stage flamegraphs
/// attribute the parked kernel tables — the dominant retained memory —
/// keyed by their type names.
#[cfg(feature = "allocative")]
impl Allocative for ProofSession {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        for carry in self.state.values() {
            (carry.visit)(carry.value.as_ref(), &mut visitor);
        }
        visitor.exit();
    }
}

#[cfg(test)]
mod kernel_slots_derive_tests {
    use jolt_field::Fr;

    use super::*;

    struct StubPrepare;

    impl PrepareKernel<Fr, SpartanShift<Fr>> for StubPrepare {
        fn prepare(
            &self,
            _session: &mut ProofSession,
            _witness: &dyn JoltWitnessPlane<Fr>,
            _inputs: ProverInputs<'_, Fr, SpartanShift<Fr>>,
        ) -> Result<Box<dyn SumcheckKernel<Fr, Relation = SpartanShift<Fr>>>, KernelError<Fr>>
        {
            Err(KernelError::Unsupported {
                reason: "stub slot for the KernelSlots derive test",
            })
        }
    }

    // Compiling proves the derive's wiring end to end: the generic bound
    // resolves (a delegating impl exists for the kernel field) and the
    // non-kernel fields were skipped (an impl emitted for them would not
    // type-check). No behavioral probe is needed: the emitted body delegates
    // to the one field of the matching slot type, and a second slot for the
    // same relation would be a conflicting-impl error, so a mis-wired
    // delegation is unrepresentable.
    #[derive(KernelSlots)]
    #[kernel_slots(crate = "crate")]
    struct ToyRegistry<F: JoltField> {
        label: String,
        shift: Box<dyn PrepareKernel<F, SpartanShift<F>>>,
        slot_count: usize,
    }

    #[test]
    fn derived_slots_resolve_by_relation_type() {
        let registry = ToyRegistry::<Fr> {
            label: "toy".to_string(),
            shift: Box::new(StubPrepare),
            slot_count: 1,
        };
        assert_eq!(registry.label, "toy");
        assert_eq!(registry.slot_count, 1);
    }
}
