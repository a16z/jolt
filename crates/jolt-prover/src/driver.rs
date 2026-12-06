//! The prover-owned generated stage driver.
//!
//! [`StageProver`] is the driver trait, implemented for each stage batch
//! struct by `impl_stage_prover!`, expanded from the batch's
//! derive-emitted member-list callback macro (`jolt-verifier`'s
//! `<snake_case_struct>_members!`), so no stage's member list, order, or
//! presence is ever restated on the prove side. One recorder-generic
//! [`prove`](StageProver::prove) runs the whole body: `begin_batch` (the
//! generated shared head) → per-member kernel `prepare` in declaration order
//! (through [`KernelSource`], the per-stage `PrepareKernel` bound collector) →
//! transfer round groups → the engine round loop → derived opening points → per-member
//! `validate_derived_tables` → typed extraction into the stage's
//! `OutputClaims` aggregate → park group and member residues (cross-batch residues
//! into the session; consumes the kernels, so it follows the borrowing
//! extraction) → [`curate_opening_values`](StageProver::curate_opening_values)
//! (default: the derive-generated canonical absorb order; curated stages
//! override at the invocation site) → shape validation → the
//! `expected_final_claim` hard self-check → `recorder.finish`. The recorder
//! is the clear/ZK seam, exactly as in `begin_batch`: no `prove_clear`/
//! `prove_zk` split exists to drift.
//!
//! See `specs/prover-stage-drivers.md`.

#[cfg(feature = "allocative")]
use allocative::{Allocative, FlameGraphBuilder};
use jolt_claims::SymbolicSumcheck;
use jolt_field::JoltField;
#[cfg(feature = "allocative")]
use jolt_kernels::ProofSession;
use jolt_kernels::{
    KernelContext, PrepareKernel, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
    SumcheckKernelError, WitnessPlane,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    ProveRounds, RecordedSumcheck, RoundGroupMember, RoundScheduler, SumcheckError,
    SumcheckRecorder,
};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::VerifierError;

use crate::ProverError;

/// The generated per-stage driver: implemented for each batch struct by
/// `impl_stage_prover!`, never by hand. The associated types are the
/// derive-generated aggregate projections of the batch declaration;
/// [`Kernels`](Self::Kernels) is the typed kernel bundle — one boxed
/// [`SumcheckKernel`] per member, `Option`-wrapped for a conditional member,
/// in declaration order — that [`KernelSource::prepare_members`] mints.
/// A batch using Jolt's existing ID namespace can supply a custom witness
/// plane and proof state through [`Self::prove_with_context`].
pub trait StageProver<F: JoltField>: Sized {
    type InputClaims;
    type InputPoints;
    type Challenges;
    type OutputClaims;
    type OutputPoints;
    type Kernels;

    /// Prove this stage's batch on `transcript`, recorder-generically: the
    /// recorder type decides clear vs. committed recording, never a runtime
    /// flag. Returns the [`Proved`] carrier (recorded proof, typed output
    /// claims, derived points, hard-checked final claim).
    #[expect(
        clippy::too_many_arguments,
        reason = "the driver's fixed protocol signature: upstream carriers in, recorded proof out"
    )]
    fn prove<B, Rec, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: Rec,
        transcript: &mut T,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        B: ?Sized,
        for<'a> KernelContext<'a, F, B>: KernelSource<F, Self>,
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript;

    /// Prove with a custom witness plane and proof state in Jolt's existing
    /// ID namespace. The generated driver requires the state to be `'static`
    /// and, when `jolt-prover` enables `allocative`, to implement `Allocative`.
    #[expect(clippy::too_many_arguments, reason = "same stage inputs as prove")]
    fn prove_with_context<B, Rec, T, P, S>(
        &self,
        kernels: &mut KernelContext<'_, F, B, P, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: Rec,
        transcript: &mut T,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        B: ?Sized,
        P: WitnessPlane<F>,
        Self: StageDriver<F, P, S>,
        for<'a> KernelContext<'a, F, B, P, S>:
            KernelSource<F, Self, <Self as StageDriver<F, P, S>>::Prepared>,
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript,
    {
        StageDriver::prove_batch(
            self,
            kernels,
            scheduler,
            inputs,
            input_points,
            challenges,
            recorder,
            transcript,
        )
    }

    /// The stage's absorbed opening scalars, in the stage's curated order
    /// (stage 6b's runtime point dedup reorders the returned values). The
    /// default emitted by `impl_stage_prover!` returns the derive-generated
    /// canonical order (`opening_values`); curated stages supply an override
    /// block at the macro invocation site.
    fn curate_opening_values(
        &self,
        claims: &Self::OutputClaims,
        points: &Self::OutputPoints,
    ) -> Result<Vec<F>, ProverError<F>>;
}

/// Collects the preparation slots for a stage. Each generated driver requires
/// its members' slots and prepares them in declaration order. A conditional
/// member is prepared only when its relation and all of its inputs are present.
pub trait KernelSource<F: JoltField, S: StageProver<F>, K = <S as StageProver<F>>::Kernels> {
    fn prepare_members(
        &mut self,
        batch: &S,
        inputs: &S::InputClaims,
        input_points: &S::InputPoints,
        challenges: &S::Challenges,
    ) -> Result<K, ProverError<F>>;
}

/// The state bound for retiring boxed kernels and, when enabled, heap snapshots.
#[doc(hidden)]
#[cfg(feature = "allocative")]
pub trait DriverState: Allocative + 'static {}
#[cfg(feature = "allocative")]
impl<T: Allocative + 'static> DriverState for T {}
#[doc(hidden)]
#[cfg(not(feature = "allocative"))]
pub trait DriverState: 'static {}
#[cfg(not(feature = "allocative"))]
impl<T: 'static> DriverState for T {}

/// The plane- and state-generic implementation of a generated stage.
#[doc(hidden)]
pub trait StageDriver<F: JoltField, P: WitnessPlane<F>, S>: StageProver<F> {
    type Prepared;

    #[expect(clippy::too_many_arguments, reason = "same stage inputs as prove")]
    fn prove_batch<B, Rec, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B, P, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: Rec,
        transcript: &mut T,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        B: ?Sized,
        for<'a> KernelContext<'a, F, B, P, S>: KernelSource<F, Self, Self::Prepared>,
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript;
}

/// The kernel slots required by a generated stage.
#[doc(hidden)]
pub trait PrepareStage<F: JoltField, B: ?Sized, P: WitnessPlane<F>, S>:
    StageDriver<F, P, S>
{
    fn prepare_stage(
        &self,
        kernels: &mut KernelContext<'_, F, B, P, S>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
    ) -> Result<Self::Prepared, ProverError<F>>;
}

impl<F, B, P, S, Batch> KernelSource<F, Batch, Batch::Prepared> for KernelContext<'_, F, B, P, S>
where
    F: JoltField,
    B: ?Sized,
    P: WitnessPlane<F>,
    Batch: PrepareStage<F, B, P, S>,
{
    fn prepare_members(
        &mut self,
        batch: &Batch,
        inputs: &Batch::InputClaims,
        input_points: &Batch::InputPoints,
        challenges: &Batch::Challenges,
    ) -> Result<Batch::Prepared, ProverError<F>> {
        batch.prepare_stage(self, inputs, input_points, challenges)
    }
}

/// A proved stage batch, as assembled by the generated
/// [`prove`](StageProver::prove): the recorded wire proof (plus retained
/// witness for a committed recorder), the typed output claims and derived
/// opening points, and the batch's final running claim (already hard-checked
/// against the generated `expected_final_claim`).
pub struct Proved<F: JoltField, S: StageProver<F>, P> {
    pub recorded: RecordedSumcheck<F, P>,
    pub output_claims: S::OutputClaims,
    pub output_points: S::OutputPoints,
    pub final_claim: F,
}

/// Delegates [`ProveRounds`] to a boxed kernel with caller-supplied tracing
/// spans. Each round computation or acknowledgement enters a span from
/// [`Self::round_span`]. Each terminal bind or acknowledgement enters a span
/// from [`Self::finish_span`].
pub struct SpannedRounds<K, SR, SF> {
    /// The wrapped kernel, available for operations such as claim extraction.
    pub inner: K,
    /// Creates the span for a round callback.
    pub round_span: SR,
    /// Creates the span for a terminal callback.
    pub finish_span: SF,
}

impl<F, K, SR, SF> ProveRounds<F> for SpannedRounds<Box<K>, SR, SF>
where
    F: JoltField,
    K: ProveRounds<F> + ?Sized,
    SR: Fn() -> tracing::Span,
    SF: Fn() -> tracing::Span,
{
    fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let _guard = (self.round_span)().entered();
        self.inner.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        let _guard = (self.finish_span)().entered();
        self.inner.finish_rounds(bind)
    }

    fn round_group(&self) -> Option<RoundGroupMember> {
        self.inner.round_group()
    }

    fn accept_group_round(
        &mut self,
        bind: Option<F>,
        round: usize,
    ) -> Result<(), SumcheckError<F>> {
        let _guard = (self.round_span)().entered();
        self.inner.accept_group_round(bind, round)
    }

    fn accept_group_finish(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        let _guard = (self.finish_span)().entered();
        self.inner.accept_group_finish(bind)
    }
}

/// Capture the proof session, member kernels, and group owners before binding
/// the first challenge. End-of-stage snapshots see only the retained residues.
#[cfg(feature = "allocative")]
pub fn mid_stage_flamegraph(
    label: &str,
    session: &ProofSession,
    visit_members: impl FnOnce(&mut FlameGraphBuilder),
) {
    __mid_stage_flamegraph_state(label, session, visit_members);
}

/// Capture the state, member kernels, and group owners of a generated driver.
#[cfg(feature = "allocative")]
#[doc(hidden)]
pub fn __mid_stage_flamegraph_state<S: DriverState>(
    label: &str,
    session: &S,
    visit_members: impl FnOnce(&mut FlameGraphBuilder),
) {
    jolt_profiling::capture_heap_snapshot(label, |snapshot| {
        snapshot.visit_root(session);
        visit_members(snapshot);
    });
}

/// Mint one required member's kernel through the source's [`PrepareKernel`]
/// slot.
pub fn prepare_required<F, R, B>(
    kernels: &mut KernelContext<'_, F, B>,
    relation: &R,
    claims: &SumcheckInputClaims<F, R>,
    points: &SumcheckInputPoints<F, R>,
    challenges: &ConcreteSumcheckChallenges<F, R>,
) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, ProverError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    B: PrepareKernel<F, R> + ?Sized,
{
    prepare_required_with_context(kernels, relation, claims, points, challenges)
}

#[doc(hidden)]
pub fn prepare_required_with_context<F, R, B, P, S>(
    kernels: &mut KernelContext<'_, F, B, P, S>,
    relation: &R,
    claims: &SumcheckInputClaims<F, R>,
    points: &SumcheckInputPoints<F, R>,
    challenges: &ConcreteSumcheckChallenges<F, R>,
) -> Result<Box<dyn SumcheckKernel<F, S, Relation = R>>, ProverError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    P: WitnessPlane<F>,
    B: PrepareKernelWithPlane<F, R, P, S> + ?Sized,
{
    Ok(kernels.prepare(ProverInputs {
        relation,
        claims,
        points,
        challenges,
    })?)
}

/// Mint one `Option` member's kernel when present. Presence must agree across
/// the relation and every cell: a present instance missing an input, point,
/// or challenge cell — or an absent instance with any cell populated — is a
/// wiring bug, attributed to the member's relation id; silently dropping
/// either side would desynchronize the batch.
#[expect(
    clippy::type_complexity,
    reason = "the conditional member's Option-wrapped cell and boxed-kernel types, spelled in full"
)]
pub fn prepare_optional<F, R, B>(
    kernels: &mut KernelContext<'_, F, B>,
    relation: Option<&R>,
    claims: Option<&SumcheckInputClaims<F, R>>,
    points: Option<&SumcheckInputPoints<F, R>>,
    challenges: Option<&ConcreteSumcheckChallenges<F, R>>,
) -> Result<Option<Box<dyn SumcheckKernel<F, Relation = R>>>, ProverError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    B: PrepareKernel<F, R> + ?Sized,
{
    prepare_optional_with_context(kernels, relation, claims, points, challenges)
}

#[doc(hidden)]
#[expect(
    clippy::type_complexity,
    reason = "the optional boxed member is typed by relation and state"
)]
pub fn prepare_optional_with_context<F, R, B, P, S>(
    kernels: &mut KernelContext<'_, F, B, P, S>,
    relation: Option<&R>,
    claims: Option<&SumcheckInputClaims<F, R>>,
    points: Option<&SumcheckInputPoints<F, R>>,
    challenges: Option<&ConcreteSumcheckChallenges<F, R>>,
) -> Result<Option<Box<dyn SumcheckKernel<F, S, Relation = R>>>, ProverError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    P: WitnessPlane<F>,
    B: PrepareKernelWithPlane<F, R, P, S> + ?Sized,
{
    match (relation, claims, points, challenges) {
        (Some(relation), Some(claims), Some(points), Some(challenges)) => Ok(Some(
            prepare_required_with_context(kernels, relation, claims, points, challenges)?,
        )),
        (None, None, None, None) => Ok(None),
        (Some(relation), _, _, _) => Err(VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", relation.id()),
            reason: "present instance is missing an input, point, or challenge cell for prepare"
                .to_string(),
        }
        .into()),
        (None, _, _, _) => Err(VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", R::Symbolic::id()),
            reason: "absent instance has a populated input, point, or challenge cell for prepare"
                .to_string(),
        }
        .into()),
    }
}

/// Cross-check one `Option` member's hand-materialized derived tables when
/// every cell is present (the presence invariants were enforced at prepare).
pub fn validate_optional_tables<F, R>(
    kernel: Option<&dyn SumcheckKernel<F, Relation = R>>,
    relation: Option<&R>,
    input_points: Option<&SumcheckInputPoints<F, R>>,
    output_points: Option<&SumcheckOutputPoints<F, R>>,
    challenges: Option<&ConcreteSumcheckChallenges<F, R>>,
) -> Result<(), SumcheckKernelError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    validate_optional_tables_with_state(kernel, relation, input_points, output_points, challenges)
}

#[doc(hidden)]
pub fn validate_optional_tables_with_state<F, R, S>(
    kernel: Option<&dyn SumcheckKernel<F, S, Relation = R>>,
    relation: Option<&R>,
    input_points: Option<&SumcheckInputPoints<F, R>>,
    output_points: Option<&SumcheckOutputPoints<F, R>>,
    challenges: Option<&ConcreteSumcheckChallenges<F, R>>,
) -> Result<(), SumcheckKernelError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    if let (
        Some(kernel),
        Some(relation),
        Some(input_points),
        Some(output_points),
        Some(challenges),
    ) = (kernel, relation, input_points, output_points, challenges)
    {
        kernel.validate_derived_tables(relation, input_points, output_points, challenges)?;
    }
    Ok(())
}

/// Extract one `Option` member's typed output claims when present. The
/// member's consumed claims ride along for the kernel's dual-role resolution;
/// presence agreement between kernel and cells was enforced at prepare, so a
/// present kernel with an absent input cell is a driver bug.
pub fn extract_optional<F, R>(
    kernel: Option<&mut (dyn SumcheckKernel<F, Relation = R> + '_)>,
    inputs: Option<&SumcheckInputClaims<F, R>>,
) -> Result<Option<SumcheckOutputClaims<F, R>>, SumcheckKernelError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    extract_optional_with_state(kernel, inputs)
}

#[doc(hidden)]
pub fn extract_optional_with_state<F, R, S>(
    kernel: Option<&mut (dyn SumcheckKernel<F, S, Relation = R> + '_)>,
    inputs: Option<&SumcheckInputClaims<F, R>>,
) -> Result<Option<SumcheckOutputClaims<F, R>>, SumcheckKernelError<F>>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
{
    match (kernel, inputs) {
        (Some(kernel), Some(inputs)) => kernel.output_claims(inputs).map(Some),
        (None, _) => Ok(None),
        (Some(_), None) => Err(SumcheckKernelError::InvariantViolation {
            reason: "present kernel has no input-claims cell at extraction",
        }),
    }
}

/// One member slot of the generated driver body, dispatched on the member's
/// presence: the kernel-bundle tuple element type, the prepare expression,
/// the group transfer, the labeled round entry, the derived-table cross-check,
/// and the typed extraction.
#[doc(hidden)]
#[macro_export]
macro_rules! __stage_member {
    (kernel_ty required $relation:ident, $state:ty) => {
        ::std::boxed::Box<dyn $crate::__private::SumcheckKernel<__JoltField, $state, Relation = $relation<__JoltField>>>
    };
    (kernel_ty optional $relation:ident, $state:ty) => {
        ::core::option::Option<
            ::std::boxed::Box<dyn $crate::__private::SumcheckKernel<__JoltField, $state, Relation = $relation<__JoltField>>>,
        >
    };
    (prepare required $member:ident, $relation:ident, $source:expr, $batch:expr, $inputs:expr, $points:expr, $challenges:expr) => {
        $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::prepare")).in_scope(|| {
            $crate::driver::prepare_required_with_context::<__JoltField, $relation<__JoltField>, _, _, _>(
                $source,
                &$batch.$member,
                &$inputs.$member,
                &$points.$member,
                &$challenges.$member,
            )
        })?
    };
    (prepare optional $member:ident, $relation:ident, $source:expr, $batch:expr, $inputs:expr, $points:expr, $challenges:expr) => {
        $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::prepare")).in_scope(|| {
            $crate::driver::prepare_optional_with_context::<__JoltField, $relation<__JoltField>, _, _, _>(
                $source,
                $batch.$member.as_ref(),
                $inputs.$member.as_ref(),
                $points.$member.as_ref(),
                $challenges.$member.as_ref(),
            )
        })?
    };
    (take required $member:ident, $context:expr, $groups:ident) => {
        if let ::core::option::Option::Some(__group) = $context.take_round_group(&mut *$member)? {
            $groups.push(__group);
        }
    };
    (take optional $member:ident, $context:expr, $groups:ident) => {
        if let ::core::option::Option::Some(__kernel) = $member.as_mut() {
            if let ::core::option::Option::Some(__group) =
                $context.take_round_group(&mut **__kernel)?
            {
                $groups.push(__group);
            }
        }
    };
    (round_slot required $member:ident, $relation:ident) => {
        ::core::option::Option::Some($crate::__private::RoundMember {
            rounds: &mut *$member as &mut dyn $crate::__private::ProveRounds<__JoltField>,
            labels: $crate::__stage_member!(labels $relation),
        })
    };
    (round_slot optional $member:ident, $relation:ident) => {
        $member.as_mut().map(|__kernel| $crate::__private::RoundMember {
            rounds: &mut **__kernel as &mut dyn $crate::__private::ProveRounds<__JoltField>,
            labels: $crate::__stage_member!(labels $relation),
        })
    };
    (labels $relation:ident) => {
        $crate::__private::RoundLabels {
            prove: || $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::prove_round")),
            finish: || $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::finish_rounds")),
        }
    };
    (validate required $member:ident, $relation:ident, $self:expr, $input_points:expr, $output_points:expr, $challenges:expr) => {
        $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::validate_derived_tables"))
            .in_scope(|| {
                $member.validate_derived_tables(
                    &$self.$member,
                    &$input_points.$member,
                    &$output_points.$member,
                    &$challenges.$member,
                )
            })?;
    };
    (validate optional $member:ident, $relation:ident, $self:expr, $input_points:expr, $output_points:expr, $challenges:expr) => {
        $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::validate_derived_tables"))
            .in_scope(|| {
                $crate::driver::validate_optional_tables_with_state(
                    $member.as_deref(),
                    $self.$member.as_ref(),
                    $input_points.$member.as_ref(),
                    $output_points.$member.as_ref(),
                    $challenges.$member.as_ref(),
                )
            })?;
    };
    (extract required $member:ident, $relation:ident, $inputs:expr) => {{
        let __span = $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::output_claims"));
        __span.in_scope(|| $member.output_claims(&$inputs.$member))?
    }};
    (extract optional $member:ident, $relation:ident, $inputs:expr) => {{
        let __span = $crate::__private::tracing::info_span!(concat!(stringify!($relation), "::output_claims"));
        __span.in_scope(|| {
            $crate::driver::extract_optional_with_state($member.as_deref_mut(), $inputs.$member.as_ref())
        })?
    }};
    (park required $member:ident, $context:expr) => {
        $context.park_residue($member);
    };
    (park optional $member:ident, $context:expr) => {
        if let ::core::option::Option::Some(__kernel) = $member {
            $context.park_residue(__kernel);
        }
    };
}

/// Apply the prover crate's heap instrumentation in generated drivers.
#[cfg(feature = "allocative")]
#[doc(hidden)]
#[macro_export]
macro_rules! __stage_flame {
    ($label:expr, $session:expr, $groups:expr, [$($presence:ident $member:ident),+]) => {
        $crate::driver::__mid_stage_flamegraph_state($label, $session, |__fg| {
            $($crate::__stage_flame!(visit $presence $member, __fg);)+
            for __group in $groups {
                __fg.visit_root(&**__group);
            }
        });
    };
    (visit required $member:ident, $fg:ident) => {
        $fg.visit_root(&*$member);
    };
    (visit optional $member:ident, $fg:ident) => {
        if let ::core::option::Option::Some(__kernel) = $member.as_deref() {
            $fg.visit_root(__kernel);
        }
    };
}

#[cfg(not(feature = "allocative"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __stage_flame {
    ($($tokens:tt)*) => {};
}

/// The output-shape leg of the generated driver, keyed by the derive-emitted
/// flag: `checked` runs the generated `validate_output_claims`; `unchecked`
/// (a `no_output_shape` stage, whose wire shape is runtime-curated) has no
/// validator to run.
#[doc(hidden)]
#[macro_export]
macro_rules! __stage_shape_check {
    (checked, $self:expr, $claims:expr) => {
        $self.validate_output_claims(&$claims)?;
    };
    (unchecked, $self:expr, $claims:expr) => {};
}

/// Generate a stage's [`StageProver`] implementation and kernel preparation
/// from its derive-generated member list. Use a batch type defined in your
/// crate and invoke its member-list macro with `impl_stage_prover` as the
/// callback.
///
/// Declare each member as `MyRelation<F>` or `Option<MyRelation<F>>`, with
/// the relation type in scope as a bare name. Import a qualified relation
/// type before using it in the declaration. The batch, relation, and generated
/// aggregate names must resolve at the callback invocation. The expansion
/// reserves type parameter names beginning with `__Jolt`.
///
/// The separate `SumcheckBatch` derive uses `jolt-verifier`, `jolt-field`,
/// `jolt-sumcheck`, `jolt-transcript`, and `serde` in your crate. It also
/// uses `allocative` when your crate enables that feature.
///
/// A batch with custom opening order can pass
/// `curate = |batch, claims, points| { /* return the scalar list */ },`
/// after the callback name. The returned scalars must match the values and
/// order that the stage verifier absorbs. The driver passes the scalars to
/// `recorder.finish` as returned. The shape and final-claim checks can both
/// pass with an incorrect scalar order.
///
/// Use one shared helper on both sides. For example, the stage 6b driver in
/// `crates/jolt-prover/src/stages/drivers.rs` and `append_opening_claims` in
/// `crates/jolt-verifier/src/stages/stage6b/verify.rs` both call
/// [`stage6b_opening_values`](jolt_verifier::stages::stage6b::stage6b_opening_values).
///
/// ```no_run
/// use jolt_field::JoltField;
/// use jolt_prover::impl_stage_prover;
/// use jolt_verifier::stages::relations::SumcheckBatch;
/// use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
///
/// #[derive(SumcheckBatch)]
/// struct MySumchecks<F: JoltField> {
///     ram_raf: RamRafEvaluation<F>,
/// }
///
/// my_sumchecks_members!(impl_stage_prover);
/// # fn main() {}
/// ```
#[macro_export]
macro_rules! impl_stage_prover {
    // Uncurated stage: default to the derive-generated canonical absorb order.
    // The batch receiver is an explicit closure parameter (not `self`) because
    // macro hygiene separates a `self` written in this arm from the `&self`
    // the main arm's method signature introduces.
    (batch = $($rest:tt)*) => {
        $crate::impl_stage_prover! {
            curate = |__batch, __claims, __points| {
                ::core::result::Result::Ok(__batch.opening_values(__claims))
            },
            batch = $($rest)*
        }
    };
    (
        curate = |$curate_batch:ident, $curate_claims:ident, $curate_points:ident| $curate_body:block,
        batch = $batch:ident,
        label = $label:literal,
        aggregates = {
            input_claims = $input_claims:ident,
            input_points = $input_points:ident,
            output_claims = $output_claims:ident,
            output_points = $output_points:ident,
            challenges = $challenges_ty:ident,
        },
        shape = $shape:ident,
        members = [
            $({ name: $member:ident, relation: $relation:ident, presence: $presence:ident },)+
        ]
    ) => {
        impl<__JoltField: $crate::__private::JoltField> $crate::driver::StageProver<__JoltField> for $batch<__JoltField> {
            type InputClaims = $input_claims<__JoltField>;
            type InputPoints = $input_points<__JoltField>;
            type Challenges = $challenges_ty<__JoltField>;
            type OutputClaims = $output_claims<__JoltField>;
            type OutputPoints = $output_points<__JoltField>;
            type Kernels = ( $($crate::__stage_member!(kernel_ty $presence $relation, $crate::__private::ProofSession),)+ );

            fn prove<__JoltBackend, __JoltRecorder, __JoltTranscript>(
                &self,
                kernels: &mut $crate::__private::KernelContext<'_, __JoltField, __JoltBackend>,
                scheduler: &mut dyn $crate::__private::RoundScheduler<__JoltField>,
                inputs: &Self::InputClaims,
                input_points: &Self::InputPoints,
                challenges: &Self::Challenges,
                recorder: __JoltRecorder,
                transcript: &mut __JoltTranscript,
            ) -> ::core::result::Result<
                $crate::driver::Proved<__JoltField, Self, __JoltRecorder::Proof>,
                $crate::ProverError<__JoltField>,
            >
            where
                __JoltBackend: ?Sized,
                for<'a> $crate::__private::KernelContext<'a, __JoltField, __JoltBackend>: $crate::driver::KernelSource<__JoltField, Self>,
                __JoltRecorder: $crate::__private::SumcheckRecorder<__JoltField>,
                __JoltTranscript: $crate::__private::FieldTranscript<__JoltField> + $crate::__private::ProverTranscript,
            {
                $crate::driver::StageProver::prove_with_context::<
                    __JoltBackend, __JoltRecorder, __JoltTranscript,
                    $crate::__private::JoltPlane, $crate::__private::ProofSession,
                >(
                    self, kernels, scheduler, inputs, input_points, challenges, recorder, transcript,
                )
            }

            fn curate_opening_values(
                &self,
                $curate_claims: &Self::OutputClaims,
                $curate_points: &Self::OutputPoints,
            ) -> ::core::result::Result<::std::vec::Vec<__JoltField>, $crate::ProverError<__JoltField>> {
                let $curate_batch = self;
                let _ = ($curate_batch, $curate_points);
                $curate_body
            }


        }

        impl<__JoltField, __JoltPlane, __JoltState> $crate::driver::StageDriver<__JoltField, __JoltPlane, __JoltState> for $batch<__JoltField>
        where
            __JoltField: $crate::__private::JoltField,
            __JoltPlane: $crate::__private::WitnessPlane<__JoltField>,
            __JoltState: $crate::driver::DriverState,
        {
            type Prepared = ( $($crate::__stage_member!(kernel_ty $presence $relation, __JoltState),)+ );

            fn prove_batch<__JoltBackend, __JoltRecorder, __JoltTranscript>(
                &self,
                kernels: &mut $crate::__private::KernelContext<'_, __JoltField, __JoltBackend, __JoltPlane, __JoltState>,
                scheduler: &mut dyn $crate::__private::RoundScheduler<__JoltField>,
                inputs: &Self::InputClaims,
                input_points: &Self::InputPoints,
                challenges: &Self::Challenges,
                mut recorder: __JoltRecorder,
                transcript: &mut __JoltTranscript,
            ) -> ::core::result::Result<
                $crate::driver::Proved<__JoltField, Self, __JoltRecorder::Proof>,
                $crate::ProverError<__JoltField>,
            >
            where
                __JoltBackend: ?Sized,
                for<'a> $crate::__private::KernelContext<'a, __JoltField, __JoltBackend, __JoltPlane, __JoltState>: $crate::driver::KernelSource<__JoltField, Self, Self::Prepared>,
                __JoltRecorder: $crate::__private::SumcheckRecorder<__JoltField>,
                __JoltTranscript: $crate::__private::FieldTranscript<__JoltField> + $crate::__private::ProverTranscript,
            {
                let __stage_span =
                    $crate::__private::tracing::info_span!(concat!($label, "::prove")).entered();
                let (__batch, __coefficients) =
                    self.begin_batch(inputs, challenges, &mut recorder, transcript)?;

                let ($(mut $member,)+) = $crate::driver::KernelSource::prepare_members(
                    kernels,
                    self,
                    inputs,
                    input_points,
                    challenges,
                )?;
                let mut __groups: ::std::vec::Vec<$crate::__private::BoxedSumcheckGroup<__JoltField, __JoltState>> =
                    ::std::vec::Vec::new();
                $($crate::__stage_member!(take $presence $member, kernels, __groups);)+

                $crate::__stage_flame!(
                    concat!($label, "_prepared"),
                    kernels.session(),
                    &__groups,
                    [$($presence $member),+]
                );

                let __proved = {
                    let mut __members: ::std::vec::Vec<$crate::__private::RoundMember<'_, __JoltField>> =
                        [$($crate::__stage_member!(round_slot $presence $member, $relation),)+]
                            .into_iter()
                            .flatten()
                            .collect();
                    let mut __registrations: ::std::vec::Vec<$crate::__private::RoundGroup<'_, __JoltField>> =
                        __groups
                            .iter_mut()
                            .map(|__group| $crate::__private::RoundGroup {
                                rounds: &mut **__group,
                                labels: $crate::__private::RoundLabels {
                                    prove: || $crate::__private::tracing::info_span!(concat!($label, "::group_round")),
                                    finish: || {
                                        $crate::__private::tracing::info_span!(concat!($label, "::group_finish"))
                                    },
                                },
                            })
                            .collect();
                    $crate::__private::prove_batch_with_groups(
                        &__batch,
                        &mut __members,
                        &mut __registrations,
                        scheduler,
                        &mut recorder,
                        transcript,
                    )?
                };

                let __output_points =
                    self.derive_opening_points(&__proved.challenges, input_points)?;
                $($crate::__stage_member!(
                    validate $presence $member, $relation, self, input_points, __output_points, challenges
                );)+

                let __output_claims = $output_claims {
                    $($member: $crate::__stage_member!(extract $presence $member, $relation, inputs),)+
                };
                for __group in __groups {
                    kernels.park_round_group(__group);
                }
                $($crate::__stage_member!(park $presence $member, kernels);)+

                let __opening_values =
                    $crate::driver::StageProver::curate_opening_values(
                        self, &__output_claims, &__output_points,
                    )?;
                $crate::__stage_shape_check!($shape, self, __output_claims);

                let __expected = self.expected_final_claim(
                    &__batch,
                    &__proved.challenges,
                    &__coefficients,
                    input_points,
                    &__output_claims,
                    &__output_points,
                    challenges,
                )?;
                if __expected != __proved.final_claim {
                    return ::core::result::Result::Err(
                        $crate::__private::VerifierError::StageClaimSumcheckFailed {
                            stage: $label.to_string(),
                            reason: ::std::format!(
                                "prover final claim {:?} disagrees with the expected output fold {:?}",
                                __proved.final_claim,
                                __expected,
                            ),
                        }
                        .into(),
                    );
                }

                let __recorded = recorder.finish(&__opening_values, transcript)?;
                ::core::result::Result::Ok($crate::driver::Proved {
                    recorded: __recorded,
                    output_claims: __output_claims,
                    output_points: __output_points,
                    final_claim: __proved.final_claim,
                })
            }

        }

        impl<__JoltField, __JoltBackend, __JoltPlane, __JoltState> $crate::driver::PrepareStage<__JoltField, __JoltBackend, __JoltPlane, __JoltState> for $batch<__JoltField>
        where
            __JoltField: $crate::__private::JoltField,
            __JoltPlane: $crate::__private::WitnessPlane<__JoltField>,
            __JoltState: $crate::driver::DriverState,
            __JoltBackend: ?Sized $(+ $crate::__private::PrepareKernelWithPlane<__JoltField, $relation<__JoltField>, __JoltPlane, __JoltState>)+,
        {
            fn prepare_stage(
                &self,
                kernels: &mut $crate::__private::KernelContext<'_, __JoltField, __JoltBackend, __JoltPlane, __JoltState>,
                inputs: &$input_claims<__JoltField>,
                input_points: &$input_points<__JoltField>,
                challenges: &$challenges_ty<__JoltField>,
            ) -> ::core::result::Result<
                <$batch<__JoltField> as $crate::driver::StageDriver<__JoltField, __JoltPlane, __JoltState>>::Prepared,
                $crate::ProverError<__JoltField>,
            > {
                ::core::result::Result::Ok(($(
                    $crate::__stage_member!(
                        prepare $presence $member, $relation, kernels, self,
                        inputs, input_points, challenges
                    ),
                )+))
            }
        }
    };
}

pub(crate) use crate::impl_stage_prover;

#[cfg(test)]
mod external_family;
