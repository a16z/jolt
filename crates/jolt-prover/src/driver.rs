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
use allocative::FlameGraphBuilder;
use jolt_claims::SymbolicSumcheck;
use jolt_field::JoltField;
#[cfg(feature = "allocative")]
use jolt_kernels::ProofSession;
use jolt_kernels::{
    KernelContext, PrepareKernel, ProverInputs, SumcheckKernel, SumcheckKernelError,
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

/// The per-stage kernel-source bound collector: `impl_stage_prover!` emits
/// one blanket impl per stage — over any `B` carrying `PrepareKernel<F, R>`
/// for exactly that stage's member relations — so [`StageProver::prove`]'s `B`
/// bound stays uniform while each stage demands exactly its members' slots.
/// `prepare_members` mints the typed kernel bundle in declaration order
/// (`Option` members gated on presence, mismatched presence attributed to the
/// member's relation id).
pub trait KernelSource<F: JoltField, S: StageProver<F>> {
    fn prepare_members(
        &mut self,
        batch: &S,
        inputs: &S::InputClaims,
        input_points: &S::InputPoints,
        challenges: &S::Challenges,
    ) -> Result<S::Kernels, ProverError<F>>;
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

/// Instrumentation-only [`ProveRounds`] shim: the generated driver wraps
/// each member's kernel so every `prove_round` call runs inside a fresh
/// tracing span named `<Relation>::prove_round` and the terminal
/// `finish_rounds` call inside `<Relation>::finish_rounds`, attributing the
/// engine's batched round-loop time per member in a Perfetto timeline
/// (`finish_rounds` nests directly under `prove_batch` rather than a
/// `sumcheck_round`, so the distinct label keeps the per-label buckets
/// self-describing). The delegation is transparent — zero behavior change;
/// the driver reaches the kernel itself through [`inner`](Self::inner) for
/// extraction and parking.
pub struct SpannedRounds<K, SR, SF> {
    pub inner: K,
    pub round_span: SR,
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
    match (relation, claims, points, challenges) {
        (Some(relation), Some(claims), Some(points), Some(challenges)) => Ok(Some(
            prepare_required(kernels, relation, claims, points, challenges)?,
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
macro_rules! __stage_member {
    (kernel_ty required $relation:ident) => {
        ::std::boxed::Box<dyn ::jolt_kernels::SumcheckKernel<F, Relation = $relation<F>>>
    };
    (kernel_ty optional $relation:ident) => {
        ::core::option::Option<
            ::std::boxed::Box<dyn ::jolt_kernels::SumcheckKernel<F, Relation = $relation<F>>>,
        >
    };
    (prepare required $member:ident, $relation:ident, $source:expr, $batch:expr, $inputs:expr, $points:expr, $challenges:expr) => {
        ::tracing::info_span!(concat!(stringify!($relation), "::prepare")).in_scope(|| {
            $crate::driver::prepare_required::<F, $relation<F>, _>(
                $source,
                &$batch.$member,
                &$inputs.$member,
                &$points.$member,
                &$challenges.$member,
            )
        })?
    };
    (prepare optional $member:ident, $relation:ident, $source:expr, $batch:expr, $inputs:expr, $points:expr, $challenges:expr) => {
        ::tracing::info_span!(concat!(stringify!($relation), "::prepare")).in_scope(|| {
            $crate::driver::prepare_optional::<F, $relation<F>, _>(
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
        ::core::option::Option::Some(::jolt_sumcheck::RoundMember {
            rounds: &mut *$member as &mut dyn ::jolt_sumcheck::ProveRounds<F>,
            labels: $crate::driver::__stage_member!(labels $relation),
        })
    };
    (round_slot optional $member:ident, $relation:ident) => {
        $member.as_mut().map(|__kernel| ::jolt_sumcheck::RoundMember {
            rounds: &mut **__kernel as &mut dyn ::jolt_sumcheck::ProveRounds<F>,
            labels: $crate::driver::__stage_member!(labels $relation),
        })
    };
    (labels $relation:ident) => {
        ::jolt_sumcheck::RoundLabels {
            prove: || ::tracing::info_span!(concat!(stringify!($relation), "::prove_round")),
            finish: || ::tracing::info_span!(concat!(stringify!($relation), "::finish_rounds")),
        }
    };
    (validate required $member:ident, $relation:ident, $self:expr, $input_points:expr, $output_points:expr, $challenges:expr) => {
        ::tracing::info_span!(concat!(stringify!($relation), "::validate_derived_tables"))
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
        ::tracing::info_span!(concat!(stringify!($relation), "::validate_derived_tables"))
            .in_scope(|| {
                $crate::driver::validate_optional_tables(
                    $member.as_deref(),
                    $self.$member.as_ref(),
                    $input_points.$member.as_ref(),
                    $output_points.$member.as_ref(),
                    $challenges.$member.as_ref(),
                )
            })?;
    };
    (extract required $member:ident, $relation:ident, $inputs:expr) => {{
        let __span = ::tracing::info_span!(concat!(stringify!($relation), "::output_claims"));
        __span.in_scope(|| $member.output_claims(&$inputs.$member))?
    }};
    (extract optional $member:ident, $relation:ident, $inputs:expr) => {{
        let __span = ::tracing::info_span!(concat!(stringify!($relation), "::output_claims"));
        __span.in_scope(|| {
            $crate::driver::extract_optional($member.as_deref_mut(), $inputs.$member.as_ref())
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
macro_rules! __stage_flame {
    ($label:expr, $session:expr, $groups:expr, [$($presence:ident $member:ident),+]) => {
        $crate::driver::mid_stage_flamegraph($label, $session, |__fg| {
            $($crate::driver::__stage_flame!(visit $presence $member, __fg);)+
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
macro_rules! __stage_flame {
    ($($tokens:tt)*) => {};
}

/// The output-shape leg of the generated driver, keyed by the derive-emitted
/// flag: `checked` runs the generated `validate_output_claims`; `unchecked`
/// (a `no_output_shape` stage, whose wire shape is runtime-curated) has no
/// validator to run.
macro_rules! __stage_shape_check {
    (checked, $self:expr, $claims:expr) => {
        $self.validate_output_claims(&$claims)?;
    };
    (unchecked, $self:expr, $claims:expr) => {};
}

/// Expand one stage's [`StageProver`] and [`KernelSource`] impls from its
/// derive-emitted member-list macro. Invoke as the member-list macro's
/// callback, at a site where the batch's relation and aggregate names
/// resolve:
///
/// ```ignore
/// jolt_verifier::stage3_sumchecks_members!(impl_stage_prover);
/// // a curated stage passes its absorb-order override ahead of the list
/// // (the first closure parameter binds the batch, i.e. `&self`):
/// jolt_verifier::stage6b_sumchecks_members!(impl_stage_prover curate = |batch, claims, points| { .. },);
/// ```
macro_rules! impl_stage_prover {
    // Uncurated stage: default to the derive-generated canonical absorb order.
    // The batch receiver is an explicit closure parameter (not `self`) because
    // macro hygiene separates a `self` written in this arm from the `&self`
    // the main arm's method signature introduces.
    (batch = $($rest:tt)*) => {
        $crate::driver::impl_stage_prover! {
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
        impl<F: ::jolt_field::JoltField> $crate::driver::StageProver<F> for $batch<F> {
            type InputClaims = $input_claims<F>;
            type InputPoints = $input_points<F>;
            type Challenges = $challenges_ty<F>;
            type OutputClaims = $output_claims<F>;
            type OutputPoints = $output_points<F>;
            type Kernels = ( $($crate::driver::__stage_member!(kernel_ty $presence $relation),)+ );

            fn prove<B, Rec, T>(
                &self,
                kernels: &mut ::jolt_kernels::KernelContext<'_, F, B>,
                scheduler: &mut dyn ::jolt_sumcheck::RoundScheduler<F>,
                inputs: &Self::InputClaims,
                input_points: &Self::InputPoints,
                challenges: &Self::Challenges,
                mut recorder: Rec,
                transcript: &mut T,
            ) -> ::core::result::Result<
                $crate::driver::Proved<F, Self, Rec::Proof>,
                $crate::ProverError<F>,
            >
            where
                B: ?Sized,
                for<'a> ::jolt_kernels::KernelContext<'a, F, B>: $crate::driver::KernelSource<F, Self>,
                Rec: ::jolt_sumcheck::SumcheckRecorder<F>,
                T: ::jolt_transcript::FieldTranscript<F> + ::jolt_transcript::ProverTranscript,
            {
                let __stage_span =
                    ::tracing::info_span!(concat!($label, "::prove")).entered();
                let (__batch, __coefficients) =
                    self.begin_batch(inputs, challenges, &mut recorder, transcript)?;

                let ($(mut $member,)+) = $crate::driver::KernelSource::prepare_members(
                    kernels,
                    self,
                    inputs,
                    input_points,
                    challenges,
                )?;
                let mut __groups: ::std::vec::Vec<::jolt_kernels::BoxedSumcheckGroup<F>> =
                    ::std::vec::Vec::new();
                $($crate::driver::__stage_member!(take $presence $member, kernels, __groups);)+

                $crate::driver::__stage_flame!(
                    concat!($label, "_prepared"),
                    kernels.session(),
                    &__groups,
                    [$($presence $member),+]
                );

                let __proved = {
                    let mut __members: ::std::vec::Vec<::jolt_sumcheck::RoundMember<'_, F>> =
                        [$($crate::driver::__stage_member!(round_slot $presence $member, $relation),)+]
                            .into_iter()
                            .flatten()
                            .collect();
                    let mut __registrations: ::std::vec::Vec<::jolt_sumcheck::RoundGroup<'_, F>> =
                        __groups
                            .iter_mut()
                            .map(|__group| ::jolt_sumcheck::RoundGroup {
                                rounds: &mut **__group,
                                labels: ::jolt_sumcheck::RoundLabels {
                                    prove: || ::tracing::info_span!(concat!($label, "::group_round")),
                                    finish: || {
                                        ::tracing::info_span!(concat!($label, "::group_finish"))
                                    },
                                },
                            })
                            .collect();
                    ::jolt_sumcheck::prove_batch_with_groups(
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
                $($crate::driver::__stage_member!(
                    validate $presence $member, $relation, self, input_points, __output_points, challenges
                );)+

                let __output_claims = $output_claims {
                    $($member: $crate::driver::__stage_member!(extract $presence $member, $relation, inputs),)+
                };
                for __group in __groups {
                    kernels.park_round_group(__group);
                }
                $($crate::driver::__stage_member!(park $presence $member, kernels);)+

                let __opening_values =
                    self.curate_opening_values(&__output_claims, &__output_points)?;
                $crate::driver::__stage_shape_check!($shape, self, __output_claims);

                let __expected = self.expected_final_claim(
                    &__coefficients,
                    input_points,
                    &__output_claims,
                    &__output_points,
                    challenges,
                )?;
                if __expected != __proved.final_claim {
                    return ::core::result::Result::Err(
                        ::jolt_verifier::VerifierError::StageClaimSumcheckFailed {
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

            fn curate_opening_values(
                &self,
                $curate_claims: &Self::OutputClaims,
                $curate_points: &Self::OutputPoints,
            ) -> ::core::result::Result<::std::vec::Vec<F>, $crate::ProverError<F>> {
                let $curate_batch = self;
                let _ = ($curate_batch, $curate_points);
                $curate_body
            }


        }

        impl<F: ::jolt_field::JoltField, B> $crate::driver::KernelSource<F, $batch<F>> for ::jolt_kernels::KernelContext<'_, F, B>
        where
            B: ?Sized $(+ ::jolt_kernels::PrepareKernel<F, $relation<F>>)+,
        {
            fn prepare_members(
                &mut self,
                batch: &$batch<F>,
                inputs: &$input_claims<F>,
                input_points: &$input_points<F>,
                challenges: &$challenges_ty<F>,
            ) -> ::core::result::Result<
                <$batch<F> as $crate::driver::StageProver<F>>::Kernels,
                $crate::ProverError<F>,
            > {
                ::core::result::Result::Ok(($(
                    $crate::driver::__stage_member!(
                        prepare $presence $member, $relation, self, batch,
                        inputs, input_points, challenges
                    ),
                )+))
            }
        }
    };
}

pub(crate) use {__stage_flame, __stage_member, __stage_shape_check, impl_stage_prover};

#[cfg(test)]
mod external_family;
