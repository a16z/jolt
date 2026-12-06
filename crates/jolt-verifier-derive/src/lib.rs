//! Derive macros for jolt-verifier's per-stage sumcheck-batch aggregates.
//!
//! [`macro@SumcheckBatch`] turns a per-stage source-of-truth struct whose fields
//! are the stage's `ConcreteSumcheck` instances into the stage's aggregate claim
//! types:
//!
//! ```ignore
//! #[derive(SumcheckBatch)]
//! struct Stage5Sumchecks<F: JoltField> {
//!     instruction_read_raf:     InstructionReadRaf<F>,
//!     ram_ra_claim_reduction:   RamRaClaimReduction<F>,
//!     registers_val_evaluation: RegistersValEvaluation<F>,
//! }
//! ```
//!
//! generates `Stage5InputClaims<F>`, `Stage5InputPoints<F>`,
//! `Stage5OutputClaims<F>`, `Stage5OutputPoints<F>`, `Stage5Challenges<F>`, and
//! `Stage5BatchingCoefficients<F>` (one cell per member, in declaration order),
//! projecting each field through the `Sumcheck{Input,Output}{Claims,Points}` /
//! `ConcreteSumcheckChallenges` aliases in `jolt-verifier`'s `stages::relations`
//! (the `*Claims` aggregates hold the wire *values*, the `*Points` aggregates the
//! derived opening points; `BatchingCoefficients` holds the batched verifier's
//! per-instance scalar). A source field `Option<Instance>` becomes an
//! `Option<projection>` (a conditional instance), chained only when `Some`. The
//! generated drivers treat a *present* instance with an absent input / challenge /
//! claim / point / coefficient cell as a wiring error (attributed to the member's
//! relation id), never as an absent member: silently skipping such a member would
//! desynchronize the Fiat-Shamir transcript (a missed absorb or coefficient draw)
//! or drop a term from the final-claim fold.
//!
//! The projections are emitted *without* `Instance: ConcreteSumcheck<F>`
//! where-bounds on purpose: such a bound would make the compiler treat each
//! projection as an opaque associated type (from the bound) rather than
//! normalizing it to the concrete per-relation claim struct, which would break
//! the `Clone` / `Debug` / `serde` derives. Because each instance field is a
//! concrete type with a concrete `ConcreteSumcheck` impl, the projection
//! normalizes to the concrete per-relation claim struct, so the plain derives
//! apply.
//!
//! Emitted for every stage, as inherent methods on the source `StageNSumchecks`
//! struct (each generated method's own doc has the details; the shared
//! per-member logic lives as generic functions in `stages::relations`, so the
//! macro emits only the typed per-member dispatch):
//!
//! - `begin_batch` — the batched-sumcheck *head*, shared by `verify_clear` and
//!   the prove-side stage recipes: per-member `input_claim` (declaration order)
//!   → `recorder.absorb_input_claims` → one batching-coefficient draw per
//!   present member → the padded random linear combination.
//!   Generic over `jolt_sumcheck::SumcheckRecorder`, the clear/ZK seam: whether
//!   the claim absorb writes transcript bytes is decided by the recorder TYPE
//!   (clear appends, committed no-ops), never by a runtime flag. Returns the
//!   engine-form `jolt_sumcheck::BatchPrelude` paired with the stage's named
//!   `BatchingCoefficients`.
//! - `<snake_case_struct>_members` — an inert, `#[macro_export]`ed callback
//!   macro carrying the batch declaration as a structured token list (member
//!   names, generics-stripped relation paths, presence, the stage's
//!   error-attribution label, aggregate type names, output-shape flag),
//!   forwarded to a caller-chosen macro. The derive's
//!   ONLY prover-facing emission — the single-sourcing handoff from which
//!   `jolt-prover`'s `impl_stage_prover` expands the prove-side stage-driver
//!   impls (`StageProver`/`KernelSource`), so no stage's member list, order,
//!   or presence is ever restated. See `specs/prover-stage-drivers.md`.
//! - `degree_schedule` — compute the public bound for each round from the
//!   present members' activation offsets and declared round degrees.
//! - `verify_clear` — the composed clear-path driver: `begin_batch` with a clear
//!   recorder, reduce the combined claim through the single-instance
//!   `SumcheckProof::verify_compressed_scheduled`, `derive_opening_points` at the
//!   reduced point, then the `expected_final_claim` equality check. The batching
//!   lives in the generated head; `jolt-sumcheck` provides only the single-instance
//!   verifier. Returns the stage's produced `OutputPoints`.
//! - `verify_clear_with` uses the same batch prelude and final claim check
//!   with a caller-supplied round verifier.
//! - `verify_zk` — the ZK-path driver: compute the degree schedule, draw the
//!   batching coefficients, and check committed consistency through
//!   `SumcheckProof::verify_committed_consistency_scheduled`. This path requires
//!   constant-extension padding. Committed proofs reveal no
//!   claim scalars, so the caller must have absorbed claim COMMITMENTS beforehand
//!   (the coefficients are squeezed before the consistency rounds).
//! - `derive_opening_points` — slice each member's point from the batch challenge
//!   vector (`ConcreteSumcheck::instance_point`, at the member's overridable
//!   `instance_point_offset`) and map it through the member's
//!   `ConcreteSumcheck::derive_opening_points`.
//!   Takes the challenge vector as `&[F]`, so the clear and ZK paths each pass
//!   their own.
//! - `expected_final_claim` — run `validate_aliases`, then fold the members'
//!   `ConcreteSumcheck::expected_output` with the batch coefficients and output
//!   scales.
//! - `validate_aliases` — each member's declared `(aliased, source)` opening pairs,
//!   via `relations::validate_member_aliases` against the batch-wide resolver. Run
//!   unskippably by `expected_final_claim`, so declaring a pair on a relation
//!   enforces it everywhere.
//! - `output_claim_count` / `validate_output_claims` — the wire-shape helpers
//!   (via `relations::validate_member_{presence, output_shape}`), deriving each
//!   member's expected openings from `ConcreteSumcheck::wire_output_openings`.
//! - `draw_challenges`, `empty_input_points`, and the absorb plumbing
//!   (`opening_values` / `append_output_claims`, via
//!   `relations::absorbed_opening_values`).
//!
//! The `#[sumcheck_batch(...)]` flags `no_opening_values`, `no_output_shape`, and
//! `no_draw_challenges` each suppress generated methods that would be WRONG to
//! call on their stage (a member-interleaved or runtime-deduped absorb order; a
//! runtime-deduped wire shape; stage-level challenge provenance) — suppressed
//! rather than overridden so they cannot be miscalled. A flagless stage gets
//! the full method suite.
//!
//! The serde-style override `#[sumcheck_batch(crate = "...")]` sets the path
//! the generated code uses for `jolt-verifier`. It defaults to `::jolt_verifier`.
//! `jolt-verifier` itself passes `crate = "crate"`. The
//! emitted member-list callback macro is NOT affected — its tokens resolve at
//! the consumer's invocation site (cross-crate, in `jolt-prover`), never
//! against this override.
//!
//! `#[sumcheck_batch(round_encoding = "scheduled_width")]` uses the public
//! schedule to determine clear round widths without absorbing coefficient counts.
//! `round_encoding = "count_prefixed"` is the default.
//!
//! The `verify_*` drivers never name `SumcheckClaim` / `SumcheckStatement`; those
//! stay internal to `jolt-sumcheck`.
//!
//! See `specs/sumcheck-batch-derive.md`.
//!
//! # Migrating output point access
//!
//! Construct an `OutputPoints` aggregate with the batch's `derive_opening_points`.
//! The member cells support shared field access. Replace a struct pattern with
//! shared field reads, or destructure the cells through `&*output_points` and
//! use `..` to omit unused cells. To use a different batch challenge vector,
//! derive the entire aggregate again.
//!
//! ```compile_fail,E0594
//! use jolt_field::JoltField;
//! use jolt_verifier::stages::stage5::{
//!     RegistersValEvaluation, RegistersValEvaluationOutputClaims,
//! };
//! use jolt_verifier_derive::SumcheckBatch;
//!
//! #[derive(SumcheckBatch)]
//! struct ExampleSumchecks<F: JoltField> {
//!     long: RegistersValEvaluation<F>,
//!     short: Option<RegistersValEvaluation<F>>,
//! }
//!
//! fn replace_short<F: JoltField>(
//!     mut points: ExampleOutputPoints<F>,
//!     replacement: RegistersValEvaluationOutputClaims<Vec<F>>,
//! ) {
//!     points.short = Some(replacement);
//! }
//! ```

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::indexing_slicing
)]
// wildcard_enum_match_arm is omitted: this crate matches foreign syn AST enums,
// where wildcard fallbacks to Err/None are the correct, version-stable idiom.

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::Result as SynResult;
use syn::{
    parse_macro_input, parse_quote, Attribute, Data, DeriveInput, Error, Expr, ExprLit, Field,
    Fields, GenericArgument, GenericParam, Generics, Ident, ItemFn, Lit, Meta, MetaNameValue, Path,
    PathArguments, Token, Type,
};

/// Assign a verifier function's transcript operations to a Fiat-Shamir audit scope.
///
/// The annotation has no effect unless `jolt-verifier` is built with `fs-audit`.
///
/// ```ignore
/// #[fs_scope(Stage3)]
/// pub fn verify(...) -> Result<..., VerifierError> {
///     // ...
/// }
/// ```
#[proc_macro_attribute]
pub fn fs_scope(attr: TokenStream, item: TokenStream) -> TokenStream {
    let scope = parse_macro_input!(attr as Ident);
    let mut function = parse_macro_input!(item as ItemFn);

    if let Err(error) = validate_fs_scope(&scope) {
        return error.into_compile_error().into();
    }

    let guard = fs_scope_guard_statement(&scope);
    function.block.stmts.insert(0, parse_quote!(#guard));
    quote!(#function).into()
}

/// Assign the remainder of the current block to a Fiat-Shamir audit scope.
///
/// Use this when one verifier function contains multiple protocol regions:
///
/// ```ignore
/// jolt_verifier_derive::fs_scope_guard!(BlindFold);
/// ```
#[proc_macro]
pub fn fs_scope_guard(input: TokenStream) -> TokenStream {
    let scope = parse_macro_input!(input as Ident);
    if let Err(error) = validate_fs_scope(&scope) {
        return error.into_compile_error().into();
    }
    fs_scope_guard_statement(&scope).into()
}

fn validate_fs_scope(scope: &Ident) -> SynResult<()> {
    let valid = matches!(
        scope.to_string().as_str(),
        "Preamble"
            | "Commitments"
            | "Stage1"
            | "Stage2"
            | "Stage3"
            | "Stage4"
            | "Stage5"
            | "Stage6a"
            | "Stage6b"
            | "Stage7"
            | "Stage8"
            | "BlindFold"
    );
    if !valid {
        return Err(Error::new_spanned(
            scope,
            "unknown Fiat-Shamir verifier scope",
        ));
    }
    Ok(())
}

fn fs_scope_guard_statement(scope: &Ident) -> TokenStream2 {
    quote! {
        #[cfg(feature = "fs-audit")]
        let _fs_scope = crate::fs_audit::enter(crate::fs_audit::FsScope::#scope);
    }
}

/// Generate a stage's aggregate claim types (`StageN{Input,Output}{Claims,Points}`
/// / `StageNChallenges`) from a struct of `ConcreteSumcheck` instances. See the
/// crate-level docs.
///
/// The struct-level `#[sumcheck_batch(...)]` flags are opt-outs
/// (`no_opening_values`, `no_output_shape`, `no_draw_challenges`), each
/// suppressing generated methods that would be wrong to call on the flagged
/// stage, which supplies its own replacement where one is needed. The
/// aggregate structs and their derives are emitted unchanged.
/// `#[sumcheck_batch(crate = "...")]` overrides the `::jolt_verifier` path
/// the generated code names this crate by (the defining crate passes
/// `"crate"`).
///
/// Use `#[sumcheck_batch(round_encoding = "scheduled_width")]` to omit the
/// coefficient count from each clear round's transcript message when the
/// batch's public schedule fixes the widths. The default is `"count_prefixed"`.
#[proc_macro_derive(SumcheckBatch, attributes(sumcheck_batch))]
pub fn derive_sumcheck_batch(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

struct InstanceField {
    ident: Ident,
    instance: Type,
    is_option: bool,
}

/// Wrap `body` in the member-presence scaffold shared by the per-member driver
/// blocks: bind each `(name, expr)` cell by reference for a plain member, or via
/// `if let Some(..)` over `expr.as_ref()` for an `Option` member (skipping
/// `body` when absent). Only for infallible-skip sites; blocks that must ERROR
/// on a present/absent cell mismatch keep their bespoke matches.
fn per_member(
    is_option: bool,
    cells: &[(&Ident, TokenStream2)],
    body: TokenStream2,
) -> TokenStream2 {
    if is_option {
        let patterns = cells
            .iter()
            .map(|(name, _)| quote!(::core::option::Option::Some(#name)));
        let scrutinees = cells.iter().map(|(_, expr)| quote!(#expr.as_ref()));
        quote! {
            if let (#(#patterns,)*) = (#(#scrutinees,)*) {
                #body
            }
        }
    } else {
        let bindings = cells.iter().map(|(name, expr)| quote!(let #name = &#expr;));
        quote! {
            {
                #(#bindings)*
                #body
            }
        }
    }
}

fn expand(input: DeriveInput) -> SynResult<TokenStream2> {
    let name = &input.ident;
    let vis = &input.vis;

    let base = name
        .to_string()
        .strip_suffix("Sumchecks")
        .map(str::to_string)
        .filter(|base| !base.is_empty())
        .ok_or_else(|| {
            Error::new_spanned(
                name,
                "a #[derive(SumcheckBatch)] struct must be named `<Stage>Sumchecks`",
            )
        })?;
    let base_lit = syn::LitStr::new(&base, name.span());
    let input_claims_name = format_ident!("{base}InputClaims");
    let input_points_name = format_ident!("{base}InputPoints");
    let output_claims_name = format_ident!("{base}OutputClaims");
    let output_points_name = format_ident!("{base}OutputPoints");
    let output_point_cells_name = format_ident!("{base}OutputPointCells");
    let output_points_module = format_ident!("__{}_output_points", snake_case(&base));
    let challenges_name = format_ident!("{base}Challenges");
    let batching_coefficients_name = format_ident!("{base}BatchingCoefficients");

    let options = StageOptions::parse(&input.attrs)?;
    // The path the generated code names `jolt-verifier` by: the absolute
    // default serves external deriving crates; `jolt-verifier` itself passes
    // `crate = "crate"` (no `extern crate self` alias).
    let krate = options
        .krate
        .clone()
        .unwrap_or_else(|| syn::parse_quote!(::jolt_verifier));

    let f = validated_field_param(&input.generics)?;
    let fields = named_fields(&input.data, name.span())?;
    let plans = fields
        .iter()
        .map(plan_field)
        .collect::<SynResult<Vec<_>>>()?;
    if plans.is_empty() {
        return Err(Error::new(
            name.span(),
            "SumcheckBatch requires at least one instance field",
        ));
    }

    let relations = quote!(#krate::stages::relations);
    // PaddingRule in jolt-sumcheck selects zero extension when 2 has no inverse.
    let uses_zero_extension = quote!(::jolt_field::Zero::is_zero(&#f::from_u64(2)));

    let project = |alias: &TokenStream2, plan: &InstanceField| {
        let instance = &plan.instance;
        let projected = quote!(#relations::#alias<#f, #instance>);
        if plan.is_option {
            quote!(::core::option::Option<#projected>)
        } else {
            projected
        }
    };

    let input_claims_alias = quote!(SumcheckInputClaims);
    let input_points_alias = quote!(SumcheckInputPoints);
    let output_claims_alias = quote!(SumcheckOutputClaims);
    let output_points_alias = quote!(SumcheckOutputPoints);
    let challenges_alias = quote!(ConcreteSumcheckChallenges);

    let field_decls = |alias: &TokenStream2| {
        plans
            .iter()
            .map(|plan| {
                let id = &plan.ident;
                let ty = project(alias, plan);
                quote!(pub #id: #ty)
            })
            .collect::<Vec<_>>()
    };
    let input_claims_fields = field_decls(&input_claims_alias);
    let input_points_fields = field_decls(&input_points_alias);
    let output_claims_fields = field_decls(&output_claims_alias);
    let output_points_fields = field_decls(&output_points_alias);
    let challenge_fields = field_decls(&challenges_alias);

    // The per-instance batching coefficients: one `F` per member (the scalar the
    // batched verifier draws for that instance), `Option<F>` for a conditional
    // member (present iff the instance ran). A named, typed view of what was a
    // positional coefficient `Vec`, in member declaration order.
    let batching_coefficient_fields = plans
        .iter()
        .map(|plan| {
            let id = &plan.ident;
            if plan.is_option {
                quote!(pub #id: ::core::option::Option<#f>)
            } else {
                quote!(pub #id: #f)
            }
        })
        .collect::<Vec<_>>();

    // The instance-based absorb: each member contributes its
    // `absorbed_opening_values` (its claims' `canonical_order`-aligned values
    // minus its aliased opening ids) in declaration order. `Option` members
    // follow the claims cell (validators police presence mismatches; the absorb
    // itself is infallible).
    let claims_ident = format_ident!("__claims");
    let member_ident = format_ident!("__member");
    let opening_extends = plans.iter().map(|plan| {
        let id = &plan.ident;
        let instance = &plan.instance;
        per_member(
            plan.is_option,
            &[(&claims_ident, quote!(claims.#id))],
            quote! {
                __values.extend(#relations::absorbed_opening_values::<#f, #instance>(__claims));
            },
        )
    });

    // Per-instance driver plumbing on the source `StageNSumchecks` struct itself:
    // draw each member's challenges into the stage's challenge aggregate, delegating
    // to each member's `ConcreteSumcheck::draw_challenges` in declaration order;
    // `Option` members draw only when present. Always emitted — it compiles for
    // every stage because every member is a `ConcreteSumcheck` and the challenge
    // aggregate has exactly the member fields.
    let draw_fields = plans.iter().map(|plan| {
        let id = &plan.ident;
        if plan.is_option {
            quote! {
                #id: self
                    .#id
                    .as_ref()
                    .map(|__member| __member.draw_challenges(transcript))
                    .transpose()?
            }
        } else {
            quote!(#id: self.#id.draw_challenges(transcript)?)
        }
    });
    let sumcheck_error = quote! {
        |error: ::jolt_sumcheck::SumcheckError<#f>| #krate::VerifierError::StageClaimSumcheckFailed {
            stage: #base_lit.to_string(),
            reason: error.to_string(),
        }
    };

    let degree_schedule_method = {
        let encoding = options.scheduled_width.unwrap_or_default().then(|| {
            quote! {
                .map(|schedule| schedule.with_round_encoding(
                    ::jolt_sumcheck::RoundEncoding::ScheduledWidth,
                ))
            }
        });
        let schedule_error = quote! {
            |error: ::jolt_sumcheck::SumcheckError<#f>| {
                if let ::jolt_sumcheck::SumcheckError::ScheduleAllocationFailed { rounds } = error {
                    #krate::VerifierError::BatchDegreeScheduleAllocationFailed {
                        stage: #base_lit.to_string(),
                        rounds,
                    }
                } else {
                    (#sumcheck_error)(error)
                }
            }
        };
        let rounds_fold = plans.iter().map(|plan| {
            let id = &plan.ident;
            per_member(
                plan.is_option,
                &[(&member_ident, quote!(self.#id))],
                quote!(__max_num_vars = ::core::cmp::max(__max_num_vars, __member.rounds());),
            )
        });
        let member_degrees = plans.iter().map(|plan| {
            let id = &plan.ident;
            per_member(
                plan.is_option,
                &[(&member_ident, quote!(self.#id))],
                quote! {
                    let __rounds = __member.rounds();
                    let __round_degrees = __member.round_degrees().map_err(#schedule_error)?;
                    if __round_degrees.len() != __rounds {
                        return ::core::result::Result::Err(
                            #krate::VerifierError::BatchMemberRoundDegreeCountMismatch {
                                stage: #base_lit.to_string(),
                                member: ::core::stringify!(#id),
                                expected: __rounds,
                                got: __round_degrees.len(),
                            },
                        );
                    }
                    __members.push(::jolt_sumcheck::MemberDegrees {
                        offset: __member.instance_point_offset(__max_num_vars)?,
                        degree: __member.degree(),
                        round_degrees: __round_degrees,
                    });
                },
            )
        });
        quote! {
            fn __sumcheck_max_num_vars(&self) -> usize {
                use #relations::ConcreteSumcheck as _;

                let mut __max_num_vars = 0usize;
                #(#rounds_fold)*
                __max_num_vars
            }

            /// Compute the public degree bounds in batch round order from
            /// the present members' activation offsets and round degrees.
            ///
            /// Raw bounds can include zero. Before calling either
            /// `verify_compressed_scheduled` method directly, convert the
            /// schedule with `DegreeSchedule::into_compressed_widths`, as
            /// `verify_clear` does. The methods return `ZeroBatchDegree` for
            /// a zero round bound. A one-coefficient clear round still
            /// reconstructs the omitted linear term from the running sum.
            pub fn degree_schedule(
                &self,
            ) -> ::core::result::Result<::jolt_sumcheck::DegreeSchedule, #krate::VerifierError> {
                self.__sumcheck_degree_schedule(self.__sumcheck_max_num_vars())
            }

            fn __sumcheck_degree_schedule(
                &self,
                __max_num_vars: usize,
            ) -> ::core::result::Result<::jolt_sumcheck::DegreeSchedule, #krate::VerifierError> {
                use #relations::ConcreteSumcheck as _;

                let mut __members = ::std::vec::Vec::new();
                #(#member_degrees)*
                ::jolt_sumcheck::DegreeSchedule::batched(__max_num_vars, __members)
                    .map_err(#schedule_error)
                    #encoding
            }
        }
    };

    // The batched-sumcheck head, shared by the clear verify driver and the
    // prove-side stage recipes: compute each member's input claim, absorb the
    // claims through the recorder (the clear/ZK seam — a clear recorder appends
    // them, a committed recorder no-ops), draw the batching coefficients, and
    // random-linear-combine the padded sums. Every Fiat-Shamir-ordered step of
    // the head lives here, so the two sides cannot drift on it.
    let begin_batch_method = {
        let sum_idents = plans
            .iter()
            .map(|plan| format_ident!("__sum_{}", plan.ident))
            .collect::<Vec<_>>();
        let coeff_idents = plans
            .iter()
            .map(|plan| format_ident!("__coeff_{}", plan.ident))
            .collect::<Vec<_>>();

        // Each member's claimed sum (its `input_claim`), bound to `__sum_<member>`.
        // `Option` members bind an `Option<F>`, present iff the instance is. A
        // present instance with a missing input or challenge cell is a WIRING BUG,
        // not an absent member: silently skipping it would drop this member's sum
        // absorb from the transcript (a Fiat-Shamir divergence that surfaces as an
        // unattributable batch failure downstream), so it errors here with the
        // member's relation id instead.
        let sum_bindings = plans.iter().zip(&sum_idents).map(|(plan, sum)| {
            let id = &plan.ident;
            if plan.is_option {
                quote! {
                    let #sum = match (self.#id.as_ref(), inputs.#id.as_ref(), challenges.#id.as_ref()) {
                        (
                            ::core::option::Option::Some(__member),
                            ::core::option::Option::Some(__inputs),
                            ::core::option::Option::Some(__challenges),
                        ) => ::core::option::Option::Some(__member.input_claim(__inputs, __challenges)?),
                        (::core::option::Option::None, _, _) => ::core::option::Option::None,
                        (::core::option::Option::Some(__member), __inputs, _) => {
                            return ::core::result::Result::Err(
                                #krate::VerifierError::StageClaimSumcheckFailed {
                                    stage: #base_lit.to_string(),
                                    reason: if __inputs.is_none() {
                                        "present instance is missing its input values"
                                    } else {
                                        "present instance is missing its challenges"
                                    }
                                    .to_string(),
                                },
                            );
                        }
                    };
                }
            } else {
                quote!(let #sum = self.#id.input_claim(&inputs.#id, &challenges.#id)?;)
            }
        });

        // Collect each present member's claimed sum, in declaration order, for
        // the recorder absorb — the Fiat-Shamir binding that must precede the
        // batching-coefficient draw (a clear recorder appends each in order).
        let sum_ident = format_ident!("__sum");
        let sum_collects = plans.iter().zip(&sum_idents).map(|(plan, sum)| {
            per_member(
                plan.is_option,
                &[(&sum_ident, quote!(#sum))],
                quote!(__input_claims.push(*__sum);),
            )
        });

        // Draw one batching coefficient per present member (declaration order),
        // binding it to `__coeff_<member>`. `Option` members key the draw on the
        // member's bound sum — the same resolution the absorb used — so an absorb
        // and its coefficient draw can never disagree about presence (the squeeze
        // side effect fires inside the `map` exactly when the sum is present).
        let coeff_draws =
            plans
                .iter()
                .zip(sum_idents.iter().zip(&coeff_idents))
                .map(|(plan, (sum, coeff))| {
                    if plan.is_option {
                        quote! {
                            let #coeff = #sum
                                .as_ref()
                                .map(|_| recorder.draw_batching_coefficient(transcript))
                                .transpose()?;
                        }
                    } else {
                        quote!(let #coeff = recorder.draw_batching_coefficient(transcript)?;)
                    }
                });

        let coeff_fields = plans.iter().zip(&coeff_idents).map(|(plan, coeff)| {
            let id = &plan.ident;
            quote!(#id: #coeff)
        });

        // Declaration order matches the sums and coefficients used to build the prelude.
        let member_pushes =
            plans
                .iter()
                .zip(sum_idents.iter().zip(&coeff_idents))
                .map(|(plan, (sum, coeff))| {
                    let id = &plan.ident;
                    if plan.is_option {
                        quote! {
                            if let (
                                ::core::option::Option::Some(__coeff),
                                ::core::option::Option::Some(__sum),
                                ::core::option::Option::Some(__member),
                            ) = (#coeff, #sum, self.#id.as_ref())
                            {
                                __members.push(::jolt_sumcheck::BatchMember {
                                    input_claim: __sum,
                                    coefficient: __coeff,
                                    rounds: __member.rounds(),
                                    offset: __member.instance_point_offset(__max_num_vars)?,
                                });
                            }
                        }
                    } else {
                        quote! {
                            __members.push(::jolt_sumcheck::BatchMember {
                                input_claim: #sum,
                                coefficient: #coeff,
                                rounds: self.#id.rounds(),
                                offset: self.#id.instance_point_offset(__max_num_vars)?,
                            });
                        }
                    }
                });

        quote! {
            /// The batched-sumcheck head, shared by `verify_clear` and the
            /// prove-side stage recipes: per-member `input_claim` (declaration
            /// order) → `recorder.absorb_input_claims` → one batching-coefficient
            /// draw per present member → the padded random linear combination.
            /// Whether the claim absorb writes transcript
            /// bytes is decided by the recorder type (clear appends, committed
            /// no-ops), never by a runtime flag. Returns the engine-form
            /// `jolt_sumcheck::BatchPrelude` paired with the stage's named
            /// batching coefficients.
            pub fn begin_batch<__R, __T>(
                &self,
                inputs: &#input_claims_name<#f>,
                challenges: &#challenges_name<#f>,
                recorder: &mut __R,
                transcript: &mut __T,
            ) -> ::core::result::Result<
                (::jolt_sumcheck::BatchPrelude<#f>, #batching_coefficients_name<#f>),
                #krate::VerifierError,
            >
            where
                __R: ::jolt_sumcheck::SumcheckRecorder<#f>,
                __T: ::jolt_transcript::FieldTranscript<#f>,
            {
                use #relations::ConcreteSumcheck as _;

                #(#sum_bindings)*

                let mut __degrees = self.degree_schedule()?;
                if __R::PAD_SCHEDULED_ROUNDS {
                    __degrees = __degrees.into_compressed_widths();
                }
                let __max_num_vars = __degrees.num_rounds();

                let mut __input_claims = ::std::vec::Vec::new();
                #(#sum_collects)*
                recorder.absorb_input_claims(&__input_claims, transcript);

                #(#coeff_draws)*
                let __coefficients = #batching_coefficients_name {
                    #(#coeff_fields,)*
                };

                let mut __members = ::std::vec::Vec::new();
                #(#member_pushes)*

                ::core::result::Result::Ok((
                    ::jolt_sumcheck::BatchPrelude::try_new_scheduled(__members, __degrees)
                        .map_err(#sumcheck_error)?,
                    __coefficients,
                ))
            }
        }
    };

    let check_round_count = quote! {
        let __max_num_vars = self.__sumcheck_max_num_vars();
        if __num_proof_rounds != __max_num_vars {
            return ::core::result::Result::Err((#sumcheck_error)(
                ::jolt_sumcheck::SumcheckError::WrongNumberOfRounds {
                    expected: __max_num_vars,
                    got: __num_proof_rounds,
                },
            ));
        }
    };

    // The composed clear-path driver: begin the batch (clear recorder, so the
    // claim absorbs are appended), verify the single-instance compressed-boolean
    // sumcheck, derive the produced opening points at the reduced point, and check
    // the reduced claim against the expected final-claim fold — the tail every
    // stage repeats verbatim. Validation (`validate_output_claims`,
    // member-presence guards) and the canonical opening absorb stay with the
    // caller: their position and form are stage-specific.
    let verify_clear_method = quote! {
        /// Run the clear-path batched verification in one call: `begin_batch`
        /// (with a clear recorder, so the claim absorbs are appended), the
        /// single-instance `SumcheckProof::verify_compressed_scheduled`,
        /// [`Self::derive_opening_points`] at the reduced point, then the
        /// [`Self::expected_final_claim`] equality check (attributed to `stage`
        /// on mismatch). Returns the produced opening points.
        #[expect(
            clippy::too_many_arguments,
            reason = "the composed tail threads every per-stage aggregate once"
        )]
        pub fn verify_clear<__C, __T>(
            &self,
            inputs: &#input_claims_name<#f>,
            input_points: &#input_points_name<#f>,
            challenges: &#challenges_name<#f>,
            claims: &#output_claims_name<#f>,
            proof: &::jolt_sumcheck::SumcheckProof<#f, __C>,
            transcript: &mut __T,
            stage: usize,
        ) -> ::core::result::Result<#output_points_name<#f>, #krate::VerifierError>
        where
            __C: ::core::clone::Clone + ::jolt_transcript::Encoding,
            __T: ::jolt_transcript::FieldTranscript<#f>,
        {
            let __num_proof_rounds = proof.compressed_round_count().map_err(#sumcheck_error)?;
            #check_round_count

            self.verify_clear_with(
                inputs,
                input_points,
                challenges,
                claims,
                |degrees, claimed_sum, transcript| {
                    proof.verify_compressed_scheduled(degrees, claimed_sum, transcript)
                },
                transcript,
                stage,
            )
        }

        /// Verify a clear batch with a caller-supplied round verifier.
        ///
        /// This lets protocols choose how they read round messages while sharing
        /// the batch prelude, opening-point derivation, and final claim check.
        /// The callback validates the round encoding, bounds, and proof of work
        /// using the supplied schedule, combined claim, and transcript. It
        /// returns the challenges in round order as the evaluation point and the
        /// final running claim as the evaluation value.
        ///
        /// The caller validates the output claim shape, absorbs the outputs as
        /// required by the protocol, and verifies the openings.
        #[expect(
            clippy::too_many_arguments,
            reason = "the composed tail threads every per-stage aggregate once"
        )]
        pub fn verify_clear_with<__T>(
            &self,
            inputs: &#input_claims_name<#f>,
            input_points: &#input_points_name<#f>,
            challenges: &#challenges_name<#f>,
            claims: &#output_claims_name<#f>,
            reduce: impl ::core::ops::FnOnce(
                &::jolt_sumcheck::DegreeSchedule,
                #f,
                &mut __T,
            ) -> ::core::result::Result<
                ::jolt_sumcheck::EvaluationClaim<#f>,
                ::jolt_sumcheck::SumcheckError<#f>,
            >,
            transcript: &mut __T,
            stage: usize,
        )
            -> ::core::result::Result<#output_points_name<#f>, #krate::VerifierError>
        where
            __T: ::jolt_transcript::FieldTranscript<#f>,
        {
            let mut __recorder = ::jolt_sumcheck::ClearSumcheckRecorder::<#f>::new();
            let (__batch, __coefficients) =
                self.begin_batch(inputs, challenges, &mut __recorder, transcript)?;

            let __degrees = __batch.degree_schedule();
            let __reduction = reduce(__degrees, __batch.claimed_sum, transcript)
                .map_err(#sumcheck_error)?;
            let __point = __reduction.point.as_slice();
            if __point.len() != __degrees.num_rounds() {
                return ::core::result::Result::Err((#sumcheck_error)(
                    ::jolt_sumcheck::SumcheckError::WrongNumberOfRounds {
                        expected: __degrees.num_rounds(),
                        got: __point.len(),
                    },
                ));
            }

            let __output_points = self.derive_opening_points(__point, input_points)?;
            let __expected_final_claim = self.expected_final_claim(
                &__coefficients,
                input_points,
                claims,
                &__output_points,
                challenges,
            )?;
            if __reduction.value != __expected_final_claim {
                return ::core::result::Result::Err(
                    #krate::VerifierError::StageClaimOutputMismatch { stage },
                );
            }
            ::core::result::Result::Ok(__output_points)
        }
    };

    let verify_zk_method = {
        // Draw one batching coefficient per present member (ZK path): no claimed sums
        // are absorbed, so only the coefficients are recorded, in declaration order.
        let coeff_draws_zk = plans.iter().map(|plan| {
            let id = &plan.ident;
            if plan.is_option {
                quote! {
                    if self.#id.is_some() {
                        __batching_coefficients.push(transcript.challenge()?);
                    }
                }
            } else {
                quote!(__batching_coefficients.push(transcript.challenge()?);)
            }
        });

        quote! {
            /// Verify committed sumcheck consistency for a constant-extension batch.
            ///
            /// Before calling this method, absorb the commitments to the input
            /// claims into the transcript. The driver draws batching coefficients
            /// without absorbing the claims, which must already be bound so the
            /// prover cannot choose them after seeing the coefficients.
            /// The caller must then verify the hidden-scalar relations. See
            /// [`jolt_sumcheck::SumcheckProof::verify_committed_consistency_scheduled`].
            ///
            /// For a field that requires zero extension, return
            /// `ProtocolAxisUnimplemented` before accessing the transcript.
            pub fn verify_zk<__C, __T>(
                &self,
                proof: &::jolt_sumcheck::SumcheckProof<#f, __C>,
                transcript: &mut __T,
            ) -> ::core::result::Result<
                ::jolt_sumcheck::BatchedCommittedSumcheckConsistency<#f, __C>,
                #krate::VerifierError,
            >
            where
                __C: ::core::clone::Clone + ::jolt_transcript::Encoding,
                __T: ::jolt_transcript::FieldTranscript<#f>,
            {
                if #uses_zero_extension {
                    return ::core::result::Result::Err(
                        #krate::VerifierError::ProtocolAxisUnimplemented {
                            axis: "sumcheck extension",
                            pending: "committed verification requires constant extension",
                        },
                    );
                }

                let __num_proof_rounds = proof.committed_round_count().map_err(#sumcheck_error)?;
                #check_round_count
                let __degrees = self.__sumcheck_degree_schedule(__max_num_vars)?;

                let mut __batching_coefficients = ::std::vec::Vec::new();
                #(#coeff_draws_zk)*

                let __consistency = proof
                    .verify_committed_consistency_scheduled(&__degrees, transcript)
                    .map_err(#sumcheck_error)?;

                ::core::result::Result::Ok(::jolt_sumcheck::BatchedCommittedSumcheckConsistency {
                    consistency: __consistency,
                    batching_coefficients: __batching_coefficients,
                    max_num_vars: __max_num_vars,
                    max_degree: __degrees.max_degree(),
                })
            }
        }
    };

    // Map each member's opening point through its
    // `ConcreteSumcheck::derive_opening_points` into the stage's `OutputPoints`
    // aggregate. Takes the batch challenge vector directly: an instance's point
    // is the length-`rounds` slice of that vector starting at its
    // `instance_point_offset`, so no batch-result abstraction is needed and one
    // method serves both the clear and ZK paths (each supplies its own
    // challenge vector).
    let derive_points_method = {
        let field_bindings = plans.iter().map(|plan| {
            let id = &plan.ident;
            let field = format_ident!("__points_{}", id);
            let member_points = quote! {
                let __point = __member.instance_point(batch_point)?;
                let __rounds = __member.rounds();
                if __point.len() != __rounds {
                    return ::core::result::Result::Err(
                        #krate::VerifierError::StageClaimSumcheckFailed {
                            stage: #base_lit.to_string(),
                            reason: ::std::format!(
                                "member {} returned a point of length {}, expected {}",
                                ::core::stringify!(#id),
                                __point.len(),
                                __rounds,
                            ),
                        },
                    );
                }
                __member.derive_opening_points(__point, __input_points)?
            };
            let binding = if plan.is_option {
                quote! {
                    let #field = match (self.#id.as_ref(), input_points.#id.as_ref()) {
                        (
                            ::core::option::Option::Some(__member),
                            ::core::option::Option::Some(__input_points),
                        ) => ::core::option::Option::Some({ #member_points }),
                        (::core::option::Option::None, _) => ::core::option::Option::None,
                        (::core::option::Option::Some(__member), ::core::option::Option::None) => {
                            return ::core::result::Result::Err(
                                #krate::VerifierError::StageClaimSumcheckFailed {
                                    stage: #base_lit.to_string(),
                                    reason: "present instance is missing its input opening points"
                                        .to_string(),
                                },
                            );
                        }
                    };
                }
            } else {
                quote! {
                    let #field = {
                        let __member = &self.#id;
                        let __input_points = &input_points.#id;
                        #member_points
                    };
                }
            };
            (binding, id, field)
        }).collect::<Vec<_>>();
        let point_bindings = field_bindings.iter().map(|(binding, _, _)| binding);
        let point_fields = field_bindings
            .iter()
            .map(|(_, id, field)| quote!(#id: #field));
        let scale_members = plans.iter().map(|plan| {
            let id = &plan.ident;
            per_member(
                plan.is_option,
                &[(&member_ident, quote!(self.#id))],
                quote! {
                    __members.push(::jolt_sumcheck::BatchMember {
                        input_claim: #f::zero(),
                        coefficient: #f::zero(),
                        rounds: __member.rounds(),
                        offset: __member.instance_point_offset(batch_point.len())?,
                    });
                },
            )
        });

        quote! {
            /// Derive the member opening points at the batch challenge vector.
            pub fn derive_opening_points(
                &self,
                batch_point: &[#f],
                input_points: &#input_points_name<#f>,
            ) -> ::core::result::Result<#output_points_name<#f>, #krate::VerifierError> {
                use #krate::stages::relations::ConcreteSumcheck as _;

                #(#point_bindings)*
                let __scales = if #uses_zero_extension {
                    let mut __members = ::std::vec::Vec::new();
                    #(#scale_members)*
                    let __scales = ::jolt_sumcheck::BatchMember::output_scales(
                        &__members, batch_point,
                    ).map_err(#sumcheck_error)?;
                    ::core::option::Option::Some(__scales)
                } else {
                    ::core::option::Option::None
                };
                ::core::result::Result::Ok(#output_points_name(
                    #output_points_module::Storage::new(
                        #output_point_cells_name { #(#point_fields,)* },
                        __scales,
                    ),
                ))
            }
        }
    };

    // Enforce each member's declared cross-relation opening aliases: the wire's
    // aliased cell must equal its canonical source's cell (resolved by id across
    // the batch, so exactly one member answers). Value-only: opening points are
    // derived, not wire data, and an alias is declarable only when both relations
    // bind the same batch-point slice identically — a structural invariant.
    // Always generated and run by `expected_final_claim` (the fold is where the
    // aliased values get consumed), so declaring a pair on a relation enforces it
    // everywhere: the check cannot be skipped by a stage.
    //
    // The resolver closure is keyed by the composite `ComposedOpeningId` and each
    // member's arm downcasts to its own family (`relations::resolve_member_opening`),
    // so a batch may mix protocol families; alias pairs themselves stay
    // family-local (see `relations::validate_member_aliases`).
    let validate_aliases_method = {
        let resolve_arms = plans.iter().map(|plan| {
            let id = &plan.ident;
            let instance = &plan.instance;
            if plan.is_option {
                quote! {
                    .or_else(|| {
                        output_values.#id.as_ref().and_then(|__claims| {
                            #relations::resolve_member_opening::<#f, #instance>(__claims, __id)
                        })
                    })
                }
            } else {
                quote! {
                    .or_else(|| #relations::resolve_member_opening::<#f, #instance>(
                        &output_values.#id,
                        __id,
                    ))
                }
            }
        });
        let claims_cell_ident = format_ident!("__claims_cell");
        let alias_checks = plans.iter().map(|plan| {
            let id = &plan.ident;
            let instance = &plan.instance;
            per_member(
                plan.is_option,
                &[
                    (&member_ident, quote!(self.#id)),
                    (&claims_cell_ident, quote!(output_values.#id)),
                ],
                quote! {
                    #relations::validate_member_aliases::<#f, #instance>(
                        __member,
                        __claims_cell,
                        &__resolve,
                    )?;
                },
            )
        });
        quote! {
            /// Enforce every member's declared cross-relation opening aliases
            /// (`ConcreteSumcheck::aliased_output_openings`): each aliased wire
            /// cell must equal its canonical source opening, resolved by id across
            /// the batch. Load-bearing — see `relations::validate_member_aliases`.
            /// Run by `expected_final_claim`; callable directly by tests.
            pub fn validate_aliases(
                &self,
                output_values: &#output_claims_name<#f>,
            ) -> ::core::result::Result<(), #krate::VerifierError> {
                let __resolve = |__id: &#relations::ComposedOpeningId| {
                    ::core::option::Option::<#f>::None
                        #(#resolve_arms)*
                };
                #(#alias_checks)*
                ::core::result::Result::Ok(())
            }
        }
    };

    // A present `Option` member with any absent cell errors rather than silently
    // dropping its term (which would surface as an opaque final-claim mismatch).
    let expected_final_claim_method = {
        let output_terms = plans.iter().map(|plan| {
            let id = &plan.ident;
            if plan.is_option {
                quote! {
                    if let ::core::option::Option::Some(__member) = self.#id.as_ref() {
                        let (
                            ::core::option::Option::Some(__coeff),
                            ::core::option::Option::Some(__input_points),
                            ::core::option::Option::Some(__output_values),
                            ::core::option::Option::Some(__output_points),
                            ::core::option::Option::Some(__challenges),
                        ) = (
                            coefficients.#id,
                            input_points.#id.as_ref(),
                            output_values.#id.as_ref(),
                            output_points.#id.as_ref(),
                            challenges.#id.as_ref(),
                        ) else {
                            return ::core::result::Result::Err(
                                #krate::VerifierError::StageClaimSumcheckFailed {
                                    stage: #base_lit.to_string(),
                                    reason: "present instance is missing a coefficient, claim, \
                                             point, or challenge cell for the final-claim fold"
                                        .to_string(),
                                },
                            );
                        };
                        __terms.push(__coeff * __member.expected_output(
                            __input_points,
                            __output_values,
                            __output_points,
                            __challenges,
                        )?);
                    }
                }
            } else {
                quote! {
                    __terms.push(coefficients.#id * self.#id.expected_output(
                        &input_points.#id,
                        &output_values.#id,
                        &output_points.#id,
                        &challenges.#id,
                    )?);
                }
            }
        });
        quote! {
            /// Fold the native member outputs with the batching coefficients
            /// and the padding scales from [`Self::derive_opening_points`].
            ///
            /// Derive `output_points` with this batch and the challenge vector
            /// from the same sumcheck reduction.
            pub fn expected_final_claim(
                &self,
                coefficients: &#batching_coefficients_name<#f>,
                input_points: &#input_points_name<#f>,
                output_values: &#output_claims_name<#f>,
                output_points: &#output_points_name<#f>,
                challenges: &#challenges_name<#f>,
            ) -> ::core::result::Result<#f, #krate::VerifierError> {
                use #relations::ConcreteSumcheck as _;
                // The fold consumes the aliased wire copies, so their equality
                // with the canonical sources is enforced here, unskippably.
                self.validate_aliases(output_values)?;
                let mut __terms = ::std::vec::Vec::new();
                #(#output_terms)*
                let __expected: #f = if let ::core::option::Option::Some(__scales) =
                    output_points.padding_scales()
                {
                    if __terms.len() != __scales.len() {
                        return ::core::result::Result::Err(
                            #krate::VerifierError::StageClaimSumcheckFailed {
                                stage: #base_lit.to_string(),
                                reason: "final-claim terms do not match the batch members"
                                    .to_string(),
                            },
                        );
                    }
                    __terms.into_iter().zip(__scales)
                        .map(|(__term, &__scale)| __term * __scale).sum()
                } else {
                    __terms.into_iter().sum()
                };
                ::core::result::Result::Ok(__expected)
            }
        }
    };

    // An all-default `InputPoints` constructor for relations that read no input
    // opening points: each non-`Option` cell is `Default::default()`, each
    // `Option` cell tracks its member's presence (exactly the invariant the
    // generated drivers require).
    let empty_input_points_method = {
        let cell_inits = plans.iter().map(|plan| {
            let id = &plan.ident;
            if plan.is_option {
                quote!(#id: self.#id.as_ref().map(|_| ::core::default::Default::default()))
            } else {
                quote!(#id: ::core::default::Default::default())
            }
        });
        quote! {
            /// An all-default consumed-`InputPoints` aggregate for a stage whose
            /// relations read no input opening points: each non-`Option` cell is
            /// `Default::default()`, each `Option` cell tracks its member's presence.
            pub fn empty_input_points(&self) -> #input_points_name<#f> {
                #input_points_name {
                    #(#cell_inits,)*
                }
            }
        }
    };

    // The output-claim shape helpers: the total produced-opening count (for the ZK
    // commitment count) and a validator that the proof-supplied output claims match
    // the dims-derived expected shape. Both delegate per member to the generic
    // `relations` helpers; an `Option` member's presence guards run first (a stage
    // that curates its own shape checks calls `validate_member_presence` by hand —
    // stage 6b). Suppressed by `#[sumcheck_batch(no_output_shape)]` for a stage
    // whose wire shape is runtime-deduped (the count/validator would be wrong).
    let output_shape_methods = if options.no_output_shape {
        quote!()
    } else {
        let count_terms = plans.iter().map(|plan| {
            let id = &plan.ident;
            per_member(
                plan.is_option,
                &[(&member_ident, quote!(self.#id))],
                quote!(__count += __member.wire_output_openings().len();),
            )
        });
        let validate_checks = plans.iter().map(|plan| {
            let id = &plan.ident;
            let instance = &plan.instance;
            let shape = per_member(
                plan.is_option,
                &[
                    (&member_ident, quote!(self.#id)),
                    (&claims_ident, quote!(claims.#id)),
                ],
                quote! {
                    #relations::validate_member_output_shape::<#f, #instance>(
                        __member, __claims,
                    )?;
                },
            );
            if plan.is_option {
                quote! {
                    #relations::validate_member_presence::<#f, #instance>(
                        self.#id.as_ref(),
                        claims.#id.as_ref(),
                    )?;
                    #shape
                }
            } else {
                shape
            }
        });
        quote! {
            /// The total number of absorbed/committed opening claims across the
            /// batch (each member's `ConcreteSumcheck::wire_output_openings`),
            /// e.g. the committed-output-claim count.
            pub fn output_claim_count(&self) -> usize {
                use #relations::ConcreteSumcheck as _;
                let mut __count = 0usize;
                #(#count_terms)*
                __count
            }

            /// Assert the proof-supplied output claims match the expected shape: per
            /// member, the provided `canonical_order` id-set (minus the member's
            /// aliased openings) equals the relation's
            /// `ConcreteSumcheck::wire_output_openings`; an `Option` member's claim
            /// presence must agree with the instance's.
            pub fn validate_output_claims(
                &self,
                claims: &#output_claims_name<#f>,
            ) -> ::core::result::Result<(), #krate::VerifierError> {
                #(#validate_checks)*
                ::core::result::Result::Ok(())
            }
        }
    };

    // Suppressed by `#[sumcheck_batch(no_draw_challenges)]`: a stage whose member
    // challenges have stage-level provenance (shared squeezes, pre-batch draws,
    // value re-rolls) hand-assembles its challenge aggregate, and a generated
    // per-member draw would squeeze at the wrong transcript position if ever
    // called — so it must not exist to be miscalled.
    let draw_challenges_method = if options.no_draw_challenges {
        quote!()
    } else {
        quote! {
            /// Draw each instance's Fiat-Shamir challenges in declaration order,
            /// assembling the stage's challenge aggregate. Members with no
            /// challenges draw nothing; `Option` members draw only when present.
            /// This single-sources the stage's inline per-instance draw, so its
            /// Fiat-Shamir order follows member declaration order.
            pub fn draw_challenges<__T: ::jolt_transcript::FieldTranscript<#f>>(
                &self,
                transcript: &mut __T,
            ) -> ::core::result::Result<#challenges_name<#f>, #krate::VerifierError> {
                use #relations::ConcreteSumcheck as _;
                ::core::result::Result::Ok(#challenges_name {
                    #(#draw_fields,)*
                })
            }
        }
    };

    // The generated absorb plumbing, on the source `StageNSumchecks` struct (it
    // consults each member's `aliased_output_openings` skip-set, an instance
    // method). Gated out when the stage opts in to
    // `#[sumcheck_batch(no_opening_values)]`, in which case the stage supplies
    // its own absorb (e.g. one whose order interleaves members, or whose dedup is
    // runtime point-driven).
    let absorb_methods = if options.no_opening_values {
        quote!()
    } else {
        quote! {
            /// Produced opening scalars in canonical order — member declaration
            /// order, each member's claims in its `canonical_order` — skipping
            /// each member's aliased openings (absorbed once via their canonical
            /// source relation). This is the Fiat-Shamir order and MUST match the
            /// prover's commitment order.
            pub fn opening_values(&self, claims: &#output_claims_name<#f>) -> ::std::vec::Vec<#f> {
                let mut __values = ::std::vec::Vec::new();
                #(#opening_extends)*
                __values
            }

            /// Append every absorbed opening to the transcript in canonical order,
            /// matching the prover's commitment order. The generated output
            /// struct fixes the value count, so no count word is absorbed.
            pub fn append_output_claims<__T: ::jolt_transcript::Transcript>(
                &self,
                transcript: &mut __T,
                claims: &#output_claims_name<#f>,
            ) {
                ::jolt_transcript::PrivateChannel::append_private(
                    transcript,
                    &self.opening_values(claims),
                );
            }
        }
    };

    // The prover-facing single-sourcing handoff: an inert, exported callback
    // macro carrying this batch's declaration — member names, relation paths
    // (generics stripped; the consumer re-applies its own field parameter),
    // presence, the stage's error-attribution label (the same `#base_lit` the
    // generated verify drivers use, so both fronts attribute batch-level
    // sumcheck errors identically), the aggregate type names, and the
    // output-shape flag — as a structured token list forwarded to a
    // caller-chosen macro. `jolt-prover`'s `impl_stage_prover` expands its
    // `StageProver`/`KernelSource` impls from it, so no stage's member list,
    // order, or presence is ever restated.
    // Tokens resolve at the consumer's invocation site (which imports the
    // batch's relation and aggregate names); extra invocation tokens (e.g. a
    // curation override) are forwarded ahead of the list.
    let members_macro = {
        let macro_name = format_ident!("{}_members", snake_case(&name.to_string()));
        let macro_doc = format!(
            "The member-list callback macro for [`{name}`], emitted by \
             `#[derive(SumcheckBatch)]`: forwards the batch's declaration (member names, \
             relation paths, presence, stage label, aggregate names, output-shape flag) to a \
             caller-chosen macro. See `specs/prover-stage-drivers.md`."
        );
        let shape = if options.no_output_shape {
            format_ident!("unchecked")
        } else {
            format_ident!("checked")
        };
        let member_entries = plans
            .iter()
            .map(|plan| {
                let id = &plan.ident;
                let relation = relation_path(&plan.instance)?;
                let presence = if plan.is_option {
                    format_ident!("optional")
                } else {
                    format_ident!("required")
                };
                Ok(quote! {
                    { name: #id, relation: #relation, presence: #presence },
                })
            })
            .collect::<SynResult<Vec<_>>>()?;
        quote! {
            #[doc = #macro_doc]
            #[macro_export]
            macro_rules! #macro_name {
                ($cb:ident $($extra:tt)*) => {
                    $cb! {
                        $($extra)*
                        batch = #name,
                        label = #base_lit,
                        aggregates = {
                            input_claims = #input_claims_name,
                            input_points = #input_points_name,
                            output_claims = #output_claims_name,
                            output_points = #output_points_name,
                            challenges = #challenges_name,
                        },
                        shape = #shape,
                        members = [
                            #(#member_entries)*
                        ]
                    }
                };
            }
        }
    };

    let driver_impl = quote! {
        impl<#f: ::jolt_field::JoltField> #name<#f> {
            #draw_challenges_method

            #degree_schedule_method
            #begin_batch_method
            #verify_clear_method
            #verify_zk_method
            #derive_points_method
            #validate_aliases_method
            #expected_final_claim_method
            #output_shape_methods
            #empty_input_points_method
            #absorb_methods
        }
    };

    // Each opening cell instantiation is its own concrete aggregate: `*Claims`
    // holds the wire *values* (`Inputs<F>` / `Outputs<F>`); `*Points` holds the
    // derived opening points (`Inputs<Vec<F>>` / `Outputs<Vec<F>>`). Only the
    // `OutputClaims` (values) aggregate is serialized (the wire form), so it alone
    // derives serde. `F: JoltField` does not imply the serde traits, so the bounds are
    // spelled explicitly (the workspace convention for claim structs), fully
    // qualified so call sites need no serde imports.
    let serialize_bound = format!("{f}: ::serde::Serialize");
    let deserialize_bound = format!("{f}: for<'a> ::serde::Deserialize<'a>");

    Ok(quote! {
        #[derive(Clone, Debug, PartialEq, Eq)]
        #vis struct #input_claims_name<#f: ::jolt_field::JoltField> {
            #(#input_claims_fields,)*
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        #vis struct #input_points_name<#f: ::jolt_field::JoltField> {
            #(#input_points_fields,)*
        }

        // The `allocative` cfg_attr resolves against the EXPANDING crate's
        // feature set: any crate deriving `SumcheckBatch` with an
        // `allocative` feature must make its members' claim structs
        // `Allocative` under that feature (the profile harness's per-stage
        // heap flamegraphs visit these aggregates).
        #[derive(Clone, Debug, PartialEq, Eq, ::serde::Serialize, ::serde::Deserialize)]
        #[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
        #[serde(bound(serialize = #serialize_bound, deserialize = #deserialize_bound))]
        #vis struct #output_claims_name<#f: ::jolt_field::JoltField> {
            #(#output_claims_fields,)*
        }

        /// Read-only member opening points paired with their padding scales.
        /// Use the entire aggregate from one batch and one sumcheck reduction.
        #[derive(Clone, Debug, PartialEq, Eq)]
        #[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
        #vis struct #output_points_name<#f: ::jolt_field::JoltField>(
            #output_points_module::Storage<#output_point_cells_name<#f>, #f>,
        );

        /// Member cells exposed by shared reference from the opening-point aggregate.
        #[derive(Clone, Debug, PartialEq, Eq)]
        #[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
        #vis struct #output_point_cells_name<#f: ::jolt_field::JoltField> {
            #(#output_points_fields,)*
        }

        mod #output_points_module {
            #[derive(Clone, Debug, PartialEq, Eq)]
            #[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
            pub(super) struct Storage<Cells, F> {
                cells: Cells,
                scales: ::core::option::Option<::std::vec::Vec<F>>,
            }

            impl<Cells, F> Storage<Cells, F> {
                pub(super) fn new(
                    cells: Cells,
                    scales: ::core::option::Option<::std::vec::Vec<F>>,
                ) -> Self {
                    Self { cells, scales }
                }

                pub(super) fn cells(&self) -> &Cells {
                    &self.cells
                }

                pub(super) fn padding_scales(&self) -> ::core::option::Option<&[F]> {
                    self.scales.as_deref()
                }
            }
        }

        impl<#f: ::jolt_field::JoltField> ::core::ops::Deref for #output_points_name<#f> {
            type Target = #output_point_cells_name<#f>;

            fn deref(&self) -> &Self::Target {
                self.0.cells()
            }
        }

        impl<#f: ::jolt_field::JoltField> #output_points_name<#f> {
            fn padding_scales(&self) -> ::core::option::Option<&[#f]> {
                self.0.padding_scales()
            }
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        #[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
        #vis struct #challenges_name<#f: ::jolt_field::JoltField> {
            #(#challenge_fields,)*
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        #vis struct #batching_coefficients_name<#f: ::jolt_field::JoltField> {
            #(#batching_coefficient_fields,)*
        }

        #members_macro

        #driver_impl
    })
}

#[derive(Default)]
struct StageOptions {
    /// `#[sumcheck_batch(no_opening_values)]`: skip emitting the generated
    /// `opening_values` / `append_output_claims` absorb methods so the stage can
    /// supply its own (a member-interleaved order or a runtime point-driven dedup).
    no_opening_values: bool,
    /// `#[sumcheck_batch(no_output_shape)]`: skip emitting `output_claim_count` and
    /// `validate_output_claims` (which derive the expected output-claim shape from
    /// each member's `wire_output_openings`) for a stage whose wire shape is not
    /// statically derivable (a runtime point-driven dedup) — the count/validator
    /// would be wrong there, so they must not exist to be miscalled.
    no_output_shape: bool,
    /// `#[sumcheck_batch(no_draw_challenges)]`: skip emitting the generated
    /// `draw_challenges` for a stage whose member challenges have stage-level
    /// provenance (shared squeezes, pre-batch draws, value re-rolls) — calling a
    /// per-member draw there would squeeze at the wrong transcript position, so
    /// the method must not exist to be miscalled.
    no_draw_challenges: bool,
    scheduled_width: Option<bool>,
    /// `#[sumcheck_batch(crate = "...")]`: the path the generated code names
    /// `jolt-verifier` by (serde's `crate` attribute shape). `None` means the
    /// absolute `::jolt_verifier` default; the defining crate passes
    /// `"crate"`. Never applied to the emitted member-list callback macro,
    /// whose tokens resolve at the (cross-crate) invocation site.
    krate: Option<Path>,
}

impl StageOptions {
    fn parse(attrs: &[Attribute]) -> SynResult<Self> {
        let mut options = StageOptions::default();
        for attr in attrs {
            if !attr.path().is_ident("sumcheck_batch") {
                continue;
            }
            let flags = attr.parse_args_with(
                syn::punctuated::Punctuated::<Meta, Token![,]>::parse_terminated,
            )?;
            for flag in flags {
                if let Meta::NameValue(name_value) = &flag {
                    if name_value.path.is_ident("crate") {
                        options.krate = Some(parse_crate_path(name_value)?);
                        continue;
                    }
                    if name_value.path.is_ident("round_encoding") {
                        if options.scheduled_width.is_some() {
                            return Err(Error::new_spanned(
                                &name_value.path,
                                "duplicate `round_encoding` setting",
                            ));
                        }
                        options.scheduled_width = Some(parse_round_encoding(name_value)?);
                        continue;
                    }
                }
                let Meta::Path(path) = &flag else {
                    return Err(Error::new_spanned(
                        &flag,
                        "expected a bare `sumcheck_batch` flag (e.g. `no_opening_values`) or \
                         a `crate` or `round_encoding` setting",
                    ));
                };
                if path.is_ident("no_opening_values") {
                    options.no_opening_values = true;
                } else if path.is_ident("no_output_shape") {
                    options.no_output_shape = true;
                } else if path.is_ident("no_draw_challenges") {
                    options.no_draw_challenges = true;
                } else {
                    return Err(Error::new_spanned(
                        path,
                        "unknown `sumcheck_batch` flag (supported: `no_opening_values`, \
                         `no_output_shape`, `no_draw_challenges`, `crate`, `round_encoding`)",
                    ));
                }
            }
        }
        Ok(options)
    }
}

fn parse_round_encoding(name_value: &MetaNameValue) -> SynResult<bool> {
    if let Expr::Lit(ExprLit {
        lit: Lit::Str(lit), ..
    }) = &name_value.value
    {
        match lit.value().as_str() {
            "scheduled_width" => return Ok(true),
            "count_prefixed" => return Ok(false),
            _ => {}
        }
    }
    Err(Error::new_spanned(
        &name_value.value,
        "expected round_encoding = \"count_prefixed\" or \"scheduled_width\"",
    ))
}

/// Parse the serde-style `crate = "..."` value: a string literal holding the
/// path the generated code names the defining crate by (`"crate"` in
/// `jolt-verifier` itself, a re-export path in a wrapping crate).
fn parse_crate_path(name_value: &MetaNameValue) -> SynResult<Path> {
    let Expr::Lit(ExprLit {
        lit: Lit::Str(lit), ..
    }) = &name_value.value
    else {
        return Err(Error::new_spanned(
            &name_value.value,
            "expected a string literal path, e.g. `crate = \"crate\"`",
        ));
    };
    lit.parse()
}

/// The macro supports exactly one generic type parameter (the field `F`,
/// returned): no extra generics, no lifetimes/consts, and no where-clause (any
/// of which the generated aggregates would silently drop). Reject anything else
/// with a clear error rather than binding the wrong `F` or emitting wrong
/// projections.
fn validated_field_param(generics: &Generics) -> SynResult<Ident> {
    if let Some(where_clause) = &generics.where_clause {
        return Err(Error::new_spanned(
            where_clause,
            "SumcheckBatch does not support a where-clause on the source struct",
        ));
    }
    match generics.params.iter().collect::<Vec<_>>().as_slice() {
        [GenericParam::Type(param)] => Ok(param.ident.clone()),
        _ => Err(Error::new_spanned(
            generics,
            "SumcheckBatch requires exactly one generic type parameter (the field `F`)",
        )),
    }
}

fn named_fields(data: &Data, span: Span) -> SynResult<Vec<Field>> {
    match data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => Ok(fields.named.iter().cloned().collect()),
            _ => Err(Error::new(
                span,
                "SumcheckBatch requires a struct with named fields",
            )),
        },
        _ => Err(Error::new(
            span,
            "SumcheckBatch can only be derived for structs",
        )),
    }
}

fn plan_field(field: &Field) -> SynResult<InstanceField> {
    let ident = field
        .ident
        .clone()
        .ok_or_else(|| Error::new_spanned(field, "fields must be named"))?;
    let (is_option, instance) = match option_inner(&field.ty) {
        Some(inner) => (true, inner.clone()),
        None => (false, field.ty.clone()),
    };
    Ok(InstanceField {
        ident,
        instance,
        is_option,
    })
}

fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (index, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if index != 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

/// The relation path of a member field with its generic arguments stripped
/// (`SpartanShift<F>` → `SpartanShift`): the consumer macro re-applies its own
/// field-type parameter, so the emitted token needs no hygiene agreement on
/// the parameter name.
fn relation_path(instance: &Type) -> SynResult<Path> {
    let Type::Path(path) = instance else {
        return Err(Error::new_spanned(
            instance,
            "SumcheckBatch member types must be paths",
        ));
    };
    let mut path = path.path.clone();
    if let Some(segment) = path.segments.last_mut() {
        segment.arguments = PathArguments::None;
    }
    Ok(path)
}

fn option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.last()?;
    if segment.ident != "Option" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    args.args.iter().find_map(|arg| match arg {
        GenericArgument::Type(ty) => Some(ty),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use syn::parse_quote;

    use super::expand;

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "the derive must reject the duplicate setting"
    )]
    fn derive_rejects_duplicate_round_encoding() {
        let input = parse_quote! {
            #[sumcheck_batch(round_encoding = "count_prefixed")]
            #[sumcheck_batch(round_encoding = "scheduled_width")]
            struct ExampleSumchecks<F> {
                member: ExampleMember<F>,
            }
        };
        let error = expand(input).expect_err("duplicate round encoding");
        assert_eq!(error.to_string(), "duplicate `round_encoding` setting");
    }
}
