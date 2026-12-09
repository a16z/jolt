//! Derive macros generating the opening-claim plumbing for Jolt relations.
//!
//! These derives operate on a single relation's claim struct. They emit the
//! per-struct encode/resolve impls so that the canonical opening **order** is
//! single-sourced from the struct's field declaration order (rather than
//! hand-written, where copies drift). They generate impls
//! of the claim traits. By default, the generated code refers to those traits
//! through `::jolt_claims` and the field trait through `::jolt_field::JoltField`.
//!
//! The claim struct is generic over an opening *cell*, instantiated at `F` (the
//! serialized wire value), `Vec<F>` (the verifier-derived opening point), or
//! any cell pair `__A`/`__B` mapped via `MapCells`. Each derive emits the value
//! resolver (`OutputClaims` / `InputClaims`) on the `F` form and per-field
//! point accessors on the `Vec<F>` form, and `#[derive(OutputClaims)]` also
//! emits `MapCells` over any cell pair, so one struct definition serves every
//! cell form with no `GetValue` / `GetPoint` cell trait indirection.
//!
//! ## `#[derive(OutputClaims)]`
//!
//! For a relation's *produced*-claim struct. Requires a struct-level
//! `#[relation(RelationVariant)]` (the owning `JoltRelationId`) when the struct
//! has leaf opening fields. Every field must be a leaf opening annotated with
//! `#[opening(..)]` (nested aggregates are rejected; aggregate carriers
//! implement `OutputClaims` and `MapCells` by hand). An `Option<C>` leaf is a
//! *conditional* opening: it contributes to `opening_values` /
//! `canonical_order` and resolves by id only when `Some` (used for advice /
//! committed-program openings that are present only in some proof
//! configurations).
//!
//! With the default claim contracts, also emits `MapCells<__A, __B, _>` over
//! any cell pair `__A`/`__B`. It visits each cell in canonical order with its
//! opening id and preserves `Vec` lengths and `Option` presence. A struct whose
//! fields are all plain scalar cells also gets `from_shared_point`, which
//! constructs the point form when all its produced openings share a point.
//!
//! ## `#[derive(InputClaims)]`
//!
//! For a relation's *consumed*-claim struct. Each leaf field carries its own
//! `from = ProducingRelation`, because consumed openings originate in several
//! upstream relations. `Option<C>` leaf fields resolve to the located value if
//! present; plain `C` fields resolve to `Some(value)`.
//!
//! ## `#[opening(..)]` field grammar (both derives)
//!
//! - `#[opening(VirtualVariant)]` — a virtual-polynomial opening.
//! - `#[opening(VirtualVariant(Payload::PATH))]` — a payload-carrying virtual
//!   variant, e.g. `#[opening(OpFlags(CircuitFlags::VirtualInstruction))]`. The
//!   payload tokens are emitted verbatim, so they must resolve at the derive
//!   site. For `#[derive(OutputClaims)]`, fixed payloads are also evaluated in
//!   an unbounded `impl ... for Carrier<()>` helper used by `MapCells<A, B>`,
//!   so they must denote a fixed opening independent of the cell type `C`
//!   (without relying on `JoltField` bounds on `Self`).
//! - `#[opening(committed = CommittedVariant)]` — a committed opening.
//! - `#[opening(trusted_advice)]` / `#[opening(untrusted_advice)]` — an advice
//!   opening.
//!
//! Arity is read from the field type, not the annotation. A `C` or `Option<C>`
//! field is a single opening: `Variant` must be a unit variant or a
//! payload-carrying variant (`OpFlags(CircuitFlags::VirtualInstruction)`). A
//! `Vec<C>` field is an indexed family: element `i` maps to `Variant(i)` for a
//! `usize`-indexed variant, e.g. `#[opening(LookupTableFlag)]` →
//! `LookupTableFlag(i)`. A payload-carrying variant is always scalar; a family
//! keyed by an enum is declared as one field per element (see
//! `OuterRemainderOutputClaims` / `BytecodeReadRafAddressPhaseInputClaims`).
//!
//! `InputClaims` leaves additionally take `, from = ProducingRelation`.
//!
//! ## `#[derive(SumcheckChallenges)]`
//!
//! For a relation's drawn Fiat-Shamir challenges. The struct is generic over the
//! field `F` directly (challenges carry no opening point, so there is no opening
//! *cell* / `GetValue` indirection — field values are read directly). Each field
//! carries `#[challenge(SubEnum::Variant)]` naming a challenge sub-enum *unit*
//! variant; the selected namespace supplies `ChallengeId::from(SubEnum::Variant)`
//! through its `From<SubEnum>` impls. Every field is a scalar `F`
//! (one drawn Fiat-Shamir scalar). A `Vec<F>` field is rejected (challenge sub-enum
//! variants are unit, so there is no indexed id), and an `Option<F>` field is
//! rejected (no relation draws a conditional challenge, and the `draw_challenges`
//! default treats every field as one unconditional `challenge`).
//!
//! Generates both halves of [`SumcheckChallenges`]: `resolve_challenge` (id →
//! value) and `from_transcript_values` (consume one drawn scalar per field in
//! declaration order, erroring if the stream runs dry).
//!
//! ## `#[protocol(..)]` (all three derives)
//!
//! Selects the protocol id namespace the emitted impls resolve against. The
//! claim traits are generic over their id type. The derives use the Jolt ids by
//! default or with `#[protocol(jolt)]`. Use `#[protocol(field_inline)]` for the
//! field-inline ids. Use `#[protocol(ids = some::path)]` to name a module that
//! resolves at the derive site. Only the Jolt namespace supports advice openings.
//!
//! For a custom module, define the items that the deriving struct uses.
//!
//! - `OpeningId: PartialEq + Debug` is a struct with accessible fields
//!   `polynomial: PolynomialId` and `relation: RelationId`. The derives build it
//!   with a struct literal and match it to get the index of a `Vec` leaf.
//!   Distinct opening cells within one resolver must have distinct `OpeningId`s.
//! - `RelationId` has a variant for each `#[relation(Rel)]` and `from = Rel`.
//! - `PolynomialId::Virtual` wraps a `VirtualPolynomial` variant, and
//!   `PolynomialId::Committed` wraps a `CommittedPolynomial` variant. Use the
//!   variant arity from the field grammar above.
//! - `ChallengeId: PartialEq` implements `From<S>` for the type `S` of each
//!   path named by a field's `#[challenge(..)]`. Distinct challenge fields within
//!   one resolver must convert to distinct `ChallengeId`s, including when their
//!   source types `S` differ.
//!
//! Using these structs as a relation's claims additionally requires the id
//! bounds and composite conversions of
//! `jolt_verifier::stages::relations::ConcreteSumcheck`.
//!
//! ## `#[claims(crate = "path")]` (all three derives)
//!
//! Selects the module that supplies the claim contracts for a crate defining its
//! own relations. The generated code uses that module for the claim traits,
//! their errors, and `JoltField`. The `#[protocol(..)]` attribute selects the
//! identifier namespace independently.
//! For `OutputClaims`, add `map_cells` inside `#[claims(..)]` when the selected
//! module also supplies `MapCells` and `__MapCellId`.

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

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::quote;
use syn::{
    ext::IdentExt, parse::ParseStream, parse_macro_input, Attribute, Data, DeriveInput, Error,
    Field, Fields, GenericParam, Generics, Ident, LitStr, Path, Result, Token, Type,
};

/// Owning relation comes from the struct-level `#[relation(..)]`.
#[proc_macro_derive(OutputClaims, attributes(relation, opening, protocol, claims))]
pub fn derive_output_claims(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_output(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Owning relation comes from each leaf field's `from = ..`.
#[proc_macro_derive(InputClaims, attributes(opening, protocol, claims))]
pub fn derive_input_claims(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_input(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Each field names its challenge via `#[challenge(SubEnum::Variant)]`; the id is
/// `ChallengeId::from(SubEnum::Variant)` in the selected protocol namespace.
#[proc_macro_derive(SumcheckChallenges, attributes(challenge, protocol, claims))]
pub fn derive_sumcheck_challenges(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_challenges(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// The protocol id namespace the emitted impls resolve against. Each namespace
/// names the id-family types of one module; the derives stay a single
/// implementation instantiated per namespace.
struct Namespace {
    opening_id: TokenStream2,
    /// The struct or struct-variant path of a polynomial opening, with fields
    /// `polynomial` and `relation`.
    polynomial_opening: TokenStream2,
    polynomial_id: TokenStream2,
    relation_id: TokenStream2,
    virtual_polynomial: TokenStream2,
    committed_polynomial: TokenStream2,
    challenge_id: TokenStream2,
    allows_advice: bool,
}

impl Namespace {
    fn jolt() -> Self {
        let module = quote!(::jolt_claims::protocols::jolt);
        Self {
            opening_id: quote!(#module::JoltOpeningId),
            polynomial_opening: quote!(#module::JoltOpeningId::Polynomial),
            polynomial_id: quote!(#module::JoltPolynomialId),
            relation_id: quote!(#module::JoltRelationId),
            virtual_polynomial: quote!(#module::JoltVirtualPolynomial),
            committed_polynomial: quote!(#module::JoltCommittedPolynomial),
            challenge_id: quote!(#module::JoltChallengeId),
            allows_advice: true,
        }
    }

    fn field_inline() -> Self {
        let module = quote!(::jolt_claims::protocols::field_inline);
        Self {
            opening_id: quote!(#module::FieldInlineOpeningId),
            polynomial_opening: quote!(#module::FieldInlineOpeningId::Polynomial),
            polynomial_id: quote!(#module::FieldInlinePolynomialId),
            relation_id: quote!(#module::FieldInlineRelationId),
            virtual_polynomial: quote!(#module::FieldInlineVirtualPolynomial),
            committed_polynomial: quote!(#module::FieldInlineCommittedPolynomial),
            challenge_id: quote!(#module::FieldInlineChallengeId),
            allows_advice: false,
        }
    }

    fn custom(path: &Path) -> Self {
        Self {
            opening_id: quote!(#path::OpeningId),
            polynomial_opening: quote!(#path::OpeningId),
            polynomial_id: quote!(#path::PolynomialId),
            relation_id: quote!(#path::RelationId),
            virtual_polynomial: quote!(#path::VirtualPolynomial),
            committed_polynomial: quote!(#path::CommittedPolynomial),
            challenge_id: quote!(#path::ChallengeId),
            allows_advice: false,
        }
    }
}

fn parse_namespace(attrs: &[Attribute]) -> Result<Namespace> {
    let mut selected = None;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("protocol")) {
        if selected.is_some() {
            return Err(Error::new_spanned(
                attr,
                "duplicate #[protocol(..)] attribute",
            ));
        }
        selected = Some(attr.parse_args_with(|input: ParseStream<'_>| {
            let ident = input.parse::<Ident>()?;
            match ident.to_string().as_str() {
                "jolt" => Ok(Namespace::jolt()),
                "field_inline" => Ok(Namespace::field_inline()),
                "ids" => {
                    let _: Token![=] = input.parse().map_err(|_| {
                        Error::new(ident.span(), "expected `ids = <path>` in #[protocol(..)]")
                    })?;
                    let path = Path::parse_mod_style(input)
                        .map_err(|error| Error::new(error.span(), "expected a module path after `ids =`"))?;
                    Ok(Namespace::custom(&path))
                }
                other if input.peek(Token![=]) => Err(Error::new(
                    ident.span(),
                    format!("unknown protocol key `{other}` (expected `ids`)"),
                )),
                other => Err(Error::new(
                    ident.span(),
                    format!("unknown protocol namespace `{other}` (expected `jolt`, `field_inline`, or `ids = <path>`)"),
                )),
            }
        })?);
    }
    Ok(selected.unwrap_or_else(Namespace::jolt))
}

struct Runtime {
    claims: TokenStream2,
    field_trait: TokenStream2,
    map_cells: bool,
}

fn parse_runtime(attrs: &[Attribute]) -> Result<Runtime> {
    let mut overrides = attrs.iter().filter(|attr| attr.path().is_ident("claims"));
    let Some(attr) = overrides.next() else {
        return Ok(Runtime {
            claims: quote!(::jolt_claims),
            field_trait: quote!(::jolt_field::JoltField),
            map_cells: true,
        });
    };
    if let Some(duplicate) = overrides.next() {
        return Err(Error::new_spanned(
            duplicate,
            "duplicate #[claims(..)] attribute",
        ));
    }
    attr.parse_args_with(|input: ParseStream<'_>| {
        let _: Token![crate] = input.parse()?;
        let _: Token![=] = input.parse()?;
        let path = input.parse::<LitStr>()?.parse_with(Path::parse_mod_style)?;
        let map_cells = if input.is_empty() {
            false
        } else {
            let _: Token![,] = input.parse()?;
            let option: Ident = input.parse()?;
            if option != "map_cells" {
                return Err(Error::new(option.span(), "expected `map_cells`"));
            }
            true
        };
        Ok(Runtime {
            claims: quote!(#path),
            field_trait: quote!(#path::JoltField),
            map_cells,
        })
    })
}

enum LeafKind {
    Virtual {
        variant: Path,
        payload: Option<TokenStream2>,
    },
    Committed(Ident),
    TrustedAdvice,
    UntrustedAdvice,
}

struct OpeningSpec {
    kind: LeafKind,
    from: Option<Ident>,
}

/// A leaf opening field: its identifier, arity, kind, and owning relation. Every
/// field of a claim struct must be a leaf `#[opening(..)]` — nested aggregates are
/// not supported (aggregate structs hand-write their encoders).
struct FieldPlan {
    ident: Ident,
    is_option: bool,
    is_many: bool,
    kind: LeafKind,
    relation: Ident,
}

fn named_fields(data: &Data, span: Span) -> Result<Vec<Field>> {
    match data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => Ok(fields.named.iter().cloned().collect()),
            _ => Err(Error::new(
                span,
                "OutputClaims/InputClaims require a struct with named fields",
            )),
        },
        _ => Err(Error::new(
            span,
            "OutputClaims/InputClaims can only be derived for structs",
        )),
    }
}

/// A claim struct must have exactly one generic type parameter (the opening
/// *cell*, conventionally `C`) and no lifetimes, consts, or where-clause.
/// `#[derive(OutputClaims)]` additionally requires `C` to be unbounded because
/// it instantiates the carrier at arbitrary cell types `__A` and `__B` for
/// `MapCells`; `#[derive(InputClaims)]` only instantiates at `F: JoltField`
/// and `Vec<F>`, so inline bounds on `C` remain accepted there.
fn ensure_single_cell_generic(generics: &Generics, require_unbounded: bool) -> Result<()> {
    match (
        generics.where_clause.as_ref(),
        generics.params.len(),
        generics.params.first(),
    ) {
        (None, 1, Some(GenericParam::Type(type_param)))
            if !require_unbounded || type_param.bounds.is_empty() =>
        {
            Ok(())
        }
        _ if require_unbounded => Err(Error::new_spanned(
            generics,
            "OutputClaims requires exactly one unbounded generic type parameter and no where clause (the opening cell, e.g. `<C>`)",
        )),
        _ => Err(Error::new_spanned(
            generics,
            "InputClaims requires exactly one generic type parameter and no where clause (the opening cell, e.g. `<C>`)",
        )),
    }
}

fn parse_struct_relation(attrs: &[Attribute]) -> Result<Option<Ident>> {
    let mut relation = None;
    for attr in attrs {
        if attr.path().is_ident("relation") {
            if relation.is_some() {
                return Err(Error::new_spanned(
                    attr,
                    "duplicate #[relation(..)] attribute",
                ));
            }
            relation = Some(attr.parse_args::<Ident>()?);
        }
    }
    Ok(relation)
}

fn opening_attr(field: &Field) -> Option<&Attribute> {
    field
        .attrs
        .iter()
        .find(|attr| attr.path().is_ident("opening"))
}

fn parse_opening(attr: &Attribute) -> Result<OpeningSpec> {
    let mut virtual_variant: Option<(Path, Option<TokenStream2>)> = None;
    let mut committed: Option<Ident> = None;
    let mut trusted_advice = false;
    let mut untrusted_advice = false;
    let mut from: Option<Ident> = None;

    attr.parse_nested_meta(|meta| {
        if meta.path.is_ident("committed") {
            committed = Some(meta.value()?.parse()?);
        } else if meta.path.is_ident("from") {
            from = Some(meta.value()?.parse()?);
        } else if meta.path.is_ident("trusted_advice") {
            trusted_advice = true;
        } else if meta.path.is_ident("untrusted_advice") {
            untrusted_advice = true;
        } else {
            // A virtual-polynomial variant: a bare `Variant`, or a payload-carrying
            // `Variant(payload::PATH)` such as
            // `OpFlags(CircuitFlags::VirtualInstruction)`. Consume the optional
            // payload group here so `parse_nested_meta` does not choke on it.
            let variant = meta.path.clone();
            let payload = if meta.input.peek(syn::token::Paren) {
                let content;
                syn::parenthesized!(content in meta.input);
                Some(content.parse::<TokenStream2>()?)
            } else {
                None
            };
            virtual_variant = Some((variant, payload));
        }
        Ok(())
    })?;

    let kinds = [
        virtual_variant.map(|(variant, payload)| LeafKind::Virtual { variant, payload }),
        committed.map(LeafKind::Committed),
        trusted_advice.then_some(LeafKind::TrustedAdvice),
        untrusted_advice.then_some(LeafKind::UntrustedAdvice),
    ];
    let mut selected = kinds.into_iter().flatten();
    let kind = selected
        .next()
        .ok_or_else(|| Error::new_spanned(attr, "#[opening(..)] must name one opening"))?;
    if selected.next().is_some() {
        return Err(Error::new_spanned(
            attr,
            "#[opening(..)] must name exactly one opening",
        ));
    }

    Ok(OpeningSpec { kind, from })
}

fn type_named(ty: &Type, ident: &str) -> bool {
    let Type::Path(path) = ty else {
        return false;
    };
    path.path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == ident)
}

fn is_option_type(ty: &Type) -> bool {
    type_named(ty, "Option")
}

fn is_vec_type(ty: &Type) -> bool {
    type_named(ty, "Vec")
}

fn plan_field(
    field: &Field,
    struct_relation: Option<&Ident>,
    namespace: &Namespace,
) -> Result<FieldPlan> {
    let ident = field
        .ident
        .clone()
        .ok_or_else(|| Error::new_spanned(field, "fields must be named"))?;
    let attr = opening_attr(field).ok_or_else(|| {
        Error::new_spanned(
            field,
            "every field needs an #[opening(..)] annotation (nested aggregates are not supported)",
        )
    })?;
    let spec = parse_opening(attr)?;
    if !namespace.allows_advice
        && matches!(
            spec.kind,
            LeafKind::TrustedAdvice | LeafKind::UntrustedAdvice
        )
    {
        return Err(Error::new_spanned(
            attr,
            "advice openings are jolt-protocol ids; this protocol namespace has no advice variant",
        ));
    }
    let relation = match (struct_relation, spec.from) {
        (Some(relation), None) => relation.clone(),
        (Some(_), Some(from)) => {
            return Err(Error::new_spanned(
                from,
                "`from = ..` is only used by InputClaims; OutputClaims uses #[relation(..)]",
            ));
        }
        (None, Some(from)) => from,
        (None, None) => {
            return Err(Error::new_spanned(
                attr,
                "missing `from = ProducingRelation` on an input opening (or missing struct-level #[relation(..)] for an output opening)",
            ));
        }
    };
    let is_many = is_vec_type(&field.ty);
    if is_many
        && matches!(
            spec.kind,
            LeafKind::TrustedAdvice | LeafKind::UntrustedAdvice
        )
    {
        return Err(Error::new_spanned(
            &field.ty,
            "advice openings are scalar; a `Vec` advice field has no indexed id",
        ));
    }
    if is_many
        && matches!(
            &spec.kind,
            LeafKind::Virtual {
                payload: Some(_),
                ..
            }
        )
    {
        return Err(Error::new_spanned(
            &field.ty,
            "per-element payload arrays (e.g. `OpFlags(CIRCUIT_FLAGS)` on a `Vec`) are not \
             supported; declare one field per element instead",
        ));
    }
    Ok(FieldPlan {
        ident,
        is_option: is_option_type(&field.ty),
        is_many,
        kind: spec.kind,
        relation,
    })
}

fn id_expr(
    ns: &Namespace,
    kind: &LeafKind,
    relation: &Ident,
    index: Option<TokenStream2>,
) -> TokenStream2 {
    let opening_id = &ns.opening_id;
    let polynomial_opening = &ns.polynomial_opening;
    let polynomial_id = &ns.polynomial_id;
    let relation_id = &ns.relation_id;
    let virtual_polynomial = &ns.virtual_polynomial;
    let committed_polynomial = &ns.committed_polynomial;
    let rel = quote!(#relation_id::#relation);
    match kind {
        LeafKind::Virtual { variant, payload } => {
            let polynomial = match (index, payload) {
                // A payload-carrying variant is always scalar; the `Vec`+payload
                // combination is rejected in `plan_field`.
                (Some(_), Some(_)) => {
                    unreachable!("Vec fields with payload annotations are rejected in plan_field")
                }
                (Some(index), None) => quote!(#virtual_polynomial::#variant(#index)),
                (None, Some(payload)) => quote!(#virtual_polynomial::#variant(#payload)),
                (None, None) => quote!(#virtual_polynomial::#variant),
            };
            quote!(#polynomial_opening { polynomial: #polynomial_id::Virtual(#polynomial), relation: #rel })
        }
        LeafKind::Committed(variant) => {
            let polynomial = if let Some(index) = index {
                quote!(#committed_polynomial::#variant(#index))
            } else {
                quote!(#committed_polynomial::#variant)
            };
            quote!(#polynomial_opening { polynomial: #polynomial_id::Committed(#polynomial), relation: #rel })
        }
        LeafKind::TrustedAdvice => quote!(#opening_id::TrustedAdvice { relation: #rel }),
        LeafKind::UntrustedAdvice => quote!(#opening_id::UntrustedAdvice { relation: #rel }),
    }
}

fn non_colliding_ident(base: &str, avoid: &mut BTreeSet<String>) -> Ident {
    let mut name = base.to_owned();
    while avoid.contains(&name) {
        name.push('_');
    }
    let _ = avoid.insert(name.clone());
    Ident::new(&name, Span::mixed_site())
}

fn expand_output(input: DeriveInput) -> Result<TokenStream2> {
    let name = &input.ident;
    ensure_single_cell_generic(&input.generics, true)?;
    let namespace = parse_namespace(&input.attrs)?;
    let Runtime {
        claims,
        field_trait,
        map_cells,
    } = parse_runtime(&input.attrs)?;
    let struct_relation = parse_struct_relation(&input.attrs)?;
    let fields = named_fields(&input.data, name.span())?;
    let plans = fields
        .iter()
        .map(|field| plan_field(field, struct_relation.as_ref(), &namespace))
        .collect::<Result<Vec<_>>>()?;

    let id_ty = namespace.opening_id.clone();
    // `order_chains` lists each leaf's id (per `Vec` element, per `Some` `Option`) in
    // field-declaration order, so it lists exactly the ids `resolve_output` hits.
    // `OutputClaims::opening_values` reconstructs the values from this order via
    // `resolve_output`, so the canonical order is single-sourced here.
    let mut order_chains = Vec::new();
    let mut value_chains = Vec::new();
    let mut resolve_arms = Vec::new();
    let mut construct_fields = Vec::new();
    // Field initializers for `MapCells`, in declaration order (struct literal
    // fields evaluate in written order, so cells are visited canonically).
    let mut map_fields = Vec::new();
    // Fixed-opening ID impls on `#claims::__MapCellId<INDEX, #id_ty>`
    // for `#name<()>` emitted directly at item scope (zero local trait, type
    // parameter, or value names in payload scope, with `Self = #name<()>`).
    let mut map_id_impls = Vec::new();
    let mut avoid = BTreeSet::from([name.unraw().to_string()]);
    let map_a = non_colliding_ident("__A", &mut avoid);
    let map_b = non_colliding_ident("__B", &mut avoid);
    let map_e = non_colliding_ident("__E", &mut avoid);
    let map_f = non_colliding_ident("__jolt_map_f", &mut avoid);
    let map_cell = non_colliding_ident("__jolt_map_cell", &mut avoid);
    let map_index = non_colliding_ident("__jolt_map_index", &mut avoid);

    for (field_idx, plan) in plans.iter().enumerate() {
        let FieldPlan {
            ident,
            is_option,
            is_many,
            kind,
            relation,
        } = plan;
        if *is_many {
            let id = id_expr(&namespace, kind, relation, Some(quote!(index)));
            let map_id = id_expr(&namespace, kind, relation, Some(quote!(#map_index)));
            order_chains.push(quote!(.chain(self.#ident.iter().enumerate().map(|(index, _)| #id))));
            map_fields.push(quote! {
                #ident: self
                    .#ident
                    .iter()
                    .enumerate()
                    .map(|(#map_index, #map_cell)| #map_f(&#map_id, #map_cell))
                    .collect::<::core::result::Result<::std::vec::Vec<_>, #map_e>>()?,
            });
            value_chains.push(quote!(.chain(self.#ident.iter().copied())));
            resolve_arms.push(quote! {
                if let #id = *id {
                    if let ::core::option::Option::Some(__value) = self.#ident.get(index) {
                        return ::core::option::Option::Some(*__value);
                    }
                }
            });
            construct_fields.push(quote! {
                #ident: {
                    let mut __values = ::std::vec::Vec::new();
                    let mut index = 0usize;
                    while let ::core::option::Option::Some(__value) = resolve(&#id) {
                        __values.push(__value);
                        index += 1;
                    }
                    __values
                },
            });
        } else if *is_option {
            let id = id_expr(&namespace, kind, relation, None);
            map_id_impls.push(quote! {
                impl #claims::__MapCellId<#field_idx, #id_ty> for #name<()> {
                    fn id() -> #id_ty { #id }
                }
            });
            order_chains.push(quote!(.chain(self.#ident.as_ref().map(|_| #id))));
            map_fields.push(quote! {
                #ident: self
                    .#ident
                    .as_ref()
                    .map(|#map_cell| {
                        #map_f(
                            &<#name<()> as #claims::__MapCellId<#field_idx, #id_ty>>::id(),
                            #map_cell,
                        )
                    })
                    .transpose()?,
            });
            value_chains.push(quote!(.chain(self.#ident.iter().copied())));
            resolve_arms.push(quote! {
                if let ::core::option::Option::Some(__value) = &self.#ident {
                    if *id == (#id) {
                        return ::core::option::Option::Some(*__value);
                    }
                }
            });
            construct_fields.push(quote!(#ident: resolve(&#id),));
        } else {
            let id = id_expr(&namespace, kind, relation, None);
            map_id_impls.push(quote! {
                impl #claims::__MapCellId<#field_idx, #id_ty> for #name<()> {
                    fn id() -> #id_ty { #id }
                }
            });
            order_chains.push(quote!(.chain(::core::iter::once(#id))));
            map_fields.push(quote! {
                #ident: #map_f(
                    &<#name<()> as #claims::__MapCellId<#field_idx, #id_ty>>::id(),
                    &self.#ident,
                )?,
            });
            value_chains.push(quote!(.chain(::core::iter::once(self.#ident))));
            resolve_arms.push(quote! {
                if *id == (#id) {
                    return ::core::option::Option::Some(self.#ident);
                }
            });
            construct_fields.push(quote! {
                #ident: {
                    let __id = #id;
                    match resolve(&__id) {
                        ::core::option::Option::Some(__value) => __value,
                        ::core::option::Option::None => {
                            return ::core::result::Result::Err(
                                #claims::MissingOpeningValue { id: __id },
                            );
                        }
                    }
                },
            });
        }
    }

    let point_accessors = plans.iter().map(point_accessor);
    // The shared-point constructor exists only for the all-scalar shape: a `Vec`
    // family or `Option` leaf has no single "every opening at one point" form.
    let from_shared_point = (!plans.is_empty()
        && plans.iter().all(|plan| !plan.is_many && !plan.is_option))
    .then(|| {
        let fields = plans.iter().enumerate().map(|(index, plan)| {
            let ident = &plan.ident;
            if index + 1 == plans.len() {
                quote!(#ident: point,)
            } else {
                quote!(#ident: point.clone(),)
            }
        });
        quote! {
            /// Every produced opening at the one shared opening `point` — the
            /// point form of a relation whose produced openings all open at a
            /// single derived point. Its `derive_opening_points` builds the
            /// struct here, so the field enumeration stays owned by this derive
            /// instead of a hand-written struct literal.
            pub fn from_shared_point(point: ::std::vec::Vec<F>) -> Self {
                Self { #(#fields)* }
            }
        }
    });

    let map_cells_impl = map_cells.then(|| {
        quote! {
            #(#map_id_impls)*

            const _: () = {
                // Underscore-prefixed `fn` items silence `dead_code` without
                // emitting lint attributes (safe under `#![forbid(dead_code)]`)
                // and shadow ambient value-namespace imports (unit variants or
                // constants) so the parameter/closure bindings below cannot
                // trigger E0308/E0530. Fixed opening payloads already resolved
                // in the zero-generic `#claims::__MapCellId` impls above.
                fn #map_f() {}
                fn #map_cell() {}
                fn #map_index() {}

                impl<#map_a, #map_b> #claims::MapCells<#map_a, #map_b, #id_ty> for #name<#map_a> {
                    type Mapped = #name<#map_b>;

                    fn try_map_cells<#map_e>(
                        &self,
                        #map_f: &mut impl ::core::ops::FnMut(&#id_ty, &#map_a) -> ::core::result::Result<#map_b, #map_e>,
                    ) -> ::core::result::Result<#name<#map_b>, #map_e> {
                        ::core::result::Result::Ok(#name {
                            #(#map_fields)*
                        })
                    }
                }
            };
        }
    });

    Ok(quote! {
        impl<F: #field_trait> #claims::OutputClaims<F, #id_ty> for #name<F> {
            fn canonical_order(&self) -> ::std::vec::Vec<#id_ty> {
                ::core::iter::empty::<#id_ty>()
                    #(#order_chains)*
                    .collect()
            }

            // The same field walk as `canonical_order`, reading values: the
            // trait default resolves every id through `resolve_output`, a
            // linear scan per id that a verifier with `Vec` families pays
            // quadratically.
            fn opening_values(&self) -> ::std::vec::Vec<F> {
                ::core::iter::empty::<F>()
                    #(#value_chains)*
                    .collect()
            }

            fn resolve_output(
                &self,
                id: &#id_ty,
            ) -> ::core::option::Option<F> {
                #(#resolve_arms)*
                ::core::option::Option::None
            }

            fn from_opening_values(
                mut resolve: impl ::core::ops::FnMut(&#id_ty) -> ::core::option::Option<F>,
            ) -> ::core::result::Result<Self, #claims::MissingOpeningValue<#id_ty>> {
                ::core::result::Result::Ok(Self {
                    #(#construct_fields)*
                })
            }
        }

        #map_cells_impl

        impl<F: #field_trait> #name<::std::vec::Vec<F>> {
            #from_shared_point
            #(#point_accessors)*
        }
    })
}

fn point_accessor(plan: &FieldPlan) -> TokenStream2 {
    let ident = &plan.ident;
    if plan.is_many {
        quote! {
            pub fn #ident(&self) -> &[::std::vec::Vec<F>] {
                &self.#ident
            }
        }
    } else if plan.is_option {
        quote! {
            pub fn #ident(&self) -> ::core::option::Option<&[F]> {
                self.#ident.as_deref()
            }
        }
    } else {
        quote! {
            pub fn #ident(&self) -> &[F] {
                &self.#ident
            }
        }
    }
}

fn expand_input(input: DeriveInput) -> Result<TokenStream2> {
    let name = &input.ident;
    ensure_single_cell_generic(&input.generics, false)?;
    let namespace = parse_namespace(&input.attrs)?;
    let Runtime {
        claims,
        field_trait,
        ..
    } = parse_runtime(&input.attrs)?;
    let fields = named_fields(&input.data, name.span())?;
    let plans = fields
        .iter()
        .map(|field| plan_field(field, None, &namespace))
        .collect::<Result<Vec<_>>>()?;

    let id_ty = namespace.opening_id.clone();
    let mut resolve_arms = Vec::new();
    // Mirrors the resolve iteration (id per leaf, per `Vec` element, per `Some`
    // `Option`), so `canonical_order()` lists exactly the ids `resolve_input`
    // would hit, in field-declaration order.
    let mut order_chains = Vec::new();
    for plan in &plans {
        let FieldPlan {
            ident,
            is_option,
            is_many,
            kind,
            relation,
        } = plan;
        if *is_many {
            let id = id_expr(&namespace, kind, relation, Some(quote!(index)));
            order_chains.push(quote!(.chain(self.#ident.iter().enumerate().map(|(index, _)| #id))));
            resolve_arms.push(quote! {
                if let #id = *id {
                    if let ::core::option::Option::Some(__value) = self.#ident.get(index) {
                        return ::core::option::Option::Some(*__value);
                    }
                }
            });
        } else {
            let id = id_expr(&namespace, kind, relation, None);
            if *is_option {
                order_chains.push(quote!(.chain(self.#ident.as_ref().map(|_| #id))));
            } else {
                order_chains.push(quote!(.chain(::core::iter::once(#id))));
            }
            let hit = if *is_option {
                quote!(return self.#ident;)
            } else {
                quote!(return ::core::option::Option::Some(self.#ident);)
            };
            resolve_arms.push(quote! {
                if *id == (#id) {
                    #hit
                }
            });
        }
    }

    let point_accessors = plans.iter().map(point_accessor);

    Ok(quote! {
        impl<F: #field_trait> #claims::InputClaims<F, #id_ty> for #name<F> {
            fn canonical_order(&self) -> ::std::vec::Vec<#id_ty> {
                ::core::iter::empty::<#id_ty>()
                    #(#order_chains)*
                    .collect()
            }

            fn resolve_input(
                &self,
                id: &#id_ty,
            ) -> ::core::option::Option<F> {
                #(#resolve_arms)*
                ::core::option::Option::None
            }
        }

        impl<F: #field_trait> #name<::std::vec::Vec<F>> {
            #(#point_accessors)*
        }
    })
}

struct ChallengeFieldPlan {
    ident: Ident,
    path: Path,
}

fn challenge_attr(field: &Field) -> Option<&Attribute> {
    field
        .attrs
        .iter()
        .find(|attr| attr.path().is_ident("challenge"))
}

fn parse_challenge(attr: &Attribute) -> Result<Path> {
    attr.parse_args::<Path>()
}

fn plan_challenge_field(field: &Field) -> Result<ChallengeFieldPlan> {
    let ident = field
        .ident
        .clone()
        .ok_or_else(|| Error::new_spanned(field, "fields must be named"))?;
    let attr = challenge_attr(field).ok_or_else(|| {
        Error::new_spanned(
            field,
            "every field needs a #[challenge(SubEnum::Variant)] annotation",
        )
    })?;
    let path = parse_challenge(attr)?;
    if is_vec_type(&field.ty) {
        return Err(Error::new_spanned(
            &field.ty,
            "challenges are scalar; a `Vec` challenge field has no indexed id \
             (every challenge sub-enum variant is a unit variant)",
        ));
    }
    if is_option_type(&field.ty) {
        return Err(Error::new_spanned(
            &field.ty,
            "challenge fields are an unconditional scalar `F`; a conditional \
             `Option<F>` challenge is not supported (no relation draws one, and the \
             `draw_challenges` default treats every field as one `challenge`)",
        ));
    }
    Ok(ChallengeFieldPlan { ident, path })
}

fn field_type_param(generics: &Generics) -> Result<Ident> {
    generics
        .params
        .iter()
        .find_map(|param| match param {
            GenericParam::Type(param) => Some(param.ident.clone()),
            _ => None,
        })
        .ok_or_else(|| {
            Error::new_spanned(
                generics,
                "expected a field-type generic parameter (e.g. `<F>`)",
            )
        })
}

fn expand_challenges(input: DeriveInput) -> Result<TokenStream2> {
    let name = &input.ident;
    let namespace = parse_namespace(&input.attrs)?;
    let Runtime {
        claims,
        field_trait,
        ..
    } = parse_runtime(&input.attrs)?;
    let challenge_id_ty = namespace.challenge_id.clone();
    let field = field_type_param(&input.generics)?;
    let fields = named_fields(&input.data, name.span())?;
    let plans = fields
        .iter()
        .map(plan_challenge_field)
        .collect::<Result<Vec<_>>>()?;

    let mut resolve_arms = Vec::new();
    let mut build_stmts = Vec::new();
    let mut field_idents = Vec::new();
    let required = plans.len();
    for (index, plan) in plans.iter().enumerate() {
        let ChallengeFieldPlan { ident, path } = plan;
        field_idents.push(ident.clone());
        let id = quote!(#challenge_id_ty::from(#path));
        resolve_arms.push(quote! {
            if *id == (#id) {
                return ::core::option::Option::Some(self.#ident);
            }
        });
        build_stmts.push(quote! {
            let #ident = __values.next().ok_or(
                #claims::ChallengeDrawError::StreamExhausted {
                    required: #required,
                    populated: #index,
                },
            )?;
        });
    }

    Ok(quote! {
        impl<#field: #field_trait> #claims::SumcheckChallenges<#field, #challenge_id_ty> for #name<#field> {
            fn from_transcript_values<__I: ::core::iter::Iterator<Item = #field>>(
                values: __I,
            ) -> ::core::result::Result<Self, #claims::ChallengeDrawError> {
                let mut __values = values;
                #(#build_stmts)*
                ::core::result::Result::Ok(Self {
                    #(#field_idents),*
                })
            }

            fn resolve_challenge(
                &self,
                id: &#challenge_id_ty,
            ) -> ::core::option::Option<#field> {
                #(#resolve_arms)*
                ::core::option::Option::None
            }
        }
    })
}
