//! Derive macros for `jolt-kernels` backend registries.
//!
//! [`macro@KernelSlots`] emits one `PrepareKernel<F, R, P, S>` impl per
//! `Box<dyn PrepareKernel<F, R, P, S>>` field and delegates `prepare` to that
//! field. A slot may omit the proof state `S`, or both the witness plane `P`
//! and proof state. The defaults are `JoltPlane` and `ProofSession`.
//!
//! The derive skips fields whose type never names `PrepareKernel`, including
//! slots spelled with a type alias or a renamed import. Other shapes that name
//! `PrepareKernel`, such as a wrapper or an extra object bound, produce an
//! error at the field.
//!
//! The impls reuse the struct's generics and where clause. They refer to the
//! kernel crate as `::jolt_kernels` unless the struct specifies another path
//! with `#[kernel_slots(crate = "...")]`.
//!
//! See `specs/prover-stage-drivers.md`.

#[cfg(test)]
mod tests;

use proc_macro::TokenStream;
use proc_macro2::{TokenStream as TokenStream2, TokenTree};
use quote::{quote, ToTokens};
use syn::{
    parse_macro_input, Data, DeriveInput, Error, Fields, GenericArgument, Meta, PathArguments,
    Type, TypeParamBound,
};

/// Implement `PrepareKernel` for each matching registry field.
///
/// See the crate-level docs for the supported field shapes and crate path override.
#[proc_macro_derive(KernelSlots, attributes(kernel_slots))]
pub fn derive_kernel_slots(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream2> {
    let name = &input.ident;
    let krate = crate_path(&input.attrs)?.unwrap_or_else(|| syn::parse_quote!(::jolt_kernels));
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let fields = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => &fields.named,
            _ => {
                return Err(Error::new_spanned(
                    name,
                    "KernelSlots requires a struct with named fields",
                ))
            }
        },
        _ => {
            return Err(Error::new_spanned(
                name,
                "KernelSlots can only be derived for structs",
            ))
        }
    };

    let mut impls = Vec::new();
    let mut errors: Option<Error> = None;
    for field in fields {
        let ident = &field.ident;
        if !names_prepare_kernel(field.ty.to_token_stream()) {
            continue;
        }
        let Some(SlotArgs { f, r, plane, state }) = prepare_kernel_args(&field.ty) else {
            let error = Error::new_spanned(
                &field.ty,
                "a KernelSlots slot must be exactly `Box<dyn PrepareKernel<F, R>>`, \
                 `Box<dyn PrepareKernel<F, R, P>>` or `Box<dyn PrepareKernel<F, R, P, S>>`",
            );
            match &mut errors {
                Some(errors) => errors.combine(error),
                None => errors = Some(error),
            }
            continue;
        };
        let plane = plane.map_or_else(|| quote!(#krate::JoltPlane), |plane| quote!(#plane));
        let state = state.map_or_else(|| quote!(#krate::ProofSession), |state| quote!(#state));
        impls.push(quote! {
            impl #impl_generics #krate::PrepareKernel<#f, #r, #plane, #state> for #name #ty_generics
            #where_clause
            {
                fn prepare(
                    &self,
                    session: &mut #state,
                    witness: <#plane as #krate::WitnessPlane<#f>>::Ref<'_>,
                    inputs: #krate::ProverInputs<'_, #f, #r>,
                ) -> ::core::result::Result<
                    ::std::boxed::Box<dyn #krate::SumcheckKernel<#f, #state, Relation = #r>>,
                    #krate::KernelError<#f>,
                > {
                    self.#ident.prepare(session, witness, inputs)
                }
            }
        });
    }

    match errors {
        Some(errors) => Err(errors),
        None => Ok(quote!(#(#impls)*)),
    }
}

fn names_prepare_kernel(tokens: TokenStream2) -> bool {
    tokens.into_iter().any(|tree| match tree {
        TokenTree::Ident(ident) => ident == "PrepareKernel",
        TokenTree::Group(group) => names_prepare_kernel(group.stream()),
        TokenTree::Punct(_) | TokenTree::Literal(_) => false,
    })
}

fn crate_path(attrs: &[syn::Attribute]) -> syn::Result<Option<syn::Path>> {
    let mut krate = None;
    for attr in attrs {
        if !attr.path().is_ident("kernel_slots") {
            continue;
        }
        let entries = attr.parse_args_with(
            syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
        )?;
        for entry in entries {
            let Meta::NameValue(name_value) = &entry else {
                return Err(Error::new_spanned(
                    &entry,
                    "expected `crate = \"...\"` (the only `kernel_slots` entry)",
                ));
            };
            if !name_value.path.is_ident("crate") {
                return Err(Error::new_spanned(
                    &name_value.path,
                    "unknown `kernel_slots` entry (supported: `crate = \"...\"`)",
                ));
            }
            let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(lit),
                ..
            }) = &name_value.value
            else {
                return Err(Error::new_spanned(
                    &name_value.value,
                    "expected a string literal path, e.g. `crate = \"crate\"`",
                ));
            };
            krate = Some(lit.parse()?);
        }
    }
    Ok(krate)
}

struct SlotArgs<'a> {
    f: &'a Type,
    r: &'a Type,
    plane: Option<&'a Type>,
    state: Option<&'a Type>,
}

fn prepare_kernel_args(ty: &Type) -> Option<SlotArgs<'_>> {
    let Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.last()?;
    if segment.ident != "Box" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    let [GenericArgument::Type(Type::TraitObject(object))] =
        args.args.iter().collect::<Vec<_>>()[..]
    else {
        return None;
    };
    let [TypeParamBound::Trait(bound)] = object.bounds.iter().collect::<Vec<_>>()[..] else {
        return None;
    };
    let segment = bound.path.segments.last()?;
    if segment.ident != "PrepareKernel" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    let args = args.args.iter().collect::<Vec<_>>();
    let [GenericArgument::Type(f), GenericArgument::Type(r), rest @ ..] = args.as_slice() else {
        return None;
    };
    let (plane, state) = match rest {
        [] => (None, None),
        [GenericArgument::Type(plane)] => (Some(plane), None),
        [GenericArgument::Type(plane), GenericArgument::Type(state)] => (Some(plane), Some(state)),
        _ => return None,
    };
    Some(SlotArgs { f, r, plane, state })
}
