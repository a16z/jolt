#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "tests should fail loudly on unexpected expansions"
)]

use quote::{quote, ToTokens};
use syn::{parse_quote, DeriveInput, File, Item};

use crate::expand;

const SLOT_SHAPE_ERROR: &str = "a KernelSlots slot must be exactly `Box<dyn PrepareKernel<F, R>>`, \
                                `Box<dyn PrepareKernel<F, R, P>>` or `Box<dyn PrepareKernel<F, R, P, S>>`";

fn slot_shape_errors(input: DeriveInput) -> usize {
    let error = expand(input).expect_err("expansion should be rejected");
    error
        .into_iter()
        .inspect(|error| assert_eq!(error.to_string(), SLOT_SHAPE_ERROR))
        .count()
}

#[test]
fn rejects_slot_with_extra_object_bound() {
    let errors = slot_shape_errors(parse_quote! {
        struct Registry<F: JoltField> {
            slot: Box<dyn PrepareKernel<F, R> + Send>,
        }
    });
    assert_eq!(errors, 1);
}

#[test]
fn rejects_slot_wrapped_in_option() {
    let errors = slot_shape_errors(parse_quote! {
        struct Registry<F: JoltField> {
            slot: Option<Box<dyn PrepareKernel<F, R>>>,
        }
    });
    assert_eq!(errors, 1);
}

#[test]
fn rejects_slot_nested_in_a_tuple() {
    let errors = slot_shape_errors(parse_quote! {
        struct Registry<F: JoltField> {
            slot: (Box<dyn PrepareKernel<F, R>>,),
        }
    });
    assert_eq!(errors, 1);
}

#[test]
fn reports_every_malformed_slot() {
    let errors = slot_shape_errors(parse_quote! {
        struct Registry<F: JoltField> {
            good: Box<dyn PrepareKernel<F, A>>,
            five: Box<dyn PrepareKernel<F, B, P, S, X>>,
            label: &'static str,
            bare: PrepareKernel,
        }
    });
    assert_eq!(errors, 2);
}

#[test]
fn supported_slots_resolve_and_bespoke_fields_are_skipped() {
    let tokens = expand(parse_quote! {
        struct Registry<F: JoltField> {
            label: &'static str,
            commit: Box<dyn CommitStream<F>>,
            default: Box<dyn PrepareKernel<F, A>>,
            plane: Box<dyn PrepareKernel<F, B, P>>,
            plane_and_state: Box<dyn PrepareKernel<F, C, P, S>>,
        }
    })
    .expect("expansion should succeed");
    let file = syn::parse2::<File>(tokens).expect("expansion must parse as items");
    let [Item::Impl(default), Item::Impl(plane), Item::Impl(plane_and_state)] = &file.items[..]
    else {
        panic!("expected exactly three impls");
    };
    let expected = [
        quote!(PrepareKernel<F, A, ::jolt_kernels::JoltPlane, ::jolt_kernels::ProofSession>),
        quote!(PrepareKernel<F, B, P, ::jolt_kernels::ProofSession>),
        quote!(PrepareKernel<F, C, P, S>),
    ];
    for (item, expected) in [default, plane, plane_and_state].into_iter().zip(expected) {
        let (trait_path, _) = item.trait_.as_ref().expect("a trait impl");
        let trait_segment = trait_path.segments.last().expect("a trait path");
        assert_eq!(
            trait_segment.to_token_stream().to_string(),
            expected.to_string()
        );
    }
}
