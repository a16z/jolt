#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "tests should fail loudly on unexpected expansions"
)]

use std::collections::BTreeSet;

use syn::{parse_quote, DeriveInput, File, GenericArgument, Item, PathArguments, Type};

use crate::expand;

fn slot_shape_errors(input: DeriveInput) -> usize {
    expand(input)
        .expect_err("expansion should be rejected")
        .into_iter()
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
            five: Box<dyn PrepareKernelWithPlane<F, B, P, S, X>>,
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
            plane: Box<dyn PrepareKernelWithPlane<F, B, P>>,
            plane_and_state: Box<dyn PrepareKernelWithPlane<F, C, P, S>>,
        }
    })
    .expect("expansion should succeed");
    let file = syn::parse2::<File>(tokens).expect("expansion must parse as items");
    let mut impls = BTreeSet::new();
    for item in file.items {
        let Item::Impl(item) = item else {
            continue;
        };
        let Some((trait_path, _)) = item.trait_ else {
            continue;
        };
        let trait_segment = trait_path.segments.last().expect("a trait path");
        let trait_name = &trait_segment.ident;
        if trait_name != "PrepareKernel" && trait_name != "PrepareKernelWithPlane" {
            continue;
        }
        let PathArguments::AngleBracketed(args) = &trait_segment.arguments else {
            panic!("expected field and relation arguments");
        };
        let Some(GenericArgument::Type(Type::Path(relation))) = args.args.iter().nth(1) else {
            panic!("expected a relation type");
        };
        let relation = relation.path.get_ident().expect("a bare relation name");
        assert!(impls.insert((trait_name.to_string(), relation.to_string())));
    }
    assert_eq!(
        impls,
        BTreeSet::from([
            ("PrepareKernel".into(), "A".into()),
            ("PrepareKernelWithPlane".into(), "B".into()),
            ("PrepareKernelWithPlane".into(), "C".into()),
        ])
    );
}
