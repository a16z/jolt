#![expect(
    clippy::expect_used,
    reason = "tests assert successful setup provisioning"
)]

use super::*;
use crate::schedule_registry::{DenseGroupLayout, GroupedScheduleParams};
use crate::{AkitaChunkProfile, AkitaScheme, AKITA_ONE_HOT_K16};
use akita_params::PolynomialGroupLayout;
use jolt_openings::CommitmentScheme;

fn setup() -> AkitaProverSetup {
    AkitaScheme::setup(AkitaSetupParams::new(
        16,
        2,
        [7; 32],
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
    ))
    .expect("both setup flavors should build")
    .0
}

#[test]
fn covered_setup_domain_reuses_prepared_state() {
    let original = setup();
    let covered = original
        .clone()
        .with_setup_domain(1)
        .expect("covered domain");
    assert!(std::ptr::eq(
        original.one_hot_backend().expect("original backend").0,
        covered.one_hot_backend().expect("covered backend").0,
    ));
    assert!(std::ptr::eq(
        original.one_hot_backend().expect("original backend").1,
        covered.one_hot_backend().expect("covered backend").1,
    ));
    assert!(Arc::ptr_eq(
        &original.verifier.backend_cache.one_hot,
        &covered.verifier.backend_cache.one_hot,
    ));
    assert!(Arc::ptr_eq(
        &original.verifier.backend_cache.dense,
        &covered.verifier.backend_cache.dense,
    ));
}

#[test]
fn growing_setup_domain_preserves_prefixes_and_other_flavors() {
    let original = setup();
    let original_key = original.one_hot_backend().expect("original backend").0;
    let old_len = original_key.expanded.descriptor().num_field_elements;
    let new_len = old_len
        .checked_next_power_of_two()
        .and_then(|n| n.checked_mul(2))
        .expect("small fixture domain");
    let grown = original
        .clone()
        .with_setup_domain(new_len)
        .expect("larger domain");
    let grown_key = grown.one_hot_backend().expect("grown backend").0;
    assert_eq!(grown_key.expanded.descriptor().num_field_elements, new_len);
    assert_eq!(
        grown_key
            .expanded
            .shared_matrix()
            .as_field_slice()
            .get(..old_len)
            .expect("original prefix"),
        original_key.expanded.shared_matrix().as_field_slice(),
    );
    assert_eq!(grown_key.prefix_slots, original_key.prefix_slots);
    assert!(std::ptr::eq(
        original.dense_backend().expect("original dense backend").1,
        grown.dense_backend().expect("preserved dense backend").1,
    ));
    assert!(Arc::ptr_eq(
        &original.verifier.backend_cache.dense,
        &grown.verifier.backend_cache.dense,
    ));
    assert!(Arc::ptr_eq(
        &original.verifier.backend_cache.typed_one_hot_catalog,
        &grown.verifier.backend_cache.typed_one_hot_catalog,
    ));
    assert!(!Arc::ptr_eq(
        &original.verifier.backend_cache.one_hot,
        &grown.verifier.backend_cache.one_hot,
    ));
    assert_eq!(
        original
            .one_hot_backend()
            .expect("original backend")
            .0
            .expanded
            .descriptor()
            .num_field_elements,
        old_len
    );
    assert!(original.verifier.backend_cache.one_hot.get().is_some());
    assert!(grown.verifier.backend_cache.one_hot.get().is_some());
}

#[test]
fn setup_domain_rejects_non_power_of_two_sizes() {
    let original = setup();
    for invalid in [0, 3, usize::MAX] {
        assert!(original.clone().with_setup_domain(invalid).is_err());
    }
}

/// A setup whose grouped schedule admits one full-width dense group at 14
/// variables.
fn full_width_setup(params: AkitaSetupParams) -> AkitaProverSetup {
    let mut params = params;
    params.grouped_schedule = Some(GroupedScheduleParams::new(
        None,
        None,
        vec![DenseGroupLayout::FullWidth { num_vars: 14 }],
        PolynomialGroupLayout::new(14, 1),
    ));
    AkitaScheme::setup(params)
        .expect("grouped setup should build")
        .0
}

#[test]
fn streamed_ring_switch_reaches_every_backend_and_survives_a_larger_domain() {
    let artifacts =
        || AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
    let limit = |backend: &AkitaBackend| backend.max_cached_ring_switch_elements();

    let cached = setup();
    assert_ne!(limit(cached.dense_backend().expect("dense backend").1), 0);
    assert_ne!(
        limit(cached.one_hot_backend().expect("one-hot backend").1),
        0
    );
    let streamed = cached
        .with_streamed_ring_switch()
        .expect("streamed ring switch");
    assert_eq!(limit(streamed.dense_backend().expect("dense backend").1), 0);
    let (one_hot, backend) = streamed.one_hot_backend().expect("one-hot backend");
    assert_eq!(limit(backend), 0);
    let grown = streamed
        .clone()
        .with_setup_domain(2 * one_hot.expanded.descriptor().num_field_elements)
        .expect("larger domain");
    assert_eq!(limit(grown.one_hot_backend().expect("grown backend").1), 0);

    // A full-width group that commits on the one-hot backend keeps doing so.
    let shared = full_width_setup(AkitaSetupParams::one_hot_only_grouped(
        14,
        1,
        2,
        [7; 32],
        AKITA_ONE_HOT_K16,
        None,
        artifacts(),
    ))
    .with_streamed_ring_switch()
    .expect("streamed ring switch");
    let full_width = shared.full_width.get(&14).expect("full-width group");
    assert_eq!(limit(&full_width.backend), 0);
    assert!(std::ptr::eq(
        full_width.backend.as_ref(),
        shared.one_hot_backend().expect("one-hot backend").1,
    ));

    // Without a one-hot backend the group owns its backend and its matrix.
    let owned = full_width_setup(AkitaSetupParams::dense_only(14, 1, [7; 32], artifacts()));
    let matrix = Arc::clone(
        &owned
            .full_width
            .get(&14)
            .expect("full-width group")
            .expanded,
    );
    let owned = owned
        .with_streamed_ring_switch()
        .expect("streamed ring switch");
    let full_width = owned.full_width.get(&14).expect("full-width group");
    assert_eq!(limit(&full_width.backend), 0);
    assert!(Arc::ptr_eq(&matrix, &full_width.expanded));
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn growing_setup_domain_clears_verified_matrix_generation() {
    let original = setup();
    assert!(original.verified_matrix_generation.set(99).is_ok());
    let old_len = original
        .one_hot_backend()
        .expect("backend")
        .0
        .expanded
        .descriptor()
        .num_field_elements;
    let grown = original
        .clone()
        .with_setup_domain(old_len * 2)
        .expect("larger domain");
    assert_eq!(original.verified_matrix_generation.get(), Some(&99));
    assert!(grown.verified_matrix_generation.get().is_none());
}

#[test]
fn predict_bounded_object_profile_matches_commit_and_checks_bounds() {
    use jolt_openings::TransparentObjectSetup;
    let prover_setup = setup();
    AkitaScheme::predict_bounded_object_profile(&prover_setup, 14);
    let predicted = prover_setup
        .bounded_object_profile
        .get()
        .copied()
        .expect("predicted");
    let (_, hint) = <AkitaScheme as TransparentObjectSetup>::commit_bounded_object(
        &prover_setup,
        14,
        vec![AkitaField::default()],
        [0; 32],
    )
    .expect("commit");
    assert_eq!(predicted, *hint.backend.as_ref().expect("hint").0.profile());
    let out = setup();
    let max_vars = out
        .one_hot_backend()
        .expect("backend")
        .0
        .expanded
        .descriptor()
        .max_num_vars;
    AkitaScheme::predict_bounded_object_profile(&out, max_vars + 1);
    assert!(out.bounded_object_profile.get().is_none());
}

#[cfg(feature = "parallel")]
#[test]
fn with_prover_backend_pool_stays_on_beside_pool() {
    let cur = || std::thread::current().name().unwrap_or("").to_owned();
    let (beside, prover, backend) =
        with_beside_pool(|| (cur(), with_prover_backend_pool(cur), with_backend_pool(cur)));
    assert!(beside.starts_with("jolt-akita-beside") && prover == beside);
    assert!(backend.starts_with("jolt-akita-") && !backend.starts_with("jolt-akita-beside"));
}
