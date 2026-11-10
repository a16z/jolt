use super::*;

#[test]
fn collection_normalizes_order_and_preserves_transport_identity() {
    let entry = |k, chunks, levels| AkitaOneHotScheduleArtifact {
        family: AkitaOneHotFamily::for_k(k).unwrap(),
        profile: AkitaChunkProfile::new(chunks, levels),
        bytes: vec![1],
    };
    let entries = vec![
        entry(256, 8, 2),
        entry(16, 4, 2),
        entry(16, 2, 3),
        AkitaOneHotScheduleArtifact {
            family: AkitaOneHotFamily::K256SmallRing,
            ..entry(256, 8, 2)
        },
    ];
    let make = |entries| {
        AkitaScheduleArtifacts::new(AkitaChunkProfile::default(), vec![], vec![], entries).unwrap()
    };
    let bundle = make(entries.clone());
    let reversed = make(entries.into_iter().rev().collect());
    assert_eq!(bundle, reversed);
    assert_eq!(
        bundle
            .one_hot_artifacts()
            .iter()
            .map(|entry| (entry.family.k(), entry.profile.to_string()))
            .collect::<Vec<_>>(),
        [
            (16, "w2r3".to_owned()),
            (16, "w4r2".to_owned()),
            (256, "w8r2".to_owned()),
            (256, "w8r2".to_owned())
        ]
    );
    let bytes = bincode::serde::encode_to_vec(&bundle, bincode::config::standard()).unwrap();
    assert_eq!(
        bytes,
        bincode::serde::encode_to_vec(&reversed, bincode::config::standard()).unwrap()
    );
    let (decoded, used): (AkitaScheduleArtifacts, _) =
        bincode::serde::decode_from_slice(&bytes, bincode::config::standard()).unwrap();
    assert_eq!(decoded, bundle);
    assert_eq!(used, bytes.len());
}

#[test]
fn construction_and_deserialization_reject_duplicate_or_invalid_keys() {
    let entry = AkitaOneHotScheduleArtifact {
        family: AkitaOneHotFamily::K16,
        profile: AkitaChunkProfile::default(),
        bytes: vec![],
    };
    for entries in [
        vec![entry.clone(), entry.clone()],
        vec![AkitaOneHotScheduleArtifact {
            profile: AkitaChunkProfile::new(3, 2),
            ..entry.clone()
        }],
    ] {
        assert!(AkitaScheduleArtifacts::new(
            AkitaChunkProfile::default(),
            vec![],
            vec![],
            entries.clone()
        )
        .is_err());
        let input = serde_json::json!({
            "dense_profile": AkitaChunkProfile::default(),
            "dense": [], "full_dense": [], "one_hot": entries,
        });
        assert!(serde_json::from_value::<AkitaScheduleArtifacts>(input).is_err());
        let bytes = bincode::serde::encode_to_vec(
            (
                AkitaChunkProfile::default(),
                Vec::<u8>::new(),
                Vec::<u8>::new(),
                entries,
            ),
            bincode::config::standard(),
        )
        .unwrap();
        assert!(
            bincode::serde::decode_from_slice::<AkitaScheduleArtifacts, _>(
                &bytes,
                bincode::config::standard()
            )
            .is_err()
        );
    }
    assert!(
        AkitaScheduleArtifacts::new(AkitaChunkProfile::new(2, 0), vec![], vec![], vec![]).is_err()
    );
}

#[test]
fn small_ring_catalog_binds_policy_through_grouped_verifier_transport() {
    use crate::configs::JoltOneHotK256;
    use crate::{
        AkitaScheme, AkitaSetupParams, AkitaVerifierSetup, DenseGroupLayout, GroupedScheduleParams,
    };
    use akita_config::policy_of;
    use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};
    use jolt_claims::protocols::jolt::lattice::increments::FusedIncLayout;

    let profile = AkitaChunkProfile::default();
    // Frozen digest from the canonical (35,20), A-domain [64,128] emitter.
    assert_eq!(
        akita_schedules::policy_digest(&policy_of::<JoltOneHotK256SmallRing>(
            profile.witness_cfg()
        )),
        [
            173, 132, 92, 167, 89, 127, 105, 255, 236, 194, 37, 91, 159, 222, 161, 102, 245, 240,
            17, 23, 241, 196, 162, 249, 145, 203, 107, 151, 215, 179, 79, 229
        ]
    );
    let artifacts = Arc::new(
        AkitaScheduleArtifacts::from_directory(
            AkitaScheduleArtifacts::packaged_directory(),
            AkitaChunkProfile::new(8, 2),
        )
        .unwrap(),
    );
    let family = AkitaOneHotFamily::K256SmallRing;
    let catalog = artifacts
        .one_hot_catalog_for_family(family, profile)
        .unwrap();
    let native = PolynomialGroupLayout::new(35, 20);
    let row = catalog
        .resolve_key(&ScheduleLookupKey::single(native))
        .unwrap();
    let group = &row.profiles().final_group;
    assert_eq!(
        (
            group.inner.matrix.ring_dimension(),
            group.inner.matrix.output_rank(),
            group.blocks.positions_per_block,
            group.blocks.live_blocks
        ),
        (128, 4, 262_144, 1024),
    );
    let bytes = catalog.to_artifact_bytes().unwrap();
    assert!(
        TrustedScheduleCatalog::<JoltOneHotK256>::from_artifact_bytes(
            &bytes,
            profile.witness_cfg()
        )
        .is_err()
    );
    let params = AkitaSetupParams::one_hot_only_grouped(
        35,
        20,
        21,
        [3; 32],
        family,
        Some(GroupedScheduleParams::new(
            None,
            None,
            vec![DenseGroupLayout::Bounded {
                num_vars: FusedIncLayout::new(27).num_vars(),
            }],
            native,
        )),
        artifacts,
    );
    // This freezes grouped metadata without allocating the public matrices.
    let setup = AkitaScheme::verifier_setup_from_params(&params).unwrap();
    let encoded = bincode::serde::encode_to_vec(&setup, bincode::config::standard()).unwrap();
    let (decoded, used): (AkitaVerifierSetup, _) =
        bincode::serde::decode_from_slice(&encoded, bincode::config::standard()).unwrap();
    assert_eq!(used, encoded.len());
    assert_eq!(decoded.one_hot_family(), family);
    assert_eq!(
        decoded.one_hot_catalog().unwrap().catalog_digest(),
        setup.one_hot_catalog().unwrap().catalog_digest()
    );
    assert!(decoded.same_catalog(&setup));
    let mut wrong = decoded;
    wrong.one_hot_family = AkitaOneHotFamily::K256;
    // A distinct policy must neither share a decoded cache nor admit these bytes.
    assert!(!wrong.same_catalog(&setup));
    wrong.backend_cache = Default::default();
    assert!(wrong.one_hot_catalog().is_err());
}
