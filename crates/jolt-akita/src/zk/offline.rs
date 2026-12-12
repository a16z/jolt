use std::{collections::BTreeMap, error::Error, fs, path::Path};

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    zk::{AkitaZkConfig, ZkOpeningSchedule},
    CommittedGroupBatchProfile, FoldSchedule, PolynomialGroupLayout, ScheduleLookupKey,
    ScheduleRowDigest,
};
use akita_pcs::AkitaError;
use akita_types::{sample_akita_setup_seed, SetupPrefixVerifierRegistry};
use akita_zk::{
    completion::{CompletionAux2, CompletionZ26, CompletionZ27},
    zk_schedule_manifest::AkitaZkScheduleManifest,
    CompletionPcsVerifier, Q128Profile,
};
use jolt_akita_verifier::zk::{
    config::{producer_config, Zk, CHUNKING},
    tail::CompletionAux,
    zk_schedule_artifacts::{
        policy_binding, tail_directory, z_catalog_digest, AUX2_FILE, MANIFEST_FILE, OFFLOAD_TAIL,
        PREFIXES_FILE, Z26_FILE, Z27_FILE,
    },
};
use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PadIndex, PadLayout, PrecommittedShape};
use serde::{Deserialize, Serialize};

use crate::{
    adapters::serialize_akita,
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16, JoltOneHotK256},
};

use super::{
    prover::ZCatalog,
    setup::{planned_catalog, resolve_completion, with_opening, Opening},
    AkitaZkFinalGroup, AkitaZkSetup,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum ZkScheduleGroup {
    OneHotK16,
    OneHotK256,
    DenseBounded,
    DenseFull,
}

impl From<ZkScheduleGroup> for AkitaZkFinalGroup {
    fn from(group: ZkScheduleGroup) -> Self {
        match group {
            ZkScheduleGroup::OneHotK16 => Self::OneHotK16,
            ZkScheduleGroup::OneHotK256 => Self::OneHotK256,
            ZkScheduleGroup::DenseBounded => Self::Dense(DenseSource::Bounded),
            ZkScheduleGroup::DenseFull => Self::Dense(DenseSource::FullField),
        }
    }
}

/// One public input to the offline generator, taken from a Jolt pad-count replay.
#[derive(Serialize, Deserialize)]
pub struct ZkScheduleCase {
    pub group: ZkScheduleGroup,
    pub cut: u32,
    pub num_vars: usize,
    pub num_polys: usize,
    /// Ordered dense precommit arities and whether the source is full-field.
    pub precommitted: Vec<(usize, bool)>,
    pads: Option<PadCounts>,
}

#[derive(Serialize, Deserialize)]
struct PadCounts {
    base: usize,
    auxiliary: usize,
    operands: Vec<usize>,
}

impl ZkScheduleCase {
    pub fn from_layout(
        group: ZkScheduleGroup,
        cut: u32,
        shape: &MaskedOpeningShape,
        layout: &PadLayout,
    ) -> Self {
        let mut case = Self::opening_only(group, cut, shape);
        case.pads = Some(PadCounts {
            base: layout.auxiliary.start,
            auxiliary: layout.auxiliary.len(),
            operands: layout.operand_pads.iter().map(|pad| pad.0).collect(),
        });
        case
    }

    pub fn opening_only(group: ZkScheduleGroup, cut: u32, shape: &MaskedOpeningShape) -> Self {
        Self {
            group,
            cut,
            num_vars: shape.num_vars,
            num_polys: shape.num_polys,
            precommitted: shape
                .precommitted
                .iter()
                .map(|group| (group.num_vars, group.source == DenseSource::FullField))
                .collect(),
            pads: None,
        }
    }

    fn shape(&self) -> MaskedOpeningShape {
        MaskedOpeningShape {
            num_vars: self.num_vars,
            num_polys: self.num_polys,
            precommitted: self
                .precommitted
                .iter()
                .map(|&(num_vars, full)| PrecommittedShape {
                    num_vars,
                    source: if full {
                        DenseSource::FullField
                    } else {
                        DenseSource::Bounded
                    },
                })
                .collect(),
        }
    }

    fn layout(&self) -> std::result::Result<Option<PadLayout>, jolt_zk::masking::ZkError> {
        self.pads.as_ref().map(PadCounts::layout).transpose()
    }
}

impl PadCounts {
    fn layout(&self) -> std::result::Result<PadLayout, jolt_zk::masking::ZkError> {
        let mut layout = PadLayout::new(self.base, self.auxiliary)?;
        layout.operand_pads = self.operands.iter().copied().map(PadIndex).collect();
        Ok(layout)
    }
}

type Rows = BTreeMap<ScheduleRowDigest, (CommittedGroupBatchProfile, FoldSchedule)>;

fn collect<C: CommitmentConfig>(rows: &mut Rows, catalog: &TrustedScheduleCatalog<C>) {
    for row in catalog.rows() {
        let _ = rows
            .entry(row.selection().row_digest)
            .or_insert_with(|| (row.profiles().clone(), row.schedule().clone()));
    }
}

fn save<C: CommitmentConfig>(directory: &Path, file: &str, rows: Rows) -> Result<[u8; 32]> {
    let catalog = TrustedScheduleCatalog::<C>::try_from_rows(rows.into_values(), CHUNKING)?;
    fs::write(directory.join(file), catalog.to_artifact_bytes()?)?;
    Ok(catalog.catalog_digest())
}

/// Generates Jolt's Akita ZK catalogs from public shape and pad-count records.
pub fn generate_zk_schedules(
    directory: &Path,
    config: AkitaZkConfig,
    cases: Vec<ZkScheduleCase>,
) -> Result<()> {
    type K16 = Zk<JoltOneHotK16>;
    type K256 = Zk<JoltOneHotK256>;
    type Bounded = Zk<JoltDenseBounded>;
    type Full = Zk<JoltDenseFull>;

    let mut k16 = Rows::new();
    let mut k256 = Rows::new();
    let mut bounded = Rows::new();
    let mut full = Rows::new();
    let mut z26 = Rows::new();
    let mut z27 = Rows::new();
    let mut aux = Rows::new();
    let mut domains = BTreeMap::new();
    let mut tails = BTreeMap::new();
    let mut setups = BTreeMap::new();
    let seed = sample_akita_setup_seed();
    let mut prefixes = SetupPrefixVerifierRegistry::new(seed.clone());
    for case in cases {
        if case.cut != 2 && case.cut != config.cut_level() {
            return Err(
                AkitaError::InvalidSetup("invalid cut in Akita ZK schedule input".into()).into(),
            );
        }
        let setup =
            setups
                .entry((case.group as u8, case.cut))
                .or_insert(AkitaZkSetup::new_on_demand(
                    case.group.into(),
                    AkitaZkConfig::new(
                        case.cut,
                        config.response_digits(),
                        config.rej1_alpha(),
                        config.residual_ring_dimension(),
                    )?,
                )?);
        let shape = setup.prepare_shape(&case.shape())?;
        match &shape.opening {
            Opening::K16(opening) => collect(&mut k16, &opening.pcs.catalog),
            Opening::K256(opening) => collect(&mut k256, &opening.pcs.catalog),
            Opening::Bounded(opening) => collect(&mut bounded, &opening.pcs.catalog),
            Opening::FullField(opening) => collect(&mut full, &opening.pcs.catalog),
        }
        for slot in with_opening!(&shape.opening, |opening| {
            opening.pcs.expanded.prefix_slots.verifier_slots()
        }) {
            if prefixes.get(&slot.id).is_none() {
                prefixes.insert(slot)?;
            }
        }
        for producer in &shape.precommitted {
            use super::setup::Precommit;
            match producer {
                Precommit::Bounded(producer) => collect(&mut bounded, &producer.catalog),
                Precommit::FullField(producer) => collect(&mut full, &producer.catalog),
            }
        }
        let Some(layout) = case.layout()? else {
            continue;
        };
        let (_, plan) = shape.tail_plan(&layout)?;
        domains
            .entry((plan.width, plan.nu_z, plan.nu_aux))
            .or_insert_with(Vec::new)
            .push((shape, plan));
    }
    // The Aux lookup key omits stream length. One schedule must cover every layout in the domain.
    for plans in domains.into_values() {
        let Some((shape, largest)) = plans.iter().max_by_key(|(_, plan)| plan.required) else {
            continue;
        };
        let expanded = with_opening!(&shape.opening, |opening| opening.pcs.expanded.clone());
        let completion = resolve_completion(largest, expanded, None)?;
        match &completion.cat_z {
            ZCatalog::Z26(cat) => collect(&mut z26, cat),
            ZCatalog::Z27(cat) => collect(&mut z27, cat),
        }
        collect(&mut aux, &completion.pcs.catalog);
        for slot in completion.pcs.expanded.prefix_slots.verifier_slots() {
            if prefixes.get(&slot.id).is_none() {
                prefixes.insert(slot)?;
            }
        }
        for (_, plan) in plans {
            let tail = plan.entry(completion.tail_matrix_mode());
            let _ = tails.insert(tail.tail_key(), tail);
        }
    }
    if full.is_empty() {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(16, 1));
        let zk = ZkOpeningSchedule::from_config(producer_config(config)?);
        collect(&mut full, &planned_catalog::<Full>(&key, &[], zk)?);
    }

    fs::create_dir_all(directory)?;
    let mut opening_catalogs = BTreeMap::new();
    macro_rules! save_opening {
        ($cfg:ty, $rows:expr) => {{
            let family = <$cfg>::schedule_family_name();
            let digest = save::<$cfg>(directory, &format!("{family}.aks"), $rows)?;
            let _ = opening_catalogs.insert(family.to_owned(), digest);
        }};
    }
    save_opening!(K16, k16);
    save_opening!(K256, k256);
    save_opening!(Bounded, bounded);
    save_opening!(Full, full);
    let z_digest = z_catalog_digest(
        save::<CompletionZ26>(directory, Z26_FILE, z26)?,
        save::<CompletionZ27>(directory, Z27_FILE, z27)?,
    );
    let directory = &tail_directory(directory);
    fs::create_dir_all(directory)?;
    let aux_digest = if !*OFFLOAD_TAIL {
        save::<CompletionAux2>(directory, AUX2_FILE, aux)?
    } else {
        save::<CompletionAux>(directory, AUX2_FILE, aux)?
    };
    let prefix_bytes = serialize_akita(&prefixes)?;
    fs::write(directory.join(PREFIXES_FILE), &prefix_bytes)?;
    let manifest = AkitaZkScheduleManifest::new::<Q128Profile>(
        policy_binding(&prefix_bytes),
        &seed,
        config,
        opening_catalogs,
        z_digest,
        aux_digest,
        tails.into_values().collect(),
    )?;
    fs::write(directory.join(MANIFEST_FILE), manifest.to_artifact_bytes()?)?;
    Ok(())
}
