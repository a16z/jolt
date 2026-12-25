use std::{collections::BTreeMap, error::Error, fs, path::Path};

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    zk::{AkitaZkConfig, ZkOpeningSchedule},
    CommittedGroupBatchProfile, FoldSchedule, PolynomialGroupLayout, ScheduleLookupKey,
    ScheduleRowDigest,
};
use akita_types::{sample_akita_setup_seed, SetupPrefixVerifierRegistry};
use akita_zk::{
    completion::{CompletionAux2, CompletionZ19, CompletionZ20},
    zk_schedule_manifest::AkitaZkScheduleManifest,
    CompletionPcsVerifier, Q128Profile,
};
use jolt_akita_verifier::zk::{
    config::{producer_config, Zk, CHUNKING},
    tail::CompletionAux,
    zk_schedule_artifacts::{
        z_catalog_digest, AUX2_FILE, MANIFEST_FILE, PREFIXES_FILE, Z19_FILE, Z20_FILE,
    },
};
use jolt_zk::masking::{
    DenseSource, MaskedOpeningShape, PadIndex, PadLayout, PrecommittedShape, ZkError,
};
use serde::{Deserialize, Serialize};

use crate::{
    adapters::serialize_akita,
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16, JoltOneHotK256},
};

use super::{
    prover::ZCatalog,
    setup::{planned_catalog, planned_response, resolve_completion, with_opening, Opening},
    AkitaZkFinalGroup, AkitaZkSetup, CompletionMode,
};

type GenerationResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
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

    fn layout(&self) -> Result<Option<PadLayout>, ZkError> {
        self.pads.as_ref().map(PadCounts::layout).transpose()
    }
}

impl PadCounts {
    fn layout(&self) -> Result<PadLayout, ZkError> {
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

fn save<C: CommitmentConfig>(
    directory: &Path,
    file: &str,
    rows: Rows,
) -> GenerationResult<[u8; 32]> {
    let catalog = TrustedScheduleCatalog::<C>::try_from_rows(rows.into_values(), CHUNKING)?;
    fs::write(directory.join(file), catalog.to_artifact_bytes()?)?;
    Ok(catalog.catalog_digest())
}

/// Generates Jolt's Akita ZK catalogs from public shape and pad-count records.
pub fn generate_zk_schedules(
    directory: &Path,
    config: AkitaZkConfig,
    cases: Vec<ZkScheduleCase>,
    mode: CompletionMode,
) -> GenerationResult<()> {
    type K16 = Zk<JoltOneHotK16>;
    type K256 = Zk<JoltOneHotK256>;
    type Bounded = Zk<JoltDenseBounded>;
    type Full = Zk<JoltDenseFull>;

    let mut k16 = Rows::new();
    let mut k256 = Rows::new();
    let mut bounded = Rows::new();
    let mut full = Rows::new();
    let mut z19 = Rows::new();
    let mut z20 = Rows::new();
    let mut aux = Rows::new();
    let mut domains = BTreeMap::new();
    let mut tails = BTreeMap::new();
    let mut setups = BTreeMap::new();
    let seed = sample_akita_setup_seed();
    let mut prefixes = SetupPrefixVerifierRegistry::new(seed.clone());
    for case in cases {
        // Each case names its cut level. The opening catalogs keep one row per
        // shape and cut level, so a bundle can serve several cut levels.
        let setup = setups
            .entry((case.group, case.cut))
            .or_insert(AkitaZkSetup::new_on_demand(
                case.group.into(),
                AkitaZkConfig::new(
                    case.cut,
                    config.response_digits(),
                    config.residual_ring_dimension(),
                )?,
                mode,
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
    // Both response catalogs are mandatory and must be nonempty. A workload
    // may use just one width. Supply a producer at the smallest real arity
    // for the unused width, without adding an Aux row or a manifest tail.
    let min_nu_z = domains
        .keys()
        .map(|&(_, z, _)| z)
        .min()
        .ok_or("no pad layouts for Akita ZK completion")?;
    // The Aux lookup key omits stream length. One schedule must cover every layout in the domain.
    for plans in domains.into_values() {
        let Some((shape, largest)) = plans.iter().max_by_key(|(_, plan)| plan.required) else {
            continue;
        };
        let expanded = with_opening!(&shape.opening, |opening| opening.pcs.expanded.clone());
        let completion = resolve_completion(largest, expanded, &shape.source)?;
        match &completion.cat_z {
            ZCatalog::Z19(cat) => collect(&mut z19, cat),
            ZCatalog::Z20(cat) => collect(&mut z20, cat),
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
    if z19.is_empty() {
        collect(&mut z19, &planned_response::<CompletionZ19>(min_nu_z)?);
    }
    if z20.is_empty() {
        collect(&mut z20, &planned_response::<CompletionZ20>(min_nu_z)?);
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
        save::<CompletionZ19>(directory, Z19_FILE, z19)?,
        save::<CompletionZ20>(directory, Z20_FILE, z20)?,
    );
    let directory = &mode.tail_directory(directory);
    fs::create_dir_all(directory)?;
    let aux_digest = if mode == CompletionMode::Direct {
        save::<CompletionAux2>(directory, AUX2_FILE, aux)?
    } else {
        save::<CompletionAux>(directory, AUX2_FILE, aux)?
    };
    let prefix_bytes = serialize_akita(&prefixes)?;
    fs::write(directory.join(PREFIXES_FILE), &prefix_bytes)?;
    let manifest = AkitaZkScheduleManifest::new::<Q128Profile>(
        mode.policy_binding(&prefix_bytes),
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{zk::AkitaZkScheduleArtifacts, AkitaScheduleArtifacts};

    #[test]
    #[expect(clippy::unwrap_used, reason = "recorded Whiteout setup and pad layout")]
    fn release_keeps_retained_and_independently_prepared_tails() {
        let directory = AkitaScheduleArtifacts::packaged_directory();
        let cases: Vec<ZkScheduleCase> =
            serde_json::from_slice(&fs::read(directory.join("whiteout-cases.json")).unwrap())
                .unwrap();
        let case = cases.iter().find(|case| case.pads.is_some()).unwrap();
        let layout = case.layout().unwrap().unwrap();
        let config = AkitaZkConfig::new(case.cut, 7, 256).unwrap();
        let artifacts =
            AkitaZkScheduleArtifacts::from_directory(&directory, config, CompletionMode::Direct)
                .unwrap();
        let setup =
            AkitaZkSetup::from_zk_schedule_artifacts(case.group.into(), Arc::new(artifacts));
        let shape = setup.prepare_shape(&case.shape()).unwrap();

        let shared = Arc::downgrade(&shape.retain_tail(&layout).unwrap());
        shape.release_tail(&layout).unwrap();
        assert!(shared.upgrade().is_none());

        shape.verifier_shape().prepare_tail(&layout).unwrap();
        shape.prepare_tail_prover(&layout).unwrap();
        let retained = shape.retain_tail(&layout).unwrap();
        let weak = Arc::downgrade(&retained);
        shape.release_tail(&layout).unwrap();
        assert!(Arc::ptr_eq(&retained, &shape.retain_tail(&layout).unwrap()));
        drop(retained);
        shape.release_tail(&layout).unwrap();
        assert!(weak.upgrade().is_none());

        // The independent verifier still occupies its slot, so only the
        // prover cache and this handle own the replacement.
        let replacement = shape.retain_tail(&layout).unwrap();
        assert_eq!(Arc::strong_count(&replacement), 2);
    }
}
