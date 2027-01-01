//! Verifier state shared across setups: one seed-derived matrix, the setup-prefix
//! commitments it needs, and one backend verifier per distinct catalog.
//! The matrix is derived from the public seed and the commitments are taken from
//! the setups, unless a complete, borrowed setup is supplied through explicit
//! provisioning.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use akita_config::{CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{
    setup_prefix_slot_field_elements, verifier_setup_matrix_capacity_for_schedule, SetupMode,
    SetupPrefixSlotId,
};
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{
    derive_public_matrix_prefix, sample_akita_setup_seed, AkitaExpandedSetup, AkitaSetupDescriptor,
};
use jolt_openings::OpeningsError;

use crate::adapters::{
    invalid_setup, AkitaBackendVerifierSetup, AkitaDenseCatalog, AkitaSetupPrefixes,
    BackendVerifierCache,
};
use crate::one_hot_family::with_one_hot_family;
use crate::one_hot_family::AkitaOneHotCatalog;
use crate::pool::with_backend_pool;
use crate::prepared::PreparedBytes;
use crate::{AkitaField, AkitaVerifierSetup, TrustedBytes};

#[derive(Clone, Debug)]
pub struct AkitaVerifierRequirements {
    pub(crate) max_num_vars: usize,
    pub(crate) max_total_batch_polys: usize,
    pub retained_field_elements: usize,
    pub prefix_field_elements: usize,
    pub prefix_slots: BTreeSet<SetupPrefixSlotId>,
}

impl AkitaVerifierRequirements {
    /// One state's capacity, the per-field maximum over `setups` including each
    /// one-hot catalog's backend arity, and what every distinct catalog needs at it.
    pub fn for_setups(setups: &[AkitaVerifierSetup]) -> Result<Self, OpeningsError> {
        if setups.is_empty() {
            return Err(invalid_setup("verifier provisioning requires a catalog"));
        }
        let mut requirements = Self {
            max_num_vars: 0,
            max_total_batch_polys: 0,
            retained_field_elements: 1,
            prefix_field_elements: 1,
            prefix_slots: BTreeSet::new(),
        };
        for setup in setups {
            let (mut max_num_vars, max_total_batch_polys) = setup.required_capacity();
            if setup.schedule_artifacts.one_hot().is_some() {
                max_num_vars = max_num_vars.max(setup.one_hot_backend_num_vars()?);
            }
            requirements.max_num_vars = requirements.max_num_vars.max(max_num_vars);
            requirements.max_total_batch_polys = requirements
                .max_total_batch_polys
                .max(max_total_batch_polys);
        }
        // Every catalog's verifier admits rows up to the state's descriptor, so each
        // is sized at that capacity and gets the prefix slots of every row it admits.
        for (index, setup) in setups.iter().enumerate() {
            if setups
                .iter()
                .take(index)
                .any(|earlier| earlier.same_catalog(setup))
            {
                continue;
            }
            if setup.schedule_artifacts.dense().is_some() {
                requirements.include(setup.dense_catalog()?)?;
            }
            if setup.schedule_artifacts.one_hot().is_some() {
                with_one_hot_family!(scheme setup.typed_one_hot_catalog()?, |scheme| {
                    requirements.include(scheme)
                })?;
            }
        }
        Ok(requirements)
    }

    fn include<Cfg: CommitmentConfig<Field = AkitaField>>(
        &mut self,
        catalog: &TrustedScheduleCatalog<Cfg>,
    ) -> Result<(), OpeningsError> {
        let rows = catalog
            .rows_within_setup_capacity(self.max_num_vars, self.max_total_batch_polys)
            .map_err(invalid_setup)?;
        if rows.is_empty() {
            return Err(invalid_setup(
                "verifier capacity admits no rows in a requested catalog",
            ));
        }
        for row in rows {
            let layout = row.profiles().opening_layout().map_err(invalid_setup)?;
            let capacity = verifier_setup_matrix_capacity_for_schedule(
                row.schedule(),
                &layout,
                SetupMode::Check,
            )
            .map_err(invalid_setup)?;
            self.retained_field_elements = self
                .retained_field_elements
                .max(capacity.num_field_elements);
        }
        let akita =
            SetupRequirements::from_catalog(catalog, self.max_num_vars, self.max_total_batch_polys)
                .map_err(invalid_setup)?;
        for id in akita.prefix_slot_ids() {
            self.prefix_field_elements = self
                .prefix_field_elements
                .max(setup_prefix_slot_field_elements(id).map_err(invalid_setup)?);
            let _ = self.prefix_slots.insert(id.clone());
        }
        Ok(())
    }

    /// The descriptor of this state's key holding `num_field_elements`.
    fn descriptor(&self, num_field_elements: usize) -> AkitaSetupDescriptor {
        AkitaSetupDescriptor {
            max_num_vars: self.max_num_vars,
            max_num_batched_polys: self.max_total_batch_polys,
            num_field_elements,
            setup_seed: sample_akita_setup_seed(),
        }
    }

    /// Borrow a key exported for exactly this request's capacity, keeping only
    /// the required prefix slots. The descriptor match rejects a key built for
    /// another capacity or seed; it does not establish the key's provenance.
    fn check_key(
        &self,
        key: AkitaBackendVerifierSetup,
    ) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
        if key.expanded().descriptor() != &self.descriptor(self.retained_field_elements) {
            return Err(invalid_setup(
                "trusted setup descriptor does not match requested capacity",
            ));
        }
        let prefixes = self.required_prefixes(&[key.prefix_slots()], None)?;
        AkitaBackendVerifierSetup::from_parts(Arc::clone(key.expanded()), prefixes)
            .map_err(invalid_setup)
    }

    /// The required prefix slots, each from the first of `sources` holding it.
    /// `generate_prefixes` derives the slots no source holds; without it they
    /// are an error.
    fn required_prefixes(
        &self,
        sources: &[&AkitaSetupPrefixes],
        generate_prefixes: Option<&PrefixBuilder<'_>>,
    ) -> Result<AkitaSetupPrefixes, OpeningsError> {
        let seed = sample_akita_setup_seed();
        if sources.iter().any(|source| source.setup_seed() != &seed) {
            return Err(invalid_setup(
                "setup-prefix commitments use a different seed",
            ));
        }
        let missing = self
            .prefix_slots
            .iter()
            .filter(|id| sources.iter().all(|source| source.get(id).is_none()))
            .cloned()
            .collect::<Vec<_>>();
        let generated = match generate_prefixes {
            Some(generate) if !missing.is_empty() => Some(generate(
                &self.descriptor(self.prefix_field_elements),
                &missing,
            )?),
            Some(_) | None => None,
        };
        let mut prefixes = AkitaSetupPrefixes::new(seed);
        for id in &self.prefix_slots {
            let slot = sources
                .iter()
                .copied()
                .chain(generated.as_ref())
                .find_map(|source| source.get(id))
                .ok_or_else(|| {
                    invalid_setup("setup-prefix commitments lack a slot this capacity requires")
                })?;
            if sources
                .iter()
                .filter_map(|source| source.get(id))
                .any(|other| other != slot)
            {
                return Err(invalid_setup(
                    "conflicting setup-prefix commitments for one slot",
                ));
            }
            prefixes.insert(slot.clone()).map_err(invalid_setup)?;
        }
        Ok(prefixes)
    }

    fn derive_key(
        &self,
        prefixes: AkitaSetupPrefixes,
    ) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
        let fields = self.retained_field_elements;
        let seed = sample_akita_setup_seed();
        let expanded = Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                self.descriptor(fields),
                derive_public_matrix_prefix(fields, &seed),
            ),
        );
        AkitaBackendVerifierSetup::from_parts(expanded, prefixes).map_err(invalid_setup)
    }
}

/// Derives setup-prefix commitments from the public seed; only a build that
/// links the prover has one.
pub type PrefixGenerator =
    fn(&AkitaSetupDescriptor, &[SetupPrefixSlotId]) -> Result<AkitaSetupPrefixes, OpeningsError>;

type PrefixBuilder<'a> = dyn Fn(&AkitaSetupDescriptor, &[SetupPrefixSlotId]) -> Result<AkitaSetupPrefixes, OpeningsError>
    + Sync
    + 'a;

pub struct Prepared {
    pub material: AkitaBackendVerifierSetup,
    /// One setup per distinct catalog, holding that catalog's backend verifiers.
    catalogs: Vec<AkitaVerifierSetup>,
}

impl Prepared {
    /// State over the seed-derived matrix and the setups' stored setup-prefix
    /// commitments. A joint capacity can admit rows needing a commitment no
    /// setup stores; `generate_prefixes` derives those.
    pub fn new(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
        generate_prefixes: Option<PrefixGenerator>,
    ) -> Result<Self, OpeningsError> {
        Self::build(setups, |requirements, setups| {
            let stored = setups
                .iter()
                .filter_map(|setup| setup.setup_prefixes.as_ref())
                .collect::<Vec<_>>();
            with_backend_pool(|| {
                let prefixes = requirements.required_prefixes(
                    &stored,
                    generate_prefixes
                        .as_ref()
                        .map(|generate| generate as &PrefixBuilder<'_>),
                )?;
                requirements.derive_key(prefixes)
            })
        })
    }

    fn build(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
        material_for: impl FnOnce(
            &AkitaVerifierRequirements,
            &[AkitaVerifierSetup],
        ) -> Result<AkitaBackendVerifierSetup, OpeningsError>,
    ) -> Result<Self, OpeningsError> {
        let mut requested = Vec::new();
        for setup in setups {
            let setup = setup?;
            setup.check_group_width()?;
            requested.push(setup);
        }
        let requirements = AkitaVerifierRequirements::for_setups(&requested)?;
        let material = material_for(&requirements, &requested)?;
        let mut catalogs: Vec<AkitaVerifierSetup> = Vec::new();
        for mut setup in requested {
            if catalogs.iter().any(|catalog| catalog.same_catalog(&setup)) {
                continue;
            }
            setup.backend_cache = setup.backend_cache.decoded_only();
            let artifacts = &setup.schedule_artifacts;
            let dense = artifacts.dense().map(|_| material.clone());
            let one_hot = artifacts.one_hot().map(|_| material.clone());
            setup.prime_backend_cache(dense, one_hot)?;
            catalogs.push(setup);
        }
        Ok(Self { material, catalogs })
    }

    fn size(&self) -> usize {
        self.material.expanded().descriptor().num_field_elements
    }

    /// The prepared catalog serving `setup`: identical catalog bytes, within the
    /// capacity every catalog of this state is provisioned at.
    pub fn catalog(&self, setup: &AkitaVerifierSetup) -> Option<&AkitaVerifierSetup> {
        let descriptor = self.material.expanded().descriptor();
        let (num_vars, total_polys) = setup.required_capacity();
        if num_vars > descriptor.max_num_vars || total_polys > descriptor.max_num_batched_polys {
            return None;
        }
        self.catalogs
            .iter()
            .find(|catalog| catalog.same_catalog(setup))
    }
}

/// Verifier state prepared ahead of proofs. While a value is alive, a setup with
/// a prepared catalog's bytes that fits the state's capacity attaches to it on
/// first use instead of building its own. Dropping every value stops new setups
/// from attaching; setups already attached keep their verifiers.
///
/// Native applications can export the complete matrix and prefix registry with
/// [`Self::prepared_setup_bytes`] and import them on another machine with
/// [`Self::prepare_with_trusted_setup`]. Both preparation paths admit every
/// catalog row within the state's capacity. A guest that instead trusts an
/// expanded key and terminal NTT cache for one selected row uses
/// [`AkitaVerifierSetup::prepare_verifier`].
#[derive(Clone)]
#[must_use = "setups attach to the prepared state only while it is alive"]
pub struct AkitaVerifierResources {
    /// Holds the published state; the registry only keeps a weak reference.
    prepared: Arc<Prepared>,
}

impl AkitaVerifierResources {
    /// Audit each distinct catalog, derive one matrix from the public seed, and
    /// take the setup-prefix commitments it needs from the setups.
    ///
    /// Setups prepared together share one state at the per-field maximum of their
    /// capacities, including each one-hot catalog's backend arity, and every
    /// catalog in it is provisioned at that maximum. Prepare
    /// very different shapes separately: together they can cost more than apart,
    /// and the joint capacity can admit rows needing setup-prefix commitments no
    /// setup stores. A host that links the prover derives those with
    /// `jolt_akita::prepare_verifier_resources`.
    pub fn prepare(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
    ) -> Result<Self, OpeningsError> {
        Ok(Self::publish(Prepared::new(setups, None)?))
    }

    #[doc(hidden)]
    pub fn prepare_with_prefix_generator(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
        generate_prefixes: PrefixGenerator,
    ) -> Result<Self, OpeningsError> {
        Ok(Self::publish(Prepared::new(
            setups,
            Some(generate_prefixes),
        )?))
    }

    /// Export the complete backend key as a self-aligning detached body.
    ///
    /// A trusted producer writes these bytes once. A consumer authenticates them
    /// and calls [`Self::prepare_with_trusted_setup`] over immutable backing.
    /// This export serializes the full matrix and allocates an owned body, so it
    /// belongs on the producer. The format reuses the prepared-payload framing
    /// of [`AkitaVerifierSetup::detach_prepared_payloads`].
    pub fn prepared_setup_bytes(&self) -> Result<Vec<u8>, OpeningsError> {
        let material = &self.prepared.material;
        let mut bytes = Vec::with_capacity(material.serialized_size(Compress::No));
        material
            .serialize_with_mode(&mut bytes, Compress::No)
            .map_err(invalid_setup)?;
        let offset =
            AkitaExpandedSetup::<AkitaField>::coefficient_offset(&bytes).map_err(invalid_setup)?;
        PreparedBytes::from(bytes).detach(offset)
    }

    /// Prepare general verifiers over an authenticated, complete backend key.
    ///
    /// The matrix is borrowed in place: this path does not allocate or derive a
    /// matrix copy. It audits the ordinary catalogs, validates the exact joined
    /// capacity and required prefix slots, and builds the usual terminal caches.
    /// Every catalog row admitted by [`Self::prepare`] remains admitted; no row
    /// is selected ahead of proofs and no missing material is derived as fallback.
    ///
    /// This trusts the matrix words as canonical and seed-derived, as well as
    /// the prefix commitments. `body` must be an immutable, authenticated body exported by
    /// [`Self::prepared_setup_bytes`], satisfying [`TrustedBytes`]' process-lifetime
    /// contract. Descriptor and slot checks do not establish that provenance.
    /// Applications can use read-only file backing to avoid a large heap copy;
    /// file size and virtual address space are still required. Proofs may touch
    /// additional matrix pages, so this does not bound verification RSS.
    pub fn prepare_with_trusted_setup(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
        body: TrustedBytes,
    ) -> Result<Self, OpeningsError> {
        Ok(Self::publish(Prepared::build(
            setups,
            |requirements, _| {
                let key = AkitaBackendVerifierSetup::borrow_trusted(PreparedBytes::payload(body)?)
                    .map_err(invalid_setup)?;
                requirements.check_key(key)
            },
        )?))
    }

    fn publish(prepared: Prepared) -> Self {
        let prepared = Arc::new(prepared);
        PREPARED_VERIFIER_RESOURCES.publish(&prepared);
        Self { prepared }
    }
}

/// Live prepared states, held weakly so each dies with its last handle.
#[derive(Default)]
pub struct PreparedRegistry {
    live: Mutex<Vec<Weak<Prepared>>>,
}

impl PreparedRegistry {
    pub const fn new() -> Self {
        Self {
            live: Mutex::new(Vec::new()),
        }
    }

    /// The live states, newest first. Matching runs after the lock is released:
    /// comparing catalogs reads megabytes.
    pub fn states(&self) -> Vec<Arc<Prepared>> {
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.retain(|prepared| prepared.strong_count() > 0);
        live.iter().rev().filter_map(Weak::upgrade).collect()
    }

    pub fn publish(&self, prepared: &Arc<Prepared>) {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::downgrade(prepared));
    }

    /// A live prepared catalog with exactly `setup`'s bytes, already decoded and audited.
    fn prepared_catalog<T>(
        &self,
        setup: &AkitaVerifierSetup,
        decoded: impl Fn(&BackendVerifierCache) -> Option<T>,
    ) -> Option<T> {
        self.states().iter().find_map(|state| {
            state
                .catalogs
                .iter()
                .find(|catalog| catalog.same_catalog(setup))
                .and_then(|catalog| decoded(&catalog.backend_cache))
        })
    }

    pub(crate) fn decoded_dense(
        &self,
        setup: &AkitaVerifierSetup,
    ) -> Option<Arc<AkitaDenseCatalog>> {
        self.prepared_catalog(setup, BackendVerifierCache::decoded_dense)
    }

    pub(crate) fn decoded_one_hot(
        &self,
        setup: &AkitaVerifierSetup,
    ) -> Option<Arc<AkitaOneHotCatalog>> {
        self.prepared_catalog(setup, BackendVerifierCache::decoded_one_hot)
    }

    /// Attach `setup` to the smallest live state that covers it, the newest among
    /// equals. Otherwise build state for it alone; it is not published, and its
    /// verifiers live in `setup` and its clones. No lock is held while building: the build runs on
    /// the backend's rayon pool, which may run another verification on this
    /// thread while it waits.
    pub fn attach(&self, setup: &AkitaVerifierSetup) -> Result<(), OpeningsError> {
        if self.attach_prepared(setup)? {
            return Ok(());
        }
        let own = Prepared::new([Ok(setup.clone())], None)?;
        let catalog = own
            .catalog(setup)
            .ok_or_else(|| invalid_setup("verifier state does not cover its setup"))?;
        setup.backend_cache.adopt(&catalog.backend_cache);
        Ok(())
    }

    pub(crate) fn attach_prepared(
        &self,
        setup: &AkitaVerifierSetup,
    ) -> Result<bool, OpeningsError> {
        setup.check_group_width()?;
        let states = self.states();
        let covering = states
            .iter()
            .filter_map(|state| state.catalog(setup).map(|catalog| (state.size(), catalog)))
            .min_by_key(|(size, _)| *size);
        let Some((_, catalog)) = covering else {
            return Ok(false);
        };
        setup.backend_cache.adopt(&catalog.backend_cache);
        Ok(true)
    }
}

pub(crate) static PREPARED_VERIFIER_RESOURCES: PreparedRegistry = PreparedRegistry::new();

impl AkitaVerifierSetup {
    /// Store the setup-prefix commitments that verifying at this setup's own
    /// capacity requires: from `sources` where they hold them, else derived by
    /// `generate_prefixes`.
    #[doc(hidden)]
    pub fn store_setup_prefixes(
        &mut self,
        sources: &[&AkitaSetupPrefixes],
        generate_prefixes: impl Fn(
                &AkitaSetupDescriptor,
                &[SetupPrefixSlotId],
            ) -> Result<AkitaSetupPrefixes, OpeningsError>
            + Sync,
    ) -> Result<(), OpeningsError> {
        let requirements = AkitaVerifierRequirements::for_setups(std::slice::from_ref(self))?;
        self.setup_prefixes = if requirements.prefix_slots.is_empty() {
            None
        } else {
            Some(with_backend_pool(|| {
                requirements.required_prefixes(sources, Some(&generate_prefixes))
            })?)
        };
        Ok(())
    }

    pub(crate) fn same_catalog(&self, other: &Self) -> bool {
        self.one_hot_k == other.one_hot_k
            && self.prepared == other.prepared
            && (Arc::ptr_eq(&self.schedule_artifacts, &other.schedule_artifacts)
                || self.schedule_artifacts == other.schedule_artifacts)
    }

    // A view can itself be transported or used to prepare the shared cache.
    fn required_capacity(&self) -> (usize, usize) {
        self.admitted_shapes.iter().fold(
            (self.max_num_vars, self.max_total_batch_polys),
            |(vars, polys), shape| {
                (
                    vars.max(shape.max_num_vars),
                    polys.max(shape.max_total_batch_polys),
                )
            },
        )
    }

    fn check_group_width(&self) -> Result<(), OpeningsError> {
        if self.max_num_polys_per_commitment_group == 0
            || self.max_num_polys_per_commitment_group > self.max_total_batch_polys
        {
            return Err(invalid_setup(
                "verifier group width must fit its batch capacity",
            ));
        }
        Ok(())
    }
}
