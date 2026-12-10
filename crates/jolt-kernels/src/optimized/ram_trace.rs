//! Sparse per-cycle RAM addresses and values shared across RAM kernels.
//! [`SharedRamAddresses`] survives stages 2–6b; each [`RamAccessColumns`] owns
//! one generation of values, collected in stage 2 and again in stage 4.

use core::marker::PhantomData;
use std::ops::Index;
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
use std::sync::Mutex;
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::thread::{Builder, JoinHandle};

use jolt_field::JoltField;
use jolt_poly::EqPolynomial;
#[cfg(feature = "parallel")]
use jolt_utils::FirstErrorLatch;
use jolt_witness::witnesses::{RamReadValue, RamWriteValue, RemappedRamAddress};
#[cfg(feature = "parallel")]
use jolt_witness::RandomAccessRows;
use jolt_witness::{stream_witnesses, JoltWitnessPlane, StreamConsumer, WitnessBundle};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(all(feature = "metal", target_os = "macos"))]
use super::support::run_in_background_pool;
use super::support::BundleAccess;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::SumcheckKernelError;
use crate::{KernelError, ProofSession};

const SPLIT_CHUNK: usize = 1 << 16;

#[cfg(feature = "parallel")]
const PAR_CHUNK: usize = 1 << 14;

/// `addresses` sentinel for cycles with no (remappable) RAM access. The RAM
/// geometry admits `log_K = 32`, but `encode_address` refuses a remapped
/// address equal to the sentinel, so the optimized kernels cannot prove an
/// access to the last word of a `2^32`-word domain; they fail instead of
/// treating it as no access.
pub(crate) const NO_ACCESS: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct RamValueBundle {
    pre_value: RamReadValue,
    post_value: RamWriteValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct RamAddressBundle {
    address: RemappedRamAddress,
}

/// Pack a remapped address. The column is `u32` because it outlives every
/// other trace-sized RAM array (stages 2–6b); the sparse matrices index it
/// as `u32` as well.
fn encode_address<F: JoltField>(address: Option<u64>) -> Result<u32, KernelError<F>> {
    let Some(address) = address else {
        return Ok(NO_ACCESS);
    };
    match u32::try_from(address) {
        Ok(address) if address != NO_ACCESS => Ok(address),
        _ => Err(KernelError::Unsupported {
            reason: "optimized RAM kernels pack remapped addresses as u32 below the u32::MAX \
                     no-access sentinel",
        }),
    }
}

/// Bytes `value_generations` collected generations of RAM access columns
/// hold over `prefix_cycles` cycles before the trace's constant suffix, or
/// `None` past `usize::MAX`: the `u32` address column once, one backing
/// however many handles and generations share it, and the two `u64` value
/// columns of each [`RamAccessColumns::collect_full`] call, each truncated to
/// at most `prefix_cycles` entries. Excludes allocator slack.
pub fn ram_access_columns_bytes(prefix_cycles: usize, value_generations: usize) -> Option<usize> {
    let row_bytes = value_generations
        .checked_mul(2 * size_of::<u64>())?
        .checked_add(size_of::<u32>())?;
    prefix_cycles.checked_mul(row_bytes)
}

/// Bytes a [`RamAccessColumns::collect_full`] call holds while it collects,
/// beyond its generation's share of [`ram_access_columns_bytes`], or `None`
/// past `usize::MAX`: each value column's row at the constant suffix,
/// collected before the truncation, and the copy one column's
/// `shrink_to_fit` may allocate beside the other. Excludes collector
/// bookkeeping.
pub fn ram_value_collection_bytes(prefix_cycles: usize) -> Option<usize> {
    prefix_cycles.checked_add(2)?.checked_mul(size_of::<u64>())
}

/// A logical RAM address column with an implicit no-access suffix.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamAddresses {
    values: Vec<u32>,
    cycles: usize,
    /// `validate_addresses` reuses this maximum instead of rescanning the trace for each RAM kernel.
    max_address: Option<u32>,
}

impl RamAddresses {
    fn new(mut values: Vec<u32>, cycles: usize) -> Self {
        assert!(values.len() <= cycles);
        let prefix = values
            .iter()
            .rposition(|&address| address != NO_ACCESS)
            .map_or(0, |i| i + 1);
        values.truncate(prefix);
        values.shrink_to_fit();
        let accessed = |address: &u32| *address != NO_ACCESS;
        #[cfg(feature = "parallel")]
        let max_address = values.par_iter().copied().filter(accessed).max();
        #[cfg(not(feature = "parallel"))]
        let max_address = values.iter().copied().filter(accessed).max();
        Self {
            values,
            cycles,
            max_address,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.cycles
    }

    pub(crate) fn prefix(&self) -> &[u32] {
        &self.values
    }

    pub(crate) fn prefix_len(&self) -> usize {
        self.values.len()
    }
}

impl From<Vec<u32>> for RamAddresses {
    fn from(values: Vec<u32>) -> Self {
        let cycles = values.len();
        Self::new(values, cycles)
    }
}

impl Index<usize> for RamAddresses {
    type Output = u32;

    #[inline]
    fn index(&self, index: usize) -> &u32 {
        if let Some(value) = self.values.get(index) {
            return value;
        }
        assert!(index < self.cycles);
        &NO_ACCESS
    }
}

/// Session-shared remapped addresses; [`NO_ACCESS`] marks absent accesses.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SharedRamAddresses(pub(crate) Arc<RamAddresses>);

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
#[derive(Clone)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct PendingRamAddresses(
    #[cfg_attr(feature = "allocative", allocative(skip))] Arc<Mutex<PendingAddresses>>,
);

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
enum PendingAddresses {
    Collecting(Option<JoinHandle<Result<Arc<RamAddresses>, String>>>),
    Collected(Result<Arc<RamAddresses>, String>),
}

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
impl Drop for PendingAddresses {
    fn drop(&mut self) {
        if let Self::Collecting(handle) = self {
            if let Some(handle) = handle.take() {
                if let Err(payload) = handle.join() {
                    if !std::thread::panicking() {
                        std::panic::resume_unwind(payload);
                    }
                }
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn host_bg_error<F: JoltField>(message: String) -> KernelError<F> {
    SumcheckKernelError::ComputeBackend {
        backend: "host",
        message,
    }
    .into()
}

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
impl PendingRamAddresses {
    pub(crate) fn get<F: JoltField>(&self) -> Result<Arc<RamAddresses>, KernelError<F>> {
        let mut state = self.0.lock().map_err(|_| KernelError::InvariantViolation {
            reason: "background RAM address collection lock poisoned",
        })?;
        if let PendingAddresses::Collecting(slot) = &mut *state {
            if let Some(handle) = slot.take() {
                let result = match handle.join() {
                    Ok(result) => result,
                    Err(payload) => std::panic::resume_unwind(payload),
                };
                *state = PendingAddresses::Collected(result);
            }
        }
        match &*state {
            PendingAddresses::Collected(Ok(addresses)) => Ok(Arc::clone(addresses)),
            PendingAddresses::Collected(Err(message)) => Err(host_bg_error(message.clone())),
            PendingAddresses::Collecting(_) => Err(KernelError::InvariantViolation {
                reason: "background RAM address collection failed",
            }),
        }
    }
}

impl SharedRamAddresses {
    #[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
    pub(crate) fn begin<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Option<PendingRamAddresses> {
        let cycles = 1usize << log_t;
        if let Some(shared) = session.state::<Self>() {
            return (shared.0.len() == cycles).then(|| {
                PendingRamAddresses(Arc::new(Mutex::new(PendingAddresses::Collected(Ok(
                    Arc::clone(&shared.0),
                )))))
            });
        }
        if let Some(pending) = session.state::<PendingRamAddresses>() {
            return Some(pending.clone());
        }
        let access = witness.random_access().filter(|a| cycles <= a.cycles())?;
        Some(Self::begin_resident::<F>(session, access, cycles))
    }

    #[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
    fn begin_resident<F: JoltField>(
        session: &mut ProofSession,
        access: RandomAccessRows,
        cycles: usize,
    ) -> PendingRamAddresses {
        let state = match Builder::new()
            .name("ram-addresses".to_owned())
            .stack_size(64 << 20)
            .spawn(move || {
                let _span = tracing::info_span!("SharedRamAddresses::collect").entered();
                run_in_background_pool(|| {
                    let [addresses] =
                        collect_split_columns_resident::<F, RamAddressBundle, u32, 1>(
                            &access,
                            cycles,
                            [NO_ACCESS],
                            &|bundle| encode_address(bundle.address.0).map(|address| [address]),
                        )
                        .map_err(|error| error.to_string())?;
                    Ok(Arc::new(RamAddresses::new(addresses, cycles)))
                })
            }) {
            Ok(handle) => PendingAddresses::Collecting(Some(handle)),
            Err(error) => {
                PendingAddresses::Collected(Err(format!("failed to spawn ram-addresses: {error}")))
            }
        };
        let pending = PendingRamAddresses(Arc::new(Mutex::new(state)));
        session.park(pending.clone());
        pending
    }

    /// Collect once, then return shared references.
    pub fn shared<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Result<Arc<RamAddresses>, KernelError<F>> {
        let addresses = if let Some(shared) = session.state::<Self>() {
            Arc::clone(&shared.0)
        } else {
            #[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
            let pending = match session.take::<PendingRamAddresses>() {
                Some(pending) => {
                    let collected = pending.get::<F>()?;
                    (collected.len() == 1usize << log_t).then_some(collected)
                }
                None => None,
            };
            #[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
            let addresses = match pending {
                Some(addresses) => addresses,
                None => collect_addresses(witness, log_t)?,
            };
            #[cfg(not(all(feature = "parallel", feature = "metal", target_os = "macos")))]
            let addresses = collect_addresses(witness, log_t)?;
            session.park(Self(Arc::clone(&addresses)));
            addresses
        };
        // Reuse by type must not cross trace domains.
        if addresses.len() != 1usize << log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "session-shared RAM address column".to_owned(),
                expected: 1usize << log_t,
                got: addresses.len(),
            });
        }
        Ok(addresses)
    }
}

/// Remapped addresses with the trace's implicit no-access suffix.
pub(crate) fn collect_addresses<F: JoltField>(
    witness: &dyn JoltWitnessPlane<F>,
    log_t: usize,
) -> Result<Arc<RamAddresses>, KernelError<F>> {
    let cycles = 1usize << log_t;
    let [addresses] = collect_split_columns::<F, RamAddressBundle, u32, 1>(
        witness,
        cycles,
        [NO_ACCESS],
        |bundle| encode_address(bundle.address.0).map(|address| [address]),
    )?;
    Ok(Arc::new(RamAddresses::new(addresses, cycles)))
}

#[cfg(all(feature = "parallel", feature = "metal", target_os = "macos"))]
fn collect_split_columns_resident<F: JoltField, B, T, const N: usize>(
    access: &RandomAccessRows,
    cycles: usize,
    padding: [T; N],
    split: &(impl Fn(&B) -> Result<[T; N], KernelError<F>> + Sync),
) -> Result<[Vec<T>; N], KernelError<F>>
where
    B: WitnessBundle + Copy + PartialEq + Send + Sync,
    T: Copy + PartialEq + Send + Sync,
{
    let mut retained = cycles;
    let prefix = BundleAccess::<B>::View(access).constant_suffix_start(cycles)?;
    if prefix < cycles && split(&access.window::<B>(prefix)?)? == padding {
        retained = prefix + 1;
    }
    collect_split_columns_par(access, retained, split)
}

/// The value columns of a trace while a thread of their own collects them
/// ([`RamAccessColumns::begin`]).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct PendingRamValues {
    cycles: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    collecting: Option<Result<JoinHandle<Result<RamAccessColumns, String>>, String>>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl Drop for PendingRamValues {
    fn drop(&mut self) {
        if let Some(Ok(handle)) = self.collecting.take() {
            if let Err(payload) = handle.join() {
                if !std::thread::panicking() {
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }
}

/// Work a head start runs over the collected columns before it hands them
/// to the first RAM stage.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) type BesideRamColumns = Box<dyn FnOnce(&RamAccessColumns) + Send>;

fn collect_split_columns<F: JoltField, B, T, const N: usize>(
    witness: &dyn JoltWitnessPlane<F>,
    cycles: usize,
    padding: [T; N],
    split: impl Fn(&B) -> Result<[T; N], KernelError<F>> + Send + Sync,
) -> Result<[Vec<T>; N], KernelError<F>>
where
    B: WitnessBundle + Copy + PartialEq + Send + Sync,
    T: Copy + PartialEq + Send + Sync,
{
    let mut retained = cycles;
    if let Some(access) = witness.random_access() {
        if cycles <= access.cycles() {
            let prefix = BundleAccess::<B>::View(&access).constant_suffix_start(cycles)?;
            if prefix < cycles && split(&access.window::<B>(prefix)?)? == padding {
                retained = prefix + 1;
            }
        }
        #[cfg(feature = "parallel")]
        if cycles <= access.cycles() {
            return collect_split_columns_par(&access, retained, &split);
        }
    }
    let cycles = retained;
    struct ColumnSplitter<F: JoltField, B, S, T, const N: usize> {
        columns: [Vec<T>; N],
        split: S,
        error: Option<KernelError<F>>,
        _bundle: PhantomData<B>,
    }
    impl<F: JoltField, B, S, T, const N: usize> StreamConsumer for ColumnSplitter<F, B, S, T, N>
    where
        B: WitnessBundle + Copy + Send + Sync,
        S: Fn(&B) -> Result<[T; N], KernelError<F>> + Send + Sync,
        T: Copy + Send + Sync,
    {
        type Witness = B;

        fn consume(&mut self, chunk: &[B]) {
            for bundle in chunk {
                match (self.split)(bundle) {
                    Ok(values) => {
                        for (column, value) in self.columns.iter_mut().zip(values) {
                            column.push(value);
                        }
                    }
                    Err(failure) => {
                        if self.error.is_none() {
                            self.error = Some(failure);
                        }
                    }
                }
            }
        }
    }
    let mut consumers = (ColumnSplitter {
        columns: core::array::from_fn(|_| Vec::with_capacity(cycles)),
        split,
        error: None,
        _bundle: PhantomData::<B>,
    },);
    stream_witnesses(witness, 0..cycles, SPLIT_CHUNK, &mut consumers)?;
    let ColumnSplitter { columns, error, .. } = consumers.0;
    if let Some(failure) = error {
        return Err(failure);
    }
    Ok(columns)
}

#[cfg(feature = "parallel")]
fn collect_split_columns_par<F: JoltField, B, T, const N: usize>(
    access: &RandomAccessRows,
    cycles: usize,
    split: &(impl Fn(&B) -> Result<[T; N], KernelError<F>> + Sync),
) -> Result<[Vec<T>; N], KernelError<F>>
where
    B: WitnessBundle + Copy + Send + Sync,
    T: Copy + Send + Sync,
{
    use core::mem::MaybeUninit;
    let mut columns: [Vec<T>; N] = core::array::from_fn(|_| Vec::with_capacity(cycles));
    let chunk_count = cycles.div_ceil(PAR_CHUNK).max(1);
    let error = FirstErrorLatch::new();
    {
        let mut chunk_views: Vec<[&mut [MaybeUninit<T>]; N]> = Vec::with_capacity(chunk_count);
        let mut rests: [&mut [MaybeUninit<T>]; N] = columns
            .each_mut()
            .map(|column| &mut column.spare_capacity_mut()[..cycles]);
        for chunk_index in 0..chunk_count {
            let take = PAR_CHUNK.min(cycles - chunk_index * PAR_CHUNK);
            let mut views: [&mut [MaybeUninit<T>]; N] =
                core::array::from_fn(|_| Default::default());
            for (view, rest) in views.iter_mut().zip(rests.iter_mut()) {
                let (head, tail) = core::mem::take(rest).split_at_mut(take);
                *view = head;
                *rest = tail;
            }
            chunk_views.push(views);
        }
        chunk_views
            .into_par_iter()
            .enumerate()
            .for_each(|(chunk_index, mut views)| {
                let base = chunk_index * PAR_CHUNK;
                let take = PAR_CHUNK.min(cycles - base);
                for offset in 0..take {
                    let values = access
                        .window::<B>(base + offset)
                        .map_err(KernelError::from)
                        .and_then(|bundle| split(&bundle));
                    match values {
                        Ok(values) => {
                            for (view, value) in views.iter_mut().zip(values) {
                                let _ = view[offset].write(value);
                            }
                        }
                        Err(failure) => {
                            error.record(base + offset, failure);
                            return;
                        }
                    }
                }
            });
    }
    if let Some(failure) = error.take() {
        return Err(failure);
    }
    // SAFETY: successful chunks initialized every slot in each disjoint span.
    unsafe {
        for column in &mut columns {
            column.set_len(cycles);
        }
    }
    Ok(columns)
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamAccessColumns {
    pub addresses: Arc<RamAddresses>,
    /// Pre-access value, or zero without an access.
    pub pre_values: Vec<u64>,
    /// Post-access word value per cycle (equals the pre-value for reads).
    pub post_values: Vec<u64>,
    #[cfg_attr(
        not(feature = "parallel"),
        expect(dead_code, reason = "parallel-only cache")
    )]
    pub first_accesses: Option<Vec<u32>>,
}

/// Stage-2 columns retained for the stage-4 value check. The values occupy up to `16·T` bytes;
/// the optional first-access cache adds one `u32` per address through the highest accessed address.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamAccessColumnsCarry(pub RamAccessColumns);

impl RamAccessColumns {
    /// Reuse or create the shared address column, then collect the values.
    ///
    /// Two bundle passes instead of one fused pass: the `u32` address column
    /// outlives the `u64` values by four stages, so it is collected on its
    /// own. Unless stage 2 retains the columns for stage 4, a second trace read avoids holding
    /// up to `16·T` bytes of value data between stages.
    pub fn collect_full<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Result<Self, KernelError<F>> {
        let cycles = 1usize << log_t;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(RamAccessColumnsCarry(columns)) = session.take() {
            if columns.addresses.len() == cycles {
                return Ok(columns);
            }
        }
        let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(mut pending) = session
            .take::<PendingRamValues>()
            .filter(|pending| pending.cycles == cycles)
        {
            if let Some(collecting) = pending.collecting.take() {
                let columns = match collecting {
                    Ok(handle) => match handle.join() {
                        Ok(Ok(columns)) => columns,
                        Ok(Err(message)) => return Err(host_bg_error(message)),
                        Err(payload) => std::panic::resume_unwind(payload),
                    },
                    Err(message) => return Err(host_bg_error(message)),
                };
                if Arc::ptr_eq(&columns.addresses, &addresses) {
                    return Ok(columns);
                }
            }
        }
        let values = collect_split_columns::<F, RamValueBundle, u64, 2>(
            witness,
            cycles,
            [0, 0],
            |bundle| Ok(RamAccessColumns::split_values(bundle)),
        )?;
        Ok(Self::from_values(addresses, values))
    }

    fn from_values(addresses: Arc<RamAddresses>, values: [Vec<u64>; 2]) -> Self {
        let [mut pre_values, mut post_values] = values;
        let prefix = pre_values
            .iter()
            .zip(&post_values)
            .rposition(|(&pre, &post)| pre != 0 || post != 0)
            .map_or(0, |i| i + 1);
        pre_values.truncate(prefix);
        post_values.truncate(prefix);
        pre_values.shrink_to_fit();
        post_values.shrink_to_fit();
        Self {
            addresses,
            pre_values,
            post_values,
            first_accesses: None,
        }
    }

    /// Earliest cycle for each address, or `u32::MAX` if untouched. Callers limit the
    /// scanned prefix to at most `u32::MAX` rows so no cycle index equals the sentinel.
    #[cfg(feature = "parallel")]
    fn find_first_accesses(&self, addresses: usize) -> Vec<u32> {
        let first: Vec<AtomicU32> = (0..addresses)
            .into_par_iter()
            .map(|_| AtomicU32::new(u32::MAX))
            .collect();
        self.addresses
            .prefix()
            .par_iter()
            .enumerate()
            .for_each(|(cycle, &address)| {
                if let Some(slot) = first.get(address as usize) {
                    let c = cycle as u32;
                    if c < slot.load(Ordering::Relaxed) {
                        let _ = slot.fetch_min(c, Ordering::Relaxed);
                    }
                }
            });
        first.into_iter().map(AtomicU32::into_inner).collect()
    }

    fn split_values(bundle: &RamValueBundle) -> [u64; 2] {
        [bundle.pre_value.0, bundle.post_value.0]
    }

    /// Starts collecting the resident trace's addresses and values; [`Self::collect_full`] joins the work.
    /// With `parallel`, the value thread caches first accesses if the cycle count fits in `u32`.
    /// It runs `beside`, if supplied, before returning the columns.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn begin<F: JoltField>(
        session: &mut ProofSession,
        access: &RandomAccessRows,
        beside: Option<BesideRamColumns>,
    ) {
        let cycles = access.cycles();
        if !cycles.is_power_of_two() {
            return;
        }
        let pending = SharedRamAddresses::begin_resident::<F>(session, access.clone(), cycles);
        let access = access.clone();
        let collecting = Builder::new()
            .name("ram-values".to_owned())
            .stack_size(64 << 20)
            .spawn(move || {
                let values = {
                    let _span = tracing::info_span!("RamAccessColumns::collect_values").entered();
                    run_in_background_pool(|| {
                        collect_split_columns_resident::<F, RamValueBundle, u64, 2>(
                            &access,
                            cycles,
                            [0, 0],
                            &|bundle| Ok(Self::split_values(bundle)),
                        )
                        .map_err(|error| error.to_string())
                    })?
                };
                let addresses = pending.get::<F>().map_err(|error| error.to_string())?;
                let mut columns = Self::from_values(addresses, values);
                #[cfg(feature = "parallel")]
                if u32::try_from(cycles).is_ok() {
                    let addresses = columns
                        .addresses
                        .max_address
                        .map_or(0, |address| address as usize + 1);
                    columns.first_accesses = Some(run_in_background_pool(|| {
                        columns.find_first_accesses(addresses)
                    }));
                }
                if let Some(beside) = beside {
                    beside(&columns);
                }
                Ok(columns)
            })
            .map_err(|error| format!("failed to spawn ram-values: {error}"));
        session.park(PendingRamValues {
            cycles,
            collecting: Some(collecting),
        });
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[inline]
    pub(crate) fn pre_values(&self) -> &[u64] {
        &self.pre_values
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[inline]
    pub(crate) fn post_values(&self) -> &[u64] {
        &self.post_values
    }

    #[inline]
    pub(crate) fn pre_value(&self, cycle: usize) -> u64 {
        self.pre_values.get(cycle).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn post_value(&self, cycle: usize) -> u64 {
        self.post_values.get(cycle).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn increment<F: JoltField>(&self, cycle: usize) -> F {
        F::from_i128(self.post_value(cycle) as i128 - self.pre_value(cycle) as i128)
    }

    pub(crate) fn value_prefix_len(&self) -> usize {
        self.pre_values.len().max(self.post_values.len())
    }

    pub fn reconstruct_val_init<F: JoltField>(&self, val_final: Vec<F>) -> Vec<F> {
        #[cfg(feature = "parallel")]
        if u32::try_from(self.addresses.prefix().len()).is_ok() {
            let found;
            let first = if let Some(first) = &self.first_accesses {
                first
            } else {
                found = self.find_first_accesses(val_final.len());
                &found
            };
            let mut val_init = val_final;
            val_init
                .par_iter_mut()
                .zip(first)
                .for_each(|(value, &cycle)| {
                    if cycle != u32::MAX {
                        *value = F::from_u64(self.pre_value(cycle as usize));
                    }
                });
            return val_init;
        }
        val_init_from_first_accesses(
            val_final,
            self.addresses
                .prefix()
                .iter()
                .enumerate()
                .filter(|(_, address)| **address != NO_ACCESS)
                .map(|(cycle, &address)| (address as usize, self.pre_value(cycle))),
        )
    }
}

/// Recover initial values from cycle-ordered accesses; untouched addresses
/// retain their final value.
///
/// WARNING: RAM sumchecks enforce the assumed trace/final-image agreement.
pub(crate) fn val_init_from_first_accesses<F: JoltField>(
    val_final: Vec<F>,
    accesses: impl Iterator<Item = (usize, u64)>,
) -> Vec<F> {
    let mut val_init = val_final;
    let mut seen = vec![false; val_init.len()];
    for (address, pre_value) in accesses {
        if !seen[address] {
            seen[address] = true;
            val_init[address] = F::from_u64(pre_value);
        }
    }
    val_init
}

pub(crate) fn validate_addresses<F: JoltField>(
    addresses: &RamAddresses,
    ram_k: usize,
) -> Result<(), KernelError<F>> {
    if addresses
        .max_address
        .is_some_and(|address| address as usize >= ram_k)
    {
        return Err(KernelError::InvariantViolation {
            reason: "RAM access address remapped beyond ram_K",
        });
    }
    Ok(())
}

/// Bytes of `ram_k`-entry sums [`fold_parts`] may hold beside its result.
#[cfg(feature = "parallel")]
const FOLD_PART_BYTES: usize = 256 << 20;

/// Sums a `ram_k`-entry table over `items`, in contiguous parts on the pool
/// under `parallel`: `add_part(sum, first, part)` adds the terms of `part`,
/// whose first item is `items[first]`, into the part's own zeroed `sum`, and
/// the sums are added.
pub(crate) fn fold_parts<F: JoltField, T: Sync>(
    items: &[T],
    ram_k: usize,
    add_part: impl Fn(&mut [F], usize, &[T]) + Sync,
) -> Vec<F> {
    let fold_part = |first: usize, part: &[T]| {
        let mut sum = vec![F::zero(); ram_k];
        add_part(&mut sum, first, part);
        sum
    };

    #[cfg(feature = "parallel")]
    {
        let extra_parts = FOLD_PART_BYTES / (ram_k * size_of::<F>()).max(1);
        let parts = rayon::current_num_threads().min(1 + extra_parts);
        // A part shorter than the address space would spend more on its sum
        // than on its items.
        let part_len = items.len().div_ceil(parts).max(ram_k).max(1);
        items
            .par_chunks(part_len)
            .enumerate()
            .map(|(index, part)| fold_part(index * part_len, part))
            .reduce_with(|mut sum, part| {
                sum.par_iter_mut()
                    .zip(part)
                    .with_min_len(1 << 12)
                    .for_each(|(sum, value)| *sum += value);
                sum
            })
            .unwrap_or_else(|| vec![F::zero(); ram_k])
    }
    #[cfg(not(feature = "parallel"))]
    fold_part(0, items)
}

/// Cycle fold of the one-hot `ra` grid:
/// `out[k] = Σ_j eq(r_cycle, j) · ra(k, j) = Σ_{j : addresses[j] = k} eq_cycle[j]`.
pub(crate) fn fold_cycles<F: JoltField>(
    addresses: &RamAddresses,
    r_cycle: &[F],
    ram_k: usize,
) -> Vec<F> {
    let mid = r_cycle.len() / 2;
    let (r_hi, r_lo) = r_cycle.split_at(mid);
    let e_hi = EqPolynomial::<F>::evals(r_hi, None);
    let e_lo = EqPolynomial::<F>::evals(r_lo, None);
    let lo_bits = r_lo.len();
    let lo_mask = e_lo.len() - 1;
    fold_parts(addresses.prefix(), ram_k, |out, first_cycle, part| {
        for (offset, &address) in part.iter().enumerate() {
            if address != NO_ACCESS {
                let j = first_cycle + offset;
                out[address as usize] += e_hi[j >> lo_bits] * e_lo[j & lo_mask];
            }
        }
    })
}

#[cfg(test)]
#[expect(clippy::panic, clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_field::Fr;
    use jolt_witness::testing::with_sample_backend;

    use super::*;
    use crate::optimized::testing::{with_ram_fixture, FixtureShape, RamOp};

    fn requested_bytes<T>(column: &Vec<T>) -> usize {
        column.capacity() * size_of::<T>()
    }

    /// Collected RAM access columns request exactly the bytes
    /// `ram_access_columns_bytes` reserves over the fixture's proof rows, whose
    /// last row accesses RAM: stage 2's generation alone and with stage 4's
    /// beside it, as while stage 2's awaits its background drop. Every
    /// collection shares the parked address backing, counted once, and brings
    /// two value columns of its own.
    #[test]
    fn access_column_generations_request_the_reserved_bytes() {
        let shape = FixtureShape {
            log_t: 6,
            ram_k: 16,
        };
        let ops = vec![
            RamOp::Write { word: 2, post: 7 },
            RamOp::Read { word: 2 },
            RamOp::None,
            RamOp::Write { word: 3, post: 9 },
        ];
        with_ram_fixture(shape, ops, |witness| {
            let prefix_cycles = witness.random_access().unwrap().physical_cycles();
            assert!(prefix_cycles < 1 << shape.log_t);
            let mut session = ProofSession::default();
            let stage2 =
                RamAccessColumns::collect_full::<Fr>(&mut session, witness, shape.log_t).unwrap();
            let addresses =
                SharedRamAddresses::shared::<Fr>(&mut session, witness, shape.log_t).unwrap();
            let values = |columns: &RamAccessColumns| {
                requested_bytes(&columns.pre_values) + requested_bytes(&columns.post_values)
            };
            assert!(Arc::ptr_eq(&stage2.addresses, &addresses));
            assert_eq!(
                requested_bytes(&addresses.values) + values(&stage2),
                ram_access_columns_bytes(prefix_cycles, 1).unwrap()
            );

            let stage4 =
                RamAccessColumns::collect_full::<Fr>(&mut session, witness, shape.log_t).unwrap();
            assert!(Arc::ptr_eq(&stage4.addresses, &addresses));
            assert_eq!(
                requested_bytes(&addresses.values) + values(&stage2) + values(&stage4),
                ram_access_columns_bytes(prefix_cycles, 2).unwrap()
            );
        });
    }

    #[test]
    fn rejects_session_carry_from_another_cycle_domain() {
        with_sample_backend(|witness| {
            let mut session = ProofSession::default();
            session.park(SharedRamAddresses(Arc::new(vec![NO_ACCESS; 2].into())));

            let error = match SharedRamAddresses::shared::<Fr>(&mut session, witness, 2) {
                Ok(_) => panic!("wrong-domain RAM addresses were accepted"),
                Err(error) => error,
            };
            assert!(matches!(
                error,
                KernelError::TableSizeMismatch {
                    expected: 4,
                    got: 2,
                    ..
                }
            ));
        });
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn find_first_accesses_matches_serial_reference_under_hot_contention() {
        let addresses_count = 64usize;
        let trace_addrs: Vec<u32> = (0..65_536)
            .map(|c| match c {
                c if c % 3 == 0 => (c % 7) as u32,
                12_345 | 50_000 => 40,
                65_535 => 63,
                c if c % 17 == 1 => (addresses_count + 5) as u32,
                _ => NO_ACCESS,
            })
            .collect();
        let mut expected = vec![u32::MAX; addresses_count];
        for (cycle, &addr) in trace_addrs.iter().enumerate() {
            if let Some(first) = expected.get_mut(addr as usize) {
                *first = (*first).min(cycle as u32);
            }
        }
        let mk = |addrs: Vec<u32>| RamAccessColumns {
            addresses: Arc::new(addrs.into()),
            pre_values: Vec::new(),
            post_values: Vec::new(),
            first_accesses: None,
        };
        assert_eq!(
            mk(trace_addrs).find_first_accesses(addresses_count),
            expected
        );
        assert_eq!(mk(Vec::new()).find_first_accesses(8), vec![u32::MAX; 8]);
        assert_eq!(mk(Vec::new()).find_first_accesses(0), Vec::<u32>::new());
    }
}
