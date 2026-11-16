//! Sparse per-cycle RAM addresses and values shared across RAM kernels.
//! [`SharedRamAddresses`] survives stages 2–6b; each [`RamAccessColumns`] owns
//! one generation of values, collected in stage 2 and again in stage 4.

mod records;
pub(crate) use records::RamCycleRecords;
pub(crate) use records::CAP as RAM_RECORD_CAP;

#[cfg(all(feature = "metal", feature = "parallel"))]
use core::any::Any;
use core::marker::PhantomData;
use std::ops::{Index, Range};
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
#[cfg(all(feature = "metal", feature = "parallel"))]
use std::sync::Mutex;
#[cfg(all(feature = "metal", feature = "parallel"))]
use std::thread::{Builder, JoinHandle};

use jolt_field::JoltField;
use jolt_poly::{EqPolynomial, GruenSplitEqPolynomial};
#[cfg(feature = "parallel")]
use jolt_utils::FirstErrorLatch;
use jolt_witness::witnesses::{RamReadValue, RamWriteValue, RemappedRamAddress};
#[cfg(feature = "parallel")]
use jolt_witness::RandomAccessRows;
use jolt_witness::{stream_witnesses, JoltWitnessPlane, StreamConsumer, WitnessBundle};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::support::BundleAccess;
use crate::{KernelError, ProofSession};

const SPLIT_CHUNK: usize = 1 << 16;

#[cfg(feature = "parallel")]
const PAR_CHUNK: usize = 1 << 14;

/// `addresses` sentinel for cycles with no (remappable) RAM access.
pub(crate) const NO_ACCESS: u32 = u32::MAX;

/// Accessed cycles are also listed when at most one cycle in `2^10` is one.
/// A kernel that walks the list serially then does less work per round than a
/// dense pass over the trace does in parallel.
const LISTED_ACCESS_SHIFT: u32 = 10;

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
    /// The accessed cycles in increasing order, kept only for a trace with at
    /// most `cycles >> LISTED_ACCESS_SHIFT` of them.
    accessed: Option<Vec<u32>>,
    /// The largest accessed address, if any cycle has an access.
    max_address: Option<u32>,
}

impl RamAddresses {
    #[cfg(feature = "metal")]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.values.capacity() * size_of::<u32>()
    }

    fn new(mut values: Vec<u32>, cycles: usize) -> Self {
        assert!(values.len() <= cycles);
        let prefix = values
            .iter()
            .rposition(|&address| address != NO_ACCESS)
            .map_or(0, |i| i + 1);
        values.truncate(prefix);
        values.shrink_to_fit();
        // `NO_ACCESS + 1` wraps to zero, so the largest successor is zero
        // exactly when no cycle has an access.
        let summarize = |chunk: &[u32]| {
            let count = chunk
                .iter()
                .filter(|&&address| address != NO_ACCESS)
                .count();
            let successor = chunk.iter().map(|address| address.wrapping_add(1)).max();
            (count, successor.unwrap_or(0))
        };
        let merge = |a: (usize, u32), b: (usize, u32)| (a.0 + b.0, a.1.max(b.1));
        #[cfg(feature = "parallel")]
        let (count, successor) = values
            .par_chunks(SPLIT_CHUNK)
            .map(summarize)
            .reduce(|| (0, 0), merge);
        #[cfg(not(feature = "parallel"))]
        let (count, successor) = values
            .chunks(SPLIT_CHUNK)
            .map(summarize)
            .fold((0, 0), merge);
        let listed = count <= cycles >> LISTED_ACCESS_SHIFT && u32::try_from(values.len()).is_ok();
        Self {
            accessed: listed.then(|| Self::list_accessed(&values)),
            max_address: successor.checked_sub(1),
            values,
            cycles,
        }
    }

    fn list_accessed(values: &[u32]) -> Vec<u32> {
        fn list((index, chunk): (usize, &[u32])) -> impl Iterator<Item = u32> + '_ {
            let first = index * SPLIT_CHUNK;
            chunk
                .iter()
                .enumerate()
                .filter(|&(_, &address)| address != NO_ACCESS)
                .map(move |(offset, _)| (first + offset) as u32)
        }
        #[cfg(feature = "parallel")]
        {
            values
                .par_chunks(SPLIT_CHUNK)
                .enumerate()
                .flat_map_iter(list)
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            values
                .chunks(SPLIT_CHUNK)
                .enumerate()
                .flat_map(list)
                .collect()
        }
    }

    /// The accessed cycles in increasing order, when the trace has few enough
    /// for a kernel to walk them instead of every cycle.
    pub(crate) fn accessed(&self) -> Option<&[u32]> {
        self.accessed.as_deref()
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

    /// Whether every cycle in `range` is [`NO_ACCESS`], including cycles in
    /// the implicit suffix.
    #[inline]
    pub(crate) fn no_access_in(&self, range: Range<usize>) -> bool {
        assert!(range.end <= self.cycles);
        let prefix_len = self.values.len();
        self.values[range.start.min(prefix_len)..range.end.min(prefix_len)]
            .iter()
            .all(|&address| address == NO_ACCESS)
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

/// The rows of a low-to-high sumcheck over cycles that hold an accessed cycle.
/// Row `r` pairs the folded cycles `2r` and `2r + 1`, so after `k` binds it
/// covers the original cycles `r << (k + 1)` up to the next row's first.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct AccessedRows(Vec<u32>);

impl AccessedRows {
    pub(crate) fn new(accessed: &[u32]) -> Self {
        let mut rows = Self(accessed.to_vec());
        rows.bind();
        rows
    }

    /// Advances to the rows of the next round.
    pub(crate) fn bind(&mut self) {
        for row in &mut self.0 {
            *row >>= 1;
        }
        self.0.dedup();
    }

    /// [`GruenSplitEqPolynomial::par_fold_out_in_prefix`] restricted to these
    /// rows, for a summand that vanishes on every other row.
    pub(crate) fn fold<F: JoltField, OuterAcc, InnerAcc>(
        &self,
        eq: &GruenSplitEqPolynomial<F>,
        make_inner: impl Fn() -> InnerAcc,
        inner_step: impl Fn(&mut InnerAcc, usize, usize, F),
        outer_step: impl Fn(usize, F, InnerAcc) -> OuterAcc,
        merge: impl Fn(OuterAcc, OuterAcc) -> OuterAcc,
    ) -> OuterAcc {
        let e_out = eq.e_out_current();
        let e_in = eq.e_in_current();
        let in_bits = e_in.len().trailing_zeros();
        let mut total = None;
        for group in self.0.chunk_by(|a, b| a >> in_bits == b >> in_bits) {
            let x_out = (group[0] >> in_bits) as usize;
            let mut inner = make_inner();
            for &row in group {
                let x_in = row as usize & (e_in.len() - 1);
                inner_step(&mut inner, row as usize, x_in, e_in[x_in]);
            }
            let value = outer_step(x_out, e_out[x_out], inner);
            total = Some(match total {
                Some(total) => merge(total, value),
                None => value,
            });
        }
        total.unwrap_or_else(|| outer_step(0, F::zero(), make_inner()))
    }
}

/// Session-shared remapped addresses; [`NO_ACCESS`] marks absent accesses.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SharedRamAddresses(pub(crate) Arc<RamAddresses>);

impl SharedRamAddresses {
    /// Collect once, then return shared references.
    #[expect(
        clippy::expect_used,
        reason = "the entry is parked by this function right above the read"
    )]
    pub fn shared<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Result<Arc<RamAddresses>, KernelError<F>> {
        if session.state::<Self>().is_none() {
            let cycles = 1usize << log_t;
            let [addresses] = collect_split_columns::<F, RamAddressBundle, u32, 1>(
                witness,
                cycles,
                [NO_ACCESS],
                |bundle| encode_address(bundle.address.0).map(|address| [address]),
            )?;
            session.park(Self(Arc::new(RamAddresses::new(addresses, cycles))));
        }
        let addresses = Arc::clone(
            &session
                .state::<Self>()
                .expect("RAM address column parked above")
                .0,
        );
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
    /// Built with the columns when a job collected them ahead of their stage.
    pub first_accesses: Option<FirstAccesses>,
}

/// Fewest cycles per task of the first-access search.
#[cfg(feature = "parallel")]
const FIRST_ACCESS_CYCLES: usize = 1 << 16;

/// Each accessed address's value before its first access.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct FirstAccesses {
    seen: Vec<bool>,
    pre: Vec<u64>,
}

impl FirstAccesses {
    fn new(addresses: &RamAddresses, pre_values: &[u64]) -> Self {
        let len = addresses
            .max_address
            .map_or(0, |address| address as usize + 1);
        // An address's first access is its least cycle, which tasks over
        // ranges of cycles settle in any order. Cycle `u32::MAX` would read
        // as "no access", so a trace that long takes the walk below.
        #[cfg(feature = "parallel")]
        if addresses.prefix().len() < u32::MAX as usize {
            let first_cycle: Vec<AtomicU32> = (0..len)
                .into_par_iter()
                .map(|_| AtomicU32::new(u32::MAX))
                .collect();
            addresses
                .prefix()
                .par_iter()
                .enumerate()
                .with_min_len(FIRST_ACCESS_CYCLES)
                .for_each(|(cycle, &address)| {
                    if address != NO_ACCESS {
                        let first = &first_cycle[address as usize];
                        // Most accesses are not their address's first, and a
                        // load leaves the slot shared between cores.
                        if (cycle as u32) < first.load(Ordering::Relaxed) {
                            let _ = first.fetch_min(cycle as u32, Ordering::Relaxed);
                        }
                    }
                });
            let (seen, pre) = first_cycle
                .into_par_iter()
                .map(|cycle| match cycle.into_inner() {
                    u32::MAX => (false, 0),
                    cycle => (true, pre_values.get(cycle as usize).copied().unwrap_or(0)),
                })
                .unzip();
            return Self { seen, pre };
        }
        let mut first = Self {
            seen: vec![false; len],
            pre: vec![0; len],
        };
        for (cycle, &address) in addresses.prefix().iter().enumerate() {
            if address == NO_ACCESS {
                continue;
            }
            let address = address as usize;
            if !first.seen[address] {
                first.seen[address] = true;
                first.pre[address] = pre_values.get(cycle).copied().unwrap_or(0);
            }
        }
        first
    }
}

/// The value columns of a trace whose raw records did not fit their cap,
/// collected on a thread of its own once stage 0 finishes: stage 2 then
/// opens without walking the trace while the device waits.
#[cfg(all(feature = "metal", feature = "parallel"))]
pub(crate) struct EarlyRamValues<F: JoltField> {
    addresses: Arc<RamAddresses>,
    source: RandomAccessRows,
    resident: Mutex<Option<ResidentBuild>>,
    job: Mutex<Option<ValuesJob<F>>>,
}

/// What a backend builds from the collected columns before stage 2 needs it,
/// on the collecting thread. It sees only the trace: nothing stage 2 draws.
#[cfg(all(feature = "metal", feature = "parallel"))]
pub(crate) type ResidentBuild =
    Box<dyn FnOnce(&RamAccessColumns, &RandomAccessRows) -> Option<Box<dyn Any + Send>> + Send>;

/// A [`ResidentBuild`]'s result, parked when stage 2 takes the columns it was
/// built from.
#[cfg(all(feature = "metal", feature = "parallel"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct EarlyRamResident(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(crate) Box<dyn Any + Send>,
);

#[cfg(all(feature = "metal", feature = "parallel"))]
type ValuesJob<F> =
    JoinHandle<Result<(RamAccessColumns, Option<Box<dyn Any + Send>>), KernelError<F>>>;

#[cfg(all(feature = "metal", feature = "parallel"))]
impl<F: JoltField> EarlyRamValues<F> {
    pub(crate) fn idle(addresses: Arc<RamAddresses>, source: RandomAccessRows) -> Self {
        Self {
            addresses,
            source,
            resident: Mutex::new(None),
            job: Mutex::new(None),
        }
    }

    /// Also runs `build` on the collected columns.
    pub(crate) fn with_resident(mut self, build: ResidentBuild) -> Self {
        self.resident = Mutex::new(Some(build));
        self
    }

    /// Starts the session's collection. A second call or a failed spawn does
    /// nothing: stage 2 then walks the trace itself.
    pub(crate) fn launch(session: &ProofSession) {
        let Some(early) = session.state::<Self>() else {
            return;
        };
        let Ok(mut job) = early.job.lock() else {
            return;
        };
        if job.is_some() {
            return;
        }
        let (addresses, source) = (Arc::clone(&early.addresses), early.source.clone());
        let resident = early
            .resident
            .lock()
            .ok()
            .and_then(|mut build| build.take());
        let parent = tracing::Span::current();
        *job = Builder::new()
            .name("jolt-ram-values".into())
            .spawn(move || {
                parent.in_scope(|| {
                    let _span = tracing::info_span!("ram_early_values").entered();
                    let cycles = addresses.len();
                    let mut columns =
                        RamAccessColumns::from_values(addresses, collect_values(&source, cycles)?);
                    columns.first_accesses =
                        Some(FirstAccesses::new(&columns.addresses, &columns.pre_values));
                    let resident = resident.and_then(|build| build(&columns, &source));
                    Ok((columns, resident))
                })
            })
            .ok();
    }

    /// The columns the session's job collected over `addresses`' trace.
    /// `None` when there is no job or it belongs to another trace.
    fn take(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        addresses: &Arc<RamAddresses>,
    ) -> Result<Option<RamAccessColumns>, KernelError<F>> {
        let Some(early) = session.take::<Self>() else {
            return Ok(None);
        };
        let same = Arc::ptr_eq(&early.addresses, addresses)
            && witness
                .random_access()
                .is_some_and(|rows| rows.same_source(&early.source));
        let job = early.job.into_inner().ok().flatten().filter(|_| same);
        let Some(job) = job else {
            return Ok(None);
        };
        let (columns, resident) = job.join().map_err(|_| KernelError::InvariantViolation {
            reason: "early RAM value collection panicked",
        })??;
        if let Some(resident) = resident {
            session.park(EarlyRamResident(resident));
        }
        Ok(Some(columns))
    }
}

/// The pre- and post-access values of the first `cycles` cycles, without the
/// constant padding suffix.
#[cfg(all(feature = "metal", feature = "parallel"))]
fn collect_values<F: JoltField>(
    access: &RandomAccessRows,
    cycles: usize,
) -> Result<[Vec<u64>; 2], KernelError<F>> {
    let split = |bundle: &RamValueBundle| Ok([bundle.pre_value.0, bundle.post_value.0]);
    let prefix = BundleAccess::<RamValueBundle>::View(access).constant_suffix_start(cycles)?;
    let retained = if prefix < cycles && split(&access.window::<RamValueBundle>(prefix)?)? == [0, 0]
    {
        prefix + 1
    } else {
        cycles
    };
    collect_split_columns_par(access, retained, &split)
}

impl RamAccessColumns {
    /// Reuse or create the shared address column, then collect the values.
    ///
    /// Two bundle passes instead of one fused pass: the `u32` address column
    /// outlives the `u64` values by four stages, so it is collected on its
    /// own. Stage 4 calls this again rather than parking the values from
    /// stage 2 — re-reading the trace is cheaper than keeping `16·T` bytes
    /// resident across stages 2–4.
    pub fn collect_full<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Result<Self, KernelError<F>> {
        let cycles = 1usize << log_t;
        let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
        #[cfg(all(feature = "metal", feature = "parallel"))]
        if let Some(columns) = EarlyRamValues::take(session, witness, &addresses)? {
            return Ok(columns);
        }
        let values = collect_split_columns::<F, RamValueBundle, u64, 2>(
            witness,
            cycles,
            [0, 0],
            |bundle| Ok([bundle.pre_value.0, bundle.post_value.0]),
        )?;
        Ok(Self::from_values(addresses, values))
    }

    /// The columns over `addresses`' trace, kept up to their last nonzero
    /// value.
    fn from_values(
        addresses: Arc<RamAddresses>,
        [mut pre_values, mut post_values]: [Vec<u64>; 2],
    ) -> Self {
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

    /// Recover initial values from each address's first access; untouched
    /// addresses retain their final value.
    ///
    /// WARNING: RAM sumchecks enforce the assumed trace/final-image agreement.
    pub fn reconstruct_val_init<F: JoltField>(&self, val_final: Vec<F>) -> Vec<F> {
        let mut val_init = val_final;
        let collected;
        let first = if let Some(first) = &self.first_accesses {
            first
        } else {
            collected = FirstAccesses::new(&self.addresses, &self.pre_values);
            &collected
        };
        for ((value, &seen), &pre) in val_init.iter_mut().zip(&first.seen).zip(&first.pre) {
            if seen {
                *value = F::from_u64(pre);
            }
        }
        val_init
    }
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

/// Address fold: `out[j] = eq_address[addresses[j]]`, or zero without access.
pub(crate) fn fold_addresses<F: JoltField>(addresses: &RamAddresses, eq_address: &[F]) -> Vec<F> {
    let mut values: Vec<F> = addresses
        .prefix()
        .iter()
        .map(|&address| {
            if address == NO_ACCESS {
                F::zero()
            } else {
                eq_address[address as usize]
            }
        })
        .collect();
    values.resize(addresses.len(), F::zero());
    values
}

/// Bytes of `ram_k`-entry sums the parallel cycle fold may hold beside its
/// result.
#[cfg(feature = "parallel")]
const FOLD_CYCLES_PART_BYTES: usize = 256 << 20;

/// Cycle fold of the one-hot `ra` grid:
/// `out[k] = Σ_j eq(r_cycle, j) · ra(k, j) = Σ_{j : addresses[j] = k} eq_cycle[j]`.
/// Eq values come from `e_hi ⊗ e_lo`, for the cycles with an access only.
///
/// The sum scatters by address, so the cycles split into as many parts as
/// the pool has threads, each with a `ram_k`-entry sum of its own, added at
/// the end. The parts beside the result stay within
/// [`FOLD_CYCLES_PART_BYTES`]; a larger address space takes fewer parts,
/// down to the one walk a build without `parallel` makes.
pub(crate) fn fold_cycles<F: JoltField>(
    addresses: &RamAddresses,
    r_cycle: &[F],
    ram_k: usize,
) -> Vec<F> {
    let addresses = addresses.prefix();
    let mid = r_cycle.len() / 2;
    let (r_hi, r_lo) = r_cycle.split_at(mid);
    let e_hi = EqPolynomial::<F>::evals(r_hi, None);
    let e_lo = EqPolynomial::<F>::evals(r_lo, None);
    let lo_bits = r_lo.len();
    let lo_mask = e_lo.len() - 1;
    let fold_part = |first_cycle: usize, part: &[u32]| {
        let mut out = vec![F::zero(); ram_k];
        for (offset, &address) in part.iter().enumerate() {
            if address != NO_ACCESS {
                let j = first_cycle + offset;
                out[address as usize] += e_hi[j >> lo_bits] * e_lo[j & lo_mask];
            }
        }
        out
    };

    #[cfg(feature = "parallel")]
    {
        let extra_parts = FOLD_CYCLES_PART_BYTES / (ram_k * size_of::<F>()).max(1);
        let parts = rayon::current_num_threads().min(1 + extra_parts);
        // A part shorter than the address space would spend more on its sum
        // than on its cycles.
        let part_len = addresses.len().div_ceil(parts).max(ram_k).max(1);
        addresses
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
    fold_part(0, addresses)
}

/// The same cycle equality contraction over explicit access records.
#[tracing::instrument(name = "ram_sparse_raf_prepare", skip_all)]
pub(crate) fn fold_record_cycles<F: JoltField>(
    records: &RamCycleRecords,
    point: &[F],
    ram_k: usize,
) -> Vec<F> {
    let (hi, lo) = point.split_at(point.len() / 2);
    let e_hi = EqPolynomial::<F>::evals(hi, None);
    let e_lo = EqPolynomial::<F>::evals(lo, None);
    let mut out = vec![F::zero(); ram_k];
    for record in records.accesses() {
        let cycle = record.cycle as usize;
        out[record.address as usize] += e_hi[cycle >> lo.len()] * e_lo[cycle & (e_lo.len() - 1)];
    }
    out
}

#[cfg(test)]
#[expect(clippy::panic, clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_field::{Fr, Ring, Zero};
    use jolt_witness::testing::with_sample_backend;

    use super::*;
    use crate::optimized::testing::{with_ram_fixture, FixtureShape, RamOp};

    fn requested_bytes<T>(column: &Vec<T>) -> usize {
        column.capacity() * size_of::<T>()
    }

    /// Collected RAM access columns request exactly the bytes
    /// `ram_access_columns_bytes` reserves over the fixture's proof rows, whose
    /// last row (the termination write) accesses RAM: stage 2's generation
    /// alone and with stage 4's beside it, as while stage 2's awaits its
    /// background drop. Every collection shares the parked address backing,
    /// counted once, and brings two value columns of its own.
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
            RamCycleRecords::prepare(&mut session, witness, 1 << shape.log_t).unwrap();
            let stage2 =
                RamAccessColumns::collect_full::<Fr>(&mut session, witness, shape.log_t).unwrap();
            let addresses =
                SharedRamAddresses::shared::<Fr>(&mut session, witness, shape.log_t).unwrap();
            let values = |columns: &RamAccessColumns| {
                requested_bytes(&columns.pre_values) + requested_bytes(&columns.post_values)
            };
            assert!(Arc::ptr_eq(&stage2.addresses, &addresses));
            let records = session.state::<Arc<RamCycleRecords>>().unwrap();
            records.validate(witness, 1 << shape.log_t).unwrap();
            assert!(Arc::ptr_eq(&records.addresses, &addresses));
            for record in records.accesses() {
                let cycle = record.cycle as usize;
                assert_eq!(record.address, addresses[cycle]);
                assert_eq!(
                    (record.pre, record.post),
                    (stage2.pre_value(cycle), stage2.post_value(cycle))
                );
            }
            let recorded: Vec<_> = records
                .increments()
                .map(|&(cycle, value)| (cycle, Fr::from_i128(value)))
                .collect();
            let expected: Vec<_> = (0..stage2.value_prefix_len())
                .filter_map(|cycle| {
                    let value = stage2.increment::<Fr>(cycle);
                    (value != Fr::zero()).then_some((cycle as u32, value))
                })
                .collect();
            assert_eq!(recorded, expected);
            let point = vec![Fr::from_u64(3); shape.log_t];
            assert_eq!(
                fold_record_cycles(records, &point, shape.ram_k),
                fold_cycles(&addresses, &point, shape.ram_k)
            );
            let declined =
                records::collect::<Fr>(witness.random_access().unwrap(), 1 << shape.log_t, 0)
                    .unwrap();
            assert!(declined.records.is_none());
            assert_eq!(declined.addresses.prefix(), addresses.prefix());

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

    /// Many more cycles than addresses, so the fold splits into one part per
    /// pool thread; the sum is checked against the unsplit eq table.
    #[test]
    fn cycle_fold_matches_the_eq_table_across_parts() {
        let (log_t, ram_k) = (12, 4);
        let cycles = 1usize << log_t;
        let values: Vec<u32> = (0..cycles)
            .map(|j| {
                if j % 3 == 0 {
                    NO_ACCESS
                } else {
                    (j % 5 % ram_k) as u32
                }
            })
            .collect();
        let r_cycle: Vec<Fr> = (0..log_t).map(|i| Fr::from_u64(7 + 3 * i as u64)).collect();
        let eq = EqPolynomial::<Fr>::evals(&r_cycle, None);
        let mut expected = vec![Fr::zero(); ram_k];
        for (&address, &weight) in values.iter().zip(&eq) {
            if address != NO_ACCESS {
                expected[address as usize] += weight;
            }
        }
        let addresses = RamAddresses::new(values, cycles);
        assert_eq!(fold_cycles(&addresses, &r_cycle, ram_k), expected);
    }

    /// Enough cycles for several search tasks. Address `a` is first accessed
    /// at cycle `5000 a + 3` and again in every later task; the last
    /// addresses are never accessed and keep their final value.
    #[test]
    fn val_init_takes_each_address_from_its_first_access_across_tasks() {
        let (cycles, ram_k, accessed) = (1usize << 18, 64usize, 48usize);
        let first = |address: usize| 5000 * address + 3;
        let mut values = vec![NO_ACCESS; cycles];
        for address in 0..accessed {
            for cycle in (first(address)..cycles).step_by(4099 + address) {
                values[cycle] = address as u32;
            }
        }
        // A later address's repeat may have landed on an earlier one's first
        // cycle; the first cycles are written last.
        for address in 0..accessed {
            values[first(address)] = address as u32;
        }
        let first_cycle = |address: u32| values.iter().position(|&value| value == address).unwrap();
        let pre_values: Vec<u64> = (0..cycles as u64).map(|cycle| cycle + 1).collect();
        let val_final: Vec<Fr> = (0..ram_k as u64)
            .map(|address| Fr::from_u64(1_000_000 + address))
            .collect();
        let expected: Vec<Fr> = (0..ram_k)
            .map(|address| {
                if address < accessed {
                    Fr::from_u64(first_cycle(address as u32) as u64 + 1)
                } else {
                    val_final[address]
                }
            })
            .collect();
        let columns = RamAccessColumns {
            addresses: Arc::new(RamAddresses::new(values.clone(), cycles)),
            post_values: pre_values.clone(),
            pre_values,
            first_accesses: None,
        };
        assert_eq!(columns.reconstruct_val_init(val_final), expected);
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
}
