//! The fused trace→bundles pass: one row walk drives a statically-known set
//! of consumers.

use std::ops::Range;
use std::sync::Arc;

use jolt_program::execution::TraceData;
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_riscv::JoltTraceRow as TraceRow;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bundle::WitnessBundle;
use crate::witnesses::WitnessEnv;
use crate::{WitnessError, JOLT_VM_LABEL};

/// One consumer of a bundle stream. `Option<C>` is also a consumer:
/// membership in a set is static, presence is runtime.
pub trait StreamConsumer: Send + Sync {
    type Witness: WitnessBundle + Send;

    fn consume(&mut self, chunk: &[Self::Witness]);

    /// Whether this consumer wants the bundles at all. An inactive consumer
    /// is skipped *before* extraction, so a runtime-absent slot costs nothing
    /// beyond the branch — extraction is the expensive half of the pass.
    fn is_active(&self) -> bool {
        true
    }
}

impl<C: StreamConsumer> StreamConsumer for Option<C> {
    type Witness = C::Witness;

    fn consume(&mut self, chunk: &[Self::Witness]) {
        if let Some(consumer) = self {
            consumer.consume(chunk);
        }
    }

    fn is_active(&self) -> bool {
        self.as_ref().is_some_and(C::is_active)
    }
}

/// A statically-known set of consumers (a tuple) fanned out over one walk.
/// The caller owns the tuple and lends `&mut`.
pub trait ConsumerSet {
    fn consume_chunk(
        &mut self,
        rows: &[TraceRow],
        next_after: Option<&TraceRow>,
        env: &WitnessEnv<'_>,
    ) -> Result<(), WitnessError>;
}

/// Buffers below this size extract serially — rayon dispatch would cost more
/// than the extraction itself.
#[cfg(feature = "parallel")]
const PAR_EXTRACT_THRESHOLD: usize = 128;

fn deliver<C: StreamConsumer>(
    consumer: &mut C,
    rows: &[TraceRow],
    next_after: Option<&TraceRow>,
    env: &WitnessEnv<'_>,
) -> Result<(), WitnessError> {
    if !consumer.is_active() {
        return Ok(());
    }
    // Extraction is pure per cycle window, so buffers extract in parallel;
    // chunk order (the consumer's contract) is unchanged.
    let extract = |(index, row): (usize, &TraceRow)| {
        C::Witness::from_row(row, rows.get(index + 1).or(next_after), env)
    };
    #[cfg(feature = "parallel")]
    let bundles: Vec<C::Witness> = if rows.len() >= PAR_EXTRACT_THRESHOLD {
        rows.par_iter()
            .enumerate()
            .map(extract)
            .collect::<Result<_, _>>()?
    } else {
        rows.iter()
            .enumerate()
            .map(extract)
            .collect::<Result<_, _>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let bundles: Vec<C::Witness> = rows
        .iter()
        .enumerate()
        .map(extract)
        .collect::<Result<_, _>>()?;
    consumer.consume(&bundles);
    Ok(())
}

macro_rules! consumer_set_tuple {
    ($($name:ident : $index:tt),+) => {
        impl<$($name: StreamConsumer),+> ConsumerSet for ($($name,)+) {
            fn consume_chunk(
                &mut self,
                rows: &[TraceRow],
                next_after: Option<&TraceRow>,
                env: &WitnessEnv<'_>,
            ) -> Result<(), WitnessError> {
                $(deliver(&mut self.$index, rows, next_after, env)?;)+
                Ok(())
            }
        }
    };
}

consumer_set_tuple!(A: 0);
consumer_set_tuple!(A: 0, B: 1);
consumer_set_tuple!(A: 0, B: 1, C: 2);
consumer_set_tuple!(A: 0, B: 1, C: 2, D: 3);
consumer_set_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
consumer_set_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, G: 5);
consumer_set_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, G: 5, H: 6);
consumer_set_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, G: 5, H: 6, I: 7);

/// The per-chunk callback of a [`RowSource`] walk: a row buffer, the
/// lookahead row following it (`None` only at the end of the cycle domain),
/// and the extraction environment.
pub type ChunkVisitor<'a> =
    dyn FnMut(&[TraceRow], Option<&TraceRow>, &WitnessEnv<'_>) -> Result<(), WitnessError> + 'a;

/// Sequential row access, with an optional random-access fast path.
pub trait RowSource {
    /// Visits the half-open cycle `range` in order as buffers of at most
    /// `chunk_size` rows; `[0, T)` today, segments later.
    fn visit_chunks(
        &self,
        range: Range<usize>,
        chunk_size: usize,
        visitor: &mut ChunkVisitor<'_>,
    ) -> Result<(), WitnessError>;

    fn random_access(&self) -> Option<RandomAccessRows> {
        None
    }
}

/// Shared random access to compact rows and their extraction context.
#[derive(Clone)]
pub struct RandomAccessRows {
    rows: Arc<TraceData>,
    cycles: usize,
    preprocessing: Arc<JoltProgramPreprocessing>,
    padding: TraceRow,
}

impl RandomAccessRows {
    pub(crate) fn new(
        rows: Arc<TraceData>,
        cycles: usize,
        preprocessing: Arc<JoltProgramPreprocessing>,
    ) -> Result<Self, WitnessError> {
        if rows.proof_len() > cycles {
            return Err(WitnessError::InvalidWitnessData {
                label: JOLT_VM_LABEL,
                reason: format!(
                    "physical trace has {} rows but the cycle domain has {cycles}",
                    rows.proof_len()
                ),
            });
        }
        Ok(Self {
            rows,
            cycles,
            preprocessing,
            padding: TraceRow::default(),
        })
    }

    /// The shared execution storage behind the rows, for consumers that read
    /// its proof rows in place.
    pub fn trace(&self) -> &Arc<TraceData> {
        &self.rows
    }

    /// Padded cycle-domain size.
    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// Number of physical proof rows, excluding the implicit no-op suffix.
    pub fn physical_cycles(&self) -> usize {
        self.rows.proof_len()
    }

    /// Extracts one bundle with padding and one-row lookahead semantics.
    #[inline]
    pub fn window<B: WitnessBundle>(&self, index: usize) -> Result<B, WitnessError> {
        let physical = self.rows.proof_rows();
        let current = physical.get(index).unwrap_or(&self.padding);
        let next =
            (index + 1 < self.cycles).then(|| physical.get(index + 1).unwrap_or(&self.padding));
        B::from_row(current, next, &WitnessEnv::new(&self.preprocessing))
    }

    /// Visits `range` in order: callback `i` receives the first cycle and the
    /// bundles of the `min(chunk, rows left)` rows from `range.start + i ·
    /// chunk`, each equal to [`Self::window`]'s, extracted serially into one
    /// reused buffer. An empty range makes no callback; a callback error ends
    /// the visit and is returned.
    pub fn visit_bundles<B: WitnessBundle>(
        &self,
        range: Range<usize>,
        chunk: usize,
        mut visit: impl FnMut(usize, &[B]) -> Result<(), WitnessError>,
    ) -> Result<(), WitnessError> {
        if chunk == 0 {
            return Err(WitnessError::InvalidDimensions {
                label: JOLT_VM_LABEL,
                reason: "visit chunk size must be nonzero".to_owned(),
            });
        }
        if range.start > range.end || range.end > self.cycles {
            return Err(WitnessError::InvalidDimensions {
                label: JOLT_VM_LABEL,
                reason: format!(
                    "cycle range [{}, {}) exceeds the domain of {} cycles",
                    range.start, range.end, self.cycles
                ),
            });
        }
        let env = WitnessEnv::new(&self.preprocessing);
        let physical = self.rows.proof_rows();
        let row = |index: usize| physical.get(index).unwrap_or(&self.padding);
        let mut bundles = Vec::with_capacity(chunk.min(range.len()));
        let mut start = range.start;
        while start < range.end {
            let end = start + chunk.min(range.end - start);
            bundles.clear();
            for index in start..end {
                let next = (index + 1 < self.cycles).then(|| row(index + 1));
                bundles.push(B::from_row(row(index), next, &env)?);
            }
            visit(start, &bundles)?;
            start = end;
        }
        Ok(())
    }

    /// Visits each cycle in `range` in order without allocating a chunk buffer,
    /// hoisting the witness environment and physical slice outside the loop.
    pub fn for_each_bundle<B: WitnessBundle>(
        &self,
        range: Range<usize>,
        mut visit: impl FnMut(usize, B),
    ) -> Result<(), WitnessError> {
        if range.start > range.end || range.end > self.cycles {
            return Err(WitnessError::InvalidDimensions {
                label: JOLT_VM_LABEL,
                reason: format!(
                    "cycle range [{}, {}) exceeds the domain of {} cycles",
                    range.start, range.end, self.cycles
                ),
            });
        }
        let env = WitnessEnv::new(&self.preprocessing);
        let physical = self.rows.proof_rows();
        let phys_end = range.end.min(physical.len());
        if range.start < phys_end {
            let last_phys = phys_end.min(physical.len().saturating_sub(1));
            for index in range.start..last_phys {
                let next = (index + 1 < self.cycles).then(|| &physical[index + 1]);
                visit(index, B::from_row(&physical[index], next, &env)?);
            }
            for index in last_phys.max(range.start)..phys_end {
                let next = (index + 1 < self.cycles)
                    .then(|| physical.get(index + 1).unwrap_or(&self.padding));
                visit(index, B::from_row(&physical[index], next, &env)?);
            }
        }
        for index in phys_end.max(range.start)..range.end {
            let next = (index + 1 < self.cycles).then_some(&self.padding);
            visit(index, B::from_row(&self.padding, next, &env)?);
        }
        Ok(())
    }
}

impl RowSource for RandomAccessRows {
    fn visit_chunks(
        &self,
        range: Range<usize>,
        chunk_size: usize,
        visitor: &mut ChunkVisitor<'_>,
    ) -> Result<(), WitnessError> {
        visit_trace_chunks(
            self.rows.proof_rows(),
            self.cycles,
            &self.preprocessing,
            range,
            chunk_size,
            visitor,
        )
    }

    fn random_access(&self) -> Option<RandomAccessRows> {
        Some(self.clone())
    }
}

pub(crate) fn visit_trace_chunks(
    physical: &[TraceRow],
    total: usize,
    preprocessing: &JoltProgramPreprocessing,
    range: Range<usize>,
    chunk_size: usize,
    visitor: &mut ChunkVisitor<'_>,
) -> Result<(), WitnessError> {
    if chunk_size == 0 || range.start > range.end || range.end > total {
        return Err(WitnessError::InvalidDimensions {
            label: JOLT_VM_LABEL,
            reason: format!(
                "invalid cycle range [{}, {}) or chunk size {chunk_size} for {total} cycles",
                range.start, range.end
            ),
        });
    }
    let env = WitnessEnv::new(preprocessing);

    let padding = TraceRow::default();
    let mut position = range.start;
    while position < range.end {
        let chunk_end = position.saturating_add(chunk_size).min(range.end);
        let next_after = (chunk_end < total).then(|| physical.get(chunk_end).unwrap_or(&padding));
        if chunk_end <= physical.len() {
            visitor(&physical[position..chunk_end], next_after, &env)?;
        } else {
            let mut rows = Vec::with_capacity(chunk_end - position);
            rows.extend_from_slice(&physical[position.min(physical.len())..]);
            rows.resize(chunk_end - position, TraceRow::default());
            visitor(&rows, next_after, &env)?;
        }
        position = chunk_end;
    }
    Ok(())
}

/// The fused pass: walk `range` once and deliver each chunk to every
/// consumer in the set.
#[tracing::instrument(
    skip_all,
    name = "stream_witnesses",
    fields(cycles = range.end.saturating_sub(range.start))
)]
pub fn stream_witnesses<S: RowSource + ?Sized, C: ConsumerSet>(
    source: &S,
    range: Range<usize>,
    chunk_size: usize,
    consumers: &mut C,
) -> Result<(), WitnessError> {
    if chunk_size == 0 {
        return Err(WitnessError::InvalidDimensions {
            label: crate::JOLT_VM_LABEL,
            reason: "pass chunk size must be nonzero".to_owned(),
        });
    }
    source.visit_chunks(range, chunk_size, &mut |rows, next_after, env| {
        consumers.consume_chunk(rows, next_after, env)
    })
}

const BUNDLE_PASS_CHUNK: usize = 1 << 12;

/// Materialize one bundle type over `0..cycles` from a row source. The
/// object-safe counterpart of [`crate::BundleSource::bundles`] — `&dyn
/// RowSource` consumers (kernels behind the witness plane) collect their
/// typed rows through this.
#[tracing::instrument(
    skip_all,
    name = "collect_bundles",
    fields(bundle = core::any::type_name::<B>(), cycles)
)]
pub fn collect_bundles<B: WitnessBundle + Clone + Send + Sync>(
    source: &(impl RowSource + ?Sized),
    cycles: usize,
) -> Result<Vec<B>, WitnessError> {
    // Out-of-range requests fall through to the validated chunk walk.
    if let Some(access) = source.random_access() {
        if cycles <= access.cycles() {
            let window = |index| access.window::<B>(index);
            #[cfg(feature = "parallel")]
            return (0..cycles).into_par_iter().map(window).collect();
            #[cfg(not(feature = "parallel"))]
            return (0..cycles).map(window).collect();
        }
    }
    let mut consumers = (CollectBundles::<B>::default(),);
    stream_witnesses(source, 0..cycles, BUNDLE_PASS_CHUNK, &mut consumers)?;
    Ok(consumers.0.into_rows())
}

/// The collecting consumer: accumulates one bundle type across the pass.
/// Backends materialize bundle vectors through this, so the pass driver is
/// the live path, not speculative API.
#[derive(Clone, Debug)]
pub struct CollectBundles<W> {
    rows: Vec<W>,
}

impl<W> Default for CollectBundles<W> {
    fn default() -> Self {
        Self { rows: Vec::new() }
    }
}

impl<W> CollectBundles<W> {
    pub fn into_rows(self) -> Vec<W> {
        self.rows
    }
}

impl<W: WitnessBundle + Clone + Send + Sync> StreamConsumer for CollectBundles<W> {
    type Witness = W;

    fn consume(&mut self, chunk: &[W]) {
        self.rows.extend_from_slice(chunk);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use super::*;
    use crate::testing::with_sample_backend;
    use crate::witnesses::{Extract, NextUnexpandedPc, ToField, UnexpandedPc};
    use crate::{BundleSource, JoltWitnessOracle};
    use jolt_claims::protocols::jolt::JoltPolynomialId;
    use jolt_field::Prime128Offset6A23801F as Fp128;
    use std::sync::Arc;

    /// A hand-implemented bundle carrying a lookahead witness, so chunk
    /// boundaries are observable.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct WindowBundle {
        pc: UnexpandedPc,
        next_pc: NextUnexpandedPc,
    }

    impl WitnessBundle for WindowBundle {
        fn from_row(
            row: &TraceRow,
            next: Option<&TraceRow>,
            env: &WitnessEnv<'_>,
        ) -> Result<Self, WitnessError> {
            Ok(Self {
                pc: UnexpandedPc::extract(row, next, env)?,
                next_pc: NextUnexpandedPc::extract(row, next, env)?,
            })
        }

        fn annotated_ids() -> Vec<JoltPolynomialId> {
            Vec::new()
        }
    }

    fn collect_with_chunk_size(chunk_size: usize) -> Vec<WindowBundle> {
        with_sample_backend(|backend| {
            let mut consumers = (CollectBundles::<WindowBundle>::default(),);
            stream_witnesses(backend, 0..4, chunk_size, &mut consumers).unwrap();
            consumers.0.into_rows()
        })
    }

    #[test]
    fn lookahead_crosses_chunk_boundaries() {
        let whole = collect_with_chunk_size(4);
        for chunk_size in [1, 2, 3] {
            assert_eq!(collect_with_chunk_size(chunk_size), whole);
        }
        for (index, bundle) in whole.iter().enumerate() {
            let expected = whole.get(index + 1).map_or(0, |next| next.pc.0);
            assert_eq!(bundle.next_pc.0, expected);
        }
    }

    #[test]
    fn random_access_collection_matches_the_chunked_walk() {
        with_sample_backend(|backend| {
            let routed: Vec<WindowBundle> = collect_bundles(backend, 4).unwrap();
            let mut consumers = (CollectBundles::<WindowBundle>::default(),);
            stream_witnesses(backend, 0..4, 2, &mut consumers).unwrap();
            assert_eq!(routed, consumers.0.into_rows());
        });
    }

    /// Visits partition the range into exact chunks whose bundles equal the
    /// random-access windows, through the padded suffix (2 physical rows of
    /// 4 cycles) and the last cycle's absent lookahead.
    #[test]
    fn bundle_visits_partition_ranges_into_window_chunks() {
        with_sample_backend(|backend| {
            let rows = backend.random_access().unwrap();
            for (range, chunk, partition) in [
                (0..4, 1, vec![(0, 1), (1, 1), (2, 1), (3, 1)]),
                (0..4, 3, vec![(0, 3), (3, 1)]),
                (1..4, 2, vec![(1, 2), (3, 1)]),
                (3..4, 8, vec![(3, 1)]),
                (2..2, 4, vec![]),
            ] {
                let mut seen = Vec::new();
                rows.visit_bundles(range.clone(), chunk, |first, bundles: &[WindowBundle]| {
                    for (offset, bundle) in bundles.iter().enumerate() {
                        assert_eq!(*bundle, rows.window(first + offset)?);
                    }
                    seen.push((first, bundles.len()));
                    Ok(())
                })
                .unwrap();
                assert_eq!(seen, partition, "{range:?} by {chunk}");
            }
        });
    }

    /// Malformed requests fail before any callback; a callback error ends
    /// the visit.
    #[test]
    fn bundle_visits_reject_bad_requests_and_stop_on_errors() {
        with_sample_backend(|backend| {
            let rows = backend.random_access().unwrap();
            for (range, chunk) in [(0..4, 0), (0..5, 1), (Range { start: 3, end: 2 }, 1)] {
                let mut calls = 0;
                let result = rows.visit_bundles(range, chunk, |_, _: &[WindowBundle]| {
                    calls += 1;
                    Ok(())
                });
                assert!(matches!(
                    result,
                    Err(WitnessError::InvalidDimensions { .. })
                ));
                assert_eq!(calls, 0);
            }
            let stop = WitnessError::UnavailableView { label: "stop" };
            let mut calls = 0;
            let result = rows.visit_bundles(0..4, 1, |_, _: &[WindowBundle]| {
                calls += 1;
                if calls == 2 {
                    return Err(stop.clone());
                }
                Ok(())
            });
            assert_eq!((result, calls), (Err(stop), 2));
        });
    }

    #[test]
    fn random_access_rejects_rows_beyond_cycle_domain() {
        with_sample_backend(|backend| {
            let rows = Arc::clone(&backend.trace.trace);
            assert!(matches!(
                RandomAccessRows::new(rows, 1, Arc::clone(&backend.preprocessing)),
                Err(WitnessError::InvalidWitnessData { .. })
            ));
        });
    }

    #[test]
    fn one_walk_feeds_every_consumer_and_absent_slots_skip() {
        with_sample_backend(|backend| {
            let mut consumers = (
                CollectBundles::<WindowBundle>::default(),
                Some(CollectBundles::<WindowBundle>::default()),
                None::<CollectBundles<WindowBundle>>,
            );
            stream_witnesses(backend, 0..4, 2, &mut consumers).unwrap();
            let first = consumers.0.into_rows();
            assert_eq!(first.len(), 4);
            assert_eq!(consumers.1.unwrap().into_rows(), first);
            assert!(consumers.2.is_none());
        });
    }

    #[test]
    fn bundle_columns_match_the_oracle_walk() {
        with_sample_backend(|backend| {
            let rows: Vec<WindowBundle> = backend.bundles().unwrap();
            let column: Vec<Fp128> = rows.iter().map(|bundle| bundle.pc.to_field()).collect();
            let table = JoltWitnessOracle::<Fp128>::oracle_table(
                backend,
                JoltPolynomialId::Virtual(
                    jolt_claims::protocols::jolt::JoltVirtualPolynomial::UnexpandedPC,
                ),
            )
            .unwrap();
            assert_eq!(column, table);
        });
    }
}
