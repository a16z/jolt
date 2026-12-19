#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_field::Zero as _;
use jolt_poly::{Polynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain, SumcheckError};
use jolt_verifier::stages::relations::{
    SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6b::booleanity::Booleanity;
use jolt_witness::JoltWitnessPlane;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{Builder, JoinHandle};

use super::{
    eq_round_error, BooleanityCyclePhaseChallenges, ColumnSelector, CycleTables, LazyFoldedRa,
    OptimizedBooleanityCycleKernel,
};
use crate::metal::solinas::{
    BooleanityRelation, BooleanityRow, BooleanityRows, BooleanityRowsFill, BooleanitySelector,
    BooleanitySequence, BooleanitySequenceConfig, MetalError, PrefaultedProductTables,
    ProductTablesPool, SolinasMetal, BOOLEANITY_SOURCE_WORDS,
};
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::optimized::support::{run_in_head_start_pool_with_threads, HeadStartQos};
use crate::{KernelError, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError};

impl ColumnSelector {
    fn metal_selector(&self) -> BooleanitySelector {
        match self {
            Self::Instruction(selector) => BooleanitySelector::Lookup {
                shift: selector.shift() as u32,
            },
            Self::Bytecode(selector) => BooleanitySelector::Bytecode {
                shift: selector.shift() as u32,
            },
            Self::Ram(selector) => BooleanitySelector::Ram {
                shift: selector.shift() as u32,
            },
        }
    }
}

fn fill_rows(
    fill: BooleanityRowsFill,
    rows: &ConstantSuffix<InstructionCycleRow>,
) -> Result<(), MetalError> {
    const CHUNK: usize = 1 << 14;
    const PACKED_PC_LIMIT: u64 = 1u64 << 56;
    const TILE: usize = 64;
    let len = rows.len();
    let prefix_len = rows.prefix_len();
    let tail_device = (prefix_len < len)
        .then(|| {
            let tail = &rows[prefix_len];
            BooleanityRow::new(
                tail.lookup_index(),
                Some(tail.bytecode_pc() as u64),
                tail.remapped_ram_address(),
                0,
            )?
            .instruction_source_words(None)
        })
        .transpose()?;
    fill.fill(|words| {
        let mut columns = words.chunks_exact_mut(len);
        let mut next = || columns.next().ok_or(MetalError::EmptyInput);
        let [c0, c1, _fused_increment, c3, c4]: [&mut [u64]; BOOLEANITY_SOURCE_WORDS] =
            [next()?, next()?, next()?, next()?, next()?];
        let reps = rows.representatives();
        (
            c0.par_chunks_mut(CHUNK),
            c1.par_chunks_mut(CHUNK),
            c3.par_chunks_mut(CHUNK),
            c4.par_chunks_mut(CHUNK),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk, (c0, c1, c3, c4))| {
                let base = chunk * CHUNK;
                let chunk_len = c0.len();
                let non_const = prefix_len.saturating_sub(base).min(chunk_len);
                if non_const > 0 {
                    let src = &reps[base..base + non_const];
                    let (mut t0, mut t1, mut t3, mut t4) =
                        ([0u64; TILE], [0u64; TILE], [0u64; TILE], [0u64; TILE]);
                    let mut offset = 0usize;
                    while offset < non_const {
                        let n = (non_const - offset).min(TILE);
                        let (mut any_t0, mut any_t1, mut any_t3) = (0u64, 0u64, 0u64);
                        for k in 0..n {
                            let row = &src[offset + k];
                            let lookup = row.lookup_index();
                            let pc_plus_one = (row.bytecode_pc() as u64)
                                .checked_add(1)
                                .filter(|&v| v < PACKED_PC_LIMIT)
                                .ok_or(MetalError::InvalidBooleanityRow)?;
                            let ram_plus_one = match row.remapped_ram_address() {
                                Some(address) => address
                                    .checked_add(1)
                                    .filter(|&v| v <= u32::MAX as u64)
                                    .ok_or(MetalError::InvalidBooleanityRow)?,
                                None => 0,
                            };
                            let (lo, hi) = (lookup as u64, (lookup >> 64) as u64);
                            t0[k] = lo;
                            t1[k] = hi;
                            t3[k] = ram_plus_one;
                            t4[k] = pc_plus_one;
                            any_t0 |= lo;
                            any_t1 |= hi;
                            any_t3 |= ram_plus_one;
                        }
                        if any_t0 != 0 {
                            c0[offset..offset + n].copy_from_slice(&t0[..n]);
                        }
                        if any_t1 != 0 {
                            c1[offset..offset + n].copy_from_slice(&t1[..n]);
                        }
                        if any_t3 != 0 {
                            c3[offset..offset + n].copy_from_slice(&t3[..n]);
                        }
                        c4[offset..offset + n].copy_from_slice(&t4[..n]);
                        offset += n;
                    }
                }
                if non_const < chunk_len {
                    if let Some(device) = tail_device {
                        for (dst, word) in [
                            (c0, device[0]),
                            (c1, device[1]),
                            (c3, device[3]),
                            (c4, device[4]),
                        ] {
                            if word != 0 {
                                dst[non_const..].fill(word);
                            }
                        }
                    }
                }
                Ok(())
            })
    })
}

#[derive(Clone)]
enum DeferredOutcome {
    Ready,
    CapacityFallback,
    Failed(String),
}

enum DeferredFill {
    Running(JoinHandle<Result<(), MetalError>>),
    SpawnFailed(String),
}

fn is_booleanity_capacity_or_shape(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(
            error,
            MetalError::InvalidBooleanityRow
                | MetalError::InvalidBooleanityRows(_)
                | MetalError::InvalidBooleanityK(_)
                | MetalError::InvalidBooleanityMaterializeWidth(_)
                | MetalError::UnsupportedBooleanityExecutionWidth { .. }
        )
}

type PendingBooleanityFill = (
    BooleanityRowsFill,
    Arc<ConstantSuffix<InstructionCycleRow>>,
    SolinasMetal,
);

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct DeferredBooleanityRows {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pending: Mutex<Option<PendingBooleanityFill>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    running: Mutex<Option<DeferredFill>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    outcome: OnceLock<DeferredOutcome>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    resident: BooleanityRows,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: Arc<ConstantSuffix<InstructionCycleRow>>,
}

impl DeferredBooleanityRows {
    pub(crate) fn new(
        context: &SolinasMetal,
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    ) -> Option<Self> {
        // Cycle preparation retries the row allocation if prewarming fails.
        let (resident, fill) = context.prepare_booleanity_rows_unfilled(rows.len()).ok()?;
        Some(Self {
            source: Arc::clone(&rows),
            pending: Mutex::new(Some((fill, rows, context.clone()))),
            running: Mutex::new(None),
            outcome: OnceLock::new(),
            resident,
        })
    }

    pub(crate) fn start(&self) {
        let (Ok(mut pending), Ok(mut running)) = (self.pending.lock(), self.running.lock()) else {
            return;
        };
        let Some((fill, rows, context)) = pending.take() else {
            return;
        };
        let resident = self.resident.clone();
        *running = Some(
            match Builder::new()
                .name("booleanity-rows".to_owned())
                .spawn(move || {
                    let _span = tracing::info_span!("MetalBooleanity::early_rows").entered();
                    let col_bytes = (rows.len() * std::mem::size_of::<u64>()) as u64;
                    let ranges: &[(u64, u64)] =
                        if col_bytes >= (1 << 14) && col_bytes.is_multiple_of(1 << 14) {
                            &[(0, 2 * col_bytes), (3 * col_bytes, 2 * col_bytes)]
                        } else {
                            &[(0, resident.buffer().length())]
                        };
                    context.fault_pages_ranges(resident.buffer(), ranges)?;
                    #[cfg(feature = "parallel")]
                    let threads = (rayon::current_num_threads() / 6).clamp(1, 3);
                    #[cfg(not(feature = "parallel"))]
                    let threads = 1;
                    run_in_head_start_pool_with_threads(threads, HeadStartQos::Default, || {
                        fill_rows(fill, &rows)
                    })
                }) {
                Ok(handle) => DeferredFill::Running(handle),
                Err(error) => {
                    DeferredFill::SpawnFailed(format!("failed to spawn booleanity-rows: {error}"))
                }
            },
        );
    }

    fn finish(
        &self,
        len: usize,
    ) -> Result<Option<BooleanityRows>, SumcheckKernelError<AkitaField>> {
        if self.source.len() != len {
            return Ok(None);
        }
        let mut running = self
            .running
            .lock()
            .map_err(|_| metal_error("Booleanity row fill lock poisoned"))?;
        if let Some(fill) = running.take() {
            let outcome = match fill {
                DeferredFill::SpawnFailed(message) => DeferredOutcome::Failed(message),
                DeferredFill::Running(write) => match write.join() {
                    Ok(Ok(())) => DeferredOutcome::Ready,
                    Ok(Err(error)) if is_booleanity_capacity_or_shape(&error) => {
                        DeferredOutcome::CapacityFallback
                    }
                    Ok(Err(error)) => DeferredOutcome::Failed(error.to_string()),
                    Err(payload) => std::panic::resume_unwind(payload),
                },
            };
            let _ = self.outcome.set(outcome);
        }
        match self.outcome.get() {
            Some(DeferredOutcome::Ready) => Ok(Some(self.resident.clone())),
            Some(DeferredOutcome::Failed(message)) => Err(metal_error(message)),
            Some(DeferredOutcome::CapacityFallback) | None => Ok(None),
        }
    }

    pub(crate) fn written_rows(&self, len: usize) -> Option<BooleanityRows> {
        self.finish(len).ok().flatten()
    }

    pub(crate) fn source(&self) -> &Arc<ConstantSuffix<InstructionCycleRow>> {
        &self.source
    }
}

impl Drop for DeferredBooleanityRows {
    fn drop(&mut self) {
        if let Some(DeferredFill::Running(write)) = self
            .running
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            if let Err(payload) = write.join() {
                if !std::thread::panicking() {
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct TraceBooleanityRows(pub(crate) BooleanityRows);

struct PendingRows {
    fill: BooleanityRowsFill,
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct BooleanityDenseStorage(PrefaultedProductTables);

impl BooleanityDenseStorage {
    pub(crate) fn prefault(
        context: &SolinasMetal,
        pool: &ProductTablesPool,
        trace_cutoff_elements: usize,
        config: BooleanitySequenceConfig,
        dimensions: BooleanityDimensions,
    ) -> Option<Self> {
        let rows = 1usize << dimensions.log_t;
        let device_columns = dimensions.layout.polynomials().count();
        if rows < trace_cutoff_elements || device_columns == 0 {
            return None;
        }
        // Without prefaulted tables, cycle preparation allocates its own dense storage.
        context
            .prefault_pooled_product_tables(pool, device_columns, rows / config.materialize_width)
            .ok()
            .map(Self)
    }
}

pub(crate) struct MetalBooleanityCycleKernel {
    cpu: OptimizedBooleanityCycleKernel<AkitaField>,
    pending_rows: Option<PendingRows>,
    sequence: Option<BooleanitySequence>,
    cutoff_elements: usize,
}

#[cfg(feature = "allocative")]
impl Allocative for MetalBooleanityCycleKernel {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_field(Key::new("cpu"), &self.cpu);
        visitor.exit();
    }
}

impl MetalBooleanityCycleKernel {
    /// Uses the CPU below `trace_cutoff_elements`, with no polynomials, with zero `gamma`,
    /// or with a zero reference-cycle coordinate. Metal capacity or shape limits can also select the CPU.
    pub(crate) fn prepare(
        context: &SolinasMetal,
        trace_cutoff_elements: usize,
        cutoff_elements: usize,
        config: BooleanitySequenceConfig,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, Booleanity<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = Booleanity<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let storage = session
            .take::<BooleanityDenseStorage>()
            .map(|storage| storage.0);
        let dimensions = inputs.relation.dimensions();
        if (1usize << dimensions.log_t) < trace_cutoff_elements
            || dimensions.layout.polynomials().count() == 0
            || inputs.challenges.gamma.is_zero()
            || inputs
                .relation
                .reference_cycle()
                .iter()
                .any(|coordinate| coordinate.is_zero())
        {
            return Ok(Box::new(OptimizedBooleanityCycleKernel::lazy(
                session, witness, &inputs,
            )?));
        }
        let mut cpu = OptimizedBooleanityCycleKernel::lazy(session, witness, &inputs)?;
        let prepared = {
            let CycleTables::Lazy(LazyFoldedRa::Lazy {
                tables,
                width: 1,
                factors: 1,
                prefix_len,
                tail,
                source,
                ..
            }) = &cpu.tables
            else {
                return Ok(Box::new(cpu));
            };
            let k = tables.first().map_or(0, Vec::len);
            let selectors = source
                .selectors
                .iter()
                .map(ColumnSelector::metal_selector)
                .collect::<Vec<_>>();
            let base_tables = tables.iter().flatten().copied().collect::<Vec<_>>();
            if k == 0 || tables.iter().any(|table| table.len() != k) {
                Err(MetalError::EmptyInput)
            } else {
                let early = session
                    .take::<Arc<DeferredBooleanityRows>>()
                    .map(|deferred| deferred.finish(source.rows.len()))
                    .transpose()?
                    .flatten();
                if let Some(resident) = &early {
                    session.park(TraceBooleanityRows(resident.clone()));
                }
                match early {
                    Some(resident) => Ok((resident, None)),
                    None => context
                        .prepare_booleanity_rows_unfilled(source.rows.len())
                        .map(|(resident, fill)| (resident, Some(fill))),
                }
                .and_then(|(resident, fill)| {
                    let mut sequence = context.prepare_booleanity_sequence_with_rows(
                        resident,
                        BooleanityRelation {
                            selectors: &selectors,
                            base_tables: &base_tables,
                            rho: &cpu.gamma_powers,
                            k,
                        },
                        cpu.eq.e_in_current_len(),
                        cpu.eq.e_out_current_len(),
                        config,
                    )?;
                    sequence.set_constant_suffix(*prefix_len, cpu.constant_lane(tail), tail);
                    Ok((
                        sequence,
                        fill.map(|fill| PendingRows {
                            fill,
                            rows: Arc::clone(&source.rows),
                        }),
                    ))
                })
            }
        };
        let (mut sequence, pending_rows) = match prepared {
            Ok(prepared) => prepared,
            Err(error) if is_booleanity_capacity_or_shape(&error) => {
                return Ok(Box::new(cpu));
            }
            Err(error) => return Err(metal_error(error).into()),
        };
        if let Some(storage) = storage {
            sequence.adopt_dense_storage(storage);
        }
        cpu.tables = CycleTables::Lazy(LazyFoldedRa::Dense(Vec::new()));
        Ok(Box::new(Self {
            cpu,
            pending_rows,
            sequence: Some(sequence),
            cutoff_elements,
        }))
    }

    fn restore_cpu_tail(&mut self) -> Result<(), SumcheckKernelError<AkitaField>> {
        let sequence = self
            .sequence
            .take()
            .ok_or_else(|| metal_error("Booleanity sequence disappeared before readback"))?;
        if !sequence.is_dense() {
            return Err(metal_error(
                "Booleanity CPU handoff requires resident dense tables",
            ));
        }
        let elements = sequence.current_elements();
        let polys = self.cpu.gamma_powers.len();
        let mut flat = vec![AkitaField::zero(); polys * elements];
        sequence
            .read_current_tables(&mut flat)
            .map_err(metal_error)?;
        self.cpu.tables = CycleTables::Lazy(LazyFoldedRa::Dense(
            flat.chunks_exact(elements)
                .map(|evals| Polynomial::new(evals.to_vec()))
                .collect(),
        ));
        Ok(())
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalBooleanityCycleKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self.sequence.as_ref().is_some_and(|sequence| {
            !sequence.is_dense() || sequence.current_elements() > self.cutoff_elements
        }) {
            RoundExecutionDomain::Accelerator
        } else {
            RoundExecutionDomain::Host
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        if let Some(PendingRows { fill, rows }) = self.pending_rows.take() {
            let _span = tracing::info_span!("MetalBooleanity::upload_rows").entered();
            std::thread::scope(|scope| {
                scope
                    .spawn(|| fill_rows(fill, &rows))
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .map_err(metal_error)?;
        }
        if self.sequence.as_ref().is_some_and(|sequence| {
            sequence.is_dense() && sequence.current_elements() <= self.cutoff_elements
        }) {
            self.restore_cpu_tail()?;
        }
        let Some(sequence) = self.sequence.as_mut() else {
            return self.cpu.prove_round(bind, round, previous_claim);
        };
        let lanes = if let Some(challenge) = bind {
            let bound = self.cpu.rounds.progress().bound();
            self.cpu
                .eq
                .round_mut()
                .ok_or_else(|| eq_round_error(bound))?
                .bind(challenge);
            self.cpu.rounds.advance();
            sequence.bind_and_message(
                challenge,
                self.cpu.eq.e_in_current(),
                self.cpu.eq.e_out_current(),
            )
        } else {
            sequence.message(self.cpu.eq.e_in_current(), self.cpu.eq.e_out_current())
        }
        .map_err(metal_error)?;
        let mut degenerate = false;
        let message = self
            .cpu
            .eq
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .gruen_poly_deg_3(lanes[0], lanes[1], previous_claim, || {
                degenerate = true;
                AkitaField::zero()
            })
            .map_err(|actual| SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual,
            })?;
        if degenerate {
            return Err(metal_error(
                "Booleanity device round cannot serve a zero eq coordinate",
            ));
        }
        // Counts as the round's message in the CPU kernel's round order, so
        // the host rounds after the handoff continue from it.
        self.cpu.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        if self.sequence.is_some() {
            self.restore_cpu_tail()?;
        }
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalBooleanityCycleKernel {
    type Relation = Booleanity<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        self.cpu.output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &BooleanityCyclePhaseChallenges<AkitaField>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }
}

fn metal_error(error: impl ToString) -> SumcheckKernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: error.to_string(),
    }
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::unwrap_used, reason = "test module")]
mod tests {
    use super::*;
    use jolt_witness::witnesses::FusedInc;

    #[test]
    fn fill_rows_with_constant_suffix_matches_row_by_row_encoding() {
        let context = SolinasMetal::for_akita().expect("Metal context should compile");
        let len = (1usize << 14) + 19;
        let make_row = |i: usize| {
            let lookup = ((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ ((i as u128) << 64);
            let pc = i & 0xfff;
            let ram = (!i.is_multiple_of(3)).then_some((i as u64) * 7 + 1);
            InstructionCycleRow::new(
                lookup,
                Some(i % 16),
                i.is_multiple_of(2),
                pc,
                ram,
                FusedInc(0),
            )
        };
        let tail = make_row(99_999);

        for prefix_len in [0usize, 1, (1 << 14) - 3, 1 << 14, (1 << 14) + 5, len] {
            let mut full = Vec::with_capacity(len);
            for i in 0..len {
                full.push(if i < prefix_len { make_row(i) } else { tail });
            }
            let mut reps = full[..prefix_len].to_vec();
            if prefix_len < len {
                reps.push(tail);
            }
            let compact = ConstantSuffix::new(reps, len);
            assert_eq!(compact.prefix_len(), prefix_len.min(len - 1));
            let (resident, fill) = context.prepare_booleanity_rows_unfilled(len).unwrap();
            fill_rows(fill, &compact).unwrap();
            // SAFETY: `resident.buffer()` is shared-mode storage of
            // `BOOLEANITY_SOURCE_WORDS * len` initialized `u64` words with no concurrent writer.
            let words = unsafe {
                std::slice::from_raw_parts(
                    resident.buffer().contents().cast::<u64>(),
                    BOOLEANITY_SOURCE_WORDS * len,
                )
            };
            for (i, row) in full.iter().enumerate() {
                let expected = BooleanityRow::new(
                    row.lookup_index(),
                    Some(row.bytecode_pc() as u64),
                    row.remapped_ram_address(),
                    0,
                )
                .unwrap()
                .instruction_source_words(None)
                .unwrap();
                for col in 0..BOOLEANITY_SOURCE_WORDS {
                    let want = if col == 2 { 0 } else { expected[col] };
                    assert_eq!(
                        words[col * len + i],
                        want,
                        "c{col} prefix={prefix_len} i={i}"
                    );
                }
            }
        }
    }
}
