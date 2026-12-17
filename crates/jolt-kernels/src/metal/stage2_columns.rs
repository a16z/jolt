use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use jolt_akita::AkitaField;
#[cfg(not(feature = "field-inline"))]
use jolt_field::One;
use jolt_field::Ring;
use jolt_openings::CommitmentScheme;
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_riscv::CircuitFlags;
use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
use jolt_witness::JoltWitnessPlane;
use rayon::prelude::*;

use super::instruction_claim_reduction::InstructionClaimReductionMetalConfig;
use super::instruction_input::LaterStagesHeadStart;
#[cfg(not(feature = "field-inline"))]
use super::solinas::STAGE2_UNISKIP_SUM_LANES;
use super::solinas::{
    MetalError, SolinasMetal, Stage2ColumnPair, Stage2ColumnRow, Stage2Columns,
    Stage2OpeningBlocks, STAGE1_CIRCUIT_FLAG_SHIFT, STAGE2_BRANCH, STAGE2_IS_NOOP,
    STAGE2_LEFT_OPERAND_IS_INPUT, STAGE2_NEXT_IS_NOOP, STAGE2_NOOP_STEP_DOWN, STAGE2_NOOP_STEP_UP,
    STAGE2_RIGHT_INPUT_NEGATIVE,
};
use super::spartan_product::{is_product_capacity_refusal, ProductRemainderMetalConfig};
use super::{device_error, MetalBackend};
#[cfg(not(feature = "field-inline"))]
use crate::optimized::spartan_product::ProductUniskipSums;
use crate::optimized::spartan_product::{
    OptimizedProductUniskip, ProductRowObserver, SpartanProductRow,
};
use crate::optimized::stage2_openings::Stage2OpeningValues;
use crate::uniskip::{ProductUniskipUpstream, UniskipKernel};
use crate::{JoltBackend, KernelError, ProofSession};

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PendingStage2Columns(Stage2Columns);

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct SharedStage2Columns {
    columns: Arc<Stage2Columns>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    pair: Arc<Stage2ColumnPair>,
}

/// Device columns omit field-inline Spartan operands.
pub(super) const SPARTAN_COLUMNS_SUPPORTED: bool = !cfg!(feature = "field-inline");

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if !SPARTAN_COLUMNS_SUPPORTED {
        return;
    }
    if let Err(error) = metal.context.prewarm_column_product_pipelines() {
        tracing::warn!(%error, "Metal stage-2 column-source pipeline prewarm failed");
    }
    if let Err(error) = metal.context.prewarm_columns() {
        tracing::warn!(%error, "Metal stage-2 column pipeline prewarm failed");
    }
    backend.spartan_product_uniskip = Box::new(MetalProductUniskip {
        later_stages: LaterStagesHeadStart::new(metal),
        context: Arc::clone(&metal.context),
        product: metal.config.spartan_product_remainder,
        claim_reduction: metal.config.instruction_claim_reduction,
    });
}

pub(super) fn prefault(context: &SolinasMetal, session: &mut ProofSession, cycles: usize) {
    if !SPARTAN_COLUMNS_SUPPORTED {
        return;
    }
    match context.prefault_columns(cycles) {
        Ok(columns) => session.park(PendingStage2Columns(columns)),
        Err(error) if error.is_capacity_error() => {}
        Err(error) => tracing::warn!(%error, "Metal stage-2 column prefault failed"),
    }
}

pub(super) fn share(session: &mut ProofSession, columns: Arc<Stage2Columns>) {
    let pair = Stage2ColumnPair::new(Arc::clone(&columns));
    session.park(SharedStage2Columns { columns, pair });
}

pub(super) fn shared(session: &ProofSession) -> Option<Arc<Stage2Columns>> {
    session
        .state::<SharedStage2Columns>()
        .map(|shared| Arc::clone(&shared.columns))
}

pub(super) fn shared_with_pair(
    session: &ProofSession,
) -> Option<(Arc<Stage2Columns>, Arc<Stage2ColumnPair>)> {
    session
        .state::<SharedStage2Columns>()
        .map(|shared| (Arc::clone(&shared.columns), Arc::clone(&shared.pair)))
}

pub(super) fn take_with_pair(
    session: &mut ProofSession,
) -> Option<(Arc<Stage2Columns>, Arc<Stage2ColumnPair>)> {
    session
        .take::<SharedStage2Columns>()
        .map(|shared| (shared.columns, shared.pair))
}

pub(super) const fn column_source() -> bool {
    SPARTAN_COLUMNS_SUPPORTED
}

pub(super) const fn dense_table_elements(cycles: usize) -> usize {
    if column_source() {
        cycles / 2
    } else {
        cycles
    }
}

/// The flag-word bits of `WriteLookupOutputToRD` and `VirtualInstruction`:
/// `CircuitFlagSet` bits above `STAGE1_CIRCUIT_FLAG_SHIFT`, as `pack_column_words` writes them.
const FLAG_BITS: (u32, u32) = (
    STAGE1_CIRCUIT_FLAG_SHIFT + CircuitFlags::WriteLookupOutputToRD as u32,
    STAGE1_CIRCUIT_FLAG_SHIFT + CircuitFlags::VirtualInstruction as u32,
);

pub(super) fn opening_values(
    context: &SolinasMetal,
    columns: &Stage2Columns,
    point: &[AkitaField],
    blocks: Option<Stage2OpeningBlocks>,
) -> Result<Stage2OpeningValues<AkitaField>, MetalError> {
    let _span = tracing::info_span!("MetalStage2Columns::opening_values").entered();
    let (high, low) = point.split_at(point.len() - point.len().div_ceil(2));
    let e_high = EqPolynomial::<AkitaField>::evals(high, None);
    let sums = match blocks {
        Some(blocks) => blocks.finish(columns, &e_high, FLAG_BITS)?,
        None => context.stage2_opening_sums(
            columns,
            &e_high,
            &EqPolynomial::<AkitaField>::evals(low, None),
            FLAG_BITS,
        )?,
    };
    let &[left_instruction_input, lookup_output, left_lookup_operand, right_instruction_input, operand_low, operand_high, branch_flag, is_noop, next_is_noop, write_lookup_output_to_rd, virtual_instruction] =
        sums.as_slice()
    else {
        return Err(MetalError::ProductSequenceStorageLength {
            expected: 11,
            got: sums.len(),
        });
    };
    Ok(Stage2OpeningValues {
        lookup_output,
        left_lookup_operand,
        right_lookup_operand: operand_low + operand_high * AkitaField::from_u128(1 << 64),
        left_instruction_input,
        right_instruction_input,
        is_noop,
        write_lookup_output_to_rd,
        branch_flag,
        next_is_noop,
        virtual_instruction,
    })
}

pub(super) fn begin_opening_blocks(
    context: &SolinasMetal,
    columns: &Stage2Columns,
    bound_point: &[AkitaField],
) -> Result<Option<Stage2OpeningBlocks>, MetalError> {
    let low_bits = (columns.cycles().ilog2() as usize).div_ceil(2);
    let Some(start) = bound_point.len().checked_sub(low_bits) else {
        return Ok(None);
    };
    let _span = tracing::info_span!("MetalStage2Columns::begin_opening_blocks").entered();
    let weights = EqPolynomial::<AkitaField>::evals(&bound_point[start..], None);
    context
        .begin_stage2_opening_blocks(columns, &weights, FLAG_BITS)
        .map(Some)
}

#[cfg(not(feature = "field-inline"))]
fn uniskip_sums(
    context: &SolinasMetal,
    columns: &Stage2Columns,
    tau_low: &[AkitaField],
) -> Result<ProductUniskipSums<AkitaField>, MetalError> {
    let _span = tracing::info_span!("MetalStage2Columns::uniskip_sums").entered();
    let (high, low) = tau_low.split_at(tau_low.len() / 2);
    let sums = context.stage2_uniskip_sums(
        columns,
        &EqPolynomial::<AkitaField>::evals(high, None),
        &EqPolynomial::<AkitaField>::evals(low, None),
    )?;
    if sums.len() != STAGE2_UNISKIP_SUM_LANES {
        return Err(MetalError::ProductSequenceStorageLength {
            expected: STAGE2_UNISKIP_SUM_LANES,
            got: sums.len(),
        });
    }
    let scale = AkitaField::from_u128(1 << 64);
    Ok(ProductUniskipSums {
        left_input_right_input: sums[3] + sums[4] * scale,
        lookup_output_right_input: sums[5] + sums[6] * scale,
        right_input: sums[2],
        groups: {
            let all = [AkitaField::one(), sums[0], sums[1]];
            let lanes = |base: usize| [sums[base], sums[base + 1], sums[base + 2]];
            let (branch, up, down, branch_up, branch_down) =
                (lanes(7), lanes(10), lanes(13), lanes(16), lanes(19));
            let term = |i: usize, group: usize| match group {
                0 => down[i] - branch_down[i],
                1 => all[i] - branch[i] - up[i] - down[i] + branch_up[i] + branch_down[i],
                2 => up[i] - branch_up[i],
                3 => branch_down[i],
                4 => branch[i] - branch_up[i] - branch_down[i],
                _ => branch_up[i],
            };
            std::array::from_fn(|group| (term(0, group), term(1, group), term(2, group)))
        },
    })
}

struct MetalProductUniskip {
    later_stages: LaterStagesHeadStart,
    context: Arc<SolinasMetal>,
    product: ProductRemainderMetalConfig,
    claim_reduction: InstructionClaimReductionMetalConfig,
}

struct ColumnWriter {
    rows: *mut Stage2ColumnRow,
    cycles: usize,
    prefix_cycles: AtomicUsize,
    overflow: AtomicBool,
}

// SAFETY: `rows` is written only by `ProductRowObserver::{row, suffix}`, whose
// `# Safety` contracts (upheld by `extension_t1_values`, and one pass per writer
// by `MetalProductUniskip::prepare`) keep the writes disjoint; the other fields
// are atomics.
unsafe impl Sync for ColumnWriter {}

impl ColumnWriter {
    fn pack(&self, row: &SpartanProductRow) -> Stage2ColumnRow {
        let right_input = row.right_instruction_input.0;
        let magnitude = u64::try_from(right_input.unsigned_abs()).unwrap_or_else(|_| {
            self.overflow.store(true, Ordering::Relaxed);
            0
        });
        let right_operand = row.right_lookup_operand.0;
        let (left_input, left_operand) = (row.left_instruction_input.0, row.left_lookup_operand.0);
        if left_operand != 0 && left_operand != left_input {
            self.overflow.store(true, Ordering::Relaxed);
        }
        let (write_lookup_output, virtual_instruction) = FLAG_BITS;
        let mut flags = match row.noop_step() {
            1 => STAGE2_NOOP_STEP_UP,
            -1 => STAGE2_NOOP_STEP_DOWN,
            _ => 0,
        };
        for (set, flag) in [
            (left_operand != 0, STAGE2_LEFT_OPERAND_IS_INPUT),
            (right_input < 0, STAGE2_RIGHT_INPUT_NEGATIVE),
            (row.branch_flag.0, STAGE2_BRANCH),
            (row.is_noop.0, STAGE2_IS_NOOP),
            (row.next_is_noop.0, STAGE2_NEXT_IS_NOOP),
            (row.write_lookup_output_to_rd.0, 1 << write_lookup_output),
            (row.virtual_instruction.0, 1 << virtual_instruction),
        ] {
            if set {
                flags |= flag;
            }
        }
        [
            left_input,
            row.lookup_output.0,
            magnitude,
            right_operand as u64,
            (right_operand >> 64) as u64,
            flags,
        ]
    }
}

impl ProductRowObserver for ColumnWriter {
    unsafe fn row(&self, cycle: usize, row: &SpartanProductRow) {
        if cycle < self.cycles {
            // SAFETY: in bounds, and the caller's contract gives this cycle no
            // other write.
            unsafe { self.rows.add(cycle).write(self.pack(row)) };
        }
    }

    unsafe fn suffix(&self, start: usize, row: &SpartanProductRow) {
        let start = start.min(self.cycles);
        self.prefix_cycles.store(start, Ordering::Relaxed);
        let packed = self.pack(row);
        // SAFETY: in bounds, and the caller's contract puts every `row` write
        // below `start` and finished.
        let suffix =
            unsafe { std::slice::from_raw_parts_mut(self.rows.add(start), self.cycles - start) };
        suffix.par_iter_mut().for_each(|slot| *slot = packed);
    }
}

impl UniskipKernel<AkitaField, ProductRemainder<AkitaField>, ProductUniskipUpstream<AkitaField>>
    for MetalProductUniskip
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau_low: &[AkitaField],
        witness: &dyn JoltWitnessPlane<AkitaField>,
    ) -> Result<(), KernelError<AkitaField>> {
        self.later_stages.start(session, witness);
        let start_stage3_early = |session: &mut ProofSession| {
            if !super::spartan_shift::start_gpu_early_folds(
                &self.context,
                session,
                witness,
                tau_low,
            ) {
                super::spartan_shift::start_early_folds(session, witness, tau_low);
                super::registers_claim_reduction::start_early_folds(session, witness, tau_low);
            }
        };
        let cycles = 1usize << log_t;
        #[cfg(not(feature = "field-inline"))]
        if let Some(columns) = shared(session) {
            match uniskip_sums(&self.context, &columns, tau_low) {
                Ok(sums) => {
                    start_stage3_early(session);
                    let _span = tracing::info_span!("SpartanProductUniskip::prepare").entered();
                    return OptimizedProductUniskip::prepare_from_sums(
                        session, log_t, tau_low, witness, &sums,
                    );
                }
                Err(error) if is_product_capacity_refusal(&error) => {
                    start_stage3_early(session);
                    return OptimizedProductUniskip.prepare(session, log_t, tau_low, witness);
                }
                Err(error) => return Err(device_error(error)),
            }
        }
        start_stage3_early(session);
        let pending = session
            .take::<PendingStage2Columns>()
            .map(|columns| columns.0)
            .filter(|columns| columns.cycles() == cycles);
        if !self.product.admits(cycles) || !self.claim_reduction.admits(cycles) {
            return OptimizedProductUniskip.prepare(session, log_t, tau_low, witness);
        }
        let columns = match pending {
            Some(columns) => Ok(columns),
            None => self.context.prefault_columns(cycles),
        };
        let mut columns = match columns {
            Ok(columns) => columns,
            Err(error) if is_product_capacity_refusal(&error) => {
                return OptimizedProductUniskip.prepare(session, log_t, tau_low, witness);
            }
            Err(error) => return Err(device_error(error)),
        };
        let rows = match columns.rows_mut() {
            Ok(rows) => rows.as_mut_ptr(),
            Err(error) if is_product_capacity_refusal(&error) => {
                return OptimizedProductUniskip.prepare(session, log_t, tau_low, witness);
            }
            Err(error) => return Err(device_error(error)),
        };
        let writer = ColumnWriter {
            rows,
            cycles,
            prefix_cycles: AtomicUsize::new(cycles),
            overflow: AtomicBool::new(false),
        };
        // SAFETY: `writer` is a local passed to this one pass.
        unsafe {
            OptimizedProductUniskip::prepare_observed(session, log_t, tau_low, witness, &writer)
        }?;
        if !writer.overflow.into_inner() {
            columns.set_prefix_cycles(writer.prefix_cycles.into_inner());
            share(session, Arc::new(columns));
        }
        Ok(())
    }

    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        late_tau: &[AkitaField],
        upstream: &ProductUniskipUpstream<AkitaField>,
    ) -> Result<UnivariatePoly<AkitaField>, KernelError<AkitaField>> {
        OptimizedProductUniskip.first_round_poly(session, late_tau, upstream)
    }
}

#[cfg(all(test, not(feature = "field-inline")))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod error_propagation_tests {
    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;
    use crate::metal::MetalConfig;
    use crate::optimized::testing::{ram_fixture, FixtureShape};

    #[test]
    fn uniskip_prepare_and_opening_values_propagate_command_failure() {
        let metal = MetalBackend::new(MetalConfig::default()).unwrap();
        let (log_t, cycles) = (10usize, 1usize << 10);
        let witness = ram_fixture(FixtureShape { log_t, ram_k: 4 }, Vec::new(), Vec::new());
        let tau_low: Vec<AkitaField> = (0..log_t as u64)
            .map(|i| AkitaField::from_u64(3 + i))
            .collect();
        let uniskip = MetalProductUniskip {
            later_stages: LaterStagesHeadStart::new(&metal),
            context: Arc::clone(&metal.context),
            product: ProductRemainderMetalConfig {
                trace_cutoff_elements: cycles,
                cutoff_elements: cycles / 4,
                ..ProductRemainderMetalConfig::default()
            },
            claim_reduction: InstructionClaimReductionMetalConfig {
                trace_cutoff_elements: cycles,
                cutoff_elements: cycles / 4,
                ..InstructionClaimReductionMetalConfig::default()
            },
        };
        {
            let _fail = FailNextCommitGuard::fail_at(&metal.context, 1);
            assert!(matches!(
                uniskip.prepare(&mut ProofSession::default(), log_t, &tau_low, &witness),
                Err(KernelError::Device { source }) if source.is::<MetalError>()
            ));
        }

        let mut columns = metal.context.prefault_columns(cycles).unwrap();
        let _ = columns.rows_mut().unwrap();
        assert!(
            begin_opening_blocks(&metal.context, &columns, &tau_low[..2])
                .unwrap()
                .is_none()
        );
        let _fail = FailNextCommitGuard::fail_at(&metal.context, 1);
        let blocks = begin_opening_blocks(&metal.context, &columns, &tau_low)
            .unwrap()
            .unwrap();
        assert!(matches!(
            opening_values(&metal.context, &columns, &tau_low, Some(blocks)),
            Err(MetalError::CommandFailed(_))
        ));
    }
}

#[cfg(all(test, feature = "field-inline"))]
mod tests {
    use super::{column_source, dense_table_elements, SPARTAN_COLUMNS_SUPPORTED};

    #[test]
    fn field_inline_disables_stage2_columns_and_sizes_dense_tables() {
        assert!(!SPARTAN_COLUMNS_SUPPORTED);
        assert!(!column_source());
        assert_eq!(dense_table_elements(1 << 20), 1 << 20);
    }
}
