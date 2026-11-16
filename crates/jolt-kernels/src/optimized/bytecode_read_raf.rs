//! Optimized bytecode read+RAF kernels: the stage-6a address phase and the
//! stage-6b cycle phase, byte-parity twins of the reference kernels in
//! [`crate::reference::bytecode_read_raf`].
//!
//! Carries forward three optimizations from the former bytecode read/RAF prover:
//!
//! - **Split-eq two-table pushforwards** (address phase): the per-stage
//!   `F_s(k) = Σ_{j: pc(j)=k} eq(r_cycle_s, j)` tables are accumulated as
//!   `Σ_{j_hi} E_hi_s[j_hi] · (Σ_{j_lo: pc=k} E_lo_s[j_lo])` — the inner sums
//!   are additions only and the base stages share one trace walk, so the eq
//!   tables cost `O(√T)` each instead of `O(T)` and the `O(T)` walk pays one
//!   PC lookup per cycle for all stages. In the Akita protocol, four more
//!   pushforwards use the same walk with the fused-increment row weight
//!   (legacy `BytecodeReadRafAddressSumcheckProver::initialize`).
//! - **Sparse one-hot RA** (cycle phase): the committed `BytecodeRa(i)`
//!   factors are materialized as `ra_i(j) = eq(chunk_i)[chunk_i(pc_j)]` from
//!   per-cycle mapped PCs (cold cycles are zero), never as `K x T` one-hot
//!   grids — the legacy `RaPolynomial` trick, `O(T)` per chunk
//!   (legacy `BytecodeReadRafCycleSumcheckProver::initialize`, the 1.13s
//!   member of legacy stage 6b at `2^23`).
//! - **Linear-leaf fusion** (cycle phase): the five `StageCycleEq · Val`
//!   pairs, both RAF terms (`int(r_address)`-scaled stage-1/3 eqs), and the
//!   entry selector all enter the summand linearly, so they collapse into ONE
//!   combined coefficient table `C(j)`; the summand becomes
//!   `Π_i ra_i(j) · C(j)` — `d+2` bound tables instead of the reference's
//!   `13`, with field-identical round messages (multilinear extension is
//!   linear in the table argument). The RAF weights fold as the legacy
//!   `raf_int_weight` does: stage 1 carries `γ⁵·int_r`, stage 3 `γ⁶·int_r`.
//! - **Lazy packed fused increment** (cycle phase, Akita): the extra stages
//!   remain `Π_i ra_i · FusedInc · C_fused`, preserving the relation's extra
//!   degree. `FusedInc` binds from shared sign-magnitude rows for three
//!   rounds and materializes at `T / 16` instead of allocating a dense field
//!   column at prepare.
//! - **Eval-at-1 recovery** and **rayon walks**, both phases (see the module
//!   docs on [`crate::optimized`]).
//!
//! Both phases read the stage-5 `InstructionCycleRow` carry their Booleanity
//! and RA-virtualization peers already retain, so neither protocol pays for a
//! second per-cycle PC cache. Both phases read the same total `BytecodePc`
//! column: the pushforward slot and the committed one-hot hot index are the
//! same value on every row.

#[cfg(feature = "metal")]
pub(crate) mod metal;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::bytecode::{
    self, read_raf_stage_values, BytecodeReadRafStageValueInputs,
};
use jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::NUM_BYTECODE_VAL_STAGES;
use jolt_claims::protocols::jolt::geometry::dimensions::{
    committed_address_chunks, REGISTER_ADDRESS_BITS,
};
use jolt_claims::protocols::jolt::JoltOpeningId;
use jolt_claims::OutputClaims;
use jolt_field::{Accumulator, JoltField};
#[cfg(feature = "akita")]
use jolt_poly::bind_prefix_in_place;
use jolt_poly::{
    EqPolynomial, IdentityPolynomial, MultilinearEvaluation, Polynomial, UnivariatePoly,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckInputClaims, SumcheckOutputClaims,
};
use jolt_verifier::stages::stage6a::bytecode_read_raf::{
    BytecodeReadRafAddressPhase, BytecodeReadRafAddressPhaseOutputClaims,
};
use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
use jolt_witness::witnesses::RaChunkSelector;
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::eq_prefix::EqPrefix;
use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa};
use super::support::{
    bind_all, eq_table, gamma_powers, map_reduce_chunks, merge_evals, pair, par_sum_pair_groups,
    par_sum_pair_groups_reusing, repeat_hash, repeats_often, round_poly_from_skipped_evals,
    RepeatCache, RoundProgress,
};
use crate::constant_suffix::ConstantSuffix;
#[cfg(feature = "metal")]
use crate::instruction_rows::BytecodePcBound;
use crate::instruction_rows::InstructionCycleRow;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

fn finish_pushforwards<F: JoltField, R>(
    base_cycle_points: &[Vec<F>],
    weighted_cycle_points: &[Vec<F>],
    prefix_len: usize,
    tail: &R,
    pc: &impl Fn(&R) -> usize,
    row_weight: &impl Fn(&R) -> F,
    mut outputs: Vec<Vec<F>>,
) -> Vec<Vec<F>> {
    let address = pc(tail);
    for (stage, point) in base_cycle_points
        .iter()
        .chain(weighted_cycle_points)
        .enumerate()
    {
        let weight = if stage < base_cycle_points.len() {
            F::one()
        } else {
            row_weight(tail)
        };
        outputs[stage][address] += EqPolynomial::suffix_sum(point, prefix_len) * weight;
    }
    outputs
}

fn stage_pushforwards<F: JoltField, R: Sync>(
    base_cycle_points: &[Vec<F>],
    weighted_cycle_points: &[Vec<F>],
    rows: &[R],
    addresses: usize,
    pc: impl Fn(&R) -> usize + Sync,
    row_weight: impl Fn(&R) -> F + Sync,
) -> Vec<Vec<F>> {
    let Some(first_stage) = base_cycle_points
        .first()
        .or_else(|| weighted_cycle_points.first())
    else {
        return Vec::new();
    };
    let log_t = first_stage.len();
    let base_stages = base_cycle_points.len();
    let num_stages = base_stages + weighted_cycle_points.len();
    // The caller retains an explicit prefix and one representative tail row.
    let prefix_len = rows.len() - 1;
    let tail = &rows[prefix_len];
    let finish = |outputs| {
        finish_pushforwards(
            base_cycle_points,
            weighted_cycle_points,
            prefix_len,
            tail,
            &pc,
            &row_weight,
            outputs,
        )
    };
    let lo_bits = log_t / 2;
    let hi_bits = log_t - lo_bits;
    let in_len = 1usize << lo_bits;

    // Big-endian points split as eq(r, j) = eq(r[..hi], j_hi) · eq(r[hi..], j_lo)
    // with j = (j_hi << lo_bits) | j_lo.
    let e_hi = base_cycle_points
        .iter()
        .chain(weighted_cycle_points)
        .map(|point| eq_table(&point[..hi_bits]))
        .collect::<Vec<_>>();
    let e_lo = base_cycle_points
        .iter()
        .chain(weighted_cycle_points)
        .map(|point| eq_table(&point[hi_bits..]))
        .collect::<Vec<_>>();

    // Routing and every worker accumulator are bounded independently of the bytecode
    // domain. Splitting a high-eq block is valid: its multiplier distributes over
    // the low-eq sums from each batch and fragment.
    const TILE_ADDRESSES: usize = 1024;
    const BATCH_ROWS: usize = 1 << 18;
    const FRAGMENT_ROWS: usize = 4096;

    // Small domains avoid routing overhead. Their direct accumulators share a
    // fixed per-call budget, so adding Rayon workers cannot multiply scratch
    // without bound even when the whole domain fits in one direct tile.
    const DIRECT_ADDRESSES: usize = 1 << 16;
    const SCRATCH_BYTES: usize = 256 << 20;
    let scratch_per_job = num_stages
        .saturating_mul(addresses)
        .saturating_mul(std::mem::size_of::<F>())
        .saturating_mul(2)
        .saturating_add(addresses)
        .saturating_add(addresses.min(in_len) * std::mem::size_of::<usize>())
        .saturating_add(
            num_stages
                .saturating_mul(2)
                .saturating_mul(std::mem::size_of::<Vec<F>>()),
        );
    if addresses <= DIRECT_ADDRESSES && scratch_per_job <= SCRATCH_BYTES {
        struct Tile<F> {
            partial: Vec<Vec<F>>,
            inner: Vec<Vec<F>>,
            seen: Vec<bool>,
            touched: Vec<usize>,
        }
        let tile = || Tile {
            partial: (0..num_stages)
                .map(|_| vec![F::zero(); addresses])
                .collect(),
            inner: (0..num_stages)
                .map(|_| vec![F::zero(); addresses])
                .collect(),
            seen: vec![false; addresses],
            touched: Vec::with_capacity(addresses.min(in_len)),
        };
        let accumulate = |mut tile: Tile<F>, hi: usize| {
            for address in tile.touched.drain(..) {
                for inner in &mut tile.inner {
                    inner[address] = F::zero();
                }
                tile.seen[address] = false;
            }
            for lo in 0..in_len.min(prefix_len - hi * in_len) {
                let row = &rows[hi * in_len + lo];
                let address = pc(row);
                if !tile.seen[address] {
                    tile.seen[address] = true;
                    tile.touched.push(address);
                }
                let (base, weighted) = tile.inner.split_at_mut(base_stages);
                for (inner, eq) in base.iter_mut().zip(&e_lo[..base_stages]) {
                    inner[address] += eq[lo];
                }
                if !weighted.is_empty() {
                    let weight = row_weight(row);
                    for (inner, eq) in weighted.iter_mut().zip(&e_lo[base_stages..]) {
                        inner[address] += eq[lo] * weight;
                    }
                }
            }
            for &address in &tile.touched {
                for ((partial, inner), eq) in tile.partial.iter_mut().zip(&tile.inner).zip(&e_hi) {
                    partial[address] += inner[address] * eq[hi];
                }
            }
            tile
        };
        #[cfg(feature = "parallel")]
        {
            let merge = |mut left: Vec<Vec<F>>, right: Vec<Vec<F>>| {
                for (left, right) in left.iter_mut().zip(right) {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                }
                left
            };
            let out_len = prefix_len.div_ceil(in_len);
            let jobs = rayon::current_num_threads()
                .min(out_len.max(1))
                .min(SCRATCH_BYTES / scratch_per_job);
            let chunk = out_len.div_ceil(jobs).max(1);
            return finish(
                (0..out_len)
                    .into_par_iter()
                    .step_by(chunk)
                    .map(|start| {
                        (start..(start + chunk).min(out_len))
                            .fold(tile(), accumulate)
                            .partial
                    })
                    .reduce_with(merge)
                    .unwrap_or_else(|| tile().partial),
            );
        }
        #[cfg(not(feature = "parallel"))]
        return finish(
            (0..prefix_len.div_ceil(in_len))
                .fold(tile(), accumulate)
                .partial,
        );
    }

    struct RoutedRow<F> {
        cycle: usize,
        address: usize,
        weight: F,
    }

    let mut outputs = (0..num_stages)
        .map(|_| vec![F::zero(); addresses])
        .collect::<Vec<_>>();
    for (batch_index, batch) in rows[..prefix_len].chunks(BATCH_ROWS).enumerate() {
        let mut tiles: HashMap<usize, Vec<RoutedRow<F>>> = HashMap::new();
        for (index, row) in batch.iter().enumerate() {
            let address = pc(row);
            tiles
                .entry(address / TILE_ADDRESSES)
                .or_default()
                .push(RoutedRow {
                    cycle: batch_index * BATCH_ROWS + index,
                    address: address % TILE_ADDRESSES,
                    weight: if weighted_cycle_points.is_empty() {
                        F::zero()
                    } else {
                        row_weight(row)
                    },
                });
        }
        let mut tiles = tiles.into_iter().collect::<Vec<_>>();
        tiles.sort_unstable_by_key(|(tile, _)| *tile);

        let accumulate_stage = |(stage, output): (usize, &mut Vec<F>)| {
            let mut remaining = output.as_mut_slice();
            let mut next_address = 0;
            let mut jobs = Vec::with_capacity(tiles.len());
            for (tile, entries) in &tiles {
                let start = tile * TILE_ADDRESSES;
                let width = TILE_ADDRESSES.min(addresses - start);
                let (_, tail) = remaining.split_at_mut(start - next_address);
                let (target, tail) = tail.split_at_mut(width);
                remaining = tail;
                next_address = start + width;
                jobs.push((target, entries.as_slice()));
            }
            let accumulate_tile = |(target, entries): (&mut [F], &[RoutedRow<F>])| {
                let width = target.len();
                struct TileAccumulator<F> {
                    partial: Vec<F>,
                    inner: Vec<F>,
                    seen: Vec<bool>,
                    touched: Vec<usize>,
                }
                let accumulator = || TileAccumulator {
                    partial: vec![F::zero(); width],
                    inner: vec![F::zero(); width],
                    seen: vec![false; width],
                    touched: Vec::with_capacity(width.min(entries.len())),
                };
                impl<F: JoltField> TileAccumulator<F> {
                    fn flush(&mut self, high_eq: F) {
                        for address in self.touched.drain(..) {
                            self.partial[address] += high_eq * self.inner[address];
                            self.inner[address] = F::zero();
                            self.seen[address] = false;
                        }
                    }
                }
                let fragment = |mut scratch: TileAccumulator<F>, entries: &[RoutedRow<F>]| {
                    let mut current_hi = entries[0].cycle / in_len;
                    for row in entries {
                        let hi = row.cycle / in_len;
                        if hi != current_hi {
                            scratch.flush(e_hi[stage][current_hi]);
                            current_hi = hi;
                        }
                        if !scratch.seen[row.address] {
                            scratch.seen[row.address] = true;
                            scratch.touched.push(row.address);
                        }
                        let value = e_lo[stage][row.cycle % in_len];
                        scratch.inner[row.address] += if stage < base_stages {
                            value
                        } else {
                            value * row.weight
                        };
                    }
                    scratch.flush(e_hi[stage][current_hi]);
                    scratch
                };
                #[cfg(feature = "parallel")]
                let merge = |mut left: Vec<F>, right: Vec<F>| {
                    for (left, right) in left.iter_mut().zip(right) {
                        *left += right;
                    }
                    left
                };
                #[cfg(feature = "parallel")]
                let partial = entries
                    .par_chunks(FRAGMENT_ROWS)
                    .fold(accumulator, fragment)
                    .map(|scratch| scratch.partial)
                    .reduce_with(merge);
                #[cfg(not(feature = "parallel"))]
                let partial = Some(
                    entries
                        .chunks(FRAGMENT_ROWS)
                        .fold(accumulator(), fragment)
                        .partial,
                );
                if let Some(partial) = partial {
                    for (output, value) in target.iter_mut().zip(partial) {
                        *output += value;
                    }
                }
            };
            #[cfg(feature = "parallel")]
            jobs.into_par_iter().for_each(accumulate_tile);
            #[cfg(not(feature = "parallel"))]
            jobs.into_iter().for_each(accumulate_tile);
        };
        #[cfg(feature = "parallel")]
        outputs
            .par_iter_mut()
            .enumerate()
            .for_each(accumulate_stage);
        #[cfg(not(feature = "parallel"))]
        outputs.iter_mut().enumerate().for_each(accumulate_stage);
    }
    finish(outputs)
}

/// Stage-6a address phase: `PrepareKernel` front of the optimized kernel.
pub struct OptimizedBytecodeReadRafAddress;

impl<F: JoltField> PrepareKernel<F, BytecodeReadRafAddressPhase<F>>
    for OptimizedBytecodeReadRafAddress
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafAddressPhase<F>>>, KernelError<F>>
    {
        Self::prepare_with_pushforwards(
            session,
            witness,
            inputs,
            |_, rows, base, weighted, addresses| {
                #[cfg(feature = "akita")]
                let weight = InstructionCycleRow::fused_inc::<F>;
                #[cfg(not(feature = "akita"))]
                let weight = |_: &InstructionCycleRow| F::one();
                Ok(stage_pushforwards(
                    base,
                    weighted,
                    rows.representatives(),
                    addresses,
                    InstructionCycleRow::bytecode_pc,
                    weight,
                ))
            },
        )
    }
}

impl OptimizedBytecodeReadRafAddress {
    /// Share relation construction while selecting only the trace pushforward executor.
    fn prepare_with_pushforwards<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafAddressPhase<F>>,
        pushforwards: impl FnOnce(
            &mut ProofSession,
            &Arc<ConstantSuffix<InstructionCycleRow>>,
            &[Vec<F>],
            &[Vec<F>],
            usize,
        ) -> Result<Vec<Vec<F>>, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafAddressPhase<F>>>, KernelError<F>>
    {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let addresses = 1usize << dimensions.log_k();
        let cycles = 1usize << dimensions.log_t();

        let program = witness.program_preprocessing();
        if program.bytecode.bytecode.len() != addresses {
            return Err(KernelError::TableSizeMismatch {
                table: "bytecode stage values".to_owned(),
                expected: addresses,
                got: program.bytecode.bytecode.len(),
            });
        }
        let stage_gammas = inputs.challenges.stage_gamma_powers();
        let bytecode_rows = &program.bytecode.bytecode;
        let stage_values = read_raf_stage_values(BytecodeReadRafStageValueInputs {
            bytecode: bytecode_rows,
            register_read_write_point: &relation.register_read_write_point()
                [..REGISTER_ADDRESS_BITS],
            register_val_evaluation_point: &relation.register_val_evaluation_point()
                [..REGISTER_ADDRESS_BITS],
            stage1_gammas: &stage_gammas[0],
            stage2_gammas: &stage_gammas[1],
            stage3_gammas: &stage_gammas[2],
            stage4_gammas: &stage_gammas[3],
            stage5_gammas: &stage_gammas[4],
        });

        let stage_cycle_points = relation.stage_cycle_points();
        let fused_cycle_points = relation.fused_inc_cycle_points();
        for point in stage_cycle_points.iter().chain(fused_cycle_points) {
            if point.len() != dimensions.log_t() {
                return Err(KernelError::InvariantViolation {
                    reason: "bytecode stage cycle point has the wrong variable count",
                });
            }
        }
        let rows = InstructionCycleRow::shared_for_next_consumer(session, witness, cycles)?;
        let push_pc = InstructionCycleRow::bytecode_pc;
        let entry_bytecode_index = relation.entry_bytecode_index();
        // Rows collected beside the commitment carry their bound; other rows
        // are walked here.
        #[cfg(feature = "metal")]
        let known_max_pc = session
            .state::<BytecodePcBound>()
            .and_then(|bound| bound.over(&rows));
        #[cfg(feature = "metal")]
        let max_pc = known_max_pc
            .unwrap_or_else(|| InstructionCycleRow::max_bytecode_pc(rows.representatives()));
        #[cfg(not(feature = "metal"))]
        let max_pc = InstructionCycleRow::max_bytecode_pc(rows.representatives());
        if entry_bytecode_index >= addresses || max_pc >= addresses {
            return Err(KernelError::InvariantViolation {
                reason: "bytecode index outside the padded bytecode domain",
            });
        }

        let base_stages = stage_cycle_points.len();
        let num_stages = base_stages + fused_cycle_points.len();
        let gamma_powers = gamma_powers(inputs.challenges.gamma, num_stages + 3);

        // The field-inline extension's fold geometry: the field-register row values under
        // the extended per-stage gamma powers, each leg over its own cycle binding (see
        // the reference kernel's `FieldInlineAddressLegs`).
        #[cfg(feature = "field-inline")]
        let (field_inline_values, field_read_write_cycle, field_val_evaluation_cycle) = {
            use jolt_claims::protocols::field_inline::geometry::bytecode as field_inline_bytecode;
            use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;

            let geometry = relation.field_inline_geometry()?;
            if geometry.read_write_point.len() != FIELD_REGISTERS_LOG_K + dimensions.log_t()
                || geometry.val_evaluation_point.len() != FIELD_REGISTERS_LOG_K + dimensions.log_t()
            {
                return Err(KernelError::InvariantViolation {
                    reason: "field-inline opening point has the wrong variable count",
                });
            }
            let (read_write_address, read_write_cycle) =
                geometry.read_write_point.split_at(FIELD_REGISTERS_LOG_K);
            let (val_evaluation_address, val_evaluation_cycle) = geometry
                .val_evaluation_point
                .split_at(FIELD_REGISTERS_LOG_K);
            let gammas =
                jolt_verifier::stages::field_inline_bytecode::field_inline_stage_gamma_powers(
                    inputs.challenges,
                );
            let field_rows = field_inline_bytecode::read_raf_stage_values(
                field_inline_bytecode::FieldInlineBytecodeReadRafStageValueInputs {
                    bytecode: &program.bytecode.bytecode,
                    field_register_read_write_point: read_write_address,
                    field_register_val_evaluation_point: val_evaluation_address,
                    stage4_gammas: &gammas.stage4,
                    stage5_gammas: &gammas.stage5,
                },
            );
            let column =
                |s: usize| Polynomial::new(field_rows.iter().map(|row| row[s]).collect::<Vec<F>>());
            (
                [column(3), column(4)],
                read_write_cycle.to_vec(),
                val_evaluation_cycle.to_vec(),
            )
        };

        #[cfg(feature = "field-inline")]
        let active_legs = field_inline_values
            .into_iter()
            .zip([field_read_write_cycle, field_val_evaluation_cycle])
            .zip([gamma_powers[3], gamma_powers[4]])
            .filter_map(|((values, point), weight)| {
                values
                    .evals()
                    .iter()
                    .any(|value| !value.is_zero())
                    .then_some((values, point, weight))
            })
            .collect::<Vec<_>>();
        #[cfg(feature = "field-inline")]
        let composed_points: Vec<Vec<F>> = stage_cycle_points
            .iter()
            .cloned()
            .chain(active_legs.iter().map(|(_, point, _)| point.clone()))
            .collect();
        #[cfg(feature = "field-inline")]
        let walk_points: &[Vec<F>] = &composed_points;
        #[cfg(not(feature = "field-inline"))]
        let walk_points: &[Vec<F>] = stage_cycle_points;
        #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
        let mut pushforwards =
            pushforwards(session, &rows, walk_points, fused_cycle_points, addresses)?;
        #[cfg(feature = "field-inline")]
        let field_inline = FieldInlineAddressLegs {
            legs: pushforwards
                .drain(base_stages..base_stages + active_legs.len())
                .zip(active_legs)
                .map(|(pushforward, (values, _, weight))| FieldInlineAddressLeg {
                    weight,
                    pushforward: Polynomial::new(pushforward),
                    values,
                })
                .collect(),
        };
        let pushforwards = pushforwards
            .into_iter()
            .map(Polynomial::new)
            .collect::<Vec<_>>();
        let values = (0..NUM_BYTECODE_VAL_STAGES)
            .map(|stage| Polynomial::new(stage_values.iter().map(|row| row[stage]).collect()))
            .collect::<Vec<_>>();
        let mut stage_values = (0..base_stages).map(StageVal::Table).collect::<Vec<_>>();
        if !fused_cycle_points.is_empty() {
            if fused_cycle_points.len() != bytecode::LATTICE_FUSED_INC_STAGES
                || NUM_BYTECODE_VAL_STAGES != base_stages + 1
            {
                return Err(KernelError::InvariantViolation {
                    reason: "packed bytecode read-raf stage shape is inconsistent",
                });
            }
            stage_values.extend([
                StageVal::Table(base_stages),
                StageVal::Table(base_stages),
                StageVal::Complement(base_stages),
                StageVal::Complement(base_stages),
            ]);
        }
        let mut raf_weights = vec![F::zero(); num_stages];
        raf_weights[0] = gamma_powers[num_stages];
        raf_weights[2] = gamma_powers[num_stages - 1];
        let int_table = Polynomial::new((0..addresses).map(|k| F::from_u64(k as u64)).collect());
        let one_hot = |index: usize| {
            let mut table = vec![F::zero(); addresses];
            table[index] = F::one();
            Polynomial::new(table)
        };

        Ok(Box::new(AddressKernel {
            progress: RoundProgress::new(relation.rounds()),
            committed_program: relation.committed_program(),
            stage_weights: gamma_powers[..num_stages].to_vec(),
            entry_weight: gamma_powers[num_stages + 2],
            raf_weights,
            pushforwards,
            values,
            stage_values,
            int_table,
            entry_trace: one_hot(push_pc(&rows[0])),
            entry_expected: one_hot(entry_bytecode_index),
            #[cfg(feature = "field-inline")]
            field_inline,
        }))
    }
}

/// The two field-register access terms at the stage-4/5 cycle points and γ³/γ⁴
/// weights, sharing the ordinary bytecode address domain.
#[cfg(feature = "field-inline")]
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField")
)]
struct FieldInlineAddressLegs<F: JoltField> {
    legs: Vec<FieldInlineAddressLeg<F>>,
}

#[cfg(feature = "field-inline")]
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField")
)]
struct FieldInlineAddressLeg<F: JoltField> {
    weight: F,
    pushforward: Polynomial<F>,
    values: Polynomial<F>,
}

#[cfg(feature = "field-inline")]
impl<F: JoltField> FieldInlineAddressLegs<F> {
    fn bind(&mut self, challenge: F) {
        for leg in &mut self.legs {
            bind_all([&mut leg.pushforward, &mut leg.values], challenge);
        }
    }

    #[inline]
    fn group_evals(&self, y: usize) -> [F; 2] {
        let mut out = [F::zero(); 2];
        for leg in &self.legs {
            let (f_lo, f_hi) = pair(&leg.pushforward, y);
            let (v_lo, v_hi) = pair(&leg.values, y);
            out[0] += leg.weight * f_lo * v_lo;
            out[1] += leg.weight * (f_hi + f_hi - f_lo) * (v_hi + v_hi - v_lo);
        }
        out
    }

    fn bound_term(&self) -> F {
        self.legs
            .iter()
            .map(|leg| leg.weight * leg.pushforward.evals()[0] * leg.values.evals()[0])
            .sum()
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum StageVal {
    Table(usize),
    Complement(usize),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct AddressKernel<F: JoltField> {
    progress: RoundProgress,
    committed_program: bool,
    stage_weights: Vec<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    entry_weight: F,
    /// Within-stage RAF `Int` weights, divided by the stage batching weight.
    raf_weights: Vec<F>,
    pushforwards: Vec<Polynomial<F>>,
    /// RAW stage-value tables — the RAF identity binds separately so
    /// committed mode can stage the raw bound `Val_s` wire claims.
    values: Vec<Polynomial<F>>,
    stage_values: Vec<StageVal>,
    int_table: Polynomial<F>,
    entry_trace: Polynomial<F>,
    entry_expected: Polynomial<F>,
    #[cfg(feature = "field-inline")]
    field_inline: FieldInlineAddressLegs<F>,
}
impl<F: JoltField> AddressKernel<F> {
    #[inline]
    fn stage_pair(&self, stage: usize, y: usize) -> (F, F) {
        match self.stage_values[stage] {
            StageVal::Table(index) => pair(&self.values[index], y),
            StageVal::Complement(index) => {
                let (lo, hi) = pair(&self.values[index], y);
                (F::one() - lo, F::one() - hi)
            }
        }
    }

    fn bound_stage_value(&self, stage: usize) -> F {
        match self.stage_values[stage] {
            StageVal::Table(index) => self.values[index].evals()[0],
            StageVal::Complement(index) => F::one() - self.values[index].evals()[0],
        }
    }

    fn bind(&mut self, challenge: F) {
        bind_all(
            self.pushforwards
                .iter_mut()
                .chain(self.values.iter_mut())
                .chain([
                    &mut self.int_table,
                    &mut self.entry_trace,
                    &mut self.entry_expected,
                ]),
            challenge,
        );
        #[cfg(feature = "field-inline")]
        self.field_inline.bind(challenge);
        self.progress.advance();
    }

    #[inline]
    fn group_evals(&self, y: usize) -> [F; 2] {
        let (int_lo, int_hi) = pair(&self.int_table, y);
        let int_delta = int_hi - int_lo;
        let int_at_2 = int_hi + int_delta;
        let mut out = [F::zero(); 2];
        for s in 0..self.stage_values.len() {
            let (f_lo, f_hi) = pair(&self.pushforwards[s], y);
            let (v_lo, v_hi) = self.stage_pair(s, y);
            let raf = self.raf_weights[s];
            let val_at_0 = v_lo + raf * int_lo;
            let val_at_2 = (v_hi + v_hi - v_lo) + raf * int_at_2;
            out[0] += self.stage_weights[s] * f_lo * val_at_0;
            out[1] += self.stage_weights[s] * (f_hi + f_hi - f_lo) * val_at_2;
        }
        let (t_lo, t_hi) = pair(&self.entry_trace, y);
        let (e_lo, e_hi) = pair(&self.entry_expected, y);
        out[0] += self.entry_weight * t_lo * e_lo;
        out[1] += self.entry_weight * (t_hi + t_hi - t_lo) * (e_hi + e_hi - e_lo);
        #[cfg(feature = "field-inline")]
        {
            let legs = self.field_inline.group_evals(y);
            out[0] += legs[0];
            out[1] += legs[1];
        }
        out
    }
}

impl<F: JoltField> ProveRounds<F> for AddressKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let half = self.entry_trace.len() / 2;

        let evals = par_sum_pair_groups(half, 2, |acc, y| {
            let group = self.group_evals(y);
            acc[0] += group[0];
            acc[1] += group[1];
        });

        Ok(round_poly_from_skipped_evals(&evals, previous_claim))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for AddressKernel<F> {
    type Relation = BytecodeReadRafAddressPhase<F>;

    #[cfg_attr(
        not(feature = "field-inline"),
        expect(
            clippy::useless_conversion,
            reason = "field-inline selects composed claims and opening ids"
        )
    )]
    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, BytecodeReadRafAddressPhase<F>>, SumcheckKernelError<F>>
    {
        self.progress.require_complete()?;
        let mut intermediate =
            self.entry_weight * self.entry_trace.evals()[0] * self.entry_expected.evals()[0];
        let bound_int = self.int_table.evals()[0];
        for s in 0..self.stage_values.len() {
            intermediate += self.stage_weights[s]
                * self.pushforwards[s].evals()[0]
                * (self.bound_stage_value(s) + self.raf_weights[s] * bound_int);
        }
        #[cfg(feature = "field-inline")]
        {
            intermediate += self.field_inline.bound_term();
        }
        let val_stages = if self.committed_program {
            self.values.iter().map(|table| table.evals()[0]).collect()
        } else {
            Vec::new()
        };
        Ok(BytecodeReadRafAddressPhaseOutputClaims {
            intermediate,
            val_stages,
        }
        .into())
    }
}

/// The packed fused-increment cycle column, bound lazily while the bytecode
/// RA factors still retain their shared compact rows. The fourth bind
/// materializes only the nonconstant prefix divided by 16 and releases this handle.
#[cfg(feature = "akita")]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum LazyFusedInc<F: JoltField> {
    Lazy {
        branch_weights: Vec<F>,
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        prefix_len: usize,
        tail: F,
    },
    Prefix {
        values: Vec<F>,
        tail: F,
    },
}

#[cfg(feature = "akita")]
impl<F: JoltField> LazyFusedInc<F> {
    fn new(rows: Arc<ConstantSuffix<InstructionCycleRow>>, prefix_len: usize) -> Self {
        let tail = rows[rows.len() - 1].fused_inc::<F>();
        Self::Lazy {
            branch_weights: vec![F::one()],
            rows,
            prefix_len,
            tail,
        }
    }

    fn tail_value(&self) -> F {
        match self {
            Self::Lazy { tail, .. } | Self::Prefix { tail, .. } => *tail,
        }
    }

    #[inline]
    fn value(&self, index: usize) -> F {
        match self {
            Self::Lazy {
                branch_weights,
                rows,
                ..
            } => branch_weights
                .iter()
                .enumerate()
                .fold(F::zero(), |acc, (offset, weight)| {
                    acc + *weight * rows[index * branch_weights.len() + offset].fused_inc::<F>()
                }),
            Self::Prefix { values, tail } => values.get(index).copied().unwrap_or(*tail),
        }
    }

    #[inline]
    fn lo_hi(&self, row: usize) -> (F, F) {
        (self.value(2 * row), self.value(2 * row + 1))
    }

    fn bind(&mut self, challenge: F) {
        match self {
            Self::Lazy {
                branch_weights,
                rows,
                prefix_len,
                tail,
            } => {
                let one_minus = F::one() - challenge;
                let mut next = Vec::with_capacity(2 * branch_weights.len());
                next.extend(branch_weights.iter().map(|weight| one_minus * *weight));
                next.extend(branch_weights.iter().map(|weight| challenge * *weight));
                if next.len() < 16 {
                    *branch_weights = next;
                } else {
                    let len = prefix_len.div_ceil(next.len());
                    let evaluate = |index: usize| {
                        next.iter()
                            .enumerate()
                            .fold(F::zero(), |acc, (offset, weight)| {
                                acc + *weight * rows[index * next.len() + offset].fused_inc::<F>()
                            })
                    };
                    #[cfg(feature = "parallel")]
                    let evals = (0..len).into_par_iter().map(evaluate).collect();
                    #[cfg(not(feature = "parallel"))]
                    let evals = (0..len).map(evaluate).collect();
                    *self = Self::Prefix {
                        values: evals,
                        tail: *tail,
                    };
                }
            }
            Self::Prefix { values, tail } => {
                let _ = bind_prefix_in_place(values, challenge, *tail);
            }
        }
    }
}

/// Stage-6b cycle phase: `PrepareKernel` front of the optimized kernel.
pub struct OptimizedBytecodeReadRafCycle;

impl<F: JoltField> PrepareKernel<F, BytecodeReadRafCycle<F>> for OptimizedBytecodeReadRafCycle {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafCycle<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafCycle<F>>>, KernelError<F>>
    {
        Ok(Box::new(
            Self::prepare_recipe(session, witness, inputs)?.into_cpu(),
        ))
    }
}

struct CycleRecipe<F: JoltField> {
    progress: RoundProgress,
    degree: usize,
    ra: LazyFoldedRa<F, BytecodePcChunks>,
    terms: Vec<(Vec<F>, F)>,
    entry: F,
    num_vars: usize,
    prefix_len: usize,
    #[cfg(feature = "akita")]
    fused_inc: LazyFusedInc<F>,
    #[cfg(feature = "akita")]
    fused_terms: Vec<(Vec<F>, F)>,
    output_openings: Vec<JoltOpeningId>,
}

impl<F: JoltField> CycleRecipe<F> {
    fn into_cpu(self) -> CycleKernel<F> {
        let mut combined = EqPrefix::new(self.num_vars, self.prefix_len, self.terms);
        combined.add_to_first(self.entry);
        CycleKernel {
            progress: self.progress,
            degree: self.degree,
            ra: self.ra,
            combined,
            #[cfg(feature = "akita")]
            fused_inc: self.fused_inc,
            #[cfg(feature = "akita")]
            fused_combined: EqPrefix::new(self.num_vars, self.prefix_len, self.fused_terms),
            output_openings: self.output_openings,
        }
    }
}

impl OptimizedBytecodeReadRafCycle {
    fn prepare_recipe<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafCycle<F>>,
    ) -> Result<CycleRecipe<F>, KernelError<F>> {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let r_address = relation.r_address();
        let stage_cycle_points = relation.stage_cycle_points();
        let cycles = 1usize << dimensions.log_t();
        let num_ra = dimensions.num_committed_ra_polys();

        let chunks = committed_address_chunks(r_address, relation.committed_chunk_bits());
        if chunks.len() != num_ra {
            return Err(KernelError::InvariantViolation {
                reason: "bytecode address chunk count disagrees with the committed RA count",
            });
        }
        let rows = InstructionCycleRow::shared(session, witness, cycles)?;
        let prefix_len = rows.prefix_len().max(1);

        // ra_i(j) = eq(chunk_i)[chunk_i(pc_j)] — the address fold of the
        // one-hot grid, served lazily off the sparse per-cycle indices for
        // the first four binds instead of `d × T` dense.
        let chunk_eqs: Vec<Vec<F>> = chunks.iter().map(|chunk| eq_table(chunk)).collect();
        let selectors = (0..num_ra)
            .map(|index| {
                RaChunkSelector::new(index, num_ra, relation.committed_chunk_bits())
                    .map_err(KernelError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(feature = "akita")]
        let fused_inc = LazyFusedInc::new(Arc::clone(&rows), prefix_len);
        let ra = LazyFoldedRa::new(
            chunk_eqs,
            BytecodePcChunks {
                rows,
                prefix_len,
                bytecode_bits: dimensions.log_k(),
                selectors,
            },
        );

        // The combined coefficient table: every non-RA factor of the summand is linear
        // in one cycle table, so   C(j) = Σ_s (γ^s·val_s + raf_s·int_r)·eq_s(j) +
        // γ⁷·entry·[j = 0] with raf_0 = γ⁵·int_r, raf_2 = γ⁶·int_r (SpartanOuterRaf
        // rides the stage-1 cycle point, SpartanShiftRaf the stage-3 one). With
        // field-inline enabled, the stage-4/5 field-register legs ride the
        // field-register read-write / val-evaluation cycle sub-points at γ³/γ⁴ (the
        // reference kernel's composed pre-fold, term for term).
        let stage_values = relation.stage_values_at_r_address()?;
        let num_stages = stage_cycle_points.len();
        let base_stages = bytecode::BYTECODE_STAGE_GAMMA_COUNTS.len();
        let gamma_powers = gamma_powers(inputs.challenges.gamma, num_stages + 3);
        let int_at_r_address = IdentityPolynomial::new(r_address.len()).evaluate(r_address);
        let mut stage_weights = (0..base_stages)
            .map(|stage| gamma_powers[stage] * stage_values[stage])
            .collect::<Vec<_>>();
        stage_weights[0] += gamma_powers[num_stages] * int_at_r_address;
        stage_weights[2] += gamma_powers[num_stages + 1] * int_at_r_address;

        let eq_address: Vec<F> = eq_table(r_address);
        #[cfg(feature = "field-inline")]
        let (field_folds, field_read_write_cycle, field_val_evaluation_cycle) = {
            use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;

            let fold = relation.field_inline_fold()?;
            if fold.read_write_address.len() != FIELD_REGISTERS_LOG_K
                || fold.val_evaluation_address.len() != FIELD_REGISTERS_LOG_K
                || fold.read_write_cycle.len() != dimensions.log_t()
                || fold.val_evaluation_cycle.len() != dimensions.log_t()
            {
                return Err(KernelError::InvariantViolation {
                    reason: "field-inline bytecode fold points have the wrong variable counts",
                });
            }
            let field_folds = relation.field_inline_stage_values_at_r_address()?;
            (
                field_folds,
                fold.read_write_cycle.clone(),
                fold.val_evaluation_cycle.clone(),
            )
        };

        for point in stage_cycle_points {
            if point.len() != dimensions.log_t() {
                return Err(KernelError::InvariantViolation {
                    reason: "bytecode stage cycle point has the wrong variable count",
                });
            }
        }

        #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
        let mut terms: Vec<_> = stage_cycle_points[..base_stages]
            .iter()
            .cloned()
            .zip(stage_weights)
            .collect();
        // The field-inline stage-4/5 legs ride their own cycle sub-points at γ³/γ⁴. A
        // trace without field-inline activity folds both weights to zero (its
        // field-register operands are all absent), so these terms are skipped
        // exactly.
        #[cfg(feature = "field-inline")]
        for (point, weight) in [
            (
                field_read_write_cycle.as_slice(),
                gamma_powers[3] * field_folds[3],
            ),
            (
                field_val_evaluation_cycle.as_slice(),
                gamma_powers[4] * field_folds[4],
            ),
        ] {
            if weight.is_zero() {
                continue;
            }
            terms.push((point.to_vec(), weight));
        }
        let entry_scalar = eq_address[relation.entry_bytecode_index()];
        let entry = gamma_powers[num_stages + 2] * entry_scalar;
        #[cfg(feature = "akita")]
        let fused_terms = {
            let store = stage_values[base_stages];
            (base_stages..num_stages)
                .map(|stage| {
                    let value = if stage < base_stages + 2 {
                        store
                    } else {
                        F::one() - store
                    };
                    (
                        stage_cycle_points[stage].clone(),
                        gamma_powers[stage] * value,
                    )
                })
                .collect()
        };

        let output_openings = bytecode::read_raf_output_openings(dimensions).bytecode_ra;
        if output_openings.len() != num_ra {
            return Err(KernelError::InvariantViolation {
                reason: "bytecode RA output opening count disagrees with the committed RA count",
            });
        }

        Ok(CycleRecipe {
            progress: RoundProgress::new(relation.rounds()),
            degree: relation.degree(),
            ra,
            terms,
            entry,
            num_vars: dimensions.log_t(),
            prefix_len,
            #[cfg(feature = "akita")]
            fused_inc,
            #[cfg(feature = "akita")]
            fused_terms,
            output_openings,
        })
    }
}

/// Lazy-RA index source: chunk `i` of the per-cycle mapped bytecode PC, off
/// the shared stage-5 rows.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct BytecodePcChunks {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    prefix_len: usize,
    /// `log2` of the bytecode table: every PC is below `1 << bytecode_bits`.
    bytecode_bits: usize,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    selectors: Vec<RaChunkSelector>,
}

/// Groups per map-reduce task of the four-factor walk and the short window.
const CYCLE_CHUNK: usize = 4096;

/// A window in which repeated PC groups are detected and merged.
#[derive(Clone, Copy)]
struct CycleGrouping {
    /// Slots of the merge cache, a power of two.
    slots: usize,
    /// Groups in each sampled block.
    sample: usize,
    /// Groups per map-reduce task; repeated groups merge only within one task.
    #[cfg(feature = "parallel")]
    batch: usize,
    /// Fewest groups for which this window is sampled at all.
    min_groups: usize,
    /// The cache slot of a group is its first PC instead of a hash of all of
    /// them.
    by_first_pc: bool,
}

impl CycleGrouping {
    const LONG_SAMPLE: usize = 2048;
    const LONG_BATCH: usize = 16384;
    /// Slots of the first-PC window; a larger bytecode shares them.
    const PC_SLOTS: usize = 1 << 15;
    const PC_SAMPLE: usize = 4096;
    /// Tasks of the first-PC window per pool thread.
    #[cfg(feature = "parallel")]
    const PC_TASKS_PER_THREAD: usize = 4;

    const SHORT: Self = Self {
        slots: 256,
        sample: 64,
        #[cfg(feature = "parallel")]
        batch: CYCLE_CHUNK,
        min_groups: 0,
        by_first_pc: false,
    };
    /// Sampled only when a round fills at least one task. A higher gate keeps
    /// rounds with few tasks off this window, but on SHA-2 those rounds still
    /// win more from merging than they lose to parallelism.
    const LONG: Self = Self {
        slots: 4 * Self::LONG_SAMPLE,
        sample: Self::LONG_SAMPLE,
        #[cfg(feature = "parallel")]
        batch: Self::LONG_BATCH,
        min_groups: Self::LONG_BATCH,
        by_first_pc: false,
    };

    /// One slot per PC and a few long tasks: groups that start at the same PC
    /// and run through the same code merge however far apart they are, where
    /// the hashed windows lose a loop body longer than they hold. A group
    /// that starts like another and then branches away replaces it in the
    /// slot, so only code that alternates at one PC misses.
    ///
    /// A task's cache is drained once, so tasks are long: draining walks
    /// every slot, and a round below `min_groups` would spend its time there
    /// and in the sample.
    fn by_first_pc(bytecode_bits: usize, groups: usize) -> Self {
        let slots = 1usize
            .checked_shl(bytecode_bits as u32)
            .map_or(Self::PC_SLOTS, |slots| slots.min(Self::PC_SLOTS));
        #[cfg(not(feature = "parallel"))]
        let _ = groups;
        Self {
            slots,
            sample: Self::PC_SAMPLE,
            #[cfg(feature = "parallel")]
            batch: groups
                .div_ceil(rayon::current_num_threads() * Self::PC_TASKS_PER_THREAD)
                .max(Self::LONG_BATCH),
            min_groups: 1 << 22,
            by_first_pc: true,
        }
    }
}

impl BytecodePcChunks {
    /// Every column index is a function of this PC alone, so equal PC tuples
    /// select equal RA factors.
    #[inline]
    fn pc(&self, j: usize) -> usize {
        self.rows[j].bytecode_pc()
    }

    #[inline]
    fn group_hash(&self, y: usize, width: usize) -> u64 {
        repeat_hash((2 * width * y..2 * width * (y + 1)).map(|j| self.pc(j) as u64))
    }

    /// The cache slot key of group `y` under `plan`.
    #[inline]
    fn group_key(&self, plan: CycleGrouping, y: usize, width: usize) -> u64 {
        if plan.by_first_pc {
            self.pc(2 * width * y) as u64
        } else {
            self.group_hash(y, width)
        }
    }

    #[inline]
    fn same_group(&self, left: usize, right: usize, width: usize) -> bool {
        (0..2 * width)
            .all(|offset| self.pc(2 * width * left + offset) == self.pc(2 * width * right + offset))
    }

    /// The first window whose sample repeats often. A long loop can appear
    /// nonrepeating inside the short window.
    fn grouping_plan(&self, groups: usize, width: usize) -> Option<CycleGrouping> {
        [
            CycleGrouping::by_first_pc(self.bytecode_bits, groups),
            CycleGrouping::SHORT,
            CycleGrouping::LONG,
        ]
        .into_iter()
        .find(|&plan| {
            groups >= plan.min_groups
                && repeats_often(
                    groups,
                    plan.sample,
                    |y| self.group_key(plan, y, width),
                    |a, b| self.same_group(a, b, width),
                )
        })
    }
}

impl ChunkIndexSource for BytecodePcChunks {
    fn constant_suffix_start(&self) -> usize {
        self.prefix_len
    }
    fn num_columns(&self) -> usize {
        self.selectors.len()
    }

    fn cycles(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> Option<usize> {
        Some(self.selectors[i].chunk_usize(self.pc(j)))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CycleKernel<F: JoltField> {
    progress: RoundProgress,
    degree: usize,
    ra: LazyFoldedRa<F, BytecodePcChunks>,
    combined: EqPrefix<F>,
    #[cfg(feature = "akita")]
    fused_inc: LazyFusedInc<F>,
    #[cfg(feature = "akita")]
    fused_combined: EqPrefix<F>,
    /// The produced `BytecodeRa` opening ids, in `read_raf_output_openings`
    /// order (index-aligned with `ra`).
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    output_openings: Vec<JoltOpeningId>,
}
impl<F: JoltField> CycleKernel<F> {
    fn bind(&mut self, challenge: F) {
        self.combined.bind(challenge);
        #[cfg(feature = "akita")]
        self.fused_combined.bind(challenge);
        self.ra.bind(challenge);
        #[cfg(feature = "akita")]
        self.fused_inc.bind(challenge);
        self.progress.advance();
    }

    /// The summand's evaluations at `t ∈ {0, 2, 3, .., degree}` summed over
    /// group `y`, written into `acc` (length `degree`). `ra_pairs` is the
    /// caller's per-group scratch: each RA pair is gathered once per group,
    /// then held as the factor's running `(value, step)`, so every factor
    /// advances by one addition per sample point instead of a
    /// `t · (hi − lo)` multiplication.
    #[inline]
    fn accumulate_group(&self, y: usize, acc: &mut [F], ra_pairs: &mut [(F, F)]) {
        self.accumulate_coefficient(y, self.coefficient(y), acc, ra_pairs);
    }

    /// `[C(0), C(1) - C(0), 2 * quadratic_coefficient(C)]`; each coordinate
    /// is linear in C, so adding these arrays adds coefficient polynomials.
    #[inline]
    fn coefficient(&self, y: usize) -> [F; 3] {
        let (c_lo, c_hi) = self.combined.pair(y);
        #[cfg(not(feature = "akita"))]
        {
            [c_lo, c_hi - c_lo, F::zero()]
        }
        #[cfg(feature = "akita")]
        {
            let (fused_coefficient_lo, fused_coefficient_hi) = self.fused_combined.pair(y);
            let (fused_inc_lo, fused_inc_hi) = self.fused_inc.lo_hi(y);
            let at_zero = c_lo + fused_inc_lo * fused_coefficient_lo;
            let at_one = c_hi + fused_inc_hi * fused_coefficient_hi;
            let leading =
                (fused_inc_hi - fused_inc_lo) * (fused_coefficient_hi - fused_coefficient_lo);
            [at_zero, at_one - at_zero, leading + leading]
        }
    }

    #[inline]
    fn accumulate_coefficient(
        &self,
        y: usize,
        coefficient: [F; 3],
        acc: &mut [F],
        ra_pairs: &mut [(F, F)],
    ) {
        let [coefficient_at_zero, coefficient_delta, _second_difference] = coefficient;
        #[cfg(feature = "akita")]
        let (mut coefficient_delta, second_difference) = (coefficient_delta, _second_difference);
        self.ra.lo_hi_all(y, ra_pairs);
        for (lo, hi) in ra_pairs.iter_mut() {
            *hi -= *lo;
        }
        acc[0] += ra_pairs
            .iter()
            .fold(coefficient_at_zero, |acc, (value, _)| acc * *value);
        let mut coefficient = coefficient_at_zero + coefficient_delta + coefficient_delta;
        #[cfg(feature = "akita")]
        {
            coefficient += second_difference;
            coefficient_delta += second_difference + second_difference;
        }
        for (value, step) in ra_pairs.iter_mut() {
            *value += *step + *step;
        }
        for value in &mut acc[1..] {
            *value += ra_pairs
                .iter()
                .fold(coefficient, |acc, (factor, _)| acc * *factor);
            coefficient += coefficient_delta;
            #[cfg(feature = "akita")]
            {
                coefficient_delta += second_difference;
            }
            for (factor, step) in ra_pairs.iter_mut() {
                *factor += *step;
            }
        }
    }
}

impl<F: JoltField> CycleKernel<F> {
    fn grouped_evals(&self, half: usize) -> Option<Vec<F>> {
        let LazyFoldedRa::Lazy { source, width, .. } = &self.ra else {
            return None;
        };
        let plan = source.grouping_plan(half, *width)?;
        Some(self.merged_evals(source, *width, half, plan))
    }

    /// The round's evaluations with the groups `plan` finds equal merged;
    /// `source` and `width` are the lazy RA factors' rows and fold width.
    fn merged_evals(
        &self,
        source: &BytecodePcChunks,
        width: usize,
        half: usize,
        plan: CycleGrouping,
    ) -> Vec<F> {
        // Equal ordered PC tuples have identical RA factors at this round. Only
        // their coefficient polynomials are added; fused increments may differ.
        // Every collision and batch end flushes the old contribution, and the
        // final drain leaves the cache empty for the worker's next batch. The
        // caches are local to this call, so they cannot survive a binding
        // challenge.
        let batch = |cache: &mut RepeatCache<(usize, [F; 3])>, range: Range<usize>| {
            let mut acc = vec![F::zero(); self.degree];
            let mut pairs = vec![(F::zero(), F::zero()); self.ra.num_polys()];
            for y in range {
                let entry = cache.entry(source.group_key(plan, y, width));
                let coefficients = self.coefficient(y);
                if let Some((old, sum)) = entry {
                    if source.same_group(*old, y, width) {
                        for (sum, value) in sum
                            .iter_mut()
                            .zip(coefficients)
                            .take(if cfg!(feature = "akita") { 3 } else { 2 })
                        {
                            *sum += value;
                        }
                        continue;
                    }
                    self.accumulate_coefficient(*old, *sum, &mut acc, &mut pairs);
                }
                *entry = Some((y, coefficients));
            }
            for (y, coefficients) in cache.drain() {
                self.accumulate_coefficient(y, coefficients, &mut acc, &mut pairs);
            }
            acc
        };
        #[cfg(feature = "parallel")]
        let evals = (0..half.div_ceil(plan.batch))
            .into_par_iter()
            .map_init(
                || RepeatCache::with_slots(plan.slots),
                |cache, c| batch(cache, c * plan.batch..((c + 1) * plan.batch).min(half)),
            )
            .reduce(|| vec![F::zero(); self.degree], merge_evals);
        #[cfg(not(feature = "parallel"))]
        let evals = batch(&mut RepeatCache::with_slots(plan.slots), 0..half);
        evals
    }
}

impl<F: JoltField> CycleKernel<F> {
    // Pair the four linear RA factors into two quadratics. Their samples at
    // 0, 2, ..., degree need only additions after the initial products; the
    // final coefficient multiplication is accumulated before reduction.
    fn four_ra_evals(&self, half: usize) -> Option<Vec<F>> {
        fn quadratic<F: JoltField>(a: (F, F), b: (F, F)) -> [F; 4] {
            let zero = a.0 * b.0;
            let one = a.1 * b.1;
            let leading = (a.1 - a.0) * (b.1 - b.0);
            let second = leading + leading;
            let delta = one - zero + second;
            [zero, one + delta, delta, second]
        }
        if self.ra.num_polys() != 4 {
            return None;
        }
        Some(map_reduce_chunks(
            half,
            CYCLE_CHUNK,
            |range| {
                let mut acc = vec![F::Accumulator::default(); self.degree];
                let mut pairs = [(F::zero(), F::zero()); 4];
                for y in range {
                    let [at_zero, mut delta, second] = self.coefficient(y);
                    self.ra.lo_hi_all(y, &mut pairs);
                    let mut coefficient = at_zero + delta + delta + second;
                    delta += second + second;
                    let mut left = quadratic(pairs[0], pairs[1]);
                    let mut right = quadratic(pairs[2], pairs[3]);
                    acc[0].fmadd(left[0] * right[0], at_zero);
                    for lane in &mut acc[1..] {
                        lane.fmadd(left[1] * right[1], coefficient);
                        coefficient += delta;
                        delta += second;
                        left[2] += left[3];
                        left[1] += left[2];
                        right[2] += right[3];
                        right[1] += right[2];
                    }
                }
                acc.into_iter().map(Accumulator::reduce).collect()
            },
            merge_evals,
            || vec![F::zero(); self.degree],
        ))
    }
}

impl<F: JoltField> ProveRounds<F> for CycleKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let half = self.combined.prefix_len().div_ceil(2);
        let slots = self.degree;
        let num_ra = self.ra.num_polys();

        let mut evals = self
            .grouped_evals(half)
            .or_else(|| self.four_ra_evals(half))
            .unwrap_or_else(|| {
                par_sum_pair_groups_reusing(
                    half,
                    slots,
                    || vec![(F::zero(), F::zero()); num_ra],
                    |acc, ra_pairs, y| self.accumulate_group(y, acc, ra_pairs),
                )
            });

        let (tail_lo, tail_hi) = self.combined.suffix_pair_sums(half);
        #[cfg(feature = "akita")]
        let (tail_lo, tail_hi) = {
            let (fused_lo, fused_hi) = self.fused_combined.suffix_pair_sums(half);
            let inc = self.fused_inc.tail_value();
            (tail_lo + inc * fused_lo, tail_hi + inc * fused_hi)
        };
        let ra_tail: F = self.ra.tail_values().iter().copied().product();
        let tail_lo = tail_lo * ra_tail;
        let tail_step = (tail_hi * ra_tail) - tail_lo;
        for (slot, value) in evals.iter_mut().enumerate() {
            let t = if slot == 0 { 0 } else { slot + 1 };
            *value += tail_lo + F::from_u64(t as u64) * tail_step;
        }
        Ok(round_poly_from_skipped_evals(&evals, previous_claim))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for CycleKernel<F> {
    type Relation = BytecodeReadRafCycle<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let ra = &self.ra;
        let output_openings = &self.output_openings;
        SumcheckOutputClaims::<F, Self::Relation>::from_opening_values(|id: &JoltOpeningId| {
            #[cfg(feature = "akita")]
            if *id == bytecode::fused_inc_read_raf_opening() {
                return Some(self.fused_inc.value(0));
            }
            output_openings
                .iter()
                .position(|opening| opening == id)
                .map(|index| ra.value(index, 0))
        })
        .map_err(SumcheckKernelError::from)
    }
}

#[cfg(test)]
mod stage_pushforward_tests {
    use jolt_field::{Fr, One, Ring, Zero};

    use super::*;
    use crate::optimized::parity::synthetic_point;

    #[derive(Clone, Copy)]
    struct Row {
        pc: usize,
        weight: Fr,
    }

    #[test]
    fn membership_is_independent_of_zero_contributions() {
        let log_t = 4;
        let addresses = 4;
        let mut points: [Vec<Fr>; 5] =
            std::array::from_fn(|stage| synthetic_point(log_t, 101 + stage as u64));
        points[0][2] = Fr::one();

        let pcs = [2, 0, 2, 1, 3, 3, 0, 2, 1, 1, 1, 1, 0, 3, 2, 0];
        let rows: Vec<Row> = pcs
            .into_iter()
            .enumerate()
            .map(|(index, pc)| Row {
                pc,
                weight: if index.is_multiple_of(3) {
                    Fr::zero()
                } else {
                    Fr::from_u64(index as u64 + 1)
                },
            })
            .collect();

        let expected = |weighted: bool| {
            points
                .iter()
                .map(|point| {
                    let eq = eq_table(point);
                    let mut values = vec![Fr::zero(); addresses];
                    for (index, row) in rows.iter().enumerate() {
                        values[row.pc] += eq[index] * if weighted { row.weight } else { Fr::one() };
                    }
                    values
                })
                .collect::<Vec<_>>()
        };

        let unweighted = stage_pushforwards::<Fr, _>(
            &points,
            &[],
            &rows,
            addresses,
            |row| row.pc,
            |_| Fr::one(),
        );
        let weighted = stage_pushforwards::<Fr, _>(
            &[],
            &points,
            &rows,
            addresses,
            |row| row.pc,
            |row| row.weight,
        );
        let combined = stage_pushforwards::<Fr, _>(
            &points,
            &points,
            &rows,
            addresses,
            |row| row.pc,
            |row| row.weight,
        );
        assert_eq!(unweighted, expected(false));
        assert_eq!(weighted, expected(true));
        assert_eq!(
            combined,
            unweighted
                .iter()
                .chain(&weighted)
                .cloned()
                .collect::<Vec<_>>()
        );
    }

    fn weighted_pushforward_oracle<F: JoltField>(
        log_t: usize,
        base_stages: usize,
        addresses: usize,
        mut evaluate: impl FnMut(&[Vec<F>], usize, &[(usize, i128)], usize) -> Vec<Vec<F>>,
    ) {
        let weighted_stages = if base_stages == 7 { 4 } else { 1 };
        let points = (0..base_stages + weighted_stages)
            .map(|stage| {
                (0..log_t)
                    .map(|bit| {
                        if bit == 0 {
                            F::one()
                        } else {
                            F::from_u64((stage * 31 + bit * 7 + 3) as u64)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let rows = (0..1usize << log_t)
            .map(|index| {
                let address = if index % 5 == 0 {
                    1023
                } else {
                    (index * 19 + index / 7) % addresses
                };
                let weight = if index % 257 == 0 {
                    -(u64::MAX as i128)
                } else {
                    (index % 11) as i128 - 5
                };
                (address, weight)
            })
            .collect::<Vec<_>>();
        for prefix in [0, 1, 9, rows.len() / 2 + 1, rows.len()] {
            let mut dense = rows.clone();
            dense[prefix..].fill((addresses - 1, 7));
            let actual = evaluate(
                &points,
                base_stages,
                &dense[..(prefix + 1).min(dense.len())],
                addresses,
            );
            for (stage, point) in points.iter().enumerate() {
                let eq = eq_table(point);
                let mut expected = vec![F::zero(); addresses];
                for ((address, weight), value) in dense.iter().zip(eq) {
                    expected[*address] += if stage < base_stages {
                        value
                    } else {
                        value * signed::<F>(*weight)
                    };
                }
                assert_eq!(actual[stage], expected);
            }
        }
    }

    fn signed<F: JoltField>(value: i128) -> F {
        let magnitude = F::from_u64(value.unsigned_abs() as u64);
        if value < 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    fn tiled_weighted_pushforwards<F: JoltField>(
        log_t: usize,
        base_stages: usize,
        addresses: usize,
    ) {
        weighted_pushforward_oracle(
            log_t,
            base_stages,
            addresses,
            |points, base, rows, addresses| {
                stage_pushforwards(
                    &points[..base],
                    &points[base..],
                    rows,
                    addresses,
                    |row| row.0,
                    |row| signed::<F>(row.1),
                )
            },
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_signed_pushforwards_match_the_cycle_eq_mle() {
        weighted_pushforward_oracle::<jolt_akita::AkitaField>(
            14,
            7,
            2048,
            metal::oracle_pushforwards,
        );
    }

    #[test]
    fn weighted_tiles_and_fragments_match_the_cycle_eq_mle() {
        tiled_weighted_pushforwards::<Fr>(15, 7, 1 << 17);
    }

    #[test]
    fn bounded_direct_domain_matches_the_cycle_eq_mle() {
        tiled_weighted_pushforwards::<Fr>(19, 1, 1 << 16);
    }

    #[cfg(feature = "akita")]
    #[test]
    fn fp128_weighted_tiles_and_batches_match_the_cycle_eq_mle() {
        use jolt_field::Prime128Offset6A23801F;
        tiled_weighted_pushforwards::<Prime128Offset6A23801F>(19, 7, 1 << 17);
    }
}

/// Byte-parity of both phases against the reference kernels, run as a PAIR
/// through one shared [`ProofSession`] so the parked per-cycle rows flow the
/// way production stages would exercise them.
///
/// Fixture honesty: `with_sample_backend` is the only witness plane
/// constructible without a `jolt-program` dependency. At its scale the
/// bytecode decomposition has a single committed chunk (`d = 1`), so the
/// cycle kernel's multi-factor `Π_i ra_i` loop runs with one factor; the
/// degree-`d+1` sampling, cold-cycle zeroing, entry/RAF fusion, and both
/// pushforward paths are exercised for real.
#[cfg(all(test, not(feature = "akita")))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    #[cfg(feature = "field-inline")]
    use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;
    use jolt_claims::protocols::jolt::geometry::bytecode::BytecodeReadRafDimensions;
    use jolt_claims::protocols::jolt::relations::bytecode::BytecodeReadRafAddressPhaseChallenges;
    use jolt_claims::protocols::jolt::{JoltCommittedPolynomial, JoltPolynomialId};
    use jolt_field::{Fr, Ring};
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::field_inline_bytecode::FieldInlineBytecodeFold;
    use jolt_verifier::stages::relations::SumcheckInputPoints;
    use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeStagePoints;
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::stage6a::field_inline::FieldInlineBytecodeReadRafGeometry;
    use jolt_verifier::stages::stage6b::bytecode_read_raf::{
        BytecodeReadRafCycleInputs, BytecodeReadRafCyclePhaseCommittedChallenges,
        BytecodeReadRafInputClaims, BytecodeReadRafTableFoldInputs,
    };
    use jolt_witness::testing::with_sample_backend;
    use jolt_witness::{JoltWitnessOracle, ProgramSource, TraceBackend};

    use super::*;
    use crate::instruction_rows::{SharedInstructionRows, SharedInstructionRowsWeak};
    #[cfg(feature = "field-inline")]
    use crate::optimized::field_registers_testing::structured_field_register_fixture;
    use crate::optimized::parity::{
        probe_input_claim, probe_one_hot_family, run_lockstep, synthetic_point,
    };
    use crate::ReferenceBackend;

    fn fr(value: u64) -> Fr {
        Fr::from_u64(value)
    }

    fn run_pair(committed_program: bool) {
        with_sample_backend(|backend| run_pair_on(backend, committed_program));
    }

    /// Parity with field-inline enabled over a program containing field instructions:
    /// the field-inline legs of both phases carry non-zero terms, so a drift between
    /// the reference and optimized field-inline folds surfaces here rather than only at
    /// the e2e.
    #[cfg(feature = "field-inline")]
    fn run_pair_with_field_inline_program(f: impl FnOnce(&TraceBackend)) {
        structured_field_register_fixture(12).with_plane(4, |backend| {
            f(backend);
        });
    }

    fn run_pair_on(backend: &TraceBackend, committed_program: bool) {
        {
            let log_t = JoltWitnessOracle::<Fr>::shape(
                backend,
                JoltPolynomialId::Committed(JoltCommittedPolynomial::RdInc),
            )
            .unwrap()
            .rows()
            .ilog2() as usize;
            let (bytecode_d, chunk_bits) =
                probe_one_hot_family(backend, JoltCommittedPolynomial::BytecodeRa, log_t);
            assert!(bytecode_d > 0, "fixture serves no BytecodeRa polynomials");
            let program = backend.program_preprocessing();
            let bytecode_len = program.bytecode.bytecode.len();
            assert!(bytecode_len.is_power_of_two());
            let log_k = bytecode_len.ilog2() as usize;
            let dimensions = BytecodeReadRafDimensions::new(log_t, log_k, bytecode_d);
            let entry_bytecode_index = 1.min(bytecode_len - 1);

            let stage_cycle_points: [Vec<Fr>; 5] =
                std::array::from_fn(|s| synthetic_point(log_t, 11 + s as u64));
            let stage_points = BytecodeStagePoints {
                stage_cycle_points: stage_cycle_points.clone(),
                register_read_write_point: synthetic_point(REGISTER_ADDRESS_BITS + log_t, 31),
                register_val_evaluation_point: synthetic_point(REGISTER_ADDRESS_BITS + log_t, 37),
                fused_inc_cycle_points: Vec::new(),
            };
            #[cfg(feature = "field-inline")]
            let field_read_write_point = synthetic_point(FIELD_REGISTERS_LOG_K + log_t, 41);
            #[cfg(feature = "field-inline")]
            let field_val_evaluation_point = synthetic_point(FIELD_REGISTERS_LOG_K + log_t, 43);

            let address_relation = BytecodeReadRafAddressPhase::new(
                dimensions,
                committed_program,
                stage_points.clone(),
                entry_bytecode_index,
            );
            #[cfg(feature = "field-inline")]
            let address_relation =
                address_relation.with_field_inline_geometry(FieldInlineBytecodeReadRafGeometry {
                    read_write_point: field_read_write_point.clone(),
                    val_evaluation_point: field_val_evaluation_point.clone(),
                });
            let address_challenges = BytecodeReadRafAddressPhaseChallenges {
                gamma: fr(3),
                stage1_gamma: fr(5),
                stage2_gamma: fr(7),
                stage3_gamma: fr(11),
                stage4_gamma: fr(13),
                stage5_gamma: fr(17),
            };
            let address_claims =
                SumcheckInputClaims::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();
            let address_input_points =
                SumcheckInputPoints::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();

            let mut session = ProofSession::default();
            let mut reference =
                <ReferenceBackend as PrepareKernel<Fr, BytecodeReadRafAddressPhase<Fr>>>::prepare(
                    &ReferenceBackend,
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &address_relation,
                        claims: &address_claims,
                        points: &address_input_points,
                        challenges: &address_challenges,
                    },
                )
                .unwrap();
            let mut optimized = OptimizedBytecodeReadRafAddress
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &address_relation,
                        claims: &address_claims,
                        points: &address_input_points,
                        challenges: &address_challenges,
                    },
                )
                .unwrap();
            assert!(
                session.state::<SharedInstructionRows>().is_some()
                    || session.state::<SharedInstructionRowsWeak>().is_some(),
                "the address phase must park the shared cycle rows"
            );

            let claim = probe_input_claim(reference.as_mut());
            assert!(
                claim != Fr::from_u64(0),
                "bytecode parity fixture must exercise a nonzero relation"
            );
            let address_sumcheck_challenges = synthetic_point(log_k, 101);
            run_lockstep(
                reference.as_mut(),
                optimized.as_mut(),
                claim,
                &address_sumcheck_challenges,
            );
            let reference_outputs = reference.output_claims(&address_claims).unwrap();
            let optimized_outputs = optimized.output_claims(&address_claims).unwrap();
            assert_eq!(reference_outputs, optimized_outputs);
            assert_eq!(
                reference_outputs.val_stages.len(),
                if committed_program { 5 } else { 0 }
            );

            // ---- Stage 6b: cycle phase, from the same session (the parked
            // cycle rows are reused, mirroring the production 6a→6b flow) and
            // the production r_address wiring (the reversed 6a point).
            let r_address: Vec<Fr> = address_sumcheck_challenges.iter().rev().copied().collect();
            let stage_gammas = address_challenges.stage_gamma_powers();
            let cycle_relation = BytecodeReadRafCycle::full(BytecodeReadRafCycleInputs {
                dimensions,
                r_address,
                stage_cycle_points: stage_cycle_points.clone(),
                entry_bytecode_index,
                committed_chunk_bits: chunk_bits,
                table_fold: Some(BytecodeReadRafTableFoldInputs {
                    bytecode: &program.bytecode.bytecode,
                    register_read_write_point: &stage_points.register_read_write_point
                        [..REGISTER_ADDRESS_BITS],
                    register_val_evaluation_point: &stage_points.register_val_evaluation_point
                        [..REGISTER_ADDRESS_BITS],
                    stage_gammas: std::array::from_fn(|s| stage_gammas[s].as_slice()),
                }),
                #[cfg(feature = "field-inline")]
                field_inline:
                    FieldInlineBytecodeFold {
                        read_write_address: field_read_write_point
                            [..FIELD_REGISTERS_LOG_K]
                            .to_vec(),
                        read_write_cycle: field_read_write_point
                            [FIELD_REGISTERS_LOG_K..]
                            .to_vec(),
                        val_evaluation_address: field_val_evaluation_point
                            [..FIELD_REGISTERS_LOG_K]
                            .to_vec(),
                        val_evaluation_cycle: field_val_evaluation_point
                            [FIELD_REGISTERS_LOG_K..]
                            .to_vec(),
                        gammas:
                            jolt_verifier::stages::field_inline_bytecode::field_inline_stage_gamma_powers(
                                &address_challenges,
                            ),
                    },
            })
            .unwrap();
            let cycle_challenges = BytecodeReadRafCyclePhaseCommittedChallenges { gamma: fr(19) };
            let cycle_claims = BytecodeReadRafInputClaims::<Fr>::default();
            let cycle_input_points = BytecodeReadRafInputClaims::<Vec<Fr>>::default();

            let mut reference =
                <ReferenceBackend as PrepareKernel<Fr, BytecodeReadRafCycle<Fr>>>::prepare(
                    &ReferenceBackend,
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &cycle_relation,
                        claims: &cycle_claims,
                        points: &cycle_input_points,
                        challenges: &cycle_challenges,
                    },
                )
                .unwrap();
            let mut optimized = OptimizedBytecodeReadRafCycle
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &cycle_relation,
                        claims: &cycle_claims,
                        points: &cycle_input_points,
                        challenges: &cycle_challenges,
                    },
                )
                .unwrap();

            let claim = probe_input_claim(reference.as_mut());
            assert!(
                claim != Fr::from_u64(0),
                "bytecode parity fixture must exercise a nonzero relation"
            );
            let cycle_sumcheck_challenges = synthetic_point(log_t, 211);
            run_lockstep(
                reference.as_mut(),
                optimized.as_mut(),
                claim,
                &cycle_sumcheck_challenges,
            );
            assert_eq!(
                reference.output_claims(&cycle_claims).unwrap(),
                optimized.output_claims(&cycle_claims).unwrap()
            );
        }
    }

    #[test]
    fn bytecode_phases_match_reference_through_a_shared_session() {
        run_pair(false);
    }

    #[test]
    fn bytecode_phases_match_reference_in_committed_program_mode() {
        run_pair(true);
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn bytecode_phases_match_reference_with_field_inline_instructions() {
        run_pair_with_field_inline_program(|backend| run_pair_on(backend, false));
    }
}

#[cfg(all(test, feature = "akita"))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod akita_tests {
    #[cfg(feature = "field-inline")]
    use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;
    use jolt_claims::protocols::jolt::geometry::bytecode::{
        BytecodeReadRafDimensions, LATTICE_FUSED_INC_STAGES,
    };
    use jolt_claims::protocols::jolt::relations::bytecode::BytecodeReadRafAddressPhaseChallenges;
    use jolt_field::{Fr, Ring};
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::field_inline_bytecode::FieldInlineBytecodeFold;
    use jolt_verifier::stages::relations::SumcheckInputPoints;
    use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeStagePoints;
    #[cfg(feature = "field-inline")]
    use jolt_verifier::stages::stage6a::field_inline::FieldInlineBytecodeReadRafGeometry;
    use jolt_verifier::stages::stage6b::bytecode_read_raf::{
        BytecodeReadRafCycleInputs, BytecodeReadRafCyclePhaseCommittedChallenges,
        BytecodeReadRafInputClaims, BytecodeReadRafTableFoldInputs,
    };
    use jolt_witness::ProgramSource;

    use super::*;
    use crate::optimized::booleanity::testing::with_booleanity_backend;
    use crate::optimized::parity::{probe_input_claim, run_lockstep, synthetic_point};
    use crate::ReferenceBackend;

    fn address_parity(log_t: usize, log_k_chunk: u8, committed_program: bool) {
        with_booleanity_backend(log_t, log_k_chunk, |backend, base_dimensions| {
            let bytecode_len = backend.program_preprocessing().bytecode.bytecode.len();
            let dimensions = BytecodeReadRafDimensions::new(
                log_t,
                bytecode_len.ilog2() as usize,
                base_dimensions.layout.bytecode(),
            );
            address_parity_on(backend, dimensions, committed_program);
        });
    }

    fn address_parity_on(
        backend: &dyn JoltWitnessPlane<Fr>,
        dimensions: BytecodeReadRafDimensions,
        committed_program: bool,
    ) {
        let log_t = dimensions.log_t();
        let relation = BytecodeReadRafAddressPhase::new(
            dimensions,
            committed_program,
            BytecodeStagePoints {
                stage_cycle_points: std::array::from_fn(|stage| {
                    synthetic_point(log_t, 11 + stage as u64)
                }),
                register_read_write_point: synthetic_point(REGISTER_ADDRESS_BITS + log_t, 23),
                register_val_evaluation_point: synthetic_point(REGISTER_ADDRESS_BITS + log_t, 29),
                fused_inc_cycle_points: (0..LATTICE_FUSED_INC_STAGES)
                    .map(|stage| synthetic_point(log_t, 41 + stage as u64))
                    .collect(),
            },
            0,
        );
        // The relation requires field-inline geometry even for inactive fixtures.
        #[cfg(feature = "field-inline")]
        let relation = relation.with_field_inline_geometry(FieldInlineBytecodeReadRafGeometry {
            read_write_point: synthetic_point(FIELD_REGISTERS_LOG_K + log_t, 61),
            val_evaluation_point: synthetic_point(FIELD_REGISTERS_LOG_K + log_t, 67),
        });
        let challenges = BytecodeReadRafAddressPhaseChallenges {
            gamma: Fr::from_u64(3),
            stage1_gamma: Fr::from_u64(5),
            stage2_gamma: Fr::from_u64(7),
            stage3_gamma: Fr::from_u64(11),
            stage4_gamma: Fr::from_u64(13),
            stage5_gamma: Fr::from_u64(17),
        };
        let claims = SumcheckInputClaims::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();
        let input_points = SumcheckInputPoints::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();

        let mut session = ProofSession::default();
        let mut reference = ReferenceBackend
            .prepare(
                &mut session,
                backend,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &input_points,
                    challenges: &challenges,
                },
            )
            .unwrap();
        let mut optimized = OptimizedBytecodeReadRafAddress
            .prepare(
                &mut session,
                backend,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &input_points,
                    challenges: &challenges,
                },
            )
            .unwrap();

        let claim = probe_input_claim(reference.as_mut());
        assert!(
            claim != Fr::from_u64(0),
            "bytecode parity fixture must exercise a nonzero relation"
        );
        run_lockstep(
            reference.as_mut(),
            optimized.as_mut(),
            claim,
            &synthetic_point(dimensions.log_k(), 101),
        );
        let reference = reference.output_claims(&claims).unwrap();
        let optimized = optimized.output_claims(&claims).unwrap();
        assert_eq!(reference, optimized);
        assert_eq!(
            optimized.val_stages.len(),
            if committed_program {
                NUM_BYTECODE_VAL_STAGES
            } else {
                0
            }
        );
    }

    fn cycle_parity_with<F: JoltField>(
        log_t: usize,
        log_k_chunk: u8,
        physical_rows: usize,
        executor: &dyn PrepareKernel<F, BytecodeReadRafCycle<F>>,
    ) {
        use crate::optimized::parity::synthetic_point_for;

        crate::optimized::booleanity::testing::with_booleanity_backend_prefix(
            log_t,
            log_k_chunk,
            physical_rows,
            |backend, base_dimensions| {
                let program = backend.program_preprocessing();
                let bytecode_len = program.bytecode.bytecode.len();
                let dimensions = BytecodeReadRafDimensions::new(
                    log_t,
                    bytecode_len.ilog2() as usize,
                    base_dimensions.layout.bytecode(),
                );
                let stage_cycle_points =
                    std::array::from_fn(|stage| synthetic_point_for::<F>(log_t, 11 + stage as u64));
                let address_challenges = BytecodeReadRafAddressPhaseChallenges {
                    gamma: F::from_u64(3),
                    stage1_gamma: F::from_u64(5),
                    stage2_gamma: F::from_u64(7),
                    stage3_gamma: F::from_u64(11),
                    stage4_gamma: F::from_u64(13),
                    stage5_gamma: F::from_u64(17),
                };
                let stage_gammas = address_challenges.stage_gamma_powers();
                #[cfg(feature = "field-inline")]
                let field_read_write_point =
                    synthetic_point_for::<F>(FIELD_REGISTERS_LOG_K + log_t, 41);
                #[cfg(feature = "field-inline")]
                let field_val_evaluation_point =
                    synthetic_point_for::<F>(FIELD_REGISTERS_LOG_K + log_t, 43);
                let relation = BytecodeReadRafCycle::full(BytecodeReadRafCycleInputs {
                dimensions,
                r_address: synthetic_point_for::<F>(dimensions.log_k(), 19),
                stage_cycle_points,
                entry_bytecode_index: 0,
                committed_chunk_bits: usize::from(log_k_chunk),
                table_fold: Some(BytecodeReadRafTableFoldInputs {
                    bytecode: &program.bytecode.bytecode,
                    register_read_write_point: &synthetic_point_for::<F>(REGISTER_ADDRESS_BITS, 23),
                    register_val_evaluation_point: &synthetic_point_for::<F>(REGISTER_ADDRESS_BITS, 29),
                    stage_gammas: std::array::from_fn(|stage| stage_gammas[stage].as_slice()),
                }),
                // All-inactive and well-formed, mirroring `run_pair`: the composed
                // reference cycle kernel folds the field-inline rows (all zero) at
                // these points, so parity with the optimized kernel holds.
                #[cfg(feature = "field-inline")]
                field_inline:
                    FieldInlineBytecodeFold {
                        read_write_address: field_read_write_point
                            [..FIELD_REGISTERS_LOG_K]
                            .to_vec(),
                        read_write_cycle: field_read_write_point
                            [FIELD_REGISTERS_LOG_K..]
                            .to_vec(),
                        val_evaluation_address: field_val_evaluation_point
                            [..FIELD_REGISTERS_LOG_K]
                            .to_vec(),
                        val_evaluation_cycle: field_val_evaluation_point
                            [FIELD_REGISTERS_LOG_K..]
                            .to_vec(),
                        gammas:
                            jolt_verifier::stages::field_inline_bytecode::field_inline_stage_gamma_powers(
                                &address_challenges,
                            ),
                    },
            })
            .unwrap();
                let challenges = BytecodeReadRafCyclePhaseCommittedChallenges {
                    gamma: F::from_u64(31),
                };
                let claims = BytecodeReadRafInputClaims::<F>::default();
                let input_points = BytecodeReadRafInputClaims::<Vec<F>>::default();

                let mut session = ProofSession::default();
                let mut reference = ReferenceBackend
                    .prepare(
                        &mut session,
                        backend,
                        ProverInputs {
                            relation: &relation,
                            claims: &claims,
                            points: &input_points,
                            challenges: &challenges,
                        },
                    )
                    .unwrap();
                let mut optimized = executor
                    .prepare(
                        &mut session,
                        backend,
                        ProverInputs {
                            relation: &relation,
                            claims: &claims,
                            points: &input_points,
                            challenges: &challenges,
                        },
                    )
                    .unwrap();

                let claim = probe_input_claim(reference.as_mut());
                let mut bindings = synthetic_point_for::<F>(log_t, 211);
                if bindings.len() > 2 {
                    bindings[0] = F::zero();
                    bindings[1] = F::one();
                }
                run_lockstep(reference.as_mut(), optimized.as_mut(), claim, &bindings);
                assert_eq!(
                    reference.output_claims(&claims).unwrap(),
                    optimized.output_claims(&claims).unwrap()
                );
            },
        );
    }

    fn cycle_parity(log_t: usize, log_k_chunk: u8) {
        cycle_parity_with::<Fr>(log_t, log_k_chunk, 4, &OptimizedBytecodeReadRafCycle);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_bytecode_cycle_matches_reference_through_resident_handoff() {
        let gpu = metal::MetalBytecodeReadRafAddress::new().unwrap();
        for chunk in [4, 8] {
            // Cross the grouped first-message boundary as well as partial groups.
            for log_t in [6, 12] {
                cycle_parity_with::<jolt_akita::AkitaField>(
                    log_t,
                    chunk,
                    if log_t == 12 { 4093 } else { 4 },
                    &gpu.cycle_for_oracle(),
                );
            }
        }
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn bytecode_address_matches_reference_with_active_field_inline() {
        use crate::optimized::field_registers_testing::structured_field_register_fixture;
        use jolt_claims::protocols::jolt::{JoltCommittedPolynomial, JoltPolynomialId};
        use jolt_witness::JoltWitnessOracle;

        structured_field_register_fixture(24).with_plane(5, |backend| {
            let bytecode_len = backend.program_preprocessing().bytecode.bytecode.len();
            let bytecode_chunks = (0..64)
                .take_while(|index| {
                    JoltWitnessOracle::<Fr>::shape(
                        backend,
                        JoltPolynomialId::Committed(JoltCommittedPolynomial::BytecodeRa(*index)),
                    )
                    .is_ok()
                })
                .count();
            let dimensions =
                BytecodeReadRafDimensions::new(5, bytecode_len.ilog2() as usize, bytecode_chunks);
            address_parity_on(backend, dimensions, true);
        });
    }

    #[test]
    fn bytecode_cycle_matches_reference_k16() {
        cycle_parity(2, 4);
    }

    #[test]
    fn bytecode_cycle_with_padding_matches_reference_through_materialization() {
        for chunk in [4, 8] {
            cycle_parity(6, chunk);
        }
    }

    #[test]
    fn bytecode_cycle_matches_reference_k256() {
        cycle_parity(3, 8);
    }

    #[test]
    fn bytecode_address_matches_reference_k16() {
        address_parity(2, 4, false);
    }

    #[test]
    fn bytecode_address_matches_reference_k256_committed() {
        address_parity(3, 8, true);
    }
}

/// The cycle phase steps every factor of a group by its slope from one
/// sample point to the next; these tests recompute each sample from scratch.
#[cfg(test)]
mod cycle_group_tests {
    use jolt_field::Fr;
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use super::*;

    const GROUPS: usize = 4;

    fn random_poly<F: JoltField>(rng: &mut ChaCha20Rng) -> Polynomial<F> {
        Polynomial::new((0..2 * GROUPS).map(|_| F::random(rng)).collect())
    }

    fn at<F: JoltField>(poly: &Polynomial<F>, y: usize, t: F) -> F {
        let (lo, hi) = pair(poly, y);
        lo + t * (hi - lo)
    }

    fn check_group_samples<F: JoltField>() {
        let mut rng = ChaCha20Rng::seed_from_u64(1966);
        for num_ra in 1..=8 {
            let ra: Vec<Polynomial<F>> = (0..num_ra).map(|_| random_poly(&mut rng)).collect();
            let combined = random_poly(&mut rng);
            #[cfg(feature = "akita")]
            let (fused_inc, fused_combined) = (random_poly(&mut rng), random_poly(&mut rng));
            // One sample per degree: the RA product times the coefficient,
            // which is quadratic once the fused term is present.
            let degree = num_ra + if cfg!(feature = "akita") { 2 } else { 1 };
            let kernel = CycleKernel {
                progress: RoundProgress::new(GROUPS.ilog2() as usize + 1),
                degree,
                ra: LazyFoldedRa::Dense(ra.clone()),
                combined: EqPrefix::from_evals(combined.evals().to_vec()),
                #[cfg(feature = "akita")]
                fused_inc: LazyFusedInc::Prefix {
                    values: fused_inc.evals().to_vec(),
                    tail: F::zero(),
                },
                #[cfg(feature = "akita")]
                fused_combined: EqPrefix::from_evals(fused_combined.evals().to_vec()),
                output_openings: Vec::new(),
            };
            if num_ra == 4 {
                let expected: Vec<F> = (0..degree)
                    .map(|slot| {
                        let t = F::from_u64(if slot == 0 { 0 } else { slot as u64 + 1 });
                        (0..GROUPS)
                            .map(|y| {
                                let coefficient = at(&combined, y, t);
                                #[cfg(feature = "akita")]
                                let coefficient =
                                    coefficient + at(&fused_inc, y, t) * at(&fused_combined, y, t);
                                ra.iter().fold(coefficient, |p, poly| p * at(poly, y, t))
                            })
                            .sum()
                    })
                    .collect();
                assert_eq!(kernel.four_ra_evals(GROUPS), Some(expected));
            }
            let mut pairs = vec![(F::zero(), F::zero()); num_ra];
            for y in 0..GROUPS {
                let start: Vec<F> = (0..degree).map(|_| F::random(&mut rng)).collect();
                let mut acc = start.clone();
                kernel.accumulate_group(y, &mut acc, &mut pairs);
                for (slot, (acc, start)) in acc.iter().zip(&start).enumerate() {
                    let t = F::from_u64(if slot == 0 { 0 } else { slot as u64 + 1 });
                    let coefficient = at(&combined, y, t);
                    #[cfg(feature = "akita")]
                    let coefficient =
                        coefficient + at(&fused_inc, y, t) * at(&fused_combined, y, t);
                    let expected = ra
                        .iter()
                        .fold(coefficient, |product, poly| product * at(poly, y, t));
                    assert_eq!(*acc - *start, expected, "{num_ra} factors, slot {slot}");
                }
            }
        }
    }
    #[test]
    fn stepped_group_samples_match_recomputed_samples() {
        check_group_samples::<Fr>();
    }

    #[cfg(feature = "akita")]
    #[test]
    fn stepped_group_samples_match_recomputed_samples_fp128() {
        check_group_samples::<Prime128Offset6A23801F>();
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod grouped_cycle_tests {
    use super::*;
    use jolt_field::Fr;
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_poly::BindingOrder;
    #[cfg(feature = "akita")]
    use jolt_witness::witnesses::FusedInc;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn check<F: JoltField>(num_ra: usize, long_period: bool) {
        let log_n = if long_period { 17 } else { 16 };
        let n = 1 << log_n;
        let period = if long_period { 2064 } else { 31 };
        let mut rng = ChaCha20Rng::seed_from_u64(2187);
        let pcs: Vec<usize> = (0..n)
            .map(|j| if j < n - 17 { (j % period) * 7 } else { 0 })
            .collect();
        let rows = Arc::new(ConstantSuffix::from(
            pcs.iter()
                .map(|pc| {
                    InstructionCycleRow::new(
                        0,
                        None,
                        false,
                        *pc,
                        None,
                        #[cfg(feature = "akita")]
                        FusedInc::default(),
                    )
                })
                .collect::<Vec<_>>(),
        ));
        let tables: Vec<Vec<F>> = (0..num_ra)
            .map(|_| (0..16).map(|_| F::random(&mut rng)).collect())
            .collect();
        // The oracle constructs the original dense tables directly from PC bits.
        let mut dense: Vec<Polynomial<F>> = (0..num_ra)
            .map(|column| {
                Polynomial::new(
                    pcs.iter()
                        .map(|pc| tables[column][(pc >> (4 * (num_ra - 1 - column))) & 15])
                        .collect(),
                )
            })
            .collect();
        let source = BytecodePcChunks {
            prefix_len: rows.prefix_len().max(1),
            rows,
            bytecode_bits: 4 * num_ra,
            selectors: (0..num_ra)
                .map(|i| RaChunkSelector::new(i, num_ra, 4).unwrap())
                .collect(),
        };
        let plan = source.grouping_plan(n / 2, 1).unwrap();
        let mut cache = RepeatCache::with_slots(plan.slots);
        let mut collision = false;
        for y in 0..period {
            let entry = cache.entry(source.group_hash(y, 1));
            collision |= entry.is_some_and(|old| !source.same_group(old, y, 1));
            *entry = Some(y);
        }
        assert!(
            collision,
            "fixture must exercise a full-key collision check"
        );
        let mut combined = Polynomial::new((0..n).map(|_| F::random(&mut rng)).collect());
        #[cfg(feature = "akita")]
        let mut fused_inc = Polynomial::new((0..n).map(|_| F::random(&mut rng)).collect());
        #[cfg(feature = "akita")]
        let mut fused_combined = Polynomial::new((0..n).map(|_| F::random(&mut rng)).collect());
        let degree = num_ra + if cfg!(feature = "akita") { 2 } else { 1 };
        let mut kernel = CycleKernel {
            progress: RoundProgress::new(log_n),
            degree,
            ra: LazyFoldedRa::new(tables, source),
            combined: EqPrefix::from_evals(combined.evals().to_vec()),
            #[cfg(feature = "akita")]
            fused_inc: LazyFusedInc::Prefix {
                values: fused_inc.evals().to_vec(),
                tail: F::zero(),
            },
            #[cfg(feature = "akita")]
            fused_combined: EqPrefix::from_evals(fused_combined.evals().to_vec()),
            output_openings: Vec::new(),
        };
        for round in 0..=4 {
            let groups = combined.len() / 2;
            let grouped = kernel.grouped_evals(groups);
            assert_eq!(grouped.is_some(), round < if long_period { 3 } else { 4 });
            let product = kernel.four_ra_evals(groups);
            assert_eq!(product.is_some(), num_ra == 4);
            // Fewer slots than PCs and a period that shifts against the
            // groups: PCs share slots, and groups that start alike differ.
            let by_first_pc = match &kernel.ra {
                LazyFoldedRa::Lazy { source, width, .. } => Some(kernel.merged_evals(
                    source,
                    *width,
                    groups,
                    CycleGrouping {
                        slots: 64,
                        ..CycleGrouping::by_first_pc(source.bytecode_bits, groups)
                    },
                )),
                _ => None,
            };
            assert_eq!(by_first_pc.is_some(), round < 4);
            let at = |poly: &Polynomial<F>, y: usize, t: F| {
                let (lo, hi) = pair(poly, y);
                lo + t * (hi - lo)
            };
            for slot in 0..degree {
                let t = F::from_u64(if slot == 0 { 0 } else { slot as u64 + 1 });
                let expected: F = (0..groups)
                    .map(|y| {
                        let coefficient = at(&combined, y, t);
                        #[cfg(feature = "akita")]
                        let coefficient =
                            coefficient + at(&fused_inc, y, t) * at(&fused_combined, y, t);
                        dense
                            .iter()
                            .fold(coefficient, |acc, poly| acc * at(poly, y, t))
                    })
                    .sum();
                if let Some(actual) = &grouped {
                    assert_eq!(actual[slot], expected, "grouped round {round}, slot {slot}");
                }
                if let Some(actual) = &product {
                    assert_eq!(actual[slot], expected, "product round {round}, slot {slot}");
                }
                if let Some(actual) = &by_first_pc {
                    assert_eq!(
                        actual[slot], expected,
                        "first PC round {round}, slot {slot}"
                    );
                }
            }
            let challenge = match round {
                0 => F::zero(),
                1 => F::one(),
                _ => F::random(&mut rng),
            };
            kernel.bind(challenge);
            combined.bind_with_order(challenge, BindingOrder::LowToHigh);
            for poly in &mut dense {
                poly.bind_with_order(challenge, BindingOrder::LowToHigh);
            }
            #[cfg(feature = "akita")]
            {
                fused_inc.bind_with_order(challenge, BindingOrder::LowToHigh);
                fused_combined.bind_with_order(challenge, BindingOrder::LowToHigh);
            }
        }
    }

    #[test]
    fn long_period_pc_groups_preserve_independent_coefficients() {
        check::<Fr>(4, true);
        #[cfg(feature = "akita")]
        check::<Prime128Offset6A23801F>(4, true);
    }

    #[test]
    fn repeated_pc_groups_preserve_independent_coefficients() {
        for num_ra in [2, 4] {
            check::<Fr>(num_ra, false);
            #[cfg(feature = "akita")]
            check::<Prime128Offset6A23801F>(num_ra, false);
        }
    }
}
