use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::{JoltDerivedId, RamValCheckPublic};
use jolt_openings::CommitmentScheme;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::ram_val_check::{RamValCheck, RamValCheckOutputClaims};
use jolt_witness::JoltWitnessPlane;
use rayon::prelude::*;

use super::deferred::DeferredKernel;
use super::solinas::{MetalError, RamValIncrementChunk, RamValSequence, RamValSequenceInput};
use super::spartan_product::metal_error;
use super::MetalBackend;
use crate::optimized::ram_trace::{validate_addresses, RamAccessColumns};
use crate::optimized::support::{pin_derived_term, triple_product_round_evals, RoundProgress};
use crate::optimized::OptimizedBackend;
use crate::reference::views::eq_table;
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

const MIN_GPU_LOG_T: usize = 20;
const MAX_GPU_LOG_T: usize = 30;
const MAX_GPU_RAM_LOG_K: usize = 20;
const MIN_GPU_INCREMENTS: usize = 1 << 20;
const MIN_GPU_INCREMENT_DENOM: usize = 64;
const PRECHECK_MIN_PREFIX: usize = 1 << 22;
const PRECHECK_STRIDE_CYCLES: usize = 1024;
const PRECHECK_BLOCK_CYCLES: usize = 16;
const PRECHECK_DENSITY_DENOM: usize = 128;
const BLOCK32_WIDTH: usize = 32;
const EXTRACT_CHUNK_BLOCKS32: usize = 256;

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    if let Err(error) = metal.context.prewarm_ram_val_pipelines() {
        tracing::warn!(%error, "Metal RAM value-check pipeline prewarm failed");
    }
    backend.ram_val_check = Box::new(metal.clone());
}

impl PrepareKernel<AkitaField, RamValCheck<AkitaField>> for MetalBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RamValCheck<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RamValCheck<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let log_t = inputs.relation.trace_dimensions().log_t();
        let ram_log_k = inputs.relation.ram_log_k();
        let ram_val_point = &inputs.points.ram_val;
        if ram_val_point.len() != ram_log_k + log_t {
            return Err(KernelError::InvariantViolation {
                reason: "RAM value-check input point has the wrong variable count",
            });
        }
        let (r_address, r_cycle) = ram_val_point.split_at(ram_log_k);
        let columns = RamAccessColumns::collect_full(session, witness, log_t)?;
        validate_addresses(&columns.addresses, 1usize << ram_log_k)?;

        let rounds = inputs.relation.rounds();
        let r_address = r_address.to_vec();
        let r_cycle = r_cycle.to_vec();
        let gamma = inputs.challenges.gamma;
        let context = Arc::clone(&self.context);

        DeferredKernel::spawn(rounds, move || {
            let eq_address = eq_table(&r_address);
            let rows = 1usize << log_t;
            if (MIN_GPU_LOG_T..=MAX_GPU_LOG_T).contains(&log_t)
                && ram_log_k <= MAX_GPU_RAM_LOG_K
                && has_dense_ram_writes(rows, &columns)
            {
                let (live_blocks32, increment_count, chunks) =
                    extract_increment_chunks(log_t, &columns);
                if increment_count >= MIN_GPU_INCREMENTS
                    && increment_count.saturating_mul(MIN_GPU_INCREMENT_DENOM) >= rows
                    && live_blocks32 > 0
                {
                    match context.prepare_ram_val_sequence(&RamValSequenceInput {
                        rows,
                        addresses: columns.addresses.prefix(),
                        live_blocks32,
                        increment_count,
                        chunks: &chunks,
                        eq_address: &eq_address,
                        r_cycle: &r_cycle,
                        gamma,
                    }) {
                        Ok(sequence) => {
                            drop(chunks);
                            drop(columns);
                            return Ok(Box::new(MetalRamValCheck::new(log_t, sequence)) as Box<_>);
                        }
                        Err(error)
                            if error.is_capacity_error()
                                || matches!(
                                    error,
                                    MetalError::UnsupportedRamRaExecutionWidth { .. }
                                ) => {}
                        Err(error) => {
                            return Err(KernelError::SumcheckKernel(metal_error(&error)));
                        }
                    }
                }
            }
            Ok(OptimizedBackend::ram_val_check_sparse_from_columns(
                log_t,
                &columns,
                &eq_address,
                &r_cycle,
                gamma,
            ))
        })
    }
}

fn has_dense_ram_writes(rows: usize, columns: &RamAccessColumns) -> bool {
    let value_prefix = columns.value_prefix_len().min(rows);
    if value_prefix < MIN_GPU_INCREMENTS
        || value_prefix.saturating_mul(MIN_GPU_INCREMENT_DENOM) < rows
    {
        return false;
    }
    if value_prefix < PRECHECK_MIN_PREFIX {
        return true;
    }
    let pre = columns.pre_values.as_slice();
    let post = columns.post_values.as_slice();
    let num_windows = value_prefix / PRECHECK_STRIDE_CYCLES;
    if num_windows == 0 {
        return true;
    }
    let sampled_writes: usize = (0..num_windows)
        .into_par_iter()
        .map(|window| {
            let base = window * PRECHECK_STRIDE_CYCLES;
            let end = (base + PRECHECK_BLOCK_CYCLES).min(value_prefix);
            (base..end)
                .filter(|&c| pre.get(c).copied().unwrap_or(0) != post.get(c).copied().unwrap_or(0))
                .count()
        })
        .sum();
    sampled_writes.saturating_mul(PRECHECK_DENSITY_DENOM) >= num_windows * PRECHECK_BLOCK_CYCLES
}

fn extract_increment_chunks(
    log_t: usize,
    columns: &RamAccessColumns,
) -> (usize, usize, Vec<RamValIncrementChunk>) {
    let rows = 1usize << log_t;
    let value_prefix = columns.value_prefix_len().min(rows);
    let addr_prefix = columns.addresses.prefix().len().min(rows);
    let live_blocks32 = value_prefix.max(addr_prefix).div_ceil(BLOCK32_WIDTH);
    if value_prefix == 0 {
        return (live_blocks32, 0, Vec::new());
    }
    let chunk_cycles = EXTRACT_CHUNK_BLOCKS32 * BLOCK32_WIDTH;
    let num_chunks = value_prefix.div_ceil(chunk_cycles);
    let pre = columns.pre_values.as_slice();
    let post = columns.post_values.as_slice();

    let chunks: Vec<RamValIncrementChunk> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start_cycle = chunk_idx * chunk_cycles;
            let end_cycle = (start_cycle + chunk_cycles).min(value_prefix);
            let blocks_in_chunk = (end_cycle - start_cycle).div_ceil(BLOCK32_WIDTH);
            let mut cycles_and_sign = Vec::new();
            let mut magnitudes = Vec::new();
            let mut block32_counts = vec![0u32; blocks_in_chunk];
            for (local_block, count_slot) in block32_counts.iter_mut().enumerate() {
                let block_start = start_cycle + local_block * BLOCK32_WIDTH;
                let block_end = (block_start + BLOCK32_WIDTH).min(end_cycle);
                let mut count = 0u32;
                for cycle in block_start..block_end {
                    let pre_val = pre.get(cycle).copied().unwrap_or(0);
                    let post_val = post.get(cycle).copied().unwrap_or(0);
                    if pre_val != post_val {
                        let sign_bit = if post_val < pre_val { 1u32 << 31 } else { 0u32 };
                        cycles_and_sign.push((cycle as u32) | sign_bit);
                        magnitudes.push(pre_val.abs_diff(post_val));
                        count += 1;
                    }
                }
                *count_slot = count;
            }
            RamValIncrementChunk {
                first_block32: start_cycle / BLOCK32_WIDTH,
                cycles_and_sign,
                magnitudes,
                block32_counts,
            }
        })
        .collect();

    let increment_count = chunks.iter().map(|chunk| chunk.cycles_and_sign.len()).sum();
    (live_blocks32, increment_count, chunks)
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum RamValState {
    Device(Box<RamValSequence>),
    HostTail([Vec<AkitaField>; 3]),
    Finished([AkitaField; 3]),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalRamValCheck {
    progress: RoundProgress,
    state: RamValState,
}

impl MetalRamValCheck {
    fn new(log_t: usize, sequence: RamValSequence) -> Self {
        Self {
            progress: RoundProgress::new(log_t),
            state: RamValState::Device(Box::new(sequence)),
        }
    }

    fn bind_dense_in_place(values: &mut Vec<AkitaField>, challenge: AkitaField) {
        let half = values.len() / 2;
        for index in 0..half {
            let low = values[2 * index];
            values[index] = low + challenge * (values[2 * index + 1] - low);
        }
        values.truncate(half);
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalRamValCheck {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        match &self.state {
            RamValState::Device(_) => RoundExecutionDomain::Accelerator,
            RamValState::HostTail(_) | RamValState::Finished(_) => RoundExecutionDomain::Host,
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        _round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        let evals = match &mut self.state {
            RamValState::Device(sequence) => {
                let evals = match bind {
                    Some(challenge) => {
                        let evals = sequence
                            .bind_and_message(challenge)
                            .map_err(|error| metal_error(&error))?;
                        self.progress.advance();
                        evals
                    }
                    None => sequence.message().map_err(|error| metal_error(&error))?,
                };
                if let Some(tail) = sequence
                    .read_dense_tail_if_small()
                    .map_err(|error| metal_error(&error))?
                {
                    self.state = RamValState::HostTail(tail);
                }
                evals
            }
            RamValState::HostTail([inc, ra, lt]) => {
                if let Some(challenge) = bind {
                    for table in [&mut *inc, &mut *ra, &mut *lt] {
                        Self::bind_dense_in_place(table, challenge);
                    }
                    self.progress.advance();
                }
                triple_product_round_evals(
                    inc.len() / 2,
                    |y| (inc[2 * y], inc[2 * y + 1]),
                    |y| (ra[2 * y], ra[2 * y + 1]),
                    |y| (lt[2 * y], lt[2 * y + 1]),
                )
            }
            RamValState::Finished(_) => {
                return Err(SumcheckKernelError::ComputeBackend {
                    backend: "metal",
                    message: "RAM value-check prove_round called after finish_rounds".to_owned(),
                });
            }
        };
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        let RamValState::HostTail([inc, ra, lt]) = &self.state else {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM value-check finish_rounds requires active host tail".to_owned(),
            });
        };
        if inc.len() != 2 || ra.len() != 2 || lt.len() != 2 {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM value-check host tail requires two elements at finish_rounds"
                    .to_owned(),
            });
        }
        let final_values = [
            inc[0] + bind * (inc[1] - inc[0]),
            ra[0] + bind * (ra[1] - ra[0]),
            lt[0] + bind * (lt[1] - lt[0]),
        ];
        self.state = RamValState::Finished(final_values);
        self.progress.advance();
        Ok(())
    }
}

impl SumcheckKernel<AkitaField> for MetalRamValCheck {
    type Relation = RamValCheck<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<AkitaField>, SumcheckKernelError<AkitaField>> {
        self.progress.require_complete()?;
        let RamValState::Finished([ram_inc, ram_ra, _]) = self.state else {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM value-check output_claims called before finish_rounds".to_owned(),
            });
        };
        Ok(RamValCheckOutputClaims {
            untrusted_advice: inputs.untrusted_advice,
            trusted_advice: inputs.trusted_advice,
            program_image: inputs.program_image,
            ram_ra,
            ram_inc,
        })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.progress.require_complete()?;
        let RamValState::Finished([_, _, lt_final]) = self.state else {
            return Err(SumcheckKernelError::ComputeBackend {
                backend: "metal",
                message: "RAM value-check validate_derived_tables called before finish_rounds"
                    .to_owned(),
            });
        };
        pin_derived_term(
            relation,
            JoltDerivedId::from(RamValCheckPublic::LtCyclePlusGamma),
            input_points,
            output_points,
            challenges,
            lt_final,
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::geometry::ram::RamValCheckInit;
    use jolt_claims::protocols::jolt::relations::ram::{
        RamValCheckChallenges, RamValCheckInputClaims,
    };
    use jolt_field::{Ring as _, Zero as _};
    use jolt_sumcheck::SumcheckError;

    use super::*;
    use crate::metal::solinas::SolinasMetal;
    use crate::optimized::ram_trace::RamAddresses;
    use crate::optimized::testing::{ram_fixture, FixtureShape, RamOp};
    use crate::ReferenceBackend;

    fn akita_point(len: usize, seed: u64) -> Vec<AkitaField> {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let lo = s;
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                AkitaField::from_u128((u128::from(s) << 64) | u128::from(lo))
            })
            .collect()
    }

    fn check_kernels_equal(
        mut expected: Box<dyn SumcheckKernel<AkitaField, Relation = RamValCheck<AkitaField>>>,
        mut actual: Box<dyn SumcheckKernel<AkitaField, Relation = RamValCheck<AkitaField>>>,
        inputs: ProverInputs<'_, AkitaField, RamValCheck<AkitaField>>,
        binds: &[AkitaField],
        initial_claim: AkitaField,
    ) {
        let mut claim = initial_claim;
        let mut bind = None;
        for (round, &challenge) in binds.iter().enumerate() {
            let exp_poly = expected.prove_round(bind, round, claim).unwrap();
            let act_poly = actual.prove_round(bind, round, claim).unwrap();
            assert_eq!(
                act_poly.coefficients(),
                exp_poly.coefficients(),
                "round {round}"
            );
            claim = exp_poly.evaluate(challenge);
            bind = Some(challenge);
        }
        let last = *binds.last().unwrap();
        expected.finish_rounds(last).unwrap();
        actual.finish_rounds(last).unwrap();
        let (exp_out, act_out) = (
            expected.output_claims(inputs.claims).unwrap(),
            actual.output_claims(inputs.claims).unwrap(),
        );
        assert_eq!(
            (act_out.ram_ra, act_out.ram_inc),
            (exp_out.ram_ra, exp_out.ram_inc)
        );
        let mut r_cycle_out = binds.to_vec();
        r_cycle_out.reverse();
        let out_points = RamValCheckOutputClaims {
            untrusted_advice: None,
            trusted_advice: None,
            program_image: None,
            ram_ra: [inputs.points.ram_val_final.clone(), r_cycle_out.clone()].concat(),
            ram_inc: r_cycle_out,
        };
        actual
            .validate_derived_tables(
                inputs.relation,
                inputs.points,
                &out_points,
                inputs.challenges,
            )
            .unwrap();
    }

    #[test]
    fn metal_ram_val_sequence_matches_reference_across_even_odd_and_dense_handoff() {
        let context = SolinasMetal::for_akita().unwrap();
        for (log_t, log_k, seed) in [
            (10usize, 4usize, 0x101u64),
            (16, 7, 0x404), // The dense table crosses the 1024-element CPU cutoff.
            (17, 6, 0x505),
        ] {
            let (cycles, k) = (1usize << log_t, 1usize << log_k);
            let active = (cycles * 3) / 4;
            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
            let mut ops = Vec::with_capacity(active + 100);
            for cycle in 0..active {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let word = ((state >> 20) as usize % k) as u64;
                ops.push(match cycle % 7 {
                    0 => RamOp::Write { word, post: state },
                    1 => RamOp::Read { word },
                    2 => RamOp::Write {
                        word,
                        post: u64::MAX,
                    },
                    3 => RamOp::Write { word, post: 0 },
                    4 => RamOp::Write {
                        word: (word + 1) % k as u64,
                        post: 1,
                    },
                    _ => RamOp::None,
                });
            }
            let witness = ram_fixture(FixtureShape { log_t, ram_k: k }, Vec::new(), ops);
            let r_address = akita_point(log_k, seed);
            let r_cycle = akita_point(log_t, seed ^ 0x11);
            let gamma = akita_point(1, seed ^ 0x22)[0];
            let binds = akita_point(log_t, seed ^ 0x33);
            let relation = RamValCheck::<AkitaField>::new(
                TraceDimensions::new(log_t),
                log_k,
                RamValCheckInit::full(AkitaField::zero()),
            );
            let claims = RamValCheckInputClaims {
                ram_val: AkitaField::zero(),
                ram_val_final: AkitaField::zero(),
                untrusted_advice: None,
                trusted_advice: None,
                program_image: None,
            };
            let points = RamValCheckInputClaims::<Vec<AkitaField>> {
                ram_val: [r_address.clone(), r_cycle.clone()].concat(),
                ram_val_final: r_address.clone(),
                untrusted_advice: None,
                trusted_advice: None,
                program_image: None,
            };
            let challenges = RamValCheckChallenges { gamma };
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let mut probe = PrepareKernel::<AkitaField, _>::prepare(
                &ReferenceBackend,
                &mut ProofSession::default(),
                &witness,
                inputs(),
            )
            .unwrap();
            let initial_claim = match probe.prove_round(None, 0, AkitaField::zero()) {
                Err(SumcheckKernelError::Sumcheck(SumcheckError::RoundCheckFailed {
                    actual,
                    ..
                })) => actual,
                Ok(_) => AkitaField::zero(),
                Err(error) => unreachable!("unexpected probe error: {error}"),
            };
            let ref_kernel = PrepareKernel::<AkitaField, _>::prepare(
                &ReferenceBackend,
                &mut ProofSession::default(),
                &witness,
                inputs(),
            )
            .unwrap();
            let columns = RamAccessColumns::collect_full::<AkitaField>(
                &mut ProofSession::default(),
                &witness,
                log_t,
            )
            .unwrap();
            let eq_address = eq_table(&r_address);
            let (live_blocks32, increment_count, chunks) =
                extract_increment_chunks(log_t, &columns);
            let sequence = context
                .prepare_ram_val_sequence(&RamValSequenceInput {
                    rows: cycles,
                    addresses: columns.addresses.prefix(),
                    live_blocks32,
                    increment_count,
                    chunks: &chunks,
                    eq_address: &eq_address,
                    r_cycle: &r_cycle,
                    gamma,
                })
                .unwrap();
            let gpu_kernel = Box::new(MetalRamValCheck::new(log_t, sequence));
            assert_eq!(
                gpu_kernel.execution_domain(),
                RoundExecutionDomain::Accelerator
            );
            check_kernels_equal(ref_kernel, gpu_kernel, inputs(), &binds, initial_claim);
        }
    }

    #[test]
    fn extract_increment_chunks_and_short_addr_prefix_match_cpu() {
        let (log_t, log_k) = (10usize, 3usize);
        let rows = 1usize << log_t;
        let mut addresses = vec![u32::MAX; rows];
        (addresses[3], addresses[31], addresses[32]) = (2, 5, 0);
        let mut pre_values = vec![0u64; 100];
        let mut post_values = vec![0u64; 100];
        (pre_values[3], post_values[3]) = (0, u64::MAX);
        (pre_values[31], post_values[31]) = (u64::MAX, 0);
        (pre_values[70], post_values[70]) = (42, 17);
        let columns = RamAccessColumns {
            addresses: Arc::new(RamAddresses::from(addresses)),
            pre_values,
            post_values,
            first_accesses: None,
        };
        assert!(!has_dense_ram_writes(rows, &columns));
        let (live_blocks32, increment_count, chunks) = extract_increment_chunks(log_t, &columns);
        assert_eq!(increment_count, 3);
        let r_address = akita_point(log_k, 0x999);
        let r_cycle = akita_point(log_t, 0x888);
        let gamma = akita_point(1, 0x777)[0];
        let binds = akita_point(log_t, 0x666);
        let eq_address = eq_table(&r_address);
        let relation = RamValCheck::<AkitaField>::new(
            TraceDimensions::new(log_t),
            log_k,
            RamValCheckInit::full(AkitaField::zero()),
        );
        let claims = RamValCheckInputClaims {
            ram_val: AkitaField::zero(),
            ram_val_final: AkitaField::zero(),
            untrusted_advice: None,
            trusted_advice: None,
            program_image: None,
        };
        let points = RamValCheckInputClaims::<Vec<AkitaField>> {
            ram_val: [r_address.clone(), r_cycle.clone()].concat(),
            ram_val_final: r_address,
            untrusted_advice: None,
            trusted_advice: None,
            program_image: None,
        };
        let challenges = RamValCheckChallenges { gamma };
        let cpu = OptimizedBackend::ram_val_check_sparse_from_columns(
            log_t,
            &columns,
            &eq_address,
            &r_cycle,
            gamma,
        );
        let seq = SolinasMetal::for_akita()
            .unwrap()
            .prepare_ram_val_sequence(&RamValSequenceInput {
                rows,
                addresses: columns.addresses.prefix(),
                live_blocks32,
                increment_count,
                chunks: &chunks,
                eq_address: &eq_address,
                r_cycle: &r_cycle,
                gamma,
            })
            .unwrap();
        check_kernels_equal(
            cpu,
            Box::new(MetalRamValCheck::new(log_t, seq)),
            ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            },
            &binds,
            AkitaField::zero(),
        );
    }

    #[test]
    fn extract_increment_chunks_and_precheck_handle_jagged_value_prefixes() {
        let log_t = 10usize;
        let rows = 1usize << log_t;
        let addresses = vec![0u32; rows];
        let columns = RamAccessColumns {
            addresses: Arc::new(RamAddresses::from(addresses)),
            pre_values: vec![0u64, 5, 10],
            post_values: vec![0u64, 5, 10, 42, 99],
            first_accesses: None,
        };
        assert!(!has_dense_ram_writes(rows, &columns));
        let (live_blocks32, increment_count, chunks) = extract_increment_chunks(log_t, &columns);
        assert_eq!(live_blocks32, rows / 32);
        assert_eq!(increment_count, 2);
        assert_eq!(chunks[0].cycles_and_sign, vec![3u32, 4u32]);
        assert_eq!(chunks[0].magnitudes, vec![42u64, 99u64]);
    }
}
