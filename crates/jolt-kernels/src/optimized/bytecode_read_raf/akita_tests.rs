#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;
use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::bytecode::{
    BytecodeReadRafDimensions, LATTICE_FUSED_INC_STAGES,
};
use jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::COMMITTED_BYTECODE_VALUES;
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
use jolt_witness::{ProgramSource, TraceBackend};

use super::*;
use crate::optimized::booleanity::testing::{
    mixed_rows, with_booleanity_backend, with_halting_backend, with_trace_backend, Halt,
};
use crate::optimized::parity::{probe_input_claim, run_lockstep, synthetic_point};
use crate::optimized::streaming::DenseCap;
use crate::ReferenceBackend;

type AddressSlot = dyn PrepareKernel<Fr, BytecodeReadRafAddressPhase<Fr>>;

fn read_raf_dimensions(
    backend: &TraceBackend,
    base_dimensions: BooleanityDimensions,
) -> BytecodeReadRafDimensions {
    let bytecode_len = backend.program_preprocessing().bytecode.bytecode.len();
    BytecodeReadRafDimensions::new(
        base_dimensions.log_t,
        bytecode_len.ilog2() as usize,
        base_dimensions.layout.bytecode(),
    )
}

fn address_parity(log_t: usize, log_k_chunk: u8, committed_program: bool, kernel: &AddressSlot) {
    with_booleanity_backend(log_t, log_k_chunk, |backend, base_dimensions| {
        let dimensions = read_raf_dimensions(backend, base_dimensions);
        address_parity_on(backend, dimensions, committed_program, kernel);
    });
}

fn address_case(
    dimensions: BytecodeReadRafDimensions,
    committed_program: bool,
) -> (
    BytecodeReadRafAddressPhase<Fr>,
    BytecodeReadRafAddressPhaseChallenges<Fr>,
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
    (relation, challenges)
}

fn address_parity_on(
    backend: &dyn JoltWitnessPlane<Fr>,
    dimensions: BytecodeReadRafDimensions,
    committed_program: bool,
    kernel: &AddressSlot,
) {
    let (relation, challenges) = address_case(dimensions, committed_program);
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
    let mut optimized = kernel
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
            COMMITTED_BYTECODE_VALUES
        } else {
            0
        }
    );
}

type CycleSlot = dyn PrepareKernel<Fr, BytecodeReadRafCycle<Fr>>;

fn cycle_parity(log_t: usize, log_k_chunk: u8, kernel: &CycleSlot) {
    with_booleanity_backend(log_t, log_k_chunk, |backend, base_dimensions| {
        cycle_parity_on(backend, base_dimensions, kernel);
    });
}

/// The cycle-phase relation the parity cases prove over a backend, with its
/// inputs.
struct CycleCase<F: JoltField> {
    relation: BytecodeReadRafCycle<F>,
    challenges: BytecodeReadRafCyclePhaseCommittedChallenges<F>,
    claims: BytecodeReadRafInputClaims<F>,
    points: BytecodeReadRafInputClaims<Vec<F>>,
}

impl<F: JoltField> CycleCase<F> {
    fn new(backend: &TraceBackend, base_dimensions: BooleanityDimensions) -> Self {
        let log_t = base_dimensions.log_t;
        let program = backend.program_preprocessing();
        let dimensions = read_raf_dimensions(backend, base_dimensions);
        let point = |len: usize, seed: u64| {
            (0..len as u64)
                .map(|index| {
                    F::from_u64(
                        seed.wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(index * 2 + 3),
                    )
                })
                .collect::<Vec<_>>()
        };
        let stage_cycle_points = std::array::from_fn(|stage| point(log_t, 11 + stage as u64));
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
        let field_read_write_point = point(FIELD_REGISTERS_LOG_K + log_t, 41);
        #[cfg(feature = "field-inline")]
        let field_val_evaluation_point = point(FIELD_REGISTERS_LOG_K + log_t, 43);
        let relation = BytecodeReadRafCycle::full(BytecodeReadRafCycleInputs {
            dimensions,
            r_address: point(dimensions.log_k(), 19),
            stage_cycle_points,
            entry_bytecode_index: 0,
            committed_chunk_bits: base_dimensions.log_k_chunk,
            table_fold: Some(BytecodeReadRafTableFoldInputs {
                bytecode: &program.bytecode.bytecode,
                register_read_write_point: &point(REGISTER_ADDRESS_BITS, 23),
                register_val_evaluation_point: &point(REGISTER_ADDRESS_BITS, 29),
                stage_gammas: std::array::from_fn(|stage| stage_gammas[stage].as_slice()),
            }),
            // All-inactive and well-formed, mirroring `run_pair`: the composed
            // reference cycle kernel folds the field-inline rows (all zero) at
            // these points, so parity with the optimized kernel holds.
            #[cfg(feature = "field-inline")]
            field_inline: FieldInlineBytecodeFold {
                read_write_address: field_read_write_point[..FIELD_REGISTERS_LOG_K].to_vec(),
                read_write_cycle: field_read_write_point[FIELD_REGISTERS_LOG_K..].to_vec(),
                val_evaluation_address: field_val_evaluation_point[..FIELD_REGISTERS_LOG_K]
                    .to_vec(),
                val_evaluation_cycle: field_val_evaluation_point[FIELD_REGISTERS_LOG_K..].to_vec(),
                gammas:
                    jolt_verifier::stages::field_inline_bytecode::field_inline_stage_gamma_powers(
                        &address_challenges,
                    ),
            },
        })
        .unwrap();
        Self {
            relation,
            challenges: BytecodeReadRafCyclePhaseCommittedChallenges {
                gamma: F::from_u64(31),
            },
            claims: BytecodeReadRafInputClaims::<F>::default(),
            points: BytecodeReadRafInputClaims::<Vec<F>>::default(),
        }
    }

    fn inputs(&self) -> ProverInputs<'_, F, BytecodeReadRafCycle<F>> {
        ProverInputs {
            relation: &self.relation,
            claims: &self.claims,
            points: &self.points,
            challenges: &self.challenges,
        }
    }
}

/// The cap the streaming cycle kernel's dense tables, its RA factors, its
/// two coefficient tables and the fused increment, first fit together after
/// `depth` binds.
fn cap_at(relation: &BytecodeReadRafCycle<Fr>, depth: usize) -> DenseCap {
    let tables = relation.dimensions().num_committed_ra_polys() + 3;
    DenseCap {
        bytes: tables * size_of::<Fr>(),
        per_rows: 1 << depth,
    }
}

/// The streaming cycle kernel under [`cap_at`] this many binds.
struct StreamingFilledAt(usize);

impl PrepareKernel<Fr, BytecodeReadRafCycle<Fr>> for StreamingFilledAt {
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Fr>,
        inputs: ProverInputs<'_, Fr, BytecodeReadRafCycle<Fr>>,
    ) -> Result<Box<dyn SumcheckKernel<Fr, Relation = BytecodeReadRafCycle<Fr>>>, KernelError<Fr>>
    {
        let cap = cap_at(inputs.relation, self.0);
        Ok(Box::new(CycleKernel::streaming(witness, &inputs, cap)?))
    }
}

fn cycle_parity_on(
    backend: &TraceBackend,
    base_dimensions: BooleanityDimensions,
    kernel: &CycleSlot,
) {
    let case = CycleCase::new(backend, base_dimensions);
    let mut session = ProofSession::default();
    let mut reference = ReferenceBackend
        .prepare(&mut session, backend, case.inputs())
        .unwrap();
    let mut optimized = kernel
        .prepare(&mut session, backend, case.inputs())
        .unwrap();

    let claim = probe_input_claim(reference.as_mut());
    run_lockstep(
        reference.as_mut(),
        optimized.as_mut(),
        claim,
        &synthetic_point(base_dimensions.log_t, 211),
    );
    assert_eq!(
        reference.output_claims(&case.claims).unwrap(),
        optimized.output_claims(&case.claims).unwrap()
    );
}

#[cfg(feature = "field-inline")]
fn address_parity_with_active_field_inline(kernel: &AddressSlot) {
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
        address_parity_on(backend, dimensions, true, kernel);
    });
}

#[cfg(feature = "field-inline")]
#[test]
fn bytecode_address_matches_reference_with_active_field_inline() {
    address_parity_with_active_field_inline(&OptimizedBytecodeReadRafAddress);
}

#[cfg(feature = "field-inline")]
#[test]
fn streaming_address_matches_reference_with_active_field_inline() {
    address_parity_with_active_field_inline(&StreamingBytecodeReadRafAddress);
}

#[test]
fn bytecode_cycle_matches_reference_k16() {
    cycle_parity(2, 4, &OptimizedBytecodeReadRafCycle);
}

#[test]
fn bytecode_cycle_with_padding_matches_reference_through_materialization() {
    for chunk in [4, 8] {
        cycle_parity(6, chunk, &OptimizedBytecodeReadRafCycle);
    }
}

#[test]
fn bytecode_cycle_matches_reference_k256() {
    cycle_parity(3, 8, &OptimizedBytecodeReadRafCycle);
}

/// 4 of 4 cycles leave no padding suffix and 4 of 64 leave one; 1,500 of
/// 2,048 and 6,000 of 8,192 leave one that starts inside a pair row of the
/// later streamed rounds, and 2,048 of 2,048 fill their domain; an empty
/// trace is all suffix, and the kernel still visits cycle 0's pair row, for
/// its entry term. The kernel fills its dense tables at the bind the
/// production cap selects, the last on a shorter domain, and under caps that
/// select the fourth bind, one between and the last two, which leave two
/// entries and one per table. Every streamed round gathers the fused
/// increment from the resident rows.
#[test]
fn streaming_cycle_matches_reference_over_resident_rows() {
    for (log_t, chunk) in [(2, 4), (6, 4), (6, 8)] {
        cycle_parity(log_t, chunk, &StreamingBytecodeReadRafCycle);
        for depth in 4..=log_t {
            cycle_parity(log_t, chunk, &StreamingFilledAt(depth));
        }
    }
    for (log_t, rows) in [
        (11, mixed_rows(1500)),
        (11, mixed_rows(2048)),
        (13, mixed_rows(6000)),
        (2, Vec::new()),
    ] {
        with_trace_backend(log_t, 4, rows, |backend, base_dimensions| {
            cycle_parity_on(backend, base_dimensions, &StreamingBytecodeReadRafCycle);
            if log_t == 11 {
                for depth in [4, 7, log_t - 1, log_t] {
                    cycle_parity_on(backend, base_dimensions, &StreamingFilledAt(depth));
                }
            }
        });
    }
}

/// A one-cycle domain has no round: the streaming cycle kernel holds its RA
/// factor dense from the start, takes the fused increment of its cycle, a
/// load that changes `rd`, as the rows' suffix value, and opens the reference
/// kernel's claims.
#[test]
fn streaming_cycle_serves_a_one_cycle_domain() {
    with_trace_backend(0, 4, mixed_rows(1), |backend, base_dimensions| {
        let case = CycleCase::new(backend, base_dimensions);
        let mut session = ProofSession::default();
        let slots: [&CycleSlot; 2] = [&ReferenceBackend, &StreamingBytecodeReadRafCycle];
        let [reference, streaming] = slots.map(|slot| {
            slot.prepare(&mut session, backend, case.inputs())
                .unwrap()
                .output_claims(&case.claims)
                .unwrap()
        });
        assert_eq!(reference, streaming);
    });
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_bytecode_omits_padding_through_bind_and_cpu_handoff() {
    use crate::metal::{BytecodeReadRafMetalConfig, MetalBackend, MetalConfig};
    use crate::JoltBackend;
    use jolt_akita::{AkitaField, AkitaScheme};
    use jolt_field::{Field, One, Zero};
    use jolt_sumcheck::RoundExecutionDomain;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    let metal = MetalBackend::new(MetalConfig {
        bytecode_read_raf: BytecodeReadRafMetalConfig {
            trace_cutoff_elements: 1,
            cutoff_elements: 64,
            ..BytecodeReadRafMetalConfig::default()
        },
        ..MetalConfig::default()
    })
    .unwrap();
    let backend = JoltBackend::<AkitaField, AkitaScheme>::optimized().with_metal_compute(&metal);
    let log_t = 11;
    let mut rng = ChaCha20Rng::seed_from_u64(822);
    for rows in [1, 1503, 2048] {
        with_trace_backend(log_t, 4, mixed_rows(rows), |trace, dimensions| {
            let case = CycleCase::<AkitaField>::new(trace, dimensions);
            let random_binds: Vec<AkitaField> =
                (0..log_t).map(|_| AkitaField::random(&mut rng)).collect();
            for binds in [
                vec![AkitaField::zero(); log_t],
                vec![AkitaField::one(); log_t],
                random_binds,
            ] {
                let mut cpu = ReferenceBackend
                    .prepare(&mut ProofSession::default(), trace, case.inputs())
                    .unwrap();
                let mut gpu = backend
                    .bytecode_read_raf_cycle
                    .prepare(&mut ProofSession::default(), trace, case.inputs())
                    .unwrap();
                assert_eq!(gpu.execution_domain(), RoundExecutionDomain::Accelerator);
                let claim = probe_input_claim(cpu.as_mut());
                run_lockstep(cpu.as_mut(), gpu.as_mut(), claim, &binds);
                assert_eq!(
                    cpu.output_claims(&case.claims).unwrap(),
                    gpu.output_claims(&case.claims).unwrap(),
                );
            }
        });
    }
}

/// The streaming cycle kernel holds one coefficient in each coefficient
/// table, cycle 0's, and no table by cycle until the first bind at which its
/// RA factors, its two coefficient tables and the fused increment fit its
/// cap together: a cap one byte short of them after six binds fills at the
/// seventh. Over a padded trace that bind fills the tables for the bound
/// indices that hold a cycle before the padding.
#[test]
fn streaming_cycle_holds_no_table_until_its_tables_fit_the_cap() {
    with_trace_backend(11, 4, mixed_rows(1500), |backend, base_dimensions| {
        let case = CycleCase::new(backend, base_dimensions);
        let fits = cap_at(&case.relation, 6);
        let short = DenseCap {
            bytes: fits.bytes - 1,
            ..fits
        };
        for (cap, depth) in [(fits, 6), (short, 7)] {
            let mut kernel = CycleKernel::streaming(backend, &case.inputs(), cap).unwrap();
            for round in 0..depth {
                assert!(kernel.rows.lazy().is_none());
                assert_eq!(kernel.combined.prefix_len(), 1);
                assert_eq!(kernel.fused_combined.prefix_len(), 1);
                kernel.bind(Fr::from_u64(31 + round as u64)).unwrap();
            }
            let filled = 1500usize.div_ceil(1 << depth);
            let rows = kernel.rows.lazy().unwrap();
            assert_eq!(rows.ra.prefix_len(), filled);
            assert!(
                matches!(&rows.fused_inc, LazyFusedInc::Prefix { values, .. } if values.len() == filled)
            );
            assert_eq!(kernel.combined.prefix_len(), filled);
            assert_eq!(kernel.fused_combined.prefix_len(), filled);
        }
    });
}

#[test]
fn bytecode_address_matches_reference_k16() {
    address_parity(2, 4, false, &OptimizedBytecodeReadRafAddress);
}

#[test]
fn bytecode_address_matches_reference_k256_committed() {
    address_parity(3, 8, true, &OptimizedBytecodeReadRafAddress);
}

/// Runs that end at `jolt.success` and at `EBREAK`: 37 of 64 cycles and 1,500
/// of 2,048 leave padding after the halt, and 16 of 16 end at the halt on the
/// domain's last cycle. The default and streaming kernels of both phases
/// match the reference, the address phase in both program modes; the fused
/// stages weigh the halt's link write.
#[test]
fn bytecode_read_raf_matches_reference_on_runs_that_end_at_a_halt() {
    let address_kernels: [&AddressSlot; 2] = [
        &OptimizedBytecodeReadRafAddress,
        &StreamingBytecodeReadRafAddress,
    ];
    let cycle_kernels: [&CycleSlot; 2] = [
        &OptimizedBytecodeReadRafCycle,
        &StreamingBytecodeReadRafCycle,
    ];
    for halt in [Halt::Success, Halt::Panic] {
        for (log_t, len) in [(6, 37), (4, 16), (11, 1500)] {
            with_halting_backend(log_t, 4, len, halt, |backend, base_dimensions| {
                let dimensions = read_raf_dimensions(backend, base_dimensions);
                for kernel in address_kernels {
                    for committed_program in [false, true] {
                        address_parity_on(backend, dimensions, committed_program, kernel);
                    }
                }
                for kernel in cycle_kernels {
                    cycle_parity_on(backend, base_dimensions, kernel);
                }
            });
        }
    }
}

/// 4 of 64 cycles leave a padding suffix after a walk that ends inside a
/// block; 4 of 4 leave none.
#[test]
fn streaming_address_matches_reference_over_resident_rows() {
    for (log_t, committed_program) in [(6, true), (2, false)] {
        address_parity(
            log_t,
            4,
            committed_program,
            &StreamingBytecodeReadRafAddress,
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn early_pushforwards_covers_domain_and_prepare_rejects_out_of_domain_pc() {
    use jolt_witness::witnesses::FusedInc;

    use crate::optimized::instruction_read_raf::SharedInstructionRows;

    with_booleanity_backend(4, 4, |backend, base_dimensions| {
        let dimensions = read_raf_dimensions(backend, base_dimensions);
        let (addresses, cycles) = (1usize << dimensions.log_k(), 1usize << dimensions.log_t());
        let make_rows = |bad_pc: Option<usize>| {
            let mut reps: Vec<_> = (0..cycles)
                .map(|i| {
                    InstructionCycleRow::new(
                        i as u128,
                        None,
                        false,
                        i % addresses,
                        None,
                        FusedInc(1),
                    )
                })
                .collect();
            if let Some(pc) = bad_pc {
                reps[0] = InstructionCycleRow::new(0, None, false, pc, None, FusedInc(1));
            }
            Arc::new(ConstantSuffix::from(reps))
        };
        let make_early = |rows: &Arc<ConstantSuffix<InstructionCycleRow>>, seed: u64| {
            EarlyPushforwards::<Fr>::new(
                BytecodePushforwardSeed {
                    base: vec![synthetic_point(dimensions.log_t(), seed)],
                    weighted: vec![],
                },
                Arc::clone(rows),
            )
        };

        let (good_rows, distinct_rows) = (make_rows(None), make_rows(None));
        let early_good = make_early(&good_rows, 1);
        assert!(!early_good.covers_domain(&good_rows, addresses));
        early_good.start();
        let _ = early_good.finish();
        assert!(early_good.covers_domain(&good_rows, addresses));
        assert!(early_good.covers_domain(&good_rows, addresses * 2));
        assert!(!early_good.covers_domain(&distinct_rows, addresses));
        assert!(!early_good.covers_domain(&good_rows, addresses / 2));

        let bad_rows = make_rows(Some(addresses));
        let early_bad = Arc::new(make_early(&bad_rows, 2));
        early_bad.start();
        let _ = early_bad.finish();
        assert!(!early_bad.covers_domain(&bad_rows, addresses));

        let (relation, challenges) = address_case(dimensions, false);
        let claims = SumcheckInputClaims::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();
        let points = SumcheckInputPoints::<Fr, BytecodeReadRafAddressPhase<Fr>>::default();
        let mut session = ProofSession::default();
        session.park(SharedInstructionRows(bad_rows));
        session.park(early_bad);
        let result = OptimizedBytecodeReadRafAddress.prepare(
            &mut session,
            backend,
            ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            },
        );
        assert!(matches!(
            result,
            Err(KernelError::InvariantViolation {
                reason: "bytecode index outside the padded bytecode domain"
            })
        ));
    });
}

// Detached pushforward workers could retain trace storage after the proof ends.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn early_pushforwards_drop_joins_running_workers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::thread;
    use std::time::Duration;

    use jolt_witness::witnesses::FusedInc;

    let rows = Arc::new(ConstantSuffix::from(vec![InstructionCycleRow::new(
        0,
        None,
        false,
        0,
        None,
        FusedInc(0),
    )]));
    let early = EarlyPushforwards::<Fr>::new(
        BytecodePushforwardSeed {
            base: vec![],
            weighted: vec![],
        },
        rows,
    );
    let finished = Arc::new(AtomicBool::new(false));
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker_flag = Arc::clone(&finished);
    let handle = thread::spawn(move || {
        let _ = started_tx.send(());
        let _ = release_rx.recv();
        worker_flag.store(true, Ordering::Release);
        Ok(None)
    });
    early
        .running
        .lock()
        .unwrap()
        .push(EarlyJob::Running(handle));
    started_rx.recv().unwrap();

    let (dropped_tx, dropped_rx) = mpsc::channel();
    let dropper_flag = Arc::clone(&finished);
    let dropper = thread::spawn(move || {
        drop(early);
        let _ = dropped_tx.send(dropper_flag.load(Ordering::Acquire));
    });

    let saw_finished = match dropped_rx.recv_timeout(Duration::from_millis(20)) {
        Err(RecvTimeoutError::Timeout) => {
            let _ = release_tx.send(());
            dropped_rx.recv().unwrap()
        }
        Ok(done) => {
            let _ = release_tx.send(());
            assert!(
                done,
                "EarlyPushforwards::drop returned before running worker finished"
            );
            false
        }
        Err(RecvTimeoutError::Disconnected) => false,
    };
    dropper.join().unwrap();
    assert!(
        saw_finished,
        "EarlyPushforwards::drop must join running worker threads"
    );
}
