#![expect(clippy::unwrap_used, reason = "invalid test fixtures fail the test")]

use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::dimensions::{TraceDimensions, REGISTER_ADDRESS_BITS};
use jolt_claims::protocols::jolt::{JoltOneHotConfig, ReadWriteDimensions};
use jolt_cuda::AbiType;
use jolt_field::Ring;
use jolt_kernels::__device::Decline;
use jolt_kernels::ProverInputs;
use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
use jolt_program::preprocess::{BytecodePreprocessing, JoltProgramPreprocessing};
use jolt_riscv::{
    JoltInstructionKind as Kind, JoltInstructionRow, JoltTraceRow, NormalizedOperands, RamRead,
    RamWrite, RegisterRead, RegisterState, RegisterWrite, RV64IMAC_JOLT,
};
use jolt_verifier::stages::stage2::ram_read_write_checking::{
    RamReadWriteChallenges, RamReadWriteChecking,
};
use jolt_verifier::stages::stage3::instruction_input::{
    InstructionInput, InstructionInputChallenges,
};
use jolt_verifier::stages::stage3::registers_claim_reduction::{
    RegistersClaimReduction, RegistersClaimReductionChallenges, RegistersClaimReductionInputClaims,
};
use jolt_verifier::stages::stage4::registers_read_write_checking::{
    RegistersReadWriteChallenges, RegistersReadWriteChecking, RegistersReadWriteInputClaims,
};
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, RowSource, TraceBackend};

use crate::rounds::RoundScratch;
use crate::slot::{DeviceKernel, PlanContext};
use crate::{CudaBackend, CudaConfig, CudaError, Input, RamRw, RegRw, Registers, Scalar};

const RAM_K: usize = 64;

fn fixture(log_t: usize, physical: usize) -> TraceBackend {
    fixture_with_addresses(log_t, physical, |i| 0x1000 + (i as u64 / 3) * 8)
}

fn fixture_with_addresses(
    log_t: usize,
    physical: usize,
    address: impl Fn(usize) -> u64,
) -> TraceBackend {
    fixture_with_ram(log_t, physical, RAM_K, address)
}

fn fixture_with_ram(
    log_t: usize,
    physical: usize,
    ram_k: usize,
    address: impl Fn(usize) -> u64,
) -> TraceBackend {
    let load = JoltInstructionRow {
        instruction_kind: Kind::LD,
        address: 0x8000_0000,
        virtual_sequence_remaining: Some(1),
        is_first_in_sequence: true,
        operands: NormalizedOperands {
            rs1: Some(1),
            rd: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let store = JoltInstructionRow {
        instruction_kind: Kind::SD,
        address: load.address,
        virtual_sequence_remaining: Some(0),
        operands: NormalizedOperands {
            rs1: Some(1),
            rs2: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let add = JoltInstructionRow {
        instruction_kind: Kind::ADD,
        address: load.address + 4,
        operands: NormalizedOperands {
            rs1: Some(1),
            rs2: Some(2),
            rd: Some(3),
            ..Default::default()
        },
        ..Default::default()
    };
    let rows = (0..physical)
        .map(|i| {
            if i % 12 == 11 {
                return JoltTraceRow::default();
            }
            let address = address(i);
            let value = u64::MAX.wrapping_sub(address.wrapping_mul(0x98ab_7654_3210));
            let mut registers = RegisterState {
                rs1: Some(RegisterRead {
                    register: 1,
                    value: address,
                }),
                ..Default::default()
            };
            if i % 3 == 0 {
                registers.rd = Some(RegisterWrite {
                    register: 2,
                    pre_value: 0,
                    post_value: value,
                });
                JoltTraceRow::new(load, registers, RamRead { address, value }.into(), 1)
            } else if i % 3 == 1 {
                registers.rs2 = Some(RegisterRead { register: 2, value });
                JoltTraceRow::new(
                    store,
                    registers,
                    RamWrite {
                        address,
                        pre_value: !value,
                        post_value: value,
                    }
                    .into(),
                    2,
                )
            } else {
                registers.rs2 = Some(RegisterRead {
                    register: 2,
                    value: !value,
                });
                registers.rd = Some(RegisterWrite {
                    register: 3,
                    pre_value: value,
                    post_value: value ^ address.rotate_left(17),
                });
                JoltTraceRow::new(add, registers, Default::default(), 3)
            }
            .unwrap()
        })
        .collect();
    let bytecode = BytecodePreprocessing::preprocess(
        vec![load, store, add],
        load.address as u64,
        RV64IMAC_JOLT,
    )
    .unwrap();
    trace_backend_with_ram(log_t, rows, bytecode, ram_k)
}

fn trace_backend_with_ram(
    log_t: usize,
    rows: Vec<JoltTraceRow>,
    bytecode: BytecodePreprocessing,
    ram_k: usize,
) -> TraceBackend {
    let mut preprocessing = JoltProgramPreprocessing {
        bytecode,
        ram: Default::default(),
        memory_layout: Default::default(),
        max_padded_trace_length: 1 << log_t,
    };
    preprocessing.memory_layout.trusted_advice_start = 0x1000;
    preprocessing.memory_layout.untrusted_advice_start = 0x1000;
    let preprocessing = Arc::new(preprocessing);
    let inputs = JoltVmWitnessInputs::new(
        &Arc::new(JoltProgram::default()),
        &preprocessing,
        TraceOutput::new(TraceData::new(rows), Default::default(), None, None),
    );
    TraceBackend::try_new(
        JoltVmWitnessConfig::new(
            log_t,
            ram_k,
            JoltOneHotConfig {
                log_k_chunk: 4,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        ),
        inputs,
    )
    .unwrap()
}

#[test]
fn shards_stop_at_the_physical_prefix() {
    let rows = fixture(12, 2051).random_access().unwrap();
    let plan = PlanContext {
        workers: 4,
        rows,
        ram_counts: None,
        lookup: false,
        hot: false,
    }
    .trace(0)
    .unwrap();
    assert!(plan.shards.into_iter().map(|shard| shard.range).eq([
        0..1024,
        1024..2048,
        2048..2051,
        2051..2051
    ]));
}

#[test]
fn registers_decline_shards_below_the_minimum() {
    let log_t = 10;
    let witness = fixture(log_t, 1000);
    let zero = Scalar::from_u64(0);
    let relation = RegistersClaimReduction::new(TraceDimensions::new(log_t), vec![zero; log_t]);
    let claims = RegistersClaimReductionInputClaims {
        rd_write_value: zero,
        rs1_value: zero,
        rs2_value: zero,
    };
    let challenges = RegistersClaimReductionChallenges { gamma: zero };
    let points = Default::default();
    let plan = |workers| {
        Registers.plan(
            PlanContext {
                workers,
                rows: witness.random_access().unwrap(),
                ram_counts: None,
                lookup: false,
                hot: false,
            },
            &ProverInputs {
                relation: &relation,
                claims: &claims,
                challenges: &challenges,
                points: &points,
            },
        )
    };
    assert!(plan(2).is_ok());
    assert_eq!(plan(4).err(), Some(Decline::BelowMinimumSize));
}

#[test]
fn ram_read_write_declines_address_first_binding() {
    let log_t = 10;
    let log_k = 6;
    let witness = fixture(log_t, 1000);
    let zero = Scalar::from_u64(0);
    let challenges = RamReadWriteChallenges { gamma: zero };
    let plan = |phase1_num_rounds| {
        let relation = RamReadWriteChecking::new(
            ReadWriteDimensions::new(log_t, log_k, phase1_num_rounds, log_k),
            log_k,
            vec![zero; log_t],
            Vec::new(),
        );
        RamRw.plan(
            PlanContext {
                workers: 1,
                rows: witness.random_access().unwrap(),
                ram_counts: None,
                lookup: false,
                hot: false,
            },
            &ProverInputs {
                relation: &relation,
                claims: &Default::default(),
                challenges: &challenges,
                points: &Default::default(),
            },
        )
    };
    assert!(plan(log_t).is_ok());
    assert!(matches!(plan(0), Err(Decline::UnsupportedShape(_))));
}

#[test]
fn register_read_write_declines_address_first_binding() {
    let log_t = 10;
    let witness = fixture(log_t, 1000);
    let zero = Scalar::from_u64(0);
    let challenges = RegistersReadWriteChallenges { gamma: zero };
    let points = RegistersReadWriteInputClaims {
        rd_write_value: vec![zero; log_t],
        rs1_value: vec![zero; log_t],
        rs2_value: vec![zero; log_t],
    };
    let plan = |phase1_num_rounds| {
        let relation = RegistersReadWriteChecking::new(ReadWriteDimensions::new(
            log_t,
            REGISTER_ADDRESS_BITS,
            phase1_num_rounds,
            REGISTER_ADDRESS_BITS,
        ));
        RegRw.plan(
            PlanContext {
                workers: 1,
                rows: witness.random_access().unwrap(),
                ram_counts: None,
                lookup: false,
                hot: false,
            },
            &ProverInputs {
                relation: &relation,
                claims: &Default::default(),
                challenges: &challenges,
                points: &points,
            },
        )
    };
    assert!(plan(log_t).is_ok());
    assert!(matches!(plan(0), Err(Decline::UnsupportedShape(_))));
}

#[test]
fn input_plan_covers_shift_fold_before_gather() {
    let log_t = 16;
    let zero = Scalar::from_u64(0);
    let relation = InstructionInput::new(TraceDimensions::new(log_t), vec![zero; log_t]);
    let plan = Input
        .plan(
            PlanContext {
                workers: 1,
                rows: fixture(log_t, 9).random_access().unwrap(),
                ram_counts: Some(&[0]),
                lookup: false,
                hot: false,
            },
            &ProverInputs {
                relation: &relation,
                claims: &Default::default(),
                challenges: &InstructionInputChallenges { gamma: zero },
                points: &Default::default(),
            },
        )
        .unwrap();
    // Nine physical rows leave three pairs then two. Both buffers
    // remain live while the shift folds its 256 high indices.
    let fields = 10 * (6 + 4) + 256 + 5 * 256 + RoundScratch::fields(log_t, 1);
    assert!(plan.bytes() >= (fields * size_of::<<Scalar as AbiType>::Device>()) as u64);
}

#[test]
fn invalid_gang_size_fails_before_opening_devices() {
    let result = CudaBackend::new(CudaConfig {
        devices: vec![0; 3],
        ..Default::default()
    });
    assert!(matches!(result, Err(CudaError::Contract { .. })));
}

#[cfg(feature = "cuda")]
mod gpu {
    mod booleanity;
    mod bytecode;
    mod hamming;
    mod inc;
    mod initial;
    mod lookup;
    #[cfg(not(feature = "field-inline"))]
    mod outer;
    mod output;
    #[cfg(not(feature = "field-inline"))]
    mod product;
    mod ra;
    mod raf;
    mod ram_ra;
    mod ram_ra_virtualization;
    mod ram_rw;
    mod ram_val;
    mod read_raf;
    mod reg_rw;

    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_kernels::__device::{
        claim_reduction_suffix_vars, ClaimReductionScanner, CpuRegistersScanner, CpuShiftScanner,
        OptimizedInstructionClaimReduction, OptimizedRegistersClaimReduction, ShiftScanner,
    };
    use jolt_kernels::{
        KernelError, PrepareKernel, ProofSession, ReferenceBackend, SumcheckKernel,
        SumcheckKernelError,
    };
    use jolt_poly::{EqPlusOnePrefixSuffix, EqPolynomial, Polynomial};
    use jolt_riscv::{CircuitFlags, Flags, JoltInstruction, RamAccess};
    use jolt_sumcheck::SumcheckError;
    use jolt_verifier::stages::relations::{
        ConcreteSumcheck, SumcheckInputClaims, SumcheckOutputClaims,
    };
    use jolt_verifier::stages::stage2::instruction_claim_reduction::{
        InstructionClaimReduction, InstructionClaimReductionChallenges,
        InstructionClaimReductionInputClaims,
    };
    use jolt_verifier::stages::stage3::instruction_input::InstructionInputInputClaims;
    use jolt_witness::JoltWitnessOracle;
    use std::fmt::Debug;
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::registers::CudaRegistersScanner;
    use crate::resident::ResidentTrace;
    use crate::rounds::DENSE_ROW_CAP;
    use crate::shift::CudaShiftScanner;
    use crate::{Instruction, Policy};

    fn trace_backend(
        log_t: usize,
        rows: Vec<JoltTraceRow>,
        bytecode: BytecodePreprocessing,
    ) -> TraceBackend {
        trace_backend_with_ram(log_t, rows, bytecode, RAM_K)
    }

    #[test]
    fn prefix_tables_match_cpu_across_shards() {
        for devices in [vec![0], vec![0, 0]] {
            let backend = CudaBackend::new(CudaConfig {
                devices,
                policy: Policy::Strict,
                ..Default::default()
            })
            .unwrap();
            let shapes = (10..=20).map(|log_t| (log_t, (1 << log_t) - 13));
            for (log_t, physical) in shapes.chain([(10, 1 << 10), (16, (1 << 14) + 13)]) {
                let cycles = 1 << log_t;
                let witness = fixture(log_t, physical);
                let cpu = CpuRegistersScanner::new::<Scalar>(&witness, cycles).unwrap();
                let mut session = ProofSession::default();
                let plan = PlanContext {
                    workers: backend.descriptors().len(),
                    rows: witness.random_access().unwrap(),
                    ram_counts: None,
                    lookup: false,
                    hot: false,
                }
                .trace(0)
                .unwrap();
                let trace = ResidentTrace::acquire(&backend.runtime, &mut session, plan).unwrap();
                let gpu = CudaRegistersScanner(Arc::clone(&trace));
                let gamma = Scalar::from_u64(73);
                let point: Vec<_> = (1..=log_t)
                    .map(|i| Scalar::from_u64(13 * i as u64))
                    .collect();
                let (hi, lo) = point.split_at(claim_reduction_suffix_vars(log_t));
                let suffix = EqPolynomial::evals(hi, None);
                let prefix = EqPolynomial::evals(lo, None);
                assert_eq!(
                    gpu.build_q(&suffix, gamma, gamma * gamma).unwrap(),
                    cpu.build_q(&suffix, gamma, gamma * gamma).unwrap()
                );
                assert_eq!(
                    gpu.fold(lo, &prefix).unwrap(),
                    cpu.fold(lo, &prefix).unwrap()
                );

                let cpu = CpuShiftScanner::new::<Scalar>(&witness, cycles).unwrap();
                let gpu = CudaShiftScanner(trace);
                let high = EqPlusOnePrefixSuffix::<Scalar>::suffix_vars(log_t);
                let (_, lo) = point.split_at(high);
                let prefix = EqPolynomial::evals(lo, None);
                let suffix: Vec<_> = (0..1 << high)
                    .map(|i| std::array::from_fn(|j| Scalar::from_u64((4 * i + j + 1) as u64)))
                    .collect();
                let powers = std::array::from_fn(|i| Scalar::from_u64(73u64.pow(i as u32)));
                assert_eq!(
                    gpu.build_q(&suffix, powers).unwrap(),
                    cpu.build_q(&suffix, powers).unwrap()
                );
                assert_eq!(
                    gpu.fold(lo, &prefix).unwrap(),
                    cpu.fold(lo, &prefix).unwrap()
                );
            }
        }
    }

    fn reference_input_claim<R: ConcreteSumcheck<Scalar>>(
        expected: &mut dyn SumcheckKernel<Scalar, Relation = R>,
    ) -> Result<Scalar, SumcheckKernelError<Scalar>> {
        match expected.prove_round(None, 0, Scalar::from_u64(0)) {
            Ok(_) => Ok(Scalar::from_u64(0)),
            Err(SumcheckKernelError::Sumcheck(SumcheckError::RoundCheckFailed {
                actual, ..
            })) => Ok(actual),
            Err(error) => Err(error),
        }
    }

    fn round_challenge(round: usize) -> Scalar {
        Scalar::from_u64(291 + round as u64)
    }

    fn cap_dense_rows(rows: usize) {
        DENSE_ROW_CAP.store(rows, Ordering::Relaxed);
    }

    fn check_rounds<R: ConcreteSumcheck<Scalar>>(
        actual: &mut dyn SumcheckKernel<Scalar, Relation = R>,
        expected: &mut dyn SumcheckKernel<Scalar, Relation = R>,
        claims: &SumcheckInputClaims<Scalar, R>,
        mut claim: Scalar,
    ) where
        SumcheckOutputClaims<Scalar, R>: Debug + PartialEq,
    {
        assert_eq!(actual.num_rounds(), expected.num_rounds());
        let mut bind = None;
        for round in 0..expected.num_rounds() {
            let mut poly = expected.prove_round(bind, round, claim).unwrap();
            let mut got = actual.prove_round(bind, round, claim).unwrap();
            // The reference samples every round at the relation degree; RAM's address
            // rounds are quadratics and `RamAddressKernel`'s inactive rounds are constants.
            poly.trim_trailing_zeros();
            got.trim_trailing_zeros();
            assert_eq!(got, poly, "round {round}");
            let challenge = round_challenge(round);
            claim = poly.evaluate(challenge);
            bind = Some(challenge);
        }
        actual.finish_rounds(bind.unwrap()).unwrap();
        expected.finish_rounds(bind.unwrap()).unwrap();
        assert_eq!(
            actual.output_claims(claims).unwrap(),
            expected.output_claims(claims).unwrap()
        );
    }

    fn instruction_row(kind: Kind, right: u64, imm: i128) -> JoltTraceRow {
        if kind == Kind::NoOp {
            return JoltTraceRow::default();
        }
        let instruction = JoltInstructionRow {
            instruction_kind: kind,
            address: 0x8000_0014,
            operands: NormalizedOperands {
                rs1: Some(1),
                rs2: Some(2),
                rd: Some(3),
                imm,
            },
            ..Default::default()
        };
        let flags = JoltInstruction::from(instruction).circuit_flags();
        let operands = instruction.integer_operands();
        let mut registers = RegisterState {
            rs1: operands.rs1.map(|register| RegisterRead {
                register,
                value: 0xfedc_ba98_7654_3210,
            }),
            rs2: operands.rs2.map(|register| RegisterRead {
                register,
                value: right,
            }),
            rd: operands.rd.map(|register| RegisterWrite {
                register,
                pre_value: 5,
                post_value: 0x9876_5432,
            }),
        };
        let ram = if flags[CircuitFlags::Load] {
            registers.rs2 = None;
            RamAccess::Read(RamRead {
                address: 0x1000,
                value: registers.rd.map_or(0, |rd| rd.post_value),
            })
        } else if flags[CircuitFlags::Store] {
            registers.rd = None;
            RamAccess::Write(RamWrite {
                address: 0x2000,
                pre_value: 1,
                post_value: right,
            })
        } else {
            RamAccess::NoOp
        };
        JoltTraceRow::new(instruction, registers, ram, 1).unwrap()
    }

    #[test]
    fn instruction_rounds_and_claims_match_reference_for_all_tags() {
        let log_t = 11;
        // ShiftData adds the immediate to rs2. Exercise both a carry above
        // bit 63 and a negative input, as well as a partial final fold.
        let rows = Kind::ALL
            .iter()
            .flat_map(|&kind| {
                [
                    instruction_row(kind, u64::MAX, 16),
                    instruction_row(kind, 1, -8),
                ]
            })
            .cycle()
            .take(1733)
            .collect();
        let witness = trace_backend(log_t, rows, BytecodePreprocessing::default());
        let tau: Vec<_> = (0..log_t).map(|i| Scalar::from_u64(i as u64 + 7)).collect();
        let backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Strict,
            ..Default::default()
        })
        .unwrap();
        check_instruction(&backend, &mut ProofSession::default(), &witness, &tau, true);
    }

    fn check_instruction(
        backend: &CudaBackend,
        session: &mut ProofSession,
        witness: &TraceBackend,
        tau: &[Scalar],
        on_device: bool,
    ) {
        let evaluate = |id| {
            let table =
                JoltWitnessOracle::<Scalar>::oracle_table(witness, JoltPolynomialId::Virtual(id))
                    .unwrap();
            Polynomial::new(table).evaluate(tau)
        };
        let claims = InstructionClaimReductionInputClaims {
            lookup_output: evaluate(JoltVirtualPolynomial::LookupOutput),
            left_lookup_operand: evaluate(JoltVirtualPolynomial::LeftLookupOperand),
            right_lookup_operand: evaluate(JoltVirtualPolynomial::RightLookupOperand),
            left_instruction_input: evaluate(JoltVirtualPolynomial::LeftInstructionInput),
            right_instruction_input: evaluate(JoltVirtualPolynomial::RightInstructionInput),
        };
        let relation =
            InstructionClaimReduction::new(TraceDimensions::new(tau.len()), tau.to_vec());
        let challenges = InstructionClaimReductionChallenges {
            gamma: Scalar::from_u64(37),
        };
        let points = Default::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            challenges: &challenges,
            points: &points,
        };
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), witness, inputs())
            .unwrap();
        let slot = backend.slot(Instruction, Box::new(OptimizedInstructionClaimReduction));
        let mut actual = slot.prepare(session, witness, inputs()).unwrap();
        assert_eq!(
            actual.implementation().contains("CudaInstructionScanner"),
            on_device
        );
        check_rounds(
            actual.as_mut(),
            expected.as_mut(),
            &claims,
            relation.input_claim(&claims, &challenges).unwrap(),
        );
    }

    #[test]
    fn instruction_input_binds_and_gather_match_reference() {
        // The second shard binds 11 physical pairs into six.
        check_input(12, 2089);
    }

    #[test]
    fn instruction_input_tables_deferred_to_width_64_match_reference() {
        // 512-row tables store at prefix width 64 for 2^15 cycles per
        // worker, then take one dense bind on the device.
        cap_dense_rows(512);
        check_input(16, (1 << 15) + 9013);
    }

    fn check_input(log_t: usize, live: usize) {
        let rows = [
            instruction_row(Kind::LD, 0, 0),
            instruction_row(Kind::AUIPC, 0, -4096),
            instruction_row(Kind::ADD, u64::MAX, 0),
            JoltTraceRow::default(),
            instruction_row(Kind::AUIPC, 0, 4096),
        ]
        .into_iter()
        .cycle()
        .take(live)
        .collect();
        let witness = trace_backend(log_t, rows, BytecodePreprocessing::default());
        // The three low zeros require q(1) from the native, first and
        // dense scans.
        let tau: Vec<_> = (0..log_t)
            .rev()
            .map(|i| Scalar::from_u64(if i < 3 { 0 } else { i as u64 * 7 }))
            .collect();
        let evaluate = |id| {
            let table =
                JoltWitnessOracle::<Scalar>::oracle_table(&witness, JoltPolynomialId::Virtual(id))
                    .unwrap();
            Polynomial::new(table).evaluate(&tau)
        };
        let claims = InstructionInputInputClaims {
            left_instruction_input: evaluate(JoltVirtualPolynomial::LeftInstructionInput),
            right_instruction_input: evaluate(JoltVirtualPolynomial::RightInstructionInput),
        };
        let relation = InstructionInput::new(TraceDimensions::new(log_t), tau);
        let challenges = InstructionInputChallenges {
            gamma: Scalar::from_u64(41),
        };
        let points = Default::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            challenges: &challenges,
            points: &points,
        };
        let backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Strict,
            ..Default::default()
        })
        .unwrap();
        let mut actual = backend
            .slot(Input, Box::new(ReferenceBackend))
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert!(actual.implementation().contains("CudaInputScanner"));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(
            actual.as_mut(),
            expected.as_mut(),
            &claims,
            relation.input_claim(&claims, &challenges).unwrap(),
        );
    }

    #[test]
    fn register_rounds_and_claims_match_reference() {
        let log_t = 11;
        let witness = fixture(log_t, 1733);
        let tau: Vec<_> = (0..log_t).map(|i| Scalar::from_u64(i as u64 + 7)).collect();
        let evaluate = |id| {
            let table =
                JoltWitnessOracle::<Scalar>::oracle_table(&witness, JoltPolynomialId::Virtual(id))
                    .unwrap();
            Polynomial::new(table).evaluate(&tau)
        };
        let claims = RegistersClaimReductionInputClaims {
            rd_write_value: evaluate(JoltVirtualPolynomial::RdWriteValue),
            rs1_value: evaluate(JoltVirtualPolynomial::Rs1Value),
            rs2_value: evaluate(JoltVirtualPolynomial::Rs2Value),
        };
        let relation = RegistersClaimReduction::new(TraceDimensions::new(log_t), tau);
        let challenges = RegistersClaimReductionChallenges {
            gamma: Scalar::from_u64(31),
        };
        let points = Default::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            challenges: &challenges,
            points: &points,
        };
        let mut backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Strict,
            ..Default::default()
        })
        .unwrap();
        let slot = || backend.slot(Registers, Box::new(OptimizedRegistersClaimReduction));
        let mut session = ProofSession::default();
        let mut actual = slot().prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains("CudaRegistersScanner"));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(
            actual.as_mut(),
            expected.as_mut(),
            &claims,
            relation.input_claim(&claims, &challenges).unwrap(),
        );

        backend.config.reserve_bytes = u64::MAX;
        let mut session = ProofSession::default();
        let strict = backend.slot(Registers, Box::new(OptimizedRegistersClaimReduction));
        assert!(matches!(
            strict.prepare(&mut session, &witness, inputs()),
            Err(KernelError::Unsupported { .. })
        ));
        backend.config.policy = Policy::Fallback;
        let fallback = backend.slot(Registers, Box::new(OptimizedRegistersClaimReduction));
        assert!(fallback
            .prepare(&mut session, &witness, inputs())
            .unwrap()
            .implementation()
            .contains("CpuRegistersScanner"));
        assert!(session.state::<Arc<ResidentTrace>>().is_none());
    }
}
