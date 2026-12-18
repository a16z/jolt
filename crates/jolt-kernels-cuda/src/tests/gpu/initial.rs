use std::any::type_name;
use std::sync::Arc;

use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_claims::protocols::jolt::{
    AdviceClaimReductionLayout, JoltAdviceKind, JoltOneHotConfig, PrecommittedClaimReduction,
    PrecommittedReductionLayout, ProgramImageClaimReductionLayout, TracePolynomialOrder,
};
use jolt_field::Ring;
use jolt_kernels::opening::{RamInitialOpening, RamInitialOpeningEvaluation};
use jolt_kernels::reference::precommitted_reduction::ReferencePrecommittedAddress;
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
use jolt_program::preprocess::{JoltProgramPreprocessing, RAMPreprocessing};
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage6b::committed_reduction_cycle_phase::UntrustedAdviceCyclePhase;
use jolt_verifier::stages::stage7::advice_address_phase::UntrustedAdviceAddressPhase;
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

use super::{check_rounds, round_challenge};
use crate::initial::CudaInitial;
use crate::resident::ResidentTrace;
use crate::{CudaBackend, CudaConfig, Policy, PrecommittedCycleSlot, Scalar};

fn advice_fixture() -> TraceBackend {
    let device = JoltDevice {
        memory_layout: MemoryLayout {
            max_trusted_advice_size: 8,
            max_untrusted_advice_size: 8192,
            ..Default::default()
        },
        trusted_advice: vec![17, 3],
        untrusted_advice: (0..7567).map(|i| (i * 13) as u8).collect(),
        ..Default::default()
    };
    let preprocessing = Arc::new(JoltProgramPreprocessing {
        bytecode: Default::default(),
        ram: RAMPreprocessing {
            min_bytecode_address: 0x8000_0000,
            bytecode_words: vec![19, 37, 53],
        },
        memory_layout: device.memory_layout.clone(),
        max_padded_trace_length: 1024,
    });
    TraceBackend::try_new(
        JoltVmWitnessConfig::new(
            10,
            2048,
            JoltOneHotConfig {
                log_k_chunk: 4,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        )
        .include_trusted_advice(true)
        .include_untrusted_advice(true),
        JoltVmWitnessInputs::new(
            &Arc::new(JoltProgram::default()),
            &preprocessing,
            TraceOutput::new(
                TraceData::new(vec![JoltTraceRow::default()]),
                device,
                None,
                None,
            ),
        ),
    )
    .unwrap()
}

#[test]
fn initial_advice_shards_and_sparse_image_preserve_request_order() {
    let witness = advice_fixture();
    let layout = ProgramImageClaimReductionLayout::balanced(
        TracePolynomialOrder::CycleMajor,
        10,
        PrecommittedClaimReduction::scheduling_reference(14, &[2], 4),
        3,
        3,
    )
    .unwrap();
    let point: Vec<_> = (0..10).map(|i| Scalar::from_u64(31 + 11 * i)).collect();
    let openings = [
        RamInitialOpening::Advice {
            kind: JoltAdviceKind::Trusted,
            point: &[],
        },
        RamInitialOpening::ProgramImage {
            layout: &layout,
            point: &[Scalar::from_u64(41); 11],
        },
        RamInitialOpening::Advice {
            kind: JoltAdviceKind::Untrusted,
            point: &point,
        },
    ];
    let expected = ReferenceBackend
        .evaluate(&mut ProofSession::default(), &openings, &witness)
        .unwrap();
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.initial(Box::new(ReferenceBackend));
    let mut session = ProofSession::default();
    let (values, served_by) = slot
        .evaluate_with_implementation(&mut session, &openings, &witness)
        .unwrap();
    assert_eq!(served_by, type_name::<CudaInitial>());
    assert_eq!(values, expected);
    assert!(!session.state::<Arc<ResidentTrace>>().unwrap().uploaded());

    let mut image_only = ProofSession::default();
    let (image, image_by) = slot
        .evaluate_with_implementation(&mut image_only, openings.get(1..2).unwrap(), &witness)
        .unwrap();
    assert_eq!(image_by, type_name::<ReferenceBackend>());
    assert_eq!(Some(image.as_slice()), expected.get(1..2));
    assert!(image_only.state::<Arc<ResidentTrace>>().is_none());

    let wrong = RamInitialOpening::Advice {
        kind: JoltAdviceKind::Trusted,
        point: &point,
    };
    assert!(matches!(
        slot.evaluate(&mut session, &[wrong], &witness),
        Err(KernelError::TableSizeMismatch { .. })
    ));
}

#[test]
fn precommitted_inactive_rounds_and_cross_backend_carry_match_reference() {
    let witness = advice_fixture();
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let layout = AdviceClaimReductionLayout::balanced(
        TracePolynomialOrder::AddressMajor,
        10,
        PrecommittedClaimReduction::scheduling_reference(14, &[10], 4),
        8192,
    )
    .unwrap();
    let point: Vec<_> = (0..10).map(|i| Scalar::from_u64(41 + i * 13)).collect();
    let cycle = UntrustedAdviceCyclePhase::new(&layout, Some(point.clone()));
    let mut cpu = ProofSession::default();
    let mut gpu = ProofSession::default();
    let claims = Default::default();
    let points = Default::default();
    let challenges = Default::default();
    let inputs = || ProverInputs {
        relation: &cycle,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let mut expected = ReferenceBackend
        .prepare(&mut cpu, &witness, inputs())
        .unwrap();
    let mut actual = backend
        .slot(PrecommittedCycleSlot, Box::new(ReferenceBackend))
        .prepare(&mut gpu, &witness, inputs())
        .unwrap();
    assert!(actual.implementation().contains("CudaPrecommitted"));
    let initial = expected.output_claims(&claims).unwrap().untrusted;
    check_rounds(actual.as_mut(), expected.as_mut(), &claims, initial);
    let handoff = expected.output_claims(&claims).unwrap().untrusted;
    let binds: Vec<_> = (0..actual.num_rounds()).map(round_challenge).collect();
    actual.park_residue(&mut gpu);
    expected.park_residue(&mut cpu);

    let address = UntrustedAdviceAddressPhase::new(
        &layout,
        Some(point),
        layout.cycle_phase_variable_challenges(&binds).unwrap(),
    );
    let claims = Default::default();
    let points = Default::default();
    let inputs = || ProverInputs {
        relation: &address,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let reference = ReferencePrecommittedAddress::new("missing untrusted advice");
    let mut expected = reference.prepare(&mut cpu, &witness, inputs()).unwrap();
    let mut actual = reference.prepare(&mut gpu, &witness, inputs()).unwrap();
    check_rounds(actual.as_mut(), expected.as_mut(), &claims, handoff);
    assert!(!gpu.state::<Arc<ResidentTrace>>().unwrap().uploaded());
}
