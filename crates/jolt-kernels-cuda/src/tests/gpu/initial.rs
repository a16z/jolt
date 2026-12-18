use std::any::type_name;
use std::sync::Arc;

use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_claims::protocols::jolt::{
    JoltAdviceKind, JoltOneHotConfig, PrecommittedClaimReduction, ProgramImageClaimReductionLayout,
    TracePolynomialOrder,
};
use jolt_field::Ring;
use jolt_kernels::opening::{RamInitialOpening, RamInitialOpeningEvaluation};
use jolt_kernels::{KernelError, ProofSession, ReferenceBackend};
use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
use jolt_program::preprocess::{JoltProgramPreprocessing, RAMPreprocessing};
use jolt_riscv::JoltTraceRow;
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

use crate::initial::CudaInitial;
use crate::resident::ResidentTrace;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn initial_advice_shards_and_sparse_image_preserve_request_order() {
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
    let witness = TraceBackend::try_new(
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
    .unwrap();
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
