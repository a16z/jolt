use std::any::type_name;
use std::sync::Arc;

use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_claims::protocols::jolt::{JoltOneHotConfig, ReadWriteDimensions};
use jolt_field::{Ring, Zero};
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_program::execution::{JoltProgram, MemoryImage, TraceData, TraceOutput};
use jolt_program::preprocess::{JoltProgramPreprocessing, PublicIoMemory};
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage2::ram_output_check::{
    RamOutputCheck, RamOutputCheckChallenges, RamOutputCheckInputClaims,
};
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

use crate::output::{CudaOutputScanner, Output};
use crate::resident::ResidentTrace;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn output_rounds_and_opening_match_reference_without_trace_upload() {
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(Output, Box::new(ReferenceBackend));
    let (log_t, log_k) = (10, 13);
    let mut device = JoltDevice::new(&MemoryConfig {
        program_size: Some(1024),
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_input_size: 16,
        max_output_size: 16,
        ..Default::default()
    });
    device.inputs = vec![42, 1];
    device.outputs = vec![5, 19];
    let public_memory = PublicIoMemory::new(&device).unwrap();
    let memory = MemoryImage {
        bytes: vec![(RAM_START_ADDRESS, 0xab), (RAM_START_ADDRESS + 4096, 0x73)],
    };
    let preprocessing = Arc::new(JoltProgramPreprocessing {
        bytecode: Default::default(),
        ram: Default::default(),
        memory_layout: device.memory_layout.clone(),
        max_padded_trace_length: 1 << log_t,
    });
    let trace = TraceOutput::new(
        TraceData::new(vec![JoltTraceRow::default()]),
        device,
        Some(memory),
        None,
    );
    let witness = TraceBackend::try_new(
        JoltVmWitnessConfig::new(
            log_t,
            1 << log_k,
            JoltOneHotConfig {
                log_k_chunk: 4,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        ),
        JoltVmWitnessInputs::new(&Arc::new(JoltProgram::default()), &preprocessing, trace),
    )
    .unwrap();
    let challenges = RamOutputCheckChallenges {
        output_address: (0..log_k)
            .map(|i| Scalar::from_u64(17 + i as u64))
            .collect(),
    };
    let claims = RamOutputCheckInputClaims::<Scalar>::default();
    let points = RamOutputCheckInputClaims::<Vec<Scalar>>::default();
    // With a low address width of 128, the nonzero DRAM words at 8 and
    // 520 sit in opposite partial rows of the 9..519 mask, and 9..100
    // stays inside one row from an unaligned start. No mask covers either
    // word, so every input claim is zero.
    for (phase1, phase2, start, end) in [
        (log_t, log_k, 0, 4),
        (log_t - 1, 1, 9, 519),
        (log_t, log_k, 128, 512),
        (log_t, log_k, 9, 100),
        (log_t, log_k, 0, 0),
    ] {
        let mut public_memory = public_memory.clone();
        public_memory.io_mask_start = start;
        public_memory.io_mask_end = end;
        let relation = RamOutputCheck::<Scalar>::new(
            ReadWriteDimensions::new(log_t, log_k, phase1, phase2),
            public_memory,
        );
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        let mut session = ProofSession::default();
        let mut actual = slot.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual
            .implementation()
            .contains(type_name::<CudaOutputScanner>()));
        super::check_rounds(&mut *actual, &mut *expected, &claims, Scalar::zero());
        assert!(!session.state::<Arc<ResidentTrace>>().unwrap().uploaded());
    }
}
