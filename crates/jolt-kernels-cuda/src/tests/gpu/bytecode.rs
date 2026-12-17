#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::FIELD_REGISTERS_LOG_K;
use jolt_claims::protocols::jolt::geometry::bytecode::{
    BytecodeReadRafDimensions, LATTICE_FUSED_INC_STAGES,
};
use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_claims::protocols::jolt::relations::bytecode::BytecodeReadRafAddressPhaseChallenges;
use jolt_field::Ring;
use jolt_kernels::{
    PrepareKernel, ProofSession, ProverInputs, ReferenceBackend, SumcheckKernelError,
};
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::stage6a::bytecode_read_raf::{
    BytecodeReadRafAddressPhase, BytecodeStagePoints,
};
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage6a::field_inline::FieldInlineBytecodeReadRafGeometry;
use jolt_witness::ProgramSource;

use super::{check_rounds, fixture_with_addresses};
use crate::{Bytecode, CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn bytecode_address_matches_reference_with_padding_and_committed_values(
) -> Result<(), SumcheckKernelError<Scalar>> {
    let log_t = 11;
    let point = |n, seed| {
        (0..n)
            .map(|i| Scalar::from_u64(seed + i as u64 * 13))
            .collect()
    };
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(Bytecode, Box::new(ReferenceBackend));
    for (live, gamma) in [(1033, 3), (517, 0)] {
        let witness = fixture_with_addresses(log_t, live, |i| 0x1000 + (i % 64) as u64 * 8);
        let words = witness.program_preprocessing().bytecode.bytecode.len();
        let fused = if cfg!(feature = "akita") {
            LATTICE_FUSED_INC_STAGES
        } else {
            0
        };
        let relation = BytecodeReadRafAddressPhase::new(
            BytecodeReadRafDimensions::new(log_t, words.ilog2() as usize, 1),
            true,
            BytecodeStagePoints {
                stage_cycle_points: std::array::from_fn(|i| point(log_t, 23 + i as u64)),
                register_read_write_point: point(log_t + REGISTER_ADDRESS_BITS, 41),
                register_val_evaluation_point: point(log_t + REGISTER_ADDRESS_BITS, 43),
                fused_inc_cycle_points: (0..fused).map(|i| point(log_t, 53 + i as u64)).collect(),
            },
            1,
        );
        #[cfg(feature = "field-inline")]
        let relation = relation.with_field_inline_geometry(FieldInlineBytecodeReadRafGeometry {
            read_write_point: point(log_t + FIELD_REGISTERS_LOG_K, 61),
            val_evaluation_point: point(log_t + FIELD_REGISTERS_LOG_K, 67),
        });
        let challenges = BytecodeReadRafAddressPhaseChallenges {
            gamma: Scalar::from_u64(gamma),
            stage1_gamma: Scalar::from_u64(5),
            stage2_gamma: Scalar::from_u64(7),
            stage3_gamma: Scalar::from_u64(11),
            stage4_gamma: Scalar::from_u64(13),
            stage5_gamma: Scalar::from_u64(17),
        };
        let claims = Default::default();
        let points = Default::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        let mut actual = slot
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert!(actual.implementation().contains("CudaBytecodeAddress"));
        let claim = match expected.prove_round(None, 0, Scalar::from_u64(0)) {
            Ok(_) => Scalar::from_u64(0),
            Err(SumcheckKernelError::Sumcheck(SumcheckError::RoundCheckFailed {
                actual, ..
            })) => actual,
            Err(error) => return Err(error),
        };
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
    }
    Ok(())
}
