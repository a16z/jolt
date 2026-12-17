use jolt_claims::protocols::jolt::geometry::instruction::InstructionRaVirtualizationDimensions;
use jolt_field::Ring;
use jolt_kernels::{
    PrepareKernel, ProofSession, ProverInputs, ReferenceBackend, SumcheckKernelError,
};
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::{
    InstructionRaVirtualization, InstructionRaVirtualizationChallenges,
    InstructionRaVirtualizationInputClaims,
};

use super::{check_rounds, fixture, reference_input_claim};
use crate::{CudaBackend, CudaConfig, CudaInstructionRa, Policy, Scalar};

#[test]
fn instruction_ra_matches_reference_including_disabled_groups(
) -> Result<(), SumcheckKernelError<Scalar>> {
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(CudaInstructionRa, Box::new(ReferenceBackend));
    for (log_t, live, gamma) in [(12, 2101, 7), (10, 339, 0)] {
        let witness = fixture(log_t, live);
        let dims = InstructionRaVirtualizationDimensions::try_from((log_t, 8, 4)).unwrap();
        let relation = InstructionRaVirtualization::new(
            dims,
            (0..128).map(|i| Scalar::from_u64(37 + 13 * i)).collect(),
            (0..log_t)
                .rev()
                .map(|i| Scalar::from_u64(1 + 17 * i as u64))
                .collect(),
            4,
        );
        let challenges = InstructionRaVirtualizationChallenges {
            gamma: Scalar::from_u64(gamma),
        };
        let claims = InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![Scalar::from_u64(0); dims.num_virtual_ra_polys()],
        };
        let points = InstructionRaVirtualizationInputClaims {
            instruction_ra: vec![Vec::new(); dims.num_virtual_ra_polys()],
        };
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
        assert!(actual.implementation().contains("CudaInstructionRa"));
        let claim = reference_input_claim(expected.as_mut())?;
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
    }
    Ok(())
}
