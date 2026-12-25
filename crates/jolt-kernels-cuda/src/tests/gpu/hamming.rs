use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_field::Ring;
use jolt_kernels::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend, SumcheckKernelError,
};
use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::{
    HammingWeightClaimReduction, HammingWeightClaimReductionChallenges,
    HammingWeightClaimReductionDimensions,
};

use super::{check_rounds, fixture_with_addresses, fixture_with_ram, reference_input_claim};
use crate::{CudaBackend, CudaConfig, CudaHamming, Policy, Scalar};

#[test]
fn hamming_matches_reference_with_cold_padded_rows() -> Result<(), SumcheckKernelError<Scalar>> {
    let log_t = 11;
    let witness = fixture_with_addresses(log_t, 1087, |i| {
        if i % 7 == 0 {
            0
        } else {
            0x1000 + (i % 64) as u64 * 8
        }
    });
    let layout = JoltRaPolynomialLayout::new(32, 1, 2).unwrap();
    let point = |len, seed| {
        (0..len)
            .map(|i| Scalar::from_u64(seed + 19 * i as u64))
            .collect()
    };
    let relation = HammingWeightClaimReduction::new(
        HammingWeightClaimReductionDimensions::new(layout, 4),
        point(log_t, 3),
        point(4, 5),
        (0..layout.total())
            .map(|i| point(4, 7 + i as u64))
            .collect(),
    );
    let challenges = HammingWeightClaimReductionChallenges {
        gamma: Scalar::from_u64(37),
    };
    let claims = Default::default();
    let points = Default::default();
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(CudaHamming, Box::new(ReferenceBackend));
    let wider = fixture_with_ram(log_t, 1, 512, |_| 0);
    assert!(matches!(
        slot.prepare(&mut ProofSession::default(), &wider, inputs()),
        Err(KernelError::InvariantViolation { .. })
    ));
    let mut actual = slot
        .prepare(&mut ProofSession::default(), &witness, inputs())
        .unwrap();
    assert!(actual.implementation().contains("CudaHistogram"));
    let mut expected = ReferenceBackend
        .prepare(&mut ProofSession::default(), &witness, inputs())
        .unwrap();
    let claim = reference_input_claim(expected.as_mut())?;
    check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
    Ok(())
}
