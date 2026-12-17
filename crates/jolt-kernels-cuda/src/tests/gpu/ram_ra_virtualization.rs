use jolt_claims::protocols::jolt::geometry::ram::RamRaVirtualizationDimensions;
use jolt_claims::NoChallenges;
use jolt_field::Ring;
use jolt_kernels::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend, SumcheckKernelError,
};
use jolt_verifier::stages::stage6b::ram_ra_virtualization::{
    RamRaVirtualization, RamRaVirtualizationInputClaims,
};

use super::{check_rounds, fixture_with_ram, reference_input_claim};
use crate::ra::CudaRamRaVirtualization;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn ram_ra_virtualization_matches_reference_across_product_degrees(
) -> Result<(), SumcheckKernelError<Scalar>> {
    let log_t = 11;
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(CudaRamRaVirtualization, Box::new(ReferenceBackend));
    for (bits, columns, live) in [(4, 1, 937), (6, 2, 1029), (13, 4, 2027), (29, 8, 1937)] {
        let words = 1usize << bits;
        let witness = fixture_with_ram(log_t, live, words, |i| {
            if i % 7 == 0 {
                0
            } else {
                0x1000 + 8 * ((i * 0x39ad_0981) % words) as u64
            }
        });
        let dims = RamRaVirtualizationDimensions::new(log_t, columns);
        let point = |n, seed| {
            (0..n)
                .map(|i| Scalar::from_u64(seed + 17 * i as u64))
                .collect::<Vec<_>>()
        };
        let mut cycle = point(log_t, 41);
        if bits == 13 {
            *cycle.last_mut().unwrap() = Scalar::from_u64(1);
        }
        let short = RamRaVirtualization::new(dims, point(5, 73), cycle.clone(), 4);
        let relation = RamRaVirtualization::new(dims, point(bits, 73), cycle, 4);
        let claims = RamRaVirtualizationInputClaims::default();
        let points = RamRaVirtualizationInputClaims::default();
        let challenges = NoChallenges::default();
        let inputs = |relation| ProverInputs {
            relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        if bits == 6 {
            assert!(matches!(
                slot.prepare(&mut ProofSession::default(), &witness, inputs(&short)),
                Err(KernelError::InvariantViolation { .. })
            ));
        }
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs(&relation))
            .unwrap();
        let mut actual = slot
            .prepare(&mut ProofSession::default(), &witness, inputs(&relation))
            .unwrap();
        assert!(actual.implementation().contains("CudaRamRaVirtualization"));
        let claim = reference_input_claim(expected.as_mut())?;
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
    }
    Ok(())
}
