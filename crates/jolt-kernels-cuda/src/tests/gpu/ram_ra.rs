use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial, ReadWriteDimensions};
use jolt_field::Ring;
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::ram_read_write_checking::{
    RamReadWriteChallenges, RamReadWriteChecking,
};
use jolt_verifier::stages::stage5::ram_ra_claim_reduction::{
    RamRaClaimReduction, RamRaClaimReductionChallenges, RamRaClaimReductionInputClaims,
};
use jolt_witness::JoltWitnessOracle;

use super::{check_rounds, fixture_with_addresses};
use crate::{CudaBackend, CudaConfig, Policy, RamRa, RamRw, Scalar};

#[test]
fn ram_ra_prefix_and_suffix_match_reference_across_shards() {
    let (log_t, log_k) = (15, 6);
    let witness = fixture_with_addresses(log_t, 17333, |i| match i % 7 {
        0 => 0,
        _ => 0x1000 + (i as u64 % 64) * 8,
    });
    let relation = RamRaClaimReduction::new(TraceDimensions::new(log_t), log_k);
    let point = |seed| {
        (0..log_t + log_k)
            .map(|i| Scalar::from_u64((i as u64 + 1) * if i < log_k { 101 } else { seed }))
            .collect::<Vec<_>>()
    };
    let points = RamRaClaimReductionInputClaims {
        raf: point(13),
        read_write: point(17),
        val_check: point(23),
    };
    let ra = Polynomial::new(
        JoltWitnessOracle::<Scalar>::oracle_table(
            &witness,
            JoltPolynomialId::Virtual(JoltVirtualPolynomial::RamRa),
        )
        .unwrap(),
    );
    let claims = RamRaClaimReductionInputClaims {
        raf: ra.evaluate(&points.raf),
        read_write: ra.evaluate(&points.read_write),
        val_check: ra.evaluate(&points.val_check),
    };
    let challenges = RamRaClaimReductionChallenges {
        gamma: Scalar::from_u64(37),
    };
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
    let slot = backend.slot(RamRa, Box::new(ReferenceBackend));
    let invalid = fixture_with_addresses(log_t, 16385, |i| if i == 16384 { 0x1200 } else { 0 });
    assert!(matches!(
        slot.prepare(&mut ProofSession::default(), &invalid, inputs()),
        Err(KernelError::InvariantViolation { .. })
    ));
    for reuse in [false, true] {
        let mut session = ProofSession::default();
        if reuse {
            let rw = RamReadWriteChecking::new(
                ReadWriteDimensions::new(log_t, log_k, log_t, log_k),
                log_k,
                points.raf.iter().skip(log_k).copied().collect(),
                Vec::new(),
            );
            let _prepared = backend
                .slot(RamRw, Box::new(ReferenceBackend))
                .prepare(
                    &mut session,
                    &witness,
                    ProverInputs {
                        relation: &rw,
                        claims: &Default::default(),
                        points: &Default::default(),
                        challenges: &RamReadWriteChallenges {
                            gamma: challenges.gamma,
                        },
                    },
                )
                .unwrap();
        }
        let mut actual = slot.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains("CudaRaScanner"));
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
}
