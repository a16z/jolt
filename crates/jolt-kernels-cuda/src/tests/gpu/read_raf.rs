use std::num::NonZeroUsize;

use jolt_claims::protocols::jolt::geometry::instruction::InstructionReadRafDimensions;
use jolt_claims::protocols::jolt::relations::instruction::{
    InstructionReadRafChallenges, InstructionReadRafInputClaims,
};
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_field::Ring;
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_riscv::JoltInstructionKind as Kind;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_witness::JoltWitnessOracle;

use super::{cap_dense_rows, check_rounds, instruction_row, trace_backend};
use crate::{CudaBackend, CudaConfig, Policy, ReadRaf, Scalar};

#[test]
fn read_raf_matches_reference_across_partial_and_empty_shards() {
    check_read_raf(
        11,
        &[(4, 2021, 1), (8, 963, 0), (8, 1023, 1), (16, 1025, 1)],
    );
}

#[test]
fn read_raf_tables_deferred_to_width_64_match_reference() {
    // 512-row tables store at prefix width 64 for 2^15 cycles per worker,
    // then take one dense bind on the device.
    cap_dense_rows(512);
    check_read_raf(16, &[(8, (1 << 15) + 9731, 0)]);
}

fn check_read_raf(log_t: usize, cases: &[(usize, usize, u64)]) {
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(ReadRaf, Box::new(ReferenceBackend));
    for &(columns, live, last) in cases {
        let rows = Kind::ALL
            .iter()
            .cycle()
            .take(live)
            .enumerate()
            .map(|(i, &kind)| {
                // Keep complete warps in the five-factor case, then end a
                // zero run just before an all-ones upper byte.
                if i < 256 {
                    return instruction_row(Kind::VirtualPow2I, 0, (i % 64) as i128);
                }
                if i == 256 {
                    return instruction_row(Kind::MUL, 257, 0);
                }
                let right = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                // The shift and rotation tables decompose only on thermometer masks, and the
                // W shifts only on word-sized ones.
                let mask = u64::MAX << (i % 64);
                let word = u64::from(u32::MAX << (i % 32));
                let (right, imm) = match kind {
                    Kind::VirtualSRA | Kind::VirtualSRL => (mask, 0),
                    Kind::VirtualSRAW | Kind::VirtualSRLW => (word, 0),
                    Kind::VirtualSRAI
                    | Kind::VirtualSRLI
                    | Kind::VirtualROTRI
                    | Kind::VirtualROTRIW => (right, i128::from(mask)),
                    Kind::VirtualSRAIW | Kind::VirtualSRLIW => (right, i128::from(word)),
                    _ => (right, (i % 64) as i128 - 32),
                };
                instruction_row(kind, right, imm)
            })
            .collect();
        let witness = trace_backend(log_t, rows, Default::default());
        let tau: Vec<_> = (0..log_t)
            .rev()
            .map(|i| Scalar::from_u64(33 * i as u64 + last))
            .collect();
        let evaluate = |id| {
            let table =
                JoltWitnessOracle::<Scalar>::oracle_table(&witness, JoltPolynomialId::Virtual(id))
                    .unwrap();
            Polynomial::new(table).evaluate(&tau)
        };
        let claims = InstructionReadRafInputClaims {
            lookup_output: evaluate(JoltVirtualPolynomial::LookupOutput),
            left_lookup_operand: evaluate(JoltVirtualPolynomial::LeftLookupOperand),
            right_lookup_operand: evaluate(JoltVirtualPolynomial::RightLookupOperand),
        };
        let points = InstructionReadRafInputClaims {
            lookup_output: tau,
            ..Default::default()
        };
        let relation = InstructionReadRaf::new(InstructionReadRafDimensions::new(
            log_t,
            128,
            NonZeroUsize::new(columns).unwrap(),
        ));
        let challenges = InstructionReadRafChallenges {
            gamma: Scalar::from_u64(37),
        };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            challenges: &challenges,
            points: &points,
        };
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        let mut actual = slot
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert!(actual.implementation().contains("CudaReadRaf"));
        check_rounds(
            actual.as_mut(),
            expected.as_mut(),
            &claims,
            relation.input_claim(&claims, &challenges).unwrap(),
        );
    }
}
