use std::any::type_name;

use jolt_claims::protocols::jolt::geometry::spartan::SpartanProductDimensions;
use jolt_claims::NoChallenges;
use jolt_field::{Ring, Zero};
use jolt_kernels::__device::{OptimizedProductRemainder, OptimizedProductUniskip};
use jolt_kernels::reference::spartan_product::ReferenceProductRemainder;
use jolt_kernels::uniskip::{ProductUniskipUpstream, UniskipKernel};
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_program::preprocess::BytecodePreprocessing;
use jolt_riscv::JoltInstructionKind as Kind;
use jolt_verifier::stages::stage2::product_remainder::{
    product_remainder_input_values_from_uniskip_output, ProductRemainder,
};
use jolt_verifier::stages::stage2::product_uniskip::ProductUniskipInputClaims;
use jolt_witness::TraceBackend;

use super::{
    cap_dense_rows, check_instruction, check_rounds, fixture, instruction_row, trace_backend,
};
use crate::product::CudaProduct;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn product_uniskip_rounds_and_openings_match_reference() {
    let log_t = 11;
    // Branches, negative right inputs and ShiftData carries above bit 63.
    let all_tags = Kind::ALL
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
    check_product(
        log_t,
        [
            (fixture(log_t, 1024), true, false, 0),
            (fixture(log_t, 1733), false, true, 167),
            (fixture(log_t, 1733), true, true, 167),
            (
                trace_backend(log_t, all_tags, BytecodePreprocessing::default()),
                true,
                false,
                167,
            ),
        ],
    );
}

#[test]
fn product_tables_deferred_to_width_64_match_reference() {
    // 512-cycle tables write at prefix width 64 for 2^15 cycles per worker.
    cap_dense_rows(512);
    check_product(16, [(fixture(16, (1 << 15) + 12_345), true, true, 167)]);
}

fn check_product<const N: usize>(log_t: usize, cases: [(TraceBackend, bool, bool, u64); N]) {
    let mut backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Fallback,
        ..Default::default()
    })
    .unwrap();
    let reference: &dyn UniskipKernel<
        Scalar,
        ProductRemainder<Scalar>,
        ProductUniskipUpstream<Scalar>,
    > = &ReferenceBackend;
    let mut tau: Vec<_> = (0..log_t)
        .map(|i| Scalar::from_u64(13 * i as u64 + 37))
        .collect();
    let high = Scalar::from_u64(71);
    let r = Scalar::from_u64(89);
    for (witness, product_gpu, instruction_gpu, low) in cases {
        // A zero in the first bound coordinate makes round 0 read the
        // device's endpoint at one.
        *tau.get_mut(log_t - 1).unwrap() = Scalar::from_u64(low);
        let relation =
            ProductRemainder::new(SpartanProductDimensions::new(log_t), r, high, tau.clone());
        backend.config.reserve_bytes = if product_gpu { 0 } else { u64::MAX };
        let (front, remainder) = backend.paired::<CudaProduct>(
            Box::new(OptimizedProductUniskip),
            Box::new(OptimizedProductRemainder),
        );
        backend.config.reserve_bytes = if instruction_gpu { 0 } else { u64::MAX };
        let mut cpu = ProofSession::default();
        let mut gpu = ProofSession::default();
        reference.prepare(&mut cpu, log_t, &tau, &witness).unwrap();
        front.prepare(&mut gpu, log_t, &tau, &witness).unwrap();
        assert_eq!(
            front.implementation(&gpu) == type_name::<CudaProduct>(),
            product_gpu
        );
        // The fixture has no stage 1 proof. At each base node the
        // reference's Lagrange kernel picks the corresponding lane.
        let mut upstream = ProductUniskipUpstream {
            openings: ProductUniskipInputClaims {
                product: Scalar::zero(),
                should_branch: Scalar::zero(),
                halt: Scalar::zero(),
                halt_panic: Scalar::zero(),
            },
            claimed_panic: false,
        };
        let [product, should_branch, halt_panic] = [-1, 0, 1].map(|node| {
            let node = Scalar::from_i64(node);
            reference
                .first_round_poly(&mut cpu, &[node], &upstream)
                .unwrap()
                .evaluate(node)
        });
        upstream.openings = ProductUniskipInputClaims {
            product,
            should_branch,
            halt: Scalar::zero(),
            halt_panic,
        };
        let poly = reference
            .first_round_poly(&mut cpu, &[high], &upstream)
            .unwrap();
        assert_eq!(
            front
                .first_round_poly(&mut gpu, &[high], &upstream)
                .unwrap(),
            poly
        );
        let claim = poly.evaluate(r);
        let claims = product_remainder_input_values_from_uniskip_output(claim);
        let points = Default::default();
        let challenges = NoChallenges::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut expected = ReferenceProductRemainder
            .prepare(&mut cpu, &witness, inputs())
            .unwrap();
        let mut actual = remainder.prepare(&mut gpu, &witness, inputs()).unwrap();
        assert_eq!(
            actual.implementation().contains(type_name::<CudaProduct>()),
            product_gpu
        );
        // The device instruction fold runs before product extraction.
        // A host instruction walk instead consumes the product's cache.
        if instruction_gpu {
            check_instruction(&backend, &mut gpu, &witness, &tau, true);
        }
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
        if !instruction_gpu {
            check_instruction(&backend, &mut gpu, &witness, &tau, false);
        }
    }
}
