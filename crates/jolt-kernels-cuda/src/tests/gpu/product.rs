use std::any::type_name;

use jolt_claims::protocols::jolt::geometry::spartan::SpartanProductDimensions;
use jolt_claims::NoChallenges;
use jolt_field::{Ring, Zero};
use jolt_kernels::__device::{OptimizedProductRemainder, OptimizedProductUniskip};
use jolt_kernels::reference::spartan_product::ReferenceProductRemainder;
use jolt_kernels::uniskip::{ProductUniskipUpstream, UniskipKernel};
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_verifier::stages::stage2::product_remainder::{
    product_remainder_input_values_from_uniskip_output, ProductRemainder,
};
use jolt_verifier::stages::stage2::product_uniskip::ProductUniskipInputClaims;

use super::{cap_dense_rows, check_instruction, check_rounds, fixture};
use crate::product::CudaProduct;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn product_uniskip_rounds_and_openings_match_reference() {
    check_product(
        11,
        &[(1024, true, false), (1733, false, true), (1733, true, true)],
    );
}

#[test]
fn product_tables_deferred_to_width_64_match_reference() {
    // 512-cycle tables write at prefix width 64 for 2^15 cycles per worker.
    cap_dense_rows(512);
    check_product(16, &[((1 << 15) + 12_345, true, true)]);
}

fn check_product(log_t: usize, cases: &[(usize, bool, bool)]) {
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
    let tau: Vec<_> = (0..log_t)
        .map(|i| Scalar::from_u64(13 * i as u64 + 37))
        .collect();
    let high = Scalar::from_u64(71);
    let r = Scalar::from_u64(89);
    let relation =
        ProductRemainder::new(SpartanProductDimensions::new(log_t), r, high, tau.clone());
    for &(physical, product_gpu, instruction_gpu) in cases {
        backend.config.reserve_bytes = if product_gpu { 0 } else { u64::MAX };
        let (front, remainder) = backend.paired::<CudaProduct>(
            Box::new(OptimizedProductUniskip),
            Box::new(OptimizedProductRemainder),
        );
        backend.config.reserve_bytes = if instruction_gpu { 0 } else { u64::MAX };
        let witness = fixture(log_t, physical);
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
