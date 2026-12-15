//! The Whiteout Σ-protocol on synthetic residual relations.
//!
//! - completeness at two ring dimensions;
//! - the verifier's rejection of every violated row class, with the
//!   prover's self-checks bypassed;
//! - each self-check firing on its own case;
//! - an independent oracle for `ct Q_μ(1, s)`;
//! - the pinned row `L`, algebraic properties, the abort rate at two α, the
//!   response's moments, and tamper rejection.

use std::f64::consts::LN_2;
use std::sync::Mutex;

use jolt_algebra::{CyclotomicRing, Field, One, Ring, Zero};
use jolt_crypto::lattice::{MatrixShape, MatrixView, CHALLENGE_RING_DIM};
use jolt_crypto::sample::GaussianWidth;
use jolt_poly::EqPolynomial;
use jolt_transcript::{verifier_transcript, Blake2b512, BytesMsg, ProverState, VerifierState};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

use super::challenge::{
    challenge_ring, challenge_times_i64_add_into, challenge_times_i64_into, challenge_times_ring,
};
use super::fixture::RawImages;
use super::fixture::{
    digits, layout, lengths, pad_commitment, residual_matrices, residual_segments, stream,
    Instance, F, PAD_RANDOMNESS_COLUMNS, PAD_RANK,
};
use super::labels::RowLabels;
use super::lift::constant_ring;
use super::params::EPSILON_BITS;
use super::placement::{PadPlace, PadPlacement, OPERAND_LEVELS, PAD_LEVELS};
use super::response::{ResponseProver, ResponseRows, ResponseStatement, ResponseWitness};
use super::segments::SegmentRole;
use super::sigma::{response_num_vars, take_rejected, SelfChecks};
use super::test_support::{
    prove_instance as prove, verify_instance, CheckingResponseProver, SendingResponseProver, LABEL,
    PROTOCOL,
};
use super::transport::receive_values;
use super::verify_sigma;
use super::{
    BlockTarget, ImageCompression, ResidualBlock, ResponseSegment, SegmentTable, SigmaParams,
    SigmaSetup, WhiteoutError,
};
use crate::masking::{
    AffineRow, MaskedOperand, PadIndex, ProductOperand, ProductPair, ResidualRelation, ResidualVar,
    ZkError,
};

/// Verifies a proof of `relation` with the statement's own checker.
fn verify<const D: usize>(
    instance: &Instance<D>,
    relation: &ResidualRelation<F>,
    proof: &[u8],
) -> Result<(), ZkError> {
    verify_instance(instance, relation, proof, &CheckingResponseProver)
}

fn prove_checked<const D: usize>(instance: &Instance<D>, seed: u64) -> Result<Vec<u8>, ZkError> {
    let setup = instance.setup();
    let lifted = setup.lift(&instance.relation, &instance.claims)?;
    prove(
        instance,
        &setup,
        &lifted,
        &CheckingResponseProver,
        SelfChecks::Run,
        seed,
    )
    .map(|(proof, _)| proof)
}

/// Records each accepted response's Gaussian-block coefficients.
#[derive(Default)]
struct CapturingResponseProver {
    accepted: Mutex<Vec<Vec<i64>>>,
}

impl<const D: usize> ResponseProver<F, D> for CapturingResponseProver {
    type Sponge = Blake2b512;

    fn compression(&self) -> &dyn ImageCompression<F> {
        &RawImages
    }

    fn prove_response(
        &self,
        statement: &ResponseStatement<'_, F, D>,
        witness: &ResponseWitness,
        transcript: &mut ProverState<Blake2b512>,
    ) -> Result<(), ZkError> {
        let mut z = Vec::new();
        let mut rest = witness.digits.as_slice();
        for segment in statement.layout()?.segments {
            if let ResponseSegment::Response {
                coefficients,
                digits,
                ..
            } = segment
            {
                let (planes, tail) = rest.split_at(coefficients * digits);
                rest = tail;
                let mut values = vec![0i64; coefficients];
                for plane in planes.chunks_exact(coefficients).rev() {
                    for (value, &digit) in values.iter_mut().zip(plane) {
                        *value = *value * 16 + i64::from(digit);
                    }
                }
                z.extend(values);
            }
        }
        self.accepted.lock().unwrap().push(z);
        SendingResponseProver.prove_response(statement, witness, transcript)
    }

    fn verify_response(
        &self,
        statement: &ResponseStatement<'_, F, D>,
        transcript: &mut VerifierState<'_, Blake2b512>,
    ) -> Result<(), ZkError> {
        CheckingResponseProver.verify_response(statement, transcript)
    }
}

/// [`ResponseStatement::weigh`]'s `a` written out, read in uneven ranges
/// that cross segment and plane boundaries, and `b`. The ranges must agree
/// with one fill of the whole table.
#[expect(clippy::panic_in_result_fn, reason = "the checks are the test")]
fn dense_weights<const D: usize>(
    statement: &ResponseStatement<'_, F, D>,
    weights: &ResponseRows<F>,
    alpha: F,
) -> Result<(Vec<F>, F), WhiteoutError> {
    let (factored, b) = statement.weigh(weights, alpha)?;
    let mut a = vec![F::zero(); factored.len()];
    factored.fill(0, &mut a)?;
    let mut ranged = vec![F::zero(); factored.len()];
    for (index, chunk) in ranged.chunks_mut(1013).enumerate() {
        factored.fill(index * 1013, chunk)?;
    }
    assert_eq!(a, ranged);
    assert!(factored.fill(1, &mut a).is_err());
    Ok((a, b))
}

/// A pair's operand, which the fixture states as a masked slot.
#[expect(clippy::panic, reason = "tests fail loudly")]
fn masked(pair: &mut ProductPair<F>) -> &mut MaskedOperand<F> {
    match &mut pair.x {
        ProductOperand::Masked(operand) => operand,
        ProductOperand::Affine(_) => panic!("the fixture's operands are masked slots"),
    }
}

fn whiteout_error(error: &ZkError) -> Option<&WhiteoutError> {
    if let ZkError::Whiteout(source) = error {
        source.downcast_ref::<WhiteoutError>()
    } else {
        None
    }
}

#[test]
fn honest_proofs_verify_over_two_ring_dimensions() {
    let small = Instance::<64>::new(1);
    verify(&small, &small.relation, &prove_checked(&small, 2).unwrap()).unwrap();
    let large = Instance::<256>::new(3);
    verify(&large, &large.relation, &prove_checked(&large, 4).unwrap()).unwrap();
}

/// The cases each self-check exists for, with the prover's checks
/// bypassed: the verifier rejects every one at Item 5, `ct(h) = 0`.
#[test]
fn verifier_rejects_each_violated_row_class_at_item_five() {
    let cases: Vec<(&str, Instance<64>)> = vec![
        ("affine row", {
            let mut instance = Instance::new(20);
            instance.relation.affine[0].constant += F::one();
            instance
        }),
        ("product row", {
            let mut instance = Instance::new(21);
            masked(&mut instance.relation.products[0].rest[0]).masked += F::one();
            instance
        }),
        ("scalarity row", {
            let mut instance = Instance::new(22);
            let operand = instance.start(SegmentRole::OperandDigits);
            instance.s[operand + 1] = 1;
            instance.reopen();
            instance
        }),
        ("ct(g)", {
            let mut instance = Instance::new(23);
            let pad = instance.start(SegmentRole::PadDigits);
            let g = pad + PadPlacement::new(&layout()).unwrap().g_ring(0) * CHALLENGE_RING_DIM;
            instance.s[g] = if instance.s[g] == 7 {
                6
            } else {
                instance.s[g] + 1
            };
            instance.reopen();
            instance
        }),
    ];
    for (name, instance) in cases {
        let setup = instance.setup();
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let (proof, _) = prove(
            &instance,
            &setup,
            &lifted,
            &SendingResponseProver,
            SelfChecks::Skip,
            7,
        )
        .unwrap();
        let error = verify(&instance, &instance.relation, &proof).unwrap_err();
        assert_eq!(
            whiteout_error(&error),
            Some(&WhiteoutError::ResponseRejected("ct(h)")),
            "{name}: {error:?}"
        );
    }
}

/// The lift takes only pairs whose operands are masked operand pads.
#[test]
fn lift_rejects_affine_operands() {
    let instance = Instance::<64>::new(18);
    let mut relation = instance.relation.clone();
    let x = &mut relation.products[0].rest[0].x;
    *x = ProductOperand::Affine(x.form());
    assert!(matches!(
        instance.setup().lift(&relation, &instance.claims),
        Err(WhiteoutError::InvalidRelation(_))
    ));
}

/// Each self-check fires on its own case, with the exact row or variant.
#[test]
fn each_self_check_fires_on_its_own_case() {
    let affine_rows = 2;
    let scalarity_rows = 2 * 63;
    let check = |instance: &Instance<64>, expected: WhiteoutError| {
        let error = prove_checked(instance, 9).unwrap_err();
        assert_eq!(whiteout_error(&error), Some(&expected), "{error:?}");
    };

    let mut affine = Instance::<64>::new(10);
    affine.relation.affine[0].constant += F::one();
    check(&affine, WhiteoutError::ResidualUnsatisfied { row: 0 });

    // Coefficient 1 of operand 0's digit polynomial 0: scalarity row r = 1.
    let mut scalarity = Instance::<64>::new(11);
    let operand = scalarity.start(SegmentRole::OperandDigits);
    scalarity.s[operand + 1] = 1;
    scalarity.reopen();
    check(
        &scalarity,
        WhiteoutError::ResidualUnsatisfied { row: affine_rows },
    );

    let mut product = Instance::<64>::new(12);
    masked(&mut product.relation.products[0].rest[0]).masked += F::one();
    check(
        &product,
        WhiteoutError::ResidualUnsatisfied {
            row: affine_rows + scalarity_rows,
        },
    );

    let mut mask = Instance::<64>::new(13);
    let pad = mask.start(SegmentRole::PadDigits);
    let g = pad + PadPlacement::new(&layout()).unwrap().g_ring(0) * CHALLENGE_RING_DIM;
    mask.s[g] = if mask.s[g] == 7 { 6 } else { mask.s[g] + 1 };
    mask.reopen();
    check(
        &mask,
        WhiteoutError::ResidualUnsatisfied {
            row: affine_rows + scalarity_rows + 1,
        },
    );

    let mut opening = Instance::<64>::new(14);
    opening.u[0] += CyclotomicRing::one();
    check(&opening, WhiteoutError::ResidualOpeningMismatch);

    // A randomness digit outside its alphabet, with the images recomputed:
    // no row and no opening is affected.
    let mut alphabet = Instance::<64>::new(15);
    let randomness = alphabet.start(SegmentRole::ResidualRandomness);
    alphabet.s[randomness] = 9;
    alphabet.reopen();
    check(&alphabet, WhiteoutError::WitnessOutsideAlphabet);
}

/// `ct Q_μ(1, s)` on arbitrary `s` against an independent decoding:
/// `Σ μ_row · row(s) + ct(g)`, where a product row's term includes the
/// difference `Σ_r P_x[r]·Y_{64−r}` that a non-constant operand adds. At
/// `D = 256` the decoding reads challenge-ring element `E·m + k` as native
/// coefficients `m·i + k` of element `E` (the stride map of §0).
#[test]
fn quadratic_constant_term_matches_an_independent_decoding() {
    check_quadratic_against_decoding::<64>(30);
    check_quadratic_against_decoding::<256>(32);
}

fn check_quadratic_against_decoding<const D: usize>(seed: u64) {
    let instance = Instance::<D>::new(seed);
    let setup = instance.setup();
    let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
    let mut rng = ChaCha20Rng::seed_from_u64(seed + 1);
    let rho: Vec<F> = (0..lifted.labels().num_challenges())
        .map(|_| F::random(&mut rng))
        .collect();
    // Arbitrary digits everywhere, including non-constant operand digits
    // and a g with a nonzero constant term.
    let s: Vec<i64> = digits(&mut rng, instance.s.len());

    let aggregated = lifted.aggregate(&rho).unwrap();
    let tables = lifted.claim_tables().unwrap();
    let parts = aggregated.linear_parts(&tables, &s[..], false).unwrap();
    let actual = aggregated
        .quadratic(&constant_ring(F::one()), &parts)
        .constant_term();

    // Independent decoding.
    let placement = PadPlacement::new(&layout()).unwrap();
    let pad = instance.start(SegmentRole::PadDigits);
    let operand_start = instance.start(SegmentRole::OperandDigits);
    // Challenge-ring element `ring` (counted from the start of s) and its
    // coefficient `i`.
    let m = D / 64;
    let coefficient = |ring: usize, i: usize| F::from_i64(s[(ring / m) * D + m * i + ring % m]);
    let radix16 = F::from_u64(16);
    let radix256 = F::from_u64(256);
    let operand_poly = |operand: usize| -> Vec<F> {
        (0..64)
            .map(|i| {
                (0..OPERAND_LEVELS).rev().fold(F::zero(), |acc, level| {
                    acc * radix256 + coefficient(operand_start / 64 + operand * 16 + level, i)
                })
            })
            .collect()
    };
    let pad_value = |index: usize| match placement.place(PadIndex(index)).unwrap() {
        PadPlace::Regular { group, position } => {
            (0..PAD_LEVELS).rev().fold(F::zero(), |acc, level| {
                acc * radix16 + coefficient(pad / 64 + group * 32 + level, position)
            })
        }
        PadPlace::Operand(operand) => operand_poly(operand)[0],
    };
    let w_len: usize = lengths::<D>(1)[..2].iter().sum::<usize>() * 64;
    let eq = EqPolynomial::new(instance.claims.points[0].clone()).evaluations();
    let claim: F = s[..w_len]
        .iter()
        .zip(&eq)
        .map(|(&w, e)| F::from_i64(w) * *e)
        .sum();
    let row_value = |row: &AffineRow<F>| {
        row.terms
            .iter()
            .fold(row.constant, |acc, &(variable, weight)| {
                acc + weight
                    * match variable {
                        ResidualVar::Pad(pad) => pad_value(pad.0),
                        ResidualVar::Witness(_) => claim,
                    }
            })
    };
    // Y(1, s)'s ring coefficients, from Y's field weights: coefficient t of
    // σ(ℓ̂)·s_k is Σ_i ℓ̂_i s_k[i + t], negated past X^64.
    let lift_ring = |row: &AffineRow<F>| -> Vec<F> {
        // Direct correlation: coefficient t = Σ_k Σ_i ℓ̂_{k,i} s_k[i + t].
        let mut weights: Vec<(usize, usize, F)> = Vec::new();
        for &(variable, weight) in &row.terms {
            match variable {
                ResidualVar::Pad(pad_index) => match placement.place(pad_index).unwrap() {
                    PadPlace::Regular { group, position } => {
                        let mut power = weight;
                        for level in 0..PAD_LEVELS {
                            weights.push((pad / 64 + group * 32 + level, position, power));
                            power *= radix16;
                        }
                    }
                    PadPlace::Operand(operand) => {
                        let mut power = weight;
                        for level in 0..OPERAND_LEVELS {
                            weights.push((operand_start / 64 + operand * 16 + level, 0, power));
                            power *= radix256;
                        }
                    }
                },
                ResidualVar::Witness(_) => {
                    for (n, e) in eq.iter().enumerate().take(w_len) {
                        let (element, j) = (n / D, n % D);
                        weights.push((element * m + j % m, j / m, *e * weight));
                    }
                }
            }
        }
        let mut ring = vec![F::zero(); 64];
        for (ring_index, i, weight) in weights {
            for (t, dst) in ring.iter_mut().enumerate() {
                let value = if i + t < 64 {
                    coefficient(ring_index, i + t)
                } else {
                    -coefficient(ring_index, i + t - 64)
                };
                *dst += weight * value;
            }
        }
        ring
    };
    let labels = lifted.labels();
    let weight = |label: usize| labels.weight(label, &rho).unwrap();
    let mut expected = F::zero();
    for (index, row) in instance.relation.affine.iter().enumerate() {
        expected += weight(labels.affine(index)) * row_value(row);
    }
    for operand in 0..2 {
        for (r, coefficient) in operand_poly(operand).iter().enumerate().skip(1) {
            expected += weight(RowLabels::scalarity(operand, r)) * *coefficient;
        }
    }
    for (index, product) in instance.relation.products.iter().enumerate() {
        let mut term = -row_value(&product.z);
        for pair in product.pairs() {
            let operand = layout()
                .operand_pads
                .iter()
                .position(|pad| *pad == pair.x.masked().unwrap().pad)
                .unwrap();
            let p_x = operand_poly(operand);
            let y = lift_ring(&pair.y);
            let difference: F = (1..64).map(|r| p_x[r] * y[64 - r]).sum();
            term += (pair.x.masked().unwrap().masked - p_x[0]) * row_value(&pair.y) + difference;
        }
        expected += weight(labels.product(index)) * term;
    }
    expected += (0..PAD_LEVELS).rev().fold(F::zero(), |acc, level| {
        acc * radix16 + coefficient(pad / 64 + placement.g_ring(level), 0)
    });
    assert_eq!(actual, expected);
}

/// `L·r` is `π_0` of row `rank` of the pad view on the randomness columns.
#[test]
fn l_row_is_row_rank_of_the_pad_view() {
    let instance = Instance::<256>::new(40);
    let setup = instance.setup();
    let pads = pad_commitment::<256>();
    let width = pads
        .geometry()
        .segments()
        .iter()
        .map(|s| s.len / 4)
        .sum::<usize>();
    let data = stream(1 << 18, 21);
    let view = MatrixView::new(
        MatrixShape {
            rows: PAD_RANK + 1,
            width,
            ring_dim: 256,
        },
        &data,
    )
    .unwrap();
    let randomness = setup.table().unique(SegmentRole::PadRandomness).unwrap();
    let r = &instance.s[randomness.coefficients()];
    let mut row = CyclotomicRing::<F, 256>::zero();
    for (j, chunk) in r.as_chunks::<256>().0.iter().enumerate() {
        let entry = CyclotomicRing::<F, 256>::from_slice(
            view.entry(PAD_RANK, width - PAD_RANDOMNESS_COLUMNS + j)
                .unwrap(),
        );
        let value =
            CyclotomicRing::from_slice(&chunk.iter().map(|&v| F::from_i64(v)).collect::<Vec<_>>());
        row += entry * value;
    }
    let expected: Vec<F> = row.coefficients().iter().step_by(4).copied().collect();
    assert_eq!(
        setup
            .l_row()
            .apply(&instance.s, 8)
            .unwrap()
            .coefficients()
            .to_vec(),
        expected
    );
}

/// `Q_μ(c, z) = c² h + c B_μ + Q_μ(0, y)` for `z = c·s + y`, the linear
/// parts at `z` are those at `y` plus `c` times those at `s`, and
/// `N(c·s) = c·N(s)`. (θ is pinned by the statement check on every honest
/// proof and by the θ-digit tamper.)
#[test]
fn quadratic_polar_quotient_and_linearity_identities() {
    let instance = Instance::<256>::new(50);
    let setup = instance.setup();
    let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
    let mut rng = ChaCha20Rng::seed_from_u64(51);
    let rho: Vec<F> = (0..lifted.labels().num_challenges())
        .map(|_| F::random(&mut rng))
        .collect();
    let aggregated = lifted.aggregate(&rho).unwrap();
    let tables = lifted.claim_tables().unwrap();
    let s = &instance.s;
    let y: Vec<i64> = (0..s.len())
        .map(|_| i64::from(rng.next_u32() % 2001) - 1000)
        .collect();
    let mut c = [0i8; 64];
    for coefficient in c.iter_mut().take(20) {
        *coefficient = (rng.next_u32() % 5) as i8 - 2;
    }
    let mut shift = vec![0i64; s.len()];
    challenge_times_i64_into(&c, 256, s, &mut shift).unwrap();
    let z: Vec<i64> = y.iter().zip(&shift).map(|(y, v)| y + v).collect();
    let c_ring = challenge_ring::<F>(&c);
    let parts_s = aggregated.linear_parts(&tables, &s[..], false).unwrap();
    let parts_y = aggregated.linear_parts(&tables, &y[..], false).unwrap();
    let parts_z = aggregated.linear_parts(&tables, &z[..], false).unwrap();
    let h = aggregated.quadratic(&constant_ring(F::one()), &parts_s);
    assert!(parts_y.shifted(&c_ring, &parts_s) == parts_z);
    assert_eq!(
        aggregated.quadratic(&c_ring, &parts_z),
        c_ring * c_ring * h
            + c_ring * aggregated.polar(&parts_s, &parts_y)
            + aggregated.quadratic_at_zero(&parts_y)
    );

    // N(c·s) = c·N(s), gadget block included.
    let n_cs = setup.linear().apply(&shift, 1 << 12).unwrap();
    let n_s = setup.linear().apply(s, 1 << 7).unwrap();
    for (lhs, rhs) in n_cs.iter().zip(&n_s) {
        assert_eq!(*lhs, challenge_times_ring(&c, rhs));
    }
}

#[test]
fn setups_reject_mixed_ring_dimensions() {
    let mut segments = residual_segments::<64>(1);
    segments[1].native_dim = 128;
    segments[1].len = 8;
    let (a, _) = residual_matrices::<64>(1);
    let blocks = vec![ResidualBlock {
        matrix: a,
        input: 0..2,
        gadget: None,
        target: BlockTarget::Public(vec![CyclotomicRing::zero()]),
    }];
    let pads = pad_commitment::<64>();
    let v_matrix = SigmaSetup::v_matrix_of(&blocks, &pads, 1, &stream(1 << 18, 31)).unwrap();
    let result = SigmaSetup::new(
        segments,
        blocks,
        &pads,
        BlockTarget::Public(vec![CyclotomicRing::zero(); PAD_RANK]),
        v_matrix,
    );
    assert!(matches!(result, Err(WhiteoutError::InvalidRelation(_))));
}

/// The expected attempt count `M = exp(t/α + 1/(2α²))`, `t = √(2 ε ln 2)`,
/// when the box holds essentially all of `π_0`.
fn predicted_repetition_rate(alpha: u32) -> f64 {
    let t = (2.0 * f64::from(EPSILON_BITS) * LN_2).sqrt();
    let alpha = f64::from(alpha);
    (t / alpha + 1.0 / (2.0 * alpha * alpha)).exp()
}

/// The mean attempt count over 300 proofs is within 4σ of `M`, at the
/// paper's α = 16 and at α = 10 (`M ≈ 3.99`), which a wrong rate would leave.
/// The production α rejects too rarely to measure here; its `T_att` is
/// pinned in `tests/whiteout_params.rs`.
#[test]
fn abort_rate_matches_the_repetition_rate() {
    const PROOFS: u64 = 300;
    let instance = Instance::<64>::new(60);
    for alpha in [16, 10] {
        let setup = instance.setup().with_alpha(alpha).unwrap();
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let attempts: Vec<f64> = (0..PROOFS)
            .map(|seed| {
                prove(
                    &instance,
                    &setup,
                    &lifted,
                    &SendingResponseProver,
                    SelfChecks::Run,
                    seed,
                )
                .unwrap()
                .1 as f64
            })
            .collect();
        let m = predicted_repetition_rate(alpha);
        let mean = attempts.iter().sum::<f64>() / PROOFS as f64;
        let standard_error = ((1.0 - 1.0 / m) * m * m / PROOFS as f64).sqrt();
        assert!(
            (mean - m).abs() < 4.0 * standard_error,
            "α = {alpha}: mean attempts {mean:.3}, predicted M = {m:.3} ± {standard_error:.3}"
        );
    }
}

/// On the Gaussian witness block, the accepted `z` has the configured
/// Gaussian's mean, variance and fourth moment.
#[test]
fn accepted_responses_have_the_configured_moments() {
    let instance = Instance::<64>::new(61);
    let setup = instance.setup();
    let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
    let capture = CapturingResponseProver::default();
    for seed in 0..300 {
        let _ = prove(&instance, &setup, &lifted, &capture, SelfChecks::Run, seed).unwrap();
    }
    let params = SigmaParams::derive(setup.table()).unwrap();
    let block = params.blocks()[0];
    let start = setup.table().placed()[block.segment].coefficient;
    let sigma = params.width() as f64 / (2.0 * LN_2).sqrt();
    let samples: Vec<f64> = capture
        .accepted
        .lock()
        .unwrap()
        .iter()
        .flat_map(|z| {
            z[start..start + block.len]
                .iter()
                .map(|&z| z as f64 / sigma)
        })
        .collect();
    let n = samples.len() as f64;
    let moment = |k: i32| samples.iter().map(|z| z.powi(k)).sum::<f64>() / n;
    assert!(moment(1).abs() < 5.0 / n.sqrt(), "mean {}", moment(1));
    assert!(
        (moment(2) - 1.0).abs() < 5.0 * (2.0 / n).sqrt(),
        "variance ratio {}",
        moment(2)
    );
    assert!(
        (moment(4) - 3.0).abs() < 5.0 * (96.0 / n).sqrt(),
        "fourth moment {}",
        moment(4)
    );
}

#[test]
fn tampered_proofs_are_rejected() {
    let instance = Instance::<64>::new(70);
    let proof = prove_checked(&instance, 71).unwrap();
    let u_bytes = instance.u.len() * 64 * 16;
    let images = u_bytes + instance.t_p.len() * 64 * 16;
    let t_d = 64 * 16;
    // A byte of u_a, of t_p, of t_D, of the nonce, of a z digit, and of a θ
    // digit (θ ends the proof).
    for position in [
        3,
        u_bytes + 5,
        images + 7,
        images + t_d + 9,
        images + t_d + 32 + 11,
        proof.len() - 5,
    ] {
        let mut tampered = proof.clone();
        tampered[position] ^= 1;
        assert!(
            verify(&instance, &instance.relation, &tampered).is_err(),
            "tampered byte {position} was accepted"
        );
    }
    assert!(verify(&instance, &instance.relation, &proof[..proof.len() - 1]).is_err());

    // The verifier's relation, changed in one constant, rejects.
    let mut relation = instance.relation.clone();
    relation.affine[0].constant += F::one();
    assert!(verify(&instance, &relation, &proof).is_err());
}

/// A compressed target's payload must have the compression map's length:
/// one coefficient short or long is rejected, not padded or truncated.
#[test]
fn payloads_of_the_wrong_length_are_rejected() {
    let instance = Instance::<64>::new(72);
    let proof = prove_checked(&instance, 73).unwrap();
    for edit in [
        (|payload: &mut Vec<F>| payload.truncate(payload.len() - 1)) as fn(&mut Vec<F>),
        |payload| payload.push(F::zero()),
    ] {
        let mut transcript = verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), &proof);
        let mut targets =
            [instance.u.len(), instance.t_p.len()].map(|rings| BlockTarget::Compressed {
                payload: receive_values::<F, _>(&mut transcript, rings * 64).unwrap(),
                image: None,
            });
        if let BlockTarget::Compressed { payload, .. } = &mut targets[0] {
            edit(payload);
        }
        let setup = instance.setup_with(targets);
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let error =
            verify_sigma(&setup, &lifted, &mut transcript, &CheckingResponseProver).unwrap_err();
        assert_eq!(
            whiteout_error(&error),
            Some(&WhiteoutError::ResponseRejected(
                "compressed payload length"
            )),
            "{error:?}"
        );
    }
}

/// Records the verifier's `ρ`.
struct RhoCapture(Mutex<Vec<F>>);

impl<const D: usize> ResponseProver<F, D> for RhoCapture {
    type Sponge = Blake2b512;

    fn compression(&self) -> &dyn ImageCompression<F> {
        &RawImages
    }

    fn prove_response(
        &self,
        _: &ResponseStatement<'_, F, D>,
        _: &ResponseWitness,
        _: &mut ProverState<Blake2b512>,
    ) -> Result<(), ZkError> {
        unreachable!("verifier only")
    }

    fn verify_response(
        &self,
        statement: &ResponseStatement<'_, F, D>,
        _: &mut VerifierState<'_, Blake2b512>,
    ) -> Result<(), ZkError> {
        *self.0.lock().unwrap() = statement.rho().to_vec();
        Ok(())
    }
}

/// The Σ-protocol absorbs the compressed targets' payloads itself, before
/// `ρ`: a verifier holding a moved payload, or the two targets swapped,
/// draws a different `ρ` from the same proof, so no caller can leave `cm`
/// free until after the challenges.
#[test]
fn rho_binds_the_compressed_targets() {
    let instance = Instance::<64>::new(74);
    let proof = prove_checked(&instance, 75).unwrap();
    let rho = |edit: fn(&mut [BlockTarget<F, 64>; 2])| -> Vec<F> {
        let mut transcript = verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), &proof);
        let mut targets =
            [instance.u.len(), instance.t_p.len()].map(|rings| BlockTarget::Compressed {
                payload: receive_values::<F, _>(&mut transcript, rings * 64).unwrap(),
                image: None,
            });
        edit(&mut targets);
        let setup = instance.setup_with(targets);
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let capture = RhoCapture(Mutex::new(Vec::new()));
        verify_sigma(&setup, &lifted, &mut transcript, &capture).unwrap();
        capture.0.into_inner().unwrap()
    };
    let honest = rho(|_| {});
    assert_ne!(honest, []);
    let moved = rho(|targets| {
        if let BlockTarget::Compressed { payload, .. } = &mut targets[0] {
            payload[1] += F::one();
        }
    });
    assert_ne!(moved, honest);
    let swapped = rho(|targets| targets.swap(0, 1));
    assert_ne!(swapped, honest);
}

/// A rejected attempt's `(t_D, n)` with the accepted `z` does not verify.
/// Runs at the paper's α = 16, where rejections are common.
#[test]
fn rejected_attempts_cannot_be_substituted() {
    let instance = Instance::<64>::new(80);
    // Each NARG message is an 8-byte length, then its bytes: the two
    // images, then `t_D`, then the nonce.
    let images = 2 * 8 + (instance.u.len() + instance.t_p.len()) * 64 * 16;
    let mut seed = 81;
    let (proof, rejected) = loop {
        let _ = take_rejected();
        let setup = instance.setup().with_alpha(16).unwrap();
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let (proof, attempts) = prove(
            &instance,
            &setup,
            &lifted,
            &CheckingResponseProver,
            SelfChecks::Run,
            seed,
        )
        .unwrap();
        if attempts > 1 {
            break (proof, take_rejected().remove(0));
        }
        seed += 1;
    };
    let (t_d, nonce) = rejected;
    let mut substituted = proof.clone();
    let t_d_at = images + 8;
    let nonce_at = t_d_at + t_d.len() + 8;
    substituted[t_d_at..t_d_at + t_d.len()].copy_from_slice(&t_d);
    substituted[nonce_at..nonce_at + 32].copy_from_slice(&nonce);
    assert_ne!(substituted, proof);
    assert!(verify(&instance, &instance.relation, &substituted).is_err());
}

#[test]
fn widths_past_every_digit_count_are_rejected() {
    let table = SegmentTable::new(residual_segments::<64>(1)).unwrap();
    // The sampler's largest width needs more than fifteen digits for its box.
    assert_eq!(
        SigmaParams::new(&table, 1 << 58),
        Err(WhiteoutError::Overflow)
    );
    assert_eq!(
        SigmaParams::new(&table, (1 << 58) + 1),
        Err(WhiteoutError::WidthOutOfRange {
            width: (1 << 58) + 1
        })
    );
}

/// Checks the response rows on the accepted witness: Items 2, 3 and 5
/// vanish, Item 4's target is `Σ U_i W_i`, and the transposed rows agree
/// with the rows on the witness and on arbitrary digits, for all weights
/// and for each row family's weights alone.
struct RowCheckingResponseProver;

impl<const D: usize> ResponseProver<F, D> for RowCheckingResponseProver {
    type Sponge = Blake2b512;

    fn compression(&self) -> &dyn ImageCompression<F> {
        &RawImages
    }

    #[expect(clippy::panic_in_result_fn, reason = "the checks are the test")]
    fn prove_response(
        &self,
        statement: &ResponseStatement<'_, F, D>,
        witness: &ResponseWitness,
        transcript: &mut ProverState<Blake2b512>,
    ) -> Result<(), ZkError> {
        let mut rng = ChaCha20Rng::seed_from_u64(41);
        let alpha = F::random(&mut rng);
        let rows = statement.rows(&witness.digits, alpha)?;
        assert!(rows.v_image.iter().chain(&rows.linear).all(F::is_zero));
        assert!(rows.ct_h.is_zero());
        let products: F = rows
            .product_x
            .iter()
            .zip(&rows.product_y)
            .map(|(x, y)| *x * *y)
            .sum();
        assert_eq!(rows.product_target, products);

        let shape = statement.row_shape();
        let mut random = |len: usize| (0..len).map(|_| F::random(&mut rng)).collect::<Vec<F>>();
        let weights = ResponseRows {
            v_image: random(shape.v_image),
            linear: random(shape.linear),
            ct_h: random(1)[0],
            product_target: random(1)[0],
            product_x: random(shape.products),
            product_y: random(shape.products),
        };
        let (a, b) = dense_weights(statement, &weights, alpha)?;
        let arbitrary: Vec<i8> = digits(&mut rng, witness.digits.len())
            .into_iter()
            .map(|digit| digit as i8)
            .collect();
        let contract = |a: &[F], b: F, e: &[i8]| -> F {
            a.iter()
                .zip(e)
                .map(|(a, &digit)| *a * F::from_i64(i64::from(digit)))
                .sum::<F>()
                + b
        };
        for e in [&witness.digits, &arbitrary] {
            assert_eq!(
                contract(&a, b, e),
                weights.dot(&statement.rows(e, alpha)?).unwrap()
            );
        }

        // Each row family alone transposes to nonzero weights, which see
        // the arbitrary digits' violation of that family.
        let zero = |len: usize| vec![F::zero(); len];
        let empty = ResponseRows {
            v_image: zero(shape.v_image),
            linear: zero(shape.linear),
            ct_h: F::zero(),
            product_target: F::zero(),
            product_x: zero(shape.products),
            product_y: zero(shape.products),
        };
        let families = [
            ResponseRows {
                v_image: weights.v_image.clone(),
                ..empty.clone()
            },
            ResponseRows {
                linear: weights.linear.clone(),
                ..empty.clone()
            },
            ResponseRows {
                ct_h: weights.ct_h,
                ..empty.clone()
            },
            ResponseRows {
                product_target: weights.product_target,
                ..empty.clone()
            },
            ResponseRows {
                product_x: weights.product_x.clone(),
                ..empty.clone()
            },
            ResponseRows {
                product_y: weights.product_y.clone(),
                ..empty
            },
        ];
        let honest = statement.rows(&witness.digits, alpha)?;
        for family in families.iter().chain(std::iter::once(&weights)) {
            let (a, b) = dense_weights(statement, family, alpha)?;
            assert!(a.iter().any(|a| !a.is_zero()));
            // The factored row at a point against the dense weights' MLE,
            // over one variable past `e`'s length.
            let point: Vec<F> = (0..=a.len().next_power_of_two().trailing_zeros())
                .map(|_| F::random(&mut rng))
                .collect();
            let eq = EqPolynomial::new(point.iter().rev().copied().collect()).evaluations();
            let dense: F = a.iter().zip(&eq).map(|(a, eq)| *a * *eq).sum();
            assert_eq!(statement.weight_at(family, alpha, &point)?, dense);
            assert_eq!(
                b,
                family
                    .dot(&statement.rows(&vec![0; a.len()], alpha)?)
                    .unwrap()
            );
            let change = contract(&a, b, &arbitrary) - contract(&a, b, &witness.digits);
            assert!(!change.is_zero());
            assert_eq!(
                change,
                family.dot(&statement.rows(&arbitrary, alpha)?).unwrap()
                    - family.dot(&honest).unwrap()
            );
        }

        SendingResponseProver.prove_response(statement, witness, transcript)
    }

    fn verify_response(
        &self,
        statement: &ResponseStatement<'_, F, D>,
        transcript: &mut VerifierState<'_, Blake2b512>,
    ) -> Result<(), ZkError> {
        CheckingResponseProver.verify_response(statement, transcript)
    }
}

#[test]
fn response_rows_vanish_on_the_witness_and_transpose_exactly() {
    fn check<const D: usize>(seed: u64) {
        let instance = Instance::<D>::new(seed);
        let setup = instance.setup();
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let (proof, _) = prove(
            &instance,
            &setup,
            &lifted,
            &RowCheckingResponseProver,
            SelfChecks::Run,
            seed + 1,
        )
        .unwrap();
        verify(&instance, &instance.relation, &proof).unwrap();
    }
    check::<64>(50);
    check::<256>(51);
}

/// `SigmaParams` mirrors the sampler's width range for the verifier, which
/// does not build the sampler.
#[test]
fn width_range_matches_the_sampler() {
    let table = SegmentTable::new(residual_segments::<64>(1)).unwrap();
    for width in [0, 1, 1 << 58, (1 << 58) + 1] {
        let sampler = GaussianWidth::from_multiplier(width).is_ok();
        let params = !matches!(
            SigmaParams::new(&table, width),
            Err(WhiteoutError::WidthOutOfRange { .. })
        );
        assert_eq!(sampler, params, "width {width}");
    }
}

/// `PlaneLayout`'s readers and its transpose follow `index`: recomposing
/// digits written at `index(k, p)` gives the values back, and the transpose
/// puts `16^p·w_k` at `index(k, p)`, for one block and for many.
#[test]
fn plane_layout_readers_and_transpose_follow_its_index() {
    use super::response::PlaneLayout;
    let mut rng = ChaCha20Rng::seed_from_u64(91);
    for layout in [
        PlaneLayout::single(70_000, 10),
        PlaneLayout {
            width: 64,
            planes: 32,
            coefficients: 64 * 5,
        },
    ] {
        let len = layout.coefficients * layout.planes;
        let digits: Vec<i8> = (0..len).map(|_| (rng.next_u32() % 16) as i8 - 8).collect();
        let values = layout.recompose::<F>(&digits).unwrap();
        for k in [0, 1, layout.coefficients - 1] {
            let mut expected = F::zero();
            let mut power = F::one();
            for plane in 0..layout.planes {
                expected += power * F::from_i64(i64::from(digits[layout.index(k, plane)]));
                power *= F::from_u64(16);
            }
            assert_eq!(values[k], expected);
        }
        let weights: Vec<F> = (0..layout.coefficients)
            .map(|_| F::random(&mut rng))
            .collect();
        let mut out = vec![F::zero(); len];
        layout.transpose(&weights, &mut out).unwrap();
        let mut power = F::one();
        for plane in 0..layout.planes {
            for k in [0, 7, layout.coefficients - 1] {
                assert_eq!(out[layout.index(k, plane)], weights[k] * power);
            }
            power *= F::from_u64(16);
        }
    }
}

/// D27's ledger is priced at ν ≤ 27: a response vector of `2^27` digits is
/// admitted, one digit more is refused.
#[test]
fn response_vectors_above_the_priced_variable_count_are_refused() {
    assert_eq!(response_num_vars(1 << 27), Ok(27));
    assert_eq!(
        response_num_vars((1 << 27) + 1),
        Err(WhiteoutError::ResponseTooLarge { num_vars: 28 })
    );
}

/// `PlaneLayout::integer_digits` writes, at `index(k, p)`, digit `p` of the
/// division form: on one block, on many, and where `value − min` needs more
/// than one word. It refuses a value outside the balanced range.
#[test]
fn plane_layout_integer_digits_match_the_division_form() {
    use super::params::RESPONSE_LOG_BASIS;
    use super::response::PlaneLayout;
    use super::segments::balanced_range;

    let mut rng = ChaCha20Rng::seed_from_u64(94);
    let radix = 1i128 << RESPONSE_LOG_BASIS;
    for layout in [
        PlaneLayout::single(70_000, 8),
        PlaneLayout {
            width: 64,
            planes: 8,
            coefficients: 64 * 7,
        },
        PlaneLayout::single(40_000, 16),
        PlaneLayout::single(128, 17),
    ] {
        let (min, top) = balanced_range(RESPONSE_LOG_BASIS, layout.planes).unwrap();
        let lo = min.max(i128::from(i64::MIN));
        let hi = top.min(i128::from(i64::MAX));
        let span = (hi - lo) as u128 + 1;
        let mut values: Vec<i64> = [lo, lo + 1, -1, 0, 1, hi - 1, hi]
            .into_iter()
            .map(|edge| edge as i64)
            .collect();
        while values.len() < layout.coefficients {
            let draw = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
            values.push((lo + (draw % span) as i128) as i64);
        }
        let mut expected = vec![0i8; layout.coefficients * layout.planes];
        for (index, &value) in values.iter().enumerate() {
            let mut shifted = i128::from(value) - min;
            for plane in 0..layout.planes {
                expected[layout.index(index, plane)] = ((shifted % radix) - radix / 2) as i8;
                shifted /= radix;
            }
        }
        let mut digits = vec![0i8; expected.len()];
        layout.integer_digits(&values, &mut digits).unwrap();
        assert_eq!(digits, expected, "{layout:?}");
        // `recompose_integers` works in `i64`, which holds every partial sum
        // of fifteen digits or fewer.
        if layout.planes <= 15 {
            let mut recomposed = vec![0i64; layout.coefficients];
            layout.recompose_integers(&digits, &mut recomposed).unwrap();
            assert_eq!(recomposed, values, "{layout:?}");
        }
    }

    let layout = PlaneLayout::single(64, 8);
    let (min, top) = balanced_range(RESPONSE_LOG_BASIS, layout.planes).unwrap();
    for outside in [min - 1, top + 1] {
        let mut values = vec![0i64; layout.coefficients];
        values[37] = outside as i64;
        let mut digits = vec![0i8; layout.coefficients * layout.planes];
        assert!(matches!(
            layout.integer_digits(&values, &mut digits),
            Err(WhiteoutError::InvariantViolation(_))
        ));
    }
}

/// The attempt cap read from a built rejection rule is
/// `SigmaParams::max_attempts`'s.
#[test]
fn the_attempt_cap_of_a_built_rejection_rule_is_max_attempts() {
    fn check<const D: usize>(seed: u64) {
        let setup = Instance::<D>::new(seed).setup();
        let rejection = setup.params().rejection().unwrap();
        assert_eq!(
            SigmaParams::max_attempts_for(&rejection).unwrap(),
            setup.params().max_attempts().unwrap()
        );
    }
    check::<64>(92);
    check::<256>(93);
}

/// A handle for changes that must leave proofs untouched. The test provers
/// send `e` in the clear, so the digests of these two fixed proofs cover the
/// response `z`, its digits and the transcript. With `WHITEOUT_SIGMA_DIGESTS`
/// set, the digests must equal it; set it to any other text to read them
/// from the failure.
#[test]
fn fixed_sigma_proofs_keep_their_digests() {
    fn digest<const D: usize>(seed: u64) -> u64 {
        let instance = Instance::<D>::new(seed);
        let proof = prove_checked(&instance, seed + 1).unwrap();
        verify(&instance, &instance.relation, &proof).unwrap();
        // FNV-1a, 64 bits.
        proof.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }
    let digests = format!("{:016x} {:016x}", digest::<64>(92), digest::<256>(93));
    if let Ok(expected) = std::env::var("WHITEOUT_SIGMA_DIGESTS") {
        assert_eq!(digests, expected);
    }
}

/// The straightforward division loop that `PlaneLayout::integer_digits` replaced,
/// kept as a test oracle.
fn integer_digits_reference(
    layout: super::response::PlaneLayout,
    values: &[i64],
    digits: &mut [i8],
) -> Result<(), WhiteoutError> {
    use super::params::RESPONSE_LOG_BASIS;
    use super::segments::balanced_range;

    let radix = 1i128 << RESPONSE_LOG_BASIS;
    let (min, top) = balanced_range(RESPONSE_LOG_BASIS, layout.planes)
        .ok_or(WhiteoutError::InvariantViolation("response digit range"))?;
    let offset = -min;
    if values.len() != layout.coefficients || digits.len() != values.len() * layout.planes {
        return Err(WhiteoutError::InvariantViolation("response digit count"));
    }
    for (index, &value) in values.iter().enumerate() {
        let value = i128::from(value);
        if !(-offset..=top).contains(&value) {
            return Err(WhiteoutError::InvariantViolation(
                "response coefficient outside its digit range",
            ));
        }
        let mut shifted = value + offset;
        for plane in 0..layout.planes {
            if let Some(digit) = digits.get_mut(layout.index(index, plane)) {
                *digit = ((shifted % radix) - radix / 2) as i8;
            }
            shifted /= radix;
        }
    }
    Ok(())
}

/// `PlaneLayout::integer_digits` matches the division reference on random
/// inputs at the bound, all zeros, both extremes of the acceptance box and
/// balanced range, non-chunk-multiple and ragged lengths, and returns the exact
/// same error on out-of-range coefficients.
#[test]
fn integer_digits_matches_reference_at_bounds_extremes_and_non_chunk_lengths() {
    use super::params::RESPONSE_LOG_BASIS;
    use super::response::PlaneLayout;
    use super::segments::balanced_range;

    let mut rng = ChaCha20Rng::seed_from_u64(111);
    let non_chunk_len = (1 << 14) * 2 + 137;
    let (min8, top8) = balanced_range(RESPONSE_LOG_BASIS, 8).unwrap();
    let (min8_i64, top8_i64) = (min8 as i64, top8 as i64);
    let box_hi = top8_i64;
    let box_lo = -top8_i64;

    let layouts = [
        PlaneLayout::single(non_chunk_len, 8),
        PlaneLayout {
            width: 64,
            planes: 8,
            coefficients: 64 * 3 + 19,
        },
        PlaneLayout::single(313, 15),
        PlaneLayout::single(313, 16),
    ];

    for layout in layouts {
        let (min, top) = balanced_range(RESPONSE_LOG_BASIS, layout.planes).unwrap();
        let lo = min.max(i128::from(i64::MIN));
        let hi = top.min(i128::from(i64::MAX));
        let span = (hi - lo) as u128 + 1;
        let random_values: Vec<i64> = (0..layout.coefficients)
            .map(|_| {
                let draw = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
                (lo + (draw % span) as i128) as i64
            })
            .collect();
        let cases: Vec<Vec<i64>> = if layout.planes == 8 {
            vec![
                vec![0i64; layout.coefficients],
                vec![min8_i64; layout.coefficients],
                vec![top8_i64; layout.coefficients],
                vec![box_lo; layout.coefficients],
                vec![box_hi; layout.coefficients],
                random_values,
            ]
        } else {
            vec![
                vec![0i64; layout.coefficients],
                vec![lo as i64; layout.coefficients],
                vec![hi as i64; layout.coefficients],
                random_values,
            ]
        };
        for values in &cases {
            let mut expected = vec![0i8; layout.coefficients * layout.planes];
            let mut actual = vec![0i8; layout.coefficients * layout.planes];
            integer_digits_reference(layout, values, &mut expected).unwrap();
            layout.integer_digits(values, &mut actual).unwrap();
            assert_eq!(actual, expected, "{layout:?}");
        }
    }

    let layout = PlaneLayout::single(non_chunk_len, 8);
    let expected_err = Err(WhiteoutError::InvariantViolation(
        "response coefficient outside its digit range",
    ));
    for outside in [min8_i64 - 1, top8_i64 + 1, i64::MIN, i64::MAX] {
        let mut values = vec![0i64; layout.coefficients];
        values[non_chunk_len - 1] = outside;
        let mut ref_digits = vec![0i8; layout.coefficients * layout.planes];
        let mut got_digits = vec![0i8; layout.coefficients * layout.planes];
        assert_eq!(
            integer_digits_reference(layout, &values, &mut ref_digits),
            expected_err
        );
        assert_eq!(
            layout.integer_digits(&values, &mut got_digits),
            expected_err
        );
    }
}

/// `ResponseStatement::check_witness` shares its verified row data with a
/// subsequent `ResponseStatement::rows` on the same prover witness slice, and
/// does not serve cached rows for any other slice.
#[test]
fn checked_witness_rows_cache_matches_uncached_rows() {
    struct CacheCheckingProver;

    impl<const D: usize> ResponseProver<F, D> for CacheCheckingProver {
        type Sponge = Blake2b512;

        fn compression(&self) -> &dyn ImageCompression<F> {
            &RawImages
        }

        #[expect(clippy::panic_in_result_fn, reason = "the checks are the test")]
        fn prove_response(
            &self,
            statement: &ResponseStatement<'_, F, D>,
            witness: &ResponseWitness,
            transcript: &mut ProverState<Blake2b512>,
        ) -> Result<(), ZkError> {
            let mut rng = ChaCha20Rng::seed_from_u64(112);
            let alpha = F::random(&mut rng);
            let before_cache = statement.rows(&witness.digits, alpha)?;
            statement.check_witness(witness)?;
            let from_cache = statement.rows(&witness.digits, alpha)?;
            let cloned = witness.digits.clone();
            let uncached_copy = statement.rows(&cloned, alpha)?;
            assert_eq!(from_cache, before_cache);
            assert_eq!(from_cache, uncached_copy);

            let mut tampered = witness.digits.clone();
            if let Some(first) = tampered.first_mut() {
                *first = if *first == 7 { -8 } else { *first + 1 };
            }
            let tampered_rows = statement.rows(&tampered, alpha)?;
            assert_ne!(tampered_rows, from_cache);
            SendingResponseProver.prove_response(statement, witness, transcript)
        }

        fn verify_response(
            &self,
            statement: &ResponseStatement<'_, F, D>,
            transcript: &mut VerifierState<'_, Blake2b512>,
        ) -> Result<(), ZkError> {
            CheckingResponseProver.verify_response(statement, transcript)
        }
    }

    fn check<const D: usize>(seed: u64) {
        let instance = Instance::<D>::new(seed);
        let setup = instance.setup();
        let lifted = setup.lift(&instance.relation, &instance.claims).unwrap();
        let (proof, _) = prove(
            &instance,
            &setup,
            &lifted,
            &CacheCheckingProver,
            SelfChecks::Run,
            seed + 1,
        )
        .unwrap();
        verify(&instance, &instance.relation, &proof).unwrap();
    }
    check::<64>(113);
    check::<256>(114);
}

/// `challenge_times_i64_add_into` matches `challenge_times_i64_into` followed
/// by elementwise addition.
#[test]
fn challenge_times_i64_add_into_matches_separate_product_and_add() {
    let mut rng = ChaCha20Rng::seed_from_u64(115);
    let mut c = [0i8; CHALLENGE_RING_DIM];
    for coeff in &mut c {
        *coeff = (rng.next_u32() % 3) as i8 - 1;
    }
    for native_dim in [64usize, 128, 256] {
        let len = native_dim * 17;
        let x = digits(&mut rng, len);
        let y: Vec<i64> = (0..len)
            .map(|_| (rng.next_u64() as i64) % 1_000_000)
            .collect();
        let mut expected_v = vec![0i64; len];
        challenge_times_i64_into(&c, native_dim, &x, &mut expected_v).unwrap();
        let expected_z: Vec<i64> = y.iter().zip(&expected_v).map(|(&y, &v)| y + v).collect();

        let mut actual_v = vec![0i64; len];
        let mut actual_z = vec![0i64; len];
        challenge_times_i64_add_into(&c, native_dim, &x, &y, &mut actual_v, &mut actual_z).unwrap();
        assert_eq!(actual_v, expected_v);
        assert_eq!(actual_z, expected_z);
    }
}
