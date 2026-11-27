//! Parity-test harness of the optimized tier: a lockstep round runner that
//! drives a reference kernel and an optimized kernel from identical
//! [`ProverInputs`] over identical challenges and asserts byte-equal round
//! polynomials (`UnivariatePoly` wire form) and equal typed output claims.
//!
//! The witness plane is `jolt_witness::testing::with_sample_backend` — a real
//! `TraceBackend` over a canned trace, the only plane constructible without a
//! `jolt-program` dependency. Its known weaknesses are documented on the
//! per-kernel tests.
#![expect(clippy::expect_used, clippy::panic, reason = "test-only module")]

#[cfg(not(feature = "akita"))]
use jolt_claims::protocols::jolt::{JoltCommittedPolynomial, JoltPolynomialId};
use jolt_field::{Fr, JoltField, Ring};
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::relations::ConcreteSumcheck;
#[cfg(not(feature = "akita"))]
use jolt_witness::JoltWitnessOracle;

use crate::SumcheckKernel;

/// Deterministic "random-looking" challenge stream for parity runs: distinct
/// odd scalars, nothing adversarial (parity is exact for any challenges).
pub(crate) fn synthetic_point(len: usize, seed: u64) -> Vec<Fr> {
    (0..len as u64)
        .map(|index| {
            Fr::from_u64(
                seed.wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(index * 2 + 3),
            )
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) enum ExceptionalEq {
    Zero,
    One,
    ZeroPrefix,
}

impl ExceptionalEq {
    pub(crate) const ALL: [Self; 3] = [Self::Zero, Self::One, Self::ZeroPrefix];

    pub(crate) fn point<F: JoltField>(self, len: usize, first_bind: F) -> Vec<F> {
        let mut point = vec![
            match self {
                Self::One => F::one(),
                _ => F::zero(),
            };
            len
        ];
        if matches!(self, Self::ZeroPrefix) {
            // Solve eq(w, first_bind)=0, then subsequent coordinates still
            // exercise exceptional endpoints under a vanished prefix.
            let w = (first_bind - F::one())
                * (first_bind + first_bind - F::one())
                    .inverse()
                    .expect("fixture binding is not one half");
            *point.last_mut().expect("fixture has cycle rounds") = w;
        }
        point
    }
}

#[cfg(not(feature = "akita"))]
pub(crate) fn probe_one_hot_family(
    witness: &impl JoltWitnessOracle<Fr>,
    family: impl Fn(usize) -> JoltCommittedPolynomial,
    log_t: usize,
) -> (usize, usize) {
    let mut count = 0;
    let mut chunk_bits = 0;
    while let Ok(shape) = witness.shape(JoltPolynomialId::Committed(family(count))) {
        chunk_bits = shape.rows().ilog2() as usize - log_t;
        count += 1;
        assert!(count <= 1 << 10, "runaway one-hot family probe");
    }
    (count, chunk_bits)
}

/// The initial claim of an honest kernel, recovered through its own round
/// check: probe `prove_round` with a zero claim and read the true domain sum
/// off the `RoundCheckFailed` error (an `Ok` means the claim really is zero).
/// `prove_round(None, ..)` binds nothing, so the probe is state-free.
pub(crate) fn probe_input_claim<F: JoltField, R>(
    kernel: &mut dyn SumcheckKernel<F, Relation = R>,
) -> F
where
    R: ConcreteSumcheck<F>,
{
    match kernel.prove_round(None, 0, F::zero()) {
        Ok(_) => F::zero(),
        Err(SumcheckError::RoundCheckFailed { actual, .. }) => actual,
        Err(error) => panic!("input-claim probe failed structurally: {error}"),
    }
}

/// Drive both kernels through every round with shared challenges, asserting
/// byte-equal round polynomials, then finish both kernels for output-claim
/// comparison. `initial_claim` must be the honest input claim (see
/// [`probe_input_claim`]). Fixture-specific nontriviality checks belong in
/// callers: a zero claim can still yield nonzero round polynomials.
pub(crate) fn run_lockstep<F: JoltField, R>(
    reference: &mut dyn SumcheckKernel<F, Relation = R>,
    optimized: &mut dyn SumcheckKernel<F, Relation = R>,
    initial_claim: F,
    challenges: &[F],
) where
    R: ConcreteSumcheck<F>,
{
    let rounds = reference.num_rounds();
    assert_eq!(rounds, optimized.num_rounds(), "round count mismatch");
    assert_eq!(rounds, challenges.len(), "challenge count mismatch");
    assert!(rounds > 0, "zero-round parity run proves nothing");

    let mut claim = initial_claim;
    for round in 0..rounds {
        let bind = round.checked_sub(1).map(|previous| challenges[previous]);
        let reference_poly = reference
            .prove_round(bind, round, claim)
            .unwrap_or_else(|error| panic!("reference round {round}: {error}"));
        let optimized_poly = optimized
            .prove_round(bind, round, claim)
            .unwrap_or_else(|error| panic!("optimized round {round}: {error}"));
        assert_eq!(
            reference_poly.coefficients(),
            optimized_poly.coefficients(),
            "round {round}: wire-form round polynomials diverge"
        );
        claim = reference_poly.evaluate(challenges[round]);
    }
    let last = *challenges.last().expect("at least one round");
    reference.finish_rounds(last).expect("reference finish");
    optimized.finish_rounds(last).expect("optimized finish");
}

mod lazy_ra {
    use jolt_field::{Fr, Ring};
    use jolt_poly::{BindingOrder, LtPolynomial, Polynomial};

    use crate::optimized::lazy_ra::{ChunkIndexSource, LazyFoldedRa, RetainedMemoryPolicy};
    use crate::optimized::SplitLt;

    struct Indices {
        columns: Vec<Vec<Option<usize>>>,
        prefix: usize,
    }

    impl ChunkIndexSource for Indices {
        fn num_columns(&self) -> usize {
            self.columns.len()
        }

        fn cycles(&self) -> usize {
            self.columns[0].len()
        }

        fn constant_suffix_start(&self) -> usize {
            self.prefix
        }

        fn index(&self, column: usize, cycle: usize) -> Option<usize> {
            self.columns[column][cycle]
        }
    }

    #[test]
    fn public_lazy_ra_matches_dense_bindings() {
        const CYCLES: usize = 256;
        for prefix in [0, 53, CYCLES] {
            let source = Indices {
                columns: (0..3)
                    .map(|column| {
                        (0..CYCLES)
                            .map(|cycle| {
                                let row = cycle.min(prefix);
                                (!(row + column).is_multiple_of(5))
                                    .then_some((row ^ (row >> 3) ^ column) & 3)
                            })
                            .collect()
                    })
                    .collect(),
                prefix,
            };
            let tables: Vec<Vec<Fr>> = (1..=3)
                .map(|column| (1..=4).map(|i| Fr::from_u64(7 * column + i)).collect())
                .collect();
            let scale = Fr::from_u64(11);
            let mut dense: Vec<_> = source
                .columns
                .iter()
                .zip(&tables)
                .enumerate()
                .map(|(column, (indices, table))| {
                    let evals = indices
                        .iter()
                        .map(|index| {
                            let value = index.map_or(Fr::from_u64(0), |index| table[index]);
                            if column == 1 {
                                scale * value
                            } else {
                                value
                            }
                        })
                        .collect::<Vec<_>>();
                    Polynomial::new(evals)
                })
                .collect();
            let mut lazy = LazyFoldedRa::try_new(tables, source).expect("valid indices");
            assert_eq!(lazy.source().map(ChunkIndexSource::cycles), Some(CYCLES));
            assert_eq!(lazy.num_polys(), dense.len());
            assert!(!lazy.try_scale_initial_polynomials(&[(1, scale), (1, scale)]));
            assert!(lazy.try_scale_initial_polynomials(&[(1, scale)]));
            let mut pairs = vec![(Fr::from_u64(0), Fr::from_u64(0)); dense.len()];
            for round in 0..CYCLES.ilog2() {
                for row in 0..dense[0].len() / 2 {
                    lazy.lo_hi_all(row, &mut pairs);
                    for (column, (actual, poly)) in pairs.iter().zip(&dense).enumerate() {
                        let expected = (poly.evals()[2 * row], poly.evals()[2 * row + 1]);
                        assert_eq!(
                            *actual, expected,
                            "prefix {prefix}, round {round}, row {row}"
                        );
                        assert_eq!(lazy.lo_hi(column, row), expected);
                    }
                }
                let challenge = Fr::from_u64(13 + u64::from(round));
                if prefix == CYCLES {
                    lazy.bind(challenge);
                } else {
                    lazy.bind_with_memory_policy(challenge, RetainedMemoryPolicy::Retain);
                }
                for poly in &mut dense {
                    poly.bind_with_order(challenge, BindingOrder::LowToHigh);
                }
            }
            assert!(lazy.source().is_none());
            assert!(!lazy.try_scale_initial_polynomials(&[(1, scale)]));
            assert_eq!(
                lazy.final_values(),
                dense.iter().map(|poly| poly.evals()[0]).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn public_split_lt_matches_dense_bindings() {
        let point = [2, 3, 5, 7, 11].map(Fr::from_u64);
        let constant = Fr::from_u64(19);
        let mut split = SplitLt::new_plus_constant(&point, constant);
        let mut dense = Polynomial::new(
            LtPolynomial::evaluations(&point)
                .into_iter()
                .map(|entry| entry + constant)
                .collect::<Vec<_>>(),
        );
        for challenge in [13, 17, 23, 29, 31].map(Fr::from_u64) {
            assert_eq!(split.bound_value(), None);
            for row in 0..dense.len() / 2 {
                assert_eq!(
                    split.pair(row),
                    (dense.evals()[2 * row], dense.evals()[2 * row + 1])
                );
            }
            split.bind(challenge);
            dense.bind_with_order(challenge, BindingOrder::LowToHigh);
        }
        assert_eq!(split.bound_value(), Some(dense.evals()[0]));
        split.bind(Fr::from_u64(1));
        assert_eq!(split.bound_value(), None);
    }
}
