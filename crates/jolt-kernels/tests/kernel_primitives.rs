#![expect(clippy::unwrap_used, reason = "test assertions report kernel failures")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::{self, ThreadId};
use std::time::Duration;

use jolt_field::{Fr, JoltField, Ring, F128};
use jolt_kernel_algorithms::TableError;
use jolt_kernels::optimized::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaError, RetainedMemoryPolicy,
};
use jolt_poly::{EqPolynomial, PointRef};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

struct Indices {
    cycles: usize,
    digits: Vec<Vec<Option<usize>>>,
    bounds: Vec<Option<usize>>,
    calls: Option<Arc<AtomicUsize>>,
    dropped: Option<Sender<ThreadId>>,
}

impl Indices {
    fn new(cycles: usize, digits: Vec<Vec<Option<usize>>>, bounds: Vec<Option<usize>>) -> Self {
        Self {
            cycles,
            digits,
            bounds,
            calls: None,
            dropped: None,
        }
    }
}

impl ChunkIndexSource for Indices {
    fn num_columns(&self) -> usize {
        self.digits.len()
    }

    fn cycles(&self) -> usize {
        self.cycles
    }

    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        if let Some(calls) = &self.calls {
            let _ = calls.fetch_add(1, Ordering::Relaxed);
        }
        self.digits[column][cycle]
    }

    fn index_bound(&self, column: usize) -> Option<usize> {
        self.bounds[column]
    }
}

impl Drop for Indices {
    fn drop(&mut self) {
        if let Some(sender) = &self.dropped {
            let _ = sender.send(thread::current().id());
        }
    }
}

struct Columns<F> {
    tables: Vec<Vec<F>>,
    digits: Vec<Vec<Option<usize>>>,
    dense: Vec<Vec<F>>,
}

impl<F: JoltField> Columns<F> {
    fn random(cycles: usize, lengths: &[usize], rng: &mut ChaCha20Rng) -> Self {
        let tables: Vec<Vec<F>> = lengths
            .iter()
            .map(|&len| (0..len).map(|_| F::random(rng)).collect())
            .collect();
        let digits: Vec<Vec<Option<usize>>> = lengths
            .iter()
            .map(|&len| {
                (0..cycles)
                    .map(|cycle| {
                        (len > 0 && !cycle.is_multiple_of(3)).then(|| rng.next_u64() as usize % len)
                    })
                    .collect()
            })
            .collect();
        let dense = tables
            .iter()
            .zip(&digits)
            .map(|(table, column)| {
                column
                    .iter()
                    .map(|digit| digit.map_or_else(F::zero, |index| table[index]))
                    .collect()
            })
            .collect();
        Self {
            tables,
            digits,
            dense,
        }
    }

    fn family(&self, bounds: Vec<Option<usize>>) -> LazyFoldedRa<F, Indices> {
        let cycles = self.dense[0].len();
        let source = Indices::new(cycles, self.digits.clone(), bounds);
        LazyFoldedRa::try_new(self.tables.clone(), source).unwrap()
    }
}

fn bound_weights<F: JoltField>(point: &[F]) -> Vec<F> {
    EqPolynomial::evals(&PointRef::low_to_high(point), None)
}

fn evaluate_rows<F: JoltField>(column: &[F], weights: &[F]) -> Vec<F> {
    column
        .chunks_exact(weights.len())
        .map(|row| F::dot_product(row, weights))
        .collect()
}

#[test]
fn retained_memory_policies_preserve_values_and_release_the_source() {
    for policy in [RetainedMemoryPolicy::Purge, RetainedMemoryPolicy::Retain] {
        let (sender, receiver) = channel();
        let cycles = 64;
        let table = vec![F128::from_raw(3), F128::from_raw(7)];
        let dense: Vec<_> = (0..cycles).map(|row| table[row % 2]).collect();
        let mut source = Indices::new(
            cycles,
            vec![(0..cycles).map(|row| Some(row % 2)).collect()],
            vec![Some(2)],
        );
        source.dropped = Some(sender);
        let mut family = LazyFoldedRa::try_new(vec![table], source).unwrap();
        assert!(family.source().is_some());
        let point: Vec<_> = (2..8).map(F128::from_raw).collect();
        for (round, &challenge) in point.iter().enumerate() {
            family.bind_with_memory_policy(challenge, policy).unwrap();
            assert_eq!(family.source().is_some(), round < 2);
            let expected = evaluate_rows(&dense, &bound_weights(&point[..=round]));
            for (row, value) in expected.into_iter().enumerate() {
                assert_eq!(family.value(0, row), Ok(value));
            }
        }
        assert!(family.source().is_none());
        let drop_thread = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(
            drop_thread != thread::current().id(),
            cfg!(feature = "parallel")
        );
        assert_eq!(
            receiver.recv_timeout(Duration::from_secs(10)),
            Err(RecvTimeoutError::Disconnected)
        );
    }
}

fn check_lazy_columns<F: JoltField>() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x6b_128);
    for cycles in [1usize, 2, 8, 16, 64] {
        let columns = Columns::<F>::random(cycles, &[2, 5, 16, 0], &mut rng);
        let mut family = columns.family(vec![None; 4]);
        let point: Vec<_> = (0..cycles.ilog2()).map(|_| F::random(&mut rng)).collect();
        assert_eq!(family.num_polys(), columns.dense.len());
        for bound in 0..=point.len() {
            let weights = bound_weights(&point[..bound]);
            let expected: Vec<_> = columns
                .dense
                .iter()
                .map(|column| evaluate_rows(column, &weights))
                .collect();
            for (column, values) in expected.iter().enumerate() {
                for (row, &value) in values.iter().enumerate() {
                    assert_eq!(family.value(column, row), Ok(value));
                }
                for (row, &[low, high]) in values.as_chunks::<2>().0.iter().enumerate() {
                    assert_eq!(family.lo_hi(column, row), Ok((low, high)));
                }
            }
            let sentinel = (F::one(), F::one());
            for row in 0..(cycles >> bound) / 2 {
                let mut pairs = [sentinel; 4];
                family.lo_hi_all(row, &mut pairs).unwrap();
                for (pair, column) in pairs.iter().zip(&expected) {
                    assert_eq!(*pair, (column[2 * row], column[2 * row + 1]));
                }
            }
            if cycles >> bound >= 2 {
                let mut pairs = [sentinel; 5];
                assert_eq!(
                    family.lo_hi_all(0, &mut pairs),
                    Err(LazyRaError::OutputLengthMismatch {
                        expected: 4,
                        actual: 5,
                    })
                );
                assert_eq!(pairs, [sentinel; 5]);
            }
            if let Some(&challenge) = point.get(bound) {
                assert_eq!(family.final_values(), Err(TableError::VariablesRemain));
                family.bind(challenge).unwrap();
            } else {
                assert_eq!(
                    family.final_values(),
                    Ok(expected.iter().map(|column| column[0]).collect::<Vec<_>>())
                );
            }
        }
        assert_eq!(
            family.bind(F::one()),
            Err(LazyRaError::Table(TableError::NoVariablesLeft))
        );
    }
}

#[test]
fn lazy_columns_match_multilinear_evaluation() {
    check_lazy_columns::<Fr>();
    check_lazy_columns::<F128>();
}

fn check_lazy_construction<F: JoltField>() {
    let table = || vec![vec![F::one(); 2]];
    let error = |tables, cycles, digits, bounds| {
        LazyFoldedRa::try_new(tables, Indices::new(cycles, digits, bounds)).err()
    };
    assert_eq!(
        error(vec![], 0, vec![vec![]], vec![Some(3)]),
        Some(LazyRaError::TableCount {
            tables: 0,
            columns: 1
        })
    );
    assert_eq!(
        error(vec![], 0, vec![], vec![]),
        Some(LazyRaError::NoColumns)
    );
    for cycles in [0, 3, 12] {
        assert_eq!(
            error(table(), cycles, vec![vec![None; cycles]], vec![Some(3)]),
            Some(LazyRaError::CyclesNotPowerOfTwo { cycles })
        );
    }
    assert_eq!(
        error(table(), 16, vec![vec![Some(2); 16]], vec![Some(3)]),
        Some(LazyRaError::IndexBoundExceedsTable {
            column: 0,
            bound: 3,
            len: 2
        })
    );
    let mut invalid = vec![None; 16];
    invalid[11] = Some(3);
    invalid[3] = Some(2);
    assert_eq!(
        error(
            vec![vec![F::one(); 2]; 2],
            16,
            vec![invalid, vec![Some(3); 16]],
            vec![None, Some(4)],
        ),
        Some(LazyRaError::IndexOutOfRange {
            column: 0,
            cycle: 3,
            index: 2,
            len: 2
        })
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let mut bounded = Indices::new(
        16,
        vec![vec![Some(1); 16], vec![None; 16]],
        vec![Some(2), Some(0)],
    );
    bounded.calls = Some(Arc::clone(&calls));
    let family = LazyFoldedRa::try_new(vec![vec![F::one(); 2], vec![]], bounded).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(family.value(0, 0), Ok(F::one()));
    assert_eq!(family.value(1, 0), Ok(F::zero()));
}

#[test]
fn lazy_construction_validates_indices_and_honors_bounds() {
    check_lazy_construction::<Fr>();
    check_lazy_construction::<F128>();
}

fn check_initial_column_scaling<F: JoltField>(scale: F) {
    let cycles = 64usize;
    let mut rng = ChaCha20Rng::seed_from_u64(0x005c_a1e0);
    let lengths = [3, 5, 0, 2];
    let columns = Columns::<F>::random(cycles, &lengths, &mut rng);
    let mut family = columns.family(lengths.into_iter().map(Some).collect());
    let assert_values = |family: &LazyFoldedRa<F, Indices>, point: &[F], scales: [F; 4]| {
        let weights = bound_weights(point);
        for (column, (values, scale)) in columns.dense.iter().zip(scales).enumerate() {
            for (row, value) in evaluate_rows(values, &weights).into_iter().enumerate() {
                assert_eq!(family.value(column, row), Ok(scale * value));
            }
        }
    };
    for (second, error) in [
        (0, LazyRaError::RepeatedPolynomial { polynomial: 0 }),
        (
            4,
            LazyRaError::PolynomialOutOfRange {
                polynomial: 4,
                polynomials: 4,
            },
        ),
    ] {
        assert_eq!(
            family.try_scale_initial_polynomials(&[(0, scale), (second, F::zero())]),
            Err(error)
        );
        assert_values(&family, &[], [F::one(); 4]);
    }
    let scales = [scale, F::zero(), F::one(), F::one()];
    assert_eq!(
        family.try_scale_initial_polynomials(&[(1, scales[1]), (0, scales[0]), (2, scales[2])]),
        Ok(true)
    );
    assert_values(&family, &[], scales);
    let point: Vec<_> = (0..cycles.ilog2()).map(|_| F::random(&mut rng)).collect();
    for (round, &challenge) in point.iter().enumerate() {
        family.bind(challenge).unwrap();
        if round == 0 || round == 3 {
            assert_eq!(
                family.try_scale_initial_polynomials(&[(0, scale)]),
                Ok(false)
            );
        }
        assert_values(&family, &point[..=round], scales);
    }
}

#[test]
fn initial_column_scaling_is_atomic_and_preserves_multilinear_values() {
    check_initial_column_scaling(Fr::from_u64(7));
    check_initial_column_scaling(F128::from_raw(7));
}

#[cfg(feature = "parallel")]
#[test]
fn eight_dense_columns_match_multilinear_evaluation_across_threads() {
    use jolt_field::{Field, One, Zero};
    use rayon::ThreadPoolBuilder;

    let cycles = 1usize << 15;
    let lengths = [2, 5, 16, 0, 4, 8, 3, 11];
    let mut rng = ChaCha20Rng::seed_from_u64(0x0008_3276);
    let columns = Columns::<F128>::random(cycles, &lengths, &mut rng);
    let mut point: Vec<_> = (0..cycles.ilog2())
        .map(|_| F128::random(&mut rng))
        .collect();
    point[5] = F128::zero();
    point[6] = F128::one();
    let expected: Vec<Vec<_>> = (4..=point.len())
        .map(|bound| {
            let weights = bound_weights(&point[..bound]);
            columns
                .dense
                .iter()
                .map(|column| evaluate_rows(column, &weights))
                .collect()
        })
        .collect();
    for threads in [1, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut family = columns.family(lengths.into_iter().map(Some).collect());
            for (round, &challenge) in point.iter().enumerate() {
                family.bind(challenge).unwrap();
                if round >= 3 {
                    for (column, values) in expected[round - 3].iter().enumerate() {
                        for (row, &value) in values.iter().enumerate() {
                            assert_eq!(family.value(column, row), Ok(value));
                        }
                    }
                }
            }
            assert_eq!(
                family.final_values(),
                Ok(expected
                    .last()
                    .unwrap()
                    .iter()
                    .map(|column| column[0])
                    .collect::<Vec<_>>())
            );
        });
    }
}
