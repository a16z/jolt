#![expect(clippy::unwrap_used, reason = "checked selector fixtures")]

use std::sync::mpsc::{channel, Sender};
use std::time::Duration;

use jolt_field::{Fr, One, Ring};

use super::{
    double_branches, ChunkIndexSource, LazyBind, LazyFoldedRa, LazyRaError, PairedBranchTables,
    PairedRow, RetainedMemoryPolicy,
};
use crate::TableError;

struct Indices {
    cycles: usize,
    columns: usize,
    dropped: Option<Sender<()>>,
}

impl ChunkIndexSource for Indices {
    fn num_columns(&self) -> usize {
        self.columns
    }

    fn cycles(&self) -> usize {
        self.cycles
    }

    fn constant_suffix_start(&self) -> usize {
        1
    }

    fn index(&self, column: usize, cycle: usize) -> Option<usize> {
        (column == 0).then_some(usize::from(cycle == 0))
    }
}

impl Drop for Indices {
    fn drop(&mut self) {
        if let Some(sender) = &self.dropped {
            let _ = sender.send(());
        }
    }
}

#[test]
fn lazy_ra_branches_check_column_branch_and_length() {
    let source = Indices {
        cycles: 256,
        columns: 2,
        dropped: None,
    };
    let values = [Fr::from_u64(2), Fr::from_u64(5)];
    let challenge = Fr::from_u64(7);
    let mut family =
        LazyFoldedRa::factored(vec![values.to_vec(), Vec::new()], 2, 8, source).unwrap();
    family.bind(challenge).unwrap();
    let branches = family.lazy_branches().unwrap();
    for (branch, weight) in [Fr::one() - challenge, challenge].into_iter().enumerate() {
        assert_eq!(
            branches.branch(0, branch, values.len()),
            Ok(&values.map(|v| v * weight)[..])
        );
    }
    assert_eq!(branches.branch(1, 0, 0), Ok(&[][..]));

    let ordinals = [0, 1, 2, 3, usize::MAX / 2, usize::MAX];
    for column in ordinals {
        for branch in ordinals {
            for expected in ordinals {
                let result = branches.branch(column, branch, expected);
                let (count, stride) = if column == 0 { (2, 2) } else { (1, 0) };
                if column >= 2 {
                    assert_eq!(
                        result,
                        Err(LazyRaError::ColumnOutOfRange { column, columns: 2 })
                    );
                } else if branch >= count {
                    assert_eq!(
                        result,
                        Err(LazyRaError::BranchOutOfRange {
                            branch,
                            branches: count
                        })
                    );
                } else if expected != stride {
                    assert_eq!(
                        result,
                        Err(TableError::BaseTableLength {
                            column,
                            expected,
                            got: stride,
                        }
                        .into())
                    );
                } else {
                    assert_eq!(result.unwrap().len(), stride);
                }
            }
        }
    }
}

#[test]
fn lazy_ra_branches_reject_access_after_release() {
    let source = Indices {
        cycles: 256,
        columns: 1,
        dropped: None,
    };
    let mut family = LazyFoldedRa::factored(vec![vec![Fr::one(); 2]], 1, 1, source).unwrap();
    assert_eq!(
        family.lazy_branches().unwrap().branch(0, 0, 2),
        Ok(&[Fr::one(); 2][..])
    );
    family.bind(Fr::one()).unwrap();
    assert_eq!(
        family.lazy_branches().err(),
        Some(LazyRaError::BranchesReleased)
    );
    assert_eq!(family.final_values(), Err(TableError::VariablesRemain));
}

#[test]
fn checked_planner_accepts_only_valid_geometry() {
    let geometry = [0, 1, 2, 3, 4, 8, 1 << (usize::BITS - 1), usize::MAX];
    for width in geometry {
        for max_width in geometry {
            for factors in geometry {
                for cycles in geometry {
                    let lengths = [0, usize::MAX];
                    let step =
                        LazyBind::new::<Fr>(width, max_width, factors, cycles, lengths.into_iter());
                    let schedule = LazyBind::materialization::<Fr>(
                        max_width,
                        factors,
                        cycles,
                        lengths.into_iter(),
                    );
                    let valid_max = max_width.is_power_of_two() && max_width <= usize::MAX / 2;
                    let valid_factors = matches!(factors, 1 | 2);
                    assert_eq!(
                        schedule.is_ok(),
                        valid_max && valid_factors && cycles.is_power_of_two()
                    );
                    assert_eq!(
                        step.is_ok(),
                        schedule.is_ok()
                            && width.is_power_of_two()
                            && width <= max_width
                            && width < cycles
                    );
                }
            }
        }
    }
}

#[test]
fn checked_branch_doubling_uses_complete_factor_groups() {
    let [first, second, third, fourth, r] = [1, 2, 3, 4, 7].map(Fr::from_u64);
    let tables = vec![vec![first], vec![second], vec![third], vec![fourth]];
    for factors in [0, 1, 2, 3, 4, usize::MAX] {
        let mut actual = tables.clone();
        let result = double_branches(&mut actual, factors, r);
        if matches!(factors, 1 | 2 | 4) {
            assert_eq!(result, Ok(()));
            for (column, (&value, table)) in [first, second, third, fourth]
                .iter()
                .zip(&actual)
                .enumerate()
            {
                if column.is_multiple_of(factors) {
                    assert_eq!(table, &[value - value * r, value * r]);
                } else {
                    assert_eq!(table, &[value]);
                }
            }
        } else {
            assert_eq!(result, Err(TableError::FactorCount));
            assert_eq!(actual, tables);
        }
    }
}

#[test]
fn checked_gathers_reject_invalid_rows_strides_and_outputs() {
    let source = Indices {
        cycles: 4,
        columns: 1,
        dropped: None,
    };
    let values = [vec![Fr::one(); 4]];
    for width in [0, 1, 2, 4, usize::MAX] {
        for row in [0, 1, 2, 3, 4, usize::MAX] {
            let mut values_out = [Fr::one(); 1];
            let mut pairs_out = [(Fr::one(), Fr::one()); 1];
            let single = source.gather_values(&values, width, row, &mut [&mut values_out], 0);
            let pair = source.gather_pairs(&values, width, row, &mut pairs_out);
            for (result, arity) in [(single, 1), (pair, 2)] {
                let Some(bound_rows) = 4usize.checked_div(width) else {
                    assert_eq!(result, Err(TableError::BranchWidth.into()));
                    continue;
                };
                let rows = bound_rows / arity;
                if row >= rows {
                    assert_eq!(result, Err(LazyRaError::RowOutOfRange { row, rows }));
                } else if width == 4 {
                    assert_eq!(
                        result,
                        Err(LazyRaError::IndexOutOfRange {
                            column: 0,
                            cycle: 0,
                            index: 1,
                            len: 1
                        })
                    );
                } else {
                    assert_eq!(result, Ok(()));
                }
            }
        }
    }
    let mut out = [(Fr::one(), Fr::one()); 1];
    assert_eq!(
        source.gather_pairs(&values, 1, 0, &mut []),
        Err(TableError::RowShape.into())
    );
    assert_eq!(
        source.gather_values(&values, 1, 0, &mut [&mut [Fr::one()]], usize::MAX),
        Err(TableError::RowShape.into())
    );
    assert_eq!(
        source.gather_pairs(&[vec![Fr::one(); 3]], 2, 0, &mut out),
        Err(TableError::RowShape.into())
    );
    assert_eq!(
        source.gather_pairs(
            &[values[0].clone(), values[0].clone()],
            1,
            0,
            &mut [out[0]; 2]
        ),
        Err(TableError::ColumnCount.into())
    );
}

#[test]
fn checked_paired_cache_rejects_incompatible_gather_geometry() {
    let source = Indices {
        cycles: 4,
        columns: 33,
        dropped: None,
    };
    let tables = PairedBranchTables::new(&vec![vec![Fr::one(); 4 * 16]; 33]);
    let row = PairedRow::<_, _, 4>::new(&tables, &source, 0);
    let visit = |_, _| {};
    let packed = |_| 0;
    for columns in [0, 1, 32, 33, 34, usize::MAX] {
        let indexed = if columns <= 33 {
            Ok(())
        } else {
            Err(TableError::ColumnCount)
        };
        let four_bit = if columns <= 32 {
            Ok(())
        } else {
            Err(TableError::ColumnCount)
        };
        assert_eq!(row.visit_indexed(0..columns, visit), indexed);
        assert_eq!(row.visit_four_bit(columns, packed, visit), four_bit);
    }
}

fn check_retained_memory(policy: RetainedMemoryPolicy, purges: usize) {
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    use std::sync::Arc;
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    use tracing_subscriber::{layer::Context, prelude::*, registry, Layer, Registry};

    let (send, receive) = channel();
    let source = Indices {
        cycles: 1 << 22,
        columns: 1,
        dropped: Some(send),
    };
    let [tail, first, challenge] = [2, 5, 7].map(Fr::from_u64);
    let mut family = LazyFoldedRa::factored(vec![vec![tail, first]], 1, 1, source).unwrap();
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    {
        struct CountPurges(Arc<AtomicUsize>);
        impl Layer<Registry> for CountPurges {
            fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, Registry>) {
                if event.metadata().target() == "jolt_kernel_algorithms::mem" {
                    let _ = self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let events = Arc::new(AtomicUsize::new(0));
        let subscriber = registry().with(CountPurges(Arc::clone(&events)));
        let _guard = subscriber.set_default();
        family.bind_with_memory_policy(challenge, policy).unwrap();
        assert_eq!(events.load(Ordering::Relaxed), purges);
    }
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
    {
        let _ = purges;
        family.bind_with_memory_policy(challenge, policy).unwrap();
    }
    receive.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(family.value(0, 0), Ok(first + challenge * (tail - first)));
    assert_eq!(family.value(0, 1), Ok(tail));
}

#[test]
fn retained_memory_purge_releases_source_and_requests_relief() {
    check_retained_memory(RetainedMemoryPolicy::Purge, 1);
}

#[test]
fn retained_memory_retain_releases_source_without_requesting_relief() {
    check_retained_memory(RetainedMemoryPolicy::Retain, 0);
}
