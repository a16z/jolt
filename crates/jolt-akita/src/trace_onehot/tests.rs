#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "tests assert valid kernel geometry and explicit rejection"
)]

use super::*;
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::{ops::Range, sync::Arc};

use akita_algebra::tables::q128_primes;
use akita_algebra::{CrtNttParamSet, CyclotomicRing};
use akita_challenges::{Challenges, SparseChallenge};
use akita_params::{BasisMode, SetupMatrixCapacity, SubringCoefficientPackingGeometry};
#[cfg(all(feature = "metal", target_os = "macos"))]
use akita_pcs::custom_source::PageAlignedBuffer;
use akita_pcs::custom_source::{
    CommitInnerPlan, CpuFoldResponses, DecomposeFoldBatchPlan, OneHotBatchView, OpeningBatchKernel,
    RootOpeningSource, RootPolyShape, SourceCoefficients, SubringCoefficientPackingBatchKernel,
    SubringCoefficientPackingPlan,
};
use akita_pcs::AkitaError;
use akita_pcs::{AkitaProverSetup, CpuBackend, OneHotPoly};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{Fp128x8i32, One, Ring};
use rayon::ThreadPoolBuilder;

use super::commit::commit_columns;
use super::digit_windows::{flush_digit_accumulators, DigitWindows};
use super::ntt_commit::{NttDispatch, PreparedNttCommit};
use super::source::TraceOneHotColumnBatchView;
use super::traversal::trace_block_task_schedule;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::{adapters::AkitaBackend, AkitaBatchProof};
use crate::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams};
use jolt_openings::CommitmentScheme;
use jolt_poly::OneHotPolynomial;

#[derive(Debug)]
struct TestRows {
    rows: usize,
    columns: usize,
    k: usize,
    committed_zero_column: Option<usize>,
}

impl TestRows {
    fn selected_row(&self, row: usize, column: usize) -> u8 {
        ((row * (2 * column + 1) + column) % self.k) as u8
    }
}

impl TraceOneHotRows for TestRows {
    fn num_rows(&self) -> usize {
        self.rows
    }

    fn num_columns(&self) -> usize {
        self.columns
    }

    fn fill_row(&self, row: usize, selected_rows: &mut [u8]) {
        for (column, selected) in selected_rows.iter_mut().enumerate() {
            *selected = self.selected_row(row, column);
        }
    }

    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        self.committed_zero_column
            .filter(|&column| self.selected_row(row, column) == 0)
            .map_or(0, |column| 1u64 << column)
    }
}

type TestBackend = CpuBackend<AkitaField, AkitaField>;

/// The kernels under test never read the owned setup; the smallest valid
/// setup only gives them a backend to hang off.
pub(crate) fn test_backend() -> TestBackend {
    let setup = AkitaProverSetup::<AkitaField>::generate_with_capacity(
        1,
        1,
        SetupMatrixCapacity {
            num_field_elements: 1,
        },
    )
    .unwrap();
    CpuBackend::new(setup.expanded).unwrap()
}

/// Proves a trace batch shaped like Jolt's, a 2^20-variable one-hot trace
/// group beside a 2^21-variable bounded dense group, after `offer` attaches
/// device hooks to the one-hot backend, with packed digits page-aligned as
/// under Metal PCS; returns the proof and its argument string. The root
/// Stage 2 witness has 5,153,792 digits in 80,528 lanes, so a prefix device
/// serves lane rounds (Akita takes lanes back at 2^16) and a range device
/// folds its resident table (Akita takes it back at 2^16 entries).
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn trace_batch_proof(offer: impl FnOnce(&AkitaBackend)) -> (AkitaBatchProof, Vec<u8>) {
    use akita_params::PolynomialGroupLayout;
    use akita_pcs::custom_source::set_device_shared_buffers;
    use jolt_openings::{
        CommitmentGroupRole, GroupBatchOpening, GroupOpeningClaim, TaggedGroupOpeningClaim,
        TransparentObjectSetup,
    };
    use jolt_poly::{MultilinearPoly, Polynomial};
    use jolt_transcript::{protocol_tag, prover_transcript, Keccak};

    use crate::{DenseGroupLayout, GroupedScheduleParams, AKITA_ONE_HOT_K16};

    const TRACE_VARS: usize = 20;
    const AUX_VARS: usize = 21;
    set_device_shared_buffers(true);
    let (setup, _) = AkitaScheme::setup(AkitaSetupParams::one_hot_only_grouped(
        TRACE_VARS,
        2,
        3,
        [7; 32],
        AKITA_ONE_HOT_K16,
        Some(GroupedScheduleParams::new(
            None,
            None,
            vec![DenseGroupLayout::Bounded { num_vars: AUX_VARS }],
            PolynomialGroupLayout::new(TRACE_VARS, 2),
        )),
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
    ))
    .unwrap();
    offer(setup.one_hot_backend().unwrap().1);
    let aux_values: Vec<_> = (0..1u64 << AUX_VARS)
        .map(|i| AkitaField::from_u64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17)))
        .collect();
    let aux_point: Vec<_> = (0..AUX_VARS)
        .map(|index| AkitaField::from_u64(11 + 7 * index as u64))
        .collect();
    let aux_evaluation = Polynomial::new(aux_values.clone()).evaluate(&aux_point);
    let (aux_commitment, aux_hint) =
        AkitaScheme::commit_bounded_object(&setup, AUX_VARS, aux_values, [9; 32]).unwrap();
    let rows = TestRows {
        rows: 1 << (TRACE_VARS - 4),
        columns: 2,
        k: AKITA_ONE_HOT_K16,
        committed_zero_column: Some(1),
    };
    let point: Vec<_> = (0..TRACE_VARS)
        .map(|index| AkitaField::from_u64(2 + 3 * index as u64))
        .collect();
    let evaluations = (0..2)
        .map(|column| {
            OneHotPolynomial::new(
                AKITA_ONE_HOT_K16,
                (0..rows.rows)
                    .map(|row| {
                        let selected = rows.selected_row(row, column);
                        (selected != 0 || column == 1).then_some(selected)
                    })
                    .collect(),
            )
            .evaluate(&point)
        })
        .collect();
    let (commitment, hint) =
        AkitaScheme::commit_trace_one_hot(&setup, [7; 32], Arc::new(rows), &[&aux_hint]).unwrap();
    let aux = TaggedGroupOpeningClaim::new(
        CommitmentGroupRole::new(1, b"aux", "aux"),
        GroupOpeningClaim::new(aux_commitment, aux_point, vec![aux_evaluation]),
    );
    let mut transcript = prover_transcript::<Keccak>(&protocol_tag(b"akita-metal-hook"), b"");
    let proof = AkitaScheme::prove_batch(
        &setup,
        vec![(aux, aux_hint)],
        GroupOpeningClaim::new(commitment, point, evaluations),
        hint,
        &mut transcript,
    )
    .unwrap();
    set_device_shared_buffers(false);
    (proof, transcript.narg_string().to_vec())
}

fn packing_tables<const D: usize>(
    source_num_vars: usize,
    num_live_positions: usize,
    num_positions_per_block: usize,
) -> SubringCoefficientPackingTables<AkitaField> {
    let geometry = SubringCoefficientPackingGeometry::try_new(1, D, 64).unwrap();
    let point = (0..source_num_vars)
        .map(|index| AkitaField::from_u64((index + 2) as u64))
        .collect::<Vec<_>>();
    let prepared = PreparedSubringCoefficientPackingPoint::new(
        geometry,
        BasisMode::Lagrange,
        num_live_positions,
        num_positions_per_block,
        source_num_vars,
        &point,
    )
    .unwrap();
    SubringCoefficientPackingTables::new(prepared).unwrap()
}

fn assert_ring_mapping<const D: usize>(
    k: usize,
    rows: usize,
    committed_zero_column: Option<usize>,
) {
    let columns = TraceOneHotColumn::new(
        k,
        64,
        Arc::new(TestRows {
            rows,
            columns: 3,
            k,
            committed_zero_column,
        }),
    )
    .unwrap();
    let source = &columns[0];
    let segment_rings = source.segment_ring_elems::<D>().unwrap();
    let mut actual = Vec::new();
    visit_segment_ring_range::<D>(source, 0, segment_rings, |ring, contributions| {
        actual.extend(
            contributions
                .iter()
                .map(|&(column, coefficient)| (column, ring * D + coefficient)),
        );
    })
    .unwrap();
    let expected = (0..rows)
        .flat_map(|row| {
            (0..3).filter_map(move |column| {
                let selected_row = (row * (2 * column + 1) + column) % k;
                (selected_row != 0 || committed_zero_column == Some(column))
                    .then_some((column, row * k + selected_row))
            })
        })
        .collect::<Vec<_>>();
    actual.sort_unstable();
    let mut expected = expected;
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn row_major_mapping_is_dimension_generic() {
    for rows in [32, 64] {
        assert_ring_mapping::<64>(16, rows, None);
        assert_ring_mapping::<128>(16, rows, None);
        assert_ring_mapping::<256>(16, rows, None);
        assert_ring_mapping::<512>(16, rows, None);
        assert_ring_mapping::<64>(256, rows, None);
        assert_ring_mapping::<128>(256, rows, None);
        assert_ring_mapping::<256>(256, rows, None);
        assert_ring_mapping::<512>(256, rows, None);
    }
}

#[test]
fn committed_digit_zero_mapping_is_dimension_generic() {
    assert_ring_mapping::<64>(16, 32, Some(1));
    assert_ring_mapping::<64>(256, 32, Some(0));
}

fn digit_window_source<const D: usize>() -> CyclotomicRing<AkitaField, D> {
    // Mix small, negative, and near-modulus coefficients so both window
    // halves carry dense 16-bit digits.
    CyclotomicRing::from_coefficients(std::array::from_fn(|index| match index % 3 {
        0 => AkitaField::from_u64((index + 1) as u64),
        1 => -AkitaField::from_u64((index + 1) as u64),
        _ => AkitaField::from_u128(u128::MAX / (index as u128 + 2)),
    }))
}

fn assert_digit_windows_match_shift_accumulation<const D: usize>() {
    const COLUMNS: usize = 6;
    let rows_per_ring = D / 16;
    let mut selected_rows = vec![NO_SELECTED_ROW; rows_per_ring * COLUMNS];
    let mut committed_zero_masks = vec![0u64; rows_per_ring];
    for row in 0..rows_per_ring {
        let shared_hot = ((row + 1) % 15 + 1) as u8;
        selected_rows[row * COLUMNS] = shared_hot;
        selected_rows[row * COLUMNS + 1] = shared_hot;
        selected_rows[row * COLUMNS + 2] = ((2 * row + 3) % 15 + 1) as u8;
        selected_rows[row * COLUMNS + 3] = if row % 3 == 1 {
            NO_SELECTED_ROW
        } else {
            ((3 * row + 5) % 15 + 1) as u8
        };
        if row % 2 == 0 {
            committed_zero_masks[row] |= 1 << 4;
        }
    }

    let source = digit_window_source::<D>();
    let mut windows = DigitWindows::<D>::new();
    windows.load(&source);
    let mut actual = vec![[Fp128x8i32([0; 8]); D]; COLUMNS];
    let wide_source: AkitaWideRing<D> = AkitaWideRing::from_ring(&source);
    let mut expected = vec![AkitaWideRing::zero(); COLUMNS];
    for (column, actual) in actual.iter_mut().enumerate() {
        let mut shifts = Vec::new();
        for (row, (row_indices, &mask)) in selected_rows
            .as_chunks::<COLUMNS>()
            .0
            .iter()
            .zip(&committed_zero_masks)
            .enumerate()
        {
            let hot = row_indices[column];
            if traversal::row_is_committed(hot, mask, column) {
                shifts.push(16 * row + usize::from(hot));
                wide_source
                    .shift_accumulate_into(&mut expected[column], 16 * row + usize::from(hot));
            }
        }
        windows.accumulate(actual, &shifts);
    }

    let empty_column = actual.last_mut().unwrap();
    *empty_column = [Fp128x8i32([7; 8]); D];
    windows.accumulate(empty_column, &[]);
    assert_eq!(*empty_column, [Fp128x8i32([7; 8]); D]);
    *empty_column = [Fp128x8i32([0; 8]); D];
    let mut reduced = vec![CyclotomicRing::zero(); COLUMNS];
    flush_digit_accumulators(&mut actual, &mut reduced);
    let expected = expected
        .into_iter()
        .map(|value| value.reduce::<AkitaField>())
        .collect::<Vec<_>>();
    assert_eq!(reduced, expected);
}

#[test]
fn digit_windows_match_shift_accumulation() {
    assert_digit_windows_match_shift_accumulation::<64>();
    assert_digit_windows_match_shift_accumulation::<128>();
    assert_digit_windows_match_shift_accumulation::<256>();
    assert_digit_windows_match_shift_accumulation::<512>();
}

#[test]
fn digit_windows_multi_slot_batches_match_signed_convolution() {
    const D: usize = 64;
    let sources: Vec<_> = (0..6)
        .map(|slot| {
            CyclotomicRing::<AkitaField, D>::from_coefficients(std::array::from_fn(|j| {
                let value = AkitaField::from_u128(u128::MAX / ((j + slot + 2) as u128));
                if (j + slot) % 2 == 0 {
                    value
                } else {
                    -value
                }
            }))
        })
        .collect();
    let windows: Vec<_> = sources
        .iter()
        .map(|source| {
            let mut window = DigitWindows::new();
            window.load(source);
            window
        })
        .collect();
    for count in [0, 1, 63, 64, 65, 191] {
        let mut shifts = vec![Vec::new(); sources.len()];
        for i in 0..count {
            shifts[[0, 2, 5][i % 3]].push((i * 17) % D);
        }
        let mut actual = [std::array::from_fn(|j| {
            Fp128x8i32::from(sources[0].coeffs[j])
        })];
        let mut expected: AkitaWideRing<D> = AkitaWideRing::from_ring(&sources[0]);
        for (source, shifts) in sources.iter().zip(&shifts) {
            let wide: AkitaWideRing<D> = AkitaWideRing::from_ring(source);
            for &shift in shifts {
                wide.shift_accumulate_into(&mut expected, shift);
            }
        }
        DigitWindows::accumulate_slots(&windows, &mut actual[0], &shifts);
        let mut reduced = [CyclotomicRing::zero()];
        flush_digit_accumulators(&mut actual, &mut reduced);
        assert_eq!(reduced[0], expected.reduce::<AkitaField>());
    }
}

#[test]
fn digit_windows_stay_exact_at_accumulation_budget() {
    const D: usize = 64;
    let source = CyclotomicRing::<AkitaField, D>::from_coefficients(std::array::from_fn(|index| {
        -AkitaField::from_u64(index as u64 + 1)
    }));
    let mut windows = DigitWindows::<D>::new();
    windows.load(&source);
    let shifts = (0..D).collect::<Vec<_>>();
    let mut actual = [[Fp128x8i32([0; 8]); D]];
    let wide_source: AkitaWideRing<D> = AkitaWideRing::from_ring(&source);
    let mut expected = AkitaWideRing::zero();
    for _ in 0..MAX_WIDE_ACCUMULATIONS / D {
        windows.accumulate(&mut actual[0], &shifts);
        for &shift in &shifts {
            wide_source.shift_accumulate_into(&mut expected, shift);
        }
    }
    let mut reduced = [CyclotomicRing::zero()];
    flush_digit_accumulators(&mut actual, &mut reduced);
    assert_eq!(reduced[0], expected.reduce::<AkitaField>());
}

#[test]
fn batch_enforces_shared_owner_dimensions_and_order() {
    let make = || {
        TraceOneHotColumn::new(
            16,
            64,
            Arc::new(TestRows {
                rows: 32,
                columns: 3,
                k: 16,
                committed_zero_column: None,
            }),
        )
        .unwrap()
    };
    let columns = make();
    let other = make();
    let ordered = columns.iter().collect::<Vec<_>>();
    assert!(source::validate_batch(&ordered).is_ok());
    assert!(source::validate_batch(&[&columns[1], &columns[0], &columns[2]]).is_err());
    assert!(source::validate_batch(&[&columns[0], &other[1], &columns[2]]).is_err());
    let mut wrong = columns[1].clone();
    wrong.num_vars += 1;
    assert!(source::validate_batch(&[&columns[0], &wrong, &columns[2]]).is_err());
    assert!(columns[0].source_coefficients().is_err());
}

fn assert_deferred_fp128_shift_accumulator<const D: usize>() {
    let source: CyclotomicRing<AkitaField, D> =
        CyclotomicRing::from_coefficients(std::array::from_fn(|_| -AkitaField::one()));
    let mut expected: CyclotomicRing<AkitaField, D> = CyclotomicRing::zero();
    let mut deferred: DeferredFp128Ring<D> = DeferredFp128Ring::zero();

    for _ in 0..K256_ROW_BATCH {
        source.shift_accumulate_into(&mut expected, D / 2);
        deferred.shift_accumulate(&source, D / 2);
    }

    assert!(deferred
        .wraps
        .iter()
        .all(|wraps| usize::from(wraps.unsigned_abs()) <= K256_ROW_BATCH));
    assert_eq!(deferred.reduce_and_clear(), expected);
    assert!(deferred.lo.iter().all(|&limb| limb == 0));
    assert!(deferred.hi.iter().all(|&limb| limb == 0));
    assert!(deferred.wraps.iter().all(|&wraps| wraps == 0));

    let mut expected_after_reuse = CyclotomicRing::zero();
    source.shift_accumulate_into(&mut expected_after_reuse, D - 1);
    deferred.shift_accumulate(&source, D - 1);
    assert_eq!(deferred.reduce_and_clear(), expected_after_reuse);
    assert_eq!(std::mem::size_of::<DeferredFp128Ring<D>>(), 18 * D);
}

#[test]
fn deferred_fp128_shift_accumulator_matches_canonical_at_batch_bound() {
    assert_deferred_fp128_shift_accumulator::<64>();
    assert_deferred_fp128_shift_accumulator::<128>();
    assert_deferred_fp128_shift_accumulator::<256>();
}

fn assert_production_kernels_match_materialized<const D: usize>(
    k: usize,
    rows: usize,
    num_positions: usize,
    committed_zero_column: Option<usize>,
    num_digits: usize,
) {
    assert_prefix_kernels_match_materialized::<D>(
        k,
        rows,
        num_positions,
        committed_zero_column,
        num_digits,
        rows,
        None,
    );
}

#[derive(Debug)]
struct PrefixTestRows<R = TestRows> {
    inner: R,
    prefix: usize,
}

impl<R: TraceOneHotRows> TraceOneHotRows for PrefixTestRows<R> {
    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }
    fn num_columns(&self) -> usize {
        self.inner.num_columns()
    }
    fn nonzero_prefix_len(&self) -> usize {
        self.prefix
    }
    fn fill_row(&self, row: usize, selected: &mut [u8]) {
        assert!(row < self.prefix, "the zero padding must not be read");
        self.inner.fill_row(row, selected);
    }
    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        assert!(row < self.prefix);
        self.inner.committed_digit_zero_mask(row)
    }
}

fn assert_prefix_kernels_match_materialized<const D: usize>(
    k: usize,
    rows: usize,
    num_positions: usize,
    committed_zero_column: Option<usize>,
    num_digits: usize,
    prefix: usize,
    subring: Option<usize>,
) {
    let _metal_disabled = MetalTraceCommitDisabledGuard::acquire();
    const COLUMNS: usize = 3;
    let columns = TraceOneHotColumn::new(
        k,
        64,
        Arc::new(PrefixTestRows {
            inner: TestRows {
                rows,
                columns: COLUMNS,
                k,
                committed_zero_column,
            },
            prefix,
        }),
    )
    .unwrap();
    let source = &columns[0];
    let materialized_columns = (0..COLUMNS)
        .map(|column| {
            let indices = (0..rows)
                .map(|row| {
                    let hot = ((row * (2 * column + 1) + column) % k) as u8;
                    (row < prefix && (hot != 0 || committed_zero_column == Some(column)))
                        .then_some(hot)
                })
                .collect();
            OneHotPoly::<AkitaField, u8>::new(k, indices).unwrap()
        })
        .collect::<Vec<_>>();
    let trace_sources = columns.iter().collect::<Vec<_>>();
    let materialized_sources = materialized_columns.iter().collect::<Vec<_>>();
    let num_blocks = RootPolyShape::<AkitaField, D>::num_ring_elems(source).div_ceil(num_positions);
    let backend = test_backend();
    let challenges = (0..num_blocks * COLUMNS)
        .map(|block| match subring {
            None => SparseChallenge {
                positions: vec![0, (block % (D - 1) + 1) as u32].into(),
                coeffs: vec![1, -1].into(),
            },
            Some(dimension) => SparseChallenge {
                positions: (0..31)
                    .map(|i| (((i * 73 + block) % dimension) * (D / dimension)) as u32)
                    .collect(),
                coeffs: (0..31)
                    .map(|i| if (i + block) % 2 == 0 { 2 } else { -1 })
                    .collect(),
            },
        })
        .collect::<Vec<_>>();
    for num_chunks in [1, 2, 4, 8] {
        let challenge_set =
            Challenges::from_sparse(challenges.clone(), num_blocks, COLUMNS).unwrap();
        let ranges = akita_params::dyadic_block_ranges(num_blocks, num_chunks).unwrap();
        if num_chunks > num_blocks {
            assert!(ranges.iter().any(Range::is_empty));
        }
        let plan = if num_chunks == 1 {
            DecomposeFoldBatchPlan::Sparse {
                challenges: &challenges,
                num_positions_per_block: num_positions,
                num_digits,
                log_basis: 3,
            }
        } else {
            DecomposeFoldBatchPlan::SparseChunked {
                challenges: &challenge_set,
                chunk_ranges: &ranges,
                num_positions_per_block: num_positions,
                num_digits,
                log_basis: 3,
            }
        };
        let streamed = <TestBackend as OpeningBatchKernel<
            TraceOneHotColumnBatchView<'_, D>,
            AkitaField,
            D,
        >>::decompose_fold_batch(
            &backend,
            None,
            <TraceOneHotColumn as RootOpeningSource<AkitaField, D>>::opening_batch(&trace_sources)
                .unwrap(),
            plan,
        )
        .unwrap();
        let materialized = <TestBackend as OpeningBatchKernel<
            OneHotBatchView<'_, AkitaField, D, u8>,
            AkitaField,
            D,
        >>::decompose_fold_batch(
            &backend,
            None,
            <OneHotPoly<AkitaField, u8> as RootOpeningSource<AkitaField, D>>::opening_batch(
                &materialized_sources,
            )
            .unwrap(),
            plan,
        )
        .unwrap();
        assert_eq!(streamed, materialized);
        for mode in [
            DecomposeRotationMode::Auto,
            DecomposeRotationMode::Dense,
            DecomposeRotationMode::Sparse,
            DecomposeRotationMode::Compact,
        ] {
            let chunks = decompose_fold_columns_with_mode::<D>(
                source,
                &challenges,
                &ranges,
                num_positions,
                num_digits,
                mode,
            )
            .unwrap();
            let response = if num_chunks == 1 {
                CpuFoldResponses::sparse(chunks.into_iter().next().unwrap())
            } else {
                CpuFoldResponses::chunked::<D>(chunks).unwrap()
            };
            assert_eq!(
                response, materialized,
                "D={D}, chunks={num_chunks}, mode={mode:?}"
            );
        }
    }
    let prepared = packing_tables::<D>(
        source.num_vars,
        RootPolyShape::<AkitaField, D>::num_ring_elems(source),
        num_positions,
    );
    let plan = SubringCoefficientPackingPlan { tables: &prepared };
    let streamed = <TestBackend as SubringCoefficientPackingBatchKernel<
        TraceOneHotColumnBatchView<'_, D>,
        AkitaField,
        AkitaField,
        D,
    >>::coefficient_packing_partials_batch(
        &backend,
        None,
        <TraceOneHotColumn as RootOpeningSource<AkitaField, D>>::opening_batch(&trace_sources)
            .unwrap(),
        plan,
    )
    .unwrap();
    let materialized = <TestBackend as SubringCoefficientPackingBatchKernel<
        OneHotBatchView<'_, AkitaField, D, u8>,
        AkitaField,
        AkitaField,
        D,
    >>::coefficient_packing_partials_batch(
        &backend,
        None,
        <OneHotPoly<AkitaField, u8> as RootOpeningSource<AkitaField, D>>::opening_batch(
            &materialized_sources,
        )
        .unwrap(),
        plan,
    )
    .unwrap();
    assert_eq!(streamed, materialized);
}

#[test]
fn subring_decomposition_matches_materialized_onehot() {
    for subring in [64, 128] {
        for prefix in [0, 1, 3, 31, 63, 64] {
            for k in [16, 256] {
                for positions in [1, 8, 128] {
                    assert_prefix_kernels_match_materialized::<512>(
                        k,
                        64,
                        positions,
                        Some(1),
                        2,
                        prefix,
                        Some(subring),
                    );
                }
            }
        }
    }
}

#[test]
fn zero_suffix_kernels_match_materialized_onehot() {
    for prefix in [0, 1, 3, 4, 5, 17, 31, 32] {
        assert_prefix_kernels_match_materialized::<64>(16, 32, 4, Some(1), 2, prefix, None);
        assert_prefix_kernels_match_materialized::<512>(16, 32, 1, Some(1), 2, prefix, None);
        assert_prefix_kernels_match_materialized::<64>(256, 32, 16, Some(1), 2, prefix, None);
    }
}

#[test]
fn blockwise_production_kernels_match_materialized_onehot() {
    assert_production_kernels_match_materialized::<64>(256, 32, 16, None, 2);
    assert_production_kernels_match_materialized::<64>(256, 32, 1, None, 2);
    assert_production_kernels_match_materialized::<128>(256, 32, 16, None, 2);
    assert_production_kernels_match_materialized::<256>(256, 32, 16, None, 2);
    assert_production_kernels_match_materialized::<512>(256, 32, 8, None, 2);
    assert_production_kernels_match_materialized::<64>(16, 32, 4, None, 2);
    assert_production_kernels_match_materialized::<128>(16, 32, 2, None, 2);
    assert_production_kernels_match_materialized::<256>(16, 32, 2, None, 2);
    assert_production_kernels_match_materialized::<512>(16, 32, 1, None, 2);
    assert_production_kernels_match_materialized::<64>(16, 32, 16, None, 2);
    assert_production_kernels_match_materialized::<64>(16, 32, 32, Some(1), 2);
    assert_production_kernels_match_materialized::<64>(256, 32, 16, Some(0), 2);
    assert_production_kernels_match_materialized::<128>(16, 32, 8, None, 2);
    assert_production_kernels_match_materialized::<256>(16, 32, 4, None, 2);
    assert_production_kernels_match_materialized::<512>(16, 32, 2, None, 2);
    assert_production_kernels_match_materialized::<64>(256, 32, 16, Some(1), 2);
    assert_production_kernels_match_materialized::<64>(16, 32, 4, Some(1), 2);
    assert_production_kernels_match_materialized::<64>(256, 32, 16, Some(1), 1);
    assert_production_kernels_match_materialized::<64>(16, 32, 4, Some(1), 1);
    assert_production_kernels_match_materialized::<256>(256, 32, 16, Some(1), 1);
}

fn batch_decompose_test_source<const D: usize>() -> Vec<TraceOneHotColumn> {
    TraceOneHotColumn::new(
        16,
        D,
        Arc::new(TestRows {
            rows: 32,
            columns: 3,
            k: 16,
            committed_zero_column: None,
        }),
    )
    .unwrap()
}

fn batch_decompose_error<const D: usize>(
    source: &[TraceOneHotColumn],
    plan: DecomposeFoldBatchPlan<'_>,
) -> Option<AkitaError> {
    let _metal_disabled = MetalTraceCommitDisabledGuard::acquire();
    let sources = source.iter().collect::<Vec<_>>();
    let backend = test_backend();
    <TestBackend as OpeningBatchKernel<
        TraceOneHotColumnBatchView<'_, D>,
        AkitaField,
        D,
    >>::decompose_fold_batch(
        &backend,
        None,
        <TraceOneHotColumn as RootOpeningSource<AkitaField, D>>::opening_batch(&sources).unwrap(),
        plan,
    )
    .err()
}

fn sparse_challenges(count: usize) -> Vec<SparseChallenge> {
    vec![
        SparseChallenge {
            positions: vec![0].into(),
            coeffs: vec![1].into(),
        };
        count
    ]
}

#[test]
fn batch_decompose_rejects_zero_positions_per_block() {
    const D: usize = 64;
    let source = batch_decompose_test_source::<D>();
    let error = batch_decompose_error::<D>(
        &source,
        DecomposeFoldBatchPlan::Sparse {
            challenges: &[],
            num_positions_per_block: 0,
            num_digits: 2,
            log_basis: 3,
        },
    )
    .unwrap();
    assert!(matches!(error, AkitaError::InvalidInput(_)));
}

#[test]
fn batch_decompose_rejects_malformed_challenge_count() {
    const D: usize = 64;
    const POSITIONS_PER_BLOCK: usize = 2;
    let source = batch_decompose_test_source::<D>();
    let num_blocks = RootPolyShape::<AkitaField, D>::num_live_ring_elems(&source[0])
        .div_ceil(POSITIONS_PER_BLOCK);
    let challenges = Challenges::from_sparse(
        sparse_challenges(2 * num_blocks * source.len()),
        num_blocks,
        2 * source.len(),
    )
    .unwrap();
    let chunk_ranges = akita_params::dyadic_block_ranges(num_blocks, 2).unwrap();
    let error = batch_decompose_error::<D>(
        &source,
        DecomposeFoldBatchPlan::SparseChunked {
            challenges: &challenges,
            chunk_ranges: &chunk_ranges,
            num_positions_per_block: POSITIONS_PER_BLOCK,
            num_digits: 2,
            log_basis: 3,
        },
    )
    .unwrap();
    assert!(matches!(
        error,
        AkitaError::InvalidSize { expected, actual }
            if expected == num_blocks * source.len() && actual == 2 * num_blocks * source.len()
    ));
}

#[test]
fn batch_decompose_rejects_nonuniform_live_block_geometry() {
    const D: usize = 64;
    const POSITIONS_PER_BLOCK: usize = 2;
    let source = batch_decompose_test_source::<D>();
    let num_blocks = RootPolyShape::<AkitaField, D>::num_live_ring_elems(&source[0])
        .div_ceil(POSITIONS_PER_BLOCK);
    let declared_num_blocks = num_blocks + 1;
    let challenges = Challenges::from_sparse(
        sparse_challenges(declared_num_blocks * source.len()),
        declared_num_blocks,
        source.len(),
    )
    .unwrap();
    let chunk_ranges = akita_params::dyadic_block_ranges(num_blocks, 2).unwrap();
    let error = batch_decompose_error::<D>(
        &source,
        DecomposeFoldBatchPlan::SparseChunked {
            challenges: &challenges,
            chunk_ranges: &chunk_ranges,
            num_positions_per_block: POSITIONS_PER_BLOCK,
            num_digits: 2,
            log_basis: 3,
        },
    )
    .unwrap();
    assert!(matches!(
        error,
        AkitaError::InvalidInput(message)
            if message == "batched decompose_fold sources have different live-block extents"
    ));
}

#[test]
fn batch_decompose_rejects_noncanonical_chunk_ranges() {
    const D: usize = 64;
    const POSITIONS_PER_BLOCK: usize = 2;
    let source = batch_decompose_test_source::<D>();
    let num_blocks = RootPolyShape::<AkitaField, D>::num_live_ring_elems(&source[0])
        .div_ceil(POSITIONS_PER_BLOCK);
    let challenges = Challenges::from_sparse(
        sparse_challenges(num_blocks * source.len()),
        num_blocks,
        source.len(),
    )
    .unwrap();
    let chunk_ranges = [0..num_blocks, 0..0];
    let error = batch_decompose_error::<D>(
        &source,
        DecomposeFoldBatchPlan::SparseChunked {
            challenges: &challenges,
            chunk_ranges: &chunk_ranges,
            num_positions_per_block: POSITIONS_PER_BLOCK,
            num_digits: 2,
            log_basis: 3,
        },
    )
    .unwrap();
    assert!(matches!(
        error,
        AkitaError::InvalidInput(message) if message == "noncanonical fold chunk ranges"
    ));
}

#[test]
fn small_k256_blocks_commit_like_materialized_onehot() {
    let _metal_disabled = MetalTraceCommitDisabledGuard::acquire();
    const D: usize = 64;
    const K: usize = 256;
    // The native commitment comparison uses the admitted (20, 29) fixture.
    const ROWS: usize = 1 << 12;
    const COLUMNS: usize = 29;
    const POSITIONS_PER_BLOCK: usize = 2;
    let columns = TraceOneHotColumn::new(
        K,
        D,
        Arc::new(TestRows {
            rows: ROWS,
            columns: COLUMNS,
            k: K,
            committed_zero_column: Some(0),
        }),
    )
    .unwrap();
    let source = &columns[0];
    let materialized_columns = (0..COLUMNS)
        .map(|column| {
            OneHotPoly::<AkitaField, u8>::new(
                K,
                (0..ROWS)
                    .map(|row| {
                        let hot = ((row * (2 * column + 1) + column) % K) as u8;
                        (hot != 0 || column == 0).then_some(hot)
                    })
                    .collect(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let setup = AkitaProverSetup::<AkitaField>::generate_with_capacity(
        1,
        1,
        SetupMatrixCapacity {
            num_field_elements: D * POSITIONS_PER_BLOCK,
        },
    )
    .unwrap();
    let plan = CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: RootPolyShape::<AkitaField, D>::num_ring_elems(&source)
            / POSITIONS_PER_BLOCK,
        n_a: 1,
        num_positions_per_block: POSITIONS_PER_BLOCK,
        num_digits_inner: 1,
        log_basis_inner: 1,
    };

    let streamed = commit_columns::<D>(&setup.expanded, source, plan).unwrap();

    // Oracle: Akita's canonical one-hot table, one ring per D coefficients,
    // under the single-digit inner map rows[b] = sum_p A[0][p] * ring(b * P + p).
    let a_view = setup
        .expanded
        .shared_matrix()
        .ring_view::<D>(plan.n_a, POSITIONS_PER_BLOCK)
        .unwrap();
    let a_wide = a_view
        .rows()
        .next()
        .unwrap()
        .iter()
        .map(AkitaWideRing::<D>::from_ring)
        .collect::<Vec<_>>();
    for (streamed, materialized_source) in streamed.iter().zip(&materialized_columns) {
        let coefficients = materialized_source.source_coefficients().unwrap();
        let mut expected = vec![AkitaWideRing::<D>::zero(); plan.num_live_blocks];
        for (ring, ring_coefficients) in coefficients.as_chunks::<D>().0.iter().enumerate() {
            for (index, coefficient) in ring_coefficients.iter().enumerate() {
                if *coefficient == AkitaField::one() {
                    a_wide[ring % POSITIONS_PER_BLOCK]
                        .shift_accumulate_into(&mut expected[ring / POSITIONS_PER_BLOCK], index);
                } else {
                    assert_eq!(*coefficient, AkitaField::from_u64(0));
                }
            }
        }
        let expected = expected
            .into_iter()
            .map(|value| value.reduce::<AkitaField>())
            .collect::<Vec<_>>();
        assert_eq!(streamed.as_ring_slice::<D>().unwrap(), expected.as_slice());
    }
    let (pcs_setup, _) = AkitaScheme::setup(AkitaSetupParams::one_hot_only(
        source.num_vars,
        COLUMNS,
        [9; 32],
        K,
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
    ))
    .unwrap();
    let native = materialized_columns
        .iter()
        .map(|poly| OneHotPolynomial::new(K, poly.indices().to_vec()))
        .collect();
    let (native_commitment, _) =
        AkitaScheme::commit_one_hot_group_owned(&pcs_setup, [9; 32], native).unwrap();
    let (streamed_commitment, _) =
        AkitaScheme::commit_trace_one_hot(&pcs_setup, [9; 32], Arc::clone(&source.rows), &[])
            .unwrap();
    assert_eq!(streamed_commitment, native_commitment);
}

#[derive(Debug)]
struct InvalidSelectorRows;

impl TraceOneHotRows for InvalidSelectorRows {
    fn num_rows(&self) -> usize {
        32
    }

    fn num_columns(&self) -> usize {
        1
    }

    fn fill_row(&self, _row: usize, selected_rows: &mut [u8]) {
        selected_rows[0] = 16;
    }

    fn committed_digit_zero_mask(&self, _row: usize) -> u64 {
        0
    }
}

#[test]
fn coefficient_packing_rejects_invalid_selector() {
    let _metal_disabled = MetalTraceCommitDisabledGuard::acquire();
    const D: usize = 64;
    let columns = TraceOneHotColumn::new(16, D, Arc::new(InvalidSelectorRows)).unwrap();
    let source = &columns[0];
    let num_live_positions = RootPolyShape::<AkitaField, D>::num_ring_elems(&source);
    let prepared = packing_tables::<D>(source.num_vars, num_live_positions, 4);
    let error = coefficient_packing_partials_columns::<AkitaField, D>(
        source,
        SubringCoefficientPackingPlan { tables: &prepared },
    )
    .expect_err("selector outside K must reject");
    assert!(error.to_string().contains("outside K=16"));
}

#[path = "tests/trace_reads.rs"]
mod trace_reads;

#[test]
fn ntt_trace_commit_matches_materialized_convolution() {
    let _metal_disabled = MetalTraceCommitDisabledGuard::acquire();
    const D: usize = 512;
    const K: usize = 16;
    const COLUMNS: usize = 3;
    for positions in [64, 256] {
        let rows = 2 * positions * (D / K);
        let setup = AkitaProverSetup::<AkitaField>::generate_with_capacity(
            1,
            1,
            SetupMatrixCapacity {
                num_field_elements: D * positions,
            },
        )
        .unwrap();
        let matrix = setup
            .expanded
            .shared_matrix()
            .ring_view::<D>(1, positions)
            .unwrap();
        let a_wide = matrix
            .rows()
            .next()
            .unwrap()
            .iter()
            .map(AkitaWideRing::<D>::from_ring)
            .collect::<Vec<_>>();
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for prefix in [
            0,
            1,
            31,
            32,
            33,
            20 * (D / K) + 7,
            31 * (D / K),
            31 * (D / K) + 1,
            rows - 5,
            rows,
        ] {
            let columns = TraceOneHotColumn::new(
                K,
                D,
                Arc::new(PrefixTestRows {
                    inner: TestRows {
                        rows,
                        columns: COLUMNS,
                        k: K,
                        committed_zero_column: Some(0),
                    },
                    prefix,
                }),
            )
            .unwrap();
            let plan = CommitInnerPlan {
                ring_dimension: D,
                num_live_blocks: rows / (D / K) / positions,
                n_a: 1,
                num_positions_per_block: positions,
                num_digits_inner: 1,
                log_basis_inner: 1,
            };
            let actual = pool
                .install(|| commit_columns::<D>(&setup.expanded, &columns[0], plan))
                .unwrap();
            for (column, actual) in actual.iter().enumerate() {
                let polynomial = OneHotPoly::<AkitaField, u8>::new(
                    K,
                    (0..rows)
                        .map(|row| {
                            let hot = ((row * (2 * column + 1) + column) % K) as u8;
                            (row < prefix && (hot != 0 || column == 0)).then_some(hot)
                        })
                        .collect(),
                )
                .unwrap();
                let coefficients = polynomial.source_coefficients().unwrap();
                let mut expected = vec![AkitaWideRing::<D>::zero(); plan.num_live_blocks];
                for (ring, coefficients) in coefficients.as_chunks::<D>().0.iter().enumerate() {
                    for (shift, coefficient) in coefficients.iter().enumerate() {
                        if *coefficient == AkitaField::one() {
                            a_wide[ring % positions]
                                .shift_accumulate_into(&mut expected[ring / positions], shift);
                        } else {
                            assert_eq!(*coefficient, AkitaField::from_u64(0));
                        }
                    }
                }
                let expected = expected
                    .into_iter()
                    .map(|value| value.reduce::<AkitaField>())
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual.as_ring_slice::<D>().unwrap(),
                    expected.as_slice(),
                    "positions={positions}, prefix={prefix}, column={column}"
                );
            }
        }
    }
}

#[test]
fn ntt_task_ranges_cover_every_ring_once() {
    for alignment in [6, 252, 504, 4092] {
        for positions in [1, 31, 32, 251, 252, 253, 1008, 4096, 65536] {
            for live_blocks in [1, 8, 64] {
                for tasks_per_worker in [1, 16, 512] {
                    let schedule = trace_block_task_schedule::<512>(
                        16,
                        positions,
                        live_blocks,
                        tasks_per_worker,
                    );
                    let original_parts = schedule.parts;
                    let schedule = schedule.with_ring_alignment(alignment);
                    assert!(schedule.parts <= original_parts);
                    let mut covered = 0;
                    for part in 0..schedule.parts {
                        let (start, end) = schedule.part_range(part);
                        assert_eq!(start, covered);
                        assert_eq!(start % alignment, 0);
                        assert!(end <= positions && end - start >= alignment.min(positions));
                        covered = end;
                    }
                    assert_eq!(covered, positions);
                }
            }
        }
    }
}

#[test]
fn limb_ntt_commit_preserves_signed_convolution_across_flushes() {
    const D: usize = 512;
    const K: usize = 16;
    const POSITIONS: usize = 4096;
    struct DenseAndSparseRows;
    impl TraceOneHotRows for DenseAndSparseRows {
        fn num_rows(&self) -> usize {
            POSITIONS * (D / K)
        }
        fn num_columns(&self) -> usize {
            7
        }
        fn fill_row(&self, row: usize, selected: &mut [u8]) {
            selected[0] = 15;
            selected[1] = u8::from(row.is_multiple_of(D / K));
            selected[2] = if (row / (D / K) / 12).is_multiple_of(2) {
                selected[0]
            } else {
                selected[1]
            };
            selected[3] = 0;
            selected[4] = selected[0];
            selected[5] = 7;
            selected[6] = selected[2];
        }
        fn committed_digit_zero_mask(&self, _row: usize) -> u64 {
            0
        }
    }
    let columns = TraceOneHotColumn::new(K, D, Arc::new(DenseAndSparseRows)).unwrap();
    let plan = CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: 1,
        n_a: 1,
        num_positions_per_block: POSITIONS,
        num_digits_inner: 1,
        log_basis_inner: 1,
    };
    let a = CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
        AkitaField::from_u128(u128::MAX - (index as u128).wrapping_mul(0x0001_0001_0001_0001_0001))
    }));
    let matrix = vec![a; POSITIONS];
    let a_rows = [matrix.as_slice()];
    let prepared = PreparedNttCommit::new(&columns[0], plan, &a_rows, NttDispatch::AnyEligible);
    let params = CrtNttParamSet::<i32, 1, D>::new([q128_primes()[0]]);
    if params.pointwise_dot_batch_size() == 1 {
        assert!(prepared.is_none());
        return;
    }
    let prepared = prepared.unwrap();
    let wide = AkitaWideRing::<D>::from_ring(&a);
    let mut dense = AkitaWideRing::<D>::zero();
    for row in 0..D / K {
        wide.shift_accumulate_into(&mut dense, row * K + 15);
    }
    let mut sparse = AkitaWideRing::<D>::zero();
    wide.shift_accumulate_into(&mut sparse, 1);
    let per_position = [dense.reduce::<AkitaField>(), sparse.reduce::<AkitaField>()];
    let mut other_dense = AkitaWideRing::<D>::zero();
    for row in 0..D / K {
        wide.shift_accumulate_into(&mut other_dense, row * K + 7);
    }
    let other_dense = other_dense.reduce::<AkitaField>();
    for positions in [251, 252, 253, 1007, 1008, 1009, 2021] {
        let actual = prepared
            .commit_part(&columns[0], 0, 100..100 + positions)
            .unwrap();
        let dense_positions = (100..100 + positions)
            .filter(|ring| (ring / 12).is_multiple_of(2))
            .count();
        let expected_mixed = std::array::from_fn(|j| {
            per_position[0].coeffs[j] * AkitaField::from_u64(dense_positions as u64)
                + per_position[1].coeffs[j]
                    * AkitaField::from_u64((positions - dense_positions) as u64)
        });
        assert_eq!(actual[2].coeffs, expected_mixed);
        assert_eq!(actual[3], CyclotomicRing::zero());
        assert_eq!(actual[4], actual[0]);
        assert_eq!(actual[6], actual[2]);
        assert_eq!(
            actual[5].coeffs,
            other_dense
                .coeffs
                .map(|value| value * AkitaField::from_u64(positions as u64))
        );
        for (actual, expected) in actual.iter().zip(per_position) {
            let scale = AkitaField::from_u64(positions as u64);
            assert_eq!(actual.coeffs, expected.coeffs.map(|value| value * scale));
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
static METAL_TRACE_COMMIT_LOCK: RwLock<()> = RwLock::new(());

#[cfg(all(feature = "metal", target_os = "macos"))]
struct MetalTraceCommitDisabledGuard {
    _lock: RwLockReadGuard<'static, ()>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalTraceCommitDisabledGuard {
    fn acquire() -> Self {
        let lock = METAL_TRACE_COMMIT_LOCK
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        assert!(!super::metal::commit::enabled());
        Self { _lock: lock }
    }
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
struct MetalTraceCommitDisabledGuard;
#[cfg(not(all(feature = "metal", target_os = "macos")))]
impl MetalTraceCommitDisabledGuard {
    fn acquire() -> Self {
        Self
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
struct MetalTraceCommitGuard {
    _lock: RwLockWriteGuard<'static, ()>,
    previous: bool,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalTraceCommitGuard {
    fn lock() -> Self {
        Self {
            _lock: METAL_TRACE_COMMIT_LOCK
                .write()
                .unwrap_or_else(PoisonError::into_inner),
            previous: super::metal::commit::enabled(),
        }
    }
    fn set(&mut self, enabled: bool) {
        let _ = &mut self._lock;
        super::metal::commit::set_enabled_for_test(enabled);
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl Drop for MetalTraceCommitGuard {
    fn drop(&mut self) {
        super::metal::commit::set_enabled_for_test(self.previous);
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn unpack_k16_row(layout: PackedK16Layout, [hi, lo, bc, ram]: [u64; 4], out: &mut [u8]) {
    let hi_cols = layout.instruction_cols.saturating_sub(16);
    let mut col = 0;
    for (word, count) in [
        (hi, hi_cols),
        (lo, layout.instruction_cols - hi_cols),
        (bc, layout.bytecode_cols),
    ] {
        for nib in (0..count).rev() {
            out[col] = ((word >> (4 * nib)) & 15) as u8;
            col += 1;
        }
    }
    let ram_active = (ram >> 63) != 0;
    for nib in (0..layout.ram_cols).rev() {
        out[col] = if ram_active {
            ((ram >> (4 * nib)) & 15) as u8
        } else {
            0
        };
        col += 1;
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn ram_zero_mask(layout: PackedK16Layout, ram_word: u64) -> u64 {
    if (ram_word >> 63) != 0 && layout.ram_cols > 0 {
        ((1u64 << layout.ram_cols) - 1) << (layout.instruction_cols + layout.bytecode_cols)
    } else {
        0
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug)]
pub(super) struct PackedTestRows {
    layout: PackedK16Layout,
    prefix_len: usize,
    planes: [Vec<u64>; 4],
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl PackedTestRows {
    pub(super) fn from_planes(
        layout: PackedK16Layout,
        lookup_hi: Vec<u64>,
        lookup_lo: Vec<u64>,
        bytecode: Vec<u64>,
        ram: Vec<u64>,
        prefix_len: usize,
    ) -> Self {
        Self {
            layout,
            prefix_len,
            planes: [lookup_hi, lookup_lo, bytecode, ram],
        }
    }

    pub(super) fn new_seeded(
        layout: PackedK16Layout,
        rows: usize,
        prefix_len: usize,
        mut state: u64,
    ) -> Self {
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        let mut planes = std::array::from_fn(|_| vec![0u64; rows]);
        let bc_mask = if layout.bytecode_cols == 16 {
            u64::MAX
        } else {
            (1u64 << (4 * layout.bytecode_cols)) - 1
        };
        let ram_mask = (1u64 << (4 * layout.ram_cols)) - 1;
        let [lhi, llo, bc, ram] = &mut planes;
        for row in 0..prefix_len {
            let pos = row / 32;
            if pos % 11 == 3 {
                continue;
            }
            lhi[row] = if pos % 7 == 0 {
                0
            } else {
                next() & 0x0f0f_ffff_00ff_ffff
            };
            llo[row] = next();
            bc[row] = next() & bc_mask;
            if layout.ram_cols > 0 && next() & 3 != 0 {
                ram[row] = (if row % 5 == 0 { 0 } else { next() & ram_mask }) | (1u64 << 63);
            }
        }
        Self {
            layout,
            prefix_len,
            planes,
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl TraceOneHotRows for PackedTestRows {
    fn num_rows(&self) -> usize {
        self.planes[0].len()
    }
    fn nonzero_prefix_len(&self) -> usize {
        self.prefix_len
    }
    fn num_columns(&self) -> usize {
        self.layout.instruction_cols + self.layout.bytecode_cols + self.layout.ram_cols
    }
    fn fill_row(&self, row: usize, out: &mut [u8]) {
        unpack_k16_row(
            self.layout,
            std::array::from_fn(|i| self.planes[i][row]),
            out,
        );
    }
    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        ram_zero_mask(self.layout, self.planes[3][row])
    }
    fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
        Some(self.layout)
    }
    fn fill_packed_k16_planes(
        &self,
        row_start: usize,
        lookup_hi: &mut [u64],
        lookup_lo: &mut [u64],
        bytecode: &mut [u64],
        ram: &mut [u64],
    ) {
        let len = lookup_hi.len();
        for (dst, src) in [lookup_hi, lookup_lo, bytecode, ram]
            .into_iter()
            .zip(&self.planes)
        {
            dst.copy_from_slice(&src[row_start..row_start + len]);
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
struct CycleRowsFixture {
    layout: PackedK16Layout,
    aligned: Option<PageAlignedBuffer<u64>>,
    vec: Vec<u64>,
    offset: usize,
    num_reps: usize,
    num_rows: usize,
    prefix_len: usize,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl CycleRowsFixture {
    const STRIDE: usize = 5;
    const BC_MASK: u64 = (1u64 << 56) - 1;

    fn words_slice(&self) -> &[u64] {
        let full = self
            .aligned
            .as_ref()
            .map_or(self.vec.as_slice(), PageAlignedBuffer::as_slice);
        &full[self.offset..self.offset + self.num_reps * Self::STRIDE]
    }

    fn row_words(&self, row: usize) -> [u64; 4] {
        if row >= self.prefix_len {
            return [0; 4];
        }
        let w = self.words_slice();
        let b = row.min(self.num_reps - 1) * Self::STRIDE;
        let ram = if w[b + 2] != 0 {
            ((w[b + 2] - 1) & ((1u64 << 60) - 1)) | (1u64 << 63)
        } else {
            0
        };
        [w[b + 1], w[b], w[b + 4] & Self::BC_MASK, ram]
    }

    fn build(
        layout: PackedK16Layout,
        num_rows: usize,
        prefix_len: usize,
        num_reps: usize,
        unaligned: bool,
        dense: bool,
    ) -> Arc<Self> {
        let mut raw = vec![0u64; num_reps * Self::STRIDE];
        for rep in 0..num_reps {
            let b = rep * Self::STRIDE;
            let row = if dense {
                [
                    0x5555_5566_5555_5566,
                    0x5555_5555_5555_5555,
                    1 + 0x0555_5566_5555_5566,
                    0xdead_beef_cafe_babe,
                    (0xffu64 << 56) | 0x0055_5566_5555_5566,
                ]
            } else {
                let x = (rep as u64 + 17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                [
                    x,
                    if rep % 3 == 0 { 0 } else { x.rotate_left(19) },
                    if rep % 2 == 0 {
                        0
                    } else {
                        1 + ((x >> 12) & ((1u64 << 60) - 1))
                    },
                    x ^ 0x5a5a_5a5a_5a5a_5a5a,
                    (0xabu64 << 56) | (x.rotate_right(7) & Self::BC_MASK),
                ]
            };
            raw[b..b + 5].copy_from_slice(&row);
        }
        let (aligned, vec, offset) = if unaligned {
            let mut padded = vec![0x1111_2222_3333_4444u64; 37 + raw.len() + 53];
            padded[37..37 + raw.len()].copy_from_slice(&raw);
            (
                Some(PageAlignedBuffer::<u64>::from_slice(&padded).unwrap()),
                Vec::new(),
                37,
            )
        } else {
            (None, raw, 0)
        };
        Arc::new(Self {
            layout,
            aligned,
            vec,
            offset,
            num_reps,
            num_rows,
            prefix_len,
        })
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl TraceOneHotRows for CycleRowsFixture {
    fn num_rows(&self) -> usize {
        self.num_rows
    }
    fn nonzero_prefix_len(&self) -> usize {
        self.prefix_len
    }
    fn num_columns(&self) -> usize {
        self.layout.instruction_cols + self.layout.bytecode_cols + self.layout.ram_cols
    }
    fn fill_row(&self, row: usize, out: &mut [u8]) {
        unpack_k16_row(self.layout, self.row_words(row), out);
    }
    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        ram_zero_mask(self.layout, self.row_words(row)[3])
    }
    fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
        Some(self.layout)
    }
    fn fill_packed_k16_planes(
        &self,
        row_start: usize,
        lookup_hi: &mut [u64],
        lookup_lo: &mut [u64],
        bytecode: &mut [u64],
        ram: &mut [u64],
    ) {
        for i in 0..lookup_hi.len() {
            [lookup_hi[i], lookup_lo[i], bytecode[i], ram[i]] = self.row_words(row_start + i);
        }
    }
    fn packed_cycle_rows(&self) -> Option<PackedCycleRowsView<'_>> {
        Some(PackedCycleRowsView {
            words: self.words_slice(),
            stride_u64: Self::STRIDE,
            lookup_hi_off: 1,
            lookup_lo_off: 0,
            bytecode_off: 4,
            bytecode_mask: Self::BC_MASK,
            ram_plus_one_off: 2,
            num_reps: self.num_reps,
            pooled: None,
        })
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_ntt_commit_matches_cpu_commit() {
    use std::sync::atomic::Ordering;

    use super::metal::commit::SWEPT_TASKS;

    let mut metal_commit = MetalTraceCommitGuard::lock();
    const D: usize = 512;
    const POSITIONS: usize = 512;
    let layout = PackedK16Layout {
        instruction_cols: 32,
        bytecode_cols: 4,
        ram_cols: 4,
    };
    let rows = 2 * POSITIONS * 32;
    let setup = AkitaProverSetup::<AkitaField>::generate_with_capacity(
        1,
        1,
        SetupMatrixCapacity {
            num_field_elements: D * POSITIONS,
        },
    )
    .unwrap();
    let plan = CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: 2,
        n_a: 1,
        num_positions_per_block: POSITIONS,
        num_digits_inner: 1,
        log_basis_inner: 1,
    };
    let cols = TraceOneHotColumn::new(
        16,
        D,
        Arc::new(PackedTestRows::new_seeded(
            layout,
            rows,
            rows - 37,
            0x51a0_c011,
        )),
    )
    .unwrap();
    metal_commit.set(false);
    let expected = commit_columns::<D>(&setup.expanded, &cols[0], plan).unwrap();
    metal_commit.set(true);
    let swept_before = SWEPT_TASKS.load(Ordering::Acquire);
    let shared = commit_columns::<D>(&setup.expanded, &cols[0], plan).unwrap();
    assert!(SWEPT_TASKS.load(Ordering::Acquire) > swept_before);
    metal_commit.set(false);
    for (a, e) in shared.iter().zip(&expected) {
        assert_eq!(
            a.as_ring_slice::<D>().unwrap(),
            e.as_ring_slice::<D>().unwrap()
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_packing_compact_multi_segment_matches_cpu() {
    use super::metal::packing::{
        Lane as MetalPackingLane, PositionWeights as MetalPositionWeights,
    };
    use super::traversal::{pack_cycle_rows_deferred, DeferredCycleRowsInput};
    use jolt_field::{One, Zero};

    const D: usize = 512;
    const POSITIONS: usize = 4096;
    let layout = PackedK16Layout {
        instruction_cols: 32,
        bytecode_cols: 4,
        ram_cols: 4,
    };
    let packing_weights: [AkitaField; 8] =
        std::array::from_fn(|i| AkitaField::from_u64((i + 5) as u64));
    let rows = POSITIONS * 32;
    let weights: Vec<_> = (0..POSITIONS)
        .map(|p| match p % 4 {
            0 => AkitaField::zero(),
            1 => AkitaField::one(),
            2 => AkitaField::from_u128(u128::MAX - 2048 - p as u128),
            _ => AkitaField::from_u128(
                ((p as u128).wrapping_mul(0x0001_0003_0007_000b) << 64) | u128::from(u64::MAX),
            ),
        })
        .collect();
    let source_rows = CycleRowsFixture::build(layout, rows, rows, rows, false, false);
    let source =
        &TraceOneHotColumn::new(16, D, Arc::clone(&source_rows) as Arc<dyn TraceOneHotRows>)
            .unwrap()[0];
    assert!(source.packed_staging_format(40).is_some());
    let dev_w = MetalPositionWeights::new(&weights).unwrap().unwrap();
    let mut lane = MetalPackingLane::new_for_source(POSITIONS, 40, true).unwrap();
    let actual = lane
        .pack_into(source, 0..POSITIONS, 0, &dev_w, &packing_weights, D / 8)
        .unwrap();
    let expected = pack_cycle_rows_deferred::<D, AkitaField>(
        &DeferredCycleRowsInput {
            cycle_rows: source_rows.packed_cycle_rows().unwrap(),
            layout,
            nonzero_rows: rows,
            positions_per_block: POSITIONS,
            base_pos_weights: &weights,
        },
        0..POSITIONS,
        40,
        &packing_weights,
        D / 8,
    );
    assert_eq!(Some(actual), expected);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn coefficient_packing_capacity_refusal_falls_back_to_cpu() {
    use jolt_metal::runtime::Device;

    const D: usize = 512;
    const POSITIONS: usize = 256;
    let layout = PackedK16Layout {
        instruction_cols: 32,
        bytecode_cols: 4,
        ram_cols: 4,
    };
    let rows = POSITIONS * (D / 16);
    let columns = TraceOneHotColumn::new(
        16,
        D,
        Arc::new(PackedTestRows::new_seeded(layout, rows, rows, 0xcafe_0503)),
    )
    .unwrap();
    let source = &columns[0];
    let prepared = packing_tables::<D>(
        source.num_vars,
        RootPolyShape::<AkitaField, D>::num_ring_elems(&source),
        64,
    );
    let plan = SubringCoefficientPackingPlan { tables: &prepared };

    let mut metal_guard = MetalTraceCommitGuard::lock();
    metal_guard.set(false);
    let cpu_expected = coefficient_packing_partials_columns::<AkitaField, D>(source, plan).unwrap();
    metal_guard.set(true);
    let metal_refused = Device::with_test_allocation_limit(0, || {
        coefficient_packing_partials_columns::<AkitaField, D>(source, plan)
    })
    .expect("capacity refusal must fall back to CPU");
    assert_eq!(metal_refused, cpu_expected);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_subring_fold_cycle_rows_s4_matches_cpu_edges_and_refusal() {
    use std::sync::atomic::Ordering;

    use super::metal;
    use super::metal::fold::{FoldShape, LAST_CYCLE_ROWS_USED_U4};
    use crate::metal::capacity::POOLED_PIN_TEST_LOCK;
    use akita_challenges::{SparseChallengeCoefficients, SparseChallengePositions};
    use jolt_metal::runtime::Device;

    const D: usize = 512;
    let make_s4 = |num_columns: usize, blocks: usize, dense_all: bool| -> Vec<SparseChallenge> {
        (0..num_columns * blocks)
            .map(|idx| {
                if dense_all {
                    return SparseChallenge {
                        positions: (0..(D / 4) as u32).map(|k| k * 4).collect(),
                        coeffs: (0..(D / 4)).map(|_| 1i8).collect(),
                    };
                }
                let mut positions = SparseChallengePositions::new();
                let mut coeffs = SparseChallengeCoefficients::new();
                for k in 0..31u32 {
                    let pos = ((k * 4 + (idx as u32 * 4)) % D as u32) & !3u32;
                    if !positions.contains(&pos) {
                        positions.push(pos);
                        coeffs.push(if (idx + k as usize).is_multiple_of(2) {
                            1
                        } else {
                            -1
                        });
                    }
                }
                SparseChallenge { positions, coeffs }
            })
            .collect()
    };

    let mut metal_commit = MetalTraceCommitGuard::lock();
    let _pin_lock = POOLED_PIN_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    metal::fold::clear_test_pools();

    for (layout, blocks, block_pos, chunks, prefix, reps, unaligned, dense_all, e2e) in [
        (
            PackedK16Layout {
                instruction_cols: 32,
                bytecode_cols: 3,
                ram_cols: 5,
            },
            4usize,
            16usize,
            2usize,
            900usize,
            850usize,
            true,
            false,
            true,
        ),
        (
            PackedK16Layout {
                instruction_cols: 32,
                bytecode_cols: 16,
                ram_cols: 15,
            },
            16,
            8,
            1,
            16 * 8 * 32,
            16 * 8 * 32,
            false,
            true,
            false,
        ),
    ] {
        let num_cols = layout.instruction_cols + layout.bytecode_cols + layout.ram_cols;
        let rows: Arc<dyn TraceOneHotRows> = CycleRowsFixture::build(
            layout,
            blocks * block_pos * 32,
            prefix,
            reps,
            unaligned,
            dense_all,
        );
        let source = &TraceOneHotColumn::new(16, D, rows).unwrap()[0];
        let challenges = make_s4(num_cols, blocks, dense_all);
        let ranges = akita_params::dyadic_block_ranges(blocks, chunks).unwrap();
        metal_commit.set(false);
        let expected = decompose_fold_columns_with_mode::<D>(
            source,
            &challenges,
            &ranges,
            block_pos,
            1,
            DecomposeRotationMode::Auto,
        )
        .unwrap();

        let mut out = vec![0x5a5a_5a5a_i32; block_pos * chunks * D];
        LAST_CYCLE_ROWS_USED_U4.store(false, Ordering::Release);
        assert!(
            metal::fold::try_fold_all_cycle_rows_direct(
                source,
                &challenges,
                FoldShape {
                    blocks,
                    block_positions: block_pos,
                    num_chunks: chunks
                },
                &mut out,
            )
            .unwrap()
            .is_some()
                && LAST_CYCLE_ROWS_USED_U4.load(Ordering::Acquire)
        );
        for pos in 0..block_pos {
            for c in 0..chunks {
                assert_eq!(
                    &out[(pos * chunks + c) * D..][..D],
                    &expected[c].centered_coeffs_flat()[pos * D..][..D],
                );
            }
        }
        if e2e {
            metal_commit.set(true);
            let actual = decompose_fold_columns_with_mode::<D>(
                source,
                &challenges,
                &ranges,
                block_pos,
                1,
                DecomposeRotationMode::Auto,
            )
            .unwrap();
            metal_commit.set(false);
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.centered_coeffs_flat(), e.centered_coeffs_flat());
            }
        }
    }

    let layout = PackedK16Layout {
        instruction_cols: 32,
        bytecode_cols: 4,
        ram_cols: 4,
    };
    let source = &TraceOneHotColumn::new(
        16,
        D,
        CycleRowsFixture::build(layout, 2 * 8 * 32, 2 * 8 * 32, 2 * 8 * 32, true, false),
    )
    .unwrap()[0];
    let shape = FoldShape {
        blocks: 2,
        block_positions: 8,
        num_chunks: 1,
    };
    let sentinel = vec![0x3333_3333_i32; 8 * D];
    let mut out = sentinel.clone();
    let mut non_subring = make_s4(40, 2, false);
    non_subring[0] = SparseChallenge {
        positions: [1u32].into_iter().collect(),
        coeffs: [1i8].into_iter().collect(),
    };
    assert!(
        metal::fold::try_fold_all_cycle_rows_direct(source, &non_subring, shape, &mut out)
            .unwrap()
            .is_none()
    );
    assert_eq!(out, sentinel);
    let ok = make_s4(40, 2, false);
    metal::fold::clear_test_pools();
    let refused = Device::with_test_allocation_limit(0, || {
        metal::fold::try_fold_all_cycle_rows_direct(source, &ok, shape, &mut out)
    });
    assert!(refused.unwrap().is_none() && out == sentinel);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn no_production_akita_metal_kernel_outlines_helpers() {
    use jolt_metal::runtime::{Device, ShaderLibrary};

    use crate::metal::cyclic_quotient::{
        library_spec as cyclic_quotient_library_spec,
        prewire_library_spec as cyclic_prewire_library_spec,
        LOG_D_RANGE as CYCLIC_QUOTIENT_LOG_D_RANGE,
    };
    use crate::metal::matvec::{library_spec as matvec_library_spec, LOG_D_RANGE};

    let device = Device::system_default().expect("Metal device required");
    let mut specs = vec![
        (
            "metal_digit_range".to_owned(),
            crate::metal::digit_range::library_spec(),
        ),
        (
            "metal_relation_prefix".to_owned(),
            crate::metal::relation_prefix::library_spec(),
        ),
        (
            "metal_commit".to_owned(),
            super::metal::commit::library_spec(),
        ),
        (
            "metal_packing[AkitaField]".to_owned(),
            super::metal::packing::library_spec(),
        ),
        (
            "metal_packing_dense[AkitaField]".to_owned(),
            crate::metal::packing_dense::library_spec(),
        ),
        (
            "metal_decompose_fold".to_owned(),
            crate::metal::decompose_fold::library_spec(),
        ),
        (
            "metal_stage3[AkitaField]".to_owned(),
            crate::metal::stage3::library_spec(),
        ),
        (
            "metal_fold[compact]".to_owned(),
            super::metal::fold::compact_library_spec(),
        ),
        (
            "metal_cyclic_prewire".to_owned(),
            cyclic_prewire_library_spec(),
        ),
    ];
    for log_d in LOG_D_RANGE {
        specs.push((
            format!("metal_matvec[log_d={log_d}]"),
            matvec_library_spec(log_d),
        ));
    }
    for log_d in CYCLIC_QUOTIENT_LOG_D_RANGE {
        specs.push((
            format!("metal_cyclic_quotient[log_d={log_d}]"),
            cyclic_quotient_library_spec(log_d),
        ));
    }
    let mut outlined = Vec::new();
    for (group, spec) in specs {
        for (kernel, report) in ShaderLibrary::inspect_binary_archives(&device, &spec)
            .expect("archive inspection failed")
        {
            assert!(
                report.gpu_objects >= 1,
                "{group}:{kernel} produced zero GPU text objects"
            );
            if !report.outlined_text_functions.is_empty() {
                outlined.push((format!("{group}:{kernel}"), report.outlined_text_functions));
            }
        }
    }
    assert!(
        outlined.is_empty(),
        "Akita Metal outlined helpers: {outlined:?}"
    );
}

#[test]
fn ntt_commit_matches_digit_windows_across_shapes() {
    check_ntt_commit::<256>(16, 1);
    check_ntt_commit::<256>(16, 2);
    check_ntt_commit::<512>(16, 1);
    check_ntt_commit::<512>(16, 2);
}

fn check_ntt_commit<const D: usize>(k: usize, n_a: usize) {
    const POSITIONS: usize = 64;
    const COLUMNS: usize = 5;

    struct MixedRows {
        k: usize,
        rows_per_ring: usize,
    }

    impl TraceOneHotRows for MixedRows {
        fn num_rows(&self) -> usize {
            POSITIONS * self.rows_per_ring
        }
        fn num_columns(&self) -> usize {
            COLUMNS
        }
        fn fill_row(&self, row: usize, selected: &mut [u8]) {
            selected[0] = (1 + row % (self.k - 1)) as u8;
            selected[1] = u8::from(row.is_multiple_of(3 * self.rows_per_ring));
            selected[2] = if (row / self.rows_per_ring / 12).is_multiple_of(2) {
                selected[0]
            } else {
                selected[1]
            };
            selected[3] = 0;
            selected[4] = selected[0];
        }
        fn committed_digit_zero_mask(&self, _row: usize) -> u64 {
            1 << 3
        }
    }

    let rows_per_ring = D / k;
    let prefix = (POSITIONS - 3) * rows_per_ring - 1;
    let columns = TraceOneHotColumn::new(
        k,
        D,
        Arc::new(PrefixTestRows {
            inner: MixedRows { k, rows_per_ring },
            prefix,
        }),
    )
    .unwrap();
    let source = &columns[0];
    let plan = CommitInnerPlan {
        ring_dimension: D,
        num_live_blocks: 1,
        n_a,
        num_positions_per_block: POSITIONS,
        num_digits_inner: 1,
        log_basis_inner: 1,
    };
    let matrix: Vec<Vec<CyclotomicRing<AkitaField, D>>> = (0..n_a)
        .map(|a| {
            (0..POSITIONS)
                .map(|position| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|j| {
                        let i = ((a * POSITIONS + position) * D + j) as u128;
                        AkitaField::from_u128(u128::MAX - i * 0x1234_5678_9abc_def0_1357_2468)
                    }))
                })
                .collect()
        })
        .collect();
    let a_rows = matrix.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let prepared = PreparedNttCommit::new(source, plan, &a_rows, NttDispatch::AnyEligible);
    let params = CrtNttParamSet::<i32, 1, D>::new([q128_primes()[0]]);
    if params.pointwise_dot_batch_size() == 1 {
        assert!(prepared.is_none());
        return;
    }
    let prepared = prepared.unwrap();
    for rings in [0..POSITIONS, 3..prefix.div_ceil(rows_per_ring)] {
        let actual = prepared.commit_part(source, 0, rings.clone()).unwrap();
        let mut windows = DigitWindows::new();
        let mut digits = vec![[Fp128x8i32([0; 8]); D]; COLUMNS * n_a];
        visit_segment_ring_range::<D>(source, rings.start, rings.end, |ring, contributions| {
            for (a, row) in a_rows.iter().enumerate() {
                windows.load(&row[ring]);
                for &(column, shift) in contributions {
                    windows.accumulate(&mut digits[column * n_a + a], &[shift]);
                }
            }
        })
        .unwrap();
        let mut expected = vec![CyclotomicRing::zero(); COLUMNS * n_a];
        flush_digit_accumulators(&mut digits, &mut expected);
        assert_eq!(actual, expected, "D={D}, K={k}, n_a={n_a}, rings={rings:?}");
    }
}
