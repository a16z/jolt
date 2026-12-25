#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::{Arc, Condvar, Mutex, PoisonError};
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::thread::Builder;
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::time::{Duration, Instant};

use akita_algebra::{ring::WideCyclotomicRing, CyclotomicRing};
use akita_error::AkitaError;
use akita_pcs::custom_source::CommitInnerPlan;
use akita_types::{AkitaExpandedSetup, RingVec};
use jolt_field::{Fp128x8i32, Zero};
use rayon::prelude::*;

use super::digit_windows::{flush_digit_accumulators, DigitWindows};
#[cfg(all(feature = "metal", target_os = "macos"))]
use super::metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
use super::metal::commit::MetalNttCommit;
use super::ntt_commit::{NttDispatch, PreparedNttCommit};
use super::source::TraceOneHotColumn;
use super::traversal::{
    flush_deferred_rank, flush_wide, row_is_committed, trace_block_task_schedule,
    validate_block_geometry, visit_segment_ring_range, visit_segment_ring_row_range,
    DeferredFp128Ring,
};
use super::{
    COMMIT_TASKS_PER_RAYON_WORKER, K256_ROW_BATCH, MAX_WIDE_ACCUMULATIONS, NO_SELECTED_ROW,
};
use crate::AkitaField;

pub(super) fn commit_columns<const D: usize>(
    expanded: &AkitaExpandedSetup<AkitaField>,
    source: &TraceOneHotColumn,
    plan: CommitInnerPlan,
) -> Result<Vec<RingVec<AkitaField>>, AkitaError> {
    let _span = tracing::info_span!(
        "TraceOneHotColumn::commit_inner",
        ring_dimension = D,
        one_hot_k = source.one_hot_k,
        rows = source.rows.num_rows(),
        columns = source.rows.num_columns(),
        n_a = plan.n_a,
        positions_per_block = plan.num_positions_per_block,
        inner_digits = plan.num_digits_inner,
    )
    .entered();
    let _prepare_span = tracing::info_span!("trace_onehot_commit_prepare").entered();
    let segment_rings = source.segment_ring_elems::<D>()?;
    let (_, num_blocks) = validate_block_geometry(
        segment_rings,
        source.num_columns,
        plan.num_positions_per_block,
    )?;
    if plan.num_live_blocks != num_blocks / source.num_columns {
        return Err(AkitaError::InvalidInput(
            "trace commitment live-block extent disagrees with its columns".into(),
        ));
    }
    let active_cols = plan
        .num_positions_per_block
        .checked_mul(plan.num_digits_inner)
        .ok_or_else(|| AkitaError::InvalidSetup("active A width overflow".to_string()))?;
    let a_view = expanded
        .shared_matrix()
        .ring_view::<D>(plan.n_a, active_cols)?;
    let a_rows = a_view.rows().collect::<Vec<_>>();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let verified_generation = source.verified_matrix_generation.filter(|_| {
        a_rows.first().is_some_and(|row| {
            row.as_ptr().cast::<AkitaField>() == expanded.shared_matrix().as_field_slice().as_ptr()
        })
    });
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if source.prepare_commit_matrix {
        if let Some(matrix_row) = a_rows
            .first()
            .and_then(|row| row.get(..plan.num_positions_per_block))
            .filter(|row| {
                verified_generation.is_some()
                    && metal::commit::enabled()
                    && PreparedNttCommit::<D>::is_metal_admitted(source, plan, &a_rows)
                    && !metal::commit_matrix::covers_for_generation::<D>(
                        row.len(),
                        verified_generation,
                    )
            })
        {
            let num_columns = source.rows.num_columns();
            let device = MetalNttCommit::prepare(matrix_row)
                .and_then(|dev| {
                    dev.reserve_lanes(num_columns)?;
                    Ok(dev)
                })
                .ok();
            metal::commit_matrix::store::<D>(matrix_row.len(), device, verified_generation);
        }
        return Err(AkitaError::InvalidInput(
            "a commitment-matrix preparation request computes no commitment".into(),
        ));
    }
    let max_per_ring = (D / source.one_hot_k).max(1);
    let prefix_rings = source.nonzero_ring_prefix::<D>()?;
    drop(_prepare_span);

    let coefficients = if segment_rings >= plan.num_positions_per_block {
        let blocks_per_column = segment_rings / plan.num_positions_per_block;
        debug_assert_eq!(
            blocks_per_column * plan.num_positions_per_block,
            segment_rings
        );
        let (partials, schedule, num_columns) = std::thread::scope(|scope| {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let metal_admitted = PreparedNttCommit::<D>::admits_metal(source, plan);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let (cached_host, device) = {
                let (cached_host, cached_device) = a_rows
                    .first()
                    .filter(|_| PreparedNttCommit::<D>::is_metal_admitted(source, plan, &a_rows))
                    .map_or((None, None), |_| {
                        metal::commit_matrix::lookup_for_generation::<D>(
                            plan.num_positions_per_block.min(prefix_rings),
                            verified_generation,
                        )
                    });
                let device = a_rows
                    .first()
                    .filter(|_| metal::commit::enabled() && metal_admitted)
                    .map(|row| {
                        let row = &row[..plan.num_positions_per_block.min(prefix_rings)];
                        scope.spawn(move || {
                            cached_device
                                .map_or_else(|| MetalNttCommit::prepare(row).map(Arc::new), Ok)
                        })
                    });
                (cached_host, device)
            };
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let _ = scope;
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let shared_metal_tasks = device.is_some();
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let shared_metal_tasks = false;
            const SHARED_TASK_POSITIONS: usize = 128;
            let tasks_per_worker = if shared_metal_tasks {
                64 * COMMIT_TASKS_PER_RAYON_WORKER
            } else {
                COMMIT_TASKS_PER_RAYON_WORKER
            };
            // Blocks wholly past the constant suffix hold no work.
            let mut schedule = trace_block_task_schedule::<D>(
                source.one_hot_k,
                plan.num_positions_per_block,
                prefix_rings.div_ceil(plan.num_positions_per_block),
                tasks_per_worker,
            );
            let num_columns = source.rows.num_columns();
            let dispatch = match (D, source.one_hot_k, plan.n_a) {
                (512, 16, 1) => NttDispatch::AnyEligible,
                // Only wide batches amortize preparation on the additional layouts.
                // Keep the one- and two-column schedules on digit windows.
                (256, 16, 1 | 2) | (512, 16, 2) if num_columns >= 32 => NttDispatch::Parallel {
                    full_blocks: prefix_rings / plan.num_positions_per_block,
                    parts: schedule.parts,
                },
                _ => NttDispatch::Disabled,
            };
            let ntt_alignment =
                PreparedNttCommit::<D>::admitted_max_ntt_positions(source, plan, &a_rows, dispatch);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let ntt_admitted = ntt_alignment.is_some();
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let a_rows_slice = a_rows.as_slice();
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let prepare_ntt = move || {
                let had_cached_host = cached_host.is_some();
                let ntt = PreparedNttCommit::new_with_cached(
                    source,
                    plan,
                    a_rows_slice,
                    dispatch,
                    cached_host,
                )?;
                if metal_admitted && !had_cached_host {
                    metal::commit_matrix::attach_host_for_generation::<D>(
                        ntt.active_coefficients().len(),
                        verified_generation,
                        ntt.matrix_arc(),
                    );
                }
                Some(ntt)
            };
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let prepare_ntt = || PreparedNttCommit::new(source, plan, &a_rows, dispatch);
            // Splitting inside a reconstruction batch repeats inverse transforms
            // and leaves each task with a separately reduced partial commitment.
            // Shared Metal tasks can split finer: `commit_tasks_shared`
            // accumulates consecutive claimed tasks of a block before
            // reconstructing.
            if let Some(max_ntt_positions) = ntt_alignment {
                schedule = schedule.with_ring_alignment(if shared_metal_tasks {
                    SHARED_TASK_POSITIONS
                } else {
                    max_ntt_positions
                });
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            struct CancelPrewire(Arc<(Mutex<bool>, Condvar)>);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            impl Drop for CancelPrewire {
                fn drop(&mut self) {
                    *self.0 .0.lock().unwrap_or_else(PoisonError::into_inner) = true;
                    self.0 .1.notify_all();
                }
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let _cancel_prewire = (device.is_some() && ntt_admitted && blocks_per_column >= 16)
                .then(|| {
                    let cancel = Arc::new((Mutex::new(false), Condvar::new()));
                    let worker = Arc::clone(&cancel);
                    let _ = scope.spawn(move || {
                        // Delay past the IOGPU buffer-unwire window (no Metal/IOGPU event signals unwire
                        // completion) so the touch wires outer-commitment buffers before the next stage.
                        let deadline = Instant::now() + Duration::from_millis(180);
                        let mut cancelled = worker.0.lock().unwrap_or_else(PoisonError::into_inner);
                        while !*cancelled {
                            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                                break;
                            };
                            cancelled = worker
                                .1
                                .wait_timeout(cancelled, rem)
                                .unwrap_or_else(PoisonError::into_inner)
                                .0;
                        }
                        if !*cancelled {
                            drop(cancelled);
                            crate::metal::matvec::prewire_d128_outer();
                        }
                    });
                    CancelPrewire(cancel)
                });
            let _accumulate_span = tracing::info_span!(
                "trace_onehot_commit_accumulate",
                num_blocks,
                blocks_per_column,
                task_parts = schedule.parts,
                tasks = blocks_per_column * schedule.parts,
                active_columns = num_columns,
                rows_per_ring = D / source.one_hot_k,
            )
            .entered();
            let num_tasks = blocks_per_column * schedule.parts;
            let host_task = |ntt_commit: &Option<PreparedNttCommit<'_, D>>, task: usize| {
                let trace_block = task / schedule.parts;
                let part = task % schedule.parts;
                let block_ring_start = trace_block * plan.num_positions_per_block;
                let (part_start, part_end) = schedule.part_range(part);
                let ring_start = block_ring_start + part_start;
                let ring_end = block_ring_start + part_end;
                if ring_start >= prefix_rings {
                    return Ok(None);
                }
                if let Some(ntt_commit) = ntt_commit {
                    return ntt_commit
                        .commit_part(
                            source,
                            block_ring_start,
                            ring_start..ring_end.min(prefix_rings),
                        )
                        .map(Some);
                }
                let mut reduced = vec![CyclotomicRing::zero(); num_columns * plan.n_a];
                let rank_tiled_k256 = matches!(D, 64 | 128 | 256)
                    && source.one_hot_k == 256
                    && plan.num_positions_per_block >= source.one_hot_k / D
                    && num_columns <= u32::BITS as usize;
                let mut wide = if rank_tiled_k256 || source.one_hot_k < D {
                    Vec::new()
                } else {
                    vec![WideCyclotomicRing::zero(); num_columns * plan.n_a]
                };
                let mut budget = 0usize;
                if source.one_hot_k < D {
                    let rows_per_ring = D / source.one_hot_k;
                    let mut windows = DigitWindows::<D>::new();
                    let mut accumulators = vec![[Fp128x8i32([0; 8]); D]; num_columns * plan.n_a];
                    let mut shifts = vec![0usize; rows_per_ring];
                    visit_segment_ring_row_range::<D>(
                        source,
                        ring_start,
                        ring_end,
                        |ring, selected_rows, committed_zero_masks| {
                            let position = ring - block_ring_start;
                            let a_col = position * plan.num_digits_inner;
                            for (a, a_row) in a_rows.iter().enumerate() {
                                windows.load(&a_row[a_col]);
                                for column in 0..num_columns {
                                    let mut len = 0;
                                    for (row_offset, (row_indices, &committed_zero_mask)) in
                                        selected_rows
                                            .chunks_exact(num_columns)
                                            .zip(committed_zero_masks)
                                            .enumerate()
                                    {
                                        let hot = row_indices[column];
                                        shifts[len] =
                                            row_offset * source.one_hot_k + usize::from(hot);
                                        len += usize::from(row_is_committed(
                                            hot,
                                            committed_zero_mask,
                                            column,
                                        ));
                                    }
                                    windows.accumulate(
                                        &mut accumulators[column * plan.n_a + a],
                                        &shifts[..len],
                                    );
                                }
                            }
                            budget += rows_per_ring;
                            if budget >= MAX_WIDE_ACCUMULATIONS {
                                flush_digit_accumulators(&mut accumulators, &mut reduced);
                                budget = 0;
                            }
                        },
                    )?;
                    flush_digit_accumulators(&mut accumulators, &mut reduced);
                    budget = 0;
                } else if rank_tiled_k256 {
                    // Stream one A rank at a time so its destination accumulators fit in cache.
                    let rings_per_row = source.one_hot_k / D;
                    debug_assert!(matches!(rings_per_row, 1 | 2 | 4));
                    debug_assert_eq!(ring_start % rings_per_row, 0);
                    debug_assert_eq!(ring_end % rings_per_row, 0);
                    let row_start = ring_start / rings_per_row;
                    let row_end = (ring_end / rings_per_row).min(source.rows.nonzero_prefix_len());
                    let mut selected_rows = vec![NO_SELECTED_ROW; num_columns];
                    let mut hot_values = vec![0u8; K256_ROW_BATCH * num_columns];
                    let mut ring_masks = vec![[0u32; 4]; K256_ROW_BATCH];
                    let mut rank_deferred = vec![DeferredFp128Ring::zero(); num_columns];
                    for tile_start in (row_start..row_end).step_by(K256_ROW_BATCH) {
                        let tile_len = (row_end - tile_start).min(K256_ROW_BATCH);
                        for row_offset in 0..tile_len {
                            let row = tile_start + row_offset;
                            source.rows.fill_row(row, &mut selected_rows);
                            let committed_zero_mask = source.rows.committed_digit_zero_mask(row);
                            let masks = &mut ring_masks[row_offset];
                            *masks = [0; 4];
                            for (column, &hot) in selected_rows.iter().enumerate() {
                                if !row_is_committed(hot, committed_zero_mask, column) {
                                    continue;
                                }
                                if usize::from(hot) >= source.one_hot_k {
                                    return Err(AkitaError::InvalidInput(format!(
                                        "trace one-hot row {hot} is outside K={}",
                                        source.one_hot_k
                                    )));
                                }
                                hot_values[row_offset * num_columns + column] = hot;
                                masks[usize::from(hot) / D] |= 1 << column;
                            }
                        }
                        for (a, a_row) in a_rows.iter().enumerate() {
                            for row_offset in 0..tile_len {
                                let trace_row = tile_start + row_offset;
                                for (ring_offset, &mask) in
                                    ring_masks[row_offset][..rings_per_row].iter().enumerate()
                                {
                                    if mask == 0 {
                                        continue;
                                    }
                                    let ring = trace_row * rings_per_row + ring_offset;
                                    let position = ring - block_ring_start;
                                    let a_col = position * plan.num_digits_inner;
                                    let mut remaining = mask;
                                    while remaining != 0 {
                                        let column = remaining.trailing_zeros() as usize;
                                        remaining &= remaining - 1;
                                        let hot =
                                            hot_values[row_offset * num_columns + column] as usize;
                                        rank_deferred[column]
                                            .shift_accumulate(&a_row[a_col], hot % D);
                                    }
                                }
                            }
                            flush_deferred_rank(&mut rank_deferred, &mut reduced, plan.n_a, a);
                        }
                    }
                } else {
                    visit_segment_ring_range::<D>(
                        source,
                        ring_start,
                        ring_end,
                        |ring, contributions| {
                            if contributions.is_empty() {
                                return;
                            }
                            let position = ring - block_ring_start;
                            let a_col = position * plan.num_digits_inner;
                            for (a, a_row) in a_rows.iter().enumerate() {
                                let a_wide = WideCyclotomicRing::from_ring(&a_row[a_col]);
                                for &(column, coefficient) in contributions {
                                    a_wide.shift_accumulate_into(
                                        &mut wide[column * plan.n_a + a],
                                        coefficient,
                                    );
                                }
                            }
                            budget += max_per_ring;
                            if budget >= MAX_WIDE_ACCUMULATIONS {
                                flush_wide(&mut wide, &mut reduced);
                                budget = 0;
                            }
                        },
                    )?;
                }
                if budget != 0 {
                    flush_wide(&mut wide, &mut reduced);
                }
                Ok::<_, AkitaError>(Some(reduced))
            };
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let partials = match device {
                Some(device) if ntt_admitted => metal::commit::commit_tasks_shared(
                    source,
                    device,
                    num_tasks,
                    schedule.parts,
                    |task| {
                        let block_ring_start =
                            (task / schedule.parts) * plan.num_positions_per_block;
                        let (part_start, part_end) = schedule.part_range(task % schedule.parts);
                        let ring_start = (block_ring_start + part_start).min(prefix_rings);
                        let ring_end = (block_ring_start + part_end).min(prefix_rings);
                        (block_ring_start, ring_start..ring_end)
                    },
                    prepare_ntt,
                )?,
                _ => {
                    let ntt_commit = prepare_ntt();
                    (0..num_tasks)
                        .into_par_iter()
                        .map(|task| host_task(&ntt_commit, task))
                        .collect::<Result<Vec<_>, _>>()?
                }
            };
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let partials = {
                let ntt_commit = prepare_ntt();
                (0..num_tasks)
                    .into_par_iter()
                    .map(|task| host_task(&ntt_commit, task))
                    .collect::<Result<Vec<_>, _>>()?
            };
            drop(_accumulate_span);
            Ok::<_, AkitaError>((partials, schedule, num_columns))
        })?;
        let _merge_span = tracing::info_span!(
            "trace_onehot_commit_merge_partials",
            num_blocks,
            blocks_per_column,
            task_parts = schedule.parts,
            active_columns = num_columns,
            n_a = plan.n_a,
        )
        .entered();
        merge_commit_partials::<D>(
            &partials,
            num_columns,
            blocks_per_column,
            schedule.parts,
            plan.n_a,
        )?
    } else {
        let _accumulate_span = tracing::info_span!(
            "trace_onehot_commit_accumulate_flat",
            num_blocks,
            segment_rings,
            n_a = plan.n_a,
        )
        .entered();
        let mut wide = vec![WideCyclotomicRing::zero(); num_blocks * plan.n_a];
        let mut reduced = vec![CyclotomicRing::zero(); num_blocks * plan.n_a];
        let mut budget = 0usize;
        visit_segment_ring_range::<D>(source, 0, segment_rings, |ring, contributions| {
            for &(column, coefficient) in contributions {
                let block = column;
                let position = ring;
                let a_col = position * plan.num_digits_inner;
                for (a, a_row) in a_rows.iter().enumerate() {
                    let a_wide = WideCyclotomicRing::from_ring(&a_row[a_col]);
                    a_wide.shift_accumulate_into(&mut wide[block * plan.n_a + a], coefficient);
                }
            }
            budget += contributions.len();
            if budget >= MAX_WIDE_ACCUMULATIONS {
                flush_wide(&mut wide, &mut reduced);
                budget = 0;
            }
        })?;
        if budget != 0 {
            flush_wide(&mut wide, &mut reduced);
        }
        let mut coefficients = (0..source.num_columns)
            .map(|_| Vec::with_capacity(plan.n_a * D))
            .collect::<Vec<_>>();
        for (index, ring) in reduced.into_iter().enumerate() {
            coefficients[index / plan.n_a].extend_from_slice(ring.coefficients());
        }
        coefficients
    };

    coefficients
        .into_iter()
        .map(|coefficients| RingVec::from_coeffs_with_ring_dim(coefficients, D))
        .collect()
}

pub(super) fn merge_commit_partials<const D: usize>(
    partials: &[Option<Vec<CyclotomicRing<AkitaField, D>>>],
    num_columns: usize,
    blocks_per_column: usize,
    task_parts: usize,
    n_a: usize,
) -> Result<Vec<Vec<AkitaField>>, AkitaError> {
    let block_width = n_a * D;
    let live: Vec<(usize, &[CyclotomicRing<AkitaField, D>])> = partials
        .iter()
        .enumerate()
        .filter_map(|(task, rows)| Some((task / task_parts, rows.as_deref()?)))
        .collect();
    let merge_column = |column: usize| {
        let mut coefficients = vec![AkitaField::zero(); blocks_per_column * block_width];
        let mut initialized = vec![false; blocks_per_column];
        for &(trace_block, block_rows) in &live {
            let dst = &mut coefficients[trace_block * block_width..][..block_width];
            let col_rings = &block_rows[column * n_a..][..n_a];
            if !initialized[trace_block] {
                initialized[trace_block] = true;
                for (ring, dst_ring) in col_rings.iter().zip(dst.as_chunks_mut::<D>().0) {
                    dst_ring.copy_from_slice(ring.coefficients());
                }
            } else {
                for (ring, dst_ring) in col_rings.iter().zip(dst.as_chunks_mut::<D>().0) {
                    for (d, s) in dst_ring.iter_mut().zip(ring.coefficients()) {
                        *d += *s;
                    }
                }
            }
        }
        coefficients
    };
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let merged = (0..num_columns).into_par_iter().map(merge_column).collect();
    // Dedicated threads avoid waiting behind later stages' head starts on the Rayon pool.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let merged = {
        let next_column = AtomicUsize::new(0);
        let merge_claimed = || {
            let mut local = Vec::new();
            loop {
                let column = next_column.fetch_add(1, Ordering::Relaxed);
                if column >= num_columns {
                    break;
                }
                local.push((column, merge_column(column)));
            }
            local
        };
        std::thread::scope(|scope| {
            let mut threads = Vec::new();
            let mut chunks = Vec::new();
            for _ in 0..8usize.min(num_columns).max(1) {
                let Ok(thread) = Builder::new().spawn_scoped(scope, || {
                    metal::commit::raise_lane_priority();
                    merge_claimed()
                }) else {
                    chunks.push(merge_claimed());
                    break;
                };
                threads.push(thread);
            }
            for thread in threads {
                chunks.push(thread.join().map_err(|_| {
                    AkitaError::Internal("a commitment merge thread panicked".into())
                })?);
            }
            let mut slots: Vec<Option<Vec<AkitaField>>> = vec![None; num_columns];
            for (column, coeffs) in chunks.into_iter().flatten() {
                slots[column] = Some(coeffs);
            }
            slots
                .into_iter()
                .map(|s| {
                    s.ok_or_else(|| AkitaError::Internal("commitment merge missed a column".into()))
                })
                .collect::<Result<Vec<_>, _>>()
        })?
    };
    Ok(merged)
}
