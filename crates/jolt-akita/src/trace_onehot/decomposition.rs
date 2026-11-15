use std::env::VarError;
use std::ops::Range;

use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use akita_pcs::custom_source::{fill_rotated_challenge, DecomposeFoldWitness};
use rayon::prelude::*;
use tracing::field::Empty;

use super::source::TraceOneHotColumn;
use super::traversal::{
    row_is_committed, validate_block_geometry, visit_segment_ring_range,
    visit_segment_ring_row_range,
};
use super::{
    DECOMPOSE_POSITION_WORKING_SET_TARGET, ROTATED_CHALLENGE_TABLE_BUDGET, TASKS_PER_RAYON_WORKER,
};

/// Coefficients one worker adds when a host partial fold joins a device's.
const HOST_FOLD_SUM_TILE: usize = 1 << 16;

/// Geometry and challenges already validated by the native trace fold owner.
/// Chunk ranges partition the blocks of each column, independently of the
/// claim-major challenge layout.
#[derive(Clone, Copy, Debug)]
pub struct TraceOneHotFoldPlan<'a> {
    ring_dimension: usize,
    num_positions: usize,
    segment_rings: usize,
    blocks_per_column: usize,
    device_blocks: usize,
    challenges: &'a [SparseChallenge],
    chunk_ranges: &'a [Range<usize>],
}

impl<'a> TraceOneHotFoldPlan<'a> {
    pub fn ring_dimension(self) -> usize {
        self.ring_dimension
    }

    pub fn num_positions(self) -> usize {
        self.num_positions
    }

    pub fn segment_rings(self) -> usize {
        self.segment_rings
    }

    pub fn blocks_per_column(self) -> usize {
        self.blocks_per_column
    }

    /// The blocks of every column, from the first, that this fold covers.
    /// The caller folds the blocks the kernel named through
    /// [`TraceOneHotComputeKernel::host_fold_blocks`] itself.
    pub fn device_blocks(self) -> usize {
        self.device_blocks
    }

    pub fn challenges(self) -> &'a [SparseChallenge] {
        self.challenges
    }

    pub fn chunk_ranges(self) -> &'a [Range<usize>] {
        self.chunk_ranges
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecomposeRotationMode {
    Auto,
    Compact,
    Dense,
    Sparse,
}

impl DecomposeRotationMode {
    pub(super) fn from_env() -> Result<Self, AkitaError> {
        match std::env::var("JOLT_AKITA_DECOMPOSE_MODE").as_deref() {
            Ok("compact") => Ok(Self::Compact),
            Ok("dense") => Ok(Self::Dense),
            Ok("sparse") => Ok(Self::Sparse),
            Ok("auto") | Err(VarError::NotPresent) => Ok(Self::Auto),
            Ok(value) => Err(AkitaError::InvalidInput(format!(
                "JOLT_AKITA_DECOMPOSE_MODE must be auto, compact, dense, or sparse; got {value:?}"
            ))),
            Err(error) => Err(AkitaError::InvalidInput(format!(
                "failed to read JOLT_AKITA_DECOMPOSE_MODE: {error}"
            ))),
        }
    }
}

struct PreparedSparseClass {
    coefficient: i32,
    positions: Vec<u16>,
    wrap_cuts: Vec<u16>,
}

pub(super) struct PreparedSparseChallenge {
    classes: Vec<PreparedSparseClass>,
    byte: Option<Box<PreparedByteChallenge>>,
}

struct PreparedByteChallenge {
    doubled: [i8; 1024],
    num_positions: usize,
}

#[inline(always)]
fn add_scaled_byte_windows<const SCALE: i8>(
    partial: &mut [i8; 512],
    input: &[i8; 1024],
    positions: &[u16],
) {
    for &position in positions {
        let window = &input[512 - usize::from(position)..][..512];
        for (dst, &value) in partial.iter_mut().zip(window) {
            *dst += value * SCALE;
        }
    }
}

impl PreparedSparseChallenge {
    fn new<const D: usize>(challenge: &SparseChallenge) -> Result<Self, AkitaError> {
        if D > usize::from(u16::MAX) + 1 {
            return Err(AkitaError::InvalidInput(format!(
                "prepared sparse rotations require D <= {}; got {D}",
                usize::from(u16::MAX) + 1
            )));
        }
        let mut grouped = Vec::<(i8, Vec<u16>)>::new();
        for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
            let position = u16::try_from(position).map_err(|_| {
                AkitaError::InvalidInput(format!(
                    "sparse challenge position {position} does not fit u16"
                ))
            })?;
            if let Some((_, positions)) = grouped
                .iter_mut()
                .find(|(existing, _)| *existing == coefficient)
            {
                positions.push(position);
            } else {
                grouped.push((coefficient, vec![position]));
            }
        }
        grouped.sort_unstable_by_key(|(coefficient, _)| *coefficient);
        let classes = grouped
            .into_iter()
            .map(|(coefficient, mut positions)| {
                positions.sort_unstable();
                let wrap_cuts = (0..D)
                    .map(|shift| {
                        positions.partition_point(|&position| usize::from(position) < D - shift)
                            as u16
                    })
                    .collect();
                PreparedSparseClass {
                    coefficient: i32::from(coefficient),
                    positions,
                    wrap_cuts,
                }
            })
            .collect();
        let byte = if D == 512
            && challenge.positions.len() >= 16
            && challenge
                .coeffs
                .iter()
                .all(|&coefficient| matches!(coefficient, -2 | -1 | 1 | 2))
            && challenge
                .coeffs
                .iter()
                .map(|coefficient| usize::from(coefficient.unsigned_abs()))
                .sum::<usize>()
                <= 127
        {
            let mut byte = Box::new(PreparedByteChallenge {
                doubled: [0; 1024],
                num_positions: challenge.positions.len(),
            });
            for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                byte.doubled[position as usize] = -coefficient;
                byte.doubled[D + position as usize] = coefficient;
            }
            Some(byte)
        } else {
            None
        };
        Ok(Self { classes, byte })
    }

    #[inline(always)]
    fn try_add_byte_rows<const D: usize>(
        &self,
        dst: &mut [i32; D],
        coefficients: &[usize],
    ) -> bool {
        if D != 512 || coefficients.len() < 4 {
            return false;
        }
        let Some(byte) = &self.byte else {
            return false;
        };
        // Choose the convolution direction with fewer rotations. The row
        // visitor enforces `hot < K`, so input shifts are distinct, and
        // `SparseChallenge::validate` makes challenge positions distinct. Each
        // output is then a signed subset sum of challenge coefficients, so the
        // challenge's L1 bound keeps every byte partial in [-127, 127]. The
        // forward direction needs distinct shifts for this; the reverse
        // direction is bounded by L1 alone.
        let mut partial = [0i8; 512];
        if coefficients.len() <= byte.num_positions {
            for &coefficient in coefficients {
                let window = &byte.doubled[D - coefficient..][..D];
                for (dst, &value) in partial.iter_mut().zip(window) {
                    *dst += value;
                }
            }
        } else {
            let mut input = [0i8; 1024];
            for &coefficient in coefficients {
                input[coefficient] = -1;
                input[D + coefficient] = 1;
            }
            for class in &self.classes {
                let positions = class.positions.as_slice();
                match class.coefficient {
                    2 => add_scaled_byte_windows::<2>(&mut partial, &input, positions),
                    1 => add_scaled_byte_windows::<1>(&mut partial, &input, positions),
                    -1 => add_scaled_byte_windows::<-1>(&mut partial, &input, positions),
                    -2 => add_scaled_byte_windows::<-2>(&mut partial, &input, positions),
                    _ => {
                        unreachable!("byte challenges admit only coefficients in {{-2, -1, 1, 2}}")
                    }
                }
            }
        }
        for (dst, value) in dst.iter_mut().zip(partial) {
            *dst += i32::from(value);
        }
        true
    }
}

pub(super) enum PreparedRotations<const D: usize> {
    Compact(Vec<[i8; D]>),
    Dense(Vec<[i16; D]>),
    Sparse(Vec<PreparedSparseChallenge>),
}

impl<const D: usize> PreparedRotations<D> {
    fn is_dense(&self) -> bool {
        matches!(self, Self::Dense(_))
    }
}

fn active_challenge_index(
    prepared_block: usize,
    blocks_per_column: Option<usize>,
    num_columns: usize,
) -> usize {
    blocks_per_column.map_or(prepared_block, |blocks_per_column| {
        let trace_block = prepared_block / num_columns;
        let column = prepared_block % num_columns;
        column * blocks_per_column + trace_block
    })
}

pub(super) fn prepare_rotations<const D: usize>(
    challenges: &[SparseChallenge],
    blocks_per_column: Option<usize>,
    num_columns: usize,
    mode: DecomposeRotationMode,
) -> Result<PreparedRotations<D>, AkitaError> {
    let prepared_blocks = blocks_per_column.map_or(challenges.len(), |blocks_per_column| {
        blocks_per_column * num_columns
    });
    let dense_bytes = prepared_blocks
        .checked_mul(D)
        .and_then(|rows| rows.checked_mul(std::mem::size_of::<[i16; D]>()))
        .ok_or_else(|| {
            AkitaError::InvalidInput("dense rotation table size overflow".to_string())
        })?;
    if mode == DecomposeRotationMode::Compact || (mode == DecomposeRotationMode::Auto && D == 128) {
        let compact = (0..prepared_blocks)
            .into_par_iter()
            .map(|prepared_block| {
                let challenge = &challenges
                    [active_challenge_index(prepared_block, blocks_per_column, num_columns)];
                let mut dense = [0i8; D];
                for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                    dense[position as usize] = coefficient;
                }
                dense
            })
            .collect();
        return Ok(PreparedRotations::Compact(compact));
    }
    let use_dense = match mode {
        DecomposeRotationMode::Auto => D == 64 && dense_bytes <= ROTATED_CHALLENGE_TABLE_BUDGET,
        DecomposeRotationMode::Compact => unreachable!("compact rotations returned above"),
        DecomposeRotationMode::Dense => {
            if dense_bytes > ROTATED_CHALLENGE_TABLE_BUDGET {
                return Err(AkitaError::InvalidInput(format!(
                    "forced dense decompose rotation table requires {dense_bytes} bytes, exceeding \
                     the {ROTATED_CHALLENGE_TABLE_BUDGET}-byte budget"
                )));
            }
            true
        }
        DecomposeRotationMode::Sparse => false,
    };
    if use_dense {
        let mut rotated = vec![[0i16; D]; prepared_blocks * D];
        rotated
            .par_chunks_mut(D)
            .enumerate()
            .for_each(|(prepared_block, table)| {
                let challenge = &challenges
                    [active_challenge_index(prepared_block, blocks_per_column, num_columns)];
                fill_rotated_challenge(table, challenge);
            });
        Ok(PreparedRotations::Dense(rotated))
    } else {
        let prepared = (0..prepared_blocks)
            .into_par_iter()
            .map(|prepared_block| {
                PreparedSparseChallenge::new::<D>(
                    &challenges
                        [active_challenge_index(prepared_block, blocks_per_column, num_columns)],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PreparedRotations::Sparse(prepared))
    }
}

#[inline(always)]
fn add_rotated_sparse<const D: usize>(
    dst: &mut [i32; D],
    challenge: &PreparedSparseChallenge,
    shift: usize,
) {
    for class in &challenge.classes {
        let cut = usize::from(class.wrap_cuts[shift]);
        let coefficient = class.coefficient;
        for &position in &class.positions[..cut] {
            dst[usize::from(position) + shift] += coefficient;
        }
        for &position in &class.positions[cut..] {
            dst[usize::from(position) + shift - D] -= coefficient;
        }
    }
}

#[inline(always)]
fn add_rotated_dense<const D: usize>(dst: &mut [i32; D], rotated: &[i16; D]) {
    for (dst, &value) in dst.iter_mut().zip(rotated) {
        *dst += i32::from(value);
    }
}

#[inline(always)]
fn add_rotated_compact<const D: usize>(dst: &mut [i32; D], dense: &[i8; D], shift: usize) {
    let split = D - shift;
    for (dst, &value) in dst[shift..].iter_mut().zip(&dense[..split]) {
        *dst += i32::from(value);
    }
    for (dst, &value) in dst[..shift].iter_mut().zip(&dense[split..]) {
        *dst -= i32::from(value);
    }
}

#[inline(always)]
fn add_rotated_dense_tables<const D: usize, const N: usize>(
    dst: &mut [i32; D],
    tables: [&[i16; D]; N],
) {
    for coefficient in 0..D {
        let mut sum = 0i32;
        for table in tables {
            sum += i32::from(table[coefficient]);
        }
        dst[coefficient] += sum;
    }
}

#[inline(always)]
fn add_rotated<const D: usize>(
    dst: &mut [i32; D],
    rotations: &PreparedRotations<D>,
    prepared_block: usize,
    coefficient: usize,
) {
    match rotations {
        PreparedRotations::Compact(challenges) => {
            add_rotated_compact(dst, &challenges[prepared_block], coefficient);
        }
        PreparedRotations::Dense(rotated) => {
            add_rotated_dense(dst, &rotated[prepared_block * D + coefficient]);
        }
        PreparedRotations::Sparse(challenges) => {
            add_rotated_sparse(dst, &challenges[prepared_block], coefficient);
        }
    }
}

#[inline(always)]
fn add_rotated_dense_rows<const D: usize>(
    dst: &mut [i32; D],
    rotated: &[[i16; D]],
    prepared_block: usize,
    coefficients: &[usize],
) {
    let table = |coefficient| &rotated[prepared_block * D + coefficient];
    let mut remaining = coefficients;
    while remaining.len() >= 8 {
        add_rotated_dense_tables(
            dst,
            [
                table(remaining[0]),
                table(remaining[1]),
                table(remaining[2]),
                table(remaining[3]),
                table(remaining[4]),
                table(remaining[5]),
                table(remaining[6]),
                table(remaining[7]),
            ],
        );
        remaining = &remaining[8..];
    }
    match remaining {
        [] => {}
        [c0] => add_rotated_dense(dst, table(*c0)),
        [c0, c1] => add_rotated_dense_tables(dst, [table(*c0), table(*c1)]),
        [c0, c1, c2] => {
            add_rotated_dense_tables(dst, [table(*c0), table(*c1), table(*c2)]);
        }
        [c0, c1, c2, c3] => {
            add_rotated_dense_tables(dst, [table(*c0), table(*c1), table(*c2), table(*c3)]);
        }
        [c0, c1, c2, c3, c4] => add_rotated_dense_tables(
            dst,
            [table(*c0), table(*c1), table(*c2), table(*c3), table(*c4)],
        ),
        [c0, c1, c2, c3, c4, c5] => add_rotated_dense_tables(
            dst,
            [
                table(*c0),
                table(*c1),
                table(*c2),
                table(*c3),
                table(*c4),
                table(*c5),
            ],
        ),
        [c0, c1, c2, c3, c4, c5, c6] => add_rotated_dense_tables(
            dst,
            [
                table(*c0),
                table(*c1),
                table(*c2),
                table(*c3),
                table(*c4),
                table(*c5),
                table(*c6),
            ],
        ),
        _ => unreachable!("eight-entry batches leave at most seven contributions"),
    }
}

#[inline(always)]
fn add_rotated_dense_contributions<const D: usize>(
    dst: &mut [i32; D],
    rotated: &[[i16; D]],
    contributions: &[(usize, usize)],
    table_index: impl Fn(usize, usize) -> usize + Copy,
) {
    let table =
        |&(column, coefficient): &(usize, usize)| &rotated[table_index(column, coefficient)];
    let mut remaining = contributions;
    while remaining.len() >= 8 {
        add_rotated_dense_tables(
            dst,
            [
                table(&remaining[0]),
                table(&remaining[1]),
                table(&remaining[2]),
                table(&remaining[3]),
                table(&remaining[4]),
                table(&remaining[5]),
                table(&remaining[6]),
                table(&remaining[7]),
            ],
        );
        remaining = &remaining[8..];
    }
    match remaining {
        [] => {}
        [entry0] => add_rotated_dense(dst, table(entry0)),
        [entry0, entry1] => {
            add_rotated_dense_tables(dst, [table(entry0), table(entry1)]);
        }
        [entry0, entry1, entry2] => {
            add_rotated_dense_tables(dst, [table(entry0), table(entry1), table(entry2)]);
        }
        [entry0, entry1, entry2, entry3] => add_rotated_dense_tables(
            dst,
            [table(entry0), table(entry1), table(entry2), table(entry3)],
        ),
        [entry0, entry1, entry2, entry3, entry4] => add_rotated_dense_tables(
            dst,
            [
                table(entry0),
                table(entry1),
                table(entry2),
                table(entry3),
                table(entry4),
            ],
        ),
        [entry0, entry1, entry2, entry3, entry4, entry5] => add_rotated_dense_tables(
            dst,
            [
                table(entry0),
                table(entry1),
                table(entry2),
                table(entry3),
                table(entry4),
                table(entry5),
            ],
        ),
        [entry0, entry1, entry2, entry3, entry4, entry5, entry6] => {
            add_rotated_dense_tables(
                dst,
                [
                    table(entry0),
                    table(entry1),
                    table(entry2),
                    table(entry3),
                    table(entry4),
                    table(entry5),
                    table(entry6),
                ],
            );
        }
        _ => unreachable!("eight-entry batches leave at most seven contributions"),
    }
}

#[inline(always)]
fn add_rotated_dense_chunked_contributions<const D: usize>(
    dst: &mut [[i32; D]],
    rotated: &[[i16; D]],
    contributions: &[(usize, usize)],
    chunk: usize,
    table_index: impl Fn(usize, usize) -> usize + Copy,
) {
    add_rotated_dense_contributions(&mut dst[chunk], rotated, contributions, table_index);
}

#[inline(always)]
fn add_rotated_rows<const D: usize>(
    dst: &mut [i32; D],
    rotations: &PreparedRotations<D>,
    prepared_block: usize,
    coefficients: &[usize],
) {
    match rotations {
        PreparedRotations::Compact(challenges) => {
            let challenge = &challenges[prepared_block];
            for &coefficient in coefficients {
                add_rotated_compact(dst, challenge, coefficient);
            }
        }
        PreparedRotations::Dense(rotated) => {
            add_rotated_dense_rows(dst, rotated, prepared_block, coefficients);
        }
        PreparedRotations::Sparse(challenges) => {
            let challenge = &challenges[prepared_block];
            if !challenge.try_add_byte_rows(dst, coefficients) {
                for &coefficient in coefficients {
                    add_rotated_sparse(dst, challenge, coefficient);
                }
            }
        }
    }
}

fn fill_compact_rotation_table<const D: usize>(table: &mut [[i16; D]], dense: &[i8; D]) {
    debug_assert_eq!(table.len(), D);
    for (shift, row) in table.iter_mut().enumerate() {
        let split = D - shift;
        for (dst, &value) in row[shift..].iter_mut().zip(&dense[..split]) {
            *dst = i16::from(value);
        }
        for (dst, &value) in row[..shift].iter_mut().zip(&dense[split..]) {
            *dst = -i16::from(value);
        }
    }
}

pub(super) fn decompose_fold_columns_with_mode<const D: usize>(
    source: &TraceOneHotColumn,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions: usize,
    num_digits: usize,
    rotation_mode: DecomposeRotationMode,
) -> Result<Vec<DecomposeFoldWitness>, AkitaError> {
    let num_chunks = chunk_ranges.len();
    let _span = tracing::info_span!(
        "TraceOneHotColumn::decompose_fold_batch",
        ring_dimension = D,
        compute_kernel = source.compute_kernel.is_some(),
        rows = source.rows.num_rows(),
        columns = source.rows.num_columns(),
        num_chunks,
        num_positions,
        num_digits,
    )
    .entered();
    if num_digits == 0 {
        return Err(AkitaError::InvalidInput(
            "trace one-hot decompose fold requires at least one digit".to_string(),
        ));
    }
    let segment_rings = source.segment_ring_elems::<D>()?;
    let (_, num_blocks) =
        validate_block_geometry(segment_rings, source.num_columns, num_positions)?;
    if challenges.len() != num_blocks {
        return Err(AkitaError::InvalidSize {
            expected: num_blocks,
            actual: challenges.len(),
        });
    }
    for challenge in challenges {
        challenge.validate::<D>()?;
    }
    let blocks_per_poly = num_blocks / source.num_columns;
    let expected_ranges = akita_params::dyadic_block_ranges(blocks_per_poly, num_chunks)?;
    if chunk_ranges != expected_ranges {
        return Err(AkitaError::InvalidInput(
            "noncanonical fold chunk ranges".into(),
        ));
    }
    let mut block_chunks = vec![0usize; blocks_per_poly];
    for (chunk, range) in chunk_ranges.iter().enumerate() {
        for block_chunk in &mut block_chunks[range.clone()] {
            *block_chunk = chunk;
        }
    }
    if let Some(kernel) = &source.compute_kernel {
        let plan = TraceOneHotFoldPlan {
            ring_dimension: D,
            num_positions,
            segment_rings,
            blocks_per_column: blocks_per_poly,
            device_blocks: blocks_per_poly,
            challenges,
            chunk_ranges,
        };
        // The host is idle while a device folds, so the kernel may leave it
        // some blocks of every column; the two partial folds are added.
        let host_blocks =
            Some(kernel.host_fold_blocks(source.rows.as_ref(), source.one_hot_k, plan)).filter(
                |blocks| {
                    segment_rings >= num_positions
                        && blocks.start < blocks.end
                        && blocks.end <= blocks_per_poly
                },
            );
        let device_blocks = host_blocks
            .as_ref()
            .map_or(blocks_per_poly, |blocks| blocks.start);
        let (device, host) = rayon::join(
            || {
                kernel.decompose_fold(
                    source.rows.as_ref(),
                    source.one_hot_k,
                    TraceOneHotFoldPlan {
                        device_blocks,
                        ..plan
                    },
                )
            },
            || {
                host_blocks
                    .map(|blocks| {
                        fold_blocks::<D>(
                            source,
                            challenges,
                            &block_chunks,
                            blocks,
                            num_positions,
                            num_chunks,
                            rotation_mode,
                        )
                    })
                    .transpose()
            },
        );
        // A kernel that declines leaves every block to the fold below.
        if let Some(mut compressed) = device? {
            if let Some(host) = host? {
                let host = host.as_flattened();
                if host.len() != compressed.len() {
                    return Err(AkitaError::InvalidSize {
                        expected: host.len(),
                        actual: compressed.len(),
                    });
                }
                compressed
                    .par_chunks_mut(HOST_FOLD_SUM_TILE)
                    .zip(host.par_chunks(HOST_FOLD_SUM_TILE))
                    .for_each(|(total, part)| {
                        for (total, part) in total.iter_mut().zip(part) {
                            *total += *part;
                        }
                    });
            }
            return finish_decompose_fold::<D>(compressed, num_positions, num_chunks, num_digits);
        }
    }
    let compressed = if segment_rings >= num_positions {
        fold_blocks::<D>(
            source,
            challenges,
            &block_chunks,
            0..blocks_per_poly,
            num_positions,
            num_chunks,
            rotation_mode,
        )?
    } else {
        let rotation_blocks = challenges.len();
        let rotation_table_bytes = rotation_blocks
            .saturating_mul(D)
            .saturating_mul(std::mem::size_of::<[i16; D]>());
        let rotation_span = tracing::info_span!(
            "trace_onehot_decompose_prepare_rotations",
            challenge_blocks = challenges.len(),
            rotation_table_bytes,
            table_budget_bytes = ROTATED_CHALLENGE_TABLE_BUDGET,
            requested_mode = ?rotation_mode,
            dense = Empty,
        );
        let rotation_guard = rotation_span.enter();
        let rotations =
            prepare_rotations::<D>(challenges, None, source.rows.num_columns(), rotation_mode);
        let rotations = rotations?;
        let _ = rotation_span.record("dense", rotations.is_dense());
        drop(rotation_guard);
        let _compress_span = tracing::info_span!(
            "trace_onehot_decompose_accumulate",
            mode = "flat",
            num_blocks,
            segment_rings,
            dense_rotations = rotations.is_dense(),
        )
        .entered();
        let compressed_len = num_positions.checked_mul(num_chunks).ok_or_else(|| {
            AkitaError::InvalidInput("chunked decompose fold size overflow".to_string())
        })?;
        let mut compressed = vec![[0i32; D]; compressed_len];
        visit_segment_ring_range::<D>(source, 0, segment_rings, |ring, contributions| {
            for &(column, coefficient) in contributions {
                let block = column;
                let chunk = block_chunks[0];
                add_rotated(
                    &mut compressed[ring * num_chunks + chunk],
                    &rotations,
                    block,
                    coefficient,
                );
            }
        })?;
        compressed
    };
    finish_decompose_fold::<D>(
        compressed.into_flattened(),
        num_positions,
        num_chunks,
        num_digits,
    )
}

/// Folds blocks `blocks` of every column into position/chunk rows; the
/// other blocks contribute nothing. The trace segment holds whole blocks.
pub(super) fn fold_blocks<const D: usize>(
    source: &TraceOneHotColumn,
    challenges: &[SparseChallenge],
    block_chunks: &[usize],
    blocks: Range<usize>,
    num_positions: usize,
    num_chunks: usize,
    rotation_mode: DecomposeRotationMode,
) -> Result<Vec<[i32; D]>, AkitaError> {
    let blocks_per_column = block_chunks.len();
    let rotation_blocks = blocks_per_column * source.rows.num_columns();
    let rotation_table_bytes = rotation_blocks
        .saturating_mul(D)
        .saturating_mul(std::mem::size_of::<[i16; D]>());
    let rotation_span = tracing::info_span!(
        "trace_onehot_decompose_prepare_rotations",
        challenge_blocks = challenges.len(),
        rotation_table_bytes,
        table_budget_bytes = ROTATED_CHALLENGE_TABLE_BUDGET,
        requested_mode = ?rotation_mode,
        dense = Empty,
    );
    let rotation_guard = rotation_span.enter();
    let rotations = prepare_rotations::<D>(
        challenges,
        Some(blocks_per_column),
        source.rows.num_columns(),
        rotation_mode,
    );
    let rotations = rotations?;
    let _ = rotation_span.record("dense", rotations.is_dense());
    drop(rotation_guard);
    let row_alignment = (source.one_hot_k / D).max(1);
    let target_tasks = rayon::current_num_threads()
        .saturating_mul(TASKS_PER_RAYON_WORKER)
        .min(num_positions)
        .max(1);
    let thread_balanced_chunk = num_positions
        .div_ceil(target_tasks)
        .next_multiple_of(row_alignment);
    let bytes_per_position = std::mem::size_of::<[i32; D]>().saturating_mul(num_chunks);
    let cache_sized_chunk = (DECOMPOSE_POSITION_WORKING_SET_TARGET / bytes_per_position)
        .max(row_alignment)
        .next_multiple_of(row_alignment);
    let position_chunk = thread_balanced_chunk
        .min(cache_sized_chunk)
        .min(num_positions);
    let position_tasks = num_positions.div_ceil(position_chunk);
    let use_local_dense_rotations =
        D == 128 && source.one_hot_k == 256 && matches!(&rotations, PreparedRotations::Compact(_));
    let local_rotation_rows = if use_local_dense_rotations {
        source.rows.num_columns().checked_mul(D).ok_or_else(|| {
            AkitaError::InvalidInput("local decompose rotation table size overflow".to_string())
        })?
    } else {
        0
    };
    let local_rotation_bytes = local_rotation_rows * std::mem::size_of::<[i16; D]>();
    let _compress_span = tracing::info_span!(
        "trace_onehot_decompose_accumulate",
        mode = "position_parallel",
        blocks = ?blocks,
        blocks_per_column,
        position_tasks,
        position_chunk,
        position_working_set_bytes = position_chunk * bytes_per_position,
        dense_rotations = rotations.is_dense(),
        local_dense_rotations = use_local_dense_rotations,
        local_rotation_bytes,
    )
    .entered();
    let compressed_len = num_positions.checked_mul(num_chunks).ok_or_else(|| {
        AkitaError::InvalidInput("chunked decompose fold size overflow".to_string())
    })?;
    let mut compressed = vec![[0i32; D]; compressed_len];
    compressed
        .par_chunks_mut(position_chunk * num_chunks)
        .enumerate()
        .try_for_each(|(position_task, compressed)| {
            let position_start = position_task * position_chunk;
            let positions = compressed.len() / num_chunks;
            let position_end = position_start + positions;
            let mut local_rotations =
                use_local_dense_rotations.then(|| vec![[0i16; D]; local_rotation_rows]);
            for trace_block in blocks.clone() {
                let chunk = block_chunks[trace_block];
                if let Some(local_rotations) = local_rotations.as_mut() {
                    let PreparedRotations::Compact(challenges) = &rotations else {
                        unreachable!("local dense rotations require compact challenges");
                    };
                    for column in 0..source.rows.num_columns() {
                        let prepared_block = trace_block * source.rows.num_columns() + column;
                        fill_compact_rotation_table(
                            &mut local_rotations[column * D..][..D],
                            &challenges[prepared_block],
                        );
                    }
                }
                let ring_start = trace_block * num_positions + position_start;
                let ring_end = trace_block * num_positions + position_end;
                if source.one_hot_k < D {
                    let num_columns = source.rows.num_columns();
                    let rows_per_ring = D / source.one_hot_k;
                    let mut coefficients = vec![0usize; rows_per_ring];
                    visit_segment_ring_row_range::<D>(
                        source,
                        ring_start,
                        ring_end,
                        |ring, selected_rows, committed_zero_masks| {
                            let position = ring - trace_block * num_positions;
                            if rows_per_ring <= 4 {
                                for column in 0..num_columns {
                                    let dst = &mut compressed
                                        [(position - position_start) * num_chunks + chunk];
                                    let mut fixed_coefficients = [0usize; 4];
                                    let mut count = 0;
                                    for (row_offset, (row_indices, &committed_zero_mask)) in
                                        selected_rows
                                            .chunks_exact(num_columns)
                                            .zip(committed_zero_masks)
                                            .enumerate()
                                    {
                                        let hot = row_indices[column];
                                        if row_is_committed(hot, committed_zero_mask, column) {
                                            fixed_coefficients[count] =
                                                row_offset * source.one_hot_k + usize::from(hot);
                                            count += 1;
                                        }
                                    }
                                    let prepared_block = trace_block * num_columns + column;
                                    add_rotated_rows(
                                        dst,
                                        &rotations,
                                        prepared_block,
                                        &fixed_coefficients[..count],
                                    );
                                }
                            } else {
                                for column in 0..num_columns {
                                    let dst = &mut compressed
                                        [(position - position_start) * num_chunks + chunk];
                                    let mut count = 0;
                                    for (row_offset, (row_indices, &committed_zero_mask)) in
                                        selected_rows
                                            .chunks_exact(num_columns)
                                            .zip(committed_zero_masks)
                                            .enumerate()
                                    {
                                        let hot = row_indices[column];
                                        // At most row_offset entries precede this row,
                                        // so the speculative store stays inside the buffer.
                                        coefficients[count] =
                                            row_offset * source.one_hot_k + usize::from(hot);
                                        count += usize::from(row_is_committed(
                                            hot,
                                            committed_zero_mask,
                                            column,
                                        ));
                                    }
                                    let prepared_block = trace_block * num_columns + column;
                                    add_rotated_rows(
                                        dst,
                                        &rotations,
                                        prepared_block,
                                        &coefficients[..count],
                                    );
                                }
                            }
                        },
                    )?;
                } else if let Some(local_rotations) = local_rotations.as_ref() {
                    visit_segment_ring_range::<D>(
                        source,
                        ring_start,
                        ring_end,
                        |ring, contributions| {
                            let position = ring - trace_block * num_positions;
                            let dst_start = (position - position_start) * num_chunks;
                            add_rotated_dense_chunked_contributions(
                                &mut compressed[dst_start..][..num_chunks],
                                local_rotations,
                                contributions,
                                chunk,
                                |column, coefficient| column * D + coefficient,
                            );
                        },
                    )?;
                } else {
                    visit_segment_ring_range::<D>(
                        source,
                        ring_start,
                        ring_end,
                        |ring, contributions| {
                            let position = ring - trace_block * num_positions;
                            let dst_start = (position - position_start) * num_chunks;
                            if let PreparedRotations::Dense(rotated) = &rotations {
                                add_rotated_dense_chunked_contributions(
                                    &mut compressed[dst_start..][..num_chunks],
                                    rotated,
                                    contributions,
                                    chunk,
                                    |column, coefficient| {
                                        ((trace_block * source.rows.num_columns() + column) * D)
                                            + coefficient
                                    },
                                );
                            } else {
                                for &(column, coefficient) in contributions {
                                    add_rotated(
                                        &mut compressed[dst_start + chunk],
                                        &rotations,
                                        trace_block * source.rows.num_columns() + column,
                                        coefficient,
                                    );
                                }
                            }
                        },
                    )?;
                }
            }
            Ok::<_, AkitaError>(())
        })?;
    Ok(compressed)
}

fn finish_decompose_fold<const D: usize>(
    compressed: Vec<i32>,
    num_positions: usize,
    num_chunks: usize,
    num_digits: usize,
) -> Result<Vec<DecomposeFoldWitness>, AkitaError> {
    let expected = num_positions
        .checked_mul(num_chunks)
        .and_then(|rows| rows.checked_mul(D))
        .ok_or_else(|| AkitaError::InvalidInput("compressed fold size overflow".into()))?;
    if compressed.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: compressed.len(),
        });
    }
    let _expand_span = tracing::info_span!(
        "trace_onehot_decompose_expand_digits",
        num_positions,
        num_digits,
    )
    .entered();
    let expanded = if num_chunks == 1 && num_digits == 1 {
        vec![compressed]
    } else {
        let expanded_len = num_positions
            .checked_mul(num_digits)
            .and_then(|rows| rows.checked_mul(D))
            .ok_or_else(|| AkitaError::InvalidInput("expanded fold size overflow".into()))?;
        let mut expanded = (0..num_chunks)
            .map(|_| Vec::with_capacity(expanded_len))
            .collect::<Vec<_>>();
        for position in compressed.chunks_exact(num_chunks * D) {
            for (expanded, coeffs) in expanded.iter_mut().zip(position.as_chunks::<D>().0) {
                expanded.extend_from_slice(coeffs);
                expanded.resize(expanded.len() + (num_digits - 1) * D, 0);
            }
        }
        expanded
    };
    drop(_expand_span);
    let _witness_span = tracing::info_span!(
        "trace_onehot_decompose_build_witness",
        num_positions,
        num_digits,
    )
    .entered();
    expanded
        .into_iter()
        .map(DecomposeFoldWitness::from_centered_flat::<D>)
        .collect()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod byte_convolution_tests {
    use super::*;

    #[test]
    fn byte_rows_match_integer_negacyclic_convolution() {
        const D: usize = 512;
        for weight in [0, 1, 15, 16, 19, 41, 63, 64, 117, 118, 127, 128] {
            for pattern in [0, 1, 2, 3, 4, 5] {
                let challenge = SparseChallenge {
                    positions: (0..weight).map(|i| ((i * 73 + 11) % D) as u32).collect(),
                    coeffs: (0..weight)
                        .map(|i| match pattern {
                            0 => 1,
                            1 => -1,
                            2 => {
                                if i % 2 == 0 {
                                    1
                                } else {
                                    -1
                                }
                            }
                            3 => {
                                if i % 2 == 0 {
                                    2
                                } else {
                                    -2
                                }
                            }
                            4 => {
                                if i < 10 {
                                    2
                                } else {
                                    1
                                }
                            }
                            _ => 3,
                        })
                        .collect(),
                };
                challenge.validate::<D>().unwrap();
                let prepared =
                    PreparedRotations::Sparse(vec![
                        PreparedSparseChallenge::new::<D>(&challenge).unwrap()
                    ]);
                for count in [
                    0, 1, 3, 4, 7, 8, 16, 19, 20, 32, weight, 63, 64, 117, 118, 127, D,
                ] {
                    let coefficients: Vec<_> = if count == weight {
                        challenge
                            .positions
                            .iter()
                            .map(|&position| D - 1 - position as usize)
                            .collect()
                    } else {
                        (0..count).map(|i| (i * 31 + 7) % D).collect()
                    };
                    let mut expected = [17i32; D];
                    for &x in &coefficients {
                        for (&y, &value) in challenge.positions.iter().zip(&challenge.coeffs) {
                            let degree = x + y as usize;
                            expected[degree % D] += if degree < D {
                                i32::from(value)
                            } else {
                                -i32::from(value)
                            };
                        }
                    }
                    let mut actual = [17i32; D];
                    add_rotated_rows(&mut actual, &prepared, 0, &coefficients);
                    assert_eq!(
                        actual, expected,
                        "weight={weight}, pattern={pattern}, count={count}"
                    );
                }
            }
        }
    }
}
