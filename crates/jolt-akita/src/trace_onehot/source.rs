#[cfg(all(feature = "metal", target_os = "macos"))]
use std::marker::PhantomData;
use std::{
    borrow::Cow,
    fmt::{Debug, Formatter, Result as FmtResult},
    sync::Arc,
};

use akita_error::AkitaError;
use akita_pcs::custom_source::{
    AvailablePolynomialTypes, BackendKindId, CommitInnerPlan, CommitSourceClass,
    CommitSourceDescriptor, CommitmentSource, ExternalInnerCommitmentCapability,
    PolynomialRepresentation, PolynomialTypeSelection, PreparedExternalInnerCommitment,
    RootOpeningSource, RootPolyMeta, RootPolyShape, SourceCoefficients,
};
use jolt_claims::protocols::jolt::lattice::strategy::MAX_ONE_HOT_TRACE_COLUMNS;

use super::kernels::{trace_commitment_capability, TraceOneHotColumnCommitOperation};
use super::NO_SELECTED_ROW;
use crate::AkitaField;

/// 4-plane SoA layout for packed K=16 one-hot rows (`lookup_hi`, `lookup_lo`,
/// `bytecode`, `ram` with bit 63 marking active RAM access).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedK16Layout {
    pub instruction_cols: usize,
    pub bytecode_cols: usize,
    pub ram_cols: usize,
}

impl PackedK16Layout {
    pub(super) const fn is_valid(self, num_columns: usize) -> bool {
        num_columns > 0
            && self.instruction_cols <= 32
            && self.bytecode_cols <= 16
            && self.ram_cols <= 15
            && self.instruction_cols + self.bytecode_cols + self.ram_cols == num_columns
    }
}

/// Zero-copy strided `u64` cycle-row view (`ConstantSuffix` layout: row `i`
/// reads representative `min(i, num_reps - 1)`).
#[derive(Clone, Copy, Debug)]
pub struct PackedCycleRowsView<'a> {
    pub words: &'a [u64],
    pub stride_u64: usize,
    pub lookup_hi_off: usize,
    pub lookup_lo_off: usize,
    pub bytecode_off: usize,
    pub bytecode_mask: u64,
    pub ram_plus_one_off: usize,
    pub num_reps: usize,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub pooled: Option<PooledCycleRows<'a>>,
}

/// The release promise of a pooled cycle-row allocation, which lets Metal keep
/// a no-copy mapping of its pages after the view is gone.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Clone, Copy, Debug)]
pub struct PooledCycleRows<'a> {
    backing_ptr: usize,
    /// Ties the promise to the borrow of `words`: safe code cannot replay it
    /// over a later allocation at the same address.
    words: PhantomData<&'a [u64]>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<'a> PooledCycleRows<'a> {
    /// # Safety
    ///
    /// `words` starts a pooled allocation whose owner calls
    /// [`release_pooled_cycle_rows_pin`](crate::release_pooled_cycle_rows_pin)
    /// with `words.as_ptr() as usize` strictly before it mutates, frees or
    /// reallocates that allocation.
    #[expect(unsafe_code, reason = "declares the pooled-pin release contract")]
    pub unsafe fn new(words: &'a [u64]) -> Self {
        Self {
            backing_ptr: words.as_ptr() as usize,
            words: PhantomData,
        }
    }

    pub(crate) fn backing_ptr(self) -> usize {
        self.backing_ptr
    }
}

/// Row-major source for the native columns in `OneHotTrace`.
///
/// `fill_row` must overwrite all of `selected_rows`. Byte zero means no committed
/// entry unless [`TraceOneHotRows::committed_digit_zero_mask`] marks the column.
pub trait TraceOneHotRows: Send + Sync + 'static {
    fn num_rows(&self) -> usize;
    fn num_columns(&self) -> usize;
    fn fill_row(&self, row: usize, selected_rows: &mut [u8]);

    /// All committed coefficients after this row are zero, including every
    /// column's committed-zero mask. This bounds computation, not the logical
    /// polynomial domain. Sources without this guarantee retain the full scan.
    fn nonzero_prefix_len(&self) -> usize {
        self.num_rows()
    }

    /// Bit `i` is set when column `i` commits row zero in this trace row.
    fn committed_digit_zero_mask(&self, _row: usize) -> u64 {
        0
    }

    /// Fills consecutive rows in row-major order, overwriting the entire buffer.
    fn fill_rows(&self, row_start: usize, selected_rows: &mut [u8]) {
        let num_columns = self.num_columns();
        debug_assert_eq!(selected_rows.len() % num_columns, 0);
        for (row_offset, row_indices) in selected_rows.chunks_exact_mut(num_columns).enumerate() {
            self.fill_row(row_start + row_offset, row_indices);
        }
    }

    /// Fills row-major selectors and their committed-zero masks together.
    /// `masks` contains one entry per row in `selected_rows`; both buffers
    /// are overwritten. Sources can share extraction work between the outputs.
    fn fill_rows_with_masks(&self, row_start: usize, selected_rows: &mut [u8], masks: &mut [u64]) {
        self.fill_rows(row_start, selected_rows);
        self.fill_committed_digit_zero_masks(row_start, masks);
    }

    /// Fills the masks for consecutive rows, overwriting the entire buffer.
    fn fill_committed_digit_zero_masks(&self, row_start: usize, masks: &mut [u64]) {
        for (row_offset, mask) in masks.iter_mut().enumerate() {
            *mask = self.committed_digit_zero_mask(row_start + row_offset);
        }
    }

    fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
        None
    }

    fn fill_packed_k16_planes(
        &self,
        _row_start: usize,
        _lookup_hi: &mut [u64],
        _lookup_lo: &mut [u64],
        _bytecode: &mut [u64],
        _ram: &mut [u64],
    ) {
        unreachable!("fill_packed_k16_planes called without packed_k16_layout")
    }

    fn packed_cycle_rows(&self) -> Option<PackedCycleRowsView<'_>> {
        None
    }
}

/// Default value written by [`TraceOneHotRows::fill_row`] for an empty row.
#[must_use]
pub const fn no_selected_row() -> u8 {
    NO_SELECTED_ROW
}

/// A native column view retaining the shared trace owner.
#[derive(Clone)]
pub struct TraceOneHotColumn {
    pub(super) rows: Arc<dyn TraceOneHotRows>,
    pub(super) num_rows: usize,
    pub(super) num_columns: usize,
    pub(super) one_hot_k: usize,
    pub(super) column_index: usize,
    pub(super) num_vars: usize,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) prepare_commit_matrix: bool,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) verified_matrix_generation: Option<u64>,
}

impl Debug for TraceOneHotColumn {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("TraceOneHotColumn")
            .field("one_hot_k", &self.one_hot_k)
            .field("num_columns", &self.num_columns)
            .field("column_index", &self.column_index)
            .field("num_vars", &self.num_vars)
            .finish_non_exhaustive()
    }
}

impl TraceOneHotColumn {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn packed_staging_format(&self, num_columns: usize) -> Option<u32> {
        if num_columns < size_of::<[u64; 4]>() {
            return None;
        }
        let layout = self
            .rows
            .packed_k16_layout()
            .filter(|l| l.is_valid(num_columns))?;
        Some(
            (layout.instruction_cols | (layout.bytecode_cols << 8) | (layout.ram_cols << 16))
                as u32,
        )
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn fill_packed_staging(
        &self,
        bytes: &mut [u8],
        block_rows: usize,
        row_starts: impl ExactSizeIterator<Item = usize>,
    ) -> Option<()> {
        let plane_rows = row_starts.len().checked_mul(block_rows)?;
        let words: &mut [u64] =
            bytemuck::try_cast_slice_mut(bytes.get_mut(..plane_rows.checked_mul(32)?)?).ok()?;
        let (p0, rest) = words.split_at_mut(plane_rows);
        let (p1, rest) = rest.split_at_mut(plane_rows);
        let (p2, p3) = rest.split_at_mut(plane_rows);
        let prefix = self.rows.nonzero_prefix_len();
        for (block, start) in row_starts.enumerate() {
            let (base, live) = (
                block * block_rows,
                prefix.saturating_sub(start).min(block_rows),
            );
            let [s0, s1, s2, s3] = [
                &mut p0[base..][..block_rows],
                &mut p1[base..][..block_rows],
                &mut p2[base..][..block_rows],
                &mut p3[base..][..block_rows],
            ];
            if live != 0 {
                self.rows.fill_packed_k16_planes(
                    start,
                    &mut s0[..live],
                    &mut s1[..live],
                    &mut s2[..live],
                    &mut s3[..live],
                );
            }
            for plane in [s0, s1, s2, s3] {
                plane[live..].fill(0);
            }
        }
        Some(())
    }

    /// Constructs the ordered native column views.
    ///
    /// `construction_ring_d` is metadata matching the configured Akita
    /// commitment dimension. Kernel views remain const-generic over `D`.
    pub fn new(
        one_hot_k: usize,
        construction_ring_d: usize,
        rows: Arc<dyn TraceOneHotRows>,
    ) -> Result<Vec<Self>, AkitaError> {
        if !one_hot_k.is_power_of_two() || one_hot_k > 256 {
            return Err(AkitaError::InvalidInput(format!(
                "trace one-hot K={one_hot_k} must be a power of two fitting u8 row indices"
            )));
        }
        if construction_ring_d == 0 || !construction_ring_d.is_power_of_two() {
            return Err(AkitaError::InvalidInput(format!(
                "trace one-hot construction D={construction_ring_d} must be a power of two"
            )));
        }
        let num_columns = rows.num_columns();
        if num_columns > MAX_ONE_HOT_TRACE_COLUMNS {
            return Err(AkitaError::InvalidInput(format!(
                "trace one-hot has {num_columns} semantic columns, above the {MAX_ONE_HOT_TRACE_COLUMNS}-column mask limit"
            )));
        }
        if num_columns == 0 {
            return Err(AkitaError::InvalidInput(
                "trace one-hot has no columns".into(),
            ));
        }
        let num_rows = rows.num_rows();
        if rows.nonzero_prefix_len() > num_rows {
            return Err(AkitaError::InvalidInput(
                "trace one-hot nonzero prefix exceeds its logical row domain".into(),
            ));
        }
        let total_field_elems = num_rows.checked_mul(one_hot_k).ok_or_else(|| {
            AkitaError::InvalidInput("trace one-hot column domain overflow".to_string())
        })?;
        if !total_field_elems.is_power_of_two()
            || !total_field_elems.is_multiple_of(construction_ring_d)
        {
            return Err(AkitaError::InvalidInput(format!(
                "trace one-hot column domain {total_field_elems} must be a power of two divisible by construction D={construction_ring_d}"
            )));
        }
        Ok((0..num_columns)
            .map(|column_index| Self {
                rows: Arc::clone(&rows),
                num_rows,
                num_columns,
                one_hot_k,
                column_index,
                num_vars: total_field_elems.trailing_zeros() as usize,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                prepare_commit_matrix: false,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                verified_matrix_generation: None,
            })
            .collect())
    }

    pub(super) fn total_field_elems(&self) -> usize {
        1usize << self.num_vars
    }

    /// Rings that can contain nonzero coefficients, within one semantic column.
    /// This bounds internal work without changing the committed logical shape.
    pub(super) fn nonzero_ring_prefix<const D: usize>(&self) -> Result<usize, AkitaError> {
        validate_dimension::<D>(self.one_hot_k)?;
        self.rows
            .nonzero_prefix_len()
            .checked_mul(self.one_hot_k)
            .map(|coefficients| coefficients.div_ceil(D))
            .ok_or_else(|| {
                AkitaError::InvalidInput("trace one-hot prefix ring count overflow".into())
            })
    }

    pub(super) fn segment_ring_elems<const D: usize>(&self) -> Result<usize, AkitaError> {
        validate_dimension::<D>(self.one_hot_k)?;
        let segment_field_elems = self.num_rows.checked_mul(self.one_hot_k).ok_or_else(|| {
            AkitaError::InvalidInput("trace one-hot segment ring count overflow".to_string())
        })?;
        if !segment_field_elems.is_multiple_of(D) {
            return Err(AkitaError::InvalidInput(format!(
                "trace one-hot semantic segment {segment_field_elems} is not ring-aligned at D={D}"
            )));
        }
        Ok(segment_field_elems / D)
    }
}

pub struct TraceOneHotColumnBatchView<'a, const D: usize> {
    pub(super) sources: &'a [&'a TraceOneHotColumn],
}

impl<const D: usize> TraceOneHotColumnBatchView<'_, D> {
    pub(super) fn source(&self) -> &TraceOneHotColumn {
        self.sources[0]
    }
}

impl RootPolyMeta<AkitaField> for TraceOneHotColumn {
    fn num_vars(&self) -> usize {
        self.num_vars
    }

    fn onehot_chunk_size(&self) -> Option<usize> {
        Some(self.one_hot_k)
    }
}

impl<const D: usize> RootPolyShape<AkitaField, D> for TraceOneHotColumn {
    fn num_ring_elems(&self) -> usize {
        self.total_field_elems().div_ceil(D)
    }

    fn num_vars(&self) -> usize {
        self.num_vars
    }

    fn onehot_chunk_size(&self) -> Option<usize> {
        Some(self.one_hot_k)
    }
}

/// The trace streams hot positions from its rows. The canonical
/// coefficient table feeds only tensor-style extension openings, which
/// Jolt's base-field configs (`ExtField = Field`) never schedule.
impl SourceCoefficients<AkitaField> for TraceOneHotColumn {
    fn source_coefficients(&self) -> Result<Cow<'_, [AkitaField]>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "trace one-hot sources stream their coefficients and expose no canonical table".into(),
        ))
    }
}

impl CommitmentSource<AkitaField> for TraceOneHotColumn {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        CommitSourceDescriptor::new(
            self.num_vars,
            self.total_field_elems(),
            self.total_field_elems(),
            CommitSourceClass::OneHot {
                chunk_size: self.one_hot_k,
            },
            "jolt-trace-one-hot-batch",
        )
    }

    /// The trace stores hot positions, so every coefficient it commits is
    /// `0` or `1` and no scan is possible or needed.
    fn committed_centered_reach(
        &self,
        _modulus: u128,
        _centering_threshold: u128,
    ) -> Result<(u128, u128), AkitaError> {
        Ok((0, 1))
    }

    fn available_polynomial_types(
        &self,
        _plan: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        Ok(AvailablePolynomialTypes::external_only())
    }

    fn represent_as(
        &self,
        _selected: PolynomialTypeSelection,
        _plan: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, AkitaField>, AkitaError> {
        Err(AkitaError::InvalidInput(
            "trace one-hot sources require their sparse CPU commitment operation".into(),
        ))
    }

    fn external_inner_commitment_capability(
        &self,
        backend: BackendKindId,
        _plan: &CommitInnerPlan,
    ) -> Result<Option<ExternalInnerCommitmentCapability>, AkitaError> {
        let capability = trace_commitment_capability()?;
        Ok((backend == capability.backend()).then_some(capability))
    }

    fn prepare_external_inner_commitment(
        &self,
        selected: ExternalInnerCommitmentCapability,
        _plan: &CommitInnerPlan,
    ) -> Result<PreparedExternalInnerCommitment<'_, AkitaField>, AkitaError> {
        if selected != trace_commitment_capability()? {
            return Err(AkitaError::InvalidInput(
                "trace one-hot source selected a non-CPU commitment operation".into(),
            ));
        }
        PreparedExternalInnerCommitment::new(
            selected,
            self,
            &TraceOneHotColumnCommitOperation,
            None,
        )
    }
}

impl<const D: usize> RootOpeningSource<AkitaField, D> for TraceOneHotColumn {
    type OpeningView<'a>
        = ()
    where
        Self: 'a;
    type OpeningBatchView<'a>
        = TraceOneHotColumnBatchView<'a, D>
    where
        Self: 'a;

    fn opening_view(&self) -> Result<Self::OpeningView<'_>, AkitaError> {
        Ok(())
    }

    fn opening_batch<'a>(polys: &'a [&'a Self]) -> Result<Self::OpeningBatchView<'a>, AkitaError> {
        validate_batch(polys)?;
        validate_dimension::<D>(polys[0].one_hot_k)?;
        Ok(TraceOneHotColumnBatchView { sources: polys })
    }
}

pub(super) fn validate_batch(polys: &[&TraceOneHotColumn]) -> Result<(), AkitaError> {
    let first = polys
        .first()
        .ok_or_else(|| AkitaError::InvalidInput("empty trace batch".into()))?;
    if first.rows.num_rows() != first.num_rows
        || first.rows.num_columns() != first.num_columns
        || polys.len() != first.num_columns
        || polys.iter().enumerate().any(|(column, source)| {
            !Arc::ptr_eq(&source.rows, &first.rows)
                || source.column_index != column
                || source.num_rows != first.num_rows
                || source.num_columns != first.num_columns
                || source.one_hot_k != first.one_hot_k
                || source.num_vars != first.num_vars
        })
    {
        return Err(AkitaError::InvalidInput(
            "trace batch ownership, dimensions, or column order disagree".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_dimension<const D: usize>(one_hot_k: usize) -> Result<(), AkitaError> {
    if D == 0
        || !D.is_power_of_two()
        || !(one_hot_k.is_multiple_of(D) || D.is_multiple_of(one_hot_k))
    {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot K={one_hot_k} and D={D} must be powers of two with one dividing the other"
        )));
    }
    Ok(())
}
