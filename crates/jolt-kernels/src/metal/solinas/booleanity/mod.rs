use std::any::Any;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::{mem::size_of, slice};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};

use super::{
    allocate_buffer, create_command_buffer, create_compute_encoder, encode_column_reductions,
    set_inline_bytes, validate_completed_command, Fp128, InstructionRaLookupWords, MetalError,
    PendingFill, PipelineConstant, PipelineLimits, PrefaultedProductTables, SolinasMetal,
};
use jolt_field::Prime128Offset6A23801F as AkitaField;
use jolt_field::{Field as _, One as _, Zero as _};
use metal::{
    objc::rc::autoreleasepool, Buffer, ComputeCommandEncoderRef, ComputePipelineState,
    MTLResourceOptions, MTLSize,
};

const SIMD_WIDTH: usize = 32;
const CANONICAL_K: usize = 16;
const MATERIALIZE_WIDTH: usize = 16;
const MESSAGE_LANES: usize = 2;
const CANONICAL_PIPELINE: &str = "solinas_booleanity_canonical_message";
const PAIR_WIDTH_CONSTANT: u64 = 27;
const PAIR_WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];
const CANONICAL_LU_STRIDE: usize = 260;
const CANONICAL_COLD_STATES: usize = (CANONICAL_K + 1) * (CANONICAL_K + 1);
const CANONICAL_TABLE_CAPACITY: usize = 4 * CANONICAL_COLD_STATES;
const CANONICAL_MAX_BC_CHUNKS: usize = 14;
const CANONICAL_MAX_RAM_CHUNKS: usize = 8;
const DENSE_PIPELINE: &str = "solinas_booleanity_dense_transition";
const REDUCE_PIPELINE: &str = "solinas_instruction_claim_reduce";
const PACKED_PC_MASK: u64 = (1 << 56) - 1;
const PACKED_INC_SIGN_SHIFT: u32 = 63;
const INSTRUCTION_SOURCE_RAM_MASK: u64 = u32::MAX as u64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BooleanityRow {
    lookup_lo: u64,
    lookup_hi: u64,
    ram_address_plus_one: u64,
    fused_inc_magnitude: u64,
    packed_pc_and_flags: u64,
}

pub(crate) const BOOLEANITY_SOURCE_WORDS: usize = 5;
pub(crate) const BOOLEANITY_SOURCE_ROW_BYTES: usize = BOOLEANITY_SOURCE_WORDS * size_of::<u64>();

struct BooleanityRowsInner {
    buffer: Buffer,
    len: usize,
    device_registry_id: u64,
}

/// Pending contents of rows from [`SolinasMetal::prepare_booleanity_rows_unfilled`].
/// The owner must call [`Self::fill`] before submitting any command that reads them.
pub(crate) struct BooleanityRowsFill {
    buffer: Buffer,
    len: usize,
}

// SAFETY: the Metal buffer is retained and thread-safe, and this handle is its sole writer.
unsafe impl Send for BooleanityRowsFill {}

impl BooleanityRowsFill {
    pub(crate) fn fill<E>(self, fill: impl FnOnce(&mut [u64]) -> Result<(), E>) -> Result<(), E> {
        // SAFETY: the shared buffer holds `BOOLEANITY_SOURCE_WORDS * len` u64 words;
        // this handle is consumed and no command reading it has been submitted yet.
        let words = unsafe {
            slice::from_raw_parts_mut(
                self.buffer.contents().cast::<u64>(),
                BOOLEANITY_SOURCE_WORDS * self.len,
            )
        };
        fill(words)
    }
}

#[derive(Clone)]
pub struct BooleanityRows(Arc<BooleanityRowsInner>);

impl BooleanityRows {
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.0.buffer
    }

    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device_registry_id(&self) -> u64 {
        self.0.device_registry_id
    }

    pub(crate) fn lookup_words(&self) -> InstructionRaLookupWords {
        InstructionRaLookupWords::from_buffer(
            self.0.buffer.clone(),
            self.0.len,
            self.0.device_registry_id,
        )
    }
}

#[cfg(feature = "allocative")]
impl Allocative for BooleanityRows {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        if let Some(mut shared) = visitor.enter_shared(
            Key::new("rows"),
            size_of::<*const BooleanityRowsInner>(),
            Arc::as_ptr(&self.0).cast(),
        ) {
            shared.visit_simple(
                Key::new("ArcInner"),
                2 * size_of::<usize>() + size_of::<BooleanityRowsInner>(),
            );
            shared.visit_simple(
                Key::new("device_rows"),
                self.len() * BOOLEANITY_SOURCE_ROW_BYTES,
            );
            shared.exit();
        }
        visitor.exit();
    }
}

impl BooleanityRow {
    pub fn new(
        lookup_index: u128,
        mapped_pc: Option<u64>,
        remapped_ram_address: Option<u64>,
        fused_inc: i128,
    ) -> Result<Self, MetalError> {
        let plus_one = |opt: Option<u64>| {
            opt.map(|v| v.checked_add(1).ok_or(MetalError::InvalidBooleanityRow))
                .transpose()
                .map(|v| v.unwrap_or(0))
        };
        let pc_plus_one = plus_one(mapped_pc)?;
        let ram_address_plus_one = plus_one(remapped_ram_address)?;
        if pc_plus_one > PACKED_PC_MASK || fused_inc.unsigned_abs() > u64::MAX as u128 {
            return Err(MetalError::InvalidBooleanityRow);
        }
        Ok(Self {
            lookup_lo: lookup_index as u64,
            lookup_hi: (lookup_index >> 64) as u64,
            ram_address_plus_one,
            fused_inc_magnitude: fused_inc.unsigned_abs() as u64,
            packed_pc_and_flags: pc_plus_one | (u64::from(fused_inc < 0) << PACKED_INC_SIGN_SHIFT),
        })
    }

    #[cfg(test)]
    pub const fn words(self) -> [u64; 5] {
        [
            self.lookup_lo,
            self.lookup_hi,
            self.ram_address_plus_one,
            self.fused_inc_magnitude,
            self.packed_pc_and_flags,
        ]
    }

    pub(crate) fn instruction_source_words(
        self,
        rd_write: Option<(u8, u64, u64)>,
    ) -> Result<[u64; BOOLEANITY_SOURCE_WORDS], MetalError> {
        if self.ram_address_plus_one > INSTRUCTION_SOURCE_RAM_MASK || rd_write.is_some() {
            return Err(MetalError::InvalidBooleanityRow);
        }
        Ok([
            self.lookup_lo,
            self.lookup_hi,
            self.fused_inc_magnitude,
            self.ram_address_plus_one,
            self.packed_pc_and_flags & PACKED_PC_MASK,
        ])
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BooleanitySelector {
    Lookup { shift: u32 },
    Bytecode { shift: u32 },
    Ram { shift: u32 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BooleanitySequenceConfig {
    pub threads_per_threadgroup: Option<usize>,
    pub dense_threads_per_threadgroup: Option<usize>,
    pub materialize_width: usize,
}

pub(crate) struct BooleanityRelation<'a> {
    pub(crate) selectors: &'a [BooleanitySelector],
    pub(crate) base_tables: &'a [AkitaField],
    pub(crate) rho: &'a [AkitaField],
    pub(crate) k: usize,
}

impl Default for BooleanitySequenceConfig {
    fn default() -> Self {
        Self {
            threads_per_threadgroup: Some(256),
            dense_threads_per_threadgroup: Some(128),
            materialize_width: MATERIALIZE_WIDTH,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    polys: u32,
    source_elements: u32,
    e_in_length: u32,
    e_out_length: u32,
    materialize: u32,
    canonical_counts: u32,
    reserved: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CanonicalLayout {
    n_bc: usize,
    n_ram: usize,
}

fn detect_canonical_layout(selectors: &[BooleanitySelector], k: usize) -> Option<CanonicalLayout> {
    if k != CANONICAL_K || selectors.len() < 32 {
        return None;
    }
    let msb = |count: usize, make: fn(u32) -> BooleanitySelector| {
        (0..count).map(move |i| make(((count - 1 - i) * 4) as u32))
    };
    if !selectors[..32]
        .iter()
        .copied()
        .eq(msb(32, |shift| BooleanitySelector::Lookup { shift }))
    {
        return None;
    }
    let tail = &selectors[32..];
    let n_bc = tail
        .iter()
        .take_while(|sel| matches!(sel, BooleanitySelector::Bytecode { .. }))
        .count();
    let n_ram = tail.len() - n_bc;
    if n_bc > CANONICAL_MAX_BC_CHUNKS
        || n_ram > CANONICAL_MAX_RAM_CHUNKS
        || !tail[..n_bc]
            .iter()
            .copied()
            .eq(msb(n_bc, |shift| BooleanitySelector::Bytecode { shift }))
        || !tail[n_bc..]
            .iter()
            .copied()
            .eq(msb(n_ram, |shift| BooleanitySelector::Ram { shift }))
    {
        return None;
    }
    Some(CanonicalLayout { n_bc, n_ram })
}

/// Split-eq blocks shared between device (claims from low end) and host (claims from high end).
pub(crate) struct BlockClaims(Mutex<Range<usize>>);

impl BlockClaims {
    pub(crate) fn new(blocks: usize) -> Self {
        Self(Mutex::new(0..blocks))
    }

    fn open(&self) -> MutexGuard<'_, Range<usize>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(in crate::metal::solinas) fn claim_device(&self, blocks: usize) -> Option<Range<usize>> {
        let mut open = self.open();
        let claimed = open.start..open.end.min(open.start + blocks);
        open.start = claimed.end;
        (!claimed.is_empty()).then_some(claimed)
    }

    pub(crate) fn claim_host(&self, blocks: usize) -> Option<Range<usize>> {
        let mut open = self.open();
        let claimed = open.end.saturating_sub(blocks).max(open.start)..open.end;
        open.end = claimed.start;
        (!claimed.is_empty()).then_some(claimed)
    }

    pub(in crate::metal::solinas) fn close(&self) {
        let mut open = self.open();
        open.start = open.end;
    }
}

struct Buffers {
    rows: BooleanityRows,
    rho: Buffer,
    tables: Buffer,
    dense_a: Buffer,
    dense_b: Buffer,
    e_in: Buffer,
    e_out: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
}

struct BooleanitySuffix {
    first_constant_row: usize,
    constant_lane: AkitaField,
    values: Vec<AkitaField>,
    resident_prefix: usize,
}

pub struct BooleanitySequence {
    /// Declared ahead of `buffers` so an early drop drains any running fill before releasing them.
    dense_fill: PendingFill,
    context: SolinasMetal,
    canonical_pipelines: [ComputePipelineState; PAIR_WIDTHS.len()],
    canonical_layout: CanonicalLayout,
    dense_pipeline: ComputePipelineState,
    reduction_pipeline: ComputePipelineState,
    reduction_limits: PipelineLimits,
    buffers: Buffers,
    rows: usize,
    polys: usize,
    canonical_threads_per_threadgroup: [usize; PAIR_WIDTHS.len()],
    dense_threads_per_threadgroup: usize,
    e_in_capacity: usize,
    e_out_capacity: usize,
    branch_width: usize,
    constant_suffix: Option<BooleanitySuffix>,
    branches: Vec<AkitaField>,
    dense: bool,
    dense_elements: usize,
    dense_source_in_a: bool,
    rho_values: Vec<AkitaField>,
    quarter_rho_sq_total: AkitaField,
    _dense_lease: Option<Arc<dyn Any + Send + Sync>>,
}

impl SolinasMetal {
    pub(crate) fn prewarm_booleanity_pipelines(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for width in PAIR_WIDTHS {
            let _ = self.compile_specialized_pipeline(
                CANONICAL_PIPELINE,
                &[(PAIR_WIDTH_CONSTANT, PipelineConstant::UInt(width as u32))],
            )?;
        }
        let _ = self.compile_named_pipeline(DENSE_PIPELINE)?;
        let _ = self.compile_named_pipeline(REDUCE_PIPELINE)?;
        Ok(())
    }

    pub fn prepare_booleanity_rows(
        &self,
        rows: &[BooleanityRow],
    ) -> Result<BooleanityRows, MetalError> {
        let len = rows.len();
        let (resident, fill) = self.prepare_booleanity_rows_unfilled(len)?;
        fill.fill(|words| {
            for (index, row) in rows.iter().copied().enumerate() {
                for (word, value) in row.instruction_source_words(None)?.into_iter().enumerate() {
                    words[word * len + index] = value;
                }
            }
            Ok::<(), MetalError>(())
        })?;
        Ok(resident)
    }

    pub(crate) fn prepare_booleanity_rows_unfilled(
        &self,
        len: usize,
    ) -> Result<(BooleanityRows, BooleanityRowsFill), MetalError> {
        if len == 0 {
            return Err(MetalError::EmptyInput);
        }
        let bytes = byte_length::<[u64; BOOLEANITY_SOURCE_WORDS]>(len)?;
        self.validate_buffer_length(bytes)?;
        self.validate_additional_working_set(bytes)?;
        let buffer = allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        let device_registry_id = self.device.registry_id();
        let fill = BooleanityRowsFill {
            buffer: buffer.clone(),
            len,
        };
        let rows = BooleanityRows(Arc::new(BooleanityRowsInner {
            buffer,
            len,
            device_registry_id,
        }));
        Ok((rows, fill))
    }

    pub(crate) fn validate_booleanity_rows(&self, rows: &BooleanityRows) -> Result<(), MetalError> {
        let (expected, got) = (self.device.registry_id(), rows.device_registry_id());
        if got != expected {
            return Err(MetalError::BooleanityRowsDevice { expected, got });
        }
        Ok(())
    }

    pub(crate) fn prepare_booleanity_sequence_with_rows(
        &self,
        resident_rows: BooleanityRows,
        relation: BooleanityRelation<'_>,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: BooleanitySequenceConfig,
    ) -> Result<BooleanitySequence, MetalError> {
        let BooleanityRelation {
            selectors,
            base_tables,
            rho,
            k,
        } = relation;
        self.validate_booleanity_rows(&resident_rows)?;
        let rows_len = resident_rows.len();
        if rows_len < 4 || !rows_len.is_power_of_two() {
            return Err(MetalError::InvalidBooleanityRows(rows_len));
        }
        if selectors.is_empty() || selectors.len() != rho.len() {
            return Err(MetalError::BooleanityStorageLength {
                name: "rho",
                expected: selectors.len(),
                got: rho.len(),
            });
        }
        if k != CANONICAL_K {
            return Err(MetalError::InvalidBooleanityK(k));
        }
        if config.materialize_width != MATERIALIZE_WIDTH || rows_len < 2 * MATERIALIZE_WIDTH {
            return Err(MetalError::InvalidBooleanityMaterializeWidth(
                config.materialize_width,
            ));
        }
        let expected_tables = selectors
            .len()
            .checked_mul(CANONICAL_K)
            .ok_or(MetalError::InputTooLong(selectors.len()))?;
        if base_tables.len() != expected_tables {
            return Err(MetalError::BooleanityStorageLength {
                name: "base tables",
                expected: expected_tables,
                got: base_tables.len(),
            });
        }
        if e_in_capacity == 0
            || e_out_capacity == 0
            || e_in_capacity
                .checked_mul(e_out_capacity)
                .ok_or(MetalError::InputTooLong(rows_len))?
                != rows_len / 2
        {
            return Err(MetalError::BooleanityWeightShape {
                expected: rows_len / 2,
                covered: e_in_capacity.saturating_mul(e_out_capacity),
            });
        }
        let canonical_layout =
            detect_canonical_layout(selectors, k).ok_or(MetalError::InvalidBooleanitySelector)?;

        let check_simd = |pipeline: &'static str, limits: PipelineLimits| {
            (limits.thread_execution_width == SIMD_WIDTH)
                .then_some(())
                .ok_or(MetalError::UnsupportedBooleanityExecutionWidth {
                    pipeline,
                    expected: SIMD_WIDTH,
                    got: limits.thread_execution_width,
                })
        };
        let mut canonical_pipelines = Vec::with_capacity(PAIR_WIDTHS.len());
        let mut canonical_threads_per_threadgroup = [0usize; PAIR_WIDTHS.len()];
        for (idx, width) in PAIR_WIDTHS.into_iter().enumerate() {
            let pipeline = self.compile_specialized_pipeline(
                CANONICAL_PIPELINE,
                &[(PAIR_WIDTH_CONSTANT, PipelineConstant::UInt(width as u32))],
            )?;
            let limits = Self::limits(&pipeline);
            check_simd(CANONICAL_PIPELINE, limits)?;
            let max_tg = (limits.max_total_threads_per_threadgroup / SIMD_WIDTH) * SIMD_WIDTH;
            let default_target = if width == 16 { 128 } else { 64 };
            let target = config
                .threads_per_threadgroup
                .map_or(default_target, |r| r.min(default_target))
                .min(max_tg);
            canonical_threads_per_threadgroup[idx] =
                Self::resolve_threadgroup_width(Some(target), limits)?;
            canonical_pipelines.push(pipeline);
        }
        let canonical_pipelines: [ComputePipelineState; PAIR_WIDTHS.len()] = canonical_pipelines
            .try_into()
            .map_err(|_| MetalError::InvalidBooleanityState("canonical pipeline count mismatch"))?;
        let dense_pipeline = self.compile_named_pipeline(DENSE_PIPELINE)?;
        let reduction_pipeline = self.compile_named_pipeline(REDUCE_PIPELINE)?;
        let (dense_limits, reduction_limits) = (
            Self::limits(&dense_pipeline),
            Self::limits(&reduction_pipeline),
        );
        check_simd(DENSE_PIPELINE, dense_limits)?;
        check_simd(REDUCE_PIPELINE, reduction_limits)?;
        let dense_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config
                .dense_threads_per_threadgroup
                .or(config.threads_per_threadgroup),
            dense_limits,
        )?;

        let table_elements = selectors
            .len()
            .checked_mul(CANONICAL_TABLE_CAPACITY)
            .ok_or(MetalError::InputTooLong(selectors.len()))?;
        let initial_dense_elements = rows_len / MATERIALIZE_WIDTH;
        validate_device_u32_offsets(rows_len, selectors.len(), initial_dense_elements)?;
        let dense_a_elements = selectors
            .len()
            .checked_mul(initial_dense_elements)
            .ok_or(MetalError::InputTooLong(initial_dense_elements))?;
        let partial_elements = MESSAGE_LANES
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(e_out_capacity))?;
        self.validate_buffer_length(byte_length::<BooleanityRow>(rows_len)?)?;

        // `[0..polys] = rho`, `[polys..2*polys] = rho/2`, `[2*polys] = sum_{ram} (rho/2)^2`.
        let two_inv = (AkitaField::one() + AkitaField::one())
            .inverse()
            .unwrap_or_else(AkitaField::zero);
        let half_rho: Vec<_> = rho.iter().map(|&r| r * two_inv).collect();
        let quarter_rho_sq: Vec<_> = half_rho.iter().map(|&h| h * h).collect();
        let quarter_rho_sq_total: AkitaField = quarter_rho_sq.iter().copied().sum();
        let ram_quarter_rho_sq: AkitaField = quarter_rho_sq
            .get(32 + canonical_layout.n_bc..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .sum();
        let rho_extended: Vec<_> = rho
            .iter()
            .chain(&half_rho)
            .copied()
            .chain([ram_quarter_rho_sq])
            .collect();
        let rho_buffer = self.new_booleanity_buffer(rho_extended.len())?;
        write_fields(&rho_buffer, rho_extended.len(), &rho_extended)?;

        Ok(BooleanitySequence {
            context: self.clone(),
            canonical_pipelines,
            canonical_layout,
            dense_pipeline,
            reduction_pipeline,
            reduction_limits,
            buffers: Buffers {
                rows: resident_rows,
                rho: rho_buffer,
                tables: self.new_booleanity_buffer(table_elements)?,
                dense_a: self.new_booleanity_buffer(dense_a_elements)?,
                dense_b: self.new_booleanity_buffer(dense_a_elements / 2)?,
                e_in: self.new_booleanity_buffer(e_in_capacity)?,
                e_out: self.new_booleanity_buffer(e_out_capacity)?,
                partial_a: self.new_booleanity_buffer(partial_elements)?,
                partial_b: self.new_booleanity_buffer(partial_elements)?,
            },
            rows: rows_len,
            polys: selectors.len(),
            canonical_threads_per_threadgroup,
            dense_threads_per_threadgroup,
            e_in_capacity,
            e_out_capacity,
            branch_width: 1,
            constant_suffix: None,
            dense_fill: PendingFill::none(),
            branches: base_tables.to_vec(),
            dense: false,
            dense_elements: 0,
            dense_source_in_a: true,
            rho_values: rho.to_vec(),
            quarter_rho_sq_total,
            _dense_lease: None,
        })
    }

    fn new_booleanity_buffer(&self, elements: usize) -> Result<Buffer, MetalError> {
        let bytes = byte_length::<Fp128>(elements)?;
        self.validate_buffer_length(bytes)?;
        allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)
    }
}

impl BooleanitySequence {
    pub(crate) fn set_constant_suffix(
        &mut self,
        first_constant_row: usize,
        constant_lane: AkitaField,
        values: &[AkitaField],
    ) {
        self.constant_suffix = Some(BooleanitySuffix {
            first_constant_row,
            constant_lane,
            values: values.to_vec(),
            resident_prefix: 0,
        });
    }

    pub(crate) fn adopt_dense_storage(&mut self, storage: PrefaultedProductTables) {
        if self.dense || !storage.fits(self.buffers.dense_a.length(), self.buffers.dense_b.length())
        {
            return;
        }
        let (lease, dense_a, dense_b, fill) = storage.into_parts();
        // Replace `dense_fill` first so any prior fill drains before its buffers drop.
        self.dense_fill = fill;
        self.buffers.dense_a = dense_a;
        self.buffers.dense_b = dense_b;
        self._dense_lease = lease;
    }

    pub fn message(
        &mut self,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; MESSAGE_LANES], MetalError> {
        if self.dense {
            return Err(MetalError::InvalidBooleanityState(
                "a dense sequence has no unbound message entry",
            ));
        }
        self.execute_lazy(None, e_in, e_out)
    }

    pub fn bind_and_message(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; MESSAGE_LANES], MetalError> {
        if self.dense {
            self.execute_dense(challenge, e_in, e_out)
        } else {
            self.execute_lazy(Some(challenge), e_in, e_out)
        }
    }

    fn write_tables(&self, width: usize) -> Result<(), MetalError> {
        const K: usize = CANONICAL_K;
        const COLD: usize = K + 1;
        const PAD: usize = CANONICAL_LU_STRIDE - 256;
        let capacity = self.polys * CANONICAL_TABLE_CAPACITY;

        if width == 16 {
            let mut values = Vec::with_capacity(self.polys * CANONICAL_LU_STRIDE);
            for branch in self.branches.as_chunks::<256>().0 {
                values.extend_from_slice(branch);
                values.resize(values.len() + PAD, AkitaField::zero());
            }
            return write_fields(&self.buffers.tables, capacity, &values);
        }

        let mut values = Vec::with_capacity(capacity);
        let hot = |branches: &[AkitaField], b: usize, idx: usize| {
            if idx < K {
                branches[b * K + idx]
            } else {
                AkitaField::zero()
            }
        };

        if width == 1 {
            let layout = self.canonical_layout;
            let const_val = |poly: usize, d: usize| {
                let h = self.branches[poly * K + d];
                h * (h - self.rho_values[poly])
            };
            let mut push_pair = |p_hi: usize, p_lo: usize| {
                for b in 0..256 {
                    values.push(const_val(p_hi, b >> 4) + const_val(p_lo, b & 15));
                }
                values.resize(values.len() + PAD, AkitaField::zero());
            };
            for (base, pairs) in [
                (0, 16),
                (32, layout.n_bc / 2),
                (32 + layout.n_bc, layout.n_ram / 2),
            ] {
                for j in 0..pairs {
                    push_pair(base + 2 * j, base + 2 * j + 1);
                }
            }
            for (rem, p) in [
                (layout.n_bc & 1, 32 + layout.n_bc.saturating_sub(1)),
                (
                    layout.n_ram & 1,
                    32 + layout.n_bc + layout.n_ram.saturating_sub(1),
                ),
            ] {
                if rem != 0 {
                    values.extend((0..K).map(|d| const_val(p, d)));
                }
            }
            for poly in 0..self.polys {
                let branch = &self.branches[poly * K..(poly + 1) * K];
                let radix = if poly < 32 { K } else { COLD };
                for hi in 0..radix {
                    for lo in 0..radix {
                        let d = hot(branch, 0, hi) - hot(branch, 0, lo);
                        values.push(d * d);
                    }
                }
                if poly < 32 {
                    values.resize(values.len() + PAD, AkitaField::zero());
                }
            }
            return write_fields(&self.buffers.tables, capacity, &values);
        }

        let sub_tables = width / 2;
        for poly in 0..self.polys {
            let branches = &self.branches[poly * width * K..(poly + 1) * width * K];
            let radix = if poly < 32 { K } else { COLD };
            let rho = self.rho_values[poly];
            for t in 0..sub_tables {
                for hi in 0..radix {
                    for lo in 0..radix {
                        let sum = hot(branches, 2 * t, lo) + hot(branches, 2 * t + 1, hi);
                        values.push(sum);
                        if width == 2 {
                            values.push(sum * (sum - rho));
                        }
                    }
                }
                if poly < 32 {
                    values.resize(
                        values.len() + if width == 2 { 2 * PAD } else { PAD },
                        AkitaField::zero(),
                    );
                }
            }
        }
        write_fields(&self.buffers.tables, capacity, &values)
    }

    pub fn read_current_tables(&self, output: &mut [AkitaField]) -> Result<(), MetalError> {
        if !self.dense {
            return Err(MetalError::InvalidBooleanityState(
                "lazy tables cannot be read as dense tables",
            ));
        }
        let elements = self.polys * self.dense_elements;
        if output.len() != elements {
            return Err(MetalError::BooleanityStorageLength {
                name: "dense output",
                expected: elements,
                got: output.len(),
            });
        }
        let prefix = self
            .constant_suffix
            .as_ref()
            .map_or(self.dense_elements, |s| s.resident_prefix);
        let source = self.dense_buffers().0.contents().cast::<Fp128>();
        let resident_column = |poly| {
            // SAFETY: the last completed dispatch wrote `prefix` elements of this column.
            unsafe { slice::from_raw_parts(source.add(poly * self.dense_elements), prefix) }
        };
        for poly in 0..self.polys {
            if let Some(row) = resident_column(poly)
                .iter()
                .position(|v| !v.is_canonical(self.context.offset))
            {
                return Err(MetalError::NonCanonicalInput {
                    side: "booleanity dense output",
                    index: poly * self.dense_elements + row,
                    offset: self.context.offset,
                });
            }
        }
        for (poly, column) in output.chunks_exact_mut(self.dense_elements).enumerate() {
            let (resident, omitted) = column.split_at_mut(prefix);
            for (dst, src) in resident.iter_mut().zip(resident_column(poly)) {
                *dst = src.into_jolt_field();
            }
            if let Some(suffix) = &self.constant_suffix {
                omitted.fill(suffix.values[poly]);
            }
        }
        Ok(())
    }

    fn suffix_weights<'a>(
        &self,
        e_in: &[AkitaField],
        e_out: &'a [AkitaField],
    ) -> (&'a [AkitaField], AkitaField) {
        let Some(suffix) = &self.constant_suffix else {
            return (e_out, AkitaField::zero());
        };
        let groups = suffix
            .first_constant_row
            .div_ceil(self.rows / e_out.len())
            .clamp(1, e_out.len());
        let (prefix, tail) = e_out.split_at(groups);
        let constant = if tail.is_empty() {
            AkitaField::zero()
        } else {
            suffix.constant_lane
                * e_in.iter().copied().sum::<AkitaField>()
                * tail.iter().copied().sum::<AkitaField>()
        };
        (prefix, constant)
    }

    pub const fn current_elements(&self) -> usize {
        if self.dense {
            self.dense_elements
        } else {
            self.rows / self.branch_width
        }
    }

    copy_field_getters! { pub, {
        is_dense => dense: bool,
    }}

    fn run_dispatch(
        &self,
        groups: usize,
        threads: usize,
        encode: impl FnOnce(&ComputeCommandEncoderRef),
    ) -> Result<[AkitaField; MESSAGE_LANES], MetalError> {
        let command_buffer = create_command_buffer(&self.context.queue)?;
        let final_in_a = autoreleasepool(|| {
            let encoder = &create_compute_encoder(&command_buffer)?;
            encode(encoder);
            encoder.set_threadgroup_memory_length(
                0,
                (MESSAGE_LANES * (threads / SIMD_WIDTH) * size_of::<Fp128>()) as u64,
            );
            encoder.dispatch_thread_groups(
                MTLSize::new(groups as u64, 1, 1),
                MTLSize::new(threads as u64, 1, 1),
            );
            let final_in_a = encode_column_reductions(
                encoder,
                &self.reduction_pipeline,
                &self.buffers.partial_a,
                &self.buffers.partial_b,
                groups,
                MESSAGE_LANES,
                self.reduction_limits.thread_execution_width,
            )?;
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<bool, MetalError>(final_in_a)
        })?;
        validate_completed_command(&command_buffer)?;
        let buffer = if final_in_a {
            &self.buffers.partial_a
        } else {
            &self.buffers.partial_b
        };
        // SAFETY: the completed reduction leaves `MESSAGE_LANES` fields at the buffer start.
        let values =
            unsafe { slice::from_raw_parts(buffer.contents().cast::<Fp128>(), MESSAGE_LANES) };
        self.context.validate_inputs("booleanity message", values)?;
        Ok(std::array::from_fn(|index| values[index].into_jolt_field()))
    }

    fn execute_lazy(
        &mut self,
        challenge: Option<AkitaField>,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; MESSAGE_LANES], MetalError> {
        let next_width = if challenge.is_some() {
            self.branch_width * 2
        } else {
            self.branch_width
        };
        if next_width > MATERIALIZE_WIDTH {
            return Err(MetalError::InvalidBooleanityState(
                "lazy branch width exceeds the materialization point",
            ));
        }
        let source_elements = self.rows / next_width;
        self.validate_weights(source_elements / 2, e_in, e_out)?;
        let materialize = next_width == MATERIALIZE_WIDTH;
        let (e_out, tail_constant) = self.suffix_weights(e_in, e_out);
        write_fields(&self.buffers.e_in, self.e_in_capacity, e_in)?;
        write_fields(&self.buffers.e_out, self.e_out_capacity, e_out)?;
        if materialize {
            self.dense_fill.wait_and_validate()?;
        }
        let params = self.params(source_elements, e_in.len(), e_out.len(), materialize)?;
        if let Some(challenge) = challenge {
            let low = AkitaField::one() - challenge;
            self.branches = self
                .branches
                .chunks_exact(self.branch_width * CANONICAL_K)
                .flat_map(|t| {
                    t.iter()
                        .map(move |v| low * *v)
                        .chain(t.iter().map(move |v| challenge * *v))
                })
                .collect();
        }
        self.write_tables(next_width)?;

        let idx = next_width.trailing_zeros() as usize;
        let mut message = self.run_dispatch(
            e_out.len(),
            self.canonical_threads_per_threadgroup[idx],
            |encoder| {
                encoder.set_compute_pipeline_state(&self.canonical_pipelines[idx]);
                encoder.set_buffer(0, Some(self.buffers.rows.buffer()), 0);
                encoder.set_buffer(1, Some(&self.buffers.tables), 0);
                encoder.set_buffer(2, Some(&self.buffers.rho), 0);
                // Bind `dense_a` only on the materializing round so earlier rounds do not fault it.
                let dense = if materialize {
                    &self.buffers.dense_a
                } else {
                    &self.buffers.rho
                };
                encoder.set_buffer(3, Some(dense), 0);
                encoder.set_buffer(4, Some(&self.buffers.e_in), 0);
                encoder.set_buffer(5, Some(&self.buffers.e_out), 0);
                encoder.set_buffer(6, Some(&self.buffers.partial_a), 0);
                set_inline_bytes(encoder, 7, &params);
            },
        )?;
        if next_width >= 4 {
            let weight_sum = e_in.iter().copied().sum::<AkitaField>()
                * e_out.iter().copied().sum::<AkitaField>();
            message[0] -= self.quarter_rho_sq_total * weight_sum;
        }
        message[0] += tail_constant;
        self.branch_width = next_width;
        if materialize {
            self.dense = true;
            self.dense_elements = source_elements;
            self.dense_source_in_a = true;
            if let Some(suffix) = &mut self.constant_suffix {
                suffix.resident_prefix = 2 * e_in.len() * e_out.len();
            }
        }
        Ok(message)
    }

    fn execute_dense(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; MESSAGE_LANES], MetalError> {
        if self.dense_elements < 4 {
            return Err(MetalError::InvalidBooleanityState(
                "dense transition needs at least four elements",
            ));
        }
        self.validate_weights(self.dense_elements / 4, e_in, e_out)?;
        let (e_out, tail_constant) = self.suffix_weights(e_in, e_out);
        let bound_prefix = 2 * e_in.len() * e_out.len();
        if let Some(suffix) = &self.constant_suffix {
            let required = 2 * bound_prefix;
            if required > suffix.resident_prefix {
                let src = self
                    .dense_buffers()
                    .0
                    .contents()
                    .cast::<MaybeUninit<Fp128>>();
                for (poly, value) in suffix.values.iter().enumerate() {
                    let first = poly * self.dense_elements + suffix.resident_prefix;
                    // SAFETY: `required` is within the column and all prior commands completed.
                    let gap = unsafe {
                        slice::from_raw_parts_mut(src.add(first), required - suffix.resident_prefix)
                    };
                    gap.fill(MaybeUninit::new(Fp128::from_jolt_field(value)));
                }
            }
        }
        write_fields(&self.buffers.e_in, self.e_in_capacity, e_in)?;
        write_fields(&self.buffers.e_out, self.e_out_capacity, e_out)?;
        let params = self.params(self.dense_elements, e_in.len(), e_out.len(), false)?;
        let challenge = Fp128::from_jolt_field(&challenge);
        let (dispatch_groups, dense_threads) = if e_in.len() < SIMD_WIDTH {
            let threads = self.dense_threads_per_threadgroup;
            ((e_in.len() * e_out.len()).div_ceil(threads), threads)
        } else {
            (
                e_out.len(),
                e_in.len()
                    .clamp(SIMD_WIDTH, self.dense_threads_per_threadgroup),
            )
        };
        let (src_buf, dst_buf) = self.dense_buffers();
        let mut message = self.run_dispatch(dispatch_groups, dense_threads, |encoder| {
            encoder.set_compute_pipeline_state(&self.dense_pipeline);
            encoder.set_buffer(0, Some(src_buf), 0);
            encoder.set_buffer(1, Some(dst_buf), 0);
            encoder.set_buffer(2, Some(&self.buffers.rho), 0);
            encoder.set_buffer(3, Some(&self.buffers.e_in), 0);
            encoder.set_buffer(4, Some(&self.buffers.e_out), 0);
            encoder.set_buffer(5, Some(&self.buffers.partial_a), 0);
            set_inline_bytes(encoder, 6, &challenge);
            set_inline_bytes(encoder, 7, &params);
        })?;
        message[0] += tail_constant;
        self.dense_elements /= 2;
        self.dense_source_in_a = !self.dense_source_in_a;
        if let Some(suffix) = &mut self.constant_suffix {
            suffix.resident_prefix = bound_prefix;
        }
        Ok(message)
    }

    fn validate_weights(
        &self,
        expected: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(), MetalError> {
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(expected))?;
        if e_in.is_empty()
            || e_out.is_empty()
            || e_in.len() > self.e_in_capacity
            || e_out.len() > self.e_out_capacity
            || covered != expected
        {
            return Err(MetalError::BooleanityWeightShape { expected, covered });
        }
        Ok(())
    }

    fn params(
        &self,
        source_elements: usize,
        e_in_length: usize,
        e_out_length: usize,
        materialize: bool,
    ) -> Result<Params, MetalError> {
        validate_device_u32_offsets(
            self.rows,
            self.polys,
            if materialize || self.dense {
                source_elements
            } else {
                0
            },
        )?;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| MetalError::InputTooLong(v));
        Ok(Params {
            rows: to_u32(self.rows)?,
            polys: to_u32(self.polys)?,
            source_elements: to_u32(source_elements)?,
            e_in_length: to_u32(e_in_length)?,
            e_out_length: to_u32(e_out_length)?,
            materialize: u32::from(materialize),
            canonical_counts: (self.canonical_layout.n_bc as u32)
                | ((self.canonical_layout.n_ram as u32) << 16),
            reserved: 0,
        })
    }

    fn dense_buffers(&self) -> (&Buffer, &Buffer) {
        if self.dense_source_in_a {
            (&self.buffers.dense_a, &self.buffers.dense_b)
        } else {
            (&self.buffers.dense_b, &self.buffers.dense_a)
        }
    }
}

pub(super) fn write_fields(
    buffer: &Buffer,
    capacity: usize,
    values: &[AkitaField],
) -> Result<(), MetalError> {
    if values.len() > capacity {
        return Err(MetalError::BooleanityStorageLength {
            name: "field buffer",
            expected: capacity,
            got: values.len(),
        });
    }
    // SAFETY: `buffer` holds `capacity` Fp128 elements and no GPU command uses it during writes.
    let output = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), capacity) };
    for (dst, src) in output.iter_mut().zip(values) {
        *dst = Fp128::from_jolt_field(src);
    }
    Ok(())
}

fn validate_device_u32_offsets(
    rows: usize,
    polys: usize,
    dense_elements: usize,
) -> Result<(), MetalError> {
    for (a, b, err_val) in [
        (BOOLEANITY_SOURCE_WORDS, rows, rows),
        (polys, dense_elements, dense_elements),
    ] {
        let _ = a
            .checked_mul(b)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(MetalError::InputTooLong(err_val))?;
    }
    Ok(())
}

pub(super) fn byte_length<T>(elements: usize) -> Result<u64, MetalError> {
    elements
        .checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(MetalError::InputTooLong(elements))
}

const _: () = assert!(size_of::<BooleanityRow>() == 40);
const _: () = assert!(BOOLEANITY_SOURCE_ROW_BYTES == 40);
const _: () = assert!(size_of::<Params>() == 32);

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;
    use jolt_field::Ring as _;

    fn canonical_selectors(n_bc: usize, n_ram: usize) -> Vec<BooleanitySelector> {
        (0..32)
            .rev()
            .map(|c| BooleanitySelector::Lookup { shift: 4 * c })
            .chain((0..n_bc).rev().map(|c| BooleanitySelector::Bytecode {
                shift: (4 * c) as u32,
            }))
            .chain((0..n_ram).rev().map(|c| BooleanitySelector::Ram {
                shift: (4 * c) as u32,
            }))
            .collect()
    }

    fn next_u64(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *seed
    }

    fn mixed_fields(len: usize, seed: &mut u64) -> Vec<AkitaField> {
        (0..len)
            .map(|i| match i % 5 {
                0 => AkitaField::zero(),
                1 => AkitaField::one(),
                2 => -AkitaField::one(),
                _ => -AkitaField::from_u64(next_u64(seed).wrapping_add(1)),
            })
            .collect()
    }

    fn build_cpu_tables(
        raw_rows: &[BooleanityRow],
        selectors: &[BooleanitySelector],
        base_tables: &[AkitaField],
    ) -> Vec<Vec<AkitaField>> {
        selectors
            .iter()
            .enumerate()
            .map(|(p, &sel)| {
                raw_rows
                    .iter()
                    .map(|&row| {
                        let w = row.words();
                        let hot = match sel {
                            BooleanitySelector::Lookup { shift } => Some(
                                ((if shift < 64 { w[0] } else { w[1] } >> (shift & 63)) & 0xf)
                                    as usize,
                            ),
                            BooleanitySelector::Bytecode { shift } => {
                                let v = w[4] & PACKED_PC_MASK;
                                (v != 0).then(|| (((v - 1) >> shift) & 0xf) as usize)
                            }
                            BooleanitySelector::Ram { shift } => {
                                let v = w[2] & INSTRUCTION_SOURCE_RAM_MASK;
                                (v != 0).then(|| (((v - 1) >> shift) & 0xf) as usize)
                            }
                        };
                        hot.map_or_else(AkitaField::zero, |h| base_tables[p * 16 + h])
                    })
                    .collect()
            })
            .collect()
    }

    fn eval_cpu_booleanity(
        tables: &[Vec<AkitaField>],
        rho: &[AkitaField],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> [AkitaField; MESSAGE_LANES] {
        let (mut constant, mut leading) = (AkitaField::zero(), AkitaField::zero());
        for (x_out, &eo) in e_out.iter().enumerate() {
            let (mut bc, mut bl) = (AkitaField::zero(), AkitaField::zero());
            for (x_in, &ei) in e_in.iter().enumerate() {
                let pair = x_out * e_in.len() + x_in;
                let (mut cl, mut ll) = (AkitaField::zero(), AkitaField::zero());
                for (p, &r) in rho.iter().enumerate() {
                    let (h0, h1) = (tables[p][2 * pair], tables[p][2 * pair + 1]);
                    let d = h1 - h0;
                    cl += h0 * (h0 - r);
                    ll += d * d;
                }
                bc += ei * cl;
                bl += ei * ll;
            }
            constant += eo * bc;
            leading += eo * bl;
        }
        [constant, leading]
    }

    fn check_rounds(
        seq: &mut BooleanitySequence,
        cpu_tables: &mut [Vec<AkitaField>],
        rho: &[AkitaField],
        schedules: &[(usize, usize)],
        challenges: &[AkitaField],
        seed: &mut u64,
    ) {
        for (round, &(e_in_len, e_out_len)) in schedules.iter().enumerate() {
            let (e_in, e_out) = (mixed_fields(e_in_len, seed), mixed_fields(e_out_len, seed));
            let gpu = if round == 0 {
                seq.message(&e_in, &e_out).unwrap()
            } else {
                let r = challenges[round - 1];
                for poly in cpu_tables.iter_mut() {
                    *poly = poly
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p[0] + r * (p[1] - p[0]))
                        .collect();
                }
                seq.bind_and_message(r, &e_in, &e_out).unwrap()
            };
            assert_eq!(
                gpu,
                eval_cpu_booleanity(cpu_tables, rho, &e_in, &e_out),
                "round {round}"
            );
            if seq.is_dense() {
                let mut dense = vec![AkitaField::zero(); rho.len() * seq.current_elements()];
                seq.read_current_tables(&mut dense).unwrap();
                let expected: Vec<_> = cpu_tables.iter().flatten().copied().collect();
                assert_eq!(dense, expected, "dense readback round {round}");
            }
        }
    }

    #[test]
    fn resident_rows_reject_a_different_device_registry() {
        let context = SolinasMetal::for_akita().unwrap();
        let rows = context
            .prepare_booleanity_rows(&[BooleanityRow::default(); 32])
            .unwrap();
        let (expected, got) = (
            rows.device_registry_id(),
            rows.device_registry_id().wrapping_add(1),
        );
        let wrong = BooleanityRows(Arc::new(BooleanityRowsInner {
            buffer: rows.buffer().clone(),
            len: rows.len(),
            device_registry_id: got,
        }));
        assert!(matches!(
            context.prepare_booleanity_sequence_with_rows(
                wrong,
                BooleanityRelation {
                    selectors: &[],
                    base_tables: &[],
                    rho: &[],
                    k: 16,
                },
                4,
                4,
                BooleanitySequenceConfig::default(),
            ),
            Err(MetalError::BooleanityRowsDevice { expected: e, got: g }) if e == expected && g == got
        ));
    }

    #[test]
    fn non_canonical_layouts_and_u32_offset_overflows_are_rejected() {
        let mut bad_order = canonical_selectors(2, 2);
        bad_order.swap(32, 34);
        let mut bad_shift = canonical_selectors(2, 2);
        bad_shift.swap(0, 1);
        for (sel, k) in [
            (canonical_selectors(14, 8), 8),
            (canonical_selectors(15, 0), 16),
            (canonical_selectors(0, 9), 16),
            (bad_order.clone(), 16),
            (bad_shift, 16),
        ] {
            assert_eq!(detect_canonical_layout(&sel, k), None);
        }

        assert!(validate_device_u32_offsets(1 << 27, 41, 1 << 23).is_ok());
        assert!(matches!(
            validate_device_u32_offsets(1 << 30, 40, 1 << 26),
            Err(MetalError::InputTooLong(r)) if r == (1 << 30)
        ));
        assert!(matches!(
            validate_device_u32_offsets(1 << 28, 40, 1 << 27),
            Err(MetalError::InputTooLong(e)) if e == (1 << 27)
        ));

        let context = SolinasMetal::for_akita().unwrap();
        let resident = context
            .prepare_booleanity_rows(&[BooleanityRow::default(); 32])
            .unwrap();
        let make = |sel: &[BooleanitySelector]| {
            context.prepare_booleanity_sequence_with_rows(
                resident.clone(),
                BooleanityRelation {
                    selectors: sel,
                    base_tables: &vec![AkitaField::one(); sel.len() * 16],
                    rho: &vec![AkitaField::one(); sel.len()],
                    k: 16,
                },
                4,
                4,
                BooleanitySequenceConfig::default(),
            )
        };
        assert!(matches!(
            make(&bad_order),
            Err(MetalError::InvalidBooleanitySelector)
        ));
        let mut seq = make(&canonical_selectors(4, 4)).unwrap();
        assert!(seq.params(1 << 27, 1, 1, false).is_ok());
        assert!(
            matches!(seq.params(1 << 27, 1, 1, true), Err(MetalError::InputTooLong(e)) if e == (1 << 27))
        );
        seq.rows = 1 << 30;
        assert!(
            matches!(seq.params(1 << 26, 1, 1, false), Err(MetalError::InputTooLong(r)) if r == (1 << 30))
        );
    }

    #[test]
    fn canonical_lazy_suffix_edge_shapes_and_packed_dense_rounds_match_cpu_oracle() {
        let context = SolinasMetal::for_akita().unwrap();
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let run_case = |seed: &mut u64,
                        n_bc: usize,
                        n_ram: usize,
                        raw_rows: &[BooleanityRow],
                        e_in_cap: usize,
                        e_out_cap: usize,
                        suffix_at: Option<usize>,
                        schedules: &[(usize, usize)],
                        challenges: &[AkitaField]| {
            let sel = canonical_selectors(n_bc, n_ram);
            let bt = mixed_fields(sel.len() * 16, seed);
            let rho = mixed_fields(sel.len(), seed);
            let mut cpu = build_cpu_tables(raw_rows, &sel, &bt);
            let mut seq = context
                .prepare_booleanity_sequence_with_rows(
                    context.prepare_booleanity_rows(raw_rows).unwrap(),
                    BooleanityRelation {
                        selectors: &sel,
                        base_tables: &bt,
                        rho: &rho,
                        k: 16,
                    },
                    e_in_cap,
                    e_out_cap,
                    BooleanitySequenceConfig::default(),
                )
                .unwrap();
            if let Some(first) = suffix_at {
                let tail: Vec<_> = cpu.iter().map(|c| c[first]).collect();
                let lane = tail.iter().zip(&rho).map(|(&t, &r)| t * (t - r)).sum();
                seq.set_constant_suffix(first, lane, &tail);
            }
            check_rounds(&mut seq, &mut cpu, &rho, schedules, challenges, seed);
        };

        let first_const = 20_481;
        let raw_rows: Vec<_> = (0..32_768usize)
            .map(|i| {
                if i >= first_const {
                    BooleanityRow::new(0x1823_4567_89ab_cdef, Some(0x345), None, 0).unwrap()
                } else {
                    let hi = if i < 6144 { next_u64(&mut seed) } else { 0 };
                    let lookup = (u128::from(hi) << 64) | u128::from(next_u64(&mut seed));
                    BooleanityRow::new(
                        lookup,
                        (i % 3 != 0).then(|| next_u64(&mut seed) & 0xfff),
                        (i >= 2048 && i % 4 != 0).then(|| next_u64(&mut seed) & 0xfffff),
                        0,
                    )
                    .unwrap()
                }
            })
            .collect();
        let p1 = -AkitaField::one();
        run_case(
            &mut seed,
            3,
            5,
            &raw_rows,
            64,
            256,
            Some(first_const),
            &[
                (64, 256),
                (64, 128),
                (64, 64),
                (64, 32),
                (64, 16),
                (32, 16),
                (16, 16),
                (8, 16),
                (4, 16),
                (2, 16),
                (1, 16),
                (1, 8),
                (1, 4),
                (1, 2),
                (1, 1),
            ],
            &[
                AkitaField::zero(),
                AkitaField::one(),
                p1,
                AkitaField::zero(),
                AkitaField::one(),
                -AkitaField::from_u64(0xdead_beef_cafe_babe),
                p1,
                AkitaField::from_u64(42),
                AkitaField::zero(),
                AkitaField::one(),
                AkitaField::from_u64(777),
                p1,
                AkitaField::from_u64(13_579),
                AkitaField::zero(),
            ],
        );

        let edge_ch: Vec<_> = (0..4)
            .map(|_| -AkitaField::from_u64(next_u64(&mut seed).wrapping_add(1)))
            .collect();
        for (n_bc, n_ram, e_in_cap, e_out_cap) in [(0, 0, 8, 4), (3, 4, 1, 32)] {
            let sched: Vec<_> = [1, 2, 4, 8, 16]
                .into_iter()
                .map(|w| {
                    let pairs = 32 / w;
                    let ei = e_in_cap.min(pairs);
                    (ei, pairs / ei)
                })
                .collect();
            run_case(
                &mut seed,
                n_bc,
                n_ram,
                &raw_rows[..64],
                e_in_cap,
                e_out_cap,
                None,
                &sched,
                &edge_ch,
            );
        }
    }
}
