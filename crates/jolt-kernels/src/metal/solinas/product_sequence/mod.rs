use crate::metal::solinas::PipelineConstant;
use std::any::Any;
use std::sync::{Arc, Mutex};
use std::{mem::size_of, slice};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::{One, Prime128Offset6A23801F as AkitaField, Zero};
use metal::{
    objc::rc::autoreleasepool, Buffer, ComputePipelineState, MTLResourceOptions, MTLSize, NSRange,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    address_sequence::ResidentLookupIndexPlane, allocate_buffer, commit_command_buffer,
    create_blit_encoder, create_command_buffer, create_compute_encoder, encode_column_reductions,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, PendingFill, PipelineLimits,
    SolinasMetal,
};

const PRODUCT_SEQUENCE_SIMD_WIDTH: usize = 32;
const MESSAGE_DEFAULT_SIMDGROUPS: usize = 4;
const TRANSITION_DEFAULT_SIMDGROUPS: usize = 2;
const MESSAGE_PIPELINE: &str = "solinas_product_sequence_message";
const TRANSITION_PIPELINE: &str = "solinas_product_sequence_fused_transition";
const REDUCE_PIPELINE: &str = "solinas_product_sequence_reduce";
const GATHER_MESSAGE_PIPELINE: &str = "solinas_product_sequence_gather_message";
const GATHER_TRANSITION_PIPELINE: &str = "solinas_product_sequence_gather_fused_transition";
const GATHER_FACTORS: usize = 9;
const FUSED_GATHER_MESSAGE_PIPELINE: &str = "solinas_product_sequence_fused_gather_message";
const FUSED_GATHER_HYBRID_TRANSITION_PIPELINE: &str =
    "solinas_product_sequence_fused_gather_hybrid_transition";
const FUSED_GATHER_HYBRID_R2_PIPELINE: &str = "solinas_product_sequence_fused_gather_hybrid_r2";
const GATHER_TABLE_ELEMENTS: usize = 256 + (GATHER_FACTORS - 1) * 65536;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProductSequenceConfig {
    pub message_threads_per_threadgroup: Option<usize>,
    pub transition_threads_per_threadgroup: Option<usize>,
}

impl Default for ProductSequenceConfig {
    fn default() -> Self {
        Self {
            message_threads_per_threadgroup: Some(
                PRODUCT_SEQUENCE_SIMD_WIDTH * MESSAGE_DEFAULT_SIMDGROUPS,
            ),
            transition_threads_per_threadgroup: Some(
                PRODUCT_SEQUENCE_SIMD_WIDTH * TRANSITION_DEFAULT_SIMDGROUPS,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProductSequenceMode {
    Message,
    FusedTransition,
}

impl ProductSequenceMode {
    const fn minimum_elements(self) -> usize {
        match self {
            Self::Message => 2,
            Self::FusedTransition => 4,
        }
    }

    const fn message_pairs(self, source_elements: usize) -> usize {
        match self {
            Self::Message => source_elements / 2,
            Self::FusedTransition => source_elements / 4,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ProductSequenceParams {
    pub(super) source_elements: u32,
    pub(super) e_in_length: u32,
    pub(super) e_out_length: u32,
    pub(super) _reserved: u32,
}

pub(super) fn check_simd32(
    pipeline: &'static str,
    limits: PipelineLimits,
) -> Result<(), MetalError> {
    if limits.thread_execution_width != PRODUCT_SEQUENCE_SIMD_WIDTH {
        return Err(MetalError::UnsupportedProductSequenceExecutionWidth {
            pipeline,
            expected: PRODUCT_SEQUENCE_SIMD_WIDTH,
            got: limits.thread_execution_width,
        });
    }
    Ok(())
}

fn validate_compact_bind_limits(
    pipeline: &'static str,
    limits: PipelineLimits,
    requested_threads: usize,
) -> Result<usize, MetalError> {
    check_simd32(pipeline, limits)?;
    SolinasMetal::resolve_threadgroup_width(Some(requested_threads), limits)
}

fn buffer_bytes(elements: usize) -> Result<u64, MetalError> {
    let bytes = elements
        .checked_mul(size_of::<Fp128>())
        .ok_or(MetalError::InputTooLong(elements))?;
    u64::try_from(bytes).map_err(|_| MetalError::InputTooLong(elements))
}

fn table_pair_bytes(
    factors: usize,
    elements_per_table: usize,
) -> Result<(usize, u64, u64), MetalError> {
    let table_elements = factors
        .checked_mul(elements_per_table)
        .ok_or(MetalError::InputTooLong(elements_per_table))?;
    Ok((
        table_elements,
        buffer_bytes(table_elements)?,
        buffer_bytes(table_elements / 2)?,
    ))
}

struct ProductSequenceBuffers {
    tables_a: Buffer,
    tables_b: Buffer,
    e_in: Buffer,
    e_out: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
}

/// Tables 0 and 2 of a fused gathered sequence as sums of weighted equality
/// polynomials: each term is a `(high, low)` table pair whose product at
/// `(cycle >> low_bits, cycle & mask)` is the term's value at `cycle`.
pub(crate) struct FusedEqTerms<'a> {
    pub(crate) low_bits: usize,
    /// Table 0's terms.
    pub(crate) first: &'a [(Vec<AkitaField>, Vec<AkitaField>)],
    /// Added to table 0 at cycle zero.
    pub(crate) first_excess: AkitaField,
    /// Table 2's terms.
    pub(crate) second: &'a [(Vec<AkitaField>, Vec<AkitaField>)],
}

impl FusedEqTerms<'_> {
    /// The term tables at a common power-of-two span followed by the excess,
    /// and the shader's packed layout word above its 5 chunk-width bits.
    fn device_layout(&self, cycles: usize) -> Result<(Vec<AkitaField>, u32), MetalError> {
        let invalid = || MetalError::InvalidProductSequenceTableLength {
            minimum: 4,
            got: cycles,
        };
        let high_bits = (cycles.ilog2() as usize)
            .checked_sub(self.low_bits)
            .ok_or_else(invalid)?;
        let span_bits = high_bits.max(self.low_bits);
        let terms = self.first.len() + self.second.len();
        if self.first.len() > 15
            || self.second.len() > 15
            || span_bits > 31
            || self
                .first
                .iter()
                .chain(self.second)
                .any(|(high, low)| high.len() != 1 << high_bits || low.len() != 1 << self.low_bits)
        {
            return Err(invalid());
        }
        let span = 1usize << span_bits;
        let mut values = vec![AkitaField::default(); 2 * terms * span + 1];
        for (term, (high, low)) in self.first.iter().chain(self.second).enumerate() {
            values[2 * term * span..][..high.len()].copy_from_slice(high);
            values[(2 * term + 1) * span..][..low.len()].copy_from_slice(low);
        }
        values[2 * terms * span] = self.first_excess;
        let layout = (self.low_bits as u32) << 5
            | (self.first.len() as u32) << 10
            | (self.second.len() as u32) << 14
            | (span_bits as u32) << 18;
        Ok((values, layout))
    }
}

/// Stores the bytecode index with the increment sign in bit 31, and the increment magnitude in a separate buffer.
#[derive(Clone)]
pub(crate) struct FusedColumns {
    packed: Buffer,
    magnitudes: Buffer,
    cycles: usize,
}

impl FusedColumns {
    pub(crate) fn metal_buffers(&self) -> (&Buffer, &Buffer, usize) {
        (&self.packed, &self.magnitudes, self.cycles)
    }
}

/// Single-slot pool of resident `(tables_a, tables_b)` buffers reused across
/// disjoint stages within a proof and across proofs on the same backend.
#[derive(Clone, Default)]
pub(crate) struct ProductTablesPool(Arc<Mutex<Option<(Buffer, Buffer)>>>);

struct ProductTablesLease {
    buffers: Option<(Buffer, Buffer)>,
    pool: ProductTablesPool,
}

impl Drop for ProductTablesLease {
    fn drop(&mut self) {
        let Some(buffers) = self.buffers.take() else {
            return;
        };
        if let Ok(mut slot) = self.pool.0.lock() {
            if slot.as_ref().is_none_or(|(a, b)| {
                buffers.0.length() >= a.length() && buffers.1.length() >= b.length()
            }) {
                *slot = Some(buffers);
            }
        }
    }
}

impl ProductTablesPool {
    fn checkout(
        &self,
        larger_bytes: u64,
        smaller_bytes: u64,
        clear_undersized: bool,
    ) -> Option<(Buffer, Buffer, Arc<dyn Any + Send + Sync>)> {
        let mut slot = self.0.lock().ok()?;
        if !slot
            .as_ref()
            .is_some_and(|(a, b)| a.length() >= larger_bytes && b.length() >= smaller_bytes)
        {
            if clear_undersized {
                *slot = None;
            }
            return None;
        }
        let (a, b) = slot.take()?;
        let lease = self.bind_lease(&a, &b);
        Some((a, b, lease))
    }

    fn bind_lease(&self, tables_a: &Buffer, tables_b: &Buffer) -> Arc<dyn Any + Send + Sync> {
        Arc::new(ProductTablesLease {
            buffers: Some((tables_a.clone(), tables_b.clone())),
            pool: self.clone(),
        })
    }

    pub(crate) fn is_populated(&self) -> bool {
        self.0.lock().is_ok_and(|slot| slot.is_some())
    }
}

/// Declared ahead of buffers and `_lease` so an unconsumed drop drains `fill` first.
pub(crate) struct PrefaultedProductTables {
    fill: PendingFill,
    tables_a: Buffer,
    tables_b: Buffer,
    _lease: Option<Arc<dyn Any + Send + Sync>>,
}

#[cfg(feature = "allocative")]
impl Allocative for PrefaultedProductTables {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_storage"),
            (self.tables_a.length() + self.tables_b.length()) as usize,
        );
        visitor.exit();
    }
}

impl PrefaultedProductTables {
    #[cfg(test)]
    pub(crate) fn into_buffers(mut self) -> Result<(Buffer, Buffer), MetalError> {
        self.fill.wait_and_validate()?;
        Ok((self.tables_a, self.tables_b))
    }

    pub(in crate::metal::solinas) fn fits(&self, larger_bytes: u64, smaller_bytes: u64) -> bool {
        self.tables_a.length() >= larger_bytes && self.tables_b.length() >= smaller_bytes
    }

    /// Tuple order ensures reverse local drop drains `PendingFill` before releasing lease/buffers.
    pub(in crate::metal::solinas) fn into_parts(self) -> PrefaultedProductParts {
        (self._lease, self.tables_a, self.tables_b, self.fill)
    }
}

pub(in crate::metal::solinas) type PrefaultedProductParts = (
    Option<Arc<dyn Any + Send + Sync>>,
    Buffer,
    Buffer,
    PendingFill,
);

pub(crate) struct GatheredProductInput<'a> {
    pub(crate) plane: &'a ResidentLookupIndexPlane,
    pub(crate) claim_bytes: GatherClaimBytes,
    pub(crate) e_in: &'a [AkitaField],
    pub(crate) e_out: &'a [AkitaField],
    pub(crate) constant_suffix: Option<(usize, u8, u128)>,
}

pub(crate) type FactorPrefix = (Vec<AkitaField>, [AkitaField; 2]);

pub(crate) struct SpareProductTables {
    tables_a: Buffer,
    tables_b: Buffer,
    _lease: Option<Arc<dyn Any + Send + Sync>>,
}

#[cfg(feature = "allocative")]
impl Allocative for SpareProductTables {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_storage"),
            (self.tables_a.length() + self.tables_b.length()) as usize,
        );
        visitor.exit();
    }
}

impl SpareProductTables {
    pub(crate) fn for_tables(
        self,
        factors: usize,
        elements_per_table: usize,
    ) -> Option<PrefaultedProductTables> {
        let larger = buffer_bytes(factors.checked_mul(elements_per_table)?).ok()?;
        (self.tables_a.length() >= larger && self.tables_b.length() >= larger / 2).then_some(
            PrefaultedProductTables {
                fill: PendingFill::none(),
                tables_a: self.tables_a,
                tables_b: self.tables_b,
                _lease: self._lease,
            },
        )
    }
}

pub struct ProductSequence {
    /// Declared ahead of `buffers` and `_lease` so an early drop drains `pending_fill` first.
    pending_fill: PendingFill,
    /// Declared ahead of `buffers` and `_lease` so an early drop aborts and drains the pair first.
    stage2_pair: Option<Stage2PairAttachment>,
    context: SolinasMetal,
    message_pipeline: ComputePipelineState,
    transition_pipeline: ComputePipelineState,
    reduction_pipeline: ComputePipelineState,
    reduction_limits: PipelineLimits,
    buffers: ProductSequenceBuffers,
    message_threads_per_threadgroup: usize,
    transition_threads_per_threadgroup: usize,
    initial_elements: usize,
    current_elements: usize,
    e_in_capacity: usize,
    e_out_capacity: usize,
    source_in_a: bool,
    factors: usize,
    gather: Option<GatherSource>,
    constant_suffix: Option<ProductConstantSuffix>,
    outer_pair_suffix: Option<OuterPairSuffix>,
    bytecode_prefix: Option<usize>,
    /// Compact RV64 14-bit `u16` guard keys in factor 0 until round 3 expands dense tables.
    compact_outer: Option<CompactOuterGuard>,
    resident: bool,
    _lease: Option<Arc<dyn Any + Send + Sync>>,
}

const OUTER_GUARD_RV64_SPLIT: usize = 1 << 7;
const OUTER_GUARD_RV64_BIND_R1_PIPELINE: &str = "solinas_stage1_rv64_compact_bind_r1";
const OUTER_GUARD_RV64_BIND_R2_PIPELINE: &str = "solinas_stage1_rv64_compact_bind_r2";
const OUTER_GUARD_RV64_BIND_R3_PIPELINE: &str = "solinas_stage1_rv64_compact_bind_r3";

enum CompactOuterGuard {
    Unbound(Box<Rv64CompactOuterGuard>),
    BoundOne(Rv64BoundOuterGuard),
    BoundTwo(Rv64BoundTwoOuterGuard),
}

struct Rv64CompactOuterGuard {
    prefix: u32,
    constant: [AkitaField; 2],
    coefficients: [[AkitaField; 2]; 14],
    tail_pairs: [[AkitaField; 2]; 2],
}

struct Rv64BoundOuterGuard {
    prefix: u32,
    cycles: usize,
    tail_az: AkitaField,
    tail_bz: AkitaField,
}

struct Rv64BoundTwoOuterGuard {
    bound1: Rv64BoundOuterGuard,
    r2: AkitaField,
}

fn rv64_guards_slice(tables_a: &Buffer, cycles: usize, prefix: u32) -> &[u16] {
    let prefix = (prefix as usize).min(cycles);
    // SAFETY: `fill_outer_tables` wrote `prefix` `u16` guard keys at `tables_a + cycles`.
    unsafe {
        slice::from_raw_parts(
            tables_a
                .contents()
                .cast::<Fp128>()
                .add(cycles)
                .cast::<u16>(),
            prefix,
        )
    }
}

fn fill_rv64_subset_table<T: Copy>(table: &mut [T], coeffs: &[T], add: impl Fn(T, T) -> T) {
    for (bit, &coeff) in coeffs.iter().enumerate() {
        let on = 1usize << bit;
        for prior in 0..on {
            table[on + prior] = add(table[prior], coeff);
        }
    }
}

impl Rv64CompactOuterGuard {
    fn eval_az(&self, tables_a: &Buffer, cycles: usize, output: &mut [AkitaField]) {
        let mut low = [[AkitaField::zero(); 2]; OUTER_GUARD_RV64_SPLIT];
        let mut high = [[AkitaField::zero(); 2]; OUTER_GUARD_RV64_SPLIT];
        low[0] = self.constant;
        let add_pair = |a: [AkitaField; 2], b: [AkitaField; 2]| [a[0] + b[0], a[1] + b[1]];
        fill_rv64_subset_table(&mut low, &self.coefficients[..7], add_pair);
        fill_rv64_subset_table(&mut high, &self.coefficients[7..], add_pair);
        let guards = rv64_guards_slice(tables_a, cycles, self.prefix);
        for (&key, dst) in guards.iter().zip(output.as_chunks_mut::<2>().0) {
            let (lo, hi) = (low[(key & 127) as usize], high[(key >> 7) as usize]);
            *dst = [lo[0] + hi[0], lo[1] + hi[1]];
        }
        for dst in output[2 * guards.len()..2 * cycles].as_chunks_mut::<2>().0 {
            *dst = self.tail_pairs[0];
        }
    }

    fn bind(&self, tables_a: &Buffer, cycles: usize, challenge: AkitaField) -> Rv64BoundOuterGuard {
        let bind = |[a, b]: [AkitaField; 2]| a + challenge * (b - a);
        let coeffs = self.coefficients.map(bind);
        let mut values = [AkitaField::zero(); 2 * OUTER_GUARD_RV64_SPLIT + 2];
        values[0] = bind(self.constant);
        fill_rv64_subset_table(
            &mut values[..OUTER_GUARD_RV64_SPLIT],
            &coeffs[..7],
            |a, b| a + b,
        );
        fill_rv64_subset_table(
            &mut values[OUTER_GUARD_RV64_SPLIT..2 * OUTER_GUARD_RV64_SPLIT],
            &coeffs[7..],
            |a, b| a + b,
        );
        let tail = 2 * OUTER_GUARD_RV64_SPLIT;
        values[tail] = bind(self.tail_pairs[0]);
        values[tail + 1] = bind(self.tail_pairs[1]);
        // SAFETY: RV64 admission enforces `cycles >= cycles / 8 + 1286` and `cycles % 8 == 0`,
        // keeping `tables_a + cycles + cycles / 8` disjoint from guards and dense `Bz`.
        let lookup = unsafe {
            slice::from_raw_parts_mut(
                tables_a.contents().cast::<Fp128>().add(cycles + cycles / 8),
                values.len(),
            )
        };
        for (out, value) in lookup.iter_mut().zip(&values) {
            *out = Fp128::from_jolt_field(value);
        }
        Rv64BoundOuterGuard {
            prefix: self.prefix,
            cycles,
            tail_az: values[tail],
            tail_bz: values[tail + 1],
        }
    }
}

impl Rv64BoundOuterGuard {
    fn read_guards_and_lookup<'a>(&self, tables_a: &'a Buffer) -> (&'a [u16], Vec<AkitaField>) {
        let guards = rv64_guards_slice(tables_a, self.cycles, self.prefix);
        // SAFETY: `tables_a + cycles + cycles / 8` holds the 256-entry bound lookup written before round 1.
        let lookup = unsafe {
            slice::from_raw_parts(
                tables_a
                    .contents()
                    .cast::<Fp128>()
                    .add(self.cycles + self.cycles / 8),
                2 * OUTER_GUARD_RV64_SPLIT,
            )
        };
        (guards, lookup.iter().map(|v| v.into_jolt_field()).collect())
    }

    fn eval_at(guards: &[u16], lookup: &[AkitaField], tail_az: AkitaField, t: usize) -> AkitaField {
        guards.get(t).map_or(tail_az, |&key| {
            lookup[(key & 127) as usize] + lookup[OUTER_GUARD_RV64_SPLIT + (key >> 7) as usize]
        })
    }
}

impl CompactOuterGuard {
    fn eval_az(&self, tables_a: &Buffer, n: usize, output: &mut [AkitaField]) {
        match self {
            Self::Unbound(g) => g.eval_az(tables_a, n / 2, &mut output[..n]),
            Self::BoundOne(g) => {
                let (guards, lookup) = g.read_guards_and_lookup(tables_a);
                for (t, dst) in output[..g.cycles].iter_mut().enumerate() {
                    *dst = Rv64BoundOuterGuard::eval_at(guards, &lookup, g.tail_az, t);
                }
            }
            Self::BoundTwo(g) => {
                let (guards, lookup) = g.bound1.read_guards_and_lookup(tables_a);
                for (u, dst) in output[..g.bound1.cycles / 2].iter_mut().enumerate() {
                    let a0 = Rv64BoundOuterGuard::eval_at(guards, &lookup, g.bound1.tail_az, 2 * u);
                    let a1 =
                        Rv64BoundOuterGuard::eval_at(guards, &lookup, g.bound1.tail_az, 2 * u + 1);
                    *dst = a0 + g.r2 * (a1 - a0);
                }
            }
        }
    }

    fn materialize_dense(&self, tables_a: &Buffer, tables_b: &Buffer, n: usize) {
        let mut az = vec![AkitaField::zero(); n];
        self.eval_az(tables_a, n, &mut az);
        let (dst, bz_fill) = match self {
            Self::Unbound(_) => (tables_a, None),
            Self::BoundOne(g) => (tables_b, Some(((g.prefix as usize).min(n), g.tail_bz))),
            Self::BoundTwo(g) => (
                tables_a,
                Some((
                    (g.bound1.prefix as usize)
                        .min(g.bound1.cycles)
                        .div_ceil(2)
                        .min(n),
                    g.bound1.tail_bz,
                )),
            ),
        };
        let _ = write_akita_fields(dst, n, &az);
        if let Some((prefix, tail_bz)) = bz_fill {
            // SAFETY: `dst[n + prefix..2 * n]` holds the Bz suffix, disjoint from `dst[..n]` and `tables_a[cycles..]`.
            unsafe {
                slice::from_raw_parts_mut(
                    dst.contents().cast::<Fp128>().add(n + prefix),
                    n - prefix,
                )
                .fill(Fp128::from_jolt_field(&tail_bz));
            }
        }
    }

    fn advance(
        self,
        tables_a: &Buffer,
        n: usize,
        challenge: AkitaField,
    ) -> (u32, &'static str, Option<Self>) {
        match self {
            Self::Unbound(g) => (
                g.prefix,
                OUTER_GUARD_RV64_BIND_R1_PIPELINE,
                Some(Self::BoundOne(g.bind(tables_a, n / 2, challenge))),
            ),
            Self::BoundOne(g) => (
                g.prefix,
                OUTER_GUARD_RV64_BIND_R2_PIPELINE,
                Some(Self::BoundTwo(Rv64BoundTwoOuterGuard {
                    bound1: g,
                    r2: challenge,
                })),
            ),
            Self::BoundTwo(g) => {
                let one = AkitaField::one();
                let weights = [
                    (one - challenge) * (one - g.r2),
                    (one - challenge) * g.r2,
                    challenge * (one - g.r2),
                    challenge * g.r2,
                ];
                let base_off = g.bound1.cycles + g.bound1.cycles / 8;
                let (_, lookup_fields) = g.bound1.read_guards_and_lookup(tables_a);
                // SAFETY: slots `258..1286` after the `u16` guards are disjoint from guards,
                // `lookup[0..258]`, and round-2's `Bz` output in `tables_a[..cycles]`.
                let dst = unsafe {
                    slice::from_raw_parts_mut(
                        tables_a.contents().cast::<Fp128>().add(base_off + 258),
                        4 * 256 + 4,
                    )
                };
                for (slot, &w) in weights.iter().enumerate() {
                    for (i, &val) in lookup_fields.iter().enumerate() {
                        dst[slot * 256 + i] = Fp128::from_jolt_field(&(w * val));
                    }
                    dst[4 * 256 + slot] = Fp128::from_jolt_field(&(w * g.bound1.tail_az));
                }
                (g.bound1.prefix, OUTER_GUARD_RV64_BIND_R3_PIPELINE, None)
            }
        }
    }
}

struct OuterPairSuffix {
    active_elements: usize,
    tail_pairs: [[AkitaField; 2]; 2],
}

/// Trailing constant suffix of every factor table in a plain-product sequence:
/// indices `>= active_elements` logically hold `tail_values[factor]`, and when
/// `gather` is `None` only indices `< active_elements` are guaranteed
/// materialized in the current dense source buffer.
struct ProductConstantSuffix {
    active_elements: usize,
    tail_values: Vec<AkitaField>,
    tail_product: AkitaField,
}

/// One first-factor lookup index per cycle, stored as a byte in device-visible memory.
pub(crate) struct GatherClaimBytes {
    buffer: Buffer,
    cycles: usize,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

#[derive(Clone, Copy)]
struct ProductSequenceShape {
    dense_elements: usize,
    initial_elements: usize,
    factors: usize,
    e_in_capacity: usize,
    e_out_capacity: usize,
}

#[derive(Clone, Copy)]
struct FusedEqPrebind {
    cycles: usize,
    low_bits: usize,
    terms: usize,
    span: usize,
}

const FUSED_RA_PAIR_MAX_CHUNK_BITS: usize = 4;
const FUSED_LAYOUT_PAIR01_BIT: u32 = 1 << 23;
const FUSED_LAYOUT_PAIR_BIND_BIT: u32 = 1 << 24;

struct FusedRaPrebind {
    column_count: usize,
    chunk_bits: usize,
    raw_tables: Vec<AkitaField>,
    pair01: Vec<AkitaField>,
    r0_challenge: Option<AkitaField>,
}

struct GatherSource {
    /// The index columns and tables, in the gathered kernels' buffer order.
    buffers: Vec<Buffer>,
    /// Retains any leased backing allocation (such as a pooled [`Stage2Columns`])
    /// until this gather source drops.
    _owners: Vec<Arc<dyn Any + Send + Sync>>,
    /// The kernels' `ProductSequenceParams::reserved` word.
    parameter: u32,
    /// When set, `buffers[2]` holds split eq tables whose `eq_lo` halves can
    /// be bound in place on the host right before the first transition round.
    fused_eq: Option<FusedEqPrebind>,
    /// When set, `buffers[3]` holds RA chunk tables that are prebound on the
    /// host before the first transition round.
    fused_ra: Option<FusedRaPrebind>,
    transition_threads_per_threadgroup: Option<usize>,
    hybrid_r2_threads_per_threadgroup: Option<usize>,
    message_pipeline: ComputePipelineState,
    transition_pipeline: ComputePipelineState,
    /// When set, round 1 uses the hybrid transition (materializing factors
    /// `0..3` at `N/2`) and round 2 runs this pipeline to materialize all
    /// factors at `N/4` using prebound quad RA tables.
    hybrid_r2_pipeline: Option<ComputePipelineState>,
}

impl SolinasMetal {
    #[expect(
        clippy::too_many_arguments,
        reason = "the in-place sequence's shape plus its storage"
    )]
    pub(crate) fn prepare_prefaulted_product_sequence_in_place<E>(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        elements_per_table: usize,
        factors: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        config: ProductSequenceConfig,
        fill: impl FnOnce(&mut [AkitaField]) -> Result<(), E>,
    ) -> Result<Result<ProductSequence, E>, MetalError> {
        // The host field stores its canonical value as two little-endian
        // `u64` limbs behind `repr(transparent)` (jolt-algebra's `Fp128`),
        // which on this little-endian target is the device's four `u32`
        // limbs.
        const _: () = assert!(
            size_of::<AkitaField>() == size_of::<Fp128>()
                && align_of::<AkitaField>() <= 16
                && cfg!(target_endian = "little")
        );
        let mut sequence = self.prepare_product_sequence_storage(
            prefaulted,
            elements_per_table,
            factors,
            e_in.len(),
            e_out.len(),
            config,
        )?;
        sequence.wait_for_storage()?;
        write_akita_fields(&sequence.buffers.e_in, e_in.len(), e_in)?;
        write_akita_fields(&sequence.buffers.e_out, e_out.len(), e_out)?;
        let table_elements = factors
            .checked_mul(elements_per_table)
            .ok_or(MetalError::InputTooLong(elements_per_table))?;
        // SAFETY: the buffer holds `table_elements` 16-byte elements at a
        // page-aligned address, the layout check above makes them valid
        // `AkitaField`s once written, and no command buffer reads the buffer
        // before this function returns.
        let tables = unsafe {
            slice::from_raw_parts_mut(
                sequence.buffers.tables_a.contents().cast::<AkitaField>(),
                table_elements,
            )
        };
        Ok(fill(tables).map(|()| sequence))
    }

    /// Storage for a sequence, in `prefaulted`'s table buffers when they
    /// are long enough (nothing is allocated for the tables then).
    pub(super) fn prepare_product_sequence_storage(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        elements_per_table: usize,
        factors: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: ProductSequenceConfig,
    ) -> Result<ProductSequence, MetalError> {
        self.prepare_product_sequence_storage_with_initial(
            prefaulted,
            ProductSequenceShape {
                dense_elements: elements_per_table,
                initial_elements: elements_per_table,
                factors,
                e_in_capacity,
                e_out_capacity,
            },
            config,
            false,
        )
    }

    fn prepare_product_sequence_storage_with_initial(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        shape: ProductSequenceShape,
        config: ProductSequenceConfig,
        fused: bool,
    ) -> Result<ProductSequence, MetalError> {
        let ProductSequenceShape {
            dense_elements,
            initial_elements,
            factors,
            e_in_capacity,
            e_out_capacity,
        } = shape;
        if !(1..=9).contains(&factors) {
            return Err(MetalError::UnsupportedProductFactorCount { got: factors });
        }
        if dense_elements < 2 || !dense_elements.is_power_of_two() {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: 2,
                got: dense_elements,
            });
        }
        let table_elements = factors
            .checked_mul(dense_elements)
            .ok_or(MetalError::InputTooLong(dense_elements))?;
        let covered = e_in_capacity
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(initial_elements))?;
        if e_in_capacity == 0 || e_out_capacity == 0 || covered != initial_elements / 2 {
            return Err(MetalError::ProductSequenceWeightShape {
                expected: initial_elements / 2,
                covered,
            });
        }

        let (message_pipeline, transition_pipeline) = if fused {
            (
                self.compile_fused_product_pipeline(MESSAGE_PIPELINE, factors)?,
                self.compile_fused_product_pipeline(TRANSITION_PIPELINE, factors)?,
            )
        } else {
            (
                self.compile_product_pipeline(MESSAGE_PIPELINE, factors)?,
                self.compile_product_pipeline(TRANSITION_PIPELINE, factors)?,
            )
        };
        let reduction_pipeline = self.compile_product_pipeline(REDUCE_PIPELINE, factors)?;
        let message_limits = Self::limits(&message_pipeline);
        let transition_limits = Self::limits(&transition_pipeline);
        let reduction_limits = Self::limits(&reduction_pipeline);
        for (pipeline, limits) in [
            (MESSAGE_PIPELINE, message_limits),
            (TRANSITION_PIPELINE, transition_limits),
            (REDUCE_PIPELINE, reduction_limits),
        ] {
            check_simd32(pipeline, limits)?;
        }
        let message_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config.message_threads_per_threadgroup,
            message_limits,
        )?;
        let transition_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config.transition_threads_per_threadgroup,
            transition_limits,
        )?;

        // Allocate auxiliary buffers before unpacking `prefaulted` so any early
        // `?` drops `PrefaultedProductTables` in struct field order (draining
        // `PendingFill` before releasing its lease), and bind `lease` ahead of
        // `pending_fill` so reverse local drop order preserves the same order.
        let e_in_buffer = self.new_product_sequence_buffer(e_in_capacity)?;
        let e_out_buffer = self.new_product_sequence_buffer(e_out_capacity)?;
        let partial_elements = factors
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(e_out_capacity))?;
        let partial_a = self.new_product_sequence_buffer(partial_elements)?;
        let partial_b = self.new_product_sequence_buffer(partial_elements)?;

        let larger_bytes = buffer_bytes(table_elements)?;
        let smaller_bytes = buffer_bytes(table_elements / 2)?;
        let ready =
            prefaulted.and_then(|p| p.fits(larger_bytes, smaller_bytes).then(|| p.into_parts()));
        let resident = ready.is_some();
        let (lease, tables_a, tables_b, pending_fill) = match ready {
            Some(tables) => tables,
            None => (
                None,
                self.new_product_sequence_buffer(table_elements)?,
                self.new_product_sequence_buffer(table_elements / 2)?,
                PendingFill::none(),
            ),
        };

        Ok(ProductSequence {
            context: self.clone(),
            message_pipeline,
            transition_pipeline,
            reduction_pipeline,
            reduction_limits,
            buffers: ProductSequenceBuffers {
                tables_a,
                tables_b,
                e_in: e_in_buffer,
                e_out: e_out_buffer,
                partial_a,
                partial_b,
            },
            message_threads_per_threadgroup,
            transition_threads_per_threadgroup,
            initial_elements,
            current_elements: initial_elements,
            e_in_capacity,
            e_out_capacity,
            source_in_a: true,
            factors,
            gather: None,
            constant_suffix: None,
            stage2_pair: None,
            outer_pair_suffix: None,
            bytecode_prefix: None,
            compact_outer: None,
            resident,
            pending_fill,
            _lease: lease,
        })
    }

    fn begin_table_pair_pass(
        &self,
        tables_a: &Buffer,
        bytes_a: u64,
        tables_b: &Buffer,
        bytes_b: u64,
        touch: bool,
        use_prefault_queue: bool,
    ) -> Result<PendingFill, MetalError> {
        match (touch, use_prefault_queue) {
            (true, true) => {
                self.begin_touch_pages_pair_on_prefault_queue(tables_a, bytes_a, tables_b, bytes_b)
            }
            (true, false) => {
                self.begin_touch_pages_pair_on_fill_queue(tables_a, bytes_a, tables_b, bytes_b)
            }
            (false, true) => {
                self.begin_fault_pages_pair_on_prefault_queue(tables_a, bytes_a, tables_b, bytes_b)
            }
            (false, false) => {
                self.begin_fault_pages_pair_on_fill_queue(tables_a, bytes_a, tables_b, bytes_b)
            }
        }
    }

    fn alloc_prefaulted_tables(
        &self,
        table_elements: usize,
        pool: Option<&ProductTablesPool>,
        use_prefault_queue: bool,
    ) -> Result<PrefaultedProductTables, MetalError> {
        let tables_a = self.new_product_sequence_buffer(table_elements)?;
        let tables_b = self.new_product_sequence_buffer(table_elements / 2)?;
        let fill = self.begin_table_pair_pass(
            &tables_a,
            tables_a.length(),
            &tables_b,
            tables_b.length(),
            false,
            use_prefault_queue,
        )?;
        let _lease = pool.map(|p| p.bind_lease(&tables_a, &tables_b));
        Ok(PrefaultedProductTables {
            fill,
            tables_a,
            tables_b,
            _lease,
        })
    }

    fn try_checkout_tables(
        &self,
        pool: &ProductTablesPool,
        larger: u64,
        smaller: u64,
        clear_undersized: bool,
        use_prefault_queue: bool,
    ) -> Result<Option<PrefaultedProductTables>, MetalError> {
        let Some((tables_a, tables_b, lease)) = pool.checkout(larger, smaller, clear_undersized)
        else {
            return Ok(None);
        };
        let fill = self.begin_table_pair_pass(
            &tables_a,
            larger,
            &tables_b,
            smaller,
            true,
            use_prefault_queue,
        )?;
        Ok(Some(PrefaultedProductTables {
            fill,
            tables_a,
            tables_b,
            _lease: Some(lease),
        }))
    }

    pub(crate) fn prefault_product_tables(
        &self,
        factors: usize,
        elements_per_table: usize,
    ) -> Result<PrefaultedProductTables, MetalError> {
        let (table_elements, _, _) = table_pair_bytes(factors, elements_per_table)?;
        self.alloc_prefaulted_tables(table_elements, None, false)
    }

    pub(crate) fn try_checkout_pooled_product_tables(
        &self,
        pool: &ProductTablesPool,
        factors: usize,
        elements_per_table: usize,
    ) -> Result<Option<PrefaultedProductTables>, MetalError> {
        let (_, larger, smaller) = table_pair_bytes(factors, elements_per_table)?;
        self.try_checkout_tables(pool, larger, smaller, false, false)
    }

    pub(crate) fn checkout_or_prefault_product_tables(
        &self,
        pool: &ProductTablesPool,
        factors: usize,
        elements_per_table: usize,
    ) -> Result<PrefaultedProductTables, MetalError> {
        if let Some(tables) =
            self.try_checkout_pooled_product_tables(pool, factors, elements_per_table)?
        {
            return Ok(tables);
        }
        self.prefault_product_tables(factors, elements_per_table)
    }

    pub(crate) fn prefault_pooled_product_tables(
        &self,
        pool: &ProductTablesPool,
        factors: usize,
        elements_per_table: usize,
    ) -> Result<PrefaultedProductTables, MetalError> {
        self.prefault_pooled_product_tables_inner(pool, factors, elements_per_table, false)
    }

    pub(crate) fn prefault_pooled_product_tables_on_prefault_queue(
        &self,
        pool: &ProductTablesPool,
        factors: usize,
        elements_per_table: usize,
    ) -> Result<PrefaultedProductTables, MetalError> {
        self.prefault_pooled_product_tables_inner(pool, factors, elements_per_table, true)
    }

    fn prefault_pooled_product_tables_inner(
        &self,
        pool: &ProductTablesPool,
        factors: usize,
        elements_per_table: usize,
        use_prefault_queue: bool,
    ) -> Result<PrefaultedProductTables, MetalError> {
        let (table_elements, larger, smaller) = table_pair_bytes(factors, elements_per_table)?;
        if let Some(tables) =
            self.try_checkout_tables(pool, larger, smaller, true, use_prefault_queue)?
        {
            return Ok(tables);
        }
        self.alloc_prefaulted_tables(table_elements, Some(pool), use_prefault_queue)
    }

    /// The gathered sequence's first-factor index of every cycle, on the
    /// device. It depends on the trace alone, so a caller can upload it ahead
    /// of the handoff, which may have only a device lane's few threads.
    pub(crate) fn upload_gather_claim_bytes(
        &self,
        cycles: usize,
        claim_byte: impl Fn(usize) -> u8 + Send + Sync,
    ) -> Result<GatherClaimBytes, MetalError> {
        let bytes_len = cycles as u64;
        self.validate_buffer_length(bytes_len)?;
        let checkout = self
            .gather_claim_bytes_pool
            .checkout(&self.device, [bytes_len])?;
        let [buffer] = checkout.buffers;
        // SAFETY: the exclusively leased shared buffer holds at least `cycles`
        // bytes and no command buffer reads it before the fill completes.
        let bytes = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<u8>(), cycles) };
        bytes
            .par_iter_mut()
            .enumerate()
            .for_each(|(cycle, byte)| *byte = claim_byte(cycle));
        self.touch_pages_prefix(&buffer, bytes_len)?;
        Ok(GatherClaimBytes {
            buffer,
            cycles,
            owner: Some(checkout.lease as _),
        })
    }

    pub(crate) fn prepare_gathered_product_sequence(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        input: GatheredProductInput<'_>,
        tables: impl Fn(usize) -> AkitaField + Send + Sync,
        config: ProductSequenceConfig,
    ) -> Result<ProductSequence, MetalError> {
        let GatheredProductInput {
            plane,
            claim_bytes,
            e_in,
            e_out,
            constant_suffix,
        } = input;
        let cycles = plane.len();
        if cycles < 4 || !cycles.is_power_of_two() {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: 4,
                got: cycles,
            });
        }
        if claim_bytes.cycles != cycles {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: claim_bytes.cycles,
            });
        }
        if plane.device_registry_id() != self.device_registry_id() {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: cycles,
                got: 0,
            });
        }
        // Dense storage is sized for `cycles / 2` (after the first bind), while
        // the weight and partial buffers cover the gathered first round (`cycles`).
        let mut sequence = self.prepare_product_sequence_storage_with_initial(
            prefaulted,
            ProductSequenceShape {
                dense_elements: cycles / 2,
                initial_elements: cycles,
                factors: GATHER_FACTORS,
                e_in_capacity: e_in.len(),
                e_out_capacity: e_out.len(),
            },
            config,
            false,
        )?;

        let table_buffer = self.new_product_sequence_buffer(GATHER_TABLE_ELEMENTS)?;
        // Fill serially so sibling CPU rounds occupying the Rayon pool cannot
        // delay the first GPU dispatch.
        // SAFETY: `table_buffer` has `GATHER_TABLE_ELEMENTS * size_of::<Fp128>()`
        // bytes and is populated synchronously before any command buffer reads it.
        let table_slots = unsafe {
            slice::from_raw_parts_mut(
                table_buffer.contents().cast::<Fp128>(),
                GATHER_TABLE_ELEMENTS,
            )
        };
        for (index, slot) in table_slots.iter_mut().enumerate() {
            *slot = Fp128::from_jolt_field(&tables(index));
        }
        sequence.constant_suffix = constant_suffix
            .filter(|&(prefix_len, _, _)| prefix_len < cycles)
            .map(|(prefix_len, tail_claim, tail_lookup)| {
                let mut tail_values = Vec::with_capacity(GATHER_FACTORS);
                tail_values.push(tables(usize::from(tail_claim)));
                for factor in 1..GATHER_FACTORS {
                    let chunk = GATHER_FACTORS - 1 - factor;
                    let idx = ((tail_lookup >> (16 * chunk)) & 0xffff) as usize;
                    tail_values.push(tables(256 + (factor - 1) * 65536 + idx));
                }
                let tail_product = tail_values
                    .iter()
                    .copied()
                    .fold(AkitaField::one(), |acc, value| acc * value);
                ProductConstantSuffix {
                    active_elements: prefix_len,
                    tail_values,
                    tail_product,
                }
            });
        let (message_pipeline, gather_message_threads) = self.compile_validated_gather_pipeline(
            GATHER_MESSAGE_PIPELINE,
            GATHER_FACTORS,
            false,
            config.message_threads_per_threadgroup,
        )?;
        let (transition_pipeline, gather_transition_threads) = self
            .compile_validated_gather_pipeline(
                GATHER_TRANSITION_PIPELINE,
                GATHER_FACTORS,
                false,
                config.transition_threads_per_threadgroup,
            )?;
        sequence.message_threads_per_threadgroup = sequence
            .message_threads_per_threadgroup
            .min(gather_message_threads);
        let mut owners: Vec<Arc<dyn Any + Send + Sync>> = Vec::new();
        if let Some(owner) = plane.owner() {
            owners.push(Arc::clone(owner));
        }
        if let Some(owner) = claim_bytes.owner {
            owners.push(owner);
        }
        sequence.gather = Some(GatherSource {
            buffers: vec![plane.lookups().clone(), claim_bytes.buffer, table_buffer],
            _owners: owners,
            parameter: 0,
            fused_eq: None,
            fused_ra: None,
            transition_threads_per_threadgroup: Some(gather_transition_threads),
            hybrid_r2_threads_per_threadgroup: None,
            message_pipeline,
            transition_pipeline,
            hybrid_r2_pipeline: None,
        });
        Ok(sequence)
    }

    /// Compiles the gathered nine-factor sequence's pipelines into the cache,
    /// so the first proof does not pay for them at the cycle handoff.
    pub(crate) fn prewarm_gathered_product_pipelines(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for name in [
            MESSAGE_PIPELINE,
            TRANSITION_PIPELINE,
            REDUCE_PIPELINE,
            GATHER_MESSAGE_PIPELINE,
            GATHER_TRANSITION_PIPELINE,
        ] {
            let _ = self.compile_product_pipeline(name, GATHER_FACTORS)?;
        }
        Ok(())
    }

    pub(crate) fn fill_fused_columns(
        &self,
        cycles: usize,
        column: impl Fn(usize) -> (u32, u64) + Send + Sync,
    ) -> Result<FusedColumns, MetalError> {
        self.fill_fused_columns_with_suffix(cycles, cycles, (0, 0), column)
    }

    pub(crate) fn fill_fused_columns_with_suffix(
        &self,
        cycles: usize,
        prefix_len: usize,
        suffix: (u32, u64),
        column: impl Fn(usize) -> (u32, u64) + Send + Sync,
    ) -> Result<FusedColumns, MetalError> {
        let prefix_len = prefix_len.min(cycles);
        let packed_buffer = allocate_buffer(
            &self.device,
            (cycles * size_of::<u32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        let magnitude_buffer = allocate_buffer(
            &self.device,
            (cycles * size_of::<u64>()) as u64,
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: the fresh shared buffers hold `cycles` words each, are zero-
        // initialized by Metal, and no command buffer reads them before the fill
        // completes.
        let (packed, magnitudes) = unsafe {
            (
                slice::from_raw_parts_mut(packed_buffer.contents().cast::<u32>(), cycles),
                slice::from_raw_parts_mut(magnitude_buffer.contents().cast::<u64>(), cycles),
            )
        };
        packed[..prefix_len]
            .par_iter_mut()
            .zip(magnitudes[..prefix_len].par_iter_mut())
            .enumerate()
            .for_each(|(cycle, (packed, magnitude))| (*packed, *magnitude) = column(cycle));
        if prefix_len < cycles {
            const FILL_CHUNK: usize = 1 << 16;
            if suffix.0 != 0 {
                packed[prefix_len..]
                    .par_chunks_mut(FILL_CHUNK)
                    .for_each(|chunk| chunk.fill(suffix.0));
            }
            if suffix.1 != 0 {
                magnitudes[prefix_len..]
                    .par_chunks_mut(FILL_CHUNK)
                    .for_each(|chunk| chunk.fill(suffix.1));
            }
        }
        // Best-effort prewire of host-written pages; `ProductSequence::execute_round`
        // validates every Metal command that subsequently reads these buffers.
        for buffer in [&packed_buffer, &magnitude_buffer] {
            if let Err(error) = self.touch_pages(buffer) {
                tracing::warn!(%error, "Metal fused column page touch failed");
            }
        }
        Ok(FusedColumns {
            packed: packed_buffer,
            magnitudes: magnitude_buffer,
            cycles,
        })
    }

    #[expect(clippy::too_many_arguments, reason = "one argument per device input")]
    pub(crate) fn prepare_fused_gathered_product_sequence(
        &self,
        prefaulted: Option<PrefaultedProductTables>,
        cycles: usize,
        column_count: usize,
        chunk_bits: usize,
        columns: FusedColumns,
        eq: &FusedEqTerms<'_>,
        tables: &[AkitaField],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        config: ProductSequenceConfig,
    ) -> Result<ProductSequence, MetalError> {
        let factors = 3 + column_count;
        if cycles < 8
            || !cycles.is_power_of_two()
            || column_count == 0
            || chunk_bits == 0
            || column_count * chunk_bits > 31
            || columns.cycles != cycles
            || chunk_bits > 31
            || tables.len() != column_count << chunk_bits
        {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: 8,
                got: cycles,
            });
        }
        let mut sequence = self.prepare_product_sequence_storage_with_initial(
            prefaulted,
            ProductSequenceShape {
                dense_elements: cycles / 2,
                initial_elements: cycles,
                factors,
                e_in_capacity: e_in.len(),
                e_out_capacity: e_out.len(),
            },
            config,
            true,
        )?;

        let FusedColumns {
            packed: packed_buffer,
            magnitudes: magnitude_buffer,
            ..
        } = columns;
        let (eq_values, eq_layout) = eq.device_layout(cycles)?;
        let eq_buffer = self.new_product_sequence_buffer(eq_values.len())?;
        write_akita_fields(&eq_buffer, eq_values.len(), &eq_values)?;
        let use_pair_bind = chunk_bits <= FUSED_RA_PAIR_MAX_CHUNK_BITS;
        let has_pair01 = use_pair_bind && column_count >= 2;
        let pair01 = if has_pair01 {
            let bins = 1usize << chunk_bits;
            let mut out = Vec::with_capacity(bins * bins);
            for &a in &tables[..bins] {
                for &b in &tables[bins..2 * bins] {
                    out.push(a * b);
                }
            }
            out
        } else {
            Vec::new()
        };
        let round0_table_len = tables
            .len()
            .checked_add(pair01.len())
            .ok_or(MetalError::InputTooLong(tables.len()))?;
        let table_capacity = if use_pair_bind {
            column_count
                .checked_shl((2 * chunk_bits) as u32)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(pair01.len()))
                .ok_or(MetalError::InputTooLong(tables.len()))?
        } else {
            tables
                .len()
                .checked_mul(4)
                .ok_or(MetalError::InputTooLong(tables.len()))?
        }
        .max(round0_table_len);
        let table_buffer = self.new_product_sequence_buffer(table_capacity)?;
        if pair01.is_empty() {
            write_akita_fields(&table_buffer, table_capacity, tables)?;
        } else {
            let mut initial = Vec::with_capacity(round0_table_len);
            initial.extend_from_slice(tables);
            initial.extend_from_slice(&pair01);
            write_akita_fields(&table_buffer, table_capacity, &initial)?;
        }
        let (message_pipeline, _) = self.compile_validated_gather_pipeline(
            FUSED_GATHER_MESSAGE_PIPELINE,
            factors,
            true,
            Some(sequence.message_threads_per_threadgroup),
        )?;
        let (transition_pipeline, gather_transition_threads) = self
            .compile_validated_gather_pipeline(
                FUSED_GATHER_HYBRID_TRANSITION_PIPELINE,
                factors,
                true,
                Some(sequence.transition_threads_per_threadgroup),
            )?;
        let (r2_pipeline, hybrid_r2_threads) = self.compile_validated_gather_pipeline(
            FUSED_GATHER_HYBRID_R2_PIPELINE,
            factors,
            true,
            Some(sequence.transition_threads_per_threadgroup),
        )?;
        let pair_flags = (if has_pair01 {
            FUSED_LAYOUT_PAIR01_BIT
        } else {
            0
        }) | (if use_pair_bind {
            FUSED_LAYOUT_PAIR_BIND_BIT
        } else {
            0
        });
        sequence.gather = Some(GatherSource {
            buffers: vec![packed_buffer, magnitude_buffer, eq_buffer, table_buffer],
            _owners: Vec::new(),
            parameter: chunk_bits as u32 | eq_layout | pair_flags,
            fused_eq: Some(FusedEqPrebind {
                cycles,
                low_bits: eq.low_bits,
                terms: eq.first.len() + eq.second.len(),
                span: 1usize << ((eq_layout >> 18) & 31),
            }),
            fused_ra: Some(FusedRaPrebind {
                column_count,
                chunk_bits,
                raw_tables: tables.to_vec(),
                pair01,
                r0_challenge: None,
            }),
            transition_threads_per_threadgroup: Some(gather_transition_threads),
            hybrid_r2_threads_per_threadgroup: Some(hybrid_r2_threads),
            message_pipeline,
            transition_pipeline,
            hybrid_r2_pipeline: Some(r2_pipeline),
        });
        Ok(sequence)
    }

    pub(crate) fn prewarm_product_pipelines(&self, factors: usize) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for name in [MESSAGE_PIPELINE, TRANSITION_PIPELINE, REDUCE_PIPELINE] {
            let _ = self.compile_product_pipeline(name, factors)?;
        }
        Ok(())
    }

    pub(crate) fn prewarm_fused_product_pipelines(&self, factors: usize) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for name in [
            FUSED_GATHER_MESSAGE_PIPELINE,
            FUSED_GATHER_HYBRID_TRANSITION_PIPELINE,
            FUSED_GATHER_HYBRID_R2_PIPELINE,
            MESSAGE_PIPELINE,
            TRANSITION_PIPELINE,
        ] {
            let _ = self.compile_fused_product_pipeline(name, factors)?;
        }
        let _ = self.compile_product_pipeline(REDUCE_PIPELINE, factors)?;
        Ok(())
    }

    fn compile_validated_gather_pipeline(
        &self,
        name: &'static str,
        factors: usize,
        fused: bool,
        requested_threads: Option<usize>,
    ) -> Result<(ComputePipelineState, usize), MetalError> {
        let pipeline = if fused {
            self.compile_fused_product_pipeline(name, factors)?
        } else {
            self.compile_product_pipeline(name, factors)?
        };
        let limits = Self::limits(&pipeline);
        check_simd32(name, limits)?;
        let threads = Self::resolve_threadgroup_width(requested_threads, limits)?;
        Ok((pipeline, threads))
    }

    fn compile_fused_product_pipeline(
        &self,
        name: &'static str,
        factors: usize,
    ) -> Result<ComputePipelineState, MetalError> {
        let factors = u32::try_from(factors).map_err(|_| MetalError::InputTooLong(factors))?;
        self.compile_specialized_pipeline(
            name,
            &[
                (24, PipelineConstant::UInt(factors)),
                (40, PipelineConstant::Bool(true)),
            ],
        )
    }

    pub(super) fn compile_product_pipeline(
        &self,
        name: &'static str,
        factors: usize,
    ) -> Result<ComputePipelineState, MetalError> {
        let factors = u32::try_from(factors).map_err(|_| MetalError::InputTooLong(factors))?;
        self.compile_specialized_pipeline(name, &[(24, PipelineConstant::UInt(factors))])
    }

    fn new_product_sequence_buffer(&self, elements: usize) -> Result<Buffer, MetalError> {
        let bytes = buffer_bytes(elements)?;
        self.validate_buffer_length(bytes)?;
        allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)
    }
}

impl ProductSequence {
    /// Makes a host-filled sequence's storage resident on the device before
    /// its first round: the device reads a word of every page of the source
    /// tables and zero-fills the half-length tables the first bind writes.
    /// Both otherwise stall that round. Only for a sequence no round has run
    /// on; nothing to do in prefaulted storage.
    pub(crate) fn make_resident(&self) -> Result<(), MetalError> {
        if self.resident {
            return Ok(());
        }
        let command_buffer = create_command_buffer(&self.context.fill_queue)?;
        let encoder = &create_blit_encoder(&command_buffer)?;
        let destination = &self.buffers.tables_b;
        encoder.fill_buffer(destination, NSRange::new(0, destination.length()), 0);
        encoder.end_encoding();
        let mut fill = PendingFill::new(commit_command_buffer(
            &self.context.fill_queue,
            command_buffer,
        ));
        // `PendingFill` drains the `tables_b` fill even if `touch_pages` fails.
        self.context.touch_pages(&self.buffers.tables_a)?;
        fill.wait_and_validate()
    }

    pub(crate) const fn is_leased(&self) -> bool {
        self._lease.is_some()
    }

    pub(crate) fn into_spare_tables(mut self) -> Option<SpareProductTables> {
        self.wait_for_storage().ok()?;
        Some(SpareProductTables {
            tables_a: self.buffers.tables_a,
            tables_b: self.buffers.tables_b,
            _lease: self._lease,
        })
    }

    pub(super) fn set_outer_pair_suffix(
        &mut self,
        active_elements: usize,
        tail_pairs: [[AkitaField; 2]; 2],
    ) {
        self.constant_suffix = None;
        self.compact_outer = None;
        self.outer_pair_suffix =
            (active_elements < self.current_elements).then_some(OuterPairSuffix {
                active_elements,
                tail_pairs,
            });
    }

    pub fn message(
        &mut self,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<Vec<AkitaField>, MetalError> {
        self.execute_round(ProductSequenceMode::Message, None, e_in, e_out, None)
    }

    /// Runs `on_scheduled` once after waiting for GPU scheduling, or before returning if it skips dispatch.
    pub(crate) fn message_with_on_scheduled(
        &mut self,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        on_scheduled: impl FnOnce(),
    ) -> Result<Vec<AkitaField>, MetalError> {
        let mut on_scheduled = Some(on_scheduled);
        let mut hook = || {
            if let Some(callback) = on_scheduled.take() {
                callback();
            }
        };
        let result = self.execute_round(
            ProductSequenceMode::Message,
            None,
            e_in,
            e_out,
            Some(&mut hook),
        );
        if let Some(callback) = on_scheduled.take() {
            callback();
        }
        result
    }

    pub fn bind_and_message(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<Vec<AkitaField>, MetalError> {
        self.execute_round(
            ProductSequenceMode::FusedTransition,
            Some(challenge),
            e_in,
            e_out,
            None,
        )
    }

    pub(crate) fn set_bytecode_prefix(&mut self, elements: usize) {
        assert!(elements > 0 && elements <= self.current_elements);
        assert!(self
            .gather
            .as_ref()
            .is_some_and(|source| source.fused_eq.is_some()));
        self.bytecode_prefix = (elements < self.current_elements).then_some(elements);
    }

    pub(crate) fn bytecode_prefix_elements(&self) -> usize {
        self.bytecode_prefix.unwrap_or(self.current_elements)
    }

    pub(crate) fn gathered_leading_coeff(&self) -> bool {
        self.gather
            .as_ref()
            .is_some_and(|source| source.fused_eq.is_some())
            && matches!(self.factors, 6 | 7)
    }

    #[cfg(test)]
    pub(crate) fn read_current_tables(&self, output: &mut [AkitaField]) -> Result<(), MetalError> {
        assert!(
            self.bytecode_prefix.is_none(),
            "cropped bytecode tables require a prefix readback"
        );
        let elements = self.factors * self.current_elements;
        if output.len() != elements {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: elements,
                got: output.len(),
            });
        }
        let mut factors = vec![vec![AkitaField::zero(); self.current_elements]; self.factors];
        self.read_current_factor_tables(&mut factors)?;
        for (dst, table) in output.chunks_exact_mut(self.current_elements).zip(&factors) {
            dst.copy_from_slice(table);
        }
        Ok(())
    }

    fn read_dense_row(
        &self,
        values: &[Fp128],
        factor: usize,
        live: usize,
        label: &'static str,
        dst: &mut [AkitaField],
    ) -> Result<(), MetalError> {
        let live_values = &values[factor * self.current_elements..][..live];
        self.context.validate_inputs(label, live_values)?;
        for (out, value) in dst[..live].iter_mut().zip(live_values) {
            *out = value.into_jolt_field();
        }
        Ok(())
    }

    fn read_hybrid_r1_factors(
        &self,
        gather: &GatherSource,
        r0: AkitaField,
        values: &[Fp128],
        live: usize,
        target_len: usize,
        output: &mut [Vec<AkitaField>],
    ) -> Result<(), MetalError> {
        for (factor, table) in output[..3].iter_mut().enumerate() {
            self.read_dense_row(
                values,
                factor,
                live,
                "product_sequence hybrid dense tables",
                table,
            )?;
            if let Some(suffix) = &self.constant_suffix {
                table[live..target_len].fill(suffix.tail_values[factor]);
            }
            table.truncate(target_len);
        }
        let ra = gather
            .fused_ra
            .as_ref()
            .ok_or(MetalError::InvalidProductSequenceTableLength {
                minimum: self.initial_elements,
                got: 0,
            })?;
        for (column, table) in output[3..].iter_mut().enumerate() {
            eval_hybrid_r1_ra_column(&gather.buffers[0], ra, column, r0, &mut table[..target_len]);
            table.truncate(target_len);
        }
        Ok(())
    }

    pub(crate) fn read_current_factor_tables(
        &self,
        output: &mut [Vec<AkitaField>],
    ) -> Result<(), MetalError> {
        if output.len() != self.factors {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: self.factors,
                got: output.len(),
            });
        }
        let n = self.current_elements;
        let values = self.resident_values()?;
        if let Some(live) = self.bytecode_prefix {
            if let Some(bad) = output.iter().find(|t| t.len() != live) {
                return Err(MetalError::ProductSequenceStorageLength {
                    expected: live,
                    got: bad.len(),
                });
            }
            if let Some((gather, r0)) = self.hybrid_r1_state() {
                return self.read_hybrid_r1_factors(gather, r0, values, live, live, output);
            }
            for (factor, table) in output.iter_mut().enumerate() {
                self.read_dense_row(
                    values,
                    factor,
                    live,
                    "bytecode product prefix tables",
                    table,
                )?;
            }
            return Ok(());
        }
        if let Some(min_len) = output.iter().map(Vec::len).min().filter(|&l| l < n) {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: n,
                got: min_len,
            });
        }
        let live = if let Some(s) = &self.outer_pair_suffix {
            s.active_elements.min(n)
        } else if let Some(s) = &self.constant_suffix {
            s.active_elements.min(n)
        } else {
            n
        };
        if let Some((gather, r0)) = self.hybrid_r1_state() {
            return self.read_hybrid_r1_factors(gather, r0, values, live, n, output);
        }
        let first_dense = if let Some(guard) = &self.compact_outer {
            guard.eval_az(&self.buffers.tables_a, n, &mut output[0][..n]);
            output[0].truncate(n);
            1
        } else {
            0
        };
        for (factor, table) in output.iter_mut().enumerate().skip(first_dense) {
            self.read_dense_row(
                values,
                factor,
                live,
                "product_sequence resident tables",
                table,
            )?;
            if let Some(pair_suffix) = &self.outer_pair_suffix {
                for chunk in table[live..n].as_chunks_mut::<2>().0 {
                    *chunk = pair_suffix.tail_pairs[factor];
                }
            } else if let Some(suffix) = &self.constant_suffix {
                table[live..n].fill(suffix.tail_values[factor]);
            }
            table.truncate(n);
        }
        Ok(())
    }

    pub(crate) fn read_current_factor_prefixes(&self) -> Result<Vec<FactorPrefix>, MetalError> {
        let fallback = || -> Result<Vec<FactorPrefix>, MetalError> {
            let mut tables = vec![vec![AkitaField::zero(); self.current_elements]; self.factors];
            self.read_current_factor_tables(&mut tables)?;
            Ok(tables
                .into_iter()
                .map(|t| (t, [AkitaField::zero(); 2]))
                .collect())
        };
        if self.bytecode_prefix.is_some()
            || self.compact_outer.is_some()
            || self.hybrid_r1_state().is_some()
        {
            return fallback();
        }
        let n = self.current_elements;
        let (live, tails): (usize, Vec<[AkitaField; 2]>) = if let Some(s) = &self.outer_pair_suffix
        {
            let live = s.active_elements.min(n);
            if !live.is_multiple_of(2) {
                return fallback();
            }
            (live, s.tail_pairs.to_vec())
        } else if let Some(s) = &self.constant_suffix {
            (
                s.active_elements.min(n),
                s.tail_values.iter().map(|&v| [v; 2]).collect(),
            )
        } else {
            (n, vec![[AkitaField::zero(); 2]; self.factors])
        };
        let values = self.resident_values()?;
        tails
            .into_iter()
            .enumerate()
            .map(|(factor, tail)| {
                let live_values = &values[factor * n..][..live];
                self.context
                    .validate_inputs("product_sequence resident tables", live_values)?;
                let table = if live >= 16_384 {
                    live_values
                        .par_iter()
                        .map(|v| v.into_jolt_field())
                        .collect()
                } else {
                    live_values.iter().map(|v| v.into_jolt_field()).collect()
                };
                Ok((table, tail))
            })
            .collect()
    }

    fn hybrid_r1_state(&self) -> Option<(&GatherSource, AkitaField)> {
        let gather = self.gather.as_ref()?;
        let r0 = gather.fused_ra.as_ref()?.r0_challenge?;
        Some((gather, r0))
    }

    /// The source tables: `factors` rows of `current_elements` values.
    fn resident_values(&self) -> Result<&[Fp128], MetalError> {
        // Before its first bind a gathered sequence reads its gather sources;
        // the dense tables are sized for the bound round and hold no values.
        if self.gather.is_some() && self.hybrid_r1_state().is_none() {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: self.initial_elements,
                got: 0,
            });
        }
        let count = self
            .factors
            .checked_mul(self.current_elements)
            .ok_or(MetalError::InputTooLong(self.current_elements))?;
        let available = self.source_buffer().length() as usize / size_of::<Fp128>();
        if count > available {
            return Err(MetalError::ProductSequenceStorageLength {
                expected: count,
                got: available,
            });
        }
        let source = self.source_buffer().contents().cast::<Fp128>();
        // SAFETY: `count` values fit in the source buffer (checked above), and
        // every command that writes it has completed: an ungathered sequence's
        // `prepare_prefaulted_product_sequence_in_place` waits for the storage
        // fill, a gathered sequence's first bind waits for it, each round
        // waits for its own dispatch before returning, and `make_resident`
        // runs only on a sequence its preparer still holds alone. `&self`
        // excludes a concurrent round.
        Ok(unsafe { slice::from_raw_parts(source, count) })
    }

    copy_field_getters! { pub, { current_elements: usize }}

    pub(super) fn compile_compact_bind_pipeline(
        &self,
        name: &'static str,
    ) -> Result<(ComputePipelineState, usize), MetalError> {
        let pipeline = self.context.compile_product_pipeline(name, 2)?;
        let limits = SolinasMetal::limits(&pipeline);
        let threads =
            validate_compact_bind_limits(name, limits, self.transition_threads_per_threadgroup)?;
        Ok((pipeline, threads))
    }

    fn wait_for_storage(&mut self) -> Result<(), MetalError> {
        self.pending_fill.wait_and_validate()?;
        self.wait_stage2_pair_pending_fill()
    }

    fn execute_round(
        &mut self,
        mode: ProductSequenceMode,
        challenge: Option<AkitaField>,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        on_scheduled: Option<&mut dyn FnMut()>,
    ) -> Result<Vec<AkitaField>, MetalError> {
        let minimum = mode.minimum_elements();
        if self.current_elements < minimum {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum,
                got: self.current_elements,
            });
        }
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(self.current_elements))?;
        let expected = mode.message_pairs(self.bytecode_prefix_elements());
        if e_in.is_empty() || e_out.is_empty() || covered != expected {
            return Err(MetalError::ProductSequenceWeightShape { expected, covered });
        }
        if self.stage2_pair.is_some() {
            if let Some(message) =
                self.try_execute_stage2_fused_round(mode, challenge, e_in, e_out)?
            {
                return Ok(message);
            }
        }
        let tg_source_elements = match mode {
            ProductSequenceMode::Message => 2 * e_in.len(),
            ProductSequenceMode::FusedTransition => 4 * e_in.len(),
        };
        let compact_guard = match mode {
            ProductSequenceMode::FusedTransition => self.compact_outer.take(),
            ProductSequenceMode::Message => {
                if let Some(guard) = self.compact_outer.take() {
                    guard.materialize_dense(
                        &self.buffers.tables_a,
                        &self.buffers.tables_b,
                        self.current_elements,
                    );
                }
                None
            }
        };
        if let Some(pair_suffix) = self.outer_pair_suffix.take() {
            if mode == ProductSequenceMode::FusedTransition {
                if let Some(r) = challenge {
                    let bound_tails = pair_suffix.tail_pairs.map(|[t0, t1]| t0 + r * (t1 - t0));
                    let active = pair_suffix
                        .active_elements
                        .div_ceil(tg_source_elements)
                        .min(e_out.len());
                    let needed = active * tg_source_elements;
                    if needed > pair_suffix.active_elements && compact_guard.is_none() {
                        fill_dense_pair_suffix_gap(
                            self.source_buffer(),
                            self.current_elements,
                            pair_suffix.active_elements,
                            needed,
                            &pair_suffix.tail_pairs,
                        );
                    }
                    self.constant_suffix = Some(ProductConstantSuffix {
                        active_elements: needed,
                        tail_values: bound_tails.to_vec(),
                        tail_product: bound_tails[0] * bound_tails[1],
                    });
                }
            } else {
                fill_dense_pair_suffix_gap(
                    self.source_buffer(),
                    self.current_elements,
                    pair_suffix.active_elements,
                    self.current_elements,
                    &pair_suffix.tail_pairs,
                );
            }
        }
        let is_hybrid = mode == ProductSequenceMode::FusedTransition
            && self
                .gather
                .as_ref()
                .is_some_and(|g| g.hybrid_r2_pipeline.is_some() && g.fused_ra.is_some());
        let hybrid_r2 = is_hybrid && self.hybrid_r1_state().is_some();
        let hybrid_r1 = is_hybrid && !hybrid_r2;
        let (active_e_out, tail_contrib) = if let Some(suffix) = &mut self.constant_suffix {
            let active = suffix
                .active_elements
                .div_ceil(tg_source_elements)
                .min(e_out.len());
            let contrib = (active < e_out.len()).then(|| {
                suffix.tail_product
                    * e_in.iter().copied().sum::<AkitaField>()
                    * e_out[active..].iter().copied().sum::<AkitaField>()
            });
            if active == 0 {
                let contrib = contrib.unwrap_or_else(AkitaField::zero);
                if mode == ProductSequenceMode::FusedTransition {
                    self.wait_for_storage()?;
                    self.current_elements /= 2;
                    self.source_in_a = self.gather.take().is_some() || !self.source_in_a;
                    if let Some(s) = &mut self.constant_suffix {
                        s.active_elements = 0;
                    }
                }
                let mut msg = vec![contrib; self.factors];
                msg[self.factors - 1] = AkitaField::zero();
                return Ok(msg);
            }
            let needed = active * tg_source_elements;
            let dense_factors = if hybrid_r2 {
                3
            } else if self.gather.is_none() && compact_guard.is_none() {
                self.factors
            } else {
                0
            };
            if dense_factors > 0 && needed > suffix.active_elements {
                let src = if self.source_in_a {
                    &self.buffers.tables_a
                } else {
                    &self.buffers.tables_b
                };
                fill_dense_suffix_gap(
                    src,
                    dense_factors,
                    self.current_elements,
                    suffix.active_elements,
                    needed,
                    &suffix.tail_values[..dense_factors],
                );
                suffix.active_elements = needed;
            }
            (active, contrib)
        } else {
            (e_out.len(), None)
        };

        write_akita_fields(&self.buffers.e_in, self.e_in_capacity, e_in)?;
        write_akita_fields(
            &self.buffers.e_out,
            self.e_out_capacity,
            &e_out[..active_e_out],
        )?;
        if challenge.is_some() {
            self.wait_for_storage()?;
        }

        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| MetalError::InputTooLong(n));
        let (reserved, compact_pipeline_name, next_compact_outer) =
            if let Some(guard) = compact_guard {
                let r = challenge.ok_or(MetalError::InvalidProductSequenceTableLength {
                    minimum: 4,
                    got: self.current_elements,
                })?;
                let (prefix, name, next) =
                    guard.advance(&self.buffers.tables_a, self.current_elements, r);
                (prefix, Some(name), next)
            } else {
                (self.gather.as_ref().map_or(0, |g| g.parameter), None, None)
            };
        if mode == ProductSequenceMode::Message && self.hybrid_r1_state().is_some() {
            return Err(MetalError::InvalidProductSequenceTableLength {
                minimum: self.initial_elements,
                got: self.current_elements,
            });
        }
        if mode == ProductSequenceMode::FusedTransition {
            if let (Some(gather), Some(r)) = (&self.gather, challenge) {
                if hybrid_r2 {
                    if let Some((ra, r0)) = gather
                        .fused_ra
                        .as_ref()
                        .and_then(|ra| Some((ra, ra.r0_challenge?)))
                    {
                        let (o0, o1) = (AkitaField::one() - r0, AkitaField::one() - r);
                        prebind_fused_ra_weights(
                            &gather.buffers[3],
                            ra,
                            &[(o1 * o0, o1 * r0), (r * o0, r * r0)],
                        );
                    }
                } else {
                    if let Some(eq_prebind) = gather.fused_eq {
                        prebind_fused_eq(&gather.buffers[2], eq_prebind, r);
                    }
                    if let Some(ra_prebind) = &gather.fused_ra {
                        prebind_fused_ra_weights(
                            &gather.buffers[3],
                            ra_prebind,
                            &[(AkitaField::one() - r, r)],
                        );
                    }
                }
            }
        }
        let params = ProductSequenceParams {
            source_elements: to_u32(self.current_elements)?,
            e_in_length: to_u32(e_in.len())?,
            e_out_length: to_u32(active_e_out)?,
            _reserved: reserved,
        };
        let (pipeline, threads_per_threadgroup) = match (mode, &self.gather, compact_pipeline_name)
        {
            (ProductSequenceMode::Message, None, _) => (
                self.message_pipeline.clone(),
                self.message_threads_per_threadgroup,
            ),
            (ProductSequenceMode::FusedTransition, None, Some(name)) => {
                self.compile_compact_bind_pipeline(name)?
            }
            (ProductSequenceMode::FusedTransition, None, None) => (
                self.transition_pipeline.clone(),
                self.transition_threads_per_threadgroup,
            ),
            (ProductSequenceMode::Message, Some(g), _) => (
                g.message_pipeline.clone(),
                self.message_threads_per_threadgroup,
            ),
            (ProductSequenceMode::FusedTransition, Some(g), _) if hybrid_r2 => (
                g.hybrid_r2_pipeline.clone().ok_or(
                    MetalError::InvalidProductSequenceTableLength {
                        minimum: 8,
                        got: self.current_elements,
                    },
                )?,
                g.hybrid_r2_threads_per_threadgroup
                    .unwrap_or(self.transition_threads_per_threadgroup),
            ),
            (ProductSequenceMode::FusedTransition, Some(g), _) => (
                g.transition_pipeline.clone(),
                g.transition_threads_per_threadgroup
                    .unwrap_or(self.transition_threads_per_threadgroup),
            ),
        };
        let (first, destination) = if hybrid_r2 {
            (3, self.buffers.tables_b.clone())
        } else {
            match &self.gather {
                Some(g) => (g.buffers.len() as u64, self.buffers.tables_a.clone()),
                None => (1, self.destination_buffer().clone()),
            }
        };

        let queue = self.context.queue.clone();
        let command_buffer = create_command_buffer(&queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder(&command_buffer)?;
            encoder.set_compute_pipeline_state(&pipeline);
            if hybrid_r2 {
                let g =
                    self.gather
                        .as_ref()
                        .ok_or(MetalError::InvalidProductSequenceTableLength {
                            minimum: 8,
                            got: self.current_elements,
                        })?;
                for (i, b) in [&g.buffers[0], &self.buffers.tables_a, &g.buffers[3]]
                    .into_iter()
                    .enumerate()
                {
                    encoder.set_buffer(i as u64, Some(b), 0);
                }
            } else if let Some(g) = &self.gather {
                for (i, b) in g.buffers.iter().enumerate() {
                    encoder.set_buffer(i as u64, Some(b), 0);
                }
            } else {
                encoder.set_buffer(0, Some(self.source_buffer()), 0);
            }
            let base_slot = if mode == ProductSequenceMode::FusedTransition {
                encoder.set_buffer(first, Some(&destination), 0);
                first + 1
            } else {
                first
            };
            for (i, b) in [
                &self.buffers.e_in,
                &self.buffers.e_out,
                &self.buffers.partial_a,
            ]
            .into_iter()
            .enumerate()
            {
                encoder.set_buffer(base_slot + i as u64, Some(b), 0);
            }
            if mode == ProductSequenceMode::FusedTransition {
                let ch = Fp128::from_jolt_field(&challenge.ok_or(
                    MetalError::InvalidProductSequenceTableLength {
                        minimum: 4,
                        got: self.current_elements,
                    },
                )?);
                set_inline_bytes(encoder, base_slot + 3, &ch);
                set_inline_bytes(encoder, base_slot + 4, &params);
            } else {
                set_inline_bytes(encoder, base_slot + 3, &params);
            }
            let dispatch_threads = e_in
                .len()
                .clamp(PRODUCT_SEQUENCE_SIMD_WIDTH, threads_per_threadgroup);
            let dynamic_memory = self.factors
                * (dispatch_threads / PRODUCT_SEQUENCE_SIMD_WIDTH)
                * size_of::<Fp128>();
            encoder.set_threadgroup_memory_length(0, dynamic_memory as u64);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: active_e_out as u64,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: dispatch_threads as u64,
                    height: 1,
                    depth: 1,
                },
            );
            let final_in_a = encode_column_reductions(
                encoder,
                &self.reduction_pipeline,
                &self.buffers.partial_a,
                &self.buffers.partial_b,
                active_e_out,
                self.factors,
                self.reduction_limits.thread_execution_width,
            )?;
            encoder.end_encoding();
            command_buffer.commit();
            if let Some(callback) = on_scheduled {
                command_buffer.wait_until_scheduled();
                callback();
            }
            command_buffer.wait_until_completed();
            validate_completed_command(&command_buffer)?;
            let final_buffer = if final_in_a {
                &self.buffers.partial_a
            } else {
                &self.buffers.partial_b
            };
            // SAFETY: the main dispatch and reductions wrote one value per factor and
            // the command buffer completed successfully.
            let values = unsafe {
                slice::from_raw_parts(final_buffer.contents().cast::<Fp128>(), self.factors)
            };
            self.context
                .validate_inputs("product_sequence sequence message", values)?;
            let mut message: Vec<AkitaField> = values.iter().map(|v| v.into_jolt_field()).collect();
            if let Some(contrib) = tail_contrib {
                for value in &mut message[..self.factors - 1] {
                    *value += contrib;
                }
            }
            if mode == ProductSequenceMode::FusedTransition {
                self.current_elements /= 2;
                if let Some(prefix) = &mut self.bytecode_prefix {
                    *prefix = 2 * covered;
                }
                if hybrid_r1 {
                    if let (Some(g), Some(r0)) = (&mut self.gather, challenge) {
                        if let Some(ra) = &mut g.fused_ra {
                            ra.r0_challenge = Some(r0);
                        }
                    }
                    self.source_in_a = true;
                } else if hybrid_r2 {
                    self.gather = None;
                    self.source_in_a = false;
                } else {
                    self.source_in_a = self.gather.take().is_some() || !self.source_in_a;
                }
                if let Some(suffix) = &mut self.constant_suffix {
                    let next_active = active_e_out * (2 * e_in.len());
                    if next_active >= self.current_elements {
                        self.constant_suffix = None;
                    } else {
                        suffix.active_elements = next_active;
                    }
                }
                self.compact_outer = next_compact_outer;
            }
            Ok(message)
        })
    }

    fn source_buffer(&self) -> &Buffer {
        if self.source_in_a {
            &self.buffers.tables_a
        } else {
            &self.buffers.tables_b
        }
    }

    fn destination_buffer(&self) -> &Buffer {
        if self.source_in_a {
            &self.buffers.tables_b
        } else {
            &self.buffers.tables_a
        }
    }
}

fn prebind_fused_eq(eq_buffer: &Buffer, eq: FusedEqPrebind, challenge: AkitaField) {
    let total = 2 * eq.terms * eq.span + 1;
    // SAFETY: `eq_buffer` holds `total` `Fp128` elements in shared storage,
    // and no command buffer accesses it until the caller encodes round 1.
    let values = unsafe { slice::from_raw_parts_mut(eq_buffer.contents().cast::<Fp128>(), total) };
    let (half, base_odd) = if eq.low_bits >= 1 {
        (1usize << (eq.low_bits - 1), 1usize)
    } else {
        (eq.cycles / 2, 0usize)
    };
    for term in 0..eq.terms {
        let base = (2 * term + base_odd) * eq.span;
        for k in 0..half {
            let lo: AkitaField = values[base + 2 * k].into_jolt_field();
            let hi: AkitaField = values[base + 2 * k + 1].into_jolt_field();
            values[base + k] = Fp128::from_jolt_field(&(lo + challenge * (hi - lo)));
        }
    }
    let excess_index = 2 * eq.terms * eq.span;
    let excess: AkitaField = values[excess_index].into_jolt_field();
    values[excess_index] = Fp128::from_jolt_field(&((AkitaField::one() - challenge) * excess));
}

fn write_ra_pair_table(
    raw: &[AkitaField],
    bins: usize,
    w0: AkitaField,
    w1: AkitaField,
    dst: &mut [Fp128],
) {
    let lo_scaled: Vec<AkitaField> = raw.iter().map(|&v| w0 * v).collect();
    let hi_scaled: Vec<AkitaField> = raw.iter().map(|&v| w1 * v).collect();
    for (i0, &lo) in lo_scaled.iter().enumerate() {
        for (out, &hi) in dst[i0 * bins..(i0 + 1) * bins].iter_mut().zip(&hi_scaled) {
            *out = Fp128::from_jolt_field(&(lo + hi));
        }
    }
}

fn prebind_fused_ra_weights(
    table_buffer: &Buffer,
    ra: &FusedRaPrebind,
    weight_pairs: &[(AkitaField, AkitaField)],
) {
    let bins = 1usize << ra.chunk_bits;
    if ra.chunk_bits <= FUSED_RA_PAIR_MAX_CHUNK_BITS {
        let entries_per_col = bins * bins;
        let half_total = ra.column_count * entries_per_col;
        let pair_total = weight_pairs.len() * half_total;
        let total = pair_total + ra.pair01.len();
        // SAFETY: `table_buffer` holds `total` `Fp128` elements and no round is in flight.
        let values =
            unsafe { slice::from_raw_parts_mut(table_buffer.contents().cast::<Fp128>(), total) };
        for (slot, &(w0, w1)) in weight_pairs.iter().enumerate() {
            let slot_base = slot * half_total;
            for col in 0..ra.column_count {
                write_ra_pair_table(
                    &ra.raw_tables[col * bins..(col + 1) * bins],
                    bins,
                    w0,
                    w1,
                    &mut values[slot_base + col * entries_per_col
                        ..slot_base + (col + 1) * entries_per_col],
                );
            }
        }
        for (out, value) in values[pair_total..].iter_mut().zip(&ra.pair01) {
            *out = Fp128::from_jolt_field(value);
        }
    } else {
        let len = ra.raw_tables.len();
        let total = 2 * weight_pairs.len() * len;
        // SAFETY: `table_buffer` holds `total` `Fp128` elements and no round is in flight.
        let values =
            unsafe { slice::from_raw_parts_mut(table_buffer.contents().cast::<Fp128>(), total) };
        for (slot, &(w0, w1)) in weight_pairs.iter().enumerate() {
            for (i, &entry) in ra.raw_tables.iter().enumerate() {
                values[2 * slot * len + i] = Fp128::from_jolt_field(&(w0 * entry));
                values[(2 * slot + 1) * len + i] = Fp128::from_jolt_field(&(w1 * entry));
            }
        }
    }
}

fn eval_hybrid_r1_ra_column(
    packed_buffer: &Buffer,
    ra: &FusedRaPrebind,
    column: usize,
    r0: AkitaField,
    output: &mut [AkitaField],
) {
    let one_minus_r0 = AkitaField::one() - r0;
    let bins = 1usize << ra.chunk_bits;
    let shift = (ra.column_count - 1 - column) * ra.chunk_bits;
    let mask = (1u32 << ra.chunk_bits) - 1;
    let raw = &ra.raw_tables[column * bins..(column + 1) * bins];
    let packed_len = 2 * output.len();
    // SAFETY: `packed_buffer` holds `initial_elements` `u32` words (`>= 2 * output.len()`)
    // in shared storage and is read-only after preparation.
    let packed =
        unsafe { slice::from_raw_parts(packed_buffer.contents().cast::<u32>(), packed_len) };
    for (idx, dst) in output.iter_mut().enumerate() {
        let i0 = (((packed[2 * idx] & 0x7fff_ffff) >> shift) & mask) as usize;
        let i1 = (((packed[2 * idx + 1] & 0x7fff_ffff) >> shift) & mask) as usize;
        *dst = one_minus_r0 * raw[i0] + r0 * raw[i1];
    }
}

pub(super) fn fill_dense_suffix_gap(
    source: &Buffer,
    factors: usize,
    stride: usize,
    start: usize,
    end: usize,
    tail_values: &[AkitaField],
) {
    if start >= end {
        return;
    }
    let total = factors * stride;
    // SAFETY: `source` holds at least `total` `Fp128` elements in shared
    // storage and no command buffer accesses it while the gap is filled.
    let values = unsafe { slice::from_raw_parts_mut(source.contents().cast::<Fp128>(), total) };
    for (factor, tail) in tail_values.iter().enumerate() {
        let encoded = Fp128::from_jolt_field(tail);
        values[factor * stride + start..factor * stride + end].fill(encoded);
    }
}

fn fill_dense_pair_suffix_gap(
    source: &Buffer,
    stride: usize,
    start: usize,
    end: usize,
    tail_pairs: &[[AkitaField; 2]; 2],
) {
    if start >= end {
        return;
    }
    let total = 2 * stride;
    // SAFETY: `source` holds at least `total` `Fp128` elements in shared
    // storage and no command buffer accesses it while the gap is filled.
    let values = unsafe { slice::from_raw_parts_mut(source.contents().cast::<Fp128>(), total) };
    for (factor, pair) in tail_pairs.iter().enumerate() {
        let encoded = [
            Fp128::from_jolt_field(&pair[0]),
            Fp128::from_jolt_field(&pair[1]),
        ];
        for chunk in values[factor * stride + start..factor * stride + end]
            .as_chunks_mut::<2>()
            .0
        {
            chunk.copy_from_slice(&encoded);
        }
    }
}

pub(super) fn write_akita_fields(
    buffer: &Buffer,
    capacity: usize,
    values: &[AkitaField],
) -> Result<(), MetalError> {
    if values.len() > capacity {
        return Err(MetalError::ProductSequenceStorageLength {
            expected: capacity,
            got: values.len(),
        });
    }
    // SAFETY: the buffer has `capacity * size_of::<Fp128>()` bytes and shared
    // storage remains CPU-writable for the buffer's lifetime.
    let output = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), capacity) };
    for (output, value) in output.iter_mut().zip(values) {
        *output = Fp128::from_jolt_field(value);
    }
    Ok(())
}

mod columns;
use columns::Stage2PairAttachment;
#[cfg(not(feature = "field-inline"))]
pub(crate) use columns::STAGE2_UNISKIP_SUM_LANES;
pub(crate) use columns::{
    bind_column_pair_lease, ColumnSource, Stage1ColumnRow, Stage1Columns, Stage1OpeningBlocks,
    Stage2ColumnPair, Stage2ColumnRow, Stage2Columns, Stage2OpeningBlocks,
    STAGE1_CIRCUIT_FLAG_SHIFT, STAGE1_IMMEDIATE_NEGATIVE, STAGE1_LEADING_BOOL_LANES,
    STAGE1_NEXT_IS_FIRST_IN_SEQUENCE, STAGE1_NEXT_IS_VIRTUAL, STAGE1_SHOULD_BRANCH,
    STAGE1_WORD_LANES, STAGE2_BRANCH, STAGE2_IS_NOOP, STAGE2_LEFT_OPERAND_IS_INPUT,
    STAGE2_NEXT_IS_NOOP, STAGE2_NOOP_STEP_DOWN, STAGE2_NOOP_STEP_UP, STAGE2_RIGHT_INPUT_NEGATIVE,
};

#[cfg(test)]
mod rv64_outer_tests;
#[cfg(test)]
mod tests;
