use std::{
    any::Any,
    ffi::c_void,
    mem::{align_of, size_of},
    slice,
    sync::Arc,
    thread::{Builder, JoinHandle},
};

use jolt_field::Prime128Offset6A23801F as AkitaField;
use jolt_field::{Field as _, One as _, Ring as _, Zero as _};
use jolt_poly::EqPolynomial;
use metal::{
    objc::rc::autoreleasepool, BlitCommandEncoderRef, Buffer, CommandBufferRef,
    ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions, MTLSize, MTLStorageMode,
    NSRange,
};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use super::{
    REGISTERS_READ_WRITE_DIRECT_COOPERATIVE_PIPELINE,
    REGISTERS_READ_WRITE_FIRST_MESSAGE_INTERSECTION_PIPELINE,
    REGISTERS_READ_WRITE_GEOMETRY_PIPELINE, REGISTERS_READ_WRITE_REDUCTION_PIPELINE,
    REGISTERS_READ_WRITE_REPLAY_FOUR_MATERIALIZE_PIPELINE, REGISTERS_READ_WRITE_SIMD_WIDTH,
    REGISTERS_READ_WRITE_STATELESS_BOOTSTRAP_PIPELINE,
    REGISTERS_READ_WRITE_STATELESS_REPLAY_BOOTSTRAP_PIPELINE,
    REGISTERS_READ_WRITE_STATELESS_REPLAY_THREE_PIPELINE,
    REGISTERS_READ_WRITE_THREADGROUP_BYTES_MAX, REGISTERS_READ_WRITE_THREADS,
    REGISTERS_READ_WRITE_WIDE_INDEXED_STATE_MESSAGE_PIPELINE,
    REGISTERS_READ_WRITE_WIDE_TRANSITION_COOPERATIVE_PIPELINE,
};
use crate::metal::solinas::{
    allocate_buffer, allocate_no_copy_buffer, create_blit_encoder, create_command_buffer,
    create_compute_encoder, encode_column_reductions, set_inline_bytes, validate_completed_command,
    Fp128, MetalError, PipelineConstant, SolinasMetal,
};
use crate::optimized::registers_read_write::{
    AlignedPackedRegisterRows, BoundRegisterCycleRoot, PACKED_REGISTER_ROWS_ALIGNMENT,
};

pub(crate) const MAX_REGISTER_BLOCK_CAPACITY: usize = 64;
const SPARSE_COOPERATIVE_WORK_ITEMS_PER_GROUP: usize = REGISTERS_READ_WRITE_THREADS / 4;
const DIRECT_COOPERATIVE_WORK_ITEMS_PER_GROUP: usize = REGISTERS_READ_WRITE_THREADS / 8;
const HOST_DIRECT_TAKEOVER_MAX_BLOCKS: usize = 512;
const HOST_DIRECT_TAKEOVER_CARRY_MIN_ROUND: usize = 9;
const HOST_DIRECT_TAKEOVER_PLAIN_MIN_ROUND: usize = 6;
const STATE_TILE_BLOCKS: usize = REGISTERS_READ_WRITE_THREADS;
const ARENA_SLICE_ALIGN: u64 = 256;
// Large enough for `R4NibbleLuts` (3 KB), `R5NibbleLuts` (6 KB), and R8's 64x16 nibble LUT (16 KB).
const SCRATCH_LUT_FIELDS: usize = 64 * 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct FirstMessageParams {
    row_count: u32,
    pair_count: u32,
    output_stride: u32,
    e_in_length: u32,
}
const _: [(); 16] = [(); size_of::<FirstMessageParams>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct SequenceParams {
    row_count: u32,
    output_blocks: u32,
    output_capacity: u32,
    work_items: u32,
    output_stride: u32,
    e_in_length: u32,
    emit_operand: u32,
}
const _: [(); 28] = [(); size_of::<SequenceParams>()];

struct ReplayGeometryLevel<'a> {
    params: SequenceParams,
    groups: usize,
    counts: &'a Buffer,
    offsets: &'a BufferSlice,
    masks: &'a BufferSlice,
}

struct BindGeometry<'a> {
    groups: usize,
    logical_blocks: usize,
    offsets: &'a BufferSlice,
    masks: &'a BufferSlice,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct R1Weights {
    w: [Fp128; 2],
    w_neg: [Fp128; 2],
    s: [Fp128; 1],
    s_neg: [Fp128; 1],
    gw: [Fp128; 2],
    g2w: [Fp128; 2],
    wa_lut: [Fp128; 4],
    rs1_lut: [Fp128; 4],
    rs2_lut: [Fp128; 4],
}
const _: [(); 352] = [(); size_of::<R1Weights>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct R2Weights {
    w: [Fp128; 4],
    w_neg: [Fp128; 4],
    s: [Fp128; 3],
    s_neg: [Fp128; 3],
    gw: [Fp128; 4],
    g2w: [Fp128; 4],
    wa_lut: [Fp128; 16],
    rs1_lut: [Fp128; 16],
    rs2_lut: [Fp128; 16],
}
const _: [(); 1120] = [(); size_of::<R2Weights>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct R3StatelessWeights {
    w: [Fp128; 8],
    w_neg: [Fp128; 8],
    s: [Fp128; 7],
    s_neg: [Fp128; 7],
    gw: [Fp128; 8],
    g2w: [Fp128; 8],
    wa_nib: [[Fp128; 16]; 2],
    rs1_nib: [[Fp128; 16]; 2],
    rs2_nib: [[Fp128; 16]; 2],
}
const _: [(); 2272] = [(); size_of::<R3StatelessWeights>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct R4MatWeights {
    w: [Fp128; 16],
    w_neg: [Fp128; 16],
    s: [Fp128; 15],
    s_neg: [Fp128; 15],
}
const _: [(); 992] = [(); size_of::<R4MatWeights>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct R4NibbleLuts {
    ra: [[Fp128; 16]; 8],
    wa: [[Fp128; 16]; 4],
}
const _: [(); 3072] = [(); size_of::<R4NibbleLuts>()];

#[repr(C)]
#[derive(Clone, Copy)]
struct R5NibbleLuts {
    ra: [[Fp128; 16]; 16],
    wa: [[Fp128; 16]; 8],
}
const _: [(); 6144] = [(); size_of::<R5NibbleLuts>()];

fn multilinear_eq_weights<const N: usize>(challenges: &[AkitaField]) -> [AkitaField; N] {
    debug_assert_eq!(1usize << challenges.len(), N);
    let mut weights = [AkitaField::zero(); N];
    weights[0] = AkitaField::one();
    for (round, &r) in challenges.iter().enumerate() {
        let half = 1usize << round;
        let one_minus_r = AkitaField::one() - r;
        for i in (0..half).rev() {
            let base = weights[i];
            weights[i] = base * one_minus_r;
            weights[i + half] = base * r;
        }
    }
    weights
}

fn suffix_sums<const N: usize, const M: usize>(w: &[AkitaField; N]) -> [AkitaField; M] {
    debug_assert_eq!(M + 1, N);
    let mut s = [AkitaField::zero(); M];
    let mut running = AkitaField::zero();
    for k in (0..M).rev() {
        running += w[k + 1];
        s[k] = running;
    }
    s
}

fn to_fp<const N: usize>(values: [AkitaField; N]) -> [Fp128; N] {
    values.map(|v| Fp128::from_jolt_field(&v))
}

fn to_neg_fp<const N: usize>(values: [AkitaField; N]) -> [Fp128; N] {
    values.map(|v| Fp128::from_jolt_field(&(-v)))
}

fn subset_sum_table<const K: usize, const T: usize>(weights: [AkitaField; K]) -> [Fp128; T] {
    debug_assert_eq!(1usize << K, T);
    std::array::from_fn(|pattern| {
        let mut acc = AkitaField::zero();
        for (bit, &val) in weights.iter().enumerate() {
            if ((pattern >> bit) & 1) != 0 {
                acc += val;
            }
        }
        Fp128::from_jolt_field(&acc)
    })
}

fn fill_nibble_ra_table(
    w0: AkitaField,
    w1: AkitaField,
    gamma: AkitaField,
    gamma_sq: AkitaField,
) -> [Fp128; 16] {
    subset_sum_table([gamma * w0, gamma_sq * w0, gamma * w1, gamma_sq * w1])
}

fn fill_nibble_wa_tables<const N: usize, const G: usize>(w: [AkitaField; N]) -> [[Fp128; 16]; G] {
    std::array::from_fn(|n| subset_sum_table([w[4 * n], w[4 * n + 1], w[4 * n + 2], w[4 * n + 3]]))
}

impl R1Weights {
    fn new(c0: AkitaField, gamma: AkitaField) -> Self {
        let w = multilinear_eq_weights::<2>(&[c0]);
        let s = suffix_sums::<2, 1>(&w);
        let gamma_sq = gamma * gamma;
        let gw = w.map(|v| gamma * v);
        let g2w = w.map(|v| gamma_sq * v);
        Self {
            w: to_fp(w),
            w_neg: to_neg_fp(w),
            s: to_fp(s),
            s_neg: to_neg_fp(s),
            gw: to_fp(gw),
            g2w: to_fp(g2w),
            wa_lut: subset_sum_table(w),
            rs1_lut: subset_sum_table(gw),
            rs2_lut: subset_sum_table(g2w),
        }
    }
}

impl R2Weights {
    fn new(c0: AkitaField, c1: AkitaField, gamma: AkitaField) -> Self {
        let w = multilinear_eq_weights::<4>(&[c0, c1]);
        let s = suffix_sums::<4, 3>(&w);
        let gamma_sq = gamma * gamma;
        let gw = w.map(|v| gamma * v);
        let g2w = w.map(|v| gamma_sq * v);
        Self {
            w: to_fp(w),
            w_neg: to_neg_fp(w),
            s: to_fp(s),
            s_neg: to_neg_fp(s),
            gw: to_fp(gw),
            g2w: to_fp(g2w),
            wa_lut: subset_sum_table(w),
            rs1_lut: subset_sum_table(gw),
            rs2_lut: subset_sum_table(g2w),
        }
    }
}

impl R3StatelessWeights {
    fn new(c0: AkitaField, c1: AkitaField, c2: AkitaField, gamma: AkitaField) -> Self {
        let w = multilinear_eq_weights::<8>(&[c0, c1, c2]);
        let s = suffix_sums::<8, 7>(&w);
        let gamma_sq = gamma * gamma;
        let gw = w.map(|v| gamma * v);
        let g2w = w.map(|v| gamma_sq * v);
        Self {
            w: to_fp(w),
            w_neg: to_neg_fp(w),
            s: to_fp(s),
            s_neg: to_neg_fp(s),
            gw: to_fp(gw),
            g2w: to_fp(g2w),
            wa_nib: fill_nibble_wa_tables(w),
            rs1_nib: fill_nibble_wa_tables(gw),
            rs2_nib: fill_nibble_wa_tables(g2w),
        }
    }
}

impl R4MatWeights {
    fn new(challenges: &[AkitaField]) -> Self {
        let w = multilinear_eq_weights::<16>(challenges);
        let s = suffix_sums::<16, 15>(&w);
        Self {
            w: to_fp(w),
            w_neg: to_neg_fp(w),
            s: to_fp(s),
            s_neg: to_neg_fp(s),
        }
    }
}

impl R4NibbleLuts {
    fn new(challenges: &[AkitaField], gamma: AkitaField) -> Self {
        let w = multilinear_eq_weights::<16>(challenges);
        let gamma_sq = gamma * gamma;
        Self {
            ra: std::array::from_fn(|n| {
                fill_nibble_ra_table(w[2 * n], w[2 * n + 1], gamma, gamma_sq)
            }),
            wa: fill_nibble_wa_tables(w),
        }
    }
}

impl R5NibbleLuts {
    fn new(challenges: &[AkitaField], gamma: AkitaField) -> Self {
        let w = multilinear_eq_weights::<32>(challenges);
        let gamma_sq = gamma * gamma;
        Self {
            ra: std::array::from_fn(|n| {
                fill_nibble_ra_table(w[2 * n], w[2 * n + 1], gamma, gamma_sq)
            }),
            wa: fill_nibble_wa_tables(w),
        }
    }
}

/// Borrows two already-resident workspace buffers for stage 4's ping-pong
/// cycle states and geometry buffers. Every arena slice clones `lease`, so the
/// pool only regains the buffers once the workspace and every slice drop.
pub(crate) struct RegistersReadWriteWorkspace {
    slot_a: Buffer,
    slot_b: Buffer,
    odd_cursor: u64,
    slot_a_limit: u64,
    even_cursor: u64,
    lease: Arc<dyn Any + Send + Sync>,
}

impl RegistersReadWriteWorkspace {
    pub(crate) fn new(slot_a: Buffer, slot_b: Buffer, lease: Arc<dyn Any + Send + Sync>) -> Self {
        let (slot_a, slot_b) = if slot_b.length() > slot_a.length() {
            (slot_b, slot_a)
        } else {
            (slot_a, slot_b)
        };
        let slot_a_limit = slot_a.length();
        Self {
            slot_a,
            slot_b,
            odd_cursor: 0,
            slot_a_limit,
            even_cursor: 0,
            lease,
        }
    }

    fn align_up(bytes: u64) -> Option<u64> {
        bytes
            .max(1)
            .checked_add(ARENA_SLICE_ALIGN - 1)
            .map(|value| value & !(ARENA_SLICE_ALIGN - 1))
    }

    fn alloc_persistent(&mut self, bytes: u64) -> Option<BufferSlice> {
        let aligned = Self::align_up(bytes)?;
        let offset = self.slot_a_limit.checked_sub(aligned)?;
        if offset < self.odd_cursor {
            return None;
        }
        self.slot_a_limit = offset;
        Some(BufferSlice::arena(
            self.slot_a.clone(),
            offset,
            bytes.max(1),
            Arc::clone(&self.lease),
        ))
    }

    fn reset_bank(&mut self, odd: bool) {
        if odd {
            self.odd_cursor = 0;
        } else {
            self.even_cursor = 0;
        }
    }

    fn alloc_in_bank(&mut self, odd: bool, bytes: u64) -> Option<BufferSlice> {
        let aligned = Self::align_up(bytes)?;
        let (cursor, limit, slot) = if odd {
            (&mut self.odd_cursor, self.slot_a_limit, &self.slot_a)
        } else {
            (&mut self.even_cursor, self.slot_b.length(), &self.slot_b)
        };
        let end = cursor.checked_add(aligned)?;
        if end > limit {
            return None;
        }
        let offset = *cursor;
        *cursor = end;
        Some(BufferSlice::arena(
            slot.clone(),
            offset,
            bytes.max(1),
            Arc::clone(&self.lease),
        ))
    }

    fn is_host_accessible(&self) -> bool {
        self.slot_a.storage_mode() == MTLStorageMode::Shared
            && self.slot_b.storage_mode() == MTLStorageMode::Shared
    }
}

struct BufferSlice {
    buffer: Buffer,
    offset: u64,
    length: u64,
    lease: Option<Arc<dyn Any + Send + Sync>>,
}

impl BufferSlice {
    fn arena(buffer: Buffer, offset: u64, length: u64, lease: Arc<dyn Any + Send + Sync>) -> Self {
        Self {
            buffer,
            offset,
            length,
            lease: Some(lease),
        }
    }

    fn owned(buffer: Buffer) -> Self {
        let length = buffer.length();
        Self {
            buffer,
            offset: 0,
            length,
            lease: None,
        }
    }

    fn is_host_accessible(&self) -> bool {
        self.buffer.storage_mode() == MTLStorageMode::Shared
    }

    fn non_arena_bytes(&self) -> usize {
        if self.lease.is_some() {
            0
        } else {
            self.length as usize
        }
    }
}

struct StateAlloc<'a> {
    context: &'a SolinasMetal,
    options: MTLResourceOptions,
    bank: Option<(&'a mut RegistersReadWriteWorkspace, bool)>,
    non_arena_bytes: usize,
}

impl<'a> StateAlloc<'a> {
    fn new(
        context: &'a SolinasMetal,
        options: MTLResourceOptions,
        bank: Option<(&'a mut RegistersReadWriteWorkspace, bool)>,
    ) -> Self {
        Self {
            context,
            options,
            bank,
            non_arena_bytes: 0,
        }
    }

    fn alloc<T>(&mut self, elements: usize) -> Result<BufferSlice, MetalError> {
        self.alloc_bytes(elements, size_of::<T>())
    }

    fn alloc_bytes(
        &mut self,
        elements: usize,
        element_bytes: usize,
    ) -> Result<BufferSlice, MetalError> {
        let bytes = elements
            .max(1)
            .checked_mul(element_bytes)
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or(MetalError::InputTooLong(elements))?;
        let slice = if let Some((ws, odd)) = self.bank.as_mut() {
            if let Some(slice) = ws.alloc_in_bank(*odd, bytes) {
                slice
            } else {
                self.context.validate_buffer_length(bytes)?;
                BufferSlice::owned(allocate_buffer(&self.context.device, bytes, self.options)?)
            }
        } else {
            self.context.validate_buffer_length(bytes)?;
            BufferSlice::owned(allocate_buffer(&self.context.device, bytes, self.options)?)
        };
        self.non_arena_bytes += slice.non_arena_bytes();
        Ok(slice)
    }
}

struct CommonStateBuffers {
    lengths: BufferSlice,
    offsets: BufferSlice,
    tile_bases: Buffer,
    columns: BufferSlice,
    previous: BufferSlice,
    next: BufferSlice,
    values: BufferSlice,
    increments: BufferSlice,
    masks: BufferSlice,
    blocks: usize,
    slots: usize,
    non_arena_bytes: usize,
}

struct WideIndexedStateBuffers {
    common: CommonStateBuffers,
    ra: BufferSlice,
    wa: BufferSlice,
    non_arena_bytes: usize,
}

struct DirectStateBuffers {
    common: CommonStateBuffers,
    ra: BufferSlice,
    wa: BufferSlice,
    operand: Option<BufferSlice>,
    non_arena_bytes: usize,
}

struct FinalOperandState {
    columns: Vec<u8>,
    combined_ra: Vec<AkitaField>,
    carried_rs1: Option<Vec<AkitaField>>,
}

pub(crate) struct PrimedRegistersSource {
    buffer: Buffer,
    rows: Arc<AlignedPackedRegisterRows>,
}

#[derive(Clone, Copy)]
struct HostSlot {
    col: u8,
    prev: u64,
    next: u64,
    val: AkitaField,
    ra: AkitaField,
    wa: AkitaField,
    op: AkitaField,
}

impl Default for HostSlot {
    fn default() -> Self {
        let z = AkitaField::zero();
        Self {
            col: 0,
            prev: 0,
            next: 0,
            val: z,
            ra: z,
            wa: z,
            op: z,
        }
    }
}

struct HostDirectState {
    blocks: usize,
    ranges: Vec<(usize, usize)>,
    slots: Vec<HostSlot>,
    increments: Vec<AkitaField>,
    carries_operand: bool,
}

impl HostDirectState {
    fn from_shared_direct(
        context: &SolinasMetal,
        state: &DirectStateBuffers,
    ) -> Result<Self, MetalError> {
        let slices = [
            &state.common.lengths,
            &state.common.columns,
            &state.common.previous,
            &state.common.next,
            &state.common.values,
            &state.common.increments,
            &state.ra,
            &state.wa,
        ];
        if !slices.iter().all(|s| s.is_host_accessible())
            || !state
                .operand
                .as_ref()
                .is_none_or(BufferSlice::is_host_accessible)
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write host takeover requires shared direct buffers",
            ));
        }
        let blocks = state.common.blocks;
        // SAFETY: `state` buffers are shared and the command buffer writing them has completed.
        let lengths = unsafe { slice_contents::<u8>(&state.common.lengths, blocks)? };
        let mut ranges = Vec::with_capacity(blocks);
        let mut cursor = 0usize;
        for &len_u8 in lengths {
            let len = usize::from(len_u8);
            if len > MAX_REGISTER_BLOCK_CAPACITY {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write host takeover block exceeds register domain",
                ));
            }
            let end = cursor
                .checked_add(len)
                .ok_or(MetalError::InputTooLong(len))?;
            if end > state.common.slots {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write host takeover exceeds allocated slot count",
                ));
            }
            ranges.push((cursor, len));
            cursor = end;
        }
        let total = cursor;
        // SAFETY: `state` buffers are shared and the command buffer writing them has completed.
        let (cols, prev, next, raw_val, raw_ra, raw_wa, raw_inc) = unsafe {
            (
                slice_contents::<u8>(&state.common.columns, total)?,
                slice_contents::<u64>(&state.common.previous, total)?,
                slice_contents::<u64>(&state.common.next, total)?,
                slice_contents::<Fp128>(&state.common.values, total)?,
                slice_contents::<Fp128>(&state.ra, total)?,
                slice_contents::<Fp128>(&state.wa, total)?,
                slice_contents::<Fp128>(&state.common.increments, blocks)?,
            )
        };
        context.validate_inputs("registers read-write host takeover values", raw_val)?;
        context.validate_inputs("registers read-write host takeover ra", raw_ra)?;
        context.validate_inputs("registers read-write host takeover wa", raw_wa)?;
        context.validate_inputs("registers read-write host takeover increments", raw_inc)?;
        let raw_op = match state.operand.as_ref() {
            Some(slice) => {
                // SAFETY: `slice` is shared and the command buffer writing it has completed.
                let raw = unsafe { slice_contents::<Fp128>(slice, total)? };
                context.validate_inputs("registers read-write host takeover operand", raw)?;
                Some(raw)
            }
            None => None,
        };
        let slots = (0..total)
            .map(|i| HostSlot {
                col: cols[i],
                prev: prev[i],
                next: next[i],
                val: raw_val[i].into_jolt_field(),
                ra: raw_ra[i].into_jolt_field(),
                wa: raw_wa[i].into_jolt_field(),
                op: raw_op.map_or_else(AkitaField::zero, |o| o[i].into_jolt_field()),
            })
            .collect();
        Ok(Self {
            blocks,
            ranges,
            slots,
            increments: raw_inc
                .iter()
                .copied()
                .map(Fp128::into_jolt_field)
                .collect(),
            carries_operand: raw_op.is_some(),
        })
    }

    fn bind_half_cell(
        &self,
        col: u8,
        p0: bool,
        i0: usize,
        p1: bool,
        i1: usize,
        challenge: AkitaField,
    ) -> HostSlot {
        let zero = AkitaField::zero();
        let (s0, s1) = (p0.then(|| self.slots[i0]), p1.then(|| self.slots[i1]));
        let prev = s0.or(s1).map_or(0, |s| s.prev);
        let next = s1.or(s0).map_or(0, |s| s.next);
        let v0 = s0.map_or_else(|| AkitaField::from_u64(prev), |s| s.val);
        let v1 = s1.map_or_else(|| AkitaField::from_u64(next), |s| s.val);
        let bind = |a: AkitaField, b: AkitaField| a + challenge * (b - a);
        HostSlot {
            col,
            prev,
            next,
            val: bind(v0, v1),
            ra: bind(s0.map_or(zero, |s| s.ra), s1.map_or(zero, |s| s.ra)),
            wa: bind(s0.map_or(zero, |s| s.wa), s1.map_or(zero, |s| s.wa)),
            op: if self.carries_operand {
                bind(s0.map_or(zero, |s| s.op), s1.map_or(zero, |s| s.op))
            } else {
                zero
            },
        }
    }

    fn bind_and_message(
        &self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(Self, [AkitaField; 2]), MetalError> {
        if self.blocks < 4 || !self.blocks.is_multiple_of(4) {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write host state has invalid block count for bind_and_message",
            ));
        }
        let output_blocks = self.blocks / 2;
        let work_items = output_blocks / 2;
        let e_in_len = e_in.len();
        if e_in_len == 0 || e_out.len() * e_in_len != work_items {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write host equality weights have the wrong domain",
            ));
        }
        let mut ranges = vec![(0usize, 0usize); output_blocks];
        let mut slots = Vec::with_capacity(self.slots.len());
        let mut increments = Vec::with_capacity(output_blocks);
        let (mut total_zero, mut total_inf) = (AkitaField::zero(), AkitaField::zero());
        let mut hi_buf = [HostSlot::default(); MAX_REGISTER_BLOCK_CAPACITY];

        for work in 0..work_items {
            let b0 = 4 * work;
            let inc_lo =
                self.increments[b0] + challenge * (self.increments[b0 + 1] - self.increments[b0]);
            let inc_hi = self.increments[b0 + 2]
                + challenge * (self.increments[b0 + 3] - self.increments[b0 + 2]);
            increments.extend_from_slice(&[inc_lo, inc_hi]);
            let inc_slope = inc_hi - inc_lo;

            let mut cur = [0usize; 4];
            let mut end = [0usize; 4];
            for lane in 0..4 {
                let (start, len) = self.ranges[b0 + lane];
                cur[lane] = start;
                end[lane] = start + len;
            }
            let lo_start = slots.len();
            let mut hi_len = 0usize;
            let (mut w_zero, mut w_inf) = (AkitaField::zero(), AkitaField::zero());

            loop {
                let col = (0..4)
                    .filter(|&l| cur[l] < end[l])
                    .map(|l| self.slots[cur[l]].col)
                    .min()
                    .unwrap_or(u8::MAX);
                if col == u8::MAX {
                    break;
                }
                let (mut present, mut idx) = ([false; 4], [0usize; 4]);
                for lane in 0..4 {
                    if cur[lane] < end[lane] && self.slots[cur[lane]].col == col {
                        present[lane] = true;
                        idx[lane] = cur[lane];
                        cur[lane] += 1;
                    }
                }
                let (low_p, high_p) = (present[0] || present[1], present[2] || present[3]);
                let lo = if low_p {
                    let cell =
                        self.bind_half_cell(col, present[0], idx[0], present[1], idx[1], challenge);
                    slots.push(cell);
                    cell
                } else {
                    HostSlot::default()
                };
                let hi = if high_p {
                    if hi_len >= MAX_REGISTER_BLOCK_CAPACITY {
                        return Err(MetalError::InvalidRegistersReadWriteState(
                            "registers read-write host bind exceeded register domain",
                        ));
                    }
                    let cell =
                        self.bind_half_cell(col, present[2], idx[2], present[3], idx[3], challenge);
                    hi_buf[hi_len] = cell;
                    hi_len += 1;
                    cell
                } else {
                    HostSlot::default()
                };
                let val_zero = if low_p {
                    lo.val
                } else {
                    AkitaField::from_u64(hi.prev)
                };
                let val_high = if high_p {
                    hi.val
                } else {
                    AkitaField::from_u64(lo.next)
                };
                let val_slope = val_high - val_zero;
                if low_p {
                    w_zero += lo.ra * val_zero + lo.wa * (val_zero + inc_lo);
                }
                w_inf += (hi.ra - lo.ra) * val_slope + (hi.wa - lo.wa) * (val_slope + inc_slope);
            }

            ranges[2 * work] = (lo_start, slots.len() - lo_start);
            let hi_start = slots.len();
            slots.extend_from_slice(&hi_buf[..hi_len]);
            ranges[2 * work + 1] = (hi_start, hi_len);
            let weight = e_out[work / e_in_len] * e_in[work % e_in_len];
            total_zero += weight * w_zero;
            total_inf += weight * w_inf;
        }
        Ok((
            Self {
                blocks: output_blocks,
                ranges,
                slots,
                increments,
                carries_operand: self.carries_operand,
            },
            [total_zero, total_inf],
        ))
    }

    fn finish<F>(
        &self,
        challenge: AkitaField,
        mut map_column: F,
    ) -> Result<
        (
            Vec<BoundRegisterCycleRoot<AkitaField>>,
            AkitaField,
            FinalOperandState,
        ),
        MetalError,
    >
    where
        F: FnMut(u8) -> Result<u8, MetalError>,
    {
        if self.blocks != 2 {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write host finish expected two input blocks",
            ));
        }
        let (mut c0, e0) = (self.ranges[0].0, self.ranges[0].0 + self.ranges[0].1);
        let (mut c1, e1) = (self.ranges[1].0, self.ranges[1].0 + self.ranges[1].1);
        let mut roots = Vec::with_capacity(MAX_REGISTER_BLOCK_CAPACITY);
        let mut final_columns = Vec::with_capacity(MAX_REGISTER_BLOCK_CAPACITY);
        let mut combined_ra = Vec::with_capacity(MAX_REGISTER_BLOCK_CAPACITY);
        let mut carried_rs1 = self
            .carries_operand
            .then(|| Vec::with_capacity(MAX_REGISTER_BLOCK_CAPACITY));

        while c0 < e0 || c1 < e1 {
            let col0 = if c0 < e0 { self.slots[c0].col } else { u8::MAX };
            let col1 = if c1 < e1 { self.slots[c1].col } else { u8::MAX };
            let col = col0.min(col1);
            let (p0, p1) = (col0 == col, col1 == col);
            let (i0, i1) = (c0, c1);
            c0 += usize::from(p0);
            c1 += usize::from(p1);
            let cell = self.bind_half_cell(col, p0, i0, p1, i1, challenge);
            roots.push(BoundRegisterCycleRoot {
                column: map_column(col)?,
                previous: cell.prev,
                next: cell.next,
                value: cell.val,
                ra: cell.ra,
                wa: cell.wa,
            });
            final_columns.push(col);
            combined_ra.push(cell.ra);
            if let Some(ops) = carried_rs1.as_mut() {
                ops.push(cell.op);
            }
        }
        let increment = self.increments[0] + challenge * (self.increments[1] - self.increments[0]);
        Ok((
            roots,
            increment,
            FinalOperandState {
                columns: final_columns,
                combined_ra,
                carried_rs1,
            },
        ))
    }
}

enum CycleState {
    WideIndexed(WideIndexedStateBuffers),
    Direct(DirectStateBuffers),
    HostDirect(HostDirectState),
}

impl CycleState {
    fn non_arena_bytes(&self) -> usize {
        match self {
            Self::WideIndexed(state) => state.non_arena_bytes,
            Self::Direct(state) => state.non_arena_bytes,
            Self::HostDirect(_) => 0,
        }
    }
}

struct StateGeometry {
    blocks: usize,
    slots: usize,
    tile_bases: Vec<u32>,
    offsets: BufferSlice,
    masks: BufferSlice,
}

struct SequencePipelines {
    first_message_intersection: ComputePipelineState,
    stateless_bootstrap: ComputePipelineState,
    stateless_replay_bootstrap: ComputePipelineState,
    stateless_replay_three: ComputePipelineState,
    replay_four_materialize: ComputePipelineState,
    geometry: ComputePipelineState,
    wide_indexed_state_message: ComputePipelineState,
    wide_transition_cooperative: ComputePipelineState,
    direct_cooperative: [Option<ComputePipelineState>; 5],
    reduction: ComputePipelineState,
}

struct SequenceScratch {
    e_in: Buffer,
    e_out: Buffer,
    lut: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
    geometry_counts: Buffer,
    bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RegistersReadWriteCycleObservation {
    pub(crate) quadratic: [AkitaField; 2],
}

pub(crate) struct RegistersReadWriteCycleFinish {
    pub(crate) roots: Vec<BoundRegisterCycleRoot<AkitaField>>,
    pub(crate) increment: AkitaField,
}

struct PendingSourceRetirement {
    handle: Option<JoinHandle<()>>,
}

struct RetiredSourceResources {
    _source: Buffer,
    _source_owner: Option<Arc<AlignedPackedRegisterRows>>,
}

impl PendingSourceRetirement {
    fn join(mut self) -> Result<(), MetalError> {
        let handle = self
            .handle
            .take()
            .ok_or(MetalError::InvalidRegistersReadWriteState(
                "registers read-write source retirement was already joined",
            ))?;
        match handle.join() {
            Ok(()) => Ok(()),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

impl Drop for PendingSourceRetirement {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(crate) struct RegistersReadWriteCycleSequence {
    context: SolinasMetal,
    pipelines: SequencePipelines,
    source: Option<Buffer>,
    source_owner: Option<Arc<AlignedPackedRegisterRows>>,
    retired_source_resources: Option<RetiredSourceResources>,
    source_retirement: Option<PendingSourceRetirement>,
    register_unmap: [u8; 64],
    register_map: Buffer,
    remap_registers: bool,
    carry_operand_claims: bool,
    scratch: SequenceScratch,
    state: Option<CycleState>,
    final_operand_state: Option<FinalOperandState>,
    pending_geometry: Option<StateGeometry>,
    anticipated_geometries: [Option<StateGeometry>; 3],
    workspace: Option<RegistersReadWriteWorkspace>,
    physical_rows: usize,
    cycles: usize,
    log_t: usize,
    rounds_bound: usize,
    initial_message_emitted: bool,
    bound_challenges_prefix: [AkitaField; 5],
    rs1_weights: Option<Vec<AkitaField>>,
    gamma: AkitaField,
    threads: usize,
}

impl SolinasMetal {
    fn compile_registers_read_write_source_pipeline(
        &self,
        name: &'static str,
        remap_registers: bool,
    ) -> Result<ComputePipelineState, MetalError> {
        self.compile_specialized_pipeline(name, &[(2, PipelineConstant::Bool(remap_registers))])
    }

    fn compile_registers_read_write_direct_pipeline(
        &self,
        operand_carry_kind: u32,
    ) -> Result<ComputePipelineState, MetalError> {
        self.compile_specialized_pipeline(
            REGISTERS_READ_WRITE_DIRECT_COOPERATIVE_PIPELINE,
            &[(1, PipelineConstant::UInt(operand_carry_kind))],
        )
    }

    pub(crate) fn prewarm_registers_read_write_pipelines(&self) -> Result<(), MetalError> {
        let mut requests = Vec::with_capacity(15);
        for name in [
            REGISTERS_READ_WRITE_FIRST_MESSAGE_INTERSECTION_PIPELINE,
            REGISTERS_READ_WRITE_STATELESS_BOOTSTRAP_PIPELINE,
            REGISTERS_READ_WRITE_STATELESS_REPLAY_BOOTSTRAP_PIPELINE,
            REGISTERS_READ_WRITE_STATELESS_REPLAY_THREE_PIPELINE,
            REGISTERS_READ_WRITE_REPLAY_FOUR_MATERIALIZE_PIPELINE,
        ] {
            for remap in [false, true] {
                requests.push((Some(name), remap, 0u32));
            }
        }
        for kind in 0..=4 {
            requests.push((None, false, kind));
        }
        requests.par_iter().try_for_each(|&(name, remap, kind)| {
            match name {
                Some(name) => self.compile_registers_read_write_source_pipeline(name, remap),
                None => self.compile_registers_read_write_direct_pipeline(kind),
            }
            .map(|_| ())
        })
    }

    pub(crate) fn prime_registers_read_write_source(
        &self,
        rows: Arc<AlignedPackedRegisterRows>,
    ) -> Result<PrimedRegistersSource, MetalError> {
        let view = rows.device_view();
        let bytes = view.allocation_bytes() as u64;
        self.validate_buffer_length(bytes)?;
        // SAFETY: the packed rows own the page-aligned immutable mapping, one
        // allocation; the prefault waits, and the returned source retains
        // those rows.
        let buffer = unsafe {
            allocate_no_copy_buffer(
                &self.device,
                view.as_ptr().cast_mut().cast::<c_void>(),
                bytes,
                MTLResourceOptions::StorageModeShared,
                None,
            )?
        };
        self.touch_pages_prefix_private(&buffer, bytes)?;
        Ok(PrimedRegistersSource { buffer, rows })
    }

    pub(crate) fn prepare_registers_read_write_cycle_sequence(
        &self,
        source_owner: Arc<AlignedPackedRegisterRows>,
        log_t: usize,
        gamma: AkitaField,
        carry_operand_claims: bool,
    ) -> Result<RegistersReadWriteCycleSequence, MetalError> {
        self.prepare_registers_read_write_cycle_sequence_inner(
            source_owner,
            None,
            log_t,
            gamma,
            carry_operand_claims,
        )
    }

    pub(crate) fn prepare_registers_read_write_cycle_sequence_primed(
        &self,
        source: PrimedRegistersSource,
        log_t: usize,
        gamma: AkitaField,
        carry_operand_claims: bool,
    ) -> Result<RegistersReadWriteCycleSequence, MetalError> {
        self.prepare_registers_read_write_cycle_sequence_inner(
            source.rows,
            Some(source.buffer),
            log_t,
            gamma,
            carry_operand_claims,
        )
    }

    fn prepare_registers_read_write_cycle_sequence_inner(
        &self,
        owner: Arc<AlignedPackedRegisterRows>,
        primed: Option<Buffer>,
        log_t: usize,
        gamma: AkitaField,
        carry_operand_claims: bool,
    ) -> Result<RegistersReadWriteCycleSequence, MetalError> {
        let min_log_t = if carry_operand_claims { 10 } else { 7 };
        if !(min_log_t..=28).contains(&log_t) {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write sequence geometry is unsupported",
            ));
        }
        let cycles = 1usize << log_t;
        let rows = owner.device_view();
        let source_bytes = rows.allocation_bytes();
        let required_bytes = rows
            .layout()
            .total_bytes_for_rows(rows.rows())
            .ok_or(MetalError::InputTooLong(rows.rows()))?;
        if rows.rows() == 0
            || rows.rows() > cycles
            || !rows
                .as_ptr()
                .addr()
                .is_multiple_of(PACKED_REGISTER_ROWS_ALIGNMENT)
            || !source_bytes.is_multiple_of(PACKED_REGISTER_ROWS_ALIGNMENT)
            || source_bytes < required_bytes
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "packed source does not satisfy the cycle-sequence contract",
            ));
        }
        let physical_rows = rows.rows();
        let remap_registers = rows.remaps_registers();
        let register_map = rows.register_map();
        let register_unmap = rows.register_unmap();
        if rows.active_registers() > MAX_REGISTER_BLOCK_CAPACITY {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write Metal state has more than 64 active registers",
            ));
        }

        let mut direct_cooperative: [Option<ComputePipelineState>; 5] = Default::default();
        if carry_operand_claims {
            for (kind, slot) in direct_cooperative.iter_mut().enumerate().skip(1) {
                *slot = Some(self.compile_registers_read_write_direct_pipeline(kind as u32)?);
            }
        } else {
            direct_cooperative[0] = Some(self.compile_registers_read_write_direct_pipeline(0)?);
        }
        let pipelines = SequencePipelines {
            first_message_intersection: self.compile_registers_read_write_source_pipeline(
                REGISTERS_READ_WRITE_FIRST_MESSAGE_INTERSECTION_PIPELINE,
                remap_registers,
            )?,
            stateless_bootstrap: self.compile_registers_read_write_source_pipeline(
                REGISTERS_READ_WRITE_STATELESS_BOOTSTRAP_PIPELINE,
                remap_registers,
            )?,
            stateless_replay_bootstrap: self.compile_registers_read_write_source_pipeline(
                REGISTERS_READ_WRITE_STATELESS_REPLAY_BOOTSTRAP_PIPELINE,
                remap_registers,
            )?,
            stateless_replay_three: self.compile_registers_read_write_source_pipeline(
                REGISTERS_READ_WRITE_STATELESS_REPLAY_THREE_PIPELINE,
                remap_registers,
            )?,
            replay_four_materialize: self.compile_registers_read_write_source_pipeline(
                REGISTERS_READ_WRITE_REPLAY_FOUR_MATERIALIZE_PIPELINE,
                remap_registers,
            )?,
            geometry: self.compile_named_pipeline(REGISTERS_READ_WRITE_GEOMETRY_PIPELINE)?,
            wide_indexed_state_message: self
                .compile_named_pipeline(REGISTERS_READ_WRITE_WIDE_INDEXED_STATE_MESSAGE_PIPELINE)?,
            wide_transition_cooperative: self.compile_named_pipeline(
                REGISTERS_READ_WRITE_WIDE_TRANSITION_COOPERATIVE_PIPELINE,
            )?,
            direct_cooperative,
            reduction: self.compile_named_pipeline(REGISTERS_READ_WRITE_REDUCTION_PIPELINE)?,
        };
        let mut all_pipelines = vec![
            &pipelines.first_message_intersection,
            &pipelines.stateless_bootstrap,
            &pipelines.stateless_replay_bootstrap,
            &pipelines.stateless_replay_three,
            &pipelines.replay_four_materialize,
            &pipelines.geometry,
            &pipelines.wide_indexed_state_message,
            &pipelines.wide_transition_cooperative,
            &pipelines.reduction,
        ];
        all_pipelines.extend(pipelines.direct_cooperative.iter().flatten());
        let mut min_limits = Self::limits(all_pipelines[0]);
        let mut static_tg = 0u64;
        for &pipeline in &all_pipelines {
            let limits = Self::limits(pipeline);
            if limits.thread_execution_width != REGISTERS_READ_WRITE_SIMD_WIDTH {
                return Err(MetalError::UnsupportedRegistersReadWriteExecutionWidth {
                    expected: REGISTERS_READ_WRITE_SIMD_WIDTH,
                    got: limits.thread_execution_width,
                });
            }
            min_limits.max_total_threads_per_threadgroup = min_limits
                .max_total_threads_per_threadgroup
                .min(limits.max_total_threads_per_threadgroup);
            static_tg = static_tg.max(limits.static_threadgroup_memory_length);
        }
        let threads =
            Self::resolve_threadgroup_width(Some(REGISTERS_READ_WRITE_THREADS), min_limits)?;
        if threads != REGISTERS_READ_WRITE_THREADS
            || static_tg > REGISTERS_READ_WRITE_THREADGROUP_BYTES_MAX
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write sequence pipeline exceeds its checked schedule",
            ));
        }

        let first_groups = (cycles / 2).div_ceil(threads);
        let max_eq = 1usize << log_t.div_ceil(2);
        let scratch = SequenceScratch::new(self, first_groups, max_eq)?;
        self.validate_buffer_length(checked_u64(source_bytes)?)?;
        let base_bytes = source_bytes
            .checked_add(scratch.bytes)
            .ok_or(MetalError::InputTooLong(source_bytes))?;
        self.validate_additional_working_set(checked_u64(base_bytes)?)?;
        let source = match primed {
            Some(source) => source,
            // SAFETY: geometry checks above validate the mapping, which is
            // the packed rows' one allocation, and the sequence retains its
            // owner until the GPU is done reading it.
            None => unsafe {
                allocate_no_copy_buffer(
                    &self.device,
                    rows.as_ptr().cast_mut().cast::<c_void>(),
                    source_bytes as u64,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )?
            },
        };
        let mut register_map_buffer = new_buffer::<u8>(
            self,
            register_map.len(),
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: freshly allocated shared buffer with no cloned handle or in-flight GPU access.
        unsafe { buffer_slice_mut::<u8>(&mut register_map_buffer, register_map.len())? }
            .copy_from_slice(&register_map);
        Ok(RegistersReadWriteCycleSequence {
            context: self.clone(),
            pipelines,
            source: Some(source),
            source_owner: Some(owner),
            retired_source_resources: None,
            source_retirement: None,
            register_unmap,
            register_map: register_map_buffer,
            remap_registers,
            carry_operand_claims,
            scratch,
            state: None,
            final_operand_state: None,
            pending_geometry: None,
            anticipated_geometries: [None, None, None],
            workspace: None,
            physical_rows,
            cycles,
            log_t,
            rounds_bound: 0,
            initial_message_emitted: false,
            bound_challenges_prefix: [AkitaField::zero(); 5],
            rs1_weights: carry_operand_claims.then(|| vec![AkitaField::one()]),
            gamma,
            threads,
        })
    }
}

impl SequenceScratch {
    fn new(
        context: &SolinasMetal,
        partial_count: usize,
        max_eq_fields: usize,
    ) -> Result<Self, MetalError> {
        let shared = MTLResourceOptions::StorageModeShared;
        let e_in = new_buffer::<Fp128>(context, max_eq_fields, shared)?;
        let e_out = new_buffer::<Fp128>(context, max_eq_fields, shared)?;
        let lut = new_buffer::<Fp128>(context, SCRATCH_LUT_FIELDS, shared)?;
        let partial_a = new_buffer::<Fp128>(context, 2 * partial_count.max(1), shared)?;
        let partial_b = new_buffer::<Fp128>(context, 2 * partial_count.max(1), shared)?;
        let geometry_counts = new_buffer::<u32>(context, partial_count.max(1), shared)?;
        let bytes = [
            e_in.length(),
            e_out.length(),
            lut.length(),
            partial_a.length(),
            partial_b.length(),
            geometry_counts.length(),
        ]
        .into_iter()
        .try_fold(0usize, |total, len| {
            total
                .checked_add(len as usize)
                .ok_or(MetalError::InputTooLong(total))
        })?;
        Ok(Self {
            e_in,
            e_out,
            lut,
            partial_a,
            partial_b,
            geometry_counts,
            bytes,
        })
    }
}

impl RegistersReadWriteCycleSequence {
    pub(crate) const fn carries_operand_claims(&self) -> bool {
        self.carry_operand_claims
    }

    pub(crate) fn set_gamma(&mut self, gamma: AkitaField) {
        debug_assert_eq!(self.rounds_bound, 0);
        debug_assert!(!self.initial_message_emitted);
        self.gamma = gamma;
    }

    pub(crate) fn attach_workspace(&mut self, workspace: RegistersReadWriteWorkspace) {
        self.workspace = Some(workspace);
    }

    fn bind_source(&self, encoder: &ComputeCommandEncoderRef) -> Result<(), MetalError> {
        let source = self
            .source
            .as_ref()
            .ok_or(MetalError::InvalidRegistersReadWriteState(
                "registers read-write packed source was retired before its last use",
            ))?;
        encoder.set_buffer(0, Some(source), 0);
        if self.remap_registers {
            encoder.set_buffer(26, Some(&self.register_map), 0);
        }
        Ok(())
    }

    fn retire_source(&mut self) -> Result<(), MetalError> {
        let Some(source) = self.source.take() else {
            return Ok(());
        };
        if self.retired_source_resources.is_some() || self.source_retirement.is_some() {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write source retirement was scheduled twice",
            ));
        }
        self.retired_source_resources = Some(RetiredSourceResources {
            _source: source,
            _source_owner: self.source_owner.take(),
        });
        Ok(())
    }

    fn start_source_retirement(&mut self) -> Result<(), MetalError> {
        let resources = self.retired_source_resources.take().ok_or(
            MetalError::InvalidRegistersReadWriteState(
                "registers read-write source retirement has no resources",
            ),
        )?;
        let handle = Builder::new()
            .name("jolt-register-source-retirement".to_owned())
            .spawn(move || drop(resources))
            .map_err(|_| {
                MetalError::InvalidRegistersReadWriteState(
                    "failed to spawn registers read-write source retirement",
                )
            })?;
        self.source_retirement = Some(PendingSourceRetirement {
            handle: Some(handle),
        });
        Ok(())
    }

    pub(crate) fn message(
        &mut self,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        gamma: AkitaField,
    ) -> Result<RegistersReadWriteCycleObservation, MetalError> {
        if self.initial_message_emitted || self.state.is_some() || self.rounds_bound != 0 {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write initial message was emitted twice",
            ));
        }
        self.write_weights(0, e_in, e_out)?;
        let pair_count = self.physical_rows.div_ceil(2);
        let groups = pair_count.div_ceil(self.threads);
        let params = FirstMessageParams {
            row_count: checked_u32(self.physical_rows)?,
            pair_count: checked_u32(pair_count)?,
            output_stride: checked_u32(groups)?,
            e_in_length: checked_u32(e_in.len())?,
        };
        let gamma_sq = Fp128::from_jolt_field(&(gamma * gamma));
        let gamma = Fp128::from_jolt_field(&gamma);
        let quadratic = autoreleasepool(|| {
            let command = create_command_buffer(&self.context.queue)?;
            let encoder = &create_compute_encoder(&command)?;
            encoder.set_compute_pipeline_state(&self.pipelines.first_message_intersection);
            if let Err(error) = self.bind_source(encoder) {
                encoder.end_encoding();
                return Err(error);
            }
            encoder.set_buffer(1, Some(&self.scratch.e_in), 0);
            encoder.set_buffer(2, Some(&self.scratch.e_out), 0);
            encoder.set_buffer(3, Some(&self.scratch.partial_a), 0);
            set_inline_bytes(encoder, 4, &params);
            set_inline_bytes(encoder, 5, &gamma);
            set_inline_bytes(encoder, 6, &gamma_sq);
            dispatch_1d(encoder, groups, self.threads);
            self.finish_quadratic_command(&command, encoder, groups)
        })?;
        self.initial_message_emitted = true;
        Ok(RegistersReadWriteCycleObservation { quadratic })
    }

    pub(crate) fn bind_and_message(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<RegistersReadWriteCycleObservation, MetalError> {
        if !self.initial_message_emitted
            || self.rounds_bound + 1 >= self.log_t
            || e_in.is_empty()
            || e_out.is_empty()
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write bind/message is outside the cycle phase",
            ));
        }
        let new_rounds_bound = self.rounds_bound + 1;
        if new_rounds_bound <= self.bound_challenges_prefix.len() {
            self.bound_challenges_prefix[new_rounds_bound - 1] = challenge;
        }
        // Defer dropping the multi-GB shared source buffer until round 10 so
        // the Metal/IOKit unmap overlaps lightweight late rounds rather than
        // stalling round 5's bandwidth-heavy wide transition kernel.
        if new_rounds_bound == 10 && self.retired_source_resources.is_some() {
            self.start_source_retirement()?;
        }
        if let Some(CycleState::HostDirect(input)) = self.state.as_ref() {
            if e_in.len() * e_out.len() != 1usize << (self.log_t - new_rounds_bound - 1) {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write equality weights have the wrong domain",
                ));
            }
            let (output_host, quadratic) = input.bind_and_message(challenge, e_in, e_out)?;
            self.state = Some(CycleState::HostDirect(output_host));
            self.rounds_bound = new_rounds_bound;
            return Ok(RegistersReadWriteCycleObservation { quadratic });
        }
        self.write_weights(new_rounds_bound, e_in, e_out)?;
        let output_blocks = (self.cycles >> self.rounds_bound) / 2;
        let work_items = output_blocks / 2;
        let groups = work_items.div_ceil(self.threads);

        self.update_rs1_weights(new_rounds_bound, challenge)?;

        if new_rounds_bound <= 3 {
            let quadratic = self.run_stateless_round(
                new_rounds_bound,
                challenge,
                output_blocks,
                work_items,
                e_in.len(),
            )?;
            self.rounds_bound = new_rounds_bound;
            return Ok(RegistersReadWriteCycleObservation { quadratic });
        }

        let geometry = match new_rounds_bound {
            4..=6 => self.anticipated_geometries[new_rounds_bound - 4]
                .take()
                .ok_or(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write sequence is missing anticipated geometry",
                ))?,
            _ => self
                .pending_geometry
                .take()
                .ok_or(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write sequence is missing anticipated geometry",
                ))?,
        };
        if geometry.blocks != output_blocks {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write anticipated geometry has the wrong block count",
            ));
        }

        let odd_bank = (new_rounds_bound & 1) == 1;
        if let Some(ws) = self.workspace.as_mut() {
            ws.reset_bank(odd_bank);
        }
        let min_takeover_round = if self.carry_operand_claims {
            HOST_DIRECT_TAKEOVER_CARRY_MIN_ROUND
        } else {
            HOST_DIRECT_TAKEOVER_PLAIN_MIN_ROUND
        };
        let takeover_to_host = matches!(self.state, Some(CycleState::Direct(_)))
            && new_rounds_bound >= min_takeover_round
            && (2..=HOST_DIRECT_TAKEOVER_MAX_BLOCKS).contains(&output_blocks);

        let bank = self.workspace.as_mut().map(|ws| (ws, odd_bank));
        let output_state = if new_rounds_bound == 4 {
            CycleState::WideIndexed(WideIndexedStateBuffers::new(
                &self.context,
                geometry,
                MTLResourceOptions::StorageModePrivate,
                bank,
            )?)
        } else {
            let operand_bytes =
                operand_carry_element_bytes(self.carry_operand_claims, new_rounds_bound);
            let options = if takeover_to_host {
                MTLResourceOptions::StorageModeShared
            } else {
                MTLResourceOptions::StorageModePrivate
            };
            let bank = if takeover_to_host
                && !bank.as_ref().is_some_and(|(ws, _)| ws.is_host_accessible())
            {
                None
            } else {
                bank
            };
            CycleState::Direct(DirectStateBuffers::new(
                &self.context,
                geometry,
                options,
                operand_bytes,
                bank,
            )?)
        };

        let skip_next_geom = takeover_to_host || new_rounds_bound == 4 || new_rounds_bound == 5;
        let next_geometry_buffers = if skip_next_geom {
            None
        } else {
            Some((
                alloc_persistent_geometry::<u16>(
                    &self.context,
                    work_items,
                    self.workspace.as_mut(),
                )?,
                alloc_persistent_geometry::<u64>(
                    &self.context,
                    work_items,
                    self.workspace.as_mut(),
                )?,
            ))
        };
        let additional_bytes = output_state.non_arena_bytes()
            + next_geometry_buffers
                .as_ref()
                .map_or(0, |(o, m)| o.non_arena_bytes() + m.non_arena_bytes());
        self.context
            .validate_additional_working_set(checked_u64(additional_bytes)?)?;

        let (dispatch_output_blocks, dispatch_work_items, dispatch_groups) =
            if (4..=14).contains(&new_rounds_bound) {
                let rows_per_output = 1usize << new_rounds_bound;
                let active_out = self.physical_rows.div_ceil(rows_per_output);
                let active_work = self.physical_rows.div_ceil(2 * rows_per_output);
                (active_out, active_work, active_work.div_ceil(self.threads))
            } else {
                (output_blocks, work_items, groups)
            };
        let skip_output_cols = matches!(output_state, CycleState::Direct(_)) && !takeover_to_host;
        let items_per_group = if matches!(
            (&self.state, &output_state),
            (None, CycleState::WideIndexed(_))
        ) {
            SPARSE_COOPERATIVE_WORK_ITEMS_PER_GROUP
        } else {
            DIRECT_COOPERATIVE_WORK_ITEMS_PER_GROUP
        };
        let carry_kind = operand_carry_kind(self.carry_operand_claims, new_rounds_bound);
        let params = SequenceParams {
            row_count: checked_u32(self.physical_rows)?,
            output_blocks: checked_u32(dispatch_output_blocks)?,
            output_capacity: u32::from(skip_output_cols),
            work_items: checked_u32(dispatch_work_items)?,
            output_stride: checked_u32(dispatch_work_items.div_ceil(items_per_group))?,
            e_in_length: checked_u32(e_in.len())?,
            emit_operand: carry_kind,
        };
        let next_geometry = next_geometry_buffers
            .as_ref()
            .map(|(offsets, masks)| BindGeometry {
                groups: dispatch_groups,
                logical_blocks: work_items,
                offsets,
                masks,
            });
        let quadratic = self.submit_bind(
            challenge,
            params,
            carry_kind,
            &output_state,
            (4..=14).contains(&new_rounds_bound),
            next_geometry,
        )?;
        self.pending_geometry = next_geometry_buffers
            .map(|(offsets, masks)| {
                self.read_geometry_with_counts(
                    work_items,
                    groups,
                    offsets,
                    masks,
                    &self.scratch.geometry_counts,
                )
            })
            .transpose()?;
        self.state = Some(if takeover_to_host {
            let CycleState::Direct(direct) = &output_state else {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write host takeover requires direct output state",
                ));
            };
            CycleState::HostDirect(HostDirectState::from_shared_direct(&self.context, direct)?)
        } else {
            output_state
        });
        self.rounds_bound = new_rounds_bound;
        if new_rounds_bound == 4 {
            self.retire_source()?;
        }
        Ok(RegistersReadWriteCycleObservation { quadratic })
    }

    fn update_rs1_weights(
        &mut self,
        new_rounds_bound: usize,
        challenge: AkitaField,
    ) -> Result<(), MetalError> {
        let Some(rs1_weights) = self.rs1_weights.as_mut() else {
            return Ok(());
        };
        if new_rounds_bound <= 8 {
            let low_scale = AkitaField::one() - challenge;
            let old = rs1_weights.as_slice();
            let mut next = Vec::with_capacity(2 * old.len());
            next.extend(old.iter().map(|w| *w * low_scale));
            next.extend(old.iter().map(|w| *w * challenge));
            *rs1_weights = next;
        }
        if new_rounds_bound == 8 {
            let mut nibble_lut = Vec::with_capacity(64 * 16);
            for nib in 0..64usize {
                let base = 4 * nib;
                for mask in 0..16usize {
                    let mut sum = AkitaField::zero();
                    for bit in 0..4usize {
                        if (mask >> bit) & 1 != 0 {
                            sum += rs1_weights[base + bit];
                        }
                    }
                    nibble_lut.push(sum);
                }
            }
            // SAFETY: exclusive host access to `scratch.lut` with no GPU command in flight.
            unsafe { write_fields(&mut self.scratch.lut, &nibble_lut)? };
        }
        Ok(())
    }

    fn run_stateless_round(
        &mut self,
        round: usize,
        challenge: AkitaField,
        output_blocks: usize,
        work_items: usize,
        e_in_len: usize,
    ) -> Result<[AkitaField; 2], MetalError> {
        let active_work_items = self.physical_rows.div_ceil(1usize << (round + 1));
        let active_groups = active_work_items.div_ceil(self.threads);
        let params = SequenceParams {
            row_count: checked_u32(self.physical_rows)?,
            output_blocks: checked_u32(output_blocks)?,
            output_capacity: 0,
            work_items: checked_u32(active_work_items)?,
            output_stride: checked_u32(active_groups)?,
            e_in_length: checked_u32(e_in_len)?,
            emit_operand: 0,
        };
        match round {
            1 => {
                let weights = R1Weights::new(challenge, self.gamma);
                self.submit_stateless_message(
                    &self.pipelines.stateless_bootstrap,
                    &weights,
                    params,
                    active_groups,
                )
            }
            2 => {
                let weights =
                    R2Weights::new(self.bound_challenges_prefix[0], challenge, self.gamma);
                self.submit_stateless_message(
                    &self.pipelines.stateless_replay_bootstrap,
                    &weights,
                    params,
                    active_groups,
                )
            }
            _ => {
                let block_counts = [work_items, work_items / 2, work_items / 4];
                let mut bufs = Vec::with_capacity(3);
                let mut additional = 0usize;
                for &blocks in &block_counts {
                    let groups = blocks.div_ceil(self.threads);
                    let counts = new_buffer::<u32>(
                        &self.context,
                        groups,
                        MTLResourceOptions::StorageModeShared,
                    )?;
                    let offsets = alloc_persistent_geometry::<u16>(
                        &self.context,
                        blocks,
                        self.workspace.as_mut(),
                    )?;
                    let masks = alloc_persistent_geometry::<u64>(
                        &self.context,
                        blocks,
                        self.workspace.as_mut(),
                    )?;
                    additional += counts.length() as usize
                        + offsets.non_arena_bytes()
                        + masks.non_arena_bytes();
                    bufs.push((blocks, groups, counts, offsets, masks));
                }
                self.context
                    .validate_additional_working_set(checked_u64(additional)?)?;
                let level_params = |i: usize| -> Result<SequenceParams, MetalError> {
                    Ok(SequenceParams {
                        output_capacity: 2,
                        work_items: checked_u32(bufs[i].0)?,
                        output_stride: checked_u32(bufs[i].1)?,
                        ..params
                    })
                };
                let levels = [
                    ReplayGeometryLevel {
                        params,
                        groups: bufs[0].1,
                        counts: &bufs[0].2,
                        offsets: &bufs[0].3,
                        masks: &bufs[0].4,
                    },
                    ReplayGeometryLevel {
                        params: level_params(1)?,
                        groups: bufs[1].1,
                        counts: &bufs[1].2,
                        offsets: &bufs[1].3,
                        masks: &bufs[1].4,
                    },
                    ReplayGeometryLevel {
                        params: level_params(2)?,
                        groups: bufs[2].1,
                        counts: &bufs[2].2,
                        offsets: &bufs[2].3,
                        masks: &bufs[2].4,
                    },
                ];
                let quadratic = self.submit_stateless_replay_three(
                    challenge,
                    active_groups,
                    block_counts[0],
                    &levels,
                )?;
                for (i, (blocks, groups, counts, offsets, masks)) in bufs.into_iter().enumerate() {
                    self.anticipated_geometries[i] = Some(
                        self.read_geometry_with_counts(blocks, groups, offsets, masks, &counts)?,
                    );
                }
                Ok(quadratic)
            }
        }
    }

    pub(crate) fn finish(
        &mut self,
        challenge: AkitaField,
    ) -> Result<RegistersReadWriteCycleFinish, MetalError> {
        self.retired_source_resources = None;
        if let Some(retirement) = self.source_retirement.take() {
            retirement.join()?;
        }
        if !self.initial_message_emitted || self.rounds_bound + 1 != self.log_t {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write finish needs the final cycle challenge",
            ));
        }
        let Some(CycleState::HostDirect(input)) = self.state.take() else {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write finish requires host direct state",
            ));
        };
        let (roots, increment, final_operand_state) =
            input.finish(challenge, |col| self.original_register_column(col))?;
        self.rounds_bound += 1;
        self.final_operand_state = Some(final_operand_state);
        self.pending_geometry = None;
        self.anticipated_geometries = [None, None, None];
        self.workspace = None;
        Ok(RegistersReadWriteCycleFinish { roots, increment })
    }

    pub(crate) fn operand_claims(
        &self,
        cycle_point: &[AkitaField],
        address_point: &[AkitaField],
    ) -> Result<[AkitaField; 2], MetalError> {
        if self.rounds_bound != self.log_t
            || cycle_point.len() != self.log_t
            || address_point.is_empty()
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write operand claims need the fully bound cycle state",
            ));
        }
        let state =
            self.final_operand_state
                .as_ref()
                .ok_or(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write final cycle state is missing",
                ))?;
        let carried_rs1 =
            state
                .carried_rs1
                .as_deref()
                .ok_or(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write operand claims requested without carried rs1 state",
                ))?;
        let gamma_sq_inv = (self.gamma * self.gamma).inverse().ok_or(
            MetalError::InvalidRegistersReadWriteState(
                "registers read-write operand claims require nonzero gamma",
            ),
        )?;
        let address_evals = EqPolynomial::<AkitaField>::evals(address_point, None);
        let (mut combined_claim, mut rs1_claim) = (AkitaField::zero(), AkitaField::zero());
        for ((&raw_column, &combined_ra), &rs1) in state
            .columns
            .iter()
            .zip(&state.combined_ra)
            .zip(carried_rs1)
        {
            let column = usize::from(self.original_register_column(raw_column)?);
            let weight =
                address_evals
                    .get(column)
                    .ok_or(MetalError::InvalidRegistersReadWriteState(
                        "registers read-write final column is outside the address domain",
                    ))?;
            combined_claim += *weight * combined_ra;
            rs1_claim += *weight * rs1;
        }
        Ok([
            rs1_claim,
            (combined_claim - self.gamma * rs1_claim) * gamma_sq_inv,
        ])
    }

    fn original_register_column(&self, column: u8) -> Result<u8, MetalError> {
        if !self.remap_registers {
            return Ok(column);
        }
        self.register_unmap.get(usize::from(column)).copied().ok_or(
            MetalError::InvalidRegistersReadWriteState(
                "registers read-write dense column is outside the active register map",
            ),
        )
    }

    fn read_geometry_with_counts(
        &self,
        blocks: usize,
        groups: usize,
        offsets: BufferSlice,
        masks: BufferSlice,
        counts_buffer: &Buffer,
    ) -> Result<StateGeometry, MetalError> {
        if groups != blocks.div_ceil(self.threads) {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write geometry has the wrong group count",
            ));
        }
        let check_len =
            |have: u64, count: usize, elem: usize, msg: &'static str| -> Result<(), MetalError> {
                let need = count
                    .checked_mul(elem)
                    .ok_or(MetalError::InputTooLong(count))?;
                if have < need as u64 {
                    return Err(MetalError::InvalidRegistersReadWriteState(msg));
                }
                Ok(())
            };
        check_len(
            offsets.length,
            blocks,
            size_of::<u16>(),
            "registers read-write geometry offset buffer is too short",
        )?;
        check_len(
            masks.length,
            blocks,
            size_of::<u64>(),
            "registers read-write geometry mask buffer is too short",
        )?;
        check_len(
            counts_buffer.length(),
            groups,
            size_of::<u32>(),
            "registers read-write geometry count buffer is too short",
        )?;
        // SAFETY: the command buffer writing `counts_buffer` has completed.
        let counts = unsafe { buffer_slice::<u32>(counts_buffer, groups)? };
        let mut tile_bases = Vec::with_capacity(groups);
        let mut slots = 0u64;
        for &count in counts {
            tile_bases.push(u32::try_from(slots).map_err(|_| {
                MetalError::InvalidRegistersReadWriteState(
                    "registers read-write live state exceeds u32 indexing",
                )
            })?);
            if count > u32::from(u16::MAX) {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write tile offset exceeds u16",
                ));
            }
            slots = slots
                .checked_add(u64::from(count))
                .ok_or(MetalError::InputTooLong(blocks))?;
        }
        let slots = usize::try_from(slots).map_err(|_| MetalError::InputTooLong(blocks))?;
        Ok(StateGeometry {
            blocks,
            slots,
            tile_bases,
            offsets,
            masks,
        })
    }

    fn write_weights(
        &mut self,
        rounds_bound: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(), MetalError> {
        if e_in.is_empty()
            || e_out.is_empty()
            || e_in.len() * e_out.len() != 1usize << (self.log_t - rounds_bound - 1)
        {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write equality weights have the wrong domain",
            ));
        }
        // SAFETY: exclusive host access to `scratch.e_in` and `scratch.e_out` with no GPU command in flight.
        unsafe {
            write_fields(&mut self.scratch.e_in, e_in)?;
            write_fields(&mut self.scratch.e_out, e_out)
        }
    }

    fn finish_quadratic_command(
        &self,
        command: &CommandBufferRef,
        encoder: &ComputeCommandEncoderRef,
        groups: usize,
    ) -> Result<[AkitaField; 2], MetalError> {
        let reduce_result = encode_column_reductions(
            encoder,
            &self.pipelines.reduction,
            &self.scratch.partial_a,
            &self.scratch.partial_b,
            groups,
            2,
            REGISTERS_READ_WRITE_SIMD_WIDTH,
        );
        encoder.end_encoding();
        let final_in_a = reduce_result?;
        command.commit();
        command.wait_until_completed();
        validate_completed_command(command)?;
        let output = if final_in_a {
            &self.scratch.partial_a
        } else {
            &self.scratch.partial_b
        };
        // SAFETY: the command buffer writing `output` has completed above.
        unsafe { read_quadratic(&self.context, output) }
    }

    fn submit_stateless_message<W: Copy>(
        &self,
        pipeline: &ComputePipelineState,
        weights: &W,
        params: SequenceParams,
        groups: usize,
    ) -> Result<[AkitaField; 2], MetalError> {
        autoreleasepool(|| {
            let command = create_command_buffer(&self.context.queue)?;
            let encoder = &create_compute_encoder(&command)?;
            encoder.set_compute_pipeline_state(pipeline);
            if let Err(error) = self.bind_source(encoder) {
                encoder.end_encoding();
                return Err(error);
            }
            set_inline_bytes(encoder, 1, weights);
            encoder.set_buffer(2, Some(&self.scratch.e_in), 0);
            encoder.set_buffer(3, Some(&self.scratch.e_out), 0);
            encoder.set_buffer(4, Some(&self.scratch.partial_a), 0);
            set_inline_bytes(encoder, 5, &params);
            dispatch_1d(encoder, groups, self.threads);
            self.finish_quadratic_command(&command, encoder, groups)
        })
    }

    fn encode_geometry_pass(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input_masks: &BufferSlice,
        level: &ReplayGeometryLevel<'_>,
    ) {
        encoder.set_compute_pipeline_state(&self.pipelines.geometry);
        set_slice(encoder, 0, input_masks);
        encoder.set_buffer(1, Some(level.counts), 0);
        set_slice(encoder, 2, level.offsets);
        set_slice(encoder, 3, level.masks);
        set_inline_bytes(encoder, 4, &level.params);
        dispatch_1d(encoder, level.groups, self.threads);
    }

    fn submit_stateless_replay_three(
        &self,
        challenge: AkitaField,
        groups: usize,
        wide_future_blocks: usize,
        levels: &[ReplayGeometryLevel<'_>; 3],
    ) -> Result<[AkitaField; 2], MetalError> {
        let [wide, direct, direct_next] = levels;
        let params = wide.params;
        let weights = R3StatelessWeights::new(
            self.bound_challenges_prefix[0],
            self.bound_challenges_prefix[1],
            challenge,
            self.gamma,
        );
        let zero_wide_suffix = geometry_zero_suffix(
            params.work_items as usize,
            wide_future_blocks,
            groups,
            wide.groups,
        )?;
        autoreleasepool(|| {
            let command = create_command_buffer(&self.context.queue)?;
            if let Some((offsets, masks, counts)) = zero_wide_suffix {
                let encoder = &create_blit_encoder(&command)?;
                fill_slice_range(encoder, wide.offsets, offsets, 0);
                fill_slice_range(encoder, wide.masks, masks, 0);
                if counts.length > 0 {
                    encoder.fill_buffer(wide.counts, counts, 0);
                }
                encoder.end_encoding();
            }
            let encoder = &create_compute_encoder(&command)?;
            encoder.set_compute_pipeline_state(&self.pipelines.stateless_replay_three);
            if let Err(error) = self.bind_source(encoder) {
                encoder.end_encoding();
                return Err(error);
            }
            set_inline_bytes(encoder, 1, &weights);
            encoder.set_buffer(2, Some(&self.scratch.e_in), 0);
            encoder.set_buffer(3, Some(&self.scratch.e_out), 0);
            encoder.set_buffer(4, Some(&self.scratch.partial_a), 0);
            set_inline_bytes(encoder, 5, &params);
            encoder.set_buffer(6, Some(wide.counts), 0);
            set_slice(encoder, 7, wide.offsets);
            set_slice(encoder, 8, wide.masks);
            dispatch_1d(encoder, groups, self.threads);
            self.encode_geometry_pass(encoder, wide.masks, direct);
            self.encode_geometry_pass(encoder, direct.masks, direct_next);
            self.finish_quadratic_command(&command, encoder, groups)
        })
    }

    fn submit_bind(
        &mut self,
        challenge: AkitaField,
        params: SequenceParams,
        operand_carry_kind: u32,
        output_state: &CycleState,
        clear_output_suffix: bool,
        next_geometry: Option<BindGeometry<'_>>,
    ) -> Result<[AkitaField; 2], MetalError> {
        let message_groups = params.output_stride as usize;
        if message_groups > self.scratch.partial_a.length() as usize / (2 * size_of::<Fp128>()) {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write partial scratch is too short",
            ));
        }
        let challenge_field = challenge;
        let challenge = Fp128::from_jolt_field(&challenge);
        let output_common = match output_state {
            CycleState::WideIndexed(state) => &state.common,
            CycleState::Direct(state) => &state.common,
            CycleState::HostDirect(_) => {
                return Err(MetalError::InvalidRegistersReadWriteState(
                    "registers read-write submit_bind cannot target host direct state",
                ));
            }
        };
        let zero_suffix = next_geometry
            .as_ref()
            .map(|g| {
                geometry_zero_suffix(
                    params.work_items as usize,
                    g.logical_blocks,
                    g.groups,
                    g.logical_blocks.div_ceil(self.threads),
                )
                .map(|opt| opt.map(|(o, m, c)| (g.offsets, g.masks, o, m, c)))
            })
            .transpose()?
            .flatten();
        let active_out = params.output_blocks as usize;
        let output_zero_suffix = if clear_output_suffix && active_out < output_common.blocks {
            Some((
                suffix_range::<u8>(active_out, output_common.blocks)?,
                suffix_range::<Fp128>(active_out, output_common.blocks)?,
            ))
        } else {
            None
        };
        match (self.state.as_ref(), output_state) {
            (None, CycleState::WideIndexed(_)) => {
                let mut ch = [AkitaField::zero(); 4];
                ch[..3].copy_from_slice(&self.bound_challenges_prefix[..3]);
                ch[3] = challenge_field;
                let r4_luts = R4NibbleLuts::new(&ch, self.gamma);
                // SAFETY: exclusive host access to `scratch.lut` before encoding the command buffer.
                let lut = unsafe { buffer_slice_mut::<R4NibbleLuts>(&mut self.scratch.lut, 1)? };
                lut[0] = r4_luts;
            }
            (Some(CycleState::WideIndexed(_)), CycleState::Direct(_)) => {
                let mut ch = [AkitaField::zero(); 5];
                ch[..4].copy_from_slice(&self.bound_challenges_prefix[..4]);
                ch[4] = challenge_field;
                let r5_luts = R5NibbleLuts::new(&ch, self.gamma);
                // SAFETY: exclusive host access to `scratch.lut` before encoding the command buffer.
                let lut = unsafe { buffer_slice_mut::<R5NibbleLuts>(&mut self.scratch.lut, 1)? };
                lut[0] = r5_luts;
            }
            _ => {}
        }
        autoreleasepool(|| {
            let command = create_command_buffer(&self.context.queue)?;
            if zero_suffix.is_some() || output_zero_suffix.is_some() {
                let encoder = &create_blit_encoder(&command)?;
                if let Some((geom_offsets, geom_masks, offsets, masks, counts)) = zero_suffix {
                    fill_slice_range(encoder, geom_offsets, offsets, 0);
                    fill_slice_range(encoder, geom_masks, masks, 0);
                    if counts.length > 0 {
                        encoder.fill_buffer(&self.scratch.geometry_counts, counts, 0);
                    }
                }
                if let Some((lengths, increments)) = output_zero_suffix {
                    if params.output_capacity == 0
                        && !matches!(output_state, CycleState::WideIndexed(_))
                    {
                        fill_slice_range(encoder, &output_common.lengths, lengths, 0);
                    }
                    fill_slice_range(encoder, &output_common.increments, increments, 0);
                }
                encoder.end_encoding();
            }
            let encoder = &create_compute_encoder(&command)?;
            let encode_result = (|| -> Result<(), MetalError> {
                match (self.state.as_ref(), output_state) {
                    (None, CycleState::WideIndexed(output)) => {
                        let mut ch = [AkitaField::zero(); 4];
                        ch[..3].copy_from_slice(&self.bound_challenges_prefix[..3]);
                        ch[3] = challenge_field;
                        let mat_weights = R4MatWeights::new(&ch);
                        encoder.set_compute_pipeline_state(&self.pipelines.replay_four_materialize);
                        self.bind_source(encoder)?;
                        set_slices(
                            encoder,
                            1,
                            &[
                                &output.common.previous,
                                &output.common.next,
                                &output.common.values,
                                &output.ra,
                                &output.wa,
                                &output.common.increments,
                            ],
                        );
                        set_inline_bytes(encoder, 7, &mat_weights);
                        set_inline_bytes(encoder, 8, &params);
                        set_slice(encoder, 9, &output.common.offsets);
                        encoder.set_buffer(10, Some(&output.common.tile_bases), 0);
                        dispatch_1d(
                            encoder,
                            (params.output_blocks as usize)
                                .div_ceil(SPARSE_COOPERATIVE_WORK_ITEMS_PER_GROUP),
                            self.threads,
                        );

                        encoder
                            .set_compute_pipeline_state(&self.pipelines.wide_indexed_state_message);
                        set_slices(
                            encoder,
                            0,
                            &[
                                &output.common.masks,
                                &output.common.previous,
                                &output.common.next,
                                &output.common.values,
                                &output.ra,
                                &output.wa,
                                &output.common.increments,
                            ],
                        );
                        encoder.set_buffer(7, Some(&self.scratch.lut), 0);
                        encoder.set_buffer(9, Some(&self.scratch.e_in), 0);
                        encoder.set_buffer(10, Some(&self.scratch.e_out), 0);
                        encoder.set_buffer(11, Some(&self.scratch.partial_a), 0);
                        set_inline_bytes(encoder, 12, &params);
                        set_slice(encoder, 13, &output.common.offsets);
                        encoder.set_buffer(15, Some(&output.common.tile_bases), 0);
                    }
                    (Some(CycleState::WideIndexed(input)), CycleState::Direct(output)) => {
                        encoder.set_compute_pipeline_state(
                            &self.pipelines.wide_transition_cooperative,
                        );
                        bind_state_input(encoder, &input.common, &input.ra, &input.wa);
                        set_slices(
                            encoder,
                            6,
                            &[
                                &output.common.previous,
                                &output.common.next,
                                &output.common.values,
                                &output.ra,
                                &output.wa,
                                &output.common.increments,
                            ],
                        );
                        encoder.set_buffer(12, Some(&self.scratch.lut), 0);
                        encoder.set_buffer(13, Some(&self.scratch.e_in), 0);
                        encoder.set_buffer(14, Some(&self.scratch.e_out), 0);
                        encoder.set_buffer(15, Some(&self.scratch.partial_a), 0);
                        set_inline_bytes(encoder, 16, &challenge);
                        set_inline_bytes(encoder, 17, &params);
                        set_slice(encoder, 18, &input.common.offsets);
                        set_slice(encoder, 19, &output.common.offsets);
                        match output.operand.as_ref() {
                            Some(slice) => set_slice(encoder, 20, slice),
                            None => encoder.set_buffer(20, Some(&self.scratch.lut), 0),
                        }
                        encoder.set_buffer(21, Some(&input.common.tile_bases), 0);
                        encoder.set_buffer(22, Some(&output.common.tile_bases), 0);
                        set_slice(encoder, 23, &input.common.masks);
                    }
                    (Some(CycleState::Direct(input)), CycleState::Direct(output)) => {
                        if let Some(geom) = next_geometry.as_ref() {
                            self.encode_geometry_pass(
                                encoder,
                                &input.common.masks,
                                &ReplayGeometryLevel {
                                    params: SequenceParams {
                                        output_capacity: 4,
                                        ..params
                                    },
                                    groups: geom.groups,
                                    counts: &self.scratch.geometry_counts,
                                    offsets: geom.offsets,
                                    masks: geom.masks,
                                },
                            );
                        }
                        let pipeline = self
                            .pipelines
                            .direct_cooperative
                            .get(operand_carry_kind as usize)
                            .and_then(Option::as_ref)
                            .ok_or(MetalError::InvalidRegistersReadWriteState(
                                "registers read-write operand carry kind is unsupported",
                            ))?;
                        encoder.set_compute_pipeline_state(pipeline);
                        bind_state_input(encoder, &input.common, &input.ra, &input.wa);
                        set_slices(
                            encoder,
                            6,
                            &[
                                &output.common.lengths,
                                &output.common.columns,
                                &output.common.previous,
                                &output.common.next,
                                &output.common.values,
                                &output.ra,
                                &output.wa,
                                &output.common.increments,
                            ],
                        );
                        encoder.set_buffer(14, Some(&self.scratch.e_in), 0);
                        encoder.set_buffer(15, Some(&self.scratch.e_out), 0);
                        encoder.set_buffer(16, Some(&self.scratch.partial_a), 0);
                        set_inline_bytes(encoder, 17, &challenge);
                        set_inline_bytes(encoder, 18, &params);
                        set_slice(encoder, 19, &input.common.offsets);
                        set_slice(encoder, 20, &output.common.offsets);
                        encoder.set_buffer(21, Some(&self.scratch.lut), 0);
                        encoder.set_buffer(22, Some(&input.common.tile_bases), 0);
                        encoder.set_buffer(23, Some(&output.common.tile_bases), 0);
                        set_slice(encoder, 24, &input.common.masks);
                        match (input.operand.as_ref(), output.operand.as_ref()) {
                            (Some(input_op), Some(output_op)) => {
                                set_slice(encoder, 25, input_op);
                                set_slice(encoder, 26, output_op);
                            }
                            (None, None) => {
                                encoder.set_buffer(25, Some(&self.scratch.lut), 0);
                                encoder.set_buffer(26, Some(&self.scratch.lut), 0);
                            }
                            _ => {
                                return Err(MetalError::InvalidRegistersReadWriteState(
                                    "registers read-write operand carry changed across direct states",
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(MetalError::InvalidRegistersReadWriteState(
                            "registers read-write sequence state transition is invalid",
                        ));
                    }
                }
                dispatch_1d(encoder, message_groups, self.threads);
                Ok(())
            })();
            if let Err(error) = encode_result {
                encoder.end_encoding();
                return Err(error);
            }
            self.finish_quadratic_command(&command, encoder, message_groups)
        })
    }
}

impl WideIndexedStateBuffers {
    fn new(
        context: &SolinasMetal,
        geometry: StateGeometry,
        options: MTLResourceOptions,
        bank: Option<(&mut RegistersReadWriteWorkspace, bool)>,
    ) -> Result<Self, MetalError> {
        let mut alloc = StateAlloc::new(context, options, bank);
        let common = CommonStateBuffers::new(&mut alloc, geometry)?;
        let ra = alloc.alloc::<u32>(common.slots)?;
        let wa = alloc.alloc::<u16>(common.slots)?;
        let non_arena_bytes = common.non_arena_bytes + ra.non_arena_bytes() + wa.non_arena_bytes();
        Ok(Self {
            common,
            ra,
            wa,
            non_arena_bytes,
        })
    }
}

impl DirectStateBuffers {
    fn new(
        context: &SolinasMetal,
        geometry: StateGeometry,
        options: MTLResourceOptions,
        operand_element_bytes: Option<usize>,
        bank: Option<(&mut RegistersReadWriteWorkspace, bool)>,
    ) -> Result<Self, MetalError> {
        let mut alloc = StateAlloc::new(context, options, bank);
        let common = CommonStateBuffers::new(&mut alloc, geometry)?;
        let ra = alloc.alloc::<Fp128>(common.slots)?;
        let wa = alloc.alloc::<Fp128>(common.slots)?;
        let operand = operand_element_bytes
            .map(|bytes| alloc.alloc_bytes(common.slots, bytes))
            .transpose()?;
        let non_arena_bytes = common.non_arena_bytes
            + ra.non_arena_bytes()
            + wa.non_arena_bytes()
            + operand.as_ref().map_or(0, BufferSlice::non_arena_bytes);
        Ok(Self {
            common,
            ra,
            wa,
            operand,
            non_arena_bytes,
        })
    }
}

impl CommonStateBuffers {
    fn new(alloc: &mut StateAlloc<'_>, geometry: StateGeometry) -> Result<Self, MetalError> {
        let StateGeometry {
            blocks,
            slots,
            tile_bases,
            offsets,
            masks,
        } = geometry;
        if tile_bases.len() != blocks.div_ceil(STATE_TILE_BLOCKS) {
            return Err(MetalError::InvalidRegistersReadWriteState(
                "registers read-write geometry has the wrong tile count",
            ));
        }
        let mut tile_bases_buffer = new_buffer::<u32>(
            alloc.context,
            tile_bases.len(),
            MTLResourceOptions::StorageModeShared,
        )?;
        // SAFETY: freshly allocated shared buffer with no cloned handle or in-flight GPU access.
        unsafe { buffer_slice_mut::<u32>(&mut tile_bases_buffer, tile_bases.len())? }
            .copy_from_slice(&tile_bases);
        let lengths = alloc.alloc::<u8>(blocks)?;
        let columns = alloc.alloc::<u8>(slots)?;
        let previous = alloc.alloc::<u64>(slots)?;
        let next = alloc.alloc::<u64>(slots)?;
        let values = alloc.alloc::<Fp128>(slots)?;
        let increments = alloc.alloc::<Fp128>(blocks)?;
        let non_arena_bytes = alloc.non_arena_bytes
            + offsets.non_arena_bytes()
            + masks.non_arena_bytes()
            + tile_bases_buffer.length() as usize;
        Ok(Self {
            lengths,
            offsets,
            tile_bases: tile_bases_buffer,
            columns,
            previous,
            next,
            values,
            increments,
            masks,
            blocks,
            slots,
            non_arena_bytes,
        })
    }
}

fn dispatch_1d(encoder: &ComputeCommandEncoderRef, groups: usize, threads: usize) {
    encoder.dispatch_thread_groups(
        MTLSize::new(groups as u64, 1, 1),
        MTLSize::new(threads as u64, 1, 1),
    );
}

fn set_slice(encoder: &ComputeCommandEncoderRef, index: u64, slice: &BufferSlice) {
    encoder.set_buffer(index, Some(&slice.buffer), slice.offset);
}

fn set_slices(encoder: &ComputeCommandEncoderRef, first: u64, slices: &[&BufferSlice]) {
    for (i, slice) in slices.iter().enumerate() {
        set_slice(encoder, first + i as u64, slice);
    }
}

fn bind_state_input(
    encoder: &ComputeCommandEncoderRef,
    common: &CommonStateBuffers,
    ra: &BufferSlice,
    wa: &BufferSlice,
) {
    set_slices(
        encoder,
        0,
        &[
            &common.previous,
            &common.next,
            &common.values,
            ra,
            wa,
            &common.increments,
        ],
    );
}

fn fill_slice_range(
    encoder: &BlitCommandEncoderRef,
    slice: &BufferSlice,
    range: NSRange,
    value: u8,
) {
    debug_assert!(range.location + range.length <= slice.length);
    encoder.fill_buffer(
        &slice.buffer,
        NSRange::new(slice.offset + range.location, range.length),
        value,
    );
}

fn suffix_range<T>(active: usize, total: usize) -> Result<NSRange, MetalError> {
    let start = active
        .checked_mul(size_of::<T>())
        .ok_or(MetalError::InputTooLong(active))?;
    let len = total
        .checked_sub(active)
        .and_then(|count| count.checked_mul(size_of::<T>()))
        .ok_or(MetalError::InputTooLong(total))?;
    Ok(NSRange::new(checked_u64(start)?, checked_u64(len)?))
}

fn geometry_zero_suffix(
    active_blocks: usize,
    logical_blocks: usize,
    active_groups: usize,
    logical_groups: usize,
) -> Result<Option<(NSRange, NSRange, NSRange)>, MetalError> {
    if active_blocks >= logical_blocks {
        return Ok(None);
    }
    Ok(Some((
        suffix_range::<u16>(active_blocks, logical_blocks)?,
        suffix_range::<u64>(active_blocks, logical_blocks)?,
        suffix_range::<u32>(active_groups, logical_groups)?,
    )))
}

fn alloc_persistent_geometry<T>(
    context: &SolinasMetal,
    elements: usize,
    workspace: Option<&mut RegistersReadWriteWorkspace>,
) -> Result<BufferSlice, MetalError> {
    let bytes = elements
        .max(1)
        .checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(MetalError::InputTooLong(elements))?;
    if let Some(slice) = workspace.and_then(|ws| ws.alloc_persistent(bytes)) {
        return Ok(slice);
    }
    Ok(BufferSlice::owned(new_buffer::<T>(
        context,
        elements,
        MTLResourceOptions::StorageModePrivate,
    )?))
}

fn operand_carry_element_bytes(carry_operand_claims: bool, rounds_bound: usize) -> Option<usize> {
    if !carry_operand_claims || rounds_bound < 5 {
        return None;
    }
    Some(match rounds_bound {
        5 => size_of::<u32>(),
        6 => size_of::<u64>(),
        _ => size_of::<Fp128>(),
    })
}

fn operand_carry_kind(carry_operand_claims: bool, rounds_bound: usize) -> u32 {
    if !carry_operand_claims {
        return 0;
    }
    match rounds_bound {
        5 => 5,
        6 => 1,
        7 => 2,
        8 => 3,
        9.. => 4,
        _ => 0,
    }
}

fn new_buffer<T>(
    context: &SolinasMetal,
    elements: usize,
    options: MTLResourceOptions,
) -> Result<Buffer, MetalError> {
    let bytes = elements
        .max(1)
        .checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(MetalError::InputTooLong(elements))?;
    context.validate_buffer_length(bytes)?;
    allocate_buffer(&context.device, bytes, options)
}

fn checked_u32(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| MetalError::InputTooLong(value))
}

fn checked_u64(value: usize) -> Result<u64, MetalError> {
    u64::try_from(value).map_err(|_| MetalError::InputTooLong(value))
}

fn validated_host_ptr<T>(
    buffer: &Buffer,
    offset: u64,
    slice_len: u64,
    length: usize,
) -> Result<*mut T, MetalError> {
    if buffer.storage_mode() != MTLStorageMode::Shared {
        return Err(MetalError::InvalidRegistersReadWriteState(
            "registers read-write host access requires StorageModeShared buffer",
        ));
    }
    let required = length
        .checked_mul(size_of::<T>())
        .ok_or(MetalError::InputTooLong(length))?;
    let required_u64 = checked_u64(required)?;
    let end = offset
        .checked_add(required_u64)
        .ok_or(MetalError::InputTooLong(length))?;
    if required_u64 > slice_len || end > buffer.length() {
        return Err(MetalError::InputTooLong(length));
    }
    let raw = buffer.contents().cast::<u8>();
    if raw.is_null() {
        return Err(MetalError::InvalidRegistersReadWriteState(
            "registers read-write shared buffer has null contents pointer",
        ));
    }
    let offset_usize = usize::try_from(offset).map_err(|_| MetalError::InputTooLong(length))?;
    // SAFETY: `offset + required <= buffer.length()` was checked above.
    let base = unsafe { raw.add(offset_usize) };
    if base.align_offset(align_of::<T>()) != 0 {
        return Err(MetalError::InvalidRegistersReadWriteState(
            "registers read-write shared buffer is misaligned for element type",
        ));
    }
    Ok(base.cast::<T>())
}

/// # Safety
///
/// The caller must guarantee no in-flight GPU work or mutable alias writes the
/// slice's underlying buffer during the borrow, and that all `length` elements
/// at `slice.offset` contain valid bit patterns for `T`.
unsafe fn slice_contents<T>(slice: &BufferSlice, length: usize) -> Result<&[T], MetalError> {
    let ptr = validated_host_ptr::<T>(&slice.buffer, slice.offset, slice.length, length)?;
    // SAFETY: bounds, alignment, non-null, and shared storage are verified by `validated_host_ptr`.
    Ok(unsafe { slice::from_raw_parts(ptr.cast_const(), length) })
}

/// # Safety
///
/// The caller must guarantee no in-flight GPU work or mutable alias writes
/// `buffer` during the borrow, and that all `length` elements contain valid bit
/// patterns for `T`.
unsafe fn buffer_slice<T>(buffer: &Buffer, length: usize) -> Result<&[T], MetalError> {
    let ptr = validated_host_ptr::<T>(buffer, 0, buffer.length(), length)?;
    // SAFETY: bounds, alignment, non-null, and shared storage are verified by `validated_host_ptr`.
    Ok(unsafe { slice::from_raw_parts(ptr.cast_const(), length) })
}

/// # Safety
///
/// The caller must guarantee exclusive access to the underlying Metal buffer
/// (no cloned `Buffer` handle or in-flight GPU work accesses it during the
/// borrow), and that all `length` elements contain valid bit patterns for `T`.
unsafe fn buffer_slice_mut<T>(buffer: &mut Buffer, length: usize) -> Result<&mut [T], MetalError> {
    let ptr = validated_host_ptr::<T>(buffer, 0, buffer.length(), length)?;
    // SAFETY: bounds, alignment, non-null, and shared storage are verified by `validated_host_ptr`.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, length) })
}

/// # Safety
///
/// The caller must guarantee exclusive host access to `buffer` with no cloned
/// handle or in-flight GPU work accessing its underlying storage.
unsafe fn write_fields(buffer: &mut Buffer, values: &[AkitaField]) -> Result<(), MetalError> {
    // SAFETY: caller upholds exclusive host access; `Fp128` is valid for all bit patterns.
    let output = unsafe { buffer_slice_mut::<Fp128>(buffer, values.len())? };
    for (output, value) in output.iter_mut().zip(values) {
        *output = Fp128::from_jolt_field(value);
    }
    Ok(())
}

/// # Safety
///
/// The caller must guarantee no in-flight GPU work or mutable alias writes
/// `buffer` during the read.
unsafe fn read_quadratic(
    context: &SolinasMetal,
    buffer: &Buffer,
) -> Result<[AkitaField; 2], MetalError> {
    // SAFETY: caller guarantees GPU completion; `Fp128` is valid for all bit patterns.
    let values = unsafe { buffer_slice::<Fp128>(buffer, 2)? };
    context.validate_inputs("registers read-write cycle message", values)?;
    Ok([values[0].into_jolt_field(), values[1].into_jolt_field()])
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::panic::AssertUnwindSafe;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    #[test]
    fn workspace_arena_lease_stays_checked_out_until_every_slice_drops() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let context = SolinasMetal::for_akita().unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let alloc = || {
            allocate_buffer(&context.device, 4096, MTLResourceOptions::StorageModeShared).unwrap()
        };
        let mut ws = RegistersReadWriteWorkspace::new(
            alloc(),
            alloc(),
            Arc::new(DropFlag(Arc::clone(&dropped))),
        );
        let persistent = ws.alloc_persistent(512).unwrap();
        let bank_odd = ws.alloc_in_bank(true, 1024).unwrap();
        let bank_even = ws.alloc_in_bank(false, 1024).unwrap();
        assert!(ws.alloc_persistent(3072).is_none());
        drop(ws);
        assert!(!dropped.load(Ordering::SeqCst));
        drop((persistent, bank_odd));
        assert!(!dropped.load(Ordering::SeqCst));
        drop(bank_even);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn buffer_slice_helpers_reject_private_oob_and_unaligned_buffers() {
        let context = SolinasMetal::for_akita().unwrap();
        let mut shared =
            allocate_buffer(&context.device, 32, MTLResourceOptions::StorageModeShared).unwrap();
        let mut private =
            allocate_buffer(&context.device, 32, MTLResourceOptions::StorageModePrivate).unwrap();
        // SAFETY: freshly allocated local buffers with no GPU access.
        unsafe {
            assert!(matches!(
                buffer_slice_mut::<u64>(&mut private, 1),
                Err(MetalError::InvalidRegistersReadWriteState(_))
            ));
            assert!(matches!(
                buffer_slice::<u64>(&private, 1),
                Err(MetalError::InvalidRegistersReadWriteState(_))
            ));
            assert!(matches!(
                buffer_slice_mut::<u64>(&mut shared, 5),
                Err(MetalError::InputTooLong(5))
            ));
            assert!(matches!(
                buffer_slice::<u64>(&shared, 5),
                Err(MetalError::InputTooLong(5))
            ));
            buffer_slice_mut::<u64>(&mut shared, 4)
                .unwrap()
                .copy_from_slice(&[1, 2, 3, 4]);
            assert_eq!(buffer_slice::<u64>(&shared, 4).unwrap(), &[1, 2, 3, 4]);

            let misaligned = BufferSlice::arena(shared.clone(), 4, 24, Arc::new(()));
            assert!(matches!(
                slice_contents::<u64>(&misaligned, 2),
                Err(MetalError::InvalidRegistersReadWriteState(_))
            ));
            let private_slice = BufferSlice::owned(private);
            assert!(matches!(
                slice_contents::<u64>(&private_slice, 1),
                Err(MetalError::InvalidRegistersReadWriteState(_))
            ));
        }
    }

    #[test]
    fn pending_source_retirement_propagates_worker_panic() {
        let retirement = PendingSourceRetirement {
            handle: Some(std::thread::spawn(|| {
                std::panic::resume_unwind(Box::new("injected retirement panic"));
            })),
        };
        assert!(std::panic::catch_unwind(AssertUnwindSafe(|| retirement.join())).is_err());
    }
}
