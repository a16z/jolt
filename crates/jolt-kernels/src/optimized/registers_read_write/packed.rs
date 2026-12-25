use core::marker::PhantomData;
use core::mem::{size_of, MaybeUninit};
use core::ptr::NonNull;
use core::slice;
use std::alloc::Layout;

use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_witness::__private::TraceRow;
use jolt_witness::{RandomAccessRows, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(test)]
use super::rows::RegisterCycleRow;
use crate::metal::solinas::registers_read_write::MAX_REGISTER_BLOCK_CAPACITY;

const COLLECT_CHUNK: usize = 1 << 16;
const REGISTER_DOMAIN_SIZE: u8 = 1u8 << REGISTER_ADDRESS_BITS;
const NO_REGISTER: u8 = u8::MAX;
const _: () = assert!(
    (1usize << REGISTER_ADDRESS_BITS) == 128,
    "packed register collection expects a 128-register domain"
);

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PackedRegisterCycleRow {
    pub(crate) rs1_value: u64,
    pub(crate) rs2_value: u64,
    pub(crate) rd_pre_value: u64,
    pub(crate) rd_post_value: u64,
    pub(crate) rs1_index: u8,
    pub(crate) rs2_index: u8,
    pub(crate) rd_index: u8,
}

#[cfg(test)]
impl PackedRegisterCycleRow {
    pub(crate) fn pack(row: RegisterCycleRow) -> Self {
        Self {
            rs1_value: row.rs1.map_or(0, |(_, value)| value),
            rs2_value: row.rs2.map_or(0, |(_, value)| value),
            rd_pre_value: row.rd.map_or(0, |(_, value, _)| value),
            rd_post_value: row.rd.map_or(0, |(_, _, value)| value),
            rs1_index: row.rs1.map_or(NO_REGISTER, |(index, _)| index),
            rs2_index: row.rs2.map_or(NO_REGISTER, |(index, _)| index),
            rd_index: row.rd.map_or(NO_REGISTER, |(index, ..)| index),
        }
    }
}

/// One direct register cell after the cycle domain is fully bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BoundRegisterCycleRoot<F> {
    pub(crate) column: u8,
    pub(crate) previous: u64,
    pub(crate) next: u64,
    pub(crate) value: F,
    pub(crate) ra: F,
    pub(crate) wa: F,
}

pub(crate) const PACKED_REGISTER_ROWS_ALIGNMENT: usize = 16 * 1024;
const PACKED_TILE_ROWS: usize = 64;

pub(crate) const EMPTY_PACKED_INDEX_WORD: u32 =
    (NO_REGISTER as u32) | ((NO_REGISTER as u32) << 8) | ((NO_REGISTER as u32) << 16);

#[inline]
pub(crate) const fn pack_register_index_word(rs1: u8, rs2: u8, rd: u8) -> u32 {
    (rs1 as u32) | ((rs2 as u32) << 8) | ((rd as u32) << 16)
}

/// Contiguous 64-row tile (2304 B = 18 x 128 B cache lines, 36 B/row):
/// - `indices[64]` (`0..256`, 2 CLs): `rs1 | (rs2 << 8) | (rd << 16)`
/// - `rd[64]` (`256..1280`, 8 CLs): `[0..32)` even rows, `[32..64)` odd rows
/// - `rs[128]` (`1280..2304`, 8 CLs): `[0..64)` `rs1` in 4 mod-4 CLs,
///   `[64..128)` `rs2` in 4 mod-4 CLs
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PackedRegisterTile64 {
    pub(crate) indices: [u32; 64],
    pub(crate) rd: [[u64; 2]; 64],
    pub(crate) rs: [u64; 128],
}

const _: [(); 2304] = [(); size_of::<PackedRegisterTile64>()];

impl PackedRegisterTile64 {
    const EMPTY: Self = Self {
        indices: [EMPTY_PACKED_INDEX_WORD; 64],
        rd: [[0; 2]; 64],
        rs: [0; 128],
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PackedRegisterRowsLayout {
    pub(crate) rd_offset: u64,
    pub(crate) rs_offset: u64,
}

const _: [(); 16] = [(); size_of::<PackedRegisterRowsLayout>()];

fn round_up_aligned(
    bytes: usize,
    overflow: &'static str,
) -> Result<usize, AlignedPackedRegisterRowsError> {
    bytes
        .checked_add(PACKED_REGISTER_ROWS_ALIGNMENT - 1)
        .map(|rounded| rounded / PACKED_REGISTER_ROWS_ALIGNMENT * PACKED_REGISTER_ROWS_ALIGNMENT)
        .ok_or(AlignedPackedRegisterRowsError::Storage(overflow))
}

fn alloc_aligned<T>(bytes: usize) -> Result<NonNull<T>, AlignedPackedRegisterRowsError> {
    if bytes == 0 {
        return Err(AlignedPackedRegisterRowsError::Storage(
            "aligned packed register allocation length cannot be zero",
        ));
    }
    const { assert!(core::mem::align_of::<T>() <= PACKED_REGISTER_ROWS_ALIGNMENT) };
    let layout = Layout::from_size_align(bytes, PACKED_REGISTER_ROWS_ALIGNMENT).map_err(|_| {
        AlignedPackedRegisterRowsError::Storage(
            "aligned packed register allocation layout is invalid",
        )
    })?;
    // SAFETY: `layout` has nonzero size and alignment >= `align_of::<T>()`.
    NonNull::new(unsafe { std::alloc::alloc(layout) }.cast::<T>()).ok_or(
        AlignedPackedRegisterRowsError::Storage("aligned packed register allocation failed"),
    )
}

/// SAFETY: `ptr` must own a live allocation created with `alloc_aligned(bytes)`.
unsafe fn dealloc_aligned<T>(ptr: NonNull<T>, bytes: usize) {
    let layout = Layout::from_size_align_unchecked(bytes, PACKED_REGISTER_ROWS_ALIGNMENT);
    std::alloc::dealloc(ptr.as_ptr().cast::<u8>(), layout);
}

impl PackedRegisterRowsLayout {
    pub(crate) fn compute(rows: usize) -> Result<(Self, usize), AlignedPackedRegisterRowsError> {
        if rows == 0 {
            return Err(AlignedPackedRegisterRowsError::Storage(
                "aligned packed register rows cannot be empty",
            ));
        }
        let raw_bytes = rows
            .div_ceil(PACKED_TILE_ROWS)
            .checked_mul(size_of::<PackedRegisterTile64>())
            .ok_or(AlignedPackedRegisterRowsError::Storage(
                "aligned packed register allocation length overflowed",
            ))?;
        let total_bytes = round_up_aligned(
            raw_bytes,
            "aligned packed register allocation length overflowed",
        )?;
        Ok((
            Self {
                rd_offset: 256,
                rs_offset: 1280,
            },
            total_bytes,
        ))
    }

    pub(crate) fn total_bytes_for_rows(self, rows: usize) -> Option<usize> {
        let (expected, expected_total) = Self::compute(rows).ok()?;
        (self.rd_offset == expected.rd_offset && self.rs_offset == expected.rs_offset)
            .then_some(expected_total)
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum AlignedPackedRegisterRowsError {
    #[error(transparent)]
    Witness(#[from] WitnessError),
    #[error("{0}")]
    Storage(&'static str),
    #[error(transparent)]
    Capacity(#[from] RegisterCapacityExceeded),
}

#[derive(Clone, Copy, Debug, thiserror::Error)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[error("Metal register state supports at most 64 active registers; got {active_registers}")]
pub(crate) struct RegisterCapacityExceeded {
    pub(crate) active_registers: usize,
}

/// Page-aligned tiled packed rows that can back a borrowed shared Metal buffer.
pub(crate) struct AlignedPackedRegisterRows {
    ptr: NonNull<PackedRegisterTile64>,
    layout: PackedRegisterRowsLayout,
    register_map: [u8; 128],
    register_unmap: [u8; 64],
    active_registers: u8,
    remap_registers: bool,
    rows: usize,
    row_allocation_bytes: usize,
}

#[cold]
fn invalid_register_in_chunk(rows: &[TraceRow]) -> WitnessError {
    for row in rows {
        for register in [row.rs1_index(), row.rs2_index(), row.rd_index()]
            .into_iter()
            .flatten()
        {
            if register >= REGISTER_DOMAIN_SIZE {
                return WitnessError::InvalidWitnessData {
                    label: "jolt_vm",
                    reason: format!(
                        "register index {register} exceeds {REGISTER_ADDRESS_BITS}-bit register read-write domain"
                    ),
                };
            }
        }
    }
    WitnessError::InvalidWitnessData {
        label: "jolt_vm",
        reason: format!(
            "register index exceeds {REGISTER_ADDRESS_BITS}-bit register read-write domain"
        ),
    }
}

#[inline]
fn pack_single_row(
    row: &TraceRow,
    mask: &mut u128,
    bad: &mut u8,
) -> (u32, [u64; 2], u64, u64, Option<u8>) {
    let rs1 = row.rs1_index();
    let rs2 = row.rs2_index();
    let rd = row.rd_index();
    let rs1_index = rs1.unwrap_or(NO_REGISTER);
    let rs2_index = rs2.unwrap_or(NO_REGISTER);
    let rd_index = rd.unwrap_or(NO_REGISTER);
    let has_rs1 = u8::from(rs1.is_some());
    let has_rs2 = u8::from(rs2.is_some());
    let has_rd = u8::from(rd.is_some());
    let rs1_val = if rs1.is_some() { row.rs1_value() } else { 0 };
    let rs2_val = if rs2.is_some() { row.rs2_value() } else { 0 };
    let rd_pair = if rd.is_some() {
        [row.rd_pre_value(), row.rd_write_value()]
    } else {
        [0, 0]
    };
    *bad |= (rs1_index & 0u8.wrapping_sub(has_rs1))
        | (rs2_index & 0u8.wrapping_sub(has_rs2))
        | (rd_index & 0u8.wrapping_sub(has_rd));
    *mask |= (u128::from(has_rs1) << (rs1_index & 127))
        | (u128::from(has_rs2) << (rs2_index & 127))
        | (u128::from(has_rd) << (rd_index & 127));
    (
        pack_register_index_word(rs1_index, rs2_index, rd_index),
        rd_pair,
        rs1_val,
        rs2_val,
        rd,
    )
}

#[inline]
fn pack_trace_chunk_tiled(
    src_chunk: &[TraceRow],
    tiles_chunk: &mut [MaybeUninit<PackedRegisterTile64>],
    rd_chunk: &mut [MaybeUninit<Option<u8>>],
) -> Result<u128, WitnessError> {
    let mut mask = 0u128;
    let mut bad = 0u8;
    let full_tiles = src_chunk.len() / PACKED_TILE_ROWS;
    for (t, tile) in tiles_chunk.iter_mut().enumerate().take(full_tiles) {
        let base = t * PACKED_TILE_ROWS;
        let src_tile = &src_chunk[base..base + PACKED_TILE_ROWS];
        let rd_idx_dst = &mut rd_chunk[base..base + PACKED_TILE_ROWS];
        let tile_ptr = tile.as_mut_ptr();
        // SAFETY: `tile_ptr` points to a valid uninitialized `PackedRegisterTile64`;
        // every element of `indices` (`0..64`), `rd` (`0..64`), and `rs` (`0..128`)
        // is written below without reading any uninitialized element.
        let (idx_dst, rd_dst, rs_dst) = unsafe {
            (
                slice::from_raw_parts_mut(
                    core::ptr::addr_of_mut!((*tile_ptr).indices).cast::<MaybeUninit<u32>>(),
                    64,
                ),
                slice::from_raw_parts_mut(
                    core::ptr::addr_of_mut!((*tile_ptr).rd).cast::<MaybeUninit<[u64; 2]>>(),
                    64,
                ),
                slice::from_raw_parts_mut(
                    core::ptr::addr_of_mut!((*tile_ptr).rs).cast::<MaybeUninit<u64>>(),
                    128,
                ),
            )
        };
        for local in 0..PACKED_TILE_ROWS {
            let (w, rd_pair, r1, r2, d) = pack_single_row(&src_tile[local], &mut mask, &mut bad);
            let _ = idx_dst[local].write(w);
            let _ = rd_idx_dst[local].write(d);
            let _ = rd_dst[((local & 1) << 5) + (local >> 1)].write(rd_pair);
            let rs_slot = ((local & 3) << 4) + (local >> 2);
            let _ = rs_dst[rs_slot].write(r1);
            let _ = rs_dst[64 + rs_slot].write(r2);
        }
    }
    let rem = src_chunk.len() - full_tiles * PACKED_TILE_ROWS;
    if rem > 0 {
        let base = full_tiles * PACKED_TILE_ROWS;
        let mut tile = PackedRegisterTile64::EMPTY;
        for local in 0..rem {
            let (w, rd_pair, r1, r2, d) =
                pack_single_row(&src_chunk[base + local], &mut mask, &mut bad);
            tile.indices[local] = w;
            let _ = rd_chunk[base + local].write(d);
            let rd_slot = ((local & 1) << 5) + (local >> 1);
            tile.rd[rd_slot] = rd_pair;
            let rs_slot = ((local & 3) << 4) + (local >> 2);
            tile.rs[rs_slot] = r1;
            tile.rs[64 + rs_slot] = r2;
        }
        let _ = tiles_chunk[full_tiles].write(tile);
    }
    if bad >= REGISTER_DOMAIN_SIZE {
        return Err(invalid_register_in_chunk(src_chunk));
    }
    Ok(mask)
}

impl AlignedPackedRegisterRows {
    pub(crate) fn collect_with_rd_indices(
        access: &RandomAccessRows,
        rows: usize,
    ) -> Result<(Self, Vec<Option<u8>>), AlignedPackedRegisterRowsError> {
        if rows > access.cycles() {
            return Err(AlignedPackedRegisterRowsError::Storage(
                "aligned packed register collection exceeds the cycle domain",
            ));
        }
        let mut owner = Self::allocate(rows)?;
        let base = owner.ptr.as_ptr();
        let proof_rows = access.trace().proof_rows();
        let physical_len = rows.min(proof_rows.len());
        let src_rows = &proof_rows[..physical_len];

        let mut rd_indices: Vec<Option<u8>> = Vec::with_capacity(rows);
        let rd_dest = &mut rd_indices.spare_capacity_mut()[..rows];
        let (rd_phys, rd_pad) = rd_dest.split_at_mut(physical_len);

        let total_tiles = rows.div_ceil(PACKED_TILE_ROWS);
        let phys_tiles = physical_len.div_ceil(PACKED_TILE_ROWS);
        let tiles_per_chunk = COLLECT_CHUNK / PACKED_TILE_ROWS;

        // SAFETY: `owner.ptr` is 16 KiB aligned (`PACKED_REGISTER_ROWS_ALIGNMENT`)
        // and owns `total_tiles` contiguous `PackedRegisterTile64` slots, sized by
        // `PackedRegisterRowsLayout::compute(rows)`.
        let tiles_all = unsafe {
            slice::from_raw_parts_mut(
                base.cast::<MaybeUninit<PackedRegisterTile64>>(),
                total_tiles,
            )
        };
        let (tiles_phys, tiles_pad) = tiles_all.split_at_mut(phys_tiles);

        #[cfg(feature = "parallel")]
        let active_register_mask = src_rows
            .par_chunks(COLLECT_CHUNK)
            .zip(tiles_phys.par_chunks_mut(tiles_per_chunk))
            .zip(rd_phys.par_chunks_mut(COLLECT_CHUNK))
            .try_fold(
                || 0u128,
                |mask, ((src_c, tiles_c), rd_c)| -> Result<u128, WitnessError> {
                    Ok(mask | pack_trace_chunk_tiled(src_c, tiles_c, rd_c)?)
                },
            )
            .try_reduce(|| 0u128, |left, right| Ok(left | right))?;
        #[cfg(not(feature = "parallel"))]
        let active_register_mask = pack_trace_chunk_tiled(src_rows, tiles_phys, rd_phys)?;

        for tile in tiles_pad {
            let _ = tile.write(PackedRegisterTile64::EMPTY);
        }
        for rd_slot in rd_pad {
            let _ = rd_slot.write(None);
        }
        // SAFETY: every slot in `rd_dest` (`0..rows`) was initialized above.
        unsafe { rd_indices.set_len(rows) };

        // SAFETY: range lies strictly inside the owned allocation beyond initialized tiles.
        unsafe {
            let used_bytes = total_tiles * size_of::<PackedRegisterTile64>();
            base.cast::<u8>()
                .add(used_bytes)
                .write_bytes(0, owner.row_allocation_bytes - used_bytes);
        }
        owner.finish_layout(active_register_mask)?;
        Ok((owner, rd_indices))
    }

    fn allocate(rows: usize) -> Result<Self, AlignedPackedRegisterRowsError> {
        let (layout, row_allocation_bytes) = PackedRegisterRowsLayout::compute(rows)?;
        let ptr = alloc_aligned(row_allocation_bytes)?;
        Ok(Self {
            ptr,
            layout,
            register_map: [0; 128],
            register_unmap: [0; 64],
            active_registers: 0,
            remap_registers: false,
            rows,
            row_allocation_bytes,
        })
    }

    fn finish_layout(
        &mut self,
        active_register_mask: u128,
    ) -> Result<(), AlignedPackedRegisterRowsError> {
        let active_registers = active_register_mask.count_ones() as usize;
        if active_registers > MAX_REGISTER_BLOCK_CAPACITY {
            return Err(RegisterCapacityExceeded { active_registers }.into());
        }
        let remap_registers = active_register_mask >> 64 != 0;
        let (mut register_map, mut register_unmap) = if remap_registers {
            ([0u8; 128], [0u8; 64])
        } else {
            (
                core::array::from_fn(|i| i as u8),
                core::array::from_fn(|i| i as u8),
            )
        };
        if remap_registers {
            let mut dense = 0usize;
            for (original, mapped) in register_map.iter_mut().enumerate() {
                if active_register_mask & (1u128 << original) != 0 {
                    *mapped = dense as u8;
                    register_unmap[dense] = original as u8;
                    dense += 1;
                }
            }
        }
        self.register_map = register_map;
        self.register_unmap = register_unmap;
        self.active_registers = active_registers as u8;
        self.remap_registers = remap_registers;
        Ok(())
    }

    pub(crate) const fn len(&self) -> usize {
        self.rows
    }

    pub(crate) fn tiles(&self) -> &[PackedRegisterTile64] {
        let total_tiles = self.rows.div_ceil(PACKED_TILE_ROWS);
        // SAFETY: construction initialized all `total_tiles` contiguous tiles.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), total_tiles) }
    }

    pub(crate) fn extract_rs_indices(&self) -> (Vec<Option<u8>>, Vec<Option<u8>>) {
        let tiles = self.tiles();
        let index = |register: u8| (register != NO_REGISTER).then_some(register);
        let mut rs1 = Vec::with_capacity(self.rows);
        let mut rs2 = Vec::with_capacity(self.rows);
        let mut remaining = self.rows;
        for tile in tiles {
            let take = remaining.min(PACKED_TILE_ROWS);
            for &word in &tile.indices[..take] {
                rs1.push(index(word as u8));
                rs2.push(index((word >> 8) as u8));
            }
            remaining -= take;
        }
        (rs1, rs2)
    }

    #[cfg(test)]
    pub(crate) fn row(&self, index: usize) -> PackedRegisterCycleRow {
        assert!(index < self.rows);
        let (tile_idx, local) = (index >> 6, index & 63);
        // SAFETY: `index < self.rows` lies inside an initialized `PackedRegisterTile64`.
        let tile = unsafe { &*self.ptr.as_ptr().add(tile_idx) };
        let word = tile.indices[local];
        let [rd_pre_value, rd_post_value] = tile.rd[((local & 1) << 5) + (local >> 1)];
        let rs_slot = ((local & 3) << 4) + (local >> 2);
        PackedRegisterCycleRow {
            rs1_value: tile.rs[rs_slot],
            rs2_value: tile.rs[64 + rs_slot],
            rd_pre_value,
            rd_post_value,
            rs1_index: word as u8,
            rs2_index: (word >> 8) as u8,
            rd_index: (word >> 16) as u8,
        }
    }

    pub(crate) fn device_view(&self) -> PackedRegisterRowsDeviceView<'_> {
        PackedRegisterRowsDeviceView {
            ptr: self.ptr.cast::<u8>(),
            layout: self.layout,
            register_map: self.register_map,
            register_unmap: self.register_unmap,
            active_registers: self.active_registers,
            remap_registers: self.remap_registers,
            rows: self.rows,
            row_allocation_bytes: self.row_allocation_bytes,
            marker: PhantomData,
        }
    }
}

impl Drop for AlignedPackedRegisterRows {
    fn drop(&mut self) {
        // SAFETY: `ptr` owns the live allocation sized to `row_allocation_bytes`.
        unsafe { dealloc_aligned(self.ptr, self.row_allocation_bytes) };
    }
}

// SAFETY: the owner exposes only immutable row slices after construction.
unsafe impl Send for AlignedPackedRegisterRows {}
// SAFETY: the owner exposes only immutable row slices after construction.
unsafe impl Sync for AlignedPackedRegisterRows {}

#[derive(Clone, Copy)]
pub(crate) struct PackedRegisterRowsDeviceView<'a> {
    ptr: NonNull<u8>,
    layout: PackedRegisterRowsLayout,
    register_map: [u8; 128],
    register_unmap: [u8; 64],
    active_registers: u8,
    remap_registers: bool,
    rows: usize,
    row_allocation_bytes: usize,
    marker: PhantomData<&'a [u8]>,
}

impl PackedRegisterRowsDeviceView<'_> {
    pub(crate) fn as_ptr(self) -> *const u8 {
        self.ptr.as_ptr().cast_const()
    }

    pub(crate) const fn layout(self) -> PackedRegisterRowsLayout {
        self.layout
    }

    pub(crate) const fn rows(self) -> usize {
        self.rows
    }

    pub(crate) const fn allocation_bytes(self) -> usize {
        self.row_allocation_bytes
    }

    pub(crate) const fn register_map(self) -> [u8; 128] {
        self.register_map
    }

    pub(crate) const fn register_unmap(self) -> [u8; 64] {
        self.register_unmap
    }

    pub(crate) const fn active_registers(self) -> usize {
        self.active_registers as usize
    }

    pub(crate) const fn remaps_registers(self) -> bool {
        self.remap_registers
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_riscv::{
        JoltInstructionKind, JoltInstructionRow, JoltTraceRow, NormalizedOperands, RamAccess,
        RegisterRead, RegisterState, RegisterWrite,
    };
    use jolt_witness::RowSource as _;

    use super::*;
    use crate::optimized::booleanity::testing::with_trace_backend;

    fn alu_row(
        rs1: Option<(u8, u64)>,
        rs2: Option<(u8, u64)>,
        rd: Option<(u8, u64, u64)>,
    ) -> JoltTraceRow {
        let instruction = JoltInstructionRow {
            instruction_kind: JoltInstructionKind::ADD,
            address: 0x8000_0000,
            operands: NormalizedOperands {
                rs1: rs1.map(|(r, _)| r),
                rs2: rs2.map(|(r, _)| r),
                rd: rd.map(|(r, ..)| r),
                imm: 0,
            },
            ..Default::default()
        };
        let registers = RegisterState {
            rs1: rs1.map(|(register, value)| RegisterRead { register, value }),
            rs2: rs2.map(|(register, value)| RegisterRead { register, value }),
            rd: rd.map(|(register, pre_value, post_value)| RegisterWrite {
                register,
                pre_value,
                post_value,
            }),
        };
        JoltTraceRow::new(instruction, registers, RamAccess::NoOp, 1).unwrap()
    }

    #[test]
    fn collect_with_rd_indices_matches_window_pack_tile_layout_and_remap() {
        assert_eq!(
            (
                core::mem::size_of::<PackedRegisterTile64>(),
                core::mem::offset_of!(PackedRegisterTile64, indices),
                core::mem::offset_of!(PackedRegisterTile64, rd),
                core::mem::offset_of!(PackedRegisterTile64, rs),
            ),
            (2304, 0, 256, 1280)
        );
        let low_rows: Vec<_> = (0u8..70)
            .map(|i| {
                let r = i % 64;
                alu_row(
                    Some((r, u64::from(i) * 13)),
                    Some((63 - r, u64::MAX ^ u64::from(i))),
                    Some((r, 1, u64::from(i) + 5)),
                )
            })
            .collect();
        with_trace_backend(7, 4, low_rows, |witness, _| {
            let access = witness.random_access().unwrap();
            let (packed, rd_indices) =
                AlignedPackedRegisterRows::collect_with_rd_indices(&access, 128).unwrap();
            let view = packed.device_view();
            assert!(!view.remaps_registers() && view.active_registers() == 64);
            assert!((packed.tiles().as_ptr() as usize).is_multiple_of(128));
            for (i, &got_rd) in rd_indices.iter().enumerate() {
                let expected =
                    PackedRegisterCycleRow::pack(access.window::<RegisterCycleRow>(i).unwrap());
                assert_eq!(
                    (packed.row(i), got_rd),
                    (
                        expected,
                        (expected.rd_index != NO_REGISTER).then_some(expected.rd_index)
                    )
                );
            }
        });
        let high_rows: Vec<_> = (64u8..=127)
            .map(|r| {
                alu_row(
                    Some((r, u64::from(r))),
                    Some((64 + (r & 31), 9)),
                    Some((r, 0, u64::from(r))),
                )
            })
            .collect();
        with_trace_backend(7, 4, high_rows, |witness, _| {
            let access = witness.random_access().unwrap();
            let (packed, rd_indices) =
                AlignedPackedRegisterRows::collect_with_rd_indices(&access, 70).unwrap();
            let view = packed.device_view();
            assert!(view.remaps_registers() && view.active_registers() == 64);
            for orig in 64usize..128 {
                let dense = usize::from(view.register_map()[orig]);
                assert!(dense < 64 && usize::from(view.register_unmap()[dense]) == orig);
            }
            for (i, &got_rd) in rd_indices.iter().enumerate() {
                let expected =
                    PackedRegisterCycleRow::pack(access.window::<RegisterCycleRow>(i).unwrap());
                assert_eq!(
                    (packed.row(i), got_rd),
                    (
                        expected,
                        (expected.rd_index != NO_REGISTER).then_some(expected.rd_index)
                    )
                );
            }
            for local in (70 % 64)..64 {
                assert_eq!(
                    packed.tiles()[70 >> 6].indices[local],
                    EMPTY_PACKED_INDEX_WORD
                );
            }
        });
    }

    #[test]
    fn collect_with_rd_indices_rejects_over_capacity_and_invalid_register_domain() {
        let over_cap: Vec<_> = (0u8..65)
            .map(|r| alu_row(Some((r, 1)), None, None))
            .collect();
        with_trace_backend(7, 4, over_cap, |witness, _| {
            assert!(matches!(
                AlignedPackedRegisterRows::collect_with_rd_indices(
                    &witness.random_access().unwrap(),
                    65
                ),
                Err(AlignedPackedRegisterRowsError::Capacity(
                    RegisterCapacityExceeded {
                        active_registers: 65
                    }
                ))
            ));
        });
        for bad_row in [
            alu_row(Some((128, 1)), None, None),
            alu_row(None, Some((254, 2)), None),
            alu_row(None, None, Some((128, 3, 4))),
        ] {
            with_trace_backend(
                4,
                4,
                vec![JoltTraceRow::default(), bad_row],
                |witness, _| {
                    assert!(matches!(
                        AlignedPackedRegisterRows::collect_with_rd_indices(
                            &witness.random_access().unwrap(),
                            2
                        ),
                        Err(AlignedPackedRegisterRowsError::Witness(
                            WitnessError::InvalidWitnessData { .. }
                        ))
                    ));
                },
            );
        }
    }
}
