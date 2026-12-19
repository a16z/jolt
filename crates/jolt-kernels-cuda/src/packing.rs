use std::collections::HashMap;
use std::sync::OnceLock;

use jolt_cuda::{CudaError, Violation};
use jolt_riscv::JoltTraceRow;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

pub(crate) type Half = [u8; size_of::<JoltTraceRow>() / 2];
const PIECE: usize = 1 << 14;
pub(crate) const CHUNK: usize = 16 * PIECE;
const CACHE_LIMIT: usize = 1 << 20;

#[derive(Default)]
pub(crate) struct Packer {
    tails: Vec<Half>,
    first: Vec<Option<u32>>,
    other: HashMap<Half, u32>,
    pool: OnceLock<Option<ThreadPool>>,
}

impl Packer {
    pub(crate) fn tails(&self) -> &[Half] {
        &self.tails
    }

    // The PC predicts the tail but doesn't determine it. In particular
    // register capture bits can differ at the same instruction.
    fn lookup(&self, pc: usize, tail: &Half) -> Option<u32> {
        if let Some(&Some(id)) = self.first.get(pc) {
            if self.tails.get(id as usize) == Some(tail) {
                return Some(id);
            }
        }
        self.other.get(tail).copied()
    }

    fn intern(&mut self, pc: usize, tail: Half) -> Result<u32, CudaError> {
        if let Some(id) = self.lookup(pc, &tail) {
            return Ok(id);
        }
        let len = self.tails.len();
        let id = u32::try_from(len).map_err(|_| CudaError::Contract {
            operation: "trace tail id",
            violation: Violation::LaunchDimension { len },
        })?;
        self.tails.push(tail);
        // Cap direct indexing for sparse bytecode. The PC itself is
        // part of the exact key used for all other tails.
        if pc < CACHE_LIMIT {
            if pc >= self.first.len() {
                self.first.resize(pc + 1, None);
            }
            if let Some(slot @ None) = self.first.get_mut(pc) {
                *slot = Some(id);
                return Ok(id);
            }
        }
        // Keep the secondary index bounded even if every PC is sparse.
        // Uncached tails can repeat, still costing at most one entry per row.
        if self.other.len() < CACHE_LIMIT {
            let _ = self.other.insert(tail, id);
        }
        Ok(id)
    }

    pub(crate) fn pack(
        &mut self,
        rows: &[JoltTraceRow],
        values: &mut [Half],
        ids: &mut [u32],
    ) -> Result<(), CudaError> {
        for to in [values.len(), ids.len()] {
            if rows.len() != to {
                return Err(CudaError::Contract {
                    operation: "trace packing",
                    violation: Violation::LengthMismatch {
                        from: rows.len(),
                        to,
                    },
                });
            }
        }
        // Seed a cold dictionary before freezing it for parallel readers.
        let seed = if self.tails.is_empty() {
            PIECE.min(rows.len())
        } else {
            0
        };
        let (head, rows) = rows.split_at(seed);
        let (slots, values) = values.split_at_mut(seed);
        let (places, ids) = ids.split_at_mut(seed);
        self.serial(head, slots, places)?;
        let Some(pool) = self.pool(rows.len()) else {
            return self.serial(rows, values, ids);
        };
        let pieces = pool.install(|| {
            rows.par_chunks(PIECE)
                .zip(values.par_chunks_mut(PIECE))
                .zip(ids.par_chunks_mut(PIECE))
                .map(|((rows, values), ids)| {
                    let mut misses = Vec::new();
                    for ((row, value), id) in rows.iter().zip(values).zip(ids) {
                        let [slots, tail]: &[Half; 2] = bytemuck::must_cast_ref(row);
                        *value = *slots;
                        let pc = row.pc() as usize;
                        if let Some(hit) = self.lookup(pc, tail) {
                            *id = hit;
                        } else {
                            misses.push((pc, *tail, id));
                        }
                    }
                    misses
                })
                .collect::<Vec<_>>()
        });
        // Only misses mutate the dictionary. Replaying these in row
        // order preserves first-use IDs without rereading the trace.
        for (pc, tail, id) in pieces.into_iter().flatten() {
            *id = self.intern(pc, tail)?;
        }
        Ok(())
    }

    // A caller waiting for this CUDA worker can occupy the global Rayon pool.
    fn pool(&self, rows: usize) -> Option<&ThreadPool> {
        if rows <= PIECE {
            return None;
        }
        self.pool
            .get_or_init(|| {
                let threads = std::thread::available_parallelism().ok()?.get().min(16);
                ThreadPoolBuilder::new().num_threads(threads).build().ok()
            })
            .as_ref()
    }

    fn serial(
        &mut self,
        rows: &[JoltTraceRow],
        values: &mut [Half],
        ids: &mut [u32],
    ) -> Result<(), CudaError> {
        for ((row, value), id) in rows.iter().zip(values).zip(ids) {
            let [slots, tail]: &[Half; 2] = bytemuck::must_cast_ref(row);
            *value = *slots;
            *id = self.intern(row.pc() as usize, *tail)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "invalid test fixtures fail the test")]
mod tests {
    use jolt_riscv::{
        JoltInstructionKind as Kind, JoltInstructionRow, JoltTraceRow, NormalizedOperands,
        RegisterRead, RegisterState,
    };

    use super::{Packer, PIECE};

    #[test]
    fn packed_rows_preserve_capture_bits_and_sparse_pcs_across_pieces() {
        let row = |pc, value: Option<u64>| {
            let instruction = JoltInstructionRow {
                instruction_kind: Kind::ADDI,
                operands: NormalizedOperands {
                    rs1: Some(2),
                    rd: Some(1),
                    imm: -7,
                    ..Default::default()
                },
                ..Default::default()
            };
            let registers = RegisterState {
                rs1: value.map(|value| RegisterRead { register: 2, value }),
                ..Default::default()
            };
            JoltTraceRow::new(instruction, registers, Default::default(), pc).unwrap()
        };
        let mut rows = vec![row(1, None); PIECE];
        rows.extend(
            [
                row(1, None),
                row(1, Some(0)),
                row(u32::MAX, Some(1)),
                row(1, Some(9)),
                row(u32::MAX, None),
                JoltTraceRow::default(),
            ]
            .into_iter()
            .cycle()
            .take(2 * PIECE + 3),
        );
        let mut packer = Packer::default();
        for chunk in rows.chunks(2 * PIECE + 1) {
            let mut values = vec![[0xa5; 32]; chunk.len()];
            let mut ids = vec![u32::MAX; chunk.len()];
            packer.pack(chunk, &mut values, &mut ids).unwrap();
            for ((row, slots), id) in chunk.iter().zip(values).zip(ids) {
                let tail = packer.tails().get(id as usize).unwrap();
                assert_eq!(bytemuck::bytes_of(row), bytemuck::bytes_of(&[slots, *tail]));
            }
        }
        assert_eq!(packer.tails().len(), 5);
    }
}
