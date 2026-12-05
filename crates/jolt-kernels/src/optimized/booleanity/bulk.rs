//! Decode the instruction chunks together, loading each packed row once.
//! Bytecode and RAM retain their checked selectors, including cold RAM rows.

use super::{BooleanityChunks, ChunkIndexSource};
use jolt_field::JoltField;

use crate::optimized::lazy_ra::{can_gather_packed, GatherRow, PairedGather, PairedRow};

impl BooleanityChunks {
    #[inline(always)]
    fn visit_category_pairs<const WIDTH: usize, const BITS: usize>(
        &self,
        width: usize,
        row: usize,
        radix: usize,
        columns: usize,
        mut visit: impl FnMut(usize, usize, usize),
    ) {
        let width = if WIDTH == 0 { width } else { WIDTH };
        let chunk_bits = if BITS == 0 { self.chunk_bits } else { BITS };
        debug_assert!(width == 1 || width == 2);
        let instruction = columns.min(self.instruction_chunks);
        if instruction != 0 {
            let skip = (self.instruction_chunks - instruction) * chunk_bits;
            let mask = (1u128 << chunk_bits) - 1;
            let mut lo0 = self.rows[2 * row * width].lookup_index() >> skip;
            let mut hi0 = self.rows[(2 * row + 1) * width].lookup_index() >> skip;
            let mut lo1 = if width == 2 {
                self.rows[2 * row * width + 1].lookup_index() >> skip
            } else {
                0
            };
            let mut hi1 = if width == 2 {
                self.rows[(2 * row + 1) * width + 1].lookup_index() >> skip
            } else {
                0
            };
            for column in (0..instruction).rev() {
                let lo = (lo0 & mask) as usize + radix * (lo1 & mask) as usize;
                let hi = (hi0 & mask) as usize + radix * (hi1 & mask) as usize;
                visit(column, lo, hi);
                lo0 >>= chunk_bits;
                hi0 >>= chunk_bits;
                lo1 >>= chunk_bits;
                hi1 >>= chunk_bits;
            }
        }
        for column in instruction..columns {
            let mut states = [0; 2];
            for (branch, weight) in [1, radix].into_iter().take(width).enumerate() {
                for (side, state) in states.iter_mut().enumerate() {
                    *state += weight
                        * self
                            .index(column, (2 * row + side) * width + branch)
                            .unwrap_or(radix - 1);
                }
            }
            visit(column, states[0], states[1]);
        }
    }
}

impl ChunkIndexSource for BooleanityChunks {
    fn minimum_table_len(&self) -> Option<usize> {
        1usize.checked_shl(self.chunk_bits.try_into().ok()?)
    }

    fn constant_suffix_start(&self) -> usize {
        self.prefix_len
    }
    fn num_columns(&self) -> usize {
        self.selectors.len()
    }
    fn cycles(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> Option<usize> {
        self.selectors[i].index(&self.rows[j])
    }

    #[inline(always)]
    fn for_each_category_pair(
        &self,
        width: usize,
        row: usize,
        radix: usize,
        columns: usize,
        visit: impl FnMut(usize, usize, usize),
    ) {
        match (self.chunk_bits, width) {
            (4, 1) => self.visit_category_pairs::<1, 4>(width, row, radix, columns, visit),
            (4, 2) => self.visit_category_pairs::<2, 4>(width, row, radix, columns, visit),
            _ => self.visit_category_pairs::<0, 0>(width, row, radix, columns, visit),
        }
    }

    #[inline]
    fn gather_packed_pairs<F: JoltField>(&self, request: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        let (tables, width, row, out) = request.into_parts();
        let instruction = out.len().min(self.instruction_chunks);
        let stride = 1usize << self.chunk_bits;
        if !can_gather_packed(tables, width, stride) {
            return false;
        }
        let mask = (stride - 1) as u128;
        if instruction != 0 {
            let skip = (self.instruction_chunks - instruction) * self.chunk_bits;
            for branch in 0..width {
                let mut lo = self.rows[2 * row * width + branch].lookup_index() >> skip;
                let mut hi = self.rows[(2 * row + 1) * width + branch].lookup_index() >> skip;
                let base = branch * stride;
                for (pair, table) in out[..instruction]
                    .iter_mut()
                    .zip(&tables[..instruction])
                    .rev()
                {
                    let values = (
                        table[base + (lo & mask) as usize],
                        table[base + (hi & mask) as usize],
                    );
                    if branch == 0 {
                        *pair = values;
                    } else {
                        pair.0 += values.0;
                        pair.1 += values.1;
                    }
                    lo >>= self.chunk_bits;
                    hi >>= self.chunk_bits;
                }
            }
        }
        for (column, (pair, table)) in out.iter_mut().zip(tables).enumerate().skip(instruction) {
            if width == 1 {
                *pair = (
                    self.index(column, 2 * row).map_or(F::zero(), |i| table[i]),
                    self.index(column, 2 * row + 1)
                        .map_or(F::zero(), |i| table[i]),
                );
                continue;
            }
            *pair = (F::zero(), F::zero());
            for branch in 0..width {
                if let Some(index) = self.index(column, 2 * row * width + branch) {
                    pair.0 += table[branch * stride + index];
                }
                if let Some(index) = self.index(column, (2 * row + 1) * width + branch) {
                    pair.1 += table[branch * stride + index];
                }
            }
        }
        true
    }
}

impl PairedGather<Self> for BooleanityChunks {
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "the caller admits the cached rows and columns"
    )]
    fn visit<F: JoltField, const BRANCHES: usize>(
        row: PairedRow<'_, F, Self, BRANCHES>,
        mut visit: impl FnMut(usize, F),
    ) {
        const FOUR_BIT: usize = 4;
        let (source, start) = row.source_and_start();
        let columns = row.columns();
        // Four-bit instruction digits take the packed walk. Instruction
        // column `instruction - 1` lands in the lowest digit after `skip`.
        let (instruction, skip) = if source.chunk_bits == FOUR_BIT {
            let instruction = columns.min(source.instruction_chunks);
            (
                instruction,
                (source.instruction_chunks - instruction) * FOUR_BIT,
            )
        } else {
            (0, 0)
        };
        row.visit_four_bit(
            instruction,
            |branch| source.rows[start + branch].lookup_index() >> skip,
            &mut visit,
        )
        .expect("admitted packed instruction columns");
        row.visit_indexed(instruction..columns, visit)
            .expect("admitted indexed booleanity columns");
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "checked selector fixtures")]
mod tests {
    use super::super::{ColumnSelector, ConstantSuffix, InstructionCycleRow};
    use super::*;
    use crate::optimized::lazy_ra::LazyFoldedRa;
    use jolt_field::Fr;
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_poly::EqPolynomial;
    #[cfg(feature = "akita")]
    use jolt_witness::witnesses::FusedInc;
    use jolt_witness::witnesses::RaChunkSelector;
    use std::sync::Arc;

    fn check<F: JoltField>() {
        for bits in [1, 2, 3, 4, 8] {
            let instruction = 128 / bits;
            let addresses = 1usize << bits;
            for prefix in [0usize, 13, 17, 63] {
                let rows: Vec<_> = (0..=prefix)
                    .map(|i| {
                        let x =
                            (i as u128 + 1).wrapping_mul(0xe387_9fb3_4ce9_ba74_1923_873a_e9b9_8379);
                        InstructionCycleRow::new(
                            x,
                            Some(1),
                            false,
                            i * 17,
                            if i % 3 == 0 {
                                None
                            } else if i % 5 == 0 {
                                Some(0)
                            } else {
                                Some((i * 29) as u64)
                            },
                            #[cfg(feature = "akita")]
                            FusedInc::default(),
                        )
                    })
                    .collect();
                let rows = Arc::new(ConstantSuffix::new(rows, 64));
                let selectors =
                    (0..instruction)
                        .map(|i| {
                            ColumnSelector::Instruction(
                                RaChunkSelector::new(i, instruction, bits).unwrap(),
                            )
                        })
                        .chain((0..2).map(|i| {
                            ColumnSelector::Bytecode(RaChunkSelector::new(i, 2, bits).unwrap())
                        }))
                        .chain((0..3).map(|i| {
                            ColumnSelector::Ram(RaChunkSelector::new(i, 3, bits).unwrap())
                        }))
                        .collect();
                let source = BooleanityChunks {
                    prefix_len: rows.prefix_len(),
                    rows,
                    selectors,
                    instruction_chunks: instruction,
                    chunk_bits: bits,
                };
                for (width, padding) in [(1, 0), (2, 0), (2, 1), (4, 0), (8, 0)] {
                    let tables: Vec<Vec<F>> = (0..source.num_columns())
                        .map(|column| {
                            let stride = addresses + padding * (column + 1);
                            (0..width * stride)
                                .map(|i| {
                                    let value = F::from_u64((column * 101 + i * 37 + 13) as u64);
                                    if (column + i) % 2 == 0 {
                                        -value
                                    } else {
                                        value
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    for columns in [
                        1,
                        instruction - 1,
                        instruction,
                        instruction + 1,
                        source.num_columns(),
                    ] {
                        for row in 0..64 / (2 * width) {
                            let mut pairs = vec![(F::zero(), F::zero()); columns];
                            source
                                .gather_pairs(&tables[..columns], width, row, &mut pairs)
                                .unwrap();
                            for column in 0..columns {
                                let stride = tables[column].len() / width;
                                let expected: [F; 2] = std::array::from_fn(|side| {
                                    (0..width)
                                        .filter_map(|branch| {
                                            source
                                                .index(column, (2 * row + side) * width + branch)
                                                .map(|i| tables[column][branch * stride + i])
                                        })
                                        .sum()
                                });
                                assert_eq!(pairs[column], (expected[0], expected[1]));
                            }
                            if width <= 2 && padding == 0 {
                                let radix = addresses + 1;
                                let mut seen = vec![false; columns];
                                source.for_each_category_pair(
                                    width,
                                    row,
                                    radix,
                                    columns,
                                    |column, lo, hi| {
                                        assert!(!seen[column]);
                                        seen[column] = true;
                                        let expected: [usize; 2] = std::array::from_fn(|side| {
                                            (0..width)
                                                .map(|branch| {
                                                    radix.pow(branch as u32)
                                                        * source
                                                            .index(
                                                                column,
                                                                (2 * row + side) * width + branch,
                                                            )
                                                            .unwrap_or(addresses)
                                                })
                                                .sum()
                                        });
                                        assert_eq!((lo, hi), (expected[0], expected[1]));
                                    },
                                );
                                assert!(seen.into_iter().all(|visited| visited));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bulk_instruction_decoding_matches_selectors_fr() {
        check::<Fr>();
    }

    #[cfg(feature = "akita")]
    #[test]
    fn bulk_instruction_decoding_matches_selectors_fp128() {
        check::<Prime128Offset6A23801F>();
    }

    fn check_materialized<F: JoltField>(instruction: usize) {
        let cycles = 1 << 17;
        for prefix in [cycles - 31, cycles] {
            let rows = (0..prefix + usize::from(prefix < cycles))
                .map(|row| {
                    InstructionCycleRow::new(
                        (row as u128 + 1).wrapping_mul(0xe387_9fb3_4ce9_ba74_1923_873a_e9b9_8379),
                        None,
                        false,
                        row % 256,
                        match row % 3 {
                            0 => None,
                            1 => Some(0),
                            _ => Some((row % 4096) as u64),
                        },
                        #[cfg(feature = "akita")]
                        FusedInc::default(),
                    )
                })
                .collect();
            let selectors = (0..instruction)
                .map(|i| {
                    ColumnSelector::Instruction(RaChunkSelector::new(i, instruction, 4).unwrap())
                })
                .chain(
                    (0..2)
                        .map(|i| ColumnSelector::Bytecode(RaChunkSelector::new(i, 2, 4).unwrap())),
                )
                .chain((0..3).map(|i| ColumnSelector::Ram(RaChunkSelector::new(i, 3, 4).unwrap())))
                .collect();
            let source = BooleanityChunks {
                rows: Arc::new(ConstantSuffix::new(rows, cycles)),
                prefix_len: prefix,
                selectors,
                instruction_chunks: instruction,
                chunk_bits: 4,
            };
            let tables: Vec<Vec<F>> = (0..source.num_columns())
                .map(|column| {
                    (0..16)
                        .map(|a| F::from_u64((97 * column + 13 * a + 1) as u64))
                        .collect()
                })
                .collect();
            let challenges: Vec<F> = [2, 7, 13, 23].into_iter().map(F::from_u64).collect();
            let point: Vec<F> = challenges.iter().rev().copied().collect();
            let weights = EqPolynomial::<F>::evals(&point, None);
            let samples = [0, 17, (prefix - 1) / 16, cycles / 16 - 1];
            let expected: Vec<Vec<F>> = samples
                .iter()
                .map(|&row| {
                    tables
                        .iter()
                        .enumerate()
                        .map(|(column, table)| {
                            weights
                                .iter()
                                .enumerate()
                                .map(|(branch, &weight)| {
                                    source
                                        .index(column, 16 * row + branch)
                                        .map_or(F::zero(), |index| weight * table[index])
                                })
                                .sum()
                        })
                        .collect()
                })
                .collect();
            let columns = tables.len();
            let mut lazy = LazyFoldedRa::new(tables, source).unwrap();
            for challenge in challenges {
                lazy.bind_with_paired_gather(challenge).unwrap();
            }
            let reader = lazy.round_reader(cycles / 16, columns).unwrap();
            for (&row, expected) in samples.iter().zip(expected) {
                for (column, value) in expected.into_iter().enumerate() {
                    assert_eq!(reader.value(column, row), value);
                }
            }
        }
    }

    #[test]
    fn materialized_families_match_multilinear_weights_fr() {
        check_materialized::<Fr>(20);
    }

    #[cfg(feature = "akita")]
    #[test]
    fn materialized_families_match_multilinear_weights_fp128() {
        check_materialized::<Prime128Offset6A23801F>(32);
    }

    fn check_paired<F: JoltField>() {
        let cycles = 1 << 15;
        for prefix in [cycles - 11, cycles] {
            for width in [4usize, 8] {
                let rows = (0..prefix + usize::from(prefix < cycles))
                    .map(|row| {
                        let value = (row as u128 + 1)
                            .wrapping_mul(0xe387_9fb3_4ce9_ba74_1923_873a_e9b9_8379);
                        InstructionCycleRow::new(
                            value,
                            None,
                            false,
                            row % 65536,
                            if row % 3 == 0 {
                                None
                            } else {
                                Some((row % 4096) as u64)
                            },
                            #[cfg(feature = "akita")]
                            FusedInc::default(),
                        )
                    })
                    .collect();
                let selectors = (0..32)
                    .map(|i| ColumnSelector::Instruction(RaChunkSelector::new(i, 32, 4).unwrap()))
                    .chain(
                        (0..4).map(|i| {
                            ColumnSelector::Bytecode(RaChunkSelector::new(i, 4, 4).unwrap())
                        }),
                    )
                    .chain(
                        (0..3).map(|i| ColumnSelector::Ram(RaChunkSelector::new(i, 3, 4).unwrap())),
                    )
                    .collect();
                let source = BooleanityChunks {
                    rows: Arc::new(ConstantSuffix::new(rows, cycles)),
                    prefix_len: prefix,
                    selectors,
                    instruction_chunks: 32,
                    chunk_bits: 4,
                };
                let tables = (0..39)
                    .map(|column| {
                        (0..16)
                            .map(|address| {
                                F::from_u128(
                                    (column * 16 + address + 1) as u128 * 0xa6a7_c3d2_3fa2_41e1,
                                )
                            })
                            .collect()
                    })
                    .collect();
                let mut lazy = LazyFoldedRa::new(tables, source).unwrap();
                for round in 0..width.ilog2() {
                    lazy.bind(F::from_u128(u128::MAX - u128::from(round)))
                        .unwrap();
                }
                let branches = lazy.lazy_branches().unwrap();
                let (tables, source) = (branches.tables(), branches.source());
                for columns in [1, 31, 32, 33, 39] {
                    let paired = lazy.paired_lo_hi(columns).unwrap();
                    for row in [
                        0,
                        1,
                        13,
                        31,
                        255,
                        (prefix - 1) / (2 * width),
                        cycles / (2 * width) - 1,
                    ] {
                        let mut actual = vec![(F::zero(), F::zero()); columns];
                        paired.gather(row, &mut actual).unwrap();
                        for column in 0..columns {
                            let expected: [F; 2] = std::array::from_fn(|side| {
                                (0..width)
                                    .filter_map(|branch| {
                                        source
                                            .index(column, (2 * row + side) * width + branch)
                                            .map(|index| tables[column][branch * 16 + index])
                                    })
                                    .sum()
                            });
                            assert_eq!(actual[column], (expected[0], expected[1]));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn paired_branches_match_defining_sum_fr() {
        check_paired::<Fr>();
    }

    #[cfg(feature = "akita")]
    #[test]
    fn paired_branches_match_defining_sum_fp128() {
        check_paired::<Prime128Offset6A23801F>();
    }
}
