#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "checked selector fixtures")]
mod tests {
    use super::super::LazyFoldedRa;
    use crate::optimized::constant_suffix::ConstantSuffix;
    use crate::optimized::instruction_read_raf::{InstructionCycleRow, LookupIndexChunks};
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField};
    use jolt_kernel_algorithms::TableError;
    #[cfg(feature = "akita")]
    use jolt_witness::witnesses::FusedInc;
    use std::sync::Arc;

    #[test]
    fn four_bit_source_rejects_a_short_base_table() {
        let row = InstructionCycleRow::new(
            0,
            None,
            false,
            0,
            None,
            #[cfg(feature = "akita")]
            FusedInc::default(),
        );
        let source = LookupIndexChunks::new(Arc::new(ConstantSuffix::new(vec![row], 32)), 1, 4);
        assert!(matches!(
            LazyFoldedRa::new(vec![vec![Fr::default()]], source),
            Err(TableError::BaseTableLength {
                column: 0,
                expected: 16,
                got: 1
            })
        ));
    }

    fn check<F: JoltField>() {
        let cycles = 1 << 15;
        for prefix in [cycles - 5, cycles] {
            let indices: Vec<u128> = (0..prefix + usize::from(prefix < cycles))
                .map(|i| (i as u128 + 1).wrapping_mul(0xe387_9fb3_4ce9_ba74_1923_873a_e9b9_8379))
                .collect();
            let rows = Arc::new(ConstantSuffix::new(
                indices
                    .iter()
                    .map(|&index| {
                        InstructionCycleRow::new(
                            index,
                            None,
                            false,
                            0,
                            None,
                            #[cfg(feature = "akita")]
                            FusedInc::default(),
                        )
                    })
                    .collect(),
                cycles,
            ));
            let tables: Vec<Vec<F>> = (0..32)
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
            for challenges in [
                [F::from_u64(17), F::from_u64(31), F::from_u64(43)],
                [F::zero(), F::one(), F::zero()],
            ] {
                let mut lazy = LazyFoldedRa::new(
                    tables.clone(),
                    LookupIndexChunks::new(Arc::clone(&rows), 32, 4),
                )
                .unwrap();
                for (round, &challenge) in challenges.iter().enumerate() {
                    lazy.bind(challenge).unwrap();
                    let width = 1 << (round + 1);
                    if width == 2 {
                        assert!(lazy.paired_lo_hi(32).is_none());
                        continue;
                    }
                    assert!(lazy.paired_lo_hi(usize::MAX).is_none());
                    for columns in [1, 32] {
                        let paired = lazy.paired_lo_hi(columns).unwrap();
                        let pairs = cycles / (2 * width);
                        for row in [pairs, usize::MAX / 2, usize::MAX] {
                            let mut out = vec![(F::zero(), F::zero()); columns];
                            assert_eq!(
                                paired.gather(row, &mut out),
                                Err(TableError::PairOutOfRange { row, pairs })
                            );
                        }
                        assert_eq!(paired.gather(0, &mut []), Err(TableError::RowShape));
                        for row in [0, 17, (prefix - 1) / (2 * width), cycles / (2 * width) - 1] {
                            let mut actual = vec![(F::zero(), F::zero()); columns];
                            paired.gather(row, &mut actual).unwrap();
                            for (column, pair) in actual.iter().enumerate() {
                                for (side, got) in [pair.0, pair.1].into_iter().enumerate() {
                                    let mut expected = F::zero();
                                    for branch in 0..width {
                                        let cycle = (2 * row + side) * width + branch;
                                        let key = indices[cycle.min(prefix)];
                                        let digit = ((key >> (4 * (31 - column))) & 15) as usize;
                                        let weight = challenges[..=round].iter().enumerate().fold(
                                            F::one(),
                                            |weight, (bit, &r)| {
                                                weight
                                                    * if branch & (1 << bit) == 0 {
                                                        F::one() - r
                                                    } else {
                                                        r
                                                    }
                                            },
                                        );
                                        expected += weight * tables[column][digit];
                                    }
                                    assert_eq!(got, expected, "prefix {prefix}, width {width}, row {row}, column {column}, side {side}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn paired_instruction_gathers_match_multilinear_definition() {
        check::<Fr>();
        #[cfg(feature = "akita")]
        check::<Prime128Offset6A23801F>();
    }
}
