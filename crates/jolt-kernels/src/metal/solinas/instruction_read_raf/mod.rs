use jolt_lookup_tables::{LookupTableKind, XLEN as RISCV_XLEN};

pub(crate) const INSTRUCTION_READ_RAF_TABLES: usize = LookupTableKind::<RISCV_XLEN>::COUNT;
pub(crate) const INSTRUCTION_READ_RAF_SEGMENTS: usize = 2 * INSTRUCTION_READ_RAF_TABLES + 2;

pub(crate) const fn instruction_read_raf_claim_and_count_rank(
    table_plus_one: u8,
    raf: bool,
) -> Option<(u8, usize)> {
    if table_plus_one as usize > INSTRUCTION_READ_RAF_TABLES {
        return None;
    }
    let logical = 2 * table_plus_one as usize + raf as usize;
    let physical = if logical < 2 {
        logical + 2 * INSTRUCTION_READ_RAF_TABLES
    } else {
        logical - 2
    };
    Some((table_plus_one | ((raf as u8) << 7), physical))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_count_rank_is_table_major_then_none() {
        for (table, raf, expected) in [
            (1, false, Some((1, 0))),
            (1, true, Some((129, 1))),
            (40, false, Some((40, 78))),
            (40, true, Some((168, 79))),
            (51, false, Some((51, 100))),
            (51, true, Some((179, 101))),
            (57, false, Some((57, 112))),
            (57, true, Some((185, 113))),
            (0, false, Some((0, 114))),
            (0, true, Some((128, 115))),
            (58, false, None),
        ] {
            assert_eq!(
                instruction_read_raf_claim_and_count_rank(table, raf),
                expected
            );
        }
    }
}
