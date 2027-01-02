use super::bytecode_read_raf_address::SOURCE as BYTECODE_READ_RAF_ADDRESS_SOURCE;
use super::instruction_read_raf::INSTRUCTION_READ_RAF_TABLES;
use super::ram_cycle_prefix::SOURCE as RAM_CYCLE_PREFIX_SOURCE;
use super::registers_claim_reduction::SOURCE as REGISTERS_CLAIM_REDUCTION_SOURCE;
use super::registers_read_write::SOURCE as REGISTERS_READ_WRITE_SOURCE;
use super::AKITA_OFFSET_6A23801F;

const FIELD_SOURCE: &str = include_str!("fp128.metal");
const SIMD_REDUCE_SOURCE: &str = include_str!("simd_reduce.metal");
const BOOLEANITY_COMMON_SOURCE: &str = include_str!("booleanity_common.metal");
const ADDRESS_SUFFIX_FULL_SOURCE: &str = include_str!("address_suffix_full/shader.metal");
const PRODUCT_SEQUENCE_SOURCE: &str = include_str!("product_sequence/shader.metal");
const PRODUCT_SEQUENCE_COLUMNS_SOURCE: &str = include_str!("product_sequence/columns.metal");
const BOOLEANITY_SOURCE: &str = include_str!("booleanity/shader.metal");
const BOOLEANITY_ADDRESS_SOURCE: &str = include_str!("booleanity_address/shader.metal");
const INSTRUCTION_RA_SEQUENCE_SOURCE: &str = include_str!("instruction_ra_sequence/shader.metal");
const RAM_VAL_SEQUENCE_SOURCE: &str = include_str!("ram_val_sequence/shader.metal");
const INSTRUCTION_INPUT_SOURCE: &str = include_str!("instruction_input/shader.metal");
const SPARTAN_OUTER_UNISKIP_SOURCE: &str = include_str!("spartan_outer_uniskip/shader.metal");
const STAGE3_FOLD_SOURCE: &str = include_str!("stage3_fold/shader.metal");

pub(super) struct LibraryUnit {
    pub(super) name: &'static str,
    pub(super) source: String,
}

/// Self-contained MSL translation units for `offset`, ordered heaviest-first
/// for parallel compilation.
pub(super) fn library_units(offset: u32) -> Vec<LibraryUnit> {
    let defines = format!(
        "#define SOLINAS_OFFSET {offset}u\n#define INSTRUCTION_READ_RAF_TABLE_COUNT {INSTRUCTION_READ_RAF_TABLES}u\n"
    );
    let common = format!(
        "{defines}#define SOLINAS_OMIT_SIMD_REDUCE_KERNELS\n{FIELD_SOURCE}\n{SIMD_REDUCE_SOURCE}\n{BOOLEANITY_COMMON_SOURCE}\n"
    );
    let build = |name: &'static str, extra: &[&str]| -> LibraryUnit {
        let mut source =
            String::with_capacity(common.len() + extra.iter().map(|p| p.len() + 1).sum::<usize>());
        source.push_str(&common);
        for part in extra {
            source.push_str(part);
            source.push('\n');
        }
        LibraryUnit { name, source }
    };

    let specs: &[(&'static str, &[&str])] = &[
        (
            "product_sequence_fused_gather_hybrid_r2",
            &["#define SOLINAS_PS_UNIT 8", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_fused_gather_hybrid_transition",
            &["#define SOLINAS_PS_UNIT 7", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_fused_gather_message",
            &["#define SOLINAS_PS_UNIT 5", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_fused_transition",
            &["#define SOLINAS_PS_UNIT 2", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_gather_fused_transition",
            &["#define SOLINAS_PS_UNIT 4", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_gather_message",
            &["#define SOLINAS_PS_UNIT 3", PRODUCT_SEQUENCE_SOURCE],
        ),
        (
            "product_sequence_message",
            &["#define SOLINAS_PS_UNIT 1", PRODUCT_SEQUENCE_SOURCE],
        ),
        ("registers_read_write", &[REGISTERS_READ_WRITE_SOURCE]),
        ("instruction_input", &[INSTRUCTION_INPUT_SOURCE]),
        ("instruction_ra_sequence", &[INSTRUCTION_RA_SEQUENCE_SOURCE]),
        ("address_suffix_full", &[ADDRESS_SUFFIX_FULL_SOURCE]),
        (
            "product_sequence_columns",
            &[
                "#define SOLINAS_PS_UNIT 0",
                PRODUCT_SEQUENCE_SOURCE,
                PRODUCT_SEQUENCE_COLUMNS_SOURCE,
            ],
        ),
        ("booleanity", &[BOOLEANITY_SOURCE]),
        ("booleanity_address", &[BOOLEANITY_ADDRESS_SOURCE]),
        (
            "spartan_outer_uniskip",
            &[
                "#define SOLINAS_PS_UNIT 0",
                PRODUCT_SEQUENCE_SOURCE,
                "#define SOLINAS_OMIT_PRODUCT_COLUMNS_KERNELS",
                PRODUCT_SEQUENCE_COLUMNS_SOURCE,
                SPARTAN_OUTER_UNISKIP_SOURCE,
            ],
        ),
        ("ram_cycle_prefix", &[RAM_CYCLE_PREFIX_SOURCE]),
        (
            "registers_claim_stage3",
            &[REGISTERS_CLAIM_REDUCTION_SOURCE, STAGE3_FOLD_SOURCE],
        ),
        ("ram_val_sequence", &[RAM_VAL_SEQUENCE_SOURCE]),
    ];

    let mut units: Vec<_> = specs.iter().map(|(n, parts)| build(n, parts)).collect();
    if offset == AKITA_OFFSET_6A23801F {
        units.push(build(
            "bytecode_read_raf_address",
            &[BYTECODE_READ_RAF_ADDRESS_SOURCE],
        ));
    }
    units.push(LibraryUnit {
        name: "simd_reduce",
        source: format!("{defines}{FIELD_SOURCE}\n{SIMD_REDUCE_SOURCE}\n"),
    });
    units
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn library_units_pin_table_count_are_unique_and_gate_bytecode_by_offset() {
        let akita = library_units(AKITA_OFFSET_6A23801F);
        let generic = library_units(275);
        assert_eq!(akita.len(), generic.len() + 1);
        let define =
            format!("#define INSTRUCTION_READ_RAF_TABLE_COUNT {INSTRUCTION_READ_RAF_TABLES}u\n");
        let names: BTreeSet<_> = akita.iter().map(|u| u.name).collect();
        assert_eq!(names.len(), akita.len());
        assert!(akita.iter().all(|u| u.source.contains(&define)));
        assert!(names.contains("bytecode_read_raf_address"));
        assert!(!generic
            .iter()
            .any(|u| u.name == "bytecode_read_raf_address"));
    }
}
