use super::{Fp128, GENERATED};
use jolt_claims::protocols::composed::r1cs::{
    rv64::{
        self, NUM_EQ_CONSTRAINTS, NUM_R1CS_INPUTS, V_FLAG_HALT_PANIC, V_PRODUCT,
        V_RIGHT_INSTRUCTION_INPUT, V_RIGHT_LOOKUP_OPERAND,
    },
    SPARTAN_OUTER_FIRST_GROUP_ROWS, SPARTAN_OUTER_SECOND_GROUP_ROWS,
    SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
};
use jolt_claims::protocols::jolt::geometry::spartan::SPARTAN_OUTER_R1CS_INPUTS;
use jolt_claims::protocols::jolt::JoltVirtualPolynomial as Input;
use jolt_cuda::CudaField;
use jolt_field::{CanonicalEncoding, Fr, Ring};
use jolt_kernels_cuda::abi::OuterKernels;
use jolt_poly::lagrange::{centered_domain_start, centered_lagrange_evals};
use jolt_riscv::{CircuitFlags, JoltTraceRow};
use std::fmt::Write as _;

// One checked-in header serves every profile, so it takes the ordinary RV64
// sizes that field-inline extends. HaltPanic is the last ordinary flag.
const DOMAIN: usize = NUM_EQ_CONSTRAINTS.div_ceil(2);
const WIRES: usize = V_FLAG_HALT_PANIC + 1;
const _: () = assert!(
    cfg!(feature = "field-inline")
        || (DOMAIN == SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE && WIRES == NUM_R1CS_INPUTS + 1)
);

#[expect(
    clippy::expect_used,
    reason = "header generation must fail on a non-integer RV64 coefficient"
)]
fn signed(value: Fr) -> i128 {
    if let Some(value) = value.to_u128_checked() {
        i128::try_from(value).expect("positive RV64 coefficient")
    } else {
        -i128::try_from((-value).to_u128_checked().expect("unsigned magnitude"))
            .expect("negative RV64 coefficient")
    }
}

#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "an unsupported constraint, input or basis must stop header generation"
)]
pub(super) fn header() -> String {
    let mut s = format!("{GENERATED}#include <jolt/field/bn254_fr.cuh>\n#include <jolt/field/fp128.cuh>\n#include \"jolt/operands.cuh\"\n\n");
    s.push_str(&OuterKernels::<Fr>::prototypes());
    s.push_str(&OuterKernels::<Fp128>::prototypes());
    let bytes = bytemuck::bytes_of(&JoltTraceRow::default())
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        s,
        r"
namespace outer {{
using jolt::TraceRow;
constexpr int domain = {DOMAIN}, wires = {WIRES};
constexpr int {}_groups = {}, {}_groups = {};
alignas(16) __device__ constexpr uint8_t padding[] = {{{bytes}}};
static_assert(sizeof(padding) == 2 * TraceRow::half);
constexpr int virt = {}, first = {};
__device__ constexpr int extension[domain-1][domain] = {{",
        Fr::SUFFIX,
        OuterKernels::<Fr>::OPENING_GROUPS,
        Fp128::SUFFIX,
        OuterKernels::<Fp128>::OPENING_GROUPS,
        CircuitFlags::VirtualInstruction as usize,
        CircuitFlags::IsFirstInSequence as usize
    );
    let start = centered_domain_start(DOMAIN).expect("nonempty domain");
    let extended = centered_domain_start(2 * DOMAIN - 1).expect("nonempty extended domain");
    for x in extended..=-extended {
        if (start..start + DOMAIN as i64).contains(&x) {
            continue;
        }
        let weights =
            centered_lagrange_evals(DOMAIN, Fr::from_i64(x)).expect("valid Lagrange domain");
        let line: Vec<_> = weights
            .into_iter()
            .map(|w| i32::try_from(signed(w)).expect("small RV64 extension coefficient"))
            .collect();
        let _ = writeln!(
            s,
            "    {{{}}},",
            line.iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    s.push_str("};\nstruct Row {\n    __int128 lo[wires]{}, hi[wires]{};\n    __device__ Row(const TraceRow &r, uint64_t next_upc, uint64_t next_bits) {\n        const auto op = jolt::operands(r);\n        const auto product = op.left_input * op.right_input_abs;\n        const auto sign = op.right_input_negative ? -1 : 1;\n        const auto flags = r.read<uint32_t, TraceRow::meta>();\n        lo[0] = 1;\n");
    for (i, input) in SPARTAN_OUTER_R1CS_INPUTS.iter().take(WIRES - 1).enumerate() {
        let (lo, hi) = match input {
            Input::LeftInstructionInput => ("op.left_input", None),
            Input::RightInstructionInput => (
                "sign * __int128(uint64_t(op.right_input_abs))",
                Some("sign * __int128(op.right_input_abs >> 64)"),
            ),
            Input::Product => (
                "sign * __int128(uint64_t(product))",
                Some("sign * __int128(product >> 64)"),
            ),
            Input::ShouldBranch => ("r.is_branch() && op.lookup_output == 1", None),
            Input::PC => ("r.pc()", None),
            Input::UnexpandedPC => ("r.upc()", None),
            Input::Imm => (
                "(r.imm_negative() ? -1 : 1) * __int128(r.read<uint64_t, TraceRow::imm_abs>())",
                None,
            ),
            Input::RamAddress => ("r.ram_address()", None),
            Input::Rs1Value => ("r.rs1_value()", None),
            Input::Rs2Value => ("r.rs2_value()", None),
            Input::RdWriteValue => ("r.rd_write_value()", None),
            Input::RamReadValue => ("r.ram_read_value()", None),
            Input::RamWriteValue => ("r.ram_write_value()", None),
            Input::LeftLookupOperand => ("op.left_lookup", None),
            Input::RightLookupOperand => ("op.right_lookup_lo", Some("op.right_lookup_hi")),
            Input::NextUnexpandedPC => ("next_upc", None),
            Input::NextPC => ("uint32_t(next_bits)", None),
            Input::NextIsVirtual => ("(next_bits >> (32 + virt)) & 1", None),
            Input::NextIsFirstInSequence => ("(next_bits >> (32 + first)) & 1", None),
            Input::LookupOutput => ("op.lookup_output", None),
            Input::OpFlags(flag) => {
                let _ = writeln!(
                    s,
                    "        lo[{}] = (flags >> {}) & 1;",
                    i + 1,
                    *flag as usize
                );
                continue;
            }
            _ => panic!("unhandled Spartan outer input {input:?}"),
        };
        let _ = writeln!(s, "        lo[{}] = {lo};", i + 1);
        if let Some(hi) = hi {
            let _ = writeln!(s, "        hi[{}] = {hi};", i + 1);
        }
    }
    s.push_str("    }\n    __device__ void groups(int *a0, int *a1, __int128 *b0, __int128 *b1, __int128 *top) const {\n");
    let matrices = rv64::rv64_spartan_outer_constraints::<Fr>();
    let mut masks = [0u8; WIRES];
    for (stream, rows) in [
        SPARTAN_OUTER_FIRST_GROUP_ROWS.as_slice(),
        SPARTAN_OUTER_SECOND_GROUP_ROWS.as_slice(),
    ]
    .into_iter()
    .enumerate()
    {
        for (index, &row) in rows.iter().filter(|&&r| r < NUM_EQ_CONSTRAINTS).enumerate() {
            for (side, matrix) in [&matrices.a, &matrices.b].into_iter().enumerate() {
                let dst = if side == 0 { "a" } else { "b" };
                let mut lo = String::new();
                let mut hi = String::new();
                for &(col, k) in &matrix[row] {
                    masks[col] |= 1 << (stream * 2 + side);
                    let k = signed(k);
                    if k == -(1i128 << 64) {
                        assert_eq!((stream, side, col), (1, 1, 0));
                        hi.push_str(" - 1");
                    } else {
                        let k = i8::try_from(k).expect("small RV64 row coefficient");
                        let _ = write!(lo, " {k:+}*lo[{col}]");
                        if matches!(
                            col,
                            V_PRODUCT | V_RIGHT_INSTRUCTION_INPUT | V_RIGHT_LOOKUP_OPERAND
                        ) {
                            assert_eq!((stream, side), (1, 1));
                            let _ = write!(hi, " {k:+}*hi[{col}]");
                        }
                    }
                }
                let _ = writeln!(s, "        {dst}{stream}[{index}] ={lo};");
                if !hi.is_empty() {
                    let _ = writeln!(s, "        top[{index}] ={hi};");
                }
            }
        }
    }
    let mut flags = Vec::new();
    let mut wide = Vec::new();
    let mut small = Vec::new();
    for (i, input) in SPARTAN_OUTER_R1CS_INPUTS.iter().take(WIRES - 1).enumerate() {
        let is_bit = matches!(
            input,
            Input::ShouldBranch
                | Input::NextIsVirtual
                | Input::NextIsFirstInSequence
                | Input::OpFlags(_)
        );
        if masks[i + 1] & 5 != 0 {
            assert!(is_bit, "a cached Az guard must be Boolean");
        }
        let group = if is_bit {
            &mut flags
        } else if matches!(
            input,
            Input::RightInstructionInput | Input::Product | Input::Imm | Input::RightLookupOperand
        ) {
            &mut wide
        } else {
            &mut small
        };
        group.push((i + 1).to_string());
    }
    assert!(masks[1..].iter().filter(|&&m| m & 5 != 0).count() <= 14);
    let wide_count = wide.len();
    wide.extend(flags);
    let mixed = wide.join(", ");
    let words = small.join(", ");
    let masks = masks
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(
        s,
        "    }}\n}};\n__device__ constexpr unsigned forms[wires] = {{{masks}}};\nconstexpr int wide = {wide_count};\n__device__ constexpr unsigned mixed[] = {{{mixed}}}, words[] = {{{words}}};\n}}"
    );
    s
}
