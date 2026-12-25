use jolt_field::{One as _, Prime128Offset6A23801F as AkitaField, Ring as _, Zero as _};
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};

use super::columns::{
    eval_outer_forms, STAGE1_CIRCUIT_FLAG_SHIFT, STAGE1_LEADING_BOOL_LANES, STAGE1_SHOULD_BRANCH,
};
use super::tests::{bind_factor_tables, dense_direct_message, poison_buffer};
use super::{
    CompactOuterGuard, MetalError, ProductSequence, ProductSequenceConfig, SolinasMetal,
    Stage1Columns, Stage2Columns, STAGE1_IMMEDIATE_NEGATIVE, STAGE1_WORD_LANES,
    STAGE2_LEFT_OPERAND_IS_INPUT, STAGE2_RIGHT_INPUT_NEGATIVE,
};

const RV64_WORD_MASK: [u32; STAGE1_WORD_LANES] = [
    0xc, 0x8, 0x8, 0x4, 0x8, 0x8, 0xc, 0x8, 0x4, 0xc, 0x4, 0x4, 0x4, 0x8, 0xc, 0x4, 0xc, 0x8, 0x8,
];

fn rv64_weights(bool_lanes: usize, extreme: bool) -> Vec<AkitaField> {
    let neg_one = -AkitaField::one();
    let lanes = STAGE1_WORD_LANES + bool_lanes;
    let mut w = vec![AkitaField::zero(); 4 * (lanes + 1)];
    for (lane, &mask) in RV64_WORD_MASK.iter().enumerate() {
        for form in 2..4 {
            if (mask & (1u32 << form)) != 0 {
                w[4 * lane + form] = if extreme {
                    neg_one
                } else {
                    AkitaField::from_u64(31 + 43 * lane as u64 + 13 * form as u64)
                };
            }
        }
    }
    w[4 * 3 + 2] = -w[4 * 15 + 2];
    w[4 * 17 + 3] = w[4 * 2 + 3] * AkitaField::from_u128(1 << 64);
    for b in 0..bool_lanes {
        let base = 4 * (STAGE1_WORD_LANES + b);
        if b == 12 || b == 14 {
            if b == 12 {
                w[base + 2] = if extreme {
                    neg_one
                } else {
                    AkitaField::from_u64(101)
                };
            }
            w[base + 3] = if extreme {
                neg_one
            } else {
                AkitaField::from_u64(137 + 19 * b as u64)
            };
        } else if b < 17 && b != 15 {
            w[base] = if extreme {
                neg_one
            } else {
                AkitaField::from_u64(17 + 23 * b as u64)
            };
            w[base + 1] = if extreme {
                neg_one - AkitaField::from_u64(1 + b as u64)
            } else {
                AkitaField::from_u64(53 + 29 * b as u64)
            };
        }
    }
    let cb = 4 * lanes;
    if extreme {
        w[cb..cb + 4].fill(neg_one);
        w[cb + 1] = neg_one - AkitaField::one();
    } else {
        for f in 0..4 {
            w[cb + f] = AkitaField::from_u64(701 + 11 * f as u64);
        }
    }
    w
}

fn pack_rv64_flags(bools: u64, extra: u64) -> u64 {
    ((bools & 7) << 10) | ((bools >> 3) << 16) | extra
}

fn fill_rv64_columns(
    context: &SolinasMetal,
    cycles: usize,
    prefix_cycles: usize,
    bool_lanes: usize,
    extreme: bool,
) -> Result<(Stage1Columns, Stage2Columns), MetalError> {
    let mut s1: Stage1Columns = context.prefault_columns(cycles)?;
    let mut s2: Stage2Columns = context.prefault_columns(cycles)?;
    let all_bools = (1u64 << 17) - 1;
    let upper = (17..bool_lanes).fold(0u64, |acc, b| {
        acc | (1u64 << (STAGE1_CIRCUIT_FLAG_SHIFT + (b - STAGE1_LEADING_BOOL_LANES) as u32))
    });
    let (pad_s1, pad_s2) = if extreme {
        (
            [u64::MAX; 9],
            [
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                pack_rv64_flags(
                    all_bools,
                    STAGE2_LEFT_OPERAND_IS_INPUT | STAGE1_SHOULD_BRANCH | upper,
                ),
            ],
        )
    } else {
        (
            [7, 11, 13, 17, 19, 23, 29, 31, 37],
            [41, 43, 47, 53, 59, (0x155u64 << 16) | (1 << 10)],
        )
    };
    let u32_max = u64::from(u32::MAX);
    for (c, (r1, r2)) in s1
        .rows_mut()?
        .iter_mut()
        .zip(s2.rows_mut()?.iter_mut())
        .enumerate()
    {
        if c >= prefix_cycles {
            (*r1, *r2) = (pad_s1, pad_s2);
            continue;
        }
        let v = (c as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(1);
        if extreme {
            let sign = match c % 3 {
                0 => STAGE2_RIGHT_INPUT_NEGATIVE | STAGE1_IMMEDIATE_NEGATIVE,
                1 => STAGE2_LEFT_OPERAND_IS_INPUT,
                _ => STAGE2_LEFT_OPERAND_IS_INPUT | STAGE2_RIGHT_INPUT_NEGATIVE,
            };
            let flags = pack_rv64_flags(
                if c % 5 == 0 {
                    all_bools
                } else {
                    (c as u64) & all_bools
                },
                sign | upper,
            );
            let m = u64::MAX;
            (*r1, *r2) = match c % 4 {
                0 => ([m; 9], [m, m, m, m, m, flags]),
                1 => (
                    [u32_max, m, m, m, 1u64 << 32, m, m, m, m],
                    [1u64 << 32, m, 1u64 << 32, m, 1, flags],
                ),
                2 => (
                    [
                        (u32_max << 32) | (u32_max - 1),
                        m,
                        m - 1,
                        m - 2,
                        m - 3,
                        m - 4,
                        m - 5,
                        m - 6,
                        m - 7,
                    ],
                    [m, m - 5, m - 8, m - 9, m, flags],
                ),
                _ => (
                    [
                        (c as u64) | ((c as u64 + 1) << 32),
                        v,
                        v.rotate_left(7),
                        v.rotate_left(13),
                        v,
                        v.rotate_left(19),
                        v.rotate_left(23),
                        v.rotate_left(29),
                        v.rotate_left(29),
                    ],
                    [v, v.rotate_left(23), v ^ 1, v.rotate_right(5), 0, flags],
                ),
            };
        } else {
            let extra = if c % 3 == 0 {
                STAGE2_LEFT_OPERAND_IS_INPUT
            } else {
                0
            } | if c % 5 == 0 {
                STAGE2_RIGHT_INPUT_NEGATIVE
            } else {
                0
            } | if c % 7 == 0 {
                STAGE1_IMMEDIATE_NEGATIVE
            } else {
                0
            };
            let pcs = match c % 4 {
                0 => (c as u64) | ((c as u64 + 1) << 32),
                1 => u32_max,
                2 => (u32_max << 32) | (u32_max - 1),
                _ => ((c as u64 * 17) & 0xffff_ffff) | (((c as u64 * 31) & 0xffff_ffff) << 32),
            };
            let left = if c % 9 == 0 {
                0
            } else if c == 1 {
                u64::MAX
            } else {
                v
            };
            let out = if c % 11 == 0 { 0 } else { v.rotate_left(11) };
            let ram_r = if c % 4 == 0 { 0 } else { v.wrapping_add(4) };
            *r1 = [
                pcs,
                ((c as u64) * 3) | (((c as u64) * 3 + 2) << 32),
                if c % 8 == 0 { 0 } else { v >> 3 },
                if c % 6 == 0 { 0 } else { v ^ 0x55aa },
                if c % 2 == 0 { left } else { v.wrapping_add(13) },
                if c % 5 == 0 { 0 } else { v.wrapping_add(2) },
                if c % 2 == 0 { out } else { v.wrapping_add(3) },
                ram_r,
                if c % 3 == 0 { ram_r } else { v.wrapping_add(5) },
            ];
            *r2 = [
                left,
                out,
                if c % 7 == 0 { 0 } else { v >> 1 },
                v.rotate_right(7),
                if c % 13 == 0 { v >> 48 } else { 0 },
                pack_rv64_flags((c as u64) & all_bools, extra),
            ];
        }
    }
    Ok((s1, s2))
}

fn eval_msg(
    tables: &[Vec<AkitaField>],
    e_in: &[AkitaField],
    e_out: &[AkitaField],
) -> Vec<AkitaField> {
    let flat: Vec<_> = tables[0].iter().chain(&tables[1]).copied().collect();
    dense_direct_message(&flat, 2, tables[0].len(), e_in, e_out)
}

fn reference_tables(
    s1: &mut Stage1Columns,
    s2: &mut Stage2Columns,
    weights: &[AkitaField],
    bool_lanes: usize,
) -> Result<Vec<Vec<AkitaField>>, MetalError> {
    let (s1_rows, s2_rows) = (s1.rows_mut()?, s2.rows_mut()?);
    let mut az = vec![AkitaField::zero(); 2 * s1_rows.len()];
    let mut bz = vec![AkitaField::zero(); 2 * s1_rows.len()];
    for c in 0..s1_rows.len() {
        let f = eval_outer_forms(&s1_rows[c], &s2_rows[c], weights, bool_lanes);
        (az[2 * c], az[2 * c + 1], bz[2 * c], bz[2 * c + 1]) = (f[0], f[1], f[2], f[3]);
    }
    Ok(vec![az, bz])
}

fn bind_gruen(g: &mut GruenSplitEqPolynomial<AkitaField>, r: AkitaField) -> Result<(), MetalError> {
    g.round_mut().ok_or(MetalError::EmptyInput)?.bind(r);
    Ok(())
}

fn prepare_outer_seq(
    context: &SolinasMetal,
    (s1, s2): (&Stage1Columns, &Stage2Columns),
    weights: &[AkitaField],
    bool_lanes: usize,
    prefix_cycles: usize,
    tau: &[AkitaField],
    poison: bool,
) -> Result<
    (
        ProductSequence,
        GruenSplitEqPolynomial<AkitaField>,
        Vec<AkitaField>,
    ),
    MetalError,
> {
    let gruen = GruenSplitEqPolynomial::new(tau, BindingOrder::LowToHigh);
    let (e_in0, e_out0) = (
        gruen.e_in_current().to_vec(),
        gruen.e_out_current().to_vec(),
    );
    let mut seq = context.prepare_prefaulted_product_sequence_in_place(
        None,
        2 * s1.cycles(),
        2,
        &e_in0,
        &e_out0,
        ProductSequenceConfig::default(),
        |_| Ok::<(), MetalError>(()),
    )??;
    if poison {
        poison_buffer(&seq.buffers.tables_a);
        poison_buffer(&seq.buffers.tables_b);
    }
    let q0 = seq.fill_outer_tables(
        s1,
        s2,
        weights,
        bool_lanes,
        prefix_cycles,
        (&e_in0, &e_out0),
    )?;
    Ok((seq, gruen, q0))
}

fn assert_readbacks_and_prefixes(
    seq: &ProductSequence,
    expected: &[Vec<AkitaField>],
    expect_trimmed: bool,
) -> Result<(), MetalError> {
    let n = seq.current_elements();
    let mut flat = vec![AkitaField::zero(); 2 * n];
    seq.read_current_tables(&mut flat)?;
    assert_eq!(
        (&flat[..n], &flat[n..]),
        (expected[0].as_slice(), expected[1].as_slice())
    );

    let mut factors = vec![vec![AkitaField::zero(); n]; 2];
    seq.read_current_factor_tables(&mut factors)?;
    assert_eq!(factors, expected);

    let prefixes = seq.read_current_factor_prefixes()?;
    for (f, exp) in expected.iter().enumerate() {
        let (ref vals, tail) = prefixes[f];
        if expect_trimmed {
            assert!(vals.len() < n);
        }
        let expanded: Vec<_> = (0..n)
            .map(|i| vals.get(i).copied().unwrap_or(tail[i & 1]))
            .collect();
        assert_eq!(&expanded, exp);
    }
    Ok(())
}

#[test]
fn rv64_outer_fill_bind_readback_prefixes_and_poisoned_buffers() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let (zero, one, neg_one) = (AkitaField::zero(), AkitaField::one(), -AkitaField::one());
    let cases = [
        (
            11usize,
            1373usize,
            false,
            [
                AkitaField::from_u64(0x5151),
                AkitaField::from_u64(0x7777),
                AkitaField::from_u64(0x9191),
                AkitaField::from_u64(0x3333),
            ],
        ),
        (
            12,
            2741,
            false,
            [zero, one, neg_one, AkitaField::from_u64(0x8383)],
        ),
        (
            11,
            2048,
            false,
            [one, zero, AkitaField::from_u64(0x2345), neg_one],
        ),
        (
            11,
            0,
            false,
            [
                AkitaField::from_u64(99),
                AkitaField::from_u64(13),
                one,
                zero,
            ],
        ),
        (11, 1373, true, [neg_one, neg_one, neg_one, neg_one]),
        (11, 1, true, [neg_one, zero, one, neg_one]),
    ];
    for (log_cycles, prefix, extreme, rounds) in cases {
        let cycles = 1usize << log_cycles;
        let weights = rv64_weights(19, extreme);
        let (mut s1, mut s2) = fill_rv64_columns(&context, cycles, prefix, 19, extreme)?;
        let mut cur = reference_tables(&mut s1, &mut s2, &weights, 19)?;
        let tau: Vec<_> = (0..=log_cycles)
            .map(|i| match i % 4 {
                0 => neg_one,
                1 => zero,
                2 => one,
                _ => AkitaField::from_u64(313 + 73 * i as u64),
            })
            .collect();
        let (mut seq, mut gruen, q0) =
            prepare_outer_seq(&context, (&s1, &s2), &weights, 19, prefix, &tau, extreme)?;
        assert_eq!(
            q0,
            eval_msg(&cur, gruen.e_in_current(), gruen.e_out_current())
        );
        assert_eq!(
            matches!(seq.compact_outer, Some(CompactOuterGuard::Unbound(_))),
            prefix > 0
        );
        assert_readbacks_and_prefixes(&seq, &cur, false)?;

        for (step, r) in rounds.into_iter().enumerate() {
            let round = step + 1;
            bind_gruen(&mut gruen, r)?;
            cur = bind_factor_tables(&cur, r);
            assert_eq!(
                seq.bind_and_message(r, gruen.e_in_current(), gruen.e_out_current())?,
                eval_msg(&cur, gruen.e_in_current(), gruen.e_out_current())
            );
            match (round, prefix > 0) {
                (1, true) => assert!(matches!(
                    seq.compact_outer,
                    Some(CompactOuterGuard::BoundOne(_))
                )),
                (2, true) => assert!(matches!(
                    seq.compact_outer,
                    Some(CompactOuterGuard::BoundTwo(_))
                )),
                _ => assert!(seq.compact_outer.is_none()),
            }
            assert_readbacks_and_prefixes(&seq, &cur, round >= 3 && prefix > 0 && prefix < cycles)?;
        }
    }
    Ok(())
}

#[test]
fn rv64_outer_message_materializes_all_compact_states() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let weights = rv64_weights(19, false);
    let (mut s1, mut s2) = fill_rv64_columns(&context, 1 << 11, 1373, 19, false)?;
    let ref_tables = reference_tables(&mut s1, &mut s2, &weights, 19)?;
    let tau: Vec<_> = (0..=11)
        .map(|i| AkitaField::from_u64(41 + 19 * i))
        .collect();
    let challenges = [AkitaField::from_u64(0x1234), AkitaField::from_u64(0x5678)];
    for pre_binds in 0..=2usize {
        let (mut seq, mut gruen, _) =
            prepare_outer_seq(&context, (&s1, &s2), &weights, 19, 1373, &tau, false)?;
        let mut cur = ref_tables.clone();
        for &r in &challenges[..pre_binds] {
            bind_gruen(&mut gruen, r)?;
            let _ = seq.bind_and_message(r, gruen.e_in_current(), gruen.e_out_current())?;
            cur = bind_factor_tables(&cur, r);
        }
        assert!(seq.compact_outer.is_some());
        let q = seq.message(gruen.e_in_current(), gruen.e_out_current())?;
        assert!(seq.compact_outer.is_none());
        assert_eq!(
            q,
            eval_msg(&cur, gruen.e_in_current(), gruen.e_out_current())
        );
    }
    Ok(())
}

#[test]
fn rv64_outer_admission_rejections_and_bool_lane_counts() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let (cycles, prefix) = (1usize << 11, 1373usize);
    let (s1, s2) = fill_rv64_columns(&context, cycles, prefix, 19, false)?;
    let tau: Vec<_> = (0..=11)
        .map(|i| AkitaField::from_u64(59 + 17 * i))
        .collect();

    for (idx, val, add) in [
        (4 * 3 + 2, AkitaField::one(), true),
        (4 + 2, AkitaField::from_u64(5), false),
        (0, AkitaField::from_u64(7), false),
        (
            4 * (STAGE1_WORD_LANES + 5) + 2,
            AkitaField::from_u64(11),
            false,
        ),
        (
            4 * (STAGE1_WORD_LANES + 15),
            AkitaField::from_u64(13),
            false,
        ),
        (
            4 * (STAGE1_WORD_LANES + 17),
            AkitaField::from_u64(17),
            false,
        ),
    ] {
        let mut w = rv64_weights(19, false);
        if add {
            w[idx] += val;
        } else {
            w[idx] = val;
        }
        assert!(matches!(
            prepare_outer_seq(&context, (&s1, &s2), &w, 19, prefix, &tau, false),
            Err(MetalError::InputTooLong(c)) if c == cycles
        ));
    }

    let (small_s1, small_s2) = fill_rv64_columns(&context, 1024, 600, 19, false)?;
    let small_tau: Vec<_> = (0..=10)
        .map(|i| AkitaField::from_u64(37 + 13 * i))
        .collect();
    assert!(matches!(
        prepare_outer_seq(
            &context,
            (&small_s1, &small_s2),
            &rv64_weights(19, false),
            19,
            600,
            &small_tau,
            false
        ),
        Err(MetalError::InputTooLong(1024))
    ));

    for count in [0usize, 13, 35] {
        let weights = rv64_weights(count, false);
        let (mut ls1, mut ls2) = fill_rv64_columns(&context, cycles, prefix, count, true)?;
        let mut cur = reference_tables(&mut ls1, &mut ls2, &weights, count)?;
        let (mut seq, mut gruen, q0) =
            prepare_outer_seq(&context, (&ls1, &ls2), &weights, count, prefix, &tau, false)?;
        assert!(matches!(
            seq.compact_outer,
            Some(CompactOuterGuard::Unbound(_))
        ));
        assert_eq!(
            q0,
            eval_msg(&cur, gruen.e_in_current(), gruen.e_out_current())
        );
        for r in [
            -AkitaField::one(),
            AkitaField::from_u64(0x2345),
            AkitaField::one(),
        ] {
            bind_gruen(&mut gruen, r)?;
            cur = bind_factor_tables(&cur, r);
            assert_eq!(
                seq.bind_and_message(r, gruen.e_in_current(), gruen.e_out_current())?,
                eval_msg(&cur, gruen.e_in_current(), gruen.e_out_current())
            );
        }
    }
    Ok(())
}
