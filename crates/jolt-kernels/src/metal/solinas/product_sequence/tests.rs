use super::*;
use crate::metal::solinas::booleanity::{
    BooleanityRelation, BooleanityRow, BooleanitySelector, BooleanitySequenceConfig,
};
use crate::metal::solinas::fault_injection::FailNextCommitGuard;
use crate::metal::solinas::PendingFill;
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use jolt_field::{One, Ring, Zero};
use jolt_witness::witnesses::FusedInc;
use metal::foreign_types::ForeignType as _;
use metal::Buffer;

const POISON_WORD: u32 = 0xDEAD_BEEF;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_field(&mut self) -> AkitaField {
        let lo = u128::from(self.next_u64());
        let hi = u128::from(self.next_u64() & 0x7fff_ffff_ffff_ffff);
        AkitaField::from_u128((hi << 64) | lo)
    }
}

fn upload_lookup_plane(
    context: &SolinasMetal,
    lookups: &[u128],
) -> Result<ResidentLookupIndexPlane, MetalError> {
    let reps: Vec<_> = lookups
        .iter()
        .map(|&l| InstructionCycleRow::new(l, Some(0), false, 0, None, FusedInc(0)))
        .collect();
    context.upload_instruction_ra_lookups(&ConstantSuffix::new(reps, lookups.len()))
}

pub(super) fn dense_direct_message(
    tables: &[AkitaField],
    factors: usize,
    elements: usize,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
) -> Vec<AkitaField> {
    (0..factors)
        .map(|sample| {
            (0..elements / 2)
                .map(|row| {
                    let prod = (0..factors)
                        .map(|f| {
                            let (lo, hi) = (
                                tables[f * elements + 2 * row],
                                tables[f * elements + 2 * row + 1],
                            );
                            if sample + 1 == factors {
                                hi - lo
                            } else {
                                lo + AkitaField::from_u64((sample + 1) as u64) * (hi - lo)
                            }
                        })
                        .fold(AkitaField::one(), |a, b| a * b);
                    prod * e_in[row % e_in.len()] * e_out[row / e_in.len()]
                })
                .fold(AkitaField::zero(), |a, b| a + b)
        })
        .collect()
}

fn bind_flat(tables: &[AkitaField], elements: usize, r: AkitaField) -> Vec<AkitaField> {
    tables
        .chunks_exact(elements)
        .flat_map(|f| {
            f.as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] + r * (p[1] - p[0]))
        })
        .collect()
}

pub(super) fn bind_factor_tables(
    tables: &[Vec<AkitaField>],
    r: AkitaField,
) -> Vec<Vec<AkitaField>> {
    tables
        .iter()
        .map(|t| {
            t.as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0] + r * (p[1] - p[0]))
                .collect()
        })
        .collect()
}

fn build_gathered_dense(
    lookups: &[u128],
    claims: &[u8],
    tables_fn: &impl Fn(usize) -> AkitaField,
) -> Vec<AkitaField> {
    (0..GATHER_FACTORS)
        .flat_map(|f| {
            (0..lookups.len()).map(move |c| {
                if f == 0 {
                    tables_fn(usize::from(claims[c]))
                } else {
                    let idx = ((lookups[c] >> (16 * (GATHER_FACTORS - 1 - f))) & 0xffff) as usize;
                    tables_fn(256 + (f - 1) * 65_536 + idx)
                }
            })
        })
        .collect()
}

pub(super) fn poison_buffer(buf: &Buffer) {
    let len = buf.length() as usize / size_of::<u32>();
    // SAFETY: buffer is owned exclusively here with no in-flight GPU work.
    unsafe { slice::from_raw_parts_mut(buf.contents().cast::<u32>(), len).fill(POISON_WORD) };
}

fn make_poisoned_prefaulted(
    context: &SolinasMetal,
    factors: usize,
    elems: usize,
    run_fault_pass: bool,
) -> Result<PrefaultedProductTables, MetalError> {
    let oversized = factors * elems * 2;
    let a = context.new_product_sequence_buffer(oversized)?;
    let b = context.new_product_sequence_buffer(oversized / 2)?;
    poison_buffer(&a);
    poison_buffer(&b);
    let fill = if run_fault_pass {
        context.begin_fault_pages_pair_on_fill_queue(&a, a.length(), &b, b.length())?
    } else {
        PendingFill::none()
    };
    Ok(PrefaultedProductTables {
        fill,
        tables_a: a,
        tables_b: b,
        _lease: None,
    })
}

fn prepare_dense_from_slice(
    context: &SolinasMetal,
    prefaulted: Option<PrefaultedProductTables>,
    elements: usize,
    factors: usize,
    e_in: &[AkitaField],
    e_out: &[AkitaField],
    values: &[AkitaField],
) -> Result<ProductSequence, MetalError> {
    context.prepare_prefaulted_product_sequence_in_place(
        prefaulted,
        elements,
        factors,
        e_in,
        e_out,
        ProductSequenceConfig::default(),
        |tables| {
            tables.copy_from_slice(values);
            Ok::<(), MetalError>(())
        },
    )?
}

fn seq_weights(count: usize, seed: usize) -> Vec<AkitaField> {
    (0..count)
        .map(|i| AkitaField::from_u64(((i + 1) * seed + 7) as u64))
        .collect()
}

#[test]
fn product_messages_and_bindings_match_direct_field_evaluation() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    for factors in [5, 9] {
        let mut elements = 1024;
        let mut tables: Vec<_> = (0..factors * elements)
            .map(|i| {
                let v =
                    AkitaField::from_u64((i * if i % 3 == 0 { 7919 } else { 65537 } + 7) as u64);
                if i % 3 == 0 {
                    -v
                } else {
                    v
                }
            })
            .collect();
        let (mut e_in, mut e_out) = (seq_weights(4, 13), seq_weights(elements / 8, 13));
        let mut seq =
            prepare_dense_from_slice(&context, None, elements, factors, &e_in, &e_out, &tables)?;
        let mut msg = seq.message(&e_in, &e_out)?;
        loop {
            assert_eq!(
                msg,
                dense_direct_message(&tables, factors, elements, &e_in, &e_out)
            );
            let mut rb = vec![AkitaField::zero(); tables.len()];
            seq.read_current_tables(&mut rb)?;
            assert_eq!(rb, tables);
            if elements == 8 {
                break;
            }
            let r = -AkitaField::from_u64((elements + 37) as u64);
            tables = bind_flat(&tables, elements, r);
            elements /= 2;
            (e_in, e_out) = (seq_weights(2, 13), seq_weights(elements / 4, 13));
            msg = seq.bind_and_message(r, &e_in, &e_out)?;
        }
    }
    Ok(())
}

#[test]
fn make_resident_and_prefaulted_fill_reject_failed_command() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let elements = 1024;
    let (e_in, e_out) = (
        vec![AkitaField::from_u64(3); 16],
        vec![AkitaField::from_u64(5); 32],
    );
    {
        let fail = FailNextCommitGuard::fail_at(&context, 1);
        let prefaulted = context.prefault_product_tables(2, elements)?;
        assert!(matches!(
            prefaulted.into_buffers(),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
    }
    let seq = context.prepare_prefaulted_product_sequence_in_place(
        None,
        elements,
        2,
        &e_in,
        &e_out,
        ProductSequenceConfig::default(),
        |_| Ok::<(), MetalError>(()),
    )??;
    for step in [1usize, 2] {
        let fail = FailNextCommitGuard::fail_at(&context, step);
        assert!(matches!(
            seq.make_resident(),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
    }
    Ok(())
}

#[test]
fn gathered_9_factor_suffix_simd_zero_and_coop_transitions_match_oracle() -> Result<(), MetalError>
{
    let context = SolinasMetal::for_akita()?;
    let minus_one = -AkitaField::one();
    let tables_fn = |i: usize| {
        if i.is_multiple_of(5) {
            -AkitaField::from_u64((i * 31 + 19) as u64)
        } else {
            AkitaField::from_u64((i * 97 + 13) as u64)
        }
    };

    let (cycles, tail_claim, tail_lookup) = (
        256usize,
        17u8,
        0x0000_0000_0000_0000_0001_0002_0003_0004u128,
    );
    for prefix_len in [0usize, 13, 147, cycles] {
        let mut lookups = vec![tail_lookup; cycles];
        let mut claims = vec![tail_claim; cycles];
        for i in 0..prefix_len {
            lookups[i] = ((i as u128) * 0x1000_1000_0001_0001) ^ ((i as u128) << 64);
            claims[i] = ((i * 7 + 3) & 0xff) as u8;
        }
        let plane = upload_lookup_plane(&context, &lookups)?;
        let (e_in0, e_out0) = (seq_weights(8, 11), seq_weights(cycles / 16, 17));
        let sfx = (prefix_len < cycles).then_some((prefix_len, tail_claim, tail_lookup));
        let build = |pf, s| {
            context.prepare_gathered_product_sequence(
                pf,
                GatheredProductInput {
                    plane: &plane,
                    claim_bytes: context.upload_gather_claim_bytes(cycles, |c| claims[c])?,
                    e_in: &e_in0,
                    e_out: &e_out0,
                    constant_suffix: s,
                },
                tables_fn,
                ProductSequenceConfig::default(),
            )
        };
        let mut full = build(None, None)?;
        let mut variants = [
            build(None, sfx)?,
            build(
                Some(make_poisoned_prefaulted(
                    &context,
                    GATHER_FACTORS,
                    cycles / 2,
                    true,
                )?),
                sfx,
            )?,
            build(
                Some(make_poisoned_prefaulted(
                    &context,
                    GATHER_FACTORS,
                    cycles / 2,
                    false,
                )?),
                sfx,
            )?,
        ];
        let m0 = full.message(&e_in0, &e_out0)?;
        for seq in &mut variants {
            assert_eq!(seq.message(&e_in0, &e_out0)?, m0);
        }
        for seq in std::iter::once(&full).chain(&variants) {
            assert!(matches!(
                seq.read_current_factor_tables(&mut vec![
                    vec![AkitaField::zero(); cycles];
                    GATHER_FACTORS
                ]),
                Err(MetalError::InvalidProductSequenceTableLength { .. })
            ));
        }
        let mut elems = cycles;
        for round in 0..5 {
            let r = -AkitaField::from_u64((round * 101 + 43) as u64);
            elems /= 2;
            let e_in_len = (elems / 2).clamp(1, 4);
            let (e_in, e_out) = (
                seq_weights(e_in_len, 23 + round),
                seq_weights((elems / 2) / e_in_len, 29 + round),
            );
            let m_full = full.bind_and_message(r, &e_in, &e_out)?;
            let mut t_full = vec![AkitaField::zero(); GATHER_FACTORS * elems];
            full.read_current_tables(&mut t_full)?;
            for seq in &mut variants {
                assert_eq!(seq.bind_and_message(r, &e_in, &e_out)?, m_full);
                let mut t_got = vec![AkitaField::zero(); GATHER_FACTORS * elems];
                seq.read_current_tables(&mut t_got)?;
                assert_eq!(t_got, t_full);
            }
        }
    }

    let cycles = 4096usize;
    let extreme_fn = |i: usize| match i % 7 {
        0 => AkitaField::zero(),
        1 => AkitaField::one(),
        2 => minus_one,
        3 => minus_one - AkitaField::one(),
        4 => AkitaField::from_u64(u64::MAX),
        5 => -AkitaField::from_u64(u64::MAX),
        _ => AkitaField::from_u64(((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1),
    };
    let ext_w = |n: usize, seed: u64| -> Vec<_> {
        (0..n)
            .map(|i| match () {
                () if i % 11 == 0 => minus_one,
                () if i % 13 == 0 => AkitaField::zero(),
                () => AkitaField::from_u64((i as u64).wrapping_mul(seed).wrapping_add(7)),
            })
            .collect()
    };
    let mut lookups = vec![0u128; cycles];
    let mut claims = vec![0u8; cycles];
    for pair in 0..(cycles / 2) {
        let lo0 = (pair as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
        // First 1024 pairs have hi == 0 to trigger `simd_all((lk.y | lk.w) == 0ul)`.
        let hi0 = if pair < 1024 || pair % 3 == 0 {
            0
        } else {
            (pair as u64).wrapping_mul(0x1000_0001_0001) ^ 0x00ff_8001_ffff_0001
        };
        let (l0, c0) = (
            u128::from(lo0) | (u128::from(hi0) << 64),
            ((pair * 19 + 3) & 0xff) as u8,
        );
        lookups[2 * pair] = l0;
        claims[2 * pair] = c0;
        (lookups[2 * pair + 1], claims[2 * pair + 1]) = match pair % 4 {
            0 => (l0, c0),
            1 => (
                u128::from(lo0 ^ 0x0001_0002_0003_0004) | (u128::from(hi0) << 64),
                c0,
            ),
            _ => {
                let lo1 = lo0.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfedc_ba98_7654_3210;
                let hi1 = if pair < 1024 {
                    0
                } else {
                    hi0 ^ 0xffff_0001_0002_0003
                };
                (
                    u128::from(lo1) | (u128::from(hi1) << 64),
                    c0.wrapping_add(17),
                )
            }
        };
    }
    let dense_initial = build_gathered_dense(&lookups, &claims, &extreme_fn);
    let plane = upload_lookup_plane(&context, &lookups)?;
    let sched = [
        (ext_w(512, 11), ext_w(4, 17)),
        (ext_w(256, 23), ext_w(4, 29)),
        (ext_w(128, 37), ext_w(4, 41)),
        (ext_w(64, 53), ext_w(4, 59)),
    ];
    let expected_m0 = dense_direct_message(
        &dense_initial,
        GATHER_FACTORS,
        cycles,
        &sched[0].0,
        &sched[0].1,
    );
    let config = ProductSequenceConfig {
        message_threads_per_threadgroup: Some(256),
        transition_threads_per_threadgroup: Some(256),
    };
    for challenges in [
        [AkitaField::zero(), AkitaField::one(), minus_one],
        [
            minus_one,
            AkitaField::from_u64(0xdead_beef_cafe_babe),
            -AkitaField::from_u64(43),
        ],
    ] {
        let mut seq = context.prepare_gathered_product_sequence(
            None,
            GatheredProductInput {
                plane: &plane,
                claim_bytes: context.upload_gather_claim_bytes(cycles, |c| claims[c])?,
                e_in: &sched[0].0,
                e_out: &sched[0].1,
                constant_suffix: None,
            },
            extreme_fn,
            config,
        )?;
        assert_eq!(seq.message(&sched[0].0, &sched[0].1)?, expected_m0);
        let (mut dense, mut elems) = (dense_initial.clone(), cycles);
        for (round, &r) in challenges.iter().enumerate() {
            dense = bind_flat(&dense, elems, r);
            elems /= 2;
            let (ref e_in, ref e_out) = sched[round + 1];
            assert_eq!(
                seq.bind_and_message(r, e_in, e_out)?,
                dense_direct_message(&dense, GATHER_FACTORS, elems, e_in, e_out)
            );
        }
        let mut rb = vec![AkitaField::zero(); dense.len()];
        seq.read_current_tables(&mut rb)?;
        assert_eq!(rb, dense);
    }
    Ok(())
}

#[test]
fn fused_gathered_hybrid_rejects_unsupported_limits_and_short_tables() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let (zero, one) = (AkitaField::zero(), AkitaField::one());

    let lim = |ew, max_tg| PipelineLimits {
        thread_execution_width: ew,
        max_total_threads_per_threadgroup: max_tg,
        static_threadgroup_memory_length: 0,
    };
    assert!(matches!(
        validate_compact_bind_limits(FUSED_GATHER_HYBRID_R2_PIPELINE, lim(16, 1024), 256),
        Err(MetalError::UnsupportedProductSequenceExecutionWidth {
            expected: 32,
            got: 16,
            ..
        })
    ));
    for (max_tg, req) in [(128, 256), (64, 48)] {
        assert!(matches!(
            validate_compact_bind_limits(FUSED_GATHER_HYBRID_R2_PIPELINE, lim(32, max_tg), req),
            Err(MetalError::InvalidThreadgroupWidth { requested, maximum, .. })
                if requested == req && maximum == max_tg
        ));
    }
    assert_eq!(
        validate_compact_bind_limits(FUSED_GATHER_HYBRID_R2_PIPELINE, lim(32, 1024), 256)?,
        256
    );

    let eq_small = vec![(vec![one; 2], vec![one; 2])];
    assert!(matches!(
        context.prepare_fused_gathered_product_sequence(
            None,
            4,
            3,
            4,
            context.fill_fused_columns(4, |_| (0, 0))?,
            &FusedEqTerms {
                low_bits: 1,
                first: &eq_small,
                first_excess: zero,
                second: &eq_small
            },
            &[one; 3 << 4],
            &[one; 2],
            &[one; 1],
            ProductSequenceConfig::default(),
        ),
        Err(MetalError::InvalidProductSequenceTableLength { minimum: 8, got: 4 })
    ));
    Ok(())
}

#[test]
fn product_tables_pool_reuses_dirty_buffers_across_spare_handoff_and_checkout(
) -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let pool = ProductTablesPool::default();
    let config = ProductSequenceConfig::default();
    let (elements_s5, e_in_s5, e_out_s5) = (
        1024usize,
        vec![AkitaField::from_u64(3); 16],
        vec![AkitaField::from_u64(5); 32],
    );
    let prefaulted_s5 = context.prefault_pooled_product_tables(&pool, 9, elements_s5)?;
    let (orig_a, orig_b) = (
        prefaulted_s5.tables_a.contents() as usize,
        prefaulted_s5.tables_b.contents() as usize,
    );
    assert!(!pool.is_populated());

    let mut seq_s5 = prepare_dense_from_slice(
        &context,
        Some(prefaulted_s5),
        elements_s5,
        9,
        &e_in_s5,
        &e_out_s5,
        &(0..9 * elements_s5)
            .map(|i| AkitaField::from_u64((i * 17 + 9) as u64))
            .collect::<Vec<_>>(),
    )?;
    assert!(seq_s5.is_leased());
    let _ = seq_s5.bind_and_message(
        AkitaField::from_u64(7),
        &[AkitaField::from_u64(11); 8],
        &vec![AkitaField::from_u64(13); 32],
    )?;
    let spare = seq_s5.into_spare_tables().ok_or(MetalError::EmptyInput)?;
    assert!(!pool.is_populated());

    let pf_s6 = spare
        .for_tables(5, elements_s5)
        .ok_or(MetalError::EmptyInput)?;
    assert_eq!(
        (
            pf_s6.tables_a.contents() as usize,
            pf_s6.tables_b.contents() as usize
        ),
        (orig_a, orig_b)
    );
    let seq_s6 = prepare_dense_from_slice(
        &context,
        Some(pf_s6),
        elements_s5,
        5,
        &e_in_s5,
        &e_out_s5,
        &(0..5 * elements_s5)
            .map(|i| -AkitaField::from_u64((i * 23 + 3) as u64))
            .collect::<Vec<_>>(),
    )?;
    assert!(!pool.is_populated());
    drop(seq_s6);
    assert!(pool.is_populated());

    let (elements_s1, e_in_s1, e_out_s1) = (
        2 * elements_s5,
        vec![AkitaField::from_u64(19); 16],
        vec![AkitaField::from_u64(29); 64],
    );
    let values_s1: Vec<_> = (0..2 * elements_s1)
        .map(|i| AkitaField::from_u64((i * 41 + 5) as u64))
        .collect();
    let pf_s1 = context.checkout_or_prefault_product_tables(&pool, 2, elements_s1)?;
    assert_eq!(
        (
            pf_s1.tables_a.contents() as usize,
            pf_s1.tables_b.contents() as usize
        ),
        (orig_a, orig_b)
    );
    let mut pooled = prepare_dense_from_slice(
        &context,
        Some(pf_s1),
        elements_s1,
        2,
        &e_in_s1,
        &e_out_s1,
        &values_s1,
    )?;
    let mut fresh = prepare_dense_from_slice(
        &context,
        None,
        elements_s1,
        2,
        &e_in_s1,
        &e_out_s1,
        &values_s1,
    )?;
    assert_eq!(
        pooled.message(&e_in_s1, &e_out_s1)?,
        fresh.message(&e_in_s1, &e_out_s1)?
    );
    let (r, ei_n, eo_n) = (
        AkitaField::from_u64(31),
        vec![AkitaField::from_u64(37); 8],
        vec![AkitaField::from_u64(43); 64],
    );
    assert_eq!(
        pooled.bind_and_message(r, &ei_n, &eo_n)?,
        fresh.bind_and_message(r, &ei_n, &eo_n)?
    );
    drop(pooled);
    assert!(pool.is_populated());

    {
        let fail = FailNextCommitGuard::fail_at(&context, 1);
        let pf = context.checkout_or_prefault_product_tables(&pool, 2, elements_s1)?;
        assert!(matches!(
            context.prepare_prefaulted_product_sequence_in_place(
                Some(pf),
                elements_s1,
                2,
                &e_in_s1,
                &e_out_s1,
                config,
                |_| Ok::<(), MetalError>(()),
            ),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
    }
    assert!(pool.is_populated());
    Ok(())
}

#[test]
fn prefault_pages_and_booleanity_adopt_poisoned_tables_match_reference() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;

    let elements = 2048usize;
    let prefaulted = context.prefault_product_tables(2, elements)?;
    assert!(prefaulted.fill.is_some());
    let (tables_a, tables_b) = prefaulted.into_buffers()?;
    assert_eq!(
        (tables_a.length(), tables_b.length()),
        ((2 * elements * 16) as u64, (elements * 16) as u64)
    );
    poison_buffer(&tables_a);
    poison_buffer(&tables_b);
    let mut fault = context.begin_fault_pages_pair_on_fill_queue(
        &tables_a,
        tables_a.length(),
        &tables_b,
        tables_b.length(),
    )?;
    fault.wait_and_validate()?;
    for buf in [&tables_a, &tables_b] {
        // SAFETY: `wait_and_validate` finished the fault pass; no GPU work is in flight.
        let words = unsafe {
            slice::from_raw_parts(buf.contents().cast::<u32>(), buf.length() as usize / 4)
        };
        for (i, &w) in words.iter().enumerate() {
            assert_eq!(w, if i % 4096 == 0 { 0 } else { POISON_WORD });
        }
    }

    let (rows, first_constant_row) = (4096usize, 2561usize);
    let selectors: Vec<_> = (0..32)
        .map(|i| BooleanitySelector::Lookup {
            shift: (124 - 4 * i) as u32,
        })
        .chain((0..3).map(|i| BooleanitySelector::Bytecode {
            shift: ((2 - i) * 4) as u32,
        }))
        .chain((0..5).map(|i| BooleanitySelector::Ram {
            shift: ((4 - i) * 4) as u32,
        }))
        .collect();
    let polys = selectors.len();
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let tail_row = BooleanityRow::new(0x1823_4567_89ab_cdef, Some(0x345), None, 0)?;
    let raw_rows: Vec<_> = (0..rows)
        .map(|i| {
            if i < first_constant_row {
                let lookup = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
                BooleanityRow::new(
                    lookup,
                    (i % 3 != 0).then(|| rng.next_u64() & 0xfff),
                    (i % 4 != 0).then(|| rng.next_u64() & 0xfffff),
                    0,
                )
            } else {
                Ok(tail_row)
            }
        })
        .collect::<Result<_, _>>()?;
    let base_tables: Vec<_> = (0..polys * 16)
        .map(|i| {
            let v = AkitaField::from_u64(rng.next_u64().wrapping_add(1));
            if i % 2 == 0 {
                -v
            } else {
                v
            }
        })
        .collect();
    let rho: Vec<_> = (0..polys)
        .map(|i| AkitaField::from_u64((i as u64) * 13 + 7))
        .collect();
    let tail_values: Vec<_> = selectors
        .iter()
        .enumerate()
        .map(|(p, sel)| match *sel {
            BooleanitySelector::Lookup { shift } => {
                base_tables[p * 16 + (((0x1823_4567_89ab_cdefu128 >> shift) & 0xf) as usize)]
            }
            BooleanitySelector::Bytecode { shift } => {
                base_tables[p * 16 + ((0x345 >> shift) & 0xf)]
            }
            BooleanitySelector::Ram { .. } => AkitaField::zero(),
        })
        .collect();
    let constant_lane: AkitaField = tail_values
        .iter()
        .zip(&rho)
        .map(|(&t, &r)| t * (t - r))
        .sum();
    let config = BooleanitySequenceConfig::default();
    let build = |adopted: Option<PrefaultedProductTables>| -> Result<_, MetalError> {
        let resident = context.prepare_booleanity_rows(&raw_rows)?;
        let mut seq = context.prepare_booleanity_sequence_with_rows(
            resident,
            BooleanityRelation {
                selectors: &selectors,
                base_tables: &base_tables,
                rho: &rho,
                k: 16,
            },
            32,
            64,
            config,
        )?;
        seq.set_constant_suffix(first_constant_row, constant_lane, &tail_values);
        if let Some(storage) = adopted {
            seq.adopt_dense_storage(storage);
        }
        Ok(seq)
    };
    let mut reference = build(None)?;
    let dense_elements = rows / config.materialize_width;
    let mut variants = [
        build(Some(make_poisoned_prefaulted(
            &context,
            polys,
            dense_elements,
            true,
        )?))?,
        build(Some(make_poisoned_prefaulted(
            &context,
            polys,
            dense_elements,
            false,
        )?))?,
    ];
    let challenges = [
        AkitaField::zero(),
        AkitaField::one(),
        -AkitaField::from_u64(0xdead_beef),
        AkitaField::from_u64(17),
        AkitaField::one(),
    ];
    for (round, &(ei_n, eo_n)) in [
        (32usize, 64usize),
        (32, 32),
        (32, 16),
        (32, 8),
        (32, 4),
        (16, 4),
    ]
    .iter()
    .enumerate()
    {
        let (e_in, e_out) = (seq_weights(ei_n, round + 1), seq_weights(eo_n, round + 3));
        let m_ref = if round == 0 {
            reference.message(&e_in, &e_out)?
        } else {
            reference.bind_and_message(challenges[round - 1], &e_in, &e_out)?
        };
        assert_eq!(reference.is_dense(), round >= 4);
        let t_ref = if reference.is_dense() {
            let mut t = vec![AkitaField::zero(); polys * reference.current_elements()];
            reference.read_current_tables(&mut t)?;
            Some(t)
        } else {
            None
        };
        for poisoned in &mut variants {
            let m_got = if round == 0 {
                poisoned.message(&e_in, &e_out)?
            } else {
                poisoned.bind_and_message(challenges[round - 1], &e_in, &e_out)?
            };
            assert_eq!(m_got, m_ref);
            if let Some(exp) = &t_ref {
                let mut got = vec![AkitaField::zero(); polys * poisoned.current_elements()];
                poisoned.read_current_tables(&mut got)?;
                assert_eq!(got.as_slice(), exp.as_slice());
            }
        }
    }
    Ok(())
}

#[test]
fn fill_fused_columns_with_suffix_matches_full_fill_with_nonzero_suffix() -> Result<(), MetalError>
{
    let context = SolinasMetal::for_akita()?;
    let (cycles, prefix_len, suffix) = (
        1usize << 12,
        137usize,
        (0x8000_002bu32, 0x1234_5678_9abc_def0u64),
    );
    let row_fn = |c: usize| {
        if c < prefix_len {
            ((c as u32) | (((c & 1) as u32) << 31), (c as u64) * 17 + 1)
        } else {
            suffix
        }
    };
    let exp = context.fill_fused_columns(cycles, row_fn)?;
    let act = context.fill_fused_columns_with_suffix(cycles, prefix_len, suffix, row_fn)?;
    // SAFETY: both `FusedColumns` own `cycles` shared elements and are idle.
    unsafe {
        assert_eq!(
            slice::from_raw_parts(act.packed.contents().cast::<u32>(), cycles),
            slice::from_raw_parts(exp.packed.contents().cast::<u32>(), cycles)
        );
        assert_eq!(
            slice::from_raw_parts(act.magnitudes.contents().cast::<u64>(), cycles),
            slice::from_raw_parts(exp.magnitudes.contents().cast::<u64>(), cycles)
        );
    }
    Ok(())
}

#[test]
fn gather_claim_bytes_and_lookup_plane_leases_held_until_gather_drops() -> Result<(), MetalError> {
    let context = SolinasMetal::for_akita()?;
    let cycles = 64usize;
    let reps: Vec<_> = (0..cycles)
        .map(|i| {
            InstructionCycleRow::new(
                ((i as u128) * 0x10001) ^ 0x55aa_1234,
                Some(i % 4),
                i.is_multiple_of(2),
                i & 0xff,
                None,
                FusedInc(i as i128),
            )
        })
        .collect();
    let plane = context.upload_instruction_ra_lookups(&ConstantSuffix::new(reps, cycles))?;
    let claim_bytes =
        context.upload_gather_claim_bytes(cycles, |c| (c as u8).wrapping_mul(3).wrapping_add(1))?;
    let claim_ptr = claim_bytes.buffer.as_ptr() as usize;
    let (e_in, e_out) = (seq_weights(4, 1), seq_weights(8, 2));
    let mut seq = context.prepare_gathered_product_sequence(
        None,
        GatheredProductInput {
            plane: &plane,
            claim_bytes,
            e_in: &e_in,
            e_out: &e_out,
            constant_suffix: None,
        },
        |i| AkitaField::from_u64((i as u64 % 97) + 1),
        ProductSequenceConfig::default(),
    )?;
    drop(plane);
    assert_eq!(context.lookup_plane_pool.cached_lengths(), [None, None]);
    assert_eq!(context.gather_claim_bytes_pool.cached_lengths(), [None]);

    let _ = seq.message(&e_in, &e_out)?;
    let _ = seq.bind_and_message(AkitaField::from_u64(7), &e_in, &seq_weights(4, 3))?;
    assert_eq!(
        context.lookup_plane_pool.cached_lengths(),
        [
            Some((cycles * size_of::<[u64; 2]>()) as u64),
            Some((cycles * size_of::<u32>()) as u64)
        ]
    );
    assert_eq!(
        context.gather_claim_bytes_pool.cached_lengths(),
        [Some(cycles as u64)]
    );

    let small = context.upload_gather_claim_bytes(32, |c| (c as u8).wrapping_add(0x40))?;
    assert_eq!(small.buffer.as_ptr() as usize, claim_ptr);
    // SAFETY: `small.buffer` holds 32 initialized bytes.
    let bytes = unsafe { slice::from_raw_parts(small.buffer.contents().cast::<u8>(), 32) };
    assert!(bytes
        .iter()
        .enumerate()
        .all(|(c, &b)| b == (c as u8).wrapping_add(0x40)));
    drop(small);
    assert_eq!(
        context.gather_claim_bytes_pool.cached_lengths(),
        [Some(cycles as u64)]
    );
    Ok(())
}
