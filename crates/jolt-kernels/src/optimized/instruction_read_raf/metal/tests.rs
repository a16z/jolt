#![expect(clippy::unwrap_used, reason = "exact reference comparison")]

use std::num::NonZeroUsize;

use jolt_field::Ring;

use jolt_claims::protocols::jolt::relations::instruction::InstructionReadRafInputClaims;
use jolt_witness::witnesses::{InstructionRafFlag, LookupIndex, TableIndex};

use super::super::tests::{challenge, fixture_rows, input_claim, pack};
use super::*;
use crate::reference::instruction_read_raf::InstructionReadRafKernel;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CheckedAddressScan {
    host: HostAddressScan<AkitaField>,
    device: address::DeviceAddressScan,
}

#[test]
fn address_histogram_accumulator_full_job_matches_field_sum() {
    let gpu = MetalInstructionReadRaf::new().unwrap();
    for (count, repeated) in [(0usize, true), (65535, true), (65536, true), (65536, false)] {
        let input: Vec<_> = (0..count.max(1))
            .map(|i| {
                if repeated {
                    -AkitaField::from_u64(1)
                } else {
                    AkitaField::from_u128(
                        (i as u128).wrapping_mul(0xda71_c350_286e_b49f_8721_1a05_98bf_a37d),
                    )
                }
            })
            .collect();
        let expected = input[..count]
            .iter()
            .fold(AkitaField::zero(), |sum, value| sum + *value);
        let input = DeviceBuffer::from_slice(&gpu.0.device, &input).unwrap();
        let mut output =
            DeviceBuffer::from_slice(&gpu.0.device, &[AkitaField::from_u64(97)]).unwrap();
        let count_u32 = count as u32;
        let mut batch = Batch::new(&gpu.0.device).unwrap();
        let pipeline = gpu
            .0
            .library
            .pipeline(&host_name::<AkitaField>("address_accumulator_oracle"))
            .unwrap();
        // SAFETY: one 256-thread group initializes all accumulator words and
        // writes the one output. The admitted count is at most 65,536 entries.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&input),
                        Binding::buffer(&output),
                        Binding::value(&count_u32),
                    ],
                    Grid::linear(256, 256),
                )
                .unwrap();
        }
        let _ = batch.commit_and_wait().unwrap();
        assert_eq!(
            output.read().unwrap(),
            &[expected],
            "count={count}, repeated={repeated}"
        );
    }
}

impl AddressPhaseScanner<AkitaField> for CheckedAddressScan {
    fn scan(
        &mut self,
        request: &PhaseScan<'_, AkitaField>,
    ) -> Result<PhaseSums<AkitaField>, SumcheckError<AkitaField>> {
        let expected = self.host.scan(request)?;
        let actual = self.device.scan(request)?;
        let lanes = |r: RafSums<AkitaField>| {
            [
                r.shift_half,
                r.left,
                r.right,
                r.shift_full,
                r.identity,
                r.upper_all_ones,
            ]
        };
        // Compare every bin before relation folding, so accidentally sharing
        // different classes cannot hide behind a final polynomial equality.
        assert_eq!(actual.suffixes, expected.suffixes);
        let actual_raf = lanes(actual.raf);
        assert_eq!(actual_raf, lanes(expected.raf));
        let [shift_half, left, right, shift_full, identity, upper_all_ones] = actual_raf;
        Ok(PhaseSums {
            raf: RafSums {
                shift_half,
                left,
                right,
                shift_full,
                identity,
                upper_all_ones,
            },
            suffixes: actual.suffixes,
        })
    }
}

#[test]
fn compact_read_raf_matches_reference_through_device_handoff() {
    let gpu = MetalInstructionReadRaf::new().unwrap();
    address::check_suffixes(&gpu.0).unwrap();
    // Five factors covers virtual32 as branch-local pairs of 16-bit tables.
    // Nine factors covers the cached constant products; seventeen factors
    // reaches width four on a small domain with the production lazy policy.
    // Its aligned prefix puts the constant-suffix weight in a tail-only block.
    for (log_t, virtuals, prefix, zero_tail) in [
        (10, 4, 1001, false),
        (10, 8, 1001, true),
        (16, 16, 40 * SCAN_BLOCK, false),
    ] {
        let dimensions = InstructionReadRafDimensions::new(
            log_t,
            2 * RISCV_XLEN,
            NonZeroUsize::new(virtuals).unwrap(),
        );
        let mut witness = fixture_rows(log_t, 947);
        for (index, row) in witness[..prefix].iter_mut().enumerate() {
            if index.is_multiple_of(3) {
                row.lookup_index = LookupIndex((1u128 << 32) | (index % 5) as u128);
                row.table_index = TableIndex(Some(RangePrefixSums::<AkitaField>::table().index()));
                row.raf_flag = InstructionRafFlag(true);
            }
        }
        // Distinct keys survive coalescing but share the first address byte.
        // The class-ordered record stream contains a complete SIMD group even
        // when this run begins at an unaligned record offset.
        for (index, row) in witness[64..128].iter_mut().enumerate() {
            row.lookup_index = LookupIndex((0x53u128 << 120) | (index as u128 + 1));
            row.table_index = TableIndex(Some(
                LookupTableKind::<RISCV_XLEN>::And(Default::default()).index(),
            ));
            row.raf_flag = InstructionRafFlag(false);
        }
        let mut tail = witness[0];
        if zero_tail {
            tail.lookup_index = LookupIndex(0);
            tail.table_index = TableIndex(None);
            tail.raf_flag = InstructionRafFlag(false);
        }
        witness[prefix..].fill(tail);
        let gamma = AkitaField::from_u64(if zero_tail { 0 } else { 37 });
        let mut point: Vec<_> = (0..log_t).map(challenge::<AkitaField>).collect();
        point[log_t - if virtuals == 8 { 2 } else { 3 }] = AkitaField::from_u64(1);
        // The first no-bind GPU message must evaluate exceptional q(0).
        point[log_t - 1] = AkitaField::from_u64(1);
        let mut reference =
            InstructionReadRafKernel::new(dimensions, &point, witness.clone(), gamma).unwrap();
        let source = Arc::new(ConstantSuffix::from(pack(&witness)));
        let mut session = ProofSession::default();
        let owner = ResidentInstructionRows::shared(&mut session, &source).unwrap();
        let weak = Arc::downgrade(&owner);
        // Build the prelude ahead of the kernel, as an earlier stage would,
        // and require the kernel to adopt it rather than build its own.
        let prelude = ScanPrelude::build(&point, Arc::clone(&source), |input| {
            let host = build_projected_scan(&gpu.0, &owner, input)?;
            let device = address::DeviceAddressScan::try_new(Arc::clone(&gpu.0), &owner, &host, 0)
                .map_err(compute_error)?
                .unwrap();
            Ok(Box::new(CheckedAddressScan { host, device }))
        })
        .unwrap();
        let cpu = OptimizedInstructionReadRafKernel::new_with_prelude(
            dimensions,
            &point,
            Arc::clone(&source),
            gamma,
            Some(prelude),
            |_| {
                Err(KernelError::InvariantViolation {
                    reason: "the kernel must adopt a prelude built for its point and rows",
                })
            },
        )
        .unwrap();
        let mut kernel = Box::new(MetalReadRafKernel {
            cpu,
            rows: Some(owner),
            device: None,
            gpu: Arc::clone(&gpu.0),
        });
        let mut claim = input_claim(&witness, &point, gamma);
        let rounds = reference.num_rounds();
        let mut saw_device = false;
        let mut saw_dense_bind = false;
        let mut lazy_widths = Vec::new();
        let draw = |round| {
            if zero_tail && round == 0 {
                AkitaField::from_u64(1)
            } else {
                challenge::<AkitaField>(round)
            }
        };
        for round in 0..rounds {
            let bind = round.checked_sub(1).map(draw);
            let expected = reference.prove_round(bind, round, claim).unwrap();
            let was_resident = kernel
                .device
                .as_ref()
                .is_some_and(|state| state.prefixes[0].max(state.prefixes[1]) > CPU_TAIL_ROWS);
            let actual = kernel.round_with_cutoff(bind, round, claim, 0).unwrap();
            if round == kernel.cpu.address_bits() {
                assert!(kernel.device.is_none());
                assert!(kernel.lazy_geometry().is_some());
                let cycle = kernel.cpu.cycle.as_ref().unwrap();
                assert!(matches!(&cycle.ra, LazyFoldedRa::Lazy { width: 1, .. }));
                assert!(cycle.gruen.round().unwrap().linear_evals().0.is_zero());
                assert!(!cycle.gruen.current_scalar().is_zero());
            }
            assert_eq!(
                actual.coefficients(),
                expected.coefficients(),
                "virtuals={virtuals}, round={round}"
            );
            if let Some(device) = &kernel.device {
                assert_eq!(device.tails.len(), virtuals + 1);
            }
            saw_device |= kernel.device.is_some();
            saw_dense_bind |= was_resident;
            if let Some(CycleState {
                ra: LazyFoldedRa::Lazy { width, .. },
                ..
            }) = &kernel.cpu.cycle
            {
                lazy_widths.push(*width);
            }
            claim = expected.evaluate(draw(round));
        }
        assert!(saw_device);
        if virtuals == 16 {
            assert!(saw_dense_bind);
            assert!(lazy_widths.contains(&2) && lazy_widths.contains(&4));
        }
        let final_bind = draw(rounds - 1);
        reference.finish_rounds(final_bind).unwrap();
        kernel.finish_rounds(final_bind).unwrap();
        let inputs = InstructionReadRafInputClaims {
            lookup_output: AkitaField::zero(),
            left_lookup_operand: AkitaField::zero(),
            right_lookup_operand: AkitaField::zero(),
        };
        let expected = reference.output_claims(&inputs).unwrap();
        let actual = kernel.output_claims(&inputs).unwrap();
        assert_eq!(actual.instruction_ra, expected.instruction_ra);
        assert_eq!(actual.lookup_table_flags, expected.lookup_table_flags);
        assert_eq!(actual.instruction_raf_flag, expected.instruction_raf_flag);
        kernel.park_residue(&mut session);
        assert!(
            weak.upgrade().is_some(),
            "next stage retains the uploaded selectors"
        );
        let consumer = ResidentInstructionRows::shared(&mut session, &source).unwrap();
        let second = ResidentInstructionRows::shared(&mut session, &source).unwrap();
        assert!(Arc::ptr_eq(&consumer, &second));
        drop(consumer);
        drop(second);
        assert!(
            weak.upgrade().is_none(),
            "the session returns to a weak carry"
        );
    }
}
