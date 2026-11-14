#![expect(clippy::unwrap_used, reason = "tests assert exact field arithmetic")]

use jolt_claims::protocols::jolt::relations::ram::RamRaVirtualizationInputClaims;
use jolt_field::Ring;
use jolt_poly::Polynomial;

use super::*;

#[test]
fn lazy_ram_rounds_match_dense_multilinears_through_cpu_handoff() {
    let gpu = MetalRamRa::new().unwrap();
    let log_t = 12;
    let cycles = 1usize << log_t;
    for (columns, prefix, exceptional, sparse) in [
        (2, 4093, false, true),
        (5, 4093, true, false),
        (5, 4096, false, false),
        (8, 33, true, true),
        (5, 0, false, false),
    ] {
        let address_point: Vec<_> = (0..columns * 4)
            .map(|i| AkitaField::from_u64(300 + 13 * i as u64))
            .collect();
        let mut cycle_point: Vec<_> = (0..log_t)
            .map(|i| AkitaField::from_u64(7000 + 29 * i as u64))
            .collect();
        if exceptional {
            cycle_point[log_t - 2] = AkitaField::from_u64(1);
        }
        let mask = if columns == 8 {
            u32::MAX
        } else {
            (1u32 << (4 * columns)) - 1
        };
        let addresses: Vec<_> = (0..cycles)
            .map(|row| {
                if prefix == cycles && row + 1 == cycles {
                    0x0001_2345 & mask
                } else if row >= prefix || (sparse && row % 4 != 3) || (!sparse && row % 7 == 0) {
                    NO_ACCESS
                } else {
                    ((row as u32).wrapping_mul(2_654_435_761) ^ (row as u32 >> 4)) & mask
                }
            })
            .collect();
        let chunks = committed_address_chunks(&address_point, 4);
        let tables: Vec<_> = chunks.iter().map(|point| eq_table(point)).collect();
        // The oracle materializes each point-mass polynomial over the full
        // logical domain and binds it directly, independently of lazy tables.
        let mut dense: Vec<_> = tables
            .iter()
            .enumerate()
            .map(|(column, table)| {
                let shift = (columns - 1 - column) * 4;
                Polynomial::new(
                    addresses
                        .iter()
                        .map(|&address| {
                            if address == NO_ACCESS {
                                AkitaField::zero()
                            } else {
                                table[((address >> shift) & 15) as usize]
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        let mut equality = Polynomial::new(eq_table(&cycle_point));
        let cpu = RamRaVirtualizationKernel {
            progress: RoundProgress::new(log_t),
            folded_ra: LazyFoldedRa::new(
                tables,
                RamAddressChunks {
                    addresses: Arc::new(addresses.into()),
                    num_committed: columns,
                    committed_chunk_bits: 4,
                },
            ),
            gruen: GruenSplitEqPolynomial::new(&cycle_point, BindingOrder::LowToHigh),
            accessed: None,
        };
        let mut kernel = MetalRamRaKernel {
            cpu,
            addresses: None,
            gpu: Arc::clone(&gpu.0),
            widths: 0,
        };
        let mut claim = None;
        let mut pending_bind = None;
        for round in 0..log_t {
            let samples: Vec<_> = (0..columns + 2)
                .map(|point| {
                    let t = AkitaField::from_u64(point as u64);
                    let value = |poly: &Polynomial<AkitaField>, pair: usize| {
                        let lo = poly.evals()[2 * pair];
                        lo + t * (poly.evals()[2 * pair + 1] - lo)
                    };
                    (0..equality.evals().len() / 2)
                        .map(|pair| {
                            value(&equality, pair)
                                * dense
                                    .iter()
                                    .map(|poly| value(poly, pair))
                                    .product::<AkitaField>()
                        })
                        .sum::<AkitaField>()
                })
                .collect();
            let previous = claim.unwrap_or(samples[0] + samples[1]);
            assert_eq!(previous, samples[0] + samples[1]);
            let expected = UnivariatePoly::from_evals(&samples);
            let actual = kernel
                .round_with_cutoff(pending_bind, round, previous, 0)
                .unwrap();
            assert_eq!(
                actual.coefficients(),
                expected.coefficients(),
                "columns={columns}, prefix={prefix}, round={round}"
            );
            if round >= 4 {
                assert!(
                    kernel.addresses.is_none(),
                    "CPU handoff releases GPU addresses"
                );
            }
            let challenge = AkitaField::from_u64([43, 1, 0][round % 3]);
            claim = Some(actual.evaluate(challenge));
            for poly in &mut dense {
                poly.bind_with_order(challenge, BindingOrder::LowToHigh);
            }
            equality.bind_with_order(challenge, BindingOrder::LowToHigh);
            pending_bind = Some(challenge);
        }
        kernel.finish_rounds(pending_bind.unwrap()).unwrap();
        assert_eq!(kernel.widths, if prefix == 0 { 0 } else { 15 });
        assert!(kernel.addresses.is_none());
        let output = kernel
            .output_claims(&RamRaVirtualizationInputClaims {
                ram_ra_reduced: AkitaField::zero(),
            })
            .unwrap();
        assert_eq!(
            output.ram_ra,
            dense.iter().map(|poly| poly.evals()[0]).collect::<Vec<_>>()
        );
    }
}
