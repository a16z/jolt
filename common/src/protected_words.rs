//! A tracer, prover, or test can use [`ProtectedWords`] to check that an
//! execution left program code, the stack canary, inputs, and advice unchanged.

use core::ops::Range;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::constants::STACK_CANARY_SIZE;
use crate::jolt_device::{MemoryLayout, MemoryLayoutError};

/// The RAM doublewords whose values an execution must preserve.
///
/// The ranges let a caller compare protected words within one RAM domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtectedWords {
    ranges: Vec<Range<u64>>,
}

impl ProtectedWords {
    /// Maps code, the canary, inputs, and both advice regions to protected word indices.
    ///
    /// The code occupies `extent` four-byte slots starting at `pc_base`,
    /// including holes. A word is protected if any of its bytes are protected.
    /// The domain starts at the layout's lowest address and spans `domain_words`
    /// doublewords. The start must be doubleword aligned, `domain_words` must be
    /// a power of two, and the domain must fit in the 64-bit address space.
    ///
    /// Returns [`MemoryLayoutError::RamDomainTooLarge`] for an invalid domain
    /// or [`MemoryLayoutError::SizeOverflow`] for an overflowing or reversed region.
    pub fn new(
        memory: &MemoryLayout,
        pc_base: u64,
        extent: u64,
        domain_words: u64,
    ) -> Result<Self, MemoryLayoutError> {
        let lowest = u128::from(memory.get_lowest_address());
        let domain_end = lowest + 8 * u128::from(domain_words);
        let address_limit = 1_u128 << 64;
        if !lowest.is_multiple_of(8)
            || !domain_words.is_power_of_two()
            || domain_end > address_limit
        {
            return Err(MemoryLayoutError::RamDomainTooLarge);
        }

        let code_start = u128::from(pc_base);
        let code_end = code_start + 4 * u128::from(extent);
        let canary_start = u128::from(memory.stack_end);
        let canary_end = canary_start + u128::from(STACK_CANARY_SIZE);
        let size_overflow = MemoryLayoutError::SizeOverflow {
            region: "protected RAM",
        };
        if code_end > address_limit || canary_end > address_limit {
            return Err(size_overflow);
        }

        let regions = [
            code_start..code_end,
            canary_start..canary_end,
            u128::from(memory.input_start)..u128::from(memory.input_end),
            u128::from(memory.trusted_advice_start)..u128::from(memory.trusted_advice_end),
            u128::from(memory.untrusted_advice_start)..u128::from(memory.untrusted_advice_end),
        ];
        let mut ranges = Vec::with_capacity(regions.len());
        for bytes in regions {
            if bytes.end < bytes.start {
                return Err(size_overflow);
            }
            let start = bytes.start.max(lowest);
            let end = bytes.end.min(domain_end);
            if start < end {
                // Word indices fit in u64 because the byte offsets are at most 2^64.
                ranges.push(((start - lowest) / 8) as u64..(end - lowest).div_ceil(8) as u64);
            }
        }
        ranges.sort_unstable_by_key(|range| range.start);
        ranges.dedup_by(|next, current| {
            if next.start > current.end {
                return false;
            }
            current.end = current.end.max(next.end);
            true
        });
        Ok(Self { ranges })
    }

    /// Returns the sorted, disjoint, half-open ranges for scanning protected RAM.
    pub fn ranges(&self) -> &[Range<u64>] {
        &self.ranges
    }

    /// Reports whether a RAM word index needs a value-preservation check.
    pub fn contains(&self, word: u64) -> bool {
        self.ranges.iter().any(|range| range.contains(&word))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test layouts admit these RAM domains")]
mod tests {
    use super::*;
    use crate::constants::RAM_START_ADDRESS;
    use crate::jolt_device::MemoryConfig;

    #[test]
    fn rounds_merges_and_clips_protected_words() {
        let memory = MemoryLayout::new(&MemoryConfig {
            max_trusted_advice_size: 16,
            max_untrusted_advice_size: 32,
            max_input_size: 8,
            max_output_size: 8,
            program_size: Some(37),
            ..Default::default()
        });
        let dram = (RAM_START_ADDRESS - memory.get_lowest_address()) / 8;
        let code = RAM_START_ADDRESS + 4;
        // Five four-byte slots cover bytes 4..24. The canary begins at byte 37.
        let words = ProtectedWords::new(&memory, code, 5, 128).unwrap();
        assert_eq!(words.ranges(), &[0..7, dram..dram + 3, dram + 4..dram + 21]);
        for range in words.ranges() {
            if let Some(before) = range.start.checked_sub(1) {
                assert!(!words.contains(before));
            }
            assert!(words.contains(range.start));
            assert!(words.contains(range.end - 1));
            assert!(!words.contains(range.end));
        }
        let clipped = ProtectedWords::new(&memory, code, 5, 4).unwrap();
        assert_eq!(clipped.ranges(), core::slice::from_ref(&(0..4)));
        let merged = ProtectedWords::new(&memory, code, 8, 128).unwrap();
        assert_eq!(merged.ranges(), &[0..7, dram..dram + 21]);
        let empty_code = ProtectedWords::new(&memory, code, 0, 128).unwrap();
        assert_eq!(empty_code.ranges(), &[0..7, dram + 4..dram + 21]);
    }

    #[test]
    fn rejects_invalid_ram_domains() {
        let aligned = MemoryLayout::default();
        let unaligned = MemoryLayout {
            trusted_advice_start: 1,
            untrusted_advice_start: 1,
            ..MemoryLayout::default()
        };
        for (memory, words) in [
            (&aligned, 0),
            (&aligned, 3),
            (&aligned, 1 << 62),
            (&unaligned, 8),
        ] {
            assert_eq!(
                ProtectedWords::new(memory, 0, 0, words),
                Err(MemoryLayoutError::RamDomainTooLarge)
            );
        }
    }

    #[test]
    fn admits_an_exclusive_end_at_the_address_limit() {
        let lowest = u64::MAX - 255;
        let memory = MemoryLayout {
            trusted_advice_start: lowest,
            trusted_advice_end: lowest,
            untrusted_advice_start: lowest,
            untrusted_advice_end: lowest,
            stack_end: u64::MAX - 127,
            ..MemoryLayout::default()
        };
        let words = ProtectedWords::new(&memory, u64::MAX - 3, 1, 32).unwrap();
        assert_eq!(words.ranges(), core::slice::from_ref(&(16..32)));
    }

    #[test]
    fn rejects_overflowing_or_reversed_protected_regions() {
        let memory = MemoryLayout::default();
        let overflowing_canary = MemoryLayout {
            stack_end: u64::MAX,
            ..MemoryLayout::default()
        };
        let reversed_input = MemoryLayout {
            input_start: 9,
            input_end: 8,
            ..MemoryLayout::default()
        };
        for (memory, pc, extent) in [
            (&memory, u64::MAX - 3, 2),
            (&memory, 0, u64::MAX),
            (&overflowing_canary, 0, 0),
            (&reversed_input, 0, 0),
        ] {
            assert!(matches!(
                ProtectedWords::new(memory, pc, extent, 8),
                Err(MemoryLayoutError::SizeOverflow { .. })
            ));
        }
    }

    #[test]
    fn arbitrary_geometry_yields_bounded_ranges_or_a_typed_error() {
        let mut seed = 0x4ead_33db_cbf8_2d79_u64;
        let mut sample = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..256 {
            let mut memory = MemoryLayout {
                trusted_advice_start: sample(),
                trusted_advice_end: sample(),
                untrusted_advice_start: sample(),
                untrusted_advice_end: sample(),
                input_start: sample(),
                input_end: sample(),
                stack_end: sample(),
                ..MemoryLayout::default()
            };
            let pc = sample();
            let extent = sample();
            for (pc, extent, domain_words) in [(pc, extent, sample()), (pc >> 2, extent >> 3, 64)] {
                match ProtectedWords::new(&memory, pc, extent, domain_words) {
                    Ok(words) => {
                        let ranges = words.ranges();
                        assert!(ranges
                            .iter()
                            .all(|r| r.start < r.end && r.end <= domain_words));
                        assert!(ranges
                            .iter()
                            .zip(ranges.iter().skip(1))
                            .all(|(a, b)| a.end < b.start));
                    }
                    Err(error) => assert!(matches!(
                        error,
                        MemoryLayoutError::RamDomainTooLarge
                            | MemoryLayoutError::SizeOverflow { .. }
                    )),
                }
                memory.trusted_advice_start &= !7;
                memory.untrusted_advice_start &= !7;
            }
        }
    }
}
