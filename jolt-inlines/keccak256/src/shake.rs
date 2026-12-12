//! SHAKE128 and SHAKE256 (FIPS 202) over [`keccak_f1600`].

use crate::keccak_f1600;

pub type Shake128 = Shake<168>;
pub type Shake256 = Shake<136>;

/// Absorbing SHAKE state. `RATE` is the sponge rate in bytes: a nonzero
/// multiple of 8 below 200, rejected at compile time otherwise (see
/// `Default`). [`Shake128`] and [`Shake256`] fix the FIPS 202 rates.
#[derive(Clone)]
pub struct Shake<const RATE: usize> {
    state: [u64; 25],
    offset: usize,
}

/// Squeezing SHAKE state returned by [`Shake::finalize_xof`].
#[derive(Clone)]
pub struct ShakeReader<const RATE: usize> {
    state: [u64; 25],
    offset: usize,
}

impl<const RATE: usize> Default for Shake<RATE> {
    fn default() -> Self {
        const { assert!(RATE > 0 && RATE < 200 && RATE.is_multiple_of(8)) };
        Self {
            state: [0; 25],
            offset: 0,
        }
    }
}

impl<const RATE: usize> Shake<RATE> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let aligned = self.offset.is_multiple_of(8);
            if let Some((lane, rest)) = data.split_first_chunk::<8>().filter(|_| aligned) {
                self.state[self.offset / 8] ^= u64::from_le_bytes(*lane);
                self.offset += 8;
                data = rest;
            } else if let Some((&byte, rest)) = data.split_first() {
                self.state[self.offset / 8] ^= u64::from(byte) << (8 * (self.offset % 8));
                self.offset += 1;
                data = rest;
            }
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
        }
    }

    pub fn finalize_xof(mut self) -> ShakeReader<RATE> {
        self.state[self.offset / 8] ^= 0x1f << (8 * (self.offset % 8));
        self.state[(RATE - 1) / 8] ^= 0x80 << (8 * ((RATE - 1) % 8));
        keccak_f1600(&mut self.state);
        ShakeReader {
            state: self.state,
            offset: 0,
        }
    }
}

impl<const RATE: usize> ShakeReader<RATE> {
    /// Squeezes the next `RATE` bytes as `RATE / 8` little-endian lanes,
    /// without the byte copies of [`Self::squeeze`].
    ///
    /// # Panics
    ///
    /// If an earlier [`Self::squeeze`] stopped inside a block.
    pub fn squeeze_lanes(&mut self) -> &[u64] {
        assert!(
            self.offset == 0 || self.offset == RATE,
            "squeeze_lanes requires a block boundary"
        );
        if self.offset == RATE {
            keccak_f1600(&mut self.state);
        }
        self.offset = RATE;
        &self.state[..RATE / 8]
    }

    pub fn squeeze(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
            let lane = self.state[self.offset / 8].to_le_bytes();
            let start = self.offset % 8;
            let count = (8 - start).min(RATE - self.offset).min(out.len());
            let (head, rest) = out.split_at_mut(count);
            head.copy_from_slice(&lane[start..start + count]);
            self.offset += count;
            out = rest;
        }
    }
}

#[cfg(all(test, feature = "host"))]
mod tests {
    use super::*;
    use tiny_keccak::{Hasher, Shake, Xof};

    fn expected(rate_bits: usize, input: &[u8], len: usize) -> Vec<u8> {
        let mut shake = if rate_bits == 128 {
            Shake::v128()
        } else {
            Shake::v256()
        };
        shake.update(input);
        let mut out = vec![0; len];
        shake.squeeze(&mut out);
        out
    }

    #[test]
    fn empty_input_known_answers() {
        let mut out = [0; 16];
        Shake128::new().finalize_xof().squeeze(&mut out);
        assert_eq!(out, hex_literal::hex!("7f9c2ba4e88f827d616045507605853e"));
        Shake256::new().finalize_xof().squeeze(&mut out);
        assert_eq!(out, hex_literal::hex!("46b9dd2b0ba88d13233b3feb743eeb24"));
    }

    #[test]
    fn squeeze_lanes_continues_the_byte_stream() {
        let mut reader = Shake128::new().finalize_xof();
        let mut stream = Vec::new();
        let mut head = [0; 168];
        reader.squeeze(&mut head);
        stream.extend_from_slice(&head);
        for _ in 0..3 {
            stream.extend(
                reader
                    .squeeze_lanes()
                    .iter()
                    .flat_map(|lane| lane.to_le_bytes()),
            );
        }
        reader.squeeze(&mut head);
        stream.extend_from_slice(&head);
        assert_eq!(stream, expected(128, &[], 5 * 168));
    }

    #[test]
    #[should_panic(expected = "block boundary")]
    fn squeeze_lanes_rejects_a_partial_block() {
        let mut reader = Shake256::new().finalize_xof();
        reader.squeeze(&mut [0; 3]);
        reader.squeeze_lanes();
    }

    #[test]
    fn matches_tiny_keccak_across_rate_boundaries() {
        let input: Vec<u8> = (0..500u32).map(|i| (i * 37 + 11) as u8).collect();
        for len in [0, 1, 7, 8, 9, 135, 136, 137, 167, 168, 169, 337, 500] {
            for split in [0, 1, 5, len / 2] {
                let split = split.min(len);
                let mut shake128 = Shake128::new();
                shake128.update(&input[..split]);
                shake128.update(&input[split..len]);
                let mut shake256 = Shake256::new();
                shake256.update(&input[..split]);
                shake256.update(&input[split..len]);

                let mut reader128 = shake128.finalize_xof();
                let mut out128 = vec![0; 400];
                let (a, b) = out128.split_at_mut(3);
                reader128.squeeze(a);
                reader128.squeeze(b);
                assert_eq!(out128, expected(128, &input[..len], 400));

                let mut out256 = vec![0; 400];
                shake256.finalize_xof().squeeze(&mut out256);
                assert_eq!(out256, expected(256, &input[..len], 400));
            }
        }
    }
}
