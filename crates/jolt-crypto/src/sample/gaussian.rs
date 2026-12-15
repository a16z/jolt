//! The centred discrete Gaussian `D_σ(z) ∝ exp(−z²/(2σ²))` on Z, for
//! `σ = k·σ_2` with `σ_2 = 1/√(2 ln 2)`.
//!
//! BLISS's binary-Gaussian method (Ducas–Durmus–Lepoint–Lyubashevsky 2013),
//! made isochronous as in Howe–Prest–Ricosset–Rossi 2020. One trial draws
//! `x ∝ 2^{−x²}` on `[0, 13]` by a full CDT scan, `y` uniform on `[0, k)`,
//! sets `z = kx + y`, and accepts with probability `2^{−(y² + 2kxy)/k²}`; a
//! sign bit then maps `D⁺_σ` onto Z, rejecting `−0`. A trial runs a fixed
//! instruction sequence; the loop around it repeats on its accept bit, and a
//! rejection sampler's accept/reject sequence is independent of the value it
//! finally returns.

use chacha20::rand_core::{Rng, SeedableRng};
use chacha20::ChaCha20Rng;
use jolt_algebra::parallel::*;
use rand_core::{CryptoRng, Error as RngError, RngCore};
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::Zeroizing;

use super::fixed::{binary_gaussian_cdt, pow2_neg_table, Fix192};
use super::SampleError;

/// `σ_2 = 1/√(2 ln 2)`, the width of the binary Gaussian `∝ 2^{−x²}`.
const BINARY_GAUSSIAN_SIGMA: f64 = 0.849_321_800_288_019_1;

/// Keeps the tail cut `14k` within the Ajtai map's `2^62` input bound, and
/// `27k²` (the exponent of a trial) below `2^128`.
const MAX_MULTIPLIER: u64 = 1 << 58;

/// Outputs per chunk of [`GaussianSampler::fill_parallel`]. A public
/// constant, so the chunk count and boundaries depend on the output length
/// alone.
const FILL_CHUNK: usize = 1 << 14;

/// Thresholds `j ∈ [0, 12]`; `Pr[X ≥ 14] ≈ 2^{−196.6}` is below resolution.
const CDT_LEN: u32 = 13;

/// A Gaussian width `σ = k·σ_2` with integer `k ∈ [1, 2^{58}]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GaussianWidth {
    k: u64,
}

impl GaussianWidth {
    pub fn from_multiplier(k: u64) -> Result<Self, SampleError> {
        if (1..=MAX_MULTIPLIER).contains(&k) {
            Ok(Self { k })
        } else {
            Err(SampleError::WidthOutOfRange)
        }
    }

    pub fn sigma(&self) -> f64 {
        self.k as f64 * BINARY_GAUSSIAN_SIGMA
    }

    /// The hard tail cut: every sample `z = ±(k·x + y)` with `x ≤ 13` and
    /// `y < k` has `|z| < 14k`, so `|z| ≤ 14k − 1`. A bound for exact
    /// arithmetic on samples, never a statistical one.
    pub fn tail_bound(&self) -> u64 {
        (u64::from(CDT_LEN) + 1) * self.k - 1
    }

    /// `k²`, the denominator of the trial's exponent.
    pub(crate) fn k_squared(&self) -> u128 {
        u128::from(self.k) * u128::from(self.k)
    }
}

/// A constant-time sampler for one width. Construction computes its
/// constants from the public width; sampling touches secret data only
/// through constant-time arithmetic.
#[derive(Clone, Debug)]
pub struct GaussianSampler {
    width: GaussianWidth,
    cdt: Vec<Fix192>,
    /// `2^{−2^i/k²}` for every bit `i` of `y² + 2kxy < 27k²`.
    exp_table: Vec<Fix192>,
}

impl GaussianSampler {
    pub fn new(width: GaussianWidth) -> Self {
        let k_squared = width.k_squared();
        let exponent_bits = 128 - (27 * k_squared - 1).leading_zeros();
        Self {
            width,
            cdt: binary_gaussian_cdt(CDT_LEN),
            exp_table: pow2_neg_table(k_squared, exponent_bits),
        }
    }

    pub fn width(&self) -> GaussianWidth {
        self.width
    }

    pub fn sample<R: RngCore + CryptoRng>(&self, rng: &mut R) -> i64 {
        loop {
            let [(z, accept)] = self.trials(&[TrialCoins::draw(rng, self.width.k)]);
            if bool::from(accept) {
                return z;
            }
        }
    }

    /// The outputs of [`Self::sample`] called `out.len()` times, and the
    /// same coins drawn from `rng`. Trials run [`TRIAL_LANES`] at a time:
    /// a trial's coins never depend on an earlier trial's result, and the
    /// sequential sampler needs at least one trial per missing output, so
    /// drawing the coins of `min(TRIAL_LANES, missing)` trials up front
    /// consumes exactly the coins it would.
    pub fn fill<R: RngCore + CryptoRng>(&self, rng: &mut R, out: &mut [i64]) {
        let mut slots = out.iter_mut();
        while slots.len() > 0 {
            let lanes = TRIAL_LANES.min(slots.len());
            let mut coins = [TrialCoins::default(); TRIAL_LANES];
            for lane in coins.iter_mut().take(lanes) {
                *lane = TrialCoins::draw(rng, self.width.k);
            }
            let accepted = self
                .trials(&coins)
                .into_iter()
                .take(lanes)
                .filter(|(_, accept)| bool::from(*accept))
                .map(|(z, _)| z);
            // At most `lanes` accepted samples, so no slot is skipped.
            for (z, slot) in accepted.zip(slots.by_ref()) {
                *slot = z;
            }
        }
    }

    /// [`Self::fill`] on rayon's current pool. One 32-byte seed per chunk
    /// of [`FILL_CHUNK`] outputs is drawn from `rng` first, in chunk order;
    /// chunk `i` is then filled by [`Self::fill`] from ChaCha20 keyed by
    /// seed `i`. The output is a function of `rng`'s stream alone, whatever
    /// the thread count or scheduling, and the work split depends only on
    /// `out.len()`. Replacing `rng`'s coins by ChaCha20 streams adds a PRG
    /// assumption on ChaCha20 to any statistical argument about the output.
    ///
    /// The seeds and every chunk's ChaCha20 state are overwritten with
    /// zeros before they are freed.
    pub fn fill_parallel<R: RngCore + CryptoRng>(&self, rng: &mut R, out: &mut [i64]) {
        self.fill_slices_parallel(rng, &mut [out]);
    }

    /// [`Self::fill_parallel`] on every slice of `outputs` in order, as one
    /// parallel region over all their chunks. The seeds are drawn from `rng`
    /// first, slice by slice and chunk by chunk within a slice, each slice
    /// cut into chunks of [`FILL_CHUNK`] on its own (its last chunk may be
    /// short). The outputs and the coins taken from `rng` are therefore
    /// those of one [`Self::fill_parallel`] call per slice; only the number
    /// of chunks filled at once differs.
    ///
    /// The seeds and every chunk's ChaCha20 state are overwritten with
    /// zeros before they are freed.
    pub fn fill_slices_parallel<R: RngCore + CryptoRng>(
        &self,
        rng: &mut R,
        outputs: &mut [&mut [i64]],
    ) {
        let chunks: usize = outputs
            .iter()
            .map(|out| out.len().div_ceil(FILL_CHUNK))
            .sum();
        let mut seeds = Zeroizing::new(vec![[0u8; 32]; chunks]);
        for seed in seeds.iter_mut() {
            rng.fill_bytes(seed);
        }
        // Chunk `i` of the slices, in order, with seed `i`: a slice of
        // length `n` yields exactly `n.div_ceil(FILL_CHUNK)` chunks.
        let jobs: Vec<(&mut [i64], &[u8; 32])> = outputs
            .iter_mut()
            .flat_map(|out| out.chunks_mut(FILL_CHUNK))
            .zip(seeds.iter())
            .collect();
        cfg_into_iter!(jobs).for_each(|(chunk, seed)| {
            self.fill(&mut ChunkRng(ChaCha20Rng::from_seed(*seed)), chunk);
        });
    }

    /// [`Self::fill_parallel`] as it was before
    /// [`Self::fill_slices_parallel`], kept as the tests' oracle.
    #[cfg(test)]
    fn fill_parallel_reference<R: RngCore + CryptoRng>(&self, rng: &mut R, out: &mut [i64]) {
        let mut seeds = Zeroizing::new(vec![[0u8; 32]; out.len().div_ceil(FILL_CHUNK)]);
        for seed in seeds.iter_mut() {
            rng.fill_bytes(seed);
        }
        cfg_chunks_mut!(out, FILL_CHUNK)
            .zip(cfg_iter!(seeds.as_slice()))
            .for_each(|(chunk, seed)| {
                self.fill(&mut ChunkRng(ChaCha20Rng::from_seed(*seed)), chunk);
            });
    }

    /// `N` independent trials on their drawn coins, each returning its
    /// signed sample and accept bit. The lanes run the same fixed
    /// instruction sequence side by side, so a lane's latency chain
    /// overlaps the others'.
    // Kept out of line so the reviewed constant-time code is the code that
    // runs, whatever the caller's inlining.
    #[inline(never)]
    fn trials<const N: usize>(&self, coins: &[TrialCoins; N]) -> [(i64, Choice); N] {
        let k = self.width.k;
        let mut z = [0u64; N];
        let mut exponent = [0u128; N];
        for ((z, exponent), coins) in z.iter_mut().zip(&mut exponent).zip(coins) {
            let x: u64 = self
                .cdt
                .iter()
                .map(|threshold| u64::from((!coins.u.ct_lt(threshold)).unwrap_u8()))
                .sum();
            let y = coins.y;
            *z = k * x + y;
            *exponent = u128::from(y) * u128::from(y) + 2 * u128::from(k * x) * u128::from(y);
        }
        let thresholds = Fix192::ct_products(&self.exp_table, &exponent);
        let mut results = [(0i64, Choice::from(0)); N];
        for (((result, z), threshold), coins) in
            results.iter_mut().zip(z).zip(&thresholds).zip(coins)
        {
            let keep = coins.keep.ct_lt(threshold);
            let negate = Choice::from((coins.sign & 1) as u8);
            let accept = keep & !(z.ct_eq(&0) & negate);
            let z = z as i64;
            *result = (
                i64::conditional_select(&z, &z.wrapping_neg(), negate),
                accept,
            );
        }
        results
    }
}

/// Trials per batch of [`GaussianSampler::fill`].
const TRIAL_LANES: usize = 8;

/// The coins of one trial, in the order it draws them.
#[derive(Clone, Copy, Default)]
struct TrialCoins {
    /// Uniform in `[0, 1)`, inverted through the CDT.
    u: Fix192,
    /// Uniform on `[0, k)`.
    y: u64,
    /// Uniform in `[0, 1)`, compared against the acceptance probability.
    keep: Fix192,
    /// Its low bit is the sign.
    sign: u32,
}

impl TrialCoins {
    fn draw<R: RngCore>(rng: &mut R, k: u64) -> Self {
        let u = Fix192::random(rng);
        let y = uniform_below(rng, k);
        let keep = Fix192::random(rng);
        let sign = rng.next_u32();
        Self { u, y, keep, sign }
    }
}

/// One chunk's ChaCha20 stream: the word stream of `rand_chacha`'s
/// `ChaCha20Rng` (64-bit block counter, stream 0) from `chacha20`'s SIMD
/// backends, which zero the key state and keystream buffer on drop.
struct ChunkRng(ChaCha20Rng);

impl RngCore for ChunkRng {
    fn next_u32(&mut self) -> u32 {
        self.0.next_u32()
    }

    fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.0.fill_bytes(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        self.0.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for ChunkRng {}

/// Uniform on `[0, bound)` for a public `bound ≥ 1`, by masked rejection.
/// The number of draws is independent of the returned value.
fn uniform_below<R: RngCore>(rng: &mut R, bound: u64) -> u64 {
    let mask = u64::MAX
        .checked_shr((bound - 1).leading_zeros())
        .unwrap_or(0);
    loop {
        let candidate = rng.next_u64() & mask;
        if candidate < bound {
            return candidate;
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::print_stdout, reason = "tests report their p-values")]
    #![expect(clippy::unwrap_used, reason = "tests unwrap valid widths")]
    #![expect(clippy::indexing_slicing, reason = "tests index histograms")]

    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use super::super::fixed::Fix192;
    use super::*;
    use crate::sample::stats::{chi_square_p, ks_p, normal_cdf};

    /// mpmath (400-bit) `⌊2^{192}·2^{−2^i/k²}⌋`, little-endian limbs.
    const EXP_VECTORS: [(u64, usize, [u64; 3]); 6] = [
        (
            16_080_468,
            0,
            [
                0xec5f_af25_d97b_3072,
                0x1aae_016c_7eca_fe3d,
                0xffff_ffff_ffff_3ed8,
            ],
        ),
        (
            16_080_468,
            20,
            [
                0xb12c_1d6d_66f9_5e39,
                0xf55a_5c48_597d_f2a9,
                0xffff_fff3_ed81_ab28,
            ],
        ),
        (
            16_080_468,
            52,
            [
                0xaf92_8c80_2f66_5871,
                0x01c8_3ac9_c3d2_8171,
                0x0000_5fe6_0f7b_783e,
            ],
        ),
        (
            1_005_030,
            44,
            [
                0x3129_7937_cdaf_da66,
                0xdf83_f61a_b111_5c3f,
                0x0000_5fe6_80b8_ad73,
            ],
        ),
        (
            3,
            0,
            [
                0xc45c_c465_d068_67fa,
                0x7a6e_01a4_677f_45e0,
                0xed06_2009_77a2_65f0,
            ],
        ),
        (
            3,
            3,
            [
                0x458f_6452_3602_ad20,
                0xc196_0e85_ec87_2371,
                0x8a3f_65c4_2266_8a2e,
            ],
        ),
    ];

    /// mpmath `⌊2^{192}·Pr[X ≤ j]⌋` for `Pr[X = x] ∝ 2^{−x²}`.
    const CDT_VECTORS: [(usize, [u64; 3]); 4] = [
        (
            0,
            [
                0x15ff_f7fa_3d27_1d0e,
                0x85db_b564_c791_ff8b,
                0xa3a2_446c_95b5_b009,
            ],
        ),
        (
            1,
            [
                0xa0ff_f3f7_5bba_ab95,
                0x48c9_9017_2b5a_ff50,
                0xf573_66a2_e090_880e,
            ],
        ),
        (
            5,
            [
                0xe075_cefd_f4a1_eb3b,
                0x70cb_c3e6_cd77_623e,
                0xffff_ffff_f5c5_89e7,
            ],
        ),
        (
            12,
            [
                0xffff_ffff_ffae_2edd,
                0xffff_ffff_ffff_ffff,
                0xffff_ffff_ffff_ffff,
            ],
        ),
    ];

    #[test]
    fn constants_match_mpmath() {
        for (k, i, limbs) in EXP_VECTORS {
            let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(k).unwrap());
            assert_eq!(sampler.exp_table[i], Fix192(limbs), "k = {k}, i = {i}");
        }
        let cdt = binary_gaussian_cdt(CDT_LEN);
        for (j, limbs) in CDT_VECTORS {
            assert_eq!(cdt[j], Fix192(limbs), "j = {j}");
        }
    }

    /// The table has exactly one factor per bit of the largest exponent
    /// `27k² − 1`.
    #[test]
    fn exponent_tables_cover_every_trial() {
        for k in [1, 3, 1_005_030, 16_080_468, MAX_MULTIPLIER] {
            let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(k).unwrap());
            let len = sampler.exp_table.len() as u32;
            let max_exponent = 27 * u128::from(k) * u128::from(k) - 1;
            assert!(
                1u128 << (len - 1) <= max_exponent && max_exponent < 1u128 << len,
                "k = {k}"
            );
        }
    }

    /// The parallel fill depends on the seed alone: one worker and eight
    /// give the same bytes, over a length that ends mid-chunk.
    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_fill_is_independent_of_the_thread_count() {
        use rayon::ThreadPoolBuilder;

        let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(58_642_511_897).unwrap());
        let run = |threads: usize| {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut out = vec![0i64; 5 * FILL_CHUNK + 123];
            pool.install(|| sampler.fill_parallel(&mut ChaCha20Rng::seed_from_u64(9), &mut out));
            out
        };
        let one = run(1);
        assert_eq!(one, run(8));
        // Chunks draw from distinct streams.
        assert_ne!(one[..FILL_CHUNK], one[FILL_CHUNK..2 * FILL_CHUNK]);
    }

    /// A wrapping polynomial digest of a sample sequence.
    fn digest(samples: &[i64]) -> u64 {
        samples.iter().fold(0u64, |acc, &z| {
            acc.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ z as u64
        })
    }

    /// Outputs and the RNG's next word after them, frozen from the scalar
    /// one-trial-at-a-time sampler. A faster sampler must reproduce its
    /// output stream bit for bit and leave the caller's RNG where it did.
    #[test]
    fn outputs_match_frozen_stream() {
        let small = GaussianSampler::new(GaussianWidth::from_multiplier(3).unwrap());
        let mut rng = ChaCha20Rng::seed_from_u64(11);
        let mut out = vec![0i64; 1001];
        small.fill(&mut rng, &mut out);
        assert_eq!(out[..6], [2, 1, 3, 2, -4, 0]);
        assert_eq!(digest(&out), 0xb763_ca43_3143_8fce);
        assert_eq!(small.sample(&mut rng), 0);
        assert_eq!(rng.next_u64(), 0x4d1b_bee9_2490_8452);

        let production =
            GaussianSampler::new(GaussianWidth::from_multiplier(58_642_511_897).unwrap());
        let mut rng = ChaCha20Rng::seed_from_u64(12);
        let mut out = vec![0i64; 2 * FILL_CHUNK + 5];
        production.fill_parallel(&mut rng, &mut out);
        assert_eq!(out[..3], [-36_633_101_124, 90_967_683_327, 95_312_507_648]);
        assert_eq!(digest(&out), 0x65e3_0452_59ba_2937);
        assert_eq!(rng.next_u64(), 0x057a_91c1_a415_8c59);
    }

    /// Block lengths of unequal size: empty, one sample, one chunk exactly,
    /// one short of and one past a chunk, and several chunks with a short
    /// last one.
    const BLOCK_LENGTHS: [usize; 7] = [
        3 * FILL_CHUNK + 5,
        0,
        1,
        FILL_CHUNK,
        FILL_CHUNK - 1,
        2 * FILL_CHUNK + 4661,
        FILL_CHUNK + 1,
    ];

    /// One region over several blocks gives each block the samples of its
    /// own `fill_parallel` call, in the same positions, and leaves the
    /// caller's RNG where the calls in block order left it.
    #[test]
    fn slices_fill_matches_one_fill_per_slice() {
        let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(58_642_511_897).unwrap());
        let mut expected: Vec<Vec<i64>> = BLOCK_LENGTHS.iter().map(|&len| vec![0; len]).collect();
        let mut rng = ChaCha20Rng::seed_from_u64(13);
        for block in &mut expected {
            sampler.fill_parallel_reference(&mut rng, block);
        }
        let expected_next = rng.next_u64();

        let mut actual: Vec<Vec<i64>> = BLOCK_LENGTHS.iter().map(|&len| vec![0; len]).collect();
        let mut rng = ChaCha20Rng::seed_from_u64(13);
        let mut slices: Vec<&mut [i64]> = actual.iter_mut().map(Vec::as_mut_slice).collect();
        sampler.fill_slices_parallel(&mut rng, &mut slices);
        assert_eq!(actual, expected);
        assert_eq!(rng.next_u64(), expected_next);
        // The first block is not all zeros, and blocks differ.
        assert_ne!(actual[0][..FILL_CHUNK], actual[3][..]);

        // One slice is `fill_parallel`.
        let mut one = vec![0i64; 2 * FILL_CHUNK + 5];
        let mut reference = one.clone();
        sampler.fill_parallel(&mut ChaCha20Rng::seed_from_u64(14), &mut one);
        sampler.fill_parallel_reference(&mut ChaCha20Rng::seed_from_u64(14), &mut reference);
        assert_eq!(one, reference);
    }

    /// A handle for comparing trees: the digest of the blocks' samples and
    /// the caller RNG's next word. With `GAUSSIAN_BLOCKS_DIGEST` set, they
    /// must equal it; set it to any other text to read them from the failure.
    #[test]
    fn mask_blocks_keep_their_digest() {
        let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(58_642_511_897).unwrap());
        let mut blocks: Vec<Vec<i64>> = BLOCK_LENGTHS.iter().map(|&len| vec![0; len]).collect();
        let mut rng = ChaCha20Rng::seed_from_u64(13);
        let mut slices: Vec<&mut [i64]> = blocks.iter_mut().map(Vec::as_mut_slice).collect();
        sampler.fill_slices_parallel(&mut rng, &mut slices);
        let digests = format!("{:016x} {:016x}", digest(&blocks.concat()), rng.next_u64());
        if let Ok(expected) = std::env::var("GAUSSIAN_BLOCKS_DIGEST") {
            assert_eq!(digests, expected);
        }
    }

    #[test]
    fn rejects_out_of_range_multipliers() {
        for k in [0, MAX_MULTIPLIER + 1] {
            assert_eq!(
                GaussianWidth::from_multiplier(k),
                Err(SampleError::WidthOutOfRange)
            );
        }
    }

    /// Exact `D_σ` pmf on `[−bound, bound]` from the definition.
    fn exact_pmf(sigma: f64, bound: i64) -> Vec<f64> {
        let weights: Vec<f64> = (-bound..=bound)
            .map(|z| (-((z * z) as f64) / (2.0 * sigma * sigma)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        weights.into_iter().map(|w| w / total).collect()
    }

    #[test]
    fn small_widths_match_exact_pmf() {
        let mut rng = ChaCha20Rng::seed_from_u64(1);
        for k in [1, 2, 3, 10] {
            let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(k).unwrap());
            let sigma = sampler.width().sigma();
            let bound = (6.0 * sigma).ceil() as i64;
            let pmf = exact_pmf(sigma, bound);
            let n = 1_000_000;
            let mut counts = vec![0u64; pmf.len()];
            let mut outside = 0u64;
            for _ in 0..n {
                let z = sampler.sample(&mut rng);
                match usize::try_from(z + bound)
                    .ok()
                    .filter(|&i| i < counts.len())
                {
                    Some(i) => counts[i] += 1,
                    None => outside += 1,
                }
            }
            let expected: Vec<f64> = pmf.iter().map(|p| p * n as f64).collect();
            let p = chi_square_p(&counts, &expected);
            println!(
                "k = {k}: chi-square over {} cells, p = {p:.4}, outside 6σ = {outside}",
                pmf.len()
            );
            assert!(p > 1e-4, "k = {k}: p = {p}");
            assert!(outside < 10, "k = {k}: {outside} samples beyond 6σ");
        }
    }

    #[test]
    fn production_widths_match_normal_law() {
        let mut rng = ChaCha20Rng::seed_from_u64(2);
        for k in [16_080_468u64, 58_642_511_897] {
            let sampler = GaussianSampler::new(GaussianWidth::from_multiplier(k).unwrap());
            let sigma = sampler.width().sigma();
            let n = 2_000_000usize;
            let mut samples = vec![0i64; n];
            sampler.fill_parallel(&mut rng, &mut samples);

            // For σ ≫ η_ε(Z), the mass of the integers in [a, b] equals the
            // normal mass of [a − 1/2, b + 1/2] to within f64 precision.
            let cdf = |z: f64| normal_cdf((z + 0.5) / sigma);
            let edges: Vec<i64> = (-20..=20)
                .map(|j| (j as f64 * sigma / 4.0).round() as i64)
                .collect();
            let mut counts = vec![0u64; edges.len() + 1];
            for &z in &samples {
                counts[edges.partition_point(|&e| e <= z)] += 1;
            }
            let mut expected = Vec::with_capacity(counts.len());
            let mut previous = 0.0;
            for &e in &edges {
                let c = cdf(e as f64 - 1.0);
                expected.push((c - previous) * n as f64);
                previous = c;
            }
            expected.push((1.0 - previous) * n as f64);
            let p_chi = chi_square_p(&counts, &expected);

            samples.sort_unstable();
            let d = samples
                .iter()
                .enumerate()
                .map(|(i, &z)| {
                    let c = cdf(z as f64);
                    (c - i as f64 / n as f64)
                        .abs()
                        .max(((i + 1) as f64 / n as f64 - c).abs())
                })
                .fold(0.0, f64::max);
            let p_ks = ks_p(d, n);

            let mean = samples.iter().map(|&z| z as f64).sum::<f64>() / n as f64;
            let m2 = samples.iter().map(|&z| (z as f64).powi(2)).sum::<f64>() / n as f64;
            let m4 = samples.iter().map(|&z| (z as f64).powi(4)).sum::<f64>() / n as f64;
            let sigma2 = sigma * sigma;
            // Standard errors under the normal law: σ/√n, σ²√(2/n), and
            // √(96/n) for the kurtosis m4/σ⁴.
            let z_mean = mean / (sigma / (n as f64).sqrt());
            let z_var = (m2 - sigma2) / (sigma2 * (2.0 / n as f64).sqrt());
            let z_kurt = (m4 / (sigma2 * sigma2) - 3.0) / (96.0 / n as f64).sqrt();
            println!(
                "k = {k}: chi-square p = {p_chi:.4}, KS D = {d:.2e} p = {p_ks:.4}, \
                 mean z = {z_mean:.2}, variance z = {z_var:.2}, kurtosis z = {z_kurt:.2}"
            );
            assert!(p_chi > 1e-4 && p_ks > 1e-4, "k = {k}");
            assert!(
                z_mean.abs() < 5.0 && z_var.abs() < 5.0 && z_kurt.abs() < 5.0,
                "k = {k}"
            );
        }
    }

    /// Every sample lies within the hard tail cut, which the samples come
    /// close to at small widths.
    #[test]
    fn samples_stay_within_the_tail_bound() {
        let mut rng = ChaCha20Rng::seed_from_u64(77);
        for k in [1u64, 2, 3, 1000] {
            let width = GaussianWidth::from_multiplier(k).unwrap();
            let sampler = GaussianSampler::new(width);
            let bound = width.tail_bound();
            let largest = (0..200_000)
                .map(|_| sampler.sample(&mut rng).unsigned_abs())
                .max()
                .unwrap();
            assert!(largest <= bound, "k = {k}: |z| = {largest} > {bound}");
        }
        assert_eq!(GaussianWidth::from_multiplier(1).unwrap().tail_bound(), 13);
    }
}
