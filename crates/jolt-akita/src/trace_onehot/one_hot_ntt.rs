use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, DigitMontLut, MontCoeff};

/// Forward negacyclic NTT of a binary ring in which every row window sets at
/// most one coefficient, in a fixed permutation of the library's slot order.
///
/// Write `X^(window*r + v)` for the coefficient of row `r` and hot value `v`.
/// Every NTT slot evaluates at a root `alpha` with `alpha^D = -1`, and the
/// slots split into `rows` classes sharing `beta = alpha^window`. Within a
/// class, `alpha = gamma * omega^t` for a primitive `window`-th root `omega`,
/// so slot `(class, t)` equals `sum_v omega^(t v) * A[v][class]`, where
/// `A[v][class]` sums `scale * beta^r * gamma^v` over the rows with value `v`.
/// The row terms are tabulated, leaving vector additions per committed row and
/// one `window`-point DFT per class.
///
/// The roots, Montgomery scale and slot order are read from the library's own
/// transform of `1` and `X`, so lane `i` agrees modulo `p` with the library slot
/// `slots[i]`. For pointwise products, callers
/// permute their other operand with [`Self::to_lane_order`] and restore
/// library order with [`Self::to_library_order`] before an inverse NTT.
/// Outputs are canonical, within the `(-p, p)` contract of those products.
pub(super) struct OneHotNtt<const D: usize> {
    p: u32,
    /// `[value][row][class]` lanes of `scale * beta_class^r * gamma_class^v`.
    row_terms: Vec<u32>,
    /// `omega^j` and its Shoup quotient for the DIF twiddles `j < window / 2`.
    twiddles: Vec<(u32, u32)>,
    /// Library slot of lane `rows * i + class`, where DIF row `i` holds the
    /// bit-reversed DFT index.
    slots: Vec<usize>,
}

impl<const D: usize> OneHotNtt<D> {
    pub(super) fn new(
        params: &CrtNttParamSet<i32, 1, D>,
        lut: &DigitMontLut<i32, 1>,
        window: usize,
    ) -> Option<Self> {
        let p = u32::try_from(params.primes[0].p).ok()?;
        if window != 16 || !matches!(D, 256 | 512) || p >= 1 << 30 {
            return None;
        }
        let rows = D / window;
        let image = |shift: usize| {
            let mut digits = [0i8; D];
            digits[shift] = 1;
            let mut ring = CyclotomicCrtNtt::<i32, 1, D>::zero();
            ring.assign_i8_with_lut(&digits, params, lut);
            ring.limbs[0].map(|value| value.raw().rem_euclid(p as i32) as u32)
        };
        let one = image(0);
        let x = image(1);
        let scale = one[0];
        if scale == 0 || one.iter().any(|&value| value != scale) {
            return None;
        }
        let scale_inv = inverse(scale, p);
        let alphas = x.map(|value| mul(value, scale_inv, p));

        let mut class_of = [0; D];
        let mut betas = Vec::with_capacity(rows);
        let mut gammas = Vec::with_capacity(rows);
        for (slot, &alpha) in alphas.iter().enumerate() {
            let beta = pow(alpha, window as u64, p);
            let class = betas
                .iter()
                .position(|&known| known == beta)
                .unwrap_or_else(|| {
                    betas.push(beta);
                    gammas.push(alpha);
                    betas.len() - 1
                });
            if class >= rows {
                return None;
            }
            class_of[slot] = class;
        }
        if betas.len() != rows {
            return None;
        }

        let gamma_inverses: Vec<_> = gammas.iter().map(|&gamma| inverse(gamma, p)).collect();
        let omega = (0..D)
            .filter(|&slot| class_of[slot] == 0)
            .map(|slot| mul(alphas[slot], gamma_inverses[0], p))
            .find(|&ratio| pow(ratio, (window / 2) as u64, p) != 1)?;
        if pow(omega, window as u64, p) != 1 {
            return None;
        }
        let omega_powers: Vec<u32> = (0..window as u64).map(|j| pow(omega, j, p)).collect();

        let mut slots = vec![None; D];
        for (slot, &alpha) in alphas.iter().enumerate() {
            let class = class_of[slot];
            let ratio = mul(alpha, gamma_inverses[class], p);
            let t = omega_powers.iter().position(|&power| power == ratio)?;
            let lane = &mut slots[rows * bit_reverse(t, window) + class];
            if lane.replace(slot).is_some() {
                return None;
            }
        }

        let mut row_terms = vec![0u32; D * rows];
        for (class, (&beta, &gamma)) in betas.iter().zip(&gammas).enumerate() {
            let mut gamma_power = scale;
            for v in 0..window {
                let mut term = gamma_power;
                for r in 0..rows {
                    row_terms[(v * rows + r) * rows + class] = term;
                    term = mul(term, beta, p);
                }
                gamma_power = mul(gamma_power, gamma, p);
            }
        }
        let twiddles = omega_powers[..window / 2]
            .iter()
            .map(|&w| (w, shoup(w, p)))
            .collect();

        Some(Self {
            p,
            row_terms,
            twiddles,
            slots: slots.into_iter().collect::<Option<_>>()?,
        })
    }

    /// Transform the binary ring with ones at `shifts`, each `window * row +
    /// value` with at most one shift per row, into `out` in lane order with
    /// centered residues in `[-(p - 1) / 2, (p - 1) / 2]`.
    pub(super) fn transform_centered(&self, shifts: &[usize], out: &mut [MontCoeff<i32>; D]) {
        // Every lane stays in [0, 2p): additions reach at most 4p < 2^32,
        // Shoup products accept any u32 and return [0, 2p).
        if D == 256 {
            self.transform_fixed_centered::<16>(shifts, out);
        } else {
            self.transform_fixed_centered::<32>(shifts, out);
        }
    }

    fn transform_fixed_centered<const ROWS: usize>(
        &self,
        shifts: &[usize],
        out: &mut [MontCoeff<i32>; D],
    ) {
        let window = D / ROWS;
        let mut lanes = [0u32; D];
        let (lane_chunks, _) = lanes.as_chunks_mut::<ROWS>();
        let (term_chunks, _) = self.row_terms.as_chunks::<ROWS>();
        let log_window = window.trailing_zeros();
        let value_mask = window - 1;
        let mut active_buckets: u16 = 0;
        for &shift in shifts {
            let value = shift & value_mask;
            active_buckets |= 1u16 << value;
            let row = shift >> log_window;
            self.add_terms(&mut lane_chunks[value], &term_chunks[value * ROWS + row]);
        }
        {
            let half = window / 2;
            let (lo, hi) = lane_chunks.split_at_mut(half);
            for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                if ((active_buckets >> j) & 1 == 0) && ((active_buckets >> (j + half)) & 1 == 0) {
                    continue;
                }
                self.butterfly(a, b, self.twiddles[j]);
            }
        }
        let mut half = window / 4;
        while half > 1 {
            let stride = window / (2 * half);
            for block in lane_chunks.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    self.butterfly(a, b, self.twiddles[j * stride]);
                }
            }
            half /= 2;
        }
        let (out_chunks, _) = out.as_chunks_mut::<ROWS>();
        for ([a, b], [out_a, out_b]) in lane_chunks
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out_chunks.as_chunks_mut::<2>().0)
        {
            self.final_butterfly_centered(a, b, out_a, out_b);
        }
    }

    // Keeping the lane loops out of line prevents LLVM from fully unrolling
    // them before vectorization. Array arguments retain the fixed lane width.
    #[inline(never)]
    fn add_terms<const N: usize>(&self, lanes: &mut [u32; N], terms: &[u32; N]) {
        let p2 = 2 * self.p;
        for (lane, &term) in lanes.iter_mut().zip(terms) {
            *lane = reduce(*lane + term, p2);
        }
    }

    /// DIF butterfly `(a + b, (a - b) * w)`.
    #[inline(never)]
    fn butterfly<const N: usize>(
        &self,
        a: &mut [u32; N],
        b: &mut [u32; N],
        (w, w_shoup): (u32, u32),
    ) {
        let (p, p2) = (self.p, 2 * self.p);
        if w == 1 {
            for (a, b) in a.iter_mut().zip(b) {
                let (x, y) = (*a, *b);
                *a = reduce(x + y, p2);
                *b = reduce(x + p2 - y, p2);
            }
            return;
        }
        for (a, b) in a.iter_mut().zip(b) {
            let (x, y) = (*a, *b);
            let difference = x + p2 - y;
            *a = reduce(x + y, p2);
            let quotient = ((u64::from(difference) * u64::from(w_shoup)) >> 32) as u32;
            *b = difference
                .wrapping_mul(w)
                .wrapping_sub(quotient.wrapping_mul(p));
        }
    }

    /// The last DIF stage has unit twiddles and emits centered residues.
    #[inline(never)]
    fn final_butterfly_centered<const N: usize>(
        &self,
        a: &[u32; N],
        b: &[u32; N],
        out_a: &mut [MontCoeff<i32>; N],
        out_b: &mut [MontCoeff<i32>; N],
    ) {
        let (p, p2, half) = (self.p, 2 * self.p, self.p / 2);
        let center = |v: u32| {
            MontCoeff::from_raw(if v > half {
                v.wrapping_sub(p) as i32
            } else {
                v as i32
            })
        };
        for ((&x, &y), (out_a, out_b)) in a.iter().zip(b).zip(out_a.iter_mut().zip(out_b)) {
            *out_a = center(reduce(reduce(x + y, p2), p));
            *out_b = center(reduce(reduce(x + p2 - y, p2), p));
        }
    }

    /// Permute a library-order NTT ring into lane order.
    pub(super) fn to_lane_order(&self, ring: &mut [MontCoeff<i32>; D]) {
        let library = *ring;
        for (lane, &slot) in ring.iter_mut().zip(&self.slots) {
            *lane = library[slot];
        }
    }

    /// Permute a lane-order NTT ring back into library order.
    pub(super) fn to_library_order(&self, ring: &mut [MontCoeff<i32>; D]) {
        let lanes = *ring;
        for (&value, &slot) in lanes.iter().zip(&self.slots) {
            ring[slot] = value;
        }
    }
}

#[inline(always)]
fn reduce(value: u32, bound: u32) -> u32 {
    value.min(value.wrapping_sub(bound))
}

fn bit_reverse(index: usize, window: usize) -> usize {
    index.reverse_bits() >> (usize::BITS - window.trailing_zeros())
}

fn shoup(w: u32, p: u32) -> u32 {
    ((u64::from(w) << 32) / u64::from(p)) as u32
}

fn mul(a: u32, b: u32, p: u32) -> u32 {
    (u64::from(a) * u64::from(b) % u64::from(p)) as u32
}

fn pow(mut base: u32, mut exponent: u64, p: u32) -> u32 {
    let mut result = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = mul(result, base, p);
        }
        base = mul(base, base, p);
        exponent >>= 1;
    }
    result
}

fn inverse(value: u32, p: u32) -> u32 {
    pow(value, u64::from(p - 2), p)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "test parameters are valid")]

    use super::*;
    use akita_algebra::tables::q128_primes;

    fn library<const D: usize>(
        shifts: &[usize],
        params: &CrtNttParamSet<i32, 1, D>,
        lut: &DigitMontLut<i32, 1>,
    ) -> [i32; D] {
        let mut digits = [0i8; D];
        for &shift in shifts {
            digits[shift] = 1;
        }
        let mut ring = CyclotomicCrtNtt::<i32, 1, D>::zero();
        ring.assign_i8_with_lut(&digits, params, lut);
        ring.limbs[0].map(MontCoeff::raw)
    }

    fn check_transform<const D: usize>(window: usize) {
        let rows = D / window;
        let params = CrtNttParamSet::<i32, 1, D>::new([q128_primes()[0]]);
        let lut = DigitMontLut::new_with_digit_bound(&params, 2);
        let ntt = OneHotNtt::new(&params, &lut, window).unwrap();
        let p = params.primes[0].p;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let mut cases: Vec<Vec<usize>> = vec![
            vec![],
            (0..rows).map(|row| row * window).collect(),
            (0..rows).map(|row| row * window + window - 1).collect(),
            vec![D - 1],
        ];
        for _ in 0..64 {
            let mut shifts = Vec::new();
            for row in 0..rows {
                if next(4) != 0 {
                    shifts.push(row * window + next(window));
                }
            }
            cases.push(shifts);
        }
        for shifts in cases {
            let expected = library(&shifts, &params, &lut);
            let mut centered = [MontCoeff::from_raw(0); D];
            ntt.transform_centered(&shifts, &mut centered);
            let half = p / 2;
            for (lane, &value) in centered.iter().enumerate() {
                assert!(
                    (-half..=half).contains(&value.raw()),
                    "lane {lane} is not centered: {}",
                    value.raw()
                );
            }
            ntt.to_library_order(&mut centered);
            for (slot, (&expected, actual)) in expected.iter().zip(centered).enumerate() {
                assert_eq!(
                    (expected - actual.raw()).rem_euclid(p),
                    0,
                    "centered slot {slot} for {shifts:?}"
                );
            }
        }
    }

    #[test]
    fn matches_library_transform_modulo_prime() {
        check_transform::<256>(16);
        check_transform::<512>(16);
    }
}
