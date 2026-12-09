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
/// one `window`-point DFT across classes.
///
/// The roots, Montgomery scale and slot order are read from the library's own
/// transform of `1` and `X`, so lane `i` agrees modulo `p` with the library slot
/// `slots[i]`. Pointwise products are order-agnostic: callers
/// permute their other operand with [`Self::to_lane_order`] and restore
/// library order with [`Self::to_library_order`] before an inverse NTT.
/// Outputs are canonical, within the `(-p, p)` contract of those products.
pub(super) struct OneHotNtt {
    p: u32,
    window: usize,
    rows: usize,
    /// `[value][row][class]` lanes of `scale * beta_class^r * gamma_class^v`.
    row_terms: Vec<u32>,
    /// `omega^j` and its Shoup quotient for the DIF twiddles `j < window / 2`.
    twiddles: Vec<(u32, u32)>,
    /// Library slot of lane `rows * i + class`, where DIF row `i` holds the
    /// bit-reversed DFT index.
    slots: Vec<usize>,
}

impl OneHotNtt {
    pub(super) fn new<const D: usize>(
        params: &CrtNttParamSet<i32, 1, D>,
        lut: &DigitMontLut<i32, 1>,
        window: usize,
    ) -> Option<Self> {
        let p = u32::try_from(params.primes[0].p).ok()?;
        if window < 2
            || !window.is_power_of_two()
            || D < window
            || !D.is_multiple_of(window)
            || p >= 1 << 30
        {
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
            window,
            rows,
            row_terms,
            twiddles,
            slots: slots.into_iter().collect::<Option<_>>()?,
        })
    }

    /// Transform the binary ring with ones at `shifts`, each `window * row +
    /// value` with at most one shift per row, into `out` in lane order.
    pub(super) fn transform<const D: usize>(
        &self,
        shifts: &[usize],
        out: &mut [MontCoeff<i32>; D],
    ) {
        match self.rows {
            16 => self.transform_fixed::<D, 16>(shifts, out),
            32 => self.transform_fixed::<D, 32>(shifts, out),
            64 => self.transform_fixed::<D, 64>(shifts, out),
            128 => self.transform_fixed::<D, 128>(shifts, out),
            _ => self.transform_dynamic(shifts, out),
        }
    }

    fn transform_fixed<const D: usize, const ROWS: usize>(
        &self,
        shifts: &[usize],
        out: &mut [MontCoeff<i32>; D],
    ) {
        // Every lane stays in [0, 2p): additions reach at most 4p < 2^32,
        // Shoup products accept any u32 and return [0, 2p).
        let window = self.window;
        let mut lanes = [0u32; D];
        let (lane_chunks, _) = lanes.as_chunks_mut::<ROWS>();
        let (term_chunks, _) = self.row_terms.as_chunks::<ROWS>();
        let log_window = window.trailing_zeros();
        let value_mask = window - 1;
        for &shift in shifts {
            let value = shift & value_mask;
            let row = shift >> log_window;
            self.add_terms_fixed(&mut lane_chunks[value], &term_chunks[value * ROWS + row]);
        }
        let mut half = window / 2;
        while half > 1 {
            let stride = window / (2 * half);
            for block in lane_chunks.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    self.butterfly_fixed(a, b, self.twiddles[j * stride]);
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
            self.final_butterfly_fixed(a, b, out_a, out_b);
        }
    }

    fn transform_dynamic<const D: usize>(&self, shifts: &[usize], out: &mut [MontCoeff<i32>; D]) {
        // Every lane stays in [0, 2p): additions reach at most 4p < 2^32,
        // Shoup products accept any u32 and return [0, 2p).
        let (window, rows) = (self.window, self.rows);
        let mut lanes = [0u32; D];
        let log_window = window.trailing_zeros();
        for &shift in shifts {
            let value_start = (shift & (window - 1)) * rows;
            let term_start = (value_start + (shift >> log_window)) * rows;
            self.add_terms(
                &mut lanes[value_start..][..rows],
                &self.row_terms[term_start..][..rows],
            );
        }
        let mut half = window / 2;
        while half > 1 {
            let stride = window / (2 * half);
            for block in lanes.chunks_exact_mut(2 * half * rows) {
                let (lo, hi) = block.split_at_mut(half * rows);
                for (j, (a, b)) in lo
                    .chunks_exact_mut(rows)
                    .zip(hi.chunks_exact_mut(rows))
                    .enumerate()
                {
                    self.butterfly(a, b, self.twiddles[j * stride]);
                }
            }
            half /= 2;
        }
        for (pair, out) in lanes
            .chunks_exact(2 * rows)
            .zip(out.chunks_exact_mut(2 * rows))
        {
            let (a, b) = pair.split_at(rows);
            self.final_butterfly(a, b, out);
        }
    }

    // Keeping the lane loops out of line prevents LLVM from fully unrolling
    // them before vectorization.

    #[inline(never)]
    fn add_terms_fixed<const ROWS: usize>(&self, lanes: &mut [u32; ROWS], terms: &[u32; ROWS]) {
        let p2 = 2 * self.p;
        for (lane, &term) in lanes.iter_mut().zip(terms) {
            *lane = reduce(*lane + term, p2);
        }
    }

    /// DIF butterfly `(a + b, (a - b) * w)` at compile-time lane width `ROWS`.
    #[inline(never)]
    fn butterfly_fixed<const ROWS: usize>(
        &self,
        a: &mut [u32; ROWS],
        b: &mut [u32; ROWS],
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

    /// The last DIF stage, whose twiddles are all one, at compile-time lane width `ROWS`.
    #[inline(never)]
    fn final_butterfly_fixed<const ROWS: usize>(
        &self,
        a: &[u32; ROWS],
        b: &[u32; ROWS],
        out_a: &mut [MontCoeff<i32>; ROWS],
        out_b: &mut [MontCoeff<i32>; ROWS],
    ) {
        let (p, p2) = (self.p, 2 * self.p);
        for ((&x, &y), (out_a, out_b)) in a.iter().zip(b).zip(out_a.iter_mut().zip(out_b)) {
            *out_a = MontCoeff::from_raw(reduce(reduce(x + y, p2), p) as i32);
            *out_b = MontCoeff::from_raw(reduce(reduce(x + p2 - y, p2), p) as i32);
        }
    }

    #[inline(never)]
    fn add_terms(&self, lanes: &mut [u32], terms: &[u32]) {
        let p2 = 2 * self.p;
        for (lane, &term) in lanes.iter_mut().zip(terms) {
            *lane = reduce(*lane + term, p2);
        }
    }

    /// DIF butterfly `(a + b, (a - b) * w)`; the unit twiddle skips the
    /// product.
    #[inline(never)]
    fn butterfly(&self, a: &mut [u32], b: &mut [u32], (w, w_shoup): (u32, u32)) {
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

    /// The last DIF stage, whose twiddles are all one, written canonically.
    #[inline(never)]
    fn final_butterfly(&self, a: &[u32], b: &[u32], out: &mut [MontCoeff<i32>]) {
        let (p, p2) = (self.p, 2 * self.p);
        let (out_a, out_b) = out.split_at_mut(self.rows);
        for ((&x, &y), (out_a, out_b)) in a.iter().zip(b).zip(out_a.iter_mut().zip(out_b)) {
            *out_a = MontCoeff::from_raw(reduce(reduce(x + y, p2), p) as i32);
            *out_b = MontCoeff::from_raw(reduce(reduce(x + p2 - y, p2), p) as i32);
        }
    }

    /// Permute a library-order NTT ring into lane order.
    pub(super) fn to_lane_order<const D: usize>(&self, ring: &mut [MontCoeff<i32>; D]) {
        let library = *ring;
        for (lane, &slot) in ring.iter_mut().zip(&self.slots) {
            *lane = library[slot];
        }
    }

    /// Permute a lane-order NTT ring back into library order.
    pub(super) fn to_library_order<const D: usize>(&self, ring: &mut [MontCoeff<i32>; D]) {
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
            let mut actual = [MontCoeff::from_raw(0); D];
            ntt.transform(&shifts, &mut actual);
            for (lane, &value) in actual.iter().enumerate() {
                assert!(
                    (0..p).contains(&value.raw()),
                    "lane {lane} is not canonical"
                );
            }
            ntt.to_library_order(&mut actual);
            for (slot, (&expected, actual)) in expected.iter().zip(actual).enumerate() {
                let actual = actual.raw();
                assert_eq!(
                    (expected - actual).rem_euclid(p),
                    0,
                    "slot {slot} for {shifts:?}"
                );
            }
        }
    }
    #[test]
    fn matches_library_transform_modulo_prime() {
        check_transform::<64>(16);
        check_transform::<128>(16);
        check_transform::<256>(16);
        check_transform::<512>(16);
        check_transform::<512>(256);
        check_transform::<64>(2);
        check_transform::<64>(64);
    }
}
