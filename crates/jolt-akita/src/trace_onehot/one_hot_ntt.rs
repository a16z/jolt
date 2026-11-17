use akita_algebra::ntt::lane_dif::LaneDif;
use akita_algebra::ntt::NttKernelPlan;
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, DigitMontLut, MontCoeff};

/// Coefficients per committed row window of a `K = 16` one-hot ring.
pub(super) const WINDOW: usize = 16;
/// Row windows per `D = 512` ring.
pub(super) const ROWS: usize = 32;

/// Forward negacyclic NTT of a binary ring in which every row window sets at
/// most one coefficient, in a fixed permutation of the library's slot order.
///
/// Write `X^(WINDOW*r + v)` for the coefficient of row `r` and hot value `v`.
/// Every NTT slot evaluates at a root `alpha` with `alpha^D = -1`, and the
/// slots split into `ROWS` classes sharing `beta = alpha^WINDOW`. Within a
/// class, `alpha = gamma * omega^t` for a primitive `WINDOW`-th root `omega`,
/// so slot `(class, t)` equals `sum_v omega^(t v) * A[v][class]`, where
/// `A[v][class]` sums `scale * beta^r * gamma^v` over the rows with value `v`.
/// The row terms are tabulated, leaving vector additions per committed row and
/// one `WINDOW`-point DFT across classes ([`LaneDif`]).
///
/// The roots, Montgomery scale and slot order are read from the library's own
/// transform of `1` and `X`, so lane `i` agrees modulo `p` with the library's
/// slot [`Self::slot`]`(i)`. Pointwise products are order-agnostic: callers
/// permute their other operand with [`Self::to_lane_order`] and restore
/// library order with [`Self::to_library_order`] before an inverse NTT.
/// Outputs lie in `[-p, p)`, within the contract of those products.
pub(super) struct OneHotNtt {
    p: u32,
    /// `[v][r]` lanes of `scale * beta_class^r * gamma_class^v`.
    row_terms: Vec<[u32; ROWS]>,
    /// The DFT over `omega` across the `WINDOW` values of every class.
    dif: LaneDif,
    plan: NttKernelPlan,
    /// Library slot of lane `ROWS * i + class`, where DIF row `i` holds the
    /// bit-reversed DFT index.
    slots: Vec<u16>,
}

impl OneHotNtt {
    pub(super) fn new<const D: usize>(
        params: &CrtNttParamSet<i32, 1, D>,
        lut: &DigitMontLut<i32, 1>,
    ) -> Option<Self> {
        let p = u32::try_from(params.primes[0].p).ok()?;
        if D != WINDOW * ROWS || p >= 1 << 30 {
            return None;
        }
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

        let mut class_of = [usize::MAX; D];
        let mut betas = Vec::with_capacity(ROWS);
        let mut gammas = Vec::with_capacity(ROWS);
        for (slot, &alpha) in alphas.iter().enumerate() {
            let beta = pow(alpha, WINDOW as u64, p);
            let class = betas
                .iter()
                .position(|&known| known == beta)
                .unwrap_or_else(|| {
                    betas.push(beta);
                    gammas.push(alpha);
                    betas.len() - 1
                });
            if class >= ROWS {
                return None;
            }
            class_of[slot] = class;
        }
        if betas.len() != ROWS {
            return None;
        }

        let omega = (0..D)
            .filter(|&slot| class_of[slot] == 0)
            .map(|slot| mul(alphas[slot], inverse(gammas[0], p), p))
            .find(|&ratio| pow(ratio, (WINDOW / 2) as u64, p) != 1)?;
        if pow(omega, WINDOW as u64, p) != 1 {
            return None;
        }
        let omega_powers: Vec<u32> = (0..WINDOW as u64).map(|j| pow(omega, j, p)).collect();

        let mut slots = vec![u16::MAX; D];
        for (slot, &alpha) in alphas.iter().enumerate() {
            let class = class_of[slot];
            let ratio = mul(alpha, inverse(gammas[class], p), p);
            let t = omega_powers.iter().position(|&power| power == ratio)?;
            let lane = &mut slots[ROWS * bit_reverse(t) + class];
            if *lane != u16::MAX {
                return None;
            }
            *lane = u16::try_from(slot).ok()?;
        }

        let mut row_terms = vec![[0u32; ROWS]; WINDOW * ROWS];
        for (class, (&beta, &gamma)) in betas.iter().zip(&gammas).enumerate() {
            let mut gamma_power = scale;
            for v in 0..WINDOW {
                let mut term = gamma_power;
                for r in 0..ROWS {
                    row_terms[v * ROWS + r][class] = term;
                    term = mul(term, beta, p);
                }
                gamma_power = mul(gamma_power, gamma, p);
            }
        }
        Some(Self {
            p,
            row_terms,
            dif: LaneDif::new(params.primes[0], omega)?,
            plan: params.kernel_plan(),
            slots,
        })
    }

    /// Transform the binary ring with ones at `shifts`, each `WINDOW * row +
    /// value` with at most one shift per row, into the `WINDOW * ROWS` words
    /// of `out` in lane order.
    pub(super) fn transform(&self, shifts: &[usize], out: &mut [i32]) {
        debug_assert_eq!(out.len(), WINDOW * ROWS);
        // Every lane stays in [0, 2p): an addition reaches at most 3p < 2^32.
        let mut lanes = [0u32; WINDOW * ROWS];
        let (blocks, _) = lanes.as_chunks_mut::<ROWS>();
        // A value's first row is copied rather than added to zeros.
        let mut written = 0u32;
        for &shift in shifts {
            let value = shift % WINDOW;
            let terms = &self.row_terms[value * ROWS + shift / WINDOW];
            if written & (1 << value) == 0 {
                written |= 1 << value;
                blocks[value] = *terms;
            } else {
                self.add_terms(&mut blocks[value], terms);
            }
        }
        self.dif.transform(&mut lanes, out, self.plan);
    }

    // Out of line and over fixed-length arrays: inlined into `transform`,
    // LLVM fully unrolls the 32-lane loop before vectorizing and emits scalar
    // code.

    #[inline(never)]
    fn add_terms(&self, lanes: &mut [u32; ROWS], terms: &[u32; ROWS]) {
        let p2 = 2 * self.p;
        for lane in 0..ROWS {
            lanes[lane] = reduce(lanes[lane] + terms[lane], p2);
        }
    }

    /// Permute a library-order NTT ring into lane order.
    pub(super) fn to_lane_order<const D: usize>(&self, ring: &mut [MontCoeff<i32>; D]) {
        let library = *ring;
        for (lane, &slot) in ring.iter_mut().zip(&self.slots) {
            *lane = library[usize::from(slot)];
        }
    }

    /// Permute a lane-order NTT ring back into library order.
    pub(super) fn to_library_order<const D: usize>(&self, ring: &mut [MontCoeff<i32>; D]) {
        let lanes = *ring;
        for (&value, &slot) in lanes.iter().zip(&self.slots) {
            ring[usize::from(slot)] = value;
        }
    }
}

#[inline(always)]
fn reduce(value: u32, bound: u32) -> u32 {
    value.min(value.wrapping_sub(bound))
}

fn bit_reverse(index: usize) -> usize {
    index.reverse_bits() >> (usize::BITS - WINDOW.trailing_zeros())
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

    const D: usize = WINDOW * ROWS;

    fn library(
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

    #[test]
    fn matches_library_transform_modulo_prime() {
        let params = CrtNttParamSet::new([q128_primes()[0]]);
        let lut = DigitMontLut::new_with_digit_bound(&params, 2);
        let ntt = OneHotNtt::new(&params, &lut).unwrap();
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
            (0..ROWS).map(|row| row * WINDOW).collect(),
            (0..ROWS).map(|row| row * WINDOW + WINDOW - 1).collect(),
            vec![D - 1],
        ];
        for _ in 0..64 {
            let mut shifts = Vec::new();
            for row in 0..ROWS {
                if next(4) != 0 {
                    shifts.push(row * WINDOW + next(WINDOW));
                }
            }
            cases.push(shifts);
        }
        for shifts in cases {
            let expected = library(&shifts, &params, &lut);
            let mut lanes = [-1i32; D];
            ntt.transform(&shifts, &mut lanes);
            for (lane, value) in lanes.iter().enumerate() {
                assert!((-p..p).contains(value), "lane {lane} is outside [-p, p)");
            }
            let mut actual = lanes.map(MontCoeff::from_raw);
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
}
