// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Copyright (c) 2026 Bain Capital Crypto, LP and Ron Rothblum
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
// Modified from leanVM crates/pcs/src/ntt/additive_ntt_f64.rs,
// crates/pcs/src/whir_ntt_ext.rs and crates/pcs/src/whir_induce.rs at
// revision 48a904208d682848dac0e18ef8b01ebfc40df9ad.
// See THIRD_PARTY_NOTICES.md in the crate root for the leanVM license notice.

#[cfg(all(
    target_arch = "x86_64",
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
use super::arch::avx512;
use super::F128;
#[cfg(all(
    binary_clmul,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
use super::{arch::NativeWord, kernels::PrecomputedScalar128, word::Word};

#[cfg(all(
    binary_clmul,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
#[inline]
fn butterfly_assign_clmul(top: &mut [u128], bot: &mut [u128], twiddle: u128) {
    let n = top.len().min(bot.len());
    if n == 0 {
        return;
    }
    let scalar = PrecomputedScalar128::new(twiddle);
    let (top_pairs, top_rem) = top[..n].as_chunks_mut::<2>();
    let (bot_pairs, bot_rem) = bot[..n].as_chunks_mut::<2>();
    for ([a0, a1], [b0, b1]) in top_pairs.iter_mut().zip(bot_pairs) {
        let (av0, av1) = (NativeWord::from_u128(*a0), NativeWord::from_u128(*a1));
        let (bv0, bv1) = (NativeWord::from_u128(*b0), NativeWord::from_u128(*b1));
        let nt0 = scalar.mul_add_word(av0, bv0);
        let nt1 = scalar.mul_add_word(av1, bv1);
        *b0 = (bv0 ^ nt0).to_u128();
        *b1 = (bv1 ^ nt1).to_u128();
        *a0 = nt0.to_u128();
        *a1 = nt1.to_u128();
    }
    for (a, b) in top_rem.iter_mut().zip(bot_rem) {
        let av = NativeWord::from_u128(*a);
        let bv = NativeWord::from_u128(*b);
        let nt = scalar.mul_add_word(av, bv);
        *b = (bv ^ nt).to_u128();
        *a = nt.to_u128();
    }
}

#[cfg(all(
    binary_clmul,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
#[inline]
fn transpose_butterfly_assign_clmul(top: &mut [u128], bot: &mut [u128], twiddle: u128) {
    let n = top.len().min(bot.len());
    if n == 0 {
        return;
    }
    let scalar = PrecomputedScalar128::new(twiddle);
    let (top_pairs, top_rem) = top[..n].as_chunks_mut::<2>();
    let (bot_pairs, bot_rem) = bot[..n].as_chunks_mut::<2>();
    for ([a0, a1], [b0, b1]) in top_pairs.iter_mut().zip(bot_pairs) {
        let (av0, av1) = (NativeWord::from_u128(*a0), NativeWord::from_u128(*a1));
        let (bv0, bv1) = (NativeWord::from_u128(*b0), NativeWord::from_u128(*b1));
        let na0 = av0 ^ bv0;
        let na1 = av1 ^ bv1;
        let nb0 = scalar.mul_add_word(bv0, na0);
        let nb1 = scalar.mul_add_word(bv1, na1);
        *a0 = na0.to_u128();
        *a1 = na1.to_u128();
        *b0 = nb0.to_u128();
        *b1 = nb1.to_u128();
    }
    for (a, b) in top_rem.iter_mut().zip(bot_rem) {
        let av = NativeWord::from_u128(*a);
        let bv = NativeWord::from_u128(*b);
        let na = av ^ bv;
        let nb = scalar.mul_add_word(bv, na);
        *a = na.to_u128();
        *b = nb.to_u128();
    }
}

#[cfg(all(
    binary_clmul,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
#[inline]
fn fold_adjacent_assign_clmul(data: &mut [u128], start: usize, challenge: u128) {
    let pairs = data.len() / 2;
    if start >= pairs {
        return;
    }
    let scalar = PrecomputedScalar128::new(challenge);
    let mut i = start;
    while i + 2 <= pairs {
        let a0 = NativeWord::from_u128(data[2 * i]);
        let b0 = NativeWord::from_u128(data[2 * i + 1]);
        let a1 = NativeWord::from_u128(data[2 * i + 2]);
        let b1 = NativeWord::from_u128(data[2 * i + 3]);
        data[i] = scalar.mul_add_word(a0, a0 ^ b0).to_u128();
        data[i + 1] = scalar.mul_add_word(a1, a1 ^ b1).to_u128();
        i += 2;
    }
    if i < pairs {
        let a = NativeWord::from_u128(data[2 * i]);
        let b = NativeWord::from_u128(data[2 * i + 1]);
        data[i] = scalar.mul_add_word(a, a ^ b).to_u128();
    }
}

impl F128 {
    /// Applies `(a, b) -> (a + t*b, a + (1+t)*b)` to the common prefix of both
    /// slices, where `t` is `twiddle`.
    #[inline]
    pub fn butterfly_assign(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        #[cfg(not(any(feature = "f128-external-mul", feature = "binary-mul-count")))]
        {
            #[cfg(target_arch = "x86_64")]
            let offset = if top.len().min(bot.len()) >= 4 && avx512::is_available() {
                let top_raw = Self::as_raw_slice_mut(top);
                let bot_raw = Self::as_raw_slice_mut(bot);
                // SAFETY: `avx512::is_available()` verified `avx512f`, `vpclmulqdq`, and `gfni`.
                unsafe { avx512::butterfly_assign_x4(top_raw, bot_raw, twiddle.to_raw()) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let offset = 0;
            #[cfg(binary_clmul)]
            {
                let top_raw = Self::as_raw_slice_mut(&mut top[offset..]);
                let bot_raw = Self::as_raw_slice_mut(&mut bot[offset..]);
                butterfly_assign_clmul(top_raw, bot_raw, twiddle.to_raw());
            }
            #[cfg(not(binary_clmul))]
            for (a, b) in top[offset..].iter_mut().zip(&mut bot[offset..]) {
                let new_top = *a + twiddle * *b;
                *b += new_top;
                *a = new_top;
            }
        }
        #[cfg(any(feature = "f128-external-mul", feature = "binary-mul-count"))]
        for (a, b) in top.iter_mut().zip(bot) {
            let new_top = *a + twiddle * *b;
            *b += new_top;
            *a = new_top;
        }
    }

    /// Applies the transpose of [`Self::butterfly_assign`] to the common prefix
    /// of both slices.
    #[inline]
    pub fn transpose_butterfly_assign(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
        #[cfg(not(any(feature = "f128-external-mul", feature = "binary-mul-count")))]
        {
            #[cfg(target_arch = "x86_64")]
            let offset = if top.len().min(bot.len()) >= 4 && avx512::is_available() {
                let top_raw = Self::as_raw_slice_mut(top);
                let bot_raw = Self::as_raw_slice_mut(bot);
                // SAFETY: `avx512::is_available()` verified `avx512f`, `vpclmulqdq`, and `gfni`.
                unsafe { avx512::transpose_butterfly_assign_x4(top_raw, bot_raw, twiddle.to_raw()) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let offset = 0;
            #[cfg(binary_clmul)]
            {
                let top_raw = Self::as_raw_slice_mut(&mut top[offset..]);
                let bot_raw = Self::as_raw_slice_mut(&mut bot[offset..]);
                transpose_butterfly_assign_clmul(top_raw, bot_raw, twiddle.to_raw());
            }
            #[cfg(not(binary_clmul))]
            for (a, b) in top[offset..].iter_mut().zip(&mut bot[offset..]) {
                *a += *b;
                *b += twiddle * *a;
            }
        }
        #[cfg(any(feature = "f128-external-mul", feature = "binary-mul-count"))]
        for (a, b) in top.iter_mut().zip(bot) {
            *a += *b;
            *b += twiddle * *a;
        }
    }

    /// Folds each adjacent pair into the prefix and preserves the remaining suffix.
    /// Each pair `(a, b)` contributes `a + challenge * (a + b)`.
    #[inline]
    pub fn fold_adjacent_assign(data: &mut [Self], challenge: Self) {
        #[cfg(not(any(feature = "f128-external-mul", feature = "binary-mul-count")))]
        {
            #[cfg(target_arch = "x86_64")]
            let offset = if data.len() / 2 >= 4 && avx512::is_available() {
                let raw = Self::as_raw_slice_mut(data);
                // SAFETY: `avx512::is_available()` verified `avx512f`, `vpclmulqdq`, and `gfni`.
                unsafe { avx512::fold_adjacent_assign_x4(raw, challenge.to_raw()) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let offset = 0;
            #[cfg(binary_clmul)]
            {
                let raw = Self::as_raw_slice_mut(data);
                fold_adjacent_assign_clmul(raw, offset, challenge.to_raw());
            }
            #[cfg(not(binary_clmul))]
            for i in offset..data.len() / 2 {
                let a = data[2 * i];
                let b = data[2 * i + 1];
                data[i] = a + challenge * (a + b);
            }
        }
        #[cfg(any(feature = "f128-external-mul", feature = "binary-mul-count"))]
        for i in 0..data.len() / 2 {
            let a = data[2 * i];
            let b = data[2 * i + 1];
            data[i] = a + challenge * (a + b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::F128;

    #[test]
    fn butterfly_uses_common_prefix_and_transpose_is_adjoint() {
        let [a, b, c, d, extra, twiddle] = [1, 2, 3, 4, 7, 2].map(F128::from_raw);
        let (mut top, mut bot) = ([a, b, extra], [c, d]);
        F128::butterfly_assign(&mut top, &mut bot, twiddle);
        assert_eq!(top.map(F128::to_raw), [7, 10, 7]);
        assert_eq!(bot.map(F128::to_raw), [4, 14]);

        let (mut u, mut v) = ([d, b], [a, c]);
        let lhs = top[0] * u[0] + top[1] * u[1] + bot[0] * v[0] + bot[1] * v[1];
        F128::transpose_butterfly_assign(&mut u, &mut v, twiddle);
        let rhs = a * u[0] + b * u[1] + c * v[0] + d * v[1];
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn fold_preserves_suffix_of_odd_length_slice() {
        let mut data = [1, 3, 2, 4, 7].map(F128::from_raw);
        F128::fold_adjacent_assign(&mut data, F128::from_raw(2));
        assert_eq!(data.map(F128::to_raw), [5, 14, 2, 4, 7]);
    }

    #[test]
    fn butterflies_and_fold_use_full_width_scalars() {
        let [zero, x, scalar] = [0, 2, 1u128 << 127].map(F128::from_raw);
        assert_eq!((scalar * x).to_raw(), 0x87);

        let (mut top, mut bot) = ([zero], [x, F128::from_raw(7)]);
        F128::butterfly_assign(&mut top, &mut bot, scalar);
        assert_eq!(
            (top.map(F128::to_raw), bot.map(F128::to_raw)),
            ([0x87], [0x85, 7])
        );

        let (mut top, mut bot) = ([zero], [x]);
        F128::transpose_butterfly_assign(&mut top, &mut bot, scalar);
        assert_eq!((top[0].to_raw(), bot[0].to_raw()), (2, 0x85));

        let mut data = [zero, x];
        F128::fold_adjacent_assign(&mut data, scalar);
        assert_eq!(data[0].to_raw(), 0x87);

        let (mut top, mut bot) = ([scalar], [zero]);
        F128::transpose_butterfly_assign(&mut top, &mut bot, x);
        assert_eq!((top[0].to_raw(), bot[0].to_raw()), (1u128 << 127, 0x87));

        let mut data = [scalar, zero];
        F128::fold_adjacent_assign(&mut data, x);
        assert_eq!(data[0].to_raw(), (1u128 << 127) | 0x87);
    }

    #[test]
    fn slice_kernels_match_portable_across_lengths_and_tails() {
        use super::super::portable;
        use rand::SeedableRng;
        use rand_chacha::ChaCha20Rng;
        use rand_core::RngCore;

        let mut rng = ChaCha20Rng::seed_from_u64(0x6275_7474_6572_0001);
        let mut next_f128 = || {
            let lo = u128::from(rng.next_u64());
            let hi = u128::from(rng.next_u64());
            F128::from_raw(lo | (hi << 64))
        };

        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 33, 64, 65] {
            let twiddle = next_f128();
            let top_init: Vec<_> = (0..len + 2).map(|_| next_f128()).collect();
            let bot_init: Vec<_> = (0..len).map(|_| next_f128()).collect();

            let mut top = top_init.clone();
            let mut bot = bot_init.clone();
            F128::butterfly_assign(&mut top, &mut bot, twiddle);
            let mut exp_top = top_init.clone();
            let mut exp_bot = bot_init.clone();
            for (a, b) in exp_top.iter_mut().zip(&mut exp_bot) {
                let nt = F128::from_raw(
                    a.to_raw() ^ portable::multiply128(twiddle.to_raw(), b.to_raw()),
                );
                *b = F128::from_raw(b.to_raw() ^ nt.to_raw());
                *a = nt;
            }
            assert_eq!(top, exp_top, "butterfly top mismatch at len {len}");
            assert_eq!(bot, exp_bot, "butterfly bot mismatch at len {len}");

            let mut top = top_init.clone();
            let mut bot = bot_init.clone();
            F128::transpose_butterfly_assign(&mut top, &mut bot, twiddle);
            let mut exp_top = top_init;
            let mut exp_bot = bot_init;
            for (a, b) in exp_top.iter_mut().zip(&mut exp_bot) {
                *a = F128::from_raw(a.to_raw() ^ b.to_raw());
                *b = F128::from_raw(
                    b.to_raw() ^ portable::multiply128(twiddle.to_raw(), a.to_raw()),
                );
            }
            assert_eq!(top, exp_top, "transpose top mismatch at len {len}");
            assert_eq!(bot, exp_bot, "transpose bot mismatch at len {len}");

            let data_init: Vec<_> = (0..len).map(|_| next_f128()).collect();
            let mut data = data_init.clone();
            F128::fold_adjacent_assign(&mut data, twiddle);
            let mut exp_data = data_init;
            for i in 0..len / 2 {
                let a = exp_data[2 * i].to_raw();
                let b = exp_data[2 * i + 1].to_raw();
                exp_data[i] = F128::from_raw(a ^ portable::multiply128(twiddle.to_raw(), a ^ b));
            }
            assert_eq!(data, exp_data, "fold mismatch at len {len}");
        }
    }
}
