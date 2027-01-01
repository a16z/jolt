// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Copyright (c) 2026 Bain Capital Crypto, LP and Ron Rothblum
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
// Modified from leanVM crates/pcs/src/ntt/additive_ntt_f64.rs,
// crates/pcs/src/whir_ntt_ext.rs and crates/pcs/src/whir_induce.rs at
// revision 48a904208d682848dac0e18ef8b01ebfc40df9ad.
// See THIRD_PARTY_NOTICES.md in the crate root for the leanVM license notice.

use super::F128;

impl F128 {
    /// Applies `(a, b) -> (a + t*b, a + (1+t)*b)` to the common prefix of both
    /// slices, where `t` is `twiddle`.
    #[inline]
    pub fn butterfly_assign(top: &mut [Self], bot: &mut [Self], twiddle: Self) {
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
        for (a, b) in top.iter_mut().zip(bot) {
            *a += *b;
            *b += twiddle * *a;
        }
    }

    /// Folds each adjacent pair into the prefix and preserves the remaining suffix.
    /// Each pair `(a, b)` contributes `a + challenge * (a + b)`.
    #[inline]
    pub fn fold_adjacent_assign(data: &mut [Self], challenge: Self) {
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
}
