//! Selects the `F128` arithmetic and product sum for the target.

#[cfg(all(
    target_arch = "riscv64",
    feature = "xgf128",
    feature = "f128-external-mul"
))]
compile_error!("xgf128 and f128-external-mul cannot be enabled together on riscv64");

#[cfg(not(all(target_arch = "riscv64", feature = "xgf128")))]
pub(super) use super::arithmetic::{
    accumulate128, accumulate128_word, embed128, multiply128, multiply128_word, reduce128,
    square128, Unreduced128 as ProductSum,
};
#[cfg(all(target_arch = "riscv64", feature = "xgf128"))]
pub(super) use reduced::{
    accumulate128, accumulate128_word, embed128, merge128, multiply128, multiply128_word,
    reduce128, square128, ProductSum,
};

#[cfg(not(all(target_arch = "riscv64", feature = "xgf128")))]
#[inline]
pub(super) fn merge128(mut sum: ProductSum, other: ProductSum) -> ProductSum {
    for (word, other) in sum.iter_mut().zip(other) {
        *word ^= other;
    }
    sum
}

#[cfg(any(
    all(test, not(target_arch = "riscv64")),
    all(target_arch = "riscv64", feature = "xgf128")
))]
mod reduced {
    #[cfg(not(target_arch = "riscv64"))]
    use crate::binary::portable;
    #[cfg(target_arch = "riscv64")]
    use jolt_platform::gf128::{self, Gf128};

    // Reduction is F2-linear, so XORing reduced products gives the same
    // field element as reducing the XOR of wide products.
    pub(in crate::binary) type ProductSum = u128;

    #[cfg(target_arch = "riscv64")]
    #[inline]
    pub(in crate::binary) fn multiply128(left: u128, right: u128) -> u128 {
        gf128::mul(Gf128::from_raw(left), Gf128::from_raw(right)).to_raw()
    }

    #[cfg(target_arch = "riscv64")]
    #[inline]
    pub(in crate::binary) fn square128(value: u128) -> u128 {
        gf128::square(Gf128::from_raw(value)).to_raw()
    }

    #[cfg(target_arch = "riscv64")]
    #[inline]
    pub(in crate::binary) fn multiply128_word(value: u128, word: u64) -> u128 {
        multiply128(value, u128::from(word))
    }

    #[inline]
    pub(in crate::binary) fn embed128(value: u128) -> ProductSum {
        value
    }

    #[inline]
    pub(in crate::binary) fn reduce128(sum: ProductSum) -> u128 {
        sum
    }

    #[inline]
    pub(in crate::binary) fn merge128(left: ProductSum, right: ProductSum) -> ProductSum {
        left ^ right
    }

    #[inline]
    pub(in crate::binary) fn accumulate128(sum: ProductSum, left: u128, right: u128) -> ProductSum {
        #[cfg(target_arch = "riscv64")]
        {
            gf128::mul_add(
                Gf128::from_raw(sum),
                Gf128::from_raw(left),
                Gf128::from_raw(right),
            )
            .to_raw()
        }
        #[cfg(not(target_arch = "riscv64"))]
        merge128(sum, portable::multiply128(left, right))
    }

    #[inline]
    pub(in crate::binary) fn accumulate128_word(
        sum: ProductSum,
        value: u128,
        word: u64,
    ) -> ProductSum {
        accumulate128(sum, value, u128::from(word))
    }

    #[cfg(all(test, not(target_arch = "riscv64")))]
    mod tests {
        use super::{accumulate128, accumulate128_word, embed128, merge128, reduce128};
        use crate::binary::{F128Accumulator, F128};
        use crate::Accumulator;
        use rand::SeedableRng;
        use rand_chacha::ChaCha20Rng;
        use rand_core::RngCore;

        #[test]
        fn reduced_accumulation_matches_wide_accumulation() {
            let mut rng = ChaCha20Rng::seed_from_u64(128);
            let mut random_coefficients =
                || u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64);
            let edges = [0, 1, 2, 1 << 63, 1 << 64, 1 << 127, u128::MAX];
            let pairs = edges
                .into_iter()
                .flat_map(|left| edges.map(|right| (left, right)))
                .chain((0..256).map(|_| (random_coefficients(), random_coefficients())));

            let mut reduced = 0;
            let mut wide = F128Accumulator::default();
            for (left, right) in pairs {
                reduced = accumulate128(reduced, left, right);
                wide.fmadd(F128::from_raw(left), F128::from_raw(right));
                assert_eq!(reduce128(reduced), wide.reduce().to_raw());

                let word = right as u64;
                let mut wide_term = F128Accumulator::default();
                wide_term.add(F128::from_raw(right));
                wide_term.fmadd_word(F128::from_raw(left), word);
                let reduced_term = accumulate128_word(embed128(right), left, word);
                assert_eq!(reduce128(reduced_term), wide_term.reduce().to_raw());

                reduced = merge128(reduced, reduced_term);
                wide.merge(wide_term);
                assert_eq!(reduce128(reduced), wide.reduce().to_raw());
            }
        }
    }
}
