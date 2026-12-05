use super::arithmetic::{Unreduced192, Unreduced64};
use super::f128_backend::ProductSum;
use super::{arithmetic, f128_backend, F128, F192, F64};
use crate::{signed::S256, Accumulator, ExtField};

/// XOR of unreduced degree-at-most-126 product polynomials.
#[derive(Default, Clone, Copy)]
pub struct F64Accumulator(Unreduced64);

/// Sum of `F128` products. On RV64 with `xgf128`, each multiply-add
/// keeps the sum reduced. Other configurations defer reduction.
#[derive(Default, Clone, Copy)]
pub struct F128Accumulator(ProductSum);

/// Unreduced base-field coefficients after folding by `y^3 + y + 1`.
#[derive(Default, Clone, Copy)]
pub struct F192Accumulator(Unreduced192);

// Integer ring maps in characteristic two retain only parity, including signs.
macro_rules! scalar_methods {
    () => {
        #[inline]
        fn fmadd_u8(&mut self, a: Self::Element, b: u8) {
            self.fmadd_bool(a, b & 1 != 0);
        }

        #[inline]
        fn fmadd_u64(&mut self, a: Self::Element, b: u64) {
            self.fmadd_bool(a, b & 1 != 0);
        }

        #[inline]
        fn fmadd_u128(&mut self, a: Self::Element, b: u128) {
            self.fmadd_bool(a, b & 1 != 0);
        }

        #[inline]
        fn fmadd_i64(&mut self, a: Self::Element, b: i64) {
            self.fmadd_bool(a, b & 1 != 0);
        }

        #[inline]
        fn fmadd_i128(&mut self, a: Self::Element, b: i128) {
            self.fmadd_bool(a, b & 1 != 0);
        }

        #[inline]
        fn fmadd_signed_u64(&mut self, a: Self::Element, magnitude: u64, _is_positive: bool) {
            self.fmadd_u64(a, magnitude);
        }

        #[inline]
        fn fmadd_s256(&mut self, a: Self::Element, scalar: &S256) {
            self.fmadd_u64(a, scalar.magnitude_limbs()[0]);
        }
    };
}

impl Accumulator for F64Accumulator {
    type Element = F64;

    #[inline]
    fn add(&mut self, value: F64) {
        self.0 ^= arithmetic::embed64(value.to_raw());
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.0 ^= other.0;
    }

    #[inline]
    fn reduce(self) -> F64 {
        F64::from_raw(arithmetic::reduce_accumulator64(self.0))
    }

    #[inline]
    fn fmadd(&mut self, a: F64, b: F64) {
        self.0 ^= arithmetic::product64(a.to_raw(), b.to_raw());
    }

    scalar_methods!();
}

impl F128Accumulator {
    /// Adds the product with the degree-below-64 polynomial whose
    /// coefficients are the bits of `word`. Unlike `Accumulator::fmadd_u64`,
    /// this uses every bit, rather than the integer scalar's parity.
    /// Subsequent operations and reduction agree with `fmadd(a, F128::from_raw(word as u128))`.
    /// The carry-less backends compute two limb products, batching them into
    /// one vector instruction where the target permits.
    #[inline]
    pub fn fmadd_word(&mut self, a: F128, word: u64) {
        #[cfg(feature = "binary-mul-count")]
        F128::count_product(3);
        self.0 = f128_backend::accumulate128_word(self.0, a.to_raw(), word);
    }
}

impl Accumulator for F128Accumulator {
    type Element = F128;

    #[inline]
    fn add(&mut self, value: F128) {
        self.merge(Self(f128_backend::embed128(value.to_raw())));
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        #[cfg(feature = "binary-mul-count")]
        F128::count_addition(1);
        self.0 = f128_backend::merge128(self.0, other.0);
    }

    #[inline]
    fn reduce(self) -> F128 {
        F128::from_raw(f128_backend::reduce128(self.0))
    }

    #[inline]
    fn fmadd(&mut self, a: F128, b: F128) {
        #[cfg(feature = "binary-mul-count")]
        F128::count_product(1);
        self.0 = f128_backend::accumulate128(self.0, a.to_raw(), b.to_raw());
    }

    scalar_methods!();
}

impl Accumulator for F192Accumulator {
    type Element = F192;

    #[inline]
    fn add(&mut self, value: F192) {
        self.merge(Self(arithmetic::embed192(std::array::from_fn(|i| {
            value.base_coefficient(i).to_raw()
        }))));
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        for (word, other) in self.0.iter_mut().zip(other.0) {
            *word ^= other;
        }
    }

    #[inline]
    fn reduce(self) -> F192 {
        let coefficients = arithmetic::reduce192(self.0);
        F192::from_base_fn(|i| F64::from_raw(coefficients[i]))
    }

    #[inline]
    fn fmadd(&mut self, a: F192, b: F192) {
        self.merge(Self(arithmetic::product192(
            std::array::from_fn(|i| a.base_coefficient(i).to_raw()),
            std::array::from_fn(|i| b.base_coefficient(i).to_raw()),
        )));
    }

    scalar_methods!();
}
