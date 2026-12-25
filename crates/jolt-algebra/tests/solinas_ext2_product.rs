#![cfg(feature = "solinas")]

use jolt_algebra::{Ext2, Field, Prime64Offset59 as F, Ring};
use std::hint::black_box;

#[test]
fn fp64_ext2_product_and_dot_product() {
    const P: u64 = u64::MAX - 58;
    type E = Ext2<F>;
    let element = |[a, b]: [u64; 2]| E::new(F::from_u64(a), F::from_u64(b));

    // In F[u]/(u² - 2), the first four products need a final subtraction
    // in just one coordinate, first with a zero high word, then with a carry.
    let cases = [
        ([P - 1, 1], [1, 2], [3, P - 1]),
        ([1, P - 1], [1, 1], [P - 1, 0]),
        ([P - 10, 1], [P - 10, 1], [102, P - 20]),
        ([P - 10, 1], [1, P - 10], [P - 30, 101]),
        ([P - 1, P - 1], [P - 1, P - 1], [3, 2]),
        ([P / 2, 1], [1, 3], [P / 2 + 6, P / 2]),
    ];
    let lhs = cases.map(|(a, _, _)| element(a));
    let rhs = cases.map(|(_, b, _)| element(b));

    // Keep operands and slice lengths opaque so LLVM sees the runtime dot-product loop.
    let dot = E::dot_product(black_box(&lhs[..]), black_box(&rhs[..]));
    assert_eq!(
        dot.coeffs.map(F::to_canonical_u64),
        [P / 2 + 83, P / 2 + 82]
    );

    for (a, b, expected) in cases {
        let product = black_box(element(a)) * black_box(element(b));
        assert_eq!(
            product.coeffs.map(F::to_canonical_u64),
            expected,
            "{a:?} * {b:?}"
        );
    }
}
