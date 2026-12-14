use super::{
    accumulator::{F128Accumulator, F192Accumulator, F64Accumulator},
    portable, F128, F192, F64,
};
#[cfg(binary_clmul)]
use super::{arch::NativeWord, kernels, word::Word};
use crate::{Accumulator, ExtField, WithAccumulator};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_core::RngCore;

// CI CPUs all have a carry-less multiply, so nothing else runs the fallback.
#[test]
fn carryless_product_matches_shift_fallback() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x6269_6e61_7279_0013);
    let boundaries = [0, 1, 1 << 63, u64::MAX];
    for (a, b) in boundaries
        .into_iter()
        .flat_map(|a| boundaries.map(|b| (a, b)))
        .chain((0..10_000).map(|_| (rng.next_u64(), rng.next_u64())))
    {
        assert_eq!(portable::product64(a, b), portable::shift_product64(a, b));
    }
}

#[test]
fn kernel_matches_portable() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x6269_6e61_7279_0012);
    let boundaries64 = [0, 1, 1 << 63, u64::MAX];
    let mut acc64 = F64Accumulator::default();
    let mut expected64 = 0;
    for (i, (a, b)) in boundaries64
        .into_iter()
        .flat_map(|a| boundaries64.map(|b| (a, b)))
        .chain((0..10_000).map(|_| (rng.next_u64(), rng.next_u64())))
        .enumerate()
    {
        if i < 1000 {
            acc64.fmadd(F64::from_raw(a), F64::from_raw(b));
            expected64 ^= portable::multiply64(a, b);
        }
        assert_eq!(portable::reduce64(portable::embed64(a)), a);
        #[cfg(binary_clmul)]
        let product = portable::product64(a, b);
        #[cfg(binary_clmul)]
        {
            assert_eq!(
                kernels::canonical64(kernels::embed64(a)),
                portable::embed64(a)
            );
            assert_eq!(kernels::canonical64(kernels::product64(a, b)), product);
            assert_eq!(
                kernels::reduce64(kernels::product64(a, b)),
                portable::multiply64(a, b)
            );
            assert_eq!(
                kernels::reduce_accumulator64(kernels::product64(a, b)),
                portable::multiply64(a, b)
            );
            assert_eq!(kernels::multiply64(a, b), portable::multiply64(a, b));
            assert_eq!(kernels::square64(a), portable::square64(a));
        }
    }

    assert_eq!(acc64.reduce().to_raw(), expected64);

    let boundaries128 = [0, 1, 1 << 127, u128::MAX];
    let mut acc128 = F128Accumulator::default();
    let mut expected128 = 0;
    for (i, (a, b)) in boundaries128
        .into_iter()
        .flat_map(|a| boundaries128.map(|b| (a, b)))
        .chain((0..10_000).map(|_| {
            let [a0, a1, b0, b1] = std::array::from_fn(|_| rng.next_u64());
            (
                u128::from(a0) | (u128::from(a1) << 64),
                u128::from(b0) | (u128::from(b1) << 64),
            )
        }))
        .enumerate()
    {
        if i < 1000 {
            acc128.fmadd(F128::from_raw(a), F128::from_raw(b));
            expected128 ^= portable::multiply128(a, b);
        }
        assert_eq!(portable::reduce128(portable::embed128(a)), a);
        let product = portable::product128(a, b);
        assert_eq!(portable::accumulate128([0; 2], a, b), product);
        #[cfg(binary_clmul)]
        {
            assert_eq!(
                kernels::canonical128(kernels::embed128(a)),
                portable::embed128(a)
            );
            assert_eq!(kernels::canonical128(kernels::product128(a, b)), product);
            assert_eq!(
                kernels::canonical128(kernels::accumulate128(Default::default(), a, b)),
                product
            );
            for (raw, reduced) in kernels::variants128(a, b) {
                assert_eq!(raw, product);
                for value in reduced {
                    assert_eq!(value, portable::multiply128(a, b));
                }
            }
            assert_eq!(
                kernels::reduce128(kernels::product128(a, b)),
                portable::multiply128(a, b)
            );
            assert_eq!(kernels::multiply128(a, b), portable::multiply128(a, b));
            assert_eq!(kernels::square128(a), portable::square128(a));
        }
    }

    assert_eq!(acc128.reduce().to_raw(), expected128);

    let boundaries192 = [[0; 3], [1, 0, 0], [0, 0, 1 << 63], [u64::MAX; 3]];
    let mut acc192 = F192Accumulator::default();
    let mut expected192 = [0; 3];
    for (i, (a, b)) in boundaries192
        .into_iter()
        .flat_map(|a| boundaries192.map(|b| (a, b)))
        .chain((0..10_000).map(|_| {
            (
                std::array::from_fn(|_| rng.next_u64()),
                std::array::from_fn(|_| rng.next_u64()),
            )
        }))
        .enumerate()
    {
        if i < 1000 {
            acc192.fmadd(
                F192::from_base_fn(|i| F64::from_raw(a[i])),
                F192::from_base_fn(|i| F64::from_raw(b[i])),
            );
            for (word, product) in expected192.iter_mut().zip(portable::multiply192(a, b)) {
                *word ^= product;
            }
        }
        assert_eq!(portable::reduce192(portable::embed192(a)), a);
        #[cfg(binary_clmul)]
        let product = portable::product192(a, b);
        #[cfg(binary_clmul)]
        {
            assert_eq!(
                kernels::canonical192(kernels::embed192(a)),
                portable::embed192(a)
            );
            assert_eq!(kernels::canonical192(kernels::product192(a, b)), product);
            assert_eq!(
                kernels::reduce192(kernels::product192(a, b)),
                portable::multiply192(a, b)
            );
            assert_eq!(kernels::multiply192(a, b), portable::multiply192(a, b));
            assert_eq!(kernels::square192(a), portable::square192(a));
        }
    }
    assert_eq!(
        acc192.reduce(),
        F192::from_base_fn(|i| F64::from_raw(expected192[i]))
    );

    // (2^64-1)*0x1b = (0x9<<64)^0x9 and 0x9*0x1b = 0xc3 in GF(2)[x].
    let all64 = 0xffff_ffff_ffff_ff35;
    // (2^128-1)*0x87 = (0x7d<<128)^0x7d and 0x7d*0x87 = 0x3ff3.
    let all128 = 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_c071;
    assert_eq!(portable::reduce64(u128::MAX), all64);
    assert_eq!(portable::reduce_accumulator64(u128::MAX), all64);
    assert_eq!(portable::reduce128([u128::MAX; 2]), all128);
    assert_eq!(portable::reduce192([u128::MAX; 3]), [all64; 3]);
    #[cfg(binary_clmul)]
    {
        let ones = NativeWord::from_u128(u128::MAX);
        assert_eq!(kernels::reduce64(ones.into_unreduced64()), all64);
        assert_eq!(
            kernels::reduce_accumulator64(ones.into_unreduced64()),
            all64
        );
        for value in kernels::reductions128([ones, NativeWord::from_u64(0), ones]) {
            assert_eq!(value, all128);
        }
        assert_eq!(kernels::reduce192([ones; 3]), [all64; 3]);
        let storage_ones = [ones; 3];
        // The overlapping middle 128 bits cancel when all three words are ones.
        let outer_ones = [
            0x0000_0000_0000_0000_ffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff_0000_0000_0000_0000,
        ];
        assert_eq!(kernels::canonical128(storage_ones), outer_ones);
        for value in kernels::reductions128(storage_ones) {
            assert_eq!(value, portable::reduce128(outer_ones));
        }
    }
}

#[test]
fn concrete_accumulator_types() {
    fn assert_types<F, A>()
    where
        F: WithAccumulator<
            Accumulator = A,
            SmallScalarAccumulator = A,
            SignedProductAccumulator = A,
        >,
        A: Accumulator<Element = F>,
    {
    }

    assert_types::<F64, F64Accumulator>();
    assert_types::<F128, F128Accumulator>();
    assert_types::<F192, F192Accumulator>();
}

#[test]
fn f128_word_products_match_full_polynomial_products() {
    let top = F128::from_raw(1 << 127);
    let top_square = 0xc000_0000_0000_0000_0000_0000_0000_1067;
    let mut single = F128Accumulator::default();
    single.fmadd_word(top, 1 << 63);
    assert_eq!(single.reduce().to_raw(), 0x87 << 62);

    for shift in [0, 64] {
        let field = F128::from_raw(1u128 << shift);
        for bit in 0..64 {
            let word = 1u64 << bit;
            let expected = u128::from(word) << shift;
            assert_eq!(field.mul_word(word).to_raw(), expected);

            let mut single = F128Accumulator::default();
            single.fmadd_word(field, word);
            assert_eq!(single.reduce().to_raw(), expected);

            let mut mixed = F128Accumulator::default();
            mixed.fmadd(top, top);
            mixed.fmadd_word(field, word);
            assert_eq!(mixed.reduce().to_raw(), top_square ^ expected);
        }
    }

    let mut rng = ChaCha20Rng::seed_from_u64(0x776f_7264_0012);
    let values = [0, u128::MAX]
        .into_iter()
        .chain((0..128).map(|bit| 1u128 << bit))
        .chain((0..256).map(|_| u128::from(rng.next_u64()) | (u128::from(rng.next_u64()) << 64)));
    let mut accumulator = F128Accumulator::default();
    let mut expected_sum = 0;
    for a in values {
        let field = F128::from_raw(a);
        assert_eq!(field.mul_x().to_raw(), portable::multiply128(a, 2));
        for word in [0, 1, 2, 1 << 63, u64::MAX] {
            let expected = portable::multiply128(a, u128::from(word));
            assert_eq!(field.mul_word(word).to_raw(), expected);
            assert_eq!(portable::multiply128_word(a, word), expected);
            accumulator.fmadd_word(field, word);
            expected_sum ^= expected;
            assert_eq!(accumulator.reduce().to_raw(), expected_sum);
        }
    }
    let mut other = F128Accumulator::default();
    other.fmadd(top, F128::from_raw(2));
    other.add(F128::from_raw(1));
    accumulator.merge(other);
    assert_eq!(accumulator.reduce().to_raw(), expected_sum ^ 0x86);
}

#[test]
fn f128_raw_slice_preserves_coefficient_order() {
    let raw = [0, 1, 1 << 127, u128::MAX];
    let fields = raw.map(F128::from_raw);
    assert_eq!(F128::as_raw_slice(&fields[1..]), &raw[1..]);
    assert_eq!(F128::as_raw_slice(&[]), [0u128; 0]);
}

#[test]
fn f128_exhaustive_basis_products_and_reduction_edge_cases() {
    use super::reduction::affine_matrix;

    // Cross-64-bit-lane carry, top-bit modulus fold, and second overflow fold.
    assert_eq!(
        (F128::from_raw(1u128 << 63) * F128::from_raw(2)).to_raw(),
        1u128 << 64
    );
    assert_eq!(
        (F128::from_raw(1u128 << 127) * F128::from_raw(2)).to_raw(),
        0x87
    );
    assert_eq!(
        (F128::from_raw(1u128 << 127) * F128::from_raw(1u128 << 127)).to_raw(),
        0xc000_0000_0000_0000_0000_0000_0000_1067
    );

    // Emulates `vgf2p8affineqb` on one 64-bit lane to verify the AVX-512 GFNI
    // tail reduction algebra on every platform (including ARM64).
    let gf2p8affine = |lane: u64, matrix: u64| -> u64 {
        let mut out = 0u64;
        for byte_idx in 0..8 {
            let x = ((lane >> (8 * byte_idx)) & 0xff) as u8;
            let mut y = 0u8;
            for bit in 0..8 {
                let row = ((matrix >> ((7 - bit) * 8)) & 0xff) as u8;
                let parity = (x & row).count_ones() & 1;
                y |= (parity as u8) << bit;
            }
            out |= u64::from(y) << (8 * byte_idx);
        }
        out
    };
    let mat_lo = affine_matrix::<true>(0, 0);
    let mat_hi = affine_matrix::<true>(0, 8);
    let gfni_mul_add_precomputed = |addend: u128, rhs: u128, scalar: u128| -> u128 {
        let u = super::reduction::reduce128([scalar << 64, scalar >> 64]);
        let (r_lo, r_hi) = (rhs as u64, (rhs >> 64) as u64);
        let (t_lo, t_hi) = (scalar as u64, (scalar >> 64) as u64);
        let (u_lo, u_hi) = (u as u64, (u >> 64) as u64);
        let low = addend ^ portable::product64(r_lo, t_lo) ^ portable::product64(r_hi, u_lo);
        let mid = portable::product64(r_lo, t_hi) ^ portable::product64(r_hi, u_hi);
        let mid_lo = mid as u64;
        let mid_hi = (mid >> 64) as u64;
        let img_lo = gf2p8affine(mid_hi, mat_lo);
        let img_hi = gf2p8affine(mid_hi, mat_hi);
        let lo_and_mid_lo = u128::from(img_lo) | (u128::from(mid_lo) << 64);
        let carry = u128::from(img_hi << 8) | (u128::from(img_hi >> 56) << 64);
        low ^ lo_and_mid_lo ^ carry
    };

    for i in 0..128 {
        let a = 1u128 << i;
        let af = F128::from_raw(a);
        for j in 0..128 {
            let b = 1u128 << j;
            let expected = portable::multiply128(a, b);
            assert_eq!((af * F128::from_raw(b)).to_raw(), expected);
            let addend = a ^ b;
            assert_eq!(gfni_mul_add_precomputed(addend, a, b), addend ^ expected);
            #[cfg(binary_clmul)]
            {
                let product = portable::product128(a, b);
                for (raw, reduced) in kernels::variants128(a, b) {
                    assert_eq!(raw, product);
                    for value in reduced {
                        assert_eq!(value, expected);
                    }
                }
                let scalar = kernels::PrecomputedScalar128::new(b);
                let res = scalar
                    .mul_add_word(NativeWord::from_u128(addend), NativeWord::from_u128(a))
                    .to_u128();
                assert_eq!(res, addend ^ expected);
            }
        }
    }
}
