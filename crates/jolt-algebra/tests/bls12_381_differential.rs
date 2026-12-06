#![cfg(feature = "bls12-381")]
#![expect(clippy::unwrap_used, reason = "test code")]

use ark_bls12_381::{Fq as ArkFq, Fr as ArkFr};
use ark_ff::{AdditiveGroup, BigInt, BigInteger, Field as ArkField, PrimeField, UniformRand};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use jolt_algebra::bls12_381::{
    Fq, Fr, FrSignedProductAccumulator, FrSmallScalarAccumulator, WideAccumulator,
};
use jolt_algebra::signed::S256;
use jolt_algebra::{Accumulator, CanonicalEncoding, Field, JoltField, Ring, WithAccumulator, Zero};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn maximal_montgomery_representative() -> ArkFr {
    let mut last = ArkFr::MODULUS;
    assert!(!last.sub_with_borrow(&BigInt::from(1u64)));
    ArkFr::new_unchecked(last)
}

#[test]
fn scalar_arithmetic_and_integer_conversions_match_arkworks() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xb15_12381);
    assert_eq!(Fr::MODULUS_BITS, 255);
    assert_eq!(Fr::MODULUS_LIMBS, ArkFr::MODULUS.0);
    assert_eq!(Fr::zero().inverse(), None);
    for _ in 0..500 {
        let a = ArkFr::rand(&mut rng);
        let b = ArkFr::rand(&mut rng);
        let (x, y) = (Fr::from(a), Fr::from(b));
        for (actual, expected) in [
            (x + y, a + b),
            (x - y, a - b),
            (x * y, a * b),
            (-x, -a),
            (x.square(), a.square()),
        ] {
            assert_eq!(ArkFr::from(actual), expected);
        }
        assert_eq!(x.inverse().map(ArkFr::from), a.inverse());
        if !b.is_zero() {
            assert_eq!(ArkFr::from(x / y), a / b);
        }

        let (u64_value, i64_value, u128_value, i128_value) = rng.gen::<(u64, i64, u128, i128)>();
        for (converted, product, scalar) in [
            (
                Fr::from_u64(u64_value),
                x.mul_u64(u64_value),
                ArkFr::from(u64_value),
            ),
            (
                Fr::from_i64(i64_value),
                x.mul_i64(i64_value),
                ArkFr::from(i64_value),
            ),
            (
                Fr::from_u128(u128_value),
                x.mul_u128(u128_value),
                ArkFr::from(u128_value),
            ),
            (
                Fr::from_i128(i128_value),
                x.mul_i128(i128_value),
                ArkFr::from(i128_value),
            ),
        ] {
            assert_eq!(ArkFr::from(converted), scalar);
            assert_eq!(ArkFr::from(product), a * scalar);
        }
    }
}

#[test]
fn scalar_products_at_maximal_montgomery_representatives() {
    let a = maximal_montgomery_representative();
    let x = Fr::from(a);
    for scalar in [0, 1, 2, 1 << 63, u64::MAX - 1, u64::MAX] {
        assert_eq!(ArkFr::from(x.mul_u64(scalar)), a * ArkFr::from(scalar));
        assert_eq!(
            ArkFr::from(x.mul_u128(u128::from(scalar))),
            a * ArkFr::from(scalar)
        );
    }
    for scalar in [1 << 64, (1 << 64) + 1, u128::MAX - 1, u128::MAX] {
        assert_eq!(ArkFr::from(x.mul_u128(scalar)), a * ArkFr::from(scalar));
    }
    assert_eq!(ArkFr::from(x.mul_i64(i64::MIN)), a * ArkFr::from(i64::MIN));
    assert_eq!(
        ArkFr::from(x.mul_i128(i128::MIN)),
        a * ArkFr::from(i128::MIN)
    );
    assert_eq!(Fr::from_i64(i64::MIN).to_u128_checked(), None);
    assert_eq!(Fr::from_u128(u128::MAX).to_u128_checked(), Some(u128::MAX));
}

#[test]
fn byte_reduction_matches_arkworks() {
    fn check<F: JoltField + Into<A>, A: PrimeField>(rng: &mut ChaCha20Rng) {
        for len in 0..=100 {
            let random: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
            for bytes in [random, vec![u8::MAX; len]] {
                let reduced = F::from_bytes_le_reduced(&bytes);
                assert_eq!(reduced.into(), A::from_le_bytes_mod_order(&bytes));
            }
        }
    }

    let mut rng = ChaCha20Rng::seed_from_u64(31);
    check::<Fr, ArkFr>(&mut rng);
    check::<Fq, ArkFq>(&mut rng);
}

#[test]
fn canonical_and_wire_bytes_match_golden_vectors() {
    fn check<F, A>(golden: &[u8])
    where
        F: JoltField + From<A> + CanonicalSerialize + CanonicalDeserialize,
        A: PrimeField,
    {
        let expected = F::from(-A::ONE);
        assert_eq!(F::NUM_BYTES, golden.len());
        assert_eq!(expected.to_bytes_le_vec(), golden);
        assert_eq!(F::from_bytes_le_checked(golden), Some(expected));
        assert_eq!(F::deserialize_compressed(golden).unwrap(), expected);

        let mut serialized = Vec::new();
        expected.serialize_compressed(&mut serialized).unwrap();
        assert_eq!(serialized, golden);
        let cfg = bincode::config::standard();
        assert_eq!(
            bincode::serde::encode_to_vec(expected, cfg).unwrap(),
            golden
        );
        let (decoded, consumed) = bincode::serde::decode_from_slice::<F, _>(golden, cfg).unwrap();
        assert_eq!((decoded, consumed), (expected, golden.len()));

        let modulus = A::MODULUS.to_bytes_le();
        assert_eq!(F::from_bytes_le_reduced(&modulus), F::zero());
        for bad in [
            modulus.as_slice(),
            &vec![255; golden.len()],
            &golden[..golden.len() - 1],
        ] {
            assert_eq!(F::from_bytes_le_checked(bad), None);
            assert!(F::deserialize_compressed(bad).is_err());
            assert!(bincode::serde::decode_from_slice::<F, _>(bad, cfg).is_err());
        }
    }

    check::<Fr, ArkFr>(
        b"\x00\x00\x00\x00\xff\xff\xff\xff\xfe\x5b\xfe\xff\x02\xa4\xbd\x53\
        \x05\xd8\xa1\x09\x08\xd8\x39\x33\x48\x7d\x9d\x29\x53\xa7\xed\x73",
    );
    check::<Fq, ArkFq>(
        b"\xaa\xaa\xff\xff\xff\xff\xfe\xb9\xff\xff\x53\xb1\xfe\xff\xab\x1e\x24\xf6\xb0\xf6\xa0\xd2\x30\x67\
        \xbf\x12\x85\xf3\x84\x4b\x77\x64\xd7\xac\x4b\x43\xb6\xa7\x1b\x4b\x9a\xe6\x7f\x39\xea\x11\x01\x1a",
    );
}

#[test]
fn wide_accumulator_matches_naive_arkworks_sum() {
    let mut rng = ChaCha20Rng::seed_from_u64(65_536);
    let mut lhs = WideAccumulator::default();
    let mut rhs = WideAccumulator::default();
    let mut expected = ArkFr::ZERO;
    for i in 0..1024 {
        let a = ArkFr::rand(&mut rng);
        let b = ArkFr::rand(&mut rng);
        let acc = if i % 2 == 0 { &mut lhs } else { &mut rhs };
        acc.fmadd(Fr::from(a), Fr::from(b));
        expected += a * b;
    }
    let a = ArkFr::rand(&mut rng);
    rhs.add(Fr::from(a));
    rhs.fmadd_u64(Fr::from(a), u64::MAX);
    rhs.fmadd_u128(Fr::from(a), u128::MAX);
    expected += a + a * ArkFr::from(u64::MAX) + a * ArkFr::from(u128::MAX);
    lhs.merge(rhs);
    assert_eq!(ArkFr::from(lhs.reduce()), expected);
}

#[test]
fn small_scalar_accumulator_reduces_full_width_sums_and_merges() {
    let a = maximal_montgomery_representative();
    let x = Fr::from(a);
    let mut acc = FrSmallScalarAccumulator::default();
    for steps in 1..=12 {
        acc.fmadd_u64(x, u64::MAX);
        acc.fmadd_i64(x, i64::MIN);
        let expected = a * (ArkFr::from(u64::MAX) + ArkFr::from(i64::MIN)) * ArkFr::from(steps);
        assert_eq!(ArkFr::from(acc.reduce()), expected);

        let mut merged = acc;
        merged.merge(acc);
        assert_eq!(ArkFr::from(merged.reduce()), expected.double());
    }
}

#[test]
fn signed_product_accumulator_matches_naive_arkworks_sum() {
    let mut rng = ChaCha20Rng::seed_from_u64(256);
    let mut left = FrSignedProductAccumulator::default();
    let mut right = FrSignedProductAccumulator::default();
    let mut expected = ArkFr::ZERO;
    for i in 0..256 {
        let a = ArkFr::rand(&mut rng);
        let magnitude = if i < 2 { [u64::MAX; 4] } else { rng.gen() };
        let positive = i % 2 != 0;
        let x = Fr::from(a);
        right.fmadd_s256(x, &S256::new(magnitude, positive));
        let m = ArkFr::from_le_bytes_mod_order(&BigInt(magnitude).to_bytes_le());
        expected += a * if positive { m } else { -m };

        left.fmadd_signed_u64(x, u64::MAX, positive);
        let m = ArkFr::from(u64::MAX);
        expected += a * if positive { m } else { -m };

        left.fmadd_i128(x, i128::MIN);
        left.fmadd_i64(x, i64::MIN);
        expected += a * (ArkFr::from(i128::MIN) + ArkFr::from(i64::MIN));
    }
    left.merge(right);
    assert_eq!(ArkFr::from(left.reduce()), expected);
}

#[test]
fn base_field_arithmetic_and_accumulation_match_arkworks() {
    let mut rng = ChaCha20Rng::seed_from_u64(381);
    let mut acc = <Fq as WithAccumulator>::Accumulator::default();
    let mut expected = ArkFq::ZERO;
    assert_eq!(Fq::MODULUS_BITS, 381);
    for _ in 0..100 {
        let a = ArkFq::rand(&mut rng);
        let b = ArkFq::rand(&mut rng);
        let (x, y) = (Fq::from(a), Fq::from(b));
        assert_eq!(ArkFq::from(x + y), a + b);
        assert_eq!(ArkFq::from(x - y), a - b);
        assert_eq!(ArkFq::from(x * y), a * b);
        assert_eq!(ArkFq::from(x.square()), a.square());
        assert_eq!(x.inverse().map(ArkFq::from), a.inverse());
        assert_eq!(x.num_bits(), a.into_bigint().num_bits());
        acc.fmadd(x, y);
        expected += a * b;
    }
    assert_eq!(ArkFq::from(acc.reduce()), expected);
}
