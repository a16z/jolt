#![expect(clippy::unwrap_used, reason = "fixed-size test harness outputs")]

use super::{
    forward_ntt64, pointwise_builder::PointwiseDot64, pointwise_dot64,
    sequence_builder::ForwardNtt64, DEGREE, DOT_PRODUCTS,
};
use jolt_inlines_sdk::{
    assert_edge_cases_match_reference, assert_random_cases_match_reference, InlineReference,
    InlineSpec,
};
use rand::RngCore;
use tracer::emulator::mmu::DRAM_BASE;
use tracer::utils::inline_test_harness::{InlineMemoryLayout, InlineTestHarness};

const P: i64 = 998_244_353;
const R: i64 = (1i64 << 32) % P;

fn pow(mut a: i64, mut n: usize) -> i64 {
    let mut result = 1;
    while n != 0 {
        if n & 1 != 0 {
            result = result * a % P;
        }
        a = a * a % P;
        n >>= 1;
    }
    result
}

fn parameters() -> ([i32; DEGREE], [i32; DEGREE], i32) {
    let root = pow(3, (P as usize - 1) / (2 * DEGREE));
    let center = |a: i64| if a > P / 2 { (a - P) as i32 } else { a as i32 };
    let psi = core::array::from_fn(|i| center(pow(root, i) * R % P));
    let mut twiddles = [0; DEGREE];
    for stage in 0..6 {
        let len = 1 << stage;
        for j in 0..len {
            twiddles[len - 1 + j] = center(pow(root, DEGREE / len * j) * R % P);
        }
    }
    let mut inverse = 1i32;
    for _ in 0..5 {
        inverse = inverse.wrapping_mul(2i32.wrapping_sub((P as i32).wrapping_mul(inverse)));
    }
    (psi, twiddles, inverse)
}

impl InlineReference for ForwardNtt64 {
    type Input = [i32; DEGREE];
    type Output = [i32; DEGREE];

    fn reference(state: &Self::Input) -> Self::Output {
        let root = pow(3, (P as usize - 1) / (2 * DEGREE));
        core::array::from_fn(|i| {
            let frequency = i.reverse_bits() >> (usize::BITS - 6);
            let point = pow(root, 2 * frequency + 1);
            state.iter().enumerate().fold(0i64, |sum, (j, a)| {
                (sum + i64::from(*a) * pow(point, j)).rem_euclid(P)
            }) as i32
        })
    }
}

impl InlineSpec for ForwardNtt64 {
    fn edge_cases() -> impl IntoIterator<Item = Self::Input> {
        let mut impulse = [0; DEGREE];
        impulse[0] = R as i32;
        [
            [0; DEGREE],
            impulse,
            [P as i32 - 1; DEGREE],
            [1 - P as i32; DEGREE],
            core::array::from_fn(|i| {
                if i & 1 == 0 {
                    P as i32 - 1
                } else {
                    1 - P as i32
                }
            }),
        ]
    }
    fn random(rng: &mut impl RngCore) -> Self::Input {
        core::array::from_fn(|_| (rng.next_u32() as i64 % (2 * P - 1) - P + 1) as i32)
    }
    fn harness() -> InlineTestHarness {
        InlineTestHarness::new(InlineMemoryLayout::single_input(
            24 + 2 * DEGREE * 4,
            DEGREE * 4,
        ))
    }
    fn load(h: &mut InlineTestHarness, state: &Self::Input) {
        let (psi, twiddles, pinv) = parameters();
        let mut words = vec![
            DRAM_BASE + 24,
            DRAM_BASE + 24 + DEGREE as u64 * 4,
            P as u64 | (u64::from(pinv as u32) << 32),
        ];
        for table in [psi, twiddles] {
            for pair in table.as_chunks::<2>().0 {
                words.push(u64::from(pair[0] as u32) | (u64::from(pair[1] as u32) << 32));
            }
        }
        h.load_input64(&words);
        h.load_state32(&state.map(|a| a as u32));
    }
    fn read(h: &mut InlineTestHarness) -> Self::Output {
        h.read_output32(DEGREE)
            .into_iter()
            .map(|a| i64::from(a as i32).rem_euclid(P) as i32)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
}

#[test]
fn expanded_ntt_matches_direct_dft() {
    assert_edge_cases_match_reference::<ForwardNtt64>();
    assert_random_cases_match_reference::<ForwardNtt64>(0x004e_5454, 16);
}

#[test]
fn portable_ntt_matches_direct_dft() {
    let (psi, twiddles, pinv) = parameters();
    for state in ForwardNtt64::edge_cases() {
        let mut actual = state;
        forward_ntt64(&mut actual, &psi, &twiddles, P as i32, pinv);
        assert_eq!(
            actual.map(|a| i64::from(a).rem_euclid(P) as i32),
            ForwardNtt64::reference(&state)
        );
    }
}

#[test]
fn expanded_ntt_preserves_wrapping_word_semantics() {
    use tracer::instruction::RISCVTrace;
    let (psi, twiddles, pinv) = parameters();
    for state in [
        [i32::MIN; DEGREE],
        [i32::MAX; DEGREE],
        core::array::from_fn(|i| if i & 1 == 0 { i32::MIN } else { i32::MAX }),
    ] {
        let mut expected = state;
        forward_ntt64(&mut expected, &psi, &twiddles, P as i32, pinv);
        let mut harness = ForwardNtt64::harness();
        harness.setup_registers();
        ForwardNtt64::load(&mut harness, &state);
        let mut rows = Vec::new();
        ForwardNtt64::instruction().trace(&mut harness.cpu, Some(&mut rows));
        let actual = harness
            .read_output32(DEGREE)
            .into_iter()
            .map(|x| x as i32)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }
}

#[derive(Debug, Clone)]
pub struct DotInput {
    acc: [i32; DEGREE],
    lhs: [[i32; DEGREE]; DOT_PRODUCTS],
    rhs: [[i32; DEGREE]; DOT_PRODUCTS],
}

impl InlineReference for PointwiseDot64 {
    type Input = DotInput;
    type Output = [i32; DEGREE];

    fn reference(input: &Self::Input) -> Self::Output {
        let inverse = pow(R, P as usize - 2);
        core::array::from_fn(|lane| {
            input
                .lhs
                .iter()
                .zip(&input.rhs)
                .fold(i64::from(input.acc[lane]), |sum, (a, b)| {
                    (sum + (i64::from(a[lane]) * i64::from(b[lane]) % P) * inverse % P)
                        .rem_euclid(P)
                }) as i32
        })
    }
}

impl InlineSpec for PointwiseDot64 {
    fn edge_cases() -> impl IntoIterator<Item = Self::Input> {
        [0, 1, P as i32 - 1].map(|value| DotInput {
            acc: [P as i32 - 1; DEGREE],
            lhs: [[value; DEGREE]; DOT_PRODUCTS],
            rhs: [[value; DEGREE]; DOT_PRODUCTS],
        })
    }
    fn random(rng: &mut impl RngCore) -> Self::Input {
        DotInput {
            acc: core::array::from_fn(|_| (u64::from(rng.next_u32()) % P as u64) as i32),
            lhs: core::array::from_fn(|_| {
                core::array::from_fn(|_| (u64::from(rng.next_u32()) % P as u64) as i32)
            }),
            rhs: core::array::from_fn(|_| {
                core::array::from_fn(|_| (u64::from(rng.next_u32()) % P as u64) as i32)
            }),
        }
    }
    fn harness() -> InlineTestHarness {
        InlineTestHarness::new(InlineMemoryLayout::single_input(
            (2 * DOT_PRODUCTS + 1) * 8 + 2 * DOT_PRODUCTS * DEGREE * 4,
            DEGREE * 4,
        ))
    }
    fn load(h: &mut InlineTestHarness, input: &Self::Input) {
        let (_, _, pinv) = parameters();
        let data = DRAM_BASE + (2 * DOT_PRODUCTS + 1) as u64 * 8;
        let mut words = (0..2 * DOT_PRODUCTS)
            .map(|i| data + (i * DEGREE * 4) as u64)
            .collect::<Vec<_>>();
        words.push(P as u64 | (u64::from(pinv as u32) << 32));
        for row in input.lhs.iter().chain(&input.rhs) {
            for pair in row.as_chunks::<2>().0 {
                words.push(u64::from(pair[0] as u32) | (u64::from(pair[1] as u32) << 32));
            }
        }
        h.load_input64(&words);
        h.load_state32(&input.acc.map(|a| a as u32));
    }
    fn read(h: &mut InlineTestHarness) -> Self::Output {
        h.read_output32(DEGREE)
            .into_iter()
            .map(|a| a as i32)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
}

#[test]
fn expanded_pointwise_dot_matches_modular_relation() {
    assert_edge_cases_match_reference::<PointwiseDot64>();
    assert_random_cases_match_reference::<PointwiseDot64>(0x0044_4f54, 16);
}

#[test]
fn portable_pointwise_dot_matches_modular_relation() {
    let (_, _, pinv) = parameters();
    for input in PointwiseDot64::edge_cases() {
        let mut actual = input.acc;
        pointwise_dot64(
            &mut actual,
            input.lhs.each_ref(),
            input.rhs.each_ref(),
            P as i32,
            pinv,
        );
        assert_eq!(actual, PointwiseDot64::reference(&input));
    }
}

#[test]
fn expanded_pointwise_dot_preserves_wrapping_word_semantics() {
    use tracer::instruction::RISCVTrace;
    let (_, _, pinv) = parameters();
    for value in [i32::MIN, i32::MAX] {
        let input = DotInput {
            acc: [value; DEGREE],
            lhs: [[value; DEGREE]; DOT_PRODUCTS],
            rhs: [[value; DEGREE]; DOT_PRODUCTS],
        };
        let mut expected = input.acc;
        pointwise_dot64(
            &mut expected,
            input.lhs.each_ref(),
            input.rhs.each_ref(),
            P as i32,
            pinv,
        );
        let mut harness = PointwiseDot64::harness();
        harness.setup_registers();
        PointwiseDot64::load(&mut harness, &input);
        let mut rows = Vec::new();
        PointwiseDot64::instruction().trace(&mut harness.cpu, Some(&mut rows));
        assert_eq!(PointwiseDot64::read(&mut harness), expected);
    }
}

mod ntt256 {
    use super::super::{
        forward_ntt256, inverse_ntt256,
        ntt256::{portable_forward, portable_inverse},
        ntt256_builder::{ForwardNtt256, InverseNtt256},
        Ntt256Table, NTT256_DEGREE,
    };
    use jolt_inlines_sdk::{
        assert_edge_cases_match_reference, assert_random_cases_match_reference, InlineReference,
        InlineSpec,
    };
    use rand::{rngs::StdRng, RngCore, SeedableRng};
    use tracer::instruction::RISCVTrace;
    use tracer::utils::inline_test_harness::{InlineMemoryLayout, InlineTestHarness};

    const Q: i64 = 8_380_417;
    const ZETA: i64 = 1753;
    const R: i64 = (1i64 << 32) % Q;
    const TABLE: Ntt256Table = Ntt256Table::new(Q as u32, ZETA as u32);

    type Poly = [i32; NTT256_DEGREE];

    fn pow(mut a: i64, mut n: i64) -> i64 {
        let mut result = 1;
        a = a.rem_euclid(Q);
        while n != 0 {
            if n & 1 != 0 {
                result = result * a % Q;
            }
            a = a * a % Q;
            n >>= 1;
        }
        result
    }

    /// FIPS 204 evaluation point of NTT slot `i`.
    fn point(i: usize) -> i64 {
        pow(ZETA, 2 * i64::from((i as u8).reverse_bits()) + 1)
    }

    fn evaluate(coefficients: impl Iterator<Item = i64>, x: i64) -> i64 {
        let mut power = 1;
        let mut sum = 0;
        for a in coefficients {
            sum = (sum + a.rem_euclid(Q) * power) % Q;
            power = power * x % Q;
        }
        sum
    }

    fn harness() -> InlineTestHarness {
        InlineTestHarness::new(InlineMemoryLayout::single_input(
            size_of::<Ntt256Table>(),
            NTT256_DEGREE * 4,
        ))
    }

    fn load(h: &mut InlineTestHarness, state: &Poly) {
        let mut words: Vec<u64> = TABLE
            .zetas
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u64::from(pair[0] as u32) | (u64::from(pair[1] as u32) << 32))
            .collect();
        words.push(TABLE.p as u32 as u64 | (u64::from(TABLE.pinv as u32) << 32));
        words.push(
            TABLE.forward_scale as u32 as u64 | (u64::from(TABLE.inverse_scale as u32) << 32),
        );
        h.load_input64(&words);
        h.load_state32(&state.map(|a| a as u32));
    }

    fn read(h: &mut InlineTestHarness) -> Poly {
        let words = h.read_output32(NTT256_DEGREE);
        core::array::from_fn(|i| words[i] as i32)
    }

    fn canonical(rng: &mut impl RngCore) -> Poly {
        core::array::from_fn(|_| (u64::from(rng.next_u32()) % Q as u64) as i32)
    }

    impl InlineReference for ForwardNtt256 {
        type Input = Poly;
        type Output = Poly;

        fn reference(state: &Poly) -> Poly {
            core::array::from_fn(|i| evaluate(state.iter().map(|&a| i64::from(a)), point(i)) as i32)
        }
    }

    impl InlineSpec for ForwardNtt256 {
        fn edge_cases() -> impl IntoIterator<Item = Poly> {
            let mut impulse = [0; NTT256_DEGREE];
            impulse[1] = 1;
            [
                [0; NTT256_DEGREE],
                impulse,
                [Q as i32 - 1; NTT256_DEGREE],
                [1 - Q as i32; NTT256_DEGREE],
                core::array::from_fn(|i| {
                    if i & 1 == 0 {
                        Q as i32 - 1
                    } else {
                        1 - Q as i32
                    }
                }),
            ]
        }
        fn random(rng: &mut impl RngCore) -> Poly {
            core::array::from_fn(|_| (i64::from(rng.next_u32()) % (2 * Q - 1) - Q + 1) as i32)
        }
        fn harness() -> InlineTestHarness {
            harness()
        }
        fn load(h: &mut InlineTestHarness, state: &Poly) {
            load(h, state);
        }
        fn read(h: &mut InlineTestHarness) -> Poly {
            read(h)
        }
    }

    /// `R * NTT^-1(a)`: the interpolant `x` with `x(point(i)) = a[i]`, by the
    /// inverse DFT over the 256 evaluation points.
    impl InlineReference for InverseNtt256 {
        type Input = Poly;
        type Output = Poly;

        fn reference(state: &Poly) -> Poly {
            let scale = R * pow(NTT256_DEGREE as i64, Q - 2) % Q;
            let inverse_points: Vec<i64> =
                (0..NTT256_DEGREE).map(|i| pow(point(i), Q - 2)).collect();
            core::array::from_fn(|j| {
                let sum = state.iter().zip(&inverse_points).fold(0, |sum, (&a, &x)| {
                    (sum + i64::from(a) * pow(x, j as i64)) % Q
                });
                (sum * scale % Q) as i32
            })
        }
    }

    impl InlineSpec for InverseNtt256 {
        fn edge_cases() -> impl IntoIterator<Item = Poly> {
            let mut impulse = [0; NTT256_DEGREE];
            impulse[0] = 1;
            [[0; NTT256_DEGREE], impulse, [Q as i32 - 1; NTT256_DEGREE]]
        }
        fn random(rng: &mut impl RngCore) -> Poly {
            canonical(rng)
        }
        fn harness() -> InlineTestHarness {
            harness()
        }
        fn load(h: &mut InlineTestHarness, state: &Poly) {
            load(h, state);
        }
        fn read(h: &mut InlineTestHarness) -> Poly {
            read(h)
        }
    }

    #[test]
    fn expanded_forward_matches_direct_evaluation() {
        assert_edge_cases_match_reference::<ForwardNtt256>();
        assert_random_cases_match_reference::<ForwardNtt256>(0x4e54_5432, 4);
    }

    #[test]
    fn expanded_inverse_matches_interpolation() {
        assert_edge_cases_match_reference::<InverseNtt256>();
        assert_random_cases_match_reference::<InverseNtt256>(0x494e_5654, 4);
    }

    #[test]
    fn portable_transforms_match_references() {
        let mut rng = StdRng::seed_from_u64(0x504f_5254);
        for _ in 0..4 {
            let signed = ForwardNtt256::random(&mut rng);
            let mut forward = signed;
            forward_ntt256(&mut forward, &TABLE);
            assert_eq!(forward, ForwardNtt256::reference(&signed));

            let input = canonical(&mut rng);
            let mut inverse = input;
            inverse_ntt256(&mut inverse, &TABLE);
            assert_eq!(inverse, InverseNtt256::reference(&input));
        }
    }

    /// Montgomery-form constants of the Dilithium reference code, and the
    /// first zetas of FIPS 204 Appendix B once taken out of Montgomery form.
    #[test]
    fn table_matches_reference_constants_and_fips204_zetas() {
        assert_eq!(TABLE.pinv, 58_728_449);
        assert_eq!(TABLE.zetas[1], 25_847);
        assert_eq!(TABLE.zetas[2], Q as i32 - 2_608_894);
        assert_eq!(TABLE.inverse_scale, 41_978);
        let r_inverse = pow(R, Q - 2);
        let plain: Vec<i64> = TABLE.zetas[1..6]
            .iter()
            .map(|&zeta| i64::from(zeta) * r_inverse % Q)
            .collect();
        assert_eq!(
            plain,
            [4_808_194, 3_765_607, 3_761_513, 5_178_923, 5_496_691]
        );
    }

    #[test]
    fn expanded_transforms_preserve_wrapping_word_semantics() {
        let extremes: [Poly; 3] = [
            [i32::MIN; NTT256_DEGREE],
            [i32::MAX; NTT256_DEGREE],
            core::array::from_fn(|i| if i & 1 == 0 { i32::MIN } else { i32::MAX }),
        ];
        for state in extremes {
            for (instruction, portable) in [
                (
                    ForwardNtt256::instruction(),
                    portable_forward as fn(&mut Poly, &Ntt256Table),
                ),
                (InverseNtt256::instruction(), portable_inverse),
            ] {
                let mut expected = state;
                portable(&mut expected, &TABLE);
                let mut h = harness();
                h.setup_registers();
                load(&mut h, &state);
                let mut rows = Vec::new();
                instruction.trace(&mut h.cpu, Some(&mut rows));
                assert_eq!(read(&mut h), expected);
            }
        }
    }
}

mod dot8 {
    use super::super::{
        pointwise::portable_dot8, pointwise_builder::PointwiseDot64x8, pointwise_dot64x8, DEGREE,
        DOT8_PRODUCTS,
    };
    use jolt_inlines_sdk::{
        assert_edge_cases_match_reference, assert_random_cases_match_reference, InlineReference,
        InlineSpec,
    };
    use rand::{rngs::StdRng, RngCore, SeedableRng};
    use tracer::emulator::mmu::DRAM_BASE;
    use tracer::instruction::RISCVTrace;
    use tracer::utils::inline_test_harness::{InlineMemoryLayout, InlineTestHarness};

    /// ML-DSA's modulus, and the largest prime of the documented `p < 2^28`
    /// domain, where `8 (p - 1)^2` comes closest to the `2^31 p` bound.
    const Q: i64 = 8_380_417;
    const QINV: i32 = 58_728_449;
    const P28: i64 = 268_435_399;
    const P28INV: i32 = 937_169_399;
    /// Junk the overwrite must discard.
    const STALE: i32 = 0x5a5a_5a5a;

    type Row = [i32; DEGREE];

    #[derive(Debug, Clone)]
    pub struct Dot8Input {
        p: i64,
        pinv: i32,
        lhs: [Row; DOT8_PRODUCTS],
        rhs: [Row; DOT8_PRODUCTS],
    }

    fn canonical(rng: &mut impl RngCore) -> Row {
        core::array::from_fn(|_| (u64::from(rng.next_u32()) % Q as u64) as i32)
    }

    impl InlineReference for PointwiseDot64x8 {
        type Input = Dot8Input;
        type Output = Row;

        fn reference(input: &Dot8Input) -> Row {
            let p = input.p;
            let mut inverse = 1i64;
            let mut base = (1i64 << 32) % p;
            let mut exponent = p - 2;
            while exponent != 0 {
                if exponent & 1 != 0 {
                    inverse = inverse * base % p;
                }
                base = base * base % p;
                exponent >>= 1;
            }
            core::array::from_fn(|lane| {
                input.lhs.iter().zip(&input.rhs).fold(0i64, |sum, (a, b)| {
                    (sum + i64::from(a[lane]) * i64::from(b[lane]) % p * inverse) % p
                }) as i32
            })
        }
    }

    impl InlineSpec for PointwiseDot64x8 {
        fn edge_cases() -> impl IntoIterator<Item = Dot8Input> {
            [
                (Q, QINV, 0),
                (Q, QINV, 1),
                (Q, QINV, Q - 1),
                (P28, P28INV, P28 - 1),
            ]
            .map(|(p, pinv, value)| Dot8Input {
                p,
                pinv,
                lhs: [[value as i32; DEGREE]; DOT8_PRODUCTS],
                rhs: [[value as i32; DEGREE]; DOT8_PRODUCTS],
            })
        }
        fn random(rng: &mut impl RngCore) -> Dot8Input {
            Dot8Input {
                p: Q,
                pinv: QINV,
                lhs: core::array::from_fn(|_| canonical(rng)),
                rhs: core::array::from_fn(|_| canonical(rng)),
            }
        }
        fn harness() -> InlineTestHarness {
            InlineTestHarness::new(InlineMemoryLayout::single_input(
                (2 * DOT8_PRODUCTS + 1) * 8 + 2 * DOT8_PRODUCTS * DEGREE * 4,
                DEGREE * 4,
            ))
        }
        fn load(h: &mut InlineTestHarness, input: &Dot8Input) {
            let data = DRAM_BASE + (2 * DOT8_PRODUCTS + 1) as u64 * 8;
            let mut words = (0..2 * DOT8_PRODUCTS)
                .map(|i| data + (i * DEGREE * 4) as u64)
                .collect::<Vec<_>>();
            words.push(input.p as u64 | (u64::from(input.pinv as u32) << 32));
            for row in input.lhs.iter().chain(&input.rhs) {
                for pair in row.as_chunks::<2>().0 {
                    words.push(u64::from(pair[0] as u32) | (u64::from(pair[1] as u32) << 32));
                }
            }
            h.load_input64(&words);
            h.load_state32(&[STALE as u32; DEGREE]);
        }
        fn read(h: &mut InlineTestHarness) -> Row {
            let words = h.read_output32(DEGREE);
            core::array::from_fn(|i| words[i] as i32)
        }
    }

    #[test]
    fn expanded_dot8_matches_modular_relation() {
        assert_edge_cases_match_reference::<PointwiseDot64x8>();
        assert_random_cases_match_reference::<PointwiseDot64x8>(0x0044_4f38, 16);
    }

    #[test]
    fn portable_dot8_matches_modular_relation() {
        let mut rng = StdRng::from_seed([8; 32]);
        let cases = PointwiseDot64x8::edge_cases()
            .into_iter()
            .chain((0..8).map(|_| PointwiseDot64x8::random(&mut rng)));
        for input in cases {
            let mut actual = [STALE; DEGREE];
            pointwise_dot64x8(
                &mut actual,
                input.lhs.each_ref(),
                input.rhs.each_ref(),
                input.p as i32,
                input.pinv,
            );
            assert_eq!(actual, PointwiseDot64x8::reference(&input));
        }
    }

    #[test]
    fn expanded_dot8_preserves_wrapping_word_semantics() {
        for value in [i32::MIN, i32::MAX] {
            let input = Dot8Input {
                p: Q,
                pinv: QINV,
                lhs: [[value; DEGREE]; DOT8_PRODUCTS],
                rhs: [[value; DEGREE]; DOT8_PRODUCTS],
            };
            let mut expected = [STALE; DEGREE];
            portable_dot8(
                &mut expected,
                input.lhs.each_ref(),
                input.rhs.each_ref(),
                Q as i32,
                QINV,
            );
            let mut harness = PointwiseDot64x8::harness();
            harness.setup_registers();
            PointwiseDot64x8::load(&mut harness, &input);
            let mut rows = Vec::new();
            PointwiseDot64x8::instruction().trace(&mut harness.cpu, Some(&mut rows));
            assert_eq!(PointwiseDot64x8::read(&mut harness), expected);
        }
    }
}
