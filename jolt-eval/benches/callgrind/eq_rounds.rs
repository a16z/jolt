//! Deterministic instruction counts for little-endian eq expansion, Gruen
//! bind sweeps and degree-2, degree-3 and Toom rounds in both binding orders,
//! and tensor folding at 16 variables. `callgrind:eq_rounds:instructions`
//! sums all cases. The tensor fold runs in a one-thread Rayon pool that uses
//! the benchmark thread as its worker, so its count is deterministic.
//!
//! Every closure handed to generic library code is defined in a helper outside
//! the benchmark functions. Callgrind toggles collection on entry to any symbol
//! that matches `*::__iai_callgrind_wrapper_mod::*`. A generic instantiation
//! named after a closure defined inside a benchmark function also matches, and
//! entering it would switch collection off for part of the measured work.
//!
//! Opt-in: requires Valgrind and an `iai-callgrind-runner` matching the
//! workspace `iai-callgrind` version.

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main, LibraryBenchmarkConfig};
use jolt_field::{Prime128Offset6A23801F as Fp128, Ring, Zero};
use jolt_poly::{
    BindingOrder, EqPolynomial, GruenRound, GruenSplitEqPolynomial, PointRef, TensorEqTable,
    UnivariatePoly,
};
use rayon::{ThreadPool, ThreadPoolBuilder};

fn setup_point(vars: usize) -> Vec<Fp128> {
    (0..vars)
        .map(|i| Fp128::from_u64(2 * i as u64 + 1))
        .collect()
}

#[library_benchmark]
#[bench::vars_16_le(setup_point(16))]
fn bench_eq_evals_le(point: Vec<Fp128>) -> Vec<Fp128> {
    black_box(EqPolynomial::<Fp128>::evals(
        &PointRef::low_to_high(&point),
        None,
    ))
}

fn setup_gruen(order: BindingOrder) -> (GruenSplitEqPolynomial<Fp128>, Vec<Fp128>) {
    (
        GruenSplitEqPolynomial::new(&setup_point(16), order),
        (0..16).map(|i| Fp128::from_u64(2 * i + 37)).collect(),
    )
}

#[library_benchmark]
#[bench::vars_16_low_to_high(setup_gruen(BindingOrder::LowToHigh))]
#[bench::vars_16_high_to_low(setup_gruen(BindingOrder::HighToLow))]
fn bench_gruen_bind(
    input: (GruenSplitEqPolynomial<Fp128>, Vec<Fp128>),
) -> GruenSplitEqPolynomial<Fp128> {
    let (mut eq, challenges) = input;
    for challenge in challenges {
        let Some(round) = eq.round_mut() else {
            return black_box(eq);
        };
        round.bind(black_box(challenge));
    }
    black_box(eq)
}

#[library_benchmark]
#[bench::vars_16_low_to_high(setup_gruen(BindingOrder::LowToHigh))]
#[bench::vars_16_high_to_low(setup_gruen(BindingOrder::HighToLow))]
fn bench_gruen_deg_2(
    input: (GruenSplitEqPolynomial<Fp128>, Vec<Fp128>),
) -> GruenSplitEqPolynomial<Fp128> {
    let (mut eq, challenges) = input;
    let q_zero = Fp128::from_u64(2);
    let q_one = Fp128::from_u64(5);
    for challenge in challenges {
        let Some(round) = eq.round_mut() else {
            return black_box(eq);
        };
        let view = round.round();
        let (l_zero, l_one) = view.linear_evals();
        let hint = l_zero * q_zero + l_one * q_one;
        black_box(gruen_deg_2_round(&view, q_one, hint, q_zero));
        round.bind(black_box(challenge));
    }
    black_box(eq)
}

fn gruen_deg_2_round(
    view: &GruenRound<'_, Fp128>,
    q_one: Fp128,
    hint: Fp128,
    q_zero: Fp128,
) -> UnivariatePoly<Fp128> {
    view.gruen_poly_deg_2(q_one, hint, || q_zero)
        .expect("consistent round hint")
}

#[library_benchmark]
#[bench::vars_16_low_to_high(setup_gruen(BindingOrder::LowToHigh))]
#[bench::vars_16_high_to_low(setup_gruen(BindingOrder::HighToLow))]
fn bench_gruen_deg_3(
    input: (GruenSplitEqPolynomial<Fp128>, Vec<Fp128>),
) -> GruenSplitEqPolynomial<Fp128> {
    let (mut eq, challenges) = input;
    let q_zero = Fp128::from_u64(2);
    let q_one = Fp128::from_u64(10);
    for challenge in challenges {
        let Some(round) = eq.round_mut() else {
            return black_box(eq);
        };
        let view = round.round();
        let (l_zero, l_one) = view.linear_evals();
        let hint = l_zero * q_zero + l_one * q_one;
        black_box(gruen_deg_3_round(&view, q_zero, hint, q_one));
        round.bind(black_box(challenge));
    }
    black_box(eq)
}

fn gruen_deg_3_round(
    view: &GruenRound<'_, Fp128>,
    q_zero: Fp128,
    hint: Fp128,
    q_one: Fp128,
) -> UnivariatePoly<Fp128> {
    view.gruen_poly_deg_3(q_zero, Fp128::from_u64(5), hint, || q_one)
        .expect("consistent round hint")
}

#[library_benchmark]
#[bench::vars_16_low_to_high(setup_gruen(BindingOrder::LowToHigh))]
#[bench::vars_16_high_to_low(setup_gruen(BindingOrder::HighToLow))]
fn bench_gruen_toom(
    input: (GruenSplitEqPolynomial<Fp128>, Vec<Fp128>),
) -> GruenSplitEqPolynomial<Fp128> {
    let (mut eq, challenges) = input;
    let q_zero = Fp128::from_u64(2);
    let q_one = Fp128::from_u64(10);
    for challenge in challenges {
        let Some(round) = eq.round_mut() else {
            return black_box(eq);
        };
        let view = round.round();
        let (l_zero, l_one) = view.linear_evals();
        let hint = l_zero * q_zero + l_one * q_one;
        black_box(gruen_toom_round(&view, q_one, hint, q_zero));
        round.bind(black_box(challenge));
    }
    black_box(eq)
}

fn gruen_toom_round(
    view: &GruenRound<'_, Fp128>,
    q_one: Fp128,
    hint: Fp128,
    q_zero: Fp128,
) -> UnivariatePoly<Fp128> {
    view.gruen_poly_from_evals(&[q_one, Fp128::from_u64(5)], hint, || q_zero)
        .expect("consistent round hint")
}

fn setup_tensor() -> (TensorEqTable<Fp128>, Vec<Fp128>, ThreadPool) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(1)
        .use_current_thread()
        .build()
        .expect("one-thread pool on the benchmark thread");
    (
        TensorEqTable::new(&setup_point(16)),
        setup_point(1 << 16),
        pool,
    )
}

#[library_benchmark]
#[bench::vars_16(setup_tensor())]
fn bench_tensor_fold(input: (TensorEqTable<Fp128>, Vec<Fp128>, ThreadPool)) -> Fp128 {
    let (eq, values, pool) = input;
    black_box(tensor_fold(&eq, &values, &pool))
}

fn tensor_fold(eq: &TensorEqTable<Fp128>, values: &[Fp128], pool: &ThreadPool) -> Fp128 {
    pool.install(|| {
        eq.par_fold_out_in(
            Fp128::zero,
            |acc, row, _, weight| *acc += weight * values[row],
            |_, weight, inner| weight * inner,
            |left, right| left + right,
        )
    })
}

library_benchmark_group!(
    name = eq_rounds_group;
    benchmarks = bench_eq_evals_le, bench_gruen_bind, bench_gruen_deg_2, bench_gruen_deg_3, bench_gruen_toom, bench_tensor_fold
);

main!(
    config = LibraryBenchmarkConfig::default().env("RAYON_NUM_THREADS", "1");
    library_benchmark_groups = eq_rounds_group
);
