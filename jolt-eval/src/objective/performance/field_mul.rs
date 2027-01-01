use jolt_field::{Field, Prime128Offset6A23801F, Ring};
use rand::Rng;

use crate::objective::{Objective, OptimizationObjective, PerformanceObjective};

pub const MUL_U64: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::MulU64(MulU64Objective));
pub const MUL_I64: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::MulI64(MulI64Objective));
pub const MUL_U128: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::MulU128(MulU128Objective));
pub const MUL_I128: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::MulI128(MulI128Objective));

const NUM_ITERS: usize = 10_000;

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MulU64Objective;

impl Objective for MulU64Objective {
    type Setup = (Prime128Offset6A23801F, u64);

    fn name(&self) -> &str {
        "field_mul_u64"
    }

    fn description(&self) -> String {
        format!("Wall-clock time of JoltField::mul_u64 ({NUM_ITERS} iterations)")
    }

    fn setup(&self) -> Self::Setup {
        let mut rng = rand::thread_rng();
        (Prime128Offset6A23801F::random(&mut rng), Rng::gen(&mut rng))
    }

    fn run(&self, setup: Self::Setup) {
        let (field, scalar) = setup;
        let mut acc = field;
        for _ in 0..NUM_ITERS {
            acc = acc.mul_u64(scalar);
        }
        std::hint::black_box(acc);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MulI64Objective;

impl Objective for MulI64Objective {
    type Setup = (Prime128Offset6A23801F, i64);

    fn name(&self) -> &str {
        "field_mul_i64"
    }

    fn description(&self) -> String {
        format!("Wall-clock time of JoltField::mul_i64 ({NUM_ITERS} iterations)")
    }

    fn setup(&self) -> Self::Setup {
        let mut rng = rand::thread_rng();
        (Prime128Offset6A23801F::random(&mut rng), Rng::gen(&mut rng))
    }

    fn run(&self, setup: Self::Setup) {
        let (field, scalar) = setup;
        let mut acc = field;
        for _ in 0..NUM_ITERS {
            acc = acc.mul_i64(scalar);
        }
        std::hint::black_box(acc);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MulU128Objective;

impl Objective for MulU128Objective {
    type Setup = (Prime128Offset6A23801F, u128);

    fn name(&self) -> &str {
        "field_mul_u128"
    }

    fn description(&self) -> String {
        format!("Wall-clock time of JoltField::mul_u128 ({NUM_ITERS} iterations)")
    }

    fn setup(&self) -> Self::Setup {
        let mut rng = rand::thread_rng();
        (Prime128Offset6A23801F::random(&mut rng), Rng::gen(&mut rng))
    }

    fn run(&self, setup: Self::Setup) {
        let (field, scalar) = setup;
        let mut acc = field;
        for _ in 0..NUM_ITERS {
            acc = acc.mul_u128(scalar);
        }
        std::hint::black_box(acc);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MulI128Objective;

impl Objective for MulI128Objective {
    type Setup = (Prime128Offset6A23801F, i128);

    fn name(&self) -> &str {
        "field_mul_i128"
    }

    fn description(&self) -> String {
        format!("Wall-clock time of JoltField::mul_i128 ({NUM_ITERS} iterations)")
    }

    fn setup(&self) -> Self::Setup {
        let mut rng = rand::thread_rng();
        (Prime128Offset6A23801F::random(&mut rng), Rng::gen(&mut rng))
    }

    fn run(&self, setup: Self::Setup) {
        let (field, scalar) = setup;
        let mut acc = field;
        for _ in 0..NUM_ITERS {
            acc = acc.mul_i128(scalar);
        }
        std::hint::black_box(acc);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}
