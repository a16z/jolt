use jolt_field::{Field, Prime128Offset6A23801F};
use jolt_poly::{BindingOrder, Polynomial};

use crate::objective::{Objective, OptimizationObjective, PerformanceObjective};

pub const BIND_LOW_TO_HIGH: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::BindLowToHigh(BindLowToHighObjective));
pub const BIND_HIGH_TO_LOW: OptimizationObjective =
    OptimizationObjective::Performance(PerformanceObjective::BindHighToLow(BindHighToLowObjective));

type Challenge = Prime128Offset6A23801F;

const NUM_VARS: usize = 20;

pub struct BindSetup {
    pub poly: Polynomial<Challenge>,
    pub challenge: Challenge,
}

struct BindShared {
    evals: Vec<Challenge>,
    challenge: Challenge,
}

impl BindShared {
    fn new() -> Self {
        let mut rng = rand::thread_rng();
        Self {
            evals: (0..1 << NUM_VARS)
                .map(|_| Challenge::random(&mut rng))
                .collect(),
            challenge: Challenge::random(&mut rng),
        }
    }

    fn make_setup(&self) -> BindSetup {
        BindSetup {
            poly: Polynomial::new(self.evals.clone()),
            challenge: self.challenge,
        }
    }
}

/// Benchmark `Polynomial::bind_with_order` with `LowToHigh` binding.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BindLowToHighObjective;

impl Objective for BindLowToHighObjective {
    type Setup = BindSetup;

    fn name(&self) -> &str {
        "bind_parallel_low_to_high"
    }

    fn description(&self) -> String {
        "Wall-clock time of Polynomial::bind_with_order with LowToHigh binding (2^20 evaluations)"
            .to_string()
    }

    fn setup(&self) -> BindSetup {
        thread_local! {
            static SHARED: BindShared = BindShared::new();
        }
        SHARED.with(|s| s.make_setup())
    }

    fn run(&self, mut setup: BindSetup) {
        setup
            .poly
            .bind_with_order(setup.challenge, BindingOrder::LowToHigh);
        std::hint::black_box(&setup.poly);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}

/// Benchmark `Polynomial::bind_with_order` with `HighToLow` binding.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BindHighToLowObjective;

impl Objective for BindHighToLowObjective {
    type Setup = BindSetup;

    fn name(&self) -> &str {
        "bind_parallel_high_to_low"
    }

    fn description(&self) -> String {
        "Wall-clock time of Polynomial::bind_with_order with HighToLow binding (2^20 evaluations)"
            .to_string()
    }

    fn setup(&self) -> BindSetup {
        thread_local! {
            static SHARED: BindShared = BindShared::new();
        }
        SHARED.with(|s| s.make_setup())
    }

    fn run(&self, mut setup: BindSetup) {
        setup
            .poly
            .bind_with_order(setup.challenge, BindingOrder::HighToLow);
        std::hint::black_box(&setup.poly);
    }

    fn units(&self) -> Option<&str> {
        Some("s")
    }
}
