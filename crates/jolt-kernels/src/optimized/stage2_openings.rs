//! Shared stage-2 cycle-point opening cache between product remainder and instruction claim reduction.

use std::sync::{Arc, OnceLock};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Visitor};
use jolt_field::JoltField;

use super::support::BundleStore;
use crate::ProofSession;

#[derive(Clone, Copy)]
pub(crate) struct Stage2OpeningValues<F> {
    pub(crate) lookup_output: F,
    pub(crate) left_lookup_operand: F,
    pub(crate) right_lookup_operand: F,
    pub(crate) left_instruction_input: F,
    pub(crate) right_instruction_input: F,
    pub(crate) is_noop: F,
    pub(crate) write_lookup_output_to_rd: F,
    pub(crate) branch_flag: F,
    pub(crate) next_is_noop: F,
    pub(crate) virtual_instruction: F,
}

pub(crate) struct Stage2Openings<F: JoltField> {
    cycles: usize,
    walked: OnceLock<(Vec<F>, Stage2OpeningValues<F>)>,
}

#[cfg(feature = "allocative")]
impl<F: JoltField> Allocative for Stage2Openings<F> {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        visitor.enter_self_sized::<Self>().exit();
    }
}

impl<F: JoltField> Stage2Openings<F> {
    pub(crate) fn shared<B>(
        session: &mut ProofSession,
        rows: &BundleStore<B>,
        cycles: usize,
    ) -> Option<Arc<Self>> {
        if !matches!(rows, BundleStore::Owned(_)) {
            return None;
        }
        if let Some(shared) = session
            .state::<Arc<Self>>()
            .filter(|shared| shared.cycles == cycles)
        {
            return Some(Arc::clone(shared));
        }
        let shared = Arc::new(Self {
            cycles,
            walked: OnceLock::new(),
        });
        session.park(Arc::clone(&shared));
        Some(shared)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn provide(&self, point: Vec<F>, values: Stage2OpeningValues<F>) {
        let _ = self.walked.set((point, values));
    }

    pub(crate) fn at(&self, point: &[F]) -> Option<Stage2OpeningValues<F>> {
        self.walked
            .get()
            .and_then(|(walked, values)| (walked == point).then_some(*values))
    }
}
