use jolt_field::Ring;

use crate::{derived, opening, FactoredExpr};

use super::super::{
    BooleanityPublic, JoltExpr, JoltFactoredExpr, JoltOpeningId, JoltRelationId,
    JoltVirtualPolynomial,
};
use super::ra::JoltRaPolynomialLayout;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BooleanityDimensions {
    pub layout: JoltRaPolynomialLayout,
    pub log_t: usize,
    pub log_k_chunk: usize,
}

impl BooleanityDimensions {
    pub const fn new(layout: JoltRaPolynomialLayout, log_t: usize, log_k_chunk: usize) -> Self {
        Self {
            layout,
            log_t,
            log_k_chunk,
        }
    }

    pub const fn sumcheck_rounds(self) -> usize {
        self.log_t + self.log_k_chunk
    }
}

/// The booleanity fold `eq · Σ_i γ^{2i} x_i(x_i − 1)` over the RA openings.
pub(crate) fn booleanity_cycle_output<F: Ring>(
    dimensions: BooleanityDimensions,
) -> JoltFactoredExpr<F> {
    let eq_address_cycle = derived(BooleanityPublic::EqAddressCycle);
    let mut output = FactoredExpr::zero();

    for (i, opening_id) in booleanity_output_openings(dimensions.layout)
        .into_iter()
        .enumerate()
    {
        let x = opening(opening_id);
        let weight = if i == 0 {
            JoltExpr::one()
        } else {
            derived(BooleanityPublic::GammaPow { exponent: 2 * i })
        };
        output = output
            + FactoredExpr::product(vec![
                eq_address_cycle.clone() * weight,
                x.clone(),
                x - JoltExpr::one(),
            ]);
    }

    output
}

pub fn booleanity_output_openings(layout: JoltRaPolynomialLayout) -> Vec<JoltOpeningId> {
    layout.openings(JoltRelationId::Booleanity).collect()
}

pub fn booleanity_address_phase_opening() -> JoltOpeningId {
    JoltOpeningId::virtual_polynomial(
        JoltVirtualPolynomial::BooleanityAddrClaim,
        JoltRelationId::Booleanity,
    )
}
