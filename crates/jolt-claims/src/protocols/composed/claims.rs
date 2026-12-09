//! Claim carriers for relations combining ordinary Jolt and field-inline openings.

use super::ComposedOpeningId;
use crate::protocols::field_inline::relations::{
    product::FieldRegistersProductOutputClaims, spartan::FieldRegistersSpartanOuterOutputClaims,
};
use crate::protocols::field_inline::FieldInlineOpeningId;
use crate::protocols::jolt::relations::spartan as base;
use crate::protocols::jolt::{JoltChallengeId, JoltDerivedId};
use crate::{Expr, FactoredExpr, InputClaims, MapCells, MissingOpeningValue, OutputClaims};
use jolt_field::JoltField;
use serde::{Deserialize, Serialize};
use std::ops::{Deref, DerefMut};

/// Claims from the base protocol followed by the extension's claims. The two
/// namespaces stay disjoint; the composed carrier resolves both.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct ComposedClaims<B, E = EmptyClaims> {
    pub base: B,
    pub field_inline: E,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct EmptyClaims;

impl<B, E: Default> From<B> for ComposedClaims<B, E> {
    fn from(base: B) -> Self {
        Self {
            base,
            field_inline: E::default(),
        }
    }
}

impl<B, E> Deref for ComposedClaims<B, E> {
    type Target = B;
    fn deref(&self) -> &B {
        &self.base
    }
}

impl<B, E> DerefMut for ComposedClaims<B, E> {
    fn deref_mut(&mut self) -> &mut B {
        &mut self.base
    }
}

impl<F: JoltField> InputClaims<F, FieldInlineOpeningId> for EmptyClaims {
    fn canonical_order(&self) -> Vec<FieldInlineOpeningId> {
        Vec::new()
    }
    fn resolve_input(&self, _: &FieldInlineOpeningId) -> Option<F> {
        None
    }
}
impl<F: JoltField> OutputClaims<F, FieldInlineOpeningId> for EmptyClaims {
    fn canonical_order(&self) -> Vec<FieldInlineOpeningId> {
        Vec::new()
    }
    fn resolve_output(&self, _: &FieldInlineOpeningId) -> Option<F> {
        None
    }
    fn from_opening_values(
        _: impl FnMut(&FieldInlineOpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<FieldInlineOpeningId>> {
        Ok(Self)
    }
}

impl<F: JoltField, B: InputClaims<F>, E: InputClaims<F, FieldInlineOpeningId>>
    InputClaims<F, ComposedOpeningId> for ComposedClaims<B, E>
{
    fn canonical_order(&self) -> Vec<ComposedOpeningId> {
        self.base
            .canonical_order()
            .into_iter()
            .map(ComposedOpeningId::from)
            .chain(
                self.field_inline
                    .canonical_order()
                    .into_iter()
                    .map(ComposedOpeningId::from),
            )
            .collect()
    }
    fn resolve_input(&self, id: &ComposedOpeningId) -> Option<F> {
        match id {
            ComposedOpeningId::Jolt(id) => self.base.resolve_input(id),
            ComposedOpeningId::FieldInline(id) => self.field_inline.resolve_input(id),
            ComposedOpeningId::External(_) => None,
        }
    }
}
impl<F: JoltField, B: OutputClaims<F>, E: OutputClaims<F, FieldInlineOpeningId>>
    OutputClaims<F, ComposedOpeningId> for ComposedClaims<B, E>
{
    fn canonical_order(&self) -> Vec<ComposedOpeningId> {
        self.base
            .canonical_order()
            .into_iter()
            .map(ComposedOpeningId::from)
            .chain(
                self.field_inline
                    .canonical_order()
                    .into_iter()
                    .map(ComposedOpeningId::from),
            )
            .collect()
    }
    fn resolve_output(&self, id: &ComposedOpeningId) -> Option<F> {
        match id {
            ComposedOpeningId::Jolt(id) => self.base.resolve_output(id),
            ComposedOpeningId::FieldInline(id) => self.field_inline.resolve_output(id),
            ComposedOpeningId::External(_) => None,
        }
    }
    fn from_opening_values(
        mut resolve: impl FnMut(&ComposedOpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<ComposedOpeningId>> {
        Ok(Self {
            base: B::from_opening_values(|id| resolve(&(*id).into()))
                .map_err(|e| MissingOpeningValue { id: e.id.into() })?,
            field_inline: E::from_opening_values(|id| resolve(&(*id).into()))
                .map_err(|e| MissingOpeningValue { id: e.id.into() })?,
        })
    }
}

impl<A, B> MapCells<A, B, FieldInlineOpeningId> for EmptyClaims {
    type Mapped = Self;

    fn try_map_cells<E>(
        &self,
        _: &mut impl FnMut(&FieldInlineOpeningId, &A) -> Result<B, E>,
    ) -> Result<Self, E> {
        Ok(Self)
    }
}

impl<A, B, Base, Ext> MapCells<A, B, ComposedOpeningId> for ComposedClaims<Base, Ext>
where
    Base: MapCells<A, B>,
    Ext: MapCells<A, B, FieldInlineOpeningId>,
{
    type Mapped = ComposedClaims<Base::Mapped, Ext::Mapped>;

    fn try_map_cells<E>(
        &self,
        f: &mut impl FnMut(&ComposedOpeningId, &A) -> Result<B, E>,
    ) -> Result<Self::Mapped, E> {
        Ok(ComposedClaims {
            base: self
                .base
                .try_map_cells(&mut |id, cell| f(&(*id).into(), cell))?,
            field_inline: self
                .field_inline
                .try_map_cells(&mut |id, cell| f(&(*id).into(), cell))?,
        })
    }
}

pub type ComposedExpr<F> = Expr<F, ComposedOpeningId, JoltDerivedId, JoltChallengeId>;
pub type ComposedFactoredExpr<F> =
    FactoredExpr<F, ComposedOpeningId, JoltDerivedId, JoltChallengeId>;

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(field_inline)]
pub struct FieldProductUniskipInputs<C> {
    #[opening(FieldProduct, from = FieldRegistersSpartanOuter)]
    pub product: C,
    #[opening(FieldInvProduct, from = FieldRegistersSpartanOuter)]
    pub inv_product: C,
}

pub type OuterInputs<C> = ComposedClaims<base::OuterRemainderInputClaims<C>>;
pub type OuterOutputs<C> =
    ComposedClaims<base::OuterRemainderOutputClaims<C>, FieldRegistersSpartanOuterOutputClaims<C>>;
pub type ProductInputs<C> = ComposedClaims<base::ProductRemainderInputClaims<C>>;
pub type ProductOutputs<C> =
    ComposedClaims<base::ProductRemainderOutputClaims<C>, FieldRegistersProductOutputClaims<C>>;
pub type UniskipInputs<C> =
    ComposedClaims<base::ProductUniskipInputClaims<C>, FieldProductUniskipInputs<C>>;
pub type UniskipOutputs<C> = ComposedClaims<base::ProductUniskipOutputClaims<C>>;

/// Field-register access claims folded into bytecode read-RAF, in canonical
/// input order: stage-4 destination and sources, then the stage-5 destination.
#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
#[protocol(field_inline)]
pub struct FieldInlineBytecodeReadRafInputs<C> {
    #[opening(FieldRdWa, from = FieldRegistersReadWriteChecking)]
    pub rd_wa_read_write: C,
    #[opening(FieldRs1Ra, from = FieldRegistersReadWriteChecking)]
    pub rs1_ra: C,
    #[opening(FieldRs2Ra, from = FieldRegistersReadWriteChecking)]
    pub rs2_ra: C,
    #[opening(FieldRdWa, from = FieldRegistersValEvaluation)]
    pub rd_wa_val_evaluation: C,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::protocols::composed::ExternalId;
    use crate::protocols::field_inline::relations::product::FieldRegistersProductOutputClaims;
    use crate::protocols::field_inline::{
        FieldInlineOpeningId, FieldInlineRelationId, FieldInlineVirtualPolynomial,
    };
    use crate::protocols::jolt::relations::spartan::ProductUniskipOutputClaims;
    use crate::protocols::jolt::{JoltOpeningId, JoltRelationId, JoltVirtualPolynomial};
    use jolt_field::{Fr, Ring};

    #[test]
    fn composed_map_cells_visits_base_then_extension_and_short_circuits() {
        let composed = ComposedClaims {
            base: ProductUniskipOutputClaims {
                uniskip: Fr::from_u64(1),
            },
            field_inline: FieldRegistersProductOutputClaims {
                rs1_value: Fr::from_u64(2),
                rs2_value: Fr::from_u64(3),
                rd_value: Fr::from_u64(4),
            },
        };

        let uniskip_id = ComposedOpeningId::Jolt(JoltOpeningId::virtual_polynomial(
            JoltVirtualPolynomial::UnivariateSkip,
            JoltRelationId::SpartanProductVirtualization,
        ));
        let rs1_id = ComposedOpeningId::FieldInline(FieldInlineOpeningId::virtual_polynomial(
            FieldInlineVirtualPolynomial::FieldRs1Value,
            FieldInlineRelationId::FieldRegistersProduct,
        ));
        let rs2_id = ComposedOpeningId::FieldInline(FieldInlineOpeningId::virtual_polynomial(
            FieldInlineVirtualPolynomial::FieldRs2Value,
            FieldInlineRelationId::FieldRegistersProduct,
        ));
        let rd_id = ComposedOpeningId::FieldInline(FieldInlineOpeningId::virtual_polynomial(
            FieldInlineVirtualPolynomial::FieldRdValue,
            FieldInlineRelationId::FieldRegistersProduct,
        ));
        let expected_ids = vec![uniskip_id, rs1_id, rs2_id, rd_id];

        let mut visited = Vec::new();
        let mapped = composed
            .try_map_cells(&mut |id, value| {
                visited.push(*id);
                Ok::<(ComposedOpeningId, Fr), ()>((*id, *value))
            })
            .unwrap();
        assert_eq!(visited, expected_ids);
        assert_eq!(visited, composed.canonical_order());
        assert_eq!(
            mapped,
            ComposedClaims {
                base: ProductUniskipOutputClaims {
                    uniskip: (uniskip_id, Fr::from_u64(1)),
                },
                field_inline: FieldRegistersProductOutputClaims {
                    rs1_value: (rs1_id, Fr::from_u64(2)),
                    rs2_value: (rs2_id, Fr::from_u64(3)),
                    rd_value: (rd_id, Fr::from_u64(4)),
                },
            }
        );

        let mut calls = 0usize;
        let base_err = composed.try_map_cells(&mut |_, _| {
            calls += 1;
            Err::<u64, usize>(calls)
        });
        assert_eq!(base_err, Err(1));
        assert_eq!(calls, 1);

        let mut ext_calls = 0usize;
        let ext_err = composed.try_map_cells(&mut |_, _| {
            ext_calls += 1;
            if ext_calls == 3 {
                Err(ext_calls)
            } else {
                Ok(0u64)
            }
        });
        assert_eq!(ext_err, Err(3));
        assert_eq!(ext_calls, 3);

        let empty_ext: UniskipOutputs<Fr> = ComposedClaims::from(ProductUniskipOutputClaims {
            uniskip: Fr::from_u64(7),
        });
        let mut empty_visited = Vec::new();
        let mapped_empty = empty_ext
            .try_map_cells(&mut |id, value| {
                empty_visited.push(*id);
                Ok::<(ComposedOpeningId, Fr), ()>((*id, *value))
            })
            .unwrap();
        assert_eq!(empty_visited, empty_ext.canonical_order());
        assert_eq!(
            mapped_empty,
            ComposedClaims {
                base: ProductUniskipOutputClaims {
                    uniskip: (uniskip_id, Fr::from_u64(7)),
                },
                field_inline: EmptyClaims,
            }
        );
    }

    #[test]
    fn composed_claims_do_not_resolve_external_openings() {
        let id = ComposedOpeningId::External(ExternalId {
            family: "example",
            index: 0,
        });
        assert_eq!(OuterInputs::<Fr>::default().resolve_input(&id), None);
        assert_eq!(OuterOutputs::<Fr>::default().resolve_output(&id), None);
    }
}
