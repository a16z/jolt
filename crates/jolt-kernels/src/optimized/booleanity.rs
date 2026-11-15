//! Optimized booleanity kernels (stage 6a address phase + stage 6b cycle
//! phase), porting the legacy `BooleanityAddressSumcheckProver` /
//! `BooleanityCycleSumcheckProver` techniques behind the modular seam.
//!
//! The summand (shared with the reference kernels, two-phase split):
//!
//! `0 = Σ_{k,j} eq(r_ref_addr, k) · eq(r_ref_cycle, j) · Σ_i γ^{2i} · (ra_i(k,j)² − ra_i(k,j))`
//!
//! Ported techniques, and why they are exact (byte parity with the
//! reference tier holds because field arithmetic is exact — any correct
//! regrouping of the same sums/products yields identical field elements,
//! and deferred reduction is exact mod `p`):
//!
//! - **Sparse one-hot access.** Each `ra_i(·, j)` is one-hot in the chunk
//!   domain, so the per-cycle hot index is a chunk of that cycle's lookup
//!   index / mapped PC / remapped RAM address. Both phases gather through
//!   the canonical address chunks of the packed stage-5 rows
//!   (`SharedInstructionRows`, reclaimed from the [`ProofSession`] or
//!   collected in one streaming pass) and never materialize the `K × T`
//!   grids the naive tier's `oracle_table` walks, nor per-polynomial index
//!   columns (legacy `RaIndices`).
//! - **Pushforward `G` tables (address phase).** `G_i[k] = Σ_j
//!   eq(r_ref_cycle, j) · ra_i(k, j)` collapses to a scatter of the
//!   tensor-factored eq weights into a `K`-sized accumulator per
//!   polynomial: per `E_out` block, the `E_in` weights accumulate
//!   *unreduced* into nonzero instruction/bytecode buckets and all hot RAM
//!   buckets. Each block reduces and folds by its `e_out` once. The omitted
//!   instruction/bytecode zero buckets are recovered from total mass one.
//! - **Shared expanded-eq gather (cycle phase).** The address-folded row
//!   `x_i(j) = eq(r_address)[hot_i(j)]` is a lookup into a `K`-sized table
//!   pre-scaled by `γ^i`, so `γ^{2i}(x² − x) = H(H − γ^i)` needs no
//!   batching multiply in the round loop (legacy `SharedRaPolynomials`
//!   pre-scaling), served by the shared `LazyFoldedRa` state machine:
//!   index-encoded for the first four binds, dense at `T/16` after.
//! - **Categorical startup products.** After address binding, values still
//!   come from the address table (or zero on cold RAM rows). In the first
//!   two cycle rounds, sufficiently small alphabets let us precompute the
//!   quadratic coefficients once per category pair instead of multiplying
//!   each cycle's gathered values. Large alphabets and small traces retain
//!   the original deferred-product loop.
//! - **Split-eq / Gruen round messages (cycle phase).** Only the constant
//!   and leading coefficients of the inner quadratic are accumulated, in
//!   deferred-reduction lanes at every level (per-row products, per-block
//!   `e_in` folds, cross-block `e_out` folds); the cubic is reconstructed
//!   from `s(0)+s(1) = previous_claim` via
//!   [`jolt_poly::GruenRound::gruen_poly_deg_3`]. The stage-6a
//!   `eq(r_address, reference_address)` scalar rides in the split-eq
//!   scaling factor, mirroring the reference's `EqAddressCycle` derived
//!   table exactly.
//!
//! The address phase's round loop runs over the `2^log_k_chunk`-point chunk
//! domain (16–256 points) — negligible next to the `T`-scale table
//! construction — so it reuses the reference kernel's explicit four-point
//! sampling verbatim; only the table construction is replaced.
//!
//! Cross-stage carry: both prepares share the packed stage-5 rows through
//! `SharedInstructionRows`, whose docs own the carry protocol.

use crate::optimized::support::eq_round_error;
use std::collections::BTreeMap;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomial;
#[cfg(test)]
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_claims::protocols::jolt::JoltRelationId;
use jolt_claims::protocols::jolt::{BooleanityPublic, JoltDerivedId, JoltOpeningId};
use jolt_claims::OutputClaims;
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{try_eq_mle, BindingOrder, GruenSplitEqPolynomial, Polynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage6a::booleanity::{
    BooleanityAddressPhase, BooleanityAddressPhaseChallenges, BooleanityAddressPhaseOutputClaims,
};
use jolt_verifier::stages::stage6b::booleanity::{Booleanity, BooleanityCyclePhaseChallenges};
use jolt_witness::witnesses::RaChunkSelector;
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa};
#[cfg(test)]
use super::one_hot_histograms::pushforwards;
use super::one_hot_histograms::{ColumnSelector, FamilySelectors, HistogramInput};
use super::support::{gamma_powers, pin_derived_term_if_derived, GruenRoundMessage, RoundProgress};
use crate::constant_suffix::ConstantSuffix;
use crate::instruction_rows::InstructionCycleRow;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

struct BooleanityColumns {
    openings: Vec<JoltOpeningId>,
    selectors: Vec<ColumnSelector>,
}

impl BooleanityColumns {
    fn new<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        dimensions: BooleanityDimensions,
    ) -> Result<Self, KernelError<F>> {
        let log_t = dimensions.log_t;
        let log_k_chunk = dimensions.log_k_chunk;
        let layout = dimensions.layout;
        let openings = layout
            .openings(JoltRelationId::Booleanity)
            .collect::<Vec<_>>();
        for opening in &openings {
            let shape = witness.shape(opening.polynomial_id())?;
            if shape.log_rows != log_k_chunk + log_t {
                return Err(KernelError::TableSizeMismatch {
                    table: format!("{opening:?}"),
                    expected: 1usize << (log_k_chunk + log_t),
                    got: shape.rows(),
                });
            }
        }
        let selectors = layout
            .polynomials()
            .map(|polynomial| {
                Ok(match polynomial {
                    JoltRaPolynomial::Instruction(index) => ColumnSelector::Instruction(
                        RaChunkSelector::new(index, layout.instruction(), log_k_chunk)?,
                    ),
                    JoltRaPolynomial::Bytecode(index) => ColumnSelector::Bytecode(
                        RaChunkSelector::new(index, layout.bytecode(), log_k_chunk)?,
                    ),
                    JoltRaPolynomial::Ram(index) => {
                        ColumnSelector::Ram(RaChunkSelector::new(index, layout.ram(), log_k_chunk)?)
                    }
                })
            })
            .collect::<Result<Vec<_>, KernelError<F>>>()?;
        debug_assert_eq!(openings.len(), selectors.len());
        Ok(Self {
            openings,
            selectors,
        })
    }
}

/// Canonical-layout masses `G_i[k] = Σ_{j : hot_i(j) = k} eq(point, j)`.
/// Instruction and bytecode digit-zero masses follow from total weight one;
/// RAM may be cold, so every RAM bucket is accumulated directly.
#[cfg(test)]
fn cycle_pushforward<F: JoltField>(
    rows: &ConstantSuffix<InstructionCycleRow>,
    layout: JoltRaPolynomialLayout,
    k_chunk: usize,
    point: &[F],
) -> Result<Vec<Vec<F>>, KernelError<F>> {
    let families = FamilySelectors::new::<F>(
        (layout.instruction(), layout.bytecode(), layout.ram()),
        k_chunk.trailing_zeros() as usize,
    )?;
    let mut masses = pushforwards(rows, point, &families, k_chunk, true)?;
    recover_zero_masses(&mut masses, layout.instruction() + layout.bytecode());
    Ok(masses)
}

fn recover_zero_masses<F: JoltField>(masses: &mut [Vec<F>], total: usize) {
    for mass in &mut masses[..total] {
        mass[0] = F::one() - mass[1..].iter().copied().sum::<F>();
    }
}

pub struct OptimizedBooleanityAddress;

impl<F: JoltField> PrepareKernel<F, BooleanityAddressPhase<F>> for OptimizedBooleanityAddress {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        Self::prepare_with_histogram(session, witness, inputs, |_, _, _| Ok(None))
    }
}

impl OptimizedBooleanityAddress {
    pub(super) fn prepare_with_histogram<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
        histogram: impl FnOnce(
            &mut ProofSession,
            &dyn JoltWitnessPlane<F>,
            &HistogramInput<'_, F>,
        ) -> Result<Option<Vec<Vec<F>>>, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let BooleanityAddressPhaseChallenges {
            reference_address,
            gamma,
        } = inputs.challenges;
        let reference_cycle = relation.reference_cycle();
        if reference_address.len() != dimensions.log_k_chunk
            || reference_cycle.len() != dimensions.log_t
        {
            return Err(KernelError::InvariantViolation {
                reason: "booleanity reference point lengths disagree with the dimensions",
            });
        }

        drop(BooleanityColumns::new(witness, dimensions)?);
        let rows = InstructionCycleRow::shared_for_next_consumer(
            session,
            witness,
            1usize << dimensions.log_t,
        )?;
        let families = FamilySelectors::new::<F>(
            (
                dimensions.layout.instruction(),
                dimensions.layout.bytecode(),
                dimensions.layout.ram(),
            ),
            dimensions.log_k_chunk,
        )?;
        let mut masses = match histogram(
            session,
            witness,
            &HistogramInput {
                selectors: &families,
                point: &reference_cycle,
                radix: 1 << dimensions.log_k_chunk,
            },
        )? {
            Some(masses) => masses,
            None => HistogramInput {
                selectors: &families,
                point: &reference_cycle,
                radix: 1 << dimensions.log_k_chunk,
            }
            .cpu(&rows)?,
        };
        recover_zero_masses(
            &mut masses,
            dimensions.layout.instruction() + dimensions.layout.bytecode(),
        );

        Ok(Box::new(OptimizedBooleanityAddressKernel::new(
            relation.rounds(),
            *gamma,
            reference_address,
            masses,
        )))
    }
}

/// The address-phase kernel: the reference kernel's round machinery over
/// pushforward-built tables. The linear term binds `A_i[k] = G_i[k]` as a
/// plain multilinear; the squared term binds `B_i[k]` (same initial masses)
/// with squared weights, because binding squares the one-hot's accumulated
/// eq factor. The initial `A = B` makes the input claim exactly zero.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OptimizedBooleanityAddressKernel<F: JoltField> {
    progress: RoundProgress,
    /// Per checked polynomial, its `γ^{2i}` batching weight, in the layout's
    /// canonical order.
    gamma_weights: Vec<F>,
    linear: Vec<Polynomial<F>>,
    /// Raw vectors because the squared-weight bind is not a multilinear bind.
    squared: Vec<Vec<F>>,
    eq_address: Polynomial<F>,
}

impl<F: JoltField> OptimizedBooleanityAddressKernel<F> {
    fn new(rounds: usize, gamma: F, reference_address: &[F], masses: Vec<Vec<F>>) -> Self {
        let linear: Vec<Polynomial<F>> = masses.into_iter().map(Polynomial::new).collect();
        let squared: Vec<Vec<F>> = linear.iter().map(|table| table.evals().to_vec()).collect();
        let mut gamma_weights = Vec::with_capacity(linear.len());
        let mut weight = F::one();
        let gamma_sqr = gamma * gamma;
        for _ in 0..linear.len() {
            gamma_weights.push(weight);
            weight *= gamma_sqr;
        }
        Self {
            progress: RoundProgress::new(rounds),
            gamma_weights,
            linear,
            squared,
            eq_address: Polynomial::new(eq_table(reference_address)),
        }
    }

    fn bind(&mut self, challenge: F) {
        let one_minus_sqr = (F::one() - challenge) * (F::one() - challenge);
        let challenge_sqr = challenge * challenge;
        for table in &mut self.linear {
            table.bind_with_order(challenge, BindingOrder::LowToHigh);
        }
        for table in &mut self.squared {
            let half = table.len() / 2;
            for k in 0..half {
                table[k] = one_minus_sqr * table[2 * k] + challenge_sqr * table[2 * k + 1];
            }
            table.truncate(half);
        }
        self.eq_address
            .bind_with_order(challenge, BindingOrder::LowToHigh);
        self.progress.advance();
    }
}

impl<F: JoltField> ProveRounds<F> for OptimizedBooleanityAddressKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let half = self.eq_address.evals().len() / 2;
        let mut evals = [F::zero(); 4];
        for (c, eval) in evals.iter_mut().enumerate() {
            let point = F::from_u64(c as u64);
            let point_sqr = point * point;
            let one_minus_sqr = (F::one() - point) * (F::one() - point);
            let mut sum = F::zero();
            for y in 0..half {
                let mut inner = F::zero();
                for ((weight, linear), squared) in self
                    .gamma_weights
                    .iter()
                    .zip(&self.linear)
                    .zip(&self.squared)
                {
                    let squared_ext =
                        one_minus_sqr * squared[2 * y] + point_sqr * squared[2 * y + 1];
                    let linear_ext =
                        linear.sumcheck_round_eval_with_order(y, point, BindingOrder::LowToHigh);
                    inner += *weight * (squared_ext - linear_ext);
                }
                sum += self.eq_address.sumcheck_round_eval_with_order(
                    y,
                    point,
                    BindingOrder::LowToHigh,
                ) * inner;
            }
            *eval = sum;
        }

        let round_sum = evals[0] + evals[1];
        if round_sum != previous_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: previous_claim,
                actual: round_sum,
            });
        }
        Ok(UnivariatePoly::from_evals(&evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField> SumcheckKernel<F> for OptimizedBooleanityAddressKernel<F> {
    type Relation = BooleanityAddressPhase<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<BooleanityAddressPhaseOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let mut inner = F::zero();
        for ((weight, linear), squared) in self
            .gamma_weights
            .iter()
            .zip(&self.linear)
            .zip(&self.squared)
        {
            inner += *weight * (squared[0] - linear.evals()[0]);
        }
        Ok(BooleanityAddressPhaseOutputClaims {
            intermediate: self.eq_address.evals()[0] * inner,
        })
    }
}

pub struct OptimizedBooleanityCycle;

impl<F: JoltField> PrepareKernel<F, Booleanity<F>> for OptimizedBooleanityCycle {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, Booleanity<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = Booleanity<F>>>, KernelError<F>> {
        Ok(Box::new(OptimizedBooleanityCycleKernel::prepare(
            session, witness, inputs,
        )?))
    }
}

impl<F: JoltField> OptimizedBooleanityCycleKernel<F> {
    fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, Booleanity<F>>,
    ) -> Result<Self, KernelError<F>> {
        let relation = inputs.relation;
        let dimensions = relation.dimensions();
        let r_address = relation.r_address();
        let reference_address = relation.reference_address();
        let reference_cycle = relation.reference_cycle();
        if r_address.len() != dimensions.log_k_chunk || reference_cycle.len() != dimensions.log_t {
            return Err(KernelError::InvariantViolation {
                reason: "booleanity cycle-phase point lengths disagree with the dimensions",
            });
        }
        let columns = BooleanityColumns::new(witness, dimensions)?;
        let rows = InstructionCycleRow::shared(session, witness, 1usize << dimensions.log_t)?;

        // The fixed address eq factor of the `EqAddressCycle` public; rides
        // in the split-eq scaling so round messages and the bound scalar
        // carry it exactly like the reference's derived table.
        let address_scalar = try_eq_mle(r_address, reference_address).map_err(|_| {
            KernelError::InvariantViolation {
                reason: "booleanity address point and reference length mismatch",
            }
        })?;
        let eq_address = eq_table(r_address);
        let count = columns.selectors.len();
        let opening_unscale = inputs.challenges.gamma.inverse().map_or_else(
            || vec![F::one(); count],
            |gamma_inv| gamma_powers(gamma_inv, count),
        );
        let gamma_powers = gamma_powers(inputs.challenges.gamma, count);
        // Zero gamma disables all but the first summand, but every RA opening is
        // still required. Keep disabled columns unscaled rather than losing them.
        let tables: Vec<Vec<F>> = gamma_powers
            .iter()
            .map(|rho| {
                if rho.is_zero() {
                    eq_address.clone()
                } else {
                    eq_address.iter().map(|eq| *rho * *eq).collect()
                }
            })
            .collect();

        Ok(Self {
            progress: RoundProgress::new(relation.rounds()),
            eq: GruenSplitEqPolynomial::new_with_scaling(
                reference_cycle,
                BindingOrder::LowToHigh,
                Some(address_scalar),
            ),
            tables: Some(LazyFoldedRa::new(
                tables,
                BooleanityChunks {
                    prefix_len: rows.prefix_len(),
                    rows,
                    selectors: columns.selectors,
                    instruction_chunks: dimensions.layout.instruction(),
                    chunk_bits: dimensions.log_k_chunk,
                },
            )),
            gamma_powers,
            opening_unscale,
            openings: columns.openings,
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct BooleanityChunks {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    prefix_len: usize,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    selectors: Vec<ColumnSelector>,
    instruction_chunks: usize,
    chunk_bits: usize,
}

mod bulk;
#[cfg(feature = "metal")]
pub(crate) mod metal;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OptimizedBooleanityCycleKernel<F: JoltField> {
    progress: RoundProgress,
    /// Split-eq over the reference cycle, scaled by
    /// `eq(r_address, reference_address)` — together the reference's
    /// `EqAddressCycle` derived table.
    eq: GruenSplitEqPolynomial<F>,
    tables: Option<LazyFoldedRa<F, BooleanityChunks>>,
    gamma_powers: Vec<F>,
    opening_unscale: Vec<F>,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    openings: Vec<JoltOpeningId>,
}

impl<F: JoltField> OptimizedBooleanityCycleKernel<F> {
    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        self.tables
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "booleanity host state",
            })?
            .bind(challenge);
        self.advance_bind(challenge)?;
        Ok(())
    }
    fn advance_bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        self.eq
            .round_mut()
            .ok_or_else(|| eq_round_error(self.progress.bound()))?
            .bind(challenge);
        self.progress.advance();
        Ok(())
    }
}

// Shared nonlinear constant for categorical CPU products and the Metal
// width-one lookup. Callers supply the cold category as an ordinary zero.
fn categorical_constants<F: JoltField>(
    values: impl IntoIterator<Item = F>,
    rho: F,
) -> impl Iterator<Item = F> {
    values.into_iter().map(move |value| value * (value - rho))
}

/// After address binding, every unbound value comes from a small alphabet.
/// Cache the two nonlinear coefficients over that alphabet, retaining the
/// existing exact split-equality fold. The extra category is a cold RAM row;
/// it must remain distinct from hot address zero, including after a bind.
struct CategoricalProducts<'a, F: JoltField, S, const TRIANGULAR: bool> {
    source: &'a S,
    width: usize,
    radix: usize,
    states: usize,
    products: Vec<(Vec<F>, Vec<F>)>,
}

impl<'a, F: JoltField, S: ChunkIndexSource, const TRIANGULAR: bool>
    CategoricalProducts<'a, F, S, TRIANGULAR>
{
    fn square_entries(states: usize) -> usize {
        if TRIANGULAR {
            states * (states + 1) / 2
        } else {
            states * states
        }
    }

    #[inline]
    fn square_index(&self, lo: usize, hi: usize) -> usize {
        if TRIANGULAR {
            Self::square_entries(lo.max(hi)) + lo.min(hi)
        } else {
            lo * self.states + hi
        }
    }

    fn fits_budget(width: usize, addresses: usize, cycles: usize) -> bool {
        if width != 1 && width != 2 {
            return false;
        }
        let Some(states) = addresses
            .checked_add(1)
            .and_then(|radix| radix.checked_pow(width as u32))
            .filter(|states| *states <= 289)
        else {
            return false;
        };
        // Cached products, construction temporary and lazy branches fit
        // within the existing T/16 dense allocation budget per family.
        Self::square_entries(states) + 2 * states + width * addresses <= cycles / 16
    }

    fn new(tables: &'a [Vec<F>], width: usize, source: &'a S, rho: &[F]) -> Self {
        let addresses = tables[0].len() / width;
        let radix = addresses + 1;
        let states = radix.pow(width as u32);
        // The leading columns with a nonzero coefficient; each column's
        // tables are independent of the others'.
        let active = tables
            .iter()
            .zip(rho)
            .take_while(|(_, rho)| !rho.is_zero())
            .count();
        let column = |(table, rho): (&Vec<F>, &F)| {
            let values: Vec<F> = (0..states)
                .map(|mut state| {
                    let mut value = F::zero();
                    for branch in 0..width {
                        let address = state % radix;
                        state /= radix;
                        if address < addresses {
                            value += table[branch * addresses + address];
                        }
                    }
                    value
                })
                .collect();
            let constants = categorical_constants(values.iter().copied(), *rho).collect();
            let mut squares = Vec::with_capacity(Self::square_entries(states));
            for (row, lo) in values.iter().enumerate() {
                // (hi - lo)^2 = (lo - hi)^2, including cold RAM categories.
                let columns = if TRIANGULAR { row + 1 } else { states };
                squares.extend(values[..columns].iter().map(|hi| (*hi - *lo).square()));
            }
            (constants, squares)
        };
        #[cfg(feature = "parallel")]
        let products = tables[..active]
            .par_iter()
            .zip(&rho[..active])
            .map(column)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let products = tables[..active]
            .iter()
            .zip(&rho[..active])
            .map(column)
            .collect();
        Self {
            source,
            width,
            radix,
            states,
            products,
        }
    }

    /// Borrow the canonical constant and difference-square tables without
    /// changing the CPU visitor or making a flattened host copy.
    #[cfg(feature = "metal")]
    fn column_tables(&self) -> impl ExactSizeIterator<Item = (&[F], &[F])> {
        self.products
            .iter()
            .map(|(constants, squares)| (constants.as_slice(), squares.as_slice()))
    }

    #[inline]
    fn state(&self, family: usize, row: usize) -> usize {
        let first = self
            .source
            .index(family, row * self.width)
            .unwrap_or(self.radix - 1);
        if self.width == 1 {
            first
        } else {
            first
                + self.radix
                    * self
                        .source
                        .index(family, row * self.width + 1)
                        .unwrap_or(self.radix - 1)
        }
    }

    fn lookup(
        &self,
        eq: &GruenSplitEqPolynomial<F>,
        round: usize,
        claim: F,
        prefix_pairs: usize,
        tail_mass: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let lanes = eq.par_fold_out_in_prefix(
            prefix_pairs,
            || [F::Accumulator::default(); 2],
            |lanes, row, _, weight| {
                // These are sums of field elements, so defer reduction across
                // the columns just as the outer lanes defer it across rows.
                let mut constant = F::Accumulator::default();
                let mut leading = F::Accumulator::default();
                self.source.for_each_category_pair(
                    self.width,
                    row,
                    self.radix,
                    self.products.len(),
                    |family, lo, hi| {
                        let (constants, squares) = &self.products[family];
                        constant.add(constants[lo]);
                        leading.add(squares[self.square_index(lo, hi)]);
                    },
                );
                lanes[0].fmadd(weight, constant.reduce());
                lanes[1].fmadd(weight, leading.reduce());
            },
            |_, weight, lanes| {
                let mut out = [F::Accumulator::default(); 2];
                out[0].fmadd(weight, lanes[0].reduce());
                out[1].fmadd(weight, lanes[1].reduce());
                out
            },
            |mut a, b| {
                a[0].merge(b[0]);
                a[1].merge(b[1]);
                a
            },
        );
        eq.round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(
                lanes[0].reduce() + tail_mass,
                lanes[1].reduce(),
                claim,
                round,
                || {
                    tail_mass
                        + eq.par_fold_out_in_prefix(
                            prefix_pairs,
                            F::zero,
                            |sum, row, _, weight| {
                                let value = self.products.iter().enumerate().fold(
                                    F::zero(),
                                    |value, (family, (constants, _))| {
                                        value + constants[self.state(family, 2 * row + 1)]
                                    },
                                );
                                *sum += weight * value;
                            },
                            |_, weight, sum| weight * sum,
                            |a, b| a + b,
                        )
                },
            )
    }
}

impl<F: JoltField> ProveRounds<F> for OptimizedBooleanityCycleKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        self.message(round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind)?;
        Ok(())
    }
}

impl<F: JoltField> OptimizedBooleanityCycleKernel<F> {
    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let folded = self
            .tables
            .as_ref()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "booleanity host state",
            })?;
        let prefix_pairs = folded.prefix_len().div_ceil(2);
        let tail = folded
            .tail_values()
            .iter()
            .zip(&self.gamma_powers)
            .take_while(|(_, rho)| !rho.is_zero())
            .map(|(value, rho)| *value * (*value - *rho))
            .sum::<F>();
        let tail_mass = self.eq.suffix_weight(prefix_pairs) * tail;
        if let LazyFoldedRa::Lazy {
            tables,
            width,
            factors: 1,
            source,
            ..
        } = folded
        {
            if !tables.is_empty() {
                let addresses = tables[0].len() / width;
                let cycles = source.cycles();
                if CategoricalProducts::<F, BooleanityChunks, false>::fits_budget(
                    *width, addresses, cycles,
                ) {
                    return CategoricalProducts::<F, _, false>::new(
                        tables,
                        *width,
                        source,
                        &self.gamma_powers,
                    )
                    .lookup(
                        &self.eq,
                        round,
                        previous_claim,
                        prefix_pairs,
                        tail_mass,
                    );
                }
                // Retain direct indexing whenever the full table fits. The
                // compact table enables caching without increasing its budget.
                if CategoricalProducts::<F, BooleanityChunks, true>::fits_budget(
                    *width, addresses, cycles,
                ) {
                    return CategoricalProducts::<F, _, true>::new(
                        tables,
                        *width,
                        source,
                        &self.gamma_powers,
                    )
                    .lookup(
                        &self.eq,
                        round,
                        previous_claim,
                        prefix_pairs,
                        tail_mass,
                    );
                }
            }
        }
        let tables = folded;
        let gamma_powers = &self.gamma_powers;
        let num_polys = gamma_powers.len();
        let active_polys = gamma_powers.iter().take_while(|rho| !rho.is_zero()).count();
        let paired = tables.paired_lo_hi(active_polys);

        struct Scratch<F: JoltField> {
            lanes: [F::Accumulator; 2],
            pairs: Vec<(F, F)>,
        }

        // Inner quadratic `q(X) = Σ_j eq_rest(j) · Σ_i (H_i(X)² − γ^i·H_i(X))`:
        // constant coefficient from `H` at 0, leading coefficient from the
        // pair delta — the pre-scaling makes `γ^{2i}(x² − x) = H(H − γ^i)`.
        // Per-row products accumulate unreduced, reduce once, and fold into
        // the block lanes by `e_in`; blocks fold by `e_out` (legacy
        // `par_fold_out_in_unreduced`).
        let block_lanes = self.eq.par_fold_out_in_prefix(
            prefix_pairs,
            || Scratch {
                lanes: [F::Accumulator::default(); 2],
                pairs: vec![(F::zero(), F::zero()); num_polys],
            },
            |scratch, row, _x_in, e_in| {
                if let Some(paired) = &paired {
                    paired.gather(row, &mut scratch.pairs);
                } else {
                    tables.lo_hi_all(row, &mut scratch.pairs);
                }
                let mut constant = F::Accumulator::default();
                let mut leading = F::Accumulator::default();
                for ((h_0, h_1), rho) in scratch.pairs.iter().zip(gamma_powers).take(active_polys) {
                    let delta = *h_1 - *h_0;
                    constant.fmadd(*h_0, *h_0 - *rho);
                    leading.fmadd(delta, delta);
                }
                scratch.lanes[0].fmadd(e_in, constant.reduce());
                scratch.lanes[1].fmadd(e_in, leading.reduce());
            },
            |_x_out, e_out, scratch| {
                let mut out = [F::Accumulator::default(); 2];
                out[0].fmadd(e_out, scratch.lanes[0].reduce());
                out[1].fmadd(e_out, scratch.lanes[1].reduce());
                out
            },
            |mut a, b| {
                a[0].merge(b[0]);
                a[1].merge(b[1]);
                a
            },
        );
        self.eq
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(
                block_lanes[0].reduce() + tail_mass,
                block_lanes[1].reduce(),
                previous_claim,
                round,
                || {
                    tail_mass
                        + self.eq.par_fold_out_in_prefix(
                            prefix_pairs,
                            || {
                                (
                                    vec![(F::zero(), F::zero()); num_polys],
                                    F::Accumulator::default(),
                                )
                            },
                            |(pairs, sum), row, _, weight| {
                                if let Some(paired) = &paired {
                                    paired.gather(row, pairs);
                                } else {
                                    tables.lo_hi_all(row, pairs);
                                }
                                let mut value = F::Accumulator::default();
                                for ((_, hi), rho) in
                                    pairs.iter().zip(gamma_powers).take(active_polys)
                                {
                                    value.fmadd(*hi, *hi - *rho);
                                }
                                sum.fmadd(weight, value.reduce());
                            },
                            |_, weight, (_, sum)| weight * sum.reduce(),
                            |a, b| a + b,
                        )
                },
            )
    }
}

impl<F: JoltField> SumcheckKernel<F> for OptimizedBooleanityCycleKernel<F> {
    type Relation = Booleanity<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        // Disabled columns were retained unscaled; the unit factor preserves
        // their opening values when gamma is zero.
        let tables = self
            .tables
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "booleanity host state missing at extraction",
            })?;
        let values: BTreeMap<JoltOpeningId, F> = self
            .openings
            .iter()
            .copied()
            .enumerate()
            .map(|(i, id)| (id, tables.value(i, 0) * self.opening_unscale[i]))
            .collect();
        SumcheckOutputClaims::<F, Self::Relation>::from_opening_values(|id| values.get(id).copied())
            .map_err(SumcheckKernelError::from)
    }

    /// The split-eq scalar (fully bound `EqAddressCycle`) against the
    /// verifier's `derive_output_term` — the same drift detector the naive
    /// tier runs on its hand-materialized derived table.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &BooleanityCyclePhaseChallenges<F>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        pin_derived_term_if_derived(
            relation,
            JoltDerivedId::from(BooleanityPublic::EqAddressCycle),
            input_points,
            output_points,
            challenges,
            self.eq.current_scalar(),
        )
    }
}

/// Trace-backed test fixtures shared by the optimized-kernel parity tests
/// (this module and `optimized::ram_hamming_booleanity`): a tiny consistent
/// trace behind a full witness plane, so the reference kernels' dense
/// `oracle_table` grids and the optimized kernels' typed bundle rows
/// describe the same witness by construction.
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixture construction")]
pub(crate) mod testing {
    use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
    use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
    use jolt_claims::protocols::jolt::{
        JoltCommittedPolynomial, JoltOneHotConfig, JoltPolynomialId,
    };
    use jolt_field::Fr;
    use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
    use jolt_program::preprocess::{
        BytecodePreprocessing, JoltProgramPreprocessing, RAMPreprocessing,
    };
    use jolt_riscv::{JoltInstructionKind, JoltInstructionRow, NormalizedOperands, RV64IMAC_JOLT};
    use jolt_riscv::{
        JoltTraceRow as TraceRow, RamAccess, RamRead, RamWrite, RegisterRead, RegisterState,
        RegisterWrite,
    };
    use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, JoltWitnessOracle, TraceBackend};

    const LOAD: JoltInstructionRow = JoltInstructionRow {
        instruction_kind: JoltInstructionKind::LD,
        address: 0x8000_0000,
        operands: NormalizedOperands {
            rd: Some(1),
            rs1: Some(2),
            rs2: None,
            imm: 3,
        },
        virtual_sequence_remaining: None,
        is_first_in_sequence: false,
        is_compressed: false,
    };
    const STORE: JoltInstructionRow = JoltInstructionRow {
        instruction_kind: JoltInstructionKind::SD,
        address: 0x8000_0004,
        operands: NormalizedOperands {
            rd: None,
            rs1: Some(1),
            rs2: Some(3),
            imm: 8,
        },
        ..LOAD
    };
    const ALU: JoltInstructionRow = JoltInstructionRow {
        instruction_kind: JoltInstructionKind::ADDI,
        address: 0x8000_0008,
        operands: NormalizedOperands {
            rd: Some(1),
            rs1: Some(2),
            rs2: None,
            imm: 3,
        },
        ..LOAD
    };

    pub(crate) fn load_row(address: u64) -> TraceRow {
        TraceRow::new(
            LOAD,
            RegisterState {
                rs1: Some(RegisterRead {
                    register: 2,
                    value: 5,
                }),
                rd: Some(RegisterWrite {
                    register: 1,
                    pre_value: 0,
                    post_value: 8,
                }),
                ..Default::default()
            },
            RamAccess::Read(RamRead { address, value: 8 }),
            1,
        )
        .unwrap()
    }

    pub(crate) fn store_row(address: u64) -> TraceRow {
        TraceRow::new(
            STORE,
            RegisterState {
                rs1: Some(RegisterRead {
                    register: 1,
                    value: 8,
                }),
                rs2: Some(RegisterRead {
                    register: 3,
                    value: 11,
                }),
                ..Default::default()
            },
            RamAccess::Write(RamWrite {
                address,
                pre_value: 7,
                post_value: 11,
            }),
            2,
        )
        .unwrap()
    }

    pub(crate) fn no_op_row() -> TraceRow {
        TraceRow::new(
            JoltInstructionRow::default(),
            RegisterState::default(),
            RamAccess::NoOp,
            0,
        )
        .unwrap()
    }

    pub(crate) fn with_booleanity_backend<R>(
        log_t: usize,
        log_k_chunk: u8,
        f: impl FnOnce(&TraceBackend, BooleanityDimensions) -> R,
    ) -> R {
        with_booleanity_backend_prefix(log_t, log_k_chunk, 4, f)
    }

    /// Repeat the canonical fixture rows to exercise physical-prefix boundaries.
    pub(crate) fn with_booleanity_backend_prefix<R>(
        log_t: usize,
        log_k_chunk: u8,
        physical_rows: usize,
        f: impl FnOnce(&TraceBackend, BooleanityDimensions) -> R,
    ) -> R {
        let alu = TraceRow::new(
            ALU,
            RegisterState {
                rs1: Some(RegisterRead {
                    register: 2,
                    value: 5,
                }),
                rd: Some(RegisterWrite {
                    register: 1,
                    pre_value: 8,
                    post_value: 11,
                }),
                ..Default::default()
            },
            RamAccess::NoOp,
            3,
        )
        .unwrap();
        let rows = vec![
            load_row(0x8000_1000),
            store_row(0x8000_1008),
            no_op_row(),
            alu,
        ];
        let rows = rows
            .into_iter()
            .cycle()
            .take(physical_rows.min(1 << log_t))
            .collect();
        with_trace_backend(log_t, log_k_chunk, rows, f)
    }

    /// Runs `f` against a trace backend over `rows` of the fixture program
    /// (padded by the backend up to `2^log_t`). Booleanity dimensions are
    /// probed off the backend's own servable set so test and backend
    /// geometry cannot drift.
    pub(crate) fn with_trace_backend<R>(
        log_t: usize,
        log_k_chunk: u8,
        rows: Vec<TraceRow>,
        f: impl FnOnce(&TraceBackend, BooleanityDimensions) -> R,
    ) -> R {
        use std::sync::Arc;
        let preprocessing = Arc::new(JoltProgramPreprocessing {
            bytecode: BytecodePreprocessing::preprocess(
                vec![LOAD, STORE, ALU],
                LOAD.address as u64,
                RV64IMAC_JOLT,
            )
            .unwrap(),
            ram: RAMPreprocessing::default(),
            memory_layout: Default::default(),
            max_padded_trace_length: 4.max(1 << log_t),
        });
        let program = Arc::new(JoltProgram::default());

        let config = JoltVmWitnessConfig::new(
            log_t,
            64,
            JoltOneHotConfig {
                log_k_chunk,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        );
        let inputs = JoltVmWitnessInputs::new(
            &program,
            &preprocessing,
            TraceOutput::new(TraceData::new(rows), Default::default(), None, None),
        );
        let backend = TraceBackend::new(config, inputs);

        let probe = |family: fn(usize) -> JoltCommittedPolynomial| {
            (0..64)
                .take_while(|index| {
                    JoltWitnessOracle::<Fr>::shape(
                        &backend,
                        JoltPolynomialId::Committed(family(*index)),
                    )
                    .is_ok()
                })
                .count()
        };
        let layout = JoltRaPolynomialLayout::new(
            probe(JoltCommittedPolynomial::InstructionRa),
            probe(JoltCommittedPolynomial::BytecodeRa),
            probe(JoltCommittedPolynomial::RamRa),
        )
        .unwrap();
        let dimensions = BooleanityDimensions::new(layout, log_t, log_k_chunk as usize);
        f(&backend, dimensions)
    }

    pub(crate) fn test_challenge(round: usize) -> Fr {
        use jolt_field::Ring;
        Fr::from_u64(0x1234_5678 + 1000 * round as u64 + 7)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use crate::optimized::parity::ExceptionalEq;
    use jolt_claims::protocols::jolt::JoltChallengeId;
    use jolt_claims::{InputClaims, OutputClaims, SumcheckChallenges};
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, Ring, Zero};
    use jolt_poly::EqPolynomial;
    use jolt_verifier::stages::relations::ConcreteSumcheckChallenges;
    use jolt_verifier::stages::stage6b::booleanity::BooleanityInputClaims;
    use jolt_witness::JoltWitnessOracle;

    use super::testing::{test_challenge, with_booleanity_backend};
    use super::*;
    use crate::instruction_rows::{SharedInstructionRows, SharedInstructionRowsWeak};
    use crate::ReferenceBackend;

    fn check_address_masses<F: JoltField>() {
        with_booleanity_backend(6, 4, |backend, dimensions| {
            let columns = BooleanityColumns::new::<Fr>(backend, dimensions).unwrap();
            let original = InstructionCycleRow::collect::<Fr>(backend, 64).unwrap();
            for prefix in [0, 1, 7, 8, 9, 33, 63] {
                let mut rows: Vec<_> = (0..original.len()).map(|i| original[i]).collect();
                rows[prefix..].fill(original[0]);
                for point in [
                    (0..6).map(|i| F::from_u64(19 + 3 * i)).collect(),
                    vec![F::zero(); 6],
                    vec![F::one(); 6],
                ] {
                    let weights = EqPolynomial::<F>::evals(&point, None);
                    let expected: Vec<Vec<F>> = columns
                        .selectors
                        .iter()
                        .map(|selector| {
                            (0..16)
                                .map(|k| {
                                    rows.iter()
                                        .zip(&weights)
                                        .filter(|(row, _)| selector.index(row) == Some(k))
                                        .map(|(_, weight)| *weight)
                                        .sum()
                                })
                                .collect()
                        })
                        .collect();
                    assert_eq!(
                        cycle_pushforward(&rows.clone().into(), dimensions.layout, 16, &point)
                            .unwrap(),
                        expected,
                    );
                }
            }
        });
    }

    #[test]
    fn address_masses_include_constant_suffix_at_exceptional_points() {
        check_address_masses::<Fr>();
    }

    #[cfg(feature = "akita")]
    #[test]
    fn address_masses_include_constant_suffix_at_exceptional_points_akita() {
        check_address_masses::<Prime128Offset6A23801F>();
    }

    #[expect(clippy::type_complexity)]
    fn drive_lockstep<R>(
        mut reference: Box<dyn SumcheckKernel<Fr, Relation = R>>,
        mut optimized: Box<dyn SumcheckKernel<Fr, Relation = R>>,
        input_claim: Fr,
    ) -> (
        Box<dyn SumcheckKernel<Fr, Relation = R>>,
        Box<dyn SumcheckKernel<Fr, Relation = R>>,
        Vec<Fr>,
    )
    where
        R: ConcreteSumcheck<Fr>,
        SumcheckInputClaims<Fr, R>: InputClaims<Fr>,
        SumcheckOutputClaims<Fr, R>: OutputClaims<Fr>,
        ConcreteSumcheckChallenges<Fr, R>: SumcheckChallenges<Fr, JoltChallengeId>,
    {
        let rounds = reference.num_rounds();
        assert_eq!(rounds, optimized.num_rounds());
        let mut claim = input_claim;
        let mut bind = None;
        let mut challenges = Vec::new();
        for round in 0..rounds {
            let expected = reference.prove_round(bind, round, claim).unwrap();
            let actual = optimized.prove_round(bind, round, claim).unwrap();
            assert_eq!(expected, actual, "round {round} polynomial mismatch");
            let challenge = test_challenge(round);
            claim = expected.evaluate(challenge);
            challenges.push(challenge);
            bind = Some(challenge);
        }
        if let Some(last) = challenges.last() {
            reference.finish_rounds(*last).unwrap();
            optimized.finish_rounds(*last).unwrap();
        }
        (reference, optimized, challenges)
    }

    fn point(seed: u64, len: usize) -> Vec<Fr> {
        (0..len as u64)
            .map(|index| Fr::from_u64(seed + 37 * index + 5))
            .collect()
    }

    fn cycle_relation(
        dimensions: BooleanityDimensions,
        r_address: Vec<Fr>,
        reference_address: Vec<Fr>,
        reference_cycle: Vec<Fr>,
    ) -> Booleanity<Fr> {
        Booleanity::new(dimensions, r_address, reference_address, reference_cycle)
    }

    /// Brute-forces the cycle-phase input claim from the dense one-hot
    /// grids: `Σ_j eq_rr · eq_cycle(j) · Σ_i γ^{2i} (x_i(j)² − x_i(j))` with
    /// `x_i` the address-folded rows — independent of both kernels.
    fn brute_force_cycle_claim(
        backend: &dyn JoltWitnessOracle<Fr>,
        dimensions: BooleanityDimensions,
        r_address: &[Fr],
        reference_address: &[Fr],
        reference_cycle: &[Fr],
        gamma: Fr,
    ) -> Fr {
        let eq_address = EqPolynomial::new(r_address.to_vec()).evaluations();
        let address_scalar = try_eq_mle(r_address, reference_address).unwrap();
        let eq_cycle = EqPolynomial::new(reference_cycle.to_vec()).evaluations();
        let log_t = dimensions.log_t;
        let gamma_sqr = gamma * gamma;
        let mut total = Fr::from_u64(0);
        let mut weight = Fr::from_u64(1);
        for opening in dimensions.layout.openings(JoltRelationId::Booleanity) {
            let grid: Vec<Fr> = backend.oracle_table(opening.polynomial_id()).unwrap();
            for (j, eq_cycle) in eq_cycle.iter().enumerate() {
                let x: Fr = eq_address
                    .iter()
                    .enumerate()
                    .map(|(k, eq)| *eq * grid[(k << log_t) | j])
                    .sum();
                total += address_scalar * *eq_cycle * weight * (x * x - x);
            }
            weight *= gamma_sqr;
        }
        total
    }

    fn address_parity(log_t: usize, log_k_chunk: u8) {
        with_booleanity_backend(log_t, log_k_chunk, |backend, dimensions| {
            let relation = BooleanityAddressPhase::<Fr>::new(
                dimensions,
                point(900, dimensions.log_k_chunk),
                point(300, log_t),
            );
            let claims = Default::default();
            let points = Default::default();
            let challenges = BooleanityAddressPhaseChallenges {
                reference_address: point(700, dimensions.log_k_chunk),
                gamma: Fr::from_u64(31),
            };
            let reference = ReferenceBackend
                .prepare(
                    &mut ProofSession::default(),
                    backend,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();
            let mut session = ProofSession::default();
            let optimized = OptimizedBooleanityAddress
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();
            let (mut reference, mut optimized, _) =
                drive_lockstep(reference, optimized, Fr::from_u64(0));
            assert_eq!(
                reference.output_claims(&claims).unwrap(),
                optimized.output_claims(&claims).unwrap(),
            );
            assert!(
                session.state::<SharedInstructionRows>().is_some()
                    || session.state::<SharedInstructionRowsWeak>().is_some()
            );
        });
    }

    #[test]
    fn address_kernel_matches_reference() {
        address_parity(2, 4);
    }

    #[test]
    fn address_kernel_matches_reference_single_cycle_round() {
        address_parity(1, 4);
    }

    #[test]
    fn address_kernel_matches_reference_wide_chunk() {
        address_parity(2, 8);
    }

    fn cycle_parity(log_t: usize, log_k_chunk: u8, carried_indices: bool) {
        cycle_parity_with_gamma(log_t, log_k_chunk, carried_indices, Fr::from_u64(31));
    }

    fn cycle_parity_with_gamma(log_t: usize, log_k_chunk: u8, carried_indices: bool, gamma: Fr) {
        cycle_parity_case(log_t, log_k_chunk, carried_indices, gamma, None);
    }

    fn cycle_parity_case(
        log_t: usize,
        log_k_chunk: u8,
        carried_indices: bool,
        gamma: Fr,
        exceptional: Option<ExceptionalEq>,
    ) {
        with_booleanity_backend(log_t, log_k_chunk, |backend, dimensions| {
            let r_address = point(110, dimensions.log_k_chunk);
            let reference_address = point(700, dimensions.log_k_chunk);
            let reference_cycle = exceptional.map_or_else(
                || point(400, log_t),
                |case| case.point(log_t, test_challenge(0)),
            );
            let relation = cycle_relation(
                dimensions,
                r_address.clone(),
                reference_address.clone(),
                reference_cycle.clone(),
            );
            let input_claim = brute_force_cycle_claim(
                backend,
                dimensions,
                &r_address,
                &reference_address,
                &reference_cycle,
                gamma,
            );
            let claims = BooleanityInputClaims {
                address_phase: input_claim,
            };
            let points = BooleanityInputClaims {
                address_phase: point(50, dimensions.log_k_chunk),
            };
            let challenges = BooleanityCyclePhaseChallenges { gamma };

            let reference = ReferenceBackend
                .prepare(
                    &mut ProofSession::default(),
                    backend,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();
            let mut session = ProofSession::default();
            if carried_indices {
                let rows = InstructionCycleRow::collect::<Fr>(backend, 1usize << log_t).unwrap();
                session.park(SharedInstructionRows(Arc::new(rows)));
            }
            let optimized = OptimizedBooleanityCycle
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();
            if carried_indices {
                assert!(
                    session.state::<SharedInstructionRows>().is_some()
                        || session.state::<SharedInstructionRowsWeak>().is_some(),
                    "cycle prepare must park a shared-rows carry back for later consumers"
                );
            }

            let (mut reference, mut optimized, challenges_drawn) =
                drive_lockstep(reference, optimized, input_claim);
            let reference_outputs = reference.output_claims(&claims).unwrap();
            let optimized_outputs = optimized.output_claims(&claims).unwrap();
            assert_eq!(reference_outputs, optimized_outputs);
            if gamma.is_zero() {
                assert!(reference_outputs
                    .opening_values()
                    .iter()
                    .skip(1)
                    .any(|value| !value.is_zero()));
            }

            let output_points = relation
                .derive_opening_points(&challenges_drawn, &points)
                .unwrap();
            reference
                .validate_derived_tables(&relation, &points, &output_points, &challenges)
                .unwrap();
            optimized
                .validate_derived_tables(&relation, &points, &output_points, &challenges)
                .unwrap();
        });
    }

    #[test]
    fn cycle_kernel_matches_reference_at_exceptional_eq_points() {
        for bits in [4u8, 8] {
            for gamma in [Fr::from_u64(0), Fr::from_u64(31)] {
                for case in ExceptionalEq::ALL {
                    cycle_parity_case(6, bits, true, gamma, Some(case));
                }
            }
        }
    }

    #[test]
    fn cycle_kernel_matches_reference_with_zero_batching_gamma() {
        cycle_parity_with_gamma(5, 4, false, Fr::from_u64(0));
    }

    /// Round 0 reaches the categorical cache from `BooleanityChunks`: at
    /// `log_t = 12` only the triangular table fits `T/16`.
    #[test]
    fn cycle_kernel_matches_reference_with_triangular_categories() {
        cycle_parity(12, 4, false);
    }

    /// At `log_t = 13` round 0 caches with the full table.
    #[test]
    fn cycle_kernel_matches_reference_with_full_categories() {
        cycle_parity(13, 4, false);
    }

    #[test]
    fn cycle_kernel_matches_reference_single_round() {
        cycle_parity(1, 4, false);
    }

    /// `log_t = 5` drives the shared-table state machine through
    /// materialization (four staged binds, dense at `T/16`) into a dense
    /// round message. At `log_t = 4`, materialization happens only during
    /// `finish_rounds`.
    #[test]
    fn cycle_kernel_matches_reference_through_dense_rounds() {
        cycle_parity(5, 4, false);
    }

    #[test]
    fn cycle_kernel_matches_reference_materializing_at_finish() {
        cycle_parity(4, 4, false);
    }

    #[test]
    fn cycle_kernel_matches_reference_wide_chunk() {
        cycle_parity(2, 8, false);
    }

    #[test]
    fn cycle_kernel_matches_reference_with_carried_indices() {
        cycle_parity(2, 4, true);
    }

    /// The production 6a→6b sequencing: the address phase (both kernels in
    /// lockstep) stages the intermediate claim; the cycle phase consumes it
    /// with `r_address` = the reversed address challenges, reclaiming the
    /// parked index columns from the shared session. The reference kernel's
    /// round-zero check pins the intermediate claim to the cycle-phase sum,
    /// so a cross-phase orientation drift fails loudly.
    #[test]
    fn two_phase_flow_matches_reference_end_to_end() {
        let log_t = 2;
        with_booleanity_backend(log_t, 4, |backend, dimensions| {
            let reference_address = point(700, dimensions.log_k_chunk);
            let reference_cycle = point(400, log_t);
            let gamma = Fr::from_u64(31);
            // The stage-6a relation derives its reference cycle from the
            // stage-5 instruction cycle by reversal; feed the reversed
            // vector so `reference_cycle()` equals the 6b relation's.
            let instruction_r_cycle: Vec<Fr> = reference_cycle.iter().rev().copied().collect();
            let address_relation = BooleanityAddressPhase::<Fr>::new(
                dimensions,
                point(900, dimensions.log_k_chunk),
                instruction_r_cycle,
            );
            let address_claims = Default::default();
            let address_points = Default::default();
            let address_challenges = BooleanityAddressPhaseChallenges {
                reference_address: reference_address.clone(),
                gamma,
            };

            let mut session = ProofSession::default();
            let reference = ReferenceBackend
                .prepare(
                    &mut ProofSession::default(),
                    backend,
                    ProverInputs {
                        relation: &address_relation,
                        claims: &address_claims,
                        points: &address_points,
                        challenges: &address_challenges,
                    },
                )
                .unwrap();
            let optimized = OptimizedBooleanityAddress
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &address_relation,
                        claims: &address_claims,
                        points: &address_points,
                        challenges: &address_challenges,
                    },
                )
                .unwrap();
            let (mut reference, mut optimized, address_challenges_drawn) =
                drive_lockstep(reference, optimized, Fr::from_u64(0));
            let intermediate = reference.output_claims(&address_claims).unwrap();
            assert_eq!(
                intermediate,
                optimized.output_claims(&address_claims).unwrap()
            );

            let r_address: Vec<Fr> = address_challenges_drawn.iter().rev().copied().collect();
            let cycle_relation = cycle_relation(
                dimensions,
                r_address.clone(),
                reference_address.clone(),
                reference_cycle.clone(),
            );
            let input_claim = brute_force_cycle_claim(
                backend,
                dimensions,
                &r_address,
                &reference_address,
                &reference_cycle,
                gamma,
            );
            assert_eq!(intermediate.intermediate, input_claim);

            let cycle_claims = BooleanityInputClaims {
                address_phase: input_claim,
            };
            let cycle_points = BooleanityInputClaims {
                address_phase: r_address.clone(),
            };
            let cycle_challenges = BooleanityCyclePhaseChallenges { gamma };
            let reference = ReferenceBackend
                .prepare(
                    &mut ProofSession::default(),
                    backend,
                    ProverInputs {
                        relation: &cycle_relation,
                        claims: &cycle_claims,
                        points: &cycle_points,
                        challenges: &cycle_challenges,
                    },
                )
                .unwrap();
            let optimized = OptimizedBooleanityCycle
                .prepare(
                    &mut session,
                    backend,
                    ProverInputs {
                        relation: &cycle_relation,
                        claims: &cycle_claims,
                        points: &cycle_points,
                        challenges: &cycle_challenges,
                    },
                )
                .unwrap();
            assert!(
                session.state::<SharedInstructionRows>().is_some()
                    || session.state::<SharedInstructionRowsWeak>().is_some(),
                "cycle prepare must park a shared-rows carry back"
            );
            let (mut reference, mut optimized, cycle_challenges_drawn) =
                drive_lockstep(reference, optimized, input_claim);
            assert_eq!(
                reference.output_claims(&cycle_claims).unwrap(),
                optimized.output_claims(&cycle_claims).unwrap()
            );
            let output_points = cycle_relation
                .derive_opening_points(&cycle_challenges_drawn, &cycle_points)
                .unwrap();
            optimized
                .validate_derived_tables(
                    &cycle_relation,
                    &cycle_points,
                    &output_points,
                    &cycle_challenges,
                )
                .unwrap();
        });
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test module asserts successful categorical round reconstruction"
)]
mod categorical_tests {
    use crate::optimized::parity::ExceptionalEq;
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField, Ring, Zero};
    use jolt_poly::{BindingOrder, GruenSplitEqPolynomial};

    use super::{CategoricalProducts, ChunkIndexSource, LazyFoldedRa};
    use crate::reference::views::eq_table;

    struct Source(Vec<Vec<Option<usize>>>, usize);

    impl ChunkIndexSource for Source {
        fn constant_suffix_start(&self) -> usize {
            self.1
        }
        fn num_columns(&self) -> usize {
            self.0.len()
        }
        fn cycles(&self) -> usize {
            self.0[0].len()
        }
        fn index(&self, i: usize, j: usize) -> Option<usize> {
            self.0[i][j]
        }
    }

    fn check_categorical_cubics<F: JoltField>(gamma: F) {
        for prefix in [0, 1, 7, 9, 17, 31, 32, 127, 128] {
            check_categorical_case(gamma, None, prefix);
            for case in ExceptionalEq::ALL {
                check_categorical_case(gamma, Some(case), prefix);
            }
        }
    }

    fn check_categorical_case<F: JoltField>(
        gamma: F,
        exceptional: Option<ExceptionalEq>,
        prefix_len: usize,
    ) {
        // Keep the 16-address fixture lazy through its first bind.
        let log_t = 7;
        for addresses in [2, 16, 256] {
            for bind in [F::zero(), F::one(), F::from_u64(13)] {
                // All-cold, alternating hot/cold, and fully hot families.
                // In particular None is not address zero, and a folded pair
                // can have only its low or only its high branch cold.
                let source = Source(
                    (0..3)
                        .map(|family| {
                            (0..1 << log_t)
                                .map(|row| {
                                    if row >= prefix_len {
                                        (family != 0).then_some(family % addresses)
                                    } else if family == 0 || (family == 1 && row % 3 == 0) {
                                        None
                                    } else {
                                        Some((row * row + 7 * row + family) % addresses)
                                    }
                                })
                                .collect()
                        })
                        .collect(),
                    prefix_len,
                );
                let rho: Vec<F> = [F::one(), gamma, gamma * gamma].to_vec();
                let unscaled: Vec<Vec<F>> = (0..3)
                    .map(|_| {
                        (0..addresses)
                            .map(|i| F::from_u64((i * i + 3 * i + 11) as u64))
                            .collect()
                    })
                    .collect();
                let tables: Vec<Vec<F>> = unscaled
                    .iter()
                    .zip(&rho)
                    .map(|(table, rho)| {
                        let scale = if rho.is_zero() { F::one() } else { *rho };
                        table.iter().map(|value| *value * scale).collect()
                    })
                    .collect();
                let mut dense: Vec<Vec<F>> = source
                    .0
                    .iter()
                    .zip(&unscaled)
                    .map(|(column, table)| {
                        column
                            .iter()
                            .map(|i| i.map_or(F::zero(), |i| table[i]))
                            .collect()
                    })
                    .collect();
                let mut lazy = LazyFoldedRa::new(tables, source);
                let reference: Vec<F> = exceptional.map_or_else(
                    || {
                        (0..log_t)
                            .map(|i| F::from_u64((7 + 3 * i) as u64))
                            .collect()
                    },
                    |case| case.point(log_t, bind),
                );
                let mut prefix = F::from_u64(19);
                let mut eq = GruenSplitEqPolynomial::new_with_scaling(
                    &reference,
                    BindingOrder::LowToHigh,
                    Some(prefix),
                );
                for round in 0..if addresses <= 16 { 2 } else { 1 } {
                    let suffix = eq_table(&reference[..log_t - 1 - round]);
                    let bit = reference[log_t - 1 - round];
                    // Direct evaluations of the defining weighted cubic;
                    // neither Gruen reconstruction nor coefficient caching.
                    let direct: Vec<F> = (0..4)
                        .map(|x| {
                            let x = F::from_u64(x);
                            let mut sum = F::zero();
                            for (row, weight) in suffix.iter().enumerate() {
                                for (column, r) in dense.iter().zip(&rho) {
                                    let v = column[2 * row]
                                        + x * (column[2 * row + 1] - column[2 * row]);
                                    sum += *weight * *r * *r * v * (v - F::one());
                                }
                            }
                            prefix * (bit * x + (F::one() - bit) * (F::one() - x)) * sum
                        })
                        .collect();
                    let LazyFoldedRa::Lazy {
                        tables,
                        width,
                        factors: 1,
                        source,
                        ..
                    } = &lazy
                    else {
                        unreachable!()
                    };
                    let prefix_pairs = prefix_len.div_ceil(1 << (round + 1));
                    let tail_value: F = dense
                        .iter()
                        .zip(&rho)
                        .map(|(column, rho)| {
                            let value = column[column.len() - 1];
                            *rho * *rho * value * (value - F::one())
                        })
                        .sum();
                    let tail_mass = suffix[prefix_pairs..].iter().copied().sum::<F>() * tail_value;
                    let polynomials = [
                        CategoricalProducts::<F, _, false>::new(tables, *width, source, &rho)
                            .lookup(&eq, round, direct[0] + direct[1], prefix_pairs, tail_mass)
                            .unwrap(),
                        CategoricalProducts::<F, _, true>::new(tables, *width, source, &rho)
                            .lookup(&eq, round, direct[0] + direct[1], prefix_pairs, tail_mass)
                            .unwrap(),
                    ];
                    for polynomial in polynomials {
                        for (x, value) in direct.iter().enumerate() {
                            assert_eq!(polynomial.evaluate(F::from_u64(x as u64)), *value);
                        }
                    }
                    for column in &mut dense {
                        for row in 0..column.len() / 2 {
                            column[row] =
                                column[2 * row] + bind * (column[2 * row + 1] - column[2 * row]);
                        }
                        column.truncate(column.len() / 2);
                    }
                    lazy.bind(bind);
                    eq.round_mut().unwrap().bind(bind);
                    prefix *= bit * bind + (F::one() - bit) * (F::one() - bind);
                }
            }
        }
    }

    #[test]
    fn categorical_booleanity_matches_direct_cubic_dory() {
        check_categorical_cubics::<Fr>(Fr::zero());
        check_categorical_cubics::<Fr>(Fr::from_u64(3));
    }

    #[test]
    #[cfg(feature = "akita")]
    fn categorical_booleanity_matches_direct_cubic_akita() {
        check_categorical_cubics::<Prime128Offset6A23801F>(Prime128Offset6A23801F::zero());
        check_categorical_cubics::<Prime128Offset6A23801F>(Prime128Offset6A23801F::from_u64(3));
    }
}
