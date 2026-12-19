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
//! The address phase batches the masses with `γ^{2i}` before the first
//! bind, then samples the same four points as the reference tier.
//!
//! Cross-stage carry: both prepares share the packed stage-5 rows through
//! `SharedInstructionRows`, whose docs own the carry protocol.

use crate::optimized::support::{eq_round_error, fold_out_in_prefix};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::marker::PhantomData;
use std::sync::Arc;

use streaming::{rows_unavailable, ResidentChunks};
pub use streaming::{StreamingBooleanityAddress, StreamingBooleanityCycle};

use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::ra::{JoltRaPolynomial, JoltRaPolynomialLayout};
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

use super::constant_suffix::ConstantSuffix;
use super::instruction_read_raf::InstructionCycleRow;
use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa};
use super::one_hot_histograms::{checked_masses, pushforwards, FamilySelectors, OneHotScanner};
use super::streaming::StreamedFoldedRa;
use super::support::{gamma_powers, pin_derived_term_if_derived, GruenRoundMessage, RoundOrder};
use crate::reference::views::eq_table;
use crate::{
    KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

/// One cycle's values that the checked polynomials' chunks are selected from.
trait SelectedValues {
    fn lookup_index(&self) -> u128;
    fn bytecode_pc(&self) -> usize;
    fn remapped_ram_address(&self) -> Option<u64>;
}

impl SelectedValues for InstructionCycleRow {
    #[inline]
    fn lookup_index(&self) -> u128 {
        InstructionCycleRow::lookup_index(self)
    }

    #[inline]
    fn bytecode_pc(&self) -> usize {
        InstructionCycleRow::bytecode_pc(self)
    }

    #[inline]
    fn remapped_ram_address(&self) -> Option<u64> {
        InstructionCycleRow::remapped_ram_address(self)
    }
}

/// One checked polynomial's chunk selector over a cycle's values (canonical
/// layout order: instruction, bytecode, ram).
enum ColumnSelector {
    Instruction(RaChunkSelector),
    Bytecode(RaChunkSelector),
    Ram(RaChunkSelector),
}

impl ColumnSelector {
    /// The selected row at `row`; `None` is a cold cycle. Mirrors the
    /// trace oracle's grid materializers (`materialize_one_hot`), so
    /// gathered indices and the reference tier's dense grids describe the
    /// same one-hot polynomials.
    #[inline]
    fn index(&self, row: &impl SelectedValues) -> Option<usize> {
        match self {
            Self::Instruction(selector) => Some(selector.chunk_u128(row.lookup_index())),
            Self::Bytecode(selector) => Some(selector.chunk_usize(row.bytecode_pc())),
            Self::Ram(selector) => row
                .remapped_ram_address()
                .map(|address| selector.chunk_usize(address as usize)),
        }
    }
}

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

/// Canonical-layout masses `G_i[k] = Σ_{j : hot_i(j) = k} eq(point, j)` from
/// `pushforward`. Instruction and bytecode digit-zero masses follow
/// from total weight one. RAM may be cold, so every
/// RAM bucket is accumulated directly.
fn cycle_pushforward<F: JoltField>(
    layout: JoltRaPolynomialLayout,
    k_chunk: usize,
    pushforward: impl FnOnce(&FamilySelectors) -> Result<Vec<Vec<F>>, KernelError<F>>,
) -> Result<Vec<Vec<F>>, KernelError<F>> {
    let families = FamilySelectors::new::<F>(
        (layout.instruction(), layout.bytecode(), layout.ram()),
        k_chunk.trailing_zeros() as usize,
    )?;
    checked_masses(layout, k_chunk, pushforward(&families)?, false)
}

pub struct OptimizedBooleanityAddress;

impl OptimizedBooleanityAddress {
    /// [`PrepareKernel::prepare`], taking the pushforward masses from `early`
    /// when it has them for the kernel's reference cycle: one table of
    /// `2^log_k_chunk` masses per checked polynomial in layout order, whose
    /// digit-zero entries of the instruction and bytecode chunks are free.
    pub(crate) fn prepare_with_masses<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
        early: impl FnOnce(&[F]) -> Option<Vec<Vec<F>>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        let dimensions = inputs.relation.dimensions();
        Ok(Box::new(OptimizedBooleanityAddressKernel::<F>::prepare(
            witness,
            &inputs,
            |families, point, k_chunk| {
                let early = early(point).filter(|masses| {
                    masses.len() == dimensions.layout.total()
                        && masses.iter().all(|mass| mass.len() == k_chunk)
                });
                if let Some(masses) = early {
                    return Ok(masses);
                }
                let rows = InstructionCycleRow::shared_for_next_consumer(
                    session,
                    witness,
                    1 << dimensions.log_t,
                )?;
                Ok(pushforwards(&rows, point, families, k_chunk, true)?)
            },
        )?))
    }
}

impl<F: JoltField> PrepareKernel<F, BooleanityAddressPhase<F>> for OptimizedBooleanityAddress {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        Self::prepare_with_masses(session, witness, inputs, |_| None)
    }
}

impl OptimizedBooleanityAddress {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: OneHotScanner<F>>(
        scanner: S,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BooleanityAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BooleanityAddressPhase<F>>>, KernelError<F>>
    {
        let dims = inputs.relation.dimensions();
        Ok(Box::new(OptimizedBooleanityAddressKernel::<F, S>::prepare(
            witness,
            &inputs,
            |_, point, _| scanner.masses(witness, point, dims.layout, dims.log_k_chunk),
        )?))
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField, S")
)]
struct OptimizedBooleanityAddressKernel<F: JoltField, S = ()> {
    scanner: PhantomData<fn() -> S>,
    rounds: RoundOrder,
    linear: Polynomial<F>,
    squared: Vec<F>,
    eq_address: Polynomial<F>,
}

impl<F: JoltField, S> OptimizedBooleanityAddressKernel<F, S> {
    /// The kernel over the masses `pushforward(selectors, point, k_chunk)`
    /// accumulates at the reference cycle `point`, omitting digit zero
    /// only for instruction and bytecode columns.
    fn prepare(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, BooleanityAddressPhase<F>>,
        pushforward: impl FnOnce(&FamilySelectors, &[F], usize) -> Result<Vec<Vec<F>>, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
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
        let k_chunk = 1usize << dimensions.log_k_chunk;
        let masses = cycle_pushforward(dimensions.layout, k_chunk, |families| {
            pushforward(families, &reference_cycle, k_chunk)
        })?;
        Ok(Self::new(
            relation.rounds(),
            *gamma,
            reference_address,
            masses,
        ))
    }

    fn new(rounds: usize, gamma: F, reference_address: &[F], masses: Vec<Vec<F>>) -> Self {
        // Both binds are linear in the initial masses, even though the
        // squared bind uses squared challenge weights. The sole opening
        // consumes their batched difference, so combine the columns once.
        let mut sums = vec![F::Accumulator::default(); 1 << rounds];
        let weights = gamma_powers(gamma * gamma, masses.len());
        for (weight, mass) in weights.into_iter().zip(masses) {
            for (sum, value) in sums.iter_mut().zip(mass) {
                sum.fmadd(weight, value);
            }
        }
        let squared: Vec<F> = sums.into_iter().map(|sum| sum.reduce()).collect();
        Self {
            scanner: PhantomData,
            rounds: RoundOrder::new(rounds),
            linear: Polynomial::new(squared.clone()),
            squared,
            eq_address: Polynomial::new(eq_table(reference_address)),
        }
    }

    fn bind(&mut self, challenge: F) {
        let one_minus_sqr = (F::one() - challenge) * (F::one() - challenge);
        let challenge_sqr = challenge * challenge;
        self.linear
            .bind_with_order(challenge, BindingOrder::LowToHigh);
        let half = self.squared.len() / 2;
        for k in 0..half {
            self.squared[k] =
                one_minus_sqr * self.squared[2 * k] + challenge_sqr * self.squared[2 * k + 1];
        }
        self.squared.truncate(half);
        self.eq_address
            .bind_with_order(challenge, BindingOrder::LowToHigh);
        self.rounds.advance();
    }
}

impl<F: JoltField, S> ProveRounds<F, SumcheckKernelError<F>>
    for OptimizedBooleanityAddressKernel<F, S>
{
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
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
                let squared_ext =
                    one_minus_sqr * self.squared[2 * y] + point_sqr * self.squared[2 * y + 1];
                let linear_ext =
                    self.linear
                        .sumcheck_round_eval_with_order(y, point, BindingOrder::LowToHigh);
                let inner = squared_ext - linear_ext;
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
            }
            .into());
        }
        self.rounds.record_message();
        Ok(UnivariatePoly::from_evals(&evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        self.bind(bind);
        Ok(())
    }
}

impl<F: JoltField, S: 'static> SumcheckKernel<F> for OptimizedBooleanityAddressKernel<F, S> {
    type Relation = BooleanityAddressPhase<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<BooleanityAddressPhaseOutputClaims<F>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let inner = self.squared[0] - self.linear.evals()[0];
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
        Ok(Box::new(OptimizedBooleanityCycleKernel::lazy(
            session, witness, &inputs,
        )?))
    }
}

impl<F: JoltField> OptimizedBooleanityCycleKernel<F> {
    fn lazy(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, Booleanity<F>>,
    ) -> Result<Self, KernelError<F>> {
        let dimensions = inputs.relation.dimensions();
        Self::prepare(witness, inputs, |selectors, tables, _, _| {
            let rows = InstructionCycleRow::shared(session, witness, 1usize << dimensions.log_t)?;
            Ok(CycleTables::Lazy(LazyFoldedRa::new(
                tables,
                BooleanityChunks {
                    prefix_len: rows.prefix_len(),
                    rows,
                    selectors,
                    instruction_chunks: dimensions.layout.instruction(),
                    chunk_bits: dimensions.log_k_chunk,
                },
            )))
        })
    }
}

#[doc(hidden)]
pub enum BooleanityCycleScan<F> {
    /// Constant and quadratic coefficients, and q(1) exactly when
    /// `need_one` requests it.
    Samples([F; 2], Option<F>),
    /// All remaining rows after binding, in committed column order.
    Columns(Vec<Vec<F>>),
}

#[doc(hidden)]
pub trait BooleanityCycleScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// The kernel calls `scan` once per round, in round order: `bind` is the
    /// challenge that closed the previous round, `None` only on the first
    /// call, and `pairs` is the round's pair count over the whole cycle
    /// domain. The split eq that `with_scanner`'s `start` received is bound
    /// by exactly those challenges, so a scanner may plan every round's eq
    /// tables there. After a `Columns` result the kernel calls `scan` no
    /// more, and it fails the final bind of a scanner that never returned
    /// them.
    fn scan(
        &self,
        bind: Option<F>,
        pairs: usize,
        need_one: bool,
    ) -> Result<BooleanityCycleScan<F>, SumcheckKernelError<F>>;
}

impl<F: JoltField> BooleanityCycleScanner<F> for Infallible {
    fn scan(
        &self,
        _: Option<F>,
        _: usize,
        _: bool,
    ) -> Result<BooleanityCycleScan<F>, SumcheckKernelError<F>> {
        match *self {}
    }
}

impl OptimizedBooleanityCycle {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: BooleanityCycleScanner<F>>(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, Booleanity<F>>,
        start: impl FnOnce(Vec<Vec<F>>, &[F], &GruenSplitEqPolynomial<F>) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = Booleanity<F>>>, KernelError<F>> {
        Ok(Box::new(OptimizedBooleanityCycleKernel::prepare(
            witness,
            &inputs,
            |_, tables, gamma, eq| start(tables, gamma, eq).map(CycleTables::Scan),
        )?))
    }
}

impl<F: JoltField, S: BooleanityCycleScanner<F>> OptimizedBooleanityCycleKernel<F, S> {
    fn constant_lane(&self, tail_values: &[F]) -> F {
        tail_values
            .iter()
            .zip(&self.gamma_powers)
            .take_while(|(_, rho)| !rho.is_zero())
            .map(|(value, rho)| *value * (*value - *rho))
            .sum()
    }

    /// The kernel over the tables `tables` builds from the checked
    /// polynomials' selectors and scale tables, in layout order, and from the
    /// gamma powers and split eq.
    fn prepare(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, Booleanity<F>>,
        tables: impl FnOnce(
            Vec<ColumnSelector>,
            Vec<Vec<F>>,
            &[F],
            &GruenSplitEqPolynomial<F>,
        ) -> Result<CycleTables<F, S>, KernelError<F>>,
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
        let scale_tables: Vec<Vec<F>> = gamma_powers
            .iter()
            .map(|rho| {
                if rho.is_zero() {
                    eq_address.clone()
                } else {
                    eq_address.iter().map(|eq| *rho * *eq).collect()
                }
            })
            .collect();

        let eq = GruenSplitEqPolynomial::new_with_scaling(
            reference_cycle,
            BindingOrder::LowToHigh,
            Some(address_scalar),
        );
        Ok(Self {
            rounds: RoundOrder::new(relation.rounds()),
            tables: tables(columns.selectors, scale_tables, &gamma_powers, &eq)?,
            eq,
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
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) mod metal;
mod streaming;

/// The checked polynomials' address-folded rows: a device scanner until it
/// returns the bound columns dense, the default family, or the streaming
/// family until the bind that gathers it dense.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum CycleTables<F: JoltField, S> {
    Scan(S),
    Lazy(LazyFoldedRa<F, BooleanityChunks>),
    Streamed(StreamedFoldedRa<F, ResidentChunks>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OptimizedBooleanityCycleKernel<F: JoltField, S = Infallible> {
    rounds: RoundOrder,
    /// Split-eq over the reference cycle, scaled by
    /// `eq(r_address, reference_address)` — together the reference's
    /// `EqAddressCycle` derived table.
    eq: GruenSplitEqPolynomial<F>,
    tables: CycleTables<F, S>,
    gamma_powers: Vec<F>,
    opening_unscale: Vec<F>,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    openings: Vec<JoltOpeningId>,
}

impl<F: JoltField, S: BooleanityCycleScanner<F>> OptimizedBooleanityCycleKernel<F, S> {
    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.rounds.progress().bound();
        self.eq
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        match &mut self.tables {
            CycleTables::Scan(_) => {}
            CycleTables::Lazy(tables) => tables.bind(challenge),
            CycleTables::Streamed(selectors) => {
                if let Some(dense) = selectors.bind(challenge).map_err(rows_unavailable)? {
                    self.tables = CycleTables::Lazy(dense);
                }
            }
        }
        self.rounds.advance();
        Ok(())
    }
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
        let active = rho.iter().take_while(|rho| !rho.is_zero()).count();
        let active_tables = &tables[..active.min(tables.len())];
        // Keep freed table pages from accumulating across Rayon allocator arenas.
        let square_entries = Self::square_entries(states);
        let mut products: Vec<_> = (0..active_tables.len())
            .map(|_| {
                (
                    Vec::with_capacity(states),
                    Vec::with_capacity(square_entries),
                )
            })
            .collect();
        let fill = |(family, (constants, squares)): (usize, &mut (Vec<F>, Vec<F>))| {
            let table = &active_tables[family];
            let rho = rho[family];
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
            constants.extend(values.iter().map(|v| *v * (*v - rho)));
            for (row, lo) in values.iter().enumerate() {
                // (hi - lo)^2 = (lo - hi)^2, including cold RAM categories.
                let columns = if TRIANGULAR { row + 1 } else { states };
                squares.extend(values[..columns].iter().map(|hi| (*hi - *lo).square()));
            }
        };
        #[cfg(feature = "parallel")]
        products.par_iter_mut().enumerate().for_each(fill);
        #[cfg(not(feature = "parallel"))]
        products.iter_mut().enumerate().for_each(fill);
        Self {
            source,
            width,
            radix,
            states,
            products,
        }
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

    /// Pair row `row`'s constant and leading coefficients, summed over the
    /// families.
    #[inline]
    fn pair_coefficients(&self, row: usize) -> [F; 2] {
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
        [constant.reduce(), leading.reduce()]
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
                let [constant, leading] = self.pair_coefficients(row);
                lanes[0].fmadd(weight, constant);
                lanes[1].fmadd(weight, leading);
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

impl<F: JoltField, S: BooleanityCycleScanner<F>> OptimizedBooleanityCycleKernel<F, S> {
    fn round_message(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let CycleTables::Scan(scanner) = &self.tables {
            let eq = self.eq.round().ok_or_else(|| eq_round_error(round))?;
            let pairs = 1usize << (self.eq.remaining_rounds() - 1);
            let need_one = eq.linear_evals().1.is_zero();
            match scanner.scan(bind, pairs, need_one)? {
                BooleanityCycleScan::Samples([constant, leading], one) => {
                    return eq.checked_scanned_cubic(
                        constant,
                        leading,
                        one,
                        previous_claim,
                        round,
                        "booleanity scanner must return q(1) exactly for a singular hint",
                    );
                }
                BooleanityCycleScan::Columns(columns) => {
                    if columns.len() != self.openings.len()
                        || columns.iter().any(|column| column.len() != 2 * pairs)
                    {
                        return Err(SumcheckKernelError::InvariantViolation {
                            reason: "wrong booleanity cycle handoff shape",
                        });
                    }
                    self.tables = CycleTables::Lazy(LazyFoldedRa::Dense(
                        columns.into_iter().map(Polynomial::new).collect(),
                    ));
                }
            }
        }
        let lazy = match &self.tables {
            CycleTables::Lazy(lazy) => lazy,
            CycleTables::Streamed(selectors) => {
                return Ok(self.streamed_round(selectors, round, previous_claim)?);
            }
            CycleTables::Scan(_) => {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "booleanity scan did not return its round",
                })
            }
        };
        let prefix_pairs = lazy.prefix_len().div_ceil(2);
        let tail = self.constant_lane(lazy.tail_values());
        let tail_mass = self.eq.suffix_weight(prefix_pairs) * tail;
        if let LazyFoldedRa::Lazy {
            tables,
            width,
            factors: 1,
            source,
            ..
        } = lazy
        {
            if !tables.is_empty() {
                let addresses = tables[0].len() / width;
                let cycles = source.cycles();
                if CategoricalProducts::<F, BooleanityChunks, false>::fits_budget(
                    *width, addresses, cycles,
                ) {
                    return Ok(CategoricalProducts::<F, _, false>::new(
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
                    )?);
                }
                // Retain direct indexing whenever the full table fits. The
                // compact table enables caching without increasing its budget.
                if CategoricalProducts::<F, BooleanityChunks, true>::fits_budget(
                    *width, addresses, cycles,
                ) {
                    return Ok(CategoricalProducts::<F, _, true>::new(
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
                    )?);
                }
            }
        }
        let tables = lazy;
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
        let block_lanes = fold_out_in_prefix(
            &self.eq,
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
        Ok(self
            .eq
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
            )?)
    }
}

impl<F: JoltField, S: BooleanityCycleScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for OptimizedBooleanityCycleKernel<F, S>
{
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let message = self.round_message(bind, round, previous_claim)?;
        self.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        if matches!(self.tables, CycleTables::Scan(_)) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "booleanity scanner kept its columns through the final bind",
            });
        }
        Ok(self.bind(bind)?)
    }
}

impl<F: JoltField, S: BooleanityCycleScanner<F>> SumcheckKernel<F>
    for OptimizedBooleanityCycleKernel<F, S>
{
    type Relation = Booleanity<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let CycleTables::Lazy(tables) = &self.tables else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "booleanity rows outlived their last bind",
            });
        };
        // Disabled columns were retained unscaled; the unit factor preserves
        // their opening values when gamma is zero.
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
        self.rounds.progress().require_complete()?;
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
/// (this module, `optimized::bytecode_read_raf` and
/// `optimized::hamming_weight_claim_reduction`): a tiny consistent
/// trace behind a full witness plane, so the reference kernels' dense
/// `oracle_table` grids and the optimized kernels' typed bundle rows
/// describe the same witness by construction.
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixture construction")]
pub(crate) mod testing;

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "test module asserts successful categorical round reconstruction"
)]
mod categorical_tests;
