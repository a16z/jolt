//! The optimized RAM read/write-checking (stage 2) kernel: the legacy
//! `RamReadWriteCheckingProver` ported onto the kernel seam.
//!
//! Same summand, variable order, and binding order as the reference kernel —
//! `eq(τ_low,j)·ra(k,j)·[(1+γ)val(k,j)+(γ+γ²C(k))inc(j)+γ³]` over the
//! joint `(address ‖ cycle)` domain, bound low-to-high — but the `(K × T)`
//! `ra`/`val` grids are never materialized:
//!
//! - **Sparse read-write matrix**: one entry per RAM access;
//!   `prev_val`/`next_val` checkpoints recover every implicit coefficient
//!   (see `rw_matrix`).
//! - **Gruen split-eq + Dao–Thaler factoring** for the `log_T` cycle rounds:
//!   cycle-first keeps the eq factor in `O(√T)` tables, and each cubic message is
//!   reconstructed from the quadratic factor's `[q(0), q_∞]` plus the
//!   running claim ([`jolt_poly::GruenRound::gruen_poly_deg_3`]).
//! - **Hint-based quadratic address rounds** on the address-major matrix
//!   against the bound `val_init` column (`s(1)` recovered from the claim).
//!
//! `val_init` is reconstructed from the trace and the `RamValFinal` oracle
//! (the witness plane does not expose the initial RAM state): an accessed
//! address's initial value is its first access's pre-value, an untouched
//! address's final value IS its initial value. Honest-prover data path; with
//! hint-anchored round messages a divergent witness surfaces at the driver's
//! final-claim check rather than a per-round check.
//!
//! Supports cycle-first and full address-first binding. Address-first keeps
//! cycle equality weights only through the last RAM access, alongside the sparse matrix.
//! At the cycle handoff, RAM selectors have a zero suffix and values have
//! a constant suffix equal to the final checkpoint; both remain implicit.
//! Mixed cycle/address schedules are explicitly unsupported.

use std::sync::OnceLock;

pub(crate) mod device;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::optimized::support::eq_round_error;
use jolt_claims::protocols::jolt::geometry::ram::ram_inc;
use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltPolynomialId, JoltVirtualPolynomial, RamReadWritePublic, ReadWriteDimensions,
};
use jolt_field::JoltField;
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, Polynomial, TensorEqTable, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::ram_read_write_checking::{
    RamReadWriteChecking, RamReadWriteOutputClaims,
};
use jolt_witness::JoltWitnessPlane;

use super::prefix_product::PrefixColumn;
use super::ram_events::RamEventLog;
#[cfg(all(feature = "metal", target_os = "macos"))]
use super::ram_trace::RamAccessColumnsCarry;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use super::ram_trace::NO_ACCESS;
use super::ram_trace::{ram_access_columns_bytes, RamAccessColumns};
use super::read_write::{IntervalMask, ReadWriteBatch, ReadWriteOrder};
pub(crate) use super::rw_matrix::CycleMajorEntry;
use super::rw_matrix::{
    round0_bind, round0_bind_bytes, round0_event_bind, round0_event_q_at_one,
    round0_event_quadratic, round0_q_at_one, round0_quadratic_coefficients, AddressMajorMatrix,
    CycleMajorMatrix, SparseCycleColumn,
};
use super::streaming::FillMismatch;
use super::support::{map_indices, pin_derived_term_if_derived, GruenRoundMessage};
use super::OptimizedBackend;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F: JoltField> {
    AddressFirst {
        matrix: AddressMajorMatrix<F>,
        eq: Vec<F>,
        inc: PrefixColumn<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    DenseCycle {
        ra: PrefixColumn<F>,
        val: PrefixColumn<F>,
        inc: PrefixColumn<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    Round0 {
        columns: RamAccessColumns,
        /// Built from `columns` by the first host round that reads it: a
        /// device that takes the opening rounds resumes with its own bound
        /// column and never pays for this one.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        inc: OnceLock<PrefixColumn<F>>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    Cycle {
        matrix: CycleMajorMatrix<F>,
        inc: PrefixColumn<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    /// The streaming kernel's round 0, read straight off the event log.
    EventRound0 {
        log: RamEventLog,
        gruen: GruenSplitEqPolynomial<F>,
    },
    /// The streaming kernel's later cycle rounds: `inc` over its nonzero row
    /// pairs, both bound in place.
    SparseCycle {
        matrix: CycleMajorMatrix<F>,
        inc: SparseCycleColumn<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    /// `inc` is bound at every cycle variable: one entry.
    Address {
        matrix: AddressMajorMatrix<F>,
        merged_eq: Vec<F>,
        inc: PrefixColumn<F>,
    },
    /// Cycle-bound address rounds over dense `K`-element `(ra, val)` arrays
    /// (reusing `val_init` for `val` and binding into reusable scratch buffers).
    DenseAddress {
        ra: Vec<F>,
        val: Vec<F>,
        ra_scratch: Vec<F>,
        val_scratch: Vec<F>,
        len: usize,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        merged_eq: F,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        inc: F,
    },
    Done {
        merged_eq: Vec<F>,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        final_ra: F,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        final_val: F,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        final_inc: F,
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamReadWriteKernel<F: JoltField> {
    phase: Option<Phase<F>>,
    val_init: Polynomial<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    batch: ReadWriteBatch<F>,
    mask: IntervalMask<F>,
    log_t: usize,
    log_k: usize,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    unbound: UnboundColumns,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum UnboundColumns {
    Released,
    /// Requested through [`RamReadWriteKernel::keep_unbound_columns`].
    Wanted,
    /// Parked for the stage-4 value check when the batch ends.
    Kept(RamAccessColumns),
}

impl<F: JoltField> Phase<F> {
    fn error() -> SumcheckError<F> {
        SumcheckError::MissingEvaluationSource {
            kind: "RAM read-write phase state",
        }
    }
}

const LATE_PURGE_CYCLE_ROUNDS: usize = 6;
const DENSE_ADDRESS_MAX_LOG_K: usize = 22;
#[cfg(feature = "parallel")]
const DENSE_ADDRESS_PAR_PAIRS: usize = 2_048;
#[cfg(feature = "parallel")]
const DENSE_ADDRESS_CHUNK_PAIRS: usize = 1_024;

impl<F: JoltField> RamReadWriteKernel<F> {
    fn new(
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
        phase: Phase<F>,
        val_init: Polynomial<F>,
        log_t: usize,
        log_k: usize,
    ) -> Result<Self, KernelError<F>> {
        Ok(Self {
            phase: Some(phase),
            val_init,
            batch: ReadWriteBatch::new(inputs.challenges.gamma),
            mask: IntervalMask::new(inputs.relation.write_protected_word_intervals())?,
            log_t,
            log_k,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            unbound: UnboundColumns::Released,
        })
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn release_unbound(&mut self, columns: RamAccessColumns) {
        if matches!(self.unbound, UnboundColumns::Wanted) {
            self.unbound = UnboundColumns::Kept(columns);
            return;
        }
        crate::mem::drop_in_background_thread(columns);
    }

    /// Parks the unbound columns in [`RamAccessColumnsCarry`] at the end of the batch so stage 4 can skip a trace pass.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn keep_unbound_columns(&mut self) {
        self.unbound = UnboundColumns::Wanted;
    }

    fn ingest(&mut self, r: F, round: usize) -> Result<(), SumcheckError<F>> {
        self.phase = Some(match self.phase.take().ok_or_else(Phase::error)? {
            Phase::Round0 {
                columns,
                inc,
                gruen,
            } => {
                let matrix = round0_bind(&columns, r);
                let inc = inc
                    .into_inner()
                    .unwrap_or_else(|| increment_column(&columns));
                #[cfg(all(feature = "metal", target_os = "macos"))]
                self.release_unbound(columns);
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                crate::mem::drop_in_background_thread(columns);
                self.finish_cycle_bind(matrix, inc, gruen, r, round)?
            }
            Phase::Cycle {
                mut matrix,
                inc,
                gruen,
            } => {
                matrix.bind_in_place(r).map_err(sparse_bind_failed)?;
                self.finish_cycle_bind(matrix, inc, gruen, r, round)?
            }
            Phase::EventRound0 { log, gruen } => {
                let (matrix, inc) = round0_event_bind(&log, r).map_err(sparse_bind_failed)?;
                drop(log);
                self.finish_sparse_bind(matrix, inc, gruen, r, round)?
            }
            Phase::SparseCycle {
                mut matrix,
                mut inc,
                gruen,
            } => {
                matrix.bind_in_place(r).map_err(sparse_bind_failed)?;
                inc.bind(r).map_err(sparse_bind_failed)?;
                self.finish_sparse_bind(matrix, inc, gruen, r, round)?
            }
            Phase::Address {
                mut matrix,
                merged_eq,
                inc,
            } => {
                matrix.bind(r, &mut self.val_init);
                self.mask.bind(r);
                if round + 1 == self.log_t + self.log_k {
                    self.finish_address(matrix, merged_eq, inc.value(0))
                } else {
                    Phase::Address {
                        matrix,
                        merged_eq,
                        inc,
                    }
                }
            }
            Phase::DenseAddress {
                ra,
                val,
                ra_scratch,
                val_scratch,
                merged_eq,
                inc,
                ..
            } => {
                if round + 1 != self.log_t + self.log_k {
                    return Err(Phase::error());
                }
                self.mask.bind(r);
                let final_ra = ra[0] + r * (ra[1] - ra[0]);
                let final_val = val[0] + r * (val[1] - val[0]);
                crate::mem::drop_in_background_thread((ra, val, ra_scratch, val_scratch));
                Phase::Done {
                    merged_eq: vec![merged_eq],
                    final_ra,
                    final_val,
                    final_inc: inc,
                }
            }
            Phase::AddressFirst {
                mut matrix,
                eq,
                inc,
                gruen,
            } => {
                matrix.bind(r, &mut self.val_init);
                self.mask.bind(r);
                if round + 1 == self.log_k {
                    self.mask.finish_address();
                    crate::mem::drop_in_background_thread(eq);
                    let (ra, val) = matrix.into_cycle_tables(self.val_init.evals()[0]);
                    Phase::DenseCycle {
                        ra,
                        val,
                        inc,
                        gruen,
                    }
                } else {
                    Phase::AddressFirst {
                        matrix,
                        eq,
                        inc,
                        gruen,
                    }
                }
            }
            Phase::DenseCycle {
                mut ra,
                mut val,
                mut inc,
                mut gruen,
            } => {
                let gruen_round = gruen.round_mut().ok_or_else(|| eq_round_error(round))?;
                let _ = ra.bind(r);
                let _ = val.bind(r);
                let _ = inc.bind(r);
                gruen_round.bind(r);
                if round + 1 == self.log_t + self.log_k {
                    Phase::Done {
                        merged_eq: vec![gruen.current_scalar()],
                        final_ra: ra.value(0),
                        final_val: val.value(0),
                        final_inc: inc.value(0),
                    }
                } else {
                    Phase::DenseCycle {
                        ra,
                        val,
                        inc,
                        gruen,
                    }
                }
            }
            Phase::Done { .. } => return Err(Phase::error()),
        });
        Ok(())
    }

    fn finish_cycle_bind(
        &mut self,
        matrix: CycleMajorMatrix<F>,
        mut inc: PrefixColumn<F>,
        mut gruen: GruenSplitEqPolynomial<F>,
        r: F,
        round: usize,
    ) -> Result<Phase<F>, SumcheckError<F>> {
        gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(r);
        let _ = inc.bind(r);
        let phase = if round + 1 == self.log_t {
            self.finish_cycle_rounds(matrix, gruen, inc)
        } else {
            Phase::Cycle { matrix, inc, gruen }
        };
        self.purge_after_cycle_bind(round);
        Ok(phase)
    }

    fn finish_sparse_bind(
        &mut self,
        matrix: CycleMajorMatrix<F>,
        inc: SparseCycleColumn<F>,
        mut gruen: GruenSplitEqPolynomial<F>,
        r: F,
        round: usize,
    ) -> Result<Phase<F>, SumcheckError<F>> {
        gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(r);
        let phase = if round + 1 == self.log_t {
            let inc = PrefixColumn {
                values: vec![inc.bound_value()],
                tail: [F::zero(); 2],
            };
            self.finish_cycle_rounds(matrix, gruen, inc)
        } else {
            Phase::SparseCycle { matrix, inc, gruen }
        };
        self.purge_after_cycle_bind(round);
        Ok(phase)
    }

    fn can_use_dense_address(&self) -> bool {
        self.log_k > 0
            && self.log_k <= DENSE_ADDRESS_MAX_LOG_K
            && self.val_init.len() == (1usize << self.log_k)
    }

    fn enter_dense_address(
        &mut self,
        merged_eq: F,
        inc: F,
        scatter: impl FnOnce(&mut [F], &mut [F]),
    ) -> Phase<F> {
        let len = 1usize << self.log_k;
        let mut val =
            std::mem::replace(&mut self.val_init, Polynomial::new(Vec::new())).into_evals();
        let mut ra = vec![F::zero(); len];
        scatter(&mut ra, &mut val);
        Phase::DenseAddress {
            ra,
            val,
            ra_scratch: Vec::new(),
            val_scratch: Vec::new(),
            len,
            merged_eq,
            inc,
        }
    }

    /// The handoff after the last cycle bind: `inc` is bound to one entry.
    fn finish_cycle_rounds(
        &mut self,
        matrix: CycleMajorMatrix<F>,
        gruen: GruenSplitEqPolynomial<F>,
        inc: PrefixColumn<F>,
    ) -> Phase<F> {
        let merged_eq_scalar = gruen.current_scalar();
        if self.log_k == 0 {
            let matrix = matrix.into_address_major();
            crate::mem::drop_in_background_thread(gruen);
            return self.finish_address(matrix, vec![merged_eq_scalar], inc.value(0));
        }
        if self.can_use_dense_address() {
            let inc_scalar = inc.value(0);
            let phase = self.enter_dense_address(merged_eq_scalar, inc_scalar, |ra, val| {
                scatter_cycle_entries_into_dense(&matrix.entries, ra, val);
            });
            crate::mem::drop_in_background_thread((matrix, gruen, inc));
            return phase;
        }
        let matrix = matrix.into_address_major();
        let merged_eq = vec![merged_eq_scalar];
        crate::mem::drop_in_background_thread(gruen);
        Phase::Address {
            matrix,
            merged_eq,
            inc,
        }
    }

    fn purge_after_cycle_bind(&self, round: usize) {
        if round == 0 || round == LATE_PURGE_CYCLE_ROUNDS || round + 1 == self.log_t {
            crate::mem::purge_retained_memory(self.log_t);
        }
    }

    fn finish_address(
        &mut self,
        matrix: AddressMajorMatrix<F>,
        merged_eq: Vec<F>,
        final_inc: F,
    ) -> Phase<F> {
        let (final_ra, final_val) = matrix.final_values(&self.val_init);
        Phase::Done {
            merged_eq,
            final_ra,
            final_val,
            final_inc,
        }
    }

    fn cycle_round_message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let (gruen, [q_0, q_infty]) = match &self.phase {
            Some(Phase::Round0 {
                columns,
                inc,
                gruen,
            }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    round0_quadratic_coefficients(
                        columns,
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        inc.get_or_init(|| increment_column(columns)),
                        self.batch,
                        &self.mask,
                    ),
                )
            }
            Some(Phase::Cycle { matrix, inc, gruen }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    matrix.quadratic_coefficients(
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        inc,
                        self.batch,
                        &self.mask,
                    ),
                )
            }
            Some(Phase::EventRound0 { log, gruen }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    round0_event_quadratic(
                        log,
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        self.batch,
                        &self.mask,
                    ),
                )
            }
            Some(Phase::SparseCycle { matrix, inc, gruen }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    matrix.sparse_quadratic_coefficients(
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        inc,
                        self.batch,
                        &self.mask,
                    ),
                )
            }
            Some(Phase::DenseCycle {
                ra,
                val,
                inc,
                gruen,
            }) => {
                // Address binding reduces the mask to one scalar. C scales the
                // increment; count affects q(0) only.
                let coefficients = self.batch.bound(self.mask.value(0));
                let quadratic = gruen.par_fold_out_in_prefix(
                    ra.values.len().div_ceil(2),
                    || [F::zero(); 2],
                    |acc, row, _x_in, e_in| {
                        let pair = |table: &PrefixColumn<F>| {
                            let (lo, hi) = table.pair(row);
                            [lo, hi - lo]
                        };
                        let ra = pair(ra);
                        let val = pair(val);
                        let inc = pair(inc);
                        acc[0] += e_in * ra[0] * coefficients.value(val[0], inc[0]);
                        acc[1] += e_in * ra[1] * coefficients.slope(val[1], inc[1]);
                    },
                    |_x_out, e_out, acc| acc.map(|value| e_out * value),
                    |a, b| [a[0] + b[0], a[1] + b[1]],
                );
                (gruen, quadratic)
            }
            _ => return Err(Phase::error()),
        };
        gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic(q_0, q_infty, previous_claim, round, || {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                let weight = |pair| e_out[pair >> in_bits] * e_in[pair & in_mask];
                match &self.phase {
                    Some(Phase::Round0 { columns, inc, .. }) => {
                        let inc = inc.get_or_init(|| increment_column(columns));
                        round0_q_at_one(columns, weight, inc, self.batch, &self.mask)
                    }
                    Some(Phase::Cycle { matrix, inc, .. }) => {
                        matrix.q_at_one(weight, inc, self.batch, &self.mask)
                    }
                    Some(Phase::EventRound0 { log, .. }) => {
                        round0_event_q_at_one(log, weight, self.batch, &self.mask)
                    }
                    Some(Phase::SparseCycle { matrix, inc, .. }) => {
                        matrix.sparse_q_at_one(weight, inc, self.batch, &self.mask)
                    }
                    Some(Phase::DenseCycle { ra, val, inc, .. }) => {
                        let coefficients = self.batch.bound(self.mask.value(0));
                        (0..ra.values.len().div_ceil(2)).fold(F::zero(), |sum, pair| {
                            let row = 2 * pair + 1;
                            sum + weight(pair)
                                * ra.value(row)
                                * coefficients.value(val.value(row), inc.value(row))
                        })
                    }
                    _ => unreachable!("cycle phase was checked above"),
                }
            })
    }

    fn address_round_message(
        &mut self,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(Phase::DenseAddress {
            ra,
            val,
            len,
            merged_eq,
            inc,
            ..
        }) = &self.phase
        {
            let evals = dense_address_evals(
                &ra[..*len],
                &val[..*len],
                *merged_eq,
                *inc,
                self.batch,
                &self.mask,
            );
            return Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals));
        }
        let val_init = &self.val_init;
        let (matrix, eq, inc) = match &self.phase {
            Some(Phase::Address {
                matrix,
                merged_eq,
                inc,
            }) => (matrix, merged_eq, inc),
            Some(Phase::AddressFirst {
                matrix, eq, inc, ..
            }) => (matrix, eq, inc),
            _ => return Err(Phase::error()),
        };
        let evals = matrix.address_round_evals(val_init, inc, eq, self.batch, &self.mask);
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for RamReadWriteKernel<F> {
    fn num_rounds(&self) -> usize {
        self.log_t + self.log_k
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            if let Some(Phase::DenseAddress {
                ra,
                val,
                ra_scratch,
                val_scratch,
                len,
                merged_eq,
                inc,
            }) = &mut self.phase
            {
                if *len >= 4 {
                    self.mask.bind(challenge);
                    let evals = dense_address_bind_and_evals(
                        (&ra[..*len], &val[..*len]),
                        (ra_scratch, val_scratch),
                        challenge,
                        (*merged_eq, *inc, self.batch),
                        &self.mask,
                    );
                    std::mem::swap(ra, ra_scratch);
                    std::mem::swap(val, val_scratch);
                    *len /= 2;
                    return Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals));
                }
            }
            self.ingest(challenge, round - 1)?;
        }
        match &self.phase {
            Some(
                Phase::Round0 { .. }
                | Phase::Cycle { .. }
                | Phase::EventRound0 { .. }
                | Phase::SparseCycle { .. }
                | Phase::DenseCycle { .. },
            ) => Ok(self.cycle_round_message(round, previous_claim)?),
            Some(
                Phase::Address { .. } | Phase::DenseAddress { .. } | Phase::AddressFirst { .. },
            ) => Ok(self.address_round_message(previous_claim)?),
            Some(Phase::Done { .. }) | None => Err(Phase::error().into()),
        }
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        Ok(self.ingest(bind, self.num_rounds() - 1)?)
    }
}

impl<F: JoltField> SumcheckKernel<F> for RamReadWriteKernel<F> {
    type Relation = RamReadWriteChecking<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        let Some(Phase::Done {
            final_ra,
            final_val,
            final_inc,
            ..
        }) = &self.phase
        else {
            return Err(SumcheckKernelError::NotFullyBound {
                remaining: self.num_rounds(),
            });
        };
        Ok(RamReadWriteOutputClaims {
            val: *final_val,
            ra: *final_ra,
            inc: *final_inc,
        })
    }

    /// The hand-maintained cycle-eq factor must equal the verifier's
    /// `EqCycle` scalar at the bound point — the same cross-check the naive
    /// tier runs on its tiled eq table.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        let Some(Phase::Done { merged_eq, .. }) = &self.phase else {
            return Err(SumcheckKernelError::NotFullyBound {
                remaining: self.num_rounds(),
            });
        };
        validate_pins(
            relation,
            input_points,
            output_points,
            challenges,
            merged_eq[0],
            self.mask.value(0),
        )
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        if let UnboundColumns::Kept(columns) =
            std::mem::replace(&mut self.unbound, UnboundColumns::Released)
        {
            session.park(RamAccessColumnsCarry(columns));
        }
        crate::mem::drop_in_background_thread(self);
    }
}

fn validate_pins<F: JoltField>(
    relation: &RamReadWriteChecking<F>,
    input_points: &SumcheckInputPoints<F, RamReadWriteChecking<F>>,
    output_points: &SumcheckOutputPoints<F, RamReadWriteChecking<F>>,
    challenges: &ConcreteSumcheckChallenges<F, RamReadWriteChecking<F>>,
    eq: F,
    mask: F,
) -> Result<(), SumcheckKernelError<F>> {
    let id = JoltDerivedId::from(RamReadWritePublic::EqCycle);
    pin_derived_term_if_derived(relation, id, input_points, output_points, challenges, eq)?;
    pin_derived_term_if_derived(
        relation,
        JoltDerivedId::from(RamReadWritePublic::WriteProtectedEqCycle),
        input_points,
        output_points,
        challenges,
        eq * mask,
    )
}

fn sparse_bind_failed<F: JoltField>(_: FillMismatch) -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource {
        kind: "RAM read-write sparse bind (entry counts disagree)",
    }
}

/// The relation's checked `(log_T, log_K, τ_low, binding order)`.
fn geometry<F: JoltField>(
    relation: &RamReadWriteChecking<F>,
) -> Result<(usize, usize, &[F], ReadWriteOrder), KernelError<F>> {
    let dimensions = relation.dimensions();
    let log_t = dimensions.log_t();
    let log_k = relation.ram_log_k();
    let tau_low = relation.product_tau_low();
    let order = ReadWriteOrder::new::<F>(dimensions)?;
    if log_t == 0 || dimensions.log_k() != log_k || tau_low.len() != log_t {
        return Err(KernelError::InvariantViolation {
            reason: "RAM read-write checking geometry is inconsistent",
        });
    }
    if log_t > 32 || log_k > 32 {
        return Err(KernelError::Unsupported {
            reason: "optimized RAM read-write checking packs indices as u32 \
                     (log_T, log_K ≤ 32)",
        });
    }
    Ok((log_t, log_k, tau_low, order))
}

/// The witness's final RAM values as the read-write kernel read them, carried
/// to the output check in stage 2's batch so it does not materialize them
/// again before the batch's first round.
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField")
)]
pub(crate) struct RamValFinalCarry<F: JoltField>(pub(crate) Vec<F>);

/// Pre-materialized `RamValFinal` and its carry clone, computed on idle host
/// cores during Stage 1's GPU remainder fill.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField")
)]
pub(crate) struct EarlyRamValFinal<F: JoltField> {
    pub(crate) val_final: Vec<F>,
    pub(crate) carry: Vec<F>,
}

impl<F: JoltField> PrepareKernel<F, RamReadWriteChecking<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        Ok(Box::new(RamReadWriteKernel::prepare(
            session, witness, &inputs,
        )?))
    }
}

impl<F: JoltField> RamReadWriteKernel<F> {
    pub(crate) fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<Self, KernelError<F>> {
        let columns = Self::access_columns(session, witness, inputs)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let early = session
            .take::<EarlyRamValFinal<F>>()
            .map(|e| (e.val_final, e.carry));
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let early = None;
        let (val_init, val_final) = Self::initial_values(witness, inputs, &columns, early)?;
        session.park(val_final);
        Self::from_columns(inputs, columns, val_init)
    }

    /// [`Self::prepare`] with `beside` running on a thread of its own over
    /// the trace's access columns and the relation's write-protection test,
    /// while the rest of the preparation reads the same columns here.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn prepare_beside<R: Send>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
        beside: impl FnOnce(&RamAccessColumns, &(dyn Fn(usize) -> bool + Sync)) -> R + Send,
    ) -> Result<(Self, R), KernelError<F>> {
        let columns = Self::access_columns(session, witness, inputs)?;
        let early = session
            .take::<EarlyRamValFinal<F>>()
            .map(|e| (e.val_final, e.carry));
        let mask = IntervalMask::<F>::new(inputs.relation.write_protected_word_intervals())?;
        let (values, beside) = std::thread::scope(|scope| {
            let columns = &columns;
            let protected = |address: usize| mask.contains_unbound(address);
            let beside = scope.spawn(move || beside(columns, &protected));
            let values = Self::initial_values(witness, inputs, columns, early);
            (values, beside.join())
        });
        let beside = beside.unwrap_or_else(|payload| std::panic::resume_unwind(payload));
        let (val_init, val_final) = values?;
        session.park(val_final);
        Ok((Self::from_columns(inputs, columns, val_init)?, beside))
    }

    fn access_columns(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<RamAccessColumns, KernelError<F>> {
        let (log_t, log_k, ..) = geometry(inputs.relation)?;
        let columns = RamAccessColumns::collect_full(session, witness, log_t)?;
        super::ram_trace::validate_addresses(&columns.addresses, 1usize << log_k)?;
        Ok(columns)
    }

    fn initial_values(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
        columns: &RamAccessColumns,
        early: Option<(Vec<F>, Vec<F>)>,
    ) -> Result<(Polynomial<F>, RamValFinalCarry<F>), KernelError<F>> {
        let (log_t, log_k, ..) = geometry(inputs.relation)?;
        let inc_rows = witness.shape(ram_inc().polynomial_id())?.rows();
        let expected_k = 1usize << log_k;
        let (val_final, carry) = match early {
            Some((val_final, carry))
                if inc_rows == 1usize << log_t
                    && val_final.len() == expected_k
                    && carry.len() == expected_k =>
            {
                (val_final, RamValFinalCarry(carry))
            }
            _ => {
                let val_final = Self::final_values(witness, inputs.relation)?;
                let carry = RamValFinalCarry(val_final.clone());
                (val_final, carry)
            }
        };
        Ok((
            Polynomial::new(columns.reconstruct_val_init(val_final)),
            carry,
        ))
    }

    fn final_values(
        witness: &dyn JoltWitnessPlane<F>,
        relation: &RamReadWriteChecking<F>,
    ) -> Result<Vec<F>, KernelError<F>> {
        let (log_t, log_k, ..) = geometry(relation)?;
        let inc_rows = witness.shape(ram_inc().polynomial_id())?.rows();
        let expected_k = 1usize << log_k;
        let val_final = witness.oracle_table(JoltPolynomialId::Virtual(
            JoltVirtualPolynomial::RamValFinal,
        ))?;
        if inc_rows != 1usize << log_t || val_final.len() != expected_k {
            return Err(KernelError::InvariantViolation {
                reason: "RAM read-write witness tables disagree with the relation geometry",
            });
        }
        Ok(val_final)
    }

    fn from_columns(
        inputs: &ProverInputs<'_, F, RamReadWriteChecking<F>>,
        columns: RamAccessColumns,
        val_init: Polynomial<F>,
    ) -> Result<Self, KernelError<F>> {
        let (log_t, log_k, tau_low, order) = geometry(inputs.relation)?;
        let gruen = GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh);
        let phase = match order {
            ReadWriteOrder::CycleFirst => Phase::Round0 {
                columns,
                inc: OnceLock::new(),
                gruen,
            },
            ReadWriteOrder::AddressFirst => {
                let matrix = AddressMajorMatrix::from_columns(&columns);
                Phase::AddressFirst {
                    matrix,
                    eq: {
                        let eq = TensorEqTable::new(tau_low);
                        map_indices(columns.addresses.prefix_len(), |row| eq.evaluate_index(row))
                    },
                    inc: increment_column(&columns),
                    gruen,
                }
            }
        };
        RamReadWriteKernel::new(inputs, phase, val_init, log_t, log_k)
    }

    /// The unbound access columns of a cycle-first kernel before its first
    /// bind, for a device that produces the first cycle rounds from them.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn unbound_columns(&self) -> Option<&RamAccessColumns> {
        match &self.phase {
            Some(Phase::Round0 { columns, .. }) => Some(columns),
            _ => None,
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn write_protected(&self, address: usize) -> bool {
        self.mask.contains_unbound(address)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn log_t(&self) -> usize {
        self.log_t
    }

    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    fn take_round0_and_bind_gruen(
        &mut self,
        challenges: &[F],
    ) -> Result<(RamAccessColumns, GruenSplitEqPolynomial<F>), SumcheckError<F>> {
        let Some(Phase::Round0 {
            columns, mut gruen, ..
        }) = self.phase.take()
        else {
            return Err(Phase::error());
        };
        for (round, &challenge) in challenges.iter().enumerate() {
            gruen
                .round_mut()
                .ok_or_else(|| eq_round_error(round))?
                .bind(challenge);
        }
        Ok((columns, gruen))
    }

    /// Resumes an unbound cycle-first kernel after a device bound the cycle
    /// variables `challenges` (low to high): `entries` is the bound sparse
    /// matrix sorted by `(row, col)` and `inc` the bound increment column
    /// over the rows that hold an access.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn resume_cycle(
        &mut self,
        challenges: &[F],
        entries: Vec<CycleMajorEntry<F>>,
        inc: Vec<F>,
    ) -> Result<(), SumcheckError<F>> {
        if challenges.is_empty() || challenges.len() > self.log_t {
            return Err(Phase::error());
        }
        let (columns, gruen) = self.take_round0_and_bind_gruen(challenges)?;
        let inc = PrefixColumn {
            values: inc,
            tail: [F::zero(); 2],
        };
        let matrix = CycleMajorMatrix { entries };
        self.phase = Some(if challenges.len() == self.log_t {
            self.finish_cycle_rounds(matrix, gruen, inc)
        } else {
            Phase::Cycle { matrix, inc, gruen }
        });
        self.release_unbound(columns);
        Ok(())
    }

    /// Whether [`Self::resume_address_dense`] can accept a fully cycle-bound
    /// device handoff for this kernel's address domain.
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    pub(crate) fn can_resume_dense_address(&self) -> bool {
        self.log_k == 0 || self.can_use_dense_address()
    }

    /// Resumes an unbound cycle-first kernel after a device bound all `log_t`
    /// cycle variables, scattering the single-row `(col -> (val, ra))` cells
    /// straight into dense address arrays (or `Done` when `log_k == 0`).
    #[cfg(any(test, all(feature = "metal", target_os = "macos")))]
    pub(crate) fn resume_address_dense(
        &mut self,
        challenges: &[F],
        inc_scalar: F,
        scatter: impl FnOnce(&mut [F], &mut [F]),
    ) -> Result<(), SumcheckError<F>> {
        if challenges.len() != self.log_t || !self.can_resume_dense_address() {
            return Err(Phase::error());
        }
        let (columns, gruen) = self.take_round0_and_bind_gruen(challenges)?;
        let merged_eq = gruen.current_scalar();
        crate::mem::drop_in_background_thread(gruen);
        self.phase = Some(if self.log_k == 0 {
            let mut ra = [F::zero()];
            let mut val = [self.val_init.evals()[0]];
            scatter(&mut ra, &mut val);
            Phase::Done {
                merged_eq: vec![merged_eq],
                final_ra: ra[0],
                final_val: val[0],
                final_inc: inc_scalar,
            }
        } else {
            self.enter_dense_address(merged_eq, inc_scalar, scatter)
        });
        #[cfg(all(feature = "metal", target_os = "macos"))]
        self.release_unbound(columns);
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        crate::mem::drop_in_background_thread(columns);
        Ok(())
    }
}

fn scatter_cycle_entries_into_dense<F: JoltField>(
    entries: &[CycleMajorEntry<F>],
    ra: &mut [F],
    val: &mut [F],
) {
    debug_assert!(entries.iter().all(|entry| entry.row == 0));
    for entry in entries {
        let col = entry.col as usize;
        ra[col] = entry.ra;
        val[col] = entry.val;
    }
}

#[inline]
fn dense_address_pair_eval<F: JoltField>(
    even_col: usize,
    [ra0, ra1]: [F; 2],
    [val0, val1]: [F; 2],
    inc_scalar: F,
    batch: ReadWriteBatch<F>,
    mask: &IntervalMask<F>,
) -> [F; 2] {
    if ra0.is_zero() && ra1.is_zero() {
        return [F::zero(); 2];
    }
    let mask_even = mask.value(even_col);
    let mask_odd = mask.value(even_col + 1);
    let s0 = if ra0.is_zero() {
        F::zero()
    } else {
        ra0 * batch.bound(mask_even).value(val0, inc_scalar)
    };
    let ra2 = ra1 + ra1 - ra0;
    let s2 = if ra2.is_zero() {
        F::zero()
    } else {
        let val2 = val1 + val1 - val0;
        ra2 * batch
            .bound(mask_odd + mask_odd - mask_even)
            .value(val2, inc_scalar)
    };
    [s0, s2]
}

fn dense_address_evals<F: JoltField>(
    ra: &[F],
    val: &[F],
    merged_eq: F,
    inc_scalar: F,
    batch: ReadWriteBatch<F>,
    mask: &IntervalMask<F>,
) -> [F; 2] {
    let pairs = ra.len() / 2;
    let eval_range = |start_pair: usize, end_pair: usize| -> [F; 2] {
        let (mut s0, mut s2) = (F::zero(), F::zero());
        for pair in start_pair..end_pair {
            let even = 2 * pair;
            let [e0, e2] = dense_address_pair_eval(
                even,
                [ra[even], ra[even + 1]],
                [val[even], val[even + 1]],
                inc_scalar,
                batch,
                mask,
            );
            s0 += e0;
            s2 += e2;
        }
        [s0, s2]
    };
    #[cfg(feature = "parallel")]
    if pairs >= DENSE_ADDRESS_PAR_PAIRS {
        let [s0, s2] = (0..pairs.div_ceil(DENSE_ADDRESS_CHUNK_PAIRS))
            .into_par_iter()
            .map(|c| {
                let start = c * DENSE_ADDRESS_CHUNK_PAIRS;
                eval_range(start, (start + DENSE_ADDRESS_CHUNK_PAIRS).min(pairs))
            })
            .reduce(|| [F::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        return [merged_eq * s0, merged_eq * s2];
    }
    let [s0, s2] = eval_range(0, pairs);
    [merged_eq * s0, merged_eq * s2]
}

#[inline]
fn bind_dense_pair<F: JoltField>(ra0: F, ra1: F, v0: F, v1: F, r: F, one_minus_r: F) -> (F, F) {
    let ra = if ra0.is_zero() && ra1.is_zero() {
        F::zero()
    } else if ra1.is_zero() {
        one_minus_r * ra0
    } else if ra0.is_zero() {
        r * ra1
    } else {
        ra0 + r * (ra1 - ra0)
    };
    let val = if v0 == v1 { v0 } else { v0 + r * (v1 - v0) };
    (ra, val)
}

fn dense_address_bind_and_evals<F: JoltField>(
    (ra, val): (&[F], &[F]),
    (ra_dst, val_dst): (&mut Vec<F>, &mut Vec<F>),
    r: F,
    (merged_eq, inc_scalar, batch): (F, F, ReadWriteBatch<F>),
    mask: &IntervalMask<F>,
) -> [F; 2] {
    let next_len = ra.len() / 2;
    if ra_dst.len() < next_len {
        ra_dst.resize(next_len, F::zero());
    }
    if val_dst.len() < next_len {
        val_dst.resize(next_len, F::zero());
    }
    let one_minus_r = F::one() - r;
    let run_chunk = |base_pair: usize, rd: &mut [F], vd: &mut [F], rs: &[F], vs: &[F]| -> [F; 2] {
        let (mut s0, mut s2) = (F::zero(), F::zero());
        for q in 0..rd.len() / 2 {
            let (ra_even, val_even) = bind_dense_pair(
                rs[4 * q],
                rs[4 * q + 1],
                vs[4 * q],
                vs[4 * q + 1],
                r,
                one_minus_r,
            );
            let (ra_odd, val_odd) = bind_dense_pair(
                rs[4 * q + 2],
                rs[4 * q + 3],
                vs[4 * q + 2],
                vs[4 * q + 3],
                r,
                one_minus_r,
            );
            (rd[2 * q], rd[2 * q + 1]) = (ra_even, ra_odd);
            (vd[2 * q], vd[2 * q + 1]) = (val_even, val_odd);
            let [e0, e2] = dense_address_pair_eval(
                2 * (base_pair + q),
                [ra_even, ra_odd],
                [val_even, val_odd],
                inc_scalar,
                batch,
                mask,
            );
            s0 += e0;
            s2 += e2;
        }
        [s0, s2]
    };
    #[cfg(feature = "parallel")]
    if next_len / 2 >= DENSE_ADDRESS_PAR_PAIRS {
        let chunk_elems = 2 * DENSE_ADDRESS_CHUNK_PAIRS;
        let [s0, s2] = ra_dst[..next_len]
            .par_chunks_mut(chunk_elems)
            .zip(val_dst[..next_len].par_chunks_mut(chunk_elems))
            .zip(ra.par_chunks_exact(2 * chunk_elems))
            .zip(val.par_chunks_exact(2 * chunk_elems))
            .enumerate()
            .map(|(chunk_idx, (((rd, vd), rs), vs))| {
                run_chunk(chunk_idx * DENSE_ADDRESS_CHUNK_PAIRS, rd, vd, rs, vs)
            })
            .reduce(|| [F::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        return [merged_eq * s0, merged_eq * s2];
    }
    let [s0, s2] = run_chunk(
        0,
        &mut ra_dst[..next_len],
        &mut val_dst[..next_len],
        ra,
        val,
    );
    [merged_eq * s0, merged_eq * s2]
}

fn increment_column<F: JoltField>(columns: &RamAccessColumns) -> PrefixColumn<F> {
    PrefixColumn {
        values: map_indices(columns.value_prefix_len(), |cycle| columns.increment(cycle)),
        tail: [F::zero(); 2],
    }
}

/// Bytes the RAM read-write kernel and RAM RAF evaluation hold in the same
/// stage-2 batch, over the `prefix_cycles` cycles before the trace's constant
/// suffix.
#[derive(Clone, Copy, Debug)]
pub struct RamReadWriteBytes {
    /// From the read-write kernel's preparation until a member of the batch
    /// first binds.
    pub prepared: usize,
    /// Through the read-write kernel's first bind and RAF's first bind after
    /// it.
    pub first_bind: usize,
}

impl RamReadWriteBytes {
    /// The read-write kernel's tables for `dimensions` under `prepare`'s
    /// `ReadWriteOrder` dispatch, with RAF's folded `ra` table and the final
    /// values carried to the output check, or `None` past `usize::MAX`. A
    /// phase split `prepare` rejects fails with the same error.
    ///
    /// Both orders count the increment prefix (at most `prefix_cycles`
    /// entries), `val_init` (at least four slots), the split-eq tables
    /// ([`GruenSplitEqPolynomial::low_to_high_bytes`]) and two `K`-entry
    /// tables: RAF's folded `ra` and the final values (`RamValFinalCarry`)
    /// that `prepare` parks and the output check keeps. Cycle-first adds one
    /// generation of access columns ([`ram_access_columns_bytes`]), queued
    /// for a background drop only after round 0 returns; its first bind adds
    /// the round-0 collect at its largest entry count (`round0_bind_bytes`),
    /// then RAF's half-length `ra` copy. The increment prefix's first bind
    /// stays in its allocation. Address-first adds the eq prefix (at most
    /// `prefix_cycles` entries) and the matrix at its collected capacity
    /// (`AddressMajorMatrix::collected_bytes`), which `prepare` builds beside
    /// one generation of access columns before it drops the value columns;
    /// its first bind keeps the shared address column and holds the larger of
    /// the bind's collect (`AddressMajorMatrix::first_bind_bytes`, the old
    /// entries included) and its bound entries
    /// (`AddressMajorMatrix::bound_bytes`) beside one half-length copy of a
    /// `K`-entry table: `val_init`'s, or RAF's `ra`. RAF binds its table
    /// after the read-write kernel under the optimized backend's sequential
    /// member scheduler. The cycle-table handoff of a two-address
    /// first bind fits in these bytes.
    ///
    /// Not counted: later binds, and the preparation transients other than
    /// the stored tables: the access columns' collection (the eager check
    /// reserves it separately), `val_init`'s `K` reconstruction flags,
    /// address-first's eq-table tensor factors, and RAF's fold part tables and eq
    /// factors.
    pub fn new<F: JoltField>(
        dimensions: ReadWriteDimensions,
        prefix_cycles: usize,
    ) -> Result<Option<Self>, KernelError<F>> {
        let order = ReadWriteOrder::new::<F>(dimensions)?;
        Ok(Self::for_order::<F>(order, dimensions, prefix_cycles))
    }

    fn for_order<F: JoltField>(
        order: ReadWriteOrder,
        dimensions: ReadWriteDimensions,
        prefix_cycles: usize,
    ) -> Option<Self> {
        let (log_t, log_k) = (dimensions.log_t(), dimensions.log_k());
        let addresses = 1usize.checked_shl(u32::try_from(log_k).ok()?)?;
        let field = |entries: usize| entries.checked_mul(size_of::<F>());
        let half_copy = field(addresses / 2)?;
        let shared = [
            field(prefix_cycles)?,
            field(addresses.max(4))?,
            GruenSplitEqPolynomial::<F>::low_to_high_bytes(log_t)?,
            field(addresses.checked_mul(2)?)?,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)?;
        match order {
            ReadWriteOrder::CycleFirst => {
                let prepared = shared.checked_add(ram_access_columns_bytes(prefix_cycles, 1)?)?;
                Some(Self {
                    prepared,
                    first_bind: prepared
                        .checked_add(round0_bind_bytes::<F>(prefix_cycles, log_k)?)?
                        .checked_add(half_copy)?,
                })
            }
            ReadWriteOrder::AddressFirst => {
                let eq = shared.checked_add(field(prefix_cycles)?)?;
                let bind = AddressMajorMatrix::<F>::first_bind_bytes(prefix_cycles)?.max(
                    AddressMajorMatrix::<F>::bound_bytes(prefix_cycles)?.checked_add(half_copy)?,
                );
                Some(Self {
                    prepared: eq
                        .checked_add(ram_access_columns_bytes(prefix_cycles, 1)?)?
                        .checked_add(AddressMajorMatrix::<F>::collected_bytes(prefix_cycles)?)?,
                    first_bind: eq
                        .checked_add(ram_access_columns_bytes(prefix_cycles, 0)?)?
                        .checked_add(bind)?,
                })
            }
        }
    }
}

/// The streaming stage-2 read-write slot. Cycle-first, round 0 reads the
/// [`RamEventLog`] directly, and its bind writes the half-length matrix and
/// a sparse `inc` column over the nonzero row pairs, which later rounds bind
/// in place, so the cycle rounds hold state that scales with the event
/// counts instead of `T`. Address-first keeps the default kernel's prefix-backed
/// `inc` and eq tables and builds its matrix from the log.
pub struct StreamingRamReadWrite;

impl<F: JoltField> PrepareKernel<F, RamReadWriteChecking<F>> for StreamingRamReadWrite {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        let (log_t, log_k, tau_low, order) = geometry(inputs.relation)?;
        let geometry_mismatch = KernelError::InvariantViolation {
            reason: "RAM read-write witness tables disagree with the relation geometry",
        };
        let log = RamEventLog::shared(session, witness, log_t, 1usize << log_k)?;
        let val_final = witness.oracle_table(JoltPolynomialId::Virtual(
            JoltVirtualPolynomial::RamValFinal,
        ))?;
        if val_final.len() != 1usize << log_k {
            return Err(geometry_mismatch);
        }

        let gruen = GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh);
        let val_init = Polynomial::new(log.val_init(val_final));
        let phase = match order {
            ReadWriteOrder::CycleFirst => Phase::EventRound0 { log, gruen },
            ReadWriteOrder::AddressFirst => {
                let prefix = log
                    .events()
                    .last()
                    .map_or(0, |event| event.cycle as usize + 1);
                let mut values = vec![F::zero(); prefix];
                for event in log.events() {
                    values[event.cycle as usize] = F::from_i128(event.inc());
                }
                let inc = PrefixColumn {
                    values,
                    tail: [F::zero(); 2],
                };
                Phase::AddressFirst {
                    matrix: AddressMajorMatrix::from_events(&log).map_err(|_| {
                        KernelError::InvariantViolation {
                            reason: "RAM event entries disagree between the count and fill passes",
                        }
                    })?,
                    eq: {
                        let eq = TensorEqTable::new(tau_low);
                        map_indices(prefix, |row| eq.evaluate_index(row))
                    },
                    inc,
                    gruen,
                }
            }
        };
        Ok(Box::new(RamReadWriteKernel::new(
            &inputs, phase, val_init, log_t, log_k,
        )?))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use common::jolt_device::MemoryLayout;
    use jolt_claims::protocols::jolt::geometry::ram::{ram_ra, ram_val};
    use jolt_claims::{OutputClaims, SumcheckChallenges, SymbolicSumcheck};
    use jolt_field::{Fr, One, Ring};
    use jolt_poly::EqPolynomial;
    use jolt_program::preprocess::ram::write_protected_word_intervals;
    use jolt_verifier::stages::relations::ConcreteSumcheck;
    use jolt_verifier::stages::stage2::ram_read_write_checking::{
        RamReadWriteChallenges, RamReadWriteInputClaims,
    };

    use super::super::testing::{
        assert_parity, random_scalars, with_ram_fixture, with_ram_fixture_init, FixtureShape, RamOp,
    };
    use super::*;
    use crate::optimized::parity::ExceptionalEq;
    use crate::ReferenceBackend;

    fn indicator(intervals: &[(usize, usize)], address: usize) -> Fr {
        Fr::from_u64(u64::from(
            intervals
                .iter()
                .any(|&(start, end)| start <= address && address < end),
        ))
    }

    /// The input claim: the relation's output expression summed over the
    /// Boolean `(address, cycle)` domain, each public weight at its Boolean
    /// value, `eq(τ_low, j)` times `C(k)` for the masked weight.
    fn dense_input_claim(
        witness: &dyn JoltWitnessPlane<Fr>,
        relation: &RamReadWriteChecking<Fr>,
        challenges: &RamReadWriteChallenges<Fr>,
    ) -> Fr {
        let log_t = relation.product_tau_low().len();
        let eq = EqPolynomial::new(relation.product_tau_low().to_vec()).evaluations();
        let ra: Vec<Fr> = witness.oracle_table(ram_ra().polynomial_id()).unwrap();
        let val: Vec<Fr> = witness.oracle_table(ram_val().polynomial_id()).unwrap();
        let inc: Vec<Fr> = witness.oracle_table(ram_inc().polynomial_id()).unwrap();
        let expression = relation.symbolic().output_expression::<Fr>();
        let mut claim = Fr::from_u64(0);
        for k in 0..1usize << relation.ram_log_k() {
            for (j, &eq_j) in eq.iter().enumerate() {
                let index = (k << log_t) | j;
                let outputs = RamReadWriteOutputClaims {
                    val: val[index],
                    ra: ra[index],
                    inc: inc[j],
                };
                claim += expression.evaluate(
                    |id| outputs.resolve_output(id).unwrap(),
                    |id| challenges.resolve_challenge(id).unwrap(),
                    |id| {
                        let JoltDerivedId::RamReadWrite(public) = id else {
                            unreachable!("not a RAM read-write public: {id:?}")
                        };
                        eq_j * match public {
                            RamReadWritePublic::EqCycle => Fr::one(),
                            RamReadWritePublic::WriteProtectedEqCycle => {
                                indicator(relation.write_protected_word_intervals(), k)
                            }
                            RamReadWritePublic::Reserved2(retired) => match *retired {},
                        }
                    },
                );
            }
        }
        claim
    }

    fn run_parity(shape: FixtureShape, ops: Vec<RamOp>) {
        run_parity_init(
            shape,
            Vec::new(),
            ops,
            &[(shape.log_t, shape.log_k()), (0, shape.log_k())],
        );
    }

    fn run_parity_init(
        shape: FixtureShape,
        init_words: Vec<u64>,
        ops: Vec<RamOp>,
        phase_splits: &[(usize, usize)],
    ) {
        run_parity_case(shape, init_words, ops, phase_splits, None, None);
    }

    fn run_parity_case(
        shape: FixtureShape,
        init_words: Vec<u64>,
        ops: Vec<RamOp>,
        phase_splits: &[(usize, usize)],
        exceptional: Option<ExceptionalEq>,
        write_protected: Option<Vec<(usize, usize)>>,
    ) {
        with_ram_fixture_init(shape, init_words, ops, |witness| {
            let first_cycle = if phase_splits[0].0 == 0 {
                phase_splits[0].1
            } else {
                0
            };
            let binds = random_scalars(shape.log_t + shape.log_k(), 71);
            let tau_low = exceptional.map_or_else(
                || random_scalars(shape.log_t, 17),
                |case| case.point(shape.log_t, binds[first_cycle]),
            );
            let gamma = random_scalars(1, 23)[0];
            let claims = RamReadWriteInputClaims {
                ram_read_value: Fr::from_u64(0),
                ram_write_value: Fr::from_u64(0),
                load: Fr::from_u64(0),
                store: Fr::from_u64(0),
            };
            let points = RamReadWriteInputClaims::<Vec<Fr>>::default();
            let challenges = RamReadWriteChallenges { gamma };
            let write_protected = write_protected.unwrap_or_else(|| {
                if shape.ram_k >= 8 {
                    vec![(3, 6), (7, shape.ram_k)]
                } else {
                    vec![(0, 1)]
                }
            });
            for &(phase1, phase2) in phase_splits {
                let relation = RamReadWriteChecking::<Fr>::new(
                    ReadWriteDimensions::new(shape.log_t, shape.log_k(), phase1, phase2),
                    shape.log_k(),
                    tau_low.clone(),
                    write_protected.clone(),
                );
                let input_claim = dense_input_claim(witness, &relation, &challenges);

                let slots: [&dyn PrepareKernel<Fr, RamReadWriteChecking<Fr>>; 2] =
                    [&OptimizedBackend, &StreamingRamReadWrite];
                for slot in slots {
                    let inputs = || ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    };
                    let reference = PrepareKernel::<Fr, _>::prepare(
                        &ReferenceBackend,
                        &mut ProofSession::default(),
                        witness,
                        inputs(),
                    )
                    .unwrap();
                    let optimized = slot
                        .prepare(&mut ProofSession::default(), witness, inputs())
                        .unwrap();
                    assert_parity(reference, optimized, input_claim, &inputs(), 71);
                }
            }
        });
    }

    #[test]
    fn matches_reference_on_mixed_traffic() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 16,
            },
            vec![
                RamOp::Write { word: 3, post: 5 },
                RamOp::Read { word: 3 },
                RamOp::Write { word: 3, post: 9 },
                RamOp::Read { word: 7 },
                RamOp::None,
                RamOp::Write { word: 4, post: 2 },
                RamOp::Read { word: 3 },
                RamOp::Write { word: 7, post: 6 },
                RamOp::Read { word: 4 },
                RamOp::Write { word: 12, post: 1 },
            ],
        );
    }

    #[test]
    fn protected_io_mask_matches_reference_in_both_binding_orders() {
        let lowest = super::super::testing::fixture_lowest_address();
        let layout = MemoryLayout {
            max_trusted_advice_size: 16,
            trusted_advice_start: lowest,
            trusted_advice_end: lowest + 16,
            max_untrusted_advice_size: 16,
            untrusted_advice_start: lowest + 16,
            untrusted_advice_end: lowest + 32,
            max_input_size: 8,
            input_start: lowest + 32,
            input_end: lowest + 40,
            output_start: lowest + 40,
            output_end: lowest + 40,
            io_end: lowest + 40,
            stack_end: lowest + 88,
            heap_end: lowest + 256,
            ..Default::default()
        };
        let intervals = write_protected_word_intervals(7..9, &layout, 32).unwrap();
        assert_eq!(intervals, [(0, 5), (7, 9), (11, 27)]);
        let shape = FixtureShape {
            log_t: 4,
            ram_k: 32,
        };
        run_parity_case(
            shape,
            Vec::new(),
            vec![
                RamOp::Read { word: 0 },
                RamOp::Write { word: 2, post: 17 },
                RamOp::Write { word: 4, post: 23 },
                RamOp::Write { word: 7, post: 29 },
                RamOp::Write { word: 11, post: 31 },
                RamOp::Write { word: 26, post: 37 },
                RamOp::Write { word: 28, post: 41 },
                RamOp::Read { word: 6 },
                RamOp::Write { word: 30, post: 43 },
                RamOp::Write { word: 2, post: 0 },
            ],
            &[(shape.log_t, shape.log_k()), (0, shape.log_k())],
            None,
            Some(intervals),
        );
    }

    #[test]
    fn matches_reference_on_sparse_traffic() {
        // Long no-access gaps and a single hot address: exercises the
        // implicit-entry checkpoint paths on both matrix orientations.
        run_parity(
            FixtureShape { log_t: 5, ram_k: 8 },
            vec![
                RamOp::None,
                RamOp::None,
                RamOp::Write { word: 5, post: 11 },
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::Read { word: 5 },
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::None,
                RamOp::Write { word: 5, post: 3 },
            ],
        );
    }

    /// Stores whose address remaps to no word move `RamInc` without an
    /// access, beside and inside row pairs that hold one.
    #[test]
    fn matches_reference_with_unmapped_increments() {
        run_parity(
            FixtureShape {
                log_t: 4,
                ram_k: 16,
            },
            vec![
                RamOp::UnmappedWrite { pre: 3, post: 8 },
                RamOp::Write { word: 3, post: 5 },
                RamOp::Read { word: 3 },
                RamOp::UnmappedWrite { pre: 9, post: 2 },
                RamOp::None,
                RamOp::UnmappedWrite { pre: 1, post: 4 },
                RamOp::Write { word: 6, post: 7 },
            ],
        );
    }

    #[test]
    fn matches_reference_without_ram_traffic() {
        run_parity(FixtureShape { log_t: 3, ram_k: 4 }, vec![RamOp::None; 3]);
    }

    #[test]
    fn matches_reference_at_single_round_phase_boundaries() {
        for (log_t, ram_k) in [(1, 2), (1, 4), (2, 2)] {
            run_parity(
                FixtureShape { log_t, ram_k },
                vec![RamOp::None, RamOp::Write { word: 1, post: 1 }],
            );
        }
    }

    /// Nonzero `val_init` with reads BEFORE the first write: the optimized
    /// `val_init` reconstruction must recover a read-first word's initial
    /// value from its first access's pre-value, a never-accessed nonzero
    /// word's from the final state, and stay in parity with the reference
    /// val grid through both phases. A RAM-silent prefix exercises the initial
    /// checkpoint in the address-first handoff.
    #[test]
    fn matches_reference_on_read_before_write_with_nonzero_val_init() {
        let shape = FixtureShape {
            log_t: 4,
            ram_k: 16,
        };
        run_parity_init(
            shape,
            vec![7, 5, 11],
            vec![
                RamOp::None,
                RamOp::Read { word: 2 },
                RamOp::Write { word: 2, post: 9 },
                RamOp::Read { word: 2 },
                RamOp::Read { word: 4 },
                RamOp::None,
                RamOp::Write { word: 6, post: 3 },
                RamOp::Read { word: 6 },
            ],
            &[
                (shape.log_t, shape.log_k()),
                (0, shape.log_k()),
                (shape.log_t / 2, 0),
            ],
        );
    }

    #[test]
    fn rejects_invalid_phase_split() {
        let shape = FixtureShape { log_t: 3, ram_k: 4 };
        with_ram_fixture(shape, vec![RamOp::None; 3], |witness| {
            let tau_low = random_scalars(shape.log_t, 17);
            let relation = RamReadWriteChecking::<Fr>::new(
                ReadWriteDimensions::new(
                    shape.log_t,
                    shape.log_k(),
                    shape.log_t - 1,
                    shape.log_k() + 1,
                ),
                shape.log_k(),
                tau_low,
                Vec::new(),
            );
            let claims = RamReadWriteInputClaims {
                ram_read_value: Fr::from_u64(0),
                ram_write_value: Fr::from_u64(0),
                load: Fr::from_u64(0),
                store: Fr::from_u64(0),
            };
            let points = RamReadWriteInputClaims::<Vec<Fr>>::default();
            let challenges = RamReadWriteChallenges {
                gamma: random_scalars(1, 23)[0],
            };
            let result = PrepareKernel::<Fr, _>::prepare(
                &OptimizedBackend,
                &mut ProofSession::default(),
                witness,
                ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                },
            );
            assert!(matches!(
                result.map(|_| ()),
                Err(KernelError::InvariantViolation { .. })
            ));
        });
    }
    #[test]
    fn matches_reference_at_exceptional_cycle_points_in_both_orders() {
        let shape = FixtureShape {
            log_t: 4,
            ram_k: 16,
        };
        for phase in [(shape.log_t, shape.log_k()), (0, shape.log_k())] {
            for case in ExceptionalEq::ALL {
                run_parity_case(
                    shape,
                    vec![0, 7, 3, 11],
                    vec![
                        RamOp::Read { word: 1 },
                        RamOp::None,
                        RamOp::Write { word: 1, post: 29 },
                        RamOp::Read { word: 3 },
                        RamOp::Write { word: 2, post: 37 },
                        RamOp::Read { word: 1 },
                    ],
                    &[phase],
                    Some(case),
                    None,
                );
            }
        }
    }

    /// Address-first, the first bind holds one half-length copy of a
    /// `K`-entry table at a time beside its bound entries. Over 2^13 cycles,
    /// 2^20 addresses and 4096 proof rows, with 136-byte entries, that 16 MiB
    /// copy outweighs the bind's collect, and the term is 118,284,976 bytes:
    /// above the 105,571,064 bytes with the collect leading instead, below the
    /// 135,062,192 bytes with two copies at once.
    #[test]
    fn address_first_first_bind_holds_one_half_copy() {
        let bytes = RamReadWriteBytes::new::<Fr>(ReadWriteDimensions::new(13, 20, 0, 20), 4096)
            .unwrap()
            .unwrap()
            .first_bind;
        assert_eq!(bytes, 118_284_976);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn consumes_early_ram_val_final_and_falls_back_on_geometry_mismatch() {
        let shape = FixtureShape {
            log_t: 4,
            ram_k: 16,
        };
        let ops = vec![
            RamOp::Write { word: 3, post: 5 },
            RamOp::Read { word: 3 },
            RamOp::Write { word: 7, post: 9 },
            RamOp::Read { word: 4 },
        ];
        with_ram_fixture_init(shape, vec![0, 2, 4, 6], ops, |witness| {
            let relation = RamReadWriteChecking::<Fr>::new(
                ReadWriteDimensions::new(shape.log_t, shape.log_k(), shape.log_t, 0),
                shape.log_k(),
                random_scalars(shape.log_t, 17),
                vec![(3, 6)],
            );
            let claims = RamReadWriteInputClaims {
                ram_read_value: Fr::from_u64(0),
                ram_write_value: Fr::from_u64(0),
                load: Fr::from_u64(0),
                store: Fr::from_u64(0),
            };
            let points = RamReadWriteInputClaims::<Vec<Fr>>::default();
            let challenges = RamReadWriteChallenges {
                gamma: random_scalars(1, 23)[0],
            };
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let input_claim = dense_input_claim(witness, &relation, &challenges);
            let val_final = witness
                .oracle_table(JoltPolynomialId::Virtual(
                    JoltVirtualPolynomial::RamValFinal,
                ))
                .unwrap();
            let mut sentinel = val_final.clone();
            sentinel[0] += Fr::from_u64(1);
            let short = val_final[..val_final.len() - 1].to_vec();

            for (vf, carry, expected_carry, check_parity) in [
                (val_final.clone(), val_final.clone(), &val_final, true),
                (val_final.clone(), sentinel.clone(), &sentinel, false),
                (short.clone(), val_final.clone(), &val_final, true),
                (val_final.clone(), short, &val_final, true),
            ] {
                let mut session = ProofSession::default();
                session.park(EarlyRamValFinal {
                    val_final: vf,
                    carry,
                });
                let opt = PrepareKernel::<Fr, _>::prepare(
                    &OptimizedBackend,
                    &mut session,
                    witness,
                    inputs(),
                )
                .unwrap();
                assert!(session.take::<EarlyRamValFinal<Fr>>().is_none());
                assert_eq!(
                    session.take::<RamValFinalCarry<Fr>>().unwrap().0,
                    *expected_carry
                );
                if check_parity {
                    let reference = PrepareKernel::<Fr, _>::prepare(
                        &ReferenceBackend,
                        &mut ProofSession::default(),
                        witness,
                        inputs(),
                    )
                    .unwrap();
                    assert_parity(reference, opt, input_claim, &inputs(), 71);
                }
            }
        });
    }

    #[test]
    fn dense_address_phase_parallel_and_resume_match_reference() {
        let shape = FixtureShape {
            log_t: 3,
            ram_k: 8192,
        };
        with_ram_fixture_init(
            shape,
            (0..16)
                .map(|i| if i % 4 < 2 { 55 } else { i * 17 })
                .collect(),
            vec![
                RamOp::Read { word: 3 },
                RamOp::Write {
                    word: 2_100,
                    post: 888,
                },
                RamOp::Write {
                    word: 2_100,
                    post: 999,
                },
                RamOp::Read { word: 4_500 },
                RamOp::Read { word: 6_100 },
                RamOp::Write {
                    word: 7_000,
                    post: 77,
                },
            ],
            |witness| {
                let relation = RamReadWriteChecking::<Fr>::new(
                    ReadWriteDimensions::new(shape.log_t, shape.log_k(), shape.log_t, 0),
                    shape.log_k(),
                    random_scalars(shape.log_t, 31),
                    vec![(0, 8), (10, 14), (6_000, 6_200)],
                );
                let claims = RamReadWriteInputClaims {
                    ram_read_value: Fr::from_u64(0),
                    ram_write_value: Fr::from_u64(0),
                    load: Fr::from_u64(0),
                    store: Fr::from_u64(0),
                };
                let points = RamReadWriteInputClaims::<Vec<Fr>>::default();
                let challenges = RamReadWriteChallenges {
                    gamma: Fr::from_u64(19),
                };
                let inputs = ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                };
                let mut resumed_k =
                    RamReadWriteKernel::prepare(&mut ProofSession::default(), witness, &inputs)
                        .unwrap();
                let mut ref_k = PrepareKernel::<Fr, _>::prepare(
                    &ReferenceBackend,
                    &mut ProofSession::default(),
                    witness,
                    inputs,
                )
                .unwrap();
                assert!(resumed_k.can_resume_dense_address());

                let cycle_ch = random_scalars(shape.log_t, 101);
                let mut claim = dense_input_claim(witness, &relation, &challenges);
                for (r, &ch) in cycle_ch.iter().enumerate() {
                    let p_ref = ref_k
                        .prove_round((r > 0).then(|| cycle_ch[r - 1]), r, claim)
                        .unwrap();
                    claim = p_ref.evaluate(ch);
                }
                let eq_c =
                    EqPolynomial::new(cycle_ch.iter().copied().rev().collect()).evaluations();
                let ra_o: Vec<Fr> = witness.oracle_table(ram_ra().polynomial_id()).unwrap();
                let val_o: Vec<Fr> = witness.oracle_table(ram_val().polynomial_id()).unwrap();
                let inc_o: Vec<Fr> = witness.oracle_table(ram_inc().polynomial_id()).unwrap();
                let inc_s: Fr = eq_c.iter().zip(&inc_o).map(|(&w, &v)| w * v).sum();
                resumed_k
                    .resume_address_dense(&cycle_ch, inc_s, |ra_dst, val_dst| {
                        for k in 0..(1usize << shape.log_k()) {
                            let base = k << shape.log_t;
                            ra_dst[k] = eq_c.iter().zip(&ra_o[base..]).map(|(&w, &v)| w * v).sum();
                            val_dst[k] =
                                eq_c.iter().zip(&val_o[base..]).map(|(&w, &v)| w * v).sum();
                        }
                    })
                    .unwrap();

                let addr_ch = random_scalars(shape.log_k(), 202);
                for (i, &ch) in addr_ch.iter().enumerate() {
                    let round = shape.log_t + i;
                    let prev = Some(if i == 0 {
                        cycle_ch[shape.log_t - 1]
                    } else {
                        addr_ch[i - 1]
                    });
                    let p_ref = ref_k.prove_round(prev, round, claim).unwrap();
                    let p_res = resumed_k
                        .prove_round((i > 0).then(|| addr_ch[i - 1]), round, claim)
                        .unwrap();
                    assert_eq!(
                        &p_ref.coefficients()[..p_res.coefficients().len()],
                        p_res.coefficients()
                    );
                    assert!(p_ref.coefficients()[p_res.coefficients().len()..]
                        .iter()
                        .all(|&c| c == Fr::from_u64(0)));
                    claim = p_ref.evaluate(ch);
                }
                let last_ch = *addr_ch.last().unwrap();
                ref_k.finish_rounds(last_ch).unwrap();
                resumed_k.finish_rounds(last_ch).unwrap();
                let (o_ref, o_res) = (
                    ref_k.output_claims(&claims).unwrap(),
                    resumed_k.output_claims(&claims).unwrap(),
                );
                assert_eq!(
                    (o_ref.ra, o_ref.val, o_ref.inc),
                    (o_res.ra, o_res.val, o_res.inc)
                );
            },
        );
    }
}
