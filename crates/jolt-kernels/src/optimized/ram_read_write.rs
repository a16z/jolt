//! The optimized RAM read/write-checking (stage 2) kernel: the legacy
//! `RamReadWriteCheckingProver` ported onto the kernel seam.
//!
//! Same summand, variable order, and binding order as the reference kernel —
//! `eq(τ_low, j) · ra(k,j) · (val(k,j) + γ·(val(k,j) + inc(j)))` over the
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

mod increments;
#[cfg(feature = "metal")]
pub(crate) mod metal;
use increments::Increments;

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
use std::sync::Arc;

use super::prefix_product::PrefixColumn;
use super::ram_trace::{
    ram_access_columns_bytes, RamAccessColumns, RamCycleRecords, SharedRamAddresses,
};
use super::ram_val_check::ListedIncrements;
use super::read_write::ReadWriteOrder;
use super::rw_matrix::{
    round0_bind, round0_bind_bytes, round0_q_at_one, round0_quadratic_coefficients, val_slope_term,
    AddressMajorMatrix, CycleMajorEntry, CycleMajorMatrix, IncrementValues,
};
use super::support::{map_indices, pin_derived_term_if_derived, GruenRoundMessage};
use super::OptimizedBackend;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// Device arithmetic stops at the canonical cycle/address boundary. The CPU
/// retains equality progression, address scheduling, and final claim ownership.
#[cfg(feature = "metal")]
trait ResidentCycle<F: JoltField>: Send {
    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>>;
    fn message(&mut self, eq: &GruenSplitEqPolynomial<F>) -> Result<[F; 3], SumcheckError<F>>;
    fn finish(self: Box<Self>) -> Result<(AddressMajorMatrix<F>, F), SumcheckError<F>>;
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F: JoltField> {
    #[cfg(feature = "metal")]
    Resident {
        #[cfg_attr(feature = "allocative", allocative(skip))]
        cycle: Box<dyn ResidentCycle<F>>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    AddressFirst {
        matrix: AddressMajorMatrix<F>,
        eq: Vec<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    DenseCycle {
        ra: PrefixColumn<F>,
        val: PrefixColumn<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    Round0 {
        columns: RamAccessColumns,
        gruen: GruenSplitEqPolynomial<F>,
    },
    Cycle {
        matrix: CycleMajorMatrix<F>,
        gruen: GruenSplitEqPolynomial<F>,
    },
    Address {
        matrix: AddressMajorMatrix<F>,
        merged_eq: Vec<F>,
    },
    Done {
        merged_eq: Vec<F>,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        final_ra: F,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        final_val: F,
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct RamReadWriteKernel<F: JoltField> {
    phase: Option<Phase<F>>,
    inc: Increments<F>,
    val_init: Polynomial<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma: F,
    log_t: usize,
    log_k: usize,
}

impl<F: JoltField> Phase<F> {
    fn error() -> SumcheckError<F> {
        SumcheckError::MissingEvaluationSource {
            kind: "RAM read-write phase state",
        }
    }
}

const LATE_PURGE_CYCLE_ROUNDS: usize = 6;

impl<F: JoltField> RamReadWriteKernel<F> {
    fn ingest(&mut self, r: F, round: usize) -> Result<(), SumcheckError<F>> {
        self.phase = Some(match self.phase.take().ok_or_else(Phase::error)? {
            #[cfg(feature = "metal")]
            Phase::Resident {
                mut cycle,
                mut gruen,
            } => {
                cycle.bind(r)?;
                gruen
                    .round_mut()
                    .ok_or_else(|| eq_round_error(round))?
                    .bind(r);
                if round + 1 == self.log_t {
                    let (matrix, increment) = cycle.finish()?;
                    self.inc = Increments::Dense(PrefixColumn {
                        values: vec![increment],
                        tail: [F::zero(); 2],
                    });
                    let merged_eq = vec![gruen.current_scalar()];
                    if self.log_k == 0 {
                        self.finish_address(matrix, merged_eq)
                    } else {
                        Phase::Address { matrix, merged_eq }
                    }
                } else {
                    Phase::Resident { cycle, gruen }
                }
            }
            Phase::Round0 { columns, gruen } => {
                let matrix = round0_bind(&columns, r);
                crate::mem::drop_in_background_thread(columns);
                self.finish_cycle_bind(matrix, gruen, r, round)?
            }
            Phase::Cycle { mut matrix, gruen } => {
                matrix.bind(r);
                self.finish_cycle_bind(matrix, gruen, r, round)?
            }
            Phase::Address {
                mut matrix,
                merged_eq,
            } => {
                matrix.bind(r, &mut self.val_init);
                if round + 1 == self.log_t + self.log_k {
                    self.finish_address(matrix, merged_eq)
                } else {
                    Phase::Address { matrix, merged_eq }
                }
            }
            Phase::AddressFirst {
                mut matrix,
                eq,
                gruen,
            } => {
                matrix.bind(r, &mut self.val_init);
                if round + 1 == self.log_k {
                    crate::mem::drop_in_background_thread(eq);
                    let (ra, val) = matrix.into_cycle_tables(self.val_init.evals()[0]);
                    Phase::DenseCycle { ra, val, gruen }
                } else {
                    Phase::AddressFirst { matrix, eq, gruen }
                }
            }
            Phase::DenseCycle {
                mut ra,
                mut val,
                mut gruen,
            } => {
                let gruen_round = gruen.round_mut().ok_or_else(|| eq_round_error(round))?;
                let _ = ra.bind(r);
                let _ = val.bind(r);
                self.inc.bind(r);
                gruen_round.bind(r);
                if round + 1 == self.log_t + self.log_k {
                    Phase::Done {
                        merged_eq: vec![gruen.current_scalar()],
                        final_ra: ra.value(0),
                        final_val: val.value(0),
                    }
                } else {
                    Phase::DenseCycle { ra, val, gruen }
                }
            }
            Phase::Done { .. } => return Err(Phase::error()),
        });
        Ok(())
    }

    fn finish_cycle_bind(
        &mut self,
        matrix: CycleMajorMatrix<F>,
        mut gruen: GruenSplitEqPolynomial<F>,
        r: F,
        round: usize,
    ) -> Result<Phase<F>, SumcheckError<F>> {
        gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(r);
        self.inc.bind(r);
        let phase = if round + 1 == self.log_t {
            let matrix = matrix.into_address_major();
            let merged_eq = vec![gruen.current_scalar()];
            crate::mem::drop_in_background_thread(gruen);
            if self.log_k == 0 {
                self.finish_address(matrix, merged_eq)
            } else {
                Phase::Address { matrix, merged_eq }
            }
        } else {
            Phase::Cycle { matrix, gruen }
        };
        if round == 0 || round == LATE_PURGE_CYCLE_ROUNDS || round + 1 == self.log_t {
            crate::mem::purge_retained_memory(self.log_t);
        }
        Ok(phase)
    }

    fn finish_address(&self, matrix: AddressMajorMatrix<F>, merged_eq: Vec<F>) -> Phase<F> {
        let (final_ra, final_val) = matrix.final_values(&self.val_init);
        Phase::Done {
            merged_eq,
            final_ra,
            final_val,
        }
    }

    fn cycle_round_message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let inc = &self.inc;
        let gamma = self.gamma;
        let (gruen, [q_0, q_infty]) = match &self.phase {
            Some(Phase::Round0 { columns, gruen }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    round0_quadratic_coefficients(
                        columns,
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        &self.inc,
                        self.gamma,
                    ),
                )
            }
            Some(Phase::Cycle { matrix, gruen }) => {
                let e_in = gruen.e_in_current();
                let e_out = gruen.e_out_current();
                let in_bits = e_in.len().trailing_zeros() as usize;
                let in_mask = e_in.len() - 1;
                (
                    gruen,
                    matrix.quadratic_coefficients(
                        |pair| e_out[pair >> in_bits] * e_in[pair & in_mask],
                        &self.inc,
                        self.gamma,
                    ),
                )
            }
            Some(Phase::DenseCycle { ra, val, gruen }) => {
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
                        let inc_0 = inc.value(2 * row);
                        let inc = [inc_0, inc.value(2 * row + 1) - inc_0];
                        for i in 0..2 {
                            acc[i] += e_in * ra[i] * val_slope_term(val[i], inc[i], gamma);
                        }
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
                    Some(Phase::Round0 { columns, .. }) => {
                        round0_q_at_one(columns, weight, &self.inc, self.gamma)
                    }
                    Some(Phase::Cycle { matrix, .. }) => {
                        matrix.q_at_one(weight, &self.inc, self.gamma)
                    }
                    Some(Phase::DenseCycle { ra, val, .. }) => (0..ra.values.len().div_ceil(2))
                        .fold(F::zero(), |sum, pair| {
                            let row = 2 * pair + 1;
                            sum + weight(pair)
                                * ra.value(row)
                                * val_slope_term(val.value(row), self.inc.value(row), self.gamma)
                        }),
                    _ => unreachable!("cycle phase was checked above"),
                }
            })
    }

    fn address_round_message(
        &self,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let (matrix, eq) = match &self.phase {
            Some(Phase::Address { matrix, merged_eq }) => (matrix, merged_eq),
            Some(Phase::AddressFirst { matrix, eq, .. }) => (matrix, eq),
            _ => return Err(Phase::error()),
        };
        let evals = matrix.address_round_evals(&self.val_init, &self.inc, eq, self.gamma);
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }
}

impl<F: JoltField> ProveRounds<F> for RamReadWriteKernel<F> {
    fn num_rounds(&self) -> usize {
        self.log_t + self.log_k
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.ingest(challenge, round - 1)?;
        }
        #[cfg(feature = "metal")]
        if let Some(Phase::Resident { cycle, gruen }) = &mut self.phase {
            let [q0, q_inf, q1] = cycle.message(gruen)?;
            return gruen
                .round()
                .ok_or(SumcheckError::InvalidEqRoundState { round })?
                .checked_cubic(q0, q_inf, previous_claim, round, || q1);
        }
        match &self.phase {
            #[cfg(feature = "metal")]
            Some(Phase::Resident { .. }) => unreachable!("resident message handled above"),
            Some(Phase::Round0 { .. } | Phase::Cycle { .. } | Phase::DenseCycle { .. }) => {
                self.cycle_round_message(round, previous_claim)
            }
            Some(Phase::Address { .. } | Phase::AddressFirst { .. }) => {
                self.address_round_message(previous_claim)
            }
            Some(Phase::Done { .. }) | None => Err(Phase::error()),
        }
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.ingest(bind, self.num_rounds() - 1)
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
            inc: self.inc.value(0),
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
        let id = JoltDerivedId::from(RamReadWritePublic::EqCycle);
        pin_derived_term_if_derived(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            merged_eq[0],
        )
    }
}

impl<F: JoltField> PrepareKernel<F, RamReadWriteChecking<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        Self::prepare_ram_with_increments(
            session,
            witness,
            inputs,
            |_, columns| map_indices(columns.value_prefix_len(), |cycle| columns.increment(cycle)),
            // Stage 4's value check walks these instead of the trace.
            |session, records| {
                if let Some(listed) = ListedIncrements::<F>::from_records(records) {
                    session.park(listed);
                }
            },
        )
    }
}

/// Fully validated native columns, consumed by either the CPU or Metal cycle owner.
pub(super) struct RamReadWriteSeed<F: JoltField> {
    pub(super) columns: RamAccessColumns,
    pub(super) val_init: Polynomial<F>,
    pub(super) gruen: GruenSplitEqPolynomial<F>,
    point: Vec<F>,
    pub(super) gamma: F,
    pub(super) log_t: usize,
    pub(super) log_k: usize,
    pub(super) order: ReadWriteOrder,
}
pub(super) enum RamReadWritePreparation<F: JoltField> {
    Ready(Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>),
    Native(Box<RamReadWriteSeed<F>>),
}
impl<F: JoltField> RamReadWriteSeed<F> {
    pub(super) fn into_cpu(self, increments: Vec<F>) -> RamReadWriteKernel<F> {
        let Self {
            columns,
            val_init,
            gruen,
            point,
            gamma,
            log_t,
            log_k,
            order,
        } = self;
        let inc = Increments::Dense(PrefixColumn {
            values: increments,
            tail: [F::zero(); 2],
        });
        let phase = match order {
            ReadWriteOrder::CycleFirst => Phase::Round0 { columns, gruen },
            ReadWriteOrder::AddressFirst => {
                let matrix = AddressMajorMatrix::from_columns(&columns);
                let eq = TensorEqTable::new(&point);
                let eq = map_indices(columns.addresses.prefix_len(), |row| eq.evaluate_index(row));
                Phase::AddressFirst { matrix, eq, gruen }
            }
        };
        RamReadWriteKernel {
            phase: Some(phase),
            inc,
            val_init,
            gamma,
            log_t,
            log_k,
        }
    }
}
impl OptimizedBackend {
    pub(super) fn prepare_ram_with_increments<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
        produce: impl FnOnce(&mut ProofSession, &RamAccessColumns) -> Vec<F>,
        retain_sparse: impl FnOnce(&mut ProofSession, &RamCycleRecords),
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        match Self::prepare_ram_source(session, witness, inputs, retain_sparse)? {
            RamReadWritePreparation::Ready(kernel) => Ok(kernel),
            RamReadWritePreparation::Native(seed) => {
                let increments = produce(session, &seed.columns);
                Ok(Box::new(seed.into_cpu(increments)))
            }
        }
    }

    pub(super) fn prepare_ram_source<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
        retain_sparse: impl FnOnce(&mut ProofSession, &RamCycleRecords),
    ) -> Result<RamReadWritePreparation<F>, KernelError<F>> {
        let relation = inputs.relation;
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

        if matches!(order, ReadWriteOrder::CycleFirst) {
            RamCycleRecords::prepare(session, witness, 1 << log_t)?;
        }
        let addresses = SharedRamAddresses::shared(session, witness, log_t)?;
        if let Some(records) = session.state::<Arc<RamCycleRecords>>().cloned() {
            records.validate(witness, 1 << log_t)?;
            let accesses = records.accesses().count();
            let increments = records.increments().count();
            // Bound sparse matrix binding (including worker-vector growth),
            // independent increments and their retained Metal carry, raw records,
            // and initial-memory construction. Existing dense tables are budgeted
            // separately by RamReadWriteBytes.
            let carry_metadata = records
                .chunks
                .len()
                .checked_mul(2 * size_of::<Vec<F>>() + size_of::<usize>());
            let peak =
                CycleMajorMatrix::<F>::bind_bytes(accesses)
                    .and_then(|bytes| bytes.checked_add(records.heap_bytes()))
                    .and_then(|bytes| {
                        bytes.checked_add(increments.checked_mul(
                            size_of::<(u32, F)>() + size_of::<u32>() + size_of::<F>(),
                        )?)
                    })
                    .and_then(|bytes| bytes.checked_add(carry_metadata?))
                    .and_then(|bytes| {
                        bytes.checked_add((1usize << log_k).checked_mul(size_of::<F>() + 1)?)
                    });
            let sparse_enough = accesses.saturating_add(increments)
                <= records
                    .addresses
                    .prefix_len()
                    .max(records.value_prefix)
                    .div_ceil(8)
                    .max(128);
            if matches!(order, ReadWriteOrder::CycleFirst)
                && sparse_enough
                && peak.is_some_and(|bytes| bytes <= 512 << 20)
            {
                let _span = tracing::info_span!(
                    "ram_sparse_read_write_prepare",
                    accesses,
                    increments,
                    peak_bytes = peak
                )
                .entered();
                super::ram_trace::validate_addresses(&addresses, 1 << log_k)?;
                let mut val_init = witness.oracle_table(JoltPolynomialId::Virtual(
                    JoltVirtualPolynomial::RamValFinal,
                ))?;
                if witness.shape(ram_inc().polynomial_id())?.rows() != 1usize << log_t
                    || val_init.len() != 1usize << log_k
                {
                    return Err(KernelError::InvariantViolation {
                        reason: "sparse RAM witness dimensions disagree",
                    });
                }
                let mut seen = vec![false; val_init.len()];
                let mut entries = Vec::with_capacity(accesses);
                for record in records.accesses() {
                    let address = record.address as usize;
                    if !seen[address] {
                        seen[address] = true;
                        val_init[address] = F::from_u64(record.pre);
                    }
                    entries.push(CycleMajorEntry {
                        row: record.cycle,
                        col: record.address,
                        prev_val: record.pre,
                        next_val: record.post,
                        val: F::from_u64(record.pre),
                        ra: F::one(),
                    });
                }
                let mut increment_values = Vec::with_capacity(increments);
                increment_values.extend(
                    records
                        .increments()
                        .map(|&(cycle, value)| (cycle, F::from_i128(value))),
                );
                let inc = Increments::Sparse(increment_values);
                retain_sparse(session, &records);
                RamCycleRecords::consumed(session, true);
                return Ok(RamReadWritePreparation::Ready(Box::new(
                    RamReadWriteKernel {
                        phase: Some(Phase::Cycle {
                            matrix: CycleMajorMatrix { entries },
                            gruen: GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh),
                        }),
                        inc,
                        val_init: Polynomial::new(val_init),
                        gamma: inputs.challenges.gamma,
                        log_t,
                        log_k,
                    },
                )));
            }
        }
        let columns = RamAccessColumns::collect_full(session, witness, log_t)?;
        super::ram_trace::validate_addresses(&columns.addresses, 1usize << log_k)?;

        let inc_rows = witness.shape(ram_inc().polynomial_id())?.rows();
        let val_final = witness.oracle_table(JoltPolynomialId::Virtual(
            JoltVirtualPolynomial::RamValFinal,
        ))?;
        if inc_rows != 1usize << log_t || val_final.len() != 1usize << log_k {
            return Err(KernelError::InvariantViolation {
                reason: "RAM read-write witness tables disagree with the relation geometry",
            });
        }
        let val_init = Polynomial::new(columns.reconstruct_val_init(val_final));

        let gruen = GruenSplitEqPolynomial::new(tau_low, BindingOrder::LowToHigh);
        RamCycleRecords::consumed(session, true);
        Ok(RamReadWritePreparation::Native(Box::new(
            RamReadWriteSeed {
                columns,
                val_init,
                gruen,
                point: tau_low.to_vec(),
                gamma: inputs.challenges.gamma,
                log_t,
                log_k,
                order,
            },
        )))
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
    /// `ReadWriteOrder` dispatch, with RAF's folded `ra` and unmap tables, or
    /// `None` past `usize::MAX`. A phase split `prepare` rejects fails with
    /// the same error.
    ///
    /// Both orders count the increment prefix (at most `prefix_cycles`
    /// entries), `val_init` (at least four slots), the split-eq tables
    /// ([`GruenSplitEqPolynomial::low_to_high_bytes`]) and RAF's two `K`-entry
    /// tables. Cycle-first also reserves the bounded raw-record scratch during
    /// preparation; the record owner retires after both stage-2 preparations.
    /// It adds one generation of access columns
    /// ([`ram_access_columns_bytes`]), queued for a background drop only after
    /// round 0 returns; its first bind adds the round-0 collect at its largest
    /// entry count (`round0_bind_bytes`), then one half-length copy of a RAF
    /// table. The increment prefix's first bind stays in its allocation. Address-first adds the eq prefix (at
    /// most `prefix_cycles` entries) and the matrix at its collected capacity
    /// (`AddressMajorMatrix::collected_bytes`), which `prepare` builds beside
    /// one generation of access columns before it drops the value columns;
    /// its first bind keeps the shared address column and holds the larger of
    /// the bind's collect (`AddressMajorMatrix::first_bind_bytes`, the old
    /// entries included) and its bound entries
    /// (`AddressMajorMatrix::bound_bytes`) beside one half-length copy of a
    /// `K`-entry table: `val_init`'s, or one of RAF's. RAF binds its tables
    /// one at a time after the read-write kernel under the optimized backend's
    /// sequential member scheduler. The cycle-table handoff of a two-address
    /// first bind fits in these bytes.
    ///
    /// Not counted: later binds, and the preparation transients other than
    /// the stored tables: the access columns' collection (the eager check
    /// reserves it separately), `val_init`'s `K` reconstruction flags,
    /// address-first's eq-table tensor factors, and RAF's fold staging and eq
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
                    prepared: prepared.checked_add(super::ram_trace::RAM_RECORD_CAP)?,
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

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use jolt_claims::protocols::jolt::geometry::ram::{ram_ra, ram_val};
    use jolt_field::{Fr, Ring};
    use jolt_poly::EqPolynomial;
    use jolt_verifier::stages::stage2::ram_read_write_checking::{
        RamReadWriteChallenges, RamReadWriteInputClaims,
    };

    use super::super::testing::{
        assert_parity, random_scalars, with_ram_fixture, with_ram_fixture_init, FixtureShape, RamOp,
    };
    use super::*;
    use crate::optimized::parity::ExceptionalEq;
    use crate::ReferenceBackend;

    fn dense_input_claim(
        witness: &dyn JoltWitnessPlane<Fr>,
        tau_low: &[Fr],
        gamma: Fr,
        ram_k: usize,
    ) -> Fr {
        let cycles = 1usize << tau_low.len();
        let eq = EqPolynomial::new(tau_low.to_vec()).evaluations();
        let ra: Vec<Fr> = witness.oracle_table(ram_ra().polynomial_id()).unwrap();
        let val: Vec<Fr> = witness.oracle_table(ram_val().polynomial_id()).unwrap();
        let inc: Vec<Fr> = witness.oracle_table(ram_inc().polynomial_id()).unwrap();
        let mut claim = Fr::from_u64(0);
        for k in 0..ram_k {
            for j in 0..cycles {
                let index = (k << tau_low.len()) | j;
                claim += eq[j] * ra[index] * (val[index] + gamma * (val[index] + inc[j]));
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
        run_parity_case(shape, init_words, ops, phase_splits, None);
    }

    fn run_parity_case(
        shape: FixtureShape,
        init_words: Vec<u64>,
        ops: Vec<RamOp>,
        phase_splits: &[(usize, usize)],
        exceptional: Option<ExceptionalEq>,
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
            };
            let points = RamReadWriteInputClaims::<Vec<Fr>>::default();
            let challenges = RamReadWriteChallenges { gamma };
            let input_claim = dense_input_claim(witness, &tau_low, gamma, shape.ram_k);
            for &(phase1, phase2) in phase_splits {
                let relation = RamReadWriteChecking::<Fr>::new(
                    ReadWriteDimensions::new(shape.log_t, shape.log_k(), phase1, phase2),
                    shape.log_k(),
                    tau_low.clone(),
                );

                let mut reference_session = ProofSession::default();
                let reference = PrepareKernel::<Fr, _>::prepare(
                    &ReferenceBackend,
                    &mut reference_session,
                    witness,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();
                let mut session = ProofSession::default();
                let optimized = PrepareKernel::<Fr, _>::prepare(
                    &OptimizedBackend,
                    &mut session,
                    witness,
                    ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                )
                .unwrap();

                assert_parity(
                    reference,
                    optimized,
                    input_claim,
                    &ProverInputs {
                        relation: &relation,
                        claims: &claims,
                        points: &points,
                        challenges: &challenges,
                    },
                    71,
                );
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
                RamOp::UnmappedWrite {
                    pre: u64::MAX,
                    post: 3,
                },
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

    #[test]
    fn matches_reference_without_ram_traffic() {
        run_parity(FixtureShape { log_t: 3, ram_k: 4 }, vec![RamOp::None; 3]);
    }

    #[test]
    fn matches_reference_at_single_round_phase_boundaries() {
        for (log_t, ram_k) in [(1, 2), (1, 4), (2, 2)] {
            run_parity(FixtureShape { log_t, ram_k }, vec![RamOp::None]);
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
            );
            let claims = RamReadWriteInputClaims {
                ram_read_value: Fr::from_u64(0),
                ram_write_value: Fr::from_u64(0),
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
}
