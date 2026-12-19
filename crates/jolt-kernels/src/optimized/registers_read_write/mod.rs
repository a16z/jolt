//! Optimized register read/write check (stage 4).
//!
//! Stores at most three sparse entries per cycle and combines reads as
//! `ra = γ·rs1_ra + γ²·rs2_ra`. Gruen factoring handles cycle rounds;
//! address rounds use three dense `K`-sized arrays.
//!
//! `SeedEntry` omits the round-0 field value. The first challenge is held
//! without materializing `T/2`; the second bind creates the `T/4` indexed SoA
//! layout. Coefficients stay as LUT indices until the `u16` domain saturates.
//!
//! Supports cycle-first and full address-first binding. The streaming
//! register family ([`StreamingRegistersReadWrite`]) runs the cycle-first
//! kernel over the witness's rows instead of collected entries
//! (`CycleSource`).

use crate::optimized::support::eq_round_error;
use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_claims::protocols::jolt::{JoltDerivedId, ReadWriteDimensions, RegistersReadWritePublic};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::registers_read_write_checking::{
    RegistersReadWriteChecking, RegistersReadWriteOutputClaims,
};
use jolt_witness::{JoltWitnessPlane, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::convert::Infallible;

use super::read_write::ReadWriteOrder;
use super::support::{pin_derived_term, GruenRoundMessage, RoundChallenges, RoundOrder};
use crate::{
    KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

pub(crate) mod address;
mod address_first;
use address::{OperandEq, RegisterAddressState};
#[cfg(all(feature = "metal", target_os = "macos"))]
mod packed;
mod rows;
pub(crate) mod sparse;
mod streaming;
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test support module")]
pub(crate) mod test_support;
#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use packed::{
    AlignedPackedRegisterRows, AlignedPackedRegisterRowsError, BoundRegisterCycleRoot,
    PACKED_REGISTER_ROWS_ALIGNMENT,
};
pub(crate) use rows::{RegisterCycleRow, SharedRdIndices};
pub use streaming::StreamingRegistersReadWrite;

use address_first::AddressFirstKernel;
use rows::{CollectRegisterEntries, StreamedRows};
use sparse::{CycleState, StreamedCycleState};

pub struct OptimizedRegistersReadWrite;

impl OptimizedRegistersReadWrite {
    /// Peak bytes of the kernel `prepare` builds for `dimensions` over the
    /// `prefix_cycles` cycles before the trace's constant suffix, or `None`
    /// past `usize::MAX`, under the same `ReadWriteOrder` dispatch, with the
    /// per-cycle `rd` indices it parks for stage 5: the cycle-first sparse
    /// state (`CycleState::peak_bytes`) beside the `rs1` and `rs2` index
    /// columns, or the address-first tables (`AddressFirstKernel::peak_bytes`);
    /// none for a phase split `prepare` rejects before allocating. The parked
    /// indices' truncated copy is less than the increments' copy in the
    /// cycle-first preparation and than the address-first handoff. Not
    /// counted: the Gruen split-eq tables, the operand eq tables the output
    /// claims build, the round challenges, and the collects without
    /// random-access rows, which keep every cycle, or without `parallel`, with
    /// their per-chunk extraction buffers.
    pub fn peak_bytes<F: JoltField>(
        dimensions: ReadWriteDimensions,
        prefix_cycles: usize,
    ) -> Option<usize> {
        let column = prefix_cycles.checked_mul(size_of::<Option<u8>>())?;
        match ReadWriteOrder::new::<F>(dimensions) {
            Ok(ReadWriteOrder::CycleFirst) => column
                .checked_mul(3)?
                .checked_add(CycleState::<F>::peak_bytes(prefix_cycles)?),
            Ok(ReadWriteOrder::AddressFirst) => {
                column.checked_add(AddressFirstKernel::<F>::peak_bytes(prefix_cycles)?)
            }
            Err(_) => Some(0),
        }
    }
}

impl<F: JoltField> PrepareKernel<F, RegistersReadWriteChecking<F>> for OptimizedRegistersReadWrite {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersReadWriteChecking<F>>>, KernelError<F>>
    {
        Self::prepare_kernel(Some(session), witness, inputs)
    }
}

impl OptimizedRegistersReadWrite {
    /// The default kernel for `inputs`. `rd_carry` is the session that
    /// receives the per-cycle `rd` indices the default stage-5 kernel
    /// reclaims ([`SharedRdIndices`]); `None` when stage 5 reads the rows
    /// itself.
    fn prepare_kernel<F: JoltField>(
        rd_carry: Option<&mut ProofSession>,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersReadWriteChecking<F>>>, KernelError<F>>
    {
        if read_write_order(&inputs)? == ReadWriteOrder::AddressFirst {
            return Ok(Box::new(AddressFirstKernel::prepare(
                rd_carry, witness, &inputs,
            )?));
        }
        let cycles = 1usize << inputs.relation.register_dimensions().log_t();

        // Sparse entry construction: one trace pass — the typed rows are
        // never materialized whole (80 bytes per cycle saved at the stage's
        // peak moment).
        let CollectRegisterEntries {
            entries,
            rs1_indices,
            rs2_indices,
            rd_indices,
            rd_inc,
        } = CollectRegisterEntries::collect(witness, cycles)?;
        let state = CycleState::new(entries, inputs.challenges.gamma, rd_inc);

        if let Some(session) = rd_carry {
            session.park(SharedRdIndices::new(rd_indices, cycles));
        }

        Ok(Box::new(ReadWriteKernel::<F>::new(
            CycleSource::Collected {
                state,
                rs1_indices,
                rs2_indices,
            },
            &inputs,
        )))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OptimizedRegistersReadWrite {
    /// The cycle-first kernel resumed at its first address round, for a
    /// device that ran the `log_t` cycle rounds over `cycle_challenges` and
    /// returned the bound register columns `roots` (sorted, unique) and the
    /// bound `rd` increment. `operand_rows` feeds the CPU walk of the `rs1`
    /// and `rs2` openings; without it the caller overwrites those two output
    /// claims.
    pub(crate) fn resume_after_cycle_phase<F: JoltField>(
        dimensions: ReadWriteDimensions,
        r_cycle: &[F],
        cycle_challenges: &[F],
        roots: Vec<BoundRegisterCycleRoot<F>>,
        increment: F,
        operand_rows: Option<&AlignedPackedRegisterRows>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersReadWriteChecking<F>>>, KernelError<F>>
    {
        let log_t = dimensions.log_t();
        let k = 1usize << dimensions.log_k();
        if r_cycle.len() != log_t
            || cycle_challenges.len() != log_t
            || operand_rows.is_some_and(|rows| rows.len() > 1usize << log_t)
        {
            return Err(KernelError::InvariantViolation {
                reason: "registers read-write cycle continuation has the wrong domain",
            });
        }
        if roots.iter().any(|root| root.column as usize >= k)
            || !roots.windows(2).all(|pair| pair[0].column < pair[1].column)
        {
            return Err(KernelError::InvariantViolation {
                reason: "registers read-write cycle roots are not sorted unique columns",
            });
        }
        let mut gruen = GruenSplitEqPolynomial::new(r_cycle, BindingOrder::LowToHigh);
        let mut rounds = RoundOrder::with_challenges(dimensions.read_write_rounds());
        for (round, &challenge) in cycle_challenges.iter().enumerate() {
            gruen
                .round_mut()
                .ok_or_else(|| eq_round_error(round))?
                .bind(challenge);
            rounds.push(challenge);
        }
        let mut address = RegisterAddressState {
            ra: vec![F::zero(); k],
            wa: vec![F::zero(); k],
            val: vec![F::zero(); k],
            eq_scalar: gruen.current_scalar(),
            inc_scalar: increment,
        };
        for root in roots {
            let column = root.column as usize;
            address.ra[column] = root.ra;
            address.wa[column] = root.wa;
            address.val[column] = root.value;
        }
        let (rs1_indices, rs2_indices) = operand_rows.map_or_else(
            || (Vec::new(), Vec::new()),
            AlignedPackedRegisterRows::extract_rs_indices,
        );
        Ok(Box::new(ReadWriteKernel::<F> {
            dimensions,
            cycle: CycleSource::Offloaded {
                rs1_indices,
                rs2_indices,
            },
            gruen,
            address,
            rounds,
        }))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn offloaded_cycle_round<F: JoltField>() -> SumcheckKernelError<F> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: "registers read-write cycle round requested after the device ran the cycle phase"
            .to_owned(),
    }
}

/// The binding order `inputs` select, once the checks every register
/// read/write kernel shares pass.
fn read_write_order<F: JoltField>(
    inputs: &ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
) -> Result<ReadWriteOrder, KernelError<F>> {
    let dimensions = inputs.relation.register_dimensions();
    let order = ReadWriteOrder::new::<F>(dimensions)?;
    if dimensions.log_t() == 0 {
        return Err(KernelError::Unsupported {
            reason: "optimized registers read-write checking requires at least one cycle round",
        });
    }
    if inputs.points.rd_write_value.len() != dimensions.log_t() {
        return Err(KernelError::InvariantViolation {
            reason: "registers read-write input point has the wrong variable count",
        });
    }
    if dimensions.log_k() != REGISTER_ADDRESS_BITS {
        return Err(KernelError::InvariantViolation {
            reason: "register read/write dimensions do not match the witness domain",
        });
    }
    Ok(order)
}

/// One register's entry in a handed-over row, which
/// `CycleState::from_groups` turns into a sparse entry. `before` and `after`
/// are the register's integer value entering and leaving the row's window of
/// cycles; the sparse bind and round sums take an absent neighbour's value
/// from them. `value`, `rs1`, `rs2` and `wa` are the bound register value,
/// `rs1` and `rs2` read selectors and `rd` write selector.
#[doc(hidden)]
pub struct BoundRegister<F> {
    pub before: u64,
    pub after: u64,
    pub value: F,
    pub rs1: F,
    pub rs2: F,
    pub wa: F,
}

/// One bound cycle row of [`RegisterScan::Groups`].
#[doc(hidden)]
pub struct RegisterGroup<F> {
    /// The bound `rd` increment.
    pub inc: F,
    /// One entry per register, indexed by register number: `Some` for every
    /// register that a cycle of the row's window reads or writes. A `None`
    /// register keeps one value across the window, which the kernel reads as
    /// the `before` or `after` of the other row of its pair, and contributes
    /// nothing when absent from both.
    pub registers: Vec<Option<BoundRegister<F>>>,
}

#[doc(hidden)]
pub enum RegisterScan<F> {
    Endpoints([F; 2], Option<F>),
    /// The kernel checks only the shape, `2·pairs` rows of
    /// `2^REGISTER_ADDRESS_BITS` entries; a row that breaks the contract on
    /// [`RegisterGroup`] and [`BoundRegister`] corrupts the remaining rounds.
    Groups(Vec<RegisterGroup<F>>),
}

/// A device scan validates register numbers when producing the destination
/// column. Only the eager host value kernel needs a copy of that column.
#[doc(hidden)]
pub trait RegisterDestinations<F: JoltField>: Send + MaybeAllocative + 'static {
    fn download(self: Box<Self>, cycles: usize) -> Result<Vec<Option<u8>>, KernelError<F>>;
}

#[doc(hidden)]
pub trait RegisterScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// Bind the last challenge and return q(0), its leading coefficient
    /// and, exactly when `need_one` is set, q(1), or hand over every
    /// remaining row in cycle order. The split eq that
    /// `OptimizedRegistersReadWrite::with_scanner` passed to `prepare` is
    /// bound by exactly `challenges`, so a scanner may plan every round's eq
    /// tables there.
    fn scan(
        &self,
        challenges: &[F],
        pairs: usize,
        need_one: bool,
    ) -> Result<RegisterScan<F>, SumcheckKernelError<F>>;
}

impl<F: JoltField> RegisterScanner<F> for Infallible {
    fn scan(&self, _: &[F], _: usize, _: bool) -> Result<RegisterScan<F>, SumcheckKernelError<F>> {
        match *self {}
    }
}

impl OptimizedRegistersReadWrite {
    #[doc(hidden)]
    pub fn supports_scan<F: JoltField>(
        inputs: &ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
    ) -> bool {
        matches!(read_write_order(inputs), Ok(ReadWriteOrder::CycleFirst))
    }

    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: RegisterScanner<F>>(
        session: &mut ProofSession,
        inputs: ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
        prepare: impl FnOnce(
            &mut ProofSession,
            &GruenSplitEqPolynomial<F>,
        ) -> Result<(S, Box<dyn RegisterDestinations<F>>), KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersReadWriteChecking<F>>>, KernelError<F>>
    {
        if read_write_order(&inputs)? != ReadWriteOrder::CycleFirst {
            return Err(KernelError::Unsupported {
                reason: "register scanner requires cycle-first binding",
            });
        }
        let gruen =
            GruenSplitEqPolynomial::new(&inputs.points.rd_write_value, BindingOrder::LowToHigh);
        let (scanner, rd) = prepare(session, &gruen)?;
        session.park(rd);
        let cycle = CycleSource::Scanner {
            scanner,
            gamma: inputs.challenges.gamma,
        };
        Ok(Box::new(ReadWriteKernel::with_eq(cycle, &inputs, gruen)))
    }
}

/// The cycle rounds' state beside what the operand openings read.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum CycleSource<F: JoltField, S> {
    Scanner {
        scanner: S,
        gamma: F,
    },
    Gathered {
        state: CycleState<F>,
        operands: Vec<[F; 2]>,
        log_rows: usize,
    },
    /// The trace's sparse entries, collected with its `rs1` and `rs2` index
    /// columns.
    Collected {
        state: CycleState<F>,
        rs1_indices: Vec<Option<u8>>,
        rs2_indices: Vec<Option<u8>>,
    },
    /// Passes over the witness's resident rows until a level is filled.
    Streamed {
        state: StreamedCycleState<F>,
        rows: StreamedRows,
    },
    /// The cycle rounds ran on a device, which handed back the dense address
    /// state. The index columns are empty when the device also evaluates the
    /// operand openings.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Offloaded {
        rs1_indices: Vec<Option<u8>>,
        rs2_indices: Vec<Option<u8>>,
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ReadWriteKernel<F: JoltField, S = Infallible> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    dimensions: ReadWriteDimensions,
    cycle: CycleSource<F, S>,
    gruen: GruenSplitEqPolynomial<F>,
    address: RegisterAddressState<F>,
    rounds: RoundOrder<RoundChallenges<F>>,
}

impl<F: JoltField, S: RegisterScanner<F>> ReadWriteKernel<F, S> {
    /// The cycle-first kernel over `cycle`, for inputs that passed
    /// [`read_write_order`].
    fn new(
        cycle: CycleSource<F, S>,
        inputs: &ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
    ) -> Self {
        Self::with_eq(
            cycle,
            inputs,
            GruenSplitEqPolynomial::new(&inputs.points.rd_write_value, BindingOrder::LowToHigh),
        )
    }

    fn with_eq(
        cycle: CycleSource<F, S>,
        inputs: &ProverInputs<'_, F, RegistersReadWriteChecking<F>>,
        gruen: GruenSplitEqPolynomial<F>,
    ) -> Self {
        let dimensions = inputs.relation.register_dimensions();
        Self {
            dimensions,
            cycle,
            gruen,
            address: RegisterAddressState::default(),
            rounds: RoundOrder::with_challenges(dimensions.read_write_rounds()),
        }
    }

    fn cycle_round_message(
        &mut self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let e_in = self.gruen.e_in_current();
        let e_out = self.gruen.e_out_current();
        let r = self.rounds.progress().as_slice();
        if let CycleSource::Scanner { scanner, gamma } = &self.cycle {
            let pairs = e_in.len() * e_out.len();
            let eq = self.gruen.round().ok_or_else(|| eq_round_error(round))?;
            let need_one = eq.linear_evals().1.is_zero();
            match scanner.scan(r, pairs, need_one)? {
                RegisterScan::Endpoints([zero, leading], one) => {
                    return eq.checked_scanned_cubic(
                        zero,
                        leading,
                        one,
                        previous_claim,
                        round,
                        "register scanner must return q(1) exactly for a singular hint",
                    );
                }
                RegisterScan::Groups(groups) => {
                    if groups.len() != pairs * 2
                        || groups
                            .iter()
                            .any(|g| g.registers.len() != 1 << REGISTER_ADDRESS_BITS)
                    {
                        return Err(SumcheckKernelError::InvariantViolation {
                            reason: "register handoff shape mismatch",
                        });
                    }
                    let (state, operands) = CycleState::from_groups(groups, *gamma);
                    self.cycle = CycleSource::Gathered {
                        state,
                        operands,
                        log_rows: self.gruen.remaining_rounds(),
                    };
                }
            }
        }
        let quadratic = match &mut self.cycle {
            CycleSource::Scanner { .. } => return Err(eq_round_error(round).into()),
            CycleSource::Gathered { state, .. } | CycleSource::Collected { state, .. } => {
                state.quadratic(e_in, e_out)
            }
            CycleSource::Streamed { state, rows } => state.quadratic(rows, e_in, e_out, r)?,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            CycleSource::Offloaded { .. } => return Err(offloaded_cycle_round()),
        };
        // A failed streamed `q(1)` pass is held and returned, so its
        // placeholder zero never reaches a round message.
        let mut failure = None;
        let message =
            self.gruen
                .round()
                .ok_or_else(|| eq_round_error(round))?
                .checked_cubic(
                    quadratic[0],
                    quadratic[1],
                    previous_claim,
                    round,
                    || match &self.cycle {
                        CycleSource::Scanner { .. } => {
                            unreachable!("scanner returned endpoints or handed over state")
                        }
                        CycleSource::Gathered { state, .. }
                        | CycleSource::Collected { state, .. } => state.q_at_one(e_in, e_out),
                        CycleSource::Streamed { state, rows } => state
                            .q_at_one(rows, e_in, e_out, r)
                            .unwrap_or_else(|error| {
                                failure = Some(error.into());
                                F::zero()
                            }),
                        #[cfg(all(feature = "metal", target_os = "macos"))]
                        CycleSource::Offloaded { .. } => {
                            failure = Some(offloaded_cycle_round());
                            F::zero()
                        }
                    },
                );
        match failure {
            Some(error) => Err(error),
            None => Ok(message?),
        }
    }

    fn bind(&mut self, r: F) -> Result<(), SumcheckKernelError<F>> {
        let round = self.rounds.progress().bound();
        let mut layout_transitioned = false;
        if round < self.dimensions.log_t() {
            self.gruen
                .round_mut()
                .ok_or_else(|| eq_round_error(round))?
                .bind(r);
            layout_transitioned = match &mut self.cycle {
                CycleSource::Scanner { .. } => false,
                CycleSource::Gathered { state, .. } | CycleSource::Collected { state, .. } => {
                    state.bind(r)
                }
                CycleSource::Streamed { state, .. } => state.bind(r),
                #[cfg(all(feature = "metal", target_os = "macos"))]
                CycleSource::Offloaded { .. } => return Err(offloaded_cycle_round()),
            };
        } else {
            self.address.bind(r);
        }
        self.rounds.push(r);

        if self.rounds.progress().bound() == self.dimensions.log_t() {
            let k = 1usize << self.dimensions.log_k();
            // Replacing the state frees the entry allocation here rather
            // than at kernel drop.
            (
                self.address.ra,
                self.address.wa,
                self.address.val,
                self.address.inc_scalar,
            ) = match &mut self.cycle {
                CycleSource::Scanner { .. } => return Err(eq_round_error(round).into()),
                CycleSource::Gathered { state, .. } | CycleSource::Collected { state, .. } => {
                    state.take_dense(k)
                }
                CycleSource::Streamed { state, .. } => state.take_dense(k)?,
                #[cfg(all(feature = "metal", target_os = "macos"))]
                CycleSource::Offloaded { .. } => return Err(offloaded_cycle_round()),
            };
            self.address.eq_scalar = self.gruen.current_scalar();
        }

        if layout_transitioned {
            crate::mem::purge_retained_memory(self.dimensions.log_t());
        }
        Ok(())
    }

    /// `Σ_j [index_j hot] · eq(r_address, index_j) · eq(r_cycle, j)` for the
    /// two read operands in one walk — the direct MLE of a one-hot `(K × T)`
    /// grid at the bound point.
    ///
    /// Ports legacy `compute_rs2_ra_claim`: a 2-way split over the joint
    /// `(cycle ‖ address)` index keeps both eq tables at ~√(K·T). Big-endian
    /// joint point `[r_cycle ‖ r_address]`, joint index `(j << addr_bits) | k`.
    /// A streamed source reads the operands from its rows instead of index
    /// columns ([`streaming::operand_claims`]).
    fn one_hot_operand_claims(
        &self,
        r_address: &[F],
        r_cycle: &[F],
    ) -> Result<(F, F), WitnessError> {
        let (rs1_indices, rs2_indices) = match &self.cycle {
            CycleSource::Collected {
                rs1_indices,
                rs2_indices,
                ..
            } => (rs1_indices, rs2_indices),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            CycleSource::Offloaded {
                rs1_indices,
                rs2_indices,
            } => (rs1_indices, rs2_indices),
            CycleSource::Streamed { rows, .. } => {
                return streaming::operand_claims(rows, r_address, r_cycle);
            }
            CycleSource::Scanner { .. } => {
                unreachable!("the address rounds require gathered registers")
            }
            CycleSource::Gathered {
                operands, log_rows, ..
            } => {
                let address = EqPolynomial::<F>::evals(r_address, None);
                let cycles = EqPolynomial::<F>::evals(&r_cycle[..*log_rows], None);
                let mut x = F::zero();
                let mut y = F::zero();
                for (row, weight) in operands.chunks_exact(address.len()).zip(cycles) {
                    for (&[a, b], &w) in row.iter().zip(&address) {
                        let factor = w * weight;
                        x += factor * a;
                        y += factor * b;
                    }
                }
                return Ok((x, y));
            }
        };
        let eq = OperandEq::new(r_address, r_cycle);
        let cycle_bits_in_lo = eq.cycle_bits_in_lo;
        let cycles_per_block = 1usize << cycle_bits_in_lo;
        let e_hi = &eq.hi;
        let e_lo = &eq.lo;

        let block_contribution = |idx_hi: usize| -> [F; 2] {
            let block_start = idx_hi << cycle_bits_in_lo;
            let block_end = core::cmp::min(block_start + cycles_per_block, rs1_indices.len());
            if block_start >= rs1_indices.len() {
                return [F::zero(); 2];
            }
            let mut sums = [F::Accumulator::default(), F::Accumulator::default()];
            for j in block_start..block_end {
                if let Some(rs1) = rs1_indices[j] {
                    sums[0].add(e_lo[eq.low_index(j, rs1)]);
                }
                if let Some(rs2) = rs2_indices[j] {
                    sums[1].add(e_lo[eq.low_index(j, rs2)]);
                }
            }
            let e_hi_eval = e_hi[idx_hi];
            [e_hi_eval * sums[0].reduce(), e_hi_eval * sums[1].reduce()]
        };

        #[cfg(feature = "parallel")]
        let claims = (0..e_hi.len())
            .into_par_iter()
            .map(block_contribution)
            .reduce(|| [F::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        #[cfg(not(feature = "parallel"))]
        let claims = (0..e_hi.len())
            .map(block_contribution)
            .fold([F::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]]);

        Ok((claims[0], claims[1]))
    }
}

impl<F: JoltField, S: RegisterScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ReadWriteKernel<F, S>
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
        let message = if self.rounds.progress().bound() < self.dimensions.log_t() {
            self.cycle_round_message(round, previous_claim)?
        } else {
            self.address.round_message(round, previous_claim)?
        };
        self.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        self.bind(bind)
    }
}

impl<F: JoltField, S: RegisterScanner<F>> SumcheckKernel<F> for ReadWriteKernel<F, S> {
    type Relation = RegistersReadWriteChecking<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersReadWriteOutputClaims<F>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let point = self
            .dimensions
            .read_write_opening_point(self.rounds.progress().as_slice())
            .map_err(|_| SumcheckKernelError::InvariantViolation {
                reason: "invalid register read/write opening point",
            })?;
        let (rs1_ra, rs2_ra) = self
            .one_hot_operand_claims(&point.r_address, &point.r_cycle)
            .map_err(|_| SumcheckKernelError::InvariantViolation {
                reason: "register read/write operand walk re-extraction failed after the rounds",
            })?;
        Ok(RegistersReadWriteOutputClaims {
            registers_val: self.address.val[0],
            rs1_ra,
            rs2_ra,
            rd_wa: self.address.wa[0],
            rd_inc: self.address.inc_scalar,
        })
    }

    /// Pin the internally tracked eq factor to the verifier's scalar path:
    /// the fully bound Gruen scalar must equal `derive_output_term(EqCycle)`.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        pin_derived_term(
            relation,
            JoltDerivedId::from(RegistersReadWritePublic::EqCycle),
            input_points,
            output_points,
            challenges,
            self.address.eq_scalar,
        )
    }
}
