use std::sync::{Arc, OnceLock};
use std::thread::Builder;

use super::instruction_ra_virtualization::InstructionRaVirtualizationMetalConfig;
use super::instruction_read_raf::{EarlyInstructionReadRaf, InstructionReadRafMetalConfig};
use super::registers_read_write::{EarlyRegisterRows, RegistersReadWriteMetalConfig};
use super::solinas::{
    instruction_input_dense_bytes, instruction_input_weight_capacities, InstructionInputRows,
    InstructionInputSequence, InstructionInputSequenceConfig, InstructionInputSequenceStorage,
    MetalError, SolinasMetal, SpareFieldBuffers, TracePlane,
};
use super::spartan_outer::metal_error;
use super::MetalBackend;
use crate::optimized::instruction_input::{
    OptimizedInstructionInput, OptimizedInstructionInputKernel,
};
use crate::optimized::support::{eq_round_error, GruenRoundMessage};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_akita::AkitaField;
use jolt_field::Zero as _;
use jolt_openings::CommitmentScheme;
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_riscv::{InstructionFlags, TraceRowDeviceLayout};
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage3::outputs::InstructionInput;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionInputMetalConfig {
    /// Traces shorter than this stay on the optimized CPU kernel.
    pub trace_cutoff_elements: usize,
    /// Dense table length at or below which the CPU kernel takes over.
    pub cutoff_elements: usize,
    pub dispatch: InstructionInputSequenceConfig,
}

impl Default for InstructionInputMetalConfig {
    fn default() -> Self {
        Self {
            trace_cutoff_elements: 1 << 20,
            cutoff_elements: 1 << 13,
            dispatch: InstructionInputSequenceConfig::default(),
        }
    }
}

type KernelBox = Box<dyn SumcheckKernel<AkitaField, Relation = InstructionInput<AkitaField>>>;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct LaterStagesStarted;

/// Keeps the weak no-copy `TracePlane` cache entry live until instruction-input preparation.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct TouchedTracePlane {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    _plane: Arc<OnceLock<TracePlane>>,
}

pub(super) fn start_trace_plane_touch(
    context: &Arc<SolinasMetal>,
    config: InstructionInputMetalConfig,
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<AkitaField>,
) {
    if session.state::<TouchedTracePlane>().is_some() {
        return;
    }
    let on_device = |access: &RandomAccessRows| access.cycles() >= config.trace_cutoff_elements;
    if let Some(access) = witness.random_access().filter(on_device) {
        let context = Arc::clone(context);
        let trace = Arc::clone(access.trace());
        let touched = Arc::new(OnceLock::new());
        session.park(TouchedTracePlane {
            _plane: Arc::clone(&touched),
        });
        crate::mem::track_background_thread(
            Builder::new()
                .name("trace-plane-touch".to_owned())
                .spawn(move || {
                    let _span =
                        tracing::info_span!("MetalInstructionInput::touch_trace_plane").entered();
                    if let Ok(plane) = context.trace_plane(&trace) {
                        let _ = touched.set(plane.clone());
                        if let Err(error) = context
                            .touch_pages_prefix_private(plane.buffer(), plane.logical_bytes())
                        {
                            tracing::warn!(%error, "trace plane residency pass failed");
                        }
                    }
                }),
        );
    }
}

#[derive(Clone)]
pub(super) struct LaterStagesHeadStart {
    context: Arc<SolinasMetal>,
    instruction_input: InstructionInputMetalConfig,
    registers_read_write: RegistersReadWriteMetalConfig,
}

impl LaterStagesHeadStart {
    pub(super) fn new(metal: &MetalBackend) -> Self {
        Self {
            context: Arc::clone(&metal.context),
            instruction_input: metal.config.instruction_input,
            registers_read_write: metal.config.registers_read_write,
        }
    }

    #[cfg(test)]
    pub(super) fn for_context(context: &Arc<SolinasMetal>) -> Self {
        Self {
            context: Arc::clone(context),
            instruction_input: InstructionInputMetalConfig::default(),
            registers_read_write: RegistersReadWriteMetalConfig::default(),
        }
    }

    pub(super) fn start(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
    ) {
        if session.state::<LaterStagesStarted>().is_some() {
            return;
        }
        session.park(LaterStagesStarted);
        super::ram_read_write::wake_early_prefix(session);
        start_trace_plane_touch(&self.context, self.instruction_input, session, witness);
        EarlyRegisterRows::start(session, witness, self.registers_read_write, &self.context);
    }
}

struct MetalInstructionInput {
    context: Arc<SolinasMetal>,
    config: InstructionInputMetalConfig,
    read_raf: InstructionReadRafMetalConfig,
    instruction_ra: InstructionRaVirtualizationMetalConfig,
    registers_read_write: RegistersReadWriteMetalConfig,
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.instruction_input = Box::new(MetalInstructionInput {
        context: Arc::clone(&metal.context),
        config: metal.config.instruction_input,
        read_raf: metal.config.instruction_read_raf,
        instruction_ra: metal.config.instruction_ra_virtualization,
        registers_read_write: metal.config.registers_read_write,
    });
}

impl MetalInstructionInput {
    fn admits(&self, cycles: usize) -> bool {
        cycles >= self.config.trace_cutoff_elements
            && cycles > self.config.cutoff_elements
            && self.config.cutoff_elements >= 2
            && cycles >= 8
    }

    fn storage(&self, cycles: usize) -> Result<InstructionInputSequenceStorage, MetalError> {
        let (e_in, e_out) = instruction_input_weight_capacities(cycles)?;
        self.context.prepare_instruction_input_sequence_storage(
            cycles,
            e_in,
            e_out,
            self.config.dispatch,
        )
    }

    fn spare_storage(
        &self,
        session: &mut ProofSession,
        cycles: usize,
    ) -> Result<Option<InstructionInputSequenceStorage>, KernelError<AkitaField>> {
        let Some(mut spares) = session.take::<SpareFieldBuffers>() else {
            return Ok(None);
        };
        let [bytes_a, bytes_b] = instruction_input_dense_bytes(cycles);
        let Some(dense_a) = spares.take_fitting(bytes_a) else {
            return Ok(None);
        };
        let dense_b = spares.take_fitting(bytes_b);
        let prepared = instruction_input_weight_capacities(cycles).and_then(|(e_in, e_out)| {
            self.context.prepare_instruction_input_sequence_storage_on(
                cycles,
                e_in,
                e_out,
                self.config.dispatch,
                [Some(dense_a), dense_b],
            )
        });
        match prepared {
            Ok(storage) => Ok(Some(storage)),
            Err(error) if error.is_capacity_error() => Ok(None),
            Err(error) => Err(KernelError::SumcheckKernel(metal_error(&error))),
        }
    }
}

/// The relation's flags in table order, as bits of the trace row.
const FLAGS: [InstructionFlags; 5] = [
    InstructionFlags::LeftOperandIsRs1Value,
    InstructionFlags::LeftOperandIsPC,
    InstructionFlags::RightOperandIsRs2Value,
    InstructionFlags::RightOperandIsImm,
    InstructionFlags::RightOperandIsRdWriteValue,
];

impl MetalInstructionInput {
    fn sequence(
        &self,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        cycles: usize,
        prefaulted: Option<InstructionInputSequenceStorage>,
    ) -> Result<Option<InstructionInputSequence>, KernelError<AkitaField>> {
        let Some(access) = witness
            .random_access()
            .filter(|access| access.cycles() == cycles)
        else {
            return Ok(None);
        };
        let mut flag_bits = [0; 5];
        for (bit, flag) in flag_bits.iter_mut().zip(FLAGS) {
            *bit = TraceRowDeviceLayout::instruction_flag_bit(flag).ok_or(
                KernelError::InvariantViolation {
                    reason: "an instruction-input flag has no trace-row bit",
                },
            )?;
        }
        let prepared = self
            .context
            .trace_plane(access.trace())
            .and_then(|plane| InstructionInputRows::from_trace_plane(&plane, cycles, flag_bits))
            .and_then(|resident| {
                let (e_in, e_out) = instruction_input_weight_capacities(cycles)?;
                let storage = match prefaulted.filter(|storage| {
                    storage.matches(&self.context, cycles, e_in, e_out, self.config.dispatch)
                }) {
                    Some(storage) => storage,
                    None => self.storage(cycles)?,
                };
                storage.attach(resident)
            });
        match prepared {
            Ok(sequence) => Ok(Some(sequence)),
            Err(error) if error.is_capacity_error() || matches!(error, MetalError::EmptyInput) => {
                Ok(None)
            }
            Err(error) => Err(KernelError::SumcheckKernel(metal_error(&error))),
        }
    }
}

impl PrepareKernel<AkitaField, InstructionInput<AkitaField>> for MetalInstructionInput {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, InstructionInput<AkitaField>>,
    ) -> Result<KernelBox, KernelError<AkitaField>> {
        EarlyInstructionReadRaf::start(
            session,
            witness,
            &self.context,
            self.read_raf,
            self.instruction_ra,
        );
        if !EarlyRegisterRows::started(session) {
            EarlyRegisterRows::start(session, witness, self.registers_read_write, &self.context);
        }
        let r_product = inputs.relation.product_remainder_opening_point();
        let cycles = 1usize << r_product.len();
        let touched_plane = session.take::<TouchedTracePlane>();
        if self.admits(cycles) && !r_product.iter().any(AkitaField::is_zero) {
            let prefaulted = self.spare_storage(session, cycles)?;
            let _span = tracing::info_span!("MetalInstructionInput::prepare", cycles).entered();
            let kernel = self.kernel(witness, r_product, inputs.challenges.gamma, prefaulted)?;
            drop(touched_plane);
            if let Some(kernel) = kernel {
                return Ok(Box::new(kernel));
            }
        }
        OptimizedInstructionInput.prepare(session, witness, inputs)
    }
}

impl MetalInstructionInput {
    // A zero `r_product` coordinate makes the equality factor at 1 vanish, ruling out quadratic-only recovery.
    fn kernel(
        &self,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        r_product: &[AkitaField],
        gamma: AkitaField,
        prefaulted: Option<InstructionInputSequenceStorage>,
    ) -> Result<Option<MetalInstructionInputKernel>, KernelError<AkitaField>> {
        if r_product.iter().any(AkitaField::is_zero) {
            return Ok(None);
        }
        let Some(sequence) = self.sequence(witness, 1usize << r_product.len(), prefaulted)? else {
            return Ok(None);
        };
        Ok(Some(MetalInstructionInputKernel {
            sequence: Some(sequence),
            cpu: None,
            gruen: Some(GruenSplitEqPolynomial::new(
                r_product,
                BindingOrder::LowToHigh,
            )),
            num_rounds: r_product.len(),
            bound_rounds: 0,
            gamma,
            cutoff_elements: self.config.cutoff_elements,
            uploaded_e_out_len: None,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalInstructionInputKernel {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    sequence: Option<InstructionInputSequence>,
    cpu: Option<OptimizedInstructionInputKernel<AkitaField>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gruen: Option<GruenSplitEqPolynomial<AkitaField>>,
    num_rounds: usize,
    bound_rounds: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma: AkitaField,
    cutoff_elements: usize,
    uploaded_e_out_len: Option<usize>,
}

impl MetalInstructionInputKernel {
    fn on_device(&self) -> bool {
        self.sequence.as_ref().is_some_and(|sequence| {
            !sequence.is_dense() || sequence.current_elements() > self.cutoff_elements
        })
    }

    fn cpu_tail(
        &mut self,
    ) -> Result<&mut OptimizedInstructionInputKernel<AkitaField>, SumcheckKernelError<AkitaField>>
    {
        if let Some(sequence) = self.sequence.take() {
            let (prefix_len, tables) = sequence
                .read_current_tables_prefix()
                .map_err(|error| metal_error(&error))?;
            if sequence.has_leased_dense() {
                // Return leased dense buffers synchronously to `outer_workspace` for stage 4.
                drop(sequence);
            } else {
                crate::mem::drop_in_background_thread(sequence);
            }
            let gruen = self
                .gruen
                .take()
                .ok_or_else(|| metal_error(&"instruction input lost its split-eq state"))?;
            self.cpu = Some(
                OptimizedInstructionInputKernel::resume_dense_prefix(
                    gruen,
                    self.gamma,
                    self.num_rounds,
                    self.bound_rounds,
                    prefix_len,
                    tables,
                )
                .map_err(|error| metal_error(&error))?,
            );
        }
        self.cpu
            .as_mut()
            .ok_or_else(|| metal_error(&"instruction input lost its CPU tail"))
    }
}

impl ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for MetalInstructionInputKernel {
    fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        if self.on_device() {
            RoundExecutionDomain::Accelerator
        } else {
            RoundExecutionDomain::Host
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        if !self.on_device() {
            return self.cpu_tail()?.prove_round(bind, round, previous_claim);
        }
        let gruen = self
            .gruen
            .as_mut()
            .ok_or_else(|| metal_error(&"instruction input lost its split-eq state"))?;
        if let Some(challenge) = bind {
            gruen
                .round_mut()
                .ok_or_else(|| eq_round_error(round))?
                .bind(challenge);
            self.bound_rounds += 1;
        }
        let (e_in, e_out) = (gruen.e_in_current(), gruen.e_out_current());
        let e_out_len = e_out.len();
        let e_out_unchanged = self.uploaded_e_out_len == Some(e_out_len);
        let sequence = self
            .sequence
            .as_mut()
            .ok_or_else(|| metal_error(&"instruction input device sequence disappeared"))?;
        let [q_zero, q_leading] = match bind {
            Some(challenge) => sequence.bind_and_message_quadratic(
                challenge,
                self.gamma,
                e_in,
                e_out,
                e_out_unchanged,
            ),
            None => sequence.message_quadratic(self.gamma, e_in, e_out, e_out_unchanged),
        }
        .map_err(|error| metal_error(&error))?;
        let poly = gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_cubic_non_vanishing(
                q_zero,
                q_leading,
                previous_claim,
                round,
                "instruction input",
            )?;
        self.uploaded_e_out_len = Some(e_out_len);
        // Read back the CPU tail on the accelerator lane to overlap the host's midpoint trace fold.
        if !self.on_device() {
            let _ = self.cpu_tail()?;
        }
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu_tail()?.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalInstructionInputKernel {
    type Relation = InstructionInput<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<AkitaField, Self::Relation>, SumcheckKernelError<AkitaField>>
    {
        self.cpu
            .as_mut()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "instruction input output requested before the CPU tail",
            })?
            .output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "instruction input validation requested before the CPU tail",
            })?
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }

    fn park_residue(self: Box<Self>, _session: &mut ProofSession) {
        crate::mem::drop_in_background_thread(self);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::collections::BTreeMap;

    use jolt_claims::protocols::jolt::geometry::instruction::{
        imm, left_operand_is_pc, left_operand_is_rs1, rd_write_value, right_operand_is_imm,
        right_operand_is_rd_write_value, right_operand_is_rs2, rs1_value, rs2_value, unexpanded_pc,
    };
    use jolt_claims::protocols::jolt::relations::instruction::{
        InstructionInputChallenges, InstructionInputInputClaims,
    };
    use jolt_claims::protocols::jolt::{InstructionInputPublic, JoltDerivedId, TraceDimensions};
    use jolt_field::Ring as _;
    use jolt_poly::Polynomial;
    use jolt_witness::JoltWitnessOracle;

    use super::*;
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};
    use crate::optimized::parity::run_lockstep;
    use crate::reference::views::eq_table;
    use crate::NaiveSumcheckProver;

    fn check_against_reference_with_points(
        log_t: usize,
        physical: usize,
        cutoff_elements: usize,
        r_product: &[AkitaField],
        round_challenges: &[AkitaField],
    ) {
        with_trace_backend(log_t, 4, mixed_rows(physical), |witness, _| {
            let ids = [
                left_operand_is_rs1(),
                rs1_value(),
                left_operand_is_pc(),
                unexpanded_pc(),
                right_operand_is_rs2(),
                rs2_value(),
                right_operand_is_imm(),
                imm(),
                right_operand_is_rd_write_value(),
                rd_write_value(),
            ];
            let tables: Vec<Vec<AkitaField>> = ids
                .iter()
                .map(|id| {
                    JoltWitnessOracle::<AkitaField>::oracle_table(witness, id.polynomial_id())
                        .unwrap()
                })
                .collect();
            if physical >= 8 {
                for pair in [0, 3, 4] {
                    assert!(
                        tables[2 * pair].iter().any(|f| !f.is_zero())
                            && tables[2 * pair + 1].iter().any(|v| !v.is_zero()),
                        "fixture must exercise operand pair {pair}"
                    );
                }
            }
            let gamma = AkitaField::from_u64(0xDADA_CAFE);
            let relation = InstructionInput::new(TraceDimensions::new(log_t), r_product.to_vec());
            let opening_tables: BTreeMap<_, _> = ids
                .into_iter()
                .zip(&tables)
                .map(|(id, values)| (id, Polynomial::new(values.clone())))
                .collect();
            let eq = eq_table(r_product);
            let derived_tables = BTreeMap::from([(
                JoltDerivedId::from(InstructionInputPublic::EqProduct),
                Polynomial::new(eq.clone()),
            )]);
            let claims = InstructionInputInputClaims {
                right_instruction_input: AkitaField::zero(),
                left_instruction_input: AkitaField::zero(),
            };
            let points = InstructionInputInputClaims {
                right_instruction_input: Vec::new(),
                left_instruction_input: Vec::new(),
            };
            let challenges = InstructionInputChallenges { gamma };
            let prover_inputs = ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let mut reference = NaiveSumcheckProver::new(
                &prover_inputs,
                opening_tables,
                derived_tables,
                BindingOrder::LowToHigh,
            )
            .unwrap();
            let input_claim: AkitaField = (0..1usize << log_t)
                .map(|j| {
                    let right = tables[4][j] * tables[5][j]
                        + tables[6][j] * tables[7][j]
                        + tables[8][j] * tables[9][j];
                    let left = tables[0][j] * tables[1][j] + tables[2][j] * tables[3][j];
                    eq[j] * (right + gamma * left)
                })
                .sum();
            assert!(
                !input_claim.is_zero(),
                "test fixture must have a nonzero input claim"
            );

            let slot = MetalInstructionInput {
                read_raf: InstructionReadRafMetalConfig::default(),
                instruction_ra: InstructionRaVirtualizationMetalConfig::default(),
                registers_read_write: RegistersReadWriteMetalConfig::default(),
                context: Arc::new(SolinasMetal::for_akita().unwrap()),
                config: InstructionInputMetalConfig {
                    trace_cutoff_elements: 1,
                    cutoff_elements,
                    ..InstructionInputMetalConfig::default()
                },
            };
            let mut session = ProofSession::default();
            let mut metal = slot.prepare(&mut session, witness, prover_inputs).unwrap();
            let expected_domain = if r_product.iter().any(AkitaField::is_zero) {
                RoundExecutionDomain::Host
            } else {
                RoundExecutionDomain::Accelerator
            };
            assert_eq!(metal.execution_domain(), expected_domain);
            run_lockstep(
                &mut reference,
                metal.as_mut(),
                input_claim,
                round_challenges,
            );
            let actual_claims = metal.output_claims(&claims).unwrap();
            assert!(
                !actual_claims.rs1_value.is_zero()
                    || !actual_claims.imm.is_zero()
                    || !actual_claims.rd_write_value.is_zero()
            );
            assert_eq!(actual_claims, reference.output_claims(&claims).unwrap());
        });
    }

    fn check_against_reference(log_t: usize, physical: usize, cutoff_elements: usize) {
        let r_product: Vec<AkitaField> = (0..log_t as u64)
            .map(|i| AkitaField::from_u64(900 + 53 * i))
            .collect();
        let round_challenges: Vec<AkitaField> = (0..log_t as u64)
            .map(|round| AkitaField::from_u64(0x1357_9BDF ^ round.wrapping_mul(0x9E37_79B9)))
            .collect();
        check_against_reference_with_points(
            log_t,
            physical,
            cutoff_elements,
            &r_product,
            &round_challenges,
        );
    }

    #[test]
    fn metal_instruction_input_matches_reference_across_sizes_and_handoffs() {
        for (log_t, physical, cutoff) in [
            (16, 40_000, 1 << 4),
            (15, 25_001, 1 << 5),
            (9, 300, 2),
            (6, 41, 8),
            (6, 41, 4),
        ] {
            check_against_reference(log_t, physical, cutoff);
        }
    }

    #[test]
    fn metal_instruction_input_handles_boolean_coordinates_and_tail_boundaries() {
        let bits = |index: usize, log_t: usize, msb: bool| -> Vec<AkitaField> {
            let iter = 0..log_t;
            let bit = |b| AkitaField::from_u64(((index >> b) & 1) as u64);
            if msb {
                iter.rev().map(bit).collect()
            } else {
                iter.map(bit).collect()
            }
        };
        let nonbool = [11, 13, 17, 19, 23, 29].map(AkitaField::from_u64);
        for (log_t, physical, r_idx, c_idx) in [
            (6, 17, Some(16), 16),
            (6, 17, None, 16),
            (6, 17, None, 1),
            (5, 1, Some(0), 0),
            (5, 1, None, 0),
            (3, 5, Some(4), 4),
            (3, 5, None, 4),
            (3, 5, None, 1),
            (3, 7, Some(6), 6),
        ] {
            let r = r_idx.map_or_else(|| nonbool[..log_t].to_vec(), |i| bits(i, log_t, true));
            let c = bits(c_idx, log_t, false);
            check_against_reference_with_points(log_t, physical, 2, &r, &c);
        }
    }
}
