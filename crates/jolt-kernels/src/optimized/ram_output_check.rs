//! The optimized RAM output-check (stage 2) kernel.
//!
//! Byte-parity contract: identical round polynomials and output claims to the
//! reference kernel (`reference/ram_output_check.rs`), which materializes the
//! `K`-sized address-eq table and binds four dense tables (eq, mask, val_io,
//! val_final) through the naive expression interpreter every round.
//!
//! Carries forward the former `OutputSumcheckProver` optimizations:
//!
//! - **Gruen split-eq factoring**: `eq(r_address, ·)` is held as an
//!   `E_out ⊗ E_in` tensor plus a per-round linear factor
//!   ([`GruenSplitEqPolynomial`]) — never materialized as a `K`-sized table,
//!   never bound. Each round samples `q(t) = Σ_y E(y) · mask(t,y) ·
//!   (val_final − val_io)(t,y)` at the naive prover's `t = 0..=3` nodes and
//!   emits `s(t) = ℓ(t) · q(t)` through the same `from_evals` interpolation,
//!   so the coefficients are byte-identical (the split-eq product is the
//!   exact partial bind of the dense eq table, and distributing
//!   `eq·mask·val_final − eq·mask·val_io` into `eq·mask·(val_final − val_io)`
//!   is exact field algebra).
//! - **Direct three-table walk**: the summand runs on the mask/final/io
//!   tables with inline arithmetic instead of the naive tier's per-point
//!   expression-tree interpretation.
//!
//! The legacy prover's leading zero-address shortcut (constant round
//! polynomials while the pair fold is provably zero) is intentionally not
//! replicated: those rounds' true polynomials are zero, this kernel computes
//! the zeros literally — matching the reference tier — and the engine's
//! batched-polynomial trim reproduces the wire bytes.

use crate::optimized::support::eq_round_error;
use jolt_claims::protocols::jolt::geometry::ram::ram_val_final;
use jolt_claims::protocols::jolt::{JoltDerivedId, RamOutputCheckPublic};
use jolt_field::JoltField;
use jolt_poly::{BindingOrder, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage2::ram_output_check::{RamOutputCheck, RamOutputCheckOutputClaims};
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::ram_read_write::RamValFinalCarry;
use super::read_write::RamAddressKernel;
use super::support::{pin_derived_term, GruenRoundMessage, RoundProgress};
use super::OptimizedBackend;
use crate::reference::views::dense_view;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

#[cfg(feature = "parallel")]
const PAR_OUTER_THRESHOLD: usize = 64;
#[cfg(feature = "parallel")]
const PAR_BIND_PAIRS_THRESHOLD: usize = 1 << 12;

impl<F: JoltField> PrepareKernel<F, RamOutputCheck<F>> for OptimizedBackend {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamOutputCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamOutputCheck<F>>>, KernelError<F>> {
        Self::ram_output_check_later(session, witness, &inputs)?()
    }
}

type OutputCheckKernelBox<F> = Box<dyn SumcheckKernel<F, Relation = RamOutputCheck<F>>>;

impl OptimizedBackend {
    /// [`PrepareKernel::prepare`] for the output check, split after it takes
    /// the final values (the read-write kernel's carry, else one witness
    /// read): the returned job builds the active-range state and the kernel.
    /// This member's rounds are the batch's last `log K`, so a caller that
    /// runs the job on another thread keeps that setup off the batch's first
    /// round.
    pub(crate) fn ram_output_check_later<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RamOutputCheck<F>>,
    ) -> Result<
        impl FnOnce() -> Result<OutputCheckKernelBox<F>, KernelError<F>> + Send + 'static,
        KernelError<F>,
    > {
        let relation = inputs.relation.clone();
        let output_address_challenges = inputs.challenges.output_address.clone();
        let ram_log_k = output_address_challenges.len();
        let dimensions = relation.read_write_dimensions();
        if dimensions.log_k() != ram_log_k {
            return Err(KernelError::InvariantViolation {
                reason: "RAM output challenges do not match the address dimensions",
            });
        }
        let val_final = match session
            .take::<RamValFinalCarry<F>>()
            .filter(|carry| carry.0.len() == 1usize << ram_log_k)
        {
            Some(carry) => carry.0,
            None => dense_view(witness, ram_val_final())?,
        };
        Ok(move || {
            let public_memory = relation.public_memory();
            let addresses = 1usize << ram_log_k;
            let io_start = usize::try_from(public_memory.io_mask_start)
                .unwrap_or(addresses)
                .min(addresses);
            let io_end = usize::try_from(public_memory.io_mask_end)
                .unwrap_or(addresses)
                .min(addresses);
            let mask = if io_start < io_end {
                ActiveSlice::new(io_start, io_end, vec![F::one(); io_end - io_start])
            } else {
                ActiveSlice::empty()
            };

            let mut val_io_lo = addresses;
            let mut val_io_hi = 0usize;
            for segment in &public_memory.segments {
                let start = segment.start_index as usize;
                let end = start.saturating_add(segment.words.len()).min(addresses);
                if start < end {
                    val_io_lo = val_io_lo.min(start);
                    val_io_hi = val_io_hi.max(end);
                }
            }
            let val_io = if val_io_lo < val_io_hi {
                let mut slice = vec![F::zero(); val_io_hi - val_io_lo];
                for segment in &public_memory.segments {
                    let start = segment.start_index as usize;
                    let end = start.saturating_add(segment.words.len()).min(addresses);
                    for index in start..end {
                        slice[index - val_io_lo] = F::from_u64(segment.words[index - start]);
                    }
                }
                ActiveSlice::new(val_io_lo, val_io_hi, slice)
            } else {
                ActiveSlice::empty()
            };

            let kernel = Box::new(OutputCheckKernel {
                progress: RoundProgress::new(ram_log_k),
                gruen: GruenSplitEqPolynomial::new(
                    output_address_challenges.as_slice(),
                    BindingOrder::LowToHigh,
                ),
                mask,
                val_io,
                val_final,
                scratch_val_final: Vec::new(),
            });
            RamAddressKernel::wrap(kernel, dimensions, &relation)
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ActiveSlice<F: JoltField> {
    lo: usize,
    hi: usize,
    values: Vec<F>,
    scratch: Vec<F>,
}

impl<F: JoltField> ActiveSlice<F> {
    fn empty() -> Self {
        Self::new(0, 0, Vec::new())
    }

    fn new(lo: usize, hi: usize, values: Vec<F>) -> Self {
        Self {
            lo,
            hi,
            values,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> F {
        if index >= self.lo && index - self.lo < self.values.len() {
            self.values[index - self.lo]
        } else {
            F::zero()
        }
    }

    fn bind(&mut self, challenge: F) {
        if self.lo >= self.hi {
            self.values.clear();
            self.lo = 0;
            self.hi = 0;
            return;
        }
        let old_lo = self.lo;
        let new_lo = old_lo >> 1;
        let new_hi = self.hi.div_ceil(2);
        let new_len = new_hi - new_lo;
        self.scratch.resize(new_len, F::zero());
        for k in new_lo..new_hi {
            let v0 = self.get(2 * k);
            let v1 = self.get(2 * k + 1);
            self.scratch[k - new_lo] = v0 + challenge * (v1 - v0);
        }
        std::mem::swap(&mut self.values, &mut self.scratch);
        self.values.truncate(new_len);
        self.lo = new_lo;
        self.hi = new_hi;
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct OutputCheckKernel<F: JoltField> {
    progress: RoundProgress,
    gruen: GruenSplitEqPolynomial<F>,
    mask: ActiveSlice<F>,
    val_io: ActiveSlice<F>,
    val_final: Vec<F>,
    scratch_val_final: Vec<F>,
}

fn bind_dense_chunk<F: JoltField>(src: &[F], dst: &mut [F], challenge: F) {
    let (pairs, _) = src.as_chunks::<2>();
    for (&[v0, v1], out) in pairs.iter().zip(dst.iter_mut()) {
        *out = if v0.is_zero() && v1.is_zero() {
            F::zero()
        } else {
            v0 + challenge * (v1 - v0)
        };
    }
}

fn bind_dense_low_to_high<F: JoltField>(src: &mut Vec<F>, scratch: &mut Vec<F>, challenge: F) {
    let half = src.len() / 2;
    scratch.resize(half, F::zero());
    #[cfg(feature = "parallel")]
    let ran_par = if half >= PAR_BIND_PAIRS_THRESHOLD {
        let chunk_pairs = (half / 32).max(1024);
        src.par_chunks(chunk_pairs * 2)
            .zip(scratch[..half].par_chunks_mut(chunk_pairs))
            .for_each(|(s, d)| bind_dense_chunk(s, d, challenge));
        true
    } else {
        false
    };
    #[cfg(not(feature = "parallel"))]
    let ran_par = false;
    if !ran_par {
        bind_dense_chunk(src, &mut scratch[..half], challenge);
    }
    std::mem::swap(src, scratch);
    src.truncate(half);
}

impl<F: JoltField> OutputCheckKernel<F> {
    fn fold_active_outer(&self, x_out: usize, row_lo: usize, row_hi: usize) -> [F; 4] {
        const POINTS: usize = 4;
        let e_in = self.gruen.e_in_current();
        let e_out = self.gruen.e_out_current();
        let in_len = e_in.len();
        let base = x_out * in_len;
        let in_start = row_lo.saturating_sub(base);
        let in_end = row_hi.saturating_sub(base).min(in_len);
        let mut inner = [F::zero(); POINTS];
        for (offset, &e_in_val) in e_in[in_start..in_end].iter().enumerate() {
            let row = base + in_start + offset;
            let mask_0 = self.mask.get(2 * row);
            let mask_1 = self.mask.get(2 * row + 1);
            let io_0 = self.val_io.get(2 * row);
            let io_1 = self.val_io.get(2 * row + 1);
            let final_0 = self.val_final[2 * row];
            let final_1 = self.val_final[2 * row + 1];
            let mut mask = mask_0;
            let mask_step = mask_1 - mask_0;
            let mut diff = final_0 - io_0;
            let diff_step = (final_1 - io_1) - diff;
            for value in &mut inner {
                *value += e_in_val * mask * diff;
                mask += mask_step;
                diff += diff_step;
            }
        }
        let e_out_val = e_out[x_out];
        for value in &mut inner {
            *value *= e_out_val;
        }
        inner
    }

    fn message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        const POINTS: usize = 4;
        let add = |mut a: [F; POINTS], b: [F; POINTS]| {
            for (a, b) in a.iter_mut().zip(&b) {
                *a += *b;
            }
            a
        };

        let mut q_evals = if self.mask.lo >= self.mask.hi {
            [F::zero(); POINTS]
        } else {
            let e_out = self.gruen.e_out_current();
            let in_len = self.gruen.e_in_current_len();
            let (row_lo, row_hi) = (self.mask.lo >> 1, self.mask.hi.div_ceil(2));
            let (out_lo, out_hi) = (row_lo / in_len, row_hi.div_ceil(in_len).min(e_out.len()));
            #[cfg(feature = "parallel")]
            if out_hi - out_lo >= PAR_OUTER_THRESHOLD {
                (out_lo..out_hi)
                    .into_par_iter()
                    .map(|x_out| self.fold_active_outer(x_out, row_lo, row_hi))
                    .reduce(|| [F::zero(); POINTS], add)
            } else {
                (out_lo..out_hi).fold([F::zero(); POINTS], |acc, x_out| {
                    add(acc, self.fold_active_outer(x_out, row_lo, row_hi))
                })
            }
            #[cfg(not(feature = "parallel"))]
            (out_lo..out_hi).fold([F::zero(); POINTS], |acc, x_out| {
                add(acc, self.fold_active_outer(x_out, row_lo, row_hi))
            })
        };

        self.gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_round_poly(&mut q_evals, previous_claim, round)
    }

    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.progress.bound();
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.mask.bind(challenge);
        self.val_io.bind(challenge);
        bind_dense_low_to_high(&mut self.val_final, &mut self.scratch_val_final, challenge);
        self.progress.advance();
        Ok(())
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for OutputCheckKernel<F> {
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(self.message(round, previous_claim)?)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        Ok(self.bind(bind)?)
    }
}

impl<F: JoltField> SumcheckKernel<F> for OutputCheckKernel<F> {
    type Relation = RamOutputCheck<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamOutputCheckOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(RamOutputCheckOutputClaims {
            val_final: self.val_final[0],
        })
    }

    /// Pin the three derived leaves to the verifier's scalar path: the bound
    /// Gruen scalar is the `EqAddress` value, and the active-range bound
    /// slices hold `IoMask` and `ValIo` at index 0.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        for (public, got) in [
            (RamOutputCheckPublic::EqAddress, self.gruen.current_scalar()),
            (RamOutputCheckPublic::IoMask, self.mask.get(0)),
            (RamOutputCheckPublic::ValIo, self.val_io.get(0)),
        ] {
            let id = JoltDerivedId::from(public);
            pin_derived_term(relation, id, input_points, output_points, challenges, got)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_claims::protocols::jolt::{JoltOneHotConfig, ReadWriteDimensions};
    use jolt_field::{Fr, Ring, Zero};
    use jolt_program::execution::{JoltProgram, MemoryImage, TraceData, TraceOutput};
    use jolt_program::preprocess::{
        BytecodePreprocessing, JoltProgramPreprocessing, PublicIoMemory, RAMPreprocessing,
    };
    use jolt_riscv::{JoltInstructionKind, JoltInstructionRow, NormalizedOperands, RV64IMAC_JOLT};
    use jolt_riscv::{JoltTraceRow as TraceRow, RamAccess, RegisterState};
    use jolt_verifier::stages::stage2::ram_output_check::{
        RamOutputCheckChallenges, RamOutputCheckInputClaims,
    };
    use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

    use super::super::testing::{assert_parity, random_scalars};
    use super::*;
    use crate::ReferenceBackend;

    /// A witness plane whose `RamValFinal` is nontrivial on both sides of the
    /// IO-mask boundary: real inputs/outputs (the oracle synthesizes the IO
    /// region from the device, so `val_final = val_io` there by construction)
    /// plus a final-memory image carrying post-execution DRAM bytes.
    fn with_output_check_plane<R>(
        log_t: usize,
        ram_k: usize,
        f: impl FnOnce(&dyn JoltWitnessPlane<Fr>, PublicIoMemory) -> R,
    ) -> R {
        let mut device = JoltDevice::new(&MemoryConfig {
            program_size: Some(1024),
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_input_size: 16,
            max_output_size: 16,
            ..Default::default()
        });
        device.inputs = vec![42, 1];
        device.outputs = vec![7];
        let public_memory = PublicIoMemory::new(&device).unwrap();

        let instruction = JoltInstructionRow {
            instruction_kind: JoltInstructionKind::ADDI,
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
        use std::sync::Arc;
        let preprocessing = Arc::new(JoltProgramPreprocessing {
            bytecode: BytecodePreprocessing::preprocess(
                vec![instruction],
                instruction.address as u64,
                RV64IMAC_JOLT,
            )
            .unwrap(),
            ram: RAMPreprocessing::default(),
            memory_layout: device.memory_layout.clone(),
            max_padded_trace_length: 1 << log_t,
        });
        let rows = vec![TraceRow::new(
            instruction,
            RegisterState::default(),
            RamAccess::NoOp,
            preprocessing
                .bytecode
                .get_pc(&instruction)
                .unwrap()
                .try_into()
                .unwrap(),
        )
        .unwrap()];
        // Post-execution DRAM bytes (outside the IO mask): nonzero
        // `val_final − val_io` there keeps the later round polynomials
        // nontrivial while the Boolean-point sum stays zero.
        let final_memory = MemoryImage {
            bytes: vec![
                (RAM_START_ADDRESS, 0xAB),
                (RAM_START_ADDRESS + 8, 0x13),
                (RAM_START_ADDRESS + 17, 0x07),
            ],
        };

        let program = Arc::new(JoltProgram::default());
        let config = JoltVmWitnessConfig::new(
            log_t,
            ram_k,
            JoltOneHotConfig {
                log_k_chunk: 4,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        );
        let inputs = JoltVmWitnessInputs::new(
            &program,
            &preprocessing,
            TraceOutput::new(TraceData::new(rows), device, Some(final_memory), None),
        );
        let backend = TraceBackend::new(config, inputs);
        f(&backend, public_memory)
    }

    fn run_parity(log_t: usize, ram_k: usize, seed: u64) {
        with_output_check_plane(log_t, ram_k, |witness, public_memory| {
            let log_k = ram_k.trailing_zeros() as usize;
            for (phase1, phase2) in [(log_t, log_k), (0, log_k), (log_t - 1, 1), (0, 0)] {
                let relation = RamOutputCheck::<Fr>::new(
                    ReadWriteDimensions::new(log_t, log_k, phase1, phase2),
                    public_memory.clone(),
                );
                let challenges = RamOutputCheckChallenges {
                    output_address: random_scalars(log_k, seed ^ 0xADD1),
                };
                let claims = RamOutputCheckInputClaims::<Fr>::default();
                let points = RamOutputCheckInputClaims::<Vec<Fr>>::default();

                // Fixture guard: the DRAM image must reach `val_final` (a zero
                // table would make parity vacuous).
                let val_final = dense_view::<Fr>(witness, ram_val_final()).unwrap();
                assert_ne!(val_final[8], Fr::from_u64(0), "degenerate DRAM fixture");

                let inputs = ProverInputs {
                    relation: &relation,
                    claims: &claims,
                    points: &points,
                    challenges: &challenges,
                };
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

                assert_parity(reference, optimized, Fr::from_u64(0), &inputs, seed);
            }
        });
    }

    #[test]
    fn parity_k16() {
        run_parity(3, 16, 401);
    }

    #[test]
    fn parity_k32_deeper_address_domain() {
        run_parity(4, 32, 409);
    }

    #[test]
    fn active_range_matches_dense_with_nonzero_diff_and_edge_coords() {
        use jolt_poly::{EqPolynomial, Polynomial};
        let (log_k, addresses) = (5usize, 32usize);
        for (io_lo, io_hi) in [(0, 0), (3, 11), (0, addresses), (15, 16)] {
            let output_address: Vec<Fr> = (0..log_k)
                .map(|i| {
                    [
                        Fr::zero(),
                        Fr::from_u64(1),
                        Fr::from_u64(50 + i as u64 * 19),
                    ][i % 3]
                })
                .collect();
            let val_final: Vec<Fr> = (0..addresses)
                .map(|k| Fr::from_u64((k as u64 * 37 + 11) % 997))
                .collect();
            let val_io: Vec<Fr> = (0..addresses)
                .map(|k| {
                    if k % 4 == 1 {
                        Fr::from_u64((k as u64 * 13 + 5) % 509)
                    } else {
                        Fr::zero()
                    }
                })
                .collect();
            let io_mask: Vec<Fr> = (0..addresses)
                .map(|k| Fr::from_u64(u64::from((io_lo..io_hi).contains(&k))))
                .collect();
            let mut kernel = OutputCheckKernel {
                progress: RoundProgress::new(log_k),
                gruen: GruenSplitEqPolynomial::new(&output_address, BindingOrder::LowToHigh),
                mask: ActiveSlice::new(io_lo, io_hi, vec![Fr::from_u64(1); io_hi - io_lo]),
                val_io: ActiveSlice::new(0, addresses, val_io.clone()),
                val_final: val_final.clone(),
                scratch_val_final: Vec::new(),
            };
            let mut polys = [
                Polynomial::new(EqPolynomial::<Fr>::evals(&output_address, None)),
                Polynomial::new(io_mask),
                Polynomial::new(val_final),
                Polynomial::new(val_io),
            ];
            let mut claim: Fr = (0..addresses)
                .map(|k| {
                    polys[0].evals()[k]
                        * polys[1].evals()[k]
                        * (polys[2].evals()[k] - polys[3].evals()[k])
                })
                .sum();
            let challenges = random_scalars(log_k, 777 + io_lo as u64 * 31 + io_hi as u64);
            let mut prev_c = None;
            for (round, &c) in challenges.iter().enumerate() {
                let got = kernel.prove_round(prev_c, round, claim).unwrap();
                let mut evals = [Fr::zero(); 4];
                for row in 0..(polys[0].len() / 2) {
                    let p = |i: usize| (polys[i].evals()[2 * row], polys[i].evals()[2 * row + 1]);
                    let ((e0, e1), (m0, m1), (f0, f1), (i0, i1)) = (p(0), p(1), p(2), p(3));
                    let (d0, d1) = (f0 - i0, f1 - i1);
                    for (t, slot) in evals.iter_mut().enumerate() {
                        let tf = Fr::from_u64(t as u64);
                        *slot +=
                            (e0 + tf * (e1 - e0)) * (m0 + tf * (m1 - m0)) * (d0 + tf * (d1 - d0));
                    }
                }
                assert_eq!(
                    got.coefficients(),
                    UnivariatePoly::from_evals(&evals).coefficients()
                );
                claim = got.evaluate(c);
                prev_c = Some(c);
                for p in &mut polys {
                    p.bind_with_order(c, BindingOrder::LowToHigh);
                }
            }
            kernel.finish_rounds(challenges[log_k - 1]).unwrap();
            let out = kernel
                .output_claims(&RamOutputCheckInputClaims::default())
                .unwrap();
            assert_eq!(
                (out.val_final, kernel.mask.get(0), kernel.val_io.get(0)),
                (
                    polys[2].evals()[0],
                    polys[1].evals()[0],
                    polys[3].evals()[0]
                ),
            );
        }
    }
}
