//! Stage 6a: the two-member address-phase batch (bytecode read+RAF address
//! phase, booleanity address phase).
//!
//! Pure orchestration mirroring `stage6a::verify`: the generated aggregate
//! draw (the bytecode member's six gammas, then the booleanity member's
//! override — reference address/cycle derived from the stage-5 instruction
//! point the relation carries, plus the pad draw and gamma) — which the 6a
//! VERIFIER never evaluates, but this prover's booleanity kernel consumes
//! immediately (masses, eq tables, gamma weights) off the challenge aggregate,
//! carried downstream in `Stage6aCarriedChallenges` for stage 6b. Both members
//! are universal
//! `PrepareKernel` slots: the bytecode member's stage-value fold reads the
//! witness plane's program view, and its PC pushforward source (the
//! per-cycle bytecode indices) comes off the witness plane's typed stage-6
//! rows — both fetched inside `prepare`, never staged here.

#[cfg(feature = "field-inline")]
use jolt_claims::protocols::composed::ComposedClaims;

use jolt_claims::protocols::jolt::JoltRelationId;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_kernels::{JoltBackend, KernelContext};
use jolt_openings::CommitmentScheme;
#[cfg(all(feature = "zk", not(feature = "akita")))]
use jolt_sumcheck::CommittedSumcheckWitness;
use jolt_sumcheck::SumcheckProof;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::pow::PowSite;

use crate::stages::grind_pow;
use jolt_verifier::stages::stage1::Stage1ClearOutput;
use jolt_verifier::stages::stage2::outputs::Stage2ClearOutput;
use jolt_verifier::stages::stage3::outputs::Stage3ClearOutput;
use jolt_verifier::stages::stage4::outputs::Stage4ClearOutput;
use jolt_verifier::stages::stage5::outputs::Stage5ClearOutput;
use jolt_verifier::stages::stage6a::batch::Stage6aBuildParts;
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhaseInputClaims;
use jolt_verifier::stages::stage6a::bytecode_read_raf::bytecode_read_raf_address_phase_input_values_from_upstream;
#[cfg(feature = "field-inline")]
use jolt_verifier::stages::stage6a::field_inline::field_inline_bytecode_read_raf_address_phase_input_values_from_upstream;
use jolt_verifier::stages::stage6a::outputs::{
    Stage6aCarriedChallenges, Stage6aClearOutput, Stage6aInputClaims, Stage6aOutputClaims,
    Stage6aSumchecks,
};
use jolt_verifier::CheckedInputs;

use crate::recorder::ProofMode;
use crate::{JoltProverPreprocessing, ProverConfig, ProverError, StageProver as _};

/// Stage 6a's outputs: the wire proof, the wire claims, and the verifier-typed
/// cross-stage carrier stage 6b consumes.
pub struct Stage6aProverOutput<F: JoltField, C> {
    /// Nonce ground before the stage's challenge burst.
    pub pow_nonce: Option<u64>,
    pub sumcheck_proof: SumcheckProof<F, C>,
    pub claims: Stage6aOutputClaims<F>,
    pub clear_output: Stage6aClearOutput<F>,
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    pub committed_witness: CommittedSumcheckWitness<F>,
}

/// Prove stage 6a on `transcript` (positioned at the stage-5 boundary).
#[expect(clippy::too_many_arguments, reason = "the stage's upstream carriers")]
#[tracing::instrument(skip_all)]
pub fn prove_stage6a<F, PCS, VC, T>(
    backend: &mut KernelContext<'_, F, JoltBackend<F, PCS>>,
    mode: &ProofMode<'_, VC>,
    checked: &CheckedInputs,
    config: &ProverConfig,
    preprocessing: &JoltProverPreprocessing<PCS, VC>,
    stage1: &Stage1ClearOutput<F>,
    stage2: &Stage2ClearOutput<F>,
    stage3: &Stage3ClearOutput<F>,
    stage4: &Stage4ClearOutput<F>,
    stage5: &Stage5ClearOutput<F>,
    transcript: &mut T,
) -> Result<Stage6aProverOutput<F, VC::Output>, ProverError<F>>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
    VC: VectorCommitment<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    let formula_dimensions = super::formula_dimensions(
        checked,
        config,
        preprocessing.verifier.program.bytecode_len(),
        JoltRelationId::BytecodeReadRaf,
    )?;

    let stage1_cycle_binding = stage1.cycle_binding_checked(JoltRelationId::BytecodeReadRaf)?;
    let entry_bytecode_index = preprocessing
        .verifier
        .program
        .entry_bytecode_index_checked(JoltRelationId::BytecodeReadRaf)?;
    let sumchecks = Stage6aSumchecks::build_from_parts(Stage6aBuildParts {
        formula_dimensions: &formula_dimensions,
        committed_chunk_bits: config.one_hot_config.committed_chunk_bits(),
        committed_program: checked.precommitted.bytecode.is_some(),
        entry_bytecode_index,
        stage1_cycle_binding: &stage1_cycle_binding,
        stage2_points: &stage2.output_points,
        stage3_points: &stage3.output_points,
        stage4_points: &stage4.output_points,
        stage5_points: &stage5.output_points,
    })?;
    #[cfg(feature = "field-inline")]
    let sumchecks = jolt_verifier::stages::stage6a::field_inline::compose_bytecode_geometry(
        sumchecks,
        &stage4.output_points,
        &stage5.output_points,
    );
    // The generated per-member draw, mirroring the verifier: the bytecode
    // member's six squeezes (the fold gamma plus the five per-stage gammas),
    // then the booleanity member's override (the reference-address pad draw
    // and the gamma). The 6a verifier only carries the booleanity values; this
    // prover's booleanity kernel consumes them off the challenge aggregate.
    let pow_nonce = grind_pow::<F, _>(PowSite::Stage6a, transcript)?;
    let address_challenges = sumchecks.draw_challenges(transcript)?;
    let carried = Stage6aCarriedChallenges::from(&address_challenges);

    let input_points = sumchecks.empty_input_points();
    let bytecode_input_values = bytecode_read_raf_address_phase_input_values_from_upstream(
        &stage1.output_values,
        &stage2.output_values,
        &stage3.output_values,
        &stage4.output_values,
        &stage5.output_values,
    );
    // The Akita build folds the four reduced `Inc` claims into the bytecode
    // address-phase input at the fused-inc consumer stage slots — the same
    // wrapper the verifier's `stage6a::verify` applies.
    #[cfg(feature = "akita")]
    let bytecode_input_values =
        jolt_claims::protocols::jolt::lattice::relations::read_raf::LatticeReadRafAddressPhaseInputClaims {
            base: bytecode_input_values,
            inc: jolt_verifier::stages::stage6b::inc_claim_reduction::inc_claim_reduction_input_values_from_upstream(
                &stage2.output_values,
                &stage4.output_values,
                &stage5.output_values,
            ),
        };
    #[cfg(feature = "field-inline")]
    let bytecode_input_values = ComposedClaims {
        base: bytecode_input_values,
        field_inline: field_inline_bytecode_read_raf_address_phase_input_values_from_upstream(
            &stage4.output_values,
            &stage5.output_values,
        ),
    };
    let inputs = Stage6aInputClaims {
        bytecode_read_raf: bytecode_input_values,
        booleanity: BooleanityAddressPhaseInputClaims::default(),
    };
    let mut scheduler = backend.build_round_scheduler();
    let proved = mode.with_recorder(|recorder| {
        sumchecks.prove(
            backend,
            &mut *scheduler,
            &inputs,
            &input_points,
            &address_challenges,
            recorder,
            transcript,
        )
    })?;
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    let (sumcheck_proof, committed_witness) = crate::recorder::split_recorded(proved.recorded)?;
    #[cfg(any(not(feature = "zk"), feature = "akita"))]
    let sumcheck_proof = proved.recorded.proof.into();

    Ok(Stage6aProverOutput {
        pow_nonce,
        sumcheck_proof,
        claims: proved.output_claims.clone(),
        clear_output: Stage6aClearOutput {
            output_values: proved.output_claims,
            output_points: proved.output_points,
            challenges: carried,
        },
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        committed_witness,
    })
}

/// Clear round-trips with field-inline enabled of the stage-6a recipe against the verifier's own
/// public constituents — `stage6a::verify`'s clear body (the batch built by
/// the promoted `build_from_parts` with the field-register access geometry on the bytecode
/// member, the field-inline appendage composition, the composed input claim with its
/// gamma-power extension) on a twin transcript positioned by the stage-1..5
/// replays, on the field-active arithmetic trace: the appendage openings are
/// nonzero, so the address kernel's field-inline stage-value legs are exercised for
/// real (round 0's engine check pins the composed input claim to the
/// summand).
#[cfg(all(test, feature = "field-inline", not(feature = "zk")))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod field_inline_round_trip {
    use crate::stages::field_inline_fixtures::proving::FixtureProver;
    use jolt_crypto::{Bn254G1, Pedersen};
    use jolt_dory::DoryScheme;
    use jolt_field::{Fr, Ring};
    use jolt_transcript::{prover_transcript, Keccak, ProverState};

    use super::*;
    use crate::recorder::ProofMode;
    use crate::stages::field_inline_fixtures::{
        field_arithmetic_backend, field_arithmetic_preprocessing, test_checked_inputs,
        test_prover_config, test_public_io, twins,
    };

    #[test]
    fn field_arithmetic_stage6a_round_trips_the_composed_verifier() {
        let witness = field_arithmetic_backend().with_field_inline().unwrap();
        let backend = crate::stages::field_inline_fixtures::reference_backend();
        let mut context = backend.with_witness(&witness);
        let mode = ProofMode::<Pedersen<Bn254G1>>::new(None).unwrap();
        let config = test_prover_config();
        let public_io = test_public_io();
        let checked = test_checked_inputs(&witness.preprocessing);
        let preprocessing = field_arithmetic_preprocessing();

        let mut prover_state = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage6a-field-inline"),
            b"",
        );
        let (((stage1, stage2, stage3), stage4), stage5) = FixtureProver {
            backend: &mut context,
            mode: &mode,
            config: &config,
            public_io: &public_io,
            checked: &checked,
            preprocessing: &preprocessing,
            transcript: &mut prover_state,
        }
        .through_stage5();
        let out = prove_stage6a::<Fr, DoryScheme, Pedersen<Bn254G1>, ProverState<Keccak>>(
            &mut context,
            &mode,
            &checked,
            &config,
            &preprocessing,
            &stage1.clear_output,
            &stage2.clear_output,
            &stage3.clear_output,
            &stage4.clear_output,
            &stage5.clear_output,
            &mut prover_state,
        )
        .unwrap();

        // The field-active premise: the appendage the composed input claim folds
        // carries nonzero openings (the trace executes field-inline instructions), so
        // the round trip exercises the extension for real rather than the
        // zero-fold degenerate case.
        let appendage = field_inline_bytecode_read_raf_address_phase_input_values_from_upstream(
            &stage4.clear_output.output_values,
            &stage5.clear_output.output_values,
        );
        let zero = Fr::from_u64(0);
        assert_ne!(appendage.rd_wa_read_write, zero);

        let mut transcript = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage6a-field-inline"),
            b"",
        );
        twins::replay_stage1(&mut transcript, &stage1);
        twins::replay_stage2(
            &mut transcript,
            &config,
            &checked,
            &public_io,
            &stage1,
            &stage2,
        );
        twins::replay_stage3(&mut transcript, &stage1, &stage2, &stage3);
        twins::replay_stage4(
            &mut transcript,
            &config,
            &checked,
            &preprocessing,
            &stage2,
            &stage3,
            &stage4,
        );
        twins::replay_stage5(
            &mut transcript,
            &config,
            &checked,
            &preprocessing,
            &stage2,
            &stage4,
            &stage5,
        );
        twins::replay_stage6a(
            &mut transcript,
            &config,
            &checked,
            &preprocessing,
            &stage1,
            &stage2,
            &stage3,
            &stage4,
            &stage5,
            &out,
        );

        assert_eq!(
            transcript.verifier_message::<[u8; 32]>(),
            prover_state.verifier_message::<[u8; 32]>()
        );
    }
}
