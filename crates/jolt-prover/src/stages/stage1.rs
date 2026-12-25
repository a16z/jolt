//! Stage 1: the Spartan outer uni-skip round and the outer remainder
//! sumcheck.
//!
//! Pure orchestration: the challenge draws, batch head, point derivation,
//! final-claim fold, and absorb order are `jolt-verifier`'s generated
//! drivers; all compute (input-table materialization, the brute-forced
//! uni-skip polynomial, the remainder rounds) is behind the backend's
//! `spartan_outer_uniskip` and `spartan_outer_remainder` slots.

use jolt_claims::protocols::composed::r1cs::{
    SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE, SPARTAN_OUTER_UNISKIP_FIRST_ROUND_DEGREE,
};
use jolt_claims::protocols::jolt::geometry::spartan::SpartanOuterDimensions;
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
use jolt_verifier::stages::stage1::outer_remainder::{
    outer_remainder_input_values_from_uniskip_output, OuterRemainder,
};
use jolt_verifier::stages::stage1::outputs::{
    Stage1BatchInputClaims, Stage1BatchSumchecks, Stage1ClearOutput, Stage1OutputClaims,
};
use jolt_verifier::stages::uniskip::draw_spartan_outer_tau;
use tracing::field::Empty;

use crate::recorder::ProofMode;
use crate::{ProverError, StageProver as _};

/// Stage 1's outputs: the two wire proofs, the wire claims, and the
/// verifier-typed cross-stage carrier downstream stages consume.
pub struct Stage1ProverOutput<F: JoltField, C> {
    /// Nonce ground before the `tau` draw.
    pub tau_pow_nonce: Option<u64>,
    /// Nonce ground before the stage's challenge burst.
    pub pow_nonce: Option<u64>,
    pub uniskip_proof: SumcheckProof<F, C>,
    pub sumcheck_proof: SumcheckProof<F, C>,
    pub claims: Stage1OutputClaims<F>,
    pub clear_output: Stage1ClearOutput<F>,
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    pub uniskip_witness: CommittedSumcheckWitness<F>,
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    pub committed_witness: CommittedSumcheckWitness<F>,
}

/// Prove stage 1 on `transcript` (positioned at the stage-0 boundary).
#[tracing::instrument(skip_all)]
pub fn prove_stage1<F, PCS, VC, T>(
    backend: &mut KernelContext<'_, F, JoltBackend<F, PCS>>,
    mode: &ProofMode<'_, VC>,
    log_t: usize,
    transcript: &mut T,
) -> Result<Stage1ProverOutput<F, VC::Output>, ProverError<F>>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
    VC: VectorCommitment<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    let tau_pow_nonce = grind_pow::<F, _>(PowSite::Stage1Tau, transcript)?;
    let tau = draw_spartan_outer_tau(transcript, log_t)?;
    // Backend-neutral kernel-seam spans at the call boundary, so every
    // `UniskipKernel` implementation inherits them — see the taxonomy's
    // kernel-seam contract.
    tracing::info_span!(
        "SpartanOuterUniskip::prepare",
        kernel = Empty,
        gang_size = Empty,
        plan_bytes = Empty,
        declined = Empty,
    )
    .in_scope(|| backend.prepare_outer_uniskip(log_t, &tau))?;

    let uniskip_poly = tracing::info_span!("SpartanOuterUniskip::first_round_poly")
        .in_scope(|| backend.outer_uniskip_poly())?;
    let proved_uniskip = mode.prove_uniskip(
        uniskip_poly,
        F::zero(),
        SPARTAN_OUTER_UNISKIP_FIRST_ROUND_DEGREE,
        SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
        transcript,
    )?;
    let uniskip_challenge = proved_uniskip.challenge;

    let sumchecks = Stage1BatchSumchecks {
        outer_remainder: OuterRemainder::new(
            SpartanOuterDimensions::rv64(log_t),
            tau,
            uniskip_challenge,
        ),
    };
    // BlindFold requires a field with no proof of work. Whiteout follows clear Akita.
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    let pow_nonce = None;
    #[cfg(any(not(feature = "zk"), feature = "akita"))]
    let pow_nonce = grind_pow::<F, _>(PowSite::Stage1, transcript)?;
    let challenges = sumchecks.draw_challenges(transcript)?;
    let input_points = sumchecks.empty_input_points();
    let inputs = Stage1BatchInputClaims {
        outer_remainder: outer_remainder_input_values_from_uniskip_output(
            proved_uniskip.output_claim,
        ),
    };

    let mut scheduler = backend.build_round_scheduler();
    let proved = mode.with_recorder(|recorder| {
        sumchecks.prove(
            backend,
            &mut *scheduler,
            &inputs,
            &input_points,
            &challenges,
            recorder,
            transcript,
        )
    })?;
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    let (sumcheck_proof, committed_witness) = crate::recorder::split_recorded(proved.recorded)?;
    #[cfg(any(not(feature = "zk"), feature = "akita"))]
    let sumcheck_proof = proved.recorded.proof.into();

    let claims = Stage1OutputClaims::new(proved_uniskip.output_claim, proved.output_claims.clone());
    let clear_output = Stage1ClearOutput::new(proved.output_claims, proved.output_points);
    Ok(Stage1ProverOutput {
        tau_pow_nonce,
        pow_nonce,
        uniskip_proof: proved_uniskip.proof,
        sumcheck_proof,
        claims,
        clear_output,
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        uniskip_witness: proved_uniskip.witness,
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        committed_witness,
    })
}

/// Clear round-trips with field-inline enabled of the stage-1 recipe against the verifier's own
/// public constituents — `stage1::verify`'s clear body step for step (the
/// tau draw, `uniskip::verify_clear`, the batch relations, the field-inline seam's
/// attach, `verify_clear`, and the two-part opening absorb), on a twin
/// transcript. The full `stage1::verify` entrypoint needs an assembled
/// `JoltProof`, whose joint-opening slot has no test constructor, so this is
/// the closest public seam; the 32-byte transcript-state equality pins the
/// absorb order end to end.
#[cfg(all(test, feature = "field-inline", not(feature = "zk")))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod field_inline_round_trip {
    use crate::stages::field_inline_fixtures::twins;
    use jolt_claims::protocols::field_inline::geometry::spartan::FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUTS;
    use jolt_claims::protocols::field_inline::FieldInlinePolynomialId;
    use jolt_claims::OutputClaims;
    use jolt_crypto::{Bn254G1, Pedersen};
    use jolt_dory::DoryScheme;
    use jolt_field::Fr;
    use jolt_poly::Polynomial;
    use jolt_transcript::{prover_transcript, Keccak, ProverState};
    use jolt_verifier::stages::stage2::product_tau_low;
    use jolt_witness::{JoltWitnessOracle as _, TraceBackend};

    use super::*;
    use crate::stages::field_inline_fixtures::{field_arithmetic_backend, LOG_T};

    fn round_trip(trace_backend: TraceBackend) {
        let witness = trace_backend.with_field_inline().unwrap();
        let backend = crate::stages::field_inline_fixtures::reference_backend();
        let mut context = backend.with_witness(&witness);
        let mode = ProofMode::<Pedersen<Bn254G1>>::new(None).unwrap();
        let mut prover_state = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage1-field-inline"),
            b"",
        );
        let out = prove_stage1::<Fr, DoryScheme, Pedersen<Bn254G1>, ProverState<Keccak>>(
            &mut context,
            &mode,
            LOG_T,
            &mut prover_state,
        )
        .unwrap();

        let field_inline_outer = &out.claims.outer.outer_remainder.field_inline;

        // The appendage values are honest evaluations: each field-inline cycle-domain
        // column's MLE at the stage-1 cycle binding (`tau_low`, the point
        // stage 2's field-inline wiring consumes).
        let tau_low = product_tau_low(&out.clear_output.remainder_point(), LOG_T).unwrap();
        let field_inline_oracle = witness.field_inline().unwrap();
        for (polynomial, value) in FIELD_INLINE_SPARTAN_OUTER_R1CS_INPUTS
            .into_iter()
            .zip(OutputClaims::opening_values(field_inline_outer))
        {
            let table = field_inline_oracle
                .oracle_table(FieldInlinePolynomialId::Virtual(polynomial))
                .unwrap();
            assert_eq!(Polynomial::<Fr>::new(table).evaluate(&tau_low), value);
        }

        let mut transcript = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage1-field-inline"),
            b"",
        );
        twins::replay_stage1(&mut transcript, &out);

        assert_eq!(
            transcript.verifier_message::<[u8; 32]>(),
            prover_state.verifier_message::<[u8; 32]>()
        );
    }

    #[test]
    fn field_arithmetic_stage1_round_trips_the_composed_verifier() {
        round_trip(field_arithmetic_backend());
    }
}

/// ZK with field-inline enabled: the committed stage-1 shell and the verifier replay. Mirrors
/// `blindfold.rs`'s hard transcript check at stage scope — the replay runs
/// `stage1::verify`'s zk body over its public constituents (the tau draw,
/// `uniskip::verify_zk`, the batch `verify_zk`) and must land on the
/// prover's forward transcript bytes.
#[cfg(all(test, feature = "field-inline", feature = "zk", not(feature = "akita")))]
#[expect(clippy::unwrap_used, reason = "test module")]
mod field_inline_zk {
    use common::constants::MAX_BLINDFOLD_GENERATORS;
    use common::jolt_device::JoltDevice;
    use jolt_crypto::{Bn254G1, Pedersen, PedersenSetup};
    use jolt_dory::DoryScheme;
    use jolt_field::Fr;
    use jolt_transcript::{prover_transcript, Keccak, ProverState};
    use jolt_verifier::stages::uniskip::{self, UniskipParams};
    use jolt_verifier::stages::PrecommittedSchedule;
    use jolt_verifier::CheckedInputs;

    use super::*;
    use crate::stages::field_inline_fixtures::{field_arithmetic_backend, ENTRY, LOG_T};

    const CAPACITY: usize = MAX_BLINDFOLD_GENERATORS;

    #[test]
    fn committed_stage1_shell_carries_the_composed_rows_and_replays() {
        let witness = field_arithmetic_backend().with_field_inline().unwrap();
        let backend = crate::stages::field_inline_fixtures::reference_backend();
        let mut context = backend.with_witness(&witness);
        let setup = PedersenSetup::new(vec![Bn254G1::default(); CAPACITY], Bn254G1::default());
        let mode = ProofMode::<Pedersen<Bn254G1>>::new(Some(&setup)).unwrap();
        let mut prover_state = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage1-field-inline-zk"),
            b"",
        );
        let out = prove_stage1::<Fr, DoryScheme, Pedersen<Bn254G1>, ProverState<Keccak>>(
            &mut context,
            &mode,
            LOG_T,
            &mut prover_state,
        )
        .unwrap();

        // The committed shell carries the composed 51 output-claim values
        // (46 common openings + five field value/product openings), row-committed in
        // capacity-sized chunks — the shape the verifier's
        // `composed_output_claim_count` check derives.
        let total: usize = out
            .committed_witness
            .output_claim_rows
            .iter()
            .map(Vec::len)
            .sum();
        assert_eq!(total, 51);
        let row_lens: Vec<usize> = out
            .committed_witness
            .output_claim_rows
            .iter()
            .map(Vec::len)
            .collect();
        let expected_row_lens: Vec<usize> = {
            let mut remaining = 51usize;
            let mut lens = Vec::new();
            while remaining > 0 {
                let take = remaining.min(CAPACITY);
                lens.push(take);
                remaining -= take;
            }
            lens
        };
        assert_eq!(row_lens, expected_row_lens);
        let committed = out.sumcheck_proof.as_committed().unwrap();
        assert_eq!(
            committed.output_claims.commitments.len(),
            51usize.div_ceil(CAPACITY)
        );

        let checked = CheckedInputs {
            public_io: JoltDevice::default(),
            zk: true,
            trace_length: 1 << LOG_T,
            ram_K: 1 << 4,
            entry_address: ENTRY,
            preprocessing_digest: [0u8; 32],
            write_protected_word_intervals: Vec::new(),
            untrusted_advice_commitment_present: false,
            trusted_advice_commitment_present: false,
            vc_capacity: Some(CAPACITY),
            precommitted: PrecommittedSchedule {
                trusted_advice: None,
                untrusted_advice: None,
                bytecode: None,
                program_image: None,
            },
        };
        let mut transcript = prover_transcript::<Keccak>(
            &jolt_transcript::protocol_tag(b"stage1-field-inline-zk"),
            b"",
        );
        let tau = draw_spartan_outer_tau(&mut transcript, LOG_T).unwrap();
        let uniskip_step = uniskip::verify_zk(
            &checked,
            &out.uniskip_proof,
            &UniskipParams::spartan_outer(),
            &mut transcript,
        )
        .unwrap();
        let sumchecks = Stage1BatchSumchecks {
            outer_remainder: OuterRemainder::new(
                SpartanOuterDimensions::rv64(LOG_T),
                tau,
                uniskip_step.challenge,
            ),
        };
        let _consistency = sumchecks
            .verify_zk(&out.sumcheck_proof, &mut transcript)
            .unwrap();

        assert_eq!(
            transcript.verifier_message::<[u8; 32]>(),
            prover_state.verifier_message::<[u8; 32]>()
        );
    }
}
