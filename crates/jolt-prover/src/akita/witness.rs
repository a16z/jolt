//! Akita advice and direct committed-program objects.

use jolt_claims::protocols::jolt::lattice::packing::{
    advice_packing_plan, PrecommittedPackingPlan, PrefixPackedObjectPlan,
};
use jolt_claims::protocols::jolt::{JoltAdviceKind, TracePolynomialOrder};
use jolt_field::{JoltField, Ring};
use jolt_openings::{CommitmentScheme, TransparentObjectSetup};
use jolt_poly::Polynomial;
use jolt_program::preprocess::JoltProgramPreprocessing;

use crate::ProverError;

/// One advice-word commitment object: one field coefficient per
/// canonical little-endian `u64`, embedded in slot zero when Akita's dense
/// schedule floor exceeds the logical word arity.
pub struct AdviceObject<PCS: CommitmentScheme> {
    pub plan: PrefixPackedObjectPlan,
    pub commitment: PCS::Output,
    pub hint: PCS::OpeningHint,
}

/// Builds the canonical zero-padded advice-word commitment. The setup
/// is derived from the application-owned immutable setup context plus the
/// public advice shape (the setup is transparent).
pub fn commit_advice<PCS>(
    setup_context: &PCS::SetupContext,
    kind: JoltAdviceKind,
    advice_bytes: &[u8],
    max_advice_bytes: usize,
) -> Result<AdviceObject<PCS>, ProverError<PCS::Field>>
where
    PCS: CommitmentScheme + TransparentObjectSetup,
{
    let words = common::advice::canonical_advice_words(advice_bytes, max_advice_bytes)
        .map_err(commit_failed)?;
    let word_vars = words.len().ilog2() as usize;
    let plan = advice_packing_plan(kind, word_vars).map_err(commit_failed)?;
    let physical_vars = plan.packing().packed_num_vars();
    let (setup, _) =
        PCS::transparent_object_setup(setup_context, physical_vars, plan.layout_digest())
            .map_err(commit_failed)?;
    let mut evaluations = vec![PCS::Field::default(); 1usize << physical_vars];
    for (evaluation, word) in evaluations.iter_mut().zip(words) {
        *evaluation = PCS::Field::from_u64(word);
    }
    let polynomial = Polynomial::new(evaluations);
    let (commitment, hint) = PCS::commit(&polynomial, &setup).map_err(commit_failed)?;
    Ok(AdviceObject {
        plan,
        commitment,
        hint,
    })
}

fn commit_failed<F: JoltField>(error: impl ToString) -> ProverError<F> {
    ProverError::Verifier(
        jolt_verifier::VerifierError::FinalOpeningVerificationFailed {
            reason: error.to_string(),
        },
    )
}

/// One direct bounded-dense committed-program object.
#[derive(Clone)]
pub struct DirectProgramObject<PCS: CommitmentScheme> {
    pub plan: PrefixPackedObjectPlan,
    pub commitment: PCS::Output,
    pub hint: PCS::OpeningHint,
}

/// The precommitted direct program objects in canonical order: whole bytecode
/// followed by the program image. Built once at preprocessing
/// time and retained in
/// [`crate::CommittedProgramProverData`], so proving consumes the objects
/// directly.
#[derive(Clone)]
pub struct DirectProgramObjects<PCS: CommitmentScheme> {
    pub bytecode: DirectProgramObject<PCS>,
    pub program_image: DirectProgramObject<PCS>,
}

impl<PCS: CommitmentScheme> DirectProgramObjects<PCS> {
    pub fn objects(&self) -> impl Iterator<Item = &DirectProgramObject<PCS>> {
        self.ordered_objects().into_iter()
    }

    pub(super) fn ordered_objects(&self) -> [&DirectProgramObject<PCS>; 2] {
        [&self.bytecode, &self.program_image]
    }
}

/// Assembles and commits the whole bytecode and program-image object.
pub(super) fn commit_direct_program<PCS>(
    setup_context: &PCS::SetupContext,
    program: &JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
    plan: &PrecommittedPackingPlan,
) -> Result<DirectProgramObjects<PCS>, ProverError<PCS::Field>>
where
    PCS: CommitmentScheme + TransparentObjectSetup,
{
    let bytecode_vars = plan.bytecode.packing().packed_num_vars();
    let image_vars = plan.program_image.packing().packed_num_vars();
    let bytecode_setup =
        PCS::transparent_object_setup(setup_context, bytecode_vars, plan.bytecode.layout_digest())
            .map_err(commit_failed)?
            .0;
    let image_setup = if image_vars == bytecode_vars {
        PCS::retag_transparent_object_setup(&bytecode_setup, plan.program_image.layout_digest())
    } else {
        PCS::transparent_object_setup(
            setup_context,
            image_vars,
            plan.program_image.layout_digest(),
        )
    }
    .map_err(commit_failed)?
    .0;
    let commit = |object_plan: &PrefixPackedObjectPlan,
                  setup: &PCS::ProverSetup,
                  mut evaluations: Vec<PCS::Field>|
     -> Result<DirectProgramObject<PCS>, ProverError<PCS::Field>> {
        evaluations.resize(
            1usize << object_plan.packing().packed_num_vars(),
            PCS::Field::default(),
        );
        let witness = Polynomial::new(evaluations);
        let (commitment, hint) = PCS::commit(&witness, setup).map_err(commit_failed)?;
        Ok(DirectProgramObject {
            plan: object_plan.clone(),
            commitment,
            hint,
        })
    };
    commit_direct_objects(program, trace_order, plan, |index, plan, evaluations| {
        let setup = if index == 0 {
            &bytecode_setup
        } else {
            &image_setup
        };
        commit(plan, setup, evaluations)
    })
}

pub(super) fn commit_direct_objects<PCS: CommitmentScheme>(
    program: &JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
    plan: &PrecommittedPackingPlan,
    mut commit: impl FnMut(
        usize,
        &PrefixPackedObjectPlan,
        Vec<PCS::Field>,
    ) -> Result<DirectProgramObject<PCS>, ProverError<PCS::Field>>,
) -> Result<DirectProgramObjects<PCS>, ProverError<PCS::Field>> {
    let bytecode_coeffs = jolt_kernels::committed_program::build_committed_bytecode_coeffs(
        &program.bytecode.bytecode,
        trace_order,
    )
    .map_err(commit_failed)?;
    let bytecode = commit(0, &plan.bytecode, bytecode_coeffs)?;
    let image_words =
        jolt_kernels::committed_program::program_image_words_padded(&program.ram.bytecode_words);
    let program_image = commit(
        1,
        &plan.program_image,
        image_words.into_iter().map(PCS::Field::from_u64).collect(),
    )?;
    Ok(DirectProgramObjects {
        bytecode,
        program_image,
    })
}
