//! Polynomial commitment scheme (PCS) trait hierarchy.
//!
//! [`VerifierCommitmentScheme`] defines opening verification for multilinear
//! polynomials. [`CommitmentScheme`] adds setup, commitment, and proof generation.

use std::{borrow::Cow, fmt::Debug, marker::PhantomData};

use jolt_crypto::{Commitment, HomomorphicCommitment};
use jolt_field::{JoltField, Ring, Zero};
use jolt_poly::{MultilinearPoly, Point, Polynomial, RlcSource, HIGH_TO_LOW};
use jolt_transcript::{Encoding, FieldTranscript, ProverState, VerifierState};
use serde::{de::DeserializeOwned, Serialize};
use spongefish::DuplexSpongeInterface;

use crate::claims::{VerifierOpeningClaim, VerifierRlcClaims, ZkEvaluationClaim};
use crate::error::OpeningsError;
use crate::EvaluationClaim;

/// Self-describing metadata a group commitment carries: the backend flavor,
/// the protocol-owned layout digest binding the ordered member identities,
/// and the committed dimensions. A verifier enforces these against its
/// protocol-derived expectations before dispatching a native batch opening.
pub trait GroupCommitmentMetadata {
    fn is_one_hot_backend(&self) -> bool;
    fn layout_digest(&self) -> [u8; 32];
    fn num_vars(&self) -> usize;
    fn poly_count(&self) -> usize;
    fn one_hot_k(&self) -> usize;
}

/// Shape metadata for a verifier-owned commitment-group setup, enforced
/// against the commitment's declared dimensions before a native batch
/// opening.
pub trait GroupSetupMetadata {
    fn max_num_vars(&self) -> usize;
    fn max_num_polys_per_commitment_group(&self) -> usize;
    /// Total number of polynomials admitted across every group in one native
    /// opening. For ordinary single-group schemes this is identical to the
    /// group-local limit.
    fn max_total_batch_polys(&self) -> usize {
        self.max_num_polys_per_commitment_group()
    }
    fn default_layout_digest(&self) -> [u8; 32];
    fn one_hot_k(&self) -> usize;
    /// A view for verifying a final group of this shape. The default returns
    /// the original setup and leaves shape checks to the caller. Akita checks
    /// even a singleton and may omit key-loading data from a prepared view.
    /// Persist the original setup for later use.
    fn for_shape(
        &self,
        _num_vars: usize,
        _num_polys: usize,
        _layout_digest: [u8; 32],
    ) -> Option<Cow<'_, Self>>
    where
        Self: Clone,
    {
        Some(Cow::Borrowed(self))
    }
    /// Number of witness chunks selected by the one-hot setup.
    fn one_hot_num_chunks(&self) -> usize;
    /// Number of leading folding levels using those witness chunks.
    fn one_hot_num_chunked_levels(&self) -> usize;
}

/// Verifies that a committed multilinear polynomial evaluates to a claimed value.
pub trait VerifierCommitmentScheme: Commitment {
    type Field: JoltField;
    type Proof: Clone + Debug + Eq + Send + Sync + 'static + Serialize + DeserializeOwned;
    type VerifierSetup: Clone + Send + Sync + Serialize + DeserializeOwned;

    /// Per-verification state, separate from reusable keys and proof transport.
    /// The default context must perform complete verification. Backends without
    /// additional verification state use `()`.
    type VerificationContext<'a>: Default;

    /// Tells this instantiation apart from the others of its scheme, such as
    /// the same scheme over a second curve. A protocol hashes it after the
    /// domain of a digest that two instantiations would otherwise share
    /// because their inputs encode to the same bytes. An empty tag adds
    /// nothing to the preimage, so an instantiation whose digests must not
    /// change keeps it empty. Otherwise ASCII graphic bytes, so a protocol
    /// can hash it unframed before data that never starts with such a byte.
    /// Nothing here checks the bytes: jolt-verifier's preprocessing digest
    /// does, in a const block evaluated when it is compiled for the scheme.
    /// A prover scheme and the verifier-only scheme that checks its proofs
    /// share one tag.
    const INSTANCE_TAG: &'static [u8];

    /// Key load: build whatever a verifier setup needs before its first
    /// verification, so verification itself derives nothing. Called once when
    /// verifier preprocessing is constructed or deserialized.
    fn prepare_verifier_setup(_setup: &Self::VerifierSetup) -> Result<(), OpeningsError> {
        Ok(())
    }

    /// Verification: reject a setup that was not prepared at key load before
    /// any proof work. Never derives setup state.
    fn check_verifier_setup_prepared(_setup: &Self::VerifierSetup) -> Result<(), OpeningsError> {
        Ok(())
    }

    fn verify(
        commitment: &Self::Output,
        point: &[Self::Field],
        eval: Self::Field,
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError>;
}

/// Commits to a multilinear polynomial and proves its evaluation at a point.
pub trait CommitmentScheme: VerifierCommitmentScheme {
    type ProverSetup: Clone + Send + Sync;

    /// Auxiliary data from commit reused during opening (e.g. Dory row commitments).
    type OpeningHint: Clone + Send + Sync + Default;

    type SetupParams;

    fn setup(
        params: Self::SetupParams,
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError>;

    fn verifier_setup(prover_setup: &Self::ProverSetup) -> Self::VerifierSetup;

    fn commit<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError>;

    fn open<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        point: &[Self::Field],
        eval: Self::Field,
        setup: &Self::ProverSetup,
        hint: Option<Self::OpeningHint>,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::Proof, OpeningsError>;

    /// Commits a group of polynomials as one commitment object whose members
    /// are opened together at a shared point. Only schemes
    /// with a native commitment group (e.g. Akita's one-hot flavor) support
    /// this; `layout_digest` is the protocol-owned digest binding the ordered
    /// member identities.
    fn commit_batch(
        _polynomials: &[&dyn MultilinearPoly<Self::Field>],
        _layout_digest: [u8; 32],
        _setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        Err(OpeningsError::InvalidBatch(
            "this commitment scheme has no native commitment group".to_owned(),
        ))
    }
}

/// Verifies an opening of zero or more independently committed groups and a final
/// commitment group, in one proof that runs inside the caller's Fiat-Shamir
/// state. The caller must bind every commitment before the challenges that
/// depend on it.
pub trait VerifierGroupBatchOpening: VerifierCommitmentScheme {
    /// The sponge the caller's transcript must run on.
    type Sponge: DuplexSpongeInterface;
    /// A verifier acceptance that still needs [`Self::check_eof`].
    type PendingEof;

    /// Verifies the batch at the groups' local points. The caller must stop on
    /// an error, and pass its transcript to [`Self::check_eof`] after its own
    /// last message. `Ok` alone does not mean the batch was accepted.
    fn verify_batch(
        setup: &Self::VerifierSetup,
        groups: &[TaggedGroupOpeningClaim<Self::Field, Self::Output>],
        final_group: &GroupOpeningClaim<Self::Field, Self::Output>,
        proof: &Self::Proof,
        transcript: &mut VerifierState<'_, Self::Sponge>,
        context: &mut Self::VerificationContext<'_>,
    ) -> Result<Self::PendingEof, OpeningsError>;

    /// Completes a verification: checks that the whole argument string was
    /// read.
    fn check_eof(
        pending: Self::PendingEof,
        transcript: VerifierState<'_, Self::Sponge>,
    ) -> Result<(), OpeningsError>;
}

/// Proves a group batch opening inside the caller's Fiat-Shamir state.
/// The prover writes messages to the caller's argument string and draws
/// challenges from the caller's sponge.
pub trait GroupBatchOpening: CommitmentScheme + VerifierGroupBatchOpening {
    /// Proves the batch using the retained commit-time state.
    // TODO(#1782): fold the retained-state contract into a first-class
    // committed-object type on this trait instead of the `OpeningHint`
    // side-channel.
    fn prove_batch(
        setup: &Self::ProverSetup,
        groups: Vec<GroupOpeningWithHint<Self::Field, Self::Output, Self::OpeningHint>>,
        final_group: GroupOpeningClaim<Self::Field, Self::Output>,
        final_hint: Self::OpeningHint,
        transcript: &mut ProverState<Self::Sponge>,
    ) -> Result<Self::Proof, OpeningsError>;
}

/// Transparent derivation of a singleton commitment-object setup from an
/// immutable application-owned context plus the object's public shape.
/// Prover and verifier use the exact catalog admitted by that context; packed
/// objects need no per-object setup ceremony or transport.
pub trait TransparentObjectSetup: CommitmentScheme {
    type SetupContext: Send + Sync;

    fn transparent_object_setup(
        context: &Self::SetupContext,
        num_vars: usize,
        layout_digest: [u8; 32],
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError>;

    /// Commit under the default transparent object's coefficient contract for a
    /// later native group-batch opening on `setup`. Backends may retain the
    /// source on the eventual opening owner and consume its evaluation buffer.
    /// `values` is a prefix of a `2^num_vars` table; omitted evaluations are zero.
    /// Preprocessing must admit this object's arity and coefficient bound.
    fn commit_bounded_object(
        setup: &Self::ProverSetup,
        num_vars: usize,
        mut values: Vec<Self::Field>,
        layout_digest: [u8; 32],
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        let domain_len = u32::try_from(num_vars)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift))
            .ok_or_else(|| OpeningsError::InvalidBatch("object domain overflows usize".into()))?;
        if values.len() > domain_len {
            return Err(OpeningsError::InvalidBatch(
                "object prefix exceeds its domain".into(),
            ));
        }
        let (object_setup, _) = Self::transparent_object_setup(
            Self::transparent_setup_context(setup),
            num_vars,
            layout_digest,
        )?;
        values.resize(domain_len, Self::Field::zero());
        Self::commit(&Polynomial::new(values), &object_setup)
    }

    /// Commit an arbitrary field-valued object for a later native group-batch opening.
    /// Its source bound is independent of the default object setup's bound.
    /// The object arity must have been admitted and prepared by preprocessing.
    fn commit_full_width_object<P: MultilinearPoly<Self::Field> + ?Sized>(
        setup: &Self::ProverSetup,
        poly: &P,
        layout_digest: [u8; 32],
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError>;

    /// Return the immutable context that admitted `setup`, for objects created
    /// later in the same preprocessing/proving run.
    fn transparent_setup_context(setup: &Self::ProverSetup) -> &Self::SetupContext;

    /// Reuses an object's backend setup for another layout at the same arity.
    fn retag_transparent_object_setup(
        setup: &Self::ProverSetup,
        layout_digest: [u8; 32],
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError>;
}

/// A scheme whose commitment map is linear: if `C_i` commits to `f_i`, then
/// [`HomomorphicCommitment::combine`] of the `C_i` with scalars `s_i` commits
/// to `Σ s_i · f_i`, and [`VerifierCommitmentScheme::verify`] checks openings
/// of that combined commitment. A random linear combination of opening claims
/// therefore reduces to one opening.
///
/// The implementing scheme asserts this; no type enforces it. A linear
/// `Output` alone does not suffice: a lattice commitment is linear, but a
/// combination with full-field scalars leaves the norm bound its openings
/// require.
pub trait VerifierAdditivelyHomomorphic: VerifierCommitmentScheme
where
    Self::Output: HomomorphicCommitment<Self::Field>,
{
}

/// Opens linear combinations of commitments for a
/// [`VerifierAdditivelyHomomorphic`] scheme.
pub trait AdditivelyHomomorphic: CommitmentScheme + VerifierAdditivelyHomomorphic
where
    Self::Output: HomomorphicCommitment<Self::Field>,
{
    /// Combines commit-time hints into the hint for opening the commitment
    /// that [`HomomorphicCommitment::combine`] forms from the same scalars.
    fn combine_hints(hints: Vec<Self::OpeningHint>, scalars: &[Self::Field]) -> Self::OpeningHint;
}

/// Incremental commitment without full materialization, plus the one-hot
/// column-major and primitive-typed feed paths used by the streaming prover.
pub trait StreamingCommitment: CommitmentScheme {
    type PartialCommitment: Clone + Send + Sync;
    type OneHotChunkCommitment: Clone + Send + Sync;
    type OneHotStreamContext: Send + Sync;

    fn begin(setup: &Self::ProverSetup) -> Self::PartialCommitment;

    fn feed(
        partial: &mut Self::PartialCommitment,
        chunk: &[Self::Field],
        setup: &Self::ProverSetup,
    );

    fn finish(partial: Self::PartialCommitment, setup: &Self::ProverSetup) -> Self::Output;

    fn feed_zeros(
        partial: &mut Self::PartialCommitment,
        row_width: usize,
        rows: usize,
        setup: &Self::ProverSetup,
    ) {
        if rows == 0 {
            return;
        }
        let row = vec![Self::Field::from_u64(0); row_width];
        for _ in 0..rows {
            Self::feed(partial, &row, setup);
        }
    }

    fn feed_u64(partial: &mut Self::PartialCommitment, chunk: &[u64], setup: &Self::ProverSetup) {
        let values: Vec<Self::Field> = chunk
            .iter()
            .copied()
            .map(<Self::Field as Ring>::from_u64)
            .collect();
        Self::feed(partial, &values, setup);
    }

    fn feed_i128(partial: &mut Self::PartialCommitment, chunk: &[i128], setup: &Self::ProverSetup) {
        let values: Vec<Self::Field> = chunk
            .iter()
            .copied()
            .map(<Self::Field as Ring>::from_i128)
            .collect();
        Self::feed(partial, &values, setup);
    }

    /// Feed a batch of consecutive `row_width`-wide rows, with values
    /// produced by `value` per flat index (`count` a multiple of
    /// `row_width`) — equivalent to calling [`feed_i128`](Self::feed_i128)
    /// on each window in order. Each row's commitment is independent and
    /// only the append order is sequenced, so schemes may override this to
    /// compute the windows in parallel; the closure lets callers feed
    /// straight off a packed source without staging the whole batch.
    fn feed_i128_rows_with(
        partial: &mut Self::PartialCommitment,
        value: impl Fn(usize) -> i128 + Sync,
        count: usize,
        row_width: usize,
        setup: &Self::ProverSetup,
    ) {
        let mut row = Vec::with_capacity(row_width);
        for base in (0..count).step_by(row_width) {
            row.clear();
            row.extend((base..base + row_width).map(&value));
            Self::feed_i128(partial, &row, setup);
        }
    }

    fn begin_one_hot_column_major_stream(
        setup: &Self::ProverSetup,
        row_width: usize,
    ) -> Self::OneHotStreamContext;

    fn process_one_hot_chunk(
        context: &mut Self::OneHotStreamContext,
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunk: &[Option<usize>],
    ) -> Self::OneHotChunkCommitment;

    /// Process a batch of consecutive `chunk_width`-column one-hot chunks,
    /// with hot addresses produced by `hot_address` per flat index —
    /// equivalent to calling
    /// [`process_one_hot_chunk`](Self::process_one_hot_chunk) on each window
    /// in order and collecting the results. Chunk commitments are
    /// independent, so schemes may override this to compute the windows in
    /// parallel; the closure lets callers feed straight off a packed source
    /// without staging the whole batch.
    fn process_one_hot_chunks_with(
        context: &mut Self::OneHotStreamContext,
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        hot_address: impl Fn(usize) -> Option<usize> + Sync,
        count: usize,
        chunk_width: usize,
    ) -> Vec<Self::OneHotChunkCommitment> {
        let mut chunk = Vec::with_capacity(chunk_width);
        (0..count)
            .step_by(chunk_width)
            .map(|base| {
                chunk.clear();
                chunk.extend((base..(base + chunk_width).min(count)).map(&hot_address));
                Self::process_one_hot_chunk(context, setup, one_hot_k, &chunk)
            })
            .collect()
    }

    fn finish_with_hint(
        partial: Self::PartialCommitment,
        setup: &Self::ProverSetup,
    ) -> (Self::Output, Self::OpeningHint) {
        (Self::finish(partial, setup), Self::OpeningHint::default())
    }

    fn finish_one_hot_column_major_chunks(
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunks: &[Self::OneHotChunkCommitment],
    ) -> (Self::Output, Self::OpeningHint);
}

/// Opening proofs that hide the evaluation behind a commitment.
///
/// Two commitments with different subjects are in play. The inherited
/// [`Commitment::Output`](jolt_crypto::Commitment) commits to the
/// *polynomial* — it is what the verifier already holds when an opening
/// starts. [`HidingCommitment`](Self::HidingCommitment) commits to the
/// *evaluation value* at the opening point (e.g. Dory's `y_com`): instead of
/// revealing the cleartext evaluation, the opening proof binds it inside this
/// commitment. That is why [`verify_zk`](Self::verify_zk) takes no `eval`
/// argument and returns the hiding commitment — downstream protocol layers
/// (e.g. BlindFold) verify relations over the still-hidden evaluation.
pub trait VerifierZkOpeningScheme: VerifierCommitmentScheme {
    /// Commitment to the evaluation value that an opening proof binds
    /// internally, in contrast to `Output`, which commits to the polynomial.
    type HidingCommitment: Clone
        + Debug
        + Eq
        + Send
        + Sync
        + 'static
        + Serialize
        + DeserializeOwned
        + Encoding;

    /// Verify a ZK opening proof and return the hiding commitment to the
    /// evaluation that the proof binds internally.
    fn verify_zk(
        commitment: &Self::Output,
        point: &[Self::Field],
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::HidingCommitment, OpeningsError>;
}

/// Creates hiding polynomial commitments and proves openings of them.
pub trait ZkOpeningScheme: CommitmentScheme + VerifierZkOpeningScheme {
    type Blind: Clone + Send + Sync;

    /// Commit in the scheme's ZK/hiding mode.
    fn commit_zk<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError>;

    /// Open a ZK/hiding commitment using the opening hint returned by
    /// [`commit_zk`](Self::commit_zk).
    #[expect(
        clippy::type_complexity,
        reason = "ZK openings return the native proof, hiding commitment, and blind"
    )]
    fn open_zk<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        point: &[Self::Field],
        eval: Self::Field,
        setup: &Self::ProverSetup,
        hint: Self::OpeningHint,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(Self::Proof, Self::HidingCommitment, Self::Blind), OpeningsError>;
}

/// Hiding/ZK finish paths for streaming commitments whose ZK commitment mode
/// is distinct from the transparent streaming path.
pub trait ZkStreamingCommitment: StreamingCommitment + ZkOpeningScheme {
    fn finish_zk_with_hint(
        partial: Self::PartialCommitment,
        setup: &Self::ProverSetup,
    ) -> (Self::Output, Self::OpeningHint);

    fn finish_zk_one_hot_column_major_chunks(
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunks: &[Self::OneHotChunkCommitment],
    ) -> (Self::Output, Self::OpeningHint);
}

/// Batch opening protocol selected by a small marker adapter.
///
/// The prover-side inputs are deliberately split into three parameters with
/// distinct roles:
///
/// - [`Statement`](Self::Statement) is the public input both sides agree on:
///   the opening claims plus the commitments they refer to. Its shape is
///   scheme-specific — [`HomomorphicBatch`] carries one commitment per claim.
///   The batch does not bind the commitments or the opening point itself; it
///   absorbs at most the claimed values before drawing the batching challenge.
///   The caller must have absorbed every commitment into `transcript` and
///   derived the opening point from it before calling `prove_batch` or
///   `verify_batch`, or the challenge is independent of the commitments and a
///   prover can pick one after seeing it. In Jolt, `absorb_commitments` in
///   `jolt-verifier` and the stage 1–7 sumcheck challenges pin this before
///   stage 8.
/// - [`Polynomials`](Self::Polynomials) are the borrowed prover-side
///   polynomial sources backing the statement; the verifier never sees them.
/// - [`Hints`](Self::Hints) are the commit-time auxiliary data
///   ([`CommitmentScheme::OpeningHint`]) the PCS reuses when opening.
pub trait BatchOpeningScheme {
    type Field: JoltField;
    type ProverSetup;
    type VerifierSetup;
    /// Public opening claims plus the commitments they refer to. Not
    /// transcript-bound by the batch; see the trait docs for the caller's
    /// obligation.
    type Statement;
    /// Borrowed prover-side polynomial sources backing the statement.
    type Polynomials<'a>
    where
        Self: 'a;
    /// Commit-time auxiliary data reused by the PCS when opening.
    type Hints;
    type Proof;

    fn prove_batch<'a, T>(
        setup: &Self::ProverSetup,
        statement: Self::Statement,
        polynomials: Self::Polynomials<'a>,
        hints: Self::Hints,
        transcript: &mut T,
    ) -> Result<Self::Proof, OpeningsError>
    where
        Self: 'a,
        T: FieldTranscript<Self::Field>;

    fn verify_batch<T>(
        setup: &Self::VerifierSetup,
        statement: &Self::Statement,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<Self::Field>;
}

/// The prover-side outputs of a hiding batch opening: the native proof, the
/// hiding commitment binding the joint evaluation, that commitment's blind,
/// and the joint evaluation itself (`Σ γⁱ · evalᵢ`) — the last two are the
/// secrets a downstream ZK layer (BlindFold's final-opening binding) opens
/// the hiding commitment with.
pub struct ZkBatchOpening<S: ZkBatchOpeningScheme + ?Sized> {
    pub proof: S::Proof,
    pub hiding_commitment: S::HidingCommitment,
    pub blind: S::Blind,
    pub joint_evaluation: S::Field,
}

/// ZK same-point batching for schemes with native hiding openings.
///
/// The cleartext evaluations are not part of the public statement — the
/// proof binds them behind a hiding commitment — so the prover supplies them
/// as a separate `evaluations` argument alongside the polynomial sources and
/// hints.
pub trait ZkBatchOpeningScheme: BatchOpeningScheme {
    type Commitment;
    type HidingCommitment;
    type Blind;

    fn prove_batch_zk<'a, T>(
        setup: &Self::ProverSetup,
        point: Point<HIGH_TO_LOW, Self::Field>,
        commitments: Vec<Self::Commitment>,
        polynomials: Self::Polynomials<'a>,
        hints: Self::Hints,
        evaluations: Vec<Self::Field>,
        transcript: &mut T,
    ) -> Result<ZkBatchOpening<Self>, OpeningsError>
    where
        Self: 'a,
        T: FieldTranscript<Self::Field>;

    fn verify_batch_zk<T>(
        setup: &Self::VerifierSetup,
        point: Point<HIGH_TO_LOW, Self::Field>,
        commitments: Vec<Self::Commitment>,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<Self::HidingCommitment, OpeningsError>
    where
        T: FieldTranscript<Self::Field>;
}

// Batching strategies are zero-sized marker types rather than impls on the
// PCS itself: one PCS can support several strategies, and Rust cannot
// disambiguate two blanket `impl BatchOpeningScheme for PCS` impls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HomomorphicBatch<PCS>(PhantomData<PCS>);

type HomomorphicRlcSource<'a, F> = RlcSource<F, &'a (dyn MultilinearPoly<F> + 'a)>;

impl<PCS> BatchOpeningScheme for HomomorphicBatch<PCS>
where
    PCS: AdditivelyHomomorphic,
    PCS::Output: HomomorphicCommitment<PCS::Field>,
{
    type Field = PCS::Field;
    type ProverSetup = PCS::ProverSetup;
    type VerifierSetup = PCS::VerifierSetup;
    type Statement = Vec<VerifierOpeningClaim<PCS::Field, PCS::Output>>;
    type Polynomials<'a>
        = Vec<&'a (dyn MultilinearPoly<PCS::Field> + 'a)>
    where
        Self: 'a;
    type Hints = Vec<PCS::OpeningHint>;
    type Proof = PCS::Proof;

    #[tracing::instrument(
        skip_all,
        name = "HomomorphicBatch::prove_batch",
        fields(claims = claims.len())
    )]
    fn prove_batch<'a, T>(
        setup: &Self::ProverSetup,
        claims: Self::Statement,
        polynomials: Self::Polynomials<'a>,
        hints: Self::Hints,
        transcript: &mut T,
    ) -> Result<Self::Proof, OpeningsError>
    where
        Self: 'a,
        T: FieldTranscript<Self::Field>,
    {
        let statement = HomomorphicBatchStatement::new(&claims)?;
        if polynomials.len() != statement.claims.len() || hints.len() != statement.claims.len() {
            return Err(OpeningsError::InvalidBatch(format!(
                "{} polynomials and {} hints do not match claim count {}",
                polynomials.len(),
                hints.len(),
                statement.claims.len()
            )));
        }

        transcript.append(&statement);
        let scalars = transcript.challenge_powers(statement.claims.len())?;
        let joint_eval = statement.joint_eval(&scalars);
        let joint_polynomial =
            Self::combine_polynomials(polynomials, &scalars, statement.point.len())?;
        let combined_hint = PCS::combine_hints(hints, &scalars);
        let proof = PCS::open(
            &joint_polynomial,
            statement.point.as_slice(),
            joint_eval,
            setup,
            Some(combined_hint),
            transcript,
        )?;
        transcript.append(&EvaluationClaim::new(statement.point.clone(), joint_eval));
        Ok(proof)
    }

    fn verify_batch<T>(
        setup: &Self::VerifierSetup,
        claims: &Self::Statement,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<Self::Field>,
    {
        let statement = HomomorphicBatchStatement::new(claims)?;
        transcript.append(&statement);
        let scalars = transcript.challenge_powers(statement.claims.len())?;
        let joint_eval = statement.joint_eval(&scalars);
        let commitments = statement.commitments();
        let joint_commitment = PCS::Output::combine(&commitments, &scalars);
        PCS::verify(
            &joint_commitment,
            statement.point.as_slice(),
            joint_eval,
            proof,
            setup,
            transcript,
        )?;
        transcript.append(&EvaluationClaim::new(statement.point.clone(), joint_eval));
        Ok(())
    }
}

impl<PCS> HomomorphicBatch<PCS>
where
    PCS: AdditivelyHomomorphic,
    PCS::Output: HomomorphicCommitment<PCS::Field>,
{
    fn combine_polynomials<'a>(
        polynomials: Vec<&'a (dyn MultilinearPoly<PCS::Field> + 'a)>,
        scalars: &[PCS::Field],
        point_len: usize,
    ) -> Result<HomomorphicRlcSource<'a, PCS::Field>, OpeningsError> {
        for polynomial in &polynomials {
            if polynomial.num_vars() != point_len {
                return Err(OpeningsError::InvalidBatch(format!(
                    "polynomial has {} variables but opening point has {point_len}",
                    polynomial.num_vars()
                )));
            }
        }
        Ok(RlcSource::new(polynomials, scalars.to_vec()))
    }
}

struct HomomorphicBatchStatement<'a, F: JoltField, C> {
    claims: &'a [VerifierOpeningClaim<F, C>],
    point: Point<HIGH_TO_LOW, F>,
}

impl<'a, F, C> HomomorphicBatchStatement<'a, F, C>
where
    F: JoltField,
    C: Clone,
{
    fn new(claims: &'a [VerifierOpeningClaim<F, C>]) -> Result<Self, OpeningsError> {
        let (first, rest) = claims.split_first().ok_or_else(|| {
            OpeningsError::InvalidBatch("batch opening requires at least one claim".to_owned())
        })?;
        let point = first.evaluation.point.clone();
        for claim in rest {
            if claim.evaluation.point != point {
                return Err(OpeningsError::InvalidBatch(
                    "batch opening claims must use one common point".to_owned(),
                ));
            }
        }
        Ok(Self { claims, point })
    }

    fn joint_eval(&self, scalars: &[F]) -> F {
        debug_assert_eq!(self.claims.len(), scalars.len());
        self.claims
            .iter()
            .zip(scalars)
            .fold(F::zero(), |acc, (claim, scalar)| {
                acc + *scalar * claim.evaluation.value
            })
    }

    fn commitments(&self) -> Vec<C> {
        self.claims
            .iter()
            .map(|claim| claim.commitment.clone())
            .collect()
    }
}

impl<F, C> Encoding for HomomorphicBatchStatement<'_, F, C>
where
    F: JoltField,
{
    fn encode(&self) -> impl AsRef<[u8]> {
        VerifierRlcClaims(self.claims).encode().as_ref().to_vec()
    }
}

impl<PCS> ZkBatchOpeningScheme for HomomorphicBatch<PCS>
where
    PCS: AdditivelyHomomorphic + ZkOpeningScheme,
    PCS::Output: HomomorphicCommitment<PCS::Field>,
{
    type Commitment = PCS::Output;
    type HidingCommitment = PCS::HidingCommitment;
    type Blind = PCS::Blind;

    #[tracing::instrument(
        skip_all,
        name = "HomomorphicBatch::prove_batch_zk",
        fields(claims = commitments.len())
    )]
    fn prove_batch_zk<'a, T>(
        setup: &Self::ProverSetup,
        point: Point<HIGH_TO_LOW, Self::Field>,
        commitments: Vec<Self::Commitment>,
        polynomials: Self::Polynomials<'a>,
        hints: Self::Hints,
        evaluations: Vec<Self::Field>,
        transcript: &mut T,
    ) -> Result<ZkBatchOpening<Self>, OpeningsError>
    where
        Self: 'a,
        T: FieldTranscript<Self::Field>,
    {
        if commitments.is_empty() {
            return Err(OpeningsError::InvalidBatch(
                "batch opening requires at least one commitment".to_owned(),
            ));
        }
        if polynomials.len() != commitments.len()
            || hints.len() != commitments.len()
            || evaluations.len() != commitments.len()
        {
            return Err(OpeningsError::InvalidBatch(format!(
                "{} polynomials, {} hints, and {} evaluations do not match commitment count {}",
                polynomials.len(),
                hints.len(),
                evaluations.len(),
                commitments.len()
            )));
        }
        let scalars = transcript.challenge_powers(commitments.len())?;

        let joint_eval = evaluations
            .iter()
            .zip(&scalars)
            .fold(PCS::Field::from_u64(0), |acc, (eval, scalar)| {
                acc + *scalar * *eval
            });
        let joint_polynomial = Self::combine_polynomials(polynomials, &scalars, point.len())?;
        let combined_hint = PCS::combine_hints(hints, &scalars);
        let (proof, hiding_commitment, blind) = PCS::open_zk(
            &joint_polynomial,
            point.as_slice(),
            joint_eval,
            setup,
            combined_hint,
            transcript,
        )?;
        transcript.append(&ZkEvaluationClaim::new(
            point.as_slice(),
            &hiding_commitment,
        ));
        Ok(ZkBatchOpening {
            proof,
            hiding_commitment,
            blind,
            joint_evaluation: joint_eval,
        })
    }

    fn verify_batch_zk<T>(
        setup: &Self::VerifierSetup,
        point: Point<HIGH_TO_LOW, Self::Field>,
        commitments: Vec<Self::Commitment>,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<Self::HidingCommitment, OpeningsError>
    where
        T: FieldTranscript<Self::Field>,
    {
        if commitments.is_empty() {
            return Err(OpeningsError::InvalidBatch(
                "batch opening requires at least one commitment".to_owned(),
            ));
        }
        let scalars = transcript.challenge_powers(commitments.len())?;
        let joint_commitment = PCS::Output::combine(&commitments, &scalars);
        let hiding_commitment = PCS::verify_zk(
            &joint_commitment,
            point.as_slice(),
            proof,
            setup,
            transcript,
        )?;
        transcript.append(&ZkEvaluationClaim::new(
            point.as_slice(),
            &hiding_commitment,
        ));
        Ok(hiding_commitment)
    }
}

/// One physical commitment group's opening claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupOpeningClaim<F, C> {
    pub commitment: C,
    pub point: Vec<F>,
    pub evaluations: Vec<F>,
}

impl<F, C> GroupOpeningClaim<F, C> {
    pub fn new(commitment: C, point: Vec<F>, evaluations: Vec<F>) -> Self {
        Self {
            commitment,
            point,
            evaluations,
        }
    }
}

/// Protocol-supplied identity and batch order of one commitment group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitmentGroupRole {
    order: u64,
    transcript_label: &'static [u8],
    diagnostic_name: &'static str,
    transcript_index: Option<u64>,
}

impl CommitmentGroupRole {
    pub const fn new(
        order: u64,
        transcript_label: &'static [u8],
        diagnostic_name: &'static str,
    ) -> Self {
        Self {
            order,
            transcript_label,
            diagnostic_name,
            transcript_index: None,
        }
    }

    pub const fn new_indexed(
        order: u64,
        transcript_label: &'static [u8],
        diagnostic_name: &'static str,
        transcript_index: u64,
    ) -> Self {
        Self {
            order,
            transcript_label,
            diagnostic_name,
            transcript_index: Some(transcript_index),
        }
    }

    /// Protocol-defined canonical batch position.
    pub const fn order(self) -> u64 {
        self.order
    }

    /// Protocol-defined domain-separating transcript tag.
    pub const fn transcript_label(self) -> &'static [u8] {
        self.transcript_label
    }

    pub const fn diagnostic_name(self) -> &'static str {
        self.diagnostic_name
    }

    /// Optional semantic index for repeated protocol roles.
    pub const fn transcript_index(self) -> Option<u64> {
        self.transcript_index
    }
}

/// One commitment group's public opening claim, tagged with its protocol role.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggedGroupOpeningClaim<F, C> {
    pub role: CommitmentGroupRole,
    pub claim: GroupOpeningClaim<F, C>,
}

/// One commitment group's tagged claim paired with the prover's retained
/// opening hint.
pub type GroupOpeningWithHint<F, C, H> = (TaggedGroupOpeningClaim<F, C>, H);

impl<F, C> TaggedGroupOpeningClaim<F, C> {
    pub fn new(role: CommitmentGroupRole, claim: GroupOpeningClaim<F, C>) -> Self {
        Self { role, claim }
    }
}
