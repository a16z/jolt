use ark_ec::scalar_mul::variable_base::{msm_i128, msm_u64};
use ark_ec::CurveGroup;
use dory::mode::{Transparent, ZK};
use dory::primitives::arithmetic::DoryRoutines;
use dory::Mode;
use jolt_openings::{StreamingCommitment, ZkStreamingCommitment};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::curve::DoryCurve;
use crate::scheme::{finish_rows, srs_prefix, DorySchemeOf};
use crate::types::{DoryCommitmentOf, DoryHintOf, DoryPartialCommitmentOf, DoryProverSetupOf};

impl<C: DoryCurve> DorySchemeOf<C> {
    #[tracing::instrument(skip_all, name = "DoryScheme::stream_finish_zk")]
    pub fn finish_zk(
        partial: DoryPartialCommitmentOf<C>,
        setup: &DoryProverSetupOf<C>,
    ) -> (DoryCommitmentOf<C>, DoryHintOf<C>) {
        validate_row_count(partial.row_commitments.len(), setup);
        finish_rows::<C, ZK>(C::g1_vec_to_ark(partial.row_commitments), setup)
    }
}

impl<C: DoryCurve> StreamingCommitment for DorySchemeOf<C> {
    type PartialCommitment = DoryPartialCommitmentOf<C>;

    fn begin(_setup: &Self::ProverSetup) -> Self::PartialCommitment {
        DoryPartialCommitmentOf {
            row_commitments: Vec::new(),
            scalar_affine_bases: None,
        }
    }

    /// Commits one full row of the polynomial as `MSM(g1_bases[..chunk.len()], chunk)`,
    /// matching the per-row work in [`jolt_openings::CommitmentScheme::commit`]'s
    /// dense path. Caller must feed every row at the same chunk width.
    #[tracing::instrument(skip_all, name = "DoryScheme::stream_feed")]
    fn feed(
        partial: &mut Self::PartialCommitment,
        chunk: &[C::ScalarField],
        setup: &Self::ProverSetup,
    ) {
        assert!(
            chunk.len().is_power_of_two(),
            "streaming: chunk length ({}) must be a power of two",
            chunk.len(),
        );
        assert!(
            chunk.len() <= setup.0.g1_vec.len(),
            "streaming: chunk length ({}) exceeds Dory SRS size ({})",
            chunk.len(),
            setup.0.g1_vec.len(),
        );

        let g1_bases = srs_prefix(&setup.0.g1_vec, chunk.len());
        let scalars: Vec<C::ArkFr> = chunk.iter().map(C::fr_to_ark).collect();
        let row_commitment = C::G1Routines::msm(g1_bases, &scalars);
        partial.row_commitments.push(C::ark_to_g1(row_commitment));
    }

    /// Aggregates row commitments into the final tier-2 commitment, matching
    /// [`jolt_openings::CommitmentScheme::commit`]. Asserts that the
    /// streamed row count is a power of two (the layout `DoryScheme::commit`
    /// produces).
    #[tracing::instrument(skip_all, name = "DoryScheme::stream_finish")]
    fn finish(partial: Self::PartialCommitment, setup: &Self::ProverSetup) -> Self::Output {
        let num_rows = partial.row_commitments.len();
        validate_row_count(num_rows, setup);

        finish_rows::<C, Transparent>(C::g1_vec_to_ark(partial.row_commitments), setup).0
    }

    type OneHotChunkCommitment = Vec<C::G1>;
    type OneHotStreamContext = Vec<C::G1Affine>;

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_feed_zeros")]
    fn feed_zeros(
        partial: &mut Self::PartialCommitment,
        row_width: usize,
        rows: usize,
        setup: &Self::ProverSetup,
    ) {
        if rows == 0 {
            return;
        }
        assert!(
            row_width.is_power_of_two(),
            "streaming: row width ({row_width}) must be a power of two",
        );
        assert!(
            row_width <= setup.0.g1_vec.len(),
            "streaming: row width ({}) exceeds Dory SRS size ({})",
            row_width,
            setup.0.g1_vec.len(),
        );
        partial
            .row_commitments
            .extend(std::iter::repeat_n(C::G1::default(), rows));
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_feed_u64")]
    fn feed_u64(partial: &mut Self::PartialCommitment, chunk: &[u64], setup: &Self::ProverSetup) {
        assert!(
            chunk.len().is_power_of_two(),
            "streaming: chunk length ({}) must be a power of two",
            chunk.len(),
        );
        assert!(
            chunk.len() <= setup.0.g1_vec.len(),
            "streaming: chunk length ({}) exceeds Dory SRS size ({})",
            chunk.len(),
            setup.0.g1_vec.len(),
        );

        let row_commitment = msm_u64::<C::G1Projective>(
            scalar_affine_bases(&mut partial.scalar_affine_bases, chunk.len(), setup),
            chunk,
            true,
        );
        partial
            .row_commitments
            .push(C::ark_to_g1(C::ark_g1_from_projective(row_commitment)));
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_feed_i128")]
    fn feed_i128(partial: &mut Self::PartialCommitment, chunk: &[i128], setup: &Self::ProverSetup) {
        assert!(
            chunk.len().is_power_of_two(),
            "streaming: chunk length ({}) must be a power of two",
            chunk.len(),
        );
        assert!(
            chunk.len() <= setup.0.g1_vec.len(),
            "streaming: chunk length ({}) exceeds Dory SRS size ({})",
            chunk.len(),
            setup.0.g1_vec.len(),
        );

        let row_commitment = msm_i128::<C::G1Projective>(
            scalar_affine_bases(&mut partial.scalar_affine_bases, chunk.len(), setup),
            chunk,
            true,
        );
        partial
            .row_commitments
            .push(C::ark_to_g1(C::ark_g1_from_projective(row_commitment)));
    }

    /// The parallel batch counterpart of [`feed_i128`](Self::feed_i128):
    /// windows materialize their own `row_width` values on the worker (a
    /// transient hundreds of KiB each) and commit in parallel (each MSM
    /// serial to avoid nested-pool oversubscription), appended in window
    /// order — the same row-commitment sequence as serial feeding, without
    /// ever staging the batch.
    #[tracing::instrument(
        skip_all,
        name = "DoryScheme::stream_feed_i128_rows_with",
        fields(rows = count / row_width.max(1))
    )]
    fn feed_i128_rows_with(
        partial: &mut Self::PartialCommitment,
        value: impl Fn(usize) -> i128 + Sync,
        count: usize,
        row_width: usize,
        setup: &Self::ProverSetup,
    ) {
        assert!(
            row_width.is_power_of_two(),
            "streaming: row width ({row_width}) must be a power of two",
        );
        assert!(
            row_width <= setup.0.g1_vec.len(),
            "streaming: row width ({}) exceeds Dory SRS size ({})",
            row_width,
            setup.0.g1_vec.len(),
        );
        assert!(
            count.is_multiple_of(row_width),
            "streaming: batch length ({count}) must be a multiple of the row width ({row_width})",
        );

        let bases = scalar_affine_bases(&mut partial.scalar_affine_bases, row_width, setup);
        #[cfg(feature = "parallel")]
        let windows = (0..count / row_width).into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let windows = 0..count / row_width;
        let commitments: Vec<C::G1> = windows
            .map(|window| {
                let base = window * row_width;
                let chunk: Vec<i128> = (base..base + row_width).map(&value).collect();
                C::ark_to_g1(C::ark_g1_from_projective(msm_i128::<C::G1Projective>(
                    bases, &chunk, true,
                )))
            })
            .collect();
        partial.row_commitments.extend(commitments);
    }

    fn begin_one_hot_column_major_stream(
        setup: &Self::ProverSetup,
        row_width: usize,
    ) -> Self::OneHotStreamContext {
        assert!(
            row_width.is_power_of_two(),
            "streaming one-hot: row width ({row_width}) must be a power of two",
        );
        assert!(
            row_width <= setup.0.g1_vec.len(),
            "streaming one-hot: row width ({}) exceeds Dory SRS size ({})",
            row_width,
            setup.0.g1_vec.len(),
        );
        #[cfg(feature = "parallel")]
        let bases = srs_prefix(&setup.0.g1_vec, row_width).par_iter();
        #[cfg(not(feature = "parallel"))]
        let bases = srs_prefix(&setup.0.g1_vec, row_width).iter();
        bases
            .map(|base| C::ark_g1_to_projective(base).into_affine())
            .collect()
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_process_one_hot_chunk")]
    fn process_one_hot_chunk(
        context: &mut Self::OneHotStreamContext,
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunk: &[Option<usize>],
    ) -> Self::OneHotChunkCommitment {
        one_hot_chunk_commitments(context, setup, one_hot_k, chunk)
    }

    /// The parallel batch counterpart of
    /// [`process_one_hot_chunk`](Self::process_one_hot_chunk): windows
    /// materialize their own `chunk_width` hot addresses on the worker,
    /// share the cached affine bases read-only, and commit in parallel,
    /// collected in window order — the same chunk-commitment sequence as
    /// serial calls, without ever staging the batch.
    #[tracing::instrument(
        skip_all,
        name = "DoryScheme::stream_process_one_hot_chunks_with",
        fields(chunks = count / chunk_width.max(1))
    )]
    fn process_one_hot_chunks_with(
        context: &mut Self::OneHotStreamContext,
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        hot_address: impl Fn(usize) -> Option<usize> + Sync,
        count: usize,
        chunk_width: usize,
    ) -> Vec<Self::OneHotChunkCommitment> {
        assert!(
            chunk_width != 0,
            "streaming one-hot: chunk width must be nonzero",
        );
        let context: &Self::OneHotStreamContext = context;
        #[cfg(feature = "parallel")]
        let windows = (0..count.div_ceil(chunk_width)).into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let windows = 0..count.div_ceil(chunk_width);
        windows
            .map(|window| {
                let base = window * chunk_width;
                let top = (base + chunk_width).min(count);
                let chunk: Vec<Option<usize>> = (base..top).map(&hot_address).collect();
                one_hot_chunk_commitments(context, setup, one_hot_k, &chunk)
            })
            .collect()
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_finish_with_hint")]
    fn finish_with_hint(
        partial: Self::PartialCommitment,
        setup: &Self::ProverSetup,
    ) -> (Self::Output, Self::OpeningHint) {
        let num_rows = partial.row_commitments.len();
        validate_row_count(num_rows, setup);

        finish_rows::<C, Transparent>(C::g1_vec_to_ark(partial.row_commitments), setup)
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_finish_one_hot")]
    fn finish_one_hot_column_major_chunks(
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunks: &[Self::OneHotChunkCommitment],
    ) -> (Self::Output, Self::OpeningHint) {
        finish_one_hot_column_major_chunks::<C, Transparent>(setup, one_hot_k, chunks)
    }
}

impl<C: DoryCurve> ZkStreamingCommitment for DorySchemeOf<C> {
    fn finish_zk_with_hint(
        partial: Self::PartialCommitment,
        setup: &Self::ProverSetup,
    ) -> (Self::Output, Self::OpeningHint) {
        Self::finish_zk(partial, setup)
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::stream_finish_one_hot_zk")]
    fn finish_zk_one_hot_column_major_chunks(
        setup: &Self::ProverSetup,
        one_hot_k: usize,
        chunks: &[Self::OneHotChunkCommitment],
    ) -> (Self::Output, Self::OpeningHint) {
        finish_one_hot_column_major_chunks::<C, ZK>(setup, one_hot_k, chunks)
    }
}

fn finish_one_hot_column_major_chunks<C: DoryCurve, M: Mode>(
    setup: &DoryProverSetupOf<C>,
    one_hot_k: usize,
    chunks: &[Vec<C::G1>],
) -> (DoryCommitmentOf<C>, DoryHintOf<C>) {
    assert!(
        one_hot_k != 0,
        "streaming one-hot: one_hot_k must be nonzero",
    );
    assert!(
        !chunks.is_empty(),
        "streaming one-hot: cannot finish an empty chunk list",
    );
    for chunk in chunks {
        assert_eq!(
            chunk.len(),
            one_hot_k,
            "streaming one-hot: chunk row count must match one_hot_k",
        );
    }

    let chunk_count = chunks.len();
    let mut row_commitments = vec![C::G1::default(); chunk_count * one_hot_k];
    #[cfg(feature = "parallel")]
    let row_chunks = row_commitments.par_chunks_mut(chunk_count);
    #[cfg(not(feature = "parallel"))]
    let row_chunks = row_commitments.chunks_mut(chunk_count);
    row_chunks
        .enumerate()
        .for_each(|(row, row_commitments)| {
            for (row_commitment, chunk) in row_commitments.iter_mut().zip(chunks) {
                #[expect(
                    clippy::indexing_slicing,
                    reason = "every chunk is asserted to have one_hot_k rows and chunking by chunk_count yields one_hot_k row slices"
                )]
                let value = chunk[row];
                *row_commitment = value;
            }
        });
    validate_row_count(row_commitments.len(), setup);
    finish_rows::<C, M>(C::g1_vec_to_ark(row_commitments), setup)
}

fn one_hot_chunk_commitments<C: DoryCurve>(
    bases: &[C::G1Affine],
    setup: &DoryProverSetupOf<C>,
    one_hot_k: usize,
    chunk: &[Option<usize>],
) -> Vec<C::G1> {
    assert!(
        one_hot_k != 0,
        "streaming one-hot: one_hot_k must be nonzero",
    );
    assert!(
        chunk.len().is_power_of_two(),
        "streaming one-hot: chunk length ({}) must be a power of two",
        chunk.len(),
    );
    assert!(
        chunk.len() <= setup.0.g1_vec.len(),
        "streaming one-hot: chunk length ({}) exceeds Dory SRS size ({})",
        chunk.len(),
        setup.0.g1_vec.len(),
    );
    assert!(
        chunk.len() <= bases.len(),
        "streaming one-hot: chunk length ({}) exceeds cached base count ({})",
        chunk.len(),
        bases.len(),
    );
    let mut indices_per_k = vec![Vec::new(); one_hot_k];
    for (column, hot_row) in chunk.iter().copied().enumerate() {
        if let Some(hot_row) = hot_row {
            assert!(
                hot_row < one_hot_k,
                "streaming one-hot: hot row {hot_row} outside k={one_hot_k}",
            );
            #[expect(
                clippy::indexing_slicing,
                reason = "hot_row < one_hot_k is asserted above and indices_per_k has one_hot_k buckets"
            )]
            indices_per_k[hot_row].push(column);
        }
    }

    let additions =
        C::batch_g1_additions_multi_affine(srs_prefix(bases, chunk.len()), &indices_per_k);
    let mut row_commitments = vec![C::G1::default(); one_hot_k];
    for (row_commitment, (indices, addition)) in row_commitments
        .iter_mut()
        .zip(indices_per_k.iter().zip(additions))
    {
        if !indices.is_empty() {
            *row_commitment =
                C::ark_to_g1(C::ark_g1_from_projective(C::G1Projective::from(addition)));
        }
    }
    row_commitments
}

fn validate_row_count<C: DoryCurve>(num_rows: usize, setup: &DoryProverSetupOf<C>) {
    assert!(
        num_rows.is_power_of_two(),
        "streaming: row count ({num_rows}) must be a power of two",
    );
    assert!(
        num_rows <= setup.0.g2_vec.len(),
        "streaming: row count ({}) exceeds Dory SRS size ({})",
        num_rows,
        setup.0.g2_vec.len(),
    );
}

/// Fill and borrow the partial commitment's affine-base cache. Takes the
/// cache field (not the whole partial) so callers can hold the bases while
/// appending to the sibling `row_commitments` field.
fn scalar_affine_bases<'a, C: DoryCurve>(
    cache: &'a mut Option<Vec<C::G1Affine>>,
    row_width: usize,
    setup: &DoryProverSetupOf<C>,
) -> &'a [C::G1Affine] {
    let bases = cache.get_or_insert_with(|| {
        srs_prefix(&setup.0.g1_vec, row_width)
            .iter()
            .map(|base| C::ark_g1_to_projective(base).into_affine())
            .collect()
    });
    if bases.len() < row_width {
        bases.extend(
            srs_prefix(&setup.0.g1_vec, row_width)
                .iter()
                .skip(bases.len())
                .map(|base| C::ark_g1_to_projective(base).into_affine()),
        );
    }
    srs_prefix(bases, row_width)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap successful PCS operations")]
    #![expect(clippy::indexing_slicing, reason = "tests index fixture data")]

    use jolt_field::Field;
    use jolt_field::Ring;
    use jolt_openings::{
        CommitmentScheme, StreamingCommitment, VerifierCommitmentScheme, VerifierZkOpeningScheme,
        ZkOpeningScheme, ZkStreamingCommitment,
    };
    use jolt_poly::{MultilinearPoly, OneHotIndexOrder, OneHotPolynomial};
    use jolt_transcript::Blake2b512;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use crate::curve::DoryCurve;
    use crate::scheme::DorySchemeOf;

    fn streaming_matches_direct<C: DoryCurve>() {
        let num_vars: usize = 4;
        let num_cols = 1usize << num_vars.div_ceil(2);
        let num_rows = 1usize << (num_vars - num_vars.div_ceil(2));
        let mut rng = ChaCha20Rng::seed_from_u64(99);

        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

        let evals: Vec<C::ScalarField> = (0..num_rows * num_cols)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();

        let poly = jolt_poly::Polynomial::new(evals.clone());
        let (direct, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
        for row in evals.chunks(num_cols) {
            DorySchemeOf::<C>::feed(&mut partial, row, &prover_setup);
        }
        let (streamed, hint) = DorySchemeOf::<C>::finish_with_hint(partial, &prover_setup);

        assert_eq!(
            direct, streamed,
            "streaming and direct commitments must match"
        );

        let point: Vec<C::ScalarField> = (0..num_vars)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();
        let eval = poly.evaluate(&point);
        let mut prove_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"stream-open"),
            b"",
        );
        let proof = DorySchemeOf::<C>::open(
            &poly,
            &point,
            eval,
            &prover_setup,
            Some(hint),
            &mut prove_transcript,
        )
        .unwrap();
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let mut verify_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"stream-open"),
            b"",
        );
        let result = DorySchemeOf::<C>::verify(
            &streamed,
            &point,
            eval,
            &proof,
            &verifier_setup,
            &mut verify_transcript,
        );
        assert!(result.is_ok(), "streaming hint should open: {result:?}");
    }

    fn streaming_u64_matches_direct<C: DoryCurve>() {
        let num_vars: usize = 4;
        let num_cols = 1usize << num_vars.div_ceil(2);
        let mut rng = ChaCha20Rng::seed_from_u64(199);

        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let evals_u64: Vec<u64> = (0..(1usize << num_vars))
            .map(|index| (index as u64 + 1) * 17)
            .collect();
        let evals = evals_u64
            .iter()
            .copied()
            .map(C::ScalarField::from_u64)
            .collect::<Vec<_>>();

        let poly = jolt_poly::Polynomial::new(evals.clone());
        let (direct, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
        for row in evals_u64.chunks(num_cols) {
            DorySchemeOf::<C>::feed_u64(&mut partial, row, &prover_setup);
        }
        let (streamed, hint) = DorySchemeOf::<C>::finish_with_hint(partial, &prover_setup);

        assert_eq!(
            direct, streamed,
            "u64 streaming and direct commitments must match"
        );

        let point: Vec<C::ScalarField> = (0..num_vars)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();
        let eval = poly.evaluate(&point);
        let mut prove_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"u64-stream-open"),
            b"",
        );
        let proof = DorySchemeOf::<C>::open(
            &poly,
            &point,
            eval,
            &prover_setup,
            Some(hint),
            &mut prove_transcript,
        )
        .unwrap();
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let mut verify_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"u64-stream-open"),
            b"",
        );
        let result = DorySchemeOf::<C>::verify(
            &streamed,
            &point,
            eval,
            &proof,
            &verifier_setup,
            &mut verify_transcript,
        );
        assert!(result.is_ok(), "u64 streaming hint should open: {result:?}");
    }

    fn streaming_zero_rows_match_explicit_zero_feeds<C: DoryCurve>() {
        let num_vars: usize = 6;
        let num_cols = 1usize << num_vars.div_ceil(2);
        let num_rows = 1usize << (num_vars - num_vars.div_ceil(2));
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let zero_row = vec![C::ScalarField::from_u64(0); num_cols];

        let mut explicit = DorySchemeOf::<C>::begin(&prover_setup);
        for _ in 0..num_rows {
            DorySchemeOf::<C>::feed(&mut explicit, &zero_row, &prover_setup);
        }
        let (explicit_commitment, explicit_hint) =
            DorySchemeOf::<C>::finish_with_hint(explicit, &prover_setup);

        let mut fast = DorySchemeOf::<C>::begin(&prover_setup);
        DorySchemeOf::<C>::feed_zeros(&mut fast, num_cols, num_rows, &prover_setup);
        let (fast_commitment, fast_hint) = DorySchemeOf::<C>::finish_with_hint(fast, &prover_setup);

        assert_eq!(explicit_commitment, fast_commitment);
        assert_eq!(explicit_hint.row_commitments, fast_hint.row_commitments);
        assert_eq!(explicit_hint.commit_blind, fast_hint.commit_blind);
    }

    fn streaming_one_hot_column_major_matches_direct<C: DoryCurve>() {
        let trace_rows = 8usize;
        let one_hot_k = 4usize;
        let num_vars = (trace_rows * one_hot_k).ilog2() as usize;
        let chunk_width = 1usize << num_vars.div_ceil(2);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let indices = [
            Some(0),
            Some(3),
            None,
            Some(1),
            Some(2),
            None,
            Some(3),
            Some(0),
        ];
        let poly = OneHotPolynomial::new_with_index_order(
            one_hot_k,
            indices
                .iter()
                .copied()
                .map(|value| value.map(|v| v as u8))
                .collect(),
            OneHotIndexOrder::ColumnMajor,
        );
        let (direct, direct_hint) = DorySchemeOf::<C>::commit(&poly, &prover_setup).unwrap();

        let mut context =
            DorySchemeOf::<C>::begin_one_hot_column_major_stream(&prover_setup, chunk_width);
        let chunks = indices
            .chunks(chunk_width)
            .map(|chunk| {
                DorySchemeOf::<C>::process_one_hot_chunk(
                    &mut context,
                    &prover_setup,
                    one_hot_k,
                    chunk,
                )
            })
            .collect::<Vec<_>>();
        let (streamed, streamed_hint) = DorySchemeOf::<C>::finish_one_hot_column_major_chunks(
            &prover_setup,
            one_hot_k,
            &chunks,
        );

        assert_eq!(direct, streamed);
        assert_eq!(direct_hint.row_commitments, streamed_hint.row_commitments);
        assert_eq!(direct_hint.commit_blind, streamed_hint.commit_blind);
    }

    fn streaming_one_hot_column_major_zk_opens_and_verifies<C: DoryCurve>() {
        let trace_rows = 8usize;
        let one_hot_k = 4usize;
        let num_vars = (trace_rows * one_hot_k).ilog2() as usize;
        let chunk_width = 1usize << num_vars.div_ceil(2);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let indices = [
            Some(0),
            Some(3),
            None,
            Some(1),
            Some(2),
            None,
            Some(3),
            Some(0),
        ];
        let poly = OneHotPolynomial::new_with_index_order(
            one_hot_k,
            indices
                .iter()
                .copied()
                .map(|value| value.map(|v| v as u8))
                .collect(),
            OneHotIndexOrder::ColumnMajor,
        );
        let mut context =
            DorySchemeOf::<C>::begin_one_hot_column_major_stream(&prover_setup, chunk_width);
        let chunks = indices
            .chunks(chunk_width)
            .map(|chunk| {
                DorySchemeOf::<C>::process_one_hot_chunk(
                    &mut context,
                    &prover_setup,
                    one_hot_k,
                    chunk,
                )
            })
            .collect::<Vec<_>>();
        let (commitment, hint) = DorySchemeOf::<C>::finish_zk_one_hot_column_major_chunks(
            &prover_setup,
            one_hot_k,
            &chunks,
        );

        let mut rng = ChaCha20Rng::seed_from_u64(317);
        let point = (0..num_vars)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect::<Vec<_>>();
        let eval = poly.evaluate(&point);
        let mut prove_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"one-hot-zk-open"),
            b"",
        );
        let (proof, _, _) = DorySchemeOf::<C>::open_zk(
            &poly,
            &point,
            eval,
            &prover_setup,
            hint,
            &mut prove_transcript,
        )
        .unwrap();
        let mut verify_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"one-hot-zk-open"),
            b"",
        );
        let result = DorySchemeOf::<C>::verify_zk(
            &commitment,
            &point,
            &proof,
            &verifier_setup,
            &mut verify_transcript,
        );

        assert!(result.is_ok(), "one-hot ZK streaming hint should open");
    }

    fn streaming_i128_matches_direct<C: DoryCurve>() {
        let num_vars: usize = 4;
        let num_cols = 1usize << num_vars.div_ceil(2);
        let mut rng = ChaCha20Rng::seed_from_u64(211);

        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let evals_i128: Vec<i128> = (0..(1usize << num_vars))
            .map(|index| {
                let magnitude = (index as i128 + 1) * 19;
                if index % 3 == 0 {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect();
        let evals = evals_i128
            .iter()
            .copied()
            .map(C::ScalarField::from_i128)
            .collect::<Vec<_>>();

        let poly = jolt_poly::Polynomial::new(evals.clone());
        let (direct, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let mut partial = DorySchemeOf::<C>::begin(&prover_setup);
        for row in evals_i128.chunks(num_cols) {
            DorySchemeOf::<C>::feed_i128(&mut partial, row, &prover_setup);
        }
        let (streamed, hint) = DorySchemeOf::<C>::finish_with_hint(partial, &prover_setup);

        assert_eq!(
            direct, streamed,
            "i128 streaming and direct commitments must match"
        );

        let point: Vec<C::ScalarField> = (0..num_vars)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();
        let eval = poly.evaluate(&point);
        let mut prove_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"i128-stream-open"),
            b"",
        );
        let proof = DorySchemeOf::<C>::open(
            &poly,
            &point,
            eval,
            &prover_setup,
            Some(hint),
            &mut prove_transcript,
        )
        .unwrap();
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let mut verify_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"i128-stream-open"),
            b"",
        );
        let result = DorySchemeOf::<C>::verify(
            &streamed,
            &point,
            eval,
            &proof,
            &verifier_setup,
            &mut verify_transcript,
        );
        assert!(
            result.is_ok(),
            "i128 streaming hint should open: {result:?}"
        );
    }

    fn feed_i128_rows_with_matches_serial_feeds<C: DoryCurve>() {
        let num_vars: usize = 6;
        let num_cols = 1usize << num_vars.div_ceil(2);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let rows_i128: Vec<i128> = (0..(1usize << num_vars))
            .map(|index| {
                let magnitude = (index as i128 + 7) * 23;
                if index % 2 == 0 {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect();

        let mut serial = DorySchemeOf::<C>::begin(&prover_setup);
        for row in rows_i128.chunks(num_cols) {
            DorySchemeOf::<C>::feed_i128(&mut serial, row, &prover_setup);
        }
        let (serial_commitment, serial_hint) =
            DorySchemeOf::<C>::finish_with_hint(serial, &prover_setup);

        let mut batched = DorySchemeOf::<C>::begin(&prover_setup);
        DorySchemeOf::<C>::feed_i128_rows_with(
            &mut batched,
            |index| rows_i128[index],
            rows_i128.len(),
            num_cols,
            &prover_setup,
        );
        let (batched_commitment, batched_hint) =
            DorySchemeOf::<C>::finish_with_hint(batched, &prover_setup);

        assert_eq!(serial_commitment, batched_commitment);
        assert_eq!(serial_hint.row_commitments, batched_hint.row_commitments);
    }

    fn process_one_hot_chunks_with_matches_serial_calls<C: DoryCurve>() {
        let trace_rows = 16usize;
        let one_hot_k = 4usize;
        let num_vars = (trace_rows * one_hot_k).ilog2() as usize;
        let chunk_width = 1usize << num_vars.div_ceil(2);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let indices: Vec<Option<usize>> = (0..trace_rows)
            .map(|cycle| (cycle % 5 != 4).then_some(cycle % one_hot_k))
            .collect();

        let mut context =
            DorySchemeOf::<C>::begin_one_hot_column_major_stream(&prover_setup, chunk_width);
        let serial = indices
            .chunks(chunk_width)
            .map(|chunk| {
                DorySchemeOf::<C>::process_one_hot_chunk(
                    &mut context,
                    &prover_setup,
                    one_hot_k,
                    chunk,
                )
            })
            .collect::<Vec<_>>();
        let batched = DorySchemeOf::<C>::process_one_hot_chunks_with(
            &mut context,
            &prover_setup,
            one_hot_k,
            |index| indices[index],
            indices.len(),
            chunk_width,
        );

        assert_eq!(serial, batched);
    }

    crate::per_curve_tests!(
        streaming_matches_direct,
        streaming_u64_matches_direct,
        streaming_zero_rows_match_explicit_zero_feeds,
        streaming_one_hot_column_major_matches_direct,
        streaming_one_hot_column_major_zk_opens_and_verifies,
        streaming_i128_matches_direct,
        feed_i128_rows_with_matches_serial_feeds,
        process_one_hot_chunks_with_matches_serial_calls,
    );
}
