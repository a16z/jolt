#![expect(
    clippy::unimplemented,
    reason = "the dory adapter's commit is unreachable because DorySchemeOf pre-computes row commitments"
)]

use std::marker::PhantomData;

use dory::error::DoryError;
use dory::mode::{Transparent, ZK};
use dory::primitives::arithmetic::{
    DoryRoutines, Field as DoryField, Group as DoryGroup, PairingCurve,
};
use dory::primitives::poly::{MultilinearLagrange, Polynomial as DoryPolynomial};
use dory::setup::ProverSetup;
use dory::Mode;
use jolt_crypto::{Commitment, DeriveSetup, JoltGroup, PedersenSetup};
use jolt_openings::{
    AdditivelyHomomorphic, CommitmentScheme, OpeningsError, VerifierAdditivelyHomomorphic,
    VerifierCommitmentScheme, VerifierZkOpeningScheme, ZkOpeningScheme,
};
use jolt_poly::MultilinearPoly;
use jolt_transcript::FieldTranscript;
use rand_core::{CryptoRng, OsRng, RngCore};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::curve::{DoryCurve, Private};
use crate::transcript::JoltToDoryTranscript;
use crate::types::{
    DoryCommitmentOf, DoryHintOf, DoryProofOf, DoryProverSetupOf, DoryVerifierSetupOf,
};

/// First `n` bases of an SRS table. Callers size `n` from the polynomial
/// being committed; the assert keeps a descriptive panic if it outgrows the
/// setup instead of a bare slice-bounds failure.
#[inline]
pub(crate) fn srs_prefix<T>(bases: &[T], n: usize) -> &[T] {
    assert!(
        n <= bases.len(),
        "requested {n} SRS bases but the setup has {}",
        bases.len(),
    );
    bases.split_at(n).0
}

/// The Dory polynomial commitment scheme over the pairing curve `C`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DorySchemeOf<C: DoryCurve>(PhantomData<fn() -> C>);

/// Dory's generator count depends on `ceil(max_log_n / 2)`, so odd/even pairs
/// like 21 and 22 share the same generator bucket — but the URS derivation
/// seeds on the exact size, so their generator VALUES differ. Canonicalizing
/// to the even bucket representative keeps every run on a single URS (and
/// matches the legacy prover's setups byte-for-byte).
#[inline]
fn canonical_setup_log_n(max_num_vars: usize) -> usize {
    if max_num_vars.is_multiple_of(2) {
        max_num_vars
    } else {
        max_num_vars + 1
    }
}

impl<C: DoryCurve> DorySchemeOf<C> {
    #[tracing::instrument(skip_all, name = "DoryScheme::setup_prover", fields(max_num_vars))]
    pub fn setup_prover(max_num_vars: usize) -> DoryProverSetupOf<C> {
        let canonical_max_num_vars = canonical_setup_log_n(max_num_vars);
        // dory publishes a freshly OsRng-generated URS first-writer-wins via
        // hard_link, but falls back to last-writer-wins rename on filesystems
        // without hard links. A single run calls setup more than once, so a
        // lost race there can commit under its own SRS and then load a
        // sibling process's, diverging the generators mid-proof. The lock
        // also stops concurrent processes from each generating a URS.
        #[cfg(not(target_arch = "wasm32"))]
        let _urs_lock = crate::urs_lock::lock_urs_cache();
        let setup = C::load_or_generate_setup(canonical_max_num_vars, Private);

        // Deliberately NOT priming dory's global prepared-point cache: it
        // holds one setup's points per curve, so a process touching two setup
        // sizes (the URS seeds generators on the exact size) would thrash it,
        // and every hit pays a full prefix comparison. The saving is ~0.2 s
        // wall of G2 Miller preprocessing per 2^20 proof.
        DoryProverSetupOf(setup)
    }

    /// Derives the verifier SRS (a subset of the prover SRS).
    #[tracing::instrument(skip_all, name = "DoryScheme::setup_verifier", fields(max_num_vars))]
    pub fn setup_verifier(max_num_vars: usize) -> DoryVerifierSetupOf<C> {
        let prover_setup = Self::setup_prover(max_num_vars);
        Self::verifier_setup(&prover_setup)
    }

    fn commit_with_mode<P, M>(
        poly: &P,
        setup: &DoryProverSetupOf<C>,
    ) -> Result<(DoryCommitmentOf<C>, DoryHintOf<C>), OpeningsError>
    where
        P: MultilinearPoly<C::ScalarField> + ?Sized,
        M: Mode,
    {
        let row_commitments = compute_row_commitments::<C, P>(poly, setup)?;
        Ok(finish_rows::<C, M>(row_commitments, setup))
    }
}

impl<C: DoryCurve> DeriveSetup<DoryProverSetupOf<C>> for PedersenSetup<C::G1> {
    fn derive(source: &DoryProverSetupOf<C>, capacity: usize) -> Self {
        assert!(
            capacity <= source.0.g1_vec.len(),
            "Pedersen capacity ({}) exceeds Dory SRS size ({})",
            capacity,
            source.0.g1_vec.len(),
        );
        let generators = C::ark_to_g1_vec(source.0.g1_vec.iter().take(capacity).copied().collect());
        let blinding = C::ark_to_g1(source.0.h1);
        PedersenSetup::new(generators, blinding)
    }
}

impl<C: DoryCurve> Commitment for DorySchemeOf<C> {
    type Output = DoryCommitmentOf<C>;
}

impl<C: DoryCurve> VerifierCommitmentScheme for DorySchemeOf<C> {
    type Field = C::ScalarField;
    type Proof = DoryProofOf<C>;
    type VerifierSetup = DoryVerifierSetupOf<C>;
    type VerificationContext<'a> = ();

    const INSTANCE_TAG: &'static [u8] = C::INSTANCE_TAG;

    #[tracing::instrument(skip_all, name = "DoryScheme::verify")]
    fn verify(
        commitment: &Self::Output,
        point: &[C::ScalarField],
        eval: C::ScalarField,
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError> {
        check_matrix_shape(proof, point.len())?;
        let ark_point = ark_point::<C>(point);
        let ark_eval = C::fr_to_ark(&eval);
        let ark_commitment = C::gt_to_ark(&commitment.0);
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(transcript);

        if proof.0.e2.is_some()
            || proof.0.y_com.is_some()
            || proof.0.sigma1_proof.is_some()
            || proof.0.sigma2_proof.is_some()
            || proof.0.scalar_product_proof.is_some()
        {
            return Err(OpeningsError::VerificationFailed);
        }

        dory::verify::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _>(
            ark_commitment,
            ark_eval,
            &ark_point,
            &proof.0,
            (*setup.0).clone(),
            &mut dory_transcript,
        )
        .map_err(|_| OpeningsError::VerificationFailed)?;
        dory_transcript.finish()
    }
}

impl<C: DoryCurve> CommitmentScheme for DorySchemeOf<C> {
    type ProverSetup = DoryProverSetupOf<C>;
    type OpeningHint = DoryHintOf<C>;
    type SetupParams = usize;

    fn setup(
        max_num_vars: Self::SetupParams,
    ) -> Result<(DoryProverSetupOf<C>, DoryVerifierSetupOf<C>), OpeningsError> {
        let prover = Self::setup_prover(max_num_vars);
        let verifier = Self::verifier_setup(&prover);
        Ok((prover, verifier))
    }

    fn verifier_setup(prover_setup: &DoryProverSetupOf<C>) -> DoryVerifierSetupOf<C> {
        DoryVerifierSetupOf(prover_setup.0.to_verifier_setup().into())
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::commit")]
    fn commit<P: MultilinearPoly<C::ScalarField> + ?Sized>(
        poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        Self::commit_with_mode::<P, Transparent>(poly, setup)
    }

    #[tracing::instrument(skip_all, name = "DoryScheme::open")]
    fn open<P: MultilinearPoly<C::ScalarField> + ?Sized>(
        poly: &P,
        point: &[C::ScalarField],
        _eval: C::ScalarField,
        setup: &Self::ProverSetup,
        hint: Option<Self::OpeningHint>,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::Proof, OpeningsError> {
        let num_vars = point.len();
        let adapter = DorySourceAdapter::<C, P>::new(poly);
        let (nu, sigma) = matrix_shape(num_vars);

        let (row_commitments, commit_blind) = match hint {
            Some(h) => h.into_ark_parts(),
            None => (
                compute_row_commitments::<C, P>(poly, setup)?,
                <C::ArkFr as DoryField>::zero(),
            ),
        };
        debug_assert!(
            commit_blind.is_zero(),
            "commit_blind should be 0 for transparent mode"
        );

        let ark_point = ark_point::<C>(point);
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(transcript);

        let (proof, _blind) =
            dory::prove::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _, _, Transparent>(
                &adapter,
                &ark_point,
                row_commitments,
                commit_blind,
                nu,
                sigma,
                &setup.0,
                &mut dory_transcript,
                &mut OsRng,
            )
            .map_err(|e| OpeningsError::ProveFailed(format!("dory::prove failed: {e:?}")))?;
        dory_transcript.finish()?;

        Ok(DoryProofOf(proof))
    }
}

impl<C: DoryCurve> VerifierAdditivelyHomomorphic for DorySchemeOf<C> {}

impl<C: DoryCurve> AdditivelyHomomorphic for DorySchemeOf<C> {
    #[tracing::instrument(skip_all, name = "DoryScheme::combine_hints")]
    fn combine_hints(hints: Vec<Self::OpeningHint>, scalars: &[Self::Field]) -> Self::OpeningHint {
        assert_eq!(hints.len(), scalars.len());
        assert!(!hints.is_empty(), "combine_hints: empty hint set");

        // Hints may be ragged: a polynomial narrower than the shared
        // commitment grid commits fewer rows, and its zero-embedding's
        // missing rows are identity commitments — combine over the widest
        // hint's row count, treating absent rows as identity.
        let num_rows = hints
            .iter()
            .map(|hint| hint.row_commitments.len())
            .max()
            .unwrap_or(0);

        let combined_blind = hints
            .iter()
            .zip(scalars.iter())
            .map(|(hint, &scalar)| scalar * hint.commit_blind)
            .sum();

        #[cfg(feature = "parallel")]
        let row_indices = (0..num_rows).into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let row_indices = 0..num_rows;
        let combined: Vec<C::G1> = row_indices
            .map(|row| {
                let mut acc = C::G1::default();
                for (hint, scalar) in hints.iter().zip(scalars.iter()) {
                    if let Some(row_commitment) = hint.row_commitments.get(row) {
                        acc += row_commitment.scalar_mul(scalar);
                    }
                }
                acc
            })
            .collect();

        DoryHintOf::new(combined, combined_blind)
    }
}

impl<C: DoryCurve> VerifierZkOpeningScheme for DorySchemeOf<C> {
    type HidingCommitment = C::G1;

    #[tracing::instrument(skip_all, name = "DoryScheme::verify_zk")]
    fn verify_zk(
        commitment: &Self::Output,
        point: &[C::ScalarField],
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::HidingCommitment, OpeningsError> {
        check_matrix_shape(proof, point.len())?;
        let ark_point = ark_point::<C>(point);
        // In ZK mode dory::verify reads the evaluation commitment from `proof.y_com`,
        // so the caller-side eval is unused here.
        let dummy_eval = <C::ArkFr as DoryField>::zero();
        let ark_commitment = C::gt_to_ark(&commitment.0);
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(transcript);
        let hiding_commitment = proof
            .0
            .y_com
            .map(C::ark_to_g1)
            .ok_or(OpeningsError::VerificationFailed)?;

        dory::verify::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _>(
            ark_commitment,
            dummy_eval,
            &ark_point,
            &proof.0,
            (*setup.0).clone(),
            &mut dory_transcript,
        )
        .map_err(|_| OpeningsError::VerificationFailed)?;
        dory_transcript.finish()?;

        Ok(hiding_commitment)
    }
}

impl<C: DoryCurve> ZkOpeningScheme for DorySchemeOf<C> {
    type Blind = C::ScalarField;

    fn commit_zk<P: MultilinearPoly<C::ScalarField> + ?Sized>(
        poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        Self::commit_with_mode::<P, ZK>(poly, setup)
    }

    #[expect(
        clippy::type_complexity,
        reason = "ZK openings return the native proof, hiding commitment, and blind"
    )]
    #[tracing::instrument(skip_all, name = "DoryScheme::open_zk")]
    fn open_zk<P: MultilinearPoly<C::ScalarField> + ?Sized>(
        poly: &P,
        point: &[C::ScalarField],
        _eval: C::ScalarField,
        setup: &Self::ProverSetup,
        hint: Self::OpeningHint,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(Self::Proof, Self::HidingCommitment, Self::Blind), OpeningsError> {
        let num_vars = point.len();
        let adapter = DorySourceAdapter::<C, P>::new(poly);
        let (nu, sigma) = matrix_shape(num_vars);
        let (row_commitments, commit_blind) = hint.into_ark_parts();

        let ark_point = ark_point::<C>(point);
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(transcript);

        let (proof, y_blinding) =
            dory::prove::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _, _, ZK>(
                &adapter,
                &ark_point,
                row_commitments,
                commit_blind,
                nu,
                sigma,
                &setup.0,
                &mut dory_transcript,
                &mut OsRng,
            )
            .map_err(|e| OpeningsError::ProveFailed(format!("dory::prove (ZK) failed: {e:?}")))?;
        dory_transcript.finish()?;

        let y_com = proof
            .y_com
            .map(C::ark_to_g1)
            .ok_or_else(|| OpeningsError::ProveFailed("ZK proof must contain y_com".to_owned()))?;
        let blinding = y_blinding.as_ref().map(C::ark_to_fr).ok_or_else(|| {
            OpeningsError::ProveFailed("ZK proof must return y_blinding".to_owned())
        })?;

        Ok((DoryProofOf(proof), y_com, blinding))
    }
}

/// Converts a Jolt-order point to dory-pcs's variable order (reversed).
fn ark_point<C: DoryCurve>(point: &[C::ScalarField]) -> Vec<C::ArkFr> {
    point.iter().rev().map(C::fr_to_ark).collect()
}

/// Jolt's Dory matrix shape for `num_vars` variables, as `(nu, sigma)`:
/// `sigma = ceil(num_vars / 2)` column variables and `nu = floor(num_vars / 2)`
/// row variables.
fn matrix_shape(num_vars: usize) -> (usize, usize) {
    let sigma = num_vars.div_ceil(2);
    (num_vars - sigma, sigma)
}

/// dory-pcs reads `nu` and `sigma` from the proof and accepts any split with
/// `nu <= sigma`. Jolt fixes the split from the point's length, so a proof
/// with another split is rejected before Dory runs.
fn check_matrix_shape<C: DoryCurve>(
    proof: &DoryProofOf<C>,
    num_vars: usize,
) -> Result<(), OpeningsError> {
    if (proof.0.nu, proof.0.sigma) == matrix_shape(num_vars) {
        Ok(())
    } else {
        Err(OpeningsError::VerificationFailed)
    }
}

fn commit_rows_dense<C: DoryCurve, P: MultilinearPoly<C::ScalarField> + ?Sized>(
    poly: &P,
    sigma: usize,
    setup: &DoryProverSetupOf<C>,
) -> Vec<C::ArkG1> {
    let num_cols = 1usize << sigma;
    let g1_bases = srs_prefix(&setup.0.g1_vec, num_cols);

    let mut rows: Vec<Vec<C::ScalarField>> = Vec::new();
    poly.for_each_row(sigma, &mut |_, row| rows.push(row.to_vec()));

    #[cfg(feature = "parallel")]
    let row_iter = rows.par_iter();
    #[cfg(not(feature = "parallel"))]
    let row_iter = rows.iter();
    row_iter
        .map(|row| {
            let scalars: Vec<C::ArkFr> = row.iter().map(C::fr_to_ark).collect();
            C::G1Routines::msm(srs_prefix(g1_bases, scalars.len()), &scalars)
        })
        .collect()
}

fn commit_rows_one_hot<C: DoryCurve, P: MultilinearPoly<C::ScalarField> + ?Sized>(
    poly: &P,
    num_rows: usize,
    num_cols: usize,
    setup: &DoryProverSetupOf<C>,
) -> Vec<C::ArkG1> {
    let g1_bases = srs_prefix(&setup.0.g1_vec, num_cols);

    let mut cols_per_row: Vec<Vec<usize>> = vec![Vec::new(); num_rows];
    poly.for_each_one(&mut |flat_idx| {
        let row = flat_idx / num_cols;
        let col = flat_idx % num_cols;
        debug_assert!(
            row < num_rows && col < num_cols,
            "for_each_one out-of-bounds flat_idx: row={row} num_rows={num_rows} col={col} num_cols={num_cols}",
        );
        #[expect(
            clippy::indexing_slicing,
            reason = "for_each_one yields flat_idx < num_rows * num_cols, so row = flat_idx / num_cols < num_rows"
        )]
        cols_per_row[row].push(col);
    });

    #[cfg(feature = "parallel")]
    let cols_iter = cols_per_row.par_iter();
    #[cfg(not(feature = "parallel"))]
    let cols_iter = cols_per_row.iter();
    cols_iter
        .map(|cols| {
            cols.iter()
                .fold(<C::ArkG1 as DoryGroup>::identity(), |acc, &col| {
                    #[expect(
                        clippy::indexing_slicing,
                        reason = "col = flat_idx % num_cols and g1_bases has exactly num_cols bases"
                    )]
                    let base = &g1_bases[col];
                    DoryGroup::add(&acc, base)
                })
        })
        .collect()
}

fn compute_row_commitments<C: DoryCurve, P: MultilinearPoly<C::ScalarField> + ?Sized>(
    poly: &P,
    setup: &DoryProverSetupOf<C>,
) -> Result<Vec<C::ArkG1>, OpeningsError> {
    let num_vars = poly.num_vars();
    let (nu, sigma) = matrix_shape(num_vars);
    let max_cols = setup.0.g1_vec.len();
    let max_rows = setup.0.g2_vec.len();
    // An oversized polynomial must surface as the commit API's Err, not as an
    // out-of-bounds slice panic on the SRS below.
    let fits =
        sigma < usize::BITS as usize && (1usize << sigma) <= max_cols && (1usize << nu) <= max_rows;
    if !fits {
        return Err(OpeningsError::PolynomialTooLarge {
            poly_size: num_vars,
            setup_max: max_cols.ilog2() as usize + max_rows.ilog2() as usize,
        });
    }
    let num_cols = 1usize << sigma;
    let num_rows = 1usize << nu;

    Ok(if poly.is_one_hot() {
        commit_rows_one_hot::<C, P>(poly, num_rows, num_cols, setup)
    } else {
        commit_rows_dense::<C, P>(poly, sigma, setup)
    })
}

/// Pairs the row commitments into the tier-2 commitment, masked in mode `M`,
/// and returns it with the hint that opens it.
pub(crate) fn finish_rows<C: DoryCurve, M: Mode>(
    row_commitments: Vec<C::ArkG1>,
    setup: &DoryProverSetupOf<C>,
) -> (DoryCommitmentOf<C>, DoryHintOf<C>) {
    let g2_bases = srs_prefix(&setup.0.g2_vec, row_commitments.len());
    let tier_2 = C::Engine::multi_pair_g2_setup(&row_commitments, g2_bases);
    let commit_blind = M::sample::<C::ArkFr, _>(&mut OsRng);
    let tier_2 = M::mask(tier_2, &setup.0.ht, &commit_blind);
    (
        DoryCommitmentOf(C::ark_to_gt(&tier_2)),
        DoryHintOf::new(
            C::ark_to_g1_vec(row_commitments),
            C::ark_to_fr(&commit_blind),
        ),
    )
}

impl<C: DoryCurve> DoryHintOf<C> {
    fn into_ark_parts(self) -> (Vec<C::ArkG1>, C::ArkFr) {
        (
            C::g1_vec_to_ark(self.row_commitments),
            C::fr_to_ark(&self.commit_blind),
        )
    }
}

/// Bridges [`MultilinearPoly`] to dory-pcs's polynomial traits without
/// materializing the full evaluation table.
struct DorySourceAdapter<'a, C: DoryCurve, S: MultilinearPoly<C::ScalarField> + ?Sized> {
    source: &'a S,
    curve: PhantomData<fn() -> C>,
}

impl<'a, C: DoryCurve, S: MultilinearPoly<C::ScalarField> + ?Sized> DorySourceAdapter<'a, C, S> {
    fn new(source: &'a S) -> Self {
        Self {
            source,
            curve: PhantomData,
        }
    }
}

impl<C: DoryCurve, S: MultilinearPoly<C::ScalarField> + ?Sized> DoryPolynomial<C::ArkFr>
    for DorySourceAdapter<'_, C, S>
{
    fn num_vars(&self) -> usize {
        self.source.num_vars()
    }

    fn evaluate(&self, point: &[C::ArkFr]) -> C::ArkFr {
        // Dory orders multilinear variables opposite to jolt's `MultilinearPoly`
        // (its `multilinear_lagrange_basis` is the bit-reverse of jolt's), which
        // is the order the VMV commitment and the non-ZK opening already use.
        // Reverse the dory point back to jolt order so this evaluation agrees
        // with the VMV. dory only calls this to compute the ZK `y_com` value;
        // without the reversal `y_com` commits to `source.evaluate(rev(point))`
        // instead of the opening claim, and the BlindFold eval-commitment check
        // (`y_com == claim·g + blind·h`) fails.
        let native_point: Vec<C::ScalarField> = point.iter().rev().map(C::ark_to_fr).collect();
        C::fr_to_ark(&self.source.evaluate(&native_point))
    }

    fn commit<E, Mo, M1>(
        &self,
        _nu: usize,
        _sigma: usize,
        _setup: &ProverSetup<E>,
        _rng: &mut (impl RngCore + CryptoRng),
    ) -> Result<(E::GT, Vec<E::G1>, C::ArkFr), DoryError>
    where
        E: PairingCurve,
        Mo: Mode,
        M1: DoryRoutines<E::G1>,
        E::G1: DoryGroup<Scalar = C::ArkFr>,
    {
        unimplemented!(
            "DorySchemeOf pre-computes row commitments before invoking dory::prove; \
             dory::Polynomial::commit on this adapter is not exercised"
        )
    }
}

impl<C: DoryCurve, S: MultilinearPoly<C::ScalarField> + ?Sized> MultilinearLagrange<C::ArkFr>
    for DorySourceAdapter<'_, C, S>
{
    fn vector_matrix_product(
        &self,
        left_vec: &[C::ArkFr],
        _nu: usize,
        sigma: usize,
    ) -> Vec<C::ArkFr> {
        let native_left: Vec<C::ScalarField> = left_vec.iter().map(C::ark_to_fr).collect();
        let result = self.source.fold_rows(&native_left, sigma);
        result.iter().map(C::fr_to_ark).collect()
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap successful PCS operations")]

    use super::*;
    use jolt_field::{Field, Ring};
    use jolt_poly::Polynomial;
    use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn commit_rejects_polynomial_exceeding_setup_capacity<C: DoryCurve>() {
        let mut rng = ChaCha20Rng::seed_from_u64(700);
        let prover_setup = DorySchemeOf::<C>::setup_prover(2);
        let poly = Polynomial::<C::ScalarField>::random(6, &mut rng);
        let err = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap_err();
        assert!(
            matches!(err, OpeningsError::PolynomialTooLarge { .. }),
            "{err}"
        );
    }

    /// The square layout of a 4-variable polynomial is 4 rows of 4.
    const SQUARE_VARS: usize = 4;
    /// A wider layout of the same 4 variables: 2 rows of 8.
    const WIDE: (usize, usize) = (1, 3);

    /// Returns a polynomial whose square matrix has zero rows 2 and 3, and
    /// its wide twin: the same two nonzero rows, each padded with 4 zero
    /// columns. The twin is a different polynomial, but the square
    /// polynomial's commitment also commits to it under the wide layout.
    fn square_and_wide_twin<F: Field>(rng: &mut ChaCha20Rng) -> (Polynomial<F>, Polynomial<F>) {
        let zero = F::from_u64(0);
        let rows: Vec<[F; 4]> = (0..2)
            .map(|_| std::array::from_fn(|_| F::random(rng)))
            .collect();
        let square = rows.iter().flatten().copied().chain([zero; 8]).collect();
        let wide = rows
            .iter()
            .flat_map(|row| row.iter().copied().chain([zero; 4]))
            .collect();
        (Polynomial::new(square), Polynomial::new(wide))
    }

    /// Proves `wide` at `point` under the wide layout, against the square
    /// commitment that `hint` belongs to.
    fn prove_wide<C: DoryCurve, M: Mode>(
        wide: &[C::ScalarField],
        point: &[C::ScalarField],
        hint: DoryHintOf<C>,
        setup: &DoryProverSetupOf<C>,
    ) -> DoryProofOf<C> {
        let (mut row_commitments, commit_blind) = hint.into_ark_parts();
        assert!(row_commitments
            .iter()
            .skip(1 << WIDE.0)
            .all(|row| *row == <C::ArkG1 as DoryGroup>::identity()));
        row_commitments.truncate(1 << WIDE.0);
        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"matrix-shape"), b"");
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(&mut transcript);
        let (proof, _) = dory::prove::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _, _, M>(
            &DorySourceAdapter::<C, _>::new(wide),
            &ark_point::<C>(point),
            row_commitments,
            commit_blind,
            WIDE.0,
            WIDE.1,
            &setup.0,
            &mut dory_transcript,
            &mut OsRng,
        )
        .unwrap();
        dory_transcript.finish().unwrap();
        DoryProofOf(proof)
    }

    /// Runs dory's own verifier on `proof`, with no layout check.
    fn dory_accepts<C: DoryCurve>(
        commitment: &DoryCommitmentOf<C>,
        point: &[C::ScalarField],
        eval: C::ScalarField,
        proof: &DoryProofOf<C>,
        setup: &DoryVerifierSetupOf<C>,
    ) -> bool {
        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"matrix-shape"), b"");
        let mut dory_transcript = JoltToDoryTranscript::<C, _>::new(&mut transcript);
        let result = dory::verify::<C::ArkFr, C::Engine, C::G1Routines, C::G2Routines, _>(
            C::gt_to_ark(&commitment.0),
            C::fr_to_ark(&eval),
            &ark_point::<C>(point),
            &proof.0,
            (*setup.0).clone(),
            &mut dory_transcript,
        );
        result.is_ok() && dory_transcript.finish().is_ok()
    }

    /// dory accepts an opening of a square commitment under a wider layout,
    /// to the twin's evaluation. `verify` must reject it.
    fn verify_rejects_another_matrix_shape<C: DoryCurve>() {
        let mut rng = ChaCha20Rng::seed_from_u64(701);
        let prover_setup = DorySchemeOf::<C>::setup_prover(2 * WIDE.1);
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let (square, wide) = square_and_wide_twin::<C::ScalarField>(&mut rng);
        let point: Vec<C::ScalarField> = (0..SQUARE_VARS)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();
        let (commitment, hint) =
            DorySchemeOf::<C>::commit(square.evaluations(), &prover_setup).unwrap();
        let wide_eval = wide.evaluate(&point);
        assert_ne!(wide_eval, square.evaluate(&point));

        let proof = prove_wide::<C, Transparent>(wide.evaluations(), &point, hint, &prover_setup);
        assert!(dory_accepts(
            &commitment,
            &point,
            wide_eval,
            &proof,
            &verifier_setup
        ));

        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"matrix-shape"), b"");
        let result = DorySchemeOf::<C>::verify(
            &commitment,
            &point,
            wide_eval,
            &proof,
            &verifier_setup,
            &mut transcript,
        );
        assert!(
            matches!(result, Err(OpeningsError::VerificationFailed)),
            "{result:?}"
        );
    }

    /// The zero-knowledge version of [`verify_rejects_another_matrix_shape`].
    fn verify_zk_rejects_another_matrix_shape<C: DoryCurve>() {
        let mut rng = ChaCha20Rng::seed_from_u64(702);
        let prover_setup = DorySchemeOf::<C>::setup_prover(2 * WIDE.1);
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let (square, wide) = square_and_wide_twin::<C::ScalarField>(&mut rng);
        let point: Vec<C::ScalarField> = (0..SQUARE_VARS)
            .map(|_| <C::ScalarField as Field>::random(&mut rng))
            .collect();
        let (commitment, hint) =
            DorySchemeOf::<C>::commit_zk(square.evaluations(), &prover_setup).unwrap();

        let proof = prove_wide::<C, ZK>(wide.evaluations(), &point, hint, &prover_setup);
        // In ZK mode dory reads the evaluation from the proof's `y_com`.
        assert!(dory_accepts(
            &commitment,
            &point,
            C::ScalarField::from_u64(0),
            &proof,
            &verifier_setup
        ));

        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"matrix-shape"), b"");
        let result = DorySchemeOf::<C>::verify_zk(
            &commitment,
            &point,
            &proof,
            &verifier_setup,
            &mut transcript,
        );
        assert!(
            matches!(result, Err(OpeningsError::VerificationFailed)),
            "{result:?}"
        );
    }

    /// The derived Pedersen setup is the Dory SRS's G1 prefix with `h1` as
    /// the blinding generator, so Pedersen and Dory commitments share bases.
    fn derived_pedersen_setup_reuses_dory_generators<C: DoryCurve>() {
        let prover_setup = DorySchemeOf::<C>::setup_prover(6);
        let capacity = 5;
        let vc_setup = PedersenSetup::<C::G1>::derive(&prover_setup, capacity);

        let expected: Vec<C::G1> = prover_setup
            .0
            .g1_vec
            .iter()
            .take(capacity)
            .map(|g| C::ark_to_g1(*g))
            .collect();
        assert_eq!(vc_setup.message_generators, expected);
        assert_eq!(vc_setup.blinding_generator, C::ark_to_g1(prover_setup.0.h1));
        assert!(!vc_setup.blinding_generator.is_identity());
    }

    fn extract_vc_setup_produces_valid_pedersen_setup<C: DoryCurve>() {
        use jolt_crypto::{Pedersen, VectorCommitment};

        let prover_setup = DorySchemeOf::<C>::setup_prover(6);

        let capacity = 5;
        let vc_setup = PedersenSetup::<C::G1>::derive(&prover_setup, capacity);

        assert_eq!(
            <Pedersen<C::G1> as VectorCommitment>::capacity(&vc_setup),
            capacity,
        );

        let values: Vec<C::ScalarField> = (1..=3).map(C::ScalarField::from_u64).collect();
        let blinding = C::ScalarField::from_u64(42);
        let commitment =
            <Pedersen<C::G1> as VectorCommitment>::commit(&vc_setup, &values, &blinding);
        assert!(<Pedersen<C::G1> as VectorCommitment>::verify(
            &vc_setup,
            &commitment,
            &values,
            &blinding,
        ));
    }

    crate::per_curve_tests!(
        commit_rejects_polynomial_exceeding_setup_capacity,
        verify_rejects_another_matrix_shape,
        verify_zk_rejects_another_matrix_shape,
        derived_pedersen_setup_reuses_dory_generators,
        extract_vc_setup_produces_valid_pedersen_setup,
    );
}
