#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail loudly"
)]

use bincode::config::standard;
use bincode::serde::{decode_from_slice, encode_to_vec};
use jolt_crypto::Commitment;
use jolt_field::{One, Prime128Offset6A23801F, Ring, Zero};
use jolt_openings::{CommitmentScheme, OpeningsError, VerifierCommitmentScheme};
use jolt_poly::{CompressedPoly, MultilinearPoly, Polynomial};
use jolt_r1cs::ConstraintMatrices;
use jolt_spartan_prover::prove;
use jolt_spartan_verifier::{SpartanError, SpartanKey};
use jolt_sumcheck::SumcheckError;
use jolt_transcript::{
    protocol_tag, prover_transcript, Blake2b512, Encoding, FieldTranscript, ProverState,
};
use serde::{Deserialize, Serialize};

type Fp = Prime128Offset6A23801F;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MockPcs<const TAG: u8>;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct MockCommitment {
    evaluations: Vec<Fp>,
}

impl Encoding for MockCommitment {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.evaluations
            .iter()
            .flat_map(|evaluation| evaluation.encode().as_ref().to_vec())
            .collect::<Vec<u8>>()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MockProof {
    evaluations: Vec<Fp>,
    binding: Fp,
}

impl<const TAG: u8> Commitment for MockPcs<TAG> {
    type Output = MockCommitment;
}

impl<const TAG: u8> VerifierCommitmentScheme for MockPcs<TAG> {
    type Field = Fp;
    type Proof = MockProof;
    type VerifierSetup = ();
    type VerificationContext<'a> = ();

    const INSTANCE_TAG: &'static [u8] = match TAG {
        1 => b"mock-fp128-1",
        2 => b"mock-fp128-2",
        _ => panic!("MockPcs is instantiated only with TAG 1 or 2"),
    };

    fn verify(
        commitment: &Self::Output,
        point: &[Self::Field],
        eval: Self::Field,
        proof: &Self::Proof,
        _setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError> {
        let num_vars = u32::try_from(point.len()).map_err(|_| OpeningsError::VerificationFailed)?;
        let expected_len = 1usize
            .checked_shl(num_vars)
            .ok_or(OpeningsError::VerificationFailed)?;
        if commitment.evaluations.len() != expected_len
            || commitment.evaluations != proof.evaluations
        {
            return Err(OpeningsError::VerificationFailed);
        }
        transcript.append(&u64::from(TAG));
        transcript.append(commitment);
        transcript.append(&eval);
        let binding = transcript.challenge()?;
        if proof.binding != binding {
            return Err(OpeningsError::VerificationFailed);
        }
        let poly = Polynomial::new(proof.evaluations.clone());
        if poly.evaluate(point) != eval {
            return Err(OpeningsError::VerificationFailed);
        }
        Ok(())
    }
}

impl<const TAG: u8> CommitmentScheme for MockPcs<TAG> {
    type ProverSetup = ();
    type OpeningHint = MockCommitment;
    type SetupParams = ();

    fn setup(_params: Self::SetupParams) -> Result<((), ()), OpeningsError> {
        Ok(((), ()))
    }

    fn verifier_setup(_prover_setup: &()) {}

    fn commit<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        _setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        let commitment = MockCommitment {
            evaluations: poly.to_dense().into_owned(),
        };
        Ok((commitment.clone(), commitment))
    }

    fn open<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        _point: &[Self::Field],
        eval: Self::Field,
        _setup: &Self::ProverSetup,
        hint: Option<Self::OpeningHint>,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::Proof, OpeningsError> {
        let evaluations = poly.to_dense().into_owned();
        let commitment = hint.unwrap_or_else(|| MockCommitment {
            evaluations: evaluations.clone(),
        });
        transcript.append(&u64::from(TAG));
        transcript.append(&commitment);
        transcript.append(&eval);
        let binding = transcript.challenge()?;
        Ok(MockProof {
            evaluations,
            binding,
        })
    }
}

fn matrices() -> ConstraintMatrices<Fp> {
    let one = Fp::one();
    ConstraintMatrices::new(
        3,
        5,
        vec![
            vec![(2, one)],
            vec![(3, one)],
            vec![(4, one), (0, Fp::from_u64(5))],
        ],
        vec![vec![(2, one)], vec![(2, one)], vec![(0, one)]],
        vec![vec![(3, one)], vec![(4, one)], vec![(1, one)]],
    )
}

fn key() -> SpartanKey<Fp> {
    SpartanKey::new(matrices(), 1, [19; 32]).unwrap()
}
fn public() -> [Fp; 1] {
    [Fp::from_u64(32)]
}
fn witness() -> [Fp; 3] {
    [3, 9, 27].map(Fp::from_u64)
}
fn transcript() -> ProverState<Blake2b512> {
    prover_transcript::<Blake2b512>(&protocol_tag(b"spartan-test"), b"")
}

fn check_backend<PCS: CommitmentScheme<Field = Fp>>(pk: &PCS::ProverSetup, vk: &PCS::VerifierSetup)
where
    PCS::Output: Encoding,
{
    let key = key();
    let mut pt = transcript();
    let proof = prove::<PCS>(&key, &public(), &witness(), pk, &mut pt).unwrap();
    let mut vt = transcript();
    key.verify::<PCS>(&public(), &proof, vk, &mut vt).unwrap();
    let (prover_next, verifier_next): (Fp, Fp) = (pt.challenge().unwrap(), vt.challenge().unwrap());
    assert_eq!(prover_next, verifier_next);
    let bytes = encode_to_vec(&proof, standard()).unwrap();
    let (decoded, used) = decode_from_slice(&bytes, standard()).unwrap();
    assert_eq!(used, bytes.len());
    key.verify::<PCS>(&public(), &decoded, vk, &mut transcript())
        .unwrap();
    assert!(key
        .verify::<PCS>(&[Fp::from_u64(33)], &proof, vk, &mut transcript())
        .is_err());
}

#[test]
fn cube_plus_five_with_non_power_of_two_rows_and_witness() {
    check_backend::<MockPcs<1>>(&(), &());
    let projected = matrices()
        .project_column_range(
            &[1, 2, 3].map(Fp::from_u64),
            2,
            3,
            [2, 3, 5].map(Fp::from_u64),
        )
        .unwrap();
    assert_eq!(projected, [11, 9, 16].map(Fp::from_u64));
}

#[test]
fn same_relation_works_with_alternate_pcs() {
    check_backend::<MockPcs<2>>(&(), &());
    let key = key();
    let proof = prove::<MockPcs<1>>(&key, &public(), &witness(), &(), &mut transcript()).unwrap();
    assert!(matches!(
        key.verify::<MockPcs<2>>(&public(), &proof, &(), &mut transcript()),
        Err(SpartanError::Opening(OpeningsError::VerificationFailed))
    ));
}

#[test]
fn one_row_one_witness_and_no_public_input_are_supported() {
    let one = Fp::one();
    let m = ConstraintMatrices::new(
        1,
        2,
        vec![vec![(1, one)]],
        vec![vec![(1, one)]],
        vec![vec![(0, Fp::from_u64(9))]],
    );
    let key = SpartanKey::new(m, 0, [19; 32]).unwrap();
    let proof = prove::<MockPcs<1>>(&key, &[], &[Fp::from_u64(3)], &(), &mut transcript()).unwrap();
    key.verify::<MockPcs<1>>(&[], &proof, &(), &mut transcript())
        .unwrap();
}

#[test]
fn bad_inputs_and_malformed_matrices_reject() {
    assert!(matches!(
        prove::<MockPcs<1>>(&key(), &[], &witness(), &(), &mut transcript()),
        Err(SpartanError::PublicInputs)
    ));
    assert!(matches!(
        prove::<MockPcs<1>>(&key(), &public(), &[], &(), &mut transcript()),
        Err(SpartanError::WitnessLength)
    ));
    assert!(matches!(
        prove::<MockPcs<1>>(&key(), &public(), &[Fp::zero(); 3], &(), &mut transcript()),
        Err(SpartanError::Unsatisfied(_))
    ));
    let mut m = matrices();
    m.a[0][0].0 = 5;
    assert!(SpartanKey::new(m, 1, [0; 32]).is_err());
    let mut m = matrices();
    let _ = m.b.pop();
    assert!(SpartanKey::new(m, 1, [0; 32]).is_err());
    for public_count in [4, 5, usize::MAX] {
        assert!(SpartanKey::new(matrices(), public_count, [0; 32]).is_err());
    }
    let mut m = matrices();
    m.num_vars = usize::MAX;
    assert!(SpartanKey::new(m, 0, [0; 32]).is_err());
    assert!(SpartanKey::new(
        ConstraintMatrices::<Fp>::new(0, 2, vec![], vec![], vec![]),
        0,
        [0; 32]
    )
    .is_err());
}

#[test]
fn relation_digest_binds_encoding_of_evaluation_equivalent_matrices() {
    let proof = prove::<MockPcs<1>>(&key(), &public(), &witness(), &(), &mut transcript()).unwrap();
    let mut m = matrices();
    m.c[0] = vec![(3, Fp::from_u64(2)), (3, -Fp::one())];
    m.b[0].push((1, Fp::zero()));
    let equivalent = SpartanKey::new(m, 1, [19; 32]).unwrap();
    let equivalent_proof =
        prove::<MockPcs<1>>(&equivalent, &public(), &witness(), &(), &mut transcript()).unwrap();
    equivalent
        .verify::<MockPcs<1>>(&public(), &equivalent_proof, &(), &mut transcript())
        .unwrap();
    assert!(equivalent
        .verify::<MockPcs<1>>(&public(), &proof, &(), &mut transcript())
        .is_err());
    let another_policy = SpartanKey::new(matrices(), 1, [20; 32]).unwrap();
    assert!(another_policy
        .verify::<MockPcs<1>>(&public(), &proof, &(), &mut transcript())
        .is_err());
}

#[test]
fn proof_claims_commitment_and_opening_are_bound() {
    let key = key();
    let proof = prove::<MockPcs<1>>(&key, &public(), &witness(), &(), &mut transcript()).unwrap();
    let reject = |proof: &_| {
        assert!(key
            .verify::<MockPcs<1>>(&public(), proof, &(), &mut transcript())
            .is_err());
    };
    for index in 0..3 {
        let mut changed = proof.clone();
        changed.outer_evaluations[index] += Fp::one();
        reject(&changed);
    }
    let mut changed = proof.clone();
    changed.witness_evaluation += Fp::one();
    reject(&changed);
    let mut changed = proof.clone();
    changed.witness_commitment.evaluations[0] += Fp::one();
    reject(&changed);
    let mut changed = proof.clone();
    changed.opening.evaluations[0] += Fp::one();
    reject(&changed);
    let mut changed = proof.clone();
    changed.opening.binding += Fp::one();
    reject(&changed);
    for outer in [true, false] {
        let mut changed = proof.clone();
        let round = if outer {
            &mut changed.outer.round_polynomials[0]
        } else {
            &mut changed.inner.round_polynomials[0]
        };
        let mut coefficients = round.coeffs_except_linear_term().to_vec();
        coefficients[0] += Fp::one();
        *round = CompressedPoly::new(coefficients);
        reject(&changed);
    }
}

#[test]
fn exact_round_counts_and_degrees_are_enforced() {
    let key = key();
    let proof = prove::<MockPcs<1>>(&key, &public(), &witness(), &(), &mut transcript()).unwrap();
    for outer in [true, false] {
        let mut changed = proof.clone();
        let rounds = if outer {
            &mut changed.outer.round_polynomials
        } else {
            &mut changed.inner.round_polynomials
        };
        rounds[0] = CompressedPoly::new(vec![Fp::zero(); if outer { 4 } else { 3 }]);
        assert!(matches!(
            key.verify::<MockPcs<1>>(&public(), &changed, &(), &mut transcript()),
            Err(SpartanError::Sumcheck(
                SumcheckError::DegreeBoundExceeded { .. }
            ))
        ));
        let mut changed = proof.clone();
        let rounds = if outer {
            &mut changed.outer.round_polynomials
        } else {
            &mut changed.inner.round_polynomials
        };
        let _ = rounds.pop();
        assert!(matches!(
            key.verify::<MockPcs<1>>(&public(), &changed, &(), &mut transcript()),
            Err(SpartanError::Sumcheck(
                SumcheckError::WrongNumberOfRounds { .. }
            ))
        ));
    }
}

#[test]
fn unequal_row_and_witness_padding_accepts() {
    let one = Fp::one();
    let m = ConstraintMatrices::new(
        3,
        2,
        vec![vec![(1, one)], vec![(1, one)], vec![(0, one)]],
        vec![vec![(1, one)], vec![(0, one)], vec![(0, one)]],
        vec![
            vec![(0, Fp::from_u64(9))],
            vec![(0, Fp::from_u64(3))],
            vec![(0, one)],
        ],
    );
    let key = SpartanKey::new(m, 0, [19; 32]).unwrap();
    let proof = prove::<MockPcs<1>>(&key, &[], &[Fp::from_u64(3)], &(), &mut transcript()).unwrap();
    assert_eq!(proof.outer.round_polynomials.len(), 2);
    assert_eq!(proof.inner.round_polynomials.len(), 1);
    key.verify::<MockPcs<1>>(&[], &proof, &(), &mut transcript())
        .unwrap();
}
