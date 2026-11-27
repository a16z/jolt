use super::*;

struct MleGroup<F> {
    key: RoundGroupKey,
    rows: [[F; 4]; 2],
    state: Option<MleConfiguration<F>>,
}
struct MleConfiguration<F> {
    coefficients: [F; 2],
    rows: [Vec<F>; 2],
    round: usize,
    binds: Vec<F>,
}
impl<F: Field> MleConfiguration<F> {
    fn bind(&mut self, challenge: F) {
        self.binds.push(challenge);
        for row in &mut self.rows {
            let half = row.len() / 2;
            for index in 0..half {
                let low = row[index];
                let high = row[index + half];
                row[index] = low + challenge * (high - low);
            }
            row.truncate(half);
        }
    }
}
impl<F: Field> GroupedRounds<F> for MleGroup<F> {
    fn key(&self) -> &RoundGroupKey {
        &self.key
    }
    fn configure(&mut self, inputs: &[GroupMemberInput<F>]) -> Result<(), SumcheckError<F>> {
        assert_eq!(inputs.len(), 2);
        let mut coefficients = [F::zero(); 2];
        for input in inputs {
            assert_eq!(
                input.input_claim,
                self.rows[input.slot].iter().copied().sum::<F>()
            );
            coefficients[input.slot] = input.coefficient;
        }
        self.state = Some(MleConfiguration {
            coefficients,
            rows: self.rows.map(|row| row.to_vec()),
            round: 0,
            binds: Vec::new(),
        });
        Ok(())
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let state = self.state.as_mut().unwrap();
        assert_eq!(round, state.round);
        assert_eq!(bind.is_some(), round > 0);
        if let Some(bind) = bind {
            state.bind(bind);
        }
        state.round += 1;
        let mut values = [F::zero(); 2];
        for (coefficient, row) in state.coefficients.iter().zip(&state.rows) {
            let half = row.len() / 2;
            values[0] += *coefficient * row[..half].iter().copied().sum::<F>();
            values[1] += *coefficient * row[half..].iter().copied().sum::<F>();
        }
        assert_eq!(values[0] + values[1], previous_claim);
        Ok(UnivariatePoly::new(vec![values[0], values[1] - values[0]]))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        let state = self.state.as_mut().unwrap();
        assert_eq!(state.round, 2);
        assert_eq!(state.binds.len(), 1);
        state.bind(bind);
        Ok(())
    }
    fn final_native_claim(&self, slot: usize) -> Result<F, SumcheckError<F>> {
        Ok(self.state.as_ref().unwrap().rows[slot][0])
    }
}

struct MleMember<F: Field> {
    key: RoundGroupKey,
    slot: usize,
    acknowledgements: Vec<Option<F>>,
}
impl<F: Field> ProveRounds<F> for MleMember<F> {
    fn num_rounds(&self) -> usize {
        2
    }
    fn prove_round(
        &mut self,
        _bind: Option<F>,
        _round: usize,
        _claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "individual grouped hook",
        })
    }
    fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "individual grouped hook",
        })
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        Some(RoundGroupMember {
            key: self.key.clone(),
            slot: self.slot,
        })
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F>,
        round: usize,
    ) -> Result<(), SumcheckError<F>> {
        assert_eq!(round, self.acknowledgements.len());
        self.acknowledgements.push(bind);
        Ok(())
    }
    fn accept_group_finish(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        assert_eq!(self.acknowledgements.len(), 2);
        self.acknowledgements.push(Some(bind));
        Ok(())
    }
}

#[test]
fn grouped_multiround_binding_matches_multilinear_oracle() {
    fn check<F: Field + Encoding + ChallengeCodec + 'static>(
        challenges: [F; 4],
        rows: [[F; 4]; 2],
    ) {
        let mut owner = MleGroup {
            key: RoundGroupKey::default(),
            rows,
            state: None,
        };
        let mut kernels: Vec<MleMember<F>> = (0..2)
            .map(|slot| MleMember {
                key: owner.key.clone(),
                slot,
                acknowledgements: Vec::new(),
            })
            .collect();
        let prelude = BatchPrelude::new(
            rows.iter()
                .enumerate()
                .map(|(slot, row)| BatchMember {
                    input_claim: row.iter().copied().sum(),
                    coefficient: if slot == 0 { F::one() } else { F::zero() },
                    rounds: 2,
                    offset: 1,
                })
                .collect(),
            4,
            1,
        );
        let proved = prove_registered(
            &prelude,
            &mut kernels,
            std::slice::from_mut(&mut owner),
            &mut SequentialRounds,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut ScriptedTranscript::with_script(
                prover_transcript::<Blake2b512>(&protocol_tag(b"grouped-sequence"), b""),
                challenges.to_vec(),
            ),
        )
        .unwrap();
        assert_eq!(proved.challenges, challenges);
        let x = challenges[1];
        let y = challenges[2];
        for (slot, row) in rows.iter().enumerate() {
            let oracle = row[0] * (F::one() - x) * (F::one() - y)
                + row[1] * (F::one() - x) * y
                + row[2] * x * (F::one() - y)
                + row[3] * x * y;
            assert_eq!(
                proved.member_claims[slot],
                prelude.member_output_scale(slot, &challenges).unwrap() * oracle
            );
            assert_eq!(kernels[slot].acknowledgements, vec![None, Some(x), Some(y)]);
        }
        assert_eq!(proved.final_claim, proved.member_claims[0]);
        assert_eq!(owner.state.as_ref().unwrap().binds, vec![x, y]);
    }
    check(
        [3, 7, 11, 19].map(Prime64Offset59::from_u64),
        [[2, 3, 5, 13], [17, 23, 31, 47]].map(|row| row.map(Prime64Offset59::from_u64)),
    );
    check(
        [3, 7, 11, 19].map(F128::from_raw),
        [[2, 3, 5, 13], [17, 23, 31, 47]].map(|row| row.map(F128::from_raw)),
    );
}
