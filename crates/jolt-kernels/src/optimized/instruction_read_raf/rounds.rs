use super::*;
use crate::SumcheckKernelError;

impl<F: JoltField> Drop for OptimizedInstructionReadRafKernel<F> {
    fn drop(&mut self) {
        if let Some(Err(payload)) = self.early_flag_masses.take().map(JoinHandle::join) {
            if !std::thread::panicking() {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

impl<F: JoltField> OptimizedInstructionReadRafKernel<F> {
    pub(super) fn snap_claim_columns(
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Arc<ConstantSuffix<u8>> {
        let packed = rows.representatives();
        Arc::new(ConstantSuffix::new(
            map_indices(packed.len(), |j| {
                claim_byte(packed[j].table_index(), packed[j].raf_flag())
            }),
            rows.len(),
        ))
    }

    pub(super) fn combined_table(&self) -> Vec<F> {
        let gamma_sqr = self.gamma * self.gamma;
        let empty_bits = LookupBits::new(0, 0);
        let table_values: Vec<F> = LookupTableKind::<RISCV_XLEN>::iter()
            .map(|table| {
                let suffix_evals: Vec<SuffixEval<F>> = table
                    .suffixes()
                    .iter()
                    .map(|suffix| SuffixEval::from(F::from_u64(suffix.suffix_mle(empty_bits))))
                    .collect();
                table.combine(&self.prefix_checkpoints, &suffix_evals)
            })
            .collect();
        let raf_interleaved =
            self.gamma * self.raf_left.checkpoint + gamma_sqr * self.raf_right.checkpoint;
        // The identity branch is selected by `raf_flag`, so folding
        // γ³·U(r_address) in here applies the mask without a separate
        // cycle-indexed polynomial.
        let mut raf_identity = gamma_sqr * self.raf_identity.checkpoint;
        if CANONICAL_INSTRUCTION_ADDRESS {
            raf_identity += gamma_sqr * self.gamma * self.raf_upper_all_ones.checkpoint;
        }

        (0..=u8::MAX)
            .map(|packed| {
                let table_value = usize::from(packed & 0x7f)
                    .checked_sub(1)
                    .and_then(|table| table_values.get(table))
                    .map_or_else(F::zero, |value| *value);
                let raf_value = if packed & 0x80 == 0 {
                    raf_interleaved
                } else {
                    raf_identity
                };
                table_value + raf_value
            })
            .collect()
    }

    fn init_cycle_rounds(&mut self) -> Result<(), SumcheckKernelError<F>> {
        let combined_table = self.combined_table();

        // `ra_i = Π_{phases p of i} v_p[chunk_p]`: phase pairs tensor into
        // 2^16-entry columns over 16-bit lookup-index chunks, so 16-bit
        // virtual chunks gather without multiplying; wider ones factor into
        // several columns.
        let phases_per_ra = self.phases() / self.dimensions.num_virtual_ra_polys();
        let phases_per_column = phases_per_ra.min(2);
        let v_tables = std::mem::take(&mut self.v_tables);
        let columns = self.phases() / phases_per_column;
        let column_tables = map_indices(columns, |column| {
            let start = column * phases_per_column;
            Self::column_table(&v_tables[start..start + phases_per_column])
        });
        let chunk_bits = phases_per_column * CHUNK_LEN;
        let factors = phases_per_ra / phases_per_column;
        // Past this handoff the cycle tables own the rows.
        let released = ScanRows::Collected {
            rows: Arc::new(Vec::new().into()),
            blocks: Vec::new(),
        };
        let ra = match std::mem::replace(&mut self.rows, released) {
            ScanRows::Collected { rows, .. } => {
                // Snap the packed output-claim facts first: past this handoff
                // the final flag walk reads one byte per cycle, not the 40 B
                // Akita row. The Metal backend may have supplied the packed column before the handoff.
                if self.claim_columns.len() != rows.len() {
                    self.claim_columns = Self::snap_claim_columns(&rows);
                }
                CycleRa::Lazy(LazyFoldedRa::factored(
                    column_tables,
                    factors,
                    LAZY_MAX_WIDTH,
                    LookupIndexChunks::new(rows, columns, chunk_bits),
                ))
            }
            ScanRows::Resident { lookup_indices, .. } => {
                // The streamed rounds read the combined value by pair row, so
                // the family's suffix starts no earlier than the claim
                // column's.
                let ra = StreamedFoldedRa::factored(
                    column_tables,
                    factors,
                    LAZY_MAX_WIDTH,
                    LookupIndexDigits::new(columns, chunk_bits),
                    lookup_indices,
                    self.dimensions.log_t(),
                    self.claim_columns.prefix_len(),
                )
                .map_err(rows_unavailable)?;
                // A one-cycle domain has no bind to materialize at.
                match ra.single_cycle().map_err(rows_unavailable)? {
                    Some(dense) => CycleRa::Lazy(dense),
                    None => CycleRa::Streamed(ra),
                }
            }
        };

        self.cycle = Some(CycleState {
            gruen: GruenSplitEqPolynomial::new(&self.r_reduction, BindingOrder::LowToHigh),
            combined_val: LazyFoldedRa::factored(
                vec![combined_table],
                1,
                LAZY_MAX_WIDTH,
                ClaimBytes(Arc::clone(&self.claim_columns)),
            ),
            ra,
        });

        // The address-phase state is dead past this point; the collected rows
        // live on in the lazy RA source until it materializes.
        self.u_evals = Vec::new();
        self.prefix_tables = Vec::new();
        self.suffix_tables = Vec::new();
        self.range = Vec::new();
        Ok(())
    }

    /// `⊗ v_tables`, most significant first.
    fn column_table(v_tables: &[Vec<F>]) -> Vec<F> {
        let mut table = vec![F::one()];
        for v in v_tables {
            table = table
                .iter()
                .flat_map(|high| v.iter().map(move |low| *high * *low))
                .collect();
        }
        table
    }

    pub(super) fn bind(&mut self, challenge: F) -> Result<(), SumcheckKernelError<F>> {
        let round = self.rounds.progress().bound();
        if round < self.address_bits() {
            if self.bind_address(challenge) {
                let phase = round / CHUNK_LEN;
                if phase + 1 < self.phases() {
                    self.init_phase(phase + 1).map_err(rows_unavailable)?;
                } else {
                    self.init_cycle_rounds()?;
                }
            }
        } else {
            self.bind_cycle(challenge)?;
            self.push_cycle_challenge(challenge);
        }
        self.rounds.advance();
        Ok(())
    }

    pub(super) fn bind_address(&mut self, challenge: F) -> bool {
        let bind_dense = |table: &mut Polynomial<F>| {
            table.bind_with_order(challenge, BindingOrder::HighToLow);
        };
        // A phase's tables start at 256 entries and halve every round:
        // binding sequentially costs less than dispatching a parallel region.
        self.prefix_tables.iter_mut().for_each(bind_dense);
        self.suffix_tables
            .iter_mut()
            .for_each(|(_, suffixes)| suffixes.iter_mut().for_each(bind_dense));
        self.raf_left.bind(challenge);
        self.raf_right.bind(challenge);
        self.raf_identity.bind(challenge);
        if CANONICAL_INSTRUCTION_ADDRESS {
            self.raf_upper_all_ones.bind(challenge);
        }
        self.phase_challenges.push(challenge);

        if self.phase_challenges.len() == CHUNK_LEN {
            self.v_tables.push(eq_table(&self.phase_challenges));
            for (&index, table) in self.prefix_indices.iter().zip(&self.prefix_tables) {
                self.prefix_checkpoints[index] = PrefixEval::from(table.evals()[0]);
            }
            self.raf_left.checkpoint = self.raf_left.prefix.evals()[0];
            self.raf_right.checkpoint = self.raf_right.prefix.evals()[0];
            self.raf_identity.checkpoint = self.raf_identity.prefix.evals()[0];
            if CANONICAL_INSTRUCTION_ADDRESS {
                self.raf_upper_all_ones.checkpoint = self.raf_upper_all_ones.prefix.evals()[0];
            }

            true
        } else {
            false
        }
    }

    pub(super) fn bind_cycle(&mut self, challenge: F) -> Result<(), SumcheckKernelError<F>> {
        let round = self.rounds.progress().bound();
        let cycle = self
            .cycle
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource { kind: "opening" })?;
        cycle
            .gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        cycle.combined_val.bind(challenge);
        match &mut cycle.ra {
            CycleRa::Lazy(ra) => ra.bind(challenge),
            CycleRa::Streamed(ra) => {
                if let Some(dense) = ra.bind(challenge).map_err(rows_unavailable)? {
                    cycle.ra = CycleRa::Lazy(dense);
                }
            }
        }
        Ok(())
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for OptimizedInstructionReadRafKernel<F> {
    fn num_rounds(&self) -> usize {
        self.dimensions.sumcheck_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let message = if self.rounds.progress().bound() < self.address_bits() {
            self.address_message(previous_claim)
        } else {
            self.cycle_message(round, previous_claim)?
        };
        self.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        self.bind(bind)
    }
}
