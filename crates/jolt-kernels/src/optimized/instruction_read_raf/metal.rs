use super::*;
use crate::optimized::support::missing_eval_source;

pub(crate) struct MetalAddressPhaseSums<F> {
    pub(crate) shift_half: Vec<F>,
    pub(crate) left: Vec<F>,
    pub(crate) right: Vec<F>,
    pub(crate) shift_full: Vec<F>,
    pub(crate) identity: Vec<F>,
    pub(crate) upper_all_ones: Vec<F>,
    pub(crate) suffixes: Vec<Option<Vec<F>>>,
}

#[cfg(test)]
impl<F: JoltField> MetalAddressPhaseSums<F> {
    /// One address phase of the production host scan over `rows` at the
    /// already condensed `weights`: the oracle of the Metal address-phase tests.
    pub(crate) fn from_host_scan(
        rows: &[InstructionCycleRow],
        weights: &[F],
        suffix_len: usize,
    ) -> Self {
        let blocks: Vec<_> = rows.chunks(SCAN_BLOCK).map(ScanBlock::new).collect();
        let mut range: Vec<_> = blocks.iter().map(|_| None).collect();
        let mut u_evals = weights.to_vec();
        let PhaseSums { raf, suffixes } = PhaseScan::new(None, suffix_len, 2 * RISCV_XLEN).run(
            &blocks,
            &mut range,
            rows,
            &mut u_evals,
        );
        Self {
            shift_half: raf.shift_half,
            left: raf.left,
            right: raf.right,
            shift_full: raf.shift_full,
            identity: raf.identity,
            upper_all_ones: raf.upper_all_ones,
            suffixes,
        }
    }
}

pub(crate) struct CycleGather<'a, F> {
    pub(crate) val: &'a [F],
    /// One table per 16-bit lookup-index chunk, most-significant first.
    pub(crate) columns: &'a [Vec<F>],
    pub(crate) claim_bytes: &'a ConstantSuffix<u8>,
}

pub(crate) struct HostPhaseSums<F: JoltField>(Option<PhaseSums<F>>);

impl<F: JoltField> OptimizedInstructionReadRafKernel<F> {
    fn cycle_ref(&self, kind: &'static str) -> Result<&CycleState<F>, SumcheckError<F>> {
        self.cycle.as_ref().ok_or_else(|| missing_eval_source(kind))
    }

    fn cycle_mut(&mut self, kind: &'static str) -> Result<&mut CycleState<F>, SumcheckError<F>> {
        self.cycle.as_mut().ok_or_else(|| missing_eval_source(kind))
    }

    pub(crate) const fn metal_first_phase_suffix_len() -> usize {
        2 * RISCV_XLEN - CHUNK_LEN
    }

    pub(crate) fn metal_host_phase_scan(
        &mut self,
        phase: usize,
    ) -> Result<HostPhaseSums<F>, SumcheckError<F>> {
        if self.u_evals.is_empty() {
            return Ok(HostPhaseSums(None));
        }
        self.scan_phase(phase)
            .map(|sums| HostPhaseSums(Some(sums)))
            .map_err(|_| missing_eval_source("Metal read-RAF host rows became unavailable"))
    }

    pub(crate) fn metal_cycle_gather(&self) -> Option<CycleGather<'_, F>> {
        let cycle = self.cycle.as_ref()?;
        let (
            LazyFoldedRa::Lazy {
                tables: val,
                width: 1,
                ..
            },
            CycleRa::Lazy(LazyFoldedRa::Lazy {
                tables: columns,
                width: 1,
                factors: 1,
                ..
            }),
        ) = (&cycle.combined_val, &cycle.ra)
        else {
            return None;
        };
        let [val] = val.as_slice() else {
            return None;
        };
        (self.rounds.progress().bound() == self.address_bits()
            && val.len() == 256
            && columns.len() == self.dimensions.num_virtual_ra_polys()
            && columns.iter().all(|column| column.len() == 1 << 16))
        .then_some(CycleGather {
            val,
            columns,
            claim_bytes: &self.claim_columns,
        })
    }

    pub(crate) fn metal_address_phase_request(&self) -> Option<(usize, usize, Option<&[F]>)> {
        let bound = self.rounds.progress().bound();
        if !self.external_address_phases
            || bound >= self.address_bits()
            || !bound.is_multiple_of(CHUNK_LEN)
        {
            return None;
        }
        if bound == 0 {
            return self
                .initial_phase_pending
                .then(|| (0, self.suffix_len(0), None));
        }
        if self.phase_challenges.len() != CHUNK_LEN {
            return None;
        }
        let phase = bound / CHUNK_LEN;
        Some((
            phase,
            self.suffix_len(phase),
            Some(self.v_tables.get(phase - 1)?),
        ))
    }

    pub(crate) fn metal_install_address_phase(
        &mut self,
        phase: usize,
        host: HostPhaseSums<F>,
        device: MetalAddressPhaseSums<F>,
    ) {
        self.initial_phase_pending = false;
        let device = PhaseSums {
            raf: RafSums {
                shift_half: device.shift_half,
                left: device.left,
                right: device.right,
                shift_full: device.shift_full,
                identity: device.identity,
                upper_all_ones: device.upper_all_ones,
            },
            suffixes: device.suffixes,
        };
        self.install_phase(
            phase,
            match host.0 {
                Some(host) => device.merge(host),
                None => device,
            },
        );
    }

    pub(crate) fn metal_bind_address(
        &mut self,
        challenge: F,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.bind(challenge)
    }

    /// Counts as the round's message in the kernel's round order, so the
    /// host rounds after the handoff continue from it.
    pub(crate) fn metal_address_message(&mut self, previous_claim: F) -> UnivariatePoly<F> {
        let message = self.address_message(previous_claim);
        self.rounds.record_message();
        message
    }

    pub(crate) fn metal_snap_claim_columns(&mut self) {
        if let ScanRows::Collected { rows, .. } = &self.rows {
            self.claim_columns = Self::snap_claim_columns(rows);
        }
    }

    pub(crate) fn metal_claim_columns_of(
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Arc<ConstantSuffix<u8>> {
        Self::snap_claim_columns(rows)
    }

    pub(crate) fn metal_adopt_claim_columns(&mut self, columns: Arc<ConstantSuffix<u8>>) -> bool {
        let covers =
            matches!(&self.rows, ScanRows::Collected { rows, .. } if rows.len() == columns.len());
        if covers {
            self.claim_columns = columns;
        }
        covers
    }

    pub(crate) fn metal_claim_columns(&self, cycles: usize) -> Option<Arc<ConstantSuffix<u8>>> {
        (self.claim_columns.len() == cycles).then(|| Arc::clone(&self.claim_columns))
    }

    pub(crate) fn metal_at_cycle_entry(&self) -> bool {
        self.rounds.progress().bound() + 1 == self.address_bits()
    }

    pub(crate) fn metal_address_rounds(&self) -> usize {
        self.address_bits()
    }

    pub(crate) fn metal_factor_count(&self) -> usize {
        1 + self.dimensions.num_virtual_ra_polys()
    }

    pub(crate) fn metal_enter_cycle(&mut self, challenge: F) -> Result<(), SumcheckKernelError<F>> {
        if self.rounds.progress().bound() + 1 != self.address_bits() {
            return Err(missing_eval_source(
                "Metal read-RAF cycle entry off the last address round",
            )
            .into());
        }
        self.bind(challenge)
    }

    /// Counts as the round's message in the kernel's round order, so the
    /// host rounds after the handoff continue from it.
    pub(crate) fn metal_host_cycle_message(
        &mut self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let message = self.cycle_message(round, previous_claim)?;
        self.rounds.record_message();
        Ok(message)
    }

    pub(crate) fn metal_release_cycle_factors(&mut self) -> Result<(), SumcheckError<F>> {
        let cycle = self.cycle_mut("Metal read-RAF release before the cycle rounds")?;
        cycle.combined_val = LazyFoldedRa::Dense(Vec::new());
        cycle.ra = CycleRa::Lazy(LazyFoldedRa::Dense(Vec::new()));
        Ok(())
    }

    pub(crate) fn metal_cycle_weights(&self) -> Result<(&[F], &[F]), SumcheckError<F>> {
        let cycle = self.cycle_ref("Metal read-RAF weights before the cycle rounds")?;
        Ok((cycle.gruen.e_in_current(), cycle.gruen.e_out_current()))
    }

    pub(crate) fn metal_bind_offloaded(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.rounds.progress().bound();
        self.cycle_mut("Metal read-RAF bind before the cycle rounds")?
            .gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.push_cycle_challenge(challenge);
        self.rounds.advance();
        Ok(())
    }

    /// Counts as the round's message in the kernel's round order, so the
    /// host rounds after the handoff continue from it.
    pub(crate) fn metal_cycle_message(
        &mut self,
        q_evals: &[F],
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let round = self.rounds.progress().bound();
        let message = self
            .cycle_ref("Metal read-RAF message before the cycle rounds")?
            .gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom_non_vanishing(
                q_evals,
                previous_claim,
                round,
                "Metal read-RAF round with a vanishing eq factor",
            )?;
        self.rounds.record_message();
        Ok(message)
    }

    pub(crate) fn metal_restore_dense(
        &mut self,
        tables: Vec<Vec<F>>,
    ) -> Result<(), SumcheckError<F>> {
        if tables.len() != self.metal_factor_count() {
            return Err(missing_eval_source(
                "Metal read-RAF readback with the wrong factor count",
            ));
        }
        let cycle = self.cycle_mut("Metal read-RAF readback before the cycle rounds")?;
        let mut tables = tables.into_iter().map(Polynomial::new);
        cycle.combined_val = LazyFoldedRa::Dense(tables.by_ref().take(1).collect());
        cycle.ra = CycleRa::Lazy(LazyFoldedRa::Dense(tables.collect()));
        Ok(())
    }
}
