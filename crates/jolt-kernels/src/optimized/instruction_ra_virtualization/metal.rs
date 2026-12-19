use super::{OptimizedInstructionRaVirtualizationKernel, Selectors};
use crate::optimized::lazy_ra::LazyFoldedRa;
use crate::optimized::support::{eq_round_error, missing_eval_source, GruenRoundMessage};
use crate::reference::views::eq_table;
use crate::KernelError;
use jolt_claims::protocols::jolt::geometry::dimensions::committed_address_chunks;
use jolt_field::JoltField;
use jolt_poly::{GruenSplitEqPolynomial, Polynomial, UnivariatePoly};
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;

/// Stage-5 address and read-RAF cycle points parked so stage 6b can precompute round 0.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct InstructionRaSeed<F: JoltField> {
    pub address: Vec<F>,
    pub cycle: Vec<F>,
}

impl<F: JoltField> InstructionRaSeed<F> {
    pub(crate) fn metal_first_round(&self, chunk_bits: usize) -> Option<(Vec<F>, Vec<F>, Vec<F>)> {
        if chunk_bits == 0 || !self.address.len().is_multiple_of(chunk_bits) {
            return None;
        }
        let tables = committed_address_chunks(&self.address, chunk_bits)
            .iter()
            .flat_map(|chunk| eq_table(chunk))
            .collect();
        let (inner, outer) = GruenSplitEqPolynomial::low_to_high_first_round_tables(&self.cycle);
        Some((tables, inner, outer))
    }
}

impl<F: JoltField> OptimizedInstructionRaVirtualizationKernel<F> {
    pub(crate) fn metal_offloaded(
        relation: &InstructionRaVirtualization<F>,
        gamma: F,
    ) -> Result<Option<(Self, Vec<F>)>, KernelError<F>> {
        let chunk_bits = relation.committed_chunk_bits();
        let mut flat = Vec::new();
        let mut supported = false;
        let kernel = Self::with_selectors(relation, gamma, |tables, _, _| {
            supported = relation.dimensions().num_committed_per_virtual() == 4
                && matches!(chunk_bits, 4 | 8)
                && tables.len() == 128 / chunk_bits
                && tables.iter().all(|table| table.len() == 1 << chunk_bits);
            if supported {
                flat.reserve_exact(tables.len() << chunk_bits);
                for table in &tables {
                    flat.extend_from_slice(table);
                }
            }
            Ok(Selectors::Lazy(LazyFoldedRa::Dense(Vec::new())))
        })?;
        Ok(
            (supported && kernel.active_virtuals == kernel.opening_unscale.len())
                .then_some((kernel, flat)),
        )
    }

    pub(crate) fn metal_num_polys(&self) -> usize {
        self.opening_unscale.len() * self.num_committed_per_virtual
    }

    pub(crate) fn metal_weights(&self) -> Result<(&[F], &[F]), SumcheckError<F>> {
        if self.rounds.progress().bound() >= self.rounds.progress().total() {
            return Err(missing_eval_source(
                "Metal instruction RA weights after the final bind",
            ));
        }
        Ok((self.gruen.e_in_current(), self.gruen.e_out_current()))
    }

    pub(crate) fn metal_bind_offloaded(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let round = self.rounds.progress().bound();
        if round >= self.rounds.progress().total() {
            return Err(missing_eval_source(
                "Metal instruction RA bind past the last round",
            ));
        }
        self.gruen
            .round_mut()
            .ok_or_else(|| eq_round_error(round))?
            .bind(challenge);
        self.rounds.advance();
        Ok(())
    }

    pub(crate) fn metal_weigh_virtuals(&self, gamma: F, virtuals: &[[F; 4]]) -> Option<[F; 4]> {
        (virtuals.len() == self.opening_unscale.len()).then(|| {
            virtuals
                .iter()
                .rev()
                .fold([F::zero(); 4], |sums, virtual_q| {
                    std::array::from_fn(|sample| sums[sample] * gamma + virtual_q[sample])
                })
        })
    }

    /// Counts as the round's message in the kernel's round order, so the
    /// host rounds after the handoff continue from it.
    pub(crate) fn metal_message(
        &mut self,
        q_evals: [F; 4],
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let round = self.rounds.progress().bound();
        let message = self
            .gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom_non_vanishing(
                &q_evals,
                previous_claim,
                round,
                "Metal instruction RA round with a vanishing eq factor",
            )?;
        self.rounds.record_message();
        Ok(message)
    }

    pub(crate) fn metal_restore_dense(
        &mut self,
        flat_tables: &[F],
        elements: usize,
    ) -> Result<(), SumcheckError<F>> {
        let remaining = self.rounds.progress().total() - self.rounds.progress().bound();
        if u32::try_from(remaining)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift))
            != Some(elements)
            || flat_tables.len() != self.metal_num_polys() * elements
        {
            return Err(missing_eval_source(
                "Metal instruction RA dense tail with the wrong geometry",
            ));
        }
        self.folded_ra = Selectors::Lazy(LazyFoldedRa::Dense(
            flat_tables
                .chunks_exact(elements)
                .map(|table| Polynomial::new(table.to_vec()))
                .collect(),
        ));
        Ok(())
    }
}
