//! Two-pass reduction of cycle columns evaluated at several points.
//! See the RAM RA kernel for the projection and binding identities.

use jolt_field::{Accumulator, JoltField};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::support::{bind_pairs, gamma_powers_array, map_reduce_chunks, RoundProgress};
use crate::reference::views::eq_table;
use crate::{KernelError, MaybeAllocative, SumcheckKernelError};

#[doc(hidden)]
pub const fn cycle_prefix_vars(log_t: usize) -> usize {
    log_t / 2
}

/// Project each term against its high equality weights, then fold the
/// underlying columns in high-cycle order. Terms are grouped by column,
/// with the same number of points per column.
#[doc(hidden)]
pub trait CycleScanner<F: JoltField, const TERMS: usize, const COLUMNS: usize>:
    Send + MaybeAllocative + 'static
{
    fn build_q(
        &self,
        eq_hi: &[Vec<F>; TERMS],
        width: usize,
    ) -> Result<[Vec<F>; TERMS], KernelError<F>>;
    fn fold(
        self,
        eq_prefix: &[F],
        height: usize,
    ) -> Result<[Vec<F>; COLUMNS], SumcheckKernelError<F>>;
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F: JoltField, S, const TERMS: usize, const COLUMNS: usize> {
    Prefix {
        q: [Vec<F>; TERMS],
        scanner: S,
        challenges: Vec<F>,
    },
    Suffix([Vec<F>; COLUMNS]),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CycleEq<F> {
    levels: Vec<Vec<F>>,
    point: Vec<F>,
    bound: F,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct CycleReduction<F: JoltField, S, const TERMS: usize, const COLUMNS: usize> {
    progress: RoundProgress,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma_powers: [F; TERMS],
    eq: [CycleEq<F>; TERMS],
    phase: Phase<F, S, TERMS, COLUMNS>,
}

impl<
        F: JoltField,
        S: CycleScanner<F, TERMS, COLUMNS>,
        const TERMS: usize,
        const COLUMNS: usize,
    > CycleReduction<F, S, TERMS, COLUMNS>
{
    pub(super) fn new(
        cycle_points: [&[F]; TERMS],
        gamma: F,
        scanner: S,
    ) -> Result<Self, KernelError<F>> {
        const {
            assert!(COLUMNS > 0 && TERMS >= COLUMNS && TERMS.is_multiple_of(COLUMNS));
        }
        let log_t = cycle_points[0].len();
        let gamma_powers = gamma_powers_array(gamma);
        let prefix_bits = cycle_prefix_vars(log_t);
        let suffix_bits = log_t - prefix_bits;
        // Each cached level supplies the equality weights above the current
        // pair. The top suffix level goes directly to the scanner.
        let mut eq = cycle_points.map(|point| CycleEq {
            levels: EqPolynomial::evals_cached_msb(&point[..suffix_bits], None),
            point: point.to_vec(),
            bound: F::one(),
        });
        let eq_hi = eq
            .each_mut()
            .map(|term| term.levels.swap_remove(suffix_bits));

        let phase = if prefix_bits == 0 {
            Phase::Suffix(checked_fold(scanner, &[F::one()], 1 << suffix_bits)?)
        } else {
            let width = 1 << prefix_bits;
            let q = scanner.build_q(&eq_hi, width)?;
            if q.iter().any(|column| column.len() != width) {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong cycle reduction prefix column length",
                });
            }
            drop(eq_hi);
            for term in &mut eq {
                term.levels.extend(EqPolynomial::evals_cached_msb(
                    &term.point[suffix_bits..log_t - 1],
                    None,
                ));
            }
            Phase::Prefix {
                q,
                scanner,
                challenges: Vec::with_capacity(prefix_bits),
            }
        };

        Ok(Self {
            progress: RoundProgress::new(log_t),
            gamma_powers,
            eq,
            phase,
        })
    }

    pub(super) fn bound_eq(&self) -> Result<[F; TERMS], SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        Ok(self.eq.each_ref().map(|term| term.bound))
    }

    pub(super) fn outputs(&self) -> Result<[F; COLUMNS], SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let Phase::Suffix(h) = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "cycle reduction fully bound but still in the prefix phase",
            });
        };
        Ok(h.each_ref().map(|column| column[0]))
    }

    fn bind(&mut self, r: F) -> Result<(), SumcheckKernelError<F>> {
        self.progress.advance();
        let remaining = self.progress.total() - self.progress.bound();
        for term in &mut self.eq {
            let t = term.point[remaining];
            term.bound *= (F::one() - t) * (F::one() - r) + t * r;
            let _ = term.levels.pop();
        }
        match &mut self.phase {
            Phase::Prefix { q, challenges, .. } => {
                challenges.push(r);
                if q[0].len() == 2 {
                    self.transition_to_suffix(1 << remaining)?;
                } else {
                    #[cfg(feature = "parallel")]
                    if q[0].len() >= 1024 {
                        q.par_iter_mut().for_each(|table| bind_pairs(table, r));
                        return Ok(());
                    }
                    for table in q {
                        bind_pairs(table, r);
                    }
                }
            }
            Phase::Suffix(h) => {
                for column in h {
                    bind_pairs(column, r);
                }
            }
        }
        Ok(())
    }

    fn transition_to_suffix(&mut self, height: usize) -> Result<(), SumcheckKernelError<F>> {
        let Phase::Prefix {
            scanner,
            mut challenges,
            ..
        } = core::mem::replace(
            &mut self.phase,
            Phase::Suffix(core::array::from_fn(|_| Vec::new())),
        )
        else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "cycle reduction prefix already bound",
            });
        };
        // Low-to-high challenges reversed give the big-endian prefix point.
        challenges.reverse();
        self.phase = Phase::Suffix(checked_fold(scanner, &eq_table(&challenges), height)?);
        Ok(())
    }

    fn message(&self, previous_claim: F) -> UnivariatePoly<F> {
        let index = self.progress.total() - self.progress.bound() - 1;
        let tables = match &self.phase {
            Phase::Prefix { q, .. } => q.each_ref().map(Vec::as_slice),
            Phase::Suffix(h) => core::array::from_fn(|i| h[i / (TERMS / COLUMNS)].as_slice()),
        };
        // The current eq factors have different coordinates, so the
        // aggregate claim alone cannot recover their individual slopes.
        // Accumulate both endpoints before applying (1-t) + (2t-1)X.
        let eq = &self.eq;
        let powers = self.gamma_powers;
        let [zero, leading] = map_reduce_chunks(
            tables[0].len() / 2,
            256,
            |range| {
                let mut zero = F::zero();
                let mut leading = F::zero();
                for ((term, gamma), values) in eq.iter().zip(powers).zip(tables) {
                    let mut lo = F::Accumulator::default();
                    let mut hi = F::Accumulator::default();
                    let weights = &term.levels[index][range.clone()];
                    for (&[a, b], &w) in
                        values.as_chunks::<2>().0[range.clone()].iter().zip(weights)
                    {
                        lo.fmadd(a, w);
                        hi.fmadd(b, w);
                    }
                    let a = lo.reduce();
                    let t = term.point[index];
                    let scale = gamma * term.bound;
                    zero += scale * (F::one() - t) * a;
                    leading += scale * (t + t - F::one()) * (hi.reduce() - a);
                }
                [zero, leading]
            },
            |[a, b], [c, d]| [a + c, b + d],
            || [F::zero(); 2],
        );
        UnivariatePoly::new(vec![zero, previous_claim - zero - zero - leading, leading])
    }
}

impl<
        F: JoltField,
        S: CycleScanner<F, TERMS, COLUMNS>,
        const TERMS: usize,
        const COLUMNS: usize,
    > ProveRounds<F, SumcheckKernelError<F>> for CycleReduction<F, S, TERMS, COLUMNS>
{
    fn num_rounds(&self) -> usize {
        self.progress.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if round >= self.num_rounds()
            || round != self.progress.bound() + usize::from(bind.is_some())
            || bind.is_some() != (round != 0)
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid cycle reduction round",
            });
        }
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        Ok(self.message(previous_claim))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if self.progress.bound() + 1 != self.num_rounds() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "cycle reduction expected its final challenge",
            });
        }
        self.bind(bind)
    }
}

fn checked_fold<
    F: JoltField,
    S: CycleScanner<F, TERMS, COLUMNS>,
    const TERMS: usize,
    const COLUMNS: usize,
>(
    scanner: S,
    eq_prefix: &[F],
    height: usize,
) -> Result<[Vec<F>; COLUMNS], SumcheckKernelError<F>> {
    let h = scanner.fold(eq_prefix, height)?;
    if h.iter().any(|column| column.len() != height) {
        return Err(SumcheckKernelError::InvariantViolation {
            reason: "wrong cycle reduction suffix length",
        });
    }
    Ok(h)
}
