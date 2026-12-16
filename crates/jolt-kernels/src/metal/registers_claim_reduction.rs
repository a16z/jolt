use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_field::{Accumulator, JoltField};
use jolt_openings::CommitmentScheme;
use jolt_poly::EqPolynomial;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::registers_claim_reduction::RegistersClaimReduction;
use jolt_witness::{JoltWitnessPlane, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::deferred::{DeferredKernel, EarlyTables};
use super::spartan_product::metal_error;
use super::spartan_shift::{EarlyStage3FoldsSlot, Stage3FoldShareSlot};
use super::{device_error, MetalBackend};
use crate::optimized::registers_claim_reduction::{
    suffix_vars, CpuRegistersScanner, OptimizedRegistersClaimReduction, RegisterValuesRow,
    RegistersScanner,
};
use crate::optimized::support::{fmadd_u64_split, pool_workers, BundleStore};
use crate::{
    JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

/// The `suffix_folds` of [`CpuRegistersScanner::q_table`], with the tau they
/// were taken at.
pub(crate) struct ClaimReductionFolds<F> {
    tau: Vec<F>,
    folds: Vec<[F; 3]>,
}

impl<F> ClaimReductionFolds<F> {
    pub(crate) fn from_parts(tau: Vec<F>, folds: Vec<[F; 3]>) -> Self {
        Self { tau, folds }
    }

    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&[F], &[[F; 3]]) {
        (&self.tau, &self.folds)
    }
}

type RegistersDenseFoldFn<F> =
    Box<dyn Fn(&[F]) -> Result<Option<[Vec<F>; 3]>, SumcheckKernelError<F>> + Send>;

pub(super) fn folds_later<F: JoltField>(
    witness: &dyn JoltWitnessPlane<F>,
    tau: &[F],
) -> Result<
    impl FnOnce() -> Result<ClaimReductionFolds<F>, KernelError<F>> + Send + 'static,
    KernelError<F>,
> {
    let values = BundleStore::<RegisterValuesRow>::resolve(witness, 1usize << tau.len())?;
    let tau = tau.to_vec();
    Ok(move || {
        let log_t = tau.len();
        let cycles = 1usize << log_t;
        let access = values.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        let (tau_hi, tau_lo) = tau.split_at(suffix_vars(log_t));
        let prefix_vars = tau_lo.len();
        let width = 1usize << prefix_vars;
        const FOLD_TILE: usize = 128;
        let weights: Vec<[F; 2]> = EqPolynomial::<F>::evals(tau_hi, None)
            .into_iter()
            .take(prefix_cycles.div_ceil(width))
            .map(|weight| [weight, weight.mul_pow_2(32)])
            .collect();

        let tile_len = width
            .div_ceil(pool_workers())
            .next_power_of_two()
            .min(FOLD_TILE);
        let mut folds = vec![[F::zero(); 3]; width];
        let fold_tile = |(tile, output): (usize, &mut [[F; 3]])| -> Result<(), WitnessError> {
            let first = tile * tile_len;
            let mut sums = vec![[F::SmallScalarAccumulator::default(); 3]; output.len()];
            for (x_hi, &[weight, shifted]) in weights.iter().enumerate() {
                let first_cycle = (x_hi << prefix_vars) + first;
                let live = prefix_cycles.saturating_sub(first_cycle);
                for (x_lo, sum) in sums.iter_mut().take(live).enumerate() {
                    let row = access.row(first_cycle + x_lo)?.0;
                    for (accumulator, value) in sum.iter_mut().zip(row) {
                        fmadd_u64_split(accumulator, weight, shifted, value);
                    }
                }
            }
            for (output, sum) in output.iter_mut().zip(sums) {
                *output = sum.map(Accumulator::reduce);
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        folds
            .par_chunks_mut(tile_len)
            .enumerate()
            .try_for_each(fold_tile)?;
        #[cfg(not(feature = "parallel"))]
        folds
            .chunks_mut(tile_len)
            .enumerate()
            .try_for_each(fold_tile)?;
        Ok(ClaimReductionFolds { tau, folds })
    })
}

/// `suffix_folds` supplies the sums Q is built from and `dense_fold` the three
/// dense columns at the bound prefix. The CPU scanner covers whichever is
/// missing.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefoldedRegistersScanner<F: JoltField> {
    cpu: CpuRegistersScanner,
    suffix_folds: Option<Vec<[F; 3]>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    dense_fold: Option<RegistersDenseFoldFn<F>>,
}

impl<F: JoltField> RegistersScanner<F> for PrefoldedRegistersScanner<F> {
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>> {
        self.cpu
            .q_table(eq_suffix, gamma, gamma_sq, self.suffix_folds.as_deref())
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 3]>, SumcheckKernelError<F>> {
        if let Some(dense_fold) = &self.dense_fold {
            if let Some([rd, rs1, rs2]) = dense_fold(r_prefix)? {
                return Ok(rd
                    .into_iter()
                    .zip(rs1)
                    .zip(rs2)
                    .map(|((rd, rs1), rs2)| [rd, rs1, rs2])
                    .collect());
            }
        }
        self.cpu.fold(r_prefix, eq_prefix)
    }
}

struct DeferredRegistersClaimReduction;

pub(super) fn install<PCS>(_metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.registers_claim_reduction = Box::new(DeferredRegistersClaimReduction);
}

// Stage 3 computes the folds from the witness if prewarming does not supply them.
pub(super) fn start_early_folds(
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<AkitaField>,
    tau_low: &[AkitaField],
) {
    let job = match folds_later(witness, tau_low) {
        Ok(job) => job,
        Err(error) => {
            tracing::warn!(%error, "early registers claim-reduction fold setup failed");
            return;
        }
    };
    if let Some(early) = EarlyTables::start(move || match job() {
        Ok(folds) => Some(folds),
        Err(error) => {
            tracing::warn!(%error, "early registers claim-reduction fold failed");
            None
        }
    }) {
        session.park(early);
    }
}

impl PrepareKernel<AkitaField, RegistersClaimReduction<AkitaField>>
    for DeferredRegistersClaimReduction
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RegistersClaimReduction<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RegistersClaimReduction<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let rounds = inputs.relation.rounds();
        let early_gpu = session
            .state::<EarlyStage3FoldsSlot>()
            .map(|slot| Arc::clone(&slot.0));
        let early = session.take::<EarlyTables<ClaimReductionFolds<AkitaField>>>();
        let gpu_share = session.take::<Stage3FoldShareSlot>().map(|slot| slot.0);
        let uses_gpu_fold = gpu_share.is_some();
        let dense_fold = gpu_share.map(|share| {
            Box::new(move |r_prefix: &[AkitaField]| {
                share
                    .take_registers(r_prefix)
                    .map_err(|error| metal_error(&error))
            }) as RegistersDenseFoldFn<AkitaField>
        });
        let (tau, cycles) = OptimizedRegistersClaimReduction::domain(&inputs)?;
        let tau = tau.to_vec();
        let cpu = CpuRegistersScanner::new(witness, cycles)?;
        let gamma = inputs.challenges.gamma;
        // The folds stand in for the Q scan only when taken at this relation's tau.
        let job = move || {
            let device_folds = match early_gpu {
                Some(share) => share.take_registers().map_err(device_error)?,
                None => None,
            };
            let suffix_folds = device_folds
                .or_else(|| early.and_then(EarlyTables::finish))
                .filter(|folds| folds.tau == tau)
                .map(|folds| folds.folds);
            OptimizedRegistersClaimReduction::kernel(
                &tau,
                gamma,
                PrefoldedRegistersScanner {
                    cpu,
                    suffix_folds,
                    dense_fold,
                },
            )
        };
        // SpartanShift populates the shared midpoint fold; its consumer stays on the same host lane.
        let beside_host = (!uses_gpu_fold).then(|| rounds - suffix_vars(rounds));
        DeferredKernel::spawn_beside_host(rounds, beside_host, job)
    }
}
