use jolt_claims::protocols::jolt::lattice::increments::FusedIncLayout;
use jolt_field::JoltField;
use jolt_openings::{CommitmentScheme, TransparentObjectSetup};
use jolt_riscv::CircuitFlags;
use jolt_witness::witnesses::FusedInc;
use jolt_witness::{collect_bundles, JoltWitnessPlane, WitnessBundle};

use crate::akita::commitment::FusedIncObject;
use crate::KernelError;

#[derive(Clone, Copy, WitnessBundle)]
struct IncrementRow {
    increment: FusedInc,
}

/// The honest coefficient is a difference of two u64 values, so the bounded
/// dense PCS's signed 65-bit source domain contains every RV64 increment.
#[tracing::instrument(skip_all, name = "akita_fused_increment_commit")]
pub(super) fn commit_fused_inc<F, PCS>(
    setup: &PCS::ProverSetup,
    log_t: usize,
    witness: &dyn JoltWitnessPlane<F>,
) -> Result<FusedIncObject<PCS>, KernelError<F>>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F> + TransparentObjectSetup,
{
    let layout = FusedIncLayout::new(log_t);
    let cycles = 1usize << log_t;
    let (commitment, hint) =
        if let Some(access) = witness.random_access().filter(|a| cycles <= a.cycles()) {
            let rows = access.trace().proof_rows();
            let physical = rows.len().min(cycles);
            PCS::commit_bounded_u64_diffs(
                setup,
                layout.num_vars(),
                physical,
                |cycle| {
                    let row = &rows[cycle];
                    let store = row.is_store();
                    debug_assert_eq!(
                        store,
                        row.circuit_flags()[CircuitFlags::Store],
                        "Store circuit flag disagrees with the cycle's RAM-write access"
                    );
                    debug_assert!(
                    !store
                        || row.rd_index().is_none()
                        || row.rd_write_value() == row.rd_pre_value(),
                    "cycle increments both RAM and rd; the fused inc encoding cannot represent it"
                );
                    if store {
                        (row.ram_write_value(), row.ram_read_value())
                    } else if row.rd_index().is_some() {
                        (row.rd_write_value(), row.rd_pre_value())
                    } else {
                        (0, 0)
                    }
                },
                layout.layout_digest(),
            )?
        } else {
            let values = collect_bundles::<IncrementRow>(witness, cycles)?
                .into_iter()
                .map(|row| F::from_i128(row.increment.0))
                .collect();
            PCS::commit_bounded_object(setup, layout.num_vars(), values, layout.layout_digest())?
        };
    Ok(FusedIncObject { commitment, hint })
}
