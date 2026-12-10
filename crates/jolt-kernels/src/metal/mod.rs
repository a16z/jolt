//! Apple GPU (Metal) kernels for the Akita prover.
//!
//! [`JoltBackend::metal`](crate::JoltBackend::metal) starts from the optimized
//! CPU registry and installs Metal kernels for each GPU-accelerated family.

mod backend;
mod booleanity;
mod bytecode_read_raf;
mod deferred;
mod hamming_weight_claim_reduction;
mod instruction_claim_reduction;
mod instruction_input;
mod instruction_ra_virtualization;
mod instruction_read_raf;
mod pushforward;
mod ram_output_check;
mod ram_ra_claim_reduction;
mod ram_raf_evaluation;
mod ram_read_write;
mod ram_val_check;
mod registers_claim_reduction;
mod registers_read_write;
mod rounds;
pub mod solinas;
mod spartan_outer;
mod spartan_product;
mod spartan_shift;
mod stage2_columns;

use jolt_akita::AkitaField;
use jolt_witness::RandomAccessRows;
#[cfg(target_os = "macos")]
use libc::qos_class_t::QOS_CLASS_USER_INITIATED;

use crate::optimized::ram_trace::RamAccessColumns;
use crate::ProofSession;
use instruction_read_raf::EarlyInstructionReadRaf;

pub use backend::{MetalBackend, MetalConfig};
pub use bytecode_read_raf::BytecodeReadRafMetalConfig;
pub use instruction_input::InstructionInputMetalConfig;
pub use instruction_ra_virtualization::InstructionRaVirtualizationMetalConfig;
pub use instruction_read_raf::InstructionReadRafMetalConfig;
pub use ram_read_write::RamReadWriteMetalConfig;
pub use registers_read_write::RegistersReadWriteMetalConfig;

pub(crate) fn begin_stage4_head_starts(metal: &MetalBackend, session: &mut ProofSession) {
    EarlyInstructionReadRaf::begin_cycle_table_fill(metal, session);
}

pub(crate) fn raise_calling_thread_class() {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: changes the calling thread's own scheduling class.
        let _ = unsafe { libc::pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) };
    }
}

pub(crate) fn publish_write_protected_intervals(
    session: &ProofSession,
    intervals: &[(usize, usize)],
) {
    ram_read_write::publish_write_protected(session, intervals);
}

pub(crate) fn begin_head_starts(
    metal: &MetalBackend,
    session: &mut ProofSession,
    access: Option<RandomAccessRows>,
) {
    raise_calling_thread_class();
    metal.context.prewarm_pipelines_in_background();
    if let Some(access) = &access {
        let beside = ram_read_write::head_start(metal, session, access.cycles());
        RamAccessColumns::begin::<AkitaField>(session, access, beside);
    }
    spartan_outer::begin_head_start(metal, session, access.as_ref());
    EarlyInstructionReadRaf::begin(metal, session, access);
}
