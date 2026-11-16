use jolt_kernels::{MaybeAllocative, ProofSession};

/// The boundary at which a small trace's freed tables are purged; see
/// [`jolt_kernels::mem::purge_small_trace_memory`].
const SMALL_TRACE_PURGE_STAGE: &str = "stage5";

/// Snapshot the surviving stage state, then purge allocator-retained temporaries.
#[cfg_attr(not(feature = "allocative"), expect(unused_variables))]
pub(crate) fn finish_stage(
    stage: &str,
    log_t: usize,
    session: &ProofSession,
    output: &impl MaybeAllocative,
) {
    #[cfg(feature = "allocative")]
    jolt_profiling::capture_heap_snapshot(stage, |snapshot| {
        snapshot.visit_root(output);
        snapshot.visit_root(session);
    });
    let _span = tracing::info_span!("release_retained_memory", stage).entered();
    jolt_kernels::mem::purge_retained_memory(log_t);
    if stage == SMALL_TRACE_PURGE_STAGE {
        jolt_kernels::mem::purge_small_trace_memory(log_t);
    }
    #[cfg(feature = "metal")]
    {
        jolt_kernels::metal_batch_audit_marker(stage);
        jolt_kernels::metal_stage_finished(stage, session);
    }
}
