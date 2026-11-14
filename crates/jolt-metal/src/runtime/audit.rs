//! Opt-in completed-command diagnostics. No new dispatch, encoder or wait.
use std::io::Write;
use std::sync::{Arc, OnceLock};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MachTimebase {
    numer: u32,
    denom: u32,
}
extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebase) -> i32;
}
pub(crate) fn ticks() -> u64 {
    // SAFETY: the system clock has no arguments or ownership requirements.
    unsafe { mach_absolute_time() }
}
fn timebase() -> (i32, MachTimebase) {
    static BASE: OnceLock<(i32, MachTimebase)> = OnceLock::new();
    *BASE.get_or_init(|| {
        let mut base = MachTimebase::default();
        // SAFETY: live, writable C-layout pair required by the SDK.
        let status = unsafe { mach_timebase_info(&raw mut base) };
        (status, base)
    })
}
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("JOLT_METAL_BATCH_AUDIT").is_ok_and(|v| v == "1"))
}
#[derive(Default)]
pub(crate) struct HostTimes {
    pub created: u64,
    pub commit_start: u64,
    pub commit_end: u64,
    pub wait_start: u64,
    pub wait_end: u64,
    pub kernel_start_s: f64,
    pub kernel_end_s: f64,
    pub gpu_start_s: f64,
    pub gpu_end_s: f64,
}
impl HostTimes {
    pub(crate) fn begin() -> Option<Self> {
        enabled().then(|| Self {
            created: ticks(),
            ..Self::default()
        })
    }
}
/// Writes one diagnostic line with a single system call. Standard error is
/// unbuffered, so formatting straight into it issues one write per fragment:
/// a batch of a few hundred dispatches then spends milliseconds in the
/// kernel between two GPU submissions.
fn write_line(line: String) {
    // A failed diagnostic write has no one to report to.
    let _ = std::io::stderr().lock().write_all(line.as_bytes());
}
pub(crate) fn emit(t: &HostTimes, pipelines: &[Arc<str>]) {
    let observed = ticks();
    let (status, base) = timebase();
    // Pipeline names are validated ASCII identifiers by LibrarySpec. Their
    // Debug representation is consequently a valid JSON string array.
    write_line(format!("JOLT_BATCH_AUDIT {{\"pipelines\":{:?},\"status\":{},\"numer\":{},\"denom\":{},\"created\":{},\"commit_start\":{},\"commit_end\":{},\"wait_start\":{},\"wait_end\":{},\"observed\":{},\"kernel_start_s\":{:?},\"kernel_end_s\":{:?},\"gpu_start_s\":{:?},\"gpu_end_s\":{:?}}}\n",
        pipelines,status,base.numer,base.denom,t.created,t.commit_start,t.commit_end,t.wait_start,t.wait_end,observed,t.kernel_start_s,t.kernel_end_s,t.gpu_start_s,t.gpu_end_s));
}
pub fn marker(label: &str) {
    if enabled() {
        let observed = ticks();
        let (status, base) = timebase();
        // Labels supplied by the profile harness are fixed identifiers.
        write_line(format!("JOLT_BATCH_MARKER {{\"label\":{:?},\"ticks\":{},\"status\":{},\"numer\":{},\"denom\":{}}}\n", label,observed,status,base.numer,base.denom));
    }
}
