use guest::Message;
use jolt_sdk::postcard;

type Verify = fn(u8, &[u8], Message<'_>, &[u8]) -> bool;

/// Both backends as native functions: the inline backend runs the inline
/// crates' portable models and the host Keccak, not the expansions.
pub fn native(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> [(&'static str, bool); 2] {
    let backends: [(&str, Verify); 2] = [
        ("software", guest::mldsa_verify_software),
        ("inlines", guest::mldsa_verify_inlines),
    ];
    backends.map(|(name, verify)| (name, verify(level, pk, message, sig)))
}

/// Both backends built for RISC-V and run in the tracer, so the inline
/// backend executes the registered NTT256, DOT8 and Keccak expansions.
pub fn traced(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> [(&'static str, bool); 2] {
    [
        (
            "software",
            guest::trace_mldsa_verify_software(level, pk, message, sig),
        ),
        (
            "inlines",
            guest::trace_mldsa_verify_inlines(level, pk, message, sig),
        ),
    ]
    .map(|(name, output)| {
        let device = output.expect("trace").device;
        assert!(!device.panic, "{name} guest panicked");
        (
            name,
            postcard::from_bytes(&device.outputs).expect("bool output"),
        )
    })
}
