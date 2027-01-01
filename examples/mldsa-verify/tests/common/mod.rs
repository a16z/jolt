use guest::Message;
use jolt_sdk::postcard;

type Verify = fn(u8, &[u8], Message<'_>, &[u8]) -> bool;
type VerifyExpanded = fn(u8, &[u8], &Message<'_>, &[u8]) -> bool;

/// Every backend as a native function: the inline backend runs the inline
/// crates' portable models and the host Keccak, not the expansions.
pub fn native(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> [(&'static str, bool); 3] {
    let backends: [(&str, Verify, VerifyExpanded); 3] = [
        (
            "software",
            guest::mldsa_verify_software,
            mldsa_verifier::verify_expanded_software,
        ),
        (
            "plain",
            guest::mldsa_verify_plain,
            mldsa_verifier::verify_expanded_plain,
        ),
        (
            "inlines",
            guest::mldsa_verify_inlines,
            mldsa_verifier::verify_expanded_inlines,
        ),
    ];
    let expanded = mldsa_verifier::expanded_key_len(level).and_then(|len| {
        let mut bytes = vec![0; len];
        mldsa_verifier::expand_public_key(level, pk, &mut bytes).then_some(bytes)
    });
    backends.map(|(name, verify, verify_expanded)| {
        let accepted = verify(level, pk, message, sig);
        if let Some(key) = &expanded {
            assert_eq!(
                verify_expanded(level, key, &message, sig),
                accepted,
                "{name} backend with the expanded key"
            );
        } else {
            assert!(
                !accepted,
                "{name} accepted a key that could not be expanded"
            );
        }
        (name, accepted)
    })
}

/// Every backend built for RISC-V and run in the tracer, so the inline
/// backend executes the registered NTT256, DOT8 and Keccak expansions.
pub fn traced(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> [(&'static str, bool); 3] {
    [
        (
            "software",
            guest::trace_mldsa_verify_software(level, pk, message, sig),
        ),
        (
            "plain",
            guest::trace_mldsa_verify_plain(level, pk, message, sig),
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
