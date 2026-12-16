use guest::Message;
use jolt_sdk::postcard;

type Verify = fn(u8, &[u8], Message<'_>, &[u8]) -> bool;
type VerifyExpanded = fn(u8, &[u8], &Message<'_>, &[u8]) -> bool;

/// Every backend as a native function: the inline backend runs the inline
/// crates' portable models and the host Keccak, not the expansions.
pub fn native(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> [(&'static str, bool); 3] {
    let backends: [(&str, Verify); 3] = [
        ("software", guest::mldsa_verify_software),
        ("plain", guest::mldsa_verify_plain),
        ("inlines", guest::mldsa_verify_inlines),
    ];
    let results = backends.map(|(name, verify)| (name, verify(level, pk, message, sig)));
    assert_expanded_agrees(level, pk, message, sig, &results);
    results
}

/// Checks that every backend verifies against the expanded key exactly as
/// against `pk`, whenever `pk` has a valid length to expand.
fn assert_expanded_agrees(
    level: u8,
    pk: &[u8],
    message: Message<'_>,
    sig: &[u8],
    results: &[(&'static str, bool); 3],
) {
    let Some(len) = mldsa_verifier::expanded_key_len(level) else {
        return;
    };
    let mut expanded = vec![0; len];
    if !mldsa_verifier::expand_public_key(level, pk, &mut expanded) {
        return;
    }
    let expanded_backends: [VerifyExpanded; 3] = [
        mldsa_verifier::verify_expanded_software,
        mldsa_verifier::verify_expanded_plain,
        mldsa_verifier::verify_expanded_inlines,
    ];
    for (&(name, accepted), verify) in results.iter().zip(expanded_backends) {
        assert_eq!(
            verify(level, &expanded, &message, sig),
            accepted,
            "{name} backend with the expanded key"
        );
    }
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
