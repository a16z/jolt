//! NIST ACVP ML-DSA vectors (FIPS 204) through the guest verifier, for every
//! interface: ML-DSA.Verify with a context, HashML-DSA.Verify,
//! ML-DSA.Verify_internal and external mu. sigVer vectors carry the expected
//! verdict; sigGen vectors are all valid signatures and are the only ones
//! that pin every pre-hash function. See `fixtures/README.md`.

use guest::{Message, PreHash};
use jolt_sdk::postcard;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VectorSet {
    test_groups: Vec<Group>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Group {
    parameter_set: String,
    signature_interface: String,
    pre_hash: String,
    external_mu: bool,
    tests: Vec<Test>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Test {
    tc_id: u32,
    /// Absent in sigGen files, whose signatures all verify.
    test_passed: Option<bool>,
    pk: String,
    signature: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    mu: String,
    #[serde(default)]
    context: String,
    #[serde(default)]
    hash_alg: String,
}

/// One decoded vector, owning the bytes its [`Message`] borrows.
struct Vector {
    tc_id: u32,
    level: u8,
    interface: Interface,
    pk: Vec<u8>,
    sig: Vec<u8>,
    message: Vec<u8>,
    ctx: Vec<u8>,
    expected: bool,
}

#[derive(Clone, Copy, Debug)]
enum Interface {
    Pure,
    PreHash(PreHash),
    Internal,
    ExternalMu,
}

impl Vector {
    fn message(&self) -> Message<'_> {
        match self.interface {
            Interface::Pure => Message::Pure {
                ctx: &self.ctx,
                msg: &self.message,
            },
            Interface::PreHash(hash) => Message::PreHash {
                ctx: &self.ctx,
                hash,
                msg: &self.message,
            },
            Interface::Internal => Message::Internal(&self.message),
            Interface::ExternalMu => Message::ExternalMu(&self.message),
        }
    }
}

fn pre_hash(name: &str) -> PreHash {
    match name {
        "SHA2-224" => PreHash::Sha2_224,
        "SHA2-256" => PreHash::Sha2_256,
        "SHA2-384" => PreHash::Sha2_384,
        "SHA2-512" => PreHash::Sha2_512,
        "SHA2-512/224" => PreHash::Sha2_512_224,
        "SHA2-512/256" => PreHash::Sha2_512_256,
        "SHA3-224" => PreHash::Sha3_224,
        "SHA3-256" => PreHash::Sha3_256,
        "SHA3-384" => PreHash::Sha3_384,
        "SHA3-512" => PreHash::Sha3_512,
        "SHAKE-128" => PreHash::Shake128,
        "SHAKE-256" => PreHash::Shake256,
        other => panic!("unknown hashAlg {other}"),
    }
}

fn vectors(json: &str) -> Vec<Vector> {
    let set: VectorSet = serde_json::from_str(json).expect("ACVP JSON");
    let mut vectors = Vec::new();
    for group in set.test_groups {
        let level = match group.parameter_set.as_str() {
            "ML-DSA-44" => 44,
            "ML-DSA-65" => 65,
            "ML-DSA-87" => 87,
            other => panic!("unknown parameterSet {other}"),
        };
        for test in group.tests {
            let interface = match (
                group.signature_interface.as_str(),
                group.pre_hash.as_str(),
                group.external_mu,
            ) {
                ("external", "pure", false) => Interface::Pure,
                ("external", "preHash", false) => Interface::PreHash(pre_hash(&test.hash_alg)),
                ("internal", _, false) => Interface::Internal,
                ("internal", _, true) => Interface::ExternalMu,
                other => panic!("unknown interface {other:?}"),
            };
            let message = match interface {
                Interface::ExternalMu => &test.mu,
                _ => &test.message,
            };
            vectors.push(Vector {
                tc_id: test.tc_id,
                level,
                interface,
                pk: hex::decode(&test.pk).expect("hex"),
                sig: hex::decode(&test.signature).expect("hex"),
                message: hex::decode(message).expect("hex"),
                ctx: hex::decode(&test.context).expect("hex"),
                expected: test.test_passed.unwrap_or(true),
            });
        }
    }
    vectors
}

fn subsets() -> Vec<Vector> {
    let mut all = vectors(include_str!("fixtures/acvp-ml-dsa-sigver.json"));
    all.extend(vectors(include_str!(
        "fixtures/acvp-ml-dsa-siggen-prehash.json"
    )));
    all
}

fn full(variable: &str) -> Vec<Vector> {
    let path = std::env::var(variable).unwrap_or_else(|_| panic!("set {variable}"));
    vectors(&std::fs::read_to_string(path).expect("read ACVP file"))
}

fn assert_native(vectors: &[Vector]) {
    for vector in vectors {
        for (name, verify) in [
            (
                "software",
                guest::mldsa_verify_software as fn(u8, &[u8], Message<'_>, &[u8]) -> bool,
            ),
            ("inlines", guest::mldsa_verify_inlines),
        ] {
            assert_eq!(
                verify(vector.level, &vector.pk, vector.message(), &vector.sig),
                vector.expected,
                "{name} tcId {} {:?}",
                vector.tc_id,
                vector.interface
            );
        }
    }
}

#[test]
fn acvp_subsets_native() {
    let vectors = subsets();
    assert_eq!(vectors.len(), 66 + 12);
    assert_native(&vectors);
}

#[test]
#[ignore = "needs the full ACVP files at $ACVP_MLDSA_SIGVER and $ACVP_MLDSA_SIGGEN; see tests/fixtures/README.md"]
fn full_acvp_native() {
    let sig_ver = full("ACVP_MLDSA_SIGVER");
    let sig_gen = full("ACVP_MLDSA_SIGGEN");
    assert_eq!((sig_ver.len(), sig_gen.len()), (180, 360));
    assert_native(&sig_ver);
    assert_native(&sig_gen);
}

/// The subsets through the RISC-V tracer, with the real inline expansions.
#[test]
#[ignore = "builds both guests with the jolt CLI (set JOLT_PATH to a current build); run with --run-ignored"]
fn acvp_subsets_traced() {
    for vector in subsets() {
        for (name, output) in [
            (
                "software",
                guest::trace_mldsa_verify_software(
                    vector.level,
                    &vector.pk,
                    vector.message(),
                    &vector.sig,
                ),
            ),
            (
                "inlines",
                guest::trace_mldsa_verify_inlines(
                    vector.level,
                    &vector.pk,
                    vector.message(),
                    &vector.sig,
                ),
            ),
        ] {
            let device = output.expect("trace").device;
            assert!(!device.panic, "{name} tcId {} panicked", vector.tc_id);
            let accepted: bool = postcard::from_bytes(&device.outputs).expect("bool output");
            assert_eq!(
                accepted, vector.expected,
                "{name} tcId {} {:?}",
                vector.tc_id, vector.interface
            );
        }
    }
}
