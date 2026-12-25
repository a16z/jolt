//! End-to-end acceptance: one guest table per instruction profile, across all modes.
//!
//! Table cases check native expected output and the halt that ends the run,
//! prove with the optimized backend, and verify through the public verifier
//! API, which must also reject each proof under the opposite panic claim.
//! Field-inline builds select the active field-ops and field-limbs cases
//! and the inactive muldiv case; ordinary builds select the general guest
//! table. Both tables also prove `exact_domain`, a run that fills its padded
//! domain with no padding row, `panic_halt`, a guest panic proved with
//! `panic = true`, and `ram_padding`, loads and stores in the I/O gap and the
//! heap padding. The general table also proves `exit_zero` and `exit_one`
//! (every exit code halts at `ebreak`, so both prove with `panic = true`) and
//! `protected_rewrite`, same-value stores to write-protected words. Akita
//! builds also prove `fibonacci_ring_512` and assert the ring dimension of its
//! trace commitment. Specialized suites retain tampering,
//! reference-backend parity, committed programs, and other mode-specific checks.

#[cfg(feature = "prover-fixtures")]
mod support;

#[cfg(feature = "prover-fixtures")]
#[expect(clippy::expect_used, reason = "end-to-end fixtures fail loudly")]
mod matrix {
    // Host-side inline registrations for the hashing guests.
    #[cfg(not(feature = "field-inline"))]
    extern crate jolt_inlines_keccak256;
    #[cfg(not(feature = "field-inline"))]
    extern crate jolt_inlines_sha2;

    #[cfg(not(feature = "field-inline"))]
    use std::collections::BTreeMap;

    #[cfg(not(feature = "field-inline"))]
    use serde::Serialize;
    #[cfg(not(feature = "field-inline"))]
    use sha2::{Digest, Sha256};
    #[cfg(not(feature = "field-inline"))]
    use sha3::Keccak256;

    #[cfg(all(feature = "field-inline", feature = "akita"))]
    use jolt_akita::AkitaField as Field;
    #[cfg(feature = "akita")]
    use jolt_akita::{AkitaBatchProof, AkitaVerifierSetup};
    #[cfg(all(feature = "field-inline", not(feature = "akita")))]
    use jolt_field::Fr as Field;
    #[cfg(feature = "field-inline")]
    use jolt_field::Ring;
    #[cfg(feature = "field-inline")]
    use jolt_host::field_inline::canonical_limbs;

    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
    use jolt_kernels::optimized::StreamingFamilies;

    use crate::support::GuestCase;

    /// Checks that `verify` rejects the proof under the opposite panic claim.
    /// The claim is part of the statement, so the flip diverges the transcript
    /// before stage 1: this pins statement binding, not lane 3, which
    /// `engine_twins.rs` `halting::lane_three_binds_the_claimed_panic_bit`
    /// isolates in the base build.
    fn assert_rejects_the_opposite_panic_claim<E>(
        public_io: &JoltDevice,
        verify: impl FnOnce(&JoltDevice) -> Result<(), E>,
    ) {
        let flipped = JoltDevice {
            panic: !public_io.panic,
            ..public_io.clone()
        };
        assert!(
            verify(&flipped).is_err(),
            "the proof also verifies with panic = {}",
            flipped.panic
        );
    }

    #[cfg(not(feature = "field-inline"))]
    fn encode<T: Serialize>(value: &T) -> Vec<u8> {
        postcard::to_stdvec(value).expect("serialize guest value")
    }

    #[cfg(not(feature = "field-inline"))]
    fn sha256(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    #[cfg(not(feature = "field-inline"))]
    fn keccak256(bytes: &[u8]) -> [u8; 32] {
        Keccak256::digest(bytes).into()
    }

    #[cfg(not(feature = "field-inline"))]
    fn message(len: usize) -> Vec<u8> {
        (0..len).map(|i| i as u8).collect()
    }

    /// Two full Keccak rate blocks as the `sha3_aligned` guest takes them; the
    /// guest hashes their little-endian bytes.
    #[cfg(not(feature = "field-inline"))]
    fn keccak_blocks() -> [[u64; 17]; 2] {
        let mut blocks = [[0u64; 17]; 2];
        for (index, lane) in blocks.iter_mut().flatten().enumerate() {
            *lane = (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        blocks
    }

    #[cfg(not(feature = "field-inline"))]
    fn keccak_block_bytes(blocks: &[[u64; 17]; 2]) -> Vec<u8> {
        blocks
            .iter()
            .flatten()
            .flat_map(|lane| lane.to_le_bytes())
            .collect()
    }

    /// Byte-array model of the memory-ops guest: RISC-V load and store
    /// semantics over its 24-byte scratch, folding every loaded value into the
    /// hash in program order.
    #[cfg(not(feature = "field-inline"))]
    fn memory_ops_reference() -> (u64, [u64; 3]) {
        fn load(scratch: &[u8; 24], offset: i64, width: usize, signed: bool) -> u64 {
            let start = (offset + 8) as usize;
            let mut bytes = [0u8; 8];
            bytes[..width].copy_from_slice(&scratch[start..start + width]);
            if signed && bytes[width - 1] & 0x80 != 0 {
                bytes[width..].fill(0xff);
            }
            u64::from_le_bytes(bytes)
        }
        let mut scratch: [u8; 24] = std::array::from_fn(|i| 0x80 | (i as u8).wrapping_mul(37));
        let mut hash = 0u64;
        for (width, signed) in [
            (1, true),
            (1, false),
            (2, true),
            (2, false),
            (4, true),
            (4, false),
            (8, true),
        ] {
            for offset in (-8..16).step_by(width) {
                hash = hash.rotate_left(7) ^ load(&scratch, offset, width, signed);
            }
        }
        let mut value = 0u64;
        for width in [1, 2, 4, 8] {
            for offset in (-8i64..16).step_by(width) {
                value = value.rotate_left(13) ^ 0x9e37_79b9_7f4a_7c15;
                let start = (offset + 8) as usize;
                scratch[start..start + width].copy_from_slice(&value.to_le_bytes()[..width]);
                for read_back in [-8, 0, 8] {
                    hash = hash.rotate_left(7) ^ load(&scratch, read_back, 8, true);
                }
            }
        }
        let words = std::array::from_fn(|i| {
            u64::from_le_bytes(scratch[8 * i..8 * i + 8].try_into().expect("doubleword"))
        });
        (hash, words)
    }

    /// Native replica of the btreemap guest's workload.
    #[cfg(not(feature = "field-inline"))]
    fn btreemap_reference(n: u32) -> u128 {
        fn wyhash64(mut x: u64) -> u64 {
            x ^= x >> 32;
            x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
            x ^= x >> 32;
            x.wrapping_mul(0xd6e8_feb8_6659_fd93)
        }
        let mut map = BTreeMap::new();
        let inserted: Vec<u64> = (0..n).map(|i| wyhash64(u64::from(i))).collect();
        for (i, key) in inserted.iter().enumerate() {
            let _ = map.insert(*key, i as u64);
        }
        for key in &inserted[..(n / 4) as usize] {
            let _ = map.remove(key);
        }
        for i in 0..(n / 2) {
            let _ = map.insert(wyhash64(u64::from(i + n * 2)), u64::from(i + n));
        }
        let mut range_sum = 0u64;
        if let (Some((&min_key, _)), Some((&max_key, _))) =
            (map.first_key_value(), map.last_key_value())
        {
            let range_size = (max_key - min_key) / 4;
            let start = min_key + range_size;
            for (_, value) in map.range(start..start + range_size) {
                range_sum = range_sum.wrapping_add(*value);
            }
        }
        (map.len() as u128).wrapping_add(u128::from(range_sum))
    }

    #[cfg(not(feature = "field-inline"))]
    fn memory_ops() -> GuestCase {
        GuestCase {
            func: Some("memory_ops"),
            expected_output: Some(encode(&memory_ops_reference())),
            ..GuestCase::new("memory-ops-guest")
        }
    }

    /// Akita's padding floor (`MIN_PADDED_TRACE_LENGTH`), and a power of two
    /// above Dory's, so both prove the exact-domain case with no padding row.
    const EXACT_DOMAIN_ROWS: usize = 1 << 12;

    /// The memory-ops guest's `exact_rows` entry, padded so that its run fills
    /// exactly `EXACT_DOMAIN_ROWS` rows: the proof has no padding row and the
    /// halt sits at T−1. The pad is calibrated by running the entry with
    /// `pad = 0`.
    fn exact_domain() -> GuestCase {
        let case = |pad: u16| {
            let bytes = postcard::to_stdvec(&pad.to_le_bytes()).expect("serialize the pad");
            GuestCase {
                func: Some("exact_rows"),
                inputs: bytes.clone(),
                expected_output: Some(bytes),
                max_padded_trace_length: None,
                ..GuestCase::new("memory-ops-guest")
            }
        };
        let probe = case(0);
        let fixed_rows = crate::support::program(&probe).execute(&probe.inputs, &[], &[]);
        let pad = EXACT_DOMAIN_ROWS
            .checked_sub(fixed_rows)
            .expect("the prologue and epilogue fit the domain");
        case(u16::try_from(pad).expect("the pad fits u16"))
    }

    /// The memory-ops guest's `panic_halt` entry with the panic requested: the
    /// run ends at `ebreak` without writing an output.
    fn panic_halt() -> GuestCase {
        GuestCase {
            func: Some("panic_halt"),
            inputs: postcard::to_stdvec(&true).expect("serialize the trigger"),
            expected_output: Some(Vec::new()),
            panics: true,
            ..GuestCase::new("memory-ops-guest")
        }
    }

    /// The memory-ops guest's `ram_padding` entry at the first I/O-gap word,
    /// the first heap-padding word and the last word of the admitted RAM
    /// domain of the layout the harness builds the guest with.
    fn ram_padding() -> GuestCase {
        let probe = GuestCase {
            func: Some("ram_padding"),
            ..GuestCase::new("memory-ops-guest")
        };
        let (_, _, program_size, _) = crate::support::program(&probe).decode();
        let layout = MemoryLayout::try_new(&MemoryConfig {
            program_size: Some(program_size),
            ..MemoryConfig::default()
        })
        .expect("the guest's memory layout");
        let ram_end = RAM_START_ADDRESS + layout.ram_size().expect("the admitted RAM domain");
        assert!(layout.io_end < RAM_START_ADDRESS && layout.heap_end < ram_end);
        let addresses = [layout.io_end, layout.heap_end, ram_end - 8];
        let loads: [[u64; 3]; 3] = std::array::from_fn(|i| {
            let stored = 0x0123_4567_89ab_cdef ^ i as u64;
            [0, stored, (stored & 0x00ff_ffff_ffff_ffff) | (0xa5 << 56)]
        });
        GuestCase {
            inputs: postcard::to_stdvec(&addresses).expect("serialize the addresses"),
            expected_output: Some(postcard::to_stdvec(&loads).expect("serialize the loads")),
            ..probe
        }
    }

    /// The memory-ops guest's `exit_halt` entry: `jolt::runtime::exit(code)`
    /// ends the run at `ebreak` for every code, so even `exit(0)` proves with
    /// `panic = true` and no output.
    #[cfg(not(feature = "field-inline"))]
    fn exit_halt(code: i32) -> GuestCase {
        GuestCase {
            func: Some("exit_halt"),
            inputs: postcard::to_stdvec(&code).expect("serialize the exit code"),
            expected_output: Some(Vec::new()),
            panics: true,
            ..GuestCase::new("memory-ops-guest")
        }
    }

    /// The memory-ops guest's `protected_rewrite` entry: it stores the value
    /// already held by the first input word, the first stack-canary word and
    /// a code word back to each, which write protection admits because no
    /// protected word changes.
    #[cfg(not(feature = "field-inline"))]
    fn protected_rewrite() -> GuestCase {
        let probe = GuestCase {
            func: Some("protected_rewrite"),
            ..GuestCase::new("memory-ops-guest")
        };
        let (_, _, program_size, _) = crate::support::program(&probe).decode();
        let layout = MemoryLayout::try_new(&MemoryConfig {
            program_size: Some(program_size),
            ..MemoryConfig::default()
        })
        .expect("the guest's memory layout");
        GuestCase {
            inputs: postcard::to_stdvec(&[layout.input_start, layout.stack_end])
                .expect("serialize the addresses"),
            expected_output: Some(encode(&3u8)),
            ..probe
        }
    }

    /// The fibonacci guest's `fib(n)`, with the wrapping `u128` additions of
    /// its release build.
    #[cfg(feature = "akita")]
    fn fibonacci_reference(n: u32) -> u128 {
        let (mut a, mut b) = (0u128, 1u128);
        for _ in 1..n {
            (a, b) = (b, a.wrapping_add(b));
        }
        b
    }

    /// A trace padded to 2^18 rows, which Akita commits at inner ring dimension
    /// 512; the test asserts the dimension its proof selected.
    #[cfg(feature = "akita")]
    fn fibonacci_ring_512() -> GuestCase {
        const N: u32 = 20_000;
        GuestCase {
            inputs: postcard::to_stdvec(&N).expect("serialize guest input"),
            expected_output: Some(
                postcard::to_stdvec(&fibonacci_reference(N)).expect("serialize guest output"),
            ),
            max_padded_trace_length: Some(1 << 18),
            ..GuestCase::new("fibonacci-guest")
        }
    }

    #[cfg(not(feature = "field-inline"))]
    macro_rules! guests {
        ($emit:ident) => {
            $emit! {
                muldiv => GuestCase {
                    inputs: encode(&[9u32, 5, 3]),
                    expected_output: Some(encode(&15u32)),
                    ..GuestCase::new("muldiv-guest")
                };
                exact_domain => super::exact_domain();
                panic_halt => super::panic_halt();
                exit_zero => super::exit_halt(0);
                exit_one => super::exit_halt(1);
                protected_rewrite => super::protected_rewrite();
                fibonacci => GuestCase {
                    inputs: encode(&100u32),
                    expected_output: Some(encode(&354_224_848_179_261_915_075u128)),
                    ..GuestCase::new("fibonacci-guest")
                };
                memory_ops => super::memory_ops();
                ram_padding => super::ram_padding();
                // 127 bytes: one full block through the initial compression,
                // then a 63-byte tail that needs the two-block padding, so both
                // SHA-256 inline instructions run.
                sha2 => GuestCase {
                    inputs: encode(&message(127)),
                    expected_output: Some(encode(&sha256(&message(127)))),
                    ..GuestCase::new("sha2-guest")
                };
                // 300 bytes behind postcard's length prefix: two full rate
                // blocks reach the fused absorb through stack staging (the
                // unaligned path), then the padded final permutation.
                sha3 => GuestCase {
                    func: Some("sha3"),
                    inputs: encode(&message(300)),
                    expected_output: Some(encode(&keccak256(&message(300)))),
                    ..GuestCase::new("sha3-guest")
                };
                // Two aligned rate blocks fed to the fused absorb straight from
                // the caller's buffer.
                sha3_aligned => GuestCase {
                    func: Some("sha3_aligned"),
                    inputs: encode(&keccak_blocks()),
                    expected_output: Some(encode(&keccak256(&keccak_block_bytes(
                        &keccak_blocks(),
                    )))),
                    ..GuestCase::new("sha3-guest")
                };
                btreemap => GuestCase {
                    stack_size: Some(10_000),
                    inputs: encode(&50u32),
                    expected_output: Some(encode(&btreemap_reference(50))),
                    ..GuestCase::new("btreemap-guest")
                };
                stdlib => GuestCase {
                    func: Some("string_concat"),
                    std: true,
                    stack_size: Some(1 << 20),
                    inputs: encode(&16i32),
                    expected_output: Some(encode(
                        &(0..16).map(|i| i.to_string()).collect::<String>(),
                    )),
                    ..GuestCase::new("stdlib-guest")
                };
                memory_copy => GuestCase {
                    func: Some("memory_copy"),
                    std: true,
                    stack_size: Some(1 << 20),
                    max_padded_trace_length: Some(1 << 18),
                    inputs: encode(&1031u32),
                    expected_output: Some(encode(&{
                        let n = 1031;
                        let original: Vec<u8> =
                            (0..n + 8).map(|i| (i * 197 + i / 7) as u8).collect();
                        let mut expected = vec![0; n + 8];
                        expected[1..n].copy_from_slice(&original[1..n]);
                        expected[n] = original[n + 1];
                        expected
                    })),
                    ..GuestCase::new("stdlib-guest")
                };
                advice_consumer => GuestCase {
                    inputs: encode(&12u64),
                    untrusted_advice: encode(&5u64),
                    trusted_advice: encode(&7u64),
                    expected_output: Some(encode(&(7u64 * 3 + 5))),
                    ..GuestCase::new("advice-consumer-guest")
                };
                rounded_advice => GuestCase {
                    func: Some("rounded_advice"),
                    max_untrusted_advice_size: Some(12),
                    // Sixteen bytes fill the rounded block, past the configured 12.
                    untrusted_advice: (1..=16).collect(),
                    expected_output: Some(encode(&u64::from_le_bytes([
                        9, 10, 11, 12, 13, 14, 15, 16
                    ]))),
                    ..GuestCase::new("memory-ops-guest")
                };
            }
        };
    }

    /// The limb-conversion conformance guest, importing and reading back `p − 1`
    /// computed in the mode's proof field.
    #[cfg(feature = "field-inline")]
    fn field_limbs() -> GuestCase {
        let p_minus_one = canonical_limbs::<Field, 6>(Field::from_u64(0) - Field::from_u64(1))
            .expect("the proof field fits six limbs");
        let inputs = postcard::to_stdvec(&(Some(p_minus_one), Some(6u8)))
            .expect("serialize conversion request");
        GuestCase {
            inputs,
            expected_output: Some(postcard::to_stdvec(&p_minus_one).expect("serialize output")),
            field_inline_active: true,
            ..GuestCase::new("field-limbs-guest")
        }
    }

    #[cfg(feature = "field-inline")]
    macro_rules! guests {
        ($emit:ident) => {
            $emit! {
                field_ops => crate::support::field_inline::field_ops();
                exact_domain => super::exact_domain();
                panic_halt => super::panic_halt();
                ram_padding => super::ram_padding();
                field_limbs => super::field_limbs();
                muldiv => crate::support::field_inline::muldiv();
            }
        };
    }

    /// Inner ring dimension of the root fold's own group in the schedule row
    /// `opening` selected: the dimension at which Akita committed the trace group.
    #[cfg(feature = "akita")]
    fn trace_ring_dimension(setup: &AkitaVerifierSetup, opening: &AkitaBatchProof) -> usize {
        let catalog = setup.one_hot_catalog().expect("one-hot schedule catalog");
        catalog
            .resolve_selection(opening.selection())
            .expect("the proof selects a row of the verifier's catalog")
            .schedule()
            .root
            .params
            .d_a()
    }

    macro_rules! emit_tests {
        ($($test:ident => $case:expr;)*) => {
            $(
                #[test]
                fn $test() {
                    super::mode::prove_and_verify(&$case, super::StreamingFamilies::default());
                }
            )*
        };
    }

    #[cfg(not(any(feature = "zk", feature = "akita")))]
    mod clear {
        #[cfg(not(feature = "field-inline"))]
        use super::*;
        guests!(emit_tests);

        #[cfg(not(feature = "field-inline"))]
        #[test]
        fn exact_domain_cycle_first() {
            use jolt_prover::JoltBackend;

            let _ = super::mode::prove_with_config(
                &super::exact_domain(),
                JoltBackend::optimized(),
                |_| {},
            );
        }

        #[cfg(not(feature = "field-inline"))]
        #[test]
        fn exact_domain_reference() {
            use jolt_prover::JoltBackend;

            let _ = super::mode::prove_with_config(
                &super::exact_domain(),
                JoltBackend::reference(),
                |_| {},
            );
        }
    }

    #[cfg(all(feature = "zk", not(feature = "akita")))]
    mod zk {
        #[cfg(not(feature = "field-inline"))]
        use super::*;
        guests!(emit_tests);
    }

    #[cfg(feature = "akita")]
    mod akita {
        #[cfg(not(feature = "field-inline"))]
        use super::*;
        guests!(emit_tests);

        #[test]
        fn fibonacci_ring_512() {
            use super::StreamingFamilies;

            assert_eq!(
                super::mode::prove_and_verify_trace_ring(
                    &super::fibonacci_ring_512(),
                    StreamingFamilies::default(),
                ),
                512,
                "the proof must commit its trace group at ring dimension 512",
            );
        }
    }

    // jolt-kernels-cuda builds its device kernels for BN254's scalar field on
    // the Dory path, and the Dory arm of `mode` proves over
    // `jolt_prover::dory::Curve`.
    #[cfg(all(feature = "cuda", feature = "bls12-381"))]
    compile_error!("the CUDA proof matrix cannot combine the `bls12-381` and `cuda` features");

    /// Proofs made under a subscriber that captures which kernel each batch
    /// member's prepare span reports, and whether its device slot declined.
    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    mod served {
        use std::collections::BTreeMap;
        use std::fmt::Debug;
        use std::sync::{Arc, Mutex};

        #[cfg(all(feature = "akita", feature = "field-inline"))]
        use jolt_akita::AkitaChunkProfile;
        #[cfg(feature = "akita")]
        pub(super) use jolt_akita::AkitaField as Scalar;
        #[cfg(feature = "akita")]
        use jolt_akita::AkitaScheme as Scheme;
        #[cfg(not(feature = "akita"))]
        use jolt_dory::DoryScheme as Scheme;
        #[cfg(not(feature = "akita"))]
        pub(super) use jolt_field::Fr as Scalar;
        use jolt_prover::JoltBackend;
        use tracing::field::Field;
        use tracing::span::{Id, Record};
        use tracing_subscriber::layer::{Context, SubscriberExt};
        use tracing_subscriber::{Layer, Registry};

        use super::{mode, GuestCase};

        pub(super) const INITIAL: &str = "RamInitialOpeningEvaluation::evaluate";
        pub(super) type Backend = JoltBackend<Scalar, Scheme>;
        pub(super) type ServedBy = BTreeMap<(&'static str, &'static str), String>;

        #[derive(Clone, Default)]
        struct Capture(Arc<Mutex<ServedBy>>);

        impl Layer<Registry> for Capture {
            fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, Registry>) {
                let span = ctx.metadata(id).expect("live prepare span");
                if !span.name().ends_with("::prepare") && span.name() != INITIAL {
                    return;
                }
                values.record(&mut |field: &Field, value: &dyn Debug| {
                    if matches!(field.name(), "kernel" | "gang_size" | "declined") {
                        let key = (span.name(), field.name());
                        let previous = self
                            .0
                            .lock()
                            .expect("capture")
                            .insert(key, format!("{value:?}"));
                        assert!(previous.is_none(), "duplicate {key:?}");
                    }
                });
            }
        }

        pub(super) fn prove(case: &GuestCase, backend: Backend) -> (Vec<u8>, ServedBy) {
            let capture = Capture::default();
            let subscriber = Registry::default().with(capture.clone());
            let proof = tracing::subscriber::with_default(subscriber, || {
                #[cfg(all(not(feature = "field-inline"), not(feature = "akita")))]
                {
                    mode::prove_with_config(case, backend, |_| {})
                }
                #[cfg(all(not(feature = "field-inline"), feature = "akita"))]
                {
                    let (_, proof) =
                        mode::prove_with_config(case, backend, Default::default(), |_| {});
                    postcard::to_stdvec(&proof).expect("encode Akita proof")
                }
                #[cfg(feature = "field-inline")]
                {
                    #[cfg(feature = "akita")]
                    let proof =
                        mode::prove_with_backend(case, backend, Some(AkitaChunkProfile::new(1, 0)))
                            .proof;
                    #[cfg(not(feature = "akita"))]
                    let proof = mode::prove_with_backend(case, backend);
                    postcard::to_stdvec(&proof).expect("encode field-inline proof")
                }
            });
            let served = std::mem::take(&mut *capture.0.lock().expect("capture"));
            (proof, served)
        }
    }

    #[cfg(feature = "cuda")]
    mod gpu {
        use std::any::type_name;

        use jolt_kernels::__device::{CpuRegistersScanner, CpuShiftScanner};
        use jolt_kernels_cuda::{CudaBackend, CudaConfig, Policy};
        #[cfg(not(feature = "field-inline"))]
        use jolt_prover::ProverConfig;

        use super::served::{prove, Backend, Scalar, INITIAL};
        #[cfg(not(feature = "field-inline"))]
        use super::GuestCase;

        fn check(gangs: &[&[u32]]) {
            // The exact-domain run has no padding row and is mostly a no-op
            // sled. The memory-ops run is ordinary guest code that ends past
            // the midpoint of its domain: both of two workers get rows, and
            // the padding after them is never uploaded.
            #[cfg(not(feature = "field-inline"))]
            let cases = {
                let padded = GuestCase {
                    trusted_advice: vec![7],
                    untrusted_advice: vec![5],
                    ..super::memory_ops()
                };
                let rows = crate::support::program(&padded).execute(
                    &padded.inputs,
                    &padded.untrusted_advice,
                    &padded.trusted_advice,
                );
                let domain =
                    ProverConfig::padded_trace_length::<Scalar>(rows).expect("padded trace domain");
                assert!(
                    domain / 2 < rows && rows < domain,
                    "{rows} rows must pass the midpoint of the {domain}-row domain and leave padding"
                );
                [super::exact_domain(), padded]
            };
            #[cfg(feature = "field-inline")]
            let cases = [crate::support::field_inline::field_ops()];
            for case in cases {
                let guest = case.func.unwrap_or(case.name);
                let (cpu, mut expected) = prove(&case, Backend::optimized());
                let has_advice =
                    !case.untrusted_advice.is_empty() || !case.trusted_advice.is_empty();
                if has_advice {
                    let kernel = expected
                        .get_mut(&(INITIAL, "kernel"))
                        .expect("CPU RAM initial opening");
                    assert!(kernel.contains("OptimizedPrecommittedCycle"), "{kernel}");
                    "jolt_kernels_cuda::initial::CudaInitial".clone_into(kernel);
                }
                let scalar = type_name::<Scalar>();
                for (span, previous, device) in [
                    (
                        "InstructionClaimReduction::prepare",
                        "OptimizedInstructionClaimReductionKernel",
                        format!("jolt_kernels::optimized::claim_reduction::ClaimReductionKernel<{scalar}, jolt_kernels_cuda::instruction::CudaInstructionScanner, 5>"),
                    ),
                    (
                        "RamReadWriteChecking::prepare",
                        "RamReadWriteKernel",
                        format!("jolt_kernels::optimized::ram_read_write::device::DeviceRamReadWrite<{scalar}, jolt_kernels_cuda::ram_rw::CudaRamReadWrite>"),
                    ),
                    (
                        "RamRafEvaluation::prepare",
                        "RafEvaluationKernel",
                        format!("jolt_kernels::optimized::ram_raf_evaluation::RafEvaluationKernel<{scalar}, jolt_kernels_cuda::raf::CudaRafScanner>"),
                    ),
                    (
                        "RamOutputCheck::prepare",
                        "OutputCheckKernel",
                        format!("jolt_kernels::optimized::ram_output_check::OutputCheckKernel<{scalar}, jolt_kernels_cuda::output::CudaOutputScanner>"),
                    ),
                    (
                        "InstructionInput::prepare",
                        "OptimizedInstructionInputKernel",
                        format!("jolt_kernels::optimized::instruction_input::streaming::StreamingInstructionInputKernel<{scalar}, jolt_kernels_cuda::input::CudaInputScanner>"),
                    ),
                    (
                        "RegistersReadWriteChecking::prepare",
                        "ReadWriteKernel",
                        format!("jolt_kernels::optimized::registers_read_write::ReadWriteKernel<{scalar}, jolt_kernels_cuda::reg_rw::CudaRegisterScanner>"),
                    ),
                    (
                        "InstructionReadRaf::prepare",
                        "OptimizedInstructionReadRafKernel",
                        format!("jolt_kernels::optimized::instruction_read_raf::device::ScannedReadRaf<{scalar}, jolt_kernels_cuda::read_raf::CudaReadRaf>"),
                    ),
                    (
                        "RamRaClaimReduction::prepare",
                        "HostRamRa",
                        format!("jolt_kernels::optimized::cycle_reduction::CycleReduction<{scalar}, jolt_kernels_cuda::ram_ra::CudaRaScanner, 3, 1>"),
                    ),
                    (
                        "BooleanityAddressPhase::prepare",
                        "OptimizedBooleanityAddressKernel",
                        format!("jolt_kernels::optimized::booleanity::OptimizedBooleanityAddressKernel<{scalar}, jolt_kernels_cuda::booleanity::CudaHistogram>"),
                    ),
                    (
                        "Booleanity::prepare",
                        "OptimizedBooleanityCycleKernel",
                        format!("jolt_kernels::optimized::booleanity::OptimizedBooleanityCycleKernel<{scalar}, jolt_kernels_cuda::booleanity::CudaBooleanityCycle>"),
                    ),
                    (
                        "BytecodeReadRafAddressPhase::prepare",
                        "bytecode_read_raf::AddressKernel",
                        format!("jolt_kernels::optimized::bytecode_read_raf::address::DeviceBytecodeAddress<{scalar}, jolt_kernels_cuda::bytecode::CudaBytecodeAddress>"),
                    ),
                    (
                        "BytecodeReadRafCycle::prepare",
                        "bytecode_read_raf::CycleKernel",
                        format!("jolt_kernels::optimized::bytecode_read_raf::cycle::DeviceBytecodeCycle<{scalar}, jolt_kernels_cuda::bytecode_cycle::CudaBytecodeCycle>"),
                    ),
                    (
                        "InstructionRaVirtualization::prepare",
                        "OptimizedInstructionRaVirtualizationKernel",
                        format!("jolt_kernels::optimized::instruction_ra_virtualization::OptimizedInstructionRaVirtualizationKernel<{scalar}, jolt_kernels_cuda::ra::CudaRa<jolt_kernels_cuda::ra::CudaInstructionRa>>"),
                    ),
                    (
                        "RamRaVirtualization::prepare",
                        "RamRaVirtualizationKernel",
                        format!("jolt_kernels::optimized::ram_ra_virtualization::RamRaVirtualizationKernel<{scalar}, jolt_kernels_cuda::ra::CudaRa<jolt_kernels_cuda::ra::CudaRamRaVirtualization>>"),
                    ),
                    #[cfg(not(feature = "akita"))]
                    (
                        "IncClaimReduction::prepare",
                        "IncKernel",
                        format!("jolt_kernels::optimized::cycle_reduction::CycleReduction<{scalar}, jolt_kernels_cuda::inc::CudaIncScanner, 4, 2>"),
                    ),
                    (
                        "HammingWeightClaimReduction::prepare",
                        "HammingWeightKernel",
                        format!("jolt_kernels::optimized::hamming_weight_claim_reduction::HammingWeightKernel<{scalar}, jolt_kernels_cuda::booleanity::CudaHistogram>"),
                    ),
                    #[cfg(not(feature = "field-inline"))]
                    (
                        "SpartanOuterUniskip::prepare",
                        "OptimizedOuterUniskip",
                        "jolt_kernels_cuda::outer::CudaOuter".to_owned(),
                    ),
                    #[cfg(not(feature = "field-inline"))]
                    (
                        "OuterRemainder::prepare",
                        "OuterRemainderKernel",
                        format!("jolt_kernels::optimized::spartan_outer::device::ScannedOuter<{scalar}, jolt_kernels_cuda::outer::CudaOuter>"),
                    ),
                    #[cfg(not(feature = "field-inline"))]
                    (
                        "SpartanProductUniskip::prepare",
                        "OptimizedProductUniskip",
                        "jolt_kernels_cuda::product::CudaProduct".to_owned(),
                    ),
                    #[cfg(not(feature = "field-inline"))]
                    (
                        "ProductRemainder::prepare",
                        "ProductRemainderKernel",
                        format!("jolt_kernels::optimized::spartan_product::device::ScannedProduct<{scalar}, jolt_kernels_cuda::product::CudaProduct>"),
                    ),
                ] {
                    let kernel = expected.get_mut(&(span, "kernel")).expect("CPU kernel");
                    assert!(kernel.contains(previous), "{span} served by {kernel}");
                    *kernel = device;
                }
                let advice = has_advice && !cfg!(feature = "akita");
                let committed = cfg!(all(feature = "akita", feature = "field-inline"));
                let cpu_kernel = format!(
                    "jolt_kernels::precommitted_reduction::CycleReductionKernel<{scalar}, "
                );
                for (cycle, scheduled) in [
                    ("TrustedAdviceCyclePhase::prepare", advice),
                    ("UntrustedAdviceCyclePhase::prepare", advice),
                    ("BytecodeReductionCyclePhase::prepare", committed),
                    ("ProgramImageReductionCyclePhase::prepare", committed),
                ] {
                    let kernel = expected.get_mut(&(cycle, "kernel"));
                    assert_eq!(kernel.is_some(), scheduled, "{cycle}");
                    if let Some(kernel) = kernel {
                        let relation = kernel
                            .strip_prefix(&cpu_kernel)
                            .and_then(|relation| relation.strip_suffix('>'))
                            .expect("CPU precommitted cycle kernel");
                        *kernel = format!("jolt_kernels::precommitted_reduction::device::DeviceReduction<{scalar}, {relation}, jolt_kernels_cuda::precommitted::CudaPrecommitted>");
                    }
                }
                for (span, tail) in [
                    ("RamValCheck::prepare", "RamValCheckKernel"),
                    ("RegistersValEvaluation::prepare", "ValEvaluationKernel"),
                ] {
                    let kernel = expected
                        .get_mut(&(span, "kernel"))
                        .expect("CPU value kernel");
                    assert!(kernel.contains(tail), "{kernel}");
                    *kernel = format!(
                        "jolt_kernels::optimized::value_scan::ScannedValue<{scalar}, jolt_kernels_cuda::value::CudaValueScanner, {kernel}>"
                    );
                }
                for (span, scanner, device) in [
                    (
                        "RegistersClaimReduction::prepare",
                        type_name::<CpuRegistersScanner>(),
                        "jolt_kernels_cuda::registers::CudaRegistersScanner",
                    ),
                    (
                        "SpartanShift::prepare",
                        type_name::<CpuShiftScanner>(),
                        "jolt_kernels_cuda::shift::CudaShiftScanner",
                    ),
                ] {
                    let kernel = expected.get_mut(&(span, "kernel")).expect("CPU scanner");
                    assert!(kernel.contains(scanner), "{kernel}");
                    *kernel = kernel.replace(scanner, device);
                }

                let device_spans: Vec<_> = expected
                    .iter()
                    .filter_map(|(&(span, field), value)| {
                        (field == "kernel" && value.contains("jolt_kernels_cuda::")).then_some(span)
                    })
                    .collect();
                for devices in gangs {
                    let cuda = CudaBackend::new(CudaConfig {
                        devices: devices.to_vec(),
                        policy: Policy::Strict,
                        ..CudaConfig::default()
                    })
                    .expect("open CUDA gang");
                    let (proof, served) = prove(&case, cuda.install(Backend::optimized()));
                    for &span in &device_spans {
                        let _ = expected.insert((span, "gang_size"), devices.len().to_string());
                    }
                    assert_eq!(served, expected, "{guest}, CUDA gang {devices:?}");
                    if !cfg!(feature = "zk") {
                        assert!(
                            proof == cpu,
                            "{guest}: proof bytes changed for CUDA gang {devices:?}"
                        );
                    }
                }
            }
        }

        fn strict(gangs: &'static [&'static [u32]]) {
            #[cfg(feature = "zk")]
            crate::support::with_zk_stack(move || check(gangs));
            #[cfg(not(feature = "zk"))]
            check(gangs);
        }

        #[test]
        fn strict_one_device() {
            strict(&[&[0], &[0, 0]]);
        }

        #[test]
        #[ignore = "scripts/cuda-campaign.sh requires two physical GPUs"]
        fn strict_two_devices() {
            strict(&[&[0, 1]]);
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod metal {
        use super::served::{prove, Backend};

        /// The members whose Metal kernel declines through `DeviceSlot`, each
        /// with the module of the kernel it builds when admitted.
        const DEVICE_SLOTS: [(&str, &str); 4] = [
            (
                "InstructionInput::prepare",
                "jolt_kernels::metal::instruction_input::",
            ),
            (
                "RegistersReadWriteChecking::prepare",
                "jolt_kernels::metal::registers_read_write::",
            ),
            (
                "InstructionRaVirtualization::prepare",
                "jolt_kernels::metal::instruction_ra_virtualization::",
            ),
            (
                "HammingWeightClaimReduction::prepare",
                "jolt_kernels::metal::hamming_weight_claim_reduction::",
            ),
        ];

        /// The 2^18-row trace meets the instruction RA and Hamming-weight
        /// kernels' minimum sizes and is below the other two's. The
        /// commitment and opening stay on the CPU (`jolt_akita::enable_metal_pcs`
        /// is not called), so the proofs can differ only through the stage 1-7
        /// kernels.
        #[test]
        fn proof_matches_cpu_and_each_device_slot_records_its_kernel_or_decline() {
            let case = super::fibonacci_ring_512();
            let (cpu, cpu_served) = prove(&case, Backend::optimized());
            let (proof, served) = prove(&case, Backend::metal().expect("open the Metal device"));
            assert!(proof == cpu, "proof bytes changed on Metal");
            for (member, device_module) in DEVICE_SLOTS {
                let kernel = &served[&(member, "kernel")];
                match served.get(&(member, "declined")) {
                    Some(decline) => assert_eq!(
                        kernel,
                        &cpu_served[&(member, "kernel")],
                        "{member} declined ({decline}) to a kernel other than the CPU backend's"
                    ),
                    None => assert!(
                        kernel.starts_with(device_module),
                        "{member} was served by {kernel} with no recorded decline"
                    ),
                }
            }
        }
    }

    #[test]
    fn all_streaming_families_prove_and_verify() {
        #[cfg(not(feature = "field-inline"))]
        let case = GuestCase {
            inputs: encode(&[9u32, 5, 3]),
            expected_output: Some(encode(&15u32)),
            ..GuestCase::new("muldiv-guest")
        };
        #[cfg(feature = "field-inline")]
        let case = crate::support::field_inline::field_ops();
        mode::prove_and_verify(
            &case,
            StreamingFamilies {
                instruction_input: true,
                spartan: true,
                ram: true,
                registers: true,
                instruction_rows: true,
            },
        );
    }

    #[cfg(all(feature = "akita", feature = "field-inline"))]
    mod akita_committed {
        use super::Field;
        use crate::support::field_inline::akita::ProveOutput;
        use crate::support::{field_inline, GuestCase};
        use jolt_akita::AkitaChunkProfile;
        use jolt_field::Ring;
        use jolt_prover::JoltBackend;
        use jolt_verifier::proof::JoltProofClaims;
        use serde::{de::DeserializeOwned, Serialize};

        fn transport<T: Serialize + DeserializeOwned>(value: &T) -> T {
            let bytes = bincode::serde::encode_to_vec(value, bincode::config::standard())
                .expect("encode artifact");
            let (result, consumed) =
                bincode::serde::decode_from_slice(&bytes, bincode::config::standard())
                    .expect("decode artifact");
            assert_eq!(consumed, bytes.len());
            result
        }

        fn verify_guest(case: GuestCase, profile: AkitaChunkProfile) -> ProveOutput {
            let (mut output, ()) = field_inline::akita::prove(
                &case,
                Some(profile),
                JoltBackend::optimized(),
                |_, _, _| (),
            );
            output.verifier_preprocessing = transport(&output.verifier_preprocessing);
            assert!(output.verifier_preprocessing.program.committed().is_some());
            output.proof = transport(&output.proof);
            output
                .verify(&output.public_io, &output.proof)
                .expect("verify transported committed field-inline proof");
            super::assert_rejects_the_opposite_panic_claim(&output.public_io, |public_io| {
                output.verify(public_io, &output.proof)
            });
            output
        }

        #[test]
        fn field_ops() {
            let output = verify_guest(field_inline::field_ops(), AkitaChunkProfile::new(1, 0));
            let cases: [fn(&mut Vec<Field>); 6] = [
                |values| values[5] += Field::from_u64(1),
                |values| values[6] += Field::from_u64(1),
                |values| values[7] += Field::from_u64(1),
                |values| values.swap(6, 7),
                |values| values.truncate(7),
                |values| values.push(Field::from_u64(0)),
            ];
            for change in cases {
                let mut proof = output.proof.clone();
                let JoltProofClaims::Clear(claims) = &mut proof.claims else {
                    unreachable!("Akita proofs carry clear claims");
                };
                let values = &mut claims.stage6a.bytecode_read_raf.val_stages;
                assert_eq!(values.len(), 8);
                change(values);
                assert!(output.verify(&output.public_io, &proof).is_err());
            }
        }

        #[test]
        fn field_limbs() {
            let _ = verify_guest(super::field_limbs(), AkitaChunkProfile::new(1, 0));
        }

        #[test]
        fn muldiv() {
            let output = verify_guest(field_inline::muldiv(), AkitaChunkProfile::new(1, 0));
            let JoltProofClaims::Clear(claims) = &output.proof.claims else {
                unreachable!("Akita proofs carry clear claims");
            };
            assert_eq!(
                &claims.stage6a.bytecode_read_raf.val_stages[6..],
                &[Field::from_u64(0); 2]
            );
        }

        #[test]
        fn field_ops_with_advice() {
            for (untrusted, trusted) in [(true, false), (false, true), (true, true)] {
                let mut guest = field_inline::field_ops();
                if untrusted {
                    guest.untrusted_advice = vec![7];
                }
                if trusted {
                    guest.trusted_advice = vec![11];
                }
                let _ = verify_guest(guest, AkitaChunkProfile::new(8, 2));
            }
        }
    }
    #[cfg(all(not(feature = "akita"), not(feature = "field-inline")))]
    mod mode {
        use super::StreamingFamilies;
        use common::jolt_device::JoltDevice;
        use jolt_prover::dory::{self, DoryCurveScheme, DoryField, DoryVc};
        use jolt_prover::{JoltBackend, JoltSharedPreprocessing, ProverConfig};
        use jolt_transcript::{Keccak, ProverState, VerifierState};
        use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

        use crate::support::{self, GuestCase};

        pub fn prove_and_verify(case: &GuestCase, families: StreamingFamilies) {
            #[cfg(feature = "zk")]
            {
                let case = case.clone();
                support::with_zk_stack(move || prove_case(&case, families));
            }
            #[cfg(not(feature = "zk"))]
            prove_case(case, families);
        }

        fn prove_case(case: &GuestCase, families: StreamingFamilies) {
            let prove = |backend| {
                prove_with_config(case, backend, |config| {
                    config.rw_config.ram_rw_phase1_num_rounds = 0;
                    config.rw_config.registers_rw_phase1_num_rounds = 0;
                })
            };
            let proof = prove(JoltBackend::optimized().with_streaming(families));
            if cfg!(not(feature = "zk")) && families != StreamingFamilies::default() {
                assert_eq!(proof, prove(JoltBackend::optimized()));
            }
        }

        /// Returns the verified proof's postcard bytes.
        pub(super) fn prove_with_config(
            case: &GuestCase,
            backend: JoltBackend<DoryField, DoryCurveScheme>,
            configure: impl FnOnce(&mut ProverConfig),
        ) -> Vec<u8> {
            let prepared = support::prepare(case);
            let mut config = ProverConfig::derive_from_dimensions::<DoryField>(
                prepared.trace.dimensions,
                &prepared.preprocessing.memory_layout,
                prepared.preprocessing.ram.min_bytecode_address,
                prepared.preprocessing.ram.bytecode_words.len(),
                prepared.preprocessing.max_padded_trace_length,
            )
            .expect("derive config");
            configure(&mut config);
            let preprocessing = dory::from_shared(
                JoltSharedPreprocessing::new(prepared.preprocessing).expect("shared preprocessing"),
            )
            .expect("Dory preprocessing");
            let program_preprocessing = preprocessing
                .program_arc()
                .expect("full program preprocessing");
            let trusted = (!case.trusted_advice.is_empty()).then(|| {
                dory::commit_trusted_advice(&preprocessing, &case.trusted_advice)
                    .expect("trusted advice commitment")
            });
            let public_io = prepared.trace.device.clone();
            let witness = TraceBackend::new(
                JoltVmWitnessConfig::new(
                    config.trace_length.ilog2() as usize,
                    config.ram_K,
                    config.one_hot_config,
                )
                .include_untrusted_advice(!case.untrusted_advice.is_empty())
                .include_trusted_advice(trusted.is_some()),
                JoltVmWitnessInputs::new(&prepared.program, &program_preprocessing, prepared.trace),
            );
            let proof = dory::prove::<DoryField, DoryCurveScheme, DoryVc, ProverState<Keccak>>(
                backend.with_witness(&witness),
                &preprocessing,
                &config,
                trusted.as_ref(),
                &public_io,
            )
            .expect("Dory proof");
            let verify = |public_io: &JoltDevice| {
                jolt_verifier::verify::<DoryField, DoryCurveScheme, DoryVc, VerifierState<'_, Keccak>>(
                    &preprocessing.verifier,
                    public_io,
                    &proof,
                    trusted.as_ref().map(|advice| &advice.commitment),
                )
            };
            verify(&public_io).expect("Dory proof must verify");
            super::assert_rejects_the_opposite_panic_claim(&public_io, verify);
            postcard::to_stdvec(&proof).expect("encode proof")
        }
    }

    #[cfg(all(feature = "akita", not(feature = "field-inline")))]
    mod mode {
        use super::StreamingFamilies;
        use common::jolt_device::JoltDevice;
        use jolt_akita::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme};
        use jolt_prover::akita;
        use jolt_prover::akita::preprocessing::{self, AkitaVc};
        use jolt_prover::JoltBackend;
        use jolt_prover::ProverConfig;
        use jolt_transcript::{Keccak, ProverState, VerifierState};
        use jolt_verifier::proof::JoltProof;
        use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};

        use crate::support::{self, GuestCase};

        pub fn prove_and_verify(case: &GuestCase, families: StreamingFamilies) {
            let _ = prove_and_verify_trace_ring(case, families);
            if families != StreamingFamilies::default() {
                // The derived configuration binds the read-write checks
                // cycle-first, the only order in which the streaming register
                // kernel replaces the default one.
                let _ = prove_with_config(case, JoltBackend::optimized(), families, |_| {});
            }
        }

        pub(super) fn prove_and_verify_trace_ring(
            case: &GuestCase,
            families: StreamingFamilies,
        ) -> usize {
            prove_with_config(case, JoltBackend::optimized(), families, |config| {
                config.rw_config.ram_rw_phase1_num_rounds = 0;
                config.rw_config.registers_rw_phase1_num_rounds = 0;
            })
            .0
        }

        pub(super) fn prove_with_config(
            case: &GuestCase,
            backend: JoltBackend<AkitaField, AkitaScheme>,
            families: StreamingFamilies,
            configure: impl FnOnce(&mut ProverConfig),
        ) -> (usize, JoltProof<AkitaScheme, AkitaVc>) {
            let prepared = support::prepare(case);
            let mut config = ProverConfig::derive_from_dimensions::<AkitaField>(
                prepared.trace.dimensions,
                &prepared.preprocessing.memory_layout,
                prepared.preprocessing.ram.min_bytecode_address,
                prepared.preprocessing.ram.bytecode_words.len(),
                prepared.preprocessing.max_padded_trace_length,
            )
            .expect("derive config");
            configure(&mut config);
            let untrusted_advice = !case.untrusted_advice.is_empty();
            let trusted_advice = !case.trusted_advice.is_empty();
            let mut preprocessing = preprocessing::preprocess_full_with_advice(
                &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(
                    8, 2,
                )),
                prepared.preprocessing,
                &config,
                untrusted_advice,
                trusted_advice,
            )
            .expect("Akita preprocessing");
            // A streaming selection also streams the opening's ring-switch NTT
            // operations; the eager proof below opens on the default backends.
            let eager_setup = preprocessing.pcs_setup.clone();
            if families != StreamingFamilies::default() {
                preprocessing.pcs_setup = preprocessing
                    .pcs_setup
                    .with_streamed_ring_switch()
                    .expect("streamed ring-switch setup");
            }
            let trusted = trusted_advice.then(|| {
                preprocessing::commit_trusted_advice(&preprocessing, &case.trusted_advice)
                    .expect("trusted advice commitment")
            });
            let program_preprocessing = preprocessing
                .program_arc()
                .expect("full program preprocessing");
            let public_io = prepared.trace.device.clone();
            let witness = TraceBackend::new(
                JoltVmWitnessConfig::new(
                    config.trace_length.ilog2() as usize,
                    config.ram_K,
                    config.one_hot_config,
                )
                .include_untrusted_advice(untrusted_advice)
                .include_trusted_advice(trusted_advice),
                JoltVmWitnessInputs::new(&prepared.program, &program_preprocessing, prepared.trace),
            );
            let proof = akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
                backend.with_streaming(families).with_witness(&witness),
                &preprocessing,
                &config,
                trusted.as_ref(),
                &public_io,
            )
            .expect("Akita proof");
            let verify = |public_io: &JoltDevice| {
                jolt_verifier::verify::<AkitaField, AkitaScheme, AkitaVc, VerifierState<'_, Keccak>>(
                    &preprocessing.verifier,
                    public_io,
                    &proof,
                    trusted.as_ref().map(|object| &object.commitment),
                )
            };
            verify(&public_io).expect("Akita proof must verify");
            super::assert_rejects_the_opposite_panic_claim(&public_io, verify);
            if families != StreamingFamilies::default() {
                preprocessing.pcs_setup = eager_setup;
                let eager = akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
                    JoltBackend::optimized().with_witness(&witness),
                    &preprocessing,
                    &config,
                    trusted.as_ref(),
                    &public_io,
                )
                .expect("eager Akita proof");
                assert_eq!(
                    postcard::to_stdvec(&proof).expect("encode streaming proof"),
                    postcard::to_stdvec(&eager).expect("encode eager proof"),
                );
            }
            let dimension = super::trace_ring_dimension(
                &preprocessing.verifier.pcs_setup,
                &proof.joint_opening_proof,
            );
            (dimension, proof)
        }
    }
    #[cfg(feature = "field-inline")]
    mod mode {
        use super::{Field, StreamingFamilies};
        #[cfg(feature = "akita")]
        use jolt_akita::{AkitaChunkProfile, AkitaScheme};
        #[cfg(not(feature = "akita"))]
        use jolt_dory::DoryScheme;
        use jolt_prover::JoltBackend;

        #[cfg(feature = "zk")]
        use crate::support;
        #[cfg(feature = "akita")]
        use crate::support::field_inline::{akita, akita::ProveOutput};
        #[cfg(not(feature = "akita"))]
        use crate::support::field_inline::{dory, dory::Proof};
        use crate::support::GuestCase;

        pub fn prove_and_verify(case: &GuestCase, families: StreamingFamilies) {
            #[cfg(feature = "zk")]
            {
                let case = case.clone();
                support::with_zk_stack(move || prove_case(&case, families));
            }
            #[cfg(not(feature = "zk"))]
            prove_case(case, families);
        }

        fn prove_case(case: &GuestCase, families: StreamingFamilies) {
            #[cfg(not(feature = "akita"))]
            {
                let proof =
                    prove_with_backend(case, JoltBackend::optimized().with_streaming(families));
                if !cfg!(feature = "zk") && families != StreamingFamilies::default() {
                    let (_, _, eager) = dory::prove(case, JoltBackend::optimized());
                    assert_eq!(
                        postcard::to_stdvec(&proof).expect("encode streaming proof"),
                        postcard::to_stdvec(&eager).expect("encode eager proof"),
                    );
                }
            }
            #[cfg(feature = "akita")]
            {
                let _ = prove_and_verify_trace_ring(case, families);
            }
        }

        #[cfg(not(feature = "akita"))]
        pub(super) fn prove_with_backend(
            case: &GuestCase,
            backend: JoltBackend<Field, DoryScheme>,
        ) -> Proof {
            let (preprocessing, public_io, proof) = dory::prove(case, backend);
            dory::verify_full(&preprocessing, &public_io, &proof)
                .expect("field-inline Dory proof must verify");
            super::assert_rejects_the_opposite_panic_claim(&public_io, |public_io| {
                dory::verify_full(&preprocessing, public_io, &proof)
            });
            proof
        }

        #[cfg(feature = "akita")]
        pub(super) fn prove_with_backend(
            case: &GuestCase,
            backend: JoltBackend<Field, AkitaScheme>,
            committed_profile: Option<AkitaChunkProfile>,
        ) -> ProveOutput {
            let (output, ()) = akita::prove(case, committed_profile, backend, |_, _, _| ());
            output
                .verify(&output.public_io, &output.proof)
                .expect("field-inline Akita proof must verify");
            super::assert_rejects_the_opposite_panic_claim(&output.public_io, |public_io| {
                output.verify(public_io, &output.proof)
            });
            output
        }

        #[cfg(feature = "akita")]
        pub(super) fn prove_and_verify_trace_ring(
            case: &GuestCase,
            families: StreamingFamilies,
        ) -> usize {
            let output = prove_with_backend(
                case,
                JoltBackend::optimized().with_streaming(families),
                None,
            );
            if families != StreamingFamilies::default() {
                let (eager, ()) = akita::prove(case, None, JoltBackend::optimized(), |_, _, _| ());
                assert_eq!(
                    postcard::to_stdvec(&output.proof).expect("encode streaming proof"),
                    postcard::to_stdvec(&eager.proof).expect("encode eager proof"),
                );
            }
            super::trace_ring_dimension(
                &output.verifier_preprocessing.pcs_setup,
                &output.proof.joint_opening_proof,
            )
        }
    }
}
