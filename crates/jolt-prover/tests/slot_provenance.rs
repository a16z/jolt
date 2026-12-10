//! Slot provenance: the `slots` section of a proof's `summary.json` names one
//! implementation for every `JoltBackend` slot the proof dispatched, and no
//! slot it skipped.

#[cfg(all(feature = "prover-fixtures", not(feature = "field-inline")))]
mod support;

#[cfg(all(feature = "prover-fixtures", not(feature = "field-inline")))]
#[expect(clippy::expect_used, reason = "integration tests should fail loudly")]
mod slot_provenance {
    use std::any::type_name;
    use std::collections::BTreeSet;

    use jolt_kernels::optimized::ram_ra_virtualization::StreamingRamRaVirtualization;
    use jolt_kernels::optimized::StreamingFamilies;
    use jolt_kernels::{KernelSlot, OptimizedBackend};
    use jolt_profiling::summary::{finalize_trace, SlotRecord, SummaryContext};
    use jolt_profiling::taxonomy::STAGE_SPANS;
    use jolt_profiling::PeakMemory;
    use jolt_prover::{JoltBackend, ProverConfig};
    use jolt_transcript::{Keccak, ProverState};
    use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
    use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;
    use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
    use jolt_verifier::stages::stage2::ram_output_check::RamOutputCheck;
    use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
    use jolt_verifier::stages::stage2::ram_read_write_checking::RamReadWriteChecking;
    use jolt_verifier::stages::stage3::outputs::{
        InstructionInput, RegistersClaimReduction, SpartanShift,
    };
    use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
    use jolt_verifier::stages::stage4::registers_read_write_checking::RegistersReadWriteChecking;
    use jolt_verifier::stages::stage5::ram_ra_claim_reduction::RamRaClaimReduction;
    use jolt_verifier::stages::stage5::registers_val_evaluation::RegistersValEvaluation;
    use jolt_verifier::stages::stage5::InstructionReadRaf;
    use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
    use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeReadRafAddressPhase;
    use jolt_verifier::stages::stage6b::booleanity::Booleanity;
    use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
    use jolt_verifier::stages::stage6b::committed_reduction_cycle_phase::{
        BytecodeReductionCyclePhase, ProgramImageReductionCyclePhase,
    };
    #[cfg(not(feature = "akita"))]
    use jolt_verifier::stages::stage6b::committed_reduction_cycle_phase::{
        TrustedAdviceCyclePhase, UntrustedAdviceCyclePhase,
    };
    #[cfg(not(feature = "akita"))]
    use jolt_verifier::stages::stage6b::inc_claim_reduction::IncClaimReduction;
    use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
    use jolt_verifier::stages::stage6b::ram_ra_virtualization::RamRaVirtualization;
    #[cfg(not(feature = "akita"))]
    use jolt_verifier::stages::stage7::advice_address_phase::{
        TrustedAdviceAddressPhase, UntrustedAdviceAddressPhase,
    };
    use jolt_verifier::stages::stage7::committed_reduction_address_phase::{
        BytecodeReductionAddressPhase, ProgramImageReductionAddressPhase,
    };
    use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::HammingWeightClaimReduction;
    use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};
    use tracing_chrome::ChromeLayerBuilder;
    use tracing_subscriber::layer::SubscriberExt;

    use self::mode::{Field, Pcs, Vc};
    use crate::support::{self, GuestCase};

    type Backend = JoltBackend<Field, Pcs>;

    /// `(stage, slot, builds a kernel)`: one `JoltBackend` slot dispatch.
    type Dispatch = (Option<String>, String, bool);

    #[derive(Clone, Copy)]
    enum Program {
        Full,
        Committed,
    }

    /// A stage batch's members as `(registry slot, required)`, from the
    /// verifier's member list.
    macro_rules! member_slots {
        (
            batch = $batch:ident,
            label = $label:literal,
            aggregates = $aggregates:tt,
            shape = $shape:ident,
            members = [
                $({ name: $name:ident, relation: $relation:ident, presence: $presence:ident },)+
            ]
        ) => {
            vec![$((
                <Backend as KernelSlot<Field, $relation<Field>>>::NAME,
                stringify!($presence) == "required",
            )),+]
        };
    }

    /// The dispatches of a proof whose batches run their required members,
    /// and their optional ones when `optional_members`: each batch's members
    /// and round scheduler, and the commit, uni-skip, RAM-initial-opening and
    /// joint-opening calls around them.
    fn dispatches(optional_members: bool, ram_initial_openings: bool) -> BTreeSet<Dispatch> {
        let dispatch =
            |stage: &str, slot: &str, kernel| (Some(stage.to_string()), slot.to_string(), kernel);
        let batches = [
            jolt_verifier::stage1_batch_sumchecks_members!(member_slots),
            jolt_verifier::stage2_batch_sumchecks_members!(member_slots),
            jolt_verifier::stage3_sumchecks_members!(member_slots),
            jolt_verifier::stage4_sumchecks_members!(member_slots),
            jolt_verifier::stage5_sumchecks_members!(member_slots),
            jolt_verifier::stage6a_sumchecks_members!(member_slots),
            jolt_verifier::stage6b_sumchecks_members!(member_slots),
            jolt_verifier::stage7_sumchecks_members!(member_slots),
        ];
        let mut expected = BTreeSet::from([
            dispatch("prove_stage0", "commit", false),
            dispatch("prove_stage1", "spartan_outer_uniskip", false),
            dispatch("prove_stage2", "spartan_product_uniskip", false),
        ]);
        for (stage, members) in STAGE_SPANS[1..=8].iter().zip(batches) {
            expected.extend([dispatch(stage, "round_scheduler", false)]);
            expected.extend(
                members
                    .into_iter()
                    .filter(|&(_, required)| required || optional_members)
                    .map(|(slot, _)| dispatch(stage, slot, true)),
            );
        }
        if ram_initial_openings {
            expected.extend([dispatch("prove_stage4", "ram_initial_openings", false)]);
        }
        if cfg!(not(feature = "akita")) {
            expected.extend([dispatch("prove_stage8", "joint_opening", false)]);
        }
        expected
    }

    /// Asserts that `slots` name exactly `expected`, each served by one
    /// implementation that the registry's delegation did not mask.
    fn assert_dispatches(slots: &[SlotRecord], expected: &BTreeSet<Dispatch>) {
        let reported: BTreeSet<Dispatch> = slots
            .iter()
            .map(|record| {
                (
                    record.stage.clone(),
                    record.slot.clone(),
                    record.kernel.is_some(),
                )
            })
            .collect();
        assert_eq!(&reported, expected);
        assert_eq!(slots.len(), expected.len(), "{slots:#?}");
        assert!(
            slots
                .iter()
                .all(|record| record.prepared_by != type_name::<Backend>()),
            "{slots:#?}"
        );
    }

    /// The `slots` section of the summary the profiler writes for the trace
    /// `prove` emits.
    fn captured_slots(name: &str, prove: impl FnOnce()) -> Vec<SlotRecord> {
        let dir = std::env::temp_dir().join(format!(
            "jolt_slot_provenance_{}_{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create trace directory");
        let trace = dir.join("trace.json");
        let (layer, flush) = ChromeLayerBuilder::new()
            .include_args(true)
            .file(&trace)
            .build();
        tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), prove);
        drop(flush);
        let context = SummaryContext {
            workload: name.to_string(),
            scale_log2: 0,
            backend: "optimized".to_string(),
            protocol: String::new(),
            streaming_families: Vec::new(),
        };
        let (_, summary) =
            finalize_trace(&trace, &context, PeakMemory::default()).expect("summarize trace");
        std::fs::remove_dir_all(&dir).expect("remove trace directory");
        summary.slots
    }

    fn slots(case: &GuestCase, program: Program, backend: Backend) -> Vec<SlotRecord> {
        let prepared = support::prepare(case);
        let config = ProverConfig::derive_from_dimensions::<Field>(
            prepared.trace.dimensions,
            &prepared.preprocessing.memory_layout,
            prepared.preprocessing.ram.min_bytecode_address,
            prepared.preprocessing.ram.bytecode_words.len(),
            prepared.preprocessing.max_padded_trace_length,
        )
        .expect("derive config");
        let preprocessing = mode::preprocess(case, program, prepared.preprocessing, &config);
        let trusted = (!case.trusted_advice.is_empty()).then(|| {
            mode::commit_trusted_advice(&preprocessing, &case.trusted_advice)
                .expect("trusted advice commitment")
        });
        let program_preprocessing = preprocessing.program_arc().expect("retained full program");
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
        captured_slots(case.name, || {
            let _ = mode::prove::<Field, Pcs, Vc, ProverState<Keccak>>(
                backend.with_witness(&witness),
                &preprocessing,
                &config,
                trusted.as_ref(),
                &public_io,
            )
            .expect("proof");
        })
    }

    fn run(test: fn()) {
        #[cfg(feature = "zk")]
        support::with_zk_stack(test);
        #[cfg(not(feature = "zk"))]
        test();
    }

    fn fibonacci() -> GuestCase {
        GuestCase {
            inputs: postcard::to_stdvec(&100u32).expect("serialize inputs"),
            ..GuestCase::new("fibonacci-guest")
        }
    }

    #[test]
    fn full_program_without_advice_reports_required_dispatches() {
        run(|| {
            let slots = slots(&fibonacci(), Program::Full, JoltBackend::optimized());
            assert_dispatches(&slots, &dispatches(false, false));
        });
    }

    #[test]
    fn committed_program_with_advice_reports_every_member() {
        run(|| {
            let case = GuestCase {
                inputs: postcard::to_stdvec(&12u64).expect("serialize inputs"),
                untrusted_advice: postcard::to_stdvec(&5u64).expect("serialize untrusted advice"),
                trusted_advice: postcard::to_stdvec(&7u64).expect("serialize trusted advice"),
                ..GuestCase::new("advice-consumer-guest")
            };
            let slots = slots(&case, Program::Committed, JoltBackend::optimized());
            assert_dispatches(&slots, &dispatches(true, true));
        });
    }

    /// Both factories build the same kernel type, so only `prepared_by`
    /// tells the streaming RAM RA virtualization from the eager one.
    #[test]
    fn streaming_ram_ra_virtualization_names_its_factory() {
        run(|| {
            let ram_ra_virtualization = |backend| {
                slots(&fibonacci(), Program::Full, backend)
                    .into_iter()
                    .find(|record| {
                        record.slot
                            == <Backend as KernelSlot<Field, RamRaVirtualization<Field>>>::NAME
                    })
                    .expect("RAM RA virtualization record")
            };
            let eager = ram_ra_virtualization(JoltBackend::optimized());
            let streaming =
                ram_ra_virtualization(JoltBackend::optimized().with_streaming(StreamingFamilies {
                    ram: true,
                    ..StreamingFamilies::default()
                }));
            assert_eq!(eager.prepared_by, type_name::<OptimizedBackend>());
            assert_eq!(
                streaming.prepared_by,
                type_name::<StreamingRamRaVirtualization>()
            );
            assert_eq!(eager.kernel, streaming.kernel);
        });
    }

    #[cfg(not(feature = "akita"))]
    mod mode {
        use jolt_crypto::{Bn254G1, Pedersen};
        use jolt_dory::DoryScheme;
        use jolt_field::Fr;
        use jolt_program::preprocess::JoltProgramPreprocessing;
        use jolt_prover::dory::{self, DoryProverPreprocessing};
        use jolt_prover::{JoltSharedPreprocessing, ProverConfig};

        use super::Program;
        use crate::support::GuestCase;

        pub use jolt_prover::dory::{commit_trusted_advice, prove};

        pub type Field = Fr;
        pub type Pcs = DoryScheme;
        pub type Vc = Pedersen<Bn254G1>;

        pub fn preprocess(
            _: &GuestCase,
            program: Program,
            full: JoltProgramPreprocessing,
            _: &ProverConfig,
        ) -> DoryProverPreprocessing {
            match program {
                Program::Full => dory::from_shared(
                    JoltSharedPreprocessing::new(full).expect("shared preprocessing"),
                ),
                Program::Committed => dory::preprocess_committed(full),
            }
            .expect("Dory preprocessing")
        }
    }

    #[cfg(feature = "akita")]
    mod mode {
        use jolt_akita::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme};
        use jolt_program::preprocess::JoltProgramPreprocessing;
        use jolt_prover::akita::preprocessing::{self, AkitaProverPreprocessing, AkitaVc};
        use jolt_prover::ProverConfig;

        use super::Program;
        use crate::support::GuestCase;

        pub use jolt_prover::akita::preprocessing::commit_trusted_advice;
        pub use jolt_prover::akita::prove;

        pub type Field = AkitaField;
        pub type Pcs = AkitaScheme;
        pub type Vc = AkitaVc;

        pub fn preprocess(
            case: &GuestCase,
            program: Program,
            full: JoltProgramPreprocessing,
            config: &ProverConfig,
        ) -> AkitaProverPreprocessing {
            let preprocess = match program {
                Program::Full => preprocessing::preprocess_full_with_advice,
                Program::Committed => preprocessing::preprocess_committed_with_advice,
            };
            preprocess(
                &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(
                    8, 2,
                )),
                full,
                config,
                !case.untrusted_advice.is_empty(),
                !case.trusted_advice.is_empty(),
            )
            .expect("Akita preprocessing")
        }
    }
}
