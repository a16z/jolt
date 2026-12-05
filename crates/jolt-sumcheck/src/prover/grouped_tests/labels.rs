use super::*;
use tracing::span::{Attributes, Id, Record};
use tracing::{dispatcher, subscriber, Event, Metadata, Subscriber};

#[derive(Clone, Default)]
struct SpanStack {
    log: Arc<Mutex<SpanLog>>,
}
#[derive(Default)]
struct SpanLog {
    names: Vec<&'static str>,
    entered: Vec<&'static str>,
    checked: Vec<&'static str>,
}
impl Subscriber for SpanStack {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut log = self.log.lock().unwrap();
        log.names.push(span.metadata().name());
        Id::from_u64(log.names.len() as u64)
    }
    fn record(&self, _span: &Id, _values: &Record<'_>) {}
    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, _event: &Event<'_>) {}
    fn enter(&self, span: &Id) {
        let mut log = self.log.lock().unwrap();
        let name = log.names[span.into_u64() as usize - 1];
        log.entered.push(name);
    }
    fn exit(&self, _span: &Id) {
        let _ = self.log.lock().unwrap().entered.pop();
    }
}

pub(super) fn check_member_span(slot: usize, phase: &str) {
    check_span(&format!("m{slot}::{phase}"));
}

pub(super) fn check_span(name: &str) {
    dispatcher::get_default(|dispatch| {
        if let Some(spans) = dispatch.downcast_ref::<SpanStack>() {
            let (found, entered) = {
                let mut log = spans.log.lock().unwrap();
                let matching = log
                    .entered
                    .iter()
                    .find(|&&entered| entered == name)
                    .copied();
                if let Some(entered) = matching {
                    log.checked.push(entered);
                }
                (matching.is_some(), log.entered.clone())
            };
            assert!(
                found,
                "expected span {name} around callback, got {entered:?}"
            );
        }
    });
}

#[test]
fn work_items_and_acknowledgements_enter_their_target_labels() {
    type F = Prime64Offset59;
    struct InspectLabels(RoundGroupKey);
    impl RoundScheduler<F> for InspectLabels {
        fn batch_prove_round(
            &mut self,
            work: &mut [RoundWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            for item in &*work {
                assert_eq!(item.degree_bound(), 1);
                let span = (item.labels().prove)();
                let name = span.metadata().unwrap().name();
                match item.target() {
                    RoundTarget::Group(_) => {
                        assert!(item.group_key().is_some_and(|key| key == &self.0));
                        assert_eq!(name, "g::group_round");
                    }
                    RoundTarget::Member(_) => {
                        assert!(item.group_key().is_none());
                        assert_eq!(name, "m2::prove");
                    }
                }
            }
            SequentialRounds.batch_prove_round(work)
        }

        fn batch_finish_rounds(
            &mut self,
            work: &mut [FinishWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            for item in &*work {
                let span = (item.labels().finish)();
                let name = span.metadata().unwrap().name();
                match item.target() {
                    RoundTarget::Group(_) => {
                        assert!(item.group_key().is_some_and(|key| key == &self.0));
                        assert_eq!(name, "g::group_finish");
                    }
                    RoundTarget::Member(_) => {
                        assert!(item.group_key().is_none());
                        assert_eq!(name, "m2::finish");
                    }
                }
            }
            SequentialRounds.batch_finish_rounds(work)
        }
    }

    let spans = SpanStack::default();
    let (mut owner, mut kernels) = fixture::<F>();
    let mut scheduler = InspectLabels(owner.key().clone());
    let prelude = affine_prelude([0; 3], [F::one(); 3], 1);
    let member_labels: [RoundLabels; 3] = [
        RoundLabels {
            prove: || tracing::info_span!("m0::prove"),
            finish: || tracing::info_span!("m0::finish"),
        },
        RoundLabels {
            prove: || tracing::info_span!("m1::prove"),
            finish: || tracing::info_span!("m1::finish"),
        },
        RoundLabels {
            prove: || tracing::info_span!("m2::prove"),
            finish: || tracing::info_span!("m2::finish"),
        },
    ];
    let mut members: Vec<RoundMember<'_, F>> = kernels
        .iter_mut()
        .zip(member_labels)
        .map(|(kernel, labels)| RoundMember {
            rounds: kernel,
            labels,
        })
        .collect();
    let proved = subscriber::with_default(spans.clone(), || {
        let _parent = tracing::info_span!("parent").entered();
        prove_batch_with_groups(
            &prelude,
            &mut members,
            &mut [RoundGroup {
                rounds: &mut owner,
                labels: RoundLabels {
                    prove: || tracing::info_span!("g::group_round"),
                    finish: || tracing::info_span!("g::group_finish"),
                },
            }],
            &mut scheduler,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut fixed_transcript(F::from_u64(7)),
        )
    })
    .unwrap();
    assert_eq!(proved.member_claims.len(), 3);
    let mut log = spans.log.lock().unwrap();
    log.checked.sort_unstable();
    assert_eq!(
        log.checked,
        [
            "g::group_finish",
            "g::group_round",
            "m0::finish",
            "m0::prove",
            "m1::finish",
            "m1::prove",
            "m2::finish",
            "m2::prove",
        ]
    );
}
