use super::*;
use std::thread::{self, ThreadId};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// Names of the spans entered on the installing thread, in order.
#[derive(Clone)]
struct EnteredSpans {
    thread: ThreadId,
    log: Arc<Mutex<SpanLog>>,
}
#[derive(Default)]
struct SpanLog {
    names: Vec<&'static str>,
    entered: Vec<&'static str>,
}
impl Subscriber for EnteredSpans {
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
        if thread::current().id() == self.thread {
            let mut log = self.log.lock().unwrap();
            let name = log.names[span.into_u64() as usize - 1];
            log.entered.push(name);
        }
    }
    fn exit(&self, _span: &Id) {}
}

#[test]
fn work_items_and_acknowledgements_enter_their_target_labels() {
    type F = Prime64Offset59;
    let spans = EnteredSpans {
        thread: thread::current().id(),
        log: Arc::default(),
    };
    tracing::subscriber::set_global_default(spans.clone()).unwrap();
    let (mut owner, mut kernels) = fixture::<F>();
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
    let proved = prove_batch_with_groups(
        &prelude,
        &mut members,
        &mut [RoundGroup {
            rounds: &mut owner,
            labels: RoundLabels {
                prove: || tracing::info_span!("g::group_round"),
                finish: || tracing::info_span!("g::group_finish"),
            },
        }],
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(F::from_u64(7)),
    )
    .unwrap();
    assert_eq!(proved.member_claims.len(), 3);
    // Groups lead each round. Members acknowledge under their own labels.
    assert_eq!(
        spans.log.lock().unwrap().entered,
        [
            "prove_batch",
            "sumcheck_round",
            "g::group_round",
            "m2::prove",
            "m0::prove",
            "m1::prove",
            "m2::finish",
            "g::group_finish",
            "m0::finish",
            "m1::finish",
        ]
    );
}
