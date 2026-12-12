#![expect(clippy::unwrap_used, reason = "unexpected worker errors fail the test")]

use std::sync::mpsc;
use std::thread::{self, ThreadId};
use std::time::Duration;

use jolt_cuda::{
    CudaError, DeviceGang, DriverStatus, ErrorClass, GangService, ServiceFactory, Violation,
    WorkerId, WorkerResource,
};

struct Host {
    ordinal: u32,
    thread: ThreadId,
}

impl WorkerResource for Host {
    type Options = ();

    fn open(ordinal: u32, (): ()) -> Result<Self, CudaError> {
        if ordinal >= 4 {
            return Err(CudaError::NoDevice { ordinal, count: 4 });
        }
        Ok(Self {
            ordinal,
            thread: thread::current().id(),
        })
    }
}

struct Counter(u32);

impl ServiceFactory<Host> for Counter {
    type Service = Self;

    fn create(&self, worker: WorkerId, host: &Host) -> Result<Self, CudaError> {
        assert_eq!(host.thread, thread::current().id());
        assert_eq!(host.ordinal, worker.ordinal);
        Ok(Self(self.0))
    }
}

impl GangService<Host> for Counter {
    type Request = Box<dyn FnOnce() -> Result<u32, CudaError> + Send>;
    type Reply = (u32, u32);

    fn handle(&mut self, host: &Host, request: Self::Request) -> Result<Self::Reply, CudaError> {
        assert_eq!(host.thread, thread::current().id());
        self.0 += request()?;
        Ok((host.ordinal, self.0))
    }
}

#[test]
fn waves_dispatch_concurrently_and_preserve_worker_and_service_order() {
    let mut gang = DeviceGang::<Host>::new(&[3, 1], &()).unwrap();
    let first = gang.install(Counter(0)).unwrap();
    let second = gang.install(Counter(20)).unwrap();
    let (send, wait) = mpsc::channel();
    let replies = gang
        .wave(
            &first,
            vec![
                Box::new(move || {
                    wait.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(7)
                }),
                Box::new(move || {
                    send.send(()).unwrap();
                    Ok(4)
                }),
            ],
        )
        .unwrap();
    assert_eq!(replies, [(3, 7), (1, 4)]);
    assert_eq!(
        gang.wave(&second, vec![Box::new(|| Ok(1)), Box::new(|| Ok(2))])
            .unwrap(),
        [(3, 21), (1, 22)]
    );
    assert_eq!(
        gang.wave(&first, vec![Box::new(|| Ok(3)), Box::new(|| Ok(1))])
            .unwrap(),
        [(3, 10), (1, 5)]
    );
}

#[test]
fn invalid_waves_do_not_dispatch_or_retire() {
    let mut gang = DeviceGang::<Host>::new(&[0], &()).unwrap();
    let service = gang.install(Counter(0)).unwrap();
    let foreign = DeviceGang::<Host>::new(&[0], &())
        .unwrap()
        .install(Counter(0))
        .unwrap();
    assert!(matches!(
        gang.wave(&foreign, vec![Box::new(|| Ok(1))]),
        Err(CudaError::Contract {
            violation: Violation::UnknownService,
            ..
        })
    ));
    assert!(matches!(
        gang.wave(&service, vec![Box::new(|| Ok(1)), Box::new(|| Ok(1))]),
        Err(CudaError::Contract {
            violation: Violation::WaveSize { .. },
            ..
        })
    ));
    assert_eq!(
        gang.wave(&service, vec![Box::new(|| Ok(0))]).unwrap(),
        [(0, 0)]
    );
}

#[test]
fn startup_refuses_bad_width_and_reports_every_failed_ordinal() {
    for width in [0, 3, 16] {
        assert!(matches!(
            DeviceGang::<Host>::new(&vec![0; width], &()),
            Err(CudaError::Contract {
                violation: Violation::GangSize { .. },
                ..
            })
        ));
    }
    assert!(matches!(DeviceGang::<Host>::new(&[0, 5, 4, 1], &()),
        Err(CudaError::Wave { primary, others })
        if primary.worker == WorkerId { index: 1, ordinal: 5 }
            && matches!(others.as_slice(), [other] if other.worker.ordinal == 4)));
}

#[test]
fn partial_installation_retires_existing_services() {
    struct Partial;

    impl ServiceFactory<Host> for Partial {
        type Service = Counter;

        fn create(&self, worker: WorkerId, _: &Host) -> Result<Counter, CudaError> {
            if worker.index == 0 {
                Ok(Counter(0))
            } else {
                Err(CudaError::StagingAbandoned)
            }
        }
    }

    let mut gang = DeviceGang::<Host>::new(&[0, 0], &()).unwrap();
    let existing = gang.install(Counter(0)).unwrap();
    assert!(
        matches!(gang.install(Partial), Err(CudaError::Wave { primary, .. }) if primary.worker.index == 1)
    );
    assert!(matches!(
        gang.wave(&existing, vec![]),
        Err(CudaError::GangRetired)
    ));
}

#[test]
#[expect(clippy::panic, reason = "inject a worker panic during a wave")]
fn a_panic_drains_every_failure_and_retires_the_gang() {
    let mut gang = DeviceGang::<Host>::new(&[2, 3, 1, 0], &()).unwrap();
    let service = gang.install(Counter(0)).unwrap();
    let error = gang
        .wave(
            &service,
            vec![
                Box::new(|| {
                    Err(CudaError::Init {
                        status: DriverStatus {
                            code: 2,
                            name: None,
                            description: None,
                        },
                    })
                }),
                Box::new(|| panic!("injected service panic")),
                Box::new(|| {
                    Err(CudaError::NoDevice {
                        ordinal: 1,
                        count: 0,
                    })
                }),
                Box::new(|| {
                    Err(CudaError::Init {
                        status: DriverStatus {
                            code: 700,
                            name: None,
                            description: None,
                        },
                    })
                }),
            ],
        )
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::Fault);
    let CudaError::Wave { primary, others } = error else {
        panic!("{error}")
    };
    assert_eq!(
        primary.worker,
        WorkerId {
            index: 1,
            ordinal: 3
        }
    );
    assert!(matches!(primary.source, CudaError::WorkerStopped));
    assert_eq!(others.len(), 3);
    assert!(others.iter().any(|failure| matches!(
        failure.source,
        CudaError::Init {
            status: DriverStatus { code: 700, .. }
        }
    )));
    assert!(matches!(
        gang.wave(&service, vec![]),
        Err(CudaError::GangRetired)
    ));
    assert!(matches!(
        gang.install(Counter(0)),
        Err(CudaError::GangRetired)
    ));
}
