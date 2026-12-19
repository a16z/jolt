#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "unexpected outcomes fail the test, and three tests inject panics"
)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use jolt_cuda::{
    CudaError, DeviceGang, DriverStatus, ErrorClass, GangService, ServiceFactory, Violation,
    WorkerFailure, WorkerId, WorkerResource,
};

struct Host {
    ordinal: u32,
    thread: ThreadId,
}

impl WorkerResource for Host {
    type Options = ();

    fn open(ordinal: u32, (): ()) -> Result<Self, CudaError> {
        assert_ne!(ordinal, u32::MAX, "injected open panic");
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

fn init_failure(code: u32) -> CudaError {
    CudaError::Init {
        status: DriverStatus {
            code,
            name: None,
            description: None,
        },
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
    assert!(matches!(
        gang.wave(&service, vec![]),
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
fn startup_accepts_only_1_2_4_or_8_workers() {
    for width in [1, 2, 4, 8] {
        assert!(
            DeviceGang::<Host>::new(&vec![0; width], &()).is_ok(),
            "{width}"
        );
    }
    for width in [0, 3, 5, 6, 7, 9, 16] {
        assert!(
            matches!(
                DeviceGang::<Host>::new(&vec![0; width], &()),
                Err(CudaError::Contract {
                    violation: Violation::GangSize { .. },
                    ..
                })
            ),
            "{width}"
        );
    }
}

#[test]
fn workers_open_concurrently() {
    struct Meets;

    impl WorkerResource for Meets {
        type Options = Arc<AtomicUsize>;

        fn open(_: u32, opening: Self::Options) -> Result<Self, CudaError> {
            let _ = opening.fetch_add(1, Ordering::Relaxed);
            let deadline = Instant::now() + Duration::from_secs(5);
            while opening.load(Ordering::Relaxed) < 2 {
                assert!(
                    Instant::now() < deadline,
                    "the other worker never began to open"
                );
                thread::yield_now();
            }
            Ok(Self)
        }
    }

    assert!(DeviceGang::<Meets>::new(&[0, 1], &Arc::default()).is_ok());
}

#[test]
fn startup_reports_every_failed_open() {
    let error = DeviceGang::<Host>::new(&[0, 5, 4, 1], &()).err().unwrap();
    assert_eq!(error.class(), ErrorClass::Unavailable);
    let CudaError::Wave { primary, others } = error else {
        panic!("{error}")
    };
    assert_eq!(
        primary.worker,
        WorkerId {
            index: 1,
            ordinal: 5
        }
    );
    assert!(matches!(
        primary.source,
        CudaError::NoDevice { ordinal: 5, .. }
    ));
    assert!(matches!(
        others.as_slice(),
        [WorkerFailure {
            worker: WorkerId {
                index: 2,
                ordinal: 4
            },
            source: CudaError::NoDevice { ordinal: 4, .. },
        }]
    ));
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
                Err(CudaError::InvalidReadback { field: "Fr" })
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
fn a_panic_while_opening_fails_startup() {
    assert!(matches!(
        DeviceGang::<Host>::new(&[0, u32::MAX], &()),
        Err(CudaError::Wave { primary, others })
            if primary.worker.index == 1
                && matches!(primary.source, CudaError::WorkerStopped)
                && others.is_empty()
    ));
}

#[test]
fn a_transient_failure_outranks_an_unavailable_one() {
    let mut gang = DeviceGang::<Host>::new(&[0, 0], &()).unwrap();
    let service = gang.install(Counter(0)).unwrap();
    let error = gang
        .wave(
            &service,
            vec![
                Box::new(|| {
                    Err(CudaError::NoDevice {
                        ordinal: 0,
                        count: 0,
                    })
                }),
                Box::new(|| Err(init_failure(2))),
            ],
        )
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::Transient);
    assert!(matches!(error, CudaError::Wave { primary, .. } if primary.worker.index == 1));
}

#[test]
fn a_failed_wave_returns_after_every_worker_dropped_its_services() {
    struct Held(Arc<()>);

    impl ServiceFactory<Host> for Held {
        type Service = Self;

        fn create(&self, _: WorkerId, _: &Host) -> Result<Self, CudaError> {
            Ok(Self(Arc::clone(&self.0)))
        }
    }

    impl GangService<Host> for Held {
        type Request = bool;
        type Reply = ();

        fn handle(&mut self, _: &Host, fail: bool) -> Result<(), CudaError> {
            if fail {
                Err(CudaError::InvalidReadback { field: "Fr" })
            } else {
                Ok(())
            }
        }
    }

    let token = Arc::new(());
    let mut gang = DeviceGang::<Host>::new(&[0, 1, 2, 3], &()).unwrap();
    let held = gang.install(Held(Arc::clone(&token))).unwrap();
    let installed = Arc::strong_count(&token);
    assert!(gang.wave(&held, vec![false, false, false, true]).is_err());
    assert_eq!(Arc::strong_count(&token) + 4, installed);
}

#[test]
fn a_failed_wave_drops_its_replies_before_any_worker_drops_its_services() {
    struct Lender {
        lent: Arc<()>,
        outstanding: Arc<AtomicUsize>,
    }

    impl Drop for Lender {
        fn drop(&mut self) {
            let replies = Arc::strong_count(&self.lent) - 1;
            let _ = self.outstanding.fetch_add(replies, Ordering::Relaxed);
        }
    }

    impl GangService<Host> for Lender {
        type Request = bool;
        type Reply = Arc<()>;

        fn handle(&mut self, _: &Host, fail: bool) -> Result<Arc<()>, CudaError> {
            if fail {
                Err(CudaError::InvalidReadback { field: "Fr" })
            } else {
                Ok(Arc::clone(&self.lent))
            }
        }
    }

    struct Lenders(Arc<AtomicUsize>);

    impl ServiceFactory<Host> for Lenders {
        type Service = Lender;

        fn create(&self, _: WorkerId, _: &Host) -> Result<Lender, CudaError> {
            Ok(Lender {
                lent: Arc::new(()),
                outstanding: Arc::clone(&self.0),
            })
        }
    }

    let outstanding = Arc::new(AtomicUsize::new(0));
    let mut gang = DeviceGang::<Host>::new(&[0, 0], &()).unwrap();
    let lenders = gang.install(Lenders(Arc::clone(&outstanding))).unwrap();
    assert!(gang.wave(&lenders, vec![false, true]).is_err());
    assert_eq!(outstanding.load(Ordering::Relaxed), 0);
}

#[test]
fn a_reply_whose_destructor_panics_does_not_keep_a_failed_gang_usable() {
    struct Bomb;

    impl Drop for Bomb {
        fn drop(&mut self) {
            panic!("injected reply destructor panic");
        }
    }

    struct Bombs;

    impl ServiceFactory<Host> for Bombs {
        type Service = Self;

        fn create(&self, _: WorkerId, _: &Host) -> Result<Self, CudaError> {
            Ok(Self)
        }
    }

    impl GangService<Host> for Bombs {
        type Request = bool;
        type Reply = Bomb;

        fn handle(&mut self, _: &Host, fail: bool) -> Result<Bomb, CudaError> {
            if fail {
                Err(CudaError::InvalidReadback { field: "Fr" })
            } else {
                Ok(Bomb)
            }
        }
    }

    let mut gang = DeviceGang::<Host>::new(&[0, 0], &()).unwrap();
    let bombs = gang.install(Bombs).unwrap();
    let wave = catch_unwind(AssertUnwindSafe(|| {
        gang.wave(&bombs, vec![false, true]).is_err()
    }));
    assert!(wave.is_err());
    assert!(matches!(
        gang.wave(&bombs, vec![]),
        Err(CudaError::GangRetired)
    ));
}

#[test]
fn a_panic_drains_every_failure_and_retires_the_gang() {
    let mut gang = DeviceGang::<Host>::new(&[2, 3, 1, 0], &()).unwrap();
    let service = gang.install(Counter(0)).unwrap();
    let error = gang
        .wave(
            &service,
            vec![
                Box::new(|| Err(init_failure(2))),
                Box::new(|| panic!("injected service panic")),
                Box::new(|| {
                    Err(CudaError::NoDevice {
                        ordinal: 1,
                        count: 0,
                    })
                }),
                Box::new(|| Err(init_failure(700))),
            ],
        )
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::Fault);
    assert!(error.is_sticky());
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
    assert!(gang.wave(&service, vec![]).unwrap_err().is_sticky());
    assert!(matches!(
        gang.install(Counter(0)),
        Err(CudaError::Driver {
            status: DriverStatus { code: 700, .. },
            ..
        })
    ));
}
