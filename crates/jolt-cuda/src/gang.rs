use std::any::Any;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{Builder, JoinHandle};

use crate::context::{Context, ContextOptions};
use crate::device::Device;
use crate::error::{CudaError, DriverStatus, Violation, WorkerFailure};

/// A worker's position in the gang and its CUDA device. Only the position
/// has to be unique.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerId {
    pub index: usize,
    pub ordinal: u32,
}

/// Created, used and dropped on one worker thread. The CUDA resource is a
/// distinct non-primary [`Context`] even when ordinals repeat.
pub trait WorkerResource: Sized + 'static {
    type Options: Clone + Send + 'static;

    fn open(ordinal: u32, options: Self::Options) -> Result<Self, CudaError>;
}

impl WorkerResource for Context {
    type Options = ContextOptions;

    fn open(ordinal: u32, options: ContextOptions) -> Result<Self, CudaError> {
        Self::new(&Device::open(ordinal)?, &options)
    }
}

/// Builds one instance of a service on each worker, with access to the
/// same resource that will serve its requests.
pub trait ServiceFactory<R: WorkerResource = Context>: Send + Sync + 'static {
    type Service: GangService<R>;

    fn create(&self, worker: WorkerId, resource: &R) -> Result<Self::Service, CudaError>;
}

/// Persistent worker-local state. Only the request and reply cross threads.
/// A reply signals completion of the handler, so a service that needs to
/// observe queued device work must wait for it before replying. A service is
/// dropped on its worker while the caller waits in a failing call or in the
/// gang's drop, so its destructor must not wait for anything the caller
/// holds, such as a reply from an earlier wave.
pub trait GangService<R: WorkerResource = Context>: 'static {
    type Request: Send + 'static;
    type Reply: Send + 'static;

    fn handle(&mut self, resource: &R, request: Self::Request) -> Result<Self::Reply, CudaError>;
}

/// A service installed by [`DeviceGang::install`]. Only the issuing gang
/// accepts it, even if another gang has installed the same type of service.
pub struct ServiceHandle<S> {
    key: Arc<()>,
    service: PhantomData<fn(S) -> S>,
}

/// One persistent host thread per worker. An installation or request wave
/// exclusively borrows the gang until all workers have replied. When a
/// worker fails, that call drops the replies it gathered and then joins
/// every thread before it returns, and the gang refuses further work.
/// Dropping the gang joins its threads too.
pub struct DeviceGang<R: WorkerResource = Context> {
    workers: Result<Workers<R>, Retired>,
    /// Key `i` belongs to the service at index `i` of every worker's
    /// `WorkerState::services`. `install` keeps them in step: it adds the
    /// key only after every worker has pushed its instance, and any failure
    /// retires the gang.
    services: Vec<Arc<()>>,
}

struct Retired(Option<DriverStatus>);

impl Retired {
    fn error(&self) -> CudaError {
        match self.0 {
            Some(status) => CudaError::Driver {
                operation: "earlier CUDA wave",
                status,
            },
            None => CudaError::GangRetired,
        }
    }
}

struct WorkerState<R> {
    id: WorkerId,
    services: Vec<Box<dyn Any>>,
    resource: R,
}

type Job<R> = Box<dyn FnOnce(&mut WorkerState<R>) + Send>;

struct WorkerThread<R> {
    id: WorkerId,
    jobs: Sender<Job<R>>,
    thread: JoinHandle<()>,
}

impl<R: WorkerResource> WorkerThread<R> {
    fn spawn(id: WorkerId, options: R::Options, workers: &mut Vec<Self>) -> Pending<()> {
        let (jobs, incoming) = mpsc::channel::<Job<R>>();
        let (ready, reply) = mpsc::channel();
        let failed = ready.clone();
        // Linux keeps 15 bytes of a thread name, and this one ends in the
        // index that tells the workers apart.
        let thread = Builder::new()
            .name(format!("cuda-gang-{}", id.index))
            .spawn(move || {
                let resource = match R::open(id.ordinal, options) {
                    Ok(resource) => resource,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let mut state = WorkerState {
                    id,
                    services: Vec::new(),
                    resource,
                };
                let _ = ready.send(Ok(()));
                drop(ready);
                for job in incoming {
                    job(&mut state);
                }
            });
        match thread {
            Ok(thread) => workers.push(Self { id, jobs, thread }),
            Err(source) => {
                let _ = failed.send(Err(CudaError::WorkerSpawn { source }));
            }
        }
        Pending { id, reply }
    }

    fn submit<T: Send + 'static>(
        &self,
        run: impl FnOnce(&mut WorkerState<R>) -> Result<T, CudaError> + Send + 'static,
    ) -> Pending<T> {
        let (send, reply) = mpsc::channel();
        let _ = self.jobs.send(Box::new(move |state| {
            // Catching the panic defers dropping the state until the gang
            // retires: a service destructor that panics during unwinding aborts
            // the process. A failed wave retires the gang before any state can
            // be reused.
            let outcome = catch_unwind(AssertUnwindSafe(|| run(state)))
                .unwrap_or(Err(CudaError::WorkerStopped));
            let _ = send.send(outcome);
        }));
        Pending { id: self.id, reply }
    }
}

/// Dropping the workers joins every thread, after closing every job queue:
/// a worker runs until its queue closes.
struct Workers<R>(Vec<WorkerThread<R>>);

impl<R> Drop for Workers<R> {
    fn drop(&mut self) {
        let threads: Vec<_> = self.0.drain(..).map(|worker| worker.thread).collect();
        for thread in threads {
            if thread.join().is_err() {
                tracing::error!("CUDA gang worker panicked");
            }
        }
    }
}

struct Pending<T> {
    id: WorkerId,
    reply: Receiver<Result<T, CudaError>>,
}

impl<R: WorkerResource> DeviceGang<R> {
    /// Opens 1, 2, 4 or 8 workers, one per ordinal: a worker's index is its
    /// ordinal's position in the list. The workers open concurrently, and
    /// failure to open one tears down all that started successfully.
    pub fn new(ordinals: &[u32], options: &R::Options) -> Result<Self, CudaError> {
        Self::validate_size(ordinals.len())?;
        let mut workers = Workers(Vec::with_capacity(ordinals.len()));
        let pending = ordinals
            .iter()
            .enumerate()
            .map(|(index, &ordinal)| {
                let id = WorkerId { index, ordinal };
                WorkerThread::spawn(id, options.clone(), &mut workers.0)
            })
            .collect();
        let mut gang = Self {
            workers: Ok(workers),
            services: Vec::new(),
        };
        let _ = gang.finish(pending)?;
        Ok(gang)
    }

    pub fn validate_size(workers: usize) -> Result<(), CudaError> {
        if matches!(workers, 1 | 2 | 4 | 8) {
            Ok(())
        } else {
            Err(CudaError::Contract {
                operation: "DeviceGang::new",
                violation: Violation::GangSize { workers },
            })
        }
    }

    /// Reject a new proof even when its first operation would decline
    /// without dispatching work.
    pub fn check_active(&self) -> Result<(), CudaError> {
        self.workers.as_ref().map(|_| ()).map_err(Retired::error)
    }

    /// Installs a new service on every worker. Multiple instances of the
    /// same service type are independent.
    pub fn install<F: ServiceFactory<R>>(
        &mut self,
        factory: F,
    ) -> Result<ServiceHandle<F::Service>, CudaError> {
        let workers = self.workers.as_ref().map_err(Retired::error)?;
        let factory = Arc::new(factory);
        let pending = workers
            .0
            .iter()
            .map(|worker| {
                let factory = Arc::clone(&factory);
                worker.submit(move |state| {
                    let service = factory.create(state.id, &state.resource)?;
                    state.services.push(Box::new(service));
                    Ok(())
                })
            })
            .collect();
        let _ = self.finish(pending)?;
        let key = Arc::new(());
        self.services.push(Arc::clone(&key));
        Ok(ServiceHandle {
            key,
            service: PhantomData,
        })
    }

    /// Dispatches one request per worker and returns replies in worker
    /// order. A wrong request count or foreign handle fails before dispatch
    /// and leaves the gang usable.
    pub fn wave<S: GangService<R>>(
        &mut self,
        service: &ServiceHandle<S>,
        requests: Vec<S::Request>,
    ) -> Result<Vec<S::Reply>, CudaError> {
        let workers = self.workers.as_ref().map_err(Retired::error)?;
        let invalid_service = || CudaError::Contract {
            operation: "DeviceGang::wave",
            violation: Violation::UnknownService,
        };
        let slot = self
            .services
            .iter()
            .position(|key| Arc::ptr_eq(key, &service.key))
            .ok_or_else(invalid_service)?;
        if requests.len() != workers.0.len() {
            return Err(CudaError::Contract {
                operation: "DeviceGang::wave",
                violation: Violation::WaveSize {
                    requests: requests.len(),
                    workers: workers.0.len(),
                },
            });
        }
        let pending = workers
            .0
            .iter()
            .zip(requests)
            .map(|(worker, request)| {
                worker.submit(move |state| {
                    let service = state
                        .services
                        .get_mut(slot)
                        .and_then(|entry| entry.downcast_mut::<S>())
                        .ok_or_else(invalid_service)?;
                    service.handle(&state.resource, request)
                })
            })
            .collect();
        self.finish(pending)
    }

    fn finish<T>(&mut self, pending: Vec<Pending<T>>) -> Result<Vec<T>, CudaError> {
        let mut replies = Vec::with_capacity(pending.len());
        let mut failures = Vec::new();
        for Pending { id, reply } in pending {
            match reply.recv().unwrap_or(Err(CudaError::WorkerStopped)) {
                Ok(value) => replies.push(value),
                Err(source) => failures.push(WorkerFailure { worker: id, source }),
            }
        }
        failures.sort_by_key(|failure| (Reverse(failure.source.class()), failure.worker.index));
        let mut failures = failures.into_iter();
        let Some(primary) = failures.next() else {
            return Ok(replies);
        };
        // Take the workers before the gathered replies drop, so a reply whose
        // destructor panics cannot leave the gang usable. Join only after
        // they drop: a service's destructor may wait for them, and nothing
        // else can drop them.
        let error = CudaError::Wave {
            primary: Box::new(primary),
            others: failures.collect(),
        };
        let retired = std::mem::replace(&mut self.workers, Err(Retired(error.sticky_status())));
        drop(replies);
        drop(retired);
        Err(error)
    }
}
