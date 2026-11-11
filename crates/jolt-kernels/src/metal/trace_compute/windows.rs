//! Ordered commitment windows with at most one producer-owned window ahead.

use std::sync::mpsc::sync_channel;
use std::thread::Builder;

use akita_error::AkitaError;

use super::compute_error;

pub(super) struct WindowStream<I> {
    windows: I,
}

impl<I, T> WindowStream<I>
where
    I: Iterator<Item = Result<T, AkitaError>> + Send,
    T: Send,
{
    pub(super) fn new(windows: I) -> Self {
        Self { windows }
    }

    /// The consumer finishes using a window before receiving the next one.
    /// A rendezvous channel bounds extra live source storage to one window.
    /// Every exit drops the receiver before joining, including consumer errors,
    /// so a producer blocked on delivery can always release its source and exit.
    pub(super) fn visit(
        self,
        pipelined: bool,
        mut consume: impl FnMut(T) -> Result<bool, AkitaError>,
    ) -> Result<bool, AkitaError> {
        // A source producer may use Rayon. Do not block the only worker of
        // the pool that its parallel source work would need to enter.
        #[cfg(feature = "parallel")]
        let pipelined = pipelined
            && (rayon::current_thread_index().is_none() || rayon::current_num_threads() > 1);
        let _pipeline = tracing::info_span!("metal_trace_commit_windows", pipelined).entered();
        if !pipelined {
            for window in self.windows {
                if !consume(window?)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let parent = tracing::Span::current();
        std::thread::scope(|scope| {
            let (sender, receiver) = sync_channel(0);
            let worker = Builder::new()
                .name("jolt-commit-windows".into())
                .spawn_scoped(scope, move || {
                    parent.in_scope(|| {
                        for window in self.windows {
                            if sender.send(window?).is_err() {
                                break;
                            }
                        }
                        Ok::<_, AkitaError>(())
                    })
                })
                .map_err(|error| {
                    compute_error(format!("source producer could not start: {error}"))
                })?;
            let result = (|| {
                for window in &receiver {
                    if !consume(window)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            })();
            drop(receiver);
            let joined = worker
                .join()
                .map_err(|_| compute_error("source producer panicked"))
                .and_then(|result| result);
            let completed = result?;
            joined?;
            Ok(completed)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use super::*;

    struct Dropped(Arc<AtomicBool>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn windows_preserve_order_and_join_on_failures() {
        for pipelined in [false, true] {
            for failure in 0..4 {
                let dropped = Arc::new(AtomicBool::new(false));
                let guard = Dropped(Arc::clone(&dropped));
                let windows = (0..16).map(move |index| {
                    let _ = &guard;
                    if failure == 1 && index == 7 {
                        Err(compute_error("producer failure"))
                    } else {
                        Ok(index)
                    }
                });
                let mut seen = Vec::new();
                let result = WindowStream::new(windows).visit(pipelined, |index| {
                    seen.push(index);
                    if failure == 2 && index == 3 {
                        return Err(compute_error("consumer failure"));
                    }
                    Ok(failure != 3 || index != 3)
                });
                assert!(
                    dropped.load(Ordering::SeqCst),
                    "producer still owns its iterator"
                );
                let count = match failure {
                    0 => 16,
                    1 => 7,
                    _ => 4,
                };
                assert_eq!(seen, (0..count).collect::<Vec<_>>());
                match failure {
                    0 => assert!(matches!(result, Ok(true))),
                    3 => assert!(matches!(result, Ok(false))),
                    _ => assert!(result.is_err()),
                }
            }
        }
    }
    #[cfg(feature = "parallel")]
    #[test]
    fn single_rayon_worker_can_prepare_parallel_windows() -> Result<(), AkitaError> {
        use rayon::prelude::*;
        use rayon::ThreadPoolBuilder;

        let pool = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(compute_error)?;
        let mut seen = Vec::new();
        let completed = pool.install(|| {
            let windows = (0..4).map(|index| {
                Ok((0..16)
                    .into_par_iter()
                    .map(|value| value + index)
                    .sum::<usize>())
            });
            WindowStream::new(windows).visit(true, |value| {
                seen.push(value);
                Ok(true)
            })
        })?;
        assert!(completed);
        assert_eq!(seen, [120, 136, 152, 168]);
        Ok(())
    }
}
