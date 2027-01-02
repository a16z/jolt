use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock};

use super::commit::MetalNttCommit;
use crate::trace_onehot::ntt_commit::MatrixLimbs;

struct Prepared {
    generation: u64,
    ring_d: usize,
    ring_count: usize,
    host: OnceLock<Arc<dyn Any + Send + Sync>>,
    device: Option<Arc<MetalNttCommit>>,
}

static PREPARED: Mutex<Option<Arc<Prepared>>> = Mutex::new(None);

fn lookup<const D: usize>(ring_count: usize, generation: Option<u64>) -> Option<Arc<Prepared>> {
    let req = generation?;
    let entry = Arc::clone(PREPARED.lock().ok()?.as_ref()?);
    (entry.generation == req && entry.ring_d == D && ring_count <= entry.ring_count)
        .then_some(entry)
}

pub(in crate::trace_onehot) fn covers_for_generation<const D: usize>(
    ring_count: usize,
    generation: Option<u64>,
) -> bool {
    lookup::<D>(ring_count, generation).is_some_and(|entry| entry.device.is_some())
}

pub(in crate::trace_onehot) fn store<const D: usize>(
    ring_count: usize,
    device: Option<MetalNttCommit>,
    generation: Option<u64>,
) {
    let Some(generation) = generation else {
        return;
    };
    if let Ok(mut cache) = PREPARED.lock() {
        *cache = Some(Arc::new(Prepared {
            generation,
            ring_d: D,
            ring_count,
            host: OnceLock::new(),
            device: device.map(Arc::new),
        }));
    }
}

pub(in crate::trace_onehot) fn attach_host_for_generation<const D: usize>(
    ring_count: usize,
    generation: Option<u64>,
    host: Arc<MatrixLimbs<D>>,
) {
    let Some(req) = generation else {
        return;
    };
    let Some(entry) = PREPARED
        .lock()
        .ok()
        .and_then(|p| p.as_ref().map(Arc::clone))
    else {
        return;
    };
    if entry.host.get().is_none()
        && entry.generation == req
        && entry.ring_d == D
        && ring_count >= entry.ring_count
    {
        drop(entry.host.set(host as Arc<dyn Any + Send + Sync>));
    }
}

pub(in crate::trace_onehot) fn lookup_for_generation<const D: usize>(
    ring_count: usize,
    generation: Option<u64>,
) -> (Option<Arc<MatrixLimbs<D>>>, Option<Arc<MetalNttCommit>>) {
    lookup::<D>(ring_count, generation).map_or((None, None), |prepared| {
        let host = prepared
            .host
            .get()
            .cloned()
            .and_then(|host| host.downcast().ok());
        (host, prepared.device.clone())
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "unit tests")]
mod tests {
    use std::sync::{Arc, Mutex, PoisonError};

    use akita_algebra::CyclotomicRing;
    use jolt_field::Ring;

    use super::{
        attach_host_for_generation, covers_for_generation, lookup_for_generation, store,
        MatrixLimbs, MetalNttCommit, PREPARED,
    };
    use crate::AkitaField;

    const D: usize = 512;
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn generation_cache_enforces_key_and_length_bounds() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        struct Cleanup;
        impl Drop for Cleanup {
            fn drop(&mut self) {
                if let Ok(mut cache) = PREPARED.lock() {
                    *cache = None;
                }
            }
        }
        let _cleanup = Cleanup;
        let row: Vec<CyclotomicRing<AkitaField, D>> = [10u64, 1_000]
            .into_iter()
            .map(|seed| CyclotomicRing {
                coeffs: std::array::from_fn(|i| AkitaField::from_u64(seed + i as u64 + 1)),
            })
            .collect();
        let host: Arc<MatrixLimbs<D>> = Arc::new(std::array::from_fn(|_| Vec::new()));
        store::<D>(
            row.len(),
            Some(MetalNttCommit::prepare(&row).unwrap()),
            Some(91),
        );
        assert!(covers_for_generation::<D>(2, Some(91)) && covers_for_generation::<D>(1, Some(91)));
        assert!(
            !covers_for_generation::<D>(3, Some(91))
                && !covers_for_generation::<D>(2, Some(92))
                && !covers_for_generation::<D>(2, None)
        );
        attach_host_for_generation::<D>(1, Some(91), Arc::clone(&host));
        attach_host_for_generation::<D>(2, Some(92), Arc::clone(&host));
        attach_host_for_generation::<D>(2, None, Arc::clone(&host));
        assert!(lookup_for_generation::<D>(2, Some(91)).0.is_none());
        attach_host_for_generation::<D>(2, Some(91), host);
        let (h, d) = lookup_for_generation::<D>(2, Some(91));
        assert!(h.is_some() && d.is_some());
    }
}
