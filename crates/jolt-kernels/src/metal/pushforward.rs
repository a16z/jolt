use std::panic;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, Builder, JoinHandle};

use jolt_akita::AkitaField;
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;

use super::solinas::{
    BlockClaims, BooleanityAddressPushforwardConfig, BooleanityRows, BooleanitySelector,
    MetalError, SolinasMetal,
};
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::optimized::one_hot_histograms::{pushforwards_beside, FamilySelectors, SharedRows};

pub(super) const CHUNK_BITS: usize = 4;
const BINS: usize = 1 << CHUNK_BITS;
const HOST_CLAIM_ROWS: usize = 1 << 16;

type Counts = (usize, usize, usize);

pub(super) fn masses(
    context: &SolinasMetal,
    rows: BooleanityRows,
    host: Option<&ConstantSuffix<InstructionCycleRow>>,
    counts: Counts,
    point: &[AkitaField],
) -> Result<Vec<AkitaField>, MetalError> {
    let shifts = |count: usize| (0..count).rev().map(|c| (c * CHUNK_BITS) as u32);
    let selectors: Vec<_> = shifts(counts.0)
        .map(|shift| BooleanitySelector::Lookup { shift })
        .chain(shifts(counts.1).map(|shift| BooleanitySelector::Bytecode { shift }))
        .chain(shifts(counts.2).map(|shift| BooleanitySelector::Ram { shift }))
        .collect();
    let pushforward = context.prepare_booleanity_address_pushforward(
        rows,
        &selectors,
        CHUNK_BITS,
        point,
        BooleanityAddressPushforwardConfig {
            tile_threads_per_threadgroup: Some(256),
            ..BooleanityAddressPushforwardConfig::default()
        },
    )?;
    let Some(host) = host else {
        pushforward.execute()?;
        return pushforward.read_masses();
    };
    let families = FamilySelectors::new::<AkitaField>(counts, CHUNK_BITS)
        .map_err(|_| MetalError::InvalidBooleanitySelector)?;
    let block_rows = pushforward.e_in_length();
    let shared_blocks = host.prefix_len() / block_rows;
    let claims = BlockClaims::new(shared_blocks);
    let step = (HOST_CLAIM_ROWS / block_rows).max(1);
    let claim = || {
        claims
            .claim_host(step)
            .map(|b| b.start * block_rows..b.end * block_rows)
    };
    let (device, host_masses) = thread::scope(|scope| {
        let host_masses = scope.spawn(|| {
            let _span = tracing::info_span!("MetalPushforward::host_share").entered();
            pushforwards_beside(
                host,
                point,
                &families,
                BINS,
                true,
                Some(SharedRows {
                    rows: shared_blocks * block_rows,
                    claim: &claim,
                }),
            )
        });
        (pushforward.execute_beside(&claims), host_masses.join())
    });
    device?;
    let host_masses = host_masses
        .unwrap_or_else(|payload| panic::resume_unwind(payload))
        .map_err(|_| {
            MetalError::InvalidBooleanityState("the host share of a pushforward failed")
        })?;
    let mut masses = pushforward.read_masses()?;
    for (mass, host_mass) in masses.iter_mut().zip(host_masses.iter().flatten()) {
        *mass += *host_mass;
    }
    Ok(masses)
}

fn is_capacity_refusal(error: &MetalError) -> bool {
    error.is_capacity_error()
        || matches!(error, MetalError::BooleanityAddressThreadgroupMemory { .. })
}

enum EarlyMassesJob {
    Running(JoinHandle<Result<Vec<AkitaField>, MetalError>>),
    SpawnFailed(String),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct EarlyMasses {
    point: Vec<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    counts: Counts,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    running: Mutex<Option<EarlyMassesJob>>,
}

impl EarlyMasses {
    pub(super) fn start(
        context: Arc<SolinasMetal>,
        rows: BooleanityRows,
        host: Option<Arc<ConstantSuffix<InstructionCycleRow>>>,
        counts: Counts,
        point: Vec<AkitaField>,
    ) -> Option<Self> {
        let job_point = point.clone();
        let job = match Builder::new()
            .name("early-pushforward".to_owned())
            .spawn(move || {
                let _span = tracing::info_span!("MetalBooleanity::early_pushforwards").entered();
                masses(&context, rows, host.as_deref(), counts, &job_point)
            }) {
            Ok(handle) => EarlyMassesJob::Running(handle),
            Err(error) => {
                EarlyMassesJob::SpawnFailed(format!("failed to spawn early pushforward: {error}"))
            }
        };
        Some(Self {
            point,
            counts,
            running: Mutex::new(Some(job)),
        })
    }

    pub(super) fn tables(
        &self,
        layout: JoltRaPolynomialLayout,
        point: &[AkitaField],
    ) -> Result<Option<Vec<Vec<AkitaField>>>, String> {
        let (instruction, bytecode, ram) = self.counts;
        if self.point != point
            || layout.instruction() != instruction
            || layout.bytecode() > bytecode
            || layout.ram() > ram
        {
            return Ok(None);
        }
        let Some(job) = self
            .running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        else {
            return Ok(None);
        };
        let masses = match job {
            EarlyMassesJob::SpawnFailed(message) => return Err(message),
            EarlyMassesJob::Running(handle) => match handle.join() {
                Ok(Ok(masses)) => masses,
                Ok(Err(error)) if is_capacity_refusal(&error) => return Ok(None),
                Ok(Err(error)) => return Err(error.to_string()),
                Err(payload) => panic::resume_unwind(payload),
            },
        };
        let family = |start: usize, computed: usize, wanted: usize| {
            (start + computed - wanted..start + computed).map(|chunk| {
                masses
                    .get(chunk * BINS..(chunk + 1) * BINS)
                    .map(<[_]>::to_vec)
            })
        };
        Ok(family(0, instruction, layout.instruction())
            .chain(family(instruction, bytecode, layout.bytecode()))
            .chain(family(instruction + bytecode, ram, layout.ram()))
            .collect())
    }
}

impl Drop for EarlyMasses {
    fn drop(&mut self) {
        if let Some(EarlyMassesJob::Running(handle)) = self
            .running
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            if let Err(payload) = handle.join() {
                if !thread::panicking() {
                    panic::resume_unwind(payload);
                }
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests exercise panic propagation and unwrap valid fixtures"
)]
mod tests {
    use std::panic::AssertUnwindSafe;
    use std::sync::atomic::{AtomicBool, Ordering};

    use jolt_field::Ring;

    use super::*;

    fn early_with_job(job: EarlyMassesJob) -> EarlyMasses {
        EarlyMasses {
            point: vec![AkitaField::from_u64(7)],
            counts: (1, 1, 1),
            running: Mutex::new(Some(job)),
        }
    }

    #[test]
    fn early_masses_tables_discriminates_capacity_from_non_capacity_errors() {
        let layout = JoltRaPolynomialLayout::new(1, 1, 1).unwrap();
        let point = [AkitaField::from_u64(7)];

        let err = early_with_job(EarlyMassesJob::SpawnFailed("injected spawn".to_owned()))
            .tables(layout, &point)
            .unwrap_err();
        assert!(err.contains("injected spawn"));

        for cap in [
            MetalError::WorkingSetTooLarge {
                current: 1,
                additional: 1,
                maximum: 1,
            },
            MetalError::BooleanityAddressThreadgroupMemory {
                requested: 65_536,
                maximum: 32_768,
            },
        ] {
            let early = early_with_job(EarlyMassesJob::Running(thread::spawn(move || Err(cap))));
            assert_eq!(early.tables(layout, &point).unwrap(), None);
        }
        for fatal in [
            MetalError::InvalidBooleanityState("injected state error"),
            MetalError::NotExecuted,
        ] {
            let early = early_with_job(EarlyMassesJob::Running(thread::spawn(move || Err(fatal))));
            assert!(early.tables(layout, &point).is_err());
        }
    }

    #[test]
    fn early_masses_propagates_panics_and_drop_is_unwind_safe() {
        let layout = JoltRaPolynomialLayout::new(1, 1, 1).unwrap();
        let point = [AkitaField::from_u64(7)];

        let tables_panic =
            early_with_job(EarlyMassesJob::Running(thread::spawn(|| panic!("tables"))));
        assert!(
            panic::catch_unwind(AssertUnwindSafe(|| tables_panic.tables(layout, &point))).is_err()
        );

        let normal_drop = early_with_job(EarlyMassesJob::Running(thread::spawn(|| panic!("drop"))));
        assert!(panic::catch_unwind(AssertUnwindSafe(|| drop(normal_drop))).is_err());

        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = early_with_job(EarlyMassesJob::Running(thread::spawn(move || {
                flag.store(true, Ordering::Release);
                panic!("worker");
            })));
            panic!("outer");
        }));
        assert!(caught.is_err() && ran.load(Ordering::Acquire));
    }
}
