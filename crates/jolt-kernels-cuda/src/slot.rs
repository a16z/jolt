use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use jolt_cuda::CudaError;
use jolt_kernels::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};
use tracing::{field, Span};

use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::{CudaConfig, Policy, Scalar};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) enum Decline {
    BelowMinimumSize,
    Capacity { needed: u64, free: u64 },
    UnsupportedShape(&'static str),
}

impl Decline {
    fn reason(self) -> &'static str {
        match self {
            Self::BelowMinimumSize => "below the device kernel's minimum cycles per worker",
            Self::Capacity { .. } => "insufficient free device memory",
            Self::UnsupportedShape(reason) => reason,
        }
    }
}

pub(crate) fn round_error(error: CudaError) -> SumcheckKernelError<Scalar> {
    SumcheckKernelError::ComputeBackend {
        backend: "cuda",
        message: error.to_string(),
    }
}

pub(crate) fn device_error(error: CudaError) -> KernelError<Scalar> {
    KernelError::Device {
        source: Box::new(error),
    }
}

pub(crate) enum TracePlan {
    Admitted(Plan),
    Declined(Fallback),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Fallback {
    workers: usize,
    plan_bytes: Option<u64>,
    decline: Decline,
}

impl Fallback {
    pub fn record(&self) {
        let span = Span::current();
        let _ = span.record("gang_size", self.workers);
        if let Some(bytes) = self.plan_bytes {
            let _ = span.record("plan_bytes", bytes);
        }
        let _ = span.record("declined", field::debug(self.decline));
    }
}

pub(crate) struct PlanContext<'a> {
    pub workers: usize,
    pub rows: RandomAccessRows,
    pub ram_counts: Option<&'a [usize]>,
    pub lookup: bool,
    pub hot: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TraceUse {
    Rows,
    AddressOnly,
}

pub(crate) struct Plan {
    pub trace: TraceUse,
    pub rows: RandomAccessRows,
    pub shards: Vec<Shard>,
}

impl Plan {
    pub fn bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(|shard| shard.bytes)
            .fold(0u64, u64::saturating_add)
    }
}

pub(crate) struct Shard {
    pub range: Range<usize>,
    bytes: u64,
}

impl PlanContext<'_> {
    pub fn trace(self, scratch_bytes: usize) -> Result<Plan, Decline> {
        self.trace_with(|_| scratch_bytes)
    }

    pub(crate) fn trace_with(
        self,
        scratch_bytes: impl Fn(usize) -> usize,
    ) -> Result<Plan, Decline> {
        self.plan(TraceUse::Rows, scratch_bytes)
    }

    pub(crate) fn plan(
        self,
        trace: TraceUse,
        scratch_bytes: impl Fn(usize) -> usize,
    ) -> Result<Plan, Decline> {
        let shard = self.rows.cycles() / self.workers;
        let physical = self.rows.physical_cycles();
        let mut shards = Vec::with_capacity(self.workers);
        for i in 0..self.workers {
            let range = (i * shard).min(physical)..((i + 1) * shard).min(physical);
            let count = if self.ram_counts.is_some() || trace == TraceUse::AddressOnly {
                0
            } else {
                range.len()
            };
            if count > u32::MAX as usize {
                return Err(Decline::UnsupportedShape(
                    "trace shard exceeds u32 tail IDs",
                ));
            }
            // Until upload, assume every physical row needs a distinct tail.
            let bytes = DeviceRows::bytes(count, count)
                .checked_add(scratch_bytes(i))
                .ok_or(Decline::UnsupportedShape("per-worker allocation overflow"))?
                as u64;
            shards.push(Shard { range, bytes });
        }
        Ok(Plan {
            trace,
            rows: self.rows,
            shards,
        })
    }
}

impl CudaConfig {
    pub(crate) fn admit_trace(
        &self,
        runtime: &Runtime,
        session: &ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        plan: impl FnOnce(PlanContext) -> Result<Plan, Decline>,
    ) -> Result<TracePlan, KernelError<Scalar>> {
        let workers = self.devices.len();
        let plan = witness
            .random_access()
            .ok_or(Decline::UnsupportedShape("no shared trace rows"))
            .and_then(|rows| {
                let trace = session.state::<Arc<ResidentTrace>>();
                plan(PlanContext {
                    workers,
                    rows,
                    ram_counts: trace.and_then(|trace| trace.ram_counts()),
                    lookup: trace.is_some_and(|trace| trace.lookup.get().is_some()),
                    hot: trace.is_some_and(|trace| trace.hot.get().is_some()),
                })
            });
        let decision = match plan {
            Ok(plan) => {
                let free = runtime.allocation_capacity().map_err(device_error)?;
                match self.admit(plan.shards.iter().map(|shard| shard.bytes), &free) {
                    Ok(()) => TracePlan::Admitted(plan),
                    Err(decline) => TracePlan::Declined(Fallback {
                        workers,
                        plan_bytes: Some(plan.bytes()),
                        decline,
                    }),
                }
            }
            Err(decline) => {
                runtime.check_active().map_err(device_error)?;
                TracePlan::Declined(Fallback {
                    workers,
                    plan_bytes: None,
                    decline,
                })
            }
        };
        match &decision {
            TracePlan::Admitted(plan) => {
                let span = Span::current();
                let _ = span.record("gang_size", workers);
                let _ = span.record("plan_bytes", plan.bytes());
            }
            TracePlan::Declined(fallback) => {
                fallback.record();
                if self.policy == Policy::Strict {
                    return Err(KernelError::Unsupported {
                        reason: fallback.decline.reason(),
                    });
                }
            }
        }
        Ok(decision)
    }

    fn admit(&self, bytes: impl IntoIterator<Item = u64>, free: &[u64]) -> Result<(), Decline> {
        let mut cards = BTreeMap::new();
        for ((&device, demand), &available) in self.devices.iter().zip(bytes).zip(free) {
            let (needed, budget) = cards.entry(device).or_insert((0u64, available));
            *needed = needed
                .checked_add(demand)
                .ok_or(Decline::UnsupportedShape("device allocation overflow"))?;
            *budget = (*budget).min(available);
        }
        for (needed, available) in cards.into_values() {
            let free = available.saturating_sub(self.reserve_bytes);
            if needed > free {
                return Err(Decline::Capacity { needed, free });
            }
        }
        Ok(())
    }
}

pub(crate) type Kernel<R> =
    Result<Box<dyn SumcheckKernel<Scalar, Relation = R>>, KernelError<Scalar>>;

pub(crate) trait DeviceKernel<R: ConcreteSumcheck<Scalar>> {
    fn preflight(
        &self,
        _witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Ok(None)
    }

    fn plan(&self, cx: PlanContext, inputs: &ProverInputs<'_, Scalar, R>) -> Result<Plan, Decline>;
    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, R>,
    ) -> Kernel<R>;
}

pub(crate) struct DeviceSlot<K, R: ConcreteSumcheck<Scalar>> {
    pub device: K,
    pub fallback: Box<dyn PrepareKernel<Scalar, R>>,
    pub config: CudaConfig,
    pub runtime: Arc<Runtime>,
}

impl<K: DeviceKernel<R>, R: ConcreteSumcheck<Scalar>> PrepareKernel<Scalar, R>
    for DeviceSlot<K, R>
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, R>,
    ) -> Kernel<R> {
        let decline = self.device.preflight(witness)?;
        match self
            .config
            .admit_trace(&self.runtime, session, witness, |cx| {
                if let Some(decline) = decline {
                    return Err(decline);
                }
                self.device.plan(cx, &inputs)
            })? {
            TracePlan::Admitted(plan) => {
                self.device
                    .prepare(&self.runtime, plan, session, witness, inputs)
            }
            TracePlan::Declined(_) => self.fallback.prepare(session, witness, inputs),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_and_combined_demand_are_per_physical_device() {
        let mut config = CudaConfig {
            devices: vec![0, 0],
            reserve_bytes: 2,
            ..Default::default()
        };
        assert_eq!(
            config.admit([5, 5], &[11, 10]),
            Err(Decline::Capacity {
                needed: 10,
                free: 8
            })
        );
        assert_eq!(config.admit([3, 5], &[10, 10]), Ok(()));
        config.devices = vec![0, 1];
        assert_eq!(config.admit([5, 5], &[10, 10]), Ok(()));
    }
}
