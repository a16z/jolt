use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use jolt_cuda::CudaError;
use jolt_kernels::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};
use tracing::{field, Span};

use crate::resident::{ResidentTrace, Runtime};
use crate::{CudaConfig, Policy, Scalar};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

pub(crate) struct PlanContext {
    pub workers: usize,
    pub rows: RandomAccessRows,
    pub resident: bool,
}

pub(crate) struct Plan {
    pub rows: RandomAccessRows,
    pub shards: Vec<Shard>,
}

pub(crate) struct Shard {
    pub range: Range<usize>,
    bytes: u64,
}

impl PlanContext {
    pub fn trace(self, scratch_bytes: usize) -> Result<Plan, Decline> {
        let shard = self.rows.cycles() / self.workers;
        let physical = self.rows.physical_cycles();
        let mut shards = Vec::with_capacity(self.workers);
        for i in 0..self.workers {
            let range = (i * shard).min(physical)..((i + 1) * shard).min(physical);
            let count = if self.resident { 0 } else { range.len() };
            let bytes = count
                .checked_mul(size_of::<JoltTraceRow>())
                .and_then(|n| n.checked_add(scratch_bytes))
                .ok_or(Decline::UnsupportedShape("per-worker allocation overflow"))?
                as u64;
            shards.push(Shard { range, bytes });
        }
        Ok(Plan {
            rows: self.rows,
            shards,
        })
    }
}

impl CudaConfig {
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
    fn plan(&self, cx: PlanContext, inputs: &ProverInputs<'_, Scalar, R>) -> Result<Plan, Decline>;
    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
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
        let workers = self.config.devices.len();
        let span = Span::current();
        let _ = span.record("gang_size", workers);
        let plan = witness
            .random_access()
            .ok_or(Decline::UnsupportedShape("no shared trace rows"))
            .and_then(|rows| {
                self.device.plan(
                    PlanContext {
                        workers,
                        rows,
                        resident: session.state::<Arc<ResidentTrace>>().is_some(),
                    },
                    &inputs,
                )
            });
        let decision = match plan {
            Ok(plan) => {
                let _ = span.record(
                    "plan_bytes",
                    plan.shards
                        .iter()
                        .map(|shard| shard.bytes)
                        .fold(0u64, u64::saturating_add),
                );
                let free = self.runtime.free_memory().map_err(device_error)?;
                self.config
                    .admit(plan.shards.iter().map(|shard| shard.bytes), &free)
                    .map(|()| plan)
            }
            Err(decline) => {
                self.runtime.check_active().map_err(device_error)?;
                Err(decline)
            }
        };
        match decision {
            Ok(plan) => self.device.prepare(&self.runtime, plan, session, inputs),
            Err(decline) => {
                let _ = span.record("declined", field::debug(decline));
                match self.config.policy {
                    Policy::Strict => Err(KernelError::Unsupported {
                        reason: decline.reason(),
                    }),
                    Policy::Fallback => self.fallback.prepare(session, witness, inputs),
                }
            }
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
