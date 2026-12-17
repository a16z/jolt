use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::BooleanityScanner;
use jolt_kernels::{KernelError, ProofSession, ProverInputs};
use jolt_poly::TensorEqTable;
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
use jolt_witness::JoltWitnessPlane;

use crate::abi::BooleanityKernels;
use crate::hot::Hot;
use crate::lookup::Lookup;
use crate::prefix::{dimension, MIN_CYCLES};
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{download, upload, Buffer, THREADS};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct BooleanityAddress;
type Relation = BooleanityAddressPhase<Scalar>;
const FIELD: usize = size_of::<<Scalar as AbiType>::Device>();

#[derive(Clone, Copy)]
struct Histogram {
    buckets: usize,
    stripes: usize,
}

impl Histogram {
    fn new(dims: BooleanityDimensions, live: usize) -> Option<Self> {
        let bits = dims.log_k_chunk;
        let layout = dims.layout;
        if !(1..=8).contains(&bits)
            || layout.instruction() > 128usize.div_ceil(bits)
            || layout.bytecode() > 32usize.div_ceil(bits)
            || layout.ram() > 32usize.div_ceil(bits)
        {
            return None;
        }
        let buckets = layout.total() << bits;
        Some(Self {
            buckets,
            stripes: live.div_ceil(128).clamp(1, 128).next_power_of_two(),
        })
    }

    fn slots(self) -> usize {
        self.buckets * self.stripes * (FIELD / size_of::<u32>())
    }
}

impl DeviceKernel<Relation> for BooleanityAddress {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let dims = inputs.relation.dimensions();
        let cycles = cx.rows.cycles();
        if dims.log_t > 31 || cycles != 1usize << dims.log_t {
            return Err(Decline::UnsupportedShape("booleanity trace domain"));
        }
        let local = cycles / cx.workers;
        let high = 1usize << (dims.log_t / 2);
        if local < MIN_CYCLES || high < cx.workers {
            return Err(Decline::BelowMinimumSize);
        }
        let physical = cx.rows.physical_cycles();
        let hist = Histogram::new(dims, local.min(physical))
            .ok_or(Decline::UnsupportedShape("booleanity chunk dimensions"))?;
        let fields = cycles / high + high / cx.workers + hist.buckets;
        cx.trace_with(|i| {
            let live = physical.saturating_sub(i * local).min(local);
            Hot::bytes(live)
                + Lookup::bytes_without_pc(live)
                + fields * FIELD
                + hist.slots() * size_of::<u64>()
        })
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        CudaBooleanity {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
        }
        .prepare(witness, inputs)
    }
}

struct CudaBooleanity {
    trace: Arc<ResidentTrace>,
}

pub(crate) struct BooleanityRequest {
    dims: BooleanityDimensions,
    weights: Vec<Scalar>,
    width: usize,
}

impl BooleanityScanner<Scalar> for CudaBooleanity {
    fn masses(
        self,
        witness: &dyn JoltWitnessPlane<Scalar>,
        point: &[Scalar],
        dims: BooleanityDimensions,
    ) -> Result<Vec<Vec<Scalar>>, KernelError<Scalar>> {
        let _ = self.trace.ensure_lookup().map_err(device_error)?;
        self.trace.ensure_hot(witness)?;
        let eq = TensorEqTable::new(point);
        let height = eq.e_out().len() / self.trace.workers();
        let requests = eq
            .e_out()
            .chunks_exact(height)
            .map(|outer| BooleanityRequest {
                dims,
                width: eq.e_in().len(),
                weights: [eq.e_in(), outer].concat(),
            });
        let k = 1 << dims.log_k_chunk;
        let mut masses = vec![vec![Scalar::zero(); k]; dims.layout.total()];
        for shard in self.trace.booleanity(requests).map_err(device_error)? {
            if shard.len() != masses.len() * k {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong booleanity shard length",
                });
            }
            for (sum, mass) in masses.iter_mut().flatten().zip(shard) {
                *sum += mass;
            }
        }
        Ok(masses)
    }
}

impl BooleanityKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed kernel module")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/booleanity.fatbin"));
        // SAFETY: booleanity.cu includes the generated BooleanityKernels ABI for both fields.
        unsafe { Module::load(context, IMAGE) }
    }

    #[expect(unsafe_code, reason = "typed launches over checked dimensions")]
    pub(crate) fn scan(
        &self,
        context: &Context,
        hot: &Hot,
        lookup: &Lookup,
        request: BooleanityRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let BooleanityRequest {
            dims,
            weights,
            width,
        } = request;
        let live = hot.len();
        let invalid = || CudaError::Contract {
            operation: "booleanity histogram shape",
            violation: Violation::LaunchDimension { len: live },
        };
        let hist = Histogram::new(dims, live).ok_or_else(invalid)?;
        if hot.ram.len() != live
            || lookup.bits.len() != 2 * live
            || !width.is_power_of_two()
            || width.ilog2() >= 32
            || weights.len() < width + live.div_ceil(width)
        {
            return Err(invalid());
        }
        if live == 0 {
            return Ok(vec![Scalar::zero(); hist.buckets]);
        }
        let stream = context.stream(Lane::Compute);
        let eq = upload(stream, &weights)?;
        let mut sums = DeviceBuffer::alloc(stream, hist.slots())?;
        let mut out = Buffer::alloc(stream, hist.buckets)?;
        let grid = |len: u32| Grid::new(len.div_ceil(THREADS), THREADS);
        let live = dimension(live)?;
        let stripes = dimension(hist.stripes)?;
        let buckets = dimension(hist.buckets)?;
        let slots = dimension(hist.slots())?;
        let layout = dims.layout;
        // SAFETY: the columns and split equality table cover every physical
        // row. Histogram bounds the shifts and allocates all striped limbs.
        unsafe {
            self.booleanity_clear
                .launch(stream, grid(slots), slots, &mut sums)?;
            self.booleanity_scatter.launch(
                stream,
                grid(live),
                &lookup.bits,
                &hot.pc,
                &hot.ram,
                live,
                dimension(layout.instruction())?,
                dimension(layout.bytecode())?,
                dimension(layout.ram())?,
                dimension(dims.log_k_chunk)?,
                &eq,
                width.ilog2(),
                stripes,
                &mut sums,
            )?;
            self.booleanity_reduce.launch(
                stream,
                grid(buckets),
                &sums,
                buckets,
                stripes,
                &mut out,
            )?;
        }
        download(stream, &out, hist.buckets)
    }
}
