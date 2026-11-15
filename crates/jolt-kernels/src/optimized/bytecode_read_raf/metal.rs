//! Native PC and signed-increment pushforwards. Relation construction and the
//! small address sumcheck remain in the canonical implementation.
use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::{shaders::FIELD_HEADERS, MetalError};
use std::mem::MaybeUninit;
use std::sync::Mutex;
use std::thread::{Builder, JoinHandle};

#[cfg(feature = "parallel")]
use rayon::ThreadPoolBuilder;

use super::super::metal_rows::ResidentInstructionRows;
use super::*;

mod cycle;
pub(crate) use cycle::MetalBytecodeReadRafCycle;

const STRIPES: usize = 64;
const MIN_GPU_PREFIX: usize = 1 << 16;
const MAX_HISTOGRAM_BYTES: usize = 128 << 20;

pub(crate) struct MetalBytecodeReadRafAddress(Arc<BytecodeGpu>);

impl MetalBytecodeReadRafAddress {
    pub(crate) fn cycle(&self) -> MetalBytecodeReadRafCycle {
        MetalBytecodeReadRafCycle(Arc::clone(&self.0), MIN_GPU_PREFIX)
    }
    #[cfg(test)]
    pub(super) fn cycle_for_oracle(&self) -> MetalBytecodeReadRafCycle {
        assert!(
            self.0.cycle_supported,
            "Metal bytecode cycle must run in the oracle"
        );
        MetalBytecodeReadRafCycle(Arc::clone(&self.0), 0)
    }

    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        let spec = spec
            .source("bytecode_address.metal", include_str!("address.metal"))
            .instantiate::<AkitaField>("bytecode_pushforward")
            .instantiate::<AkitaField>("bytecode_pushforward_finish")
            .source("bytecode_cycle.metal", include_str!("cycle.metal"))
            .instantiate::<AkitaField>("bytecode_cycle_round")
            .instantiate::<AkitaField>("bytecode_cycle_first_grouped");
        let library = ShaderLibrary::compile(&device, &spec)?;
        let fits = |name, threads| -> Result<bool, MetalError> {
            let pipeline = library.pipeline(&host_name::<AkitaField>(name))?;
            Ok(pipeline.max_total_threads_per_threadgroup() >= threads
                && pipeline.static_threadgroup_memory_length()
                    <= device.limits().max_threadgroup_memory_length)
        };
        let address_supported =
            fits("bytecode_pushforward", 128)? && fits("bytecode_pushforward_finish", 128)?;
        let cycle_supported = fits("bytecode_cycle_round", 64)?
            && library
                .pipeline(&host_name::<AkitaField>("bytecode_cycle_round"))?
                .thread_execution_width()
                == 32;
        Ok(Self(Arc::new(BytecodeGpu {
            device,
            library,
            address_supported,
            cycle_supported,
        })))
    }
}

struct BytecodeGpu {
    device: Device,
    library: ShaderLibrary,
    address_supported: bool,
    cycle_supported: bool,
}

/// Kept separate from the common 32-byte selectors: only Bytecode consumes this
/// signed column. The carry owns both buffers through the address/cycle boundary.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct BytecodeSources {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    selectors: Arc<ResidentInstructionRows>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    magnitude: DeviceBuffer<u64>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    signs: DeviceBuffer<u64>,
}

impl BytecodeSources {
    fn upload(
        session: &mut ProofSession,
        device: &Device,
        rows: &Arc<ConstantSuffix<InstructionCycleRow>>,
    ) -> Result<Self, KernelError<AkitaField>> {
        let selectors = ResidentInstructionRows::shared(session, rows)?;
        let early = session
            .take::<EarlyBytecodeCarry>()
            .and_then(|carry| carry.take(rows));
        let BytecodeIncrements { magnitude, signs } = match early {
            Some(increments) => increments,
            None => BytecodeIncrements::build(device, rows)?,
        };
        Ok(Self {
            rows: Arc::clone(rows),
            selectors,
            magnitude,
            signs,
        })
    }
}

/// The signed increment column as the device reads it: magnitudes and a sign
/// bitmap, 64 rows to a word.
struct BytecodeIncrements {
    magnitude: DeviceBuffer<u64>,
    signs: DeviceBuffer<u64>,
}

impl BytecodeIncrements {
    #[tracing::instrument(skip_all, name = "metal_bytecode_increment_upload")]
    fn build(
        device: &Device,
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Result<Self, KernelError<AkitaField>> {
        let n = rows.prefix_len();
        let prefix = rows.representatives().get(..n).ok_or_else(|| {
            compute_error(invalid("instruction rows are shorter than their prefix"))
        })?;
        let mut magnitude =
            DeviceBuffer::<MaybeUninit<u64>>::uninit(device, n).map_err(compute_error)?;
        let mut signs = DeviceBuffer::<MaybeUninit<u64>>::uninit(device, n.div_ceil(64))
            .map_err(compute_error)?;
        let slots = magnitude.write_uninit().map_err(compute_error)?;
        let words = signs.write_uninit().map_err(compute_error)?;
        // One pass over the rows fills 64 magnitudes and their sign word.
        fn fill(
            slots: &mut [MaybeUninit<u64>],
            word: &mut MaybeUninit<u64>,
            rows: &[InstructionCycleRow],
        ) {
            let mut bits = 0u64;
            for (offset, (slot, row)) in slots.iter_mut().zip(rows).enumerate() {
                let (value, negative) = row.fused_inc_parts();
                let _ = slot.write(value);
                bits |= u64::from(negative) << offset;
            }
            let _ = word.write(bits);
        }
        #[cfg(feature = "parallel")]
        slots
            .par_chunks_mut(64)
            .zip(words.par_iter_mut())
            .zip(prefix.par_chunks(64))
            .with_min_len(1 << 8)
            .for_each(|((slots, word), rows)| fill(slots, word, rows));
        #[cfg(not(feature = "parallel"))]
        slots
            .chunks_mut(64)
            .zip(words.iter_mut())
            .zip(prefix.chunks(64))
            .for_each(|((slots, word), rows)| fill(slots, word, rows));
        // SAFETY: `prefix` holds exactly `n` rows, so the three zipped
        // sequences have `n.div_ceil(64)` chunks each and every magnitude
        // slot and sign word was written.
        let (magnitude, signs) = unsafe { (magnitude.assume_init(), signs.assume_init()) };
        Ok(Self {
            magnitude: magnitude.map_err(compute_error)?,
            signs: signs.map_err(compute_error)?,
        })
    }
}

/// Starts [`BytecodeIncrements`] before stage 6a asks for them: they depend on
/// the instruction rows alone, and stage 5 leaves most of the host idle.
#[derive(Clone)]
pub(crate) struct EarlyBytecodeIncrements(Arc<BytecodeGpu>);

/// The session's end of an early increment build.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct EarlyBytecodeCarry {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<BytecodeGpu>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    job: Mutex<Option<EarlyIncrementsJob>>,
}

struct EarlyIncrementsJob {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    worker: JoinHandle<Result<BytecodeIncrements, KernelError<AkitaField>>>,
}

impl EarlyBytecodeIncrements {
    /// `None` when the device cannot run the address phase, or
    /// `JOLT_METAL_EARLY_BYTECODE=0` turns the early build off.
    pub(crate) fn carry(&self) -> Option<EarlyBytecodeCarry> {
        (self.0.address_supported
            && std::env::var("JOLT_METAL_EARLY_BYTECODE").as_deref() != Ok("0"))
        .then(|| EarlyBytecodeCarry {
            gpu: Arc::clone(&self.0),
            job: Mutex::default(),
        })
    }
}

impl EarlyBytecodeCarry {
    /// The increments of exactly `rows`, if the early build ran and succeeded.
    fn take(self, rows: &Arc<ConstantSuffix<InstructionCycleRow>>) -> Option<BytecodeIncrements> {
        let job = self.job.into_inner().ok()??;
        let built = job.worker.join().ok()?.ok()?;
        Arc::ptr_eq(&job.rows, rows).then_some(built)
    }
}

/// Starts the session's early increment build over the rows it holds. A
/// second call or a failed spawn does nothing: stage 6a then builds them.
pub(crate) fn launch_early_increments(session: &ProofSession) {
    let Some(carry) = session.state::<EarlyBytecodeCarry>() else {
        return;
    };
    let Some(rows) = InstructionCycleRow::held(session) else {
        return;
    };
    let Ok(mut job) = carry.job.lock() else {
        return;
    };
    if job.is_some() || rows.prefix_len() < MIN_GPU_PREFIX {
        return;
    }
    let (gpu, worker_rows) = (Arc::clone(&carry.gpu), Arc::clone(&rows));
    let parent = tracing::Span::current();
    let worker = Builder::new()
        .name("jolt-bytecode-early".into())
        .spawn(move || {
            let build = || BytecodeIncrements::build(&gpu.device, &worker_rows);
            // Stage 5 prepares its first messages on the shared pool while
            // this runs. A third of the cores, in a pool of their own, still
            // finish most of a second before stage 6a asks.
            #[cfg(feature = "parallel")]
            if let Ok(pool) = ThreadPoolBuilder::new()
                .num_threads(rayon::current_num_threads().div_ceil(3))
                .build()
            {
                return parent.in_scope(|| pool.install(build));
            }
            parent.in_scope(build)
        });
    if let Ok(worker) = worker {
        *job = Some(EarlyIncrementsJob { rows, worker });
    }
}

impl MetalBytecodeReadRafAddress {
    pub(crate) fn early_increments(&self) -> EarlyBytecodeIncrements {
        EarlyBytecodeIncrements(Arc::clone(&self.0))
    }
}

impl PrepareKernel<AkitaField, BytecodeReadRafAddressPhase<AkitaField>>
    for MetalBytecodeReadRafAddress
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, BytecodeReadRafAddressPhase<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = BytecodeReadRafAddressPhase<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        OptimizedBytecodeReadRafAddress::prepare_with_pushforwards(
            session,
            witness,
            inputs,
            |session, rows, base, weighted, addresses| {
                if !self.0.address_supported
                    || rows.prefix_len() < MIN_GPU_PREFIX
                    || !admitted(rows.prefix_len(), addresses, base.len() + weighted.len())
                {
                    return Ok(stage_pushforwards(
                        base,
                        weighted,
                        rows.representatives(),
                        addresses,
                        InstructionCycleRow::bytecode_pc,
                        InstructionCycleRow::fused_inc::<AkitaField>,
                    ));
                }
                let sources = BytecodeSources::upload(session, &self.0.device, rows)?;
                let result = self
                    .0
                    .pushforwards(&sources, base, weighted, addresses)
                    .map_err(compute_error)?;
                session.park(sources);
                Ok(result)
            },
        )
    }
}

fn admitted(prefix: usize, addresses: usize, stages: usize) -> bool {
    prefix <= u32::MAX as usize
        && addresses < u32::MAX as usize
        && stages <= u32::MAX as usize
        && addresses
            .checked_mul(stages)
            .and_then(|n| n.checked_mul(STRIPES * 5 * 4))
            .is_some_and(|bytes| bytes <= MAX_HISTOGRAM_BYTES)
}

impl BytecodeGpu {
    fn pushforwards(
        &self,
        source: &BytecodeSources,
        base: &[Vec<AkitaField>],
        weighted: &[Vec<AkitaField>],
        addresses: usize,
    ) -> Result<Vec<Vec<AkitaField>>, MetalError> {
        let Some(point) = base.first().or_else(|| weighted.first()) else {
            return Ok(Vec::new());
        };
        let prefix = source.rows.prefix_len();
        let stages = base.len() + weighted.len();
        if !admitted(prefix, addresses, stages) {
            return Err(invalid(
                "pushforward shape exceeds scratch or indexing bound",
            ));
        }
        if point.len() > 32 || base.iter().chain(weighted).any(|p| p.len() != point.len()) {
            return Err(invalid("pushforward points have unsupported geometry"));
        }
        if prefix == 0 {
            return Ok(finish_pushforwards(
                base,
                weighted,
                0,
                &source.rows[0],
                &InstructionCycleRow::bytecode_pc,
                &InstructionCycleRow::fused_inc::<AkitaField>,
                vec![vec![AkitaField::zero(); addresses]; stages],
            ));
        }
        let lo_bits = point.len() / 2;
        let hi_bits = point.len() - lo_bits;
        let in_len = 1usize << lo_bits;
        let out_len = 1usize << hi_bits;
        let group_rows = in_len.min(128);
        let groups = prefix.div_ceil(group_rows);
        let _span =
            tracing::info_span!("metal_bytecode_pushforwards", prefix, addresses, stages).entered();
        let e_lo: Vec<_> = base
            .iter()
            .chain(weighted)
            .flat_map(|p| eq_table(&p[hi_bits..]))
            .collect();
        let e_hi: Vec<_> = base
            .iter()
            .chain(weighted)
            .flat_map(|p| eq_table(&p[..hi_bits]))
            .collect();
        let e_lo = DeviceBuffer::from_slice(&self.device, &e_lo)?;
        let e_hi = DeviceBuffer::from_slice(&self.device, &e_hi)?;
        let bins = DeviceBuffer::<u32>::zeroed(&self.device, STRIPES * stages * addresses * 5)?;
        let mut result = DeviceBuffer::<AkitaField>::zeroed(&self.device, stages * addresses)?;
        let resident = source.selectors.resident(&self.device)?;
        let rows = resident
            .as_ref()
            .ok_or_else(|| invalid("missing resident PC rows"))?;
        if rows.prefix.len() != prefix {
            return Err(invalid("PC and increment prefixes differ"));
        }
        let pipeline = self
            .library
            .pipeline(&host_name::<AkitaField>("bytecode_pushforward"))?;
        let finish = self
            .library
            .pipeline(&host_name::<AkitaField>("bytecode_pushforward_finish"))?;
        if !self.address_supported || pipeline.max_total_threads_per_threadgroup() < 128 {
            return Err(invalid("128-lane pushforward groups unsupported"));
        }
        let stage_params: Vec<_> = (0..stages)
            .step_by(2)
            .map(|first| {
                [
                    prefix as u32,
                    addresses as u32,
                    stages as u32,
                    base.len() as u32,
                    in_len as u32,
                    out_len as u32,
                    group_rows as u32,
                    first as u32,
                    STRIPES as u32,
                ]
            })
            .collect();
        let mut batch = Batch::new(&self.device)?;
        for params in &stage_params {
            // SAFETY: groups cover only explicit rows, each hash has at most 128
            // keys in 256 slots, and all lanes reach both local barriers. Global
            // sums are atomic; the following dispatch runs after these writes.
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&rows.prefix),
                        Binding::buffer(&source.magnitude),
                        Binding::buffer(&source.signs),
                        Binding::buffer(&e_lo),
                        Binding::buffer(&e_hi),
                        Binding::buffer(&bins),
                        Binding::value(params),
                    ],
                    Grid::linear(groups * 128, 128),
                )?;
            }
        }
        let params = [addresses as u32, stages as u32, STRIPES as u32];
        // SAFETY: one thread owns one output; the shader guards rounded lanes.
        unsafe {
            batch.dispatch_unchecked(
                finish,
                &[
                    Binding::buffer(&bins),
                    Binding::buffer(&result),
                    Binding::value(&params),
                ],
                Grid::linear(stages * addresses, 128),
            )?;
        }
        let span = tracing::info_span!(
            "metal_bytecode_pushforward_dispatch",
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let elapsed = batch.commit_and_wait()?;
        let _ = span.record("gpu_s", elapsed.as_secs_f64());
        let values = result
            .read()?
            .chunks_exact(addresses)
            .map(<[AkitaField]>::to_vec)
            .collect();
        Ok(finish_pushforwards(
            base,
            weighted,
            prefix,
            &source.rows[prefix],
            &InstructionCycleRow::bytecode_pc,
            &InstructionCycleRow::fused_inc::<AkitaField>,
            values,
        ))
    }
}

fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "bytecode read RAF".into(),
        reason: reason.into(),
    }
}
fn compute_error(error: MetalError) -> SumcheckError<AkitaField> {
    SumcheckError::Compute {
        backend: "Metal bytecode read RAF",
        reason: error.to_string(),
    }
}

#[cfg(all(test, target_os = "macos"))]
#[expect(
    clippy::expect_used,
    reason = "test oracle requires successful Metal execution"
)]
pub(super) fn oracle_pushforwards(
    points: &[Vec<AkitaField>],
    base: usize,
    rows: &[(usize, i128)],
    addresses: usize,
) -> Vec<Vec<AkitaField>> {
    use jolt_witness::witnesses::FusedInc;
    let gpu = MetalBytecodeReadRafAddress::new().expect("Metal bytecode pipelines");
    let rows = Arc::new(ConstantSuffix::new(
        rows.iter()
            .map(|&(pc, inc)| InstructionCycleRow::new(0, None, false, pc, None, FusedInc(inc)))
            .collect(),
        1 << points[0].len(),
    ));
    let mut session = ProofSession::default();
    let source = BytecodeSources::upload(&mut session, &gpu.0.device, &rows)
        .expect("native bytecode sources");
    gpu.0
        .pushforwards(&source, &points[..base], &points[base..], addresses)
        .expect("Metal bytecode pushforwards")
}
