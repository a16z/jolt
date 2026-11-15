//! Donor sparse-parent traversal over increments captured by the stage-2 producer.
use std::mem::MaybeUninit;
use std::sync::Arc;

use bytemuck::NoUninit;
use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_field::Zero;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::*;
pub(crate) mod source;
use source::{branch_weights, SparseSource};

const KERNEL: &str = "ram_val_sparse_round";
const DENSE_ROWS: &str = "ram_val_dense_rows";
const DENSE_INCREMENTS: &str = "ram_val_dense_increments";
const DENSE_ROUND: &str = "ram_val_dense_round";
/// Binds the sparse source takes before its rows go dense on the device: a
/// sparse round gathers twice its width per parent, and the dense rows at an
/// eighth of the trace are within what the stage already holds.
const SPARSE_BINDS: usize = 3;
/// Dense rows the host finishes.
const CPU_TAIL: usize = 1 << 12;
const THREADS: usize = 256;
const MIN_PREFIX: usize = 1 << 16;

struct Gpu {
    device: Device,
    library: ShaderLibrary,
}
pub(crate) struct MetalRamVal {
    gpu: Arc<Gpu>,
    min_prefix: usize,
}
impl MetalRamVal {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec
            .source("ram_val.metal", include_str!("value.metal"))
            .instantiate::<F>(KERNEL)
            .instantiate::<F>(DENSE_ROWS)
            .instantiate::<F>(DENSE_INCREMENTS)
            .instantiate::<F>(DENSE_ROUND);
        let library = ShaderLibrary::compile(&device, &spec)?;
        let pipeline = library.pipeline(&host_name::<F>(KERNEL))?;
        if pipeline.thread_execution_width() != 32
            || pipeline.max_total_threads_per_threadgroup() < THREADS
            || pipeline.static_threadgroup_memory_length()
                > device.limits().max_threadgroup_memory_length
        {
            return Err(invalid("RAM value reduction exceeds device limits"));
        }
        Ok(Self {
            gpu: Arc::new(Gpu { device, library }),
            min_prefix: MIN_PREFIX,
        })
    }
}
impl PrepareKernel<F, RamValCheck<F>> for MetalRamVal {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        let log_t = inputs.relation.trace_dimensions().log_t();
        let Some(source) = session.take::<SparseSource>() else {
            return OptimizedBackend.prepare(session, witness, inputs);
        };
        // The dense rows reach the host with the low LT table still split.
        if !(2 * SPARSE_BINDS + 2..=31).contains(&log_t) {
            drop(source);
            return OptimizedBackend.prepare(session, witness, inputs);
        }
        if source.cycles != 1usize << log_t
            || source.addresses.len() != source.cycles
            || !witness
                .random_access()
                .is_some_and(|rows| rows.same_source(&source.source))
        {
            return Err(KernelError::InvariantViolation {
                reason: "RAM increment carry belongs to a different source/domain",
            });
        }
        if let Some(kernel) = ListedValueKernel::new(
            &inputs,
            &source.addresses,
            source.increments(),
            source.records,
        )? {
            return Ok(Box::new(kernel));
        }
        let max = self.gpu.device.limits().max_buffer_length;
        if source.prefix < self.min_prefix
            || source
                .addresses
                .prefix_len()
                .checked_mul(size_of::<u32>())
                .is_none_or(|bytes| bytes > max)
            || source
                .records
                .checked_mul(size_of::<F>())
                .is_none_or(|bytes| bytes > max)
        {
            // Release the candidate before the fallback collects value columns.
            drop(source);
            return OptimizedBackend.prepare(session, witness, inputs);
        }
        let cpu = RamValCheckKernel::prepare_state(
            inputs,
            Arc::clone(&source.addresses),
            IncColumn::Bound(Vec::new()),
        )?;
        let span = tracing::info_span!(
            "metal_ram_val_upload",
            records = source.records,
            address_prefix = source.addresses.prefix_len()
        );
        let _entered = span.enter();
        let uploaded = source.upload(&self.gpu.device)?;
        let addresses = upload(&self.gpu.device, source.addresses.prefix())?;
        let LazyFoldedRa::Lazy {
            tables,
            width: 1,
            factors: 1,
            ..
        } = &cpu.ra
        else {
            return Err(KernelError::InvariantViolation {
                reason: "RAM value selectors are not unbound lazy tables",
            });
        };
        let [table] = tables.as_slice() else {
            return Err(KernelError::InvariantViolation {
                reason: "RAM value check has one selector",
            });
        };
        let table = upload(&self.gpu.device, table)?;
        let prefix = source.prefix.max(addresses.len());
        let records = source.records;
        // The device holds the records now; unmapping the host's copy takes
        // tens of milliseconds the stage's first round need not wait for.
        crate::mem::drop_in_background_thread(source);
        Ok(Box::new(MetalValueKernel {
            cpu,
            gpu: Arc::clone(&self.gpu),
            resident: Some(Resident::Sparse {
                cycles: uploaded.cycles,
                values: uploaded.values,
                records,
                addresses,
                table,
            }),
            prefix,
            // Restore before the final low-LT bind changes the split representation.
            cpu_tail: CPU_TAIL.max(1usize << (log_t - log_t / 2 + 1)),
            challenges: Vec::new(),
        }))
    }
}

/// The device's side of the rounds: the sparse source through
/// [`SPARSE_BINDS`] binds, then dense `[increment, selector]` rows.
enum Resident {
    Sparse {
        cycles: DeviceBuffer<u32>,
        values: DeviceBuffer<F>,
        records: usize,
        addresses: DeviceBuffer<u32>,
        /// The unbound selector table; the bound bits' weights scale it.
        table: DeviceBuffer<F>,
    },
    Dense(DeviceBuffer<F>),
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalValueKernel {
    /// Holds the split LT and the round count throughout; its increments and
    /// selectors stay unbound until the device hands its rows over.
    cpu: RamValCheckKernel<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<Gpu>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    resident: Option<Resident>,
    /// Rows the device holds values for at the current bind depth.
    prefix: usize,
    cpu_tail: usize,
    challenges: Vec<F>,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    records: u32,
    address_prefix: u32,
    width: u32,
    lo_length: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RowsParams {
    rows: u32,
    address_prefix: u32,
    width: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IncrementParams {
    records: u32,
    width: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DenseParams {
    previous_rows: u32,
    rows: u32,
    lo_length: u32,
    bind: u32,
}
impl MetalValueKernel {
    /// Hands the device's dense rows to the host kernel.
    fn restore(&mut self) -> Result<(), SumcheckError<F>> {
        let Some(Resident::Dense(mut dense)) = self.resident.take() else {
            return Err(compute_error(invalid(
                "RAM value handoff precedes its dense rows",
            )));
        };
        let _span = tracing::info_span!("metal_ram_val_restore", rows = self.prefix).entered();
        let pairs = dense.read().map_err(compute_error)?;
        let mut increments = Vec::with_capacity(self.prefix);
        let mut selectors = Vec::with_capacity(self.prefix);
        for pair in pairs.as_chunks::<2>().0 {
            increments.push(pair[0]);
            selectors.push(pair[1]);
        }
        self.cpu.inc = IncColumn::Bound(increments);
        self.cpu
            .ra
            .leave_lazy(vec![selectors])
            .map_err(|_| compute_error(invalid("RAM value selectors cannot take dense rows")))
    }
    fn pipeline(&self, name: &str) -> Result<&jolt_metal::runtime::Pipeline, SumcheckError<F>> {
        self.gpu
            .library
            .pipeline(&host_name::<F>(name))
            .map_err(compute_error)
    }
    /// One round's message after binding `bind`, from whichever form the
    /// device holds. The bind that ends the sparse rounds also builds the
    /// dense rows.
    fn message(&mut self, bind: Option<F>) -> Result<[F; 3], SumcheckError<F>> {
        let previous_prefix = self.prefix;
        if let Some(challenge) = bind {
            self.challenges.push(challenge);
            self.cpu.lt.bind(challenge);
            self.cpu.progress.advance();
        }
        let SplitLt::Split {
            lt_lo,
            lt_hi,
            eq_hi,
        } = &self.cpu.lt
        else {
            return Err(compute_error(invalid("RAM value GPU outlived split LT")));
        };
        if lt_lo.len() < 2 {
            return Err(compute_error(invalid(
                "RAM value lazy geometry is unsupported",
            )));
        }
        let resident = self
            .resident
            .as_ref()
            .ok_or_else(|| compute_error(invalid("RAM source missing before message")))?;
        let width = 1usize << self.challenges.len();
        let sparse_records = match resident {
            Resident::Sparse { records, .. } => Some(*records),
            Resident::Dense(_) => None,
        };
        let go_dense = sparse_records.is_some() && self.challenges.len() == SPARSE_BINDS;
        let (rows, groups) = match sparse_records {
            Some(records) if !go_dense => (previous_prefix, records.div_ceil(THREADS)),
            sparse => {
                if bind.is_none() {
                    return Err(compute_error(invalid("dense RAM value round has no bind")));
                }
                let rows = previous_prefix.div_ceil(if sparse.is_some() { width } else { 2 });
                let groups = rows.div_ceil(lt_lo.len());
                if groups > lt_hi.len() || groups > eq_hi.len() {
                    return Err(compute_error(invalid(
                        "split LT does not cover RAM value prefix",
                    )));
                }
                (rows, groups)
            }
        };
        let dense_next = go_dense || sparse_records.is_none();
        let device = &self.gpu.device;
        let lo = DeviceBuffer::from_slice(device, lt_lo).map_err(compute_error)?;
        let hi = DeviceBuffer::from_slice(device, lt_hi).map_err(compute_error)?;
        let eq = DeviceBuffer::from_slice(device, eq_hi).map_err(compute_error)?;
        let weights = DeviceBuffer::from_slice(device, &branch_weights(&self.challenges))
            .map_err(compute_error)?;
        // The selectors gather at the width before the bind that makes them
        // dense, with that width's weights; the increments take the bind's.
        let gather = &self.challenges[..self.challenges.len() - usize::from(go_dense)];
        let gather_weights =
            DeviceBuffer::from_slice(device, &branch_weights(gather)).map_err(compute_error)?;
        let challenge = DeviceBuffer::from_slice(device, &[bind.unwrap_or_else(F::zero)])
            .map_err(compute_error)?;
        let unused = DeviceBuffer::from_slice(device, &[F::zero()]).map_err(compute_error)?;
        let output =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, if dense_next { 2 * rows } else { 1 })
                .map_err(compute_error)?;
        let partials =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, groups * 3).map_err(compute_error)?;
        let (records, address_prefix) = match resident {
            Resident::Sparse {
                records, addresses, ..
            } => (word(*records)?, word(addresses.len())?),
            Resident::Dense(_) => (0, 0),
        };
        let params = Params {
            records,
            address_prefix,
            width: word(width)?,
            lo_length: word(lt_lo.len())?,
        };
        let rows_params = RowsParams {
            rows: word(rows)?,
            address_prefix,
            width: word(width / 2)?,
        };
        let increment_params = IncrementParams {
            records,
            width: word(width)?,
        };
        let dense_params = DenseParams {
            previous_rows: word(previous_prefix)?,
            rows: word(rows)?,
            lo_length: word(lt_lo.len())?,
            bind: u32::from(!go_dense),
        };
        let span = tracing::info_span!(
            "metal_ram_val_dispatch",
            width,
            rows,
            dense = dense_next,
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let mut batch = Batch::new(device).map_err(compute_error)?;
        match resident {
            Resident::Sparse {
                cycles,
                values,
                addresses,
                table,
                ..
            } if !go_dense => {
                // SAFETY: one leader per active parent gathers only validated source
                // indices. All256 lanes participate in reductions; every group writes
                // exactly three canonical field values. Sources live through completion.
                unsafe {
                    batch
                        .dispatch_unchecked(
                            self.pipeline(KERNEL)?,
                            &[
                                Binding::buffer(cycles),
                                Binding::buffer(values),
                                Binding::buffer(addresses),
                                Binding::buffer(table),
                                Binding::buffer(&weights),
                                Binding::buffer(&lo),
                                Binding::buffer(&hi),
                                Binding::buffer(&eq),
                                Binding::buffer(&partials),
                                Binding::value(&params),
                            ],
                            Grid::linear(groups * THREADS, THREADS),
                        )
                        .map_err(compute_error)?;
                }
            }
            Resident::Sparse {
                cycles,
                values,
                addresses,
                table,
                ..
            } => {
                // SAFETY: every parent below `rows` writes its own two row
                // values, reading addresses under the prefix it checks and
                // the table entries those validated addresses index. A
                // parent's first record then rewrites that parent's
                // increment, reading only records. The round reads the rows
                // both wrote, in dispatch order, and writes three partials
                // per group; without a bind it writes no output.
                unsafe {
                    batch
                        .dispatch_unchecked(
                            self.pipeline(DENSE_ROWS)?,
                            &[
                                Binding::buffer(addresses),
                                Binding::buffer(table),
                                Binding::buffer(&gather_weights),
                                Binding::buffer(&challenge),
                                Binding::buffer(&output),
                                Binding::value(&rows_params),
                            ],
                            Grid::linear(rows, THREADS),
                        )
                        .map_err(compute_error)?;
                    batch
                        .dispatch_unchecked(
                            self.pipeline(DENSE_INCREMENTS)?,
                            &[
                                Binding::buffer(cycles),
                                Binding::buffer(values),
                                Binding::buffer(&weights),
                                Binding::buffer(&output),
                                Binding::value(&increment_params),
                            ],
                            Grid::linear(records as usize, THREADS),
                        )
                        .map_err(compute_error)?;
                    batch
                        .dispatch_unchecked(
                            self.pipeline(DENSE_ROUND)?,
                            &[
                                Binding::buffer(&output),
                                Binding::buffer(&unused),
                                Binding::buffer(&lo),
                                Binding::buffer(&hi),
                                Binding::buffer(&eq),
                                Binding::buffer(&partials),
                                Binding::value(&dense_params),
                                Binding::buffer(&challenge),
                            ],
                            Grid::linear(groups * THREADS, THREADS),
                        )
                        .map_err(compute_error)?;
                }
            }
            Resident::Dense(previous) => {
                // SAFETY: each high block owns disjoint output rows and three
                // partials; odd endpoints are guarded.
                unsafe {
                    batch
                        .dispatch_unchecked(
                            self.pipeline(DENSE_ROUND)?,
                            &[
                                Binding::buffer(previous),
                                Binding::buffer(&output),
                                Binding::buffer(&lo),
                                Binding::buffer(&hi),
                                Binding::buffer(&eq),
                                Binding::buffer(&partials),
                                Binding::value(&dense_params),
                                Binding::buffer(&challenge),
                            ],
                            Grid::linear(groups * THREADS, THREADS),
                        )
                        .map_err(compute_error)?;
                }
            }
        }
        let elapsed = batch.commit_and_wait().map_err(compute_error)?;
        let _ = span.record("gpu_s", elapsed.as_secs_f64());
        let totals = sum_partials(partials)?;
        if dense_next {
            // SAFETY: every live row wrote both of its values before completion.
            self.resident = Some(Resident::Dense(
                unsafe { output.assume_init() }.map_err(compute_error)?,
            ));
            self.prefix = rows;
        }
        Ok(totals)
    }
}
/// A device copy of `values`, written on the pool: the address column and
/// the selector table are hundreds of megabytes on a RAM-heavy trace.
fn upload<T: Copy + Send + Sync + NoUninit>(
    device: &Device,
    values: &[T],
) -> Result<DeviceBuffer<T>, SumcheckError<F>> {
    let mut buffer =
        DeviceBuffer::<MaybeUninit<T>>::uninit(device, values.len()).map_err(compute_error)?;
    let copy = |(target, source): (&mut [MaybeUninit<T>], &[T])| {
        for (target, source) in target.iter_mut().zip(source) {
            let _ = target.write(*source);
        }
    };
    let output = buffer.write_uninit().map_err(compute_error)?;
    #[cfg(feature = "parallel")]
    output
        .par_chunks_mut(1 << 18)
        .zip(values.par_chunks(1 << 18))
        .for_each(copy);
    #[cfg(not(feature = "parallel"))]
    copy((output, values));
    // SAFETY: the copy wrote every element.
    unsafe { buffer.assume_init() }.map_err(compute_error)
}
fn sum_partials(partials: DeviceBuffer<MaybeUninit<F>>) -> Result<[F; 3], SumcheckError<F>> {
    // SAFETY: successful completion wrote every group's three partials.
    let mut partials = unsafe { partials.assume_init() }.map_err(compute_error)?;
    let mut totals = [F::zero(); 3];
    for partial in partials.read().map_err(compute_error)?.as_chunks::<3>().0 {
        for (total, value) in totals.iter_mut().zip(partial) {
            *total += *value;
        }
    }
    Ok(totals)
}
impl ProveRounds<F> for MetalValueKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if self.resident.is_some() {
            if round != self.cpu.progress.bound() + usize::from(bind.is_some())
                || (round == 0) != bind.is_none()
            {
                return Err(compute_error(invalid(
                    "RAM value round progression mismatch",
                )));
            }
            if matches!(self.resident, Some(Resident::Dense(_))) && self.prefix <= self.cpu_tail {
                self.restore()?;
            }
        }
        if self.resident.is_none() {
            return self.cpu.prove_round(bind, round, claim);
        }
        Ok(UnivariatePoly::from_evals_and_hint(
            claim,
            &self.message(bind)?,
        ))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        if self.resident.is_some() {
            self.restore()?;
        }
        self.cpu.finish_rounds(bind)
    }
}
impl SumcheckKernel<F> for MetalValueKernel {
    type Relation = RamValCheck<F>;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<F>, SumcheckKernelError<F>> {
        self.cpu.output_claims(inputs)
    }
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        inputs: &SumcheckInputPoints<F, Self::Relation>,
        outputs: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.cpu
            .validate_derived_tables(relation, inputs, outputs, challenges)
    }
}
fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: KERNEL.into(),
        reason: reason.into(),
    }
}
fn compute_error(error: MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: "Metal RAM value",
        reason: error.to_string(),
    }
}
fn word(value: usize) -> Result<u32, SumcheckError<F>> {
    u32::try_from(value).map_err(|_| compute_error(invalid("RAM value extent exceeds u32")))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "reference oracle fails immediately")]
mod tests;
