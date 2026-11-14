use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;

use super::*;

const MIN_GPU_PREFIX: usize = 1 << 16;
const THREADS: usize = 128;

pub(crate) struct MetalRamRa(Arc<RamRaGpu>);

struct RamRaGpu {
    device: Device,
    library: ShaderLibrary,
}

impl MetalRamRa {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        let spec = spec
            .source(
                "ram_ra_lazy_product.metal",
                include_str!("lazy_product.metal"),
            )
            .instantiate::<AkitaField>("ram_ra_zero_endpoints")
            .instantiate::<AkitaField>("ram_ra_lazy_message");
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self(Arc::new(RamRaGpu { device, library })))
    }
}

impl PrepareKernel<AkitaField, RamRaVirtualization<AkitaField>> for MetalRamRa {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RamRaVirtualization<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RamRaVirtualization<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        Ok(Box::new(MetalRamRaKernel {
            cpu: RamRaVirtualizationKernel::prepare(session, witness, inputs)?,
            addresses: None,
            gpu: Arc::clone(&self.0),
            #[cfg(test)]
            widths: 0,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalRamRaKernel {
    cpu: RamRaVirtualizationKernel<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    addresses: Option<DeviceBuffer<u32>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<RamRaGpu>,
    #[cfg(test)]
    widths: usize,
}

impl MetalRamRaKernel {
    fn gpu_message(
        &mut self,
        round: usize,
        claim: AkitaField,
        minimum: usize,
    ) -> Result<Option<UnivariatePoly<AkitaField>>, SumcheckError<AkitaField>> {
        let LazyFoldedRa::Lazy {
            tables,
            width,
            factors: 1,
            prefix_len,
            source,
            tail,
            ..
        } = &self.cpu.folded_ra
        else {
            return Ok(None);
        };
        let columns = tables.len();
        if self.cpu.accessed.is_some()
            || *prefix_len < minimum
            || *prefix_len == 0
            || source.committed_chunk_bits != 4
            || !matches!(*width, 1 | 2 | 4 | 8)
            || !(2..=8).contains(&columns)
        {
            return Ok(None);
        }
        if source.num_columns() != columns
            || tables.iter().any(|table| table.len() != width * 16)
            || tail.len() != columns
            || (*prefix_len < source.cycles() && tail.iter().any(|value| !value.is_zero()))
        {
            return Err(compute_error(invalid("invalid lazy RAM selector geometry")));
        }
        let zero_pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<AkitaField>("ram_ra_zero_endpoints"))
            .map_err(compute_error)?;
        let message_pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<AkitaField>("ram_ra_lazy_message"))
            .map_err(compute_error)?;
        for pipeline in [zero_pipeline, message_pipeline] {
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < THREADS
                || pipeline.static_threadgroup_memory_length()
                    > self.gpu.device.limits().max_threadgroup_memory_length
            {
                return Ok(None);
            }
        }
        let pairs = prefix_len.div_ceil(*width).div_ceil(2);
        let eq = &self.cpu.gruen;
        let in_len = eq.e_in_current_len();
        if in_len == 0 || pairs.div_ceil(in_len) > eq.e_out_current_len() {
            return Err(compute_error(invalid(
                "equality factors do not cover RAM prefix",
            )));
        }
        let need_zero = eq
            .round()
            .is_some_and(|round| round.linear_evals().0.is_zero())
            && !eq.current_scalar().is_zero();
        let evaluations = columns + usize::from(need_zero);
        let groups = pairs.div_ceil(in_len);
        let output_len = groups
            .checked_mul(evaluations)
            .ok_or_else(|| compute_error(invalid("RAM partial extent overflows")))?;
        let zero_len = groups
            .checked_mul(2)
            .ok_or_else(|| compute_error(invalid("RAM zero endpoint extent overflows")))?;
        let zero_threads = groups
            .checked_mul(THREADS)
            .ok_or_else(|| compute_error(invalid("RAM zero endpoint grid overflows")))?;
        let message_threads = output_len
            .checked_mul(THREADS)
            .ok_or_else(|| compute_error(invalid("RAM message grid overflows")))?;
        for extent in [output_len, zero_len, zero_threads, message_threads] {
            let _ = u32::try_from(extent)
                .map_err(|_| compute_error(invalid("RAM dispatch exceeds 32-bit indexing")))?;
        }
        let mut parameters = [0u32; 6];
        for (output, value) in parameters.iter_mut().zip([
            source.addresses.prefix_len(),
            pairs,
            *width,
            columns,
            in_len,
            usize::from(need_zero),
        ]) {
            *output = u32::try_from(value)
                .map_err(|_| compute_error(invalid("RAM shape exceeds 32-bit indexing")))?;
        }
        let span = tracing::info_span!(
            "metal_ram_ra_dispatch",
            width,
            gpu_s = tracing::field::Empty
        );
        let _span = span.enter();
        if self.addresses.is_none() {
            self.addresses = Some(
                DeviceBuffer::from_slice(&self.gpu.device, source.addresses.prefix())
                    .map_err(compute_error)?,
            );
        }
        let addresses = self
            .addresses
            .as_ref()
            .ok_or_else(|| compute_error(invalid("missing RAM address upload")))?;
        let flat: Vec<_> = tables.iter().flatten().copied().collect();
        let tables = DeviceBuffer::from_slice(&self.gpu.device, &flat).map_err(compute_error)?;
        let e_in =
            DeviceBuffer::from_slice(&self.gpu.device, eq.e_in_current()).map_err(compute_error)?;
        let zeros = DeviceBuffer::<AkitaField>::zeroed(&self.gpu.device, zero_len)
            .map_err(compute_error)?;
        let mut partials = DeviceBuffer::<AkitaField>::zeroed(&self.gpu.device, output_len)
            .map_err(compute_error)?;
        let mut batch = Batch::new(&self.gpu.device).map_err(compute_error)?;
        // SAFETY: the checked prefix, table and equality extents cover every
        // read; absent addresses are zero selectors. The first full writer
        // precedes its consumer in the same serial batch. Every whole group
        // reaches each reduction barrier and owns distinct output cells.
        unsafe {
            batch
                .dispatch_unchecked(
                    zero_pipeline,
                    &[
                        Binding::buffer(addresses),
                        Binding::buffer(&tables),
                        Binding::buffer(&e_in),
                        Binding::buffer(&zeros),
                        Binding::value(&parameters),
                    ],
                    Grid::linear(zero_threads, THREADS),
                )
                .map_err(compute_error)?;
            batch
                .dispatch_unchecked(
                    message_pipeline,
                    &[
                        Binding::buffer(addresses),
                        Binding::buffer(&tables),
                        Binding::buffer(&e_in),
                        Binding::buffer(&partials),
                        Binding::value(&parameters),
                        Binding::buffer(&zeros),
                    ],
                    Grid::linear(message_threads, THREADS),
                )
                .map_err(compute_error)?;
        }
        let elapsed = batch.commit_and_wait().map_err(compute_error)?;
        let _ = span.record("gpu_s", elapsed.as_secs_f64());
        let mut totals = vec![AkitaField::zero(); columns + 1];
        for (group, values) in partials
            .read()
            .map_err(compute_error)?
            .chunks_exact(evaluations)
            .enumerate()
        {
            for (total, value) in totals.iter_mut().zip(values) {
                *total += eq.e_out_current()[group] * *value;
            }
        }
        #[cfg(test)]
        {
            self.widths |= *width;
        }
        eq.round()
            .ok_or(SumcheckError::InvalidEqRoundState { round })?
            .checked_toom(&totals[..columns], claim, round, || totals[columns])
            .map(Some)
    }

    fn round_with_cutoff(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        claim: AkitaField,
        minimum: usize,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if let Some(challenge) = bind {
            self.cpu.bind(challenge)?;
        }
        if let Some(message) = self.gpu_message(round, claim, minimum)? {
            return Ok(message);
        }
        self.addresses = None;
        self.cpu.message(round, claim)
    }
}

impl ProveRounds<AkitaField> for MetalRamRaKernel {
    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        self.round_with_cutoff(bind, round, claim, MIN_GPU_PREFIX)
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.addresses = None;
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalRamRaKernel {
    type Relation = RamRaVirtualization<AkitaField>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<RamRaVirtualizationOutputClaims<AkitaField>, SumcheckKernelError<AkitaField>> {
        self.cpu.output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<AkitaField, Self::Relation>,
        output_points: &SumcheckOutputPoints<AkitaField, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.cpu
            .validate_derived_tables(relation, input_points, output_points, challenges)
    }
}

fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "RAM RA virtualization".into(),
        reason: reason.into(),
    }
}

fn compute_error(error: MetalError) -> SumcheckError<AkitaField> {
    SumcheckError::Compute {
        backend: "Metal RAM RA",
        reason: error.to_string(),
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
