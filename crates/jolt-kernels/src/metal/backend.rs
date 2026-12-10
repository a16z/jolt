use std::sync::{Arc, Mutex, PoisonError};

use jolt_akita::{AkitaField, TraceOneHotCommitment};
use jolt_openings::{CommitmentScheme, GroupSetupMetadata, TransparentObjectSetup};

use super::bytecode_read_raf::BytecodeReadRafMetalConfig;
use super::instruction_claim_reduction::InstructionClaimReductionMetalConfig;
use super::instruction_input::InstructionInputMetalConfig;
use super::instruction_ra_virtualization::InstructionRaVirtualizationMetalConfig;
use super::instruction_read_raf::InstructionReadRafMetalConfig;
use super::ram_read_write::RamReadWriteMetalConfig;
use super::registers_read_write::RegistersReadWriteMetalConfig;
use super::rounds::MetalRoundScheduler;
use super::solinas::{MetalError, ProductTablesPool, SolinasMetal};
use super::spartan_outer::OuterRemainderMetalConfig;
use super::spartan_outer::{ColumnPool, HeadStart};
use super::spartan_product::ProductRemainderMetalConfig;
use crate::JoltBackend;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MetalConfig {
    pub registers_read_write: RegistersReadWriteMetalConfig,
    pub ram_read_write: RamReadWriteMetalConfig,
    pub instruction_claim_reduction: InstructionClaimReductionMetalConfig,
    pub instruction_input: InstructionInputMetalConfig,
    pub bytecode_read_raf: BytecodeReadRafMetalConfig,
    pub instruction_ra_virtualization: InstructionRaVirtualizationMetalConfig,
    pub instruction_read_raf: InstructionReadRafMetalConfig,
    pub spartan_product_remainder: ProductRemainderMetalConfig,
    pub spartan_outer_remainder: OuterRemainderMetalConfig,
}

#[derive(Clone)]
pub struct MetalBackend {
    pub(super) context: Arc<SolinasMetal>,
    pub(super) config: MetalConfig,
    pub(super) trace_cycles: Option<usize>,
    pub(super) outer_head_start: Arc<Mutex<Option<HeadStart>>>,
    pub(super) outer_workspace: ColumnPool,
    pub(super) product_tables_pool: ProductTablesPool,
    pub(super) aux_product_tables_pool: ProductTablesPool,
}

impl MetalBackend {
    pub fn production() -> Result<Self, MetalError> {
        static PRODUCTION: Mutex<Option<MetalBackend>> = Mutex::new(None);
        let mut cached = PRODUCTION.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(backend) = cached.as_ref() {
            return Ok(backend.clone());
        }
        let backend = Self::new_with_prewarm(&MetalConfig::default(), true)?;
        *cached = Some(backend.clone());
        Ok(backend)
    }

    pub fn new(config: MetalConfig) -> Result<Self, MetalError> {
        Self::new_with_prewarm(&config, false)
    }

    fn new_with_prewarm(
        config: &MetalConfig,
        background_prewarm: bool,
    ) -> Result<Self, MetalError> {
        let context = Arc::new(SolinasMetal::for_akita()?);
        if background_prewarm {
            context.defer_background_prewarm();
        } else {
            // Pipeline compilation belongs to backend construction, not to a proof.
            let pipelines = context.prewarm_pipelines();
            tracing::debug!(pipelines, "prewarmed Metal pipelines");
        }
        Ok(Self {
            context,
            config: *config,
            trace_cycles: None,
            outer_head_start: Arc::default(),
            outer_workspace: Arc::default(),
            product_tables_pool: ProductTablesPool::default(),
            aux_product_tables_pool: ProductTablesPool::default(),
        })
    }

    /// Announces the padded cycle count of the trace to prove.
    #[must_use]
    pub fn for_trace(mut self, cycles: usize) -> Self {
        self.trace_cycles = Some(cycles);
        self
    }

    pub fn config(&self) -> &MetalConfig {
        &self.config
    }
}

impl<PCS> JoltBackend<AkitaField, PCS>
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    /// The optimized CPU registry with Metal-accelerated family slots installed.
    pub fn metal() -> Result<Self, MetalError>
    where
        PCS: TraceOneHotCommitment + TransparentObjectSetup,
        PCS::ProverSetup: GroupSetupMetadata,
    {
        let metal = MetalBackend::production()?;
        Ok(Self::optimized().with_metal_compute(&metal))
    }

    /// [`Self::metal`] for a trace of `cycles` padded cycles, with the device
    /// storage that depends only on that size allocated here.
    pub fn metal_for_trace(cycles: usize) -> Result<Self, MetalError>
    where
        PCS: TraceOneHotCommitment + TransparentObjectSetup,
        PCS::ProverSetup: GroupSetupMetadata,
    {
        let metal = MetalBackend::production()?.for_trace(cycles);
        Ok(Self::optimized().with_metal_compute(&metal))
    }

    pub fn with_metal_compute(mut self, metal: &MetalBackend) -> Self {
        let proof_metal = MetalBackend {
            outer_head_start: Arc::default(),
            ..metal.clone()
        };
        let metal = &proof_metal;
        self.round_scheduler = Box::new(MetalRoundScheduler::new());
        super::booleanity::install(metal, &mut self);
        super::bytecode_read_raf::install(metal, &mut self);
        super::hamming_weight_claim_reduction::install(metal, &mut self);
        super::instruction_claim_reduction::install(metal, &mut self);
        super::instruction_input::install(metal, &mut self);
        super::instruction_ra_virtualization::install(metal, &mut self);
        super::instruction_read_raf::install(metal, &mut self);
        super::ram_output_check::install(metal, &mut self);
        super::ram_ra_claim_reduction::install(metal, &mut self);
        super::ram_raf_evaluation::install(metal, &mut self);
        super::ram_read_write::install(metal, &mut self);
        super::ram_val_check::install(metal, &mut self);
        super::registers_claim_reduction::install(metal, &mut self);
        super::registers_read_write::install(metal, &mut self);
        super::spartan_outer::install(metal, &mut self);
        super::spartan_product::install(metal, &mut self);
        super::spartan_shift::install(metal, &mut self);
        super::stage2_columns::install(metal, &mut self);
        self.metal = Some(proof_metal);
        self
    }

    /// Waits for work already submitted to the shared Metal queues.
    pub fn wait_for_pending_metal_commands(&self) -> Result<(), MetalError> {
        if let Some(metal) = &self.metal {
            metal.context.wait_for_pending_commands()?;
        }
        Ok(())
    }
}
