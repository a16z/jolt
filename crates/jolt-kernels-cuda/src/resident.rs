use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use jolt_cuda::{
    Context, ContextOptions, CudaError, DeviceBuffer, DeviceGang, GangService, Lane,
    ServiceFactory, ServiceHandle, Staging, TransferTally, Violation, WorkerId,
};
use jolt_kernels::{KernelError, ProofSession};
use jolt_riscv::JoltTraceRow;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows, RowSource};

use crate::abi::{ClaimReductionKernels, InitialKernels, RafKernels, ShiftKernels};
use crate::booleanity::{BooleanityRequest, BooleanityWorker};
use crate::bytecode::{AddressRequest, BytecodeWorker};
use crate::bytecode_cycle::CycleRequest;
use crate::claim_reduction::{Reduction, Scan};
use crate::hot::{Domain, HotWorker};
use crate::inc::IncRequest;
use crate::initial::InitialRequest;
use crate::input::{InputRequest, InputWorker};
use crate::lookup::LookupWorker;
use crate::one_hot::Kernels as OneHot;
use crate::output::{OutputRequest, OutputWorker};
use crate::precommitted::{PrecommittedRequest, PrecommittedWorker};
use crate::ra::{VirtualRequest, VirtualRows, VirtualWorker};
use crate::raf::RafRequest;
use crate::ram::RamFinal;
use crate::ram_ra::{RaRequest, RaWorker};
use crate::ram_rw::{RamRequest, RamWorker, ShardRow};
use crate::read_raf::{ReadRafRequest, ReadRafWorker};
use crate::reg_rw::{RegReply, RegRequest, RegWorker};
use crate::shift::Scan as ShiftScan;
use crate::slot::{device_error, Plan, TraceUse};
#[cfg(not(feature = "field-inline"))]
use crate::spartan::{Scan as SpartanScan, SpartanWorker};
use crate::value::{ValRequest, ValWorker};
use crate::Scalar;

pub(crate) struct Runtime {
    gang: Mutex<DeviceGang>,
    workers: usize,
    memory: ServiceHandle<Memory>,
    service: ServiceHandle<Worker>,
    next_id: AtomicU64,
}

struct Memory;

impl ServiceFactory for Memory {
    type Service = Self;
    fn create(&self, _: WorkerId, _: &Context) -> Result<Self, CudaError> {
        Ok(Memory)
    }
}

impl GangService for Memory {
    type Request = ();
    type Reply = u64;
    fn handle(&mut self, context: &Context, (): ()) -> Result<u64, CudaError> {
        Ok(context
            .free_memory()?
            .saturating_add(context.reusable_memory()?))
    }
}

struct Factory;

impl ServiceFactory for Factory {
    type Service = Worker;
    fn create(&self, _: WorkerId, context: &Context) -> Result<Worker, CudaError> {
        Ok(Worker {
            reductions: ClaimReductionKernels::load(context)?,
            shift: ShiftKernels::load(context)?,
            #[cfg(not(feature = "field-inline"))]
            spartan: SpartanWorker::load(context)?,
            initial: InitialKernels::load(context)?,
            precommitted: PrecommittedWorker::default(),
            input: InputWorker::load(context)?,
            bytecode: BytecodeWorker::load(context)?,
            hot: HotWorker::default(),
            booleanity: BooleanityWorker::load(context)?,
            lookup: LookupWorker::load(context)?,
            one_hot: OneHot::load(context)?,
            read_raf: ReadRafWorker::load(context)?,
            virtualization: VirtualWorker::load(context)?,
            reg_rw: RegWorker::load(context)?,
            ram_ra: RaWorker::default(),
            ram_rw: RamWorker::load(context)?,
            value: ValWorker::load(context)?,
            output: OutputWorker::load(context)?,
            final_ram: RamFinal::default(),
            raf: RafKernels::load(context)?,
            traces: HashMap::new(),
            staging: None,
        })
    }
}

pub(crate) enum CycleRows {
    Full(DeviceBuffer<u8>),
    Updates(DeviceBuffer<u8>),
}

impl CycleRows {
    const UPDATE_BYTES: usize = size_of::<[u64; 2]>();

    // Akita folds updates into bytecode. Once lookup and address columns
    // exist, its remaining stages never need the other trace fields.
    pub fn project(local: usize, lookup: bool) -> bool {
        cfg!(feature = "akita") && lookup && local >= 1 << 28
    }

    pub fn update_bytes(project: bool, live: usize) -> usize {
        if project {
            live * Self::UPDATE_BYTES
        } else {
            0
        }
    }

    pub fn full(&self) -> Result<&DeviceBuffer<u8>, CudaError> {
        match self {
            Self::Full(rows) => Ok(rows),
            Self::Updates(_) => Err(CudaError::Contract {
                operation: "raw trace requested after bytecode projection",
                violation: Violation::MissingAllocation,
            }),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Full(rows) => rows.len() / size_of::<JoltTraceRow>(),
            Self::Updates(updates) => updates.len() / Self::UPDATE_BYTES,
        }
    }
}

struct Worker {
    reductions: ClaimReductionKernels<Scalar>,
    shift: ShiftKernels<Scalar>,
    #[cfg(not(feature = "field-inline"))]
    spartan: SpartanWorker,
    initial: InitialKernels<Scalar>,
    precommitted: PrecommittedWorker,
    input: InputWorker,
    bytecode: BytecodeWorker,
    hot: HotWorker,
    booleanity: BooleanityWorker,
    lookup: LookupWorker,
    one_hot: OneHot,
    read_raf: ReadRafWorker,
    virtualization: VirtualWorker,
    reg_rw: RegWorker,
    ram_ra: RaWorker,
    ram_rw: RamWorker,
    value: ValWorker,
    output: OutputWorker,
    final_ram: RamFinal,
    raf: RafKernels<Scalar>,
    traces: HashMap<u64, CycleRows>,
    staging: Option<Staging>,
}

enum Request {
    Upload {
        rows: RandomAccessRows,
        range: Range<usize>,
    },
    Reduction(Reduction, Scan),
    Shift(ShiftScan),
    #[cfg(not(feature = "field-inline"))]
    Spartan(SpartanScan),
    Input(InputRequest),
    Hot(Domain),
    Booleanity(BooleanityRequest),
    Lookup,
    ReadRaf(ReadRafRequest),
    InstructionRa(VirtualRequest),
    RamVirtual(VirtualRequest),
    BytecodeAddress(AddressRequest),
    BytecodeCycle(CycleRequest),
    Reg(RegRequest),
    Ram(RamRequest),
    GatherRam(Scalar),
    Output(OutputRequest),
    Idle,
    Raf(RafRequest),
    Initial(InitialRequest),
    Precommitted(PrecommittedRequest),
    Value(ValRequest),
    Inc(IncRequest),
    RamRa(RaRequest),
    Release,
}

pub(crate) enum Reply {
    Reg(RegReply),
    Tables(u64),
    Scalars(Vec<Scalar>),
    RamRow(ShardRow),
    RamCount(usize),
    InvalidRamAddress,
    InvalidHotRow,
}

impl GangService for Worker {
    type Request = (u64, Request);
    type Reply = (Reply, TransferTally);

    fn handle(
        &mut self,
        context: &Context,
        (id, request): Self::Request,
    ) -> Result<Self::Reply, CudaError> {
        let result = match request {
            Request::Upload { rows, range } => {
                let buffer = self.upload(context, rows, range)?;
                let count = self.ram_rw.count(context.stream(Lane::Compute), &buffer)?;
                let _ = self.traces.insert(id, CycleRows::Full(buffer));
                return Ok((Reply::RamCount(count), context.take_transfers()));
            }
            Request::Reduction(reduction, scan) => {
                self.reductions
                    .scan(context, Self::rows(&self.traces, id)?, reduction, scan)?
            }
            Request::Initial(request) => self.initial.evaluate(context, request)?,
            Request::Precommitted(request) => {
                self.precommitted
                    .handle(context, id, &self.bytecode.kernels, request)?
            }
            Request::Output(request) => self.output.scan(context, id, &self.final_ram, request)?,
            Request::Raf(scan) => self
                .raf
                .scan(context, Self::rows(&self.traces, id)?, scan)?,
            Request::Value(scan) => self.value.scan(
                context,
                id,
                Self::rows(&self.traces, id)?,
                &mut self.reg_rw,
                scan,
            )?,
            Request::Inc(scan) => {
                self.reductions
                    .scan_inc(context, Self::rows(&self.traces, id)?, scan)?
            }
            Request::RamRa(scan) => self.ram_ra.scan(
                context,
                id,
                Self::rows(&self.traces, id)?,
                &self.reductions,
                &mut self.ram_rw,
                scan,
            )?,
            Request::Booleanity(scan) => self.booleanity.handle(
                context,
                id,
                &self.one_hot,
                self.hot.get(id)?,
                self.lookup.get(id)?,
                scan,
            )?,
            Request::Hot(domain) => {
                if !self.hot.ensure(
                    context,
                    id,
                    self.traces.get(&id).ok_or_else(Self::missing_trace)?,
                    &self.lookup.kernels,
                    &mut self.ram_rw,
                    domain,
                )? {
                    return Ok((Reply::InvalidHotRow, context.take_transfers()));
                }
                Vec::new()
            }
            Request::Lookup => {
                let tables = self.lookup.ensure(
                    context,
                    id,
                    Self::rows(&self.traces, id)?,
                    &mut self.hot,
                )?;
                return Ok((Reply::Tables(tables), context.take_transfers()));
            }
            Request::BytecodeCycle(request) => self.bytecode.cycle(
                context,
                id,
                self.traces.get(&id).ok_or_else(Self::missing_trace)?,
                self.hot.get(id)?,
                &self.one_hot,
                request,
            )?,
            Request::BytecodeAddress(request) => self.bytecode.address(
                context,
                id,
                self.traces.get_mut(&id).ok_or_else(Self::missing_trace)?,
                self.hot.get(id)?,
                request,
            )?,
            Request::InstructionRa(request) => self.virtualization.handle(
                context,
                id,
                VirtualRows::Instruction(self.lookup.get(id)?),
                &self.one_hot,
                request,
            )?,
            Request::RamVirtual(request) => self.virtualization.handle(
                context,
                id,
                VirtualRows::Ram(self.hot.get(id)?),
                &self.one_hot,
                request,
            )?,
            Request::ReadRaf(request) => {
                self.read_raf
                    .handle(context, id, self.lookup.get(id)?, request)?
            }
            Request::Input(scan) => {
                self.input
                    .scan(context, id, Self::rows(&self.traces, id)?, scan)?
            }
            #[cfg(not(feature = "field-inline"))]
            Request::Spartan(scan) => {
                self.spartan
                    .scan(context, id, Self::rows(&self.traces, id)?, scan)?
            }
            Request::Shift(scan) => {
                self.shift
                    .scan(context, Self::rows(&self.traces, id)?, scan)?
            }
            Request::Reg(request) => {
                let reply =
                    self.reg_rw
                        .handle(context, id, Self::rows(&self.traces, id)?, request)?;
                return Ok((Reply::Reg(reply), context.take_transfers()));
            }
            Request::Ram(request) => {
                let reply = self.ram_rw.handle(
                    context,
                    id,
                    Self::rows(&self.traces, id)?,
                    &mut self.final_ram,
                    request,
                )?;
                return Ok((reply, context.take_transfers()));
            }
            Request::GatherRam(bind) => {
                let row = self.ram_rw.gather(context, id, bind)?;
                return Ok((Reply::RamRow(row), context.take_transfers()));
            }
            Request::Idle => Vec::new(),
            Request::Release => {
                self.reg_rw.release(id);
                self.ram_ra.release(id);
                self.ram_rw.release(id);
                self.value.release(id);
                #[cfg(not(feature = "field-inline"))]
                self.spartan.release(id);
                self.input.release(id);
                self.bytecode.release(id);
                self.precommitted.release(id);
                self.read_raf.release(id);
                self.virtualization.release(id);
                self.lookup.release(id);
                self.booleanity.release(id);
                self.hot.release(id);
                self.output.release(id);
                self.final_ram.release(id);
                let _ = self.traces.remove(&id);
                Vec::new()
            }
        };
        Ok((Reply::Scalars(result), context.take_transfers()))
    }
}

impl Worker {
    fn missing_trace() -> CudaError {
        CudaError::Contract {
            operation: "resident trace lookup",
            violation: Violation::MissingAllocation,
        }
    }

    fn rows(traces: &HashMap<u64, CycleRows>, id: u64) -> Result<&DeviceBuffer<u8>, CudaError> {
        traces.get(&id).ok_or_else(Self::missing_trace)?.full()
    }

    fn upload(
        &mut self,
        context: &Context,
        rows: RandomAccessRows,
        range: Range<usize>,
    ) -> Result<DeviceBuffer<u8>, CudaError> {
        let stream = context.stream(Lane::Transfer);
        let bytes = range.len() * size_of::<JoltTraceRow>();
        let mut buffer = DeviceBuffer::alloc(stream, bytes)?;
        const STAGE_BYTES: usize = 4 << 20;
        if let Some(stage) = NonZeroUsize::new(bytes.min(STAGE_BYTES)) {
            // Only a full-sized staging is kept, so the one a small upload
            // allocates cannot throttle later uploads. A kept one serves
            // uploads of every size.
            let (mut staging, keep) = match self.staging.take() {
                Some(staging) => (staging, true),
                None => (Staging::new(context, stage)?, stage.get() == STAGE_BYTES),
            };
            let mut copied = Ok(0);
            let count = range.len();
            rows.visit_chunks(range, count, &mut |chunk, _, _| {
                if let Ok(offset) = copied {
                    let chunk = bytemuck::must_cast_slice(chunk);
                    copied = buffer
                        .copy_in_staged(stream, offset, chunk, &mut staging)
                        .map(|()| offset + chunk.len());
                }
                Ok(())
            })
            .map_err(|_| CudaError::Contract {
                operation: "trace shard",
                violation: Violation::LengthMismatch {
                    from: rows.physical_cycles(),
                    to: count,
                },
            })?;
            let from = copied?;
            if from != bytes {
                return Err(CudaError::Contract {
                    operation: "trace upload",
                    violation: Violation::LengthMismatch { from, to: bytes },
                });
            }
            if keep {
                self.staging = Some(staging);
            }
        }
        buffer.hand_to(Lane::Compute)?;
        Ok(buffer)
    }
}

impl Runtime {
    pub fn new(devices: &[u32], options: &ContextOptions) -> Result<Self, CudaError> {
        let mut gang = DeviceGang::new(devices, options)?;
        Ok(Self {
            memory: gang.install(Memory)?,
            service: gang.install(Factory)?,
            gang: Mutex::new(gang),
            workers: devices.len(),
            next_id: AtomicU64::new(0),
        })
    }

    pub fn check_active(&self) -> Result<(), CudaError> {
        self.gang
            .lock()
            .map_err(|_| CudaError::GangRetired)?
            .check_active()
    }

    pub fn allocation_capacity(&self) -> Result<Vec<u64>, CudaError> {
        self.gang
            .lock()
            .map_err(|_| CudaError::GangRetired)?
            .wave(&self.memory, vec![(); self.workers])
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Upload {
    bytes: usize,
    ram_counts: Vec<usize>,
}

/// Device allocations stay on their owning worker. An id names a live
/// session, so interleaved proofs on the same backend cannot alias rows.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ResidentTrace {
    pub cycles: usize,
    upload: OnceLock<Upload>,
    pub lookup: OnceLock<u64>,
    pub hot: OnceLock<()>,
    id: u64,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    runtime: Arc<Runtime>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    transfers: Mutex<TransferTally>,
}

impl ResidentTrace {
    pub fn acquire(
        runtime: &Arc<Runtime>,
        session: &mut ProofSession,
        plan: Plan,
    ) -> Result<Arc<Self>, KernelError<Scalar>> {
        let trace = if let Some(trace) = session.state::<Arc<Self>>() {
            trace.check_domain(runtime, plan.rows.cycles())?;
            Arc::clone(trace)
        } else {
            let trace = Arc::new(Self {
                cycles: plan.rows.cycles(),
                upload: OnceLock::new(),
                lookup: OnceLock::new(),
                hot: OnceLock::new(),
                id: runtime.next_id.fetch_add(1, Ordering::Relaxed),
                runtime: Arc::clone(runtime),
                transfers: Mutex::default(),
            });
            session.park(Arc::clone(&trace));
            trace
        };
        // The first admitted slot may only need an address table. Keep
        // its transfer tally but defer the row upload until a scan needs it.
        if plan.trace == TraceUse::AddressOnly || trace.uploaded() {
            return Ok(trace);
        }
        let requests = plan.shards.into_iter().map(|shard| Request::Upload {
            rows: plan.rows.clone(),
            range: shard.range,
        });
        // Sparse RAM admission needs the support size before any slot work.
        let ram_counts = tracing::info_span!("ResidentTrace::upload")
            .in_scope(|| trace.dispatch(requests))
            .map_err(device_error)?
            .into_iter()
            .map(|reply| match reply {
                Reply::RamCount(count) => Ok(count),
                _ => Err(KernelError::InvariantViolation {
                    reason: "missing RAM count in CUDA upload reply",
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let _ = trace.upload.set(Upload {
            bytes: plan.rows.physical_cycles() * size_of::<JoltTraceRow>(),
            ram_counts,
        });
        Ok(trace)
    }

    pub(crate) fn uploaded(&self) -> bool {
        self.upload.get().is_some()
    }

    pub(crate) fn ram_counts(&self) -> Option<&[usize]> {
        self.upload.get().map(|upload| upload.ram_counts.as_slice())
    }

    pub fn workers(&self) -> usize {
        self.runtime.workers
    }

    pub fn scan(
        &self,
        reduction: Reduction,
        scans: impl Iterator<Item = Scan>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(|scan| Request::Reduction(reduction, scan)))
    }

    pub fn shift(
        &self,
        scans: impl Iterator<Item = ShiftScan>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Shift))
    }

    #[cfg(not(feature = "field-inline"))]
    pub fn spartan(
        &self,
        scans: impl Iterator<Item = SpartanScan>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Spartan))
    }

    pub fn booleanity(
        &self,
        scans: impl Iterator<Item = BooleanityRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Booleanity))
    }

    pub fn raf(
        &self,
        scans: impl Iterator<Item = RafRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Raf))
    }

    pub fn inc(
        &self,
        scans: impl Iterator<Item = IncRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Inc))
    }

    pub fn ram_ra(
        &self,
        scans: impl Iterator<Item = RaRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::RamRa))
    }

    pub fn value(
        &self,
        scans: impl Iterator<Item = ValRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Value))
    }

    pub fn ensure_hot(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<(), KernelError<Scalar>> {
        let domain = Domain::new(witness)?;
        for reply in self
            .dispatch((0..self.workers()).map(|_| Request::Hot(domain)))
            .map_err(device_error)?
        {
            match reply {
                Reply::Scalars(values) if values.is_empty() => {}
                Reply::InvalidHotRow => {
                    return Err(KernelError::InvariantViolation {
                        reason: "row outside the RAM or bytecode address domain",
                    })
                }
                _ => {
                    return Err(KernelError::InvariantViolation {
                        reason: "unexpected one-hot worker response",
                    })
                }
            }
        }
        let _ = self.hot.set(());
        Ok(())
    }

    pub fn ensure_lookup(&self) -> Result<u64, CudaError> {
        if let Some(&tables) = self.lookup.get() {
            return Ok(tables);
        }
        let tables = self
            .dispatch((0..self.workers()).map(|_| Request::Lookup))?
            .into_iter()
            .try_fold(0, |mask, reply| match reply {
                Reply::Tables(tables) => Ok(mask | tables),
                _ => Err(CudaError::Contract {
                    operation: "instruction lookup tables",
                    violation: Violation::MissingAllocation,
                }),
            })?;
        let _ = self.lookup.set(tables);
        Ok(tables)
    }

    pub fn bytecode_cycle(
        &self,
        requests: impl Iterator<Item = CycleRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::BytecodeCycle))
    }

    pub fn bytecode_address(
        &self,
        requests: impl Iterator<Item = AddressRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::BytecodeAddress))
    }

    pub fn instruction_ra(
        &self,
        requests: impl Iterator<Item = VirtualRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::InstructionRa))
    }

    pub fn ram_virtual(
        &self,
        requests: impl Iterator<Item = VirtualRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::RamVirtual))
    }

    pub fn read_raf(
        &self,
        requests: impl Iterator<Item = ReadRafRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::ReadRaf))
    }

    pub fn input(
        &self,
        scans: impl Iterator<Item = InputRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Input))
    }

    pub fn initial(
        &self,
        requests: impl Iterator<Item = InitialRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(requests.map(Request::Initial))
    }

    pub fn precommitted(&self, request: PrecommittedRequest) -> Result<Vec<Scalar>, CudaError> {
        self.first(Request::Precommitted(request))
    }

    pub fn output(&self, request: OutputRequest) -> Result<Vec<Scalar>, CudaError> {
        self.first(Request::Output(request))
    }

    pub fn reg_rw(
        &self,
        requests: impl Iterator<Item = RegRequest>,
    ) -> Result<Vec<RegReply>, CudaError> {
        self.dispatch(requests.map(Request::Reg))?
            .into_iter()
            .map(|reply| match reply {
                Reply::Reg(result) => Ok(result),
                _ => Err(CudaError::Contract {
                    operation: "register worker reply",
                    violation: Violation::MissingAllocation,
                }),
            })
            .collect()
    }

    fn check_domain(&self, runtime: &Runtime, cycles: usize) -> Result<(), KernelError<Scalar>> {
        if !std::ptr::eq(runtime, self.runtime.as_ref()) || self.cycles != cycles {
            return Err(KernelError::InvariantViolation {
                reason: "resident trace belongs to another gang or domain",
            });
        }
        Ok(())
    }

    pub fn start_ram(
        &self,
        scans: impl Iterator<Item = RamRequest>,
        words: usize,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        let replies = self
            .dispatch(scans.map(Request::Ram))
            .map_err(device_error)?;
        if replies
            .iter()
            .any(|reply| matches!(reply, Reply::InvalidRamAddress))
        {
            return Err(KernelError::InvariantViolation {
                reason: "RAM access address remapped beyond ram_K",
            });
        }
        match replies.into_iter().next() {
            Some(Reply::Scalars(image)) if image.len() == words => Ok(image),
            _ => Err(KernelError::InvariantViolation {
                reason: "missing final RAM image",
            }),
        }
    }

    pub fn ram(
        &self,
        scans: impl Iterator<Item = RamRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.wave(scans.map(Request::Ram))
    }

    pub fn ram_first(&self, request: RamRequest) -> Result<Vec<Scalar>, CudaError> {
        self.first(Request::Ram(request))
    }

    pub fn gather_ram(&self, bind: Scalar) -> Result<Vec<ShardRow>, CudaError> {
        self.dispatch((0..self.workers()).map(|_| Request::GatherRam(bind)))?
            .into_iter()
            .map(|reply| match reply {
                Reply::RamRow(row) => Ok(row),
                Reply::Scalars(_)
                | Reply::Reg(_)
                | Reply::RamCount(_)
                | Reply::Tables(_)
                | Reply::InvalidRamAddress
                | Reply::InvalidHotRow => Err(CudaError::Contract {
                    operation: "RAM shard gather",
                    violation: Violation::MissingAllocation,
                }),
            })
            .collect()
    }

    fn first(&self, request: Request) -> Result<Vec<Scalar>, CudaError> {
        self.wave(std::iter::once(request).chain((1..self.workers()).map(|_| Request::Idle)))?
            .into_iter()
            .next()
            .ok_or(CudaError::Contract {
                operation: "worker zero reply",
                violation: Violation::MissingAllocation,
            })
    }

    fn wave(&self, requests: impl Iterator<Item = Request>) -> Result<Vec<Vec<Scalar>>, CudaError> {
        self.dispatch(requests)?
            .into_iter()
            .map(|reply| match reply {
                Reply::Scalars(values) => Ok(values),
                Reply::RamRow(_)
                | Reply::Reg(_)
                | Reply::RamCount(_)
                | Reply::Tables(_)
                | Reply::InvalidRamAddress
                | Reply::InvalidHotRow => Err(CudaError::Contract {
                    operation: "scalar worker reply",
                    violation: Violation::MissingAllocation,
                }),
            })
            .collect()
    }

    fn dispatch(&self, requests: impl Iterator<Item = Request>) -> Result<Vec<Reply>, CudaError> {
        let requests = requests.map(|request| (self.id, request)).collect();
        let replies = self
            .runtime
            .gang
            .lock()
            .map_err(|_| CudaError::GangRetired)?
            .wave(&self.runtime.service, requests)?;
        let mut tally = self.transfers.lock().map_err(|_| CudaError::GangRetired)?;
        let mut values = Vec::with_capacity(self.workers());
        for (result, transfers) in replies {
            tally.merge(transfers);
            values.push(result);
        }
        Ok(values)
    }
}

impl Drop for ResidentTrace {
    fn drop(&mut self) {
        if let Err(error) = self.wave((0..self.workers()).map(|_| Request::Release)) {
            tracing::error!(%error, "failed to release CUDA trace");
        }
        if let Ok(tally) = self.transfers.get_mut() {
            let h2d = tally.host_to_device;
            let d2h = tally.device_to_host;
            tracing::info!(
                cuda_trace_bytes = self.upload.get().map_or(0, |x| x.bytes),
                h2d_count = h2d.count,
                h2d_bytes = h2d.bytes,
                h2d_ns = h2d.wall.as_nanos() as u64,
                d2h_count = d2h.count,
                d2h_bytes = d2h.bytes,
                d2h_ns = d2h.wall.as_nanos() as u64,
                "cuda_transfers"
            );
        }
    }
}
