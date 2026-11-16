use jolt_akita::AkitaField;
use jolt_metal::runtime::{BufferHeap, Device};
use jolt_metal::MetalError;
use jolt_openings::CommitmentScheme;
use jolt_sumcheck::SequentialRounds;
use std::sync::Arc;
use std::thread::Builder;

#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::instruction_rows::{
    BytecodePcBound, InstructionCycleRow, PendingInstructionRows, PendingRows,
};
use crate::optimized::booleanity::metal::MetalBooleanity;
use crate::optimized::bytecode_read_raf::metal::{
    launch_early_increments, EarlyBytecodeIncrements, MetalBytecodeReadRafAddress,
};
use crate::optimized::instruction_ra_virtualization::metal::MetalInstructionRa;
use crate::optimized::instruction_read_raf::metal::{launch_early_scan, MetalInstructionReadRaf};
use crate::optimized::metal_histograms::MetalHistogramAddress;
use crate::optimized::ram_ra_virtualization::metal::MetalRamRa;
#[cfg(feature = "parallel")]
use crate::optimized::ram_read_write::metal::EarlyRamSequence;
use crate::optimized::ram_read_write::metal::MetalRamReadWrite;
#[cfg(feature = "parallel")]
use crate::optimized::ram_trace::EarlyRamValues;
use crate::optimized::ram_trace::RamCycleRecords;
use crate::optimized::ram_val_check::metal::MetalRamVal;
use crate::optimized::registers_claim_reduction::metal::MetalRegistersClaimReduction;
use crate::optimized::registers_read_write::metal::{
    EarlyRegisterColumns, MetalRegistersReadWrite,
};
use crate::optimized::spartan_outer::metal::EarlyOuterCapture;
use crate::optimized::spartan_product::metal::MetalProductUniskip;
use crate::{
    CommitWitness, JoltBackend, KernelError, ProofSession, WitnessCommitRequest, WitnessCommitment,
};
#[cfg(feature = "parallel")]
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_witness::JoltWitnessPlane;

mod host_overlap;
mod trace_compute;
pub use trace_compute::MetalTraceCompute;

/// Tells the Metal kernels that the prover finished `stage` (its boundary
/// label), so setup a later stage needs can start beside the next one.
pub fn stage_finished(stage: &str, session: &ProofSession) {
    // Stage 1 is device-bound; a RAM-heavy trace's stage 2 opens with its
    // value columns.
    #[cfg(feature = "parallel")]
    if stage == "stage0" {
        EarlyRamValues::<AkitaField>::launch(session);
    }
    // Stage 4 keeps the device busy and leaves the host mostly idle. Stage 3's
    // host rounds would compete with the build, so it starts after them.
    if stage == "stage3" {
        launch_early_scan(session);
    }
    // Stage 5 is device-bound as well; stage 6a opens with these increments.
    if stage == "stage4" {
        launch_early_increments(session);
    }
}

impl<PCS: CommitmentScheme<Field = AkitaField>> JoltBackend<AkitaField, PCS> {
    /// Use Metal for admitted Jolt kernels, including lazy RAM RA messages.
    /// The commitment slot shares the canonical CPU instruction projection and
    /// overlaps native Outer capture with commitment before publishing its carry.
    /// Compiles the shaders before any proof starts; device/setup errors are
    /// returned to the caller rather than silently selecting the CPU backend.
    pub fn with_metal_compute(mut self) -> Result<Self, MetalError> {
        let mut registers = MetalRegistersReadWrite::new()?;
        self.registers_val_evaluation = Box::new(registers.value_evaluation()?);
        let register_columns = registers.early_columns();
        self.registers_read_write = Box::new(registers);
        let ram = MetalRamVal::new()?;
        let ram_rw = MetalRamReadWrite::new()?;
        self.ram_raf_evaluation = Box::new(ram_rw.raf());
        #[cfg(feature = "parallel")]
        let ram_sequence = ram_rw.early_sequence();
        self.ram_read_write = Box::new(ram_rw);
        self.ram_val_check = Box::new(ram);
        let operands = MetalProductUniskip::new()?;
        let outer = operands.outer()?;
        let bytecode = MetalBytecodeReadRafAddress::new()?;
        self.commit = Box::new(SharedInstructionCommit {
            inner: self.commit,
            byte_limit: 6 << 30,
            outer: outer.early_capture(),
            register_columns,
            bytecode_increments: bytecode.early_increments(),
            #[cfg(feature = "parallel")]
            ram_sequence,
        });
        self.spartan_shift = Box::new(outer.shift()?);
        self.spartan_outer_uniskip = Box::new(outer);
        let read_raf = MetalInstructionReadRaf::new()?;
        let mut claim_reduction = operands.claim_reduction();
        claim_reduction.1 = Some(read_raf.early());
        self.instruction_claim_reduction = Box::new(claim_reduction);
        self.instruction_input = Box::new(operands.input()?);
        self.registers_claim_reduction = Box::new(MetalRegistersClaimReduction::new()?);
        self.spartan_product_uniskip = Box::new(operands);
        self.instruction_read_raf = Box::new(read_raf);
        self.instruction_ra_virtualization = Box::new(MetalInstructionRa::new()?);
        self.ram_ra_virtualization = Box::new(MetalRamRa::new()?);
        self.booleanity_cycle = Box::new(MetalBooleanity::new()?);
        let histograms = MetalHistogramAddress::new()?;
        self.hamming_weight_claim_reduction = Box::new(histograms.hamming());
        self.booleanity_address = Box::new(histograms);
        self.bytecode_read_raf_cycle = Box::new(bytecode.cycle());
        self.bytecode_read_raf_address = Box::new(bytecode);
        // Metal members share device rows and buffers under locks they hold
        // across their host work, so the host backend's scheduler, which runs
        // a round's members on the pool at once, deadlocks them: a member
        // waiting on the pool inside such a lock steals the member that wants
        // it. Only `HostOverlap` runs members side by side, and only those
        // that admit it.
        self.round_scheduler = if std::env::var("JOLT_METAL_HOST_OVERLAP").as_deref() == Ok("1") {
            Box::new(host_overlap::HostOverlap::default())
        } else {
            Box::new(SequentialRounds)
        };
        Ok(self)
    }
}

/// Publishes "no rows" when a collection ends without having published its
/// rows, a panic included, so nothing waits for rows that will not come.
struct PublishOnExit(PendingRows);

impl Drop for PublishOnExit {
    fn drop(&mut self) {
        self.0.publish(None);
    }
}

/// Keep the early CPU projection bounded independently of the GPU selector
/// cache. Six GiB admits the five-GiB T27 rows and declines larger projections.
struct SharedInstructionCommit<PCS: CommitmentScheme<Field = AkitaField>> {
    inner: Box<dyn CommitWitness<AkitaField, PCS>>,
    byte_limit: u64,
    outer: EarlyOuterCapture,
    register_columns: EarlyRegisterColumns,
    bytecode_increments: EarlyBytecodeIncrements,
    #[cfg(feature = "parallel")]
    ram_sequence: EarlyRamSequence,
}

impl<PCS: CommitmentScheme<Field = AkitaField>> CommitWitness<AkitaField, PCS>
    for SharedInstructionCommit<PCS>
{
    fn commit_witness(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        request: WitnessCommitRequest<'_, PCS>,
    ) -> Result<WitnessCommitment<PCS>, KernelError<AkitaField>> {
        let cycles = 1usize << request.shape().log_t;
        if let Some(carry) = self.bytecode_increments.carry() {
            session.park(carry);
        }
        let Some(capture) = self.outer.prepare(witness, request.shape().log_t) else {
            InstructionCycleRow::prepare_for_commit(session, witness, cycles, self.byte_limit)?;
            return self.inner.commit_witness(session, witness, request);
        };
        // The rows later stages share are collected beside the trace
        // commitment, not in front of it: until they are published the
        // commitment packs its windows straight from the witness.
        // `JOLT_METAL_LATE_ROWS=0` collects them first, as before.
        let collection = if std::env::var("JOLT_METAL_LATE_ROWS").as_deref() == Ok("0") {
            InstructionCycleRow::prepare_for_commit(session, witness, cycles, self.byte_limit)?;
            None
        } else {
            InstructionCycleRow::commit_source(session, witness, cycles, self.byte_limit)?
        };
        let pending = collection.as_ref().map(|_| PendingRows::default());
        if let Some(pending) = &pending {
            session.park(PendingInstructionRows(pending.clone()));
        }
        let parent = tracing::Span::current();
        let walks = CommitWalks::new();
        let walks = &walks;
        std::thread::scope(|scope| {
            let rows_worker = collection.zip(pending).map(|((source, bytes), pending)| {
                let rows_parent = parent.clone();
                let published = PublishOnExit(pending.clone());
                let worker = Builder::new()
                    .name("jolt-instruction-rows".into())
                    .spawn_scoped(scope, move || {
                        walks.rows(|| {
                            let rows = rows_parent.in_scope(|| {
                                InstructionCycleRow::collect_for_commit(witness, cycles, bytes)
                            })?;
                            published.0.publish(Some(&rows));
                            // Off the commitment's path: the rows are published.
                            let pc_bound = BytecodePcBound::of(&rows);
                            Ok::<_, KernelError<AkitaField>>((rows, source, pc_bound))
                        })
                    });
                if worker.is_err() {
                    pending.publish(None);
                }
                worker
            });
            let mut capture = Some(capture);
            let mut worker = None;
            let mut ram = None;
            let register_columns = &self.register_columns;
            let mut start = || {
                if let Some(capture) = capture.take() {
                    let outer_parent = parent.clone();
                    worker = Some(
                        Builder::new()
                            .name("jolt-outer-capture".into())
                            .spawn_scoped(scope, move || {
                                walks.others(|| {
                                    outer_parent.in_scope(|| {
                                        let captured = capture.capture()?;
                                        // The register columns stage 4 opens with
                                        // are a pass over the rows just captured.
                                        // If it fails, stage 4 repeats and reports it.
                                        let columns = captured.as_ref().and_then(|source| {
                                            register_columns
                                                .collect(witness, cycles, source.core())
                                                .ok()
                                                .flatten()
                                        });
                                        Ok::<_, KernelError<AkitaField>>((captured, columns))
                                    })
                                })
                            }),
                    );
                    // The host is mostly idle while the device commits the
                    // trace, so the RAM columns stage 2 opens with are
                    // collected now. A failed spawn leaves that to stage 2.
                    let ram_parent = parent.clone();
                    ram = Builder::new()
                        .name("jolt-ram-records".into())
                        .spawn_scoped(scope, move || {
                            walks.others(|| {
                                ram_parent.in_scope(|| {
                                    RamCycleRecords::collect_from::<AkitaField>(witness, cycles)
                                })
                            })
                        })
                        .ok();
                }
            };
            // The backend notifies when the trace commitment starts. Keep its
            // non-Sync implementation and mutable session here; join on errors too.
            let request = request.with_trace_commit_start(&mut start)?;
            #[cfg(feature = "parallel")]
            let request = request.with_increment_pool(walks.increments.as_ref());
            let committed = self.inner.commit_witness(session, witness, request);
            drop(session.take::<PendingInstructionRows>());
            let rows = match rows_worker {
                Some(Ok(worker)) => Some(
                    worker
                        .join()
                        .map_err(|_| KernelError::InvariantViolation {
                            reason: "instruction row worker panicked",
                        })
                        .and_then(|result| result),
                ),
                // A failed spawn published no rows; later stages collect them.
                Some(Err(_)) | None => None,
            };
            let captured = {
                let _span = tracing::info_span!("metal_outer_capture_join").entered();
                match worker {
                    Some(Ok(worker)) => worker
                        .join()
                        .map_err(|_| KernelError::InvariantViolation {
                            reason: "Outer capture worker panicked",
                        })
                        .and_then(|result| result),
                    Some(Err(_)) | None => Ok((None, None)),
                }
            };
            let committed = committed?;
            if let Some(rows) = rows {
                let (rows, source, pc_bound) = rows?;
                InstructionCycleRow::park_prepared(session, rows, source);
                session.park(pc_bound);
            }
            let (source, columns) = captured?;
            if let Some(source) = source {
                session.park(source);
            }
            if let Some(columns) = columns {
                session.park(columns);
            }
            // A collection that failed reports its error when stage 2 repeats it.
            if let Some(Ok(Ok(Some(collected)))) = ram.map(|worker| worker.join()) {
                #[cfg(feature = "parallel")]
                if let Some(early) = collected.early_values::<AkitaField>() {
                    // The device sequence stage 2 opens with is a pass over
                    // the columns this job collects.
                    let addresses = witness.shape(JoltPolynomialId::Virtual(
                        JoltVirtualPolynomial::RamValFinal,
                    ));
                    session.park(match addresses {
                        Ok(shape) => early.with_resident(self.ram_sequence.build(shape.rows())),
                        Err(_) => early,
                    });
                }
                collected.park(session);
            }
            Ok(committed)
        })
    }
}

/// Where the passes over the trace that run beside the trace commitment do
/// their parallel work.
///
/// The commitment's own host work is small, but the device waits on all of
/// it: window packing, the key upload, and Metal's submission thread, which
/// runs below default priority. With every core taken by these passes each
/// of those waits for one, and the device idles a few milliseconds per
/// window. The passes therefore run on pools that together take half of the
/// cores. The instruction rows gate the increment commitment, which should
/// not outlast the trace commitment, so they get a pool to themselves; the
/// other passes are due when the stage ends and share the second. The
/// increment commitment's own host passes start when the rows are done; on
/// a narrow third pool they neither hold the other passes back nor take
/// every core, and that commitment still ends before the trace's.
/// `JOLT_METAL_COMMIT_WALK_THREADS=rows,others,increments` overrides the
/// widths, and a zero keeps those passes on the caller's pool.
struct CommitWalks {
    rows: Option<WalkPool>,
    others: Option<WalkPool>,
    #[cfg(feature = "parallel")]
    increments: Option<WalkPool>,
}

#[cfg(feature = "parallel")]
type WalkPool = ThreadPool;
/// Without threads there is no pool, and every pass runs on the caller.
#[cfg(not(feature = "parallel"))]
type WalkPool = std::convert::Infallible;

impl CommitWalks {
    fn new() -> Self {
        #[cfg(feature = "parallel")]
        {
            let requested = std::env::var("JOLT_METAL_COMMIT_WALK_THREADS").ok();
            let cores = rayon::current_num_threads();
            let pool = |index: usize, default: usize| {
                let threads = requested
                    .as_deref()
                    .and_then(|widths| widths.split(',').nth(index)?.trim().parse().ok())
                    .unwrap_or(default);
                (threads > 0)
                    .then(|| ThreadPoolBuilder::new().num_threads(threads).build().ok())
                    .flatten()
            };
            Self {
                rows: pool(0, cores.div_ceil(6)),
                others: pool(1, cores.div_ceil(3)),
                increments: pool(2, cores.div_ceil(9)),
            }
        }
        #[cfg(not(feature = "parallel"))]
        Self {
            rows: None,
            others: None,
        }
    }

    fn rows<R: Send>(&self, walk: impl FnOnce() -> R + Send) -> R {
        Self::run(self.rows.as_ref(), walk)
    }

    fn others<R: Send>(&self, walk: impl FnOnce() -> R + Send) -> R {
        Self::run(self.others.as_ref(), walk)
    }

    fn run<R: Send>(pool: Option<&WalkPool>, walk: impl FnOnce() -> R + Send) -> R {
        match pool {
            #[cfg(feature = "parallel")]
            Some(pool) => pool.install(walk),
            #[cfg(not(feature = "parallel"))]
            Some(never) => match *never {},
            None => walk(),
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ProofScratch(
    #[cfg_attr(feature = "allocative", allocative(skip))] Option<Arc<BufferHeap>>,
);

impl ProofScratch {
    pub(crate) fn for_session(
        session: &mut ProofSession,
        device: &Device,
        log_t: usize,
    ) -> Result<Option<Arc<BufferHeap>>, MetalError> {
        if let Some(state) = session.state::<Self>() {
            return Ok(state.0.clone());
        }
        if device.has_arena() {
            session.park(Self(None));
            return Ok(None);
        }
        let bytes = if log_t >= 27 {
            8usize << 30
        } else {
            ((1usize << log_t) * 64).max(1 << 16)
        };
        let _span = tracing::info_span!("metal_proof_heap_create", bytes).entered();
        let heap = match BufferHeap::new(device, bytes) {
            Ok(heap) => Some(Arc::new(heap)),
            Err(MetalError::CapacityExceeded { .. } | MetalError::AllocationFailed { .. }) => None,
            Err(error) => return Err(error),
        };
        session.park(Self(heap.clone()));
        Ok(heap)
    }
}
