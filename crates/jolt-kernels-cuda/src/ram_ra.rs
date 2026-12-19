use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{
    cycle_prefix_vars, CycleScanner, Decline, StreamingRamRaClaimReduction,
};
use jolt_kernels::{
    KernelError, OptimizedBackend, ProofSession, ProverInputs, SumcheckKernelError,
};
use jolt_poly::TensorEqTable;
use jolt_verifier::stages::stage5::ram_ra_claim_reduction::RamRaClaimReduction;
use jolt_witness::JoltWitnessPlane;

use crate::abi::ClaimReductionKernels;
use crate::prefix::{dimension, q_partials, MIN_CYCLES, THREADS};
use crate::ram::{address_eq_fields, address_eq_weights};
use crate::ram_rw::RamWorker;
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{download, upload, Buffer};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct RamRa;

type Relation = RamRaClaimReduction<Scalar>;
type Device = <Scalar as AbiType>::Device;
const TERMS: usize = 3;
const COLUMNS: usize = TERMS + 1;

impl DeviceKernel<Relation> for RamRa {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let log_t = inputs.relation.trace_dimensions().log_t();
        let log_k = inputs.relation.ram_log_k();
        let cycles = cx.rows.cycles();
        if log_t > 32 || cycles != 1usize << log_t || log_k >= 32 {
            return Err(Decline::UnsupportedShape("RAM RA reduction domain"));
        }
        let local = cycles / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let width = 1usize << cycle_prefix_vars(log_t);
        let high = local / width;
        // Unreachable past MIN_CYCLES with at most 8 workers; guards build_q's chunks_exact.
        if high == 0 {
            return Err(Decline::UnsupportedShape("RAM RA shard splits a prefix"));
        }
        let address = address_eq_fields(log_k);
        let scratch = (COLUMNS * q_partials(width, high)).max(width + high);
        let fields = address + TERMS * high + scratch;
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|worker| {
            let live = physical.saturating_sub(worker * local).min(local);
            live * size_of::<u32>() + fields * size_of::<Device>()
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
        StreamingRamRaClaimReduction::release_event_log(session);
        OptimizedBackend::ram_ra_with_scanner(inputs, |_, address| {
            Ok(CudaRaScanner {
                trace: ResidentTrace::acquire(runtime, session, plan)?,
                lowest: witness
                    .program_preprocessing()
                    .memory_layout
                    .get_lowest_address(),
                address: TensorEqTable::new(address),
            })
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaRaScanner {
    trace: Arc<ResidentTrace>,
    lowest: u64,
    address: TensorEqTable<Scalar>,
}

pub(crate) enum RaRequest {
    Q {
        lowest: u64,
        words: usize,
        addr_width: usize,
        weights: Vec<Scalar>,
        width: usize,
        high: usize,
    },
    Fold(Arc<[Device]>),
}

impl CycleScanner<Scalar, TERMS, 1> for CudaRaScanner {
    fn build_q(
        &self,
        eq_hi: &[Vec<Scalar>; TERMS],
        width: usize,
    ) -> Result<[Vec<Scalar>; TERMS], KernelError<Scalar>> {
        let address = &self.address;
        let workers = self.trace.workers();
        let high = self.trace.cycles / workers / width;
        let [raf, rw, val] = eq_hi.each_ref().map(|table| table.chunks_exact(high));
        let requests = raf.zip(rw).zip(val).map(|((raf, rw), val)| RaRequest::Q {
            lowest: self.lowest,
            words: address.len(),
            addr_width: address.e_in().len(),
            weights: address_eq_weights(address)
                .chain(raf.iter().chain(rw).chain(val).copied())
                .collect(),
            width,
            high,
        });
        let mut q = std::array::from_fn(|_| vec![Scalar::zero(); width]);
        for shard in self.trace.ram_ra(requests).map_err(device_error)? {
            if shard.len() != TERMS * width && shard.len() != COLUMNS * width {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong RAM RA partial length",
                });
            }
            let (terms, invalid) = shard.split_at(TERMS * width);
            if invalid.iter().any(|x| !x.is_zero()) {
                return Err(KernelError::InvariantViolation {
                    reason: "RAM access address remapped beyond ram_K",
                });
            }
            for (dest, src) in q.iter_mut().flatten().zip(terms) {
                *dest += *src;
            }
        }
        Ok(q)
    }

    fn fold(
        self,
        eq_prefix: &[Scalar],
        height: usize,
    ) -> Result<[Vec<Scalar>; 1], SumcheckKernelError<Scalar>> {
        let prefix: Arc<[Device]> = eq_prefix.iter().copied().map(AbiType::to_device).collect();
        let requests = (0..self.trace.workers()).map(|_| RaRequest::Fold(Arc::clone(&prefix)));
        let mut h = Vec::with_capacity(height);
        for shard in self.trace.ram_ra(requests).map_err(round_error)? {
            h.extend(shard);
        }
        Ok([h])
    }
}

struct Tables {
    lowest: u64,
    words: usize,
    mapped: DeviceBuffer<u32>,
    weights: Buffer,
    log_addr: u32,
    prefix: Buffer,
    folded: Buffer,
}

#[derive(Default)]
pub(crate) struct RaWorker(HashMap<u64, Tables>);

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "RAM RA dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

impl RaWorker {
    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.0.remove(&id);
    }

    #[expect(
        unsafe_code,
        reason = "typed scans over checked trace and equality tables"
    )]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceRows,
        kernels: &ClaimReductionKernels<Scalar>,
        ram: &mut RamWorker,
        request: RaRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len();
        match request {
            RaRequest::Q {
                lowest,
                words,
                addr_width,
                weights,
                width,
                high,
            } => {
                if let Some(n) = [words, addr_width, width, high]
                    .into_iter()
                    .find(|n| !n.is_power_of_two())
                {
                    return Err(size_error(n, n.next_power_of_two()));
                }
                if addr_width > words {
                    return Err(size_error(addr_width, words));
                }
                let needed = addr_width + words / addr_width + TERMS * high;
                if weights.len() != needed {
                    return Err(size_error(weights.len(), needed));
                }
                if live > width * high {
                    return Err(size_error(live, width * high));
                }
                let log_addr = addr_width.ilog2();
                let weights = upload(stream, &weights)?;
                let map = ram.take_mapped(id, lowest, words, live)?;
                let cached = map.is_some();
                let lanes = if cached { TERMS } else { COLUMNS };
                let mut mapped = match map {
                    Some(map) => map,
                    None => DeviceBuffer::alloc(stream, live)?,
                };
                let partials = q_partials(width, high);
                let tiles = partials / width;
                let mut out = Buffer::alloc(stream, lanes * partials)?;
                let columns = dimension(lanes * width)?;
                // SAFETY: each of the tiles*width threads owns one low index
                // in one tile. Trace reads and map writes stay below live:
                // mapped is a fresh live-entry buffer or a cached map whose
                // base, words and length take_mapped matched. ram_word, which
                // packed every entry, marks only words below words, so address
                // reads stay in the addr_width + words/addr_width factor fields
                // of weights, and tiles*tile_rows = high keeps suffix reads in
                // the 3*high fields after them. out holds lanes*partials
                // fields; the extra lane records invalid addresses only on a
                // cold scan.
                unsafe {
                    kernels.ram_ra_q.launch(
                        stream,
                        Grid::new(dimension(partials)?.div_ceil(THREADS), THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live as u64,
                        lowest,
                        dimension(words)?,
                        log_addr,
                        &weights,
                        width.ilog2(),
                        dimension(tiles)?,
                        dimension(high / tiles)?,
                        u32::from(cached),
                        &mut mapped,
                        &mut out,
                    )?;
                    kernels.claim_q_reduce.launch(
                        stream,
                        Grid::new(columns.div_ceil(THREADS), THREADS),
                        columns,
                        dimension(tiles)?,
                        &mut out,
                    )?;
                }
                let values = download(stream, &out, columns as usize)?;
                drop(out);
                let _ = self.0.insert(
                    id,
                    Tables {
                        lowest,
                        words,
                        mapped,
                        weights,
                        log_addr,
                        prefix: Buffer::alloc(stream, width)?,
                        folded: Buffer::alloc(stream, high)?,
                    },
                );
                Ok(values)
            }
            RaRequest::Fold(prefix) => {
                let mut tables = self.0.remove(&id).ok_or(CudaError::Contract {
                    operation: "RAM RA fold",
                    violation: Violation::MissingAllocation,
                })?;
                if tables.prefix.len() != prefix.len() {
                    return Err(CudaError::Contract {
                        operation: "RAM RA prefix weights",
                        violation: Violation::LengthMismatch {
                            from: prefix.len(),
                            to: tables.prefix.len(),
                        },
                    });
                }
                tables.prefix.copy_in(stream, 0, &prefix)?;
                let height = tables.folded.len();
                // SAFETY: the cold Q scan or rw_trace packed every live map
                // entry through ram_word, which marks only words below `words`
                // present, so each lookup stays in the weights Q checked.
                // take_mapped matched a cached map's base, domain and length.
                // One block owns each high index.
                unsafe {
                    kernels.ram_ra_fold.launch(
                        stream,
                        Grid::new(dimension(height)?, THREADS),
                        &tables.mapped,
                        tables.mapped.len() as u64,
                        &tables.weights,
                        tables.log_addr,
                        &tables.prefix,
                        dimension(prefix.len())?,
                        &mut tables.folded,
                    )?;
                }
                let values = download(stream, &tables.folded, height)?;
                ram.retain_mapped(id, tables.lowest, tables.words, tables.mapped);
                Ok(values)
            }
        }
    }
}
