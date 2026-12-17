use std::collections::HashMap;

use bytemuck::Zeroable;
use jolt_cuda::{Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::RamAddressBind;
use jolt_riscv::JoltTraceRow;

use super::{Params, RamRequest, ShardRow, Source};
use crate::abi::{RamCell, RamRwKernels};
use crate::prefix::dimension;
use crate::ram::RamFinal;
use crate::resident::Reply;
use crate::rounds::{download, upload, Buffer, RoundPlan, RoundScratch, THREADS};
use crate::Scalar;

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ram_rw.fatbin"));
type Kernels = RamRwKernels<Scalar>;

pub(crate) struct RamWorker {
    kernels: Kernels,
    states: HashMap<u64, Phase>,
    // Retain the physical map across the shard gather and dense address
    // rounds for stage 5. Only the initial trace launch writes it.
    mapped: HashMap<u64, Mapped>,
}

struct Mapped {
    lowest: u64,
    words: usize,
    entries: DeviceBuffer<u32>,
}

enum Phase {
    Cycle(Box<Sparse>),
    Address(Box<Dense>),
}

struct Cells {
    keys: DeviceBuffer<RamCell>,
    values: Buffer,
    inc: Buffer,
}

struct Sparse {
    cells: Cells,
    spare: Cells,
    count: usize,
    rows: usize,
    links: DeviceBuffer<u32>,
    indexed: bool,
    counts: DeviceBuffer<u32>,
    intervals: DeviceBuffer<u64>,
    gamma: Scalar,
    scratch: RoundScratch,
}

struct Dense {
    data: Buffer,
    spare: Buffer,
    len: usize,
    gamma: Scalar,
    inc: Scalar,
    partials: Buffer,
    out: Buffer,
}

fn grid(n: usize) -> Result<Grid, CudaError> {
    Ok(Grid::new(dimension(n.max(1))?.div_ceil(THREADS), THREADS))
}

fn missing() -> CudaError {
    CudaError::Contract {
        operation: "RAM read-write state",
        violation: Violation::MissingAllocation,
    }
}

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "RAM read-write dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

impl RamWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: ram_rw.cu includes the generated RamCell and kernel ABI.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            states: HashMap::new(),
            mapped: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.states.remove(&id);
        let _ = self.mapped.remove(&id);
    }

    pub(crate) fn retain_mapped(
        &mut self,
        id: u64,
        lowest: u64,
        words: usize,
        entries: DeviceBuffer<u32>,
    ) {
        let _ = self.mapped.insert(
            id,
            Mapped {
                lowest,
                words,
                entries,
            },
        );
    }

    pub(crate) fn take_mapped(
        &mut self,
        id: u64,
        lowest: u64,
        words: usize,
        live: usize,
    ) -> Result<Option<DeviceBuffer<u32>>, CudaError> {
        let Some(map) = self.mapped.remove(&id) else {
            return Ok(None);
        };
        if map.lowest != lowest {
            return Err(CudaError::Contract {
                operation: "RAM map for requested base address",
                violation: Violation::MissingAllocation,
            });
        }
        if map.words != words {
            return Err(size_error(map.words, words));
        }
        if map.entries.len() != live {
            return Err(size_error(map.entries.len(), live));
        }
        Ok(Some(map.entries))
    }

    pub(crate) fn handle(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceBuffer<u8>,
        final_ram: &mut RamFinal,
        request: RamRequest,
    ) -> Result<Reply, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            RamRequest::Start {
                params,
                plan,
                source,
            } => {
                let Some((sparse, loaded)) =
                    Sparse::new(&self.kernels, stream, rows, params, plan, source)?
                else {
                    return Ok(Reply::InvalidRamAddress);
                };
                let image = loaded.and_then(|(map, image)| {
                    let _ = self.mapped.insert(id, map);
                    image
                });
                if let Some(values) = &image {
                    final_ram.upload(context, id, values)?;
                }
                let _ = self.states.insert(id, Phase::Cycle(Box::new(sparse)));
                Ok(Reply::Scalars(image.unwrap_or_default()))
            }
            RamRequest::Cycle { bind, need_one } => {
                let Some(Phase::Cycle(sparse)) = self.states.get_mut(&id) else {
                    return Err(missing());
                };
                sparse
                    .sample(&self.kernels, stream, bind, need_one)
                    .map(Reply::Scalars)
            }
            RamRequest::Address(bind) => {
                let bind = match bind {
                    RamAddressBind::FinalCycle(r) => {
                        let Some(Phase::Cycle(mut sparse)) = self.states.remove(&id) else {
                            return Err(missing());
                        };
                        sparse.bind(&self.kernels, stream, r)?;
                        let dense = sparse.dense(&self.kernels, stream, final_ram.get(id)?)?;
                        final_ram.release(id);
                        let _ = self.states.insert(id, Phase::Address(Box::new(dense)));
                        None
                    }
                    RamAddressBind::Address(r) => Some(r),
                };
                let Some(Phase::Address(dense)) = self.states.get_mut(&id) else {
                    return Err(missing());
                };
                let result = dense.sample(&self.kernels, stream, bind)?;
                if dense.len == 1 {
                    let _ = self.states.remove(&id);
                }
                Ok(Reply::Scalars(result))
            }
        }
    }

    pub(crate) fn gather(
        &mut self,
        context: &Context,
        id: u64,
        bind: Scalar,
    ) -> Result<ShardRow, CudaError> {
        let stream = context.stream(Lane::Compute);
        let Some(Phase::Cycle(mut sparse)) = self.states.remove(&id) else {
            return Err(missing());
        };
        sparse.bind(&self.kernels, stream, bind)?;
        let inc = sparse.final_increment(stream)?;
        let mut keys = vec![RamCell::zeroed(); sparse.count];
        sparse.cells.keys.copy_out(stream, 0, &mut keys)?;
        let values = download(stream, &sparse.cells.values, 2 * sparse.count)?;
        Ok(ShardRow { keys, values, inc })
    }
}

impl Cells {
    fn new(stream: Stream<'_>, capacity: usize, rows: usize) -> Result<Self, CudaError> {
        Ok(Self {
            keys: DeviceBuffer::alloc(stream, capacity)?,
            values: Buffer::alloc(stream, 2 * capacity)?,
            inc: Buffer::alloc(stream, rows)?,
        })
    }

    fn join(
        stream: Stream<'_>,
        shards: Vec<ShardRow>,
        words: usize,
    ) -> Result<(Self, usize), CudaError> {
        let count = shards.iter().map(|row| row.keys.len()).sum();
        let mut keys = Vec::with_capacity(count);
        let mut values = Vec::with_capacity(2 * count);
        let mut inc = Vec::with_capacity(shards.len());
        for (row, shard) in shards.into_iter().enumerate() {
            for mut cell in shard.keys {
                if cell.word as usize >= words {
                    return Err(size_error(cell.word as usize, words));
                }
                cell.row = dimension(row)?;
                keys.push(cell);
            }
            values.extend(shard.values);
            inc.push(shard.inc);
        }
        let mut metadata = DeviceBuffer::alloc(stream, count)?;
        metadata.copy_in(stream, 0, &keys)?;
        Ok((
            Self {
                keys: metadata,
                values: upload(stream, &values)?,
                inc: upload(stream, &inc)?,
            },
            count,
        ))
    }
}

impl Kernels {
    #[expect(unsafe_code, reason = "typed length-bounded zeroing")]
    fn clear(
        &self,
        stream: Stream<'_>,
        dst: &mut DeviceBuffer<u32>,
        len: usize,
    ) -> Result<(), CudaError> {
        if len > dst.len() {
            return Err(size_error(len, dst.len()));
        }
        // SAFETY: len words fit and each thread clears one.
        unsafe {
            self.rw_clear
                .launch(stream, grid(len)?, dimension(len)?, dst)
        }
    }

    #[expect(unsafe_code, reason = "typed block reductions")]
    fn reduce(
        &self,
        stream: Stream<'_>,
        partials: &Buffer,
        blocks: u32,
        out: &mut Buffer,
        terms: usize,
    ) -> Result<Vec<Scalar>, CudaError> {
        // SAFETY: each samples kernel wrote terms rows, each of blocks partials.
        unsafe {
            self.rw_reduce.launch(
                stream,
                Grid::new(dimension(terms)?, THREADS),
                partials,
                blocks,
                out,
            )?;
        }
        download(stream, out, terms)
    }
}

type Loaded = (Sparse, Option<(Mapped, Option<Vec<Scalar>>)>);

impl Sparse {
    #[expect(unsafe_code, reason = "typed scan of resident rows")]
    fn new(
        kernels: &Kernels,
        stream: Stream<'_>,
        trace: &DeviceBuffer<u8>,
        params: Params,
        plan: RoundPlan,
        source: Source,
    ) -> Result<Option<Loaded>, CudaError> {
        let mut counts = DeviceBuffer::alloc(stream, 2)?;
        let mut intervals = DeviceBuffer::alloc(stream, params.intervals.len())?;
        intervals.copy_in(stream, 0, &params.intervals)?;
        let (cells, count, loaded) = match source {
            Source::Trace {
                lowest,
                cycles,
                image,
            } => {
                let live = trace.len() / size_of::<JoltTraceRow>();
                if live > cycles {
                    return Err(size_error(live, cycles));
                }
                let mut cells = Cells::new(stream, live, cycles)?;
                let mut entries = DeviceBuffer::alloc(stream, live)?;
                kernels.clear(stream, &mut counts, 2)?;
                // SAFETY: each live row writes its map entry and emits at
                // most one cell. Padding only writes its own increment.
                // Admission caps the RAM domain at 30 bits.
                unsafe {
                    kernels.rw_trace.launch(
                        stream,
                        grid(cycles)?,
                        trace,
                        live as u64,
                        lowest,
                        dimension(params.words)?,
                        dimension(cycles)?,
                        &mut cells.keys,
                        &mut cells.values,
                        &mut cells.inc,
                        &mut counts,
                        &mut entries,
                    )?;
                }
                let Some(count) = Self::read_count(stream, &counts, live)? else {
                    return Ok(None);
                };
                let map = Mapped {
                    lowest,
                    words: params.words,
                    entries,
                };
                (cells, count, Some((map, image)))
            }
            Source::Shards(shards) => {
                let (cells, count) = Cells::join(stream, shards, params.words)?;
                (cells, count, None)
            }
        };
        let rows = cells.inc.len();
        Ok(Some((
            Self {
                cells,
                spare: Cells::new(stream, count, rows / 2)?,
                count,
                rows,
                links: DeviceBuffer::alloc(stream, 3 * count)?,
                indexed: false,
                counts,
                intervals,
                gamma: params.gamma,
                scratch: RoundScratch::with_entries(stream, plan, rows / 2, count)?,
            },
            loaded,
        )))
    }

    fn read_count(
        stream: Stream<'_>,
        counts: &DeviceBuffer<u32>,
        capacity: usize,
    ) -> Result<Option<usize>, CudaError> {
        let mut result = [0; 2];
        counts.copy_out(stream, 0, &mut result)?;
        let [count, invalid] = result;
        if count as usize > capacity {
            return Err(size_error(count as usize, capacity));
        }
        Ok((invalid == 0).then_some(count as usize))
    }

    #[expect(unsafe_code, reason = "bind into the alternate sparse buffer")]
    fn bind(&mut self, kernels: &Kernels, stream: Stream<'_>, r: Scalar) -> Result<(), CudaError> {
        if !std::mem::take(&mut self.indexed) {
            return Err(missing());
        }
        let pairs = self.rows / 2;
        if pairs == 0 || pairs > self.spare.inc.len() {
            return Err(size_error(pairs, self.spare.inc.len()));
        }
        kernels.clear(stream, &mut self.counts, 2)?;
        // SAFETY: each linked group emits one cell, so support cannot grow.
        // Both buffers fit the original count, and inc halves at each bind.
        unsafe {
            kernels.rw_bind.launch(
                stream,
                grid(self.count.max(pairs))?,
                dimension(self.count)?,
                &self.cells.keys,
                &self.cells.values,
                &self.cells.inc,
                &self.links,
                dimension(pairs)?,
                r,
                &mut self.spare.keys,
                &mut self.spare.values,
                &mut self.spare.inc,
                &mut self.counts,
            )?;
        }
        self.count = Self::read_count(stream, &self.counts, self.count)?.ok_or_else(missing)?;
        std::mem::swap(&mut self.cells, &mut self.spare);
        self.rows = pairs;
        Ok(())
    }

    #[expect(unsafe_code, reason = "typed sparse pair and sum launches")]
    fn sample(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        bind: Option<Scalar>,
        need_one: bool,
    ) -> Result<Vec<Scalar>, CudaError> {
        if let Some(r) = bind {
            self.bind(kernels, stream, r)?;
        }
        let eq = self.scratch.next(self.rows / 2, bind.is_some())?;
        let n = dimension(self.count)?;
        let blocks = n.max(1).div_ceil(THREADS);
        let grid = Grid::new(blocks, THREADS);
        self.indexed = false;
        kernels.clear(stream, &mut self.links, 3 * self.count)?;
        // SAFETY: rw_trace and rw_bind preserve unique keys. The first count
        // link slots address peers and the remaining 2*count hold the hash.
        // Each surviving key indexes its bound row and corresponding eq pair.
        unsafe {
            kernels
                .rw_index
                .launch(stream, grid, n, &self.cells.keys, &mut self.links)?;
            kernels.rw_samples.launch(
                stream,
                grid,
                n,
                &self.cells.keys,
                &self.cells.values,
                &self.cells.inc,
                &self.links,
                &self.intervals,
                dimension(self.intervals.len() / 2)?,
                self.gamma,
                &self.scratch.weights,
                eq.log_width,
                eq.inner,
                eq.outer,
                u32::from(need_one),
                &mut self.scratch.partials,
            )?;
        }
        let mut terms = kernels.reduce(
            stream,
            &self.scratch.partials,
            blocks,
            &mut self.scratch.out,
            if need_one { 3 } else { 2 },
        )?;
        self.indexed = true;
        if !need_one {
            terms.push(Scalar::zero());
        }
        Ok(terms)
    }

    fn final_increment(&self, stream: Stream<'_>) -> Result<Scalar, CudaError> {
        if self.rows != 1 {
            return Err(size_error(self.rows, 1));
        }
        download(stream, &self.cells.inc, 1)?
            .pop()
            .ok_or_else(missing)
    }

    #[expect(unsafe_code, reason = "materialize the cycle-bound row")]
    fn dense(
        self,
        kernels: &Kernels,
        stream: Stream<'_>,
        image: &Buffer,
    ) -> Result<Dense, CudaError> {
        let inc = self.final_increment(stream)?;
        let len = image.len();
        let mut data = Buffer::alloc(stream, 3 * len)?;
        // SAFETY: the final row contains distinct checked words. The first
        // launch fills all triples, then the scatter overwrites touched words.
        unsafe {
            kernels.rw_dense.launch(
                stream,
                grid(len)?,
                dimension(len)?,
                image,
                &self.intervals,
                dimension(self.intervals.len() / 2)?,
                &mut data,
            )?;
            kernels.rw_scatter.launch(
                stream,
                grid(self.count)?,
                dimension(self.count)?,
                &self.cells.keys,
                &self.cells.values,
                &mut data,
            )?;
        }
        Ok(Dense {
            data,
            spare: Buffer::alloc(stream, 3 * (len / 2))?,
            len,
            gamma: self.gamma,
            inc,
            partials: Buffer::alloc(stream, 2 * len.div_ceil(2 * THREADS as usize))?,
            out: Buffer::alloc(stream, 2)?,
        })
    }
}

impl Dense {
    #[expect(unsafe_code, reason = "typed address bind and evaluation")]
    fn sample(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        bind: Option<Scalar>,
    ) -> Result<Vec<Scalar>, CudaError> {
        if bind.is_some() {
            self.len /= 2;
        }
        let blocks = dimension(self.len)?.div_ceil(2 * THREADS);
        // SAFETY: the source consists of triples, the distinct spare fits the
        // halved result, and each block writes two partials until the final bind.
        unsafe {
            kernels.rw_address.launch(
                stream,
                Grid::new(blocks, THREADS),
                dimension(self.len)?,
                &self.data,
                u32::from(bind.is_some()),
                bind.unwrap_or_else(Scalar::zero),
                self.gamma,
                self.inc,
                &mut self.spare,
                &mut self.partials,
            )?;
        }
        if bind.is_some() {
            std::mem::swap(&mut self.data, &mut self.spare);
        }
        if self.len == 1 {
            let mut claims = download(stream, &self.data, 3)?;
            claims.insert(2, self.inc);
            return Ok(claims);
        }
        kernels.reduce(stream, &self.partials, blocks, &mut self.out, 2)
    }
}
