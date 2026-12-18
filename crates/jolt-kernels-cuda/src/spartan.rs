use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::Ring;
use jolt_kernels::__device::SpartanRound;
use jolt_kernels::SumcheckKernelError;
use jolt_riscv::trace_row::layout::NOOP_PC;
use jolt_riscv::JoltTraceRow;

use crate::abi::{OuterKernels, ProductKernels};
use crate::outer::RowKernel;
use crate::resident::ResidentTrace;
use crate::rounds::{
    combine, download, upload, Buffer, Factors, RoundPlan, RoundScratch, HOST_PAIRS, THREADS,
};
use crate::slot::round_error;
use crate::uniskip::Next;
use crate::Scalar;

impl Next {
    fn noop(self) -> u32 {
        u32::from(self.bits as u32 == NOOP_PC)
    }
}

pub(crate) enum Scan {
    OuterRows {
        next: Next,
        eq: Factors,
        kernel: RowKernel,
    },
    OuterTables {
        next: Next,
        local: usize,
        plan: RoundPlan,
        weights: Arc<[Scalar]>,
    },
    ProductUniskip {
        next: Next,
        eq: Factors,
        weights: Arc<[[Scalar; 5]; 2]>,
    },
    ProductTables {
        next: Next,
        local: usize,
        plan: RoundPlan,
        weights: Arc<[Scalar; 5]>,
    },
    ProductFold {
        next: Next,
        eq: Arc<[Scalar]>,
        high: usize,
    },
    Round {
        bind: Option<Scalar>,
        pairs: usize,
    },
}

impl ResidentTrace {
    pub(crate) fn spartan_round(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        let pairs = pairs / self.workers();
        let requests = (0..self.workers()).map(|_| Scan::Round { bind, pairs });
        let shards = self.spartan(requests).map_err(round_error)?;
        if pairs <= HOST_PAIRS {
            let values = shards
                .into_iter()
                .flat_map(|v| v.as_chunks::<2>().0.to_vec())
                .collect();
            Ok(SpartanRound::Dense(values))
        } else {
            let [zero, infinity, one] = combine(shards).map_err(round_error)?;
            Ok(SpartanRound::Endpoints {
                zero,
                infinity,
                one,
            })
        }
    }
}

pub(crate) struct SpartanWorker {
    outer: OuterKernels<Scalar>,
    product: ProductKernels<Scalar>,
    tables: HashMap<u64, Tables>,
}

struct Tables {
    data: Buffer,
    spare: Buffer,
    scratch: Option<RoundScratch>,
}

impl SpartanWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: both images include the generated prototypes for both fields.
        let (outer, product) = unsafe {
            (
                Module::load(
                    context,
                    include_bytes!(concat!(env!("OUT_DIR"), "/outer.fatbin")),
                )?,
                Module::load(
                    context,
                    include_bytes!(concat!(env!("OUT_DIR"), "/product.fatbin")),
                )?,
            )
        };
        Ok(Self {
            outer,
            product,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
    }

    fn reserved(&mut self, id: u64, pairs: usize) -> Result<(Buffer, Buffer), CudaError> {
        let Some(Tables {
            data,
            spare,
            scratch: None,
        }) = self.tables.remove(&id)
        else {
            return Err(CudaError::Contract {
                operation: "Spartan table reservation",
                violation: Violation::MissingAllocation,
            });
        };
        for (from, to) in [(data.len(), 4 * pairs), (spare.len(), 2 * pairs)] {
            if from != to {
                return Err(CudaError::Contract {
                    operation: "Spartan table reservation",
                    violation: Violation::LengthMismatch { from, to },
                });
            }
        }
        Ok((data, spare))
    }

    #[expect(
        unsafe_code,
        reason = "typed launches over admitted row and factor dimensions"
    )]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceBuffer<u8>,
        scan: Scan,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = (rows.len() / size_of::<JoltTraceRow>()) as u64;
        let (terms, columns) = match &scan {
            Scan::OuterRows { eq, kernel, .. } => {
                kernel.check(eq)?;
                (eq.terms, kernel.columns())
            }
            Scan::Round { pairs, .. } => (*pairs, 0),
            Scan::OuterTables { local, .. } | Scan::ProductTables { local, .. } => (*local, 0),
            Scan::ProductUniskip { eq, .. } => (eq.terms, 2),
            Scan::ProductFold { high, .. } => (*high, 0),
        };
        let n = u32::try_from(terms).map_err(|_| CudaError::Contract {
            operation: "Spartan grid",
            violation: Violation::LaunchDimension { len: terms },
        })?;
        const GROUPS: u32 = OuterKernels::<Scalar>::OPENING_GROUPS;
        let (blocks, groups) = match &scan {
            Scan::OuterRows {
                eq,
                kernel: RowKernel::Openings(_),
                ..
            } if GROUPS > 1 => (n / eq.width as u32, GROUPS),
            _ => (n.div_ceil(THREADS), 1),
        };
        let grid = Grid::new(blocks * groups, THREADS);
        let reduce = |partials: &Buffer, out: &mut Buffer| {
            // SAFETY: the preceding kernel wrote one row of blocks per output.
            unsafe {
                self.outer.outer_reduce.launch(
                    stream,
                    Grid::new(out.len() as u32, THREADS),
                    partials,
                    blocks,
                    out,
                )
            }
        };
        let mut partials = Buffer::alloc(stream, blocks as usize * columns)?;
        let reserve = match &scan {
            Scan::OuterRows {
                kernel: RowKernel::Uniskip(_),
                ..
            } => Some(terms),
            Scan::ProductUniskip { .. } => Some(terms / 2),
            _ => None,
        };
        match scan {
            Scan::OuterRows { next, eq, kernel } => {
                let weights = upload(stream, &eq.values)?;
                let width = eq.width as u32;
                // SAFETY: live bounds all row reads. RowKernel::check gave eq
                // the five (uni-skip) or two (openings) width-sized factors
                // the launched kernel reads, then terms/width high weights.
                // Each block emits one partial per column in its group.
                // Grouped openings have one block per outer weight in each
                // group.
                unsafe {
                    match kernel {
                        RowKernel::Uniskip(_) => self.outer.outer_uniskip.launch(
                            stream,
                            grid,
                            rows,
                            live,
                            next.upc,
                            next.bits,
                            n,
                            &weights,
                            width,
                            &mut partials,
                        )?,
                        RowKernel::Openings(_) => self.outer.outer_openings.launch(
                            stream,
                            grid,
                            rows,
                            live,
                            next.upc,
                            next.bits,
                            n,
                            &weights,
                            width,
                            &mut partials,
                        )?,
                    }
                }
            }
            Scan::OuterTables {
                next,
                weights,
                plan,
                ..
            } => {
                let scratch = RoundScratch::new(stream, plan, terms)?;
                let coefficients = upload(stream, &weights)?;
                let (mut data, spare) = self.reserved(id, terms)?;
                // SAFETY: materialize checks the full coefficient count.
                // live bounds the trace and each thread writes four entries.
                unsafe {
                    self.outer.outer_tables.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        next.upc,
                        next.bits,
                        n,
                        &coefficients,
                        &mut data,
                    )?;
                }
                let _ = self.tables.insert(
                    id,
                    Tables {
                        data,
                        spare,
                        scratch: Some(scratch),
                    },
                );
                return Ok(Vec::new());
            }
            Scan::ProductUniskip { next, eq, weights } => {
                let coefficients = upload(stream, weights.as_flattened())?;
                let factors = upload(stream, &eq.values)?;
                // SAFETY: live bounds every row read, including the
                // successor. The two weight rows are fixed size.
                // Factors::shards supplies width inner and n/width outer
                // weights, and each block writes two sums.
                unsafe {
                    self.product.product_uniskip.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        next.noop(),
                        n,
                        &coefficients,
                        &factors,
                        eq.width as u32,
                        &mut partials,
                    )?;
                }
            }
            Scan::ProductTables {
                next,
                weights,
                plan,
                ..
            } => {
                let scratch = RoundScratch::new(stream, plan, terms / 2)?;
                let coefficients = upload(stream, weights.as_slice())?;
                let (mut data, spare) = self.reserved(id, terms / 2)?;
                // SAFETY: live bounds the row reads, weights has five
                // entries and each of n threads writes two disjoint elements.
                unsafe {
                    self.product.product_tables.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        next.noop(),
                        n,
                        &coefficients,
                        &mut data,
                    )?;
                }
                let _ = self.tables.insert(
                    id,
                    Tables {
                        data,
                        spare,
                        scratch: Some(scratch),
                    },
                );
                return Ok(Vec::new());
            }
            Scan::ProductFold { next, eq, high } => {
                let weights = upload(stream, &eq)?;
                let mut out = Buffer::alloc(stream, high * 10)?;
                // SAFETY: live bounds the trace, the prefix plan caps the
                // width below 2^31, and each full-warp block owns ten outputs.
                unsafe {
                    self.product.product_fold.launch(
                        stream,
                        Grid::new(n, THREADS),
                        rows,
                        live,
                        next.noop(),
                        &weights,
                        eq.len() as u32,
                        Scalar::from_u128(1 << 64),
                        &mut out,
                    )?;
                }
                return download(stream, &out, high * 10);
            }
            Scan::Round { bind, .. } => {
                let Some(Tables {
                    data,
                    spare,
                    scratch: Some(scratch),
                }) = self.tables.get_mut(&id)
                else {
                    return Err(CudaError::Contract {
                        operation: "Spartan round",
                        violation: Violation::MissingAllocation,
                    });
                };
                let eq = scratch.next(terms, bind.is_some())?;
                // SAFETY: the pair count check bounds the reads and each
                // bind halves it, so spare fits 4*terms. The buffers are
                // disjoint. RoundPlan stored this level's 2^log_width inner
                // and terms >> log_width outer weights at eq.inner and
                // eq.outer. Each block emits three partials, and partials
                // was sized for the first and largest round.
                unsafe {
                    self.outer.outer_round.launch(
                        stream,
                        grid,
                        data,
                        n,
                        u32::from(bind.is_some()),
                        bind.unwrap_or_default(),
                        spare,
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        &mut scratch.partials,
                    )?;
                }
                if bind.is_some() {
                    std::mem::swap(data, spare);
                }
                if terms <= HOST_PAIRS {
                    let result = download(stream, data, 4 * terms)?;
                    self.release(id);
                    return Ok(result);
                }
                reduce(&scratch.partials, &mut scratch.out)?;
                return download(stream, &scratch.out, scratch.out.len());
            }
        }
        let mut out = Buffer::alloc(stream, columns)?;
        reduce(&partials, &mut out)?;
        if let Some(pairs) = reserve {
            // Grow the pool while the uni-skip runs. Both allocations were
            // admitted with the front and share the reduction's stream.
            let data = Buffer::alloc(stream, 4 * pairs)?;
            let spare = Buffer::alloc(stream, 2 * pairs)?;
            let _ = self.tables.insert(
                id,
                Tables {
                    data,
                    spare,
                    scratch: None,
                },
            );
        }
        download(stream, &out, columns)
    }
}
