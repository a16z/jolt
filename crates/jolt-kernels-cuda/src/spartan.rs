use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Ring;
use jolt_kernels::__device::SpartanRound;
use jolt_kernels::SumcheckKernelError;
use jolt_riscv::trace_row::layout::NOOP_PC;
use jolt_riscv::JoltTraceRow;

use crate::abi::{OuterKernels, ProductKernels};
use crate::outer::RowKernel;
use crate::resident::ResidentTrace;
use crate::rounds::{
    combine, dense_rows, download, upload, BindPrefix, Buffer, Factors, RoundPlan, RoundScratch,
    HOST_PAIRS, THREADS,
};
use crate::slot::round_error;
use crate::uniskip::Next;
use crate::Scalar;

impl Next {
    fn noop(self) -> u32 {
        u32::from(self.bits as u32 == NOOP_PC)
    }
}

// Product keeps one [L,R] row per cycle plus a half-size bind target.
// Outer has two streams, with twice the budget and the same prefix depth.
const PRODUCT_BYTES: usize = 3 << 30;

pub(crate) fn dense_cycles(local: usize) -> usize {
    local.min(dense_rows(2, PRODUCT_BYTES))
}

pub(crate) enum Source {
    Outer(Arc<[[Scalar; 8]]>),
    Product(Arc<[Scalar; 5]>),
}

struct Prefix {
    source: Source,
    next: Next,
    point: BindPrefix,
}

impl Prefix {
    fn coefficients(
        &mut self,
        stream: Stream<'_>,
        spare: &mut Buffer,
        bind: Option<Scalar>,
    ) -> Result<u32, CudaError> {
        let mut combined = Vec::new();
        let (width, values) = if let Some(r) = bind {
            self.point.bind(r);
            let eq = self.point.weights();
            match &self.source {
                // The low bit selects a stream. Fold it into both limbs
                // of the left and right forms for each cycle offset.
                Source::Outer(forms) => {
                    for &[lo, hi] in eq.as_chunks::<2>().0 {
                        for row in forms.iter() {
                            let (left, right) = row.split_at(4);
                            combined.extend(left.iter().zip(right).map(|(&a, &b)| lo * a + hi * b));
                        }
                    }
                }
                Source::Product(forms) => {
                    for &weight in &eq {
                        combined.extend(forms.iter().map(|&x| weight * x));
                    }
                }
            }
            (eq.len(), combined.as_slice())
        } else {
            let weights = match &self.source {
                Source::Outer(w) => w.as_flattened(),
                Source::Product(w) => w.as_slice(),
            };
            (1, weights)
        };
        let bits = values
            .iter()
            .copied()
            .map(AbiType::to_device)
            .collect::<Vec<_>>();
        // The half-size destination is idle until the first dense bind.
        spare.copy_in(stream, 0, &bits)?;
        Ok(width as u32)
    }
}

pub(crate) enum Scan {
    OuterRows {
        next: Next,
        eq: Factors,
        kernel: RowKernel,
    },
    Prepare {
        next: Next,
        local: usize,
        plan: RoundPlan,
        source: Source,
    },
    ProductUniskip {
        next: Next,
        eq: Factors,
        weights: Arc<[[Scalar; 5]; 2]>,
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
    rounds: Option<Rounds>,
}

struct Rounds {
    scratch: RoundScratch,
    prefix: Option<Prefix>,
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
            Scan::Prepare { local, .. } => (*local, 0),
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
            } => Some(dense_cycles(terms)),
            Scan::ProductUniskip { .. } => Some(dense_cycles(terms) / 2),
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
            Scan::Prepare {
                next,
                source,
                plan,
                local,
            } => {
                let Some(tables) = self.tables.get_mut(&id).filter(|t| t.rounds.is_none()) else {
                    return Err(CudaError::Contract {
                        operation: "Spartan table reservation",
                        violation: Violation::MissingAllocation,
                    });
                };
                let dense = dense_cycles(local);
                let (pairs, dense) = match source {
                    Source::Outer(_) => (local, dense),
                    Source::Product(_) => (local / 2, dense / 2),
                };
                for (from, to) in [
                    (tables.data.len(), 4 * dense),
                    (tables.spare.len(), 2 * dense),
                ] {
                    if from != to {
                        return Err(CudaError::Contract {
                            operation: "Spartan table reservation",
                            violation: Violation::LengthMismatch { from, to },
                        });
                    }
                }
                tables.rounds = Some(Rounds {
                    scratch: RoundScratch::new(stream, plan, pairs)?,
                    prefix: Some(Prefix {
                        next,
                        source,
                        point: BindPrefix::default(),
                    }),
                });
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
                    rounds: Some(Rounds { scratch, prefix }),
                }) = self.tables.get_mut(&id)
                else {
                    return Err(CudaError::Contract {
                        operation: "Spartan round",
                        violation: Violation::MissingAllocation,
                    });
                };
                let eq = scratch.next(terms, bind.is_some())?;
                if let Some(front) = prefix {
                    let write = data.len() == 4 * terms;
                    let width = front.coefficients(stream, spare, bind)?;
                    let next = front.next;
                    // SAFETY: local is a power of two below 2^32, so the
                    // prefix width through the first write is at most 64.
                    // materialize checks the wire count. coefficients packs
                    // one scaled row per offset. live bounds all trace reads.
                    // RoundScratch::next validates the pair and factor ranges.
                    unsafe {
                        match front.source {
                            Source::Outer(_) => self.outer.outer_tables.launch(
                                stream,
                                grid,
                                rows,
                                live,
                                next.upc,
                                next.bits,
                                n,
                                spare,
                                width,
                                u32::from(write),
                                data,
                                &scratch.weights,
                                eq.log_width,
                                eq.inner,
                                eq.outer,
                                &mut scratch.partials,
                            )?,
                            Source::Product(_) => self.product.product_tables.launch(
                                stream,
                                grid,
                                rows,
                                live,
                                next.noop(),
                                n,
                                spare,
                                width,
                                u32::from(write),
                                data,
                                &scratch.weights,
                                eq.log_width,
                                eq.inner,
                                eq.outer,
                                &mut scratch.partials,
                            )?,
                        }
                    }
                    if write {
                        *prefix = None;
                    }
                } else {
                    let r = bind.ok_or(CudaError::Contract {
                        operation: "Spartan dense bind",
                        violation: Violation::MissingAllocation,
                    })?;
                    // SAFETY: each bind halves the previous pair count.
                    // The prefix initialized data and spare fits 4*terms.
                    // RoundPlan stored this level's 2^log_width inner and
                    // terms >> log_width outer weights at eq.inner and
                    // eq.outer. Each block emits three partials, and partials
                    // was sized for the first and largest round.
                    unsafe {
                        self.outer.outer_round.launch(
                            stream,
                            grid,
                            data,
                            n,
                            r,
                            spare,
                            &scratch.weights,
                            eq.log_width,
                            eq.inner,
                            eq.outer,
                            &mut scratch.partials,
                        )?;
                    }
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
                    rounds: None,
                },
            );
        }
        download(stream, &out, columns)
    }
}
