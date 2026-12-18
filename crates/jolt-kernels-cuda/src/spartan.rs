use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Stream, Violation};
use jolt_field::Ring;
use jolt_kernels::__device::SpartanRound;
use jolt_kernels::SumcheckKernelError;
use jolt_poly::GruenSplitEqPolynomial;
use jolt_riscv::trace_row::layout::NOOP_PC;

use crate::abi::{OuterKernels, ProductKernels};
use crate::outer::{self, RowKernel};
use crate::resident::{DeviceRows, ResidentTrace};
use crate::rounds::{
    combine_endpoints, dense_rows, download, endpoint_terms, reduction_chunks, upload, BindPrefix,
    Buffer, Factors, RoundPlan, RoundScratch, HOST_PAIRS, REDUCE_THREADS, THREADS,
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
const PRODUCT_BYTES: usize = 3 << 30;

pub(crate) fn dense_cycles(local: usize) -> usize {
    local.min(dense_rows(2, PRODUCT_BYTES))
}

#[derive(Clone)]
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
        need_one: bool,
        gather: bool,
    },
}

impl ResidentTrace {
    pub(crate) fn prepare_spartan(
        &self,
        eq: &GruenSplitEqPolynomial<Scalar>,
        next: &[Next],
        source: Source,
    ) -> Result<(), CudaError> {
        let local = self.cycles / self.workers();
        let plans = RoundPlan::shards(eq, self.workers())?;
        let requests = next.iter().zip(plans).map(|(&next, plan)| Scan::Prepare {
            plan,
            next,
            local,
            source: source.clone(),
        });
        let _ = self.spartan(requests)?;
        Ok(())
    }

    pub(crate) fn spartan_round(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
        need_one: bool,
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        let pairs = pairs / self.workers();
        let gather = pairs <= HOST_PAIRS;
        let requests = (0..self.workers()).map(|_| Scan::Round {
            bind,
            pairs,
            need_one,
            gather,
        });
        let shards = self.spartan(requests).map_err(round_error)?;
        if gather {
            let values = shards
                .into_iter()
                .flat_map(|v| v.as_chunks::<2>().0.to_vec())
                .collect();
            Ok(SpartanRound::Dense(values))
        } else {
            let ([zero, infinity], one) =
                combine_endpoints(shards, need_one).map_err(round_error)?;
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
    stage: Stage,
}

enum Stage {
    Prefix(Prefix),
    Cached,
    Dense,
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
        rows: &DeviceRows,
        scan: Scan,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len() as u64;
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
        let (blocks, groups, threads) = match &scan {
            Scan::OuterRows { eq, kernel, .. } => {
                outer::grid(n, eq.width as u32, matches!(kernel, RowKernel::Uniskip(_)))
            }
            _ => (n.div_ceil(THREADS), 1, THREADS),
        };
        let grid = Grid::new(blocks * groups, threads);
        let reduce = |sums: &Buffer, cols: u32, out: &mut Buffer, spare: Option<&mut Buffer>| {
            let pass = |src: &Buffer, count: u32, chunks: u32, dst: &mut Buffer| {
                let needed = (cols * chunks) as usize;
                if dst.len() < needed {
                    return Err(CudaError::Contract {
                        operation: "Spartan reduction",
                        violation: Violation::LengthMismatch {
                            from: dst.len(),
                            to: needed,
                        },
                    });
                }
                // SAFETY: the preceding kernel wrote one row of count
                // partials per column. Each chunk produces one field.
                unsafe {
                    self.outer.outer_reduce.launch(
                        stream,
                        Grid::new(cols * chunks, REDUCE_THREADS),
                        src,
                        count,
                        chunks,
                        dst,
                    )
                }
            };
            let chunks = reduction_chunks(blocks);
            if chunks == 1 {
                return pass(sums, blocks, 1, out);
            }
            let mut temp;
            let intermediate = if let Some(spare) = spare {
                spare
            } else {
                temp = Buffer::alloc(stream, (cols * chunks) as usize)?;
                &mut temp
            };
            pass(sums, blocks, chunks, intermediate)?;
            pass(intermediate, chunks, 1, out)
        };
        let mut partials = Buffer::alloc(stream, blocks as usize * columns)?;
        let reserve = match &scan {
            Scan::OuterRows {
                kernel: RowKernel::Uniskip(_),
                ..
            } => Some(outer::dense_cycles(terms)),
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
                // BN254 openings have one block per outer weight in each
                // group. Fp128 uses two interleaved groups of 256-thread
                // blocks.
                unsafe {
                    match kernel {
                        RowKernel::Uniskip(_) => self.outer.outer_uniskip.launch(
                            stream,
                            grid,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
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
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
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
                let (pairs, dense) = match source {
                    Source::Outer(_) => (local, outer::dense_cycles(local)),
                    Source::Product(_) => (local / 2, dense_cycles(local) / 2),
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
                    stage: Stage::Prefix(Prefix {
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
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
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
                let width = u32::try_from(eq.len())
                    .ok()
                    .filter(|&width| width <= i32::MAX as u32)
                    .ok_or(CudaError::Contract {
                        operation: "Spartan grid",
                        violation: Violation::LaunchDimension { len: eq.len() },
                    })?;
                let weights = upload(stream, &eq)?;
                let mut out = Buffer::alloc(stream, high * 10)?;
                // SAFETY: live bounds the trace, the check above keeps the
                // width below 2^31, and each full-warp block owns ten outputs.
                unsafe {
                    self.product.product_fold.launch(
                        stream,
                        Grid::new(n, THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        next.noop(),
                        &weights,
                        width,
                        Scalar::from_u128(1 << 64),
                        &mut out,
                    )?;
                }
                return download(stream, &out, high * 10);
            }
            Scan::Round {
                bind,
                need_one,
                gather,
                ..
            } => {
                let Some(Tables {
                    data,
                    spare,
                    rounds: Some(Rounds { scratch, stage }),
                }) = self.tables.get_mut(&id)
                else {
                    return Err(CudaError::Contract {
                        operation: "Spartan round",
                        violation: Violation::MissingAllocation,
                    });
                };
                let eq = scratch.next(terms, bind.is_some())?;
                let count = endpoint_terms(need_one);
                let need_one = u32::from(need_one);
                if let Stage::Prefix(front) = stage {
                    let write = data.len() == 4 * terms;
                    let cache = cfg!(feature = "akita")
                        && matches!(front.source, Source::Outer(_))
                        && bind.is_none()
                        && terms >= 1024
                        && data.len() == 2 * terms;
                    let width = front.coefficients(stream, spare, bind)?;
                    let next = front.next;
                    // SAFETY: local is a power of two below 2^32, so the
                    // prefix width through the first write is at most 64.
                    // materialize checks the wire count. coefficients packs
                    // one scaled row per offset. live bounds all trace reads.
                    // RoundScratch::next validates the pair and factor ranges.
                    // At depth one, spare has terms fields, enough for
                    // 8*(INPUTS+1) coefficients, 512 guard entries and
                    // one u16 mask per cycle. Data fits both Bz values.
                    unsafe {
                        match front.source {
                            Source::Outer(_) if cache => self.outer.outer_cache.launch(
                                stream,
                                grid,
                                rows.values(),
                                rows.ids(),
                                rows.tails(),
                                live,
                                next.upc,
                                next.bits,
                                n,
                                spare,
                                data,
                                &scratch.weights,
                                eq.log_width,
                                eq.inner,
                                eq.outer,
                                need_one,
                                &mut scratch.partials,
                            )?,
                            Source::Outer(_) => self.outer.outer_tables.launch(
                                stream,
                                grid,
                                rows.values(),
                                rows.ids(),
                                rows.tails(),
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
                                need_one,
                                &mut scratch.partials,
                            )?,
                            Source::Product(_) => self.product.product_tables.launch(
                                stream,
                                grid,
                                rows.values(),
                                rows.ids(),
                                rows.tails(),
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
                                need_one,
                                &mut scratch.partials,
                            )?,
                        }
                    }
                    if write {
                        *stage = Stage::Dense;
                    } else if cache {
                        *stage = Stage::Cached;
                    }
                } else {
                    let r = bind.ok_or(CudaError::Contract {
                        operation: "Spartan dense bind",
                        violation: Violation::MissingAllocation,
                    })?;
                    if matches!(stage, Stage::Cached) {
                        // SAFETY: the cache transition occurs exactly once,
                        // after outer_cache wrote two Bz values and a guard
                        // mask per cycle. Each thread owns two cycles.
                        unsafe {
                            self.outer.outer_cached_bind.launch(
                                stream,
                                grid,
                                spare,
                                n,
                                r,
                                data,
                                &scratch.weights,
                                eq.log_width,
                                eq.inner,
                                eq.outer,
                                need_one,
                                &mut scratch.partials,
                            )?;
                        }
                        *stage = Stage::Dense;
                    } else {
                        // SAFETY: each bind halves the previous pair count.
                        // The prefix initialized data and spare fits 4*terms.
                        // RoundPlan stored this level's 2^log_width inner and
                        // terms >> log_width outer weights at eq.inner and
                        // eq.outer. Each block emits at most three partials,
                        // and partials was sized for the first and largest
                        // round.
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
                                need_one,
                                &mut scratch.partials,
                            )?;
                        }
                        std::mem::swap(data, spare);
                    }
                }
                if gather {
                    if !matches!(stage, Stage::Dense) {
                        return Err(CudaError::Contract {
                            operation: "Spartan hand-off",
                            violation: Violation::MissingAllocation,
                        });
                    }
                    let result = download(stream, data, 4 * terms)?;
                    self.release(id);
                    return Ok(result);
                }
                let temp = (!matches!(stage, Stage::Cached)).then_some(spare);
                reduce(&scratch.partials, count as u32, &mut scratch.out, temp)?;
                return download(stream, &scratch.out, count);
            }
        }
        let mut out = Buffer::alloc(stream, columns)?;
        if let Some(pairs) = reserve {
            // Grow the pool while the uni-skip runs. Both allocations were
            // admitted with the front and share the reduction's stream.
            let data = Buffer::alloc(stream, 4 * pairs)?;
            let mut spare = Buffer::alloc(stream, 2 * pairs)?;
            reduce(&partials, columns as u32, &mut out, Some(&mut spare))?;
            let _ = self.tables.insert(
                id,
                Tables {
                    data,
                    spare,
                    rounds: None,
                },
            );
        } else {
            reduce(&partials, columns as u32, &mut out, None)?;
        }
        download(stream, &out, columns)
    }
}
