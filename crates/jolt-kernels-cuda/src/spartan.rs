use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::{One, Ring};
use jolt_kernels::__device::SpartanRound;
use jolt_kernels::SumcheckKernelError;
use jolt_riscv::JoltTraceRow;

use crate::abi::{OuterKernels, ProductKernels};
use crate::outer::{INPUTS, NODES};
use crate::resident::ResidentTrace;
use crate::rounds::{combine, download, round_error, upload, Buffer, Factors, HOST_PAIRS};
use crate::uniskip::Next;
use crate::Scalar;

pub(crate) const THREADS: u32 = 128;

impl Next {
    fn noop(self) -> u32 {
        u32::from(self.bits as u32 == 0)
    }
}

pub(crate) enum Scan {
    OuterRows {
        next: Next,
        eq: Factors,
        uniskip: bool,
    },
    OuterTables {
        next: Next,
        local: usize,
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
        weights: Arc<[Scalar; 5]>,
    },
    ProductFold {
        next: Next,
        eq: Arc<[Scalar]>,
        high: usize,
    },
    Round {
        bind: Option<Scalar>,
        eq: Factors,
    },
}

impl ResidentTrace {
    pub(crate) fn spartan_round(
        &self,
        bind: Option<Scalar>,
        inner: &[Scalar],
        outer: &[Scalar],
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.workers();
        let scales = [Scalar::one()];
        let requests =
            Factors::shards(inner, outer, &scales, workers).map(|eq| Scan::Round { bind, eq });
        let shards = self.spartan(requests).map_err(round_error)?;
        if inner.len() * outer.len() / workers <= HOST_PAIRS {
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
    tables: HashMap<u64, Workspace>,
}

enum Workspace {
    Reserved { data: Buffer, spare: Buffer },
    Active(Tables),
}

struct Tables {
    data: Buffer,
    spare: Buffer,
    pairs: usize,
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
        let Some(Workspace::Reserved { data, spare }) = self.tables.remove(&id) else {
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
            Scan::OuterRows { eq, uniskip, .. } => {
                (eq.terms, if *uniskip { NODES } else { INPUTS })
            }
            Scan::Round { eq, .. } => (eq.terms, 3),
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
                eq, uniskip: false, ..
            } if GROUPS > 1 => (n / eq.width as u32, GROUPS),
            _ => (n.div_ceil(THREADS), 1),
        };
        let grid = Grid::new(blocks * groups, THREADS);
        let mut partials = Buffer::alloc(stream, blocks as usize * columns)?;
        let reserve = match &scan {
            Scan::OuterRows { uniskip: true, .. } => Some(terms),
            Scan::ProductUniskip { .. } => Some(terms / 2),
            _ => None,
        };
        match scan {
            Scan::OuterRows { next, eq, uniskip } => {
                let weights = upload(stream, &eq.values)?;
                let width = eq.width as u32;
                // SAFETY: live bounds all row reads. Factors::shards supplies
                // one width per scale and terms/width high weights. Each
                // block emits one partial per column in its group. Grouped
                // openings have one block per outer weight in each group.
                unsafe {
                    if uniskip {
                        self.outer.outer_uniskip.launch(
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
                        )?;
                    } else {
                        self.outer.outer_openings.launch(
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
                        )?;
                    }
                }
            }
            Scan::OuterTables { next, weights, .. } => {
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
                    Workspace::Active(Tables {
                        data,
                        spare,
                        pairs: terms,
                    }),
                );
                return Ok(Vec::new());
            }
            Scan::ProductUniskip { next, eq, weights } => {
                let coefficients = upload(stream, weights.as_flattened())?;
                let factors = upload(stream, &eq.values)?;
                // SAFETY: the two weight rows are fixed size. The split
                // factors cover all n cycles and each block writes two sums.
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
            Scan::ProductTables { next, weights, .. } => {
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
                    Workspace::Active(Tables {
                        data,
                        spare,
                        pairs: terms / 2,
                    }),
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
            Scan::Round { bind, eq } => {
                let Some(Workspace::Active(tables)) = self.tables.get_mut(&id) else {
                    return Err(CudaError::Contract {
                        operation: "Spartan tables",
                        violation: Violation::MissingAllocation,
                    });
                };
                let expected = terms << usize::from(bind.is_some());
                if expected != tables.pairs {
                    return Err(CudaError::Contract {
                        operation: "Spartan bind",
                        violation: Violation::LengthMismatch {
                            from: tables.pairs,
                            to: expected,
                        },
                    });
                }
                let weights = upload(stream, &eq.values)?;
                // SAFETY: the pair count check bounds the reads and each
                // bind halves it, so spare fits 4*terms. The buffers are
                // disjoint. Each block emits three partials.
                unsafe {
                    self.outer.outer_round.launch(
                        stream,
                        grid,
                        &tables.data,
                        n,
                        u32::from(bind.is_some()),
                        bind.unwrap_or_default(),
                        &mut tables.spare,
                        &weights,
                        eq.width as u32,
                        &mut partials,
                    )?;
                }
                if bind.is_some() {
                    std::mem::swap(&mut tables.data, &mut tables.spare);
                    tables.pairs = terms;
                }
                if terms <= HOST_PAIRS {
                    let result = download(stream, &tables.data, 4 * terms)?;
                    self.release(id);
                    return Ok(result);
                }
            }
        }
        let mut out = Buffer::alloc(stream, columns)?;
        // SAFETY: the launch above wrote blocks partials per column.
        unsafe {
            self.outer.outer_reduce.launch(
                stream,
                Grid::new(columns as u32, THREADS),
                &partials,
                blocks,
                &mut out,
            )?;
        }
        if let Some(pairs) = reserve {
            // Grow the pool while the uni-skip runs. Both allocations were
            // admitted with the front and share the reduction's stream.
            let data = Buffer::alloc(stream, 4 * pairs)?;
            let spare = Buffer::alloc(stream, 2 * pairs)?;
            let _ = self.tables.insert(id, Workspace::Reserved { data, spare });
        }
        download(stream, &out, columns)
    }
}
