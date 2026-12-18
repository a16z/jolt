use std::collections::HashMap;
use std::sync::Arc;

use jolt_claims::protocols::composed::r1cs::{
    rv64::NUM_R1CS_INPUTS as INPUTS, SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE,
};
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::{One, Ring};
use jolt_kernels::__device::{
    OptimizedOuterRemainder, OptimizedOuterUniskip, OuterScan, OuterScanner,
};
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, UnivariatePoly};
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage1::outer_remainder::OuterRemainder;
use jolt_witness::RandomAccessRows;

use crate::abi::OuterKernels;
use crate::resident::ResidentTrace;
use crate::rounds::{combine, download, round_error, upload, Buffer, Factors, HOST_PAIRS};
use crate::slot::{device_error, Decline, Kernel, Plan, PlanContext};
use crate::uniskip::{Next, Paired};
use crate::Scalar;

type Relation = OuterRemainder<Scalar>;
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/outer.fatbin"));
const THREADS: u32 = 128;
const NODES: usize = SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE - 1;

impl Paired for CudaOuter {
    type Relation = Relation;
    type Inputs = ();
    fn plan(cx: PlanContext, log_t: usize) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        if !cycles.is_power_of_two() || cycles.ilog2() as usize != log_t {
            return Err(Decline::UnsupportedShape("outer trace domain mismatch"));
        }
        let local = cycles / cx.workers;
        if local < 512 {
            return Err(Decline::BelowMinimumSize);
        }
        if local > u32::MAX as usize {
            return Err(Decline::UnsupportedShape("outer shard too large"));
        }
        let inner = 1 << (log_t / 2);
        let outer = local / inner;
        let coefficients = 8 * (INPUTS + 1);
        let blocks = local.div_ceil(THREADS as usize);
        let partials = INPUTS * (1 + blocks.max(outer));
        // Two [Az,Bz] buffers, the second at half size, plus either the
        // linear forms or the largest reduction and split equality factors.
        let fields = 6 * local + coefficients.max(partials + 5 * inner + outer);
        cx.trace(fields * size_of::<<Scalar as AbiType>::Device>())
    }

    fn begin(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[Scalar],
        trace: Arc<ResidentTrace>,
        next: Vec<Next>,
    ) -> Result<Self, KernelError<Scalar>> {
        let scanner = Self { trace, next };
        OptimizedOuterUniskip::with_scanner(session, rows, tau, &scanner)?;
        Ok(scanner)
    }

    fn first_round(
        session: &mut ProofSession,
        tau: &[Scalar],
        inputs: &(),
    ) -> Result<UnivariatePoly<Scalar>, KernelError<Scalar>> {
        OptimizedOuterUniskip.first_round_poly(session, tau, inputs)
    }

    fn remainder(
        self,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedOuterRemainder::with_scanner(session, inputs, self)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaOuter {
    trace: Arc<ResidentTrace>,
    next: Vec<Next>,
}

pub(crate) enum Scan {
    Rows {
        next: Next,
        eq: Factors,
        kernel: RowKernel,
    },
    Tables {
        next: Next,
        local: usize,
        weights: Arc<[Scalar]>,
    },
    Round {
        bind: Option<Scalar>,
        eq: Factors,
    },
}

/// A row kernel with the inner-factor scales that its `eq` layout holds.
#[derive(Clone, Copy)]
pub(crate) enum RowKernel {
    Uniskip([Scalar; 5]),
    Openings([Scalar; 2]),
}

impl RowKernel {
    fn scales(&self) -> &[Scalar] {
        match self {
            Self::Uniskip(scales) => scales,
            Self::Openings(scales) => scales,
        }
    }

    fn columns(&self) -> usize {
        match self {
            Self::Uniskip(_) => NODES,
            Self::Openings(_) => INPUTS,
        }
    }

    /// The bounds contract of `outer_uniskip` and `outer_openings`: one
    /// `width`-sized table per scale, then one outer weight per `width` terms.
    fn check(&self, eq: &Factors) -> Result<(), CudaError> {
        let layout = (eq.width > 0 && eq.terms.is_multiple_of(eq.width))
            .then(|| self.scales().len() * eq.width + eq.terms / eq.width);
        if layout == Some(eq.values.len()) {
            return Ok(());
        }
        Err(CudaError::Contract {
            operation: "outer row factors",
            violation: Violation::LengthMismatch {
                from: eq.values.len(),
                to: layout.unwrap_or_default(),
            },
        })
    }
}

impl CudaOuter {
    fn rows<const N: usize>(
        &self,
        cycle: &[Scalar],
        kernel: RowKernel,
    ) -> Result<[Scalar; N], CudaError> {
        let (outer, inner) = cycle.split_at(cycle.len().div_ceil(2));
        let outer = EqPolynomial::evals(outer, None);
        let inner = EqPolynomial::evals(inner, None);
        let factors = Factors::shards(&inner, &outer, kernel.scales(), self.trace.workers());
        combine(
            self.trace
                .outer(self.next.iter().zip(factors).map(|(&next, eq)| Scan::Rows {
                    next,
                    eq,
                    kernel,
                }))?,
        )
    }
}

impl OuterScanner<Scalar> for CudaOuter {
    fn uniskip(
        &self,
        cycle: &[Scalar],
        stream: Scalar,
    ) -> Result<[Scalar; NODES], KernelError<Scalar>> {
        let radix = Scalar::from_u128(1 << 64);
        let first = Scalar::one() - stream;
        let scales = [
            first,
            first * radix,
            stream,
            stream * radix,
            stream * radix * radix,
        ];
        self.rows(cycle, RowKernel::Uniskip(scales))
            .map_err(device_error)
    }

    fn materialize(&self, coefficients: &[[Scalar; 4]]) -> Result<(), KernelError<Scalar>> {
        if coefficients.len() != INPUTS + 1 {
            return Err(KernelError::InvariantViolation {
                reason: "outer column count disagrees with RV64",
            });
        }
        let radix = Scalar::from_u128(1 << 64);
        let weights: Arc<[Scalar]> = coefficients
            .iter()
            .flatten()
            .flat_map(|&w| [w, w * radix])
            .collect();
        let local = self.trace.cycles / self.trace.workers();
        let requests = self.next.iter().map(|&next| Scan::Tables {
            next,
            local,
            weights: Arc::clone(&weights),
        });
        let _ = self.trace.outer(requests).map_err(device_error)?;
        Ok(())
    }

    fn round(
        &self,
        bind: Option<Scalar>,
        inner: &[Scalar],
        outer: &[Scalar],
    ) -> Result<OuterScan<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let scales = [Scalar::one()];
        let requests =
            Factors::shards(inner, outer, &scales, workers).map(|eq| Scan::Round { bind, eq });
        let shards = self.trace.outer(requests).map_err(round_error)?;
        if inner.len() * outer.len() / workers <= HOST_PAIRS {
            let values = shards
                .into_iter()
                .flat_map(|v| v.as_chunks::<2>().0.to_vec())
                .collect();
            Ok(OuterScan::Dense(values))
        } else {
            let [zero, infinity, one] = combine(shards).map_err(round_error)?;
            Ok(OuterScan::Endpoints {
                zero,
                infinity,
                one,
            })
        }
    }

    fn openings(&self, cycle: &[Scalar]) -> Result<[Scalar; INPUTS], SumcheckKernelError<Scalar>> {
        let scales = [Scalar::one(), Scalar::from_u128(1 << 64)];
        self.rows(cycle, RowKernel::Openings(scales))
            .map_err(round_error)
    }
}

pub(crate) struct OuterWorker {
    kernels: OuterKernels<Scalar>,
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

impl OuterWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: outer.cu includes the generated OuterKernels ABI for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
    }

    fn reserved(&mut self, id: u64, pairs: usize) -> Result<(Buffer, Buffer), CudaError> {
        let Some(Workspace::Reserved { data, spare }) = self.tables.remove(&id) else {
            return Err(CudaError::Contract {
                operation: "outer table reservation",
                violation: Violation::MissingAllocation,
            });
        };
        for (from, to) in [(data.len(), 4 * pairs), (spare.len(), 2 * pairs)] {
            if from != to {
                return Err(CudaError::Contract {
                    operation: "outer table reservation",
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
            Scan::Rows { eq, kernel, .. } => {
                kernel.check(eq)?;
                (eq.terms, kernel.columns())
            }
            Scan::Round { eq, .. } => (eq.terms, 3),
            Scan::Tables { local, .. } => (*local, 0),
        };
        let n = u32::try_from(terms).map_err(|_| CudaError::Contract {
            operation: "outer grid",
            violation: Violation::LaunchDimension { len: terms },
        })?;
        const GROUPS: u32 = OuterKernels::<Scalar>::OPENING_GROUPS;
        let (blocks, groups) = match &scan {
            Scan::Rows {
                eq,
                kernel: RowKernel::Openings(_),
                ..
            } if GROUPS > 1 => (n / eq.width as u32, GROUPS),
            _ => (n.div_ceil(THREADS), 1),
        };
        let grid = Grid::new(blocks * groups, THREADS);
        let mut partials = Buffer::alloc(stream, blocks as usize * columns)?;
        let reserve = match &scan {
            Scan::Rows {
                kernel: RowKernel::Uniskip(_),
                ..
            } => Some(terms),
            _ => None,
        };
        match scan {
            Scan::Rows { next, eq, kernel } => {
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
                        RowKernel::Uniskip(_) => self.kernels.outer_uniskip.launch(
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
                        RowKernel::Openings(_) => self.kernels.outer_openings.launch(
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
            Scan::Tables { next, weights, .. } => {
                let coefficients = upload(stream, &weights)?;
                let (mut data, spare) = self.reserved(id, terms)?;
                // SAFETY: materialize checks the full coefficient count.
                // live bounds the trace and each thread writes four entries.
                unsafe {
                    self.kernels.outer_tables.launch(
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
            Scan::Round { bind, eq } => {
                let Some(Workspace::Active(tables)) = self.tables.get_mut(&id) else {
                    return Err(CudaError::Contract {
                        operation: "outer tables",
                        violation: Violation::MissingAllocation,
                    });
                };
                let expected = terms << usize::from(bind.is_some());
                if expected != tables.pairs {
                    return Err(CudaError::Contract {
                        operation: "outer bind",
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
                    self.kernels.outer_round.launch(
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
            self.kernels.outer_reduce.launch(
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
