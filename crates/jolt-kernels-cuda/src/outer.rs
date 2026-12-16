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
        let partials = INPUTS * (1 + local.div_ceil(THREADS as usize));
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
        uniskip: bool,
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

impl CudaOuter {
    fn rows<const N: usize>(
        &self,
        cycle: &[Scalar],
        scales: &[Scalar],
    ) -> Result<[Scalar; N], CudaError> {
        let (outer, inner) = cycle.split_at(cycle.len().div_ceil(2));
        let outer = EqPolynomial::evals(outer, None);
        let inner = EqPolynomial::evals(inner, None);
        let factors = Factors::shards(&inner, &outer, scales, self.trace.workers());
        combine(
            self.trace
                .outer(self.next.iter().zip(factors).map(|(&next, eq)| Scan::Rows {
                    next,
                    eq,
                    uniskip: N == NODES,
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
        self.rows(
            cycle,
            &[
                first,
                first * radix,
                stream,
                stream * radix,
                stream * radix * radix,
            ],
        )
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

    fn openings(&self, cycle: &[Scalar]) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        self.rows::<INPUTS>(cycle, &[Scalar::one(), Scalar::from_u128(1 << 64)])
            .map(Vec::from)
            .map_err(round_error)
    }
}

pub(crate) struct OuterWorker {
    kernels: OuterKernels<Scalar>,
    tables: HashMap<u64, Tables>,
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
            Scan::Rows { eq, uniskip, .. } => (eq.terms, if *uniskip { NODES } else { INPUTS }),
            Scan::Round { eq, .. } => (eq.terms, 3),
            Scan::Tables { local, .. } => (*local, 0),
        };
        let n = u32::try_from(terms).map_err(|_| CudaError::Contract {
            operation: "outer grid",
            violation: Violation::LaunchDimension { len: terms },
        })?;
        let blocks = n.div_ceil(THREADS);
        let grid = Grid::new(blocks, THREADS);
        let mut partials = Buffer::alloc(stream, blocks as usize * columns)?;
        match scan {
            Scan::Rows { next, eq, uniskip } => {
                let weights = upload(stream, &eq.values)?;
                let width = eq.width as u32;
                // SAFETY: live bounds all row reads. Factors::shards supplies
                // one width per scale and terms/width high weights. Each
                // full-warp block emits one partial per column.
                unsafe {
                    if uniskip {
                        self.kernels.outer_uniskip.launch(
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
                        self.kernels.outer_openings.launch(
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
            Scan::Tables { next, weights, .. } => {
                let coefficients = upload(stream, &weights)?;
                let mut data = Buffer::alloc(stream, terms * 4)?;
                let spare = Buffer::alloc(stream, terms * 2)?;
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
                    Tables {
                        data,
                        spare,
                        pairs: terms,
                    },
                );
                return Ok(Vec::new());
            }
            Scan::Round { bind, eq } => {
                let tables = self.tables.get_mut(&id).ok_or(CudaError::Contract {
                    operation: "outer tables",
                    violation: Violation::MissingAllocation,
                })?;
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
        download(stream, &out, columns)
    }
}

#[cfg(all(test, feature = "cuda"))]
#[expect(clippy::unwrap_used, reason = "test fixtures")]
mod gpu {
    use jolt_claims::protocols::jolt::geometry::spartan::SpartanOuterDimensions;
    use jolt_claims::NoChallenges;
    use jolt_kernels::reference::spartan_outer::ReferenceOuterRemainder;
    use jolt_kernels::ReferenceBackend;
    use jolt_poly::lagrange::centered_domain_start;
    use jolt_verifier::stages::stage1::outer_remainder::outer_remainder_input_values_from_uniskip_output;

    use super::*;
    use crate::{tests::fixture, CudaBackend, CudaConfig, Policy};
    use jolt_kernels::PrepareKernel;
    use std::any::type_name;

    #[test]
    fn outer_front_rounds_and_openings_match_reference() {
        let backend = CudaBackend::new(CudaConfig {
            devices: vec![0, 0],
            policy: Policy::Strict,
            ..Default::default()
        })
        .unwrap();
        let (front, remainder) = backend.paired::<CudaOuter>(
            Box::new(ReferenceBackend),
            Box::new(ReferenceOuterRemainder),
        );
        let reference: &dyn UniskipKernel<Scalar, Relation> = &ReferenceBackend;
        let log_t = 11;
        let tau: Vec<_> = (0..log_t + 2)
            .map(|i| Scalar::from_u64(13 * i as u64 + 37))
            .collect();
        // These extraction fixtures satisfy the pair of RAM-address constraints
        // at the first base node, but need not satisfy the complete R1CS.
        let r = Scalar::from_i64(centered_domain_start(SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE).unwrap());
        let relation = Relation::new(SpartanOuterDimensions::rv64(log_t), tau.clone(), r);
        for physical in [1003, 1733] {
            let witness = fixture(log_t, physical);
            let mut cpu = ProofSession::default();
            let mut gpu = ProofSession::default();
            reference.prepare(&mut cpu, log_t, &tau, &witness).unwrap();
            front.prepare(&mut gpu, log_t, &tau, &witness).unwrap();
            let poly = reference.first_round_poly(&mut cpu, &[], &()).unwrap();
            assert_eq!(front.first_round_poly(&mut gpu, &[], &()).unwrap(), poly);
            let mut claim = poly.evaluate(r);
            let claims = outer_remainder_input_values_from_uniskip_output(claim);
            let points = Default::default();
            let challenges = NoChallenges::default();
            let inputs = || ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            };
            let mut expected = ReferenceOuterRemainder
                .prepare(&mut cpu, &witness, inputs())
                .unwrap();
            let mut actual = remainder.prepare(&mut gpu, &witness, inputs()).unwrap();
            assert!(actual.implementation().contains(type_name::<CudaOuter>()));
            let mut bind = None;
            for round in 0..=log_t {
                let poly = expected.prove_round(bind, round, claim).unwrap();
                assert_eq!(
                    actual.prove_round(bind, round, claim).unwrap(),
                    poly,
                    "round {round}"
                );
                let challenge = Scalar::from_u64(11 * round as u64 + 29);
                claim = poly.evaluate(challenge);
                bind = Some(challenge);
            }
            expected.finish_rounds(bind.unwrap()).unwrap();
            actual.finish_rounds(bind.unwrap()).unwrap();
            assert_eq!(
                actual.output_claims(&claims).unwrap(),
                expected.output_claims(&claims).unwrap()
            );
        }
    }
}
