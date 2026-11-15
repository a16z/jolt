use super::source::{CycleFields, Fields};
use super::*;

pub(super) struct AddressPlane {
    segments: DeviceBuffer<Segment>,
    primary: Fields,
    auxiliary: Fields,
    bounded: DeviceBuffer<u32>,
    hot: DeviceBuffer<HotSegment>,
    chunks: DeviceBuffer<HotChunk>,
    counts: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    lengths: DeviceBuffer<u32>,
    occupied: Vec<u32>,
    pub(super) bound: usize,
    source_aux: bool,
}
struct CyclePlane {
    segments: DeviceBuffer<Segment>,
    fields: CycleFields,
}
enum CycleState {
    Device(CyclePlane),
    Cpu {
        h: PrefixColumn<F>,
        inc: PrefixColumn<F>,
    },
}
pub(super) struct Sequence {
    gpu: Arc<Gpu>,
    pub(super) address: Arc<Mutex<AddressPlane>>,
    cycle: CycleState,
    scratch: Option<MessageScratch>,
    pending: Option<F>,
    bound: usize,
    log_t: usize,
    gamma: F,
}

struct MessageScratch {
    address: Reduction,
    hot: Reduction,
    endpoint: Option<Reduction>,
    cycle: Option<CycleScratch>,
}
struct CycleScratch {
    message: Reduction,
    endpoint: Option<Reduction>,
}

struct Reduction {
    partials: DeviceBuffer<F>,
    output: DeviceBuffer<F>,
    params: ReductionParams,
}
impl Reduction {
    fn new(gpu: &Gpu, rows: usize, columns: usize) -> Result<Self, MetalError> {
        let groups = rows.div_ceil(1024);
        Ok(Self {
            partials: DeviceBuffer::zeroed(&gpu.device, rows * columns)?,
            output: DeviceBuffer::zeroed(&gpu.device, groups * columns)?,
            params: ReductionParams {
                input_count: u32_len(rows)?,
                output_count: u32_len(groups)?,
                columns: u32_len(columns)?,
                reserved: 0,
            },
        })
    }
    fn encode<'a>(&'a self, gpu: &'a Gpu, batch: &mut Batch<'a>) -> Result<(), MetalError> {
        gpu.encode(
            batch,
            "ram_read_write_reduce",
            &[
                Binding::buffer(&self.partials),
                Binding::buffer(&self.output),
                Binding::value(&self.params),
            ],
            self.params.output_count as usize * THREADS,
        )
    }
    fn totals(&mut self) -> Result<Vec<F>, MetalError> {
        let mut totals = vec![F::zero(); self.params.columns as usize];
        let rows = self.params.output_count as usize;
        if rows != 0 {
            for (column, parts) in self.output.read()?.chunks_exact(rows).enumerate() {
                totals[column] = parts.iter().copied().sum();
            }
        }
        Ok(totals)
    }
}
impl Sequence {
    pub(super) fn new(
        gpu: Arc<Gpu>,
        mut layout: Layout,
        columns: &RamAccessColumns,
        rows: RandomAccessRows,
        log_t: usize,
        gamma: F,
    ) -> Result<(Self, Option<SparseSource>), MetalError> {
        let (primary, cycle, carry) = layout.fill(&gpu.device, columns, rows)?;
        let mut occupied = Vec::with_capacity(layout.segments.len());
        occupied.extend(
            layout
                .segments
                .iter()
                .enumerate()
                .filter_map(|(column, segment)| (segment.length != 0).then_some(column as u32)),
        );
        let address = AddressPlane {
            segments: DeviceBuffer::from_slice(&gpu.device, &layout.segments)?,
            primary,
            auxiliary: Fields::zeroed(&gpu.device, layout.hot_rows)?,
            bounded: DeviceBuffer::from_slice(&gpu.device, &layout.bounded)?,
            hot: DeviceBuffer::from_slice(&gpu.device, &layout.hot)?,
            chunks: DeviceBuffer::from_slice(&gpu.device, &layout.chunks)?,
            counts: DeviceBuffer::zeroed(&gpu.device, layout.chunks.len())?,
            offsets: DeviceBuffer::zeroed(&gpu.device, layout.chunks.len())?,
            lengths: DeviceBuffer::zeroed(&gpu.device, layout.hot.len())?,
            occupied,
            bound: 0,
            source_aux: false,
        };
        let cycle = CycleState::Device(CyclePlane {
            segments: DeviceBuffer::from_slice(&gpu.device, &layout.tiles)?,
            fields: cycle,
        });
        Ok((
            Self {
                gpu,
                address: Arc::new(Mutex::new(address)),
                cycle,
                scratch: None,
                pending: None,
                bound: 0,
                log_t,
                gamma,
            },
            carry,
        ))
    }

    /// The batching challenge, for a sequence built before it was drawn.
    #[cfg(feature = "parallel")]
    pub(super) fn set_gamma(&mut self, gamma: F) {
        self.gamma = gamma;
    }

    #[tracing::instrument(name="metal_ram_rw_round",skip_all,fields(bound=self.bound,bind=self.pending.is_some(),cycle_gpu=matches!(self.cycle,CycleState::Device(_)),gpu_s=tracing::field::Empty))]
    fn execute(&mut self, eq: Option<&GruenSplitEqPolynomial<F>>) -> Result<[F; 3], MetalError> {
        let bind = self.pending.take();
        let challenge = bind.unwrap_or_else(F::zero);
        let one = [F::one()];
        let (e_in, e_out) = eq.map_or((&one[..], &one[..]), |eq| {
            (eq.e_in_current(), eq.e_out_current())
        });
        let e_in = DeviceBuffer::from_slice(&self.gpu.device, e_in)?;
        let e_out = DeviceBuffer::from_slice(&self.gpu.device, e_out)?;
        let need_one = eq.is_some_and(|eq| {
            eq.round()
                .is_some_and(|round| round.linear_evals().1.is_zero())
                && !eq.current_scalar().is_zero()
        });
        let emit = eq.is_some();
        let mut address = self
            .address
            .lock()
            .map_err(|_| invalid("RAM address lock poisoned"))?;
        let cycle_rows = match &self.cycle {
            CycleState::Device(cycle) => cycle.segments.len(),
            CycleState::Cpu { .. } => 0,
        };
        let cycle_to_cpu =
            matches!(self.cycle, CycleState::Device(_)) && self.bound >= 12.min(self.log_t);
        let cycle_emit = emit && !cycle_to_cpu;
        if self.scratch.is_none() {
            // Allocate after capture temporaries are gone. Hot address slots
            // start at zero and only hot_prefix writes them, also as zero.
            self.scratch = Some(MessageScratch {
                address: Reduction::new(&self.gpu, address.segments.len(), 2)?,
                hot: Reduction::new(&self.gpu, address.chunks.len(), 2)?,
                endpoint: None,
                cycle: match self.cycle {
                    CycleState::Device(_) => Some(CycleScratch {
                        message: Reduction::new(&self.gpu, cycle_rows, 2)?,
                        endpoint: None,
                    }),
                    CycleState::Cpu { .. } => None,
                },
            });
        }
        let scratch = self
            .scratch
            .as_mut()
            .ok_or_else(|| invalid("RAM message scratch absent"))?;
        if need_one && scratch.endpoint.is_none() {
            scratch.endpoint = Some(Reduction::new(&self.gpu, address.segments.len(), 1)?);
        }
        if need_one && !cycle_to_cpu {
            if let Some(cycle) = &mut scratch.cycle {
                if cycle.endpoint.is_none() {
                    cycle.endpoint = Some(Reduction::new(&self.gpu, cycle_rows, 1)?);
                }
            }
        }
        let address_params = PhaseParams {
            work_items: u32_len(address.segments.len())?,
            output_stride: u32_len(address.segments.len())?,
            e_in_length: u32_len(e_in.len())?,
            bind: u32::from(bind.is_some()),
            emit_message: u32::from(emit),
            hot_source_aux: u32::from(address.source_aux),
            hot_threshold: COLD as u32,
            reserved: 0,
        };
        let bounded_params = PhaseParams {
            work_items: u32_len(address.bounded.len())?,
            ..address_params
        };
        let count_params = PhaseParams {
            work_items: u32_len(address.chunks.len())?,
            ..address_params
        };
        let prefix_params = PhaseParams {
            work_items: u32_len(address.hot.len())?,
            ..address_params
        };
        let hot_params = PhaseParams {
            output_stride: u32_len(address.chunks.len())?,
            hot_source_aux: u32::from(address.source_aux ^ bind.is_some()),
            ..count_params
        };
        let endpoint_params = EndpointParams {
            segments: u32_len(address.segments.len())?,
            e_in_length: u32_len(e_in.len())?,
            source_aux: hot_params.hot_source_aux,
            hot_threshold: TILE as u32,
            raf: 0,
        };
        let cycle_params = PhaseParams {
            work_items: u32_len(cycle_rows)?,
            output_stride: u32_len(cycle_rows)?,
            emit_message: u32::from(cycle_emit),
            hot_source_aux: 0,
            hot_threshold: u32::MAX,
            ..address_params
        };
        let cycle_endpoint_params = EndpointParams {
            segments: u32_len(cycle_rows)?,
            source_aux: 0,
            hot_threshold: u32::MAX,
            ..endpoint_params
        };
        let roots_params = RootsParams {
            segments: u32_len(cycle_rows)?,
            source_aux: 0,
            hot_threshold: 0,
            reserved: 0,
        };
        let mut cycle_roots = DeviceBuffer::<F>::zeroed(
            &self.gpu.device,
            if cycle_to_cpu { 2 * cycle_rows } else { 0 },
        )?;
        let a_fields = &address.primary;
        let aux = &address.auxiliary;
        let mut batch = Batch::new(&self.gpu.device)?;
        self.gpu.encode(
            &mut batch,
            "ram_read_write_address",
            &[
                Binding::buffer(&address.segments),
                Binding::buffer(&a_fields.blocks),
                Binding::buffer(&a_fields.previous),
                Binding::buffer(&a_fields.next),
                Binding::buffer(&a_fields.values),
                Binding::buffer(&a_fields.ra),
                Binding::buffer(&e_in),
                Binding::buffer(&e_out),
                Binding::buffer(&scratch.address.partials),
                Binding::value(&challenge),
                Binding::value(&address_params),
            ],
            address.segments.len().div_ceil(THREADS) * THREADS,
        )?;
        self.gpu.encode(
            &mut batch,
            "ram_read_write_address_bounded",
            &[
                Binding::buffer(&address.bounded),
                Binding::buffer(&address.segments),
                Binding::buffer(&a_fields.blocks),
                Binding::buffer(&a_fields.previous),
                Binding::buffer(&a_fields.next),
                Binding::buffer(&a_fields.values),
                Binding::buffer(&a_fields.ra),
                Binding::buffer(&e_in),
                Binding::buffer(&e_out),
                Binding::buffer(&scratch.address.partials),
                Binding::value(&challenge),
                Binding::value(&bounded_params),
            ],
            address.bounded.len() * THREADS,
        )?;
        if bind.is_some() {
            self.gpu.encode(
                &mut batch,
                "ram_read_write_address_hot_count",
                &[
                    Binding::buffer(&address.chunks),
                    Binding::buffer(&address.hot),
                    Binding::buffer(&address.segments),
                    Binding::buffer(&a_fields.blocks),
                    Binding::buffer(&aux.blocks),
                    Binding::buffer(&address.counts),
                    Binding::value(&count_params),
                ],
                address.chunks.len() * THREADS,
            )?;
            self.gpu.encode(
                &mut batch,
                "ram_read_write_address_hot_prefix",
                &[
                    Binding::buffer(&address.hot),
                    Binding::buffer(&address.segments),
                    Binding::buffer(&address.counts),
                    Binding::buffer(&address.offsets),
                    Binding::buffer(&address.lengths),
                    Binding::buffer(&scratch.address.partials),
                    Binding::value(&prefix_params),
                ],
                address.hot.len() * THREADS,
            )?;
            self.gpu.encode(
                &mut batch,
                "ram_read_write_address_hot_scatter",
                &[
                    Binding::buffer(&address.chunks),
                    Binding::buffer(&address.hot),
                    Binding::buffer(&address.segments),
                    Binding::buffer(&address.offsets),
                    Binding::buffer(&address.lengths),
                    Binding::buffer(&a_fields.blocks),
                    Binding::buffer(&a_fields.previous),
                    Binding::buffer(&a_fields.next),
                    Binding::buffer(&a_fields.values),
                    Binding::buffer(&a_fields.ra),
                    Binding::buffer(&aux.blocks),
                    Binding::buffer(&aux.previous),
                    Binding::buffer(&aux.next),
                    Binding::buffer(&aux.values),
                    Binding::buffer(&aux.ra),
                    Binding::value(&challenge),
                    Binding::value(&count_params),
                ],
                address.chunks.len() * THREADS,
            )?;
        }
        if emit {
            self.gpu.encode(
                &mut batch,
                "ram_read_write_address_hot_message",
                &[
                    Binding::buffer(&address.chunks),
                    Binding::buffer(&address.hot),
                    Binding::buffer(&address.segments),
                    Binding::buffer(&a_fields.blocks),
                    Binding::buffer(&a_fields.previous),
                    Binding::buffer(&a_fields.next),
                    Binding::buffer(&a_fields.values),
                    Binding::buffer(&a_fields.ra),
                    Binding::buffer(&aux.blocks),
                    Binding::buffer(&aux.previous),
                    Binding::buffer(&aux.next),
                    Binding::buffer(&aux.values),
                    Binding::buffer(&aux.ra),
                    Binding::buffer(&e_in),
                    Binding::buffer(&e_out),
                    Binding::buffer(&scratch.hot.partials),
                    Binding::value(&hot_params),
                ],
                address.chunks.len() * THREADS,
            )?;
            scratch.address.encode(&self.gpu, &mut batch)?;
            scratch.hot.encode(&self.gpu, &mut batch)?;
        }
        if need_one {
            let endpoint = scratch
                .endpoint
                .as_ref()
                .ok_or_else(|| invalid("RAM address endpoint scratch absent"))?;
            address.endpoint(
                &self.gpu,
                &mut batch,
                &e_in,
                &e_out,
                &endpoint.partials,
                &endpoint_params,
            )?;
            endpoint.encode(&self.gpu, &mut batch)?;
        }
        if let CycleState::Device(cycle) = &self.cycle {
            let cycle_scratch = scratch
                .cycle
                .as_ref()
                .ok_or_else(|| invalid("RAM cycle scratch absent"))?;
            let f = &cycle.fields;
            self.gpu.encode(
                &mut batch,
                "ram_read_write_cycle",
                &[
                    Binding::buffer(&cycle.segments),
                    Binding::buffer(&f.blocks),
                    Binding::buffer(&f.h),
                    Binding::buffer(&f.inc),
                    Binding::buffer(&e_in),
                    Binding::buffer(&e_out),
                    Binding::buffer(&cycle_scratch.message.partials),
                    Binding::value(&challenge),
                    Binding::value(&cycle_params),
                ],
                cycle_rows * THREADS,
            )?;
            if cycle_emit {
                cycle_scratch.message.encode(&self.gpu, &mut batch)?;
            }
            if need_one && !cycle_to_cpu {
                let cycle_endpoint = cycle_scratch
                    .endpoint
                    .as_ref()
                    .ok_or_else(|| invalid("RAM cycle endpoint scratch absent"))?;
                self.gpu.encode(
                    &mut batch,
                    "ram_read_write_endpoint",
                    &[
                        Binding::buffer(&cycle.segments),
                        Binding::buffer(&f.blocks),
                        Binding::buffer(&f.h),
                        Binding::buffer(&f.inc),
                        Binding::buffer(&f.blocks),
                        Binding::buffer(&f.h),
                        Binding::buffer(&f.inc),
                        Binding::buffer(&e_in),
                        Binding::buffer(&e_out),
                        Binding::buffer(&cycle_endpoint.partials),
                        Binding::value(&cycle_endpoint_params),
                    ],
                    cycle_rows * THREADS,
                )?;
                cycle_endpoint.encode(&self.gpu, &mut batch)?;
            }
            if cycle_to_cpu {
                self.gpu.encode(
                    &mut batch,
                    "ram_read_write_cycle_roots",
                    &[
                        Binding::buffer(&cycle.segments),
                        Binding::buffer(&f.h),
                        Binding::buffer(&f.inc),
                        Binding::buffer(&cycle_roots),
                        Binding::value(&roots_params),
                    ],
                    cycle_rows.div_ceil(THREADS) * THREADS,
                )?;
            }
        }
        let timing = batch.commit_and_wait()?;
        let _ = tracing::Span::current().record("gpu_s", timing.as_secs_f64());
        if bind.is_some() {
            address.bound += 1;
            address.source_aux = !address.source_aux;
        }
        drop(address);
        if cycle_to_cpu {
            let mut h = Vec::with_capacity(cycle_rows);
            let mut inc = Vec::with_capacity(cycle_rows);
            for pair in cycle_roots.read()?.as_chunks::<2>().0 {
                h.push(pair[0]);
                inc.push(pair[1]);
            }
            self.cycle = CycleState::Cpu {
                h: PrefixColumn {
                    values: h,
                    tail: [F::zero(); 2],
                },
                inc: PrefixColumn {
                    values: inc,
                    tail: [F::zero(); 2],
                },
            };
            drop(scratch.cycle.take());
        } else if let (CycleState::Cpu { h, inc }, Some(challenge)) = (&mut self.cycle, bind) {
            let _ = h.bind(challenge);
            let _ = inc.bind(challenge);
        }
        if let Some(eq) = eq {
            let address = scratch.address.totals()?;
            let hot = scratch.hot.totals()?;
            let one = if need_one {
                scratch
                    .endpoint
                    .as_mut()
                    .ok_or_else(|| invalid("RAM address endpoint scratch absent"))?
                    .totals()?[0]
            } else {
                F::zero()
            };
            let cycle = match &self.cycle {
                CycleState::Device(_) => {
                    let cycle_scratch = scratch
                        .cycle
                        .as_mut()
                        .ok_or_else(|| invalid("RAM cycle scratch absent"))?;
                    let c = cycle_scratch.message.totals()?;
                    [
                        c[0],
                        c[1],
                        if need_one {
                            cycle_scratch
                                .endpoint
                                .as_mut()
                                .ok_or_else(|| invalid("RAM cycle endpoint scratch absent"))?
                                .totals()?[0]
                        } else {
                            F::zero()
                        },
                    ]
                }
                CycleState::Cpu { h, inc } => {
                    let (q0, qi) = h.product_endpoints(inc, eq);
                    [
                        q0,
                        qi,
                        if need_one {
                            h.product_at_one(inc, eq)
                        } else {
                            F::zero()
                        },
                    ]
                }
            };
            let scale = F::one() + self.gamma;
            Ok([
                scale * (address[0] + hot[0]) + self.gamma * cycle[0],
                scale * (address[1] + hot[1]) + self.gamma * cycle[1],
                scale * one + self.gamma * cycle[2],
            ])
        } else {
            Ok([F::zero(); 3])
        }
    }
}

impl ResidentCycle<F> for Sequence {
    fn bind(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        if self.pending.is_some() || self.bound >= self.log_t {
            return Err(compute_error(invalid("RAM resident bind sequence")));
        }
        self.pending = Some(challenge);
        self.bound += 1;
        Ok(())
    }
    fn message(&mut self, eq: &GruenSplitEqPolynomial<F>) -> Result<[F; 3], SumcheckError<F>> {
        self.execute(Some(eq)).map_err(compute_error)
    }
    fn finish(mut self: Box<Self>) -> Result<(AddressMajorMatrix<F>, F), SumcheckError<F>> {
        if self.bound != self.log_t {
            return Err(compute_error(invalid(
                "RAM cycle handoff before final bind",
            )));
        }
        let _ = self.execute(None).map_err(compute_error)?;
        let CycleState::Cpu { inc, .. } = &self.cycle else {
            return Err(compute_error(invalid("RAM cycle roots absent")));
        };
        let value = inc.value(0);
        // Admission takes max(round scratch, final roots), not their sum.
        drop(self.scratch.take());
        let matrix = self
            .address
            .lock()
            .map_err(|_| compute_error(invalid("RAM address lock poisoned")))?
            .roots(&self.gpu)
            .map_err(compute_error)?;
        Ok((matrix, value))
    }
}
impl AddressPlane {
    #[cfg(test)]
    pub(super) fn route_counts(&self) -> (usize, usize, usize) {
        (
            self.occupied.len() - self.bounded.len() - self.hot.len(),
            self.bounded.len(),
            self.hot.len(),
        )
    }

    fn endpoint<'a>(
        &'a self,
        gpu: &'a Gpu,
        batch: &mut Batch<'a>,
        e_in: &'a DeviceBuffer<F>,
        e_out: &'a DeviceBuffer<F>,
        output: &'a DeviceBuffer<F>,
        params: &'a EndpointParams,
    ) -> Result<(), MetalError> {
        gpu.encode(
            batch,
            "ram_read_write_endpoint",
            &[
                Binding::buffer(&self.segments),
                Binding::buffer(&self.primary.blocks),
                Binding::buffer(&self.primary.ra),
                Binding::buffer(&self.primary.values),
                Binding::buffer(&self.auxiliary.blocks),
                Binding::buffer(&self.auxiliary.ra),
                Binding::buffer(&self.auxiliary.values),
                Binding::buffer(e_in),
                Binding::buffer(e_out),
                Binding::buffer(output),
                Binding::value(params),
            ],
            self.segments.len() * THREADS,
        )
    }
    #[tracing::instrument(name="metal_ram_raf_prepare",skip_all,fields(addresses=self.segments.len()))]
    pub(super) fn raf(&mut self, gpu: &Gpu, e_in: &[F], e_out: &[F]) -> Result<Vec<F>, MetalError> {
        let e_in = DeviceBuffer::from_slice(&gpu.device, e_in)?;
        let e_out = DeviceBuffer::from_slice(&gpu.device, e_out)?;
        let mut output = DeviceBuffer::zeroed(&gpu.device, self.segments.len())?;
        let params = EndpointParams {
            segments: u32_len(self.segments.len())?,
            e_in_length: u32_len(e_in.len())?,
            source_aux: 0,
            hot_threshold: TILE as u32,
            raf: 1,
        };
        let hot_partials = DeviceBuffer::<F>::zeroed(&gpu.device, self.chunks.len())?;
        let mut batch = Batch::new(&gpu.device)?;
        self.endpoint(gpu, &mut batch, &e_in, &e_out, &output, &params)?;
        gpu.encode(
            &mut batch,
            "ram_read_write_raf_hot",
            &[
                Binding::buffer(&self.chunks),
                Binding::buffer(&self.hot),
                Binding::buffer(&self.segments),
                Binding::buffer(&self.primary.blocks),
                Binding::buffer(&e_in),
                Binding::buffer(&e_out),
                Binding::buffer(&hot_partials),
                Binding::value(&params),
            ],
            self.chunks.len() * THREADS,
        )?;
        gpu.encode(
            &mut batch,
            "ram_read_write_raf_hot_reduce",
            &[
                Binding::buffer(&self.hot),
                Binding::buffer(&hot_partials),
                Binding::buffer(&output),
            ],
            self.hot.len() * THREADS,
        )?;
        let _ = batch.commit_and_wait()?;
        Ok(output.read()?.to_vec())
    }
    #[tracing::instrument(name = "metal_ram_rw_address_handoff", skip_all)]
    fn roots(&mut self, gpu: &Gpu) -> Result<AddressMajorMatrix<F>, MetalError> {
        let mut output = DeviceBuffer::<F>::zeroed(&gpu.device, self.segments.len() * 4)?;
        let params = RootsParams {
            segments: u32_len(self.segments.len())?,
            source_aux: u32::from(self.source_aux),
            hot_threshold: TILE as u32,
            reserved: 0,
        };
        let p = &self.primary;
        let a = &self.auxiliary;
        let mut batch = Batch::new(&gpu.device)?;
        gpu.encode(
            &mut batch,
            "ram_read_write_roots",
            &[
                Binding::buffer(&self.segments),
                Binding::buffer(&p.previous),
                Binding::buffer(&p.next),
                Binding::buffer(&p.values),
                Binding::buffer(&p.ra),
                Binding::buffer(&a.previous),
                Binding::buffer(&a.next),
                Binding::buffer(&a.values),
                Binding::buffer(&a.ra),
                Binding::buffer(&output),
                Binding::value(&params),
            ],
            self.segments.len().div_ceil(THREADS) * THREADS,
        )?;
        let _ = batch.commit_and_wait()?;
        let fields = output.read()?;
        let entries = self
            .occupied
            .iter()
            .map(|&col| {
                let f = &fields[col as usize * 4..][..4];
                AddressMajorEntry {
                    row: 0,
                    col,
                    prev_val: f[0],
                    next_val: f[1],
                    val: f[2],
                    ra: f[3],
                }
            })
            .collect();
        Ok(AddressMajorMatrix { entries })
    }
}
