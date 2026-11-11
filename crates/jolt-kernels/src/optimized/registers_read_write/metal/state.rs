use std::path::Path;

use bytemuck::{CheckedBitPattern, NoUninit};

use super::message::MessageBuffers;
use super::*;

use super::native::{MemoryPlan, NativeIncrements, NativeRows};
use super::topology::{Topology, TopologyQueue};

fn capture_register_buffer<T: CheckedBitPattern + NoUninit>(
    root: &Path,
    name: &str,
    buffer: &mut DeviceBuffer<T>,
) -> Result<(), MetalError> {
    std::fs::write(root.join(name), bytemuck::cast_slice(buffer.read()?))
        .map_err(|error| invalid(&format!("register capture: {error}")))
}

struct Native {
    entries: NativeRows,
    raw_inc: Arc<Mutex<DeviceBuffer<i128>>>,
    rows: usize,
    first: Option<F>,
}

enum Coefficients<V = F, C = u32> {
    Indexed(DeviceBuffer<C>),
    Direct {
        ra: DeviceBuffer<V>,
        wa: DeviceBuffer<V>,
        unused_codes: DeviceBuffer<u32>,
    },
}

struct Sparse<V = F, B = [u64; 2], C = u32> {
    topology: Topology,
    values: DeviceBuffer<V>,
    boundaries: DeviceBuffer<B>,
    coeffs: Coefficients<V, C>,
    inc: DeviceBuffer<V>,
}

#[derive(Default)]
struct RetiredPayload {
    values: Option<DeviceBuffer<F>>,
    boundaries: Option<DeviceBuffer<[u64; 2]>>,
    codes: Option<DeviceBuffer<u32>>,
    ra: Option<DeviceBuffer<F>>,
    wa: Option<DeviceBuffer<F>>,
    inc: Option<DeviceBuffer<F>>,
}

impl RetiredPayload {
    fn from_sparse(state: Sparse) -> Self {
        let mut spare = Self {
            values: Some(state.values),
            boundaries: Some(state.boundaries),
            inc: Some(state.inc),
            ..Self::default()
        };
        match state.coeffs {
            Coefficients::Indexed(codes) => spare.codes = Some(codes),
            Coefficients::Direct { ra, wa, .. } => {
                spare.ra = Some(ra);
                spare.wa = Some(wa);
            }
        }
        // Old topology and inactive dummy are not reusable payloads.
        spare
    }

    fn trim<T>(buffer: &mut Option<DeviceBuffer<T>>, len: usize) -> Result<(), MetalError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| invalid("reuse logical size overflow"))?;
        if buffer.as_ref().is_some_and(|value| {
            let capacity = value.allocation_bytes();
            capacity < bytes || bytes == 0
        }) {
            *buffer = None;
        }
        Ok(())
    }

    fn planned<T>(buffer: Option<&DeviceBuffer<T>>, len: usize) -> Result<usize, MetalError> {
        match buffer {
            Some(buffer) => Ok(buffer.allocation_bytes()),
            None => len
                .checked_mul(size_of::<T>())
                .ok_or_else(|| invalid("reuse logical size overflow")),
        }
    }

    fn planned_bytes(&self, entries: usize, inc: usize, direct: bool) -> Result<usize, MetalError> {
        let mut bytes = 0usize;
        for plane in [
            Self::planned(self.values.as_ref(), entries)?,
            Self::planned(self.boundaries.as_ref(), entries)?,
            Self::planned(self.inc.as_ref(), inc)?,
            Self::planned(self.codes.as_ref(), if direct { 0 } else { entries })?,
            Self::planned(self.ra.as_ref(), if direct { entries } else { 0 })?,
            Self::planned(self.wa.as_ref(), if direct { entries } else { 0 })?,
        ] {
            bytes = bytes
                .checked_add(plane)
                .ok_or_else(|| invalid("reuse capacity overflow"))?;
        }
        Ok(bytes)
    }

    fn prepare(
        &mut self,
        entries: usize,
        inc: usize,
        direct: bool,
        input: usize,
        budget: usize,
        increment_budget: usize,
    ) -> Result<(), MetalError> {
        Self::trim(&mut self.values, entries)?;
        Self::trim(&mut self.boundaries, entries)?;
        Self::trim(&mut self.inc, inc)?;
        // Preserve room for any later fresh direct output even if the current
        // entry planes retain their maximal capacities. Early increments may
        // exceed this bound; the first-direct and later buffers can be reused.
        if self
            .inc
            .as_ref()
            .is_some_and(|buffer| buffer.allocation_bytes() > increment_budget)
        {
            self.inc = None;
        }
        Self::trim(&mut self.codes, if direct { 0 } else { entries })?;
        Self::trim(&mut self.ra, if direct { entries } else { 0 })?;
        Self::trim(&mut self.wa, if direct { entries } else { 0 })?;
        let available = budget
            .checked_sub(input)
            .ok_or_else(|| invalid("resident input exceeds payload budget"))?;
        if self.planned_bytes(entries, inc, direct)? > available {
            // Evict before allocating anything missing, never a third payload.
            *self = Self::default();
        }
        if self.planned_bytes(entries, inc, direct)? > available {
            return Err(invalid("resident outputs exceed admitted payload budget"));
        }
        // Retained capacities are exact. Minimum backing for fresh empty planes
        // and shared inactive dummies remain within the existing scratch allowance.
        Ok(())
    }

    fn allocate<T: NoUninit>(
        gpu: &RegisterGpu,
        buffer: Option<DeviceBuffer<T>>,
        len: usize,
        heap: Option<&Arc<BufferHeap>>,
    ) -> Result<DeviceBuffer<MaybeUninit<T>>, MetalError> {
        match buffer {
            Some(buffer) => buffer.recycle_uninit(len),
            None => match heap {
                Some(heap) => DeviceBuffer::uninit_in(&gpu.device, len, Some(heap)),
                None => DeviceBuffer::uninit_private(&gpu.device, len),
            },
        }
    }
}

impl Sparse {
    fn payload_bytes(&self) -> Result<usize, MetalError> {
        let mut bytes = self
            .values
            .allocation_bytes()
            .checked_add(self.boundaries.allocation_bytes())
            .and_then(|bytes| bytes.checked_add(self.inc.allocation_bytes()))
            .ok_or_else(|| invalid("resident capacity overflow"))?;
        let coefficient_bytes = match &self.coeffs {
            Coefficients::Indexed(codes) => codes.allocation_bytes(),
            Coefficients::Direct { ra, wa, .. } => ra
                .allocation_bytes()
                .checked_add(wa.allocation_bytes())
                .ok_or_else(|| invalid("resident capacity overflow"))?,
        };
        bytes = bytes
            .checked_add(coefficient_bytes)
            .ok_or_else(|| invalid("resident capacity overflow"))?;
        Ok(bytes)
    }
}

/// Output storage stays uninitialized in the type until its full GPU writer
/// has completed. Inactive arguments remain ordinary initialized placeholders.
type PendingSparse = Sparse<MaybeUninit<F>, MaybeUninit<[u64; 2]>, MaybeUninit<u32>>;

struct SparseAllocation {
    memory: MemoryPlan,
    heap: Option<Arc<BufferHeap>>,
}

impl PendingSparse {
    fn new(
        gpu: &RegisterGpu,
        topology: Topology,
        inc_len: usize,
        direct: bool,
        mut spare: RetiredPayload,
        input_bytes: usize,
        allocation: &SparseAllocation,
    ) -> Result<Self, MetalError> {
        let _span = tracing::info_span!("metal_registers_sparse_allocate").entered();
        if inc_len > topology.rows {
            return Err(invalid("increment output exceeds dispatched topology rows"));
        }
        let entries = topology.entries;
        let memory = &allocation.memory;
        let heap = allocation.heap.as_ref();
        spare.prepare(
            entries,
            inc_len,
            direct,
            input_bytes,
            memory.payload_bytes,
            memory.reused_increment_bytes,
        )?;
        let values = RetiredPayload::allocate(gpu, spare.values.take(), entries, heap)?;
        let boundaries = RetiredPayload::allocate(gpu, spare.boundaries.take(), entries, heap)?;
        let coeffs = if direct {
            Coefficients::Direct {
                ra: RetiredPayload::allocate(gpu, spare.ra.take(), entries, heap)?,
                wa: RetiredPayload::allocate(gpu, spare.wa.take(), entries, heap)?,
                unused_codes: DeviceBuffer::zeroed(&gpu.device, 1)?,
            }
        } else {
            Coefficients::Indexed(RetiredPayload::allocate(
                gpu,
                spare.codes.take(),
                entries,
                heap,
            )?)
        };
        Ok(Self {
            topology,
            values,
            boundaries,
            coeffs,
            inc: RetiredPayload::allocate(gpu, spare.inc.take(), inc_len, heap)?,
        })
    }
    /// The caller must have completed a native bind/message, sparse bind or cooperative
    /// sparse bind/message over every topology row with matching extents.
    unsafe fn finish(self) -> Result<Sparse, MetalError> {
        // SAFETY: the caller supplies the completed full-write dispatch;
        // inactive placeholders are already initialized by new().
        unsafe {
            Ok(Sparse {
                topology: self.topology,
                values: self.values.assume_init()?,
                boundaries: self.boundaries.assume_init()?,
                inc: self.inc.assume_init()?,
                coeffs: match self.coeffs {
                    Coefficients::Indexed(codes) => Coefficients::Indexed(codes.assume_init()?),
                    Coefficients::Direct {
                        ra,
                        wa,
                        unused_codes,
                    } => Coefficients::Direct {
                        ra: ra.assume_init()?,
                        wa: wa.assume_init()?,
                        unused_codes,
                    },
                },
            })
        }
    }
}

impl<V, B, C> Sparse<V, B, C> {
    // Inactive field operands may alias values. The code operand still needs
    // a uint element: runtime reflection checks even unused argument types.
    fn codes(&self) -> Binding<'_> {
        match &self.coeffs {
            Coefficients::Indexed(codes) => Binding::buffer(codes),
            Coefficients::Direct { unused_codes, .. } => Binding::buffer(unused_codes),
        }
    }
    fn ra(&self) -> Binding<'_> {
        match &self.coeffs {
            Coefficients::Direct { ra, .. } => Binding::buffer(ra),
            Coefficients::Indexed(_) => Binding::buffer(&self.values),
        }
    }
    fn wa(&self) -> Binding<'_> {
        match &self.coeffs {
            Coefficients::Direct { wa, .. } => Binding::buffer(wa),
            Coefficients::Indexed(_) => Binding::buffer(&self.values),
        }
    }
    fn direct(&self) -> bool {
        matches!(self.coeffs, Coefficients::Direct { .. })
    }
}

enum Phase {
    Native(Native),
    Sparse(Box<Sparse>),
}

pub(super) struct PreparedDeviceCycle {
    pub cycle: DeviceCycle,
    pub increments: Arc<Mutex<DeviceBuffer<i128>>>,
}

pub(super) struct DeviceCycle {
    allocation: SparseAllocation,
    phase: Phase,
    ra_lut: CoeffLut<F>,
    wa_lut: CoeffLut<F>,
    topology: TopologyQueue,
    spare: Option<RetiredPayload>,
}

pub(super) struct BoundCycle {
    pub cycle: DeviceCycle,
    pub message: Option<[F; 3]>,
}

impl DeviceCycle {
    pub(super) fn prepare(
        gpu: &RegisterGpu,
        seed: SeedTransfer<F, NativeRows, NativeIncrements>,
        log_t: usize,
        memory: MemoryPlan,
        heap: Option<Arc<BufferHeap>>,
    ) -> Result<PreparedDeviceCycle, MetalError> {
        let _span = tracing::info_span!("metal_registers_upload").entered();
        let SeedTransfer {
            entries,
            ra_lut,
            wa_lut,
            rd_inc,
        } = seed;
        let rows = entries.len();
        let _ = u32_shape(rows)?;
        if rd_inc.len() > rows {
            return Err(invalid("increment prefix exceeds native rows"));
        }
        let topology = TopologyQueue::new(gpu, rows, log_t, entries.shared())?;
        let raw_inc = Arc::new(Mutex::new(rd_inc.into_device(&gpu.device)?));
        Ok(PreparedDeviceCycle {
            cycle: Self {
                allocation: SparseAllocation { memory, heap },
                phase: Phase::Native(Native {
                    entries,
                    raw_inc: Arc::clone(&raw_inc),
                    rows,
                    first: None,
                }),
                ra_lut,
                wa_lut,
                topology,
                spare: None,
            },
            increments: raw_inc,
        })
    }

    pub(super) fn ready_for_cpu(&self, entries: usize) -> bool {
        matches!(&self.phase, Phase::Sparse(state) if state.direct() && state.topology.entries <= entries)
    }

    pub(super) fn bind(
        mut self,
        gpu: &RegisterGpu,
        r: F,
        weights: Option<RoundWeights<'_>>,
        tail_entries: usize,
    ) -> Result<BoundCycle, MetalError> {
        let span = tracing::info_span!("metal_registers_bind", phase = "native", fused = false);
        let _span = span.enter();
        if let Phase::Native(seed) = &mut self.phase {
            if seed.first.is_none() {
                seed.first = Some(r);
                self.ra_lut.bind(r);
                self.wa_lut.bind(r);
                return Ok(BoundCycle {
                    cycle: self,
                    message: None,
                });
            }
        }
        let mut message = None;
        let mut lut_advanced = false;
        let next = match self.phase {
            Phase::Native(seed) => {
                let raw_inc = seed
                    .raw_inc
                    .lock()
                    .map_err(|_| invalid("increment source lock poisoned"))?;
                let next = PendingSparse::new(
                    gpu,
                    self.topology.take_next()?,
                    raw_inc.len().div_ceil(4),
                    false,
                    RetiredPayload::default(),
                    0,
                    &self.allocation,
                )?;
                let first = seed
                    .first
                    .ok_or_else(|| invalid("second bind lacks first challenge"))?;
                let weights =
                    weights.ok_or_else(|| invalid("native bootstrap requires a cycle message"))?;
                self.ra_lut.bind(r);
                self.wa_lut.bind(r);
                lut_advanced = true;
                let ra_lut = DeviceBuffer::from_slice(&gpu.device, &self.ra_lut.values)?;
                let wa_lut = DeviceBuffer::from_slice(&gpu.device, &self.wa_lut.values)?;
                let mut buffers =
                    MessageBuffers::new(gpu, next.topology.rows, weights, PAIRS_PER_GROUP)?;
                let params = [
                    u32_shape(seed.rows)?,
                    u32_shape(next.topology.rows)?,
                    u32_shape(raw_inc.len())?,
                    u32_shape(buffers.pairs)?,
                    u32_shape(weights.e_in.len())?,
                    u32::from(weights.need_one),
                    seed.entries.shared(),
                ];
                let _ = span.record("fused", true);
                gpu.dispatch(
                    "rw_native_bind_message",
                    &[
                        seed.entries.binding(),
                        Binding::buffer(&*raw_inc),
                        Binding::buffer(&next.topology.masks),
                        Binding::buffer(&next.topology.offsets),
                        Binding::buffer(&next.topology.bases),
                        Binding::buffer(&next.values),
                        Binding::buffer(&next.boundaries),
                        next.codes(),
                        Binding::buffer(&next.inc),
                        Binding::buffer(&ra_lut),
                        Binding::buffer(&wa_lut),
                        Binding::buffer(&buffers.e_in),
                        Binding::buffer(&buffers.e_out),
                        Binding::buffer(&buffers.partials),
                        Binding::value(&params),
                        Binding::value(&first),
                        Binding::value(&r),
                        seed.entries.core_binding(),
                    ],
                    buffers.groups * THREADS,
                )?;
                message = Some(buffers.totals()?);
                // SAFETY: completed native bind/message writes each union cell
                // once, and every bound increment, including odd/absent siblings.
                unsafe { next.finish()? }
            }
            Phase::Sparse(old) => {
                let direct = old.direct() || self.ra_lut.saturated() || self.wa_lut.saturated();
                let phase = if old.direct() {
                    "direct"
                } else if direct {
                    "transition"
                } else {
                    "indexed"
                };
                let _ = span.record("phase", phase);
                let topology = self.topology.take_next()?;
                let mut spare = self.spare.take().unwrap_or_default();
                if direct && (topology.entries <= tail_entries || weights.is_none()) {
                    // Final private state uses exact fresh sizes so the existing
                    // bounded readback/CPU reconstruction peak is unchanged.
                    spare = RetiredPayload::default();
                }
                let next = PendingSparse::new(
                    gpu,
                    topology,
                    old.inc.len().div_ceil(2),
                    direct,
                    spare,
                    old.payload_bytes()?,
                    &self.allocation,
                )?;
                let ra_bits = self.ra_lut.bits();
                let wa_bits = self.wa_lut.bits();
                let fused_weights =
                    weights.filter(|_| !(direct && next.topology.entries <= tail_entries));
                if fused_weights.is_some() && !direct {
                    // Indexed outputs use the bound codebook in their message;
                    // transition outputs instead resolve the old saturated LUT.
                    self.ra_lut.bind(r);
                    self.wa_lut.bind(r);
                    lut_advanced = true;
                }
                let ra_lut = DeviceBuffer::from_slice(&gpu.device, &self.ra_lut.values)?;
                let wa_lut = DeviceBuffer::from_slice(&gpu.device, &self.wa_lut.values)?;
                let lanes = if old.direct() { 8 } else { 4 };
                let mut buffers = fused_weights
                    .map(|weights| {
                        MessageBuffers::new(gpu, next.topology.rows, weights, THREADS / lanes)
                    })
                    .transpose()?;
                let _ = span.record("fused", buffers.is_some());
                let params = [
                    u32_shape(old.topology.rows)?,
                    u32_shape(next.topology.rows)?,
                    u32_shape(old.inc.len())?,
                    u32::from(old.direct()),
                    u32::from(direct),
                    ra_bits,
                    wa_bits,
                ];
                let fused_params = if let (Some(weights), Some(buffers)) = (fused_weights, &buffers)
                {
                    [
                        params[0],
                        params[1],
                        params[2],
                        params[3],
                        params[4],
                        params[5],
                        params[6],
                        u32_shape(buffers.pairs)?,
                        u32_shape(weights.e_in.len())?,
                        u32::from(weights.need_one),
                    ]
                } else {
                    [0; 10]
                };
                let constants = if buffers.is_some() {
                    Binding::value(&fused_params)
                } else {
                    Binding::value(&params)
                };
                let mut bindings = vec![
                    Binding::buffer(&old.values),
                    Binding::buffer(&old.boundaries),
                    old.codes(),
                    old.ra(),
                    old.wa(),
                    Binding::buffer(&old.topology.masks),
                    Binding::buffer(&old.topology.offsets),
                    Binding::buffer(&old.inc),
                    Binding::buffer(&ra_lut),
                    Binding::buffer(&wa_lut),
                    Binding::buffer(&next.values),
                    Binding::buffer(&next.boundaries),
                    next.codes(),
                    next.ra(),
                    next.wa(),
                    Binding::buffer(&next.topology.masks),
                    Binding::buffer(&next.topology.offsets),
                    Binding::buffer(&next.inc),
                    constants,
                    Binding::value(&r),
                ];
                let (name, threads) = if let Some(buffers) = &buffers {
                    bindings.extend([
                        Binding::buffer(&buffers.e_in),
                        Binding::buffer(&buffers.e_out),
                        Binding::buffer(&buffers.partials),
                    ]);
                    (
                        "rw_sparse_bind_message_cooperative",
                        buffers.groups * THREADS,
                    )
                } else {
                    ("rw_sparse_bind", next.topology.rows)
                };
                bindings.extend([
                    Binding::buffer(&old.topology.bases),
                    Binding::buffer(&next.topology.bases),
                ]);
                gpu.dispatch(name, &bindings, threads)?;
                drop(bindings);
                if let Some(buffers) = &mut buffers {
                    message = Some(buffers.totals()?);
                }
                // SAFETY: the completed sparse bind writes each union cell,
                // both active coefficient planes and every bound increment.
                let next = unsafe { next.finish()? };
                self.spare = Some(RetiredPayload::from_sparse(*old));
                next
            }
        };
        if !next.direct() && !lut_advanced {
            self.ra_lut.bind(r);
            self.wa_lut.bind(r);
        }
        if next.direct() {
            self.ra_lut = CoeffLut::new(vec![F::zero()]);
            self.wa_lut = CoeffLut::new(vec![F::zero()]);
        }
        self.phase = Phase::Sparse(Box::new(next));
        Ok(BoundCycle {
            cycle: self,
            message,
        })
    }

    pub(super) fn message(
        &mut self,
        gpu: &RegisterGpu,
        weights: RoundWeights<'_>,
    ) -> Result<[F; 3], MetalError> {
        let rows = match &self.phase {
            Phase::Native(seed) => {
                if seed.first.is_some() {
                    seed.rows.div_ceil(2)
                } else {
                    seed.rows
                }
            }
            Phase::Sparse(state) => state.topology.rows,
        };
        let mut buffers = MessageBuffers::new(gpu, rows, weights, PAIRS_PER_GROUP)?;
        if buffers.groups == 0 {
            return Ok([F::zero(); 3]);
        }
        let mut ra_lut = DeviceBuffer::from_slice(&gpu.device, &self.ra_lut.values)?;
        let mut wa_lut = DeviceBuffer::from_slice(&gpu.device, &self.wa_lut.values)?;
        match &mut self.phase {
            Phase::Native(seed) => {
                let mut raw_inc = seed
                    .raw_inc
                    .lock()
                    .map_err(|_| invalid("increment source lock poisoned"))?;
                let params = [
                    u32_shape(seed.rows)?,
                    u32_shape(buffers.pairs)?,
                    u32_shape(weights.e_in.len())?,
                    u32_shape(raw_inc.len())?,
                    u32::from(seed.first.is_some()),
                    seed.entries.shared(),
                ];
                let first = seed.first.unwrap_or_else(F::zero);
                let bindings = [
                    seed.entries.binding(),
                    Binding::buffer(&*raw_inc),
                    Binding::buffer(&ra_lut),
                    Binding::buffer(&wa_lut),
                    Binding::buffer(&buffers.e_in),
                    Binding::buffer(&buffers.e_out),
                    Binding::buffer(&buffers.partials),
                    Binding::value(&params),
                    Binding::value(&first),
                    seed.entries.core_binding(),
                ];
                let first_message = seed.first.is_none();
                let span = tracing::info_span!(
                    "metal_registers_dispatch",
                    kernel = if first_message {
                        "rw_native_message_geometry"
                    } else {
                        "rw_native_message"
                    },
                    gpu_s = tracing::field::Empty
                )
                .entered();
                let mut batch = Batch::new(&gpu.device)?;
                gpu.encode(
                    &mut batch,
                    "rw_native_message",
                    &bindings,
                    buffers.groups * THREADS,
                )?;
                if weights.need_one {
                    gpu.encode(
                        &mut batch,
                        "rw_native_message_one",
                        &bindings,
                        buffers.groups * THREADS,
                    )?;
                }
                if first_message {
                    self.topology.encode(gpu, &mut batch, &seed.entries)?;
                }
                let elapsed = batch.commit_and_wait()?;
                let _ = span.record("gpu_s", elapsed.as_secs_f64());
                if let Some(directory) = std::env::var_os("JOLT_CAPTURE_REGISTER_NATIVE") {
                    let directory = Path::new(&directory);
                    let root = directory.join(if first_message {
                        "native-0"
                    } else {
                        "native-1"
                    });
                    std::fs::create_dir_all(&root)
                        .map_err(|error| invalid(&format!("register capture: {error}")))?;
                    if first_message {
                        match &mut seed.entries {
                            NativeRows::Captured {
                                values,
                                unused_core,
                            } => {
                                capture_register_buffer(&root, "0.bin", values)?;
                                capture_register_buffer(&root, "9.bin", unused_core)?;
                            }
                            NativeRows::Shared {
                                values,
                                unused_rows,
                                ..
                            } => {
                                capture_register_buffer(&root, "0.bin", unused_rows)?;
                                capture_register_buffer(&root, "9.bin", values)?;
                            }
                        }
                        capture_register_buffer(&root, "1.bin", &mut raw_inc)?;
                    } else {
                        // Both native messages read the same immutable seed and increments.
                        for name in ["0.bin", "1.bin", "9.bin"] {
                            std::fs::hard_link(
                                directory.join("native-0").join(name),
                                root.join(name),
                            )
                            .map_err(|error| invalid(&format!("register capture: {error}")))?;
                        }
                    }
                    capture_register_buffer(&root, "2.bin", &mut ra_lut)?;
                    capture_register_buffer(&root, "3.bin", &mut wa_lut)?;
                    capture_register_buffer(&root, "4.bin", &mut buffers.e_in)?;
                    capture_register_buffer(&root, "5.bin", &mut buffers.e_out)?;
                    capture_register_buffer(&root, "6.bin", &mut buffers.partials)?;
                    for (name, bytes) in [
                        ("7.bin", bytemuck::bytes_of(&params)),
                        ("8.bin", bytemuck::bytes_of(&first)),
                        (
                            "need-one.bin",
                            bytemuck::bytes_of(&u32::from(weights.need_one)),
                        ),
                    ] {
                        std::fs::write(root.join(name), bytes)
                            .map_err(|error| invalid(&format!("register capture: {error}")))?;
                    }
                }
                if first_message {
                    // SAFETY: the tracked geometry chain completed in the same
                    // batch as the first message before any topology publication.
                    unsafe {
                        self.topology.complete(gpu)?;
                    }
                }
            }
            Phase::Sparse(state) => {
                let params = [
                    u32_shape(rows)?,
                    u32_shape(buffers.pairs)?,
                    u32_shape(weights.e_in.len())?,
                    u32_shape(state.inc.len())?,
                    u32::from(state.direct()),
                    u32::from(weights.need_one),
                ];
                gpu.dispatch(
                    "rw_sparse_message",
                    &[
                        Binding::buffer(&state.values),
                        Binding::buffer(&state.boundaries),
                        state.codes(),
                        state.ra(),
                        state.wa(),
                        Binding::buffer(&state.topology.masks),
                        Binding::buffer(&state.topology.offsets),
                        Binding::buffer(&state.inc),
                        Binding::buffer(&ra_lut),
                        Binding::buffer(&wa_lut),
                        Binding::buffer(&buffers.e_in),
                        Binding::buffer(&buffers.e_out),
                        Binding::buffer(&buffers.partials),
                        Binding::value(&params),
                        Binding::buffer(&state.topology.bases),
                    ],
                    buffers.groups * THREADS,
                )?;
            }
        }
        buffers.totals()
    }

    pub(super) fn restore(self, gpu: &RegisterGpu) -> Result<CycleState<F>, MetalError> {
        let _span = tracing::info_span!("metal_registers_restore").entered();
        // No retired capacity may overlap staging or CPU reconstruction.
        drop(self.spare);
        let Phase::Sparse(mut state) = self.phase else {
            return Err(invalid("CPU restoration before sparse materialization"));
        };
        let Coefficients::Direct { ra, wa, .. } = state.coeffs else {
            return Err(invalid("CPU restoration before LUT transition"));
        };
        // Payloads and masks are GPU-only until this bounded handoff. Offsets
        // stay shared because an odd u16 prefix is not a four-byte blit extent.
        let values = DeviceBuffer::<MaybeUninit<F>>::uninit(&gpu.device, state.values.len())?;
        let boundaries =
            DeviceBuffer::<MaybeUninit<[u64; 2]>>::uninit(&gpu.device, state.boundaries.len())?;
        let staged_ra = DeviceBuffer::<MaybeUninit<F>>::uninit(&gpu.device, ra.len())?;
        let staged_wa = DeviceBuffer::<MaybeUninit<F>>::uninit(&gpu.device, wa.len())?;
        let increments = DeviceBuffer::<MaybeUninit<F>>::uninit(&gpu.device, state.inc.len())?;
        let masks =
            DeviceBuffer::<MaybeUninit<u128>>::uninit(&gpu.device, state.topology.masks.len())?;
        let mut batch = Batch::new(&gpu.device)?;
        batch.copy_buffer(&state.values, &values)?;
        batch.copy_buffer(&state.boundaries, &boundaries)?;
        batch.copy_buffer(&ra, &staged_ra)?;
        batch.copy_buffer(&wa, &staged_wa)?;
        batch.copy_buffer(&state.inc, &increments)?;
        batch.copy_buffer(&state.topology.masks, &masks)?;
        let _ = batch.commit_and_wait()?;
        // SAFETY: the completed tracked copies wrote every logical element;
        // all source planes were published only after their complete GPU writers.
        let (mut values, mut boundaries, mut staged_ra, mut staged_wa, mut increments, mut masks) = unsafe {
            (
                values.assume_init()?,
                boundaries.assume_init()?,
                staged_ra.assume_init()?,
                staged_wa.assume_init()?,
                increments.assume_init()?,
                masks.assume_init()?,
            )
        };
        let values = values.read()?;
        let boundaries = boundaries.read()?;
        let ra = staged_ra.read()?;
        let wa = staged_wa.read()?;
        let mut entries = Vec::with_capacity(values.len());
        let masks = masks.read()?;
        let offsets = state.topology.offsets.read()?;
        let bases = state.topology.bases.read()?;
        for (row, &mask) in masks.iter().enumerate() {
            let mut mask = mask;
            let mut index = bases[row / THREADS] as usize + usize::from(offsets[row]);
            while mask != 0 {
                let col = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                entries.push(SparseEntry {
                    val: values[index],
                    prev_val: boundaries[index][0],
                    next_val: boundaries[index][1],
                    row,
                    ra: ra[index],
                    wa: wa[index],
                    col,
                });
                index += 1;
            }
        }
        Ok(CycleState::from_direct(
            entries,
            increments.read()?.to_vec(),
        ))
    }
}

impl RegisterGpu {
    pub(super) fn encode<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        name: &str,
        bindings: &[Binding<'a>],
        threads: usize,
    ) -> Result<(), MetalError> {
        if threads == 0 {
            return Ok(());
        }
        let _ = u32_shape(threads)?;
        let pipeline = self.library.pipeline(&host_name::<F>(name))?;
        let width = pipeline.thread_execution_width();
        if width != 32
            || pipeline.max_total_threads_per_threadgroup() < THREADS
            || pipeline.static_threadgroup_memory_length()
                > self.device.limits().max_threadgroup_memory_length
        {
            return Err(invalid("unsupported SIMD reduction geometry"));
        }
        // SAFETY: callers check extents; topology and field writers own disjoint
        // outputs. Every dispatched lane participates in geometry/reduction barriers.
        unsafe {
            batch.dispatch_unchecked(pipeline, bindings, Grid::linear(threads, THREADS))?;
        }
        Ok(())
    }

    fn dispatch(
        &self,
        name: &str,
        bindings: &[Binding<'_>],
        threads: usize,
    ) -> Result<(), MetalError> {
        let span = tracing::info_span!(
            "metal_registers_dispatch",
            kernel = name,
            gpu_s = tracing::field::Empty
        )
        .entered();
        let mut batch = Batch::new(&self.device)?;
        self.encode(&mut batch, name, bindings, threads)?;
        let time = batch.commit_and_wait()?;
        let _ = span.record("gpu_s", time.as_secs_f64());
        Ok(())
    }
}
