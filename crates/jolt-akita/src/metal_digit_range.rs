use std::mem;
use std::sync::{Arc, Mutex, OnceLock};

use akita_error::AkitaError;
use akita_pcs::custom_source::{
    PackedDigitsBacking, PageAlignedBuffer, RangeDevice, RangeDeviceRound,
};
use jolt_metal::runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary};
use jolt_metal::MetalError;

use crate::adapters::AkitaBackend;
use crate::metal_capacity::optional_allocation;
use crate::metal_relation_prefix::{
    dispatch_kernel, ensure_buf, invalid_shape_for, metal_error_for, pinned_packed_binding,
    read_device_fields, read_small_fields, recycle_slot, solinas_library_spec, try_pin_packed,
    validate_eq_split, verify_simd32, write_fields, FieldBits, FieldPair,
};
use crate::AkitaField;

const SHADER: &str = include_str!("metal_digit_range.metal");
const OCTET_KERNEL: &str = "akita_range_octets";
const MATERIALIZE_KERNEL: &str = "akita_range_materialize";
const FOLD_KERNEL: &str = "akita_range_fold";
const HIST_ACCUM_KERNEL: &str = "akita_range_histogram_accum";
const HIST_REDUCE_KERNEL: &str = "akita_range_histogram_reduce";
const QUAD_WEIGHTS_KERNEL: &str = "akita_range_quad_weights";
const REDUCE_PARTIALS_KERNEL: &str = "akita_range_reduce_partials";
const ROUND2_KERNEL: &str = "akita_range_round2";
const BUILD_TERMS_LINEAR_KERNEL: &str = "akita_range_build_terms_and_linear";
const THREADS: usize = 128;
const QUAD_THREADS: usize = 256;
const CLASS_GROUPS: usize = 128;
const CLASS_COUNT: usize = 1 << 16;
const QUAD_CLASS_COUNT: usize = 1 << 8;
const HIST_SHARDS: usize = 4;
const HIST_WORDS: usize = 8;
const MIN_DEVICE_DIGITS: usize = 1 << 21;

pub(crate) fn library_spec() -> LibrarySpec {
    solinas_library_spec(
        "metal_digit_range.metal",
        SHADER,
        &[
            OCTET_KERNEL,
            MATERIALIZE_KERNEL,
            FOLD_KERNEL,
            HIST_ACCUM_KERNEL,
            HIST_REDUCE_KERNEL,
            QUAD_WEIGHTS_KERNEL,
            REDUCE_PARTIALS_KERNEL,
            ROUND2_KERNEL,
            BUILD_TERMS_LINEAR_KERNEL,
        ],
    )
}

type ResidentPrefixWeights = (Vec<AkitaField>, Vec<[AkitaField; 2]>);

struct HistScratch {
    first: DeviceBuffer<FieldBits>,
    second: DeviceBuffer<FieldBits>,
    shards: DeviceBuffer<u32>,
    pair_weights: DeviceBuffer<FieldBits>,
    class_weights: DeviceBuffer<FieldBits>,
    quad_weights: DeviceBuffer<FieldBits>,
    terms: DeviceBuffer<FieldBits>,
    round2_partials: DeviceBuffer<FieldBits>,
    linear_partials: DeviceBuffer<FieldBits>,
    totals: DeviceBuffer<FieldBits>,
}

impl HistScratch {
    fn acquire(runtime: &Runtime, first_len: usize, second_len: usize) -> Result<Self, MetalError> {
        let d = &runtime.device;
        if let Some(mut s) = runtime.spare_hist.lock().ok().and_then(|mut g| g.take()) {
            ensure_buf(d, &mut s.first, first_len, false)?;
            ensure_buf(d, &mut s.second, second_len, false)?;
            return Ok(s);
        }
        Ok(Self {
            first: DeviceBuffer::zeroed_unfaulted(d, first_len.max(1))?,
            second: DeviceBuffer::zeroed_unfaulted(d, second_len.max(1))?,
            shards: DeviceBuffer::zeroed_unfaulted(d, HIST_SHARDS * CLASS_COUNT * 2 * HIST_WORDS)?,
            pair_weights: DeviceBuffer::zeroed_unfaulted(d, CLASS_COUNT * 2)?,
            class_weights: DeviceBuffer::zeroed_unfaulted(d, CLASS_COUNT)?,
            quad_weights: DeviceBuffer::zeroed_unfaulted(d, QUAD_CLASS_COUNT)?,
            terms: DeviceBuffer::zeroed_unfaulted(d, CLASS_COUNT * 3)?,
            round2_partials: DeviceBuffer::zeroed_unfaulted(d, CLASS_GROUPS * 4)?,
            linear_partials: DeviceBuffer::zeroed_unfaulted(d, CLASS_GROUPS)?,
            totals: DeviceBuffer::zeroed_unfaulted(d, 4)?,
        })
    }
}

struct RoundScratch {
    first: DeviceBuffer<FieldBits>,
    second: DeviceBuffer<FieldBits>,
    partials: DeviceBuffer<FieldBits>,
    totals: DeviceBuffer<FieldBits>,
}

impl RoundScratch {
    fn acquire(
        runtime: &Runtime,
        first_len: usize,
        second_len: usize,
        partials_len: usize,
    ) -> Result<Self, MetalError> {
        let d = &runtime.device;
        if let Some(mut s) = runtime.spare_round.lock().ok().and_then(|mut g| g.take()) {
            ensure_buf(d, &mut s.first, first_len, false)?;
            ensure_buf(d, &mut s.second, second_len, false)?;
            ensure_buf(d, &mut s.partials, partials_len, false)?;
            return Ok(s);
        }
        Ok(Self {
            first: DeviceBuffer::zeroed_unfaulted(d, first_len.max(1))?,
            second: DeviceBuffer::zeroed_unfaulted(d, second_len.max(1))?,
            partials: DeviceBuffer::zeroed_unfaulted(d, partials_len.max(1))?,
            totals: DeviceBuffer::zeroed_unfaulted(d, 4)?,
        })
    }
}

struct Runtime {
    device: Device,
    library: ShaderLibrary,
    quad_classes: DeviceBuffer<u8>,
    spare_fields: Mutex<Option<FieldPair>>,
    spare_hist: Mutex<Option<HistScratch>>,
    spare_round: Mutex<Option<RoundScratch>>,
}

static RUNTIME: OnceLock<Result<Runtime, MetalError>> = OnceLock::new();

fn runtime() -> Result<&'static Runtime, &'static MetalError> {
    RUNTIME
        .get_or_init(|| {
            let device = Device::system_default()?;
            let library = ShaderLibrary::compile(&device, &library_spec())?;
            verify_simd32(
                &library,
                &[
                    OCTET_KERNEL,
                    MATERIALIZE_KERNEL,
                    FOLD_KERNEL,
                    QUAD_WEIGHTS_KERNEL,
                    REDUCE_PARTIALS_KERNEL,
                    ROUND2_KERNEL,
                    BUILD_TERMS_LINEAR_KERNEL,
                ],
                "Metal Akita digit range requires 32-lane simdgroups",
            )?;
            let quad_classes: Vec<u8> = (0..4096u16)
                .map(|w| {
                    (0..4u32).fold(0u8, |cls, i| {
                        let d = ((w >> (3 * i)) & 7) as u8;
                        cls | (d.min(7 - d) << (2 * i))
                    })
                })
                .collect();
            let quad_classes = DeviceBuffer::from_slice(&device, &quad_classes)?;
            Ok(Runtime {
                device,
                library,
                quad_classes,
                spare_fields: Mutex::new(None),
                spare_hist: Mutex::new(None),
                spare_round: Mutex::new(None),
            })
        })
        .as_ref()
}

pub(crate) fn prewarm() {
    if let Err(error) = runtime() {
        tracing::warn!(%error, "Metal Akita digit range unavailable");
    }
}

pub(crate) fn offer(backend: &AkitaBackend) {
    if crate::trace_onehot::metal_commit::enabled() || runtime().is_ok() {
        backend.offer_range_device(MetalRange::from_digits);
    } else if let Err(error) = runtime() {
        tracing::warn!(%error, "Metal Akita digit range unavailable");
    }
}

const CONTEXT: &str = "Metal Akita digit range";

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn invalid_shape() -> AkitaError {
    invalid_shape_for(CONTEXT)
}

fn admissible_octets_with_min(
    encoded_len: usize,
    live_digits: usize,
    min_digits: usize,
) -> Result<Option<usize>, AkitaError> {
    if live_digits < min_digits || !live_digits.is_multiple_of(8) {
        return Ok(None);
    }
    let octets = live_digits / 8;
    if octets.checked_mul(3) != Some(encoded_len) {
        return Err(invalid_shape());
    }
    Ok(u32::try_from(encoded_len).ok().map(|_| octets))
}

fn read_totals4(buf: &mut DeviceBuffer<FieldBits>) -> Result<[AkitaField; 4], AkitaError> {
    read_small_fields(
        buf,
        4,
        "Metal Akita digit range returned a noncanonical total",
    )?
    .try_into()
    .map_err(|_| invalid_shape())
}

struct Round<'a> {
    runtime: &'a Runtime,
    scratch: RoundScratch,
    shape: [u32; 5],
    groups: usize,
}

impl<'a> Round<'a> {
    fn new(
        runtime: &'a Runtime,
        input_len: usize,
        output_len: usize,
        first: &[AkitaField],
        second: &[AkitaField],
    ) -> Result<Option<Self>, AkitaError> {
        let pairs = output_len.div_ceil(2);
        let first_bits = validate_eq_split(pairs, first, second)?;
        const PAIR_TILE: usize = 1024;
        let groups = pairs.div_ceil(PAIR_TILE);
        let shape = [
            u32::try_from(pairs).map_err(|_| invalid_shape())?,
            PAIR_TILE as u32,
            first_bits,
            u32::try_from(input_len).map_err(|_| invalid_shape())?,
            u32::try_from(output_len).map_err(|_| invalid_shape())?,
        ];
        let Some(mut scratch) = optional_allocation(|| {
            RoundScratch::acquire(runtime, first.len(), second.len(), groups * 4)
        })
        .map_err(metal_error)?
        else {
            return Ok(None);
        };
        write_fields(&mut scratch.first, first)?;
        write_fields(&mut scratch.second, second)?;
        Ok(Some(Self {
            runtime,
            scratch,
            shape,
            groups,
        }))
    }

    fn dispatch(&self, kernel: &str, bindings: &[Binding<'_>]) -> Result<(), AkitaError> {
        let reduce_shape = [
            u32::try_from(self.groups).map_err(|_| invalid_shape())?,
            0u32,
        ];
        let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "dispatch geometry is validated by Round::new and RangeDevice"
        )]
        // SAFETY: shape limits input reads to live counts, and `reduce_partials` sums `groups` partials.
        unsafe {
            dispatch_kernel(
                &mut batch,
                &self.runtime.library,
                kernel,
                bindings,
                Grid::linear(self.groups * THREADS, THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                &self.runtime.library,
                REDUCE_PARTIALS_KERNEL,
                &[
                    Binding::read_only_buffer(&self.scratch.partials),
                    Binding::read_only_buffer(&self.scratch.partials),
                    Binding::buffer(&self.scratch.totals),
                    Binding::value(&reduce_shape),
                ],
                Grid::linear(QUAD_THREADS, QUAD_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        Ok(())
    }

    fn finish(mut self) -> Result<[AkitaField; 4], AkitaError> {
        let sums = read_totals4(&mut self.scratch.totals)?;
        recycle_slot(&self.runtime.spare_round, self.scratch);
        Ok(sums)
    }
}

enum RangeTable {
    Packed(Arc<PageAlignedBuffer<u8>>),
    Fields(FieldPair),
}

struct ResidentHist {
    runtime: &'static Runtime,
    hist: Option<HistScratch>,
}

impl ResidentHist {
    fn set(&mut self, hist: HistScratch) {
        if let Some(prev) = self.hist.replace(hist) {
            recycle_slot(&self.runtime.spare_hist, prev);
        }
    }
}

impl Drop for ResidentHist {
    fn drop(&mut self) {
        if let Some(hist) = self.hist.take() {
            recycle_slot(&self.runtime.spare_hist, hist);
        }
    }
}

struct MetalRange {
    runtime: &'static Runtime,
    entries: usize,
    table: RangeTable,
    prefix_hist: ResidentHist,
    terms_ready: bool,
}

impl MetalRange {
    fn from_digits_with_min(
        backing: PackedDigitsBacking<'_>,
        live_digits: usize,
        min_digits: usize,
    ) -> Result<Option<Box<dyn RangeDevice<AkitaField>>>, AkitaError> {
        let Some(octets) =
            admissible_octets_with_min(backing.encoded.len(), live_digits, min_digits)?
        else {
            return Ok(None);
        };
        let Some(buf) = backing.page_aligned else {
            return Ok(None);
        };
        if buf.as_ptr() != backing.encoded.as_ptr() || buf.len() < backing.encoded.len() {
            return Err(invalid_shape());
        }
        let runtime =
            runtime().map_err(|e| AkitaError::Internal(format!("Metal Akita digit range: {e}")))?;
        if try_pin_packed(&runtime.device, &buf)
            .map_err(metal_error)?
            .is_none()
        {
            return Ok(None);
        }
        Ok(Some(Box::new(Self {
            runtime,
            entries: octets,
            table: RangeTable::Packed(buf),
            prefix_hist: ResidentHist {
                runtime,
                hist: None,
            },
            terms_ready: false,
        })))
    }

    fn from_digits(
        backing: PackedDigitsBacking<'_>,
        live_digits: usize,
    ) -> Result<Option<Box<dyn RangeDevice<AkitaField>>>, AkitaError> {
        Self::from_digits_with_min(backing, live_digits, MIN_DEVICE_DIGITS)
    }
}

impl RangeDevice<AkitaField> for MetalRange {
    #[tracing::instrument(skip_all, name = "akita_metal_range_histogram")]
    fn init_resident_prefix(
        &mut self,
        e_first: &[AkitaField],
        e_second: &[AkitaField],
        tau3: AkitaField,
        tau2: AkitaField,
    ) -> Result<Option<Vec<AkitaField>>, AkitaError> {
        let RangeTable::Packed(packed) = &self.table else {
            return Err(invalid_shape());
        };
        let (live_octets, live_pairs) = (self.entries, self.entries.div_ceil(2));
        if live_pairs == 0 {
            return Err(invalid_shape());
        }
        let first_bits = validate_eq_split(live_pairs, e_first, e_second)?;
        let (Ok(pairs_u32), Ok(octets_u32)) =
            (u32::try_from(live_pairs), u32::try_from(live_octets))
        else {
            return Ok(None);
        };
        let pair_tile = e_first.len().min(8192);
        let groups = live_pairs.div_ceil(pair_tile);
        if u32::try_from(groups.saturating_mul(THREADS)).is_err() {
            return Ok(None);
        }
        let shape = [pairs_u32, pair_tile as u32, first_bits, octets_u32];
        let Some(mut scratch) = optional_allocation(|| {
            HistScratch::acquire(self.runtime, e_first.len(), e_second.len())
        })
        .map_err(metal_error)?
        else {
            return Ok(None);
        };
        write_fields(&mut scratch.first, e_first)?;
        write_fields(&mut scratch.second, e_second)?;
        let (device, lib) = (&self.runtime.device, &self.runtime.library);
        let packed_binding = pinned_packed_binding(device, packed)?;
        let mut batch = Batch::new(device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "histogram dispatch geometry and shard bounds are validated above"
        )]
        // SAFETY: `pair_tile` divides `e_first.len()`, `live_octets` bounds reads, `reduce` clears shards.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                HIST_ACCUM_KERNEL,
                &[
                    packed_binding,
                    Binding::read_only_buffer(&self.runtime.quad_classes),
                    Binding::read_only_buffer(&scratch.first),
                    Binding::read_only_buffer(&scratch.second),
                    Binding::buffer(&scratch.shards),
                    Binding::value(&shape),
                ],
                Grid::linear(groups * THREADS, THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                HIST_REDUCE_KERNEL,
                &[
                    Binding::buffer(&scratch.shards),
                    Binding::buffer(&scratch.pair_weights),
                    Binding::buffer(&scratch.class_weights),
                    Binding::value(&tau3),
                ],
                Grid::linear(CLASS_COUNT, QUAD_THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                QUAD_WEIGHTS_KERNEL,
                &[
                    Binding::read_only_buffer(&scratch.class_weights),
                    Binding::buffer(&scratch.quad_weights),
                    Binding::value(&tau2),
                ],
                Grid::linear(QUAD_CLASS_COUNT * QUAD_THREADS, QUAD_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        let quad_weights = read_small_fields(
            &mut scratch.quad_weights,
            QUAD_CLASS_COUNT,
            "noncanonical quad weights",
        )?;
        self.prefix_hist.set(scratch);
        self.terms_ready = false;
        Ok(Some(quad_weights))
    }

    #[tracing::instrument(skip_all, name = "akita_metal_range_round2")]
    fn round2_from_quads(
        &mut self,
        quad_values: &[AkitaField],
    ) -> Result<Option<[AkitaField; 4]>, AkitaError> {
        if quad_values.len() != QUAD_CLASS_COUNT {
            return Err(invalid_shape());
        }
        let Some(mut hist) = self.prefix_hist.hist.take() else {
            return Ok(None);
        };
        write_fields(&mut hist.quad_weights, quad_values)?;
        let reduce_shape = [CLASS_GROUPS as u32, 0u32];
        let lib = &self.runtime.library;
        let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "resident round-2 buffers have fixed CLASS_COUNT / CLASS_GROUPS sizes"
        )]
        // SAFETY: fixed-size resident class tables and partials match `round2` and `reduce_partials`.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                ROUND2_KERNEL,
                &[
                    Binding::read_only_buffer(&hist.class_weights),
                    Binding::read_only_buffer(&hist.quad_weights),
                    Binding::buffer(&hist.round2_partials),
                ],
                Grid::linear(CLASS_GROUPS * QUAD_THREADS, QUAD_THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                REDUCE_PARTIALS_KERNEL,
                &[
                    Binding::read_only_buffer(&hist.round2_partials),
                    Binding::read_only_buffer(&hist.round2_partials),
                    Binding::buffer(&hist.totals),
                    Binding::value(&reduce_shape),
                ],
                Grid::linear(QUAD_THREADS, QUAD_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        let sums = read_totals4(&mut hist.totals)?;
        self.prefix_hist.set(hist);
        Ok(Some(sums))
    }

    #[tracing::instrument(skip_all, name = "akita_metal_range_round3")]
    fn round3_from_quads(
        &mut self,
        quad_values: &[AkitaField],
        r2: AkitaField,
        eq_first: &[AkitaField],
        eq_second: &[AkitaField],
    ) -> Result<Option<[AkitaField; 4]>, AkitaError> {
        if quad_values.len() != QUAD_CLASS_COUNT {
            return Err(invalid_shape());
        }
        if self.prefix_hist.hist.is_none() {
            return Ok(None);
        }
        let RangeTable::Packed(packed) = &self.table else {
            return Err(invalid_shape());
        };
        let Some(round) = Round::new(
            self.runtime,
            self.entries,
            self.entries,
            eq_first,
            eq_second,
        )?
        else {
            return Ok(None);
        };
        let mut hist = self.prefix_hist.hist.take().ok_or_else(invalid_shape)?;
        write_fields(&mut hist.quad_weights, quad_values)?;
        let reduce_shape = [
            u32::try_from(round.groups).map_err(|_| invalid_shape())?,
            CLASS_GROUPS as u32,
        ];
        let (device, lib) = (&self.runtime.device, &self.runtime.library);
        let packed_binding = pinned_packed_binding(device, packed)?;
        let mut batch = Batch::new(device).map_err(metal_error)?;
        #[expect(
            unsafe_code,
            reason = "resident round-3 geometry and fixed class-table extents are validated above"
        )]
        // SAFETY: `build_terms_and_linear` fills `hist.terms`/`linear_partials`, `octets` reads `terms`, `reduce` sums both.
        unsafe {
            dispatch_kernel(
                &mut batch,
                lib,
                BUILD_TERMS_LINEAR_KERNEL,
                &[
                    Binding::read_only_buffer(&hist.pair_weights),
                    Binding::read_only_buffer(&hist.quad_weights),
                    Binding::buffer(&hist.terms),
                    Binding::buffer(&hist.linear_partials),
                    Binding::value(&r2),
                ],
                Grid::linear(CLASS_GROUPS * QUAD_THREADS, QUAD_THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                OCTET_KERNEL,
                &[
                    packed_binding,
                    Binding::read_only_buffer(&hist.terms),
                    Binding::read_only_buffer(&round.scratch.first),
                    Binding::read_only_buffer(&round.scratch.second),
                    Binding::buffer(&round.scratch.partials),
                    Binding::value(&round.shape),
                    Binding::read_only_buffer(&self.runtime.quad_classes),
                ],
                Grid::linear(round.groups * THREADS, THREADS),
            )?;
            dispatch_kernel(
                &mut batch,
                lib,
                REDUCE_PARTIALS_KERNEL,
                &[
                    Binding::read_only_buffer(&round.scratch.partials),
                    Binding::read_only_buffer(&hist.linear_partials),
                    Binding::buffer(&round.scratch.totals),
                    Binding::value(&reduce_shape),
                ],
                Grid::linear(QUAD_THREADS, QUAD_THREADS),
            )?;
        }
        let _ = batch.commit_and_wait().map_err(metal_error)?;
        self.prefix_hist.set(hist);
        self.terms_ready = true;
        round.finish().map(Some)
    }

    #[tracing::instrument(skip_all, name = "akita_metal_range_materialize")]
    fn materialize_resident(
        &mut self,
        challenge: AkitaField,
        eq_first: &[AkitaField],
        eq_second: &[AkitaField],
    ) -> Result<Option<[AkitaField; 4]>, AkitaError> {
        if !self.terms_ready || self.prefix_hist.hist.is_none() {
            return Ok(None);
        }
        let RangeTable::Packed(packed) = &self.table else {
            return Err(invalid_shape());
        };
        let next_entries = self.entries.div_ceil(2);
        let Some(round) = Round::new(
            self.runtime,
            self.entries,
            next_entries,
            eq_first,
            eq_second,
        )?
        else {
            return Ok(None);
        };
        let Some(fields) = optional_allocation(|| {
            FieldPair::acquire(
                &self.runtime.spare_fields,
                &self.runtime.device,
                next_entries,
                next_entries.div_ceil(2),
                0,
            )
        })
        .map_err(metal_error)?
        else {
            recycle_slot(&self.runtime.spare_round, round.scratch);
            return Ok(None);
        };
        let hist = self.prefix_hist.hist.take().ok_or_else(invalid_shape)?;
        self.terms_ready = false;
        let packed_binding = pinned_packed_binding(&self.runtime.device, packed)?;
        round.dispatch(
            MATERIALIZE_KERNEL,
            &[
                packed_binding,
                Binding::read_only_buffer(&hist.terms),
                Binding::read_only_buffer(&round.scratch.first),
                Binding::read_only_buffer(&round.scratch.second),
                Binding::buffer(&round.scratch.partials),
                Binding::value(&round.shape),
                Binding::read_only_buffer(&self.runtime.quad_classes),
                Binding::buffer(&fields.live),
                Binding::value(&challenge),
            ],
        )?;
        recycle_slot(&self.runtime.spare_hist, hist);
        self.table = RangeTable::Fields(fields);
        self.entries = next_entries;
        round.finish().map(Some)
    }

    fn export_resident_prefix_weights(
        &mut self,
    ) -> Result<Option<ResidentPrefixWeights>, AkitaError> {
        let Some(mut hist) = self.prefix_hist.hist.take() else {
            return Ok(None);
        };
        self.terms_ready = false;
        let class_weights = read_small_fields(
            &mut hist.class_weights,
            CLASS_COUNT,
            "noncanonical class weights",
        )?;
        let pair_flat = read_small_fields(
            &mut hist.pair_weights,
            CLASS_COUNT * 2,
            "noncanonical pair weights",
        )?;
        let pair_weights = pair_flat.as_chunks::<2>().0.to_vec();
        recycle_slot(&self.runtime.spare_hist, hist);
        Ok(Some((class_weights, pair_weights)))
    }

    #[tracing::instrument(skip_all, name = "akita_metal_range_round")]
    fn round(
        &mut self,
        input: RangeDeviceRound<'_, AkitaField>,
        eq_first: &[AkitaField],
        eq_second: &[AkitaField],
    ) -> Result<Option<[AkitaField; 4]>, AkitaError> {
        let RangeDeviceRound::Bind(challenge) = input else {
            return Ok(None);
        };
        let RangeTable::Fields(fields) = &mut self.table else {
            return Err(invalid_shape());
        };
        let next_entries = self.entries.div_ceil(2);
        let Some(round) = Round::new(
            self.runtime,
            self.entries,
            next_entries,
            eq_first,
            eq_second,
        )?
        else {
            return Ok(None);
        };
        round.dispatch(
            FOLD_KERNEL,
            &[
                Binding::read_only_buffer(&fields.live),
                Binding::read_only_buffer(&round.scratch.first),
                Binding::read_only_buffer(&round.scratch.second),
                Binding::buffer(&round.scratch.partials),
                Binding::value(&round.shape),
                Binding::buffer(&fields.next),
                Binding::value(&challenge),
            ],
        )?;
        mem::swap(&mut fields.live, &mut fields.next);
        self.entries = next_entries;
        round.finish().map(Some)
    }

    fn live_entries(&self) -> usize {
        self.entries
    }

    fn into_values(self: Box<Self>) -> Result<Vec<AkitaField>, AkitaError> {
        let RangeTable::Fields(mut fields) = self.table else {
            return Err(invalid_shape());
        };
        let values = read_device_fields(
            &mut fields.live,
            self.entries,
            "Metal Akita digit range returned a noncanonical field",
        )?;
        fields.recycle(&self.runtime.spare_fields, true);
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "test module")]

    use super::*;
    use crate::trace_onehot::tests::test_backend;
    use jolt_field::{One, Ring, Zero};

    static POOL_TEST: Mutex<()> = Mutex::new(());

    fn aligned_dev(encoded: &[u8], live_octets: usize) -> Box<dyn RangeDevice<AkitaField>> {
        let buf = Arc::new(PageAlignedBuffer::from_slice(encoded).unwrap());
        let backing = PackedDigitsBacking {
            encoded: &buf,
            page_aligned: Some(Arc::clone(&buf)),
        };
        MetalRange::from_digits_with_min(backing, live_octets * 8, 8)
            .unwrap()
            .unwrap()
    }

    fn decode_octet_class(encoded: &[u8], idx: usize) -> usize {
        let s = 3 * idx;
        let w = u32::from(encoded[s])
            | (u32::from(encoded[s + 1]) << 8)
            | (u32::from(encoded[s + 2]) << 16);
        (0..8).fold(0usize, |acc, d| {
            let raw = ((w >> (3 * d)) & 7) as usize;
            acc | (raw.min(7 - raw) << (2 * d))
        })
    }

    fn cpu_reference_histograms(
        encoded: &[u8],
        live_octets: usize,
        e_first: &[AkitaField],
        e_second: &[AkitaField],
        tau3: AkitaField,
        tau2: AkitaField,
    ) -> (Vec<[AkitaField; 2]>, Vec<AkitaField>, Vec<AkitaField>) {
        let mut pair_weights = vec![[AkitaField::zero(); 2]; CLASS_COUNT];
        let (mask, bits) = (e_first.len() - 1, e_first.len().trailing_zeros());
        for pair in 0..live_octets.div_ceil(2) {
            let even = decode_octet_class(encoded, 2 * pair);
            let odd = if 2 * pair + 1 < live_octets {
                decode_octet_class(encoded, 2 * pair + 1)
            } else {
                0
            };
            if even | odd != 0 {
                let w = e_first[pair & mask] * e_second[pair >> bits];
                if even != 0 {
                    pair_weights[even][0] += w;
                }
                if odd != 0 {
                    pair_weights[odd][1] += w;
                }
            }
        }
        let class_weights: Vec<_> = pair_weights
            .iter()
            .map(|&[e, o]| e + tau3 * (o - e))
            .collect();
        let quad_weights: Vec<_> = (0..QUAD_CLASS_COUNT)
            .map(|q| {
                let high: AkitaField = class_weights[q * 256..(q + 1) * 256].iter().copied().sum();
                let low: AkitaField = (0..256).map(|h| class_weights[h * 256 + q]).sum();
                low + tau2 * (high - low)
            })
            .collect();
        (pair_weights, class_weights, quad_weights)
    }

    fn taylor_add(sums: &mut [AkitaField; 4], left: AkitaField, delta: AkitaField, w: AkitaField) {
        if delta.is_zero() || w.is_zero() {
            return;
        }
        let b = left - AkitaField::from_u64(5);
        let b2 = b * b;
        let (d1, d2, d3) = (w * delta, w * delta * delta, w * delta * delta * delta);
        sums[0] += ((b2 - AkitaField::from_u64(21)) * b - AkitaField::from_u64(16)) * d1;
        sums[1] += (b2 - AkitaField::from_u64(7)) * d2;
        sums[2] += b * d3;
        sums[3] += delta * d3;
    }

    fn cpu_taylor_round(
        values: &[AkitaField],
        first: &[AkitaField],
        second: &[AkitaField],
    ) -> [AkitaField; 4] {
        let mut sums = [AkitaField::zero(); 4];
        let (mask, bits) = (first.len() - 1, first.len().trailing_zeros());
        for pair in 0..values.len().div_ceil(2) {
            let l = values[2 * pair];
            let r = values
                .get(2 * pair + 1)
                .copied()
                .unwrap_or_else(AkitaField::zero);
            taylor_add(
                &mut sums,
                l,
                r - l,
                first[pair & mask] * second[pair >> bits],
            );
        }
        sums
    }

    #[test]
    fn admission_checks_threshold_overflow_length_and_page_alignment() {
        let max_octets = u32::MAX as usize / 3;
        assert_eq!(
            admissible_octets_with_min(max_octets * 3, max_octets * 8, MIN_DEVICE_DIGITS).unwrap(),
            Some(max_octets)
        );
        assert_eq!(
            admissible_octets_with_min(
                (max_octets + 1) * 3,
                (max_octets + 1) * 8,
                MIN_DEVICE_DIGITS
            )
            .unwrap(),
            None
        );
        assert!(admissible_octets_with_min(
            (max_octets + 1) * 3 + 1,
            (max_octets + 1) * 8,
            MIN_DEVICE_DIGITS
        )
        .is_err());
        let below = MIN_DEVICE_DIGITS - 8;
        assert_eq!(
            admissible_octets_with_min(below * 3 / 8, below, MIN_DEVICE_DIGITS).unwrap(),
            None
        );
        let unaligned = vec![0u8; MIN_DEVICE_DIGITS * 3 / 8];
        assert!(MetalRange::from_digits(
            PackedDigitsBacking::borrowed(&unaligned),
            MIN_DEVICE_DIGITS
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn resident_prefix_materialize_and_bind_match_cpu_across_extremes_and_splits() {
        let _pool = POOL_TEST.lock().unwrap();
        offer(&test_backend());
        let large_octets = 65_537usize;
        let pats = [
            [0x6du8, 0xb6, 0xdb],
            [0x25, 0x95, 0x52],
            [0x92, 0x49, 0x24],
            [0xff, 0xff, 0xff],
        ];
        let mut large = vec![0u8; large_octets * 3];
        for o in 0..large_octets {
            large[o * 3..o * 3 + 3].copy_from_slice(&pats[((o / 2) / (THREADS * 16)) % 4]);
        }
        let mixed: Vec<u8> = (0..8_195 * 3)
            .map(|i: usize| ((i.wrapping_mul(131) ^ (i >> 3).wrapping_mul(37)) & 0xff) as u8)
            .collect();
        let (tau3, tau2) = (
            AkitaField::from_u64(0x1234_5678_9abc_def0),
            AkitaField::from_u64(0xfedc_ba98_7654_3211),
        );
        let [r0, r1, r2, r3, r4] = [17u64, 29, 43, 71, 97].map(AkitaField::from_u64);
        let pairs_r0: Vec<_> = (0..16usize)
            .map(|p| {
                let (l, r) = (
                    AkitaField::from_u64(((p & 3) * ((p & 3) + 1)) as u64),
                    AkitaField::from_u64(((p >> 2) * ((p >> 2) + 1)) as u64),
                );
                l + r0 * (r - l)
            })
            .collect();
        let quad_values: Vec<_> = (0..QUAD_CLASS_COUNT)
            .map(|q| pairs_r0[q & 15] + r1 * (pairs_r0[q >> 4] - pairs_r0[q & 15]))
            .collect();

        for (label, encoded, live_octets, first_len) in [
            (
                "coalescing-carry-odd",
                large.as_slice(),
                large_octets,
                4096usize,
            ),
            (
                "mixed-decoupled-tile",
                &mixed[..2_051 * 3],
                2_051usize,
                64usize,
            ),
            (
                "mixed-single-high-tile",
                mixed.as_slice(),
                8_195usize,
                1024usize,
            ),
        ] {
            let e_first: Vec<_> = (0..first_len)
                .map(|i| {
                    if i % 17 == 0 {
                        AkitaField::from_u64(i as u64 * 13 + 5)
                    } else {
                        -AkitaField::one()
                    }
                })
                .collect();
            let e_second: Vec<_> = (0..live_octets
                .div_ceil(2)
                .div_ceil(first_len)
                .next_power_of_two())
                .map(|i| -AkitaField::from_u64(i as u64 * 19 + 3))
                .collect();
            let (exp_pair, exp_cls, exp_quad) =
                cpu_reference_histograms(encoded, live_octets, &e_first, &e_second, tau3, tau2);
            let mut dev = aligned_dev(encoded, live_octets);
            assert_eq!(
                dev.init_resident_prefix(&e_first, &e_second, tau3, tau2)
                    .unwrap()
                    .unwrap(),
                exp_quad,
                "{label}"
            );

            if matches!(label, "mixed-decoupled-tile" | "mixed-single-high-tile") {
                let mut exp_r2 = [AkitaField::zero(); 4];
                for (cls, &w) in exp_cls.iter().enumerate() {
                    taylor_add(
                        &mut exp_r2,
                        quad_values[cls & 255],
                        quad_values[cls >> 8] - quad_values[cls & 255],
                        w,
                    );
                }
                assert_eq!(
                    dev.round2_from_quads(&quad_values).unwrap().unwrap(),
                    exp_r2
                );

                let octet_vals: Vec<_> = (0..CLASS_COUNT)
                    .map(|c| {
                        quad_values[c & 255] + r2 * (quad_values[c >> 8] - quad_values[c & 255])
                    })
                    .collect();
                let exp_r3_lin: AkitaField = exp_pair
                    .iter()
                    .enumerate()
                    .map(|(c, &[e, o])| {
                        let x = octet_vals[c];
                        x * (x - AkitaField::from_u64(2))
                            * (x - AkitaField::from_u64(6))
                            * (x - AkitaField::from_u64(12))
                            * (o - e)
                    })
                    .sum();
                let stream: Vec<_> = (0..live_octets)
                    .map(|i| octet_vals[decode_octet_class(encoded, i)])
                    .collect();
                let mut exp_r3 = cpu_taylor_round(&stream, &e_first, &e_second);
                exp_r3[0] = exp_r3_lin;
                assert_eq!(
                    dev.round3_from_quads(&quad_values, r2, &e_first, &e_second)
                        .unwrap()
                        .unwrap(),
                    exp_r3
                );

                let bind_cpu = |v: &[AkitaField], r: AkitaField| -> Vec<_> {
                    (0..v.len().div_ceil(2))
                        .map(|i| {
                            v[2 * i]
                                + r * (v.get(2 * i + 1).copied().unwrap_or_else(AkitaField::zero)
                                    - v[2 * i])
                        })
                        .collect()
                };
                let mat = bind_cpu(&stream, r3);
                assert_eq!(
                    dev.materialize_resident(r3, &e_first, &e_second)
                        .unwrap()
                        .unwrap(),
                    cpu_taylor_round(&mat, &e_first, &e_second)
                );
                let bound = bind_cpu(&mat, r4);
                assert_eq!(
                    dev.round(RangeDeviceRound::Bind(r4), &e_first, &e_second)
                        .unwrap()
                        .unwrap(),
                    cpu_taylor_round(&bound, &e_first, &e_second)
                );
                assert_eq!(dev.into_values().unwrap(), bound);
            } else {
                assert_eq!(
                    dev.export_resident_prefix_weights().unwrap().unwrap(),
                    (exp_cls, exp_pair),
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn digit_range_capacity_refusals_preserve_export_and_decline_cleanly() {
        let _pool = POOL_TEST.lock().unwrap();
        offer(&test_backend());
        let encoded = vec![0x5au8; 512 * 3];
        let (e_first, e_second, quad_values) = (
            vec![AkitaField::one(); 32],
            vec![AkitaField::one(); 8],
            vec![AkitaField::one(); QUAD_CLASS_COUNT],
        );
        let rt = RUNTIME.get().unwrap().as_ref().unwrap();
        let fresh = Arc::new(PageAlignedBuffer::from_slice(&encoded).unwrap());
        assert!(Device::with_test_allocation_limit(0, || {
            MetalRange::from_digits_with_min(
                PackedDigitsBacking {
                    encoded: &fresh,
                    page_aligned: Some(Arc::clone(&fresh)),
                },
                512 * 8,
                8,
            )
        })
        .unwrap()
        .is_none());

        drop(rt.spare_hist.lock().unwrap().take());
        let mut dev = aligned_dev(&encoded, 512);
        assert!(
            Device::with_test_allocation_limit(32 << 10, || dev.init_resident_prefix(
                &e_first,
                &e_second,
                AkitaField::one(),
                AkitaField::zero()
            ))
            .unwrap()
            .is_none()
        );
        assert!(dev
            .init_resident_prefix(&e_first, &e_second, AkitaField::one(), AkitaField::zero())
            .unwrap()
            .is_some());
        drop(rt.spare_round.lock().unwrap().take());
        assert!(
            Device::with_test_allocation_limit(128, || dev.round3_from_quads(
                &quad_values,
                AkitaField::one(),
                &e_first,
                &e_second
            ))
            .unwrap()
            .is_none()
        );
        assert!(dev
            .round3_from_quads(&quad_values, AkitaField::one(), &e_first, &e_second)
            .unwrap()
            .is_some());
        drop(rt.spare_round.lock().unwrap().take());
        assert!(
            Device::with_test_allocation_limit(128, || dev.materialize_resident(
                AkitaField::one(),
                &e_first,
                &e_second
            ))
            .unwrap()
            .is_none()
        );
        let (exp_pair, exp_cls, _) = cpu_reference_histograms(
            &encoded,
            512,
            &e_first,
            &e_second,
            AkitaField::one(),
            AkitaField::zero(),
        );
        assert_eq!(
            dev.export_resident_prefix_weights().unwrap().unwrap(),
            (exp_cls, exp_pair)
        );
    }
}
