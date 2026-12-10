//! Metal co-processor for matrix-vector products of ring elements with small
//! digit polynomials, the kernel of Akita's recursive witness commitments.

#![expect(
    clippy::indexing_slicing,
    reason = "a product's buffers are allocated from the task geometry that indexes them"
)]

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use akita_error::AkitaError;
use akita_pcs::{
    DigitMatVecDevice, DigitMatVecFieldMatrix, PackedZeroCopyInput, DIGIT_MAT_VEC_FIELD_DEVICE,
};
use bytemuck::{NoUninit, Pod};
use jolt_metal::runtime::{
    Batch, Binding, BorrowedReadOnlyBuffer, Device, DeviceBuffer, Grid, LibrarySpec,
    PinnedReadOnlyBuffer, Pipeline, ShaderLibrary,
};
use jolt_metal::MetalError;
use rayon::prelude::*;

use crate::metal_capacity::{cached_pinned_u8, optional_allocation, recycle_bounded};

const SHADER: &str = include_str!("metal_matvec.metal");
const MATRIX_FP128_KERNEL: &str = "jolt_digit_matvec_matrix_fp128";
const REDUCE_INTT_KERNEL: &str = "jolt_digit_matvec_reduce_intt";
const GENERAL_KERNEL: &str = "jolt_digit_matvec_general";
const D512_R8_KERNEL: &str = "jolt_digit_matvec_d512_r8";
const D64_R4_KERNEL: &str = "jolt_digit_matvec_d64_r4";
const D128_I8_ROW1_KERNEL: &str = "jolt_digit_matvec_d128_i8_row1";
const D128_TOUCH_KERNEL: &str = "jolt_digit_matvec_d128_touch";

const MAX_ROWS: usize = 8;
const D64_FAST_MAX_ROWS: usize = 6;
const D64_FAST_MAX_SEG_COLS: usize = 1024;
const D128: usize = 128;
const D128_TILE_TASKS: usize = 4;
const D128_SIMD_WIDTH: usize = 32;
/// `q < 2^30` => `y < 2q`, `av < q` => `y * av < 2^61` => <= 128 carries < 255.
const D128_MAX_SEG_COLS: usize = 1024;
const D128_TARGET_SEG_COLS: usize = 512;
const MAX_PRIMES: usize = 8;
pub(crate) const LOG_D_RANGE: Range<usize> = 6..10;
const WITNESS_COMMIT_RING_DIMENSIONS: [usize; 4] = [64, 128, 256, 512];

/// `[mat_col_start, col_len, digit_start_lo, digit_start_hi]`, matching `TaskDesc`.
type TaskDesc = [u32; 4];
/// Matches `struct D128TileDesc` in `metal_matvec.metal` (20 `u32` words).
type D128TileDesc = [u32; 20];

fn invalid(reason: &str) -> AkitaError {
    AkitaError::InvalidInput(format!("Metal digit mat-vec: {reason}"))
}

fn metal_error(error: MetalError) -> AkitaError {
    AkitaError::InvalidSetup(format!("Metal digit mat-vec: {error}"))
}

fn task_desc(mat_col_start: u32, col_len: u32, digit_start: u64) -> TaskDesc {
    [
        mat_col_start,
        col_len,
        digit_start as u32,
        (digit_start >> 32) as u32,
    ]
}

struct Lane<T> {
    desc: DeviceBuffer<T>,
    seg_out: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
}

struct D128State {
    lanes: Mutex<Vec<Lane<D128TileDesc>>>,
    touch_sink: Mutex<DeviceBuffer<u32>>,
    touch_dummy_u8: DeviceBuffer<u8>,
}

struct Runtime {
    device: Device,
    library: ShaderLibrary,
    d128: Option<D128State>,
}

pub(crate) fn library_spec(log_d: usize) -> LibrarySpec {
    let source = format!("#define JOLT_MATVEC_LOG_D {log_d}u\n{SHADER}");
    let mut spec = LibrarySpec::new()
        .source("metal_matvec.metal", &source)
        .kernel(MATRIX_FP128_KERNEL)
        .kernel(REDUCE_INTT_KERNEL)
        .kernel(GENERAL_KERNEL);
    match log_d {
        9 => spec = spec.kernel(D512_R8_KERNEL),
        7 => spec = spec.kernel(D128_I8_ROW1_KERNEL).kernel(D128_TOUCH_KERNEL),
        6 => spec = spec.kernel(D64_R4_KERNEL),
        _ => {}
    }
    spec
}

/// Separate queues let the 128-coefficient commitment prewire overlap other ring sizes.
fn runtime(log_d: usize) -> Result<&'static Runtime, AkitaError> {
    static RUNTIMES: [OnceLock<Result<Runtime, String>>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let slot = log_d
        .checked_sub(LOG_D_RANGE.start)
        .and_then(|index| RUNTIMES.get(index))
        .ok_or_else(|| invalid(&format!("no kernel for D=2^{log_d}")))?;
    slot.get_or_init(|| {
        let device = Device::system_default().map_err(|e| e.to_string())?;
        let library =
            ShaderLibrary::compile(&device, &library_spec(log_d)).map_err(|e| e.to_string())?;
        let d128 = if log_d == 7 {
            Some(D128State {
                lanes: Mutex::new(Vec::new()),
                touch_sink: Mutex::new(
                    DeviceBuffer::zeroed_unfaulted(&device, 1).map_err(|e| e.to_string())?,
                ),
                touch_dummy_u8: DeviceBuffer::zeroed_unfaulted(&device, 1)
                    .map_err(|e| e.to_string())?,
            })
        } else {
            None
        };
        Ok(Runtime {
            device,
            library,
            d128,
        })
    })
    .as_ref()
    .map_err(|e| AkitaError::InvalidSetup(format!("Metal digit mat-vec: {e}")))
}

pub(crate) const fn mul_mod(a: u32, b: u32, q: u32) -> u32 {
    ((a as u64 * b as u64) % q as u64) as u32
}

pub(crate) const fn pow_mod(mut base: u32, mut exponent: u32, q: u32) -> u32 {
    let mut result = 1;
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = mul_mod(result, base, q);
        }
        base = mul_mod(base, base, q);
        exponent >>= 1;
    }
    result
}

fn shoup(value: u32, q: u32) -> u32 {
    ((u64::from(value) << 32) / u64::from(q)) as u32
}

fn prime_table(q: u32, d: usize) -> Option<Vec<u32>> {
    let order = 2 * d as u32;
    if q >= 1 << 31 || q.is_multiple_of(2) || !(q - 1).is_multiple_of(order) {
        return None;
    }
    let psi = (2..64)
        .map(|x| pow_mod(x, (q - 1) / order, q))
        .find(|&psi| pow_mod(psi, d as u32, q) == q - 1)?;
    let psi_inv = pow_mod(psi, order - 1, q);
    let powers = |root: u32| {
        let mut v = 1;
        (0..d)
            .map(|_| {
                let cur = v;
                v = mul_mod(v, root, q);
                cur
            })
            .collect::<Vec<_>>()
    };
    let (psi_p, psi_inv_p) = (powers(psi), powers(psi_inv));
    let r1 = ((1u64 << 32) % u64::from(q)) as u32;
    let r2 = mul_mod(r1, r1, q);
    let d_inv = pow_mod(d as u32, q - 2, q);
    let untwist: Vec<u32> = psi_inv_p.iter().map(|&p| mul_mod(p, d_inv, q)).collect();

    let mut table = Vec::with_capacity(8 + 6 * d);
    table.extend_from_slice(&[q, q.wrapping_mul(2), r1, r2, shoup(r2, q), 0, 0, 0]);
    table.extend_from_slice(&psi_p);
    table.extend(psi_p.iter().map(|&p| shoup(p, q)));
    table.extend(psi_p.iter().step_by(2).copied());
    table.extend(psi_p.iter().step_by(2).map(|&p| shoup(p, q)));
    table.extend(psi_inv_p.iter().step_by(2).copied());
    table.extend(psi_inv_p.iter().step_by(2).map(|&p| shoup(p, q)));
    table.extend_from_slice(&untwist);
    table.extend(untwist.iter().map(|&u| shoup(u, q)));
    Some(table)
}

enum DigitSource<'a> {
    Cached(&'a PinnedReadOnlyBuffer<u8>),
    Borrowed(BorrowedReadOnlyBuffer<'a, u8>),
    Copied(&'a DeviceBuffer<u8>),
}

impl DigitSource<'_> {
    fn binding(&self) -> Binding<'_> {
        match self {
            Self::Cached(buf) => Binding::read_only_pinned(buf),
            Self::Borrowed(buf) => Binding::read_only_borrowed(buf),
            Self::Copied(buf) => Binding::read_only_buffer(buf),
        }
    }
}

pub(crate) struct MetalDigitMatVec {
    runtime: &'static Runtime,
    ring_dimension: usize,
    primes: Vec<u32>,
    all_primes_lt_2_30: bool,
    num_rings: usize,
    tables: DeviceBuffer<u32>,
    matrix: DeviceBuffer<u32>,
    lanes: Mutex<Vec<Lane<TaskDesc>>>,
    digits_pool: Mutex<Vec<DeviceBuffer<u8>>>,
}

static D128_OUTER_COMMIT: Mutex<Option<Weak<MetalDigitMatVec>>> = Mutex::new(None);

fn register_d128_outer(device: &Arc<MetalDigitMatVec>) {
    if device.ring_dimension == D128 && device.num_rings >= 32_768 && device.all_primes_lt_2_30 {
        *D128_OUTER_COMMIT
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Arc::downgrade(device));
    }
}

/// Best-effort prewire of the 128-coefficient outer commitment matrix and pooled scratch on its own queue.
pub(crate) fn prewire_d128_outer() {
    let device = D128_OUTER_COMMIT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(Weak::upgrade);
    if let Some(device) = device {
        let _ = prewire_d128_device(&device);
    }
}

fn take_largest<T>(pool: &Mutex<Vec<T>>, len: impl Fn(&T) -> usize) -> Option<T> {
    let mut guard = pool.try_lock().ok()?;
    let idx = guard
        .iter()
        .enumerate()
        .filter(|(_, x)| len(x) > 0)
        .max_by_key(|(_, x)| len(x))?
        .0;
    Some(guard.swap_remove(idx))
}

fn prewire_d128_device(device: &MetalDigitMatVec) -> bool {
    let Some(d128) = &device.runtime.d128 else {
        return false;
    };
    if device.tables.is_empty() || device.matrix.is_empty() || d128.touch_dummy_u8.is_empty() {
        return false;
    }
    let (Ok(pipe), Ok(sink)) = (
        device.runtime.library.pipeline(D128_TOUCH_KERNEL),
        d128.touch_sink.try_lock(),
    ) else {
        return false;
    };
    if sink.is_empty() {
        return false;
    }
    let recycled_digits = take_largest(&device.digits_pool, DeviceBuffer::len);
    let lane = take_largest(&d128.lanes, |l| l.seg_out.len());
    let return_buffers = |digits: Option<DeviceBuffer<u8>>, lane: Option<Lane<D128TileDesc>>| {
        if let Some(d) = digits {
            device
                .digits_pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(d);
        }
        if let Some(l) = lane {
            if let Ok(mut lanes) = d128.lanes.lock() {
                lanes.push(l);
            }
        }
    };
    let Ok(mut batch) = Batch::new(&device.runtime.device) else {
        return_buffers(recycled_digits, lane);
        return false;
    };
    let bindings = [
        Binding::read_only_buffer(&device.tables),
        Binding::read_only_buffer(&device.matrix),
        Binding::read_only_buffer(recycled_digits.as_ref().unwrap_or(&d128.touch_dummy_u8)),
        Binding::read_only_buffer(lane.as_ref().map_or(&device.tables, |l| &l.seg_out)),
        Binding::buffer(&*sink),
    ];
    #[expect(
        unsafe_code,
        reason = "Metal 1-thread touch; non-empty buffers checked above"
    )]
    // SAFETY: 1 thread reads index 0 of four non-empty buffers and writes `sink[0]`.
    let ok = unsafe { batch.dispatch_unchecked(pipe, &bindings, Grid::linear(1, 1)) }.is_ok()
        && batch.commit_and_wait().is_ok();
    if ok {
        return_buffers(recycled_digits, lane);
    }
    ok
}

fn pack_d128_tiles(width: usize, task_descs: &[TaskDesc]) -> Option<(Vec<D128TileDesc>, usize)> {
    let mut tiles: Vec<D128TileDesc> = Vec::new();
    let mut max_tile_cols = 0usize;
    for (task_idx, desc) in task_descs.iter().enumerate() {
        let task_idx_u32 = u32::try_from(task_idx).ok()?;
        let (mat_col_start, col_len) = (desc[0], desc[1]);
        let col_end = usize::try_from(mat_col_start)
            .ok()?
            .checked_add(usize::try_from(col_len).ok()?)?;
        if col_end > width {
            return None;
        }
        let need_new = tiles
            .last()
            .is_none_or(|t| t[0] != mat_col_start || (t[2] as usize) >= D128_TILE_TASKS);
        if need_new {
            let mut tile = [0u32; 20];
            tile[0] = mat_col_start;
            tiles.push(tile);
        }
        let tile = tiles.last_mut()?;
        let count = tile[2] as usize;
        tile[1] = tile[1].max(col_len);
        tile[2] = (count + 1) as u32;
        tile[4 + count] = task_idx_u32;
        tile[8 + count] = col_len;
        tile[12 + count] = desc[2];
        tile[16 + count] = desc[3];
        max_tile_cols = max_tile_cols.max(col_len as usize);
    }
    Some((tiles, max_tile_cols))
}

impl Debug for MetalDigitMatVec {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MetalDigitMatVec")
            .field("ring_dimension", &self.ring_dimension)
            .field("primes", &self.primes)
            .field("num_rings", &self.num_rings)
            .finish_non_exhaustive()
    }
}

impl MetalDigitMatVec {
    fn runtime_for(ring_dimension: usize) -> Result<&'static Runtime, AkitaError> {
        if !ring_dimension.is_power_of_two() {
            return Err(invalid("the ring dimension is not a power of two"));
        }
        runtime(ring_dimension.trailing_zeros() as usize)
    }

    /// Transforms rings from canonical little-endian 128-bit field coefficients
    /// (`coeffs_words[4 * c .. 4 * c + 4]`), centering modulo `field_modulus`.
    pub(crate) fn prepare_field(
        ring_dimension: usize,
        primes: &[u32],
        field_modulus: u128,
        coeffs_words: &[u32],
    ) -> Result<Self, AkitaError> {
        let runtime = Self::runtime_for(ring_dimension)?;
        if primes.is_empty() || primes.len() > MAX_PRIMES {
            return Err(invalid("one to eight primes are supported"));
        }
        if field_modulus == 0 {
            return Err(invalid("field modulus must be nonzero"));
        }
        let words_per_ring = ring_dimension
            .checked_mul(4)
            .ok_or_else(|| invalid("ring dimension overflow"))?;
        if coeffs_words.is_empty() || !coeffs_words.len().is_multiple_of(words_per_ring) {
            return Err(invalid("the field coefficients are not whole rings"));
        }
        let num_rings = coeffs_words.len() / words_per_ring;
        let matrix_len = num_rings
            .checked_mul(primes.len())
            .and_then(|n| n.checked_mul(ring_dimension))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| invalid("the matrix is too large for one dispatch"))?;

        let mut tables = Vec::with_capacity(primes.len() * (8 + 6 * ring_dimension));
        let half = field_modulus / 2;
        let mut fparams = [[0u32; 8]; 9];
        fparams[0] = [
            num_rings as u32,
            primes.len() as u32,
            half as u32,
            (half >> 32) as u32,
            (half >> 64) as u32,
            (half >> 96) as u32,
            0,
            0,
        ];
        for (k, &prime) in primes.iter().enumerate() {
            tables.extend(
                prime_table(prime, ring_dimension)
                    .ok_or_else(|| invalid("unsupported prime modulus"))?,
            );
            let r1 = ((1u64 << 32) % u64::from(prime)) as u32;
            let r2 = mul_mod(r1, r1, prime);
            let r3 = mul_mod(r2, r1, prime);
            fparams[1 + k] = [
                shoup(1, prime),
                r1,
                shoup(r1, prime),
                r2,
                shoup(r2, prime),
                r3,
                shoup(r3, prime),
                (field_modulus % u128::from(prime)) as u32,
            ];
        }
        let tables = DeviceBuffer::from_slice(&runtime.device, &tables).map_err(metal_error)?;
        let matrix = DeviceBuffer::<u32>::zeroed_unfaulted(&runtime.device, matrix_len)
            .map_err(metal_error)?;
        let page_size = BorrowedReadOnlyBuffer::<u32>::page_size();
        let coeff_bytes = std::mem::size_of_val(coeffs_words);
        let borrowed = ((coeffs_words.as_ptr() as usize).is_multiple_of(page_size)
            && coeff_bytes.is_multiple_of(page_size))
        .then(|| {
            #[expect(unsafe_code, reason = "zero-copy Metal mapping of page-aligned slice")]
            // SAFETY: `coeffs_words` is page-aligned with page-multiple byte length
            // and stays immutable for the synchronous dispatch below.
            unsafe {
                BorrowedReadOnlyBuffer::from_page_aligned_slice(
                    &runtime.device,
                    coeffs_words,
                    coeff_bytes,
                )
            }
            .ok()
        })
        .flatten();
        let copied = if borrowed.is_none() {
            let mut buf =
                DeviceBuffer::<u32>::zeroed_unfaulted(&runtime.device, coeffs_words.len())
                    .map_err(metal_error)?;
            let dst = buf.write().map_err(metal_error)?;
            if coeffs_words.len() >= (1 << 18) {
                dst.par_chunks_mut(1 << 16)
                    .zip(coeffs_words.par_chunks(1 << 16))
                    .for_each(|(d, s)| d.copy_from_slice(s));
            } else {
                dst.copy_from_slice(coeffs_words);
            }
            Some(buf)
        } else {
            None
        };
        {
            let pipeline = runtime
                .library
                .pipeline(MATRIX_FP128_KERNEL)
                .map_err(metal_error)?;
            let mut batch = Batch::new(&runtime.device).map_err(metal_error)?;
            let coeff_binding = borrowed.as_ref().map_or_else(
                || Binding::read_only_buffer(copied.as_ref().unwrap_or(&tables)),
                Binding::read_only_borrowed,
            );
            let bindings = [
                Binding::read_only_buffer(&tables),
                coeff_binding,
                Binding::buffer(&matrix),
                Binding::value(&fparams),
            ];
            // SAFETY: threadgroup `ring * primes + prime` reads `D` four-word
            // elements inside `coeffs_words` and writes `D` evaluations into `matrix`.
            #[expect(unsafe_code, reason = "Metal dispatch; bounds argued above")]
            unsafe {
                batch.dispatch_unchecked(
                    pipeline,
                    &bindings,
                    Grid::linear(matrix_len, ring_dimension),
                )
            }
            .map_err(metal_error)?;
            let _ = batch.commit_and_wait().map_err(metal_error)?;
        }
        Ok(Self {
            runtime,
            ring_dimension,
            primes: primes.to_vec(),
            all_primes_lt_2_30: primes.iter().all(|&q| q < (1u32 << 30)),
            num_rings,
            tables,
            matrix,
            lanes: Mutex::new(Vec::new()),
            digits_pool: Mutex::new(Vec::new()),
        })
    }

    fn product_copied(
        &self,
        rows: usize,
        width: usize,
        tasks: &[Range<usize>],
        packed: Option<u8>,
        fill: impl FnOnce(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError> {
        if let Some(bits) = packed {
            if !(1..=8).contains(&bits) {
                return Err(invalid("packed digits are one to eight bits wide"));
            }
        }
        let d = self.ring_dimension;
        let out_len = self.validate_geometry(rows, width, tasks.len())?;
        let mut task_descs = Vec::with_capacity(tasks.len());
        let mut columns = 0usize;
        for range in tasks {
            if range.start > range.end || range.end > width {
                return Err(invalid("a task reaches past the matrix width"));
            }
            task_descs.push(task_desc(
                u32::try_from(range.start).map_err(|_| invalid("column index overflow"))?,
                u32::try_from(range.len()).map_err(|_| invalid("column count overflow"))?,
                (columns as u64) * (d as u64),
            ));
            columns = columns
                .checked_add(range.len())
                .ok_or_else(|| invalid("column count overflow"))?;
        }
        if columns == 0 {
            return Ok(vec![0u32; out_len]);
        }
        let total_digits = columns
            .checked_mul(d)
            .ok_or_else(|| invalid("digit count overflow"))?;
        let stream_bytes = match packed {
            Some(bits) => total_digits
                .checked_mul(usize::from(bits))
                .ok_or_else(|| invalid("packed stream byte overflow"))?
                .div_ceil(8),
            None => total_digits,
        };
        let digit_bytes = stream_bytes
            .checked_add(usize::from(packed.is_some()))
            .ok_or_else(|| invalid("digit buffer overflow"))?;
        let alloc_bytes = if d == D128
            && rows == 1
            && packed.is_none()
            && self.all_primes_lt_2_30
            && width >= 32_768
        {
            tasks
                .len()
                .checked_mul(self.num_rings)
                .and_then(|n| n.checked_mul(d))
                .filter(|&bytes| bytes <= 64 * 1024 * 1024)
                .map_or(digit_bytes, |target| digit_bytes.max(target))
        } else {
            digit_bytes
        };

        let poisoned = || AkitaError::InvalidSetup("Metal digit mat-vec lane panicked".into());
        let spare = {
            let mut pool = self.digits_pool.lock().map_err(|_| poisoned())?;
            pool.iter()
                .position(|buf| buf.len() >= digit_bytes)
                .map(|idx| pool.swap_remove(idx))
        };
        let mut digits_buf = match spare {
            Some(buf) => buf,
            // Pre-fault headroom pages on initial allocation so wider subsequent calls avoid page faults.
            None if alloc_bytes > digit_bytes => {
                DeviceBuffer::<u8>::zeroed(&self.runtime.device, alloc_bytes)
                    .map_err(metal_error)?
            }
            None => DeviceBuffer::<u8>::zeroed_unfaulted(&self.runtime.device, alloc_bytes)
                .map_err(metal_error)?,
        };
        {
            let slice = &mut digits_buf.write().map_err(metal_error)?[..digit_bytes];
            if packed.is_some() {
                slice[stream_bytes] = 0;
            }
            fill(bytemuck::cast_slice_mut(&mut slice[..stream_bytes]));
        }
        let result = self.dispatch_tasks(
            rows,
            width,
            &task_descs,
            packed,
            DigitSource::Copied(&digits_buf),
        )?;
        recycle_bounded(&self.digits_pool, digits_buf, 2, DeviceBuffer::len);
        result
            .ok_or_else(|| AkitaError::InvalidSetup("Metal digit mat-vec capacity refused".into()))
    }

    /// Zero-copy packed mat-vec over a 16 KiB-aligned backing buffer.
    ///
    /// # Safety
    ///
    /// - `input.storage.as_ptr()` must be 16 KiB-aligned and backed by at least
    ///   `input.backing_bytes` initialized, immutable bytes (a multiple of 16 KiB).
    /// - If `input.device_cache` is `Some(cache)`, `cache` must belong exclusively
    ///   to that backing allocation and drop strictly before mutation or free.
    #[expect(
        unsafe_code,
        reason = "zero-copy Metal buffer wrap requires caller-upheld alignment and cache lifetime"
    )]
    pub(crate) unsafe fn mat_vec_packed_zero_copy(
        &self,
        input: &PackedZeroCopyInput<'_>,
    ) -> Result<Option<Vec<u32>>, AkitaError> {
        if !(1..=8).contains(&input.bit_width) {
            return Err(invalid("packed digits are one to eight bits wide"));
        }
        let d = self.ring_dimension;
        let mut task_descs = Vec::with_capacity(input.tasks.len());
        let mut total_columns = 0usize;
        for (cols, digit_start) in input.tasks {
            if cols.start > cols.end || cols.end > input.num_cols {
                return Err(invalid("a task reaches past the matrix width"));
            }
            let col_len = cols.len();
            total_columns = total_columns.saturating_add(col_len);
            if col_len > 0 {
                let Some(max_byte) = col_len
                    .checked_mul(d)
                    .and_then(|count| digit_start.checked_add(count))
                    .and_then(|end| end.checked_sub(1))
                    .and_then(|last| last.checked_mul(usize::from(input.bit_width)))
                    .map(|last_bit| (last_bit >> 3).saturating_add(1))
                else {
                    return Ok(None);
                };
                if max_byte >= input.storage.len() || max_byte >= input.backing_bytes {
                    return Ok(None);
                }
            }
            task_descs.push(task_desc(
                u32::try_from(cols.start).map_err(|_| invalid("column index overflow"))?,
                u32::try_from(col_len).map_err(|_| invalid("column count overflow"))?,
                *digit_start as u64,
            ));
        }
        if total_columns == 0 {
            let out_len =
                self.validate_geometry(input.num_rows, input.num_cols, input.tasks.len())?;
            return Ok(Some(vec![0u32; out_len]));
        }
        let digit_source = if let Some(cache) = input.device_cache {
            // SAFETY: caller upholds page alignment, backing_bytes, and cache drop order.
            let Some(cached) = unsafe {
                cached_pinned_u8(
                    &self.runtime.device,
                    input.storage,
                    input.backing_bytes,
                    cache,
                )
            }
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            DigitSource::Cached(cached)
        } else {
            let Some(borrowed) = optional_allocation(|| {
                // SAFETY: caller upholds page alignment and backing_bytes for this call.
                unsafe {
                    BorrowedReadOnlyBuffer::from_page_aligned_slice(
                        &self.runtime.device,
                        input.storage,
                        input.backing_bytes,
                    )
                }
            })
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            DigitSource::Borrowed(borrowed)
        };
        self.dispatch_tasks(
            input.num_rows,
            input.num_cols,
            &task_descs,
            Some(input.bit_width),
            digit_source,
        )
    }

    fn validate_geometry(
        &self,
        rows: usize,
        width: usize,
        num_tasks: usize,
    ) -> Result<usize, AkitaError> {
        if rows == 0
            || rows > MAX_ROWS
            || rows.checked_mul(width).is_none_or(|r| r > self.num_rings)
        {
            return Err(invalid("the reshape is not a prefix of the prepared rings"));
        }
        rows.checked_mul(self.primes.len())
            .and_then(|n| n.checked_mul(self.ring_dimension))
            .and_then(|n| n.checked_mul(num_tasks))
            .ok_or_else(|| invalid("output length overflow"))
    }

    /// # Safety
    ///
    /// Callers must validate that `pass1_grid`, `pass2_grid`, `desc`, `digits`,
    /// `pass1_params`, `pass2_params`, `seg_out_len`, and `out_len` satisfy all
    /// buffer bounds of `pass1_pipe` and `pass2_pipe`.
    #[expect(
        unsafe_code,
        clippy::too_many_arguments,
        reason = "shared two-pass Metal dispatch over pooled Lane<T>"
    )]
    unsafe fn run_two_pass<T: Pod, P1: NoUninit>(
        &self,
        pool: &Mutex<Vec<Lane<T>>>,
        max_pooled: usize,
        desc: &[T],
        alloc_caps: (usize, usize, usize),
        seg_out_len: usize,
        out_len: usize,
        pass1_pipe: &Pipeline,
        pass2_pipe: &Pipeline,
        pass1_grid: Grid,
        pass2_grid: Grid,
        digits: Binding<'_>,
        pass1_params: &P1,
        pass2_params: &[u32; 9],
    ) -> Result<Option<Vec<u32>>, AkitaError> {
        let poisoned = || AkitaError::InvalidSetup("Metal digit mat-vec lane panicked".into());
        let spare = {
            let mut lanes = pool.lock().map_err(|_| poisoned())?;
            lanes
                .iter()
                .position(|l| {
                    l.desc.len() >= desc.len()
                        && l.seg_out.len() >= seg_out_len
                        && l.out.len() >= out_len
                })
                .map(|idx| lanes.swap_remove(idx))
        };
        let mut lane = if let Some(lane) = spare {
            lane
        } else {
            let dev = &self.runtime.device;
            let Some(lane) = optional_allocation(|| {
                Ok(Lane {
                    desc: DeviceBuffer::zeroed_unfaulted(dev, alloc_caps.0.max(1))?,
                    seg_out: DeviceBuffer::zeroed_unfaulted(dev, alloc_caps.1.max(1))?,
                    out: DeviceBuffer::zeroed_unfaulted(dev, alloc_caps.2.max(1))?,
                })
            })
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            lane
        };

        lane.desc.write().map_err(metal_error)?[..desc.len()].copy_from_slice(desc);
        {
            let mut batch = Batch::new(&self.runtime.device).map_err(metal_error)?;
            let pass1_bindings = [
                Binding::read_only_buffer(&self.tables),
                Binding::read_only_buffer(&self.matrix),
                digits,
                Binding::read_only_buffer(&lane.desc),
                Binding::buffer(&lane.seg_out),
                Binding::value(pass1_params),
            ];
            let pass2_bindings = [
                Binding::read_only_buffer(&self.tables),
                Binding::read_only_buffer(&lane.seg_out),
                Binding::buffer(&lane.out),
                Binding::value(pass2_params),
            ];
            // SAFETY: caller validated all pass-1 and pass-2 kernel bounds.
            unsafe {
                batch
                    .dispatch_unchecked(pass1_pipe, &pass1_bindings, pass1_grid)
                    .map_err(metal_error)?;
                batch
                    .dispatch_unchecked(pass2_pipe, &pass2_bindings, pass2_grid)
                    .map_err(metal_error)?;
            }
            let _ = batch.commit_and_wait().map_err(metal_error)?;
        }
        let result = lane.out.read().map_err(metal_error)?[..out_len].to_vec();
        recycle_bounded(pool, lane, max_pooled, |e| e.seg_out.len());
        Ok(Some(result))
    }

    fn try_dispatch_d128_i8_row1(
        &self,
        width: usize,
        task_descs: &[TaskDesc],
        digits: Binding<'_>,
        out_len: usize,
    ) -> Result<Option<Vec<u32>>, AkitaError> {
        let Some(d128) = &self.runtime.d128 else {
            return Ok(None);
        };
        let primes = self.primes.len();
        if task_descs.is_empty() || primes == 0 || width == 0 || width > self.num_rings {
            return Ok(None);
        }
        let (Ok(pass1_pipe), Ok(pass2_pipe)) = (
            self.runtime.library.pipeline(D128_I8_ROW1_KERNEL),
            self.runtime.library.pipeline(REDUCE_INTT_KERNEL),
        ) else {
            return Ok(None);
        };
        if pass1_pipe.thread_execution_width() != D128_SIMD_WIDTH
            || pass1_pipe.max_total_threads_per_threadgroup() < D128_SIMD_WIDTH
            || pass2_pipe.max_total_threads_per_threadgroup() < D128
        {
            return Ok(None);
        }
        let Some((tiles, max_tile_cols)) = pack_d128_tiles(width, task_descs) else {
            return Ok(None);
        };
        if max_tile_cols == 0 {
            return Ok(Some(vec![0u32; out_len]));
        }
        let min_segs = max_tile_cols.div_ceil(D128_MAX_SEG_COLS).max(1);
        let num_segs = max_tile_cols.div_ceil(D128_TARGET_SEG_COLS).max(min_segs);
        let seg_cols = max_tile_cols.div_ceil(num_segs).max(1);
        if seg_cols > D128_MAX_SEG_COLS {
            return Ok(None);
        }

        let (num_tasks, num_tiles) = (task_descs.len(), tiles.len());
        let Some(seg_out_len) = out_len.checked_mul(num_segs) else {
            return Ok(None);
        };
        let Some(pass1_threads) = num_tiles
            .checked_mul(num_segs)
            .and_then(|n| n.checked_mul(primes))
            .and_then(|n| n.checked_mul(D128_SIMD_WIDTH))
            .filter(|&n| u32::try_from(n).is_ok())
        else {
            return Ok(None);
        };
        let Some(pass2_threads) = num_tasks
            .checked_mul(primes)
            .and_then(|n| n.checked_mul(D128))
            .filter(|&n| u32::try_from(n).is_ok())
        else {
            return Ok(None);
        };
        let u32_ = |v: usize| u32::try_from(v).ok();
        let (Some(nr), Some(np), Some(w), Some(nt), Some(ntiles), Some(ns), Some(sc), Some(mc)) = (
            u32_(self.num_rings),
            u32_(primes),
            u32_(width),
            u32_(num_tasks),
            u32_(num_tiles),
            u32_(num_segs),
            u32_(seg_cols),
            u32_(max_tile_cols),
        ) else {
            return Ok(None);
        };
        if ns.checked_mul(sc).is_none() {
            return Ok(None);
        }
        let alloc_caps = if width >= 32_768 {
            (
                num_tiles.max(4),
                seg_out_len.saturating_add(seg_out_len / 4),
                out_len.max(16 * primes * D128),
            )
        } else {
            (num_tiles, seg_out_len, out_len)
        };
        let d128_params = [nr, np, w, nt, ntiles, ns, sc, 0];
        let pass2_params = [nr, np, 1, w, nt, ns, sc, mc, 0];
        #[expect(unsafe_code, reason = "bounds checked above")]
        // SAFETY: every tile's `mat_col_start + col_len <= width <= num_rings`,
        // `seg_out_len = num_tasks * primes * num_segs * 128`, `seg_cols <= 1024`.
        unsafe {
            self.run_two_pass(
                &d128.lanes,
                4,
                &tiles,
                alloc_caps,
                seg_out_len,
                out_len,
                pass1_pipe,
                pass2_pipe,
                Grid::linear(pass1_threads, D128_SIMD_WIDTH),
                Grid::linear(pass2_threads, D128),
                digits,
                &d128_params,
                &pass2_params,
            )
        }
    }

    fn dispatch_tasks(
        &self,
        rows: usize,
        width: usize,
        task_descs: &[TaskDesc],
        packed: Option<u8>,
        digits: DigitSource<'_>,
    ) -> Result<Option<Vec<u32>>, AkitaError> {
        let d = self.ring_dimension;
        let primes = self.primes.len();
        let num_tasks = task_descs.len();
        let out_len = self.validate_geometry(rows, width, num_tasks)?;
        let max_col_len = task_descs.iter().map(|t| t[1] as usize).max().unwrap_or(0);
        if max_col_len == 0 {
            return Ok(Some(vec![0u32; out_len]));
        }
        if d == D128 && rows == 1 && packed.is_none() && self.all_primes_lt_2_30 {
            if let Some(result) =
                self.try_dispatch_d128_i8_row1(width, task_descs, digits.binding(), out_len)?
            {
                return Ok(Some(result));
            }
        }

        let (kernel_name, tg_threads, task_groups, num_segs, seg_cols) =
            if self.all_primes_lt_2_30 && packed == Some(3) && d == 512 && rows == 1 {
                let ns = max_col_len.div_ceil(512).clamp(1, 16);
                (
                    D512_R8_KERNEL,
                    64,
                    num_tasks,
                    ns,
                    max_col_len.div_ceil(ns).max(1),
                )
            } else if self.all_primes_lt_2_30
                && packed == Some(3)
                && d == 64
                && rows <= D64_FAST_MAX_ROWS
                && self
                    .runtime
                    .library
                    .pipeline(D64_R4_KERNEL)
                    .is_ok_and(|p| p.thread_execution_width() == 32)
            {
                let min_s = max_col_len.div_ceil(D64_FAST_MAX_SEG_COLS).max(1);
                let ns = max_col_len.div_ceil(256).clamp(min_s, 32.max(min_s));
                (
                    D64_R4_KERNEL,
                    64,
                    num_tasks.div_ceil(4),
                    ns,
                    max_col_len.div_ceil(ns).max(1),
                )
            } else {
                let ns = (max_col_len / 64).clamp(1, 32);
                (
                    GENERAL_KERNEL,
                    d,
                    num_tasks,
                    ns,
                    max_col_len.div_ceil(ns).max(1),
                )
            };

        let seg_out_len = out_len
            .checked_mul(num_segs)
            .ok_or_else(|| invalid("segment output overflow"))?;
        let pass1_threads = task_groups
            .checked_mul(num_segs)
            .and_then(|n| n.checked_mul(primes))
            .and_then(|n| n.checked_mul(tg_threads))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| invalid("pass-1 dispatch exceeds u32 thread limit"))?;
        let pass2_threads = num_tasks
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(primes))
            .and_then(|n| n.checked_mul(d))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| invalid("pass-2 dispatch exceeds u32 thread limit"))?;

        let pass1_pipe = self
            .runtime
            .library
            .pipeline(kernel_name)
            .map_err(metal_error)?;
        let pass2_pipe = self
            .runtime
            .library
            .pipeline(REDUCE_INTT_KERNEL)
            .map_err(metal_error)?;
        let params = [
            self.num_rings as u32,
            primes as u32,
            rows as u32,
            width as u32,
            num_tasks as u32,
            num_segs as u32,
            seg_cols as u32,
            max_col_len as u32,
            u32::from(packed.unwrap_or(0)),
        ];
        #[expect(unsafe_code, reason = "bounds checked above")]
        // SAFETY: every task's columns lie within `width`, `rows * width <= num_rings`,
        // digit bounds include 1-byte load padding, and `seg_out`/`out` cover all outputs.
        unsafe {
            self.run_two_pass(
                &self.lanes,
                usize::MAX,
                task_descs,
                (num_tasks, seg_out_len, out_len),
                seg_out_len,
                out_len,
                pass1_pipe,
                pass2_pipe,
                Grid::linear(pass1_threads, tg_threads),
                Grid::linear(pass2_threads, d),
                digits.binding(),
                &params,
                &params,
            )
        }
    }

    pub(crate) fn prewarm_all() {
        for ring_dimension in [128usize, 512, 64] {
            if let Err(error) = Self::runtime_for(ring_dimension) {
                tracing::warn!(%error, ring_dimension, "Metal digit mat-vec unavailable");
            }
        }
    }

    pub(crate) fn offer_to_witness_commitment() {
        if DIGIT_MAT_VEC_FIELD_DEVICE
            .set(|matrix: DigitMatVecFieldMatrix<'_>| {
                if !WITNESS_COMMIT_RING_DIMENSIONS.contains(&matrix.ring_d) {
                    return None;
                }
                match Self::prepare_field(
                    matrix.ring_d,
                    matrix.primes,
                    matrix.field_modulus,
                    matrix.coeffs_words,
                ) {
                    Ok(device) => {
                        let device = Arc::new(device);
                        register_d128_outer(&device);
                        Some(device as Arc<dyn DigitMatVecDevice>)
                    }
                    Err(error) => {
                        tracing::warn!(%error, "Metal digit mat-vec could not take a matrix");
                        None
                    }
                }
            })
            .is_err()
        {}
    }
}

impl DigitMatVecDevice for MetalDigitMatVec {
    fn mat_vec(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        fill: &mut dyn FnMut(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError> {
        self.product_copied(num_rows, num_cols, tasks, None, fill)
    }

    fn mat_vec_packed(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        bit_width: u8,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        Some(
            self.product_copied(num_rows, num_cols, tasks, Some(bit_width), |digits| {
                fill(bytemuck::cast_slice_mut(digits));
            }),
        )
    }

    /// # Safety
    ///
    /// Caller must uphold [`DigitMatVecDevice::mat_vec_packed_zero_copy`] alignment,
    /// byte-extent, and cache drop-order invariants.
    #[expect(
        unsafe_code,
        reason = "implements unsafe DigitMatVecDevice::mat_vec_packed_zero_copy"
    )]
    unsafe fn mat_vec_packed_zero_copy(
        &self,
        input: &PackedZeroCopyInput<'_>,
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        // SAFETY: caller upholds `DigitMatVecDevice::mat_vec_packed_zero_copy` invariants.
        match unsafe { MetalDigitMatVec::mat_vec_packed_zero_copy(self, input) } {
            Ok(Some(values)) => Some(Ok(values)),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may panic on assertion failures")]
mod tests {
    use akita_pcs::custom_source::PageAlignedBuffer;

    use super::*;

    const AKITA_P: u128 = u128::MAX - 0x6a23_801f + 1;
    const AKITA_HALF: u128 = AKITA_P / 2;
    const Q128_PRIMES: [u32; 6] = [
        1_073_707_009,
        1_073_698_817,
        1_073_692_673,
        1_073_682_433,
        1_073_668_097,
        1_073_655_809,
    ];

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = *state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn rand_field(st: &mut u64) -> u128 {
        (u128::from(splitmix(st)) | (u128::from(splitmix(st)) << 64)) % AKITA_P
    }

    fn make_field_matrix(
        d: usize,
        num_rings: usize,
        primes: &[u32],
        mut coeff_fn: impl FnMut(usize) -> u128,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut words = Vec::with_capacity(num_rings * d * 4);
        let mut residues = vec![0u32; num_rings * primes.len() * d];
        for ring in 0..num_rings {
            for i in 0..d {
                let c = coeff_fn(ring * d + i);
                words.extend_from_slice(&[
                    c as u32,
                    (c >> 32) as u32,
                    (c >> 64) as u32,
                    (c >> 96) as u32,
                ]);
                for (k, &prime) in primes.iter().enumerate() {
                    let q = u128::from(prime);
                    let mut r = (c % q) as u32;
                    if c > AKITA_HALF {
                        let pmq = (AKITA_P % q) as u32;
                        r = if r >= pmq { r - pmq } else { r + prime - pmq };
                    }
                    residues[(ring * primes.len() + k) * d + i] = r;
                }
            }
        }
        (words, residues)
    }

    fn schoolbook_ref(
        d: usize,
        rows: usize,
        width: usize,
        primes: &[u32],
        residues: &[u32],
        tasks: &[Range<usize>],
        digits: &[i8],
    ) -> Vec<u32> {
        let mut expected = vec![0u32; tasks.len() * rows * primes.len() * d];
        let mut digit_cols = digits.chunks_exact(d);
        for (task, range) in tasks.iter().enumerate() {
            for col in range.clone() {
                let digit = digit_cols.next().unwrap();
                for row in 0..rows {
                    for (k, &q) in primes.iter().enumerate() {
                        let ring = &residues[((row * width + col) * primes.len() + k) * d..][..d];
                        let sums =
                            &mut expected[((task * rows + row) * primes.len() + k) * d..][..d];
                        for (i, &a) in ring.iter().enumerate() {
                            for (j, &dg) in digit.iter().enumerate() {
                                let t = i64::from(a) * i64::from(dg) % i64::from(q);
                                let term = if i + j < d { t } else { -t };
                                let s = &mut sums[(i + j) % d];
                                *s = (i64::from(*s) + term).rem_euclid(i64::from(q)) as u32;
                            }
                        }
                    }
                }
            }
        }
        expected
    }

    fn pack_digits(digits: &[i8], bits: u32) -> Vec<u8> {
        let mut packed = vec![0u8; (digits.len() * bits as usize).div_ceil(8)];
        for (idx, &dg) in digits.iter().enumerate() {
            let shifted = u16::from(dg as u8 & (0xff >> (8 - bits))) << ((idx * bits as usize) % 8);
            let byte = (idx * bits as usize) / 8;
            packed[byte] |= shifted as u8;
            if shifted > 0xff {
                packed[byte + 1] |= (shifted >> 8) as u8;
            }
        }
        packed
    }

    #[expect(
        unsafe_code,
        reason = "PageAlignedBuffer upholds alignment and cache drop order"
    )]
    fn call_zc(
        metal: &MetalDigitMatVec,
        rows: usize,
        width: usize,
        tasks: &[(Range<usize>, usize)],
        bits: u8,
        buf: &PageAlignedBuffer<u8>,
        use_cache: bool,
    ) -> Option<Vec<u32>> {
        let input = PackedZeroCopyInput {
            num_rows: rows,
            num_cols: width,
            storage: buf.as_slice(),
            backing_bytes: buf.backing_bytes(),
            device_cache: use_cache.then(|| buf.device_cache()),
            bit_width: bits,
            tasks,
        };
        // SAFETY: `buf` is a live immutable `PageAlignedBuffer<u8>` whose drop invalidates `device_cache`.
        unsafe { metal.mat_vec_packed_zero_copy(&input) }.unwrap()
    }

    fn run_zc(
        metal: &MetalDigitMatVec,
        rows: usize,
        width: usize,
        tasks: &[Range<usize>],
        bits: u8,
        digits: &[i8],
        use_cache: bool,
    ) -> (Option<Vec<u32>>, PageAlignedBuffer<u8>) {
        let packed = pack_digits(digits, u32::from(bits));
        let mut buf = PageAlignedBuffer::zeroed_u8(packed.len() + 16).unwrap();
        buf.as_mut_slice()[..packed.len()].copy_from_slice(&packed);
        let mut cur = 0usize;
        let zc_tasks: Vec<_> = tasks
            .iter()
            .map(|r| {
                let s = cur * metal.ring_dimension;
                cur += r.len();
                (r.clone(), s)
            })
            .collect();
        let res = call_zc(metal, rows, width, &zc_tasks, bits, &buf, use_cache);
        (res, buf)
    }

    #[test]
    fn matvec_general_all_dimensions_and_field_boundaries() {
        const EIGHT_PRIMES: [u32; MAX_PRIMES] = [
            2_147_473_409,
            2_147_389_441,
            2_147_387_393,
            1_073_668_097,
            1_073_707_009,
            1_073_698_817,
            1_073_692_673,
            1_073_682_433,
        ];
        let boundary = [0u128, 1, AKITA_HALF, AKITA_HALF + 1, AKITA_P - 1];
        for (d, rows, width, primes) in [
            (64usize, MAX_ROWS, 12usize, &EIGHT_PRIMES[..]),
            (128, 2, 16, &EIGHT_PRIMES[..2]),
            (256, 2, 12, &EIGHT_PRIMES[..2]),
            (512, 2, 12, &EIGHT_PRIMES[..2]),
        ] {
            let mut st = (d as u64) ^ 0xfeed_face;
            let (words, residues) = make_field_matrix(d, rows * width, primes, |i| {
                boundary
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| rand_field(&mut st))
            });
            let metal = MetalDigitMatVec::prepare_field(d, primes, AKITA_P, &words).unwrap();
            let tasks = [0..width, 3..width - 2, 5..5];
            let cols: usize = tasks.iter().map(Range::len).sum();
            let digits: Vec<i8> = (0..cols * d)
                .map(|i| match i % 19 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    2 => 0,
                    _ => splitmix(&mut st) as i8,
                })
                .collect();
            let expected = schoolbook_ref(d, rows, width, primes, &residues, &tasks, &digits);
            let actual = metal
                .product_copied(rows, width, &tasks, None, |dst| {
                    dst.copy_from_slice(&digits);
                })
                .unwrap();
            assert_eq!(actual, expected, "general i8 D={d}");
            for bits in [1u8, 3, 8] {
                let narrowed: Vec<i8> = digits
                    .iter()
                    .map(|&v| v.wrapping_shl(8 - u32::from(bits)) >> (8 - u32::from(bits)))
                    .collect();
                let (actual_zc, _) = run_zc(&metal, rows, width, &tasks, bits, &narrowed, false);
                assert_eq!(
                    actual_zc.unwrap(),
                    schoolbook_ref(d, rows, width, primes, &residues, &tasks, &narrowed),
                    "general zc D={d} bits={bits}"
                );
            }
        }
    }

    #[test]
    fn matvec_fast_d512_d64_cache_and_refusal() {
        for (d, rows, width, extreme) in [(512usize, 1usize, 600usize, false), (64, 6, 1100, true)]
        {
            let mut st = ((d * 100 + rows) as u64) | 1;
            let (words, residues) = make_field_matrix(d, rows * width, &Q128_PRIMES, |_| {
                if extreme {
                    AKITA_P - 1
                } else {
                    rand_field(&mut st)
                }
            });
            let metal = MetalDigitMatVec::prepare_field(d, &Q128_PRIMES, AKITA_P, &words).unwrap();
            let tasks = [0..width, 7..width - 3, 11..11, 0..17];
            let cols: usize = tasks.iter().map(Range::len).sum();
            let digits: Vec<i8> = if extreme {
                vec![-4i8; cols * d]
            } else {
                (0..cols * d)
                    .map(|_| ((splitmix(&mut st) & 7) as i8) - 4)
                    .collect()
            };
            let expected = schoolbook_ref(d, rows, width, &Q128_PRIMES, &residues, &tasks, &digits);
            let packed = pack_digits(&digits, 3);
            let actual_copied =
                DigitMatVecDevice::mat_vec_packed(&metal, rows, width, &tasks, 3, &mut |dst| {
                    dst.copy_from_slice(&packed);
                })
                .unwrap()
                .unwrap();
            assert_eq!(actual_copied, expected, "fast packed D={d}");
            let (actual, mut buf) = run_zc(&metal, rows, width, &tasks, 3, &digits, true);
            assert_eq!(actual.unwrap(), expected, "fast zc D={d}");
            if d == 64 {
                assert!(buf.device_cache().get().is_some());
                let flipped: Vec<i8> = digits.iter().map(|&v| (-v).clamp(-4, 3)).collect();
                let packed_b = pack_digits(&flipped, 3);
                buf.as_mut_slice()[..packed_b.len()].copy_from_slice(&packed_b);
                assert!(buf.device_cache().get().is_none());
                let zc_tasks = [(0..width, 0usize)];
                let whole = 0..width;
                assert_eq!(
                    call_zc(&metal, rows, width, &zc_tasks, 3, &buf, true).unwrap(),
                    schoolbook_ref(
                        d,
                        rows,
                        width,
                        &Q128_PRIMES,
                        &residues,
                        std::slice::from_ref(&whole),
                        &flipped[..width * d]
                    )
                );
                let fresh = PageAlignedBuffer::zeroed_u8(packed_b.len() + 16).unwrap();
                let declined = Device::with_test_allocation_limit(0, || {
                    call_zc(&metal, rows, width, &zc_tasks, 3, &fresh, true)
                });
                assert!(declined.is_none() && fresh.device_cache().get().is_none());
            }
        }
    }

    #[test]
    fn matvec_d128_i8_row1_mixed_tiles_and_prewire() {
        const WIDTH: usize = 1_100;
        let primes = &Q128_PRIMES[..4];
        let mut st = 0x51a0_d128_0001_u64;
        let (words, residues) = make_field_matrix(D128, WIDTH, primes, |i| match i % 17 {
            0 => AKITA_P - 1,
            _ => rand_field(&mut st),
        });
        let device = MetalDigitMatVec::prepare_field(D128, primes, AKITA_P, &words).unwrap();
        assert!(prewire_d128_device(&device));
        let tasks = [0..WIDTH, 0..300, 400..900, 400..WIDTH, 100..650];
        let cols: usize = tasks.iter().map(Range::len).sum();
        let digits: Vec<i8> = (0..cols * D128)
            .map(|i| match (i / D128) % 11 {
                0 => 0,
                1 => {
                    if i % 2 == 0 {
                        i8::MIN
                    } else {
                        i8::MAX
                    }
                }
                2 => {
                    if i % 2 == 0 {
                        -4
                    } else {
                        4
                    }
                }
                _ => ((splitmix(&mut st) % 9) as i8) - 4,
            })
            .collect();
        let actual = device
            .product_copied(1, WIDTH, &tasks, None, |dst| {
                dst.copy_from_slice(&digits);
            })
            .unwrap();
        assert_eq!(
            actual,
            schoolbook_ref(D128, 1, WIDTH, primes, &residues, &tasks, &digits)
        );
        assert!(prewire_d128_device(&device));
    }
}
