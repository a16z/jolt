use jolt_cuda::{AbiType, Context, CudaError, Grid, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::LazyBind;

use crate::abi::{OneHotKernels, SelectorMode};
use crate::prefix::dimension;
use crate::rounds::{self, dense_rows, Buffer, LastRound, THREADS};
use crate::slot::Decline;
use crate::Scalar;

pub(crate) type Kernels = OneHotKernels<Scalar>;
pub(crate) const GATHER_PAIRS: usize = 32;
const GATHER_ROWS: usize = 2 * GATHER_PAIRS;
pub(crate) const LAST_ROUND: LastRound = LastRound(GATHER_PAIRS);

// With 4-bit selectors on a 2^28 shard these budgets write Booleanity
// at width 64 and instruction RA at width 32, including the bind target.
pub(crate) const BOOLEANITY_BYTES: usize = if cfg!(feature = "akita") {
    5 << 30
} else {
    2 << 30
};
pub(crate) const BYTECODE_BYTES: usize = 1536 << 20;
pub(crate) const INSTRUCTION_BYTES: usize = if cfg!(feature = "akita") {
    6 << 30
} else {
    1536 << 20
};
pub(crate) const RAM_BYTES: usize = 1024 << 20;

impl Kernels {
    #[expect(unsafe_code, reason = "typed kernel module")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/one_hot.fatbin"));
        // SAFETY: one_hot.cu includes the generated declarations for both fields.
        unsafe { Module::load(context, IMAGE) }
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Shape {
    pub instruction: usize,
    pub bytecode: usize,
    pub ram: usize,
    pub bits: usize,
}

impl Shape {
    pub fn columns(self) -> usize {
        self.instruction + self.bytecode + self.ram
    }

    pub fn check(self) -> Result<(), CudaError> {
        let size_error = |from, to| CudaError::Contract {
            operation: "one-hot shape",
            violation: Violation::LengthMismatch { from, to },
        };
        if !(1..=8).contains(&self.bits) {
            return Err(size_error(self.bits, self.bits.clamp(1, 8)));
        }
        for (columns, max) in [
            (self.instruction, 128usize.div_ceil(self.bits)),
            (self.bytecode, 32usize.div_ceil(self.bits)),
            (self.ram, 32usize.div_ceil(self.bits)),
        ] {
            if columns > max {
                return Err(size_error(columns, max));
            }
        }
        if self.columns() == 0 {
            return Err(size_error(0, 1));
        }
        Ok(())
    }

    pub fn plan(self, local: usize, extra: usize, budget: usize) -> Result<Layout, Decline> {
        if self.check().is_err() || !local.is_power_of_two() || local > u32::MAX as usize {
            return Err(Decline::UnsupportedShape("one-hot selector dimensions"));
        }
        if LAST_ROUND.reached(local / 2) {
            return Err(Decline::BelowMinimumSize);
        }
        let max_rows = dense_rows(self.columns() + extra, budget);
        let mut width = 1;
        let rows = loop {
            let rows = local / (2 * width);
            let bind = LazyBind::uniform(width, local, 1 << self.bits);
            if bind == LazyBind::FusedMaterialize {
                break rows;
            }
            width *= 2;
            if (bind == LazyBind::DoubleThenMaterialize && rows <= max_rows) || rows == GATHER_ROWS
            {
                break rows;
            }
        };
        if rows > max_rows {
            return Err(Decline::UnsupportedShape("one-hot dense table budget"));
        }
        Ok(Layout {
            shape: self,
            local,
            rows,
            width,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    shape: Shape,
    local: usize,
    rows: usize,
    width: usize,
}

impl Layout {
    pub fn local(self) -> usize {
        self.local
    }

    pub fn shape(self) -> Shape {
        self.shape
    }

    fn base(self) -> usize {
        self.shape.columns() << self.shape.bits
    }

    fn lookup_nibbles(self) -> bool {
        self.shape.bits == 4 && self.shape.instruction == 32
    }

    // A fused bind still needs ordinary branches.
    fn octets(self) -> bool {
        self.lookup_nibbles()
            && (8..=64).contains(&self.width)
            && self.rows * self.width == self.local
    }

    fn branches(self) -> usize {
        self.base() * self.width
    }

    pub fn dense_fields(self) -> usize {
        (self.rows + self.rows / 2) * self.shape.columns()
    }

    pub fn fields(self) -> usize {
        self.branches() + self.dense_fields()
    }
}

pub(crate) struct Tables {
    pub branches: Buffer,
    pub src: Buffer,
    pub dst: Buffer,
    layout: Layout,
    len: usize,
}

pub(crate) struct Step {
    pub width: u32,
    pub mode: u32,
    pub r: Scalar,
}

fn mismatch(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "one-hot selector tables",
        violation: Violation::LengthMismatch { from, to },
    }
}

impl Step {
    pub fn tiled(&self) -> bool {
        self.mode == SelectorMode::OctetLazy as u32
            || self.mode == SelectorMode::OctetMaterialize as u32
    }

    pub fn grid(&self, pairs: usize) -> Result<(u32, u32), CudaError> {
        let pairs = dimension(pairs)?;
        if self.tiled() {
            let threads = 256;
            let pairs_per_block = threads * 8 / (2 * self.width);
            Ok((pairs.div_ceil(pairs_per_block), threads))
        } else {
            Ok((pairs.div_ceil(THREADS), THREADS))
        }
    }
}

impl Tables {
    pub fn can_tabulate_pairs(&self, fields: usize) -> bool {
        self.len == self.layout.local && self.layout.lookup_nibbles() && self.dst.len() >= fields
    }

    pub fn new(stream: Stream<'_>, layout: Layout, tables: &[Scalar]) -> Result<Self, CudaError> {
        let base = layout.base();
        if tables.len() != base {
            return Err(mismatch(tables.len(), base));
        }
        let mut branches = Buffer::alloc(stream, layout.branches())?;
        let bits: Vec<_> = tables.iter().copied().map(AbiType::to_device).collect();
        branches.copy_in(stream, 0, &bits)?;
        let fields = layout.shape.columns() * layout.rows;
        let src = Buffer::alloc(stream, fields / 2)?;
        Ok(Self {
            branches,
            src,
            dst: Buffer::alloc(stream, fields)?,
            layout,
            len: 0,
        })
    }

    #[expect(
        unsafe_code,
        reason = "typed in-place expansion of disjoint branch halves"
    )]
    pub fn step(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        pairs: usize,
        bind: Option<Scalar>,
    ) -> Result<Step, CudaError> {
        let layout = self.layout;
        let expected = if self.len == 0 {
            layout.local / 2
        } else {
            self.len / 4
        };
        if pairs != expected {
            return Err(mismatch(pairs, expected));
        }
        if pairs < GATHER_PAIRS {
            return Err(mismatch(pairs, GATHER_PAIRS));
        }
        if bind.is_some() != (self.len != 0) {
            return Err(CudaError::Contract {
                operation: "one-hot selector tables",
                violation: Violation::OutOfOrder,
            });
        }
        self.len = 2 * pairs;
        let r = bind.unwrap_or_default();
        let mut width = layout.local / self.len;
        let mode = if self.len < layout.rows {
            std::mem::swap(&mut self.src, &mut self.dst);
            SelectorMode::Dense
        } else if width > layout.width {
            width /= 2;
            SelectorMode::Fused
        } else {
            let octets = layout.octets() && width >= 8;
            if width > 1 {
                let table = &mut self.branches;
                let n = layout.base() * (width / 2);
                if 2 * n > table.len() {
                    return Err(mismatch(table.len(), 2 * n));
                }
                let n = dimension(n)?;
                // SAFETY: The initialized half doubles in stream order.
                unsafe {
                    kernels.one_hot_double.launch(
                        stream,
                        Grid::new(n.div_ceil(THREADS), THREADS),
                        table,
                        n,
                        r,
                    )?;
                }
            }
            match (octets, self.len == layout.rows) {
                (true, false) => SelectorMode::OctetLazy,
                (true, true) => SelectorMode::OctetMaterialize,
                (false, false) => SelectorMode::Lazy,
                (false, true) => SelectorMode::Materialize,
            }
        };
        Ok(Step {
            width: dimension(width)?,
            mode: mode as u32,
            r,
        })
    }

    pub fn download(&self, stream: Stream<'_>) -> Result<Vec<Scalar>, CudaError> {
        if self.len != GATHER_ROWS {
            return Err(mismatch(self.len, GATHER_ROWS));
        }
        rounds::download(stream, &self.dst, self.len * self.layout.shape.columns())
    }
}

#[expect(unsafe_code, reason = "typed reduction of checked partial columns")]
pub(crate) fn reduce(
    kernels: &Kernels,
    stream: Stream<'_>,
    partials: &Buffer,
    blocks: u32,
    out: &mut Buffer,
) -> Result<Vec<Scalar>, CudaError> {
    let terms = dimension(out.len())?;
    let needed = out.len() * blocks as usize;
    if needed == 0 || partials.len() < needed {
        return Err(mismatch(partials.len(), needed));
    }
    // SAFETY: each whole-warp block sums one column and owns one output.
    unsafe {
        kernels
            .one_hot_reduce
            .launch(stream, Grid::new(terms, THREADS), partials, blocks, out)?;
    }
    rounds::download(stream, out, out.len())
}

pub(crate) fn sum(shards: Vec<Vec<Scalar>>, terms: usize) -> Result<Vec<Scalar>, CudaError> {
    let mut result = vec![Scalar::zero(); terms];
    for shard in shards {
        if shard.len() != terms {
            return Err(mismatch(shard.len(), terms));
        }
        for (value, part) in result.iter_mut().zip(shard) {
            *value += part;
        }
    }
    Ok(result)
}

pub(crate) fn columns(
    shards: Vec<Vec<Scalar>>,
    count: usize,
) -> Result<Vec<Vec<Scalar>>, CudaError> {
    let mut result = (0..count)
        .map(|_| Vec::with_capacity(GATHER_ROWS * shards.len()))
        .collect::<Vec<_>>();
    for shard in shards {
        if shard.len() != count * GATHER_ROWS {
            return Err(mismatch(shard.len(), count * GATHER_ROWS));
        }
        for (column, part) in result.iter_mut().zip(shard.as_chunks::<GATHER_ROWS>().0) {
            column.extend_from_slice(part);
        }
    }
    Ok(result)
}
