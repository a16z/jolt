//! Category factoring retains the CPU GuardGroups algebra on the device.
use super::remainder::FoldCoefficients;
use super::*;
use crate::optimized::spartan_product::metal::{sum_partials, SplitWeights};
use bytemuck_derive::NoUninit;
use jolt_field::One;
use tracing::Span;

const TILE: usize = 1 << 16;
const CATEGORIES: usize = 1 << 15;
const MAX_JOBS: usize = 64;
const GROUP_ROWS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Group {
    first: u32,
    len: u32,
}
const _: () = assert!(size_of::<Group>() == 8);
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UniskipParams {
    rows: OuterParams,
    first_terms: u32,
    second_terms: u32,
    d_bit: u32,
    c_bit: u32,
    first_group: u32,
    unique_columns: u32,
    nodes: u32,
    weight_stride: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceParams {
    rows: u32,
    nodes: u32,
    rows_per_group: u32,
    reserved: u32,
}
const _: () = assert!(size_of::<ReduceParams>() == 16);
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct StreamWeights {
    zero: F,
    one: F,
}
const _: () = assert!(size_of::<UniskipParams>() == 64 && size_of::<StreamWeights>() == 32);

/// Source rows ordered by guard category in groups of at most
/// [`GROUP_ROWS`]. It depends on the trace alone.
pub(super) struct Grouping {
    indices: DeviceBuffer<u32>,
    groups: DeviceBuffer<Group>,
}
impl Grouping {
    pub(super) fn of_source(device: &Device, source: &OuterSource) -> Result<Self, MetalError> {
        let prefix = source
            .shared
            .core
            .lock()
            .map_err(|_| invalid("Outer core poisoned"))?
            .prefix;
        let mut categories = source
            .categories
            .lock()
            .map_err(|_| invalid("Outer categories poisoned"))?;
        let categories = categories
            .as_mut()
            .ok_or_else(|| invalid("Outer categories absent before grouping"))?;
        Self::new(device, categories, prefix)
    }

    #[tracing::instrument(name="metal_outer_group_rows", skip_all, fields(prefix, groups=tracing::field::Empty))]
    fn new(
        device: &Device,
        categories: &mut DeviceBuffer<u16>,
        prefix: usize,
    ) -> Result<Self, MetalError> {
        let categories = categories.read()?;
        if prefix == 0 || prefix > categories.len() || prefix > u32::MAX as usize {
            return Err(invalid("Outer group prefix exceeds categories"));
        }
        let mut indices = DeviceBuffer::<MaybeUninit<u32>>::uninit(device, prefix)?;
        let out = indices.write_uninit()?;
        let mut host_groups = Vec::with_capacity(prefix.div_ceil(TILE));
        // At most64 simultaneous jobs; two32768-entry histograms per job
        // consume16MiB. Group Vec capacity totals at most8*prefix bytes and
        // is charged separately from the fixed scratch allowance.
        for (batch_index, batch) in out.chunks_mut(TILE * MAX_JOBS).enumerate() {
            let group_tile = |(tile_index, output): (usize, &mut [MaybeUninit<u32>])| {
                let first = batch_index * TILE * MAX_JOBS + tile_index * TILE;
                let input = &categories[first..first + output.len()];
                let mut counts = vec![0u32; CATEGORIES];
                for &category in input {
                    counts[usize::from(category)] += 1;
                }
                let mut cursors = vec![0u32; CATEGORIES];
                let mut groups = Vec::with_capacity(output.len());
                let mut offset = 0usize;
                for (category, &count) in counts.iter().enumerate() {
                    cursors[category] = offset as u32;
                    for relative in (0..count as usize).step_by(GROUP_ROWS) {
                        groups.push(Group {
                            first: (first + offset + relative) as u32,
                            len: GROUP_ROWS.min(count as usize - relative) as u32,
                        });
                    }
                    offset += count as usize;
                }
                for (index, &category) in input.iter().enumerate() {
                    let cursor = &mut cursors[usize::from(category)];
                    let _ = output[*cursor as usize].write((first + index) as u32);
                    *cursor += 1;
                }
                groups
            };
            #[cfg(feature = "parallel")]
            let tiles: Vec<_> = batch
                .par_chunks_mut(TILE)
                .enumerate()
                .map(group_tile)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let tiles: Vec<_> = batch.chunks_mut(TILE).enumerate().map(group_tile).collect();
            host_groups.extend(tiles);
        }
        let count: usize = host_groups.iter().map(Vec::len).sum();
        if count == 0 || count > prefix {
            return Err(invalid("Outer category group count"));
        }
        let _ = Span::current().record("groups", count);
        let mut groups = DeviceBuffer::<MaybeUninit<Group>>::uninit(device, count)?;
        for (output, group) in groups
            .write_uninit()?
            .iter_mut()
            .zip(host_groups.into_iter().flatten())
        {
            let _ = output.write(group);
        }
        // SAFETY: each tile histogram partitions every input exactly once;
        // the scatter fills the complete index permutation. Descriptor count
        // equals the consumed exact host list, with no unwritten padding.
        let (indices, groups) = unsafe { (indices.assume_init()?, groups.assume_init()?) };
        Ok(Self { indices, groups })
    }
}

impl ResidentOuter {
    pub(super) fn extended_values(&self, tau_low: &[F]) -> Result<Vec<F>, KernelError<F>> {
        let mut coefficients = Vec::with_capacity(EXTENDED_NODE_COUNT);
        for position in EXTENDED_POSITIONS {
            let node = F::from_i64(EXTENDED_START + position as i64);
            let derived = OuterRemainderKernel::<F>::derived_weights(node)?;
            let folds = PreparedBFolds::new(&derived)?;
            coefficients.push(FoldCoefficients::new(&folds).map_err(compute_error)?);
        }
        self.grouped_uniskip(tau_low, &coefficients)
            .map_err(|error| compute_error(error).into())
    }
    fn grouped_uniskip(
        &self,
        tau_low: &[F],
        coefficients: &[FoldCoefficients],
    ) -> Result<Vec<F>, MetalError> {
        let span = tracing::info_span!(
            "metal_outer_uniskip",
            prefix = self.prefix,
            gpu_s = tracing::field::Empty
        );
        let _span = span.enter();
        let core = self
            .source
            .shared
            .core
            .lock()
            .map_err(|_| invalid("Outer core poisoned"))?;
        if tau_low.len() != core.cycles.ilog2() as usize + 1
            || coefficients.len() != EXTENDED_NODE_COUNT
        {
            return Err(invalid("Outer uniskip dimensions"));
        }
        let Some(layout) = coefficients.first() else {
            return Err(invalid("Outer uniskip has no nodes"));
        };
        if coefficients.iter().any(|node| {
            node.columns != layout.columns
                || node.first_terms != layout.first_terms
                || node.second_terms != layout.second_terms
                || node.weights.len() != layout.weights.len()
                || node.d_bit != layout.d_bit
                || node.c_bit != layout.c_bit
        }) {
            return Err(invalid("Outer node layouts differ"));
        }
        let mut columns = Vec::new();
        let term_map: Vec<_> = layout
            .columns
            .iter()
            .map(|column| {
                let index = if let Some(index) = columns.iter().position(|value| value == column) {
                    index
                } else {
                    let index = columns.len();
                    columns.push(*column);
                    index
                };
                index as u32
            })
            .collect();
        if columns.len() > 17 {
            return Err(invalid("Outer uniskip scalar union exceeds scratch"));
        }
        let columns = DeviceBuffer::from_slice(&self.gpu.device, &columns)?;
        let term_map = DeviceBuffer::from_slice(&self.gpu.device, &term_map)?;
        let node_weights: Vec<_> = coefficients
            .iter()
            .flat_map(|node| node.weights.iter().copied())
            .collect();
        let node_weights = DeviceBuffer::from_slice(&self.gpu.device, &node_weights)?;
        let mut guard_nodes = Vec::with_capacity(CATEGORIES * EXTENDED_NODE_COUNT * 2);
        for category in 0..CATEGORIES {
            let (first, second) = GuardInputs::from_category(category as u16).values();
            let first = extend(&first);
            let second = extend(&second);
            for node in 0..EXTENDED_NODE_COUNT {
                guard_nodes.push(
                    i32::try_from(first[node])
                        .map_err(|_| invalid("Outer extended guard exceeds i32"))?,
                );
                guard_nodes.push(
                    i32::try_from(second[node])
                        .map_err(|_| invalid("Outer extended guard exceeds i32"))?,
                );
            }
        }
        let guard_nodes = DeviceBuffer::from_slice(&self.gpu.device, &guard_nodes)?;
        let (stream, cycle_point) = tau_low
            .split_last()
            .ok_or_else(|| invalid("Outer uniskip point empty"))?;
        let split = cycle_point.len() / 2;
        let out = EqPolynomial::evals(&cycle_point[..split], None);
        let inner = EqPolynomial::evals(&cycle_point[split..], None);
        let equality = SplitWeights::new(&self.gpu.device, &inner, &out)?;
        let stream = StreamWeights {
            zero: F::one() - *stream,
            one: *stream,
        };
        let lookup = self
            .source
            .shared
            .lookup
            .lock()
            .map_err(|_| invalid("Outer lookup poisoned"))?;
        let extra = self
            .source
            .extra
            .lock()
            .map_err(|_| invalid("Outer extra poisoned"))?;
        let extra = extra
            .as_ref()
            .ok_or_else(|| invalid("Outer extra absent during uniskip"))?;
        let mut category_owner = self
            .source
            .categories
            .lock()
            .map_err(|_| invalid("Outer categories poisoned"))?;
        let categories = category_owner
            .as_mut()
            .ok_or_else(|| invalid("Outer categories absent during uniskip"))?;
        let early = self
            .grouping
            .lock()
            .map_err(|_| invalid("Outer grouping poisoned"))?
            .take();
        let grouping = match early {
            Some(grouping) => grouping,
            None => Grouping::new(&self.gpu.device, categories, self.prefix)?,
        };
        let reduce_rows = self.gpu.reduce_rows;
        if !(2..=REDUCE_ROWS).contains(&reduce_rows) {
            return Err(invalid(
                "Outer reduction row limit exceeds scratch or accumulator bound",
            ));
        }
        // A reduction tile has at least two rows: input plus reduced output
        // uses at most48MiB, leaving room for the tables in the64MiB bound.
        let window = SCRATCH_BYTES / 2 / (EXTENDED_NODE_COUNT * size_of::<F>());
        let mut totals = vec![F::zero(); EXTENDED_NODE_COUNT];
        let mut gpu_s = 0.0;
        for first in (0..grouping.groups.len()).step_by(window) {
            let count = window.min(grouping.groups.len() - first);
            let partials = DeviceBuffer::<MaybeUninit<F>>::uninit_in(
                &self.gpu.device,
                count * EXTENDED_NODE_COUNT,
                self.heap.as_ref(),
            )?;
            let reduced_groups = count.div_ceil(reduce_rows) * EXTENDED_NODE_COUNT;
            let reduced = DeviceBuffer::<MaybeUninit<F>>::uninit(&self.gpu.device, reduced_groups)?;
            let reduce_params = ReduceParams {
                rows: word(count)?,
                nodes: word(EXTENDED_NODE_COUNT)?,
                rows_per_group: word(reduce_rows)?,
                reserved: 0,
            };
            let params = UniskipParams {
                rows: OuterParams {
                    first_block: 0,
                    blocks: 0,
                    count: word(self.prefix)?,
                    in_len: word(equality.inner_len)?,
                    prefix: word(self.prefix)?,
                    cycles: word(core.cycles)?,
                    columns: 0,
                    need_one: 0,
                },
                first_terms: layout.first_terms,
                second_terms: layout.second_terms,
                d_bit: layout.d_bit,
                c_bit: layout.c_bit,
                first_group: word(first)?,
                unique_columns: word(columns.len())?,
                nodes: word(EXTENDED_NODE_COUNT)?,
                weight_stride: word(layout.weights.len())?,
            };
            let mut batch = Batch::new(&self.gpu.device)?;
            // SAFETY: bounded category groups contain at most256 valid indices;
            // all256 threads publish initialized row data. Each SIMD owns
            // disjoint columns, and all lanes participate in its reduction.
            // The final group barrier publishes all columns before the nine
            // node writers read them. Canonical descriptors cover every term.
            unsafe {
                batch.dispatch_unchecked(
                    self.gpu.library.pipeline(&host_name::<F>(UNISKIP))?,
                    &[
                        Binding::buffer(&core.buffer),
                        Binding::buffer(&*lookup),
                        Binding::buffer(extra),
                        Binding::buffer(categories),
                        Binding::buffer(&grouping.indices),
                        Binding::buffer(&grouping.groups),
                        Binding::buffer(&columns),
                        Binding::buffer(&term_map),
                        Binding::buffer(&node_weights),
                        Binding::buffer(&guard_nodes),
                        Binding::buffer(&equality.inner),
                        Binding::buffer(&equality.outer),
                        Binding::buffer(&partials),
                        Binding::value(&params),
                        Binding::value(&self.gpu.terms),
                        Binding::value(&stream),
                    ],
                    Grid::linear(count * THREADS, THREADS),
                )?;
            }
            // SAFETY: the preceding dispatch writes every count*node input.
            // Disjoint (row tile,node) groups sum only that initialized extent;
            // all lanes reach the merge and lane zero writes each reduced field.
            // Both buffers and parameters remain borrowed until the shared wait.
            unsafe {
                batch.dispatch_unchecked(
                    self.gpu.library.pipeline(&host_name::<F>(REDUCE))?,
                    &[
                        Binding::buffer(&partials),
                        Binding::buffer(&reduced),
                        Binding::value(&reduce_params),
                    ],
                    Grid::linear(reduced_groups * THREADS, THREADS),
                )?;
            }
            gpu_s += batch.commit_and_wait()?.as_secs_f64();
            // SAFETY: every reduced group wrote its single canonical field and
            // both producer and reduction completed before host readback.
            let mut reduced = unsafe { reduced.assume_init() }?;
            let values = sum_partials(&mut reduced, EXTENDED_NODE_COUNT)?;
            for (sum, value) in totals.iter_mut().zip(values) {
                *sum += value;
            }
        }
        let _ = span.record("gpu_s", gpu_s);
        // Group indices/descriptors are local and drop before remainder B/A
        // allocation. They are not retained by the proof-scoped source.
        drop(grouping);
        if self.prefix < core.cycles {
            let mass = EqPolynomial::suffix_sum(cycle_point, self.prefix);
            let radix = F::from_u128(1 << 64);
            for (sum, product) in totals
                .iter_mut()
                .zip(extended_products(&self.source.tail.group_values()))
            {
                *sum += mass
                    * (stream.zero * F::from_i128(product.first)
                        + stream.one
                            * (F::from_i128(product.second_lo)
                                + radix * F::from_i128(product.second_hi)));
            }
        }
        let mut values = vec![F::zero(); EXTENDED_SIZE];
        for (position, value) in EXTENDED_POSITIONS.into_iter().zip(totals) {
            values[position] = value;
        }
        Ok(values)
    }
}
