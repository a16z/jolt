//! In every kernel taking `slots`, `ids`, `tails`, a complete row is the
//! 32-byte slot block at its cycle and the 32-byte tail at its `ids` entry.
//! The caller supplies a block and valid ID per live row, with both byte
//! buffers aligned for 64-bit reads. Only `DeviceRows::upload` builds these
//! three buffers, and it writes a block and a valid ID for every live row.

use bytemuck::{Pod, Zeroable};
use jolt_cuda::{device_abi, kernels, CudaField, DevicePtr, DevicePtrMut};
use jolt_field::solinas::Prime128Offset6A23801F as Fp128;
use jolt_field::Fr;

kernels! {
    pub struct ClaimReductionKernels<F: CudaField> {
        /// Cover tiles * 2^log_width partials. Read live complete rows. eq
        /// holds tiles * tile_rows weights, and log_width is below 32.
        fn registers_q(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, partials: DevicePtrMut<F>);
        /// Cover width columns. Reduce tiles * width partials into the first tile.
        fn claim_q_reduce(width: u32, tiles: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. Read live complete rows.
        /// eq holds width weights, and out holds three elements per block.
        fn registers_fold(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Cover tiles * 2^log_width partials. Read live complete rows. eq
        /// holds tiles * tile_rows weights, log_width is below 32 and
        /// tile_rows is below 2^31 (up to two scalar products per row).
        fn instruction_q(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, radix: F, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. Read live complete rows.
        /// eq holds width weights, width is below 2^31 (up to two scalar
        /// products per row), and out holds five elements per block.
        fn instruction_fold(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, radix: F, out: DevicePtrMut<F>);
        /// Cover tiles * 2^log_width threads producing four partials apiece.
        /// Read live complete rows and four tables of tiles * tile_rows weights.
        /// Width and height are powers of two below 2^31.
        fn inc_q(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, partials: DevicePtrMut<F>);
        /// One whole-warp block per high index. Read live complete rows and
        /// width < 2^31 weights. Write two values per block.
        fn inc_fold(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Cover tiles * 2^log_width threads. The two address factors of
        /// lengths 2^log_addr and words/2^log_addr precede three suffix
        /// tables of height tiles*tile_rows. Width and height are at most
        /// 2^16. Live counts complete rows and fits their product.
        /// Words is a power of two <= 2^31. If cached, read live packed
        /// entries validated by rw_trace and write three partials per thread.
        /// Otherwise build the map and add a fourth partial for invalid addresses.
        fn ram_ra_q(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, lowest: u64, words: u32, log_addr: u32, eq: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, cached: u32, mapped: DevicePtrMut<u32>, partials: DevicePtrMut<F>);
        /// One whole-warp block per high index. Read the live map entries
        /// and the same address factors produced for ram_ra_q, plus width
        /// prefix weights. Write one output per block.
        fn ram_ra_fold(mapped: DevicePtr<u32>, live: u64, eq: DevicePtr<F>, log_addr: u32, prefix: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct ShiftKernels<F: CudaField> {
        /// Cover tiles * 2^log_width indices with four partials each. Read
        /// live complete rows. suffix holds four weights per high index, and
        /// there are tiles * tile_rows high indices. log_width is below 32.
        fn shift_q(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, suffix: DevicePtr<F>, log_width: u32, tiles: u32, tile_rows: u32, gamma: F, gamma_sq: F, gamma_cu: F, gamma_fourth: F, partials: DevicePtrMut<F>);
        /// Cover width * 4 columns and reduce all tiles into the first tile.
        fn shift_q_reduce(width: u32, tiles: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps per high index. Read live complete rows.
        /// eq holds width weights, and out holds five elements per block.
        fn shift_fold(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct OuterKernels<F: CudaField> {
        /// Read live complete rows with a packed successor. The power-of-two
        /// width is at most 64. Weights has 8 entries per wire at width 1,
        /// otherwise 4 per wire per offset in width/2. Grid, eq and out
        /// match outer_round. If write is set, bound holds 4*pairs entries.
        fn outer_tables(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, pairs: u32, weights: DevicePtr<F>, width: u32, write: u32, bound: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, out: DevicePtrMut<F>);
        /// Same rows, pair coverage and partials as outer_tables at width 1.
        /// Cache has pairs >= 1024 fields, starting with 8 coefficients per wire.
        /// Write two Bz values per pair and guard tables and masks in the cache.
        fn outer_cache(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, pairs: u32, cache: DevicePtrMut<F>, bz: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, out: DevicePtrMut<F>);
        /// Consume outer_cache at half its pair count. Bind 4*pairs Bz entries
        /// in place into 4*pairs Az/Bz entries. Grid, eq and out match outer_round.
        fn outer_cached_bind(cache: DevicePtr<F>, pairs: u32, r: F, data: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, out: DevicePtrMut<F>);
        /// One thread per cycle, one partial per extended node per block.
        /// Use whole warps, 256 threads for Fp128. Block size and width must be
        /// powers of two. `width` divides `cycles` and `5*width` fits u32.
        /// `eq` holds five width-sized
        /// factors followed by `cycles/width` outer weights.
        fn outer_uniskip(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, cycles: u32, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Use whole warps. `width` divides `cycles`, is positive and `2*width` fits u32.
        /// eq holds two width-sized factors followed by cycles/width outer weights.
        /// BN254 uses cycles/width blocks per group. Fp128 interleaves two
        /// groups on an even grid of 256-thread blocks. Emit one partial
        /// per block per wire in its group.
        fn outer_openings(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_upc: u64, next_bits: u64, cycles: u32, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Shared by the Spartan outer and product rounds.
        /// Cover pairs with one thread per pair in blocks of whole warps.
        /// log_width is below 32 and 2^log_width divides pairs. eq has 2^log_width
        /// inner elements at inner and pairs/2^log_width outer elements at outer.
        /// Bind 8*pairs entries to a distinct 4*pairs buffer. Emit two
        /// endpoint partials per block and a third when need_one is set.
        fn outer_round(tables: DevicePtr<F>, pairs: u32, r: F, bound: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, out: DevicePtrMut<F>);
        /// Launch chunks whole-warp blocks per column, reducing blocks
        /// partials to chunks sums in disjoint column-major storage.
        fn outer_reduce(partials: DevicePtr<F>, blocks: u32, chunks: u32, out: DevicePtrMut<F>);
    }
}

impl OuterKernels<Fr> {
    pub const OPENING_GROUPS: u32 = 6;
}

impl OuterKernels<Fp128> {
    pub const OPENING_GROUPS: u32 = 2;
}

kernels! {
    pub struct InputKernels<F: CudaField> {
        /// Cover pairs with full warps. Read live complete rows. shift is
        /// the row's instruction flag offset. log_width is below 32 and
        /// eq has 2^log_width inner values and ceil(pairs/2^log_width)
        /// outer values at the supplied offsets. Write two partials per
        /// block, three if need_one. All outputs are distinct from inputs.
        fn input_native(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, shift: u32, pairs: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, gamma: F, need_one: u32, partials: DevicePtrMut<F>);
        /// As input_native, binding pairs of windows of width >= 2. Supply
        /// width weights for width > 2. If store, write ten columns of 2*pairs entries.
        fn input_first(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, shift: u32, pairs: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, gamma: F, bind: F, weights: DevicePtr<F>, width: u32, store: u32, need_one: u32, out: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// As input_first with store, reading ten columns of 2 * source_pairs
        /// entries each. Cover ceil(source_pairs/2) output pairs.
        fn input_bind(data: DevicePtr<F>, source_pairs: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, gamma: F, bind: F, need_one: u32, out: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// For each row of blocks partials, launch chunks > 0 whole-warp
        /// blocks and write chunks partial sums into a distinct buffer.
        fn input_reduce(partials: DevicePtr<F>, blocks: u32, chunks: u32, out: DevicePtrMut<F>);
    }
}

// Product rounds and reductions launch OuterKernels::outer_round and
// outer_reduce.
kernels! {
    pub struct ProductKernels<F: CudaField> {
        /// One thread per cycle, with live complete rows and a successor bit.
        /// Use whole warps and a nonzero width dividing cycles.
        /// weights holds two five-element rows, eq holds width + cycles/width
        /// elements, and each block writes two partials.
        fn product_uniskip(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_noop: u32, cycles: u32, weights: DevicePtr<F>, eq: DevicePtr<F>, width: u32, out: DevicePtrMut<F>);
        /// Read live complete rows with a successor bit. Weights holds
        /// 5*width elements with width in 1..=64. Grid, eq and out match
        /// outer_round. If write is set, bound holds 4*pairs entries.
        fn product_tables(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_noop: u32, pairs: u32, weights: DevicePtr<F>, width: u32, write: u32, bound: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, out: DevicePtrMut<F>);
        /// One block of whole warps per high index. Read live complete rows,
        /// one successor bit, and width weights with width below 2^31.
        /// Each block owns ten outputs.
        fn product_fold(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, next_noop: u32, eq: DevicePtr<F>, width: u32, radix: F, out: DevicePtrMut<F>);
    }
}

device_abi! {
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub struct RamCell(24) {
        row: u32 = 0,
        word: u32 = 4,
        before: u64 = 8,
        after: u64 = 16,
    }
}

kernels! {
    pub struct RamRwKernels<F: CudaField> {
        /// Cover len words, all writable.
        fn rw_clear(len: u32, dst: DevicePtrMut<u32>);
        /// Cover live rows in whole warps. Count nonzero addresses into one zeroed word.
        fn rw_count(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, count: DevicePtrMut<u32>);
        /// Cover live rows, writing live packed mappings, up to capacity
        /// cells and two fields per cell. Zero two counters first.
        /// All RAM launches require cycles, words and count at most 2^30.
        fn rw_trace(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u64, lowest: u64, words: u32, capacity: u32, keys: DevicePtrMut<RamCell>, values: DevicePtrMut<F>, counts: DevicePtrMut<u32>, mapped: DevicePtrMut<u32>);
        /// Cover count groups of width rows. Read width weights, at most
        /// live physical rows and write count folded increments.
        fn rw_increments(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, width: u32, weights: DevicePtr<F>, count: u32, increments: DevicePtrMut<F>);
        /// Cover count unique cells. Links holds 3*count zeroed words.
        fn rw_index(count: u32, keys: DevicePtr<RamCell>, links: DevicePtrMut<u32>);
        /// Cover count cells in whole warps. Each has two fields. At width zero
        /// inc holds every bound row; otherwise inc holds width weights for
        /// the physical rows. As in input_native, split eq indexes pairs.
        /// Links is the rw_index output. Intervals holds 2*ranges entries fitting
        /// u32. Emit two partials per block, three if need_one.
        fn rw_samples(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, width: u32, count: u32, keys: DevicePtr<RamCell>, values: DevicePtr<F>, inc: DevicePtr<F>, links: DevicePtr<u32>, intervals: DevicePtr<u64>, ranges: u32, gamma: F, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, need_one: u32, partials: DevicePtrMut<F>);
        /// Cover count cells and pairs increment pairs. Inputs as in rw_samples.
        /// Write at most count cells, two fields per cell and pairs increments.
        /// counts holds two zeroed words. Outputs are distinct from inputs.
        fn rw_bind(count: u32, keys: DevicePtr<RamCell>, values: DevicePtr<F>, inc: DevicePtr<F>, links: DevicePtr<u32>, pairs: u32, bind: F, dst: DevicePtrMut<RamCell>, fields: DevicePtrMut<F>, increments: DevicePtrMut<F>, counts: DevicePtrMut<u32>);
        /// Cover words final values. Intervals as in rw_samples. Write three fields per word.
        fn rw_dense(words: u32, image: DevicePtr<F>, intervals: DevicePtr<u64>, ranges: u32, out: DevicePtrMut<F>);
        /// Cover count single-row cells with two fields each. Distinct word
        /// indices address three-field records in out.
        fn rw_scatter(count: u32, keys: DevicePtr<RamCell>, values: DevicePtr<F>, out: DevicePtrMut<F>);
        /// Cover ceil(len/2) pairs in whole warps. Read len triples, or 2*len
        /// triples if binding into a separate len-triple output. For len > 1
        /// (an even length), emit two partials per block.
        fn rw_address(len: u32, src: DevicePtr<F>, bind: u32, r: F, gamma: F, inc: F, dst: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// One block of whole warps per column of blocks partials, one output per column.
        fn rw_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct OutputKernels<F: CudaField> {
        /// One whole-warp block per low address. The grid width times
        /// height is at most 2^31. Values and image each hold that many
        /// fields. Inputs holds height high weights followed by val_io_len
        /// public words. Cuts are ordered in 0..=height with at most one
        /// row at each boundary. Write three rows of grid width elements
        /// to out. All buffers are disjoint.
        fn output_project(values: DevicePtr<F>, height: u32, first: u32, begin: u32, end: u32, past: u32, inputs: DevicePtr<F>, val_io_start: u32, val_io_len: u32, image: DevicePtrMut<F>, out: DevicePtrMut<F>);
        /// One whole-warp block per high address. Image holds grid width
        /// times width elements, at most 2^31. Scratch is disjoint and
        /// holds one output per block followed by width input weights.
        fn output_fold(image: DevicePtr<F>, width: u32, scratch: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct RafKernels<F: CudaField> {
        /// Cover words buckets. sums holds two u64 slots per field limb per
        /// bucket and one trailing u64 invalid-address flag.
        fn raf_clear(words: u32, sums: DevicePtrMut<u64>);
        /// Cover live complete rows. log_width < 16. For W = 2^log_width,
        /// eq holds W low, W middle and ceil(live/W²) high weights.
        /// sums was cleared by raf_clear.
        fn raf_scatter(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, lowest: u64, words: u32, eq: DevicePtr<F>, log_width: u32, sums: DevicePtrMut<u64>);
        /// Cover words buckets in raf_scatter's sums. out receives one
        /// field element per bucket and the invalid-address flag.
        fn raf_reduce(words: u32, sums: DevicePtr<u64>, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct InitialKernels<F: CudaField> {
        /// Cover n entries in whole warps. The input holds n coefficients,
        /// then 2^log_width inner weights and n/2^log_width outer weights.
        /// The width divides n and log_width < 32. Write one partial per block.
        fn initial_advice(input: DevicePtr<F>, n: u32, log_width: u32, partials: DevicePtrMut<F>);
        /// One block of whole warps reads blocks partials and writes one scalar.
        fn initial_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct ValueKernels<F: CudaField> {
        /// Read log_t cycle coordinates at weights[offset..]. Cover
        /// the shard first..first+high and 2^log_low low indices. Write
        /// 2*high + 2^log_low fields. Both axis shifts are below 32.
        fn val_lt(weights: DevicePtr<F>, offset: u32, log_t: u32, first: u32, high: u32, log_low: u32, lt_offset: F, table: DevicePtrMut<F>);
        /// Cover terms. The LT buffer holds two high tables followed by low
        /// fields. At stride 1, terms=high, low >= 2 and the last low pair
        /// collapses into high. Otherwise stride is even and terms*stride
        /// spans the low table if log_low > 0 and the first high table otherwise.
        fn val_lt_bind(table: DevicePtrMut<F>, high: u32, low: u32, terms: u32, log_low: u32, stride: u32, r: F);
        /// Cover ceil(live/2) pairs in whole warps. Rows are complete. Words
        /// is a power of two, address holds 2^log_width low and words/2^log_width
        /// high equality weights. LT stores high base and scale tables of height
        /// high, then 2^log_low low values. Its domain includes the zero partner
        /// of an odd prefix. Both shifts are below 32. Emit four partials per block
        /// including validation.
        fn val_native(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, lowest: u64, words: u32, address: DevicePtr<F>, log_width: u32, lt: DevicePtr<F>, high: u32, log_low: u32, out: DevicePtrMut<F>);
        /// Cover pairs of ceil(live/width) bound rows with validated addresses.
        /// Width is at least 2. Supply width weights for width > 2.
        /// LT entries have the given stride.
        /// Write two fields per row if store. If gathering, cover gather rows
        /// including padding and emit triples, otherwise three partials per block.
        fn val_first(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, lowest: u64, words: u32, address: DevicePtr<F>, log_width: u32, lt: DevicePtr<F>, high: u32, log_low: u32, stride: u32, r: F, weights: DevicePtr<F>, width: u32, store: u32, gather: u32, dst: DevicePtrMut<F>, out: DevicePtrMut<F>);
        /// As val_native, with a direct address table of words fields.
        /// rd is either null (decode integer operands from rows), or a
        /// validated destination byte per live row, 255 for no write.
        fn val_reg_native(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, rd: DevicePtr<u8>, words: u32, address: DevicePtr<F>, lt: DevicePtr<F>, high: u32, log_low: u32, out: DevicePtrMut<F>);
        /// Same inputs as val_reg_native, with the grid, LT layout and
        /// disjoint outputs of val_first.
        fn val_reg_first(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, rd: DevicePtr<u8>, words: u32, address: DevicePtr<F>, lt: DevicePtr<F>, high: u32, log_low: u32, stride: u32, r: F, weights: DevicePtr<F>, width: u32, store: u32, gather: u32, dst: DevicePtrMut<F>, out: DevicePtrMut<F>);
        /// As val_first, reading two fields per live row from a distinct source.
        fn val_bind(src: DevicePtr<F>, live: u32, lt: DevicePtr<F>, high: u32, log_low: u32, stride: u32, r: F, gather: u32, dst: DevicePtrMut<F>, out: DevicePtrMut<F>);
        /// One block of whole warps per result, reducing blocks partials each.
        fn val_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct RegRwKernels<F: CudaField> {
        /// Cover live aligned TraceRows with 128-thread blocks. Header holds
        /// K=128 words, the first five zeroed. Write a byte per live row
        /// and three partials per block. Split eq covers ceil(live/2)
        /// pairs at the given offsets with log_width < 32.
        fn reg_masks(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, header: DevicePtrMut<u32>, rd: DevicePtrMut<u8>, gamma: F, gamma_sq: F, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// Same rows and 128-thread blocks as reg_masks. Cover one row per
        /// thread. Width is a power of two in 2..=32. Low holds width weights, suffix
        /// sums and the weights scaled by gamma and gamma^2, then subset sums
        /// of each of the three weights (one table per up to 8 rows, with
        /// 2^n sums for n rows). Split eq factors
        /// cover all pairs with log_width < 32. Write 2 partials per block,
        /// 3 when need_one.
        fn reg_prefix(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, width: u32, low: DevicePtr<F>, need_one: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// Same weights (without subset sums) and outputs as reg_prefix.
        /// One 128-thread block per
        /// pair of windows of power-of-two width in 64..=256 (round up).
        fn reg_windows(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, width: u32, low: DevicePtr<F>, need_one: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// One C-thread block per window of power-of-two width in 32..=512
        /// (round up). Header begins with C distinct register ids below K
        /// covering all touched registers. C is a multiple of 32 in 32..=K.
        /// Low holds width weights and width suffix sums. Each group has 2*C
        /// boundary words, C/32 occupancy masks and 4*C+1 fields, including
        /// one increment. Write the increment, all occupancy masks, and the
        /// boundaries and fields of occupied columns. Zero those of
        /// unoccupied columns only if there are at most two windows: the
        /// host reads groups back whole, with canonical checks, right after
        /// this launch only then.
        fn reg_materialize(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, header: DevicePtr<u32>, width: u32, low: DevicePtr<F>, edges: DevicePtrMut<u64>, data: DevicePtrMut<F>);
        /// Same group layout as reg_materialize, groups > 0. Group i maps
        /// to allocated row i*step, step > 0. Launch ceil(groups/2) C-thread
        /// blocks, each overwriting its pair's left row as reg_materialize
        /// writes a group. Zero unoccupied columns only if groups <= 4, the
        /// most groups a bind followed by a whole-group readback receives.
        /// Disjoint buffers.
        fn reg_bind(groups: u32, step: u32, edges: DevicePtrMut<u64>, data: DevicePtrMut<F>, r: F);
        /// Same strided groups as reg_bind, groups > 0. Launch
        /// ceil(groups/2) C-thread blocks. Split eq factors cover the pairs
        /// with log_width < 32. Output as in reg_prefix.
        fn reg_samples(groups: u32, step: u32, edges: DevicePtr<u64>, data: DevicePtr<F>, gamma: F, gamma_sq: F, need_one: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// One block of full warps per endpoint, reading blocks partials.
        fn reg_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct LookupKernels {
        /// Cover live complete trace rows in whole warps. The tag table
        /// covers every live tag. Write two limbs, a PC and one flag per row.
        /// Two zeroed metadata words collect the selected tables and maximum
        /// PC respectively. All buffers are disjoint.
        fn lookup_rows(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, tags: DevicePtr<u8>, bits: DevicePtrMut<u64>, flags: DevicePtrMut<u8>, meta: DevicePtrMut<u64>, pc: DevicePtrMut<u32>);
        /// Cover live complete trace rows. PC and RAM each hold live entries.
        /// Words is at most 2^31. Invalid is one cleared word. Disjoint buffers.
        fn hot_rows(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, live: u32, bytecode: u64, lowest: u64, words: u32, has_pc: u32, has_ram: u32, pc: DevicePtrMut<u32>, ram: DevicePtrMut<u32>, invalid: DevicePtrMut<u32>);
    }
}

pub const READ_RAF_RUN: u32 = 4096;
pub const READ_RAF_SLOTS: usize = 5;

kernels! {
    pub struct ReadRafKernels<F: CudaField> {
        /// Cover the larger of words sum slots and counters histogram entries.
        fn read_clear(words: u32, sums: DevicePtrMut<u64>, counters: u32, hist: DevicePtrMut<u32>);
        /// Count the first phase over each window of n <= 2^23 rows, base+n < 2^31.
        /// Read a 16-byte aligned index and a flag per row. Each flag's low
        /// seven bits are <64, mapping through layout to a table below bins/2.
        /// Bins is even in 2..=128. Hist has 272*bins cleared entries at offset.
        fn read_count(bits: DevicePtr<u64>, flags: DevicePtr<u8>, base: u32, n: u32, layout: DevicePtr<u64>, bins: u32, reuse: u64, offset: u32, hist: DevicePtrMut<u32>);
        /// One 256-thread block. Consume and clear keys = 272*bins counts
        /// at offset. Write keys+1 offsets, keys+1 job boundaries, and keys
        /// cursors. Each job handles up to READ_RAF_RUN rows.
        fn read_offsets(keys: u32, offset: u32, hist: DevicePtrMut<u32>, plan: DevicePtrMut<u32>);
        /// Same window, reuse mask and layout as read_count. Plan holds offsets for
        /// shift in 120,112,...,0. Count the following phase into cleared hist.
        /// Eq holds 4096 entries for finished phases and zero products, then
        /// split equality factors covering base+n (log_width < 32).
        /// Write up to n weights and 16*n bytes of metadata. Eq, weights
        /// and metadata are disjoint and 16-byte aligned.
        fn read_seed(bits: DevicePtr<u64>, flags: DevicePtr<u8>, base: u32, n: u32, layout: DevicePtr<u64>, bins: u32, reuse: u64, offset: u32, hist: DevicePtrMut<u32>, plan: DevicePtrMut<u32>, shift: u32, eq: DevicePtr<F>, log_width: u32, weights: DevicePtrMut<F>, metadata: DevicePtrMut<F>);
        /// One block of whole warps per job, with the plan, eq, shift and sorted
        /// payload from read_seed. Layout has 128 entries. Entry 1+t holds the
        /// compact index c of selected table t, and entry 64+c holds that
        /// table's suffix count (at most READ_RAF_SLOTS) in bits 0-2, its first
        /// lane in bits 3-15 and its suffix opcodes in the bytes from bit 16.
        /// Each table's suffix range lies inside lanes. Clear 2*LIMBS*272*lanes
        /// sums before the first window. At most 2^30 rows across windows.
        fn read_bins(shift: u32, canonical: u32, lanes: u32, bins: u32, plan: DevicePtr<u32>, weights: DevicePtr<F>, metadata: DevicePtr<F>, eq: DevicePtr<F>, layout: DevicePtr<u64>, sums: DevicePtrMut<u64>);
        /// Read 2*LIMBS halves per output, each summed over at most 2^32 rows.
        fn read_finish(sums: DevicePtr<u64>, n: u32, out: DevicePtrMut<F>);
        /// Grid-stride scan of n < 2^31 flags, at most 64 tables. Supply split
        /// equality weights for n rows (log_width <32).
        /// Flags hold table+1 in the low bits and RAF in the high bit.
        /// Clear 2*LIMBS sum slots per table and one additional RAF lane.
        fn read_flags(flags: DevicePtr<u8>, n: u32, eq: DevicePtr<F>, log_width: u32, tables: u32, sums: DevicePtrMut<u64>);
        /// After 17 initialized 256-entry rows, cover 16*256 border entries
        /// plus one high product for Fp128, or 8*65536 products for BN254.
        fn read_table(tables: DevicePtrMut<F>);
        /// Cover ceil(live/2) pairs with 128 threads per block, where
        /// live = ceil(previous/width).
        /// Store requires live*cols capacity. Native mode reads previous flags
        /// and previous 16-byte indices (16-byte aligned for compact), plus
        /// width weights in src if width > 2. Dense reads require width=2 and
        /// previous*cols entries in src. cols is 2, 3, 5, 9
        /// or 17. tables holds 17 rows of 256 and, for 9 columns, the products
        /// from read_table. Split eq covers all pairs at
        /// the offsets with log_width <32. Emit cols+1 partials per block,
        /// or cols without q(0) for compact (native Fp128, 9 columns,
        /// width 1, 2 or 4 with r the latest low-to-high bind).
        /// Tables, src and bound must be 16-byte aligned.
        fn read_cycle(bits: DevicePtr<u64>, flags: DevicePtr<u8>, tables: DevicePtr<F>, src: DevicePtr<F>, previous: u32, cols: u32, dense: u32, width: u32, store: u32, compact: u32, r: F, bound: DevicePtrMut<F>, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// Launch chunks whole-warp blocks per sample to reduce blocks
        /// partials to chunks sums per sample in disjoint storage.
        fn read_reduce(partials: DevicePtr<F>, blocks: u32, chunks: u32, out: DevicePtrMut<F>);
    }
}

#[repr(u32)]
#[derive(Clone, Copy)]
pub enum SelectorMode {
    Lazy,
    Materialize,
    Fused,
    Dense,
    OctetLazy,
    OctetMaterialize,
    Pairs,
}

pub const RA_MAX_RAM_FACTORS: usize = 8;
pub const RA_CORNER_TABLE: usize = 256;
pub const RA_CORNERS: usize = 16 * RA_CORNER_TABLE;

kernels! {
    pub struct VirtualKernels<F: CudaField> {
        /// Cover RA_CORNERS entries, reading 32 tables of 16 fields and writing
        /// the products of each adjacent pair, RA_CORNER_TABLE fields each, to
        /// a disjoint RA_CORNERS fields.
        fn instruction_corners(branches: DevicePtr<F>, corners: DevicePtrMut<F>);
        /// Cover len/2 pairs in whole warps. Lookup holds two limbs per live
        /// row. columns * bits = 128, bits in 1..=8, four columns per group.
        /// Lazy, fused and materialize read width*columns*2^bits branches.
        /// Dense reads 2*len*columns fields in src. No octet modes.
        /// Pairs reads instruction_corners in dst at width one and bits = 4.
        /// Dense, fused and materialize write len*columns fields in dst.
        /// Split equality at the given offsets spans every pair
        /// (log_width < 32). Five partials per block.
        fn instruction_ra(lookup: DevicePtr<u64>, live: u32, columns: u32, bits: u32, active: u32, branches: DevicePtr<F>, src: DevicePtr<F>, dst: DevicePtrMut<F>, len: u32, width: u32, mode: u32, r: F, eq: DevicePtr<F>, inner: u32, outer: u32, log_width: u32, out: DevicePtrMut<F>);
        /// Octet modes only. Same buffers and equality as instruction_ra,
        /// with 32 four-bit columns, 16-byte aligned lookup and width complete
        /// branch tables (power of two in 8..=64). Use 256-thread blocks
        /// covering eight cycles per thread. Only OctetMaterialize writes dst.
        fn instruction_tile(lookup: DevicePtr<u64>, live: u32, active: u32, branches: DevicePtr<F>, dst: DevicePtrMut<F>, len: u32, width: u32, mode: u32, eq: DevicePtr<F>, inner: u32, outer: u32, log_width: u32, out: DevicePtrMut<F>);
        /// Same table, split equality and launch contract as instruction_ra,
        /// except no pairs mode. One packed word per live row,
        /// 1..=RA_MAX_RAM_FACTORS columns, highest chunk shift below 32 and
        /// columns + 1 partials per block.
        fn ram_virtual(words: DevicePtr<u32>, live: u32, columns: u32, bits: u32, branches: DevicePtr<F>, src: DevicePtr<F>, dst: DevicePtrMut<F>, len: u32, width: u32, mode: u32, r: F, eq: DevicePtr<F>, inner: u32, outer: u32, log_width: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct OneHotKernels<F: CudaField> {
        /// Cover len entries in a buffer of at least 2*len fields.
        fn one_hot_double(branches: DevicePtrMut<F>, len: u32, r: F);
        /// One block of whole warps per output, each reading a disjoint
        /// column of blocks partials. Output and input buffers do not alias.
        fn one_hot_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct BooleanityKernels<F: CudaField> {
        /// Clear one u64 per slot.
        fn booleanity_clear(slots: u32, sums: DevicePtrMut<u64>);
        /// Cover live rows in at most eight grid-stride passes of whole warps
        /// (0 < blockDim.x * gridDim.x <= 2^31). Each row has two index limbs, a
        /// PC and a packed RAM word. High-first chunks of 1..=8 bits have
        /// shifts below 128, 32 and 32 respectively. Split equality starts
        /// with 2^log_width weights (log_width <32) and covers live rows.
        /// For buckets = (instruction + bytecode + ram) * 2^bits, sums has
        /// 2*LIMBS*buckets*stripes cleared slots, stripes a power of two.
        /// Products fit u32. All buffers are disjoint.
        fn booleanity_scatter(lookup: DevicePtr<u64>, pc: DevicePtr<u32>, mapped: DevicePtr<u32>, live: u32, instruction: u32, bytecode: u32, ram: u32, bits: u32, eq: DevicePtr<F>, log_width: u32, stripes: u32, sums: DevicePtrMut<u64>);
        /// One thread per output bucket. Input is the scatter's sums buffer.
        fn booleanity_reduce(sums: DevicePtr<u64>, buckets: u32, stripes: u32, out: DevicePtrMut<F>);
        /// Cover 32*256 entries, reading 32 tables of 16 fields and 32
        /// powers, writing 32*(256+16) disjoint fields.
        fn booleanity_squares(branches: DevicePtr<F>, gamma: DevicePtr<F>, squares: DevicePtrMut<F>);
        /// Octet modes only. Same launch and lookup contract as instruction_tile.
        /// Other columns, equality, gamma and three partials follow booleanity_cycle.
        fn booleanity_tile(lookup: DevicePtr<u64>, pc: DevicePtr<u32>, mapped: DevicePtr<u32>, live: u32, bytecode: u32, ram: u32, branches: DevicePtr<F>, dst: DevicePtrMut<F>, pairs: u32, width: u32, mode: u32, gamma: DevicePtr<F>, active: u32, need_one: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
        /// Cover pairs with whole warps. Physical columns and shifts follow
        /// booleanity_scatter. There are columns gamma powers and width
        /// branch tables of columns * 2^bits values. Lazy and materialize
        /// modes cover 2*pairs*width rows, fused twice that, all fitting u32.
        /// Dense reads 4*pairs*columns from src. Dense, fused and materialize
        /// write 2*pairs*columns to dst. Split equality covers pairs with
        /// log_width <32. No octet modes. Pairs requires 32 four-bit
        /// instruction selectors at width one and reads
        /// booleanity_squares in dst and the remaining branch tables.
        /// Emit three partials per block. No aliasing.
        fn booleanity_cycle(lookup: DevicePtr<u64>, pc: DevicePtr<u32>, mapped: DevicePtr<u32>, live: u32, instruction: u32, bytecode: u32, ram: u32, bits: u32, branches: DevicePtr<F>, src: DevicePtr<F>, dst: DevicePtrMut<F>, pairs: u32, width: u32, mode: u32, r: F, gamma: DevicePtr<F>, active: u32, need_one: u32, eq: DevicePtr<F>, log_width: u32, inner: u32, outer: u32, partials: DevicePtrMut<F>);
    }
}

kernels! {
    pub struct BytecodeKernels<F: CudaField> {
        /// Cover count*(width/2+height) fields. Each term has width low
        /// and height high factors, with width even and positive. Bind the
        /// low half, retaining the high factors in a disjoint target.
        fn bytecode_bind_factors(src: DevicePtr<F>, width: u32, height: u32, count: u32, r: F, dst: DevicePtrMut<F>);
        /// Same selectors, degree and launch as bytecode_cycle. Cover len*span
        /// original rows, of which live exist. Read terms+fused factor tables
        /// (2^log_width low and len/2^log_width high, log_width <32) and span
        /// weights. Flag 1 writes len fields (3*len if fused). For fused
        /// increments flag 2 writes len entries to dst (lazy mode only);
        /// flag 4 binds 2*len initialized entries in src (non-dense only).
        /// All rows, offsets within a term, and span fit u32. No aliases.
        fn bytecode_factored(pc: DevicePtr<u32>, live: u32, cols: u32, bits: u32, branches: DevicePtr<F>, src: DevicePtr<F>, dst: DevicePtrMut<F>, len: u32, width: u32, mode: u32, r: F, degree: u32, slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, eq: DevicePtr<F>, log_width: u32, terms: u32, fused: u32, entry: F, weights: DevicePtr<F>, span: u32, flags: u32, extra: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// Cover len/2 pairs in whole warps. Use live PC entries and the branch
        /// and dense tables from one_hot::Tables::step. Read one extra column
        /// (three for fused) of len rows, or 2*len when folding into bound.
        /// Emit degree <= BYTECODE_MAX_DEGREE partials per block unless gathering.
        fn bytecode_cycle(pc: DevicePtr<u32>, live: u32, cols: u32, bits: u32, branches: DevicePtr<F>, src: DevicePtr<F>, dst: DevicePtrMut<F>, len: u32, width: u32, mode: u32, r: F, degree: u32, fused: u32, fold: u32, gather: u32, extra: DevicePtr<F>, bound: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// Cover n u64 slots of sums.
        fn bytecode_clear(sums: DevicePtrMut<u64>, n: u32);
        /// Cover live complete rows with PC < words. Each stage has 2^log_width
        /// and height factors covering live rows. Use log_width < 32 and zeroed
        /// sums of 2*LIMBS*words*stages slots. These sizes must fit u32.
        fn bytecode_push(slots: DevicePtr<u8>, ids: DevicePtr<u32>, tails: DevicePtr<u8>, pc: DevicePtr<u32>, live: u32, words: u32, stages: u32, first: u32, end: u32, eq: DevicePtr<F>, log_width: u32, height: u32, sums: DevicePtrMut<u64>);
        /// Cover (stages+1)*words cells. Same PC and sums as bytecode_push.
        /// inputs has stages*(words+3) entries. data holds two entries per cell.
        fn bytecode_terms(pc: DevicePtr<u32>, live: u32, words: u32, stages: u32, sums: DevicePtr<u64>, inputs: DevicePtr<F>, first: u32, entry: u32, weight: F, data: DevicePtrMut<F>);
        /// Cover terms*pairs cells with whole warps. Read four fields per cell,
        /// or bind eight into four in dst. Write two partials per block.
        fn bytecode_sample(src: DevicePtr<F>, pairs: u32, terms: u32, fold: u32, r: F, dst: DevicePtrMut<F>, partials: DevicePtrMut<F>);
        /// Two blocks of whole warps reduce two columns of blocks entries each.
        fn bytecode_reduce(partials: DevicePtr<F>, blocks: u32, out: DevicePtrMut<F>);
        /// One 1D block of whole warps with at least terms threads. Read
        /// four fields per term and write terms output fields.
        fn bytecode_finish(src: DevicePtr<F>, terms: u32, r: F, out: DevicePtrMut<F>);
    }
}

pub const BYTECODE_MAX_DEGREE: usize = 10;
