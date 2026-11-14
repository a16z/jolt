// Static sample calls avoid the looped-reduction fault in the M5 shader-validation
// reproducer; a loop with #pragma unroll still faults.
template <uint Sample, typename F>
void outer_finish_sample(thread jolt::Accumulator<F>* sums, threadgroup jolt::Accumulator<F>* scratch,
    device const F* e_out, uint block, device F* partials, uint group, ushort lane, ushort sg) {
    auto sum = jolt::threadgroup_merge(sums[Sample], scratch, lane, sg, 8, 32);
    if (sg == 0 && lane == 0) partials[ulong(group) * 3 + Sample] = e_out[block] * sum.reduce();
}

struct OuterExtra { ulong pc, ram_address, ram_read, ram_write, product_lo, product_hi; };
struct OuterParams { uint first_block, blocks, count, in_len, prefix, cycles, columns, need_one; };

// A column is a flag bit (slot 32 + bit), one unsigned word, or a wide value
// (the slots outer_is_wide names; native::ColumnWidth is the host's copy).
inline bool outer_is_wide(uint slot) { return slot <= 2 || slot == 5 || slot == 13; }

inline ulong outer_word(device const NativeCore* core, device const NativeLookup* lookup,
                        device const OuterExtra* extra, uint row, uint slot,
                        constant OuterParams& p) {
    switch (slot) {
        case 3: return extra[row].pc;
        case 4: return core[row].pc;
        case 6: return extra[row].ram_address;
        case 7: return core[row].rs1;
        case 8: return core[row].rs2;
        case 9: return core[row].rd;
        case 10: return extra[row].ram_read;
        case 11: return extra[row].ram_write;
        case 12: return lookup[row].left;
        case 14: case 15: {
            if (row + 1 >= p.cycles) return 0;
            uint next = metal::min(row + 1, p.prefix);
            return slot == 14 ? core[next].pc : extra[next].pc;
        }
        default: return core[row].lookup;
    }
}

template <typename F>
F outer_wide(device const NativeCore* core, device const NativeLookup* lookup,
             device const OuterExtra* extra, uint row, uint slot, constant InputTerms& terms) {
    switch (slot) {
        case 0: case 1: {
            F left, right; native_inputs(core[row], terms, left, right);
            return slot == 0 ? left : right;
        }
        case 2: {
            F value = F::from_u128(ulong2(extra[row].product_lo, extra[row].product_hi));
            return (core[row].flags & (1u << 25)) ? F::zero() - value : value;
        }
        case 5: return native_operand<F>(core[row], 3);
        default: return native_lookup_right<F>(lookup[row]);
    }
}

template <typename F>
F outer_column(device const NativeCore* core, device const NativeLookup* lookup,
               device const OuterExtra* extra, uint row, uint slot,
               constant OuterParams& p, constant InputTerms& terms) {
    if (slot >= 32) return F::from_u64((core[row].flags >> (slot - 32)) & 1u);
    if (outer_is_wide(slot)) return outer_wide<F>(core, lookup, extra, row, slot, terms);
    return F::from_u64(outer_word(core, lookup, extra, row, slot, p));
}

// A group owns one equality block and `width` columns of one kind (at most
// OUTER_OPENING_COLUMNS: with twenty flag sums or twelve word sums a thread
// was measured slower), so a block's rows are read once per column chunk and
// every row takes the same
// arithmetic: Kind 0 adds the weight where a flag is set, Kind 1 multiplies
// it by a word (half the word products of a field product), Kind 2 by a wide
// value. Columns come from the canonical opening descriptor.
template <typename F, typename Acc, uint Kind>
void outer_openings(
    device const NativeCore* core, device const NativeLookup* lookup,
    device const OuterExtra* extra, device const uint* columns,
    device const F* e_in, device const F* e_out, device F* partials,
    constant OuterParams& p, constant InputTerms& terms, uint width,
    uint group, uint local, ushort lane, ushort sg,
    threadgroup Acc (*scratch)[8]) {
    static_assert(Acc::CAPACITY >= 0xfffffffful, "one bounded equality block fits");
    uint chunks = (p.columns + width - 1) / width;
    uint first = (group % chunks) * width;
    uint count = metal::min(width, p.columns - first);
    uint block = p.first_block + group / chunks;
    Acc sums[OUTER_OPENING_COLUMNS];
    for (uint i = 0; i < OUTER_OPENING_COLUMNS; i++) sums[i] = Acc::zero();
    for (uint inner = local; inner < p.in_len; inner += 256) {
        uint row = block * p.in_len + inner;
        if (row >= p.count) break;
        F e = e_in[inner];
        if constexpr (Kind == 0) {
            uint flags = core[row].flags;
            for (uint i = 0; i < count; i++) {
                uint bit = (flags >> (columns[first + i] - 32)) & 1u;
                sums[i].add(F{e.limb & uint4(0u - bit)});
            }
        } else if constexpr (Kind == 1) {
            for (uint i = 0; i < count; i++)
                sums[i].fmadd_u64(e, outer_word(core, lookup, extra, row, columns[first + i], p));
        } else {
            for (uint i = 0; i < count; i++)
                sums[i].fmadd(e, outer_wide<F>(core, lookup, extra, row, columns[first + i], terms));
        }
    }
    for (uint i = 0; i < OUTER_OPENING_COLUMNS; i++) {
        Acc merged = jolt::threadgroup_merge(sums[i], scratch[i], lane, sg, 8, 32);
        if (sg == 0 && lane == 0 && i < count)
            partials[ulong(group / chunks) * p.columns + first + i] = e_out[block] * merged.reduce();
    }
}

#define OUTER_OPENINGS_KERNEL(NAME, ACC, KIND) \
template <typename F> kernel void NAME( \
    device const NativeCore* core [[buffer(0)]], \
    device const NativeLookup* lookup [[buffer(1)]], \
    device const OuterExtra* extra [[buffer(2)]], \
    device const uint* columns [[buffer(3)]], \
    device const F* e_in [[buffer(4)]], device const F* e_out [[buffer(5)]], \
    device F* partials [[buffer(6)]], constant OuterParams& p [[buffer(7)]], \
    constant InputTerms& terms [[buffer(8)]], constant uint& width [[buffer(9)]], \
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup jolt::ACC<F> scratch[OUTER_OPENING_COLUMNS][8]; \
    outer_openings<F, jolt::ACC<F>, KIND>(core, lookup, extra, columns, e_in, e_out, partials, \
        p, terms, width, group, local, lane, sg, scratch); \
}
OUTER_OPENINGS_KERNEL(spartan_outer_openings_flags, SumAccumulator, 0)
OUTER_OPENINGS_KERNEL(spartan_outer_openings_words, Accumulator, 1)
OUTER_OPENINGS_KERNEL(spartan_outer_openings_wide, Accumulator, 2)
#undef OUTER_OPENINGS_KERNEL

struct OuterFoldParams { OuterParams rows; uint first_terms, second_terms, d_bit, c_bit; };
template <typename F>
struct OuterTails { F a0, a1, b0, b1; };

template <typename F>
void outer_b_pair(device const NativeCore* core, device const NativeLookup* lookup,
                  device const OuterExtra* extra, uint row, device const uint* columns,
                  device const F* weights, constant OuterFoldParams& p,
                  constant InputTerms& terms, thread F& b0, thread F& b1) {
    uint d = (core[row].flags >> p.d_bit) & 1u;
    uint c = (core[row].flags >> p.c_bit) & 1u;
    uint constants = p.first_terms + p.second_terms;
    jolt::Accumulator<F> first = jolt::Accumulator<F>::zero();
    jolt::Accumulator<F> second = jolt::Accumulator<F>::zero();
    for (uint i = 0; i < constants; i++) {
        F value = outer_column<F>(core, lookup, extra, row, columns[i], p.rows, terms);
        if (i < p.first_terms) first.fmadd(weights[i], value);
        else second.fmadd(weights[i], value);
    }
    b0 = first.reduce() + weights[constants + d];
    b1 = second.reduce() + weights[constants + 2 + d + 2 * c];
}

template <typename F>
kernel void spartan_outer_prepare(
    device const NativeCore* core [[buffer(0)]], device const NativeLookup* lookup [[buffer(1)]],
    device const OuterExtra* extra [[buffer(2)]], device const uint* columns [[buffer(3)]],
    device const F* weights [[buffer(4)]], device const ushort* categories [[buffer(5)]],
    device const F* guards [[buffer(6)]], device const F* e_in [[buffer(7)]],
    device const F* e_out [[buffer(8)]], device F* values [[buffer(9)]],
    device F* partials [[buffer(10)]], constant OuterFoldParams& p [[buffer(11)]],
    constant InputTerms& terms [[buffer(12)]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    threadgroup Acc scratch[3][8];
    Acc sums[3] = {Acc::zero(), Acc::zero(), Acc::zero()};
    uint block = p.rows.first_block + group;
    for (uint inner = local; inner < p.rows.in_len; inner += 256) {
        uint row = block * p.rows.in_len + inner;
        if (row >= p.rows.count) break;
        F b0, b1;
        outer_b_pair(core, lookup, extra, row, columns, weights, p, terms, b0, b1);
        values[ulong(row) * 2] = b0; values[ulong(row) * 2 + 1] = b1;
        F a0 = guards[uint(categories[row]) * 2];
        F a1 = guards[uint(categories[row]) * 2 + 1];
        F e = e_in[inner];
        sums[0].fmadd(e * a0, b0);
        sums[1].fmadd(e * (a1 - a0), b1 - b0);
        if (p.rows.need_one) sums[2].fmadd(e * a1, b1);
    }
    outer_finish_sample<0>(sums, scratch[0], e_out, block, partials, group, lane, sg);
    outer_finish_sample<1>(sums, scratch[1], e_out, block, partials, group, lane, sg);
    outer_finish_sample<2>(sums, scratch[2], e_out, block, partials, group, lane, sg);
}

template <typename F>
void outer_bound_pair(device const F* values, device const ushort* categories,
                      device const F* guards, uint row, uint prefix,
                      constant OuterTails<F>& tails, F challenge, thread F& a, thread F& b) {
    F a0 = tails.a0, a1 = tails.a1, b0 = tails.b0, b1 = tails.b1;
    if (row < prefix) {
        uint category = categories[row];
        a0 = guards[category * 2]; a1 = guards[category * 2 + 1];
        b0 = values[ulong(row) * 2]; b1 = values[ulong(row) * 2 + 1];
    }
    a = a0 + challenge * (a1 - a0);
    b = b0 + challenge * (b1 - b0);
}

template <typename F>
kernel void spartan_outer_collapse(
    device const F* values [[buffer(0)]], device const ushort* categories [[buffer(1)]],
    device const F* guards [[buffer(2)]], device const F* e_in [[buffer(3)]],
    device const F* e_out [[buffer(4)]], device F* output [[buffer(5)]],
    device F* partials [[buffer(6)]], constant OuterParams& p [[buffer(7)]],
    constant OuterTails<F>& tails [[buffer(8)]], constant F& challenge [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    threadgroup Acc scratch[3][8];
    Acc sums[3] = {Acc::zero(), Acc::zero(), Acc::zero()};
    uint block = p.first_block + group;
    for (uint inner = local; inner < p.in_len; inner += 256) {
        uint pair = block * p.in_len + inner;
        if (pair >= (p.prefix + 1) / 2) break;
        F a0, b0, a1, b1;
        outer_bound_pair(values, categories, guards, 2 * pair, p.prefix, tails, challenge, a0, b0);
        outer_bound_pair(values, categories, guards, 2 * pair + 1, p.prefix, tails, challenge, a1, b1);
        output[ulong(pair) * 4] = a0; output[ulong(pair) * 4 + 1] = b0;
        if (2 * pair + 1 < p.prefix) {
            output[ulong(pair) * 4 + 2] = a1; output[ulong(pair) * 4 + 3] = b1;
        }
        F e = e_in[inner];
        sums[0].fmadd(e * a0, b0);
        sums[1].fmadd(e * (a1 - a0), b1 - b0);
        if (p.need_one) sums[2].fmadd(e * a1, b1);
    }
    outer_finish_sample<0>(sums, scratch[0], e_out, block, partials, group, lane, sg);
    outer_finish_sample<1>(sums, scratch[1], e_out, block, partials, group, lane, sg);
    outer_finish_sample<2>(sums, scratch[2], e_out, block, partials, group, lane, sg);
}

struct OuterGroup { uint first, len; };
struct OuterUniskipParams {
    OuterFoldParams fold;
    uint first_group, unique_columns, nodes, weight_stride;
};
template <typename F> struct OuterStreamWeights { F zero, one; };

template <typename F>
kernel void spartan_outer_uniskip(
    device const NativeCore* core [[buffer(0)]], device const NativeLookup* lookup [[buffer(1)]],
    device const OuterExtra* extra [[buffer(2)]], device const ushort* categories [[buffer(3)]],
    device const uint* indices [[buffer(4)]], device const OuterGroup* groups [[buffer(5)]],
    device const uint* columns [[buffer(6)]], device const uint* term_map [[buffer(7)]],
    device const F* weights [[buffer(8)]], device const int* guards [[buffer(9)]],
    device const F* e_in [[buffer(10)]], device const F* e_out [[buffer(11)]],
    device F* partials [[buffer(12)]], constant OuterUniskipParams& p [[buffer(13)]],
    constant InputTerms& terms [[buffer(14)]], constant OuterStreamWeights<F>& stream [[buffer(15)]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 256, "one category group has at most256 rows");
    // Eight SIMD groups own disjoint columns. Publish the common row data
    // once, then publish all weighted columns together for the node consumers.
    threadgroup F cycle_weights[256];
    threadgroup uint row_indices[256];
    threadgroup uint constant_indices[256];
    threadgroup F weighted[21]; // seventeen native scalars plus four d/c masses
    OuterGroup source = groups[p.first_group + group];
    uint category = categories[indices[source.first]];
    uint row = 0, constant_index = 0;
    F e = F::zero();
    if (local < source.len) {
        row = indices[source.first + local];
        e = e_in[row % p.fold.rows.in_len] * e_out[row / p.fold.rows.in_len];
        uint flags = core[row].flags;
        constant_index = ((flags >> p.fold.d_bit) & 1u) + 2 * ((flags >> p.fold.c_bit) & 1u);
    }
    cycle_weights[local] = e;
    row_indices[local] = row;
    constant_indices[local] = constant_index;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint column = sg; column < p.unique_columns + 4; column += 8) {
        Acc sum = Acc::zero();
        for (uint offset = lane; offset < source.len; offset += 32) {
            F weight = cycle_weights[offset];
            if (column < p.unique_columns) {
                F value = outer_column<F>(core, lookup, extra, row_indices[offset], columns[column], p.fold.rows, terms);
                sum.fmadd(weight, value);
            } else if (column - p.unique_columns == constant_indices[offset]) {
                sum.add(weight);
            }
        }
        // All32 lanes participate, even when the category group has fewer rows.
        // Each lane adds at most8 terms; the merged bound remains256 terms.
        Acc merged = jolt::simd_merge(sum, 32);
        if (lane == 0) weighted[column] = merged.reduce();
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (local < p.nodes) {
        uint constants = p.fold.first_terms + p.fold.second_terms;
        device const F* node_weights = weights + ulong(local) * p.weight_stride;
        Acc first = Acc::zero(), second = Acc::zero();
        for (uint term = 0; term < constants; term++) {
            if (term < p.fold.first_terms) first.fmadd(node_weights[term], weighted[term_map[term]]);
            else second.fmadd(node_weights[term], weighted[term_map[term]]);
        }
        uint mass = p.unique_columns;
        first.fmadd(node_weights[constants], weighted[mass] + weighted[mass + 2]);
        first.fmadd(node_weights[constants + 1], weighted[mass + 1] + weighted[mass + 3]);
        for (uint mask = 0; mask < 4; mask++) second.fmadd(node_weights[constants + 2 + mask], weighted[mass + mask]);
        uint guard = (category * p.nodes + local) * 2;
        F value = mul_i64(stream.zero * first.reduce(), long(guards[guard]))
                + mul_i64(stream.one * second.reduce(), long(guards[guard + 1]));
        partials[ulong(group) * p.nodes + local] = value;
    }
}

struct OuterReduceParams { uint rows, nodes, rows_per_group, reserved; };
template <typename F>
kernel void spartan_outer_reduce(
    device const F* partials [[buffer(0)]], device F* reduced [[buffer(1)]],
    constant OuterReduceParams& p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= OUTER_REDUCE_ROWS, "one bounded partial tile fits");
    threadgroup Acc scratch[8];
    uint node = group % p.nodes;
    uint first = (group / p.nodes) * p.rows_per_group;
    Acc sum = Acc::zero();
    for (uint offset = local; offset < p.rows_per_group; offset += 256) {
        uint row = first + offset;
        if (row < p.rows) sum.add(partials[ulong(row) * p.nodes + node]);
    }
    Acc merged = jolt::threadgroup_merge(sum, scratch, lane, sg, 8, 32);
    if (local == 0) reduced[group] = merged.reduce();
}
