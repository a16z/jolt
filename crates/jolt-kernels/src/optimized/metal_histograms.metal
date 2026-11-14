// Donor weighted-onehot preparation: bounded tensor blocks and selector tiles.
// A tile is HISTOGRAM_TILE byte columns: as many as the threadgroup's bins
// allow, since every tile is one more pass over the rows.
struct HistogramParams { uint prefix, blocks, inner, columns, first; };
template <typename F>
kernel void onehot_histogram_tile(
    device const ulong4* rows [[buffer(0)]],
    device const uint2* selectors [[buffer(1)]],
    device const F* e_in [[buffer(2)]], device const F* e_out [[buffer(3)]],
    device F* partials [[buffer(4)]], constant HistogramParams& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup metal::atomic_uint bins[HISTOGRAM_TILE * 256 * 5];
    for (uint i = tid; i < HISTOGRAM_TILE * 256 * 5; i += 256)
        metal::atomic_store_explicit(&bins[i], 0, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint base = group * p.inner;
    for (uint inner = tid; inner < p.inner && base + inner < p.prefix; inner += 256) {
        ulong4 row = rows[base + inner];
        F weight = e_in[inner];
        for (uint local = 0; local < HISTOGRAM_TILE && p.first + local < p.columns; local++) {
            uint2 selector = selectors[p.first + local];
            uint hot = booleanity_index(row, selector, 256);
            if (hot < 256 && (hot != 0 || selector.x == 3))
                address_atomic_add(bins, local * 256 + hot, weight);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < HISTOGRAM_TILE * 256; i += 256)
        partials[group * (HISTOGRAM_TILE * 256) + i] = address_atomic_reduce(bins, i, F::zero()) * e_out[group];
}

template <typename F>
kernel void onehot_histogram_finalize(
    device const F* partials [[buffer(0)]], device F* output [[buffer(1)]],
    constant HistogramParams& p [[buffer(2)]],
    uint local [[threadgroup_position_in_grid]], uint bin [[thread_index_in_threadgroup]]) {
    using Sum = jolt::SumAccumulator<F>;
    static_assert(Sum::CAPACITY >= 4096, "histogram block sum capacity");
    Sum sum = Sum::zero();
    for (uint block = 0; block < p.blocks; block++)
        sum.add(partials[block * (HISTOGRAM_TILE * 256) + local * 256 + bin]);
    output[(p.first + local) * 256 + bin] = sum.reduce();
}
