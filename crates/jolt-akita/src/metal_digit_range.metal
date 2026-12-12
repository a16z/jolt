struct DigitRangeShape { uint pairs, pair_tile, first_bits, input_len, output_len; };
struct RangeHistShape { uint pairs, pair_tile, first_bits, live_octets; };
struct RangeReduceShape { uint groups, linear_groups; };

constant uint RANGE_THREADS = 128u;
constant uint RANGE_HIST_SHARDS = 4u;
constant uint RANGE_HIST_CLASSES = 65536u;
constant uint RANGE_HIST_WORDS = 8u;
constant uint RANGE_HIST_SHARD_STRIDE = RANGE_HIST_CLASSES * 2u * RANGE_HIST_WORDS;
constant uint RANGE_QUAD_THREADS = 256u;
constant uint RANGE_CLASS_GROUPS = 128u;
constant uint RANGE_CLASSES_PER_GROUP = RANGE_HIST_CLASSES / RANGE_CLASS_GROUPS;

SOLINAS_INLINE ushort range_octet_class(
    device const uchar *packed, device const uchar *quad_classes, uint index)
{
    uint start = 3u * index;
    uint word = uint(packed[start]) | (uint(packed[start + 1u]) << 8)
                                   | (uint(packed[start + 2u]) << 16);
    if (word == 0u) {
        return 0u;
    }
    return ushort(quad_classes[word & 4095u]) | (ushort(quad_classes[word >> 12]) << 8);
}

SOLINAS_INLINE SolinasFp128 range_small(uint value) {
    return SolinasFp128{uint4(value, 0u, 0u, 0u)};
}

SOLINAS_INLINE void range_taylor_terms(
    thread SolinasFp128 (&sums)[4], SolinasFp128 left, SolinasFp128 right, SolinasFp128 weight)
{
    SolinasFp128 delta = solinas_sub(right, left);
    if (!any(delta.limb != uint4(0))) {
        return;
    }
    SolinasFp128 b = solinas_sub(left, range_small(5));
    SolinasFp128 b2 = solinas_mul_wide(b, b);
    SolinasFp128 d1 = solinas_mul_wide(weight, delta);
    SolinasFp128 d2 = solinas_mul_wide(d1, delta);
    SolinasFp128 d3 = solinas_mul_wide(d2, delta);
    SolinasFp128 lead = solinas_sub(solinas_mul_wide(solinas_sub(b2, range_small(21)), b),
                                   range_small(16));
    sums[0] = solinas_add(sums[0], solinas_mul_wide(lead, d1));
    sums[1] = solinas_add(sums[1], solinas_mul_wide(solinas_sub(b2, range_small(7)), d2));
    sums[2] = solinas_add(sums[2], solinas_mul_wide(b, d3));
    sums[3] = solinas_add(sums[3], solinas_mul_wide(delta, d3));
}

template <uint Simds>
SOLINAS_INLINE void range_reduce4_to_out(
    thread const SolinasFp128 (&sums)[4], threadgroup SolinasFp128 *scratch,
    uint local, uint lane, uint simd_id, bool scale_high, SolinasFp128 high,
    device SolinasFp128 *out, uint out_base)
{
    #pragma unroll
    for (uint term = 0u; term < 4u; ++term) {
        SolinasFp128 s = akita_simd_sum(sums[term]);
        if (lane == 0u) {
            scratch[term * Simds + simd_id] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < 4u) {
        SolinasFp128 total = solinas_zero();
        #pragma unroll
        for (uint s = 0u; s < Simds; ++s) {
            total = solinas_add(total, scratch[local * Simds + s]);
        }
        out[out_base + local] = scale_high ? solinas_mul_wide(total, high) : total;
    }
}

SOLINAS_INLINE SolinasFp128 range_bind_octets(
    device const uchar *packed, device const uchar *quad_classes,
    device const SolinasFp128 *terms, uint entry, uint len, SolinasFp128 r)
{
    uint i = 2u * entry;
    SolinasFp128 left = i < len ? terms[3u * uint(range_octet_class(packed, quad_classes, i))] : solinas_zero();
    SolinasFp128 right = i + 1u < len ? terms[3u * uint(range_octet_class(packed, quad_classes, i + 1u))] : solinas_zero();
    return akita_fold(left, right, r);
}

SOLINAS_INLINE SolinasFp128 range_bind_dense(
    device const SolinasFp128 *input, uint entry, uint len, SolinasFp128 r)
{
    uint i = 2u * entry;
    SolinasFp128 left = i < len ? input[i] : solinas_zero();
    SolinasFp128 right = i + 1u < len ? input[i + 1u] : solinas_zero();
    return akita_fold(left, right, r);
}

SOLINAS_INLINE void range_write_and_taylor(
    uint pair, uint mask, uint first_bits, bool single_high, uint output_len,
    SolinasFp128 left, SolinasFp128 right,
    device const SolinasFp128 *first, device const SolinasFp128 *second,
    device SolinasFp128 *output, thread SolinasFp128 (&sums)[4])
{
    uint i = 2u * pair;
    output[i] = left;
    if (i + 1u < output_len) {
        output[i + 1u] = right;
    }
    SolinasFp128 w = single_high
        ? first[pair & mask]
        : solinas_mul_wide(first[pair & mask], second[pair >> first_bits]);
    range_taylor_terms(sums, left, right, w);
}

kernel void akita_range_octets(
    device const uchar *packed [[buffer(0)]],
    device const SolinasFp128 *terms [[buffer(1)]],
    device const SolinasFp128 *first [[buffer(2)]],
    device const SolinasFp128 *second [[buffer(3)]],
    device SolinasFp128 *partials [[buffer(4)]],
    constant DigitRangeShape &shape [[buffer(5)]],
    device const uchar *quad_classes [[buffer(6)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[16];
    SolinasFp128 sums[4] = {solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()};
    uint begin = group * shape.pair_tile, end = min(begin + shape.pair_tile, shape.pairs);
    uint mask = (1u << shape.first_bits) - 1u;
    bool single_high = shape.pair_tile <= (1u << shape.first_bits);
    for (uint pair = begin + local; pair < end; pair += RANGE_THREADS) {
        uint a = 2u * pair;
        ushort left = range_octet_class(packed, quad_classes, a);
        ushort right = a + 1u < shape.input_len ? range_octet_class(packed, quad_classes, a + 1u) : 0u;
        if (left != right) {
            uint left_term = 3u * left;
            SolinasFp128 delta = solinas_sub(terms[3u * right], terms[left_term]);
            SolinasFp128 shifted = terms[left_term + 1u], second_power = terms[left_term + 2u];
            SolinasFp128 d2 = solinas_mul_wide(delta, delta);
            SolinasFp128 w = single_high
                ? first[pair & mask]
                : solinas_mul_wide(first[pair & mask], second[pair >> shape.first_bits]);
            SolinasFp128 wd2 = solinas_mul_wide(w, d2);
            sums[1] = solinas_add(sums[1], solinas_mul_wide(second_power, wd2));
            sums[2] = solinas_add(sums[2], solinas_mul_wide(solinas_mul_wide(shifted, delta), wd2));
            sums[3] = solinas_add(sums[3], solinas_mul_wide(d2, wd2));
        }
    }
    SolinasFp128 high = single_high ? second[begin >> shape.first_bits] : range_small(1);
    range_reduce4_to_out<4u>(sums, scratch, local, lane, simd_id, single_high, high, partials, 4u * group);
}

kernel void akita_range_materialize(
    device const uchar *packed [[buffer(0)]],
    device const SolinasFp128 *terms [[buffer(1)]],
    device const SolinasFp128 *first [[buffer(2)]],
    device const SolinasFp128 *second [[buffer(3)]],
    device SolinasFp128 *partials [[buffer(4)]],
    constant DigitRangeShape &shape [[buffer(5)]],
    device const uchar *quad_classes [[buffer(6)]],
    device SolinasFp128 *output [[buffer(7)]],
    constant SolinasFp128 &r [[buffer(8)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[16];
    SolinasFp128 sums[4] = {solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()};
    uint begin = group * shape.pair_tile, end = min(begin + shape.pair_tile, shape.pairs);
    uint mask = (1u << shape.first_bits) - 1u;
    bool single_high = shape.pair_tile <= (1u << shape.first_bits);
    for (uint pair = begin + local; pair < end; pair += RANGE_THREADS) {
        SolinasFp128 left = range_bind_octets(packed, quad_classes, terms, 2u * pair, shape.input_len, r);
        SolinasFp128 right = range_bind_octets(packed, quad_classes, terms, 2u * pair + 1u, shape.input_len, r);
        range_write_and_taylor(pair, mask, shape.first_bits, single_high, shape.output_len,
                               left, right, first, second, output, sums);
    }
    SolinasFp128 high = single_high ? second[begin >> shape.first_bits] : range_small(1);
    range_reduce4_to_out<4u>(sums, scratch, local, lane, simd_id, single_high, high, partials, 4u * group);
}

kernel void akita_range_fold(
    device const SolinasFp128 *input [[buffer(0)]],
    device const SolinasFp128 *first [[buffer(1)]],
    device const SolinasFp128 *second [[buffer(2)]],
    device SolinasFp128 *partials [[buffer(3)]],
    constant DigitRangeShape &shape [[buffer(4)]],
    device SolinasFp128 *output [[buffer(5)]],
    constant SolinasFp128 &r [[buffer(6)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[16];
    SolinasFp128 sums[4] = {solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()};
    uint begin = group * shape.pair_tile, end = min(begin + shape.pair_tile, shape.pairs);
    uint mask = (1u << shape.first_bits) - 1u;
    bool single_high = shape.pair_tile <= (1u << shape.first_bits);
    for (uint pair = begin + local; pair < end; pair += RANGE_THREADS) {
        SolinasFp128 left = range_bind_dense(input, 2u * pair, shape.input_len, r);
        SolinasFp128 right = range_bind_dense(input, 2u * pair + 1u, shape.input_len, r);
        range_write_and_taylor(pair, mask, shape.first_bits, single_high, shape.output_len,
                               left, right, first, second, output, sums);
    }
    SolinasFp128 high = single_high ? second[begin >> shape.first_bits] : range_small(1);
    range_reduce4_to_out<4u>(sums, scratch, local, lane, simd_id, single_high, high, partials, 4u * group);
}

SOLINAS_INLINE SolinasSum160 range_sum160_from_fp(SolinasFp128 value) {
    SolinasSum160 acc;
    acc.limb[0] = value.limb.x; acc.limb[1] = value.limb.y;
    acc.limb[2] = value.limb.z; acc.limb[3] = value.limb.w;
    acc.limb[4] = 0u;
    return acc;
}

SOLINAS_INLINE void range_atomic_add_slot8(
    device atomic_uint *sums, uint base, SolinasSum160 value)
{
    // Four independent low-limb atomics break the serial carry chain; each 32-byte slot
    // stores `[lo0..3, hi0..3]` on one cache line.
    uint c[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint v = value.limb[k];
        uint p = v != 0u ? atomic_fetch_add_explicit(&sums[base + k], v, memory_order_relaxed) : 0u;
        c[k] = (v != 0u && p > 0xffffffffu - v) ? 1u : 0u;
    }
    c[3] += value.limb[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        if (c[k] != 0u) {
            atomic_fetch_add_explicit(&sums[base + 4u + k], c[k], memory_order_relaxed);
        }
    }
}

SOLINAS_INLINE SolinasFp128 range_reduce_and_clear_slot(device uint *shards, uint slot_base) {
    ulong l[4] = {0ul, 0ul, 0ul, 0ul}, h[4] = {0ul, 0ul, 0ul, 0ul};
    #pragma unroll
    for (uint sh = 0u; sh < RANGE_HIST_SHARDS; ++sh) {
        uint idx = sh * RANGE_HIST_SHARD_STRIDE + slot_base;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            l[k] += (ulong)shards[idx + k];
            shards[idx + k] = 0u;
            h[k] += (ulong)shards[idx + 4u + k];
            shards[idx + 4u + k] = 0u;
        }
    }
    SolinasSum160 acc;
    acc.limb[0] = (uint)l[0];
    ulong s1 = l[1] + h[0] + (l[0] >> 32); acc.limb[1] = (uint)s1;
    ulong s2 = l[2] + h[1] + (s1 >> 32);   acc.limb[2] = (uint)s2;
    ulong s3 = l[3] + h[2] + (s2 >> 32);   acc.limb[3] = (uint)s3;
    acc.limb[4] = (uint)(h[3] + (s3 >> 32));
    return solinas_reduce_sum160(acc);
}

SOLINAS_INLINE void range_hist_accum_lane(
    ushort cls, SolinasFp128 weight, device atomic_uint *shards,
    uint shard_base, uint parity, thread ushort &cached_cls, thread SolinasSum160 &cached)
{
    if (cls == 0u) {
        return;
    }
    if (cls == cached_cls) {
        solinas_sum160_add(cached, weight);
    } else {
        if (cached_cls != 0u) {
            range_atomic_add_slot8(
                shards, shard_base + (uint(cached_cls) * 2u + parity) * RANGE_HIST_WORDS, cached);
        }
        cached_cls = cls;
        cached = range_sum160_from_fp(weight);
    }
}

kernel void akita_range_histogram_accum(
    device const uchar *packed [[buffer(0)]],
    device const uchar *quad_classes [[buffer(1)]],
    device const SolinasFp128 *first [[buffer(2)]],
    device const SolinasFp128 *second [[buffer(3)]],
    device atomic_uint *shards [[buffer(4)]],
    constant RangeHistShape &shape [[buffer(5)]],
    uint local [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint begin = group * shape.pair_tile, end = min(begin + shape.pair_tile, shape.pairs);
    uint mask = (1u << shape.first_bits) - 1u;
    SolinasFp128 high = second[begin >> shape.first_bits];
    uint shard_base = (group & (RANGE_HIST_SHARDS - 1u)) * RANGE_HIST_SHARD_STRIDE;

    ushort ce_cls = 0u, co_cls = 0u;
    SolinasSum160 ce = solinas_sum160_zero(), co = solinas_sum160_zero();
    for (uint pair = begin + local; pair < end; pair += RANGE_THREADS) {
        uint a = 2u * pair;
        ushort even = range_octet_class(packed, quad_classes, a);
        ushort odd = a + 1u < shape.live_octets ? range_octet_class(packed, quad_classes, a + 1u) : 0u;
        if ((even | odd) == 0u) {
            continue;
        }
        SolinasFp128 weight = solinas_mul_wide(first[pair & mask], high);
        range_hist_accum_lane(even, weight, shards, shard_base, 0u, ce_cls, ce);
        range_hist_accum_lane(odd, weight, shards, shard_base, 1u, co_cls, co);
    }
    if (ce_cls != 0u) {
        range_atomic_add_slot8(shards, shard_base + (uint(ce_cls) * 2u) * RANGE_HIST_WORDS, ce);
    }
    if (co_cls != 0u) {
        range_atomic_add_slot8(shards, shard_base + (uint(co_cls) * 2u + 1u) * RANGE_HIST_WORDS, co);
    }
}

kernel void akita_range_histogram_reduce(
    device uint *shards [[buffer(0)]],
    device SolinasFp128 *pair_weights [[buffer(1)]],
    device SolinasFp128 *class_weights [[buffer(2)]],
    constant SolinasFp128 &tau3 [[buffer(3)]],
    uint cls [[thread_position_in_grid]])
{
    if (cls >= RANGE_HIST_CLASSES) {
        return;
    }
    SolinasFp128 even_fp = range_reduce_and_clear_slot(shards, (cls * 2u) * RANGE_HIST_WORDS);
    SolinasFp128 odd_fp = range_reduce_and_clear_slot(shards, (cls * 2u + 1u) * RANGE_HIST_WORDS);
    if (cls == 0u) {
        even_fp = solinas_zero();
        odd_fp = solinas_zero();
    }
    pair_weights[2u * cls] = even_fp;
    pair_weights[2u * cls + 1u] = odd_fp;
    class_weights[cls] = akita_fold(even_fp, odd_fp, tau3);
}

SOLINAS_INLINE SolinasFp128 range_sum8(threadgroup const SolinasFp128 *scratch, uint base) {
    SolinasFp128 total = solinas_zero();
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        total = solinas_add(total, scratch[base + s]);
    }
    return total;
}

kernel void akita_range_quad_weights(
    device const SolinasFp128 *class_weights [[buffer(0)]],
    device SolinasFp128 *quad_weights [[buffer(1)]],
    constant SolinasFp128 &tau2 [[buffer(2)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint quad [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[16];
    SolinasFp128 high = akita_simd_sum(class_weights[quad * 256u + local]);
    SolinasFp128 low = akita_simd_sum(class_weights[local * 256u + quad]);
    if (lane == 0u) {
        scratch[simd_id] = high;
        scratch[8u + simd_id] = low;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local == 0u) {
        quad_weights[quad] = akita_fold(range_sum8(scratch, 8u), range_sum8(scratch, 0u), tau2);
    }
}

kernel void akita_range_reduce_partials(
    device const SolinasFp128 *partials [[buffer(0)]],
    device const SolinasFp128 *linear_partials [[buffer(1)]],
    device SolinasFp128 *totals [[buffer(2)]],
    constant RangeReduceShape &shape [[buffer(3)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 scratch[32];
    SolinasFp128 sums[4] = {solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()};
    for (uint g = local; g < shape.groups; g += RANGE_QUAD_THREADS) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            sums[k] = solinas_add(sums[k], partials[4u * g + k]);
        }
    }
    for (uint lg = local; lg < shape.linear_groups; lg += RANGE_QUAD_THREADS) {
        sums[0] = solinas_add(sums[0], linear_partials[lg]);
    }
    range_reduce4_to_out<8u>(sums, scratch, local, lane, simd_id, false, solinas_zero(), totals, 0u);
}

kernel void akita_range_round2(
    device const SolinasFp128 *class_weights [[buffer(0)]],
    device const SolinasFp128 *quad_values [[buffer(1)]],
    device SolinasFp128 *partials [[buffer(2)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[32];
    SolinasFp128 sums[4] = {solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()};
    uint begin = group * RANGE_CLASSES_PER_GROUP;
    for (uint cls = begin + local; cls < begin + RANGE_CLASSES_PER_GROUP; cls += RANGE_QUAD_THREADS) {
        SolinasFp128 weight = class_weights[cls];
        if (any(weight.limb != uint4(0))) {
            range_taylor_terms(sums, quad_values[cls & 255u], quad_values[cls >> 8u], weight);
        }
    }
    range_reduce4_to_out<8u>(sums, scratch, local, lane, simd_id, false, solinas_zero(), partials, 4u * group);
}

kernel void akita_range_build_terms_and_linear(
    device const SolinasFp128 *pair_weights [[buffer(0)]],
    device const SolinasFp128 *quad_values [[buffer(1)]],
    device SolinasFp128 *terms [[buffer(2)]],
    device SolinasFp128 *linear_partials [[buffer(3)]],
    constant SolinasFp128 &r2 [[buffer(4)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[8];
    SolinasFp128 linear_sum = solinas_zero();
    uint begin = group * RANGE_CLASSES_PER_GROUP;
    for (uint cls = begin + local; cls < begin + RANGE_CLASSES_PER_GROUP; cls += RANGE_QUAD_THREADS) {
        SolinasFp128 value = akita_fold(quad_values[cls & 255u], quad_values[cls >> 8u], r2);
        SolinasFp128 shifted = solinas_sub(value, range_small(5));
        terms[3u * cls + 0u] = value;
        terms[3u * cls + 1u] = shifted;
        terms[3u * cls + 2u] = solinas_sub(solinas_mul_wide(shifted, shifted), range_small(7));

        SolinasFp128 diff = solinas_sub(pair_weights[2u * cls + 1u], pair_weights[2u * cls]);
        if (any(diff.limb != uint4(0))) {
            SolinasFp128 q = solinas_mul_wide(value, solinas_sub(value, range_small(2)));
            q = solinas_mul_wide(q, solinas_sub(value, range_small(6)));
            q = solinas_mul_wide(q, solinas_sub(value, range_small(12)));
            linear_sum = solinas_add(linear_sum, solinas_mul_wide(q, diff));
        }
    }
    SolinasFp128 simd_total = akita_simd_sum(linear_sum);
    if (lane == 0u) {
        scratch[simd_id] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local == 0u) {
        linear_partials[group] = range_sum8(scratch, 0u);
    }
}
