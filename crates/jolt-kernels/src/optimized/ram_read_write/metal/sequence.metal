// Forward port of Markos' bounded/hot address and cycle-tile sequence.
// Field arithmetic and reductions belong to the current jolt field headers.
// Unlike the donor initial-source shortcut, all H/RA values are explicit: an
// independent increment without an access has H=0 and must remain in the union.

#define RAM_READ_WRITE_HOT_CHUNK_SIZE 4096u
#define RAM_READ_WRITE_SIMD_WIDTH 32u
#define RAM_READ_WRITE_HOT_THREADS 256u
#define RAM_READ_WRITE_CYCLE_THREADS 256u
#define RAM_READ_WRITE_CYCLE_SIMDGROUPS \
    (RAM_READ_WRITE_CYCLE_THREADS / RAM_READ_WRITE_SIMD_WIDTH)
#define RAM_READ_WRITE_BOUNDED_SIMDGROUPS \
    (RAM_READ_WRITE_HOT_THREADS / RAM_READ_WRITE_SIMD_WIDTH)
#define RAM_READ_WRITE_HOT_SIMDGROUPS \
    (RAM_READ_WRITE_HOT_THREADS / RAM_READ_WRITE_SIMD_WIDTH)

struct RamReadWriteSegment {
    uint offset;
    uint length;
    uint capacity;
    uint aux_offset;
};

struct RamReadWritePhaseParams {
    uint work_items;
    uint output_stride;
    uint e_in_length;
    uint bind;
    uint emit_message;
    uint hot_source_aux;
    uint hot_threshold;
    uint reserved;
};

struct RamReadWriteHotChunk {
    uint hot_index;
    uint local_offset;
};

struct RamReadWriteHotSegment {
    uint segment_index;
    uint first_chunk;
    uint chunk_count;
    uint aux_offset;
};

template <typename F>
struct RamReadWriteMessageTerm {
    F q_zero;
    F q_infinity;
};

struct RamReadWriteReductionParams {
    uint input_count;
    uint output_count;
    uint columns;
    uint reserved;
};

template <typename F>
inline F ram_read_write_simd_sum(F value) {
    auto sum = jolt::SumAccumulator<F>::zero();
    sum.add(value);
    return jolt::simd_merge(sum, 32).reduce();
}

template <typename F>
inline F ram_read_write_bind(
    F low,
    F high,
    F challenge)
{
    return (low + (challenge * (high - low)));
}

template <typename F>
inline F ram_read_write_head(
    uint parent,
    device const F* e_in,
    device const F* e_out,
    uint e_in_length)
{
    uint in_bits = metal::ctz(e_in_length);
    return (e_out[parent >> in_bits] * e_in[parent & (e_in_length - 1u)]);
}

template <typename F>
inline RamReadWriteMessageTerm<F> ram_read_write_address_message_term(
    uint index,
    uint segment_begin,
    uint segment_end,
    device const uint* blocks,
    device const ulong* previous,
    device const ulong* next,
    device const F* values,
    device const F* ra,
    device const F* e_in,
    device const F* e_out,
    uint e_in_length)
{
    RamReadWriteMessageTerm<F> result = {
        F::zero(),
        F::zero(),
    };
    uint first_block = blocks[index];
    uint parent = first_block >> 1;
    bool leader = index == segment_begin
        || (blocks[index - 1u] >> 1) != parent;
    if (!leader) {
        return result;
    }
    F first_value;
    F first_ra;
    {
        first_value = values[index];
        first_ra = ra[index];
    }
    bool paired = index + 1u < segment_end
        && (blocks[index + 1u] >> 1) == parent;
    F local_zero;
    F local_infinity;
    if (paired) {
        F second_value;
        F second_ra;
        {
            second_value = values[index + 1u];
            second_ra = ra[index + 1u];
        }
        F value_slope = (second_value - first_value);
        F ra_slope = (second_ra - first_ra);
        local_zero = (first_ra * first_value);
        local_infinity = (ra_slope * value_slope);
    } else if ((first_block & 1u) == 0u) {
        F value_slope = (F::from_u64(next[index]) - first_value);
        local_zero = (first_ra * first_value);
        local_infinity = ((F::zero() - first_ra) * value_slope);
    } else {
        F value_slope = (first_value - F::from_u64(previous[index]));
        local_zero = F::zero();
        local_infinity = (first_ra * value_slope);
    }
    F head = ram_read_write_head(
        parent, e_in, e_out, e_in_length);
    result.q_zero = (head * local_zero);
    result.q_infinity = (head * local_infinity);
    return result;
}

template <typename F>
kernel void ram_read_write_address(
    device RamReadWriteSegment* segments [[buffer(0)]],
    device uint* blocks [[buffer(1)]],
    device ulong* previous [[buffer(2)]],
    device ulong* next [[buffer(3)]],
    device F* values [[buffer(4)]],
    device F* ra [[buffer(5)]],
    device const F* e_in [[buffer(6)]],
    device const F* e_out [[buffer(7)]],
    device F* partials [[buffer(8)]],
    constant F& challenge [[buffer(9)]],
    constant RamReadWritePhaseParams& params [[buffer(10)]],
    uint segment_index [[thread_position_in_grid]])
{
    if (segment_index >= params.work_items) {
        return;
    }
    RamReadWriteSegment segment = segments[segment_index];
    if (segment.capacity > params.hot_threshold) {
        return;
    }
    uint begin = segment.offset;
    uint end = begin + segment.length;

    if (params.bind != 0u) {
        uint read = begin;
        uint write = begin;
        while (read < end) {
            uint first_block = blocks[read];
            uint parent = first_block >> 1;
            ulong first_previous = previous[read];
            ulong first_next = next[read];
            F first_value;
            F first_ra;
            {
                first_value = values[read];
                first_ra = ra[read];
            }
            bool paired = read + 1u < end && (blocks[read + 1u] >> 1) == parent;

            ulong output_previous;
            ulong output_next;
            F output_value;
            F output_ra;
            if (paired) {
                ulong second_next = next[read + 1u];
                F second_value;
                F second_ra;
                {
                    second_value = values[read + 1u];
                    second_ra = ra[read + 1u];
                }
                output_previous = first_previous;
                output_next = second_next;
                output_value = ram_read_write_bind(
                    first_value, second_value, challenge);
                output_ra = ram_read_write_bind(first_ra, second_ra, challenge);
                read += 2u;
            } else if ((first_block & 1u) == 0u) {
                output_previous = first_previous;
                output_next = first_next;
                output_value = ram_read_write_bind(
                    first_value,
                    F::from_u64(first_next),
                    challenge);
                output_ra = ((F::zero() - challenge) * first_ra);
                output_ra = (first_ra + output_ra);
                read += 1u;
            } else {
                output_previous = first_previous;
                output_next = first_next;
                output_value = ram_read_write_bind(
                    F::from_u64(first_previous),
                    first_value,
                    challenge);
                output_ra = (challenge * first_ra);
                read += 1u;
            }

            blocks[write] = parent;
            previous[write] = output_previous;
            next[write] = output_next;
            values[write] = output_value;
            ra[write] = output_ra;
            write += 1u;
        }
        segment.length = write - begin;
        segments[segment_index] = segment;
        end = write;
    }

    if (params.emit_message == 0u) {
        return;
    }
    F q_zero = F::zero();
    F q_infinity = F::zero();
    uint read = begin;
    while (read < end) {
        uint first_block = blocks[read];
        uint parent = first_block >> 1;
        F first_value;
        F first_ra;
        {
            first_value = values[read];
            first_ra = ra[read];
        }
        bool paired = read + 1u < end && (blocks[read + 1u] >> 1) == parent;
        F local_zero;
        F local_infinity;
        if (paired) {
            F second_value;
            F second_ra;
            {
                second_value = values[read + 1u];
                second_ra = ra[read + 1u];
            }
            F value_slope = (second_value - first_value);
            F ra_slope = (second_ra - first_ra);
            local_zero = (first_ra * first_value);
            local_infinity = (ra_slope * value_slope);
            read += 2u;
        } else if ((first_block & 1u) == 0u) {
            F value_slope = (F::from_u64(next[read]) - first_value);
            local_zero = (first_ra * first_value);
            local_infinity = ((F::zero() - first_ra) * value_slope);
            read += 1u;
        } else {
            F value_slope = (first_value - F::from_u64(previous[read]));
            local_zero = F::zero();
            local_infinity = (first_ra * value_slope);
            read += 1u;
        }
        F head = ram_read_write_head(
            parent, e_in, e_out, params.e_in_length);
        q_zero = (q_zero + (head * local_zero));
        q_infinity = (q_infinity + (head * local_infinity));
    }
    partials[segment_index] = q_zero;
    partials[params.output_stride + segment_index] = q_infinity;
}

template <typename F>
kernel void ram_read_write_address_bounded(
    device const uint* bounded_segments [[buffer(0)]],
    device RamReadWriteSegment* segments [[buffer(1)]],
    device uint* blocks [[buffer(2)]],
    device ulong* previous [[buffer(3)]],
    device ulong* next [[buffer(4)]],
    device F* values [[buffer(5)]],
    device F* ra [[buffer(6)]],
    device const F* e_in [[buffer(7)]],
    device const F* e_out [[buffer(8)]],
    device F* partials [[buffer(9)]],
    constant F& challenge [[buffer(10)]],
    constant RamReadWritePhaseParams& params [[buffer(11)]],
    uint bounded_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (bounded_index >= params.work_items) {
        return;
    }
    uint segment_index = bounded_segments[bounded_index];
    RamReadWriteSegment segment = segments[segment_index];
    uint begin = segment.offset;
    uint end = begin + segment.length;
    threadgroup uint group_offsets[RAM_READ_WRITE_BOUNDED_SIMDGROUPS];
    threadgroup uint running;
    threadgroup uint prior_block;
    threadgroup uint batch_last_block;
    threadgroup F zero_sums[RAM_READ_WRITE_BOUNDED_SIMDGROUPS];
    threadgroup F infinity_sums[RAM_READ_WRITE_BOUNDED_SIMDGROUPS];

    if (tid == 0u) {
        running = 0u;
        prior_block = 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (params.bind != 0u) {
        uint source_length = segment.length;
        for (uint batch = 0u; batch < source_length; batch += threads) {
            uint local_index = batch + tid;
            uint index = begin + local_index;
            bool valid = local_index < source_length;
            uint first_block = valid ? blocks[index] : 0u;
            uint parent = first_block >> 1;
            uint previous_block = 0u;
            if (valid && local_index != 0u) {
                previous_block = tid == 0u ? prior_block : blocks[index - 1u];
            }
            bool leader = valid
                && (local_index == 0u || (previous_block >> 1) != parent);
            ulong output_previous = 0u;
            ulong output_next = 0u;
            F output_value = F::zero();
            F output_ra = F::zero();
            if (leader) {
                ulong first_previous = previous[index];
                ulong first_next = next[index];
                F first_value = values[index];
                F first_ra = ra[index];
                bool paired = local_index + 1u < source_length
                    && (blocks[index + 1u] >> 1) == parent;
                if (paired) {
                    F second_value = values[index + 1u];
                    F second_ra = ra[index + 1u];
                    output_previous = first_previous;
                    output_next = next[index + 1u];
                    output_value = ram_read_write_bind(
                        first_value, second_value, challenge);
                    output_ra = ram_read_write_bind(
                        first_ra, second_ra, challenge);
                } else if ((first_block & 1u) == 0u) {
                    output_previous = first_previous;
                    output_next = first_next;
                    output_value = ram_read_write_bind(
                        first_value,
                        F::from_u64(first_next),
                        challenge);
                    output_ra = ((F::zero() - challenge) * first_ra);
                    output_ra = (first_ra + output_ra);
                } else {
                    output_previous = first_previous;
                    output_next = first_next;
                    output_value = ram_read_write_bind(
                        F::from_u64(first_previous),
                        first_value,
                        challenge);
                    output_ra = (challenge * first_ra);
                }
            }

            uint batch_length = metal::min(threads, source_length - batch);
            if (tid + 1u == batch_length) {
                batch_last_block = first_block;
            }
            uint flag = uint(leader);
            uint local_offset = metal::simd_prefix_exclusive_sum(flag);
            uint simd_count = metal::simd_sum(flag);
            if (lane == 0u) {
                group_offsets[simdgroup] = simd_count;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint cursor = running;
                for (uint group = 0u; group < RAM_READ_WRITE_BOUNDED_SIMDGROUPS; group++) {
                    uint count = group_offsets[group];
                    group_offsets[group] = cursor;
                    cursor += count;
                }
                running = cursor;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (leader) {
                uint output = begin + group_offsets[simdgroup] + local_offset;
                blocks[output] = parent;
                previous[output] = output_previous;
                next[output] = output_next;
                values[output] = output_value;
                ra[output] = output_ra;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                prior_block = batch_last_block;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            segment.length = running;
            segments[segment_index] = segment;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
        end = begin + running;
    }

    if (params.emit_message == 0u) {
        return;
    }
    F q_zero = F::zero();
    F q_infinity = F::zero();
    for (uint index = begin + tid; index < end; index += threads) {
        RamReadWriteMessageTerm<F> term = ram_read_write_address_message_term(
            index,
            begin,
            end,
            blocks,
            previous,
            next,
            values,
            ra,
            e_in,
            e_out,
            params.e_in_length);
        q_zero = (q_zero + term.q_zero);
        q_infinity = (q_infinity + term.q_infinity);
    }
    q_zero = ram_read_write_simd_sum(q_zero);
    q_infinity = ram_read_write_simd_sum(q_infinity);
    if (lane == 0u) {
        zero_sums[simdgroup] = q_zero;
        infinity_sums[simdgroup] = q_infinity;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        q_zero = F::zero();
        if (lane < RAM_READ_WRITE_BOUNDED_SIMDGROUPS) q_zero = zero_sums[lane];
        q_infinity = F::zero();
        if (lane < RAM_READ_WRITE_BOUNDED_SIMDGROUPS) q_infinity = infinity_sums[lane];
        q_zero = ram_read_write_simd_sum(q_zero);
        q_infinity = ram_read_write_simd_sum(q_infinity);
        if (lane == 0u) {
            partials[segment_index] = q_zero;
            partials[params.output_stride + segment_index] = q_infinity;
        }
    }
}

template <typename F>
kernel void ram_read_write_address_hot_count(
    device const RamReadWriteHotChunk* chunks [[buffer(0)]],
    device const RamReadWriteHotSegment* hot_segments [[buffer(1)]],
    device const RamReadWriteSegment* segments [[buffer(2)]],
    device const uint* primary_blocks [[buffer(3)]],
    device const uint* auxiliary_blocks [[buffer(4)]],
    device uint* chunk_counts [[buffer(5)]],
    constant RamReadWritePhaseParams& params [[buffer(6)]],
    uint chunk_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (chunk_index >= params.work_items) {
        return;
    }
    RamReadWriteHotChunk chunk = chunks[chunk_index];
    RamReadWriteHotSegment hot = hot_segments[chunk.hot_index];
    RamReadWriteSegment segment = segments[hot.segment_index];
    uint source_length = segment.length;
    if (chunk.local_offset >= source_length) {
        if (tid == 0u) {
            chunk_counts[chunk_index] = 0u;
        }
        return;
    }
    device const uint* blocks = params.hot_source_aux != 0u
        ? auxiliary_blocks
        : primary_blocks;
    uint source_begin = params.hot_source_aux != 0u
        ? hot.aux_offset
        : segment.offset;
    uint chunk_begin = source_begin + chunk.local_offset;
    uint chunk_end = metal::min(
        chunk_begin + RAM_READ_WRITE_HOT_CHUNK_SIZE,
        source_begin + source_length);
    uint count = 0u;
    for (uint index = chunk_begin + tid; index < chunk_end; index += threads) {
        uint parent = blocks[index] >> 1;
        count += uint(index == source_begin || (blocks[index - 1u] >> 1) != parent);
    }
    count = metal::simd_sum(count);
    threadgroup uint group_counts[RAM_READ_WRITE_HOT_SIMDGROUPS];
    if (lane == 0u) {
        group_counts[simdgroup] = count;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint total = 0u;
        for (uint group = 0u; group < threads / RAM_READ_WRITE_SIMD_WIDTH; group++) {
            total += group_counts[group];
        }
        chunk_counts[chunk_index] = total;
    }
}

template <typename F>
kernel void ram_read_write_address_hot_prefix(
    device const RamReadWriteHotSegment* hot_segments [[buffer(0)]],
    device RamReadWriteSegment* segments [[buffer(1)]],
    device const uint* chunk_counts [[buffer(2)]],
    device uint* chunk_offsets [[buffer(3)]],
    device uint* source_lengths [[buffer(4)]],
    device F* partials [[buffer(5)]],
    constant RamReadWritePhaseParams& params [[buffer(6)]],
    uint hot_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (hot_index >= params.work_items) {
        return;
    }
    RamReadWriteHotSegment hot = hot_segments[hot_index];
    RamReadWriteSegment segment = segments[hot.segment_index];
    threadgroup uint group_offsets[RAM_READ_WRITE_HOT_SIMDGROUPS];
    threadgroup uint running;
    if (tid == 0u) {
        running = 0u;
        source_lengths[hot_index] = segment.length;
        partials[hot.segment_index] = F::zero();
        partials[params.output_stride + hot.segment_index] = F::zero();
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint batch = 0u; batch < hot.chunk_count; batch += threads) {
        uint local_chunk = batch + tid;
        bool valid = local_chunk < hot.chunk_count;
        uint count = valid ? chunk_counts[hot.first_chunk + local_chunk] : 0u;
        uint local_offset = metal::simd_prefix_exclusive_sum(count);
        uint simd_count = metal::simd_sum(count);
        if (lane == 0u) {
            group_offsets[simdgroup] = simd_count;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cursor = running;
            uint simdgroups = threads / RAM_READ_WRITE_SIMD_WIDTH;
            for (uint group = 0u; group < simdgroups; group++) {
                uint count = group_offsets[group];
                group_offsets[group] = cursor;
                cursor += count;
            }
            running = cursor;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (valid) {
            chunk_offsets[hot.first_chunk + local_chunk] =
                group_offsets[simdgroup] + local_offset;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        segment.length = running;
        segments[hot.segment_index] = segment;
    }
}

template <typename F>
kernel void ram_read_write_address_hot_scatter(
    device const RamReadWriteHotChunk* chunks [[buffer(0)]],
    device const RamReadWriteHotSegment* hot_segments [[buffer(1)]],
    device const RamReadWriteSegment* segments [[buffer(2)]],
    device const uint* chunk_offsets [[buffer(3)]],
    device const uint* source_lengths [[buffer(4)]],
    device uint* primary_blocks [[buffer(5)]],
    device ulong* primary_previous [[buffer(6)]],
    device ulong* primary_next [[buffer(7)]],
    device F* primary_values [[buffer(8)]],
    device F* primary_ra [[buffer(9)]],
    device uint* auxiliary_blocks [[buffer(10)]],
    device ulong* auxiliary_previous [[buffer(11)]],
    device ulong* auxiliary_next [[buffer(12)]],
    device F* auxiliary_values [[buffer(13)]],
    device F* auxiliary_ra [[buffer(14)]],
    constant F& challenge [[buffer(15)]],
    constant RamReadWritePhaseParams& params [[buffer(16)]],
    uint chunk_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (chunk_index >= params.work_items) {
        return;
    }
    RamReadWriteHotChunk chunk = chunks[chunk_index];
    RamReadWriteHotSegment hot = hot_segments[chunk.hot_index];
    RamReadWriteSegment segment = segments[hot.segment_index];
    uint source_length = source_lengths[chunk.hot_index];
    if (chunk.local_offset >= source_length) {
        return;
    }
    device uint* source_blocks = params.hot_source_aux != 0u
        ? auxiliary_blocks
        : primary_blocks;
    device ulong* source_previous = params.hot_source_aux != 0u
        ? auxiliary_previous
        : primary_previous;
    device ulong* source_next = params.hot_source_aux != 0u
        ? auxiliary_next
        : primary_next;
    device F* source_values = params.hot_source_aux != 0u
        ? auxiliary_values
        : primary_values;
    device F* source_ra = params.hot_source_aux != 0u
        ? auxiliary_ra
        : primary_ra;
    device uint* destination_blocks = params.hot_source_aux != 0u
        ? primary_blocks
        : auxiliary_blocks;
    device ulong* destination_previous = params.hot_source_aux != 0u
        ? primary_previous
        : auxiliary_previous;
    device ulong* destination_next = params.hot_source_aux != 0u
        ? primary_next
        : auxiliary_next;
    device F* destination_values = params.hot_source_aux != 0u
        ? primary_values
        : auxiliary_values;
    device F* destination_ra = params.hot_source_aux != 0u
        ? primary_ra
        : auxiliary_ra;
    uint source_begin = params.hot_source_aux != 0u
        ? hot.aux_offset
        : segment.offset;
    uint destination_begin = params.hot_source_aux != 0u
        ? segment.offset
        : hot.aux_offset;
    uint source_end = source_begin + source_length;
    uint chunk_begin = source_begin + chunk.local_offset;
    uint chunk_end = metal::min(
        chunk_begin + RAM_READ_WRITE_HOT_CHUNK_SIZE,
        source_end);
    threadgroup uint group_offsets[RAM_READ_WRITE_HOT_SIMDGROUPS];
    threadgroup uint chunk_cursor;
    if (tid == 0u) {
        chunk_cursor = 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint batch = 0u; batch < chunk_end - chunk_begin; batch += threads) {
        uint index = chunk_begin + batch + tid;
        bool valid = index < chunk_end;
        uint first_block = valid ? source_blocks[index] : 0u;
        uint parent = first_block >> 1;
        bool leader = valid
            && (index == source_begin
                || (source_blocks[index - 1u] >> 1) != parent);
        ulong output_previous = 0u;
        ulong output_next = 0u;
        F output_value = F::zero();
        F output_ra = F::zero();

        if (leader) {
            ulong first_previous = source_previous[index];
            ulong first_next = source_next[index];
            F first_value;
            F first_ra;
            {
                first_value = source_values[index];
                first_ra = source_ra[index];
            }
            bool paired = index + 1u < source_end
                && (source_blocks[index + 1u] >> 1) == parent;
            output_previous = first_previous;
            output_next = first_next;
            if (paired) {
                output_next = source_next[index + 1u];
                F second_value;
                F second_ra;
                {
                    second_value = source_values[index + 1u];
                    second_ra = source_ra[index + 1u];
                }
                output_value = ram_read_write_bind(
                    first_value, second_value, challenge);
                output_ra = ram_read_write_bind(
                    first_ra, second_ra, challenge);
            } else if ((first_block & 1u) == 0u) {
                output_value = ram_read_write_bind(
                    first_value,
                    F::from_u64(first_next),
                    challenge);
                output_ra = (first_ra + ((F::zero() - challenge) * first_ra));
            } else {
                output_value = ram_read_write_bind(
                    F::from_u64(first_previous),
                    first_value,
                    challenge);
                output_ra = (challenge * first_ra);
            }
        }

        uint flag = leader ? 1u : 0u;
        uint local_offset = metal::simd_prefix_exclusive_sum(flag);
        uint simd_count = metal::simd_sum(flag);
        if (lane == 0u) {
            group_offsets[simdgroup] = simd_count;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cursor = chunk_cursor;
            for (uint group = 0u; group < threads / RAM_READ_WRITE_SIMD_WIDTH; group++) {
                uint count = group_offsets[group];
                group_offsets[group] = cursor;
                cursor += count;
            }
            chunk_cursor = cursor;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (leader) {
            uint output = destination_begin
                + chunk_offsets[chunk_index]
                + group_offsets[simdgroup]
                + local_offset;
            destination_blocks[output] = parent;
            destination_previous[output] = output_previous;
            destination_next[output] = output_next;
            destination_values[output] = output_value;
            destination_ra[output] = output_ra;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
}

template <typename F>
kernel void ram_read_write_address_hot_message(
    device const RamReadWriteHotChunk* chunks [[buffer(0)]],
    device const RamReadWriteHotSegment* hot_segments [[buffer(1)]],
    device const RamReadWriteSegment* segments [[buffer(2)]],
    device const uint* primary_blocks [[buffer(3)]],
    device const ulong* primary_previous [[buffer(4)]],
    device const ulong* primary_next [[buffer(5)]],
    device const F* primary_values [[buffer(6)]],
    device const F* primary_ra [[buffer(7)]],
    device const uint* auxiliary_blocks [[buffer(8)]],
    device const ulong* auxiliary_previous [[buffer(9)]],
    device const ulong* auxiliary_next [[buffer(10)]],
    device const F* auxiliary_values [[buffer(11)]],
    device const F* auxiliary_ra [[buffer(12)]],
    device const F* e_in [[buffer(13)]],
    device const F* e_out [[buffer(14)]],
    device F* partials [[buffer(15)]],
    constant RamReadWritePhaseParams& params [[buffer(16)]],
    uint chunk_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (chunk_index >= params.work_items) {
        return;
    }
    RamReadWriteHotChunk chunk = chunks[chunk_index];
    RamReadWriteHotSegment hot = hot_segments[chunk.hot_index];
    RamReadWriteSegment segment = segments[hot.segment_index];
    device const uint* blocks = params.hot_source_aux != 0u
        ? auxiliary_blocks
        : primary_blocks;
    device const ulong* previous = params.hot_source_aux != 0u
        ? auxiliary_previous
        : primary_previous;
    device const ulong* next = params.hot_source_aux != 0u
        ? auxiliary_next
        : primary_next;
    device const F* values = params.hot_source_aux != 0u
        ? auxiliary_values
        : primary_values;
    device const F* ra = params.hot_source_aux != 0u
        ? auxiliary_ra
        : primary_ra;
    uint segment_begin = params.hot_source_aux != 0u
        ? hot.aux_offset
        : segment.offset;
    uint segment_end = segment_begin + segment.length;
    uint chunk_begin = segment_begin + chunk.local_offset;
    uint chunk_end = metal::min(
        chunk_begin + RAM_READ_WRITE_HOT_CHUNK_SIZE,
        segment_end);

    F zero_a = F::zero();
    F zero_b = F::zero();
    F zero_c = F::zero();
    F zero_d = F::zero();
    F infinity_a = F::zero();
    F infinity_b = F::zero();
    F infinity_c = F::zero();
    F infinity_d = F::zero();
    uint step = 4u * threads;
    for (uint base = chunk_begin + tid; base < chunk_end; base += step) {
        RamReadWriteMessageTerm<F> term = ram_read_write_address_message_term(
            base,
            segment_begin,
            segment_end,
            blocks,
            previous,
            next,
            values,
            ra,
            e_in,
            e_out,
            params.e_in_length);
        zero_a = (zero_a + term.q_zero);
        infinity_a = (infinity_a + term.q_infinity);

        uint index = base + threads;
        if (index < chunk_end) {
            term = ram_read_write_address_message_term(
                index,
                segment_begin,
                segment_end,
                blocks,
                previous,
                next,
                values,
                ra,
                e_in,
                e_out,
                params.e_in_length);
            zero_b = (zero_b + term.q_zero);
            infinity_b = (infinity_b + term.q_infinity);
        }

        index += threads;
        if (index < chunk_end) {
            term = ram_read_write_address_message_term(
                index,
                segment_begin,
                segment_end,
                blocks,
                previous,
                next,
                values,
                ra,
                e_in,
                e_out,
                params.e_in_length);
            zero_c = (zero_c + term.q_zero);
            infinity_c = (infinity_c + term.q_infinity);
        }

        index += threads;
        if (index < chunk_end) {
            term = ram_read_write_address_message_term(
                index,
                segment_begin,
                segment_end,
                blocks,
                previous,
                next,
                values,
                ra,
                e_in,
                e_out,
                params.e_in_length);
            zero_d = (zero_d + term.q_zero);
            infinity_d = (infinity_d + term.q_infinity);
        }
    }
    F q_zero = ((zero_a + zero_b) + (zero_c + zero_d));
    F q_infinity = ((infinity_a + infinity_b) + (infinity_c + infinity_d));

    q_zero = ram_read_write_simd_sum(q_zero);
    q_infinity = ram_read_write_simd_sum(q_infinity);
    threadgroup F zero_sums[RAM_READ_WRITE_HOT_SIMDGROUPS];
    threadgroup F infinity_sums[RAM_READ_WRITE_HOT_SIMDGROUPS];
    if (lane == 0u) {
        zero_sums[simdgroup] = q_zero;
        infinity_sums[simdgroup] = q_infinity;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        q_zero = F::zero();
        if (lane < RAM_READ_WRITE_HOT_SIMDGROUPS) q_zero = zero_sums[lane];
        q_infinity = F::zero();
        if (lane < RAM_READ_WRITE_HOT_SIMDGROUPS) q_infinity = infinity_sums[lane];
        q_zero = ram_read_write_simd_sum(q_zero);
        q_infinity = ram_read_write_simd_sum(q_infinity);
        if (lane == 0u) {
            partials[chunk_index] = q_zero;
            partials[params.output_stride + chunk_index] = q_infinity;
        }
    }
}

template <typename F>
kernel void ram_read_write_cycle(
    device RamReadWriteSegment* segments [[buffer(0)]],
    device uint* blocks [[buffer(1)]],
    device F* hamming [[buffer(2)]],
    device F* increments [[buffer(3)]],
    device const F* e_in [[buffer(4)]],
    device const F* e_out [[buffer(5)]],
    device F* partials [[buffer(6)]],
    constant F& challenge [[buffer(7)]],
    constant RamReadWritePhaseParams& params [[buffer(8)]],
    uint segment_index [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (segment_index >= params.work_items) {
        return;
    }
    RamReadWriteSegment segment = segments[segment_index];
    uint begin = segment.offset;
    uint end = begin + segment.length;
    threadgroup uint group_offsets[RAM_READ_WRITE_CYCLE_SIMDGROUPS];
    threadgroup uint running;
    threadgroup uint prior_block;
    threadgroup uint batch_last_block;
    threadgroup F zero_sums[RAM_READ_WRITE_CYCLE_SIMDGROUPS];
    threadgroup F infinity_sums[RAM_READ_WRITE_CYCLE_SIMDGROUPS];

    if (tid == 0u) {
        running = 0u;
        prior_block = 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (params.bind != 0u) {
        uint source_length = segment.length;
        for (uint batch = 0u; batch < source_length; batch += threads) {
            uint local_index = batch + tid;
            uint index = begin + local_index;
            bool valid = local_index < source_length;
            uint first_block = valid ? blocks[index] : 0u;
            uint parent = first_block >> 1;
            uint previous_block = 0u;
            if (valid && local_index != 0u) {
                if (tid == 0u) {
                    previous_block = prior_block;
                } else {
                    previous_block = blocks[index - 1u];
                }
            }
            bool leader = valid
                && (local_index == 0u || (previous_block >> 1) != parent);
            F output_hamming = F::zero();
            F output_increment = F::zero();
            if (leader) {
                F first_hamming = hamming[index];
                F first_increment = increments[index];
                uint second_block = local_index + 1u < source_length
                    ? blocks[index + 1u]
                    : 0u;
                bool paired = local_index + 1u < source_length
                    && (second_block >> 1) == parent;
                if (paired) {
                    F second_hamming = hamming[index + 1u];
                    output_hamming = ram_read_write_bind(
                        first_hamming, second_hamming, challenge);
                    output_increment = ram_read_write_bind(
                        first_increment, increments[index + 1u], challenge);
                } else if ((first_block & 1u) == 0u) {
                    output_hamming = ram_read_write_bind(
                        first_hamming, F::zero(), challenge);
                    output_increment = ram_read_write_bind(
                        first_increment, F::zero(), challenge);
                } else {
                    output_hamming = (challenge * first_hamming);
                    output_increment = (challenge * first_increment);
                }
            }

            uint batch_length = metal::min(threads, source_length - batch);
            if (tid + 1u == batch_length) {
                batch_last_block = first_block;
            }
            uint flag = uint(leader);
            uint local_offset = metal::simd_prefix_exclusive_sum(flag);
            uint simd_count = metal::simd_sum(flag);
            if (lane == 0u) {
                group_offsets[simdgroup] = simd_count;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint cursor = running;
                for (uint group = 0u; group < RAM_READ_WRITE_CYCLE_SIMDGROUPS; group++) {
                    uint count = group_offsets[group];
                    group_offsets[group] = cursor;
                    cursor += count;
                }
                running = cursor;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (leader) {
                uint output = begin + group_offsets[simdgroup] + local_offset;
                blocks[output] = parent;
                hamming[output] = output_hamming;
                increments[output] = output_increment;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                prior_block = batch_last_block;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            segment.length = running;
            segments[segment_index] = segment;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
        end = begin + running;
    }

    if (params.emit_message == 0u) {
        return;
    }
    F q_zero = F::zero();
    F q_infinity = F::zero();
    for (uint index = begin + tid; index < end; index += threads) {
        uint first_block = blocks[index];
        uint parent = first_block >> 1;
        uint previous_block = index == begin ? 0u : blocks[index - 1u];
        bool leader = index == begin || (previous_block >> 1) != parent;
        if (leader) {
            F first_hamming = hamming[index];
            F first_increment = increments[index];
            uint second_block = index + 1u < end ? blocks[index + 1u] : 0u;
            bool paired = index + 1u < end
                && (second_block >> 1) == parent;
            F hamming_slope;
            F increment_slope;
            F local_zero;
            if (paired) {
                F second_hamming = hamming[index + 1u];
                hamming_slope = (second_hamming - first_hamming);
                increment_slope = (increments[index + 1u] - first_increment);
                local_zero = (first_hamming * first_increment);
            } else if ((first_block & 1u) == 0u) {
                hamming_slope = (F::zero() - first_hamming);
                increment_slope = (F::zero() - first_increment);
                local_zero = (first_hamming * first_increment);
            } else {
                hamming_slope = first_hamming;
                increment_slope = first_increment;
                local_zero = F::zero();
            }
            F head = ram_read_write_head(
                parent, e_in, e_out, params.e_in_length);
            q_zero = (q_zero + (head * local_zero));
            q_infinity = (q_infinity + (head * (hamming_slope * increment_slope)));
        }
    }
    q_zero = ram_read_write_simd_sum(q_zero);
    q_infinity = ram_read_write_simd_sum(q_infinity);
    if (lane == 0u) {
        zero_sums[simdgroup] = q_zero;
        infinity_sums[simdgroup] = q_infinity;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        q_zero = F::zero();
        if (lane < RAM_READ_WRITE_CYCLE_SIMDGROUPS) q_zero = zero_sums[lane];
        q_infinity = F::zero();
        if (lane < RAM_READ_WRITE_CYCLE_SIMDGROUPS) q_infinity = infinity_sums[lane];
        q_zero = ram_read_write_simd_sum(q_zero);
        q_infinity = ram_read_write_simd_sum(q_infinity);
        if (lane == 0u) {
            partials[segment_index] = q_zero;
            partials[params.output_stride + segment_index] = q_infinity;
        }
    }
}


// Rare Gruen endpoint and the stage-2 RAF pushforward share the immutable
// segment traversal. RAF uses the supplied full cycle point, never RW's point.
struct RamReadWriteEndpointParams {
    uint segments, e_in_length, source_aux, hot_threshold, raf;
};
template <typename F>
kernel void ram_read_write_endpoint(
    device const RamReadWriteSegment* segments [[buffer(0)]],
    device const uint* primary_blocks [[buffer(1)]],
    device const F* primary_x [[buffer(2)]], device const F* primary_y [[buffer(3)]],
    device const uint* auxiliary_blocks [[buffer(4)]],
    device const F* auxiliary_x [[buffer(5)]], device const F* auxiliary_y [[buffer(6)]],
    device const F* e_in [[buffer(7)]], device const F* e_out [[buffer(8)]],
    device F* output [[buffer(9)]], constant RamReadWriteEndpointParams& p [[buffer(10)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    // A segment contains no more than 2^31 original cycles; each contributes once.
    static_assert(Acc::CAPACITY >= (1ul << 31));
    threadgroup Acc scratch[8];
    const auto segment = segments[group];
    if (p.raf && segment.capacity > p.hot_threshold) {
        if (tid == 0) output[group] = F::zero();
        return;
    }
    const bool aux = p.source_aux && segment.capacity > p.hot_threshold;
    device const uint* blocks = aux ? auxiliary_blocks : primary_blocks;
    device const F* x = aux ? auxiliary_x : primary_x;
    device const F* y = aux ? auxiliary_y : primary_y;
    const uint start = aux ? segment.aux_offset : segment.offset;
    auto sum = Acc::zero();
    for (uint i = tid; i < segment.length; i += 256) {
        uint row = blocks[start + i];
        if (p.raf || (row & 1u)) {
            uint index = p.raf ? row : row / 2;
            F weight = e_out[index / p.e_in_length] * e_in[index % p.e_in_length];
            F value = F::one();
            if (!p.raf) value = x[start + i] * y[start + i];
            sum.fmadd(weight, value);
        }
    }
    sum = jolt::threadgroup_merge(sum, scratch, lane, sg, 8, 32);
    if (tid == 0) output[group] = sum.reduce();
}

// Reduce the column-major donor messages before host readback. Both levels use
// current canonical sum arithmetic; no Solinas implementation is copied.
template <typename F>
kernel void ram_read_write_reduce(
    device const F* input [[buffer(0)]], device F* output [[buffer(1)]],
    constant RamReadWriteReductionParams& p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Sum = jolt::SumAccumulator<F>;
    static_assert(Sum::CAPACITY >= 1024);
    threadgroup Sum scratch[8];
    for (uint column = 0; column < p.columns; column++) {
        auto sum = Sum::zero();
        for (uint i = group * 1024 + tid; i < metal::min((group + 1) * 1024, p.input_count); i += 256)
            sum.add(input[ulong(column) * p.input_count + i]);
        sum = jolt::threadgroup_merge(sum, scratch, lane, sg, 8, 32);
        if (tid == 0) output[ulong(column) * p.output_count + group] = sum.reduce();
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
}

struct RamReadWriteRootsParams { uint segments, source_aux, hot_threshold, reserved; };
// The final address frontier has at most one entry per segment. Checkpoints
// remain raw until this boundary, exactly like CycleMajorEntry::into_address_major.
template <typename F>
kernel void ram_read_write_roots(
    device const RamReadWriteSegment* segments [[buffer(0)]],
    device const ulong* primary_previous [[buffer(1)]], device const ulong* primary_next [[buffer(2)]],
    device const F* primary_values [[buffer(3)]], device const F* primary_ra [[buffer(4)]],
    device const ulong* auxiliary_previous [[buffer(5)]], device const ulong* auxiliary_next [[buffer(6)]],
    device const F* auxiliary_values [[buffer(7)]], device const F* auxiliary_ra [[buffer(8)]],
    device F* output [[buffer(9)]], constant RamReadWriteRootsParams& p [[buffer(10)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= p.segments) return;
    const auto segment = segments[index];
    F prev = F::zero(), next = F::zero(), value = F::zero(), ra = F::zero();
    if (segment.length) {
        if (p.source_aux && segment.capacity > p.hot_threshold) {
            uint i = segment.aux_offset;
            prev = F::from_u64(auxiliary_previous[i]); next = F::from_u64(auxiliary_next[i]);
            value = auxiliary_values[i]; ra = auxiliary_ra[i];
        } else {
            uint i = segment.offset;
            prev = F::from_u64(primary_previous[i]); next = F::from_u64(primary_next[i]);
            value = primary_values[i]; ra = primary_ra[i];
        }
    }
    output[ulong(index) * 4] = prev; output[ulong(index) * 4 + 1] = next;
    output[ulong(index) * 4 + 2] = value; output[ulong(index) * 4 + 3] = ra;
}

template <typename F>
kernel void ram_read_write_cycle_roots(
    device const RamReadWriteSegment* segments [[buffer(0)]],
    device const F* hamming [[buffer(1)]], device const F* increments [[buffer(2)]],
    device F* output [[buffer(3)]], constant RamReadWriteRootsParams& p [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= p.segments) return;
    const auto segment = segments[index];
    F h = F::zero(), inc = F::zero();
    if (segment.length) { h = hamming[segment.offset]; inc = increments[segment.offset]; }
    output[ulong(index)*2] = h; output[ulong(index)*2+1] = inc;
}

// Split RAF's large address segments by the same existing hot-chunk map.
// This avoids serializing a frequently accessed address onto one threadgroup.
template <typename F>
kernel void ram_read_write_raf_hot(
    device const RamReadWriteHotChunk* chunks [[buffer(0)]],
    device const RamReadWriteHotSegment* hot [[buffer(1)]],
    device const RamReadWriteSegment* segments [[buffer(2)]],
    device const uint* blocks [[buffer(3)]], device const F* e_in [[buffer(4)]],
    device const F* e_out [[buffer(5)]], device F* partials [[buffer(6)]],
    constant RamReadWriteEndpointParams& p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Sum = jolt::SumAccumulator<F>;
    static_assert(Sum::CAPACITY >= RAM_READ_WRITE_HOT_CHUNK_SIZE);
    threadgroup Sum scratch[8];
    auto chunk = chunks[group];
    auto segment = segments[hot[chunk.hot_index].segment_index];
    auto sum = Sum::zero();
    uint end = metal::min(segment.length,chunk.local_offset + RAM_READ_WRITE_HOT_CHUNK_SIZE);
    for (uint i=chunk.local_offset+tid;i<end;i+=256)
        sum.add(ram_read_write_head(blocks[segment.offset+i],e_in,e_out,p.e_in_length));
    sum=jolt::threadgroup_merge(sum,scratch,lane,sg,8,32);
    if(tid==0) partials[group]=sum.reduce();
}

template <typename F>
kernel void ram_read_write_raf_hot_reduce(
    device const RamReadWriteHotSegment* hot [[buffer(0)]],
    device const F* partials [[buffer(1)]], device F* output [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Sum=jolt::SumAccumulator<F>;
    static_assert(Sum::CAPACITY >= (1u << 19));
    threadgroup Sum scratch[8];
    auto segment=hot[group];
    auto sum=Sum::zero();
    for(uint i=tid;i<segment.chunk_count;i+=256) sum.add(partials[segment.first_chunk+i]);
    sum=jolt::threadgroup_merge(sum,scratch,lane,sg,8,32);
    if(tid==0) output[segment.segment_index]=sum.reduce();
}
