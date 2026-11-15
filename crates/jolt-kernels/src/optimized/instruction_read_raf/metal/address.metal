// Host-generated geometry and explicit suffix opcodes; protocol enum ordinals
// are never part of this interface. Every histogram lane has 256 bins.
struct AddressParams {
    uint records, prefix, suffix_bits, upper_bits, condense, previous_shift;
    uint caches, output_lanes, canonical;
};
struct AddressJob {
    uint start, end, raf_flag, emit_raf, suffix_count, cached;
    uint opcodes[ADDRESS_JOB_LANES];
    uint outputs[ADDRESS_JOB_LANES];
};
struct AddressCacheOutputs { uint lanes[5]; };

inline ulong address_mask(uint bits) { return bits >= 64 ? ~0ul : (bits == 0 ? 0ul : (1ul << bits) - 1); }
inline ulong2 address_suffix(ulong2 key, uint bits) {
    return ulong2(key.x & address_mask(bits), key.y & address_mask(bits > 64 ? bits - 64 : 0));
}
inline uint address_chunk(ulong2 key, uint shift) {
    return uint(shift < 64 ? key.x >> shift : key.y >> (shift - 64)) & (ADDRESS_BINS - 1);
}
inline ulong address_even(ulong x) {
    x &= 0x5555555555555555ul;
    x = (x | (x >> 1)) & 0x3333333333333333ul;
    x = (x | (x >> 2)) & 0x0f0f0f0f0f0f0f0ful;
    x = (x | (x >> 4)) & 0x00ff00ff00ff00fful;
    x = (x | (x >> 8)) & 0x0000ffff0000fffful;
    return (x | (x >> 16)) & 0xfffffffful;
}
inline ulong2 address_operands(ulong2 key) {
    return ulong2(address_even(key.x >> 1) | (address_even(key.y >> 1) << 32),
                  address_even(key.x) | (address_even(key.y) << 32));
}
inline bool address_cached(uint bits, constant AddressParams& p) {
    return bits < p.suffix_bits || (bits <= p.suffix_bits && p.upper_bits == 0);
}
inline uint address_leading_ones(ulong value, uint bits) {
    return bits == 0 ? 0u : uint(metal::clz(~(value << (64 - bits))));
}
inline ulong address_pext(ulong x, ulong y) {
    if (!y) return 0;
    uint trailing = uint(metal::ctz(y));
    ulong normalized = y >> trailing;
    if ((normalized & (normalized + 1)) == 0) return (x >> trailing) & normalized;
    ulong out = 0;
    for (uint k = 0; y; k++, y &= y - 1) out |= ((x >> uint(metal::ctz(y))) & 1ul) << k;
    return out;
}
inline ulong address_window_sign(ulong x, ulong y) {
    return y == 0 ? 0 : (x >> (63 - uint(metal::clz(y)))) & 1ul;
}
inline ulong address_scalar(uint opcode, ulong2 suffix, ulong2 operands, uint bits) {
    uint operand_bits = bits / 2;
    uint trailing = metal::min(uint(metal::ctz(operands.y)), operand_bits);
    uint leading = address_leading_ones(operands.y, operand_bits);
    switch (opcode) {
        case 0: return 1;
        case 1: return operands.x & operands.y;
        case 2: return operands.x & ~operands.y;
        case 3: return operands.x ^ operands.y;
        case 4: return operands.x | operands.y;
        case 5: return operands.y;
        case 6: return suffix.y;
        case 7: return suffix.x;
        case 8: return suffix.x & 0xfffffffful;
        case 9: return ulong(operands.x < operands.y);
        case 10: return ulong(operands.x > operands.y);
        case 11: return ulong(operands.x == operands.y);
        case 12: return ulong(operands.x == 0);
        case 13: return ulong(operands.y == 0);
        case 14: return bits == 0 ? 1 : suffix.x & 1ul;
        case 15: return ulong(operands.x == 0 && operands.y == address_mask(operand_bits));
        case 16: return 1ul << (suffix.x & 63ul);
        case 17: return 1ul << (suffix.x & 31ul);
        case 18: return ulong(uint(operands.y));
        case 19: return ulong(suffix.y == 0);
        case 20: return bits < 32 ? 1 : ((suffix.x >> 31) & 1ul) * 0xffffffff00000000ul;
        case 21: return bits < 64 ? 1 : ((suffix.x >> 62) & 1ul) * 0xffffffff00000000ul;
        case 22: return trailing == 0 ? 0 : ~address_mask(64 - trailing);
        case 23: return bits == 0 ? 1 : 1ul << (63 - uint(suffix.x & 63ul));
        case 24: return trailing >= 64 ? 0 : operands.x >> trailing;
        case 25: return 1ul << leading;
        case 26: return leading >= 64 ? 0 : (operands.x & ~operands.y) << leading;
        case 27: return trailing >= 32 ? 0 : ulong(uint(operands.x) >> trailing);
        case 28: return 1ul << address_leading_ones(operands.y & 0xfffffffful, metal::min(operand_bits, 32u));
        case 29: {
            uint shift = address_leading_ones(operands.y & 0xfffffffful, metal::min(operand_bits, 32u));
            return shift >= 32 ? 0 : ulong((uint(operands.x) & ~uint(operands.y)) << shift);
        }
        // Rust's u32 shift uses the low five shift bits in release builds;
        // valid W-mask witnesses keep this exponent below 32.
        case 30: return ulong(1u << (leading & 31));
        case 31: {
            if (bits == 0) return 0;
            ulong fill = 0;
            if (bits >= 64) {
                if (((operands.x >> 31) & 1ul) == 0) return 0;
                fill = 0xffffffff00000000ul;
            }
            uint count = metal::min(operand_bits, 32u);
            for (uint offset = 0; offset < count; offset++) {
                uint position = 32 - count + offset;
                if (position) fill += (1ul - ((operands.y >> (count - 1 - offset)) & 1ul)) << position;
            }
            return fill;
        }
        case 32: return bits < 64 ? 0 : ((operands.x >> 31) & 1ul) * (operands.y & 1ul);
        case 33: return 1ul << (8 * uint(suffix.x & 7ul));
        case 34: return 1ul << (8 * uint(suffix.x & 6ul));
        case 35: return 1ul << (8 * uint(suffix.x & 4ul));
        case 36: return (operands.x & 0xfful) << (8 * uint(operands.y & 7ul));
        case 37: return (operands.x & 0xfffful) << (8 * uint(operands.y & 6ul));
        case 38: return (operands.x & 0xfffffffful) << (8 * uint(operands.y & 4ul));
        case 39: return 1ul << (8 * uint(operands.y & 7ul));
        case 40: return 1ul << (8 * uint(operands.y & 6ul));
        case 41: return 1ul << (8 * uint(operands.y & 4ul));
        case 42: return suffix.x & 7ul;
        case 43: return suffix.x & 6ul;
        case 44: return suffix.x & 4ul;
        case 45: return address_pext(operands.x, operands.y);
        case 46: return 1ul << uint(metal::popcount(operands.y));
        case 47: return address_window_sign(operands.x, operands.y);
        case 48: return address_window_sign(operands.x, operands.y) << uint(metal::popcount(operands.y));
        case 49: {
            ulong x = suffix.x;
            x = ((x & 0x00ff00ff00ff00fful) << 8) | ((x >> 8) & 0x00ff00ff00ff00fful);
            return ((x & 0x0000ffff0000fffful) << 16) | ((x >> 16) & 0x0000ffff0000fffful);
        }
        case 50: case 51: case 52: case 53: {
            uint shift = opcode == 50 ? 16 : (opcode == 51 ? 24 : (opcode == 52 ? 32 : 63));
            ulong x = operands.x ^ operands.y;
            return (x >> shift) | (x << (64 - shift));
        }
        case 54: case 55: case 56: case 57: case 58: case 59: case 60: {
            uint shift = opcode == 54 ? 16 : (opcode == 55 ? 12 : (opcode == 56 ? 8 : (opcode == 57 ? 7 : (opcode == 58 ? 22 : (opcode == 59 ? 19 : 6)))));
            uint x = uint(operands.x ^ operands.y);
            return ulong((x >> shift) | (x << (32 - shift)));
        }
        case 61: return (operands.x ^ (operands.y << 1)) & address_mask(operand_bits) & ~1ul;
        case 62: return operand_bits == 0 ? 0 : (operands.y >> (operand_bits - 1)) & 1ul;
        case 63: return bits == 0 ? 0 : operands.x & 1ul;
    }
    return 0; // Host admission rejects every unsupported opcode.
}
template <typename F> inline F address_from_u128(ulong2 value) {
    // A suffix has at most 120 bits, so this input is already canonical.
    return F{uint4(uint(value.x), uint(value.x >> 32), uint(value.y), uint(value.y >> 32))};
}

// Instantiated only by the existing Metal parity test, against the canonical
// Rust scalar definitions at every address-phase boundary.
template <typename F>
kernel void address_suffix_oracle(device const ulong4* input [[buffer(0)]],
    device ulong* output [[buffer(1)]], constant uint& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    ulong4 row = input[i];
    ulong2 suffix = address_suffix(row.xy, uint(row.z));
    output[i] = address_scalar(uint(row.w), suffix, address_operands(suffix), uint(row.z));
}

// The address key of every record, in record order. Later passes stream these
// instead of gathering 32-byte rows through the records once per visit.
template <typename F>
kernel void address_keys(device const uint2* records [[buffer(0)]],
    device const ulong4* rows [[buffer(1)]], constant ulong4& tail [[buffer(2)]],
    constant AddressParams& p [[buffer(3)]], device ulong2* keys [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.records) return;
    uint row = records[i].x;
    keys[i] = (row < p.prefix ? rows[row] : tail).xy;
}

template <typename F>
kernel void address_cache(
    device const ulong2* keys [[buffer(0)]], device const F* weights [[buffer(1)]],
    device const F* previous [[buffer(2)]], constant AddressParams& p [[buffer(3)]],
    device const uint4* metadata [[buffer(4)]], device F* cache [[buffer(5)]],
    device uint* valid [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    uint4 meta = metadata[group];
    if (!address_cached(meta.z, p)) return;
    if (valid[group]) {
        if (tid < 3 && p.condense) cache[3 * group + tid] = cache[3 * group + tid] * previous[0];
        return;
    }
    using Acc = jolt::Accumulator<F>;
    threadgroup Acc scratch[3][32];
    Acc sums[3];
    for (uint k = 0; k < 3; k++) sums[k] = Acc::zero();
    for (uint i = meta.x + tid; i < meta.y; i += 256) {
        ulong2 key = address_suffix(keys[i], p.suffix_bits);
        F weight = weights[i];
        sums[0].add(weight);
        sums[1].fmadd(weight, address_from_u128<F>(key));
        sums[2].fmadd(weight, F::from_u64(key.x));
    }
    for (uint k = 0; k < 3; k++) {
        Acc sum = jolt::threadgroup_merge(sums[k], scratch[k], lane, simdgroup, 8, 32);
        if (tid == 0) cache[3 * group + k] = sum.reduce();
    }
    if (tid == 0) valid[group] = 1;
}


#if ADDRESS_SELECTED
constant uint ADDRESS_LOCAL_BINS = ADDRESS_BINS / 2;
constant uint ADDRESS_ACC_WORDS = 8;

// Each job has at most 65,536 rows and emits at most one canonical value
// per row and histogram lane. Every independent radix-2^16 digit sum is
// therefore <= 65,536 * 65,535 < 2^32, with no atomic carry dependency.
template <typename F, uint LocalBins = ADDRESS_LOCAL_BINS>
inline void address_radix16_add(threadgroup metal::atomic_uint* bins, uint field, F value) {
    uint local = (field / ADDRESS_BINS) * LocalBins + field % LocalBins;
    for (uint limb = 0; limb < 4; limb++) {
        metal::atomic_fetch_add_explicit(&bins[8 * local + 2 * limb], value.limb[limb] & 65535u, metal::memory_order_relaxed);
        metal::atomic_fetch_add_explicit(&bins[8 * local + 2 * limb + 1], value.limb[limb] >> 16, metal::memory_order_relaxed);
    }
}

template <uint C>
inline jolt::Fp128<C> address_radix16_reduce(threadgroup metal::atomic_uint* bins, uint field, jolt::Fp128<C>) {
    using F = jolt::Fp128<C>;
    uint4 low;
    ulong carry = 0;
    for (uint limb = 0; limb < 4; limb++) {
        uint a = metal::atomic_load_explicit(&bins[8 * field + 2 * limb], metal::memory_order_relaxed);
        uint b = metal::atomic_load_explicit(&bins[8 * field + 2 * limb + 1], metal::memory_order_relaxed);
        ulong total = ulong(a) + (ulong(b) << 16) + carry;
        low[limb] = uint(total);
        carry = total >> 32;
    }
    // The exact sum is below 2^144, so carry <= 65,535 and carry*C fits u64.
    return F{jolt::fp128_detail::fold2_canonicalize<C>(low, 0)} + F::from_u64(carry * C);
}
#else
constant uint ADDRESS_LOCAL_BINS = ADDRESS_BINS;
constant uint ADDRESS_ACC_WORDS = 5;
#endif

// Every lane calls this helper at a converged emission site. A uniform bin
// needs at most 32 canonical terms, within SumAccumulator's exact capacity.
template <typename F, uint RadixBins = ADDRESS_LOCAL_BINS>
inline void address_emit(threadgroup metal::atomic_uint* bins, uint field,
    F value, bool present, bool uniform_bin, ushort lane, bool radix16 = ADDRESS_SELECTED != 0) {
#if ADDRESS_UNIFORM_SIMD
    if (uniform_bin) {
        if (metal::simd_any(present)) {
            auto sum = jolt::SumAccumulator<F>::zero();
            sum.add(present ? value : F::zero());
            sum = jolt::simd_merge(sum, 32);
            if (lane == 0) {
#if ADDRESS_SELECTED
                if (radix16) address_radix16_add<F, RadixBins>(bins, field, sum.reduce());
                else address_atomic_add(bins, field, sum.reduce());
#else
                address_atomic_add(bins, field, sum.reduce());
#endif
            }
        }
        return;
    }
#endif
    if (present) {
#if ADDRESS_SELECTED
        if (radix16) address_radix16_add<F, RadixBins>(bins, field, value);
        else address_atomic_add(bins, field, value);
#else
        address_atomic_add(bins, field, value);
#endif
    }
}

// Test-only instantiation: stress the full per-job digit bound independently
// of class coalescing and the equality weights selected by a proof fixture.
template <typename F>
kernel void address_accumulator_oracle(device const F* input [[buffer(0)]],
    device F* output [[buffer(1)]], constant uint& count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup metal::atomic_uint bins[ADDRESS_ACC_WORDS];
    if (tid < ADDRESS_ACC_WORDS) metal::atomic_store_explicit(&bins[tid], 0u, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += 256)
        address_emit(bins, 0u, input[i], true, false, lane);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0) {
#if ADDRESS_SELECTED
        output[0] = address_radix16_reduce(bins, 0u, F::zero());
#else
        output[0] = address_atomic_reduce(bins, 0u, F::zero());
#endif
    }
}

inline bool address_histogram_choice(device const ulong2* keys,
    constant AddressParams& p, AddressJob job, ushort lane) {
    uint groups = (job.end - job.start + 31) / 32;
    bool uniform = true;
    for (uint sample = 0; sample < 3; sample++) {
        uint block = sample == 0 ? 0 : (sample == 1 ? groups / 2 : groups - 1);
        uint offset = block * 32 + lane;
        bool live = offset < job.end - job.start;
        uint chunk = 0;
        if (live) chunk = address_chunk(keys[job.start + offset], p.suffix_bits);
        uint first = metal::simd_broadcast_first(chunk);
        uniform &= metal::simd_all(!live || chunk == first);
    }
    return !uniform;
}

// A RAF job fills lanes 0..2 and its suffix outputs follow them, all from
// one visit of each row. `Half` keeps half of the bins per threadgroup: two
// groups then visit the job, and each takes the rows whose bin it owns.
template <typename F, bool Radix16, uint Lanes = ADDRESS_JOB_LANES, bool Half = false>
inline void address_histogram_impl(
    device const uint2* records, device F* weights, device const ulong2* keys,
    device const uint4* metadata, device const AddressJob* jobs,
    device F* partials, constant AddressParams& p, device const F* previous,
    uint group, uint job_index, uint tid, ushort lane,
    threadgroup metal::atomic_uint* bins) {
    constexpr bool use_radix = Radix16;
    AddressJob job = jobs[job_index];
    constexpr uint local_bins = Half ? ADDRESS_BINS / 2 : ADDRESS_BINS;
    uint words = use_radix ? 8 : 5;
    uint first_bin = Half ? (group % 2) * local_bins : 0;
    for (uint i = tid; i < Lanes * local_bins * words; i += 256)
        metal::atomic_store_explicit(&bins[i], 0, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint offset = 0; offset < job.end - job.start; offset += 256) {
        bool live = tid < job.end - job.start - offset;
        bool active = false;
        ulong2 key = ulong2(0);
        F weight = F::zero();
        if (live) {
            uint i = job.start + offset + tid;
            // Only a job of the cached class reads its rows' cache records.
            bool cached = false;
            if (job.cached) {
                uint cache = records[i].y;
                cached = cache != 0xffffffffu && address_cached(metadata[cache].z, p);
            }
            active = !cached;
            if (active || (job.emit_raf && p.condense)) {
                key = keys[i];
#if ADDRESS_SELECTED
                bool owns_bin = !Half || address_chunk(key, p.suffix_bits) / local_bins == group % 2;
                active = active && owns_bin;
                if (owns_bin) {
#endif
                weight = weights[i];
                // RAF jobs uniquely update even cached representatives: later
                // phases can leave the cache and need their condensed weights.
                if (job.emit_raf && p.condense) {
                    weight = weight * previous[address_chunk(key, p.previous_shift)];
                    weights[i] = weight;
                }
#if ADDRESS_SELECTED
                }
#endif
            }
        }
        uint chunk = address_chunk(key, p.suffix_bits);
        bool uniform_bin = false;
#if ADDRESS_UNIFORM_SIMD
        bool full = metal::simd_all(active);
        uint first_chunk = metal::simd_broadcast_first(chunk);
        bool same_chunk = metal::simd_all(chunk == first_chunk);
        uniform_bin = full && same_chunk;
#endif
        ulong2 suffix = address_suffix(key, p.suffix_bits);
        ulong2 operands = address_operands(suffix);
        if (Lanes >= ADDRESS_RAF_LANES && job.emit_raf) {
            address_emit<F, local_bins>(bins, chunk, weight, active, uniform_bin, lane, use_radix);
            if (!job.raf_flag) {
                bool present = active && operands.x != 0;
                F value = present ? mul_u64(weight, operands.x) : F::zero();
                address_emit<F, local_bins>(bins, ADDRESS_BINS + chunk, value, present, uniform_bin, lane, use_radix);
                present = active && operands.y != 0;
                value = present ? mul_u64(weight, operands.y) : F::zero();
                address_emit<F, local_bins>(bins, 2 * ADDRESS_BINS + chunk, value, present, uniform_bin, lane, use_radix);
            } else {
                bool present = active && (suffix.x || suffix.y);
                F value = present ? weight * address_from_u128<F>(suffix) : F::zero();
                address_emit<F, local_bins>(bins, ADDRESS_BINS + chunk, value, present, uniform_bin, lane, use_radix);
                present = active && p.canonical && (p.upper_bits == 0 || suffix.y == address_mask(p.upper_bits));
                address_emit<F, local_bins>(bins, 2 * ADDRESS_BINS + chunk, weight, present, uniform_bin, lane, use_radix);
            }
        }
        uint first_suffix = job.emit_raf ? ADDRESS_RAF_LANES : 0;
        for (uint k = first_suffix; k < metal::min(first_suffix + job.suffix_count, Lanes); k++) {
            ulong scalar = active ? address_scalar(job.opcodes[k], suffix, operands, p.suffix_bits) : 0;
            bool present = active && scalar != 0;
            F value = present ? (scalar == 1 ? weight : mul_u64(weight, scalar)) : F::zero();
            address_emit<F, local_bins>(bins, k * ADDRESS_BINS + chunk, value, present, uniform_bin, lane, use_radix);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = tid; i < ADDRESS_JOB_LANES * local_bins; i += 256) {
        uint output = job_index * ADDRESS_JOB_LANES * ADDRESS_BINS
            + (i / local_bins) * ADDRESS_BINS + first_bin + i % local_bins;
#if ADDRESS_SELECTED
        partials[output] = i >= Lanes * local_bins ? F::zero()
            : use_radix ? address_radix16_reduce(bins, i, F::zero())
            : address_atomic_reduce(bins, i, F::zero());
#else
        partials[output] = address_atomic_reduce(bins, i, F::zero());
#endif
    }
}

template <typename F>
kernel void address_histogram(
    device const uint2* records [[buffer(0)]], device F* weights [[buffer(1)]],
    device const ulong2* keys [[buffer(2)]],
    device const uint4* metadata [[buffer(3)]], device const AddressJob* jobs [[buffer(4)]],
    device F* partials [[buffer(5)]], constant AddressParams& p [[buffer(6)]],
    device const F* previous [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup metal::atomic_uint bins[ADDRESS_JOB_LANES * ADDRESS_BINS * 5];
    address_histogram_impl<F, false>(records, weights, keys, metadata, jobs,
        partials, p, previous, group, group, tid, lane, bins);
}

#if ADDRESS_SELECTED
template <typename F>
kernel void address_histogram_classify(device const ulong2* keys [[buffer(0)]],
    device const AddressJob* jobs [[buffer(1)]], constant AddressParams& p [[buffer(2)]],
    device uint* choices [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (tid >= 32) return;
    bool radix = address_histogram_choice(keys, p, jobs[group], lane);
    if (tid == 0) choices[group] = uint(radix);
}

template <typename F, bool Radix16, uint Lanes = ADDRESS_JOB_LANES, bool Half = false>
kernel void address_histogram_selected(
    device const uint2* records [[buffer(0)]], device F* weights [[buffer(1)]],
    device const ulong2* keys [[buffer(2)]],
    device const uint4* metadata [[buffer(3)]], device const AddressJob* jobs [[buffer(4)]],
    device F* partials [[buffer(5)]], constant AddressParams& p [[buffer(6)]],
    device const F* previous [[buffer(7)]], device const uint* choices [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    uint job_index = Half ? group / 2 : group;
    if ((choices[job_index] != 0) != Radix16) return;
    if (Radix16) {
        AddressJob job = jobs[job_index];
        uint lanes = (job.emit_raf ? ADDRESS_RAF_LANES : 0) + job.suffix_count;
        if (Half ? lanes <= ADDRESS_NARROW_LANES : lanes != Lanes) return;
    }
    // Up to ADDRESS_NARROW_LANES radix lanes keep all bins in one group's
    // 8 KiB per lane; wider jobs halve the bins. The partial buffer has every
    // logical output slot, with unused slots explicitly zeroed.
    constexpr uint local_bins = Half ? ADDRESS_BINS / 2 : ADDRESS_BINS;
    threadgroup metal::atomic_uint bins[Lanes * local_bins * (Radix16 ? 8 : 5)];
    address_histogram_impl<F, Radix16, Lanes, Half>(records, weights, keys, metadata, jobs,
        partials, p, previous, group, job_index, tid, lane, bins);
}
#endif

// `sources[starts[lane]..starts[lane + 1]]` are the partial histograms of
// this window that the output lane sums, listed by the host.
template <typename F>
kernel void address_combine(
    device const uint* starts [[buffer(0)]], device const uint* sources [[buffer(1)]],
    device const F* partials [[buffer(2)]], device F* output [[buffer(3)]],
    constant uint& first [[buffer(4)]], constant AddressParams& p [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.output_lanes * ADDRESS_BINS) return;
    uint lane = i / ADDRESS_BINS, bin = i % ADDRESS_BINS;
    F sum = first ? F::zero() : output[i];
    for (uint source = starts[lane]; source < starts[lane + 1]; source++)
        sum = sum + partials[sources[source] * ADDRESS_BINS + bin];
    output[i] = sum;
}

template <typename F>
kernel void address_cache_finish(
    device const uint4* metadata [[buffer(0)]], device const F* cache [[buffer(1)]],
    device F* output [[buffer(2)]], constant AddressCacheOutputs& outputs [[buffer(3)]],
    constant AddressParams& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    if (outputs.lanes[group] == 0xffffffffu || (group == 2 && (!p.canonical || p.upper_bits != 0))) return;
    using Acc = jolt::Accumulator<F>;
    threadgroup Acc scratch[32];
    Acc sum = Acc::zero();
    uint value = group == 1 ? 1 : (group == 4 ? 2 : 0);
    for (uint i = tid; i < p.caches; i += 256)
        if (address_cached(metadata[i].z, p)) sum.add(cache[3 * i + value]);
    Acc total = jolt::threadgroup_merge(sum, scratch, lane, simdgroup, 8, 32);
    if (tid == 0) {
        uint i = outputs.lanes[group] * ADDRESS_BINS;
        output[i] = output[i] + total.reduce();
    }
}
