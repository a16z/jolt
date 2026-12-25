#include "value.cuh"
#include "jolt/ram.cuh"
#include "jolt/rounds.cuh"

namespace val {
template<class F>
struct Row {
    F inc, ra;

    __device__ Row bind(Row b, F r) const {
        return {inc + r * (b.inc - inc), ra + r * (b.ra - ra)};
    }
};

template<class F>
__device__ F increment(uint64_t before, uint64_t after) {
    return before <= after ? F::from_u64(after-before) : -F::from_u64(before-after);
}

template<class F>
struct RamTrace {
    jolt::TraceRows rows;
    unsigned live;
    uint64_t lowest;
    unsigned words;
    const F *address;
    unsigned log_width;
    bool invalid{};

    __device__ Row<F> read(uint64_t i) {
        Row<F> row{};
        if (i >= live) return row;
        const auto &raw = rows[i];
        const auto access = jolt::ram_word(raw, lowest, words);
        invalid |= access.invalid;
        if (access.mapped)
            row.ra = jolt::RoundEq<F>{address, address + (1u << log_width), log_width}(access.word);
        // RamInc is defined on stores even when their address is unmapped.
        if (raw.store()) row.inc = increment<F>(raw.ram_read_value(), raw.ram_write_value());
        return row;
    }
};

template<class F>
struct RegisterTrace {
    jolt::TraceRows rows;
    unsigned live;
    const uint8_t *destinations;
    unsigned words;
    const F *address;
    bool invalid{};

    __device__ Row<F> read(uint64_t i) {
        if (i >= live) return {};
        const auto &raw = rows[i];
        const unsigned id = destinations ? destinations[i] : raw.rd_index();
        if (id == (destinations ? UINT8_MAX : UINT32_MAX)) return {};
        if (id >= words) {
            invalid = true;
            return {};
        }
        return {increment<F>(raw.rd_pre_value(), raw.rd_write_value()), address[id]};
    }
};

template<class F>
struct Dense {
    const F *src;
    unsigned live;

    __device__ Row<F> read(uint64_t i) const {
        if (i >= live) return {};
        return {src[2*i], src[2*i+1]};
    }
};

// At a Boolean index each next more significant bit either selects
// p * LT or p + (1 - p) * LT for the suffix already evaluated.
template<class F>
__device__ void init_lt(const F *point, unsigned log_t, unsigned first,
                        unsigned high, unsigned log_low, F lt_offset, F *table) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned top = log_t - log_low;
    if (i < high) {
        F lt{}, eq = F::from_u64(1);
        for (unsigned j = 0; j < top; ++j) {
            const F p = point[top-1-j];
            const bool one = ((first+i) >> j) & 1;
            lt = one ? p*lt : (lt+p)-p*lt;
            eq = one ? eq*p : eq-eq*p;
        }
        table[i] = lt_offset + lt;
        table[high+i] = eq;
    }
    if (i < (1u << log_low)) {
        F lt{};
        for (unsigned j = 0; j < log_low; ++j) {
            const F p = point[log_t-1-j];
            lt = (i >> j) & 1 ? p*lt : (lt+p)-p*lt;
        }
        table[2*high+i] = lt;
    }
}

// Keeping bound values at the left endpoints makes every pair disjoint.
// The final low bind folds its scalar into every high base in parallel.
template<class F>
__device__ void bind_lt(F *table, unsigned high, unsigned low, unsigned terms,
                        unsigned log_low, unsigned stride, F r) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= terms) return;
    F *base = table + 2*high;
    if (stride == 1) {
        const F x = base[0] + r * (base[low/2] - base[0]);
        table[i] = table[i] + table[high+i] * x;
    } else {
        F *a = (log_low ? base : table) + i*stride;
        *a = *a + r * (a[stride/2] - *a);
    }
}

template<class F>
struct Lt {
    const F *table;
    unsigned high, log_low, stride;

    __device__ F read(uint64_t i) const {
        if (!log_low) return table[i*stride];
        const unsigned upper = i >> log_low;
        const unsigned lower = i & ((1u << log_low)-1);
        return table[upper] + table[high+upper] * table[2*high+lower*stride];
    }
};

template<class F>
__device__ void samples(uint64_t i, Row<F> a, Row<F> b, Lt<F> lt, F *out) {
    F s0{}, s2{}, s3{};
    uint64_t any = 0;
#pragma unroll
    for (unsigned j = 0; j < F::LIMBS; ++j) any |= a.inc.w[j] | b.inc.w[j];
    if (any) {
        const F x = lt.read(i), y = lt.read(i+1);
        const F di = b.inc-a.inc, da = b.ra-a.ra, dl = y-x;
        const F i2 = b.inc+di, a2 = b.ra+da, l2 = y+dl;
        s0 = a.inc * a.ra * x;
        s2 = i2 * a2 * l2;
        s3 = (i2+di) * (a2+da) * (l2+dl);
    }
    jolt::partial(s0, 0, out);
    jolt::partial(s2, 1, out);
    jolt::partial(s3, 2, out);
}

template<class F, class Source>
__device__ void native(Source src, Lt<F> lt, F *out) {
    const uint64_t i = 2ull * (blockIdx.x * blockDim.x + threadIdx.x);
    const auto a = src.read(i);
    const auto b = src.read(i+1);
    samples(i, a, b, lt, out);
    jolt::partial(src.invalid ? F::from_u64(1) : F{}, 3, out);
}

template<class F, class Source>
__device__ void bind(Source src, Lt<F> lt, F r, unsigned gather, F *dst, F *out,
                     const F *weights = nullptr, unsigned width = 2) {
    const uint64_t i = 2ull * (blockIdx.x * blockDim.x + threadIdx.x);
    Row<F> rows[2]{};
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const uint64_t k = width*(i+j);
        if (k < src.live) {
            if (width == 2) {
                const auto a = src.read(k);
                rows[j] = a.bind(src.read(k+1), r);
            } else {
                for (unsigned h = 0; h < width; ++h) {
                    const auto row = src.read(k+h);
                    rows[j].inc = rows[j].inc + weights[h] * row.inc;
                    rows[j].ra = rows[j].ra + weights[h] * row.ra;
                }
            }
            if (dst) {
                dst[2*(i+j)] = rows[j].inc;
                dst[2*(i+j)+1] = rows[j].ra;
            }
        }
        if (i+j < gather) {
            out[3*(i+j)] = rows[j].inc;
            out[3*(i+j)+1] = rows[j].ra;
            out[3*(i+j)+2] = lt.read(i+j);
        }
    }
    if (!gather) samples(i, rows[0], rows[1], lt, out);
}
}

#define VALUE(F, suffix)                                                                      \
extern "C" __global__ void val_lt__##suffix(                                                  \
    const F *weights, unsigned offset, unsigned log_t, unsigned first,                        \
    unsigned high, unsigned log_low, F lt_offset, F *table) {                                 \
    val::init_lt(weights+offset, log_t, first, high, log_low, lt_offset, table);              \
}                                                                                             \
extern "C" __global__ void val_lt_bind__##suffix(                                             \
    F *table, unsigned high, unsigned low, unsigned terms, unsigned log_low,                  \
    unsigned stride, F r) {                                                                   \
    val::bind_lt(table, high, low, terms, log_low, stride, r);                                \
}                                                                                             \
extern "C" __global__ void val_native__##suffix(                                              \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                          \
    unsigned live, uint64_t lowest, unsigned words,                                           \
    const F *address, unsigned log_width, const F *lt, unsigned high,                         \
    unsigned log_low, F *out) {                                                               \
    val::native<F>(val::RamTrace<F>{{slots, ids, tails}, live, lowest, words, address,        \
                                    log_width},                                               \
                   {lt, high, log_low, 1}, out);                                              \
}                                                                                             \
extern "C" __global__ void val_first__##suffix(                                               \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                          \
    unsigned live, uint64_t lowest, unsigned words,                                           \
    const F *address, unsigned log_width, const F *lt, unsigned high,                         \
    unsigned log_low, unsigned stride, F r, const F *weights, unsigned width,                 \
    unsigned store, unsigned gather, F *dst, F *out) {                                        \
    val::bind(val::RamTrace<F>{{slots, ids, tails}, live, lowest, words, address,             \
                               log_width},                                                    \
              val::Lt<F>{lt, high, log_low, stride}, r, gather, store ? dst : nullptr,        \
              out, weights, width);                                                           \
}                                                                                             \
extern "C" __global__ void val_reg_native__##suffix(                                          \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                          \
    unsigned live, const uint8_t *rd, unsigned words,                                         \
    const F *address, const F *lt, unsigned high, unsigned log_low, F *out) {                 \
    val::native<F>(val::RegisterTrace<F>{{slots, ids, tails}, live, rd, words, address},      \
                   {lt, high, log_low, 1}, out);                                              \
}                                                                                             \
extern "C" __global__ void val_reg_first__##suffix(                                           \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                          \
    unsigned live, const uint8_t *rd, unsigned words,                                         \
    const F *address, const F *lt, unsigned high, unsigned log_low, unsigned stride,          \
    F r, const F *weights, unsigned width, unsigned store, unsigned gather, F *dst,           \
    F *out) {                                                                                 \
    val::bind(val::RegisterTrace<F>{{slots, ids, tails}, live, rd, words, address},           \
              val::Lt<F>{lt, high, log_low, stride}, r, gather, store ? dst : nullptr,        \
              out, weights, width);                                                           \
}                                                                                             \
extern "C" __global__ void val_bind__##suffix(                                                \
    const F *src, unsigned live, const F *lt, unsigned high, unsigned log_low,                \
    unsigned stride, F r, unsigned gather, F *dst, F *out) {                                  \
    val::bind(val::Dense<F>{src, live}, val::Lt<F>{lt, high, log_low, stride},                \
              r, gather, dst, out);                                                           \
}                                                                                             \
extern "C" __global__ void val_reduce__##suffix(                                              \
    const F *partials, unsigned blocks, F *out) {                                             \
    jolt::reduce(partials, blocks, out);                                                      \
}

VALUE(jolt::Bn254Fr, bn254_fr)
VALUE(jolt::Fp128, fp128)
