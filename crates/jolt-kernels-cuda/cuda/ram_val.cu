#include "ram_val.cuh"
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
struct Trace {
    const uint8_t *rows;
    unsigned live;
    uint64_t lowest;
    unsigned words;
    const F *address;
    unsigned log_width;
    bool invalid{};

    __device__ Row<F> read(uint64_t i) {
        Row<F> row{};
        if (i >= live) return row;
        const auto &raw = reinterpret_cast<const jolt::TraceRow *>(rows)[i];
        const auto access = jolt::ram_word(raw, lowest, words);
        invalid |= access.invalid;
        if (access.mapped) {
            const unsigned width = 1u << log_width;
            row.ra = address[access.word & (width-1)] * address[width + (access.word >> log_width)];
        }
        // RamInc is defined on stores even when their address is unmapped.
        if (raw.store()) {
            const uint64_t a = raw.ram_read_value(), b = raw.ram_write_value();
            row.inc = a <= b ? F::from_u64(b-a) : -F::from_u64(a-b);
        }
        return row;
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

template<class F>
struct Lt {
    const F *table;
    unsigned high, log_low;

    __device__ F read(uint64_t i) const {
        if (!log_low) return table[i];
        const unsigned upper = i >> log_low;
        const unsigned lower = i & ((1u << log_low)-1);
        return table[upper] + table[high+upper] * table[2*high+lower];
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

template<class F>
__device__ void native(Trace<F> src, Lt<F> lt, F *out) {
    const uint64_t i = 2ull * (blockIdx.x * blockDim.x + threadIdx.x);
    const auto a = src.read(i);
    const auto b = src.read(i+1);
    samples(i, a, b, lt, out);
    jolt::partial(src.invalid ? F::from_u64(1) : F{}, 3, out);
}

template<class F, class Source>
__device__ void bind(Source src, Lt<F> lt, F r, unsigned gather, F *dst, F *out) {
    const uint64_t i = 2ull * (blockIdx.x * blockDim.x + threadIdx.x);
    Row<F> rows[2]{};
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const uint64_t k = 2*(i+j);
        if (k < src.live) {
            const auto a = src.read(k);
            rows[j] = a.bind(src.read(k+1), r);
            dst[k] = rows[j].inc;
            dst[k+1] = rows[j].ra;
        }
    }
    if (!gather) samples(i, rows[0], rows[1], lt, out);
}
}

#define RAM_VAL(F, suffix)                                                                 \
extern "C" __global__ void val_native__##suffix(                                           \
    const uint8_t *rows, unsigned live, uint64_t lowest, unsigned words,                   \
    const F *address, unsigned width, const F *lt, unsigned high, unsigned low, F *out) { \
    val::native<F>({rows, live, lowest, words, address, width}, {lt, high, low}, out);      \
}                                                                                         \
extern "C" __global__ void val_first__##suffix(                                            \
    const uint8_t *rows, unsigned live, uint64_t lowest, unsigned words,                   \
    const F *address, unsigned width, const F *lt, unsigned high, unsigned low,            \
    F r, unsigned gather, F *dst, F *out) {                                                \
    val::bind(val::Trace<F>{rows, live, lowest, words, address, width},                    \
              val::Lt<F>{lt, high, low}, r, gather, dst, out);                             \
}                                                                                         \
extern "C" __global__ void val_bind__##suffix(                                             \
    const F *src, unsigned live, const F *lt, unsigned high, unsigned low,                 \
    F r, unsigned gather, F *dst, F *out) {                                                \
    val::bind(val::Dense<F>{src, live}, val::Lt<F>{lt, high, low}, r, gather, dst, out);   \
}                                                                                         \
extern "C" __global__ void val_reduce__##suffix(                                           \
    const F *partials, unsigned blocks, F *out) {                                          \
    jolt::reduce(partials, blocks, out);                                                   \
}

RAM_VAL(jolt::Bn254Fr, bn254_fr)
RAM_VAL(jolt::Fp128, fp128)
