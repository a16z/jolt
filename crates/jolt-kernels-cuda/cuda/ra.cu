#include "ra.cuh"
#include "jolt/one_hot.cuh"
#include "jolt/rounds.cuh"

namespace {
template<class F>
struct Quadratic {
    F zero, one, leading;

    __device__ F next() const {
        const F x = one + leading;
        return x + x - zero;
    }
};

template<class F>
__device__ Quadratic<F> product(F a, F b, F c, F d) {
    return {a * c, b * d, (b - a) * (d - c)};
}

template<class F>
__device__ void corners(const F *branches, F *dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ra::corners) return;
    const F *left = branches + 32*(i/ra::corner_table);
    dst[i] = left[(i >> 4) & 15] * left[16 + (i & 15)];
}

template<class F>
__device__ Quadratic<F> from_corners(const F *table, unsigned lo, unsigned hi) {
    const F zero = table[lo], one = table[hi];
    const F cross = table[(lo & 240) | (hi & 15)] + table[(hi & 240) | (lo & 15)];
    return {zero, one, zero + one - cross};
}

template<class F>
__device__ bool ram_four(const jolt::Selectors<F> &s, unsigned row, F (&v)[4]) {
    if (s.mode != jolt::lazy && s.mode != jolt::materialize) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) v[k] = s.value(k,row);
        return true;
    }
    const unsigned bits = s.chunks.bits;
    const unsigned mask = (1u << bits) - 1;
    bool active = false;
#pragma unroll 1
    for (unsigned i = 0; i < s.width; ++i) {
        const unsigned t = row*s.width + i;
        if (t >= s.rows.live) break;
        const uint32_t packed = s.rows.ram[t];
        if (!jolt::RamWord::mapped_in(packed)) continue;
        active = true;
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned digit = (jolt::RamWord::word_in(packed) >> ((3-k)*bits)) & mask;
            v[k] = v[k] + s.branches[((4*i+k) << bits) + digit];
        }
    }
    if (s.mode == jolt::materialize) {
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) s.dst[uint64_t(k)*s.len+row] = v[k];
    }
    return active;
}

template<class F, bool RAM = false, bool TILED = false>
__device__ void quartics(const jolt::Selectors<F> &s, unsigned active,
                         jolt::RoundEq<F> eq, F *out) {
    unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    F q[5]{};
    auto combine = [&](Quadratic<F> a, Quadratic<F> b) {
        // Each pair of selectors has a constant second difference. Extrapolate
        // its values at two and three before multiplying the two quadratics.
        q[0] = q[0] + a.zero * b.zero;
        q[1] = q[1] + a.one * b.one;
        q[4] = q[4] + a.leading * b.leading;
#pragma unroll
        for (unsigned i = 2; i < 4; ++i) {
            a = {a.one, a.next(), a.leading};
            b = {b.one, b.next(), b.leading};
            q[i] = q[i] + a.one * b.one;
        }
    };
    auto accumulate = [&](unsigned col, const F (&lo)[4], const F (&hi)[4]) {
        if (col / 4 >= active) return;
        combine(product(lo[0], hi[0], lo[1], hi[1]),
                product(lo[2], hi[2], lo[3], hi[3]));
    };
    if constexpr (TILED) {
        jolt::Octet<F> octet(s);
        __shared__ typename jolt::Octet<F>::template Scratch<5> scratch;
        octet.template instructions<4>(scratch.tile, accumulate);
        octet.restore(scratch.totals, q);
        pair = octet.owner ? octet.pair : s.len;
    } else if constexpr (RAM) {
        if (pair < s.len / 2) {
            F lo[4]{}, hi[4]{};
            const bool l = ram_four(s, 2*pair, lo);
            const bool h = ram_four(s, 2*pair+1, hi);
            if (l || h) accumulate(0, lo, hi);
            else pair = s.len;
        }
    } else if (s.mode == jolt::pairs && pair < s.len / 2) {
        for (unsigned part = 0; part < 2; ++part) {
            jolt::LookupPair bits(s.rows, pair, part);
#pragma unroll 1
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned group = 4*part + i;
                if (group >= active) break;
                const F *table = s.dst + group*2*ra::corner_table;
                const unsigned a = unsigned(bits.lo >> (48-16*i)) & 65535;
                const unsigned b = unsigned(bits.hi >> (48-16*i)) & 65535;
                combine(from_corners(table, a >> 8, b >> 8),
                        from_corners(table + ra::corner_table, a & 255, b & 255));
            }
        }
    } else if (s.narrow() && pair < s.len / 2) {
        s.narrow_groups(pair,accumulate);
    } else if (pair < s.len / 2) {
#pragma unroll 1
        for (unsigned col = 0; col < s.chunks.columns(); col += 4) {
            F lo[4]{}, hi[4]{};
            if (s.grouped()) {
                s.instruction_four(col, 2 * pair, lo);
                s.instruction_four(col, 2 * pair + 1, hi);
            } else {
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    lo[i] = s.value(col + i, 2 * pair);
                    hi[i] = s.value(col + i, 2 * pair + 1);
                }
            }
            accumulate(col, lo, hi);
        }
    }
    if (pair < s.len / 2) {
        const F weight = eq(pair);
#pragma unroll
        for (auto &value : q) value = value * weight;
    }
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) jolt::partial(q[i], i, out);
}

template<class F>
__device__ void ram(const jolt::Selectors<F> &s, jolt::RoundEq<F> eq, F *out) {
    const unsigned n = s.chunks.ram;
    if (n == 4) return quartics<F,true>(s, 1, eq, out);
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    F q[ra::max_ram_factors + 1]{};
    if (pair < s.len / 2) {
        const F weight = eq(pair);
#pragma unroll
        for (auto &value : q) value = weight;
#pragma unroll 1
        for (unsigned col = 0; col < n; ++col) {
            F t = s.value(col, 2 * pair);
            const F slope = s.value(col, 2 * pair + 1) - t;
#pragma unroll
            for (unsigned i = 0; i <= ra::max_ram_factors; ++i) {
                if (i <= n) q[i] = q[i] * (i == n ? slope : t);
                t = t + slope;
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i <= ra::max_ram_factors; ++i)
        if (i <= n) jolt::partial(q[i], i, out);
}
}

#define RA(F, suffix)                                                                   \
extern "C" __global__ void instruction_corners__##suffix(const F *branches, F *dst) {    \
    corners(branches, dst);                                                             \
}                                                                                       \
extern "C" __global__ void __launch_bounds__(256) instruction_tile__##suffix(               \
    const uint64_t *lookup, uint32_t live, uint32_t active, const F *branches, F *dst,      \
    uint32_t len, uint32_t width, uint32_t mode, const F *eq, uint32_t inner,               \
    uint32_t outer, uint32_t log_width, F *out) {                                           \
    const jolt::HotRows rows{lookup, nullptr, nullptr, live};                               \
    quartics<F,false,true>({rows,{32,0,0,4},branches,nullptr,dst,len,width,mode,F{}},       \
                            active, {eq+inner,eq+outer,log_width}, out);                    \
}                                                                                           \
extern "C" __global__ void instruction_ra__##suffix(                                     \
    const uint64_t *lookup, uint32_t live, uint32_t columns, uint32_t bits,             \
    uint32_t active, const F *branches, const F *src, F *dst, uint32_t len,             \
    uint32_t width, uint32_t mode, F r, const F *eq, uint32_t inner,                    \
    uint32_t outer, uint32_t log_width, F *out) {                                      \
    const jolt::HotRows rows{lookup, nullptr, nullptr, live};                           \
    const jolt::Chunks chunks{columns, 0, 0, bits};                                    \
    quartics<F>({rows, chunks, branches, src, dst, len, width, mode, r},                \
                active, {eq + inner, eq + outer, log_width}, out);                     \
}                                                                                      \
extern "C" __global__ void ram_virtual__##suffix(                                       \
    const uint32_t *words, uint32_t live, uint32_t columns, uint32_t bits,             \
    const F *branches, const F *src, F *dst, uint32_t len, uint32_t width,             \
    uint32_t mode, F r, const F *eq, uint32_t inner, uint32_t outer,                   \
    uint32_t log_width, F *out) {                                                      \
    const jolt::HotRows rows{nullptr, nullptr, words, live};                            \
    const jolt::Chunks chunks{0, 0, columns, bits};                                     \
    ram<F>({rows, chunks, branches, src, dst, len, width, mode, r},                     \
           {eq + inner, eq + outer, log_width}, out);                                  \
}

RA(jolt::Bn254Fr, bn254_fr)
RA(jolt::Fp128, fp128)
