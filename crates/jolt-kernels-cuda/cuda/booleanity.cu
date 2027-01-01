#include "booleanity.cuh"
#include <jolt/field/accum.cuh>
#include "jolt/buckets.cuh"
#include "jolt/one_hot.cuh"
#include "jolt/rounds.cuh"

namespace booleanity {
__device__ unsigned tid() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Both branches skip digit zero of the instruction and bytecode columns,
// the only columns hot on every cycle. The host's checked_masses owns those
// buckets: it recovers them from total mass one, which covers implicit
// padding, or zeroes them where Akita omits digit zero.
template<class F>
__device__ void scatter(jolt::HotRows rows, jolt::Chunks chunks,
                        jolt::RoundEq<F> eq, unsigned stripes, uint64_t *sums) {
    const unsigned step = blockDim.x * gridDim.x;
    const unsigned buckets = chunks.columns() << chunks.bits;
    if constexpr (F::LIMBS == 2) {
        if (chunks.bits == 4 && chunks.instruction == 32 && buckets <= 48*16 &&
            blockDim.x <= 128) {
            // Eight passes give at most 1024 contributions per shared
            // bucket. Three 22-bit digits per limb fit u32 atomics.
            __shared__ unsigned bins[6*48*16];
            for (unsigned i = threadIdx.x; i < 6*buckets; i += blockDim.x) bins[i] = 0;
            __syncthreads();
            for (uint64_t t = tid(); t < rows.live; t += step) {
                const F weight = eq(t);
                auto add = [&](unsigned key) {
#pragma unroll
                    for (int i = 0; i < 6; ++i)
                        atomicAdd(bins + key + i*buckets,
                                  unsigned(weight.w[i/3] >> (22*(i%3))) & 0x3fffffu);
                };
                const auto packed = jolt::lookup_index(rows.lookup, t);
#pragma unroll
                for (unsigned part = 0; part < 2; ++part) {
                    const uint64_t limb = uint64_t(packed >> (64*part));
                    if (!limb) continue;
#pragma unroll 4
                    for (unsigned col = 0; col < 16; ++col) {
                        const unsigned digit = unsigned(limb >> (4*col)) & 15;
                        if (digit) add(16*(31 - 16*part - col) + digit);
                    }
                }
                for (unsigned col = 32; col < chunks.columns(); ++col) {
                    const auto digit = rows.get(chunks, col, t);
                    if (digit.hot && (digit.value || col >= 32 + chunks.bytecode))
                        add(16*col + digit.value);
                }
            }
            __syncthreads();
            auto *out = reinterpret_cast<unsigned long long *>(sums);
            const unsigned offset = (blockIdx.x & (stripes - 1)) * buckets;
            for (unsigned i = threadIdx.x; i < buckets; i += blockDim.x) {
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const auto *p = bins + i + 3*j*buckets;
                    const uint64_t middle = p[buckets];
                    const uint64_t lo = p[0] + ((middle & 1023) << 22);
                    const uint64_t hi = (middle >> 10) + (uint64_t(p[2*buckets]) << 12);
                    auto *dst = out + offset + i + 2*j*buckets*stripes;
                    if (lo) atomicAdd(dst, lo);
                    if (hi) atomicAdd(dst + buckets*stripes, hi);
                }
            }
            return;
        }
    }
    const unsigned offset = ((tid() / 32) & (stripes - 1)) * buckets;
    for (uint64_t t = tid(); t < rows.live; t += step) {
        const F weight = eq(t);
        for (unsigned col = 0; col < chunks.columns(); ++col) {
            const auto digit = rows.get(chunks, col, t);
            if (!digit.hot || (digit.value == 0 && col < chunks.instruction + chunks.bytecode)) continue;
            const unsigned key = offset + (col << chunks.bits) + digit.value;
            jolt::bucket_add_grouped(sums + key, weight, buckets * stripes);
        }
    }
}

template<class F>
__device__ void reduce(const uint64_t *sums, unsigned buckets, unsigned stripes, F *out) {
    const unsigned k = tid();
    if (k >= buckets) return;
    uint64_t parts[2*F::LIMBS]{};
    for (unsigned stripe = 0; stripe < stripes; ++stripe) {
#pragma unroll
        for (int i = 0; i < 2*F::LIMBS; ++i)
            parts[i] += sums[(i*stripes + stripe)*buckets + k];
    }
    out[k] = jolt::bucket_sum<F>(parts);
}

template<class F>
__device__ void squares(const F *branches, const F *gamma, F *dst) {
    const unsigned i = tid();
    if (i >= 32*256) return;
    const unsigned col = i/256;
    const F *table = branches + 16*col;
    const F lo = table[i & 15];
    const F delta = table[(i >> 4) & 15] - lo;
    dst[i] = delta * delta;
    if (i%256 < 16) dst[32*256 + 16*col + (i & 15)] = lo * (lo - gamma[col]);
}

template<bool NEED_ONE, class F>
__device__ void pair_samples(const jolt::Selectors<F> &s, unsigned t, unsigned active,
                             F &constant, F &leading, F &one) {
    jolt::SelectorSum<F> q0{}, qinf{}, q1{};
    for (unsigned part = 0; part < 2; ++part) {
        jolt::LookupPair bits(s.rows, t, part);
#pragma unroll 4
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned col = part*16+i;
            if (col >= active) break;
            const unsigned lo = unsigned(bits.lo >> (60-4*i)) & 15;
            const unsigned hi = unsigned(bits.hi >> (60-4*i)) & 15;
            const F *nodes = s.dst + 32*256 + 16*col;
            q0.add(nodes[lo]);
            qinf.add(s.dst[256*col + 16*hi + lo]);
            if constexpr (NEED_ONE) q1.add(nodes[hi]);
        }
    }
    constant = F::reduce_scalar(q0.limbs);
    leading = F::reduce_scalar(qinf.limbs);
    if constexpr (NEED_ONE) one = F::reduce_scalar(q1.limbs);
}

// Gruen recovers q(1) unless the linear equality factor vanishes there.
template<bool NEED_ONE, bool TILED, class F>
__device__ void cycle(jolt::Selectors<F> selectors, const F *gamma, unsigned active,
                      jolt::RoundEq<F> eq, F *partials,
                      typename jolt::Octet<F>::template Scratch<3> *tile = nullptr) {
    unsigned t = tid();
    F constant{}, leading{}, one{};
    jolt::Accumulator<F> q0{}, qinf{}, q1{};
    auto accumulate = [&](unsigned col, F lo, F hi) {
        if (col >= active) return;
        const F rho = gamma[col];
        const F delta = hi - lo;
        q0.add_product(lo, lo - rho);
        qinf.add_product(delta, delta);
        if constexpr (NEED_ONE) q1.add_product(hi, hi - rho);
    };
    auto group = [&](unsigned col, const F (&lo)[4], const F (&hi)[4]) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) accumulate(col+i, lo[i], hi[i]);
    };
    if constexpr (TILED) {
        jolt::Octet<F> octet(selectors);
        auto &scratch = *tile;
        octet.template instructions<2>(scratch.tile, [&](unsigned col, const F (&lo)[2], const F (&hi)[2]) {
            accumulate(col, lo[0], hi[0]);
            accumulate(col+1, lo[1], hi[1]);
        });
        F lanes[3] = {q0.reduce(), qinf.reduce(), NEED_ONE ? q1.reduce() : F{}};
        octet.restore(scratch.totals, lanes);
        constant = lanes[0];
        leading = lanes[1];
        one = lanes[2];
        q0 = {};
        qinf = {};
        q1 = {};
        for (unsigned col = 32; col < selectors.chunks.columns(); ++col) {
            F lo, hi;
            octet.tail(col, lo, hi);
            if (octet.owner) accumulate(col, lo, hi);
        }
        t = octet.owner ? octet.pair : selectors.len;
    } else if (t < selectors.len / 2) {
        unsigned col = 0;
        if (selectors.mode == jolt::pairs) {
            pair_samples<NEED_ONE>(selectors, t, active, constant, leading, one);
            col = 32;
        } else if (selectors.narrow()) {
            selectors.narrow_groups(t, group);
            col = 32;
        } else if (selectors.grouped()) {
            for (; col < selectors.chunks.instruction; col += 4) {
                F lo[4]{}, hi[4]{};
                selectors.instruction_four(col, 2*t, lo);
                selectors.instruction_four(col, 2*t+1, hi);
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) accumulate(col + i, lo[i], hi[i]);
            }
        }
        for (; col < selectors.chunks.columns(); ++col) {
            accumulate(col, selectors.value(col, 2*t), selectors.value(col, 2*t+1));
        }
    }
    if (t < selectors.len / 2) {
        const F weight = eq(t);
        constant = (constant + q0.reduce()) * weight;
        leading = (leading + qinf.reduce()) * weight;
        if constexpr (NEED_ONE) one = (one + q1.reduce()) * weight;
    }
    jolt::partial(constant, 0, partials);
    jolt::partial(leading, 1, partials);
    // The worker reduces all three columns and drops the third unless NEED_ONE.
    if constexpr (NEED_ONE) jolt::partial(one, 2, partials);
    else if (!threadIdx.x) partials[2*gridDim.x + blockIdx.x] = F{};
}
}

#define BOOLEANITY(F, suffix)                                                             \
extern "C" __global__ void booleanity_clear__##suffix(uint32_t slots, uint64_t *sums) {   \
    const unsigned t = booleanity::tid();                                                 \
    if (t < slots) sums[t] = 0;                                                           \
}                                                                                         \
extern "C" __global__ void booleanity_scatter__##suffix(                                  \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,    \
    uint32_t instruction, uint32_t bytecode, uint32_t ram, uint32_t bits, const F *eq,    \
    uint32_t log_width, uint32_t stripes, uint64_t *sums) {                               \
    booleanity::scatter(jolt::HotRows{lookup, pc, mapped, live},                          \
                         jolt::Chunks{instruction, bytecode, ram, bits},                  \
                         jolt::RoundEq<F>{eq, eq + (1u << log_width), log_width},         \
                         stripes, sums);                                                  \
}                                                                                         \
extern "C" __global__ void booleanity_reduce__##suffix(                                   \
    const uint64_t *sums, uint32_t buckets, uint32_t stripes, F *out) {                   \
    booleanity::reduce(sums, buckets, stripes, out);                                      \
}                                                                                         \
extern "C" __global__ void booleanity_squares__##suffix(                                  \
    const F *branches, const F *gamma, F *dst) {                                          \
    booleanity::squares(branches, gamma, dst);                                             \
}                                                                                         \
extern "C" __global__ void __launch_bounds__(256) booleanity_tile__##suffix(                \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,      \
    uint32_t bytecode, uint32_t ram, const F *branches, F *dst, uint32_t pairs,             \
    uint32_t width, uint32_t mode, const F *gamma, uint32_t active, uint32_t need_one,      \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer, F *partials) {         \
    __shared__ jolt::Octet<F>::Scratch<3> scratch;                                          \
    const jolt::Selectors<F> s{{lookup,pc,mapped,live},{32,bytecode,ram,4},                 \
                                branches,nullptr,dst,2*pairs,width,mode,F{}};               \
    const jolt::RoundEq<F> w{eq + inner, eq + outer, log_width};                            \
    if (need_one) booleanity::cycle<true,true>(s,gamma,active,w,partials,&scratch);         \
    else booleanity::cycle<false,true>(s,gamma,active,w,partials,&scratch);                 \
}                                                                                           \
extern "C" __global__ void booleanity_cycle__##suffix(                                    \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,    \
    uint32_t instruction, uint32_t bytecode, uint32_t ram, uint32_t bits,                 \
    const F *branches, const F *src, F *dst, uint32_t pairs, uint32_t width,              \
    uint32_t mode, F r, const F *gamma, uint32_t active, uint32_t need_one,               \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer, F *partials) {       \
    const jolt::Selectors<F> selectors{{lookup, pc, mapped, live},                        \
                                       {instruction, bytecode, ram, bits},                \
                                       branches, src, dst, 2*pairs, width, mode, r};      \
    const jolt::RoundEq<F> weights{eq + inner, eq + outer, log_width};                    \
    if (need_one) booleanity::cycle<true,false>(selectors, gamma, active, weights, partials);   \
    else booleanity::cycle<false,false>(selectors, gamma, active, weights, partials);           \
}

BOOLEANITY(jolt::Bn254Fr, bn254_fr)
BOOLEANITY(jolt::Fp128, fp128)
