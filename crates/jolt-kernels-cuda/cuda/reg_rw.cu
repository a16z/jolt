#include "reg_rw.cuh"
#include "jolt/rounds.cuh"
#include "jolt/trace_row.cuh"
#include <jolt/field/accum.cuh>

namespace reg {
using Row = jolt::TraceRow;
constexpr unsigned K = 128, ALL = 0xffffffffu;

__device__ unsigned thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ unsigned stride() { return 4*blockDim.x + 1; }

// The first K words initially hold the union of touched registers. The
// host replaces it with the packed column-to-register map for materialize.
__device__ void masks(const uint8_t *bytes, unsigned live, unsigned *out, uint8_t *rd) {
    __shared__ unsigned bits[4][3*K];
    const unsigned t = thread(), lane = t % 32;
    if (t - lane >= live) return;
    auto *tile = bits[threadIdx.x / 32];
    for (unsigned k = lane; k < 3*K; k += 32) tile[k] = 0;
    __syncwarp();
    const auto *rows = reinterpret_cast<const Row *>(bytes);
    unsigned ids[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    if (t < live) {
        ids[0] = rows[t].rs1_index();
        ids[1] = rows[t].rs2_index();
        ids[2] = rows[t].rd_index();
    }
    bool invalid = false;
#pragma unroll
    for (unsigned s = 0; s < 3; ++s) {
        unsigned id = ids[s];
        invalid |= id >= K && id != UINT32_MAX;
        unsigned same = __match_any_sync(ALL, id);
        if (id < K && __ffs(same) == lane + 1) tile[s*K + id] = same;
    }
    __syncwarp();
#pragma unroll
    for (unsigned k = lane; k < K; k += 32) {
        unsigned used = __ballot_sync(ALL, tile[k] | tile[k+K] | tile[k+2*K]);
        if (!lane && used) atomicOr(out + k/32, used);
    }
    for (unsigned k = lane; k < 3*K; k += 32) out[K + uint64_t(t / 32)*3*K + k] = tile[k];
    if (invalid) atomicOr(out + K/32, 1u);
    if (t < live) rd[t] = uint8_t(ids[2]);
}

template<class F>
__device__ F scaled(F a, uint64_t x) {
    jolt::SmallScalarAccumulator<F> sum{};
    sum.add_product(a, x);
    return sum.reduce();
}

template<class F>
__device__ F delta(F scale, const Row &row) {
    uint64_t a = row.rd_pre_value(), b = row.rd_write_value();
    return b >= a ? scaled(scale, b - a) : F{} - scaled(scale, a - b);
}

template<class F>
__device__ F select(unsigned mask, const F *weights) {
    F sum{};
    while (mask) {
        sum = sum + weights[__ffs(mask) - 1];
        mask &= mask - 1;
    }
    return sum;
}

template<class F>
__device__ F difference(unsigned mask, unsigned width, const F *weights) {
    unsigned half = (1u << width) - 1;
    return select((mask >> width) & half, weights) - select(mask & half, weights);
}

template<class F>
__device__ F at(const F *src, F r) {
    return src[0] + r * (src[2] - src[0] + (r - F::from_u64(1)) * src[1]);
}

// For a write at t the difference of the two half-window values contains
// its increment times the prefix mass through t (left half) or the suffix
// mass after t (right half). Contract it with the change in access weight.
// The separate hot term covers wa * inc summed across all register columns.
template<class F>
__device__ void prefix(const uint8_t *bytes, unsigned live, const unsigned *masks,
                       unsigned width, const F *low, F gamma, F gamma_sq, F r,
                       F *data, jolt::RoundEq<F> eq, F *partials) {
    const unsigned t = thread(), lane = t % 32, span = width * 2;
    const unsigned i = lane % width, start = lane - lane % span;
    const auto *rows = reinterpret_cast<const Row *>(bytes);
    unsigned rd = t < live ? rows[t].rd_index() : UINT32_MAX;
    unsigned hot = __ballot_sync(ALL, rd < K);
    F leading{};
    if (rd < K && rows[t].rd_pre_value() != rows[t].rd_write_value()) {
        const auto *tile = masks + K + uint64_t(t / 32)*3*K + rd;
        F a = difference(tile[0] >> start, width, low);
        F b = difference(tile[K] >> start, width, low);
        F c = difference(tile[2*K] >> start, width, low);
        F h = difference(hot >> start, width, low);
        F tail = low[width + i];
        const bool left = (t & width) == 0;
        F mass = left ? F::from_u64(1) - tail : tail;
        F coeff = mass * (c + a * gamma + b * gamma_sq);
        F inc = h * low[i];
        leading = delta(left ? coeff - inc : coeff + inc, rows[t]);
    }
    for (unsigned offset = width; offset; offset >>= 1) {
        F other;
#pragma unroll
        for (unsigned j = 0; j < F::LIMBS; ++j)
            other.w[j] = __shfl_down_sync(ALL, leading.w[j], offset);
        leading = leading + other;
    }
    F q0{}, q1{}, qinf{};
    if (t < live && t % span == 0) {
        const unsigned pair = t / span;
        F *second = data + 3 * ((uint64_t(live)+1)/2);
        const bool first = __ffs(width) & 1;
        const F *src = first ? second : data;
        F *dst = first ? data : second;
        F values[2]{};
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            if (t + j*width >= live) continue;
            if (width == 1) {
                const auto &row = rows[t+j];
                jolt::SmallScalarAccumulator<F> sum{};
                sum.add_product(gamma, row.rs1_index() < K ? row.rs1_value() : 0);
                sum.add_product(gamma_sq, row.rs2_index() < K ? row.rs2_value() : 0);
                values[j] = sum.reduce() + F::from_u64(row.rd_index() < K ? row.rd_write_value() : 0);
            } else {
                values[j] = at(src + 3ull*(2*pair+j), r);
            }
        }
        auto *out = dst + 3ull*pair;
        out[0] = values[0]; out[1] = leading; out[2] = values[1];
        const F w = eq(pair);
        q0 = w * values[0]; qinf = w * leading; q1 = w * values[1];
    }
    jolt::partial(q0, 0, partials);
    jolt::partial(qinf, 1, partials);
    jolt::partial(q1, 2, partials);
}

template<class F>
__device__ void materialize(const uint8_t *bytes, unsigned live, const unsigned *masks,
                            const F *low, uint64_t *edges, F *data) {
    const unsigned g = blockIdx.x, k = threadIdx.x;
    const auto *rows = reinterpret_cast<const Row *>(bytes) + 32*g;
    const auto *tile = masks + K + uint64_t(g)*3*K + masks[k];
    unsigned a = tile[0], b = tile[K], d = tile[2*K], any = a | b | d;
    const unsigned cols = blockDim.x;
    auto *edge = edges + uint64_t(g)*3*cols + k;
    auto *out = data + uint64_t(g)*stride();
    if (k < 32) {
        F inc{};
        if (32*g+k < live && rows[k].rd_index() < K) inc = delta(low[k], rows[k]);
        inc = jolt::warp_sum(inc);
        if (k == 0) out[4*cols] = inc;
    }
    edge[0] = any;
    if (!any) {
        if (live <= 64) {
            edge[cols] = edge[2*cols] = 0;
            for (unsigned j = 0; j < 4; ++j) out[j*cols+k] = F{};
        }
        return;
    }
    unsigned first = __ffs(any) - 1;
    const Row &row = rows[first];
    uint64_t before = (a >> first) & 1 ? row.rs1_value() :
                      (b >> first) & 1 ? row.rs2_value() : row.rd_pre_value();
    edge[cols] = before;
    edge[2*cols] = d ? rows[31-__clz(d)].rd_write_value() : before;
    F val = F::from_u64(before);
    for (unsigned bits = d; bits; bits &= bits - 1) {
        unsigned j = __ffs(bits) - 1;
        val = val + delta(low[32+j], rows[j]);
    }
    out[k] = val; out[cols+k] = select(a, low);
    out[2*cols+k] = select(b, low); out[3*cols+k] = select(d, low);
}

template<class F>
struct Pair {
    F a[4]{}, b[4]{};
    uint64_t first, last;
    bool active;

    __device__ Pair(unsigned groups, unsigned step, const uint64_t *edges, const F *data) {
        const unsigned g = 2*blockIdx.x, k = threadIdx.x, cols = blockDim.x;
        const uint64_t edge_step = uint64_t(step)*3*cols;
        const uint64_t field_step = uint64_t(step)*stride();
        const auto *p = edges + g*edge_step + k;
        const F *v = data + g*field_step + k;
        const bool left = p[0], right = g+1 < groups && p[edge_step];
        active = left || right;
        if (!active) return;
        first = left ? p[cols] : p[edge_step+cols];
        last = right ? p[edge_step+2*cols] : p[2*cols];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (left) a[j] = v[j*cols];
            if (right) b[j] = v[field_step+j*cols];
        }
        if (!left) a[0] = F::from_u64(first);
        if (!right) b[0] = F::from_u64(last);
    }
};

template<class F>
__device__ void bind(unsigned groups, unsigned step, uint64_t *edges, F *data, F r) {
    const unsigned g = blockIdx.x, k = threadIdx.x, cols = blockDim.x;
    const Pair<F> p(groups, step, edges, data);
    const uint64_t left = 2ull*g*step;
    auto *edge = edges + left*3*cols + k;
    auto *out = data + left*stride();
    edge[0] = p.active;
    if (p.active) {
        edge[cols] = p.first; edge[2*cols] = p.last;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            out[j*cols+k] = p.a[j] + r*(p.b[j] - p.a[j]);
    }
    if (!p.active && groups <= 4) {
        edge[cols] = edge[2*cols] = 0;
        for (unsigned j = 0; j < 4; ++j) out[j*cols+k] = F{};
    }
    if (k == 0) {
        auto *v = out + 4*cols;
        F right = 2*g+1 < groups ? v[uint64_t(step)*stride()] : F{};
        v[0] = v[0] + r*(right-v[0]);
    }
}

template<class F>
__device__ void samples(unsigned groups, unsigned step, const uint64_t *edges, const F *data,
                        F gamma, F gamma_sq, jolt::RoundEq<F> eq, F *partials) {
    const unsigned g = blockIdx.x, cols = blockDim.x;
    const Pair<F> p(groups, step, edges, data);
    F q0{}, qinf{}, q1{};
    if (p.active) {
        const uint64_t distance = uint64_t(step)*stride();
        const auto *inc = data + 2ull*g*distance + 4*cols;
        F v = inc[0], w = 2*g+1 < groups ? inc[distance] : F{};
        F a = p.a[3] + gamma*p.a[1] + gamma_sq*p.a[2];
        F b = p.b[3] + gamma*p.b[1] + gamma_sq*p.b[2];
        q0 = a*p.a[0] + p.a[3]*v;
        q1 = b*p.b[0] + p.b[3]*w;
        qinf = (b-a)*(p.b[0]-p.a[0]) + (p.b[3]-p.a[3])*(w-v);
    }
    F x = jolt::block_sum(q0);
    F y = jolt::block_sum(qinf);
    F z = jolt::block_sum(q1);
    if (threadIdx.x == 0) {
        F weight = eq(g);
        partials[g] = weight*x;
        partials[g+gridDim.x] = weight*y;
        partials[g+2*gridDim.x] = weight*z;
    }
}
}

#define REGS(F,S) \
extern "C" __global__ void reg_masks__##S(const uint8_t *r, unsigned n, unsigned *m, uint8_t *d) { \
    reg::masks(r,n,m,d); \
} \
extern "C" __global__ void reg_prefix__##S(const uint8_t *r, unsigned n, const unsigned *m, unsigned w, const F *l, F a, F b, F c, F *d, const F *e, unsigned h, unsigned i, unsigned j, F *p) { \
    reg::prefix(r,n,m,w,l,a,b,c,d,jolt::RoundEq<F>{e+i,e+j,h},p); \
} \
extern "C" __global__ void reg_materialize__##S(const uint8_t *r, unsigned n, const unsigned *m, const F *l, uint64_t *b, F *d) { \
    reg::materialize(r,n,m,l,b,d); \
} \
extern "C" __global__ void reg_bind__##S(unsigned n, unsigned step, uint64_t *e, F *d, F r) { \
    reg::bind(n,step,e,d,r); \
} \
extern "C" __global__ void reg_samples__##S(unsigned n, unsigned step, const uint64_t *b, const F *d, F a, F c, const F *e, unsigned h, unsigned i, unsigned j, F *p) { \
    reg::samples(n,step,b,d,a,c,jolt::RoundEq<F>{e+i,e+j,h},p); \
} \
extern "C" __global__ void reg_reduce__##S(const F *p, unsigned n, F *o) { jolt::reduce(p,n,o); }

REGS(jolt::Bn254Fr,bn254_fr)
REGS(jolt::Fp128,fp128)
