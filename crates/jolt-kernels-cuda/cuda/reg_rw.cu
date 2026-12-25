#include "reg_rw.cuh"
#include "jolt/rounds.cuh"
#include "jolt/trace_row.cuh"
#include <jolt/field/accum.cuh>

namespace reg {
using Row = jolt::TraceRow;
constexpr unsigned K = 128, ALL = 0xffffffffu;

__device__ unsigned thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ unsigned stride() { return 4*blockDim.x + 1; }
__device__ unsigned boundaries() { return 2*blockDim.x + blockDim.x/32; }

__device__ void mark(uint64_t *edges, bool active) {
    unsigned mask = __ballot_sync(ALL, active);
    if (threadIdx.x % 32 == 0) edges[2*blockDim.x + threadIdx.x/32] = mask;
}

__device__ void tile_masks(jolt::TraceRows rows, unsigned live, unsigned t, unsigned *tile) {
    unsigned lane = threadIdx.x % 32;
    for (unsigned j = lane; j < 3*K; j += 32) tile[j] = 0;
    __syncwarp();
    unsigned ids[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    if (t < live) {
        ids[0] = rows[t].rs1_index();
        ids[1] = rows[t].rs2_index();
        ids[2] = rows[t].rd_index();
    }
#pragma unroll
    for (unsigned s = 0; s < 3; ++s) {
        unsigned id = ids[s], same = __match_any_sync(ALL, id);
        if (id < K && __ffs(same) == lane + 1) tile[s*K + id] = same;
    }
    __syncwarp();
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
    F value = scaled(scale, b >= a ? b - a : a - b);
    return b >= a ? value : F{} - value;
}

template<class F>
struct Selectors {
    const F *subsets;
    unsigned width, stride;

    __device__ Selectors(const F *low, unsigned w)
        : subsets(low + 4*w), width(w), stride(w <= 8 ? 1u << w : 256*(w/8)) {}

    __device__ F select(unsigned mask, unsigned col) const {
        const F *table = subsets + col*stride;
        F sum = table[mask & 0xff];
#pragma unroll 3
        for (unsigned i = 8; i < width; i += 8) {
            table += 256;
            sum = sum + table[(mask >> i) & 0xff];
        }
        return sum;
    }

    __device__ F access(const unsigned *m, unsigned start, unsigned bits) const {
        return select((m[2*K] >> start) & bits, 0)
             + select((m[0] >> start) & bits, 1)
             + select((m[K] >> start) & bits, 2);
    }
};

template<class F>
__device__ F operand_sum(const Row &row, F w, F x, F y, uint64_t rd) {
    jolt::SmallScalarAccumulator<F> sum{};
    sum.add_product(x, row.rs1_index() < K ? row.rs1_value() : 0);
    sum.add_product(y, row.rs2_index() < K ? row.rs2_value() : 0);
    sum.add_product(w, rd);
    return sum.reduce();
}

// At width one only the left write changes a register value between
// endpoints. If there is no left write the slope comes solely from wa*inc.
template<class F>
__device__ void masks(jolt::TraceRows rows, unsigned live, unsigned *out, uint8_t *rd,
                      F x, F y, jolt::RoundEq<F> eq, F *partials) {
    __shared__ unsigned bits[4][3*K];
    const unsigned t = thread(), lane = t % 32;
    auto *tile = bits[threadIdx.x / 32];
    tile_masks(rows, live, t, tile);
    for (unsigned k = lane; k < K; k += 32) {
        unsigned used = __ballot_sync(ALL, tile[k] | tile[k+K] | tile[k+2*K]);
        if (!lane && used) atomicOr(out + k/32, used);
    }

    const bool left = t % 2 == 0;
    unsigned a = t < live ? rows[t].rs1_index() : UINT32_MAX;
    unsigned b = t < live ? rows[t].rs2_index() : UINT32_MAX;
    unsigned d = t < live ? rows[t].rd_index() : UINT32_MAX;
    unsigned other_a = __shfl_xor_sync(ALL, a, 1);
    unsigned other_b = __shfl_xor_sync(ALL, b, 1);
    unsigned other_d = __shfl_xor_sync(ALL, d, 1);
    F q{}, qinf{};
    if (t < live) {
        if ((a >= K && a != UINT32_MAX) || (b >= K && b != UINT32_MAX) ||
            (d >= K && d != UINT32_MAX)) atomicOr(out + K/32, 1u);
        rd[t] = uint8_t(d);
        F w = eq(t/2), one = F::from_u64(1);
        const Row &row = rows[t];
        q = w * operand_sum(row, one, x, y, d < K ? row.rd_write_value() : 0);
        if (d < K && (left || other_d >= K)) {
            F c = other_d < K && other_d != d ? F{} - one : F{};
            if (a == d) c = c - x;
            if (b == d) c = c - y;
            if (other_a == d) c = c + x;
            if (other_b == d) c = c + y;
            qinf = w * delta(left ? c : one, row);
        }
    }
    jolt::partial(left ? q : F{}, 0, partials);
    jolt::partial(qinf, 1, partials);
    jolt::partial(left ? F{} : q, 2, partials);
}

// For a write at i, the bound value includes its increment times tail[i].
// Raw operand values already include the increment on later accesses.
// Subtract their mass to form the endpoint, then add the separate wa*inc
// product. The leading coefficient uses the difference across both halves.
template<class F>
__device__ void prefix(jolt::TraceRows rows, unsigned live, unsigned width, const F *low,
                       unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    __shared__ unsigned masks[4][3*K];
    __shared__ unsigned writes[4];
    const unsigned t = thread(), lane = t % 32;
    const unsigned warp = threadIdx.x / 32;
    const unsigned i = lane & (width-1), start = threadIdx.x & ~(2*width-1);
    auto *tile = masks[warp];
    tile_masks(rows, live, t, tile);
    unsigned rd = t < live ? rows[t].rd_index() : UINT32_MAX;
    unsigned hot = __ballot_sync(ALL, rd < K);
    if (lane == 0) writes[warp] = hot;
    if (width == 32) __syncthreads();
    else __syncwarp();
    const bool left = (t & width) == 0;
    F endpoint{}, leading{};
    if (t < live) {
        const auto &row = rows[t];
        if (left || need_one)
            endpoint = operand_sum(row, low[i], low[2*width+i], low[3*width+i],
                                   rd < K ? row.rd_pre_value() : 0);
        if (rd < K && row.rd_pre_value() != row.rd_write_value()) {
            const unsigned bits = ALL >> (32 - width);
            unsigned end = start + width;
            Selectors<F> table(low, width);
            F a = table.access(masks[start/32] + rd, start%32, bits);
            F b = table.access(masks[end/32] + rd, end%32, bits);
            F h0 = table.select((writes[start/32] >> (start%32)) & bits, 0);
            F h1 = table.select((writes[end/32] >> (end%32)) & bits, 0);
            F tail = low[width + i];
            if (left || need_one) {
                F after = table.access(tile + rd, lane - i, (~1u << i) & bits);
                F corr = tail * (left ? a : b) - after + low[i] * (left ? h0 : h1);
                endpoint = endpoint + delta(corr, row);
            }
            F mass = left ? F::from_u64(1) - tail : tail;
            F inc = (h1 - h0) * low[i];
            leading = delta(mass * (b-a) + (left ? F{} - inc : inc), row);
        }
    }
    F weight = t < live ? eq(t >> __ffs(width)) : F{};
    endpoint = endpoint * weight;
    jolt::partial(left ? endpoint : F{}, 0, partials);
    jolt::partial(leading * weight, 1, partials);
    if (need_one) jolt::partial(left ? F{} : endpoint, 2, partials);
}

// At most 2*512 reads share a bucket. Splitting each limb into three
// digits leaves ten carry bits and permits native shared u32 atomics.
template<class F, bool Separate>
struct Buckets {
    static constexpr unsigned COLS = Separate ? 4 : 3;
    unsigned sums[COLS][3 * F::LIMBS * K];
    unsigned first[K], last[K];

    __device__ void add(unsigned col, unsigned k, F x) {
#pragma unroll
        for (unsigned i = 0; i < F::LIMBS; ++i) {
            auto *p = sums[col] + 3*i*K + k;
#pragma unroll
            for (unsigned j = 0; j < 3; ++j)
                atomicAdd(p+j*K, unsigned(x.w[i] >> (22*j)) & 0x3fffffu);
        }
    }

    __device__ F get(unsigned col, unsigned k) const {
        jolt::detail::Wide<F::LIMBS + 2> total{};
        uint64_t carry = 0;
#pragma unroll
        for (unsigned i = 0; i < F::LIMBS; ++i) {
            const auto *p = sums[col] + 3*i*K + k;
            const auto limb = (jolt::detail::u128(p[2*K]) << 44)
                            + (uint64_t(p[K]) << 22) + p[0] + carry;
            total.w[i] = uint64_t(limb);
            carry = limb >> 64;
        }
        total.w[F::LIMBS] = carry;
        return F::reduce_scalar(total);
    }

    __device__ F scatter(jolt::TraceRows rows, unsigned live, unsigned start,
                         unsigned width, const F *low) {
        for (unsigned i = threadIdx.x; i < K; i += blockDim.x) {
            first[i] = UINT32_MAX;
            last[i] = 0;
        }
        for (unsigned i = threadIdx.x; i < K * 3 * F::LIMBS; i += blockDim.x) {
#pragma unroll
            for (unsigned col = 0; col < COLS; ++col) sums[col][i] = 0;
        }
        __syncthreads();
        F inc{};
        for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
            if (start+i >= live) continue;
            const Row &row = rows[start+i];
            unsigned a = row.rs1_index(), b = row.rs2_index(), d = row.rd_index();
            if (a < K) {
                atomicMin(first+a, 4*i);
                add(2, a, low[i + (Separate ? 0 : 2*width)]);
            }
            if (b < K) {
                atomicMin(first+b, 4*i + 1);
                add(Separate ? 3 : 2, b, low[i + (Separate ? 0 : 3*width)]);
            }
            if (d < K) {
                atomicMin(first+d, 4*i + 2);
                atomicMax(last+d, i+1);
                add(1, d, low[i]);
                if (row.rd_pre_value() != row.rd_write_value()) {
                    add(0, d, delta(low[width+i], row));
                    inc = inc + delta(low[i], row);
                }
            }
        }
        // block_sum ends with a block barrier before the bucket reads.
        return jolt::block_sum(inc);
    }
};

template<class F>
struct Window {
    F v{}, a{}, b{}, d{}, inc;
    uint64_t before = 0, after = 0;
    bool active;

    template<bool Separate>
    __device__ Window(jolt::TraceRows rows, unsigned live, unsigned start, Buckets<F, Separate> &bins,
                      unsigned k, unsigned width, const F *low) {
        inc = bins.scatter(rows, live, start, width, low);
        const unsigned first = bins.first[k], last = bins.last[k];
        active = first != UINT32_MAX;
        if (!active) return;
        const Row &row = rows[start + first/4];
        before = (first & 3) == 0 ? row.rs1_value() :
                 (first & 3) == 1 ? row.rs2_value() : row.rd_pre_value();
        after = last ? rows[start + last - 1].rd_write_value() : before;
        v = F::from_u64(before) + bins.get(0, k);
        d = bins.get(1, k);
        a = bins.get(2, k);
        if constexpr (Separate) b = bins.get(3, k);
    }
};

template<class F>
struct Point {
    F v, read, d, inc;
};

template<class F>
__device__ void emit(bool active, Point<F> l, Point<F> r, unsigned need_one,
                     jolt::RoundEq<F> eq, F *partials) {
    F q0{}, qinf{}, q1{};
    if (active) {
        F a = l.d + l.read;
        F b = r.d + r.read;
        q0 = a*l.v + l.d*l.inc;
        if (need_one) q1 = b*r.v + r.d*r.inc;
        qinf = (b-a)*(r.v-l.v) + (r.d-l.d)*(r.inc-l.inc);
    }
    F x = jolt::block_sum(q0);
    F y = jolt::block_sum(qinf);
    F z = need_one ? jolt::block_sum(q1) : F{};
    if (threadIdx.x == 0) {
        unsigned g = blockIdx.x;
        F w = eq(g);
        partials[g] = w*x;
        partials[g+gridDim.x] = w*y;
        if (need_one) partials[g+2*gridDim.x] = w*z;
    }
}

template<class F>
__device__ void windows(jolt::TraceRows rows, unsigned live, unsigned width, const F *low,
                        unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    __shared__ Buckets<F, false> bins;
    const unsigned g = blockIdx.x, k = threadIdx.x, start = 2*g*width;
    Window<F> l(rows, live, start, bins, k, width, low);
    __syncthreads();
    Window<F> r(rows, live, start + width, bins, k, width, low);
    if (!l.active) l.v = F::from_u64(r.before);
    if (!r.active) r.v = F::from_u64(l.after);
    emit<F>(l.active || r.active, {l.v, l.a, l.d, l.inc},
            {r.v, r.a, r.d, r.inc}, need_one, eq, partials);
}

template<class F>
__device__ void materialize(jolt::TraceRows rows, unsigned live, const unsigned *columns,
                            unsigned width, const F *low, uint64_t *edges, F *data) {
    __shared__ Buckets<F, true> bins;
    const unsigned g = blockIdx.x, k = threadIdx.x, cols = blockDim.x;
    const Window<F> w(rows, live, g*width, bins, columns[k], width, low);
    auto *edge = edges + uint64_t(g)*boundaries();
    auto *out = data + uint64_t(g)*stride();
    if (!k) out[4*cols] = w.inc;
    mark(edge, w.active);
    if (!w.active && gridDim.x > 2) return;
    edge[k] = w.before;
    edge[cols+k] = w.after;
    out[k] = w.v;
    out[cols+k] = w.a;
    out[2*cols+k] = w.b;
    out[3*cols+k] = w.d;
}

template<class F>
struct Pair {
    F a[4]{}, b[4]{};
    uint64_t first, last;
    bool active;

    __device__ Pair(unsigned groups, unsigned step, const uint64_t *edges, const F *data) {
        const unsigned g = 2*blockIdx.x, k = threadIdx.x, cols = blockDim.x;
        const uint64_t edge_step = uint64_t(step)*boundaries();
        const uint64_t field_step = uint64_t(step)*stride();
        const auto *p = edges + g*edge_step + k;
        const F *v = data + g*field_step + k;
        const auto *mask = edges + g*edge_step + 2*cols + k/32;
        const auto bit = 1u << (k%32);
        const bool left = mask[0] & bit, right = g+1 < groups && (mask[edge_step] & bit);
        active = left || right;
        if (!active) return;
        first = left ? p[0] : p[edge_step];
        last = right ? p[edge_step+cols] : p[cols];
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
    auto *edge = edges + left*boundaries();
    auto *out = data + left*stride();
    __syncwarp();
    mark(edge, p.active);
    if (p.active) {
        edge[k] = p.first; edge[cols+k] = p.last;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            out[j*cols+k] = p.a[j] + r*(p.b[j] - p.a[j]);
    }
    if (!p.active && groups <= 4) {
        edge[k] = edge[cols+k] = 0;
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
                        F gamma, F gamma_sq, unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    const unsigned g = blockIdx.x, cols = blockDim.x;
    const Pair<F> p(groups, step, edges, data);
    const uint64_t distance = uint64_t(step)*stride();
    const auto *inc = data + 2ull*g*distance + 4*cols;
    F right = 2*g+1 < groups ? inc[distance] : F{};
    F x{}, y{};
    if (p.active) {
        x = gamma*p.a[1] + gamma_sq*p.a[2];
        y = gamma*p.b[1] + gamma_sq*p.b[2];
    }
    emit<F>(p.active, {p.a[0], x, p.a[3], inc[0]},
            {p.b[0], y, p.b[3], right}, need_one, eq, partials);
}
}

#define REGS(F,S) \
extern "C" __global__ void reg_masks__##S(                                                                   \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                                         \
    unsigned n, unsigned *m, uint8_t *d, F x, F y, const F *e, unsigned h, unsigned i, unsigned j, F *p) {   \
    reg::masks({slots, ids, tails},n,m,d,x,y,jolt::RoundEq<F>{e+i,e+j,h},p);                                 \
} \
extern "C" __global__ void reg_prefix__##S(                                                                  \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                                         \
    unsigned n, unsigned w, const F *l, unsigned one, const F *e, unsigned h, unsigned i, unsigned j, F *p) {\
    reg::prefix({slots, ids, tails},n,w,l,one,jolt::RoundEq<F>{e+i,e+j,h},p);                                \
} \
extern "C" __global__ void reg_windows__##S(                                                                 \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                                         \
    unsigned n, unsigned w, const F *l, unsigned one, const F *e, unsigned h, unsigned i, unsigned j, F *p) {\
    reg::windows({slots, ids, tails},n,w,l,one,jolt::RoundEq<F>{e+i,e+j,h},p);                               \
} \
extern "C" __global__ void reg_materialize__##S(                                                             \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                                         \
    unsigned n, const unsigned *m, unsigned w, const F *l, uint64_t *b, F *d) {                              \
    reg::materialize({slots, ids, tails},n,m,w,l,b,d);                                                       \
} \
extern "C" __global__ void reg_bind__##S(unsigned n, unsigned step, uint64_t *e, F *d, F r) { \
    reg::bind(n,step,e,d,r); \
} \
extern "C" __global__ void reg_samples__##S(unsigned n, unsigned step, const uint64_t *b, const F *d, F a, F c, unsigned one, const F *e, unsigned h, unsigned i, unsigned j, F *p) { \
    reg::samples(n,step,b,d,a,c,one,jolt::RoundEq<F>{e+i,e+j,h},p); \
} \
extern "C" __global__ void reg_reduce__##S(const F *p, unsigned n, F *o) { jolt::reduce(p,n,o); }

REGS(jolt::Bn254Fr,bn254_fr)
REGS(jolt::Fp128,fp128)
