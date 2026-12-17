#include "reg_rw.cuh"
#include "jolt/buckets.cuh"
#include "jolt/rounds.cuh"
#include "jolt/trace_row.cuh"
#include <jolt/field/accum.cuh>

namespace reg {
using Row = jolt::TraceRow;
constexpr unsigned K = 128, ALL = 0xffffffffu;

__device__ unsigned thread() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ unsigned stride() { return 4*blockDim.x + 1; }

__device__ void tile_masks(const Row *rows, unsigned live, unsigned t, unsigned *tile) {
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

// Only the union bitmap survives this pass. Access masks are rebuilt in
// shared memory to save 48 bytes per physical row.
__device__ void masks(const uint8_t *bytes, unsigned live, unsigned *out, uint8_t *rd) {
    __shared__ unsigned bits[4][3*K];
    const unsigned t = thread(), lane = t % 32;
    const auto *rows = reinterpret_cast<const Row *>(bytes);
    auto *tile = bits[threadIdx.x / 32];
    tile_masks(rows, live, t, tile);
    for (unsigned k = lane; k < K; k += 32) {
        unsigned used = __ballot_sync(ALL, tile[k] | tile[k+K] | tile[k+2*K]);
        if (!lane && used) atomicOr(out + k/32, used);
    }
    if (t < live) {
        unsigned a = rows[t].rs1_index(), b = rows[t].rs2_index(), d = rows[t].rd_index();
        if ((a >= K && a != UINT32_MAX) || (b >= K && b != UINT32_MAX) ||
            (d >= K && d != UINT32_MAX)) atomicOr(out + K/32, 1u);
        rd[t] = uint8_t(d);
    }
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
__device__ F access(const unsigned *m, unsigned start, unsigned bits,
                    const F *w, unsigned width) {
    return select((m[2*K] >> start) & bits, w)
         + select((m[0] >> start) & bits, w + 2*width)
         + select((m[K] >> start) & bits, w + 3*width);
}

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
__device__ void first(const Row *rows, unsigned live, const F *low,
                      unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    const unsigned pair = thread(), t = 2 * pair;
    F q0{}, qinf{}, q1{};
    if (t < live) {
        const auto &l = rows[t];
        const bool right = t + 1 < live;
        const auto &r = rows[right ? t + 1 : t];
        const unsigned a = l.rd_index(), b = right ? r.rd_index() : UINT32_MAX;
        const F w = eq(pair), x = low[2], y = low[3];
        q0 = w * operand_sum(l, low[0], x, y, a < K ? l.rd_write_value() : 0);
        if (need_one && right)
            q1 = w * operand_sum(r, low[0], x, y, b < K ? r.rd_write_value() : 0);
        if (a < K) {
            F c = b < K && b != a ? F{} - low[0] : F{};
            if (l.rs1_index() == a) c = c - x;
            if (l.rs2_index() == a) c = c - y;
            if (right && r.rs1_index() == a) c = c + x;
            if (right && r.rs2_index() == a) c = c + y;
            qinf = w * delta(c, l);
        } else if (b < K) {
            qinf = delta(w, r);
        }
    }
    jolt::partial(q0, 0, partials);
    jolt::partial(qinf, 1, partials);
    if (need_one) jolt::partial(q1, 2, partials);
}

// For a write at i, the bound value includes its increment times tail[i].
// Raw operand values already include the increment on later accesses.
// Subtract their mass to form the endpoint, then add the separate wa*inc
// product. The leading coefficient uses the difference across both halves.
template<class F>
__device__ void prefix(const uint8_t *bytes, unsigned live, unsigned width, const F *low,
                       unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    const auto *rows = reinterpret_cast<const Row *>(bytes);
    if (width == 1) return first(rows, live, low, need_one, eq, partials);
    __shared__ unsigned masks[4][3*K];
    const unsigned t = thread(), lane = t % 32;
    const unsigned i = lane & (width-1), start = lane & ~(2*width-1);
    auto *tile = masks[threadIdx.x / 32];
    tile_masks(rows, live, t, tile);
    unsigned rd = t < live ? rows[t].rd_index() : UINT32_MAX;
    unsigned hot = __ballot_sync(ALL, rd < K);
    const bool left = (t & width) == 0;
    F endpoint{}, leading{};
    if (t < live) {
        const auto &row = rows[t];
        if (left || need_one)
            endpoint = operand_sum(row, low[i], low[2*width+i], low[3*width+i],
                                   rd < K ? row.rd_pre_value() : 0);
        if (rd < K && row.rd_pre_value() != row.rd_write_value()) {
            const unsigned bits = (1u << width) - 1;
            const auto *m = tile + rd;
            F a = access(m, start, bits, low, width);
            F b = access(m, start + width, bits, low, width);
            F h0 = select((hot >> start) & bits, low);
            F h1 = select((hot >> (start + width)) & bits, low);
            F tail = low[width + i];
            if (left || need_one) {
                F after = access(m, lane - i, (bits << (i + 1)) & bits, low, width);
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

// A window contains at most 512 rows. Even when every read names the
// same register, at most 1024 half-limbs contribute to each u64 sum.
template<class F, bool Separate>
struct Buckets {
    static constexpr unsigned COLS = Separate ? 4 : 3;
    uint64_t sums[COLS][K * 2 * F::LIMBS];
    unsigned first[K], last[K];

    __device__ void add(unsigned col, unsigned k, F x) {
        jolt::bucket_add(sums[col] + k, x, K);
    }

    __device__ F get(unsigned col, unsigned k) const {
        return jolt::bucket_sum<F>(sums[col] + k, K);
    }

    __device__ F scatter(const Row *rows, unsigned live, unsigned start,
                         unsigned width, const F *low) {
        for (unsigned i = threadIdx.x; i < K; i += blockDim.x) {
            first[i] = UINT32_MAX;
            last[i] = 0;
        }
        for (unsigned i = threadIdx.x; i < K * 2 * F::LIMBS; i += blockDim.x) {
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
    __device__ Window(const Row *rows, unsigned live, unsigned start, Buckets<F, Separate> &bins,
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
__device__ void windows(const uint8_t *bytes, unsigned live, unsigned width, const F *low,
                        unsigned need_one, jolt::RoundEq<F> eq, F *partials) {
    __shared__ Buckets<F, false> bins;
    const auto *rows = reinterpret_cast<const Row *>(bytes);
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
__device__ void materialize(const uint8_t *bytes, unsigned live, const unsigned *columns,
                            unsigned width, const F *low, uint64_t *edges, F *data) {
    __shared__ Buckets<F, true> bins;
    const auto *rows = reinterpret_cast<const Row *>(bytes);
    const unsigned g = blockIdx.x, k = threadIdx.x, cols = blockDim.x;
    const Window<F> w(rows, live, g*width, bins, columns[k], width, low);
    auto *edge = edges + uint64_t(g)*3*cols + k;
    auto *out = data + uint64_t(g)*stride();
    if (!k) out[4*cols] = w.inc;
    edge[0] = w.active;
    if (!w.active && gridDim.x > 2) return;
    edge[cols] = w.before;
    edge[2*cols] = w.after;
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
extern "C" __global__ void reg_masks__##S(const uint8_t *r, unsigned n, unsigned *m, uint8_t *d) { \
    reg::masks(r,n,m,d); \
} \
extern "C" __global__ void reg_prefix__##S(const uint8_t *r, unsigned n, unsigned w, const F *l, unsigned one, const F *e, unsigned h, unsigned i, unsigned j, F *p) { \
    reg::prefix(r,n,w,l,one,jolt::RoundEq<F>{e+i,e+j,h},p); \
} \
extern "C" __global__ void reg_windows__##S(const uint8_t *r, unsigned n, unsigned w, const F *l, unsigned one, const F *e, unsigned h, unsigned i, unsigned j, F *p) { \
    reg::windows(r,n,w,l,one,jolt::RoundEq<F>{e+i,e+j,h},p); \
} \
extern "C" __global__ void reg_materialize__##S(const uint8_t *r, unsigned n, const unsigned *m, unsigned w, const F *l, uint64_t *b, F *d) { \
    reg::materialize(r,n,m,w,l,b,d); \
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
