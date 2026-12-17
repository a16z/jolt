#include "ram_rw.cuh"
#include "jolt/ram.cuh"
#include "jolt/rounds.cuh"

namespace {
__device__ unsigned thread() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

template<class F>
__device__ F bind_pair(F a, F b, F r) {
    return a + r * (b - a);
}

__device__ bool protected_word(unsigned word, const uint64_t *intervals, unsigned ranges) {
    for (unsigned i = 0; i < ranges; ++i) {
        if (word < intervals[2*i]) return false;
        if (word < intervals[2*i+1]) return true;
    }
    return false;
}

__device__ void count(jolt::TraceRows rows, unsigned live, unsigned *total) {
    const unsigned i = thread();
    const unsigned mask = __ballot_sync(0xffffffffu, i < live && rows[i].ram_address() != 0);
    if (!(i % 32) && mask) atomicAdd(total, __popc(mask));
}

template<class F>
__device__ void trace(jolt::TraceRows rows, uint64_t live, uint64_t lowest, unsigned words,
                      unsigned capacity, RamCell *keys, F *values, unsigned *counts,
                      uint32_t *mapped) {
    const unsigned i = thread();
    if (i >= live) return;
    const auto &row = rows[i];
    const auto address = jolt::ram_word(row, lowest, words);
    mapped[i] = address.packed();
    if (address.invalid) atomicExch(counts+1, 1u);
    if (address.mapped) {
        const unsigned j = atomicAdd(counts, 1u);
        if (j >= capacity) return;
        const uint64_t before = row.ram_read_value();
        keys[j] = {i, address.word, before, row.ram_write_value()};
        values[2*j] = F::from_u64(before);
        values[2*j+1] = F::from_u64(1);
    }
}

// A store outside the remapped image contributes to RamInc too.
template<class F>
__device__ F increment(jolt::TraceRows rows, unsigned live, unsigned width,
                       const F *weights, unsigned row) {
    if (!width) return weights[row];
    F value{};
    for (unsigned j = 0; j < width; ++j) {
        const unsigned t = row*width + j;
        if (t >= live || !rows[t].store()) continue;
        F change = F::from_u64(rows[t].ram_write_value()) - F::from_u64(rows[t].ram_read_value());
        value = value + change * weights[j];
    }
    return value;
}

// Unique (row, word) keys imply at most two entries per (row/2, word).
// An open-addressed table at <= half load elects one owner. The only
// matching peer links both indices, read only after this kernel completes.
__device__ void index_pairs(unsigned n, const RamCell *keys, unsigned *links) {
    const unsigned i = thread();
    if (i >= n) return;
    const auto key = keys[i];
    const unsigned row = key.row / 2;
    unsigned x = row * 0x9e3779b9u + key.word;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    unsigned slot = __umulhi(x, 2*n);
    for (;;) {
        const unsigned owner = atomicCAS(links + n + slot, 0u, i + 1);
        if (owner == 0) return;
        const auto other = keys[owner - 1];
        if (other.row / 2 == row && other.word == key.word) {
            links[owner - 1] = i + 1;
            links[i] = UINT32_MAX;
            return;
        }
        if (++slot == 2*n) slot = 0;
    }
}

template<class F>
struct Pair {
    RamCell key;
    F v0, v1, ra0{}, ra1{};

    __device__ Pair(unsigned i, const RamCell *keys, const F *values, unsigned link) {
        key = keys[i];
        const bool odd = key.row & 1;
        key.row /= 2;
        if (link) {
            const unsigned even = odd ? link - 1 : i, high = odd ? i : link - 1;
            key.before = keys[even].before;
            key.after = keys[high].after;
            v0 = values[2*even];
            ra0 = values[2*even+1];
            v1 = values[2*high];
            ra1 = values[2*high+1];
        } else if (odd) {
            v0 = F::from_u64(key.before);
            v1 = values[2*i];
            ra1 = values[2*i+1];
        } else {
            v0 = values[2*i];
            v1 = F::from_u64(key.after);
            ra0 = values[2*i+1];
        }
    }
};

template<class F>
__device__ void samples(jolt::TraceRows rows, unsigned live, unsigned width,
                        unsigned n, const RamCell *keys, const F *values, const F *inc,
                        const unsigned *links, const uint64_t *intervals, unsigned ranges,
                        F gamma, jolt::RoundEq<F> eq, unsigned need_one, F *partials) {
    const unsigned i = thread();
    F q0{}, qinf{}, q1{};
    if (i < n && links[i] != UINT32_MAX) {
        const Pair<F> p(i, keys, values, links[i]);
        const unsigned row = p.key.row;
        const F weight = eq(row);
        const F a = increment(rows, live, width, inc, 2*row);
        const F b = increment(rows, live, width, inc, 2*row+1);
        const F g2 = gamma * gamma;
        const F beta = protected_word(p.key.word, intervals, ranges) ? gamma + g2 : gamma;
        const F count = g2 * gamma;
        const F x = p.v0 + gamma * p.v0 + beta * a + count;
        const F y = p.v1 + gamma * p.v1 + beta * b + count;
        q0 = weight * p.ra0 * x;
        qinf = weight * (p.ra1 - p.ra0) * (y - x);
        if (need_one) q1 = weight * p.ra1 * y;
    }
    jolt::partial(q0, 0, partials);
    jolt::partial(qinf, 1, partials);
    if (need_one) jolt::partial(q1, 2, partials);
}

template<class F>
__device__ void bind_cells(unsigned n, const RamCell *keys, const F *values, const F *inc,
                           const unsigned *links, unsigned pairs, F r, RamCell *dst,
                           F *fields, F *increments, unsigned *counts) {
    const unsigned i = thread();
    if (i < pairs) increments[i] = bind_pair(inc[2*i], inc[2*i+1], r);
    if (i < n && links[i] != UINT32_MAX) {
        const Pair<F> p(i, keys, values, links[i]);
        const unsigned j = atomicAdd(counts, 1u);
        dst[j] = p.key;
        fields[2*j] = bind_pair(p.v0, p.v1, r);
        fields[2*j+1] = bind_pair(p.ra0, p.ra1, r);
    }
}

template<class F>
__device__ void dense(unsigned words, const F *image, const uint64_t *intervals,
                      unsigned ranges, F *out) {
    const unsigned i = thread();
    if (i >= words) return;
    out[3*i] = image[i];
    out[3*i+1] = F{};
    out[3*i+2] = protected_word(i, intervals, ranges) ? F::from_u64(1) : F{};
}

template<class F>
__device__ void scatter(unsigned count, const RamCell *keys, const F *values, F *out) {
    const unsigned i = thread();
    if (i >= count) return;
    // A touched word keeps its bound value even when its bound selector
    // vanishes. Untouched words retain their (unchanged) final value.
    const unsigned word = keys[i].word;
    out[3*word] = values[2*i];
    out[3*word+1] = values[2*i+1];
}

template<class F>
__device__ void address(unsigned len, const F *src, unsigned bind, F r, F gamma,
                        F inc, F *dst, F *partials) {
    const unsigned i = thread();
    F q0{}, q2{};
    if (2*i < len) {
        F v[6]{};
#pragma unroll
        for (unsigned j = 0; j < 6; ++j) {
            const uint64_t row = 2*i + j/3;
            if (row >= len) continue;
            if (bind) {
                const auto *a = src + 6*row + j%3;
                v[j] = bind_pair(a[0], a[3], r);
                dst[6ull*i+j] = v[j];
            } else {
                v[j] = src[6ull*i+j];
            }
        }
        const F g2 = gamma * gamma;
        const F constant = gamma * (inc + g2), protected_inc = g2 * inc;
        const F x = v[0] + gamma*v[0] + constant + v[2]*protected_inc;
        const F y = v[3] + gamma*v[3] + constant + v[5]*protected_inc;
        q0 = v[1]*x;
        q2 = (v[4]+v[4]-v[1]) * (y+y-x);
    }
    if (len > 1) {
        jolt::partial(q0, 0, partials);
        jolt::partial(q2, 1, partials);
    }
}
}

#define RAM_RW(F, suffix)                                                                \
extern "C" __global__ void rw_clear__##suffix(unsigned n, unsigned *dst) {                \
    if (thread() < n) dst[thread()] = 0;                                                 \
}                                                                                        \
extern "C" __global__ void rw_count__##suffix(                                          \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                     \
    unsigned live, unsigned *total) {                                                    \
    count({slots, ids, tails}, live, total);                                             \
}                                                                                        \
extern "C" __global__ void rw_trace__##suffix(                                           \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                     \
    uint64_t live, uint64_t lowest, unsigned words,                                      \
    unsigned capacity, RamCell *keys, F *values, unsigned *counts, uint32_t *mapped) {   \
    trace({slots, ids, tails}, live, lowest, words, capacity, keys,                      \
          values, counts, mapped);                                                       \
}                                                                                        \
extern "C" __global__ void rw_increments__##suffix(                                      \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                     \
    unsigned live, unsigned width, const F *weights,                                     \
    unsigned n, F *dst) {                                                               \
    const unsigned i = thread();                                                        \
    if (i < n) dst[i] = increment({slots, ids, tails}, live, width, weights, i);         \
}                                                                                        \
extern "C" __global__ void rw_index__##suffix(                                           \
    unsigned n, const RamCell *keys, unsigned *links) {                                  \
    index_pairs(n, keys, links);                                                         \
}                                                                                        \
extern "C" __global__ void rw_samples__##suffix(                                         \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                     \
    unsigned live, unsigned width,                                                       \
    unsigned n, const RamCell *keys, const F *values, const F *inc,                     \
    const unsigned *links, const uint64_t *intervals, unsigned ranges, F gamma,         \
    const F *eq, unsigned log_width, unsigned inner, unsigned outer,                    \
    unsigned need_one, F *partials) {                                                    \
    samples({slots, ids, tails}, live, width, n, keys, values, inc, links,               \
            intervals, ranges, gamma,                                                    \
            jolt::RoundEq<F>{eq+inner, eq+outer, log_width}, need_one, partials);         \
}                                                                                        \
extern "C" __global__ void rw_bind__##suffix(                                            \
    unsigned n, const RamCell *keys, const F *values, const F *inc,                     \
    const unsigned *links, unsigned pairs, F r, RamCell *dst, F *fields,                \
    F *increments, unsigned *counts) {                                                   \
    bind_cells(n, keys, values, inc, links, pairs, r, dst, fields, increments, counts);   \
}                                                                                        \
extern "C" __global__ void rw_dense__##suffix(                                           \
    unsigned words, const F *image, const uint64_t *intervals, unsigned ranges, F *out) {\
    dense(words, image, intervals, ranges, out);                                         \
}                                                                                        \
extern "C" __global__ void rw_scatter__##suffix(                                         \
    unsigned n, const RamCell *keys, const F *fields, F *out) {                         \
    scatter(n, keys, fields, out);                                                       \
}                                                                                        \
extern "C" __global__ void rw_address__##suffix(                                         \
    unsigned len, const F *src, unsigned bind, F r, F gamma, F inc, F *dst, F *partials) {\
    address(len, src, bind, r, gamma, inc, dst, partials);                               \
}                                                                                        \
extern "C" __global__ void rw_reduce__##suffix(                                          \
    const F *partials, unsigned blocks, F *out) {                                        \
    jolt::reduce(partials, blocks, out);                                                 \
}

RAM_RW(jolt::Bn254Fr, bn254_fr)
RAM_RW(jolt::Fp128, fp128)
