#pragma once
#include "../one_hot.cuh"
#include "lookup.cuh"
#include "trace_row.cuh"

namespace jolt {
struct Chunks {
    unsigned instruction, bytecode, ram, bits;

    __device__ unsigned columns() const { return instruction + bytecode + ram; }
};

struct Digit {
    unsigned value;
    bool hot;
};

// A packed RAM word holds a presence bit below its high-first chunks.
struct RamWord {
    unsigned packed;

    __device__ bool hot() const { return packed & 1; }

    __device__ unsigned digit(unsigned shift, unsigned mask) const {
        return ((packed >> 1) >> shift) & mask;
    }
};

// JoltRaPolynomialLayout orders families and RaChunkSelector takes the high chunk first.
// Padded rows select lookup index zero, the no-op PC and no RAM word.
struct HotRows {
    const uint64_t *lookup;
    const uint32_t *pc;
    const uint32_t *ram;
    unsigned live;

    __device__ Digit get(Chunks chunks, unsigned col, unsigned row) const {
        const unsigned mask = (1u << chunks.bits) - 1;
        if (col < chunks.instruction) {
            const unsigned shift = (chunks.instruction - 1 - col) * chunks.bits;
            const auto index = row < live ? lookup_index(lookup, row) : 0;
            return {unsigned(index >> shift) & mask, true};
        }
        const unsigned end = chunks.instruction + chunks.bytecode;
        if (col < end) {
            const unsigned shift = (end - 1 - col) * chunks.bits;
            const unsigned index = row < live ? pc[row] : TraceRow::noop_pc;
            return {(index >> shift) & mask, true};
        }
        const unsigned shift = (chunks.columns() - 1 - col) * chunks.bits;
        const RamWord word{row < live ? ram[row] : 0};
        return {word.digit(shift, mask), word.hot()};
    }
};

// Each sample thread owns both rows of its pair, even for columns with a
// zero batching weight. Bind all columns so their openings remain available.
template<class F>
struct Selectors {
    HotRows rows;
    Chunks chunks;
    const F *branches, *src;
    F *dst;
    unsigned len, width, mode;
    F r;

    __device__ bool grouped() const {
        return (mode == lazy || mode == materialize) && chunks.instruction * chunks.bits == 128;
    }


    __device__ bool narrow() const {
        return mode == lazy && chunks.instruction == 32 && chunks.bits == 4 &&
               (width == 2 || width == 4);
    }

    // Four or eight cycles per pair. Keep half of their 128-bit lookup
    // indices in registers while consuming its sixteen selectors.
    template<class Consume>
    __device__ void narrow_groups(unsigned pair, Consume consume) const {
        const unsigned stride = chunks.columns()*16;
#pragma unroll 1
        for (unsigned part = 0; part < 2; ++part) {
            uint64_t low[4], high[4];
            auto load = [&](unsigned row, unsigned k) {
                const unsigned t = row*width+k;
                return k < width && t < rows.live ? rows.lookup[2ull*t+1-part] : 0;
            };
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                low[k] = load(2*pair,k);
                high[k] = load(2*pair+1,k);
            }
#pragma unroll 1
            for (unsigned offset = 0; offset < 16; offset += 4) {
                const unsigned col = 16*part + offset;
                F lo[4], hi[4];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const F *table = branches + (col+i)*16;
                    const unsigned shift = 60-4*(offset+i);
                    auto get = [&](const uint64_t (&digits)[4], unsigned k) {
                        return table[k*stride + ((digits[k] >> shift) & 15)];
                    };
                    lo[i] = get(low,0) + get(low,1);
                    hi[i] = get(high,0) + get(high,1);
                    if (width == 4) {
                        lo[i] = lo[i] + (get(low,2) + get(low,3));
                        hi[i] = hi[i] + (get(high,2) + get(high,3));
                    }
                }
                consume(col,lo,hi);
            }
        }
    }

    // Four aligned instruction digits fit wholly in a single limb for every
    // supported partition of 128 bits. Read each strided lookup index just once.
    __device__ void instruction_four(unsigned col, unsigned row, F (&group)[4]) const {
        const unsigned shift = (chunks.instruction - col - 4) * chunks.bits;
        const unsigned mask = (1u << chunks.bits) - 1;
        const unsigned stride = chunks.columns() << chunks.bits;
        const F *column = branches + (col << chunks.bits);
        auto load = [&](unsigned t) {
            const uint64_t limb = t < rows.live ? rows.lookup[2ull * t + (shift >> 6)] : 0;
            return unsigned(limb >> (shift & 63));
        };
        auto add = [&](unsigned slot, unsigned digits) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const auto digit = (digits >> ((3 - i) * chunks.bits)) & mask;
                group[i] = group[i] + column[slot * stride + (i << chunks.bits) + digit];
            }
        };
        if (width >= 32 && width % 8 == 0 && len % 64 == 0 && blockDim.x <= 128) {
            // A warp owns 32 pairs. Load eight adjacent slots per row,
            // then transpose into lane order with a bank rotation per slot.
            __shared__ unsigned tiles[4][8*32];
            unsigned *tile = tiles[threadIdx.x / 32];
            const unsigned lane = threadIdx.x % 32, slot = lane % 8;
            const unsigned first = row - 2*lane;
#pragma unroll 1
            for (unsigned base = 0; base < width; base += 8) {
#pragma unroll
                for (unsigned j = 0; j < 32; j += 4) {
                    const unsigned p = j + lane / 8;
                    tile[slot*32 + (p + slot*4)%32] =
                        load((first + 2*p)*width + base + slot);
                }
                __syncwarp();
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    add(base + j, tile[j*32 + (lane + j*4)%32]);
                __syncwarp();
            }
        } else {
#pragma unroll 1
            for (unsigned slot = 0; slot < width; ++slot)
                add(slot, load(row * width + slot));
        }
        if (mode == materialize) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) dst[uint64_t(col + i) * len + row] = group[i];
        }
    }

    __device__ F gather(unsigned col, unsigned row) const {
        const unsigned stride = chunks.columns() << chunks.bits;
        const unsigned start = row * width;
        const F *column = branches + (col << chunks.bits);
        F sum{};
#pragma unroll 1
        for (unsigned slot = 0; slot < width; ++slot) {
            const auto digit = rows.get(chunks, col, start + slot);
            if (digit.hot) sum = sum + column[slot * stride + digit.value];
        }
        return sum;
    }

    __device__ F value(unsigned col, unsigned row) const {
        if (mode == lazy || mode == pairs) return gather(col, row);
        const uint64_t j = uint64_t(col) * len + row;
        F x;
        if (mode == materialize) {
            x = gather(col, row);
        } else {
            const F a = mode == dense ? src[2*j] : gather(col, 2*row);
            const F b = mode == dense ? src[2*j+1] : gather(col, 2*row+1);
            x = a + r * (b - a);
        }
        dst[j] = x;
        return x;
    }
};

// Sum at most 64 canonical residues before reducing once.
template<class F>
struct SelectorSum {
    detail::Wide<F::LIMBS + 2> limbs{};

    __device__ void add(F x) {
        uint64_t carry = 0;
#pragma unroll
        for (unsigned i = 0; i < F::LIMBS; ++i)
            limbs.w[i] = detail::adc(limbs.w[i], x.w[i], carry);
        limbs.w[F::LIMBS] += carry;
    }
};

struct LookupPair {
    uint64_t lo, hi;

    __device__ LookupPair(HotRows rows, unsigned pair, unsigned part) {
        const uint64_t first = uint64_t(pair)*4 + (1-part);
        lo = 2*pair < rows.live ? rows.lookup[first] : 0;
        hi = 2*pair+1 < rows.live ? rows.lookup[first+2] : 0;
    }
};

// Each reader owns eight adjacent cycles. The arithmetic lanes instead own
// adjacent pairs for a single selector group. XOR distributes the writes
// across banks as we transpose the lookup indices.
struct CycleLookupTile {
    static constexpr unsigned block = 256;
    static constexpr unsigned cycles = 8;
    uint32_t index[4][block * cycles];

    __device__ static unsigned position(unsigned pair, unsigned offset, unsigned pairs) {
        return offset * pairs + (pair ^ ((offset / cycles) & (pairs - 1)));
    }

    __device__ void load(const HotRows &rows, unsigned threads, unsigned pairs) {
        const unsigned pair = threadIdx.x / threads;
        const unsigned start = (threadIdx.x % threads) * cycles;
        const uint64_t first = (uint64_t(blockIdx.x) * block + threadIdx.x) * cycles;
#pragma unroll
        for (unsigned k = 0; k < cycles; ++k) {
            const unsigned row = position(pair, start + k, pairs);
            const auto *words = reinterpret_cast<const uint4 *>(rows.lookup);
            const uint4 bits = first + k < rows.live ? words[first + k] : uint4{};
            index[0][row] = bits.x;
            index[1][row] = bits.y;
            index[2][row] = bits.z;
            index[3][row] = bits.w;
        }
        __syncthreads();
    }

    template<class F, unsigned N>
    __device__ void values(const Selectors<F> &s, unsigned first, unsigned pair,
                           unsigned pairs, unsigned side, F (&out)[N]) const {
        SelectorSum<F> sums[N]{};
        const unsigned start = side * s.width;
        const unsigned part = 3 - first / 8;
        const unsigned stride = 16 * s.chunks.columns();
        for (unsigned offset = 0; offset < s.width; ++offset) {
            const unsigned word = index[part][position(pair, start + offset, pairs)];
#pragma unroll
            for (unsigned k = 0; k < N; ++k) {
                const unsigned col = first + k;
                const unsigned hot = (word >> (28 - 4 * (col % 8))) & 15;
                sums[k].add(s.branches[offset * stride + 16 * col + hot]);
            }
        }
#pragma unroll
        for (unsigned k = 0; k < N; ++k) out[k] = F::reduce_scalar(sums[k].limbs);
    }
};

template<class F>
struct Octet {
    template<unsigned N>
    union Scratch {
        CycleLookupTile tile;
        F totals[N][CycleLookupTile::block];
    };

    const Selectors<F> &s;
    unsigned threads, pairs, pair;
    bool owner;

    __device__ explicit Octet(const Selectors<F> &selectors)
        : s(selectors), threads(2 * s.width / CycleLookupTile::cycles),
          pairs(CycleLookupTile::block / threads),
          pair(blockIdx.x * pairs + threadIdx.x / threads),
          owner(pair < s.len / 2 && threadIdx.x % threads == 0) {}

    __device__ void keep(unsigned col, unsigned p, F lo, F hi) const {
        if (s.mode == octet_materialize) {
            F *dst = s.dst + uint64_t(col) * s.len + 2 * p;
            dst[0] = lo;
            dst[1] = hi;
        }
    }

    template<unsigned N, class Consume>
    __device__ void instructions(CycleLookupTile &tile, Consume consume) const {
        tile.load(s.rows, threads, pairs);
        const unsigned local = threadIdx.x % pairs;
        const unsigned p = blockIdx.x * pairs + local;
        if (p >= s.len / 2) return;
        for (unsigned col = N * (threadIdx.x / pairs); col < 32; col += N * threads) {
            F lo[N], hi[N];
            tile.values(s, col, local, pairs, 0, lo);
            tile.values(s, col, local, pairs, 1, hi);
#pragma unroll
            for (unsigned k = 0; k < N; ++k) keep(col+k, p, lo[k], hi[k]);
            consume(col, lo, hi);
        }
    }

    __device__ F down(F x, unsigned offset) const {
        F other;
#pragma unroll
        for (unsigned i = 0; i < F::LIMBS; ++i)
            other.w[i] = __shfl_down_sync(0xffffffffu, x.w[i], offset);
        return other;
    }

    // Restore octet order for the remaining columns and equality weighting.
    template<unsigned N>
    __device__ void restore(F (&totals)[N][CycleLookupTile::block], F (&lanes)[N]) const {
        __syncthreads();
        const unsigned dst = (threadIdx.x % pairs) * threads + threadIdx.x / pairs;
#pragma unroll
        for (unsigned k = 0; k < N; ++k) totals[k][dst] = lanes[k];
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < N; ++k) {
            F value = totals[k][threadIdx.x];
            for (unsigned step = threads / 2; step > 0; step >>= 1)
                value = value + down(value, step);
            lanes[k] = owner ? value : F{};
        }
    }

    __device__ void tail(unsigned col, F &lo, F &hi) const {
        const unsigned start = (threadIdx.x % threads) * CycleLookupTile::cycles;
        const unsigned stride = s.chunks.columns() * 16;
        SelectorSum<F> sum{};
        if (pair < s.len / 2) {
#pragma unroll
            for (unsigned k = 0; k < CycleLookupTile::cycles; ++k) {
                const auto digit = s.rows.get(s.chunks, col, 2 * pair * s.width + start + k);
                if (digit.hot)
                    sum.add(s.branches[((start + k) % s.width) * stride + 16 * col + digit.value]);
            }
        }
        lo = F::reduce_scalar(sum.limbs);
        for (unsigned step = threads / 4; step > 0; step >>= 1)
            lo = lo + down(lo, step);
        hi = down(lo, threads / 2);
        if (owner) keep(col, pair, lo, hi);
    }
};
}
