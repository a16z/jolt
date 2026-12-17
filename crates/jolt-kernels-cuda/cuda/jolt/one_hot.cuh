#pragma once
#include "../one_hot.cuh"
#include "lookup.cuh"

namespace jolt {
struct Chunks {
    unsigned instruction, bytecode, ram, bits;

    __device__ unsigned columns() const { return instruction + bytecode + ram; }
};

struct Digit {
    unsigned value;
    bool hot;
};

// JoltRaPolynomialLayout orders families and RaChunkSelector takes the high chunk first.
// Padded rows select digit zero for lookup and PC, and no RAM word.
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
            const unsigned index = row < live ? pc[row] : 0;
            return {(index >> shift) & mask, true};
        }
        const unsigned shift = (chunks.columns() - 1 - col) * chunks.bits;
        const unsigned entry = row < live ? ram[row] : 0;
        return {((entry >> 1) >> shift) & mask, bool(entry & 1)};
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

    __device__ bool octets() const { return mode == octet_lazy || mode == octet_materialize; }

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

// Sum at most 32 canonical residues before reducing once.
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

// Keep eight low branch slots hot across all widths. A warp transposes
// one octet per row into lane order, so every lane owns a complete pair
// throughout the subsequent field arithmetic.
template<class F>
struct Octet {
    const Selectors<F> &s;
    unsigned pair;
    bool owner;

    __device__ explicit Octet(const Selectors<F> &selectors)
        : s(selectors), pair(blockIdx.x * blockDim.x + threadIdx.x),
          owner(pair < s.len / 2) {}

    __device__ void group(const F *table, unsigned col, unsigned row, F (&values)[4]) const {
        __shared__ unsigned tiles[4][256];
        unsigned *tile = tiles[threadIdx.x / 32];
        const unsigned lane = threadIdx.x % 32, slot = lane % 8;
        const unsigned first = row - 2*lane;
        const unsigned shift = 112-col*4;
#pragma unroll 1
        for (unsigned base = 0; base < s.width; base += 8) {
#pragma unroll
            for (unsigned j = 0; j < 32; j += 4) {
                const unsigned p = j + lane/8;
                const unsigned t = (first + 2*p)*s.width + base + slot;
                const uint64_t limb = t < s.rows.live ? s.rows.lookup[2ull*t + (shift >> 6)] : 0;
                tile[32*slot + (p+4*slot)%32] = unsigned(limb >> (shift & 63));
            }
            __syncwarp();
            unsigned digits[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                digits[i] = tile[32*i + (lane + 4*i)%32];
            __syncwarp();
            const F scale = s.width > 8 ? s.src[base/8] : F{};
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                SelectorSum<F> sum{};
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    sum.add(table[64*i + 16*j + ((digits[i] >> (12-4*j)) & 15)]);
                const F x = F::reduce_scalar(sum.limbs);
                values[j] = s.width == 8 ? x : values[j] + scale*x;
            }
        }
        if (s.mode == octet_materialize && owner) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                s.dst[uint64_t(col+j)*s.len + row] = values[j];
        }
    }

    template<class Consume>
    __device__ void instructions(Consume consume) const {
        __shared__ F table[8*4*16];
        const unsigned stride = s.chunks.columns()*16;
#pragma unroll 1
        for (unsigned col = 0; col < 32; col += 4) {
            __syncthreads();
            for (unsigned k = threadIdx.x; k < 8*64; k += blockDim.x)
                table[k] = s.branches[(k/64)*stride + col*16 + k%64];
            __syncthreads();
            F lo[4]{}, hi[4]{};
            group(table, col, 2*pair, lo);
            group(table, col, 2*pair+1, hi);
            if (owner) consume(col, lo, hi);
        }
    }

    __device__ F address(unsigned col, unsigned row) const {
        const unsigned stride = s.chunks.columns()*16;
        F value{};
#pragma unroll 1
        for (unsigned base = 0; base < s.width; base += 8) {
            SelectorSum<F> sum{};
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                auto digit = s.rows.get(s.chunks, col, row*s.width+base+i);
                if (digit.hot) sum.add(s.branches[i*stride + col*16 + digit.value]);
            }
            const F x = F::reduce_scalar(sum.limbs);
            value = s.width == 8 ? x : value + s.src[base/8]*x;
        }
        if (s.mode == octet_materialize && owner)
            s.dst[uint64_t(col)*s.len + row] = value;
        return value;
    }

    __device__ void tail(unsigned col, F &lo, F &hi) const {
        lo = address(col, 2*pair);
        hi = address(col, 2*pair+1);
    }
};
}
