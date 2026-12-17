#include "read_raf.cuh"
#include "jolt/buckets.cuh"
#include "jolt/lookup.cuh"
#include "jolt/rounds.cuh"
#include "jolt/suffixes.cuh"
#include <jolt/field/accum.cuh>

namespace read_raf {
constexpr unsigned KEYS = 32768;
constexpr unsigned ZERO_GROUP = 1u << 31;

// Reserve the last 256 keys for the reusable zero-prefix mass.
__device__ unsigned key(unsigned flag, unsigned digit, bool reuse) {
    return reuse ? KEYS-256+flag : (flag&63)*512+((flag&128)<<1)+digit;
}

__device__ unsigned tid() { return blockIdx.x * blockDim.x + threadIdx.x; }

template<class F>
__device__ F load_weight(const F *u, uint64_t row) {
    F w;
    const auto *words=reinterpret_cast<const ulonglong2 *>(u+row);
#pragma unroll
    for (int i=0;i<F::LIMBS/2;++i) {
        const auto pair=words[i];
        w.w[2*i]=pair.x;
        w.w[2*i+1]=pair.y;
    }
    return w;
}

template<class F>
__device__ void store_weight(F *u, uint64_t row, F w) {
    auto *words=reinterpret_cast<ulonglong2 *>(u+row);
#pragma unroll
    for (int i=0;i<F::LIMBS/2;++i)
        words[i]=make_ulonglong2(w.w[2*i],w.w[2*i+1]);
}

template<class F>
__device__ void count(const uint64_t *bits, const uint8_t *flags, unsigned base, unsigned n, unsigned shift,
                      const F *eq, unsigned log_width, uint64_t reuse, F zero_prefix,
                      F *u, unsigned *rank, unsigned *hist) {
    if (tid()>=n) return;
    const unsigned t=base+tid();
    const uint64_t word=bits[2*t+(shift>>6)];
    const unsigned digit=uint8_t(word>>(shift&63));
    const unsigned flag=flags[t], code=flag&127;
    // Reuse through shift 72 requires the canonical upper-word
    // all-ones indicator to stay false, hence the strict bound.
    const bool zero=shift>=64 && word<255 && ((reuse>>code)&1);
    if (zero && shift>64 && shift!=120) {
        rank[tid()]=ZERO_GROUP;
        return;
    }
    const unsigned width=1u<<log_width;
    const F a=shift==120 ? load_weight(eq,t&(width-1)) : load_weight(u,t);
    const bool group=zero && shift==120;
    unsigned bucket=key(flag,digit,group);
    unsigned peers=__match_any_sync(__activemask(),bucket);
    unsigned leader=__ffs(peers)-1, lane=threadIdx.x&31, first=0;
    if (lane==leader) first=atomicAdd(hist+bucket,__popc(peers));
    // At most 2^23 ranks leave room for the digit and group.
    unsigned offset=__shfl_sync(peers,first,leader)+__popc(peers&((1u<<lane)-1));
    rank[tid()]=(group?ZERO_GROUP:0)|(digit<<23)|offset;
    if (shift==120) {
        store_weight(u,t,a*load_weight(eq,width+(t>>log_width)));
    } else {
        const uint8_t previous=shift==56 ? bits[2*t+1] : word>>((shift+8)&63);
        store_weight(u,t,a*(zero ? zero_prefix : load_weight(eq,previous)));
    }
}

// Pack rows low and jobs high. Neither total exceeds the window size.
__device__ uint64_t totals(unsigned rows) {
    return rows+(uint64_t((rows+RUN-1)/RUN)<<32);
}

__device__ uint64_t inclusive(uint64_t value) {
#pragma unroll
    for (unsigned d=1;d<32;d*=2) {
        uint64_t other=__shfl_up_sync(0xffffffffu,value,d);
        if ((threadIdx.x&31)>=d) value+=other;
    }
    return value;
}

__device__ void offsets(unsigned *hist, unsigned *jobs) {
    __shared__ uint64_t sums[32];
    const unsigned lane=threadIdx.x&31, warp=threadIdx.x/32;
    const unsigned begin=warp*(KEYS/32), end=begin+KEYS/32;
    uint64_t local=0;
#pragma unroll 4
    for (unsigned i=begin+lane;i<end;i+=32) local+=totals(hist[i]);
    local=inclusive(local);
    if (lane==31) sums[warp]=local;
    __syncthreads();
    const uint64_t subtotal=sums[lane];
    uint64_t base=__shfl_sync(0xffffffffu,inclusive(subtotal)-subtotal,warp);
    for (unsigned i=begin/4+lane;i<end/4;i+=32) {
        const uint4 chunk=reinterpret_cast<const uint4*>(hist)[i];
        const uint64_t a=totals(chunk.x), b=a+totals(chunk.y), c=b+totals(chunk.z);
        const uint64_t x=c+totals(chunk.w), sum=inclusive(x), offset=base+sum-x;
        reinterpret_cast<uint4*>(hist)[i]=make_uint4(uint32_t(offset),uint32_t(offset+a),
                                                    uint32_t(offset+b),uint32_t(offset+c));
        reinterpret_cast<uint4*>(jobs)[i]=make_uint4(offset>>32,(offset+a)>>32,
                                                    (offset+b)>>32,(offset+c)>>32);
        base+=__shfl_sync(0xffffffffu,sum,31);
    }
    if (threadIdx.x==1023) jobs[KEYS]=base>>32;
}

template<class F>
__device__ void scatter(F v, unsigned i, uint64_t *sums) {
    jolt::bucket_add(sums + i*(2*F::LIMBS), v);
}

template<class F>
__device__ void emit(F v, unsigned i, uint64_t *sums) {
    F total=jolt::warp_sum(v);
    if (threadIdx.x%32==0) scatter(total,i,sums);
}

template<class F>
__device__ void finish(const uint64_t *sums,unsigned n,F *out) {
    const unsigned t=tid();
    if (t>=n) return;
    out[t] = jolt::bucket_sum<F>(sums + t*(2*F::LIMBS));
}

// Several common suffixes are already among the three family sums.
enum class Slot { One, Left, Right, Evaluate };

__device__ Slot slot(unsigned op, bool identity) {
    if (op==0) return Slot::One;
    if (identity && op==8) return Slot::Left; // LowerWord
    if (identity ? op==7 : op==5) return Slot::Right; // UpperWord or RightOperand
    return Slot::Evaluate;
}

template<class F>
__device__ void bins(const uint64_t *bits,unsigned n,unsigned shift,unsigned canonical,unsigned lanes,
                     const unsigned *hist,const unsigned *jobs,const unsigned *order,
                     const F *u,const uint64_t *layout,uint64_t *sums) {
    const unsigned job=blockIdx.x;
    if (job>=jobs[KEYS]) return;
    unsigned k=0;
#pragma unroll
    for (unsigned step=KEYS/2;step;step>>=1)
        if (jobs[k+step]<=job) k+=step;
    const bool group=k>=KEYS-256;
    const unsigned code=group ? k&127 : k>>9;
    const unsigned digit=group ? 256*lanes : k&255;
    const unsigned stride=group ? 1 : 256;
    const bool identity=k&(group?128:256);
    const uint64_t spec=layout[code];
    const unsigned slots=spec&7, base=(spec>>3)&0x1fff;
    const unsigned start=hist[k]+RUN*(job-jobs[k]);
    const unsigned end=min(start+RUN,k+1<KEYS?hist[k+1]:n);
    if (threadIdx.x/32*32+start>=end) return;
    Slot kinds[5];
    bool decode=!identity;
#pragma unroll
    for (unsigned s=0;s<5;++s) {
        kinds[s]=slot(uint8_t(spec>>(16+8*s)),identity);
        if (s<slots && kinds[s]==Slot::Evaluate) decode=true;
    }
    jolt::SmallScalarAccumulator<F> left{},right{},suffix[5]{};
    F mass{},upper{};
    const u128 mask=sfx_mask(shift);
    const auto *indices=reinterpret_cast<const ulonglong2 *>(bits);
    unsigned i=start+threadIdx.x;
    unsigned row=i<end ? order[i] : 0;
#pragma unroll 1
    for (;i<end;i+=blockDim.x) {
        const F w=load_weight(u,row);
        const auto index=indices[row];
        if (i+blockDim.x<end) row=order[i+blockDim.x];
        const sfx_bits b{(u128(index.y)<<64|index.x)&mask,shift};
        sfx_bits x{},y{};
        if (decode) sfx_uninterleave(b,&x,&y);
        mass=mass+w;
        if (identity) {
            left.add_product(w,uint64_t(b.bits));
            if (shift>64) {
                right.add_product(w,uint64_t(b.bits>>64));
                if (canonical && (b.bits>>64)==(mask>>64)) upper=upper+w;
            }
        } else {
            left.add_product(w,uint64_t(x.bits));
            right.add_product(w,uint64_t(y.bits));
        }
#pragma unroll
        for (unsigned s=0;s<5;++s) if (s<slots && kinds[s]==Slot::Evaluate) {
            unsigned op=uint8_t(spec>>(16+8*s));
            suffix[s].add_product(w,sfx_eval(op,b,x,y));
        }
    }
    const F l=left.reduce(), r=right.reduce();
    if (identity) {
        emit(mass,3*stride+digit,sums);
        F v=l;
        if (shift>64) v=v+r*(F::from_u64(UINT64_MAX)+F::from_u64(1));
        emit(v,4*stride+digit,sums);
        if (canonical) emit(shift>64?upper:mass,5*stride+digit,sums);
    } else {
        emit(mass,digit,sums);
        emit(l,stride+digit,sums);
        emit(r,2*stride+digit,sums);
    }
#pragma unroll
    for (unsigned s=0;s<5;++s) if (s<slots) {
        F v=kinds[s]==Slot::One ? mass : kinds[s]==Slot::Left ? l :
            kinds[s]==Slot::Right ? r : suffix[s].reduce();
        emit(v,(base+s)*stride+digit,sums);
    }

}

template<class F>
__device__ void flags(const uint8_t *flags,unsigned n,const F *eq,unsigned log_width,
                      unsigned tables,uint64_t *sums) {
    // Common opcodes collide even across blocks. Accumulate their half-limb
    // sums locally before publishing a single contribution per block.
    __shared__ uint64_t local[65*2*F::LIMBS];
    const unsigned slots=(tables+1)*2*F::LIMBS;
    for (unsigned j=threadIdx.x;j<slots;j+=blockDim.x) local[j]=0;
    __syncthreads();
    for (unsigned t=tid();t<n;t+=blockDim.x*gridDim.x) {
        const uint8_t flag=flags[t];
        if (!flag) continue;
        const F weight=eq[t&((1u<<log_width)-1)]*eq[(1u<<log_width)+(t>>log_width)];
        const unsigned table=flag&127;
        if (table) scatter(weight,table-1,local);
        if (flag&128) scatter(weight,tables,local);
    }
    __syncthreads();
    for (unsigned j=threadIdx.x;j<slots;j+=blockDim.x)
        if (local[j]) atomicAdd(reinterpret_cast<unsigned long long *>(sums+j),local[j]);
}

template<class F>
__device__ void table(F *values) {
    const unsigned t=tid();
    if (t>=8*65536) return;
    const F *digits=values+256+512*(t>>16);
    values[17*256+t]=digits[uint8_t(t>>8)]*digits[256+uint8_t(t)];
}

template<class F>
struct Source {
    const uint64_t *bits;
    const uint8_t *flags;
    const F *tables,*src;
    unsigned live,cols;
    bool dense;
    __device__ F get(unsigned t,unsigned col) const {
        if (dense && t<live) return load_weight(src,uint64_t(t)*cols+col);
        if (col==0) return load_weight(tables,t<live?flags[t]:0);
        if (cols==9) {
            const unsigned digit=t<live ? uint16_t(bits[2*t+(col<=4)]>>(16*((8-col)&3))) : 0;
            return load_weight(tables,17*256+(col-1)*65536+digit);
        }
        const u128 index=t<live?jolt::lookup_index(bits,t):0;
        const unsigned digits=16/(cols-1), start=(col-1)*digits;
        F result=tables[256*(1+start)+uint8_t(index>>(120-start*8))];
        for (unsigned j=start+1;j<start+digits;++j)
            result=result*tables[256*(1+j)+uint8_t(index>>(120-j*8))];
        return result;
    }

    __device__ F value(unsigned t,unsigned col,unsigned width,F r,F *bound) const {
        if (width==1) return get(t,col);
        if (uint64_t(t)*width>=live) return get(live,col);
        const unsigned start=t*width;
        F v{};
        if (width==2) {
            F a=get(start,col),b=get(start+1,col);
            v=a+r*(b-a);
        } else {
            jolt::Accumulator<F> sum{};
            for (unsigned k=0;k<width;++k)
                sum.add_product(src[k],get(start+k,col));
            v=sum.reduce();
        }
        if (bound) store_weight(bound,uint64_t(t)*cols+col,v);
        return v;
    }
};

// A degree-D product needs D samples and its leading coefficient.
// Extend at consecutive integers by advancing the backward differences.
// The D-th difference is D! times the leading coefficient, including
// when a constant factor makes that coefficient zero.
template<int D, int Count, class F>
__device__ void extend(F (&v)[Count], F leading) {
    F delta[D];
#pragma unroll
    for (int i=0;i<D;++i) delta[i]=v[D-1-i];
#pragma unroll
    for (int order=1;order<D;++order)
#pragma unroll
        for (int i=D-1;i>=order;--i) delta[i]=delta[i-1]-delta[i];
    F top=leading;
    if constexpr (D==2) top=leading+leading;
    if constexpr (D>2) {
        unsigned factorial=1;
#pragma unroll
        for (int i=2;i<=D;++i) factorial*=i;
        jolt::SmallScalarAccumulator<F> sum{};
        sum.add_product(leading,factorial);
        top=sum.reduce();
    }
#pragma unroll
    for (int i=D;i<Count;++i) {
        delta[D-1]=delta[D-1]+top;
#pragma unroll
        for (int j=D-2;j>=0;--j) delta[j]=delta[j]+delta[j+1];
        v[i]=delta[0];
    }
}

template<class F>
struct Pair {
    Source<F> source;
    unsigned t,width;
    F r,weight;
    F *bound;

    template<int First,int D,int Count>
    __device__ F product(F (&q)[Count]) const {
        F leading;
        if constexpr (D==1) {
            q[0]=source.value(2*t,First,width,r,bound);
            leading=source.value(2*t+1,First,width,r,bound)-q[0];
            if constexpr (First==0) {
                q[0]=q[0]*weight;
                leading=leading*weight;
            }
        } else {
            F left[D],right[D];
            const F a=product<First,D/2>(left);
            const F b=product<First+D/2,D-D/2>(right);
#pragma unroll
            for (int i=0;i<D;++i) q[i]=left[i]*right[i];
            leading=a*b;
        }
        if constexpr (D<Count) extend<D>(q,leading);
        return leading;
    }
};

// Without inlining, nvcc 12.8 generates an invalid RoundEq pointer load on SM120.
template<class F>
__device__ __forceinline__ void cycle9(Source<F> source,unsigned width,F r,F *bound,jolt::RoundEq<F> eq,F *partials) {
    const unsigned t=tid();
    F q[9]{},leading{};
    if (2ull*width*t<source.live) {
        source.cols=9;
        Pair<F> pair{source,t,width,r,eq(t),bound};
        leading=pair.template product<0,9>(q);
    }
#pragma unroll
    for (unsigned j=0;j<9;++j) jolt::partial(q[j],j,partials);
    jolt::partial(leading,9,partials);
}

template<unsigned N,class F>
__device__ void cycle(Source<F> source,unsigned width,F r,F *bound,jolt::RoundEq<F> eq,F *partials) {
    unsigned t=tid();
    F q[N+1]{};
    if (2ull*width*t<source.live) {
        const F weight=eq(t);
#pragma unroll 1
        for (unsigned c=0;c<source.cols;++c) {
            F a=source.value(2*t,c,width,r,bound);
            F b=source.value(2*t+1,c,width,r,bound);
            F step=b-a,x=a;
#pragma unroll
            for (unsigned j=0;j<N;++j) {
                q[j]=(c?q[j]:weight)*x;
                x=x+step;
            }
            q[N]=(c?q[N]:weight)*step;
        }
    }
#pragma unroll 1
    for (unsigned j=0;j<=source.cols;++j)
        jolt::partial(j==source.cols?q[N]:q[j],j,partials);
}
}

#define READ_RAF(F,S) \
extern "C" __global__ void read_clear__##S(unsigned n,uint64_t *s,unsigned *h) { \
    const unsigned t=read_raf::tid(); if (t<n) s[t]=0; if (t<read_raf::KEYS) h[t]=0; \
} \
extern "C" __global__ void read_count__##S(const uint64_t *b,const uint8_t *f,unsigned base,unsigned n,unsigned shift,const F *e,unsigned l,uint64_t reuse,F zero,F *u,unsigned *r,unsigned *h) { \
    read_raf::count(b,f,base,n,shift,e,l,reuse,zero,u,r,h); \
} \
extern "C" __global__ void read_offsets__##S(unsigned *h,unsigned *j) { read_raf::offsets(h,j); } \
extern "C" __global__ void read_sort__##S(const uint8_t *f,unsigned base,unsigned n,unsigned shift,const unsigned *h,const unsigned *r,unsigned *o) { \
    unsigned t=read_raf::tid(); if (t>=n) return; \
    unsigned packed=r[t]; bool group=packed&read_raf::ZERO_GROUP; \
    if (group && shift!=120) return; \
    unsigned key=read_raf::key(f[base+t],uint8_t(packed>>23),group); \
    o[h[key]+(packed&0x7fffffu)]=base+t; \
} \
extern "C" __global__ void read_bins__##S(const uint64_t *b,unsigned n,unsigned shift,unsigned c,unsigned lanes,const unsigned *h,const unsigned *j,const unsigned *o,const F *u,const uint64_t *l,uint64_t *s) { \
    read_raf::bins(b,n,shift,c,lanes,h,j,o,u,l,s); \
} \
extern "C" __global__ void read_finish__##S(const uint64_t *s,unsigned n,F *out) { read_raf::finish(s,n,out); } \
extern "C" __global__ void read_flags__##S(const uint8_t *f,unsigned n,const F *e,unsigned l,unsigned t,uint64_t *s) { read_raf::flags(f,n,e,l,t,s); } \
extern "C" __global__ void read_table__##S(F *v) { read_raf::table(v); } \
extern "C" __global__ void read_cycle__##S(const uint64_t *b,const uint8_t *f,const F *v,const F *src,unsigned n,unsigned cols,unsigned dense,unsigned width,unsigned store,F r,F *dst,const F *e,unsigned l,unsigned i,unsigned j,F *p) { \
    read_raf::Source<F> source{b,f,v,src,n,cols,bool(dense)}; \
    jolt::RoundEq<F> eq{e+i,e+j,l}; \
    if (cols<=5) read_raf::cycle<5>(source,width,r,store?dst:nullptr,eq,p); \
    else if (cols==9) read_raf::cycle9(source,width,r,store?dst:nullptr,eq,p); \
    else read_raf::cycle<17>(source,width,r,store?dst:nullptr,eq,p); \
} \
extern "C" __global__ void read_reduce__##S(const F *p,unsigned n,F *out) { jolt::reduce(p,n,out); }
READ_RAF(jolt::Bn254Fr,bn254_fr)
READ_RAF(jolt::Fp128,fp128)
