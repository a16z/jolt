#include "read_raf.cuh"
#include "jolt/lookup.cuh"
#include "jolt/rounds.cuh"
#include "jolt/suffixes.cuh"
#include <jolt/field/accum.cuh>

namespace read_raf {
constexpr unsigned KEYS = 65536;
__device__ unsigned tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ unsigned key(const uint64_t *bits, const uint8_t *flags, unsigned t, unsigned shift) {
    return unsigned(flags[t])*256 + uint8_t(jolt::lookup_index(bits,t) >> shift);
}

template<class F>
__device__ void count(const uint64_t *bits, const uint8_t *flags, unsigned n, unsigned shift,
                      const F *eq, unsigned log_width, F *u, unsigned *rank, unsigned *hist) {
    unsigned t=tid();
    if (t>=n) return;
    if (shift==120) {
        u[t]=eq[t & ((1u<<log_width)-1)] * eq[(1u<<log_width)+(t>>log_width)];
    } else {
        u[t]=u[t]*eq[uint8_t(jolt::lookup_index(bits,t)>>(shift+8))];
    }
    unsigned bucket=key(bits,flags,t,shift);
    unsigned peers=__match_any_sync(__activemask(),bucket);
    unsigned leader=__ffs(peers)-1, lane=t&31, first=0;
    if (lane==leader) first=atomicAdd(hist+bucket,__popc(peers));
    rank[t]=__shfl_sync(peers,first,leader)+__popc(peers&((1u<<lane)-1));
}

// Each lane scans 256 consecutive keys. Two scans give both the permutation
// offsets and the runs of at most RUN rows assigned to individual blocks.
__device__ void offsets(unsigned *hist, unsigned *jobs) {
    __shared__ unsigned a[256], b[256];
    const unsigned t=threadIdx.x, start=256*t;
    unsigned rows=0, runs=0;
#pragma unroll 1
    for (unsigned j=start;j<start+256;++j) {
        unsigned n=hist[j];
        hist[j]=rows;
        jobs[j]=runs;
        rows+=n;
        runs+=(n+RUN-1)/RUN;
    }
    a[t]=rows; b[t]=runs;
    __syncthreads();
    for (unsigned d=1;d<256;d*=2) {
        unsigned x=t>=d?a[t-d]:0, y=t>=d?b[t-d]:0;
        __syncthreads();
        a[t]+=x; b[t]+=y;
        __syncthreads();
    }
    rows=a[t]-rows; runs=b[t]-runs;
#pragma unroll 1
    for (unsigned j=start;j<start+256;++j) {
        hist[j]+=rows;
        jobs[j]+=runs;
    }
    if (t==255) jobs[KEYS]=b[t];
}

// Each u64 slot sums one 32-bit half-limb, so 2^32 contributions cannot
// overflow it. Every sum takes at most one contribution per row, and
// ReadRaf::plan declines traces above 2^30 cycles.
template<class F>
__device__ void scatter(F v, unsigned i, uint64_t *sums) {
    auto *dst=reinterpret_cast<unsigned long long *>(sums)+i*(2*F::LIMBS);
#pragma unroll
    for (int l=0;l<F::LIMBS;++l) {
        atomicAdd(dst+2*l,uint32_t(v.w[l]));
        atomicAdd(dst+2*l+1,v.w[l]>>32);
    }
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
    auto *src=sums+t*(2*F::LIMBS);
    jolt::detail::Wide<F::LIMBS+2> total{};
    uint64_t carry=0;
#pragma unroll
    for (int l=0;l<F::LIMBS;++l) {
        u128 v=(u128(src[2*l+1])<<32)+src[2*l]+carry;
        total.w[l]=uint64_t(v); carry=v>>64;
    }
    total.w[F::LIMBS]=carry;
    out[t]=F::reduce_scalar(total);
}

template<class F>
__device__ void bins(const uint64_t *bits,unsigned n,unsigned shift,unsigned canonical,
                     const unsigned *hist,const unsigned *jobs,const unsigned *order,
                     const F *u,const uint64_t *layout,uint64_t *sums) {
    const unsigned job=blockIdx.x;
    if (job>=jobs[KEYS]) return;
    unsigned k=0;
#pragma unroll
    for (unsigned step=KEYS/2;step;step>>=1)
        if (jobs[k+step]<=job) k+=step;
    const unsigned digit=k&255;
    const bool identity=(k>>15)!=0;
    const uint64_t spec=layout[(k>>8)&127];
    const unsigned slots=spec&7, base=(spec>>3)&0x1fff;
    const unsigned start=hist[k]+RUN*(job-jobs[k]);
    const unsigned end=min(start+RUN,k+1<KEYS?hist[k+1]:n);
    if (threadIdx.x/32*32+start>=end) return;
    jolt::SmallScalarAccumulator<F> left{},right{},suffix[SLOTS]{};
    F mass{},upper{};
#pragma unroll 1
    for (unsigned i=start+threadIdx.x;i<end;i+=blockDim.x) {
        unsigned row=order[i];
        F w=u[row];
        auto b=sfx_new(jolt::lookup_index(bits,row),shift);
        mass=mass+w;
        if (identity) {
            left.add_product(w,uint64_t(b.bits));
            right.add_product(w,uint64_t(b.bits>>64));
            if (canonical && (b.bits>>64)==(sfx_mask(shift)>>64)) upper=upper+w;
        } else {
            sfx_bits x,y;
            sfx_uninterleave(b,&x,&y);
            left.add_product(w,uint64_t(x.bits));
            right.add_product(w,uint64_t(y.bits));
        }
#pragma unroll
        for (unsigned s=0;s<SLOTS;++s) if (s<slots) {
            unsigned op=uint8_t(spec>>(16+8*s));
            suffix[s].add_product(w,sfx_eval(op,b));
        }
    }
    if (identity) {
        emit(mass,3*256+digit,sums);
        F v=left.reduce();
        if (shift>64) v=v+right.reduce()*(F::from_u64(UINT64_MAX)+F::from_u64(1));
        emit(v,4*256+digit,sums);
        if (canonical) emit(upper,5*256+digit,sums);
    } else {
        emit(mass,digit,sums);
        emit(left.reduce(),256+digit,sums);
        emit(right.reduce(),512+digit,sums);
    }
#pragma unroll
    for (unsigned s=0;s<SLOTS;++s) if (s<slots) emit(suffix[s].reduce(),(base+s)*256+digit,sums);
}

template<class F>
__device__ void flags(const uint8_t *flags,unsigned n,const F *eq,unsigned log_width,
                      unsigned tables,uint64_t *sums) {
    const unsigned t=tid();
    if (t>=n || !flags[t]) return;
    F weight=eq[t&((1u<<log_width)-1)]*eq[(1u<<log_width)+(t>>log_width)];
    unsigned table=flags[t]&127;
    if (table) scatter(weight,table-1,sums);
    if (flags[t]&128) scatter(weight,tables,sums);
}

template<class F>
struct Source {
    const uint64_t *bits;
    const uint8_t *flags;
    const F *tables,*src;
    unsigned live,cols;
    bool dense;
    __device__ F get(unsigned t,unsigned col) const {
        if (dense && t<live) return src[uint64_t(t)*cols+col];
        if (col==0) return tables[t<live?flags[t]:0];
        const u128 index=t<live?jolt::lookup_index(bits,t):0;
        const unsigned digits=16/(cols-1), start=(col-1)*digits;
        F result=tables[256*(1+start)+uint8_t(index>>(120-start*8))];
        for (unsigned j=start+1;j<start+digits;++j)
            result=result*tables[256*(1+j)+uint8_t(index>>(120-j*8))];
        return result;
    }

    __device__ F value(unsigned t,unsigned col,bool bind,F r,F *bound) const {
        if (!bind) return get(t,col);
        if (2*t>=live) return get(live,col);
        F a=get(2*t,col),b=get(2*t+1,col);
        F v=a+r*(b-a);
        bound[uint64_t(t)*cols+col]=v;
        return v;
    }
};

template<unsigned N,class F>
__device__ void cycle(Source<F> source,bool bind,F r,F *bound,jolt::RoundEq<F> eq,F *partials) {
    unsigned t=tid();
    F q[N+1]{};
    if ((bind?4ull:2ull)*t<source.live) {
        const F weight=eq(t);
#pragma unroll 1
        for (unsigned c=0;c<source.cols;++c) {
            F a=source.value(2*t,c,bind,r,bound);
            F b=source.value(2*t+1,c,bind,r,bound);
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
extern "C" __global__ void read_count__##S(const uint64_t *b,const uint8_t *f,unsigned n,unsigned shift,const F *e,unsigned l,F *u,unsigned *r,unsigned *h) { \
    read_raf::count(b,f,n,shift,e,l,u,r,h); \
} \
extern "C" __global__ void read_offsets__##S(unsigned *h,unsigned *j) { read_raf::offsets(h,j); } \
extern "C" __global__ void read_sort__##S(const uint64_t *b,const uint8_t *f,unsigned n,unsigned shift,const unsigned *h,const unsigned *r,unsigned *o) { \
    unsigned t=read_raf::tid(); if (t<n) o[h[read_raf::key(b,f,t,shift)]+r[t]]=t; \
} \
extern "C" __global__ void read_bins__##S(const uint64_t *b,unsigned n,unsigned shift,unsigned c,const unsigned *h,const unsigned *j,const unsigned *o,const F *u,const uint64_t *l,uint64_t *s) { \
    read_raf::bins(b,n,shift,c,h,j,o,u,l,s); \
} \
extern "C" __global__ void read_finish__##S(const uint64_t *s,unsigned n,F *out) { read_raf::finish(s,n,out); } \
extern "C" __global__ void read_flags__##S(const uint8_t *f,unsigned n,const F *e,unsigned l,unsigned t,uint64_t *s) { read_raf::flags(f,n,e,l,t,s); } \
extern "C" __global__ void read_cycle__##S(const uint64_t *b,const uint8_t *f,const F *v,const F *src,unsigned n,unsigned cols,unsigned dense,unsigned bind,F r,F *dst,const F *e,unsigned l,unsigned i,unsigned j,F *p) { \
    read_raf::Source<F> source{b,f,v,src,n,cols,bool(dense)}; \
    jolt::RoundEq<F> eq{e+i,e+j,l}; \
    if (cols<=5) read_raf::cycle<5>(source,bind,r,dst,eq,p); \
    else if (cols==9) read_raf::cycle<9>(source,bind,r,dst,eq,p); \
    else read_raf::cycle<17>(source,bind,r,dst,eq,p); \
} \
extern "C" __global__ void read_reduce__##S(const F *p,unsigned n,F *out) { jolt::reduce(p,n,out); }
READ_RAF(jolt::Bn254Fr,bn254_fr)
READ_RAF(jolt::Fp128,fp128)
