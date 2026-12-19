#include "read_raf.cuh"
#include "jolt/buckets.cuh"
#include "jolt/lookup.cuh"
#include "jolt/rounds.cuh"
#include "jolt/suffixes.cuh"
#include <jolt/field/accum.cuh>

namespace read_raf {
constexpr unsigned BUCKETS = 256 + 16;
constexpr unsigned EQ_OFFSET = 16 * 256;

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

// The 16 extra buckets hold rows that contribute at digit zero for
// their first 1..16 phases. Only no-table zero indices can wait for all 16.
struct Row {
    ulonglong2 index;
    unsigned compact, zeros, wait;

    __device__ Row(const uint64_t *bits, unsigned flag, unsigned t,
                   const uint64_t *layout, uint64_t reuse)
        : index(reinterpret_cast<const ulonglong2 *>(bits)[t]) {
        const unsigned code=flag&127;
        compact=2*unsigned(layout[code])+(flag>>7);
        zeros=index.y ? __clzll(index.y)/8 : 8+__clzll(index.x)/8;
        wait=(reuse>>code)&1 ? min(zeros,15u) : 0;
        // An all-ones upper suffix starts contributing to the canonical
        // indicator one phase before the first nonzero digit.
        if ((flag&128) && wait && wait<8 && index.y==(UINT64_MAX>>(8*wait))) --wait;
        if (!code && zeros==16) wait=16;
    }

    __device__ unsigned digit(unsigned shift) const {
        return uint8_t((shift>=64 ? index.y : index.x)>>(shift&63));
    }

    __device__ unsigned key(unsigned shift,unsigned bins) const {
        unsigned d=shift==120 && wait ? 255+wait : digit(shift);
        return d*bins+compact;
    }
};

__device__ void count(unsigned *hist,unsigned key) {
    const unsigned peers=__match_any_sync(__activemask(),key);
    if ((threadIdx.x&31)==unsigned(__ffs(peers)-1)) atomicAdd(hist+key,__popc(peers));
}

__device__ unsigned claim(unsigned *cursor,unsigned key) {
    const unsigned peers=__match_any_sync(__activemask(),key);
    const unsigned lane=threadIdx.x&31, leader=__ffs(peers)-1;
    unsigned base=0;
    if (lane==leader) base=atomicAdd(cursor+key,__popc(peers));
    return __shfl_sync(peers,base,leader)+__popc(peers&((1u<<lane)-1));
}

template<class F>
__device__ void seed(const uint64_t *bits,const uint8_t *flags,unsigned base,unsigned n,
                     const uint64_t *layout,unsigned bins,uint64_t reuse,unsigned *hist,
                     unsigned *plan,unsigned shift,const F *eq,unsigned log_width,
                     F *weights,F *metadata) {
    if (tid()>=n) return;
    const unsigned t=base+tid(),phase=(120-shift)/8;
    const Row row(bits,flags[t],t,layout,reuse);
    if (phase==0 || phase>=row.wait) {
        const unsigned at=claim(plan+2*(BUCKETS*bins+1),row.key(shift,bins));
        const unsigned width=1u<<log_width;
        F weight=load_weight(eq,EQ_OFFSET+(t&(width-1)))*
                 load_weight(eq,EQ_OFFSET+width+(t>>log_width));
        ulonglong2 meta=row.index;
        if (phase) {
            // The previous digit fits above the current suffix. Defer
            // its factor to the sorted reduction to shorten this chain.
            meta.y=(meta.y&0x00ffffffffffffffull)|(uint64_t(row.digit(shift+8))<<56);
            const unsigned start=min(phase-1,row.zeros);
            if (start) weight=weight*load_weight(eq,257*start-1);
#pragma unroll 1
            for (unsigned p=start;p<phase-1;++p)
                weight=weight*load_weight(eq,257*p+row.digit(120-8*p));
        }
        store_weight(weights,at,weight);
        reinterpret_cast<ulonglong2 *>(metadata)[at]=meta;
    }
    if (shift && phase+1>=row.wait) count(hist,row.key(shift-8,bins));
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

__device__ void offsets(unsigned keys,unsigned *hist,unsigned *plan) {
    __shared__ uint64_t sums[8];
    const unsigned lane=threadIdx.x&31,warp=threadIdx.x/32;
    const unsigned tiles=keys/32;
    const unsigned begin=32*(warp*tiles/8),end=32*((warp+1)*tiles/8);
    uint64_t local=0;
    for (unsigned i=begin+lane;i<end;i+=32) local+=totals(hist[i]);
    local=inclusive(local);
    if (lane==31) sums[warp]=local;
    __syncthreads();
    const uint64_t subtotal=lane<8?sums[lane]:0;
    uint64_t base=__shfl_sync(0xffffffffu,inclusive(subtotal)-subtotal,warp);
    auto *jobs=plan+keys+1,*cursor=jobs+keys+1;
    for (unsigned i=begin+lane;i<end;i+=32) {
        const uint64_t x=totals(hist[i]), sum=inclusive(x), prefix=base+sum-x;
        hist[i]=0;
        plan[i]=cursor[i]=uint32_t(prefix);
        jobs[i]=prefix>>32;
        base+=__shfl_sync(0xffffffffu,sum,31);
    }
    if (threadIdx.x==255) {
        plan[keys]=uint32_t(base);
        jobs[keys]=base>>32;
    }
}

// Every sum takes at most one contribution per row, and ReadRaf::plan
// declines traces above 2^30 cycles, inside bucket_add's 2^32 capacity.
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
    const Suffix suffix = Suffix(op);
    if (suffix==Suffix::One) return Slot::One;
    if (identity && suffix==Suffix::LowerWord) return Slot::Left;
    if (identity ? suffix==Suffix::UpperWord : suffix==Suffix::RightOperand) return Slot::Right;
    return Slot::Evaluate;
}

template<class F>
struct Strip {
    const F *weights,*owed;
    const ulonglong2 *meta;
    unsigned start,end,step,shift,digit,stride;
    bool identity,canonical;
    uint64_t spec;
    uint64_t *sums;

    // Positive Op specializes a common (One, Op) suffix pair. A table
    // with no slots shares the same family path. Other layouts stay dynamic.
    template<int Op>
    __device__ __forceinline__ void reduce() const {
        const unsigned slots=Op<0 ? spec&7 : Op==0 ? 0 : 2;
        const unsigned base=(spec>>3)&0x1fff;
        Slot kinds[SLOTS];
        bool decode=!identity;
#pragma unroll
        for (unsigned s=0;s<SLOTS;++s) {
            const unsigned op=Op<0 ? uint8_t(spec>>(16+8*s)) : s==0 ? 0 : Op;
            kinds[s]=slot(op,identity);
            if (s<slots && kinds[s]==Slot::Evaluate) decode=true;
        }
        jolt::SmallScalarAccumulator<F> left{},right{},suffix[SLOTS]{};
        F mass{},upper{};
        const u128 mask=sfx_mask(shift);
#pragma unroll 1
        for (unsigned i=start+threadIdx.x;i<end;i+=step) {
            const auto index=meta[i];
            F w=load_weight(weights,i);
            if (owed) w=w*load_weight(owed,index.y>>56);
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
            for (unsigned s=0;s<SLOTS;++s) if (s<slots && kinds[s]==Slot::Evaluate) {
                const unsigned op=uint8_t(spec>>(16+8*s));
                const uint64_t value=Op<0 ? sfx_eval(op,b,x,y) : sfx_value(Op,b,x,y);
                suffix[s].add_product(w,value);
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
        for (unsigned s=0;s<SLOTS;++s) if (s<slots) {
            F v=kinds[s]==Slot::One ? mass : kinds[s]==Slot::Left ? l :
                kinds[s]==Slot::Right ? r : suffix[s].reduce();
            emit(v,(base+s)*stride+digit,sums);
        }
    }
};

template<class F>
__device__ void bins(unsigned shift,unsigned canonical,unsigned lanes,unsigned bins,
                     const unsigned *plan,const F *weights,const F *metadata,
                     const F *eq,const uint64_t *layout,uint64_t *sums) {
    const unsigned keys=bins*BUCKETS,job=blockIdx.x;
    const auto *jobs=plan+keys+1;
    if (job>=jobs[keys]) return;
    unsigned k=0,hi=keys;
    while (hi>k+1) {
        const unsigned mid=(k+hi)/2;
        if (jobs[mid]<=job) k=mid; else hi=mid;
    }
    const unsigned start=plan[k]+blockDim.x*(job-jobs[k]),end=plan[k+1];
    if (threadIdx.x/32*32+start>=end) return;
    const unsigned step=blockDim.x*(jobs[k+1]-jobs[k]);
    const unsigned bucket=k/bins,compact=k%bins;
    const unsigned digit=bucket>=256 ? 256*lanes+(bucket-256) : bucket;
    const uint64_t spec=layout[64+compact/2];
    const F *owed=shift==120 ? nullptr : eq+257*((112-shift)/8);
    const Strip<F> strip{weights,owed,reinterpret_cast<const ulonglong2 *>(metadata),
                         start,end,step,shift,digit,bucket>=256?16u:256u,
                         bool(compact&1),bool(canonical),spec,sums};
    if constexpr (F::LIMBS==2) {
        if (!(spec&7)) return strip.template reduce<0>();
        if ((spec&7)==2 && uint8_t(spec>>16)==0) {
#define PAIR(OP) case OP: return strip.template reduce<OP>()
            switch (uint8_t(spec>>24)) {
                PAIR(1); PAIR(2); PAIR(3); PAIR(4); PAIR(7); PAIR(8); PAIR(9);
                PAIR(36); PAIR(37); PAIR(38); PAIR(39); PAIR(45); PAIR(46); PAIR(47);
            }
#undef PAIR
        }
    }
    strip.template reduce<-1>();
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
    if constexpr (F::LIMBS==2) {
        // Keep only the two borders of each 256 x 256 pair table in L1.
        if (t>=16*256) return;
        const F *digits=values+256+512*(t>>9);
        values[17*256+t]=digits[(t&256)?uint8_t(t):0]*digits[256+((t&256)?0:uint8_t(t))];
        if (!t) {
            F high=values[256];
#pragma unroll
            for (unsigned i=2;i<=8;++i) high=high*values[256*i];
            values[33*256]=high;
        }
    } else {
        if (t>=8*65536) return;
        const F *digits=values+256+512*(t>>16);
        values[17*256+t]=digits[uint8_t(t>>8)]*digits[256+uint8_t(t)];
    }
}

template<class F>
struct Source {
    const uint64_t *bits;
    const uint8_t *flags;
    const F *tables,*src;
    unsigned live,cols;
    bool dense;
    __device__ F factor(unsigned col,unsigned digit) const {
        if constexpr (F::LIMBS==2) {
            const unsigned a=digit>>8,b=digit&255,base=(col-1)*512;
            if (!a || !b) return load_weight(tables,17*256+base+(!a ? b : 256+a));
            return load_weight(tables,256+base+a)*load_weight(tables,512+base+b);
        } else {
            return load_weight(tables,17*256+(col-1)*65536+digit);
        }
    }

    __device__ F get(unsigned t,unsigned col) const {
        if (dense && t<live) return load_weight(src,uint64_t(t)*cols+col);
        if (col==0) return load_weight(tables,t<live?flags[t]:0);
        if (cols==9) {
            const unsigned digit=t<live ? uint16_t(bits[2*t+(col<=4)]>>(16*((8-col)&3))) : 0;
            return factor(col,digit);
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

// Keep a pair's native lookup indices and flags in registers across all
// nine factors. Width is the number of original rows in a bound entry.
template<int Width>
struct Window {
    ulonglong2 rows[2*Width];
    uint64_t flags=0;

    template<class F>
    __device__ bool load(Source<F> source,uint64_t start) {
        uint64_t high=0;
#pragma unroll
        for (unsigned i=0;i<2*Width;++i) {
            const uint64_t j=start+i;
            rows[i]=j<source.live ? reinterpret_cast<const ulonglong2 *>(source.bits)[j] :
                make_ulonglong2(0,0);
            if (j<source.live) flags|=uint64_t(source.flags[j])<<(8*i);
            high|=rows[i].y;
        }
        return __all_sync(0xffffffffu,!high);
    }

    template<unsigned Col,class F>
    __device__ F get(Source<F> source,unsigned i) const {
        if constexpr (!Col) return load_weight(source.tables,uint8_t(flags>>(8*i)));
        else {
            const uint64_t word=Col<=4 ? rows[i].y : rows[i].x;
            return source.factor(Col,uint16_t(word>>(16*((8-Col)&3))));
        }
    }
};
template<> struct Window<0> {};

template<class F,int Width,bool Low=false>
struct Pair {
    Source<F> source;
    unsigned t,width;
    F r,weight;
    F *bound;
    const Window<Width> &window;

    template<unsigned Col,unsigned Side>
    __device__ F endpoint() const {
        const unsigned row=2*t+Side;
        if constexpr (!Width) return source.value(row,Col,width,r,bound);
        else {
            constexpr unsigned i=Side*Width;
            F v=window.template get<Col>(source,i);
            if constexpr (Width==2) v=v+r*(window.template get<Col>(source,i+1)-v);
            if constexpr (Width==4) {
                // Sum the odd prefix weights to recover the low-bit bind.
                const F low=source.src[1]+source.src[3];
                F b=window.template get<Col>(source,i+2);
                v=v+low*(window.template get<Col>(source,i+1)-v);
                b=b+low*(window.template get<Col>(source,i+3)-b);
                v=v+r*(b-v);
            }
            if (bound && uint64_t(row)*Width<source.live)
                store_weight(bound,uint64_t(row)*9+Col,v);
            return v;
        }
    }

    template<int First,int D,int Count>
    __device__ F product(F (&q)[Count]) const {
        F leading;
        if constexpr (D==1) {
            constexpr unsigned col=Low && First!=0 ? First+4 : First;
            const F a=endpoint<col,0>(),b=endpoint<col,1>();
            q[0]=Width ? b : a;
            leading=b-a;
            if constexpr (First==0) {
                q[0]=q[0]*weight;
                leading=leading*weight;
            }
        } else {
            constexpr int N=Count<D?Count:D;
            F left[N],right[N];
            const F a=product<First,D/2>(left);
            const F b=product<First+D/2,D-D/2>(right);
#pragma unroll
            for (int i=0;i<N;++i) q[i]=left[i]*right[i];
            leading=a*b;
        }
        if constexpr (D<Count) extend<D>(q,leading);
        return leading;
    }
};

// Without inlining, nvcc 12.8 generates an invalid RoundEq pointer load on SM120.
template<int Width,class F>
__device__ __forceinline__ void cycle9(Source<F> source,unsigned width,F r,F *bound,jolt::RoundEq<F> eq,F *partials) {
    const unsigned t=tid();
    constexpr int Count=Width?8:9;
    if constexpr (Width) width=Width;
    const uint64_t start=2ull*width*t;
    Window<Width> window;
    bool low=false;
    if constexpr (Width) low=window.load(source,start);
    F q[Count]{},leading{};
    if (start<source.live) {
        source.cols=9;
        if (low) {
            // The four high factors are constant through every bind, so
            // the degree-nine coefficient vanishes without any division.
            if (bound) {
#pragma unroll
                for (unsigned col=1;col<=4;++col) {
                    F v=load_weight(source.tables,17*256+512*(col-1));
                    store_weight(bound,uint64_t(2*t)*9+col,v);
                    if (start+width<source.live) store_weight(bound,uint64_t(2*t+1)*9+col,v);
                }
            }
            Pair<F,Width,true> pair{source,t,width,r,eq(t)*load_weight(source.tables,33*256),bound,window};
            pair.template product<0,5>(q);
        } else {
            Pair<F,Width> pair{source,t,width,r,eq(t),bound,window};
            leading=pair.template product<0,9>(q);
        }
    }
    __shared__ F sums[Count+1][4];
#pragma unroll
    for (unsigned j=0;j<=Count;++j) {
        const F sum=jolt::warp_sum(j==Count?leading:q[j]);
        if (threadIdx.x%32==0) sums[j][threadIdx.x/32]=sum;
    }
    __syncthreads();
    if (threadIdx.x<=Count) {
        const F *v=sums[threadIdx.x];
        partials[uint64_t(threadIdx.x)*gridDim.x+blockIdx.x]=(v[0]+v[1])+(v[2]+v[3]);
    }
}

template<class F>
__device__ __forceinline__ void dispatch9(Source<F> source,unsigned width,bool compact,F r,F *bound,jolt::RoundEq<F> eq,F *partials) {
    if constexpr (F::LIMBS==2) {
        if (compact) {
            if (width==1) return cycle9<1>(source,width,r,bound,eq,partials);
            if (width==2) return cycle9<2>(source,width,r,bound,eq,partials);
            return cycle9<4>(source,width,r,bound,eq,partials);
        }
    }
    cycle9<0>(source,width,r,bound,eq,partials);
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
extern "C" __global__ void read_clear__##S(unsigned n,uint64_t *s,unsigned count,unsigned *h) { \
    const unsigned t=read_raf::tid(); if (t<n) s[t]=0; if (t<count) h[t]=0; \
} \
extern "C" __global__ void read_count__##S(const uint64_t *b,const uint8_t *f,unsigned base,unsigned n,const uint64_t *l,unsigned bins,uint64_t reuse,unsigned offset,unsigned *h) { \
    if (read_raf::tid()>=n) return; \
    const unsigned t=base+read_raf::tid(); \
    read_raf::count(h+offset,read_raf::Row(b,f[t],t,l,reuse).key(120,bins)); \
} \
extern "C" __global__ void read_offsets__##S(unsigned keys,unsigned offset,unsigned *h,unsigned *p) { \
    read_raf::offsets(keys,h+offset,p); \
} \
extern "C" __global__ void read_seed__##S(const uint64_t *b,const uint8_t *f,unsigned base,unsigned n,const uint64_t *l,unsigned bins,uint64_t reuse,unsigned offset,unsigned *h,unsigned *p,unsigned shift,const F *eq,unsigned log_width,F *w,F *m) { \
    read_raf::seed(b,f,base,n,l,bins,reuse,h+offset,p,shift,eq,log_width,w,m); \
} \
extern "C" __global__ void read_bins__##S(unsigned shift,unsigned c,unsigned lanes,unsigned bins,const unsigned *p,const F *w,const F *m,const F *eq,const uint64_t *l,uint64_t *s) { \
    read_raf::bins(shift,c,lanes,bins,p,w,m,eq,l,s); \
} \
extern "C" __global__ void read_finish__##S(const uint64_t *s,unsigned n,F *out) { read_raf::finish(s,n,out); } \
extern "C" __global__ void read_flags__##S(const uint8_t *f,unsigned n,const F *e,unsigned l,unsigned t,uint64_t *s) { read_raf::flags(f,n,e,l,t,s); } \
extern "C" __global__ void read_table__##S(F *v) { read_raf::table(v); } \
extern "C" __global__ void read_cycle__##S(const uint64_t *b,const uint8_t *f,const F *v,const F *src,unsigned n,unsigned cols,unsigned dense,unsigned width,unsigned store,unsigned compact,F r,F *dst,const F *e,unsigned l,unsigned i,unsigned j,F *p) { \
    read_raf::Source<F> source{b,f,v,src,n,cols,bool(dense)}; \
    jolt::RoundEq<F> eq{e+i,e+j,l}; \
    if (cols<=5) read_raf::cycle<5>(source,width,r,store?dst:nullptr,eq,p); \
    else if (cols==9) read_raf::dispatch9(source,width,compact,r,store?dst:nullptr,eq,p); \
    else read_raf::cycle<17>(source,width,r,store?dst:nullptr,eq,p); \
} \
extern "C" __global__ void read_reduce__##S(const F *p,unsigned n,unsigned chunks,F *out) { jolt::reduce_chunks(p,n,chunks,out); }
READ_RAF(jolt::Bn254Fr,bn254_fr)
READ_RAF(jolt::Fp128,fp128)
