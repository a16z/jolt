// Static sample calls avoid the looped-reduction fault in the M5 shader-validation
// reproducer; a loop with #pragma unroll still faults.
template <uint Sample, typename F>
void register_finish_sample(thread jolt::Accumulator<F>* sums, threadgroup jolt::Accumulator<F>* scratch,
    device F* partials, uint group, ushort lane, ushort sg, ushort simdgroups, ushort width) {
    auto sum = jolt::threadgroup_merge(sums[Sample], scratch, lane, sg, simdgroups, width);
    if (sg == 0 && lane == 0) partials[3 * group + Sample] = sum.reduce();
}

// Field order matches each host u32 parameter array. Struct references expose
// the complete inline argument size to Metal reflection.
struct RegisterSeedMessageParams { uint rows, pairs, in_len, inc_len, first_bound, shared; };
struct RegisterNativeBindParams { uint rows, out_rows, inc_len, pairs, in_len, need_one, shared; };
struct RegisterGeometryParams { uint input_rows, output_rows, native; };
struct RegisterSparseBindParams { uint rows, out_rows, inc_len, direct, out_direct, ra_bits, wa_bits; };
struct RegisterSparseMessageParams { uint rows, pairs, in_len, inc_len, direct, need_one; };

struct RegisterNative { ulong rs1, rs2, rd_pre, rd_post, meta; };
struct RegisterSource { device const RegisterNative* rows; device const NativeCore* core; uint shared; };
RegisterNative register_load(RegisterSource source, uint row) {
    if (source.shared) {
        NativeCore core = source.core[row];
        return {core.rs1, core.rs2, core.rd_pre, core.rd, ulong(core.registers)};
    }
    return source.rows[row];
}
uint register_index(device const ushort* offsets, device const uint* bases, uint row) {
    return bases[row / 256u] + uint(offsets[row]);
}
uint4 register_native_mask(RegisterNative row) {
    uint4 mask = uint4(0);
    for (uint i = 0; i < 3; i++) {
        uint column = uint((row.meta >> (8 * i)) & 255ul);
        if (column < 128) mask[column / 32] |= 1u << (column % 32);
    }
    return mask;
}


uint register_rank(uint4 mask, uint col) {
    uint word = col / 32, bit = col % 32, rank = 0;
    for (uint w = 0; w < word; w++) rank += metal::popcount(mask[w]);
    return rank + metal::popcount(mask[word] & ((1u << bit) - 1u));
}
bool register_present(uint4 mask, uint col) { return (mask[col / 32] & (1u << (col % 32))) != 0; }
uint register_next(thread uint4& mask) {
    uint word = 0;
    while (word < 4 && mask[word] == 0) word++;
    uint bit = 31u - metal::clz(mask[word] & (0u - mask[word]));
    mask[word] &= mask[word] - 1;
    return word * 32 + bit;
}
bool register_any(uint4 mask) { return metal::any(mask != uint4(0)); }

template <typename F> struct RegisterCell {
    bool present;
    F val, ra, wa;
    ulong prev, next;
    uint ra_code, wa_code;
};
template <typename F> RegisterCell<F> register_empty() {
    return {false, F::zero(), F::zero(), F::zero(), 0, 0, 0, 0};
}
template <typename F>
F register_raw_inc(device const ulong2* raw, uint count, uint row) {
    if (row >= count) return F::zero();
    ulong2 value = raw[row];
    // Signed high word times 2^64 plus the unsigned low word is the original i128.
    return F::from_u64(value.x) + F::from_i64(long(value.y)) * F{uint4(0, 0, 1, 0)};
}
template <typename F>
RegisterCell<F> register_native_cell(RegisterSource rows, uint count, uint row, uint col) {
    RegisterCell<F> cell = register_empty<F>();
    if (row >= count) return cell;
    RegisterNative native = register_load(rows, row);
    bool rs1 = uint(native.meta & 255ul) == col;
    bool rs2 = uint((native.meta >> 8) & 255ul) == col;
    bool rd = uint((native.meta >> 16) & 255ul) == col;
    if (!(rs1 || rs2 || rd)) return cell;
    cell.present = true;
    cell.prev = rs1 ? native.rs1 : (rs2 ? native.rs2 : native.rd_pre);
    cell.next = rd ? native.rd_post : cell.prev;
    cell.val = F::from_u64(cell.prev);
    cell.ra_code = (rs1 ? REGISTER_RA_RS1 : 0u) | (rs2 ? REGISTER_RA_RS2 : 0u);
    cell.wa_code = rd ? REGISTER_WA_HOT : 0u;
    return cell;
}
template <typename F>
RegisterCell<F> register_bind_cell(RegisterCell<F> even, RegisterCell<F> odd, F r, uint ra_bits, uint wa_bits, bool direct) {
    if (!even.present && !odd.present) return register_empty<F>();
    RegisterCell<F> out;
    out.present = true;
    out.prev = even.present ? even.prev : odd.prev;
    out.next = odd.present ? odd.next : even.next;
    F low = even.present ? even.val : F::from_u64(odd.prev);
    F high = odd.present ? odd.val : F::from_u64(even.next);
    out.val = low + r * (high - low);
    out.ra_code = direct ? 0 : (odd.ra_code << ra_bits) | even.ra_code;
    out.wa_code = direct ? 0 : (odd.wa_code << wa_bits) | even.wa_code;
    out.ra = direct ? even.ra + r * (odd.ra - even.ra) : F::zero();
    out.wa = direct ? even.wa + r * (odd.wa - even.wa) : F::zero();
    return out;
}
template <typename F>
RegisterCell<F> register_native_pair(RegisterSource rows, uint count, uint row, uint col, F r) {
    return register_bind_cell(register_native_cell<F>(rows,count,row,col),
        register_native_cell<F>(rows,count,row+1,col), r, 2, 1, false);
}
template <typename F>
RegisterCell<F> register_sparse_cell(
    device const F* values, device const ulong2* boundaries, device const uint* codes,
    device const F* ra, device const F* wa, device const uint4* masks, device const ushort* offsets, device const uint* bases,
    device const F* ra_lut, device const F* wa_lut,
    uint rows, uint row, uint col, bool direct, bool resolve) {
    RegisterCell<F> cell = register_empty<F>();
    if (row >= rows || !register_present(masks[row], col)) return cell;
    uint index = register_index(offsets,bases,row) + register_rank(masks[row], col);
    cell.present = true; cell.val = values[index];
    cell.prev = boundaries[index].x; cell.next = boundaries[index].y;
    if (direct) { cell.ra = ra[index]; cell.wa = wa[index]; }
    else {
        uint code = codes[index];
        cell.ra_code = code & 65535u; cell.wa_code = code >> 16;
        if (resolve) { cell.ra = ra_lut[cell.ra_code]; cell.wa = wa_lut[cell.wa_code]; }
    }
    return cell;
}
template <typename F>
void register_pair_one(RegisterCell<F> even, RegisterCell<F> odd, F inc1,
    thread jolt::Accumulator<F>& sum) {
    if (!even.present && !odd.present) return;
    F high = odd.present ? odd.val : F::from_u64(even.next);
    sum.fmadd(odd.ra, high); sum.fmadd(odd.wa, high + inc1);
}
template <typename F>
void register_pair_evals(RegisterCell<F> even, RegisterCell<F> odd, F inc0, F inc1, bool need_one, thread jolt::Accumulator<F>* sums) {
    if (!even.present && !odd.present) return;
    F low = even.present ? even.val : F::from_u64(odd.prev);
    F high = odd.present ? odd.val : F::from_u64(even.next);
    F dv = high - low, dra = odd.ra - even.ra, dwa = odd.wa - even.wa;
    sums[0].fmadd(even.ra, low); sums[0].fmadd(even.wa, low + inc0);
    sums[1].fmadd(dra, dv); sums[1].fmadd(dwa, dv + inc1 - inc0);
    if (need_one) register_pair_one(even, odd, inc1, sums[2]);
}

// Separate the exceptional at-one sample so each specialization keeps at most
// two sample accumulators live, including under shader instrumentation.
template <typename F, bool AtOne>
kernel void rw_native_message(
    device const RegisterNative* rows [[buffer(0)]], device const ulong2* raw_inc [[buffer(1)]],
    device const F* ra_lut [[buffer(2)]], device const F* wa_lut [[buffer(3)]],
    device const F* e_in [[buffer(4)]], device const F* e_out [[buffer(5)]],
    device F* partials [[buffer(6)]], constant RegisterSeedMessageParams& p [[buffer(7)]],
    constant F& r1 [[buffer(8)]], device const NativeCore* core [[buffer(9)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]], ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    RegisterSource source = {rows, core, p.shared};
    using Acc = jolt::Accumulator<F>;
    constexpr uint samples = AtOne ? 1 : 2;
    threadgroup Acc scratch[samples][8];
    Acc sums[samples];
    for (uint k = 0; k < samples; k++) sums[k] = Acc::zero();
    for (uint task=tid;task<1024;task+=256) {
        uint pair=group*1024+task;
        if (pair>=p.pairs) break;
        uint start=pair*(p.first_bound?4u:2u);
        uint count=p.first_bound?4u:2u;
        uint4 mask=uint4(0);
        for(uint i=0;i<count;i++) if(start+i<p.rows) mask|=register_native_mask(register_load(source,start+i));
        F inc0=register_raw_inc<F>(raw_inc,p.inc_len,start);
        F inc1=register_raw_inc<F>(raw_inc,p.inc_len,start+1);
        if(p.first_bound) {
            F inc2=register_raw_inc<F>(raw_inc,p.inc_len,start+2),inc3=register_raw_inc<F>(raw_inc,p.inc_len,start+3);
            inc0=inc0+r1*(inc1-inc0); inc1=inc2+r1*(inc3-inc2);
        }
        Acc inner[samples];
        for (uint k = 0; k < samples; k++) inner[k] = Acc::zero();
        // Three columns per input row bound the traversal. Uniform loop exit
        // avoids the live-accumulator zeroing seen in validated divergent replays.
        for (uint column_index = 0; column_index < 3 * count; column_index++) {
            if (register_any(mask)) {
                uint col=register_next(mask);
                RegisterCell<F> even,odd;
                if(p.first_bound) {
                    even=register_native_pair<F>(source,p.rows,start,col,r1);
                    odd=register_native_pair<F>(source,p.rows,start+2,col,r1);
                } else {
                    even=register_native_cell<F>(source,p.rows,start,col);
                    odd=register_native_cell<F>(source,p.rows,start+1,col);
                }
                even.ra=ra_lut[even.ra_code];even.wa=wa_lut[even.wa_code];
                odd.ra=ra_lut[odd.ra_code];odd.wa=wa_lut[odd.wa_code];
                if constexpr (AtOne) register_pair_one(even, odd, inc1, inner[0]);
                else register_pair_evals(even, odd, inc0, inc1, false, inner);
            }
        }
        F weight=e_in[pair%p.in_len]*e_out[pair/p.in_len];
        for(uint k=0;k<samples;k++) sums[k].fmadd(weight,inner[k].reduce());
    }
    register_finish_sample<0>(sums, scratch[0], AtOne ? partials + 2 : partials,
        group, lane, simdgroup, simdgroups, simdwidth);
    if constexpr (!AtOne)
        register_finish_sample<1>(sums, scratch[1], partials, group, lane, simdgroup, simdgroups, simdwidth);
}

// Challenge-independent unions use donor tile-local geometry. Every256-row
// tile has at most32768 cells even with all128 registers, so ushort offsets fit.
template <typename F>
kernel void rw_native_geometry(
    device const RegisterNative* native [[buffer(0)]], device const uint4* previous [[buffer(1)]],
    device uint4* masks [[buffer(2)]], device ushort* offsets [[buffer(3)]],
    device uint* counts [[buffer(4)]], constant RegisterGeometryParams& p [[buffer(5)]], device const NativeCore* core [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    RegisterSource source = {native, core, uint(p.native==2)};
    uint row=group*256+tid;
    uint4 mask=uint4(0);
    if(row<p.output_rows) {
        uint width=p.native?4u:2u;
        for(uint i=0;i<width;i++) if(row*width+i<p.input_rows) {
            if(p.native) mask|=register_native_mask(register_load(source,row*width+i));
            else mask|=previous[row*width+i];
        }
    }
    uint count=metal::popcount(mask.x)+metal::popcount(mask.y)+metal::popcount(mask.z)+metal::popcount(mask.w);
    uint offset=metal::simd_prefix_exclusive_sum(count);
    uint total=metal::simd_sum(count);
    threadgroup uint tile[8];
    if(lane==0) tile[simdgroup]=total;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for(uint i=0;i<simdgroup;i++) offset+=tile[i];
    if(row<p.output_rows) { masks[row]=mask; offsets[row]=ushort(offset); }
    if(tid==0) { uint sum=0;for(uint i=0;i<8;i++)sum+=tile[i]; counts[group]=sum; }
}

template <typename F>
F register_bound_increment(device const F* inc, uint count, uint row, F r) {
    F lo = 2 * row < count ? inc[2 * row] : F::zero();
    F hi = 2 * row + 1 < count ? inc[2 * row + 1] : F::zero();
    return lo + r * (hi - lo);
}

template <typename F>
void register_store_sparse(RegisterCell<F> cell, uint index, bool direct,
    device F* values, device ulong2* boundaries, device uint* codes,
    device F* ra, device F* wa) {
    values[index] = cell.val;
    boundaries[index] = ulong2(cell.prev, cell.next);
    if (direct) { ra[index] = cell.ra; wa[index] = cell.wa; }
    else codes[index] = (cell.wa_code << 16) | cell.ra_code;
}

template <typename F>
kernel void rw_native_bind_message(
    device const RegisterNative* native [[buffer(0)]], device const ulong2* raw_inc [[buffer(1)]],
    device const uint4* masks [[buffer(2)]], device const ushort* offsets [[buffer(3)]],
    device const uint* bases [[buffer(4)]], device F* values [[buffer(5)]],
    device ulong2* boundaries [[buffer(6)]], device uint* codes [[buffer(7)]], device F* inc [[buffer(8)]],
    device const F* ra_lut [[buffer(9)]], device const F* wa_lut [[buffer(10)]],
    device const F* e_in [[buffer(11)]], device const F* e_out [[buffer(12)]],
    device F* partials [[buffer(13)]], constant RegisterNativeBindParams& p [[buffer(14)]],
    constant F& r1 [[buffer(15)]], constant F& r2 [[buffer(16)]], device const NativeCore* core [[buffer(17)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]], ushort simdwidth [[threads_per_simdgroup]]) {
    RegisterSource source = {native, core, p.shared};
    using Acc=jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY>=256ul,"128 columns contribute at most256 products");
    threadgroup Acc scratch[3][8];
    Acc sums[3]={Acc::zero(),Acc::zero(),Acc::zero()};
    for(uint task=tid;task<1024;task+=256) {
        uint pair=group*1024+task;if(pair>=p.pairs)break;
        uint4 low_mask=masks[2*pair], high_mask=uint4(0);
        if(2*pair+1<p.out_rows) high_mask=masks[2*pair+1];
        uint4 remaining=low_mask|high_mask;
        F increments[2];
        for(uint side=0;side<2;side++) {
            uint row=2*pair+side;
            F a=register_raw_inc<F>(raw_inc,p.inc_len,4*row),b=register_raw_inc<F>(raw_inc,p.inc_len,4*row+1);
            F c=register_raw_inc<F>(raw_inc,p.inc_len,4*row+2),d=register_raw_inc<F>(raw_inc,p.inc_len,4*row+3);
            F lo=a+r1*(b-a),hi=c+r1*(d-c);
            increments[side]=lo+r2*(hi-lo);
            if(row<((p.inc_len>>2)+uint((p.inc_len&3)!=0)))inc[row]=increments[side];
        }
        Acc inner[3]={Acc::zero(),Acc::zero(),Acc::zero()};
        while(register_any(remaining)) {
            uint col=register_next(remaining);
            RegisterCell<F> cells[2];
            for(uint side=0;side<2;side++) {
                uint row=2*pair+side;
                RegisterCell<F> a=register_native_pair<F>(source,p.rows,4*row,col,r1);
                RegisterCell<F> b=register_native_pair<F>(source,p.rows,4*row+2,col,r1);
                RegisterCell<F> cell=register_bind_cell(a,b,r2,4,2,false);
                if(cell.present) {
                    uint4 mask=side==0?low_mask:high_mask;
                    uint index=register_index(offsets,bases,row)+register_rank(mask,col);
                    // Indexed mode never dereferences inactive ra/wa destinations.
                    register_store_sparse(cell,index,false,values,boundaries,codes,values,values);
                }
                cell.ra=ra_lut[cell.ra_code];cell.wa=wa_lut[cell.wa_code];
                cells[side]=cell;
            }
            register_pair_evals(cells[0],cells[1],increments[0],increments[1],p.need_one!=0,inner);
        }
        F weight=e_in[pair%p.in_len]*e_out[pair/p.in_len];
        for(uint k=0;k<3;k++)sums[k].fmadd(weight,inner[k].reduce());
    }
    register_finish_sample<0>(sums, scratch[0], partials, group, lane, simdgroup, simdgroups, simdwidth);
    register_finish_sample<1>(sums, scratch[1], partials, group, lane, simdgroup, simdgroups, simdwidth);
    register_finish_sample<2>(sums, scratch[2], partials, group, lane, simdgroup, simdgroups, simdwidth);
}

template <typename F>
kernel void rw_sparse_bind(
    device const F* values [[buffer(0)]],
    device const ulong2* boundaries [[buffer(1)]],
    device const uint* codes [[buffer(2)]],
    device const F* ra [[buffer(3)]],
    device const F* wa [[buffer(4)]],
    device const uint4* masks [[buffer(5)]],
    device const ushort* offsets [[buffer(6)]],
    device const F* inc [[buffer(7)]],
    device const F* ra_lut [[buffer(8)]],
    device const F* wa_lut [[buffer(9)]],
    device F* out_values [[buffer(10)]],
    device ulong2* out_boundaries [[buffer(11)]],
    device uint* out_codes [[buffer(12)]],
    device F* out_ra [[buffer(13)]],
    device F* out_wa [[buffer(14)]],
    device const uint4* out_masks [[buffer(15)]],
    device const ushort* out_offsets [[buffer(16)]],
    device F* out_inc [[buffer(17)]],
    constant RegisterSparseBindParams& p [[buffer(18)]],
    constant F& r [[buffer(19)]],
    device const uint* bases [[buffer(20)]], device const uint* out_bases [[buffer(21)]],
    uint row [[thread_position_in_grid]]) {
    if(row>=p.out_rows) return;
    uint4 mask=out_masks[row]; uint index=register_index(out_offsets,out_bases,row);
    while(register_any(mask)) {
        uint col=register_next(mask);
        RegisterCell<F> even=register_sparse_cell(values,boundaries,codes,ra,wa,masks,offsets,bases,ra_lut,wa_lut,p.rows,2*row,col,p.direct!=0,p.out_direct!=0);
        RegisterCell<F> odd=register_sparse_cell(values,boundaries,codes,ra,wa,masks,offsets,bases,ra_lut,wa_lut,p.rows,2*row+1,col,p.direct!=0,p.out_direct!=0);
        RegisterCell<F> cell=register_bind_cell(even,odd,r,p.ra_bits,p.wa_bits,p.out_direct!=0);
        register_store_sparse(cell,index,p.out_direct!=0,out_values,out_boundaries,out_codes,out_ra,out_wa);
        index++;
    }
    if(row<((p.inc_len>>1)+(p.inc_len&1))) {
        out_inc[row]=register_bound_increment(inc,p.inc_len,row,r);
    }
}

template <typename F>
kernel void rw_sparse_message(
    device const F* values [[buffer(0)]],
    device const ulong2* boundaries [[buffer(1)]],
    device const uint* codes [[buffer(2)]],
    device const F* ra [[buffer(3)]],
    device const F* wa [[buffer(4)]],
    device const uint4* masks [[buffer(5)]],
    device const ushort* offsets [[buffer(6)]],
    device const F* inc [[buffer(7)]],
    device const F* ra_lut [[buffer(8)]],
    device const F* wa_lut [[buffer(9)]],
    device const F* e_in [[buffer(10)]],
    device const F* e_out [[buffer(11)]],
    device F* partials [[buffer(12)]],
    constant RegisterSparseMessageParams& p [[buffer(13)]],
    device const uint* bases [[buffer(14)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc=jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 1024ul, "128 sparse cells and 1024 pair contributions fit");
    threadgroup Acc scratch[3][32];
    Acc sums[3]={Acc::zero(),Acc::zero(),Acc::zero()};
    for(uint task=tid;task<1024;task+=256) {
        uint pair=group*1024+task;if(pair>=p.pairs)break;
        uint4 mask=masks[2*pair];if(2*pair+1<p.rows)mask|=masks[2*pair+1];
        F lo_inc=2*pair<p.inc_len?inc[2*pair]:F::zero(),hi_inc=2*pair+1<p.inc_len?inc[2*pair+1]:F::zero();
        Acc inner[3]={Acc::zero(),Acc::zero(),Acc::zero()};
        while(register_any(mask)) {
            uint col=register_next(mask);
            RegisterCell<F> even=register_sparse_cell(values,boundaries,codes,ra,wa,masks,offsets,bases,ra_lut,wa_lut,p.rows,2*pair,col,p.direct!=0,true);
            RegisterCell<F> odd=register_sparse_cell(values,boundaries,codes,ra,wa,masks,offsets,bases,ra_lut,wa_lut,p.rows,2*pair+1,col,p.direct!=0,true);
            register_pair_evals(even,odd,lo_inc,hi_inc,p.need_one!=0,inner);
        }
        F weight=e_in[pair%p.in_len]*e_out[pair/p.in_len];
        for(uint k=0;k<3;k++)sums[k].fmadd(weight,inner[k].reduce());
    }
    register_finish_sample<0>(sums, scratch[0], partials, group, lane, simdgroup, simdgroups, simdwidth);
    register_finish_sample<1>(sums, scratch[1], partials, group, lane, simdgroup, simdgroups, simdwidth);
    register_finish_sample<2>(sums, scratch[2], partials, group, lane, simdgroup, simdgroups, simdwidth);
}

struct RegisterCooperativeParams {
    RegisterSparseBindParams bind;
    uint pairs, in_len, need_one;
};

template <typename F>
F register_shuffle_field(F value, ushort source_lane) {
    return F{uint4(metal::simd_shuffle(value.limb.x, source_lane),
                  metal::simd_shuffle(value.limb.y, source_lane),
                  metal::simd_shuffle(value.limb.z, source_lane),
                  metal::simd_shuffle(value.limb.w, source_lane))};
}

// Work assignment and fused indexed/transition/direct flow are ported from
// 7aa549cc9, metal/solinas/registers_read_write/fused_sequence.metal's
// *_bind_message_cooperative kernels. Current helpers own the arithmetic.
template <typename F>
kernel void rw_sparse_bind_message_cooperative(
    device const F* values [[buffer(0)]],
    device const ulong2* boundaries [[buffer(1)]],
    device const uint* codes [[buffer(2)]],
    device const F* ra [[buffer(3)]],
    device const F* wa [[buffer(4)]],
    device const uint4* masks [[buffer(5)]],
    device const ushort* offsets [[buffer(6)]],
    device const F* inc [[buffer(7)]],
    device const F* ra_lut [[buffer(8)]],
    device const F* wa_lut [[buffer(9)]],
    device F* out_values [[buffer(10)]],
    device ulong2* out_boundaries [[buffer(11)]],
    device uint* out_codes [[buffer(12)]],
    device F* out_ra [[buffer(13)]],
    device F* out_wa [[buffer(14)]],
    device const uint4* out_masks [[buffer(15)]],
    device const ushort* out_offsets [[buffer(16)]],
    device F* out_inc [[buffer(17)]],
    constant RegisterCooperativeParams& params [[buffer(18)]],
    constant F& r [[buffer(19)]],
    device const F* e_in [[buffer(20)]],
    device const F* e_out [[buffer(21)]],
    device F* partials [[buffer(22)]],
    device const uint* bases [[buffer(23)]], device const uint* out_bases [[buffer(24)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 256ul, "128 register columns contribute at most 256 products");
    constant RegisterSparseBindParams& p = params.bind;
    const ushort cooperating = p.direct ? 8 : 4;
    const ushort local_lane = lane % cooperating;
    const ushort subgroup_base = lane - local_lane;
    const uint work = group * (256u / cooperating) + tid / cooperating;
    const uint low_row = 2 * work, high_row = low_row + 1;
    F inc_zero = F::zero(), inc_high = F::zero();
    if (work < params.pairs && local_lane == 0) {
        inc_zero = register_bound_increment(inc, p.inc_len, low_row, r);
        inc_high = register_bound_increment(inc, p.inc_len, high_row, r);
        const uint inc_rows = (p.inc_len >> 1) + (p.inc_len & 1);
        if (low_row < inc_rows) out_inc[low_row] = inc_zero;
        if (high_row < inc_rows) out_inc[high_row] = inc_high;
    }
    // Shuffles stay outside per-work guards so every SIMD lane participates.
    inc_zero = register_shuffle_field(inc_zero, subgroup_base);
    inc_high = register_shuffle_field(inc_high, subgroup_base);
    Acc terms[3] = {Acc::zero(), Acc::zero(), Acc::zero()};
    if (work < params.pairs) {
        uint4 low_mask = low_row < p.out_rows ? out_masks[low_row] : uint4(0);
        uint4 high_mask = high_row < p.out_rows ? out_masks[high_row] : uint4(0);
        uint4 remaining = low_mask | high_mask;
        while (register_any(remaining)) {
            uint4 lane_mask = remaining;
            for (ushort i = 0; i < local_lane && register_any(lane_mask); i++)
                register_next(lane_mask);
            if (register_any(lane_mask)) {
                uint col = register_next(lane_mask);
                RegisterCell<F> cells[2];
                for (uint side = 0; side < 2; side++) {
                    uint row = low_row + side;
                    RegisterCell<F> a = register_sparse_cell(values,boundaries,codes,ra,wa,
                        masks,offsets,bases,ra_lut,wa_lut,p.rows,2*row,col,p.direct!=0,p.out_direct!=0);
                    RegisterCell<F> b = register_sparse_cell(values,boundaries,codes,ra,wa,
                        masks,offsets,bases,ra_lut,wa_lut,p.rows,2*row+1,col,p.direct!=0,p.out_direct!=0);
                    RegisterCell<F> cell = register_bind_cell(a,b,r,p.ra_bits,p.wa_bits,p.out_direct!=0);
                    if (cell.present) {
                        uint4 mask = side == 0 ? low_mask : high_mask;
                        uint index = register_index(out_offsets,out_bases,row) + register_rank(mask,col);
                        register_store_sparse(cell,index,p.out_direct!=0,
                            out_values,out_boundaries,out_codes,out_ra,out_wa);
                    }
                    if (!p.out_direct) {
                        // Indexed output codes address the host's newly bound LUT.
                        cell.ra = ra_lut[cell.ra_code]; cell.wa = wa_lut[cell.wa_code];
                    }
                    cells[side] = cell;
                }
                register_pair_evals(cells[0],cells[1],inc_zero,inc_high,params.need_one!=0,terms);
            }
            for (ushort i = 0; i < cooperating && register_any(remaining); i++)
                register_next(remaining);
        }
    }
    F weight = F::zero();
    if (work < params.pairs && local_lane == 0)
        weight = e_in[work % params.in_len] * e_out[work / params.in_len];
    threadgroup Acc scratch[3][32];
    for (uint k = 0; k < 3; k++) {
        Acc pair = jolt::simd_merge(terms[k], cooperating);
        Acc weighted = Acc::zero();
        if (work < params.pairs && local_lane == 0) weighted.fmadd(weight,pair.reduce());
        Acc sum = jolt::threadgroup_merge(weighted,scratch[k],lane,simdgroup,simdgroups,simdwidth);
        if (simdgroup == 0 && lane == 0) partials[3*group+k] = sum.reduce();
    }
}

struct RegisterOperandParams { uint cycles, cycle_bits, address_bits; };
// One thread per block of 2^cycle_bits cycles: e_hi[block] times the sum of
// e_lo[(cycle in block, register)] over the block's cycles, for each read
// operand. A cycle holds rs1 in its low byte and rs2 in its high byte; 0xff
// marks an absent operand.
template <typename F>
kernel void rw_operand_claims(
    device const ushort* operands [[buffer(0)]], device const F* e_lo [[buffer(1)]],
    device const F* e_hi [[buffer(2)]], device F* partials [[buffer(3)]],
    constant RegisterOperandParams& p [[buffer(4)]], uint block [[thread_position_in_grid]]) {
    ulong first = ulong(block) << p.cycle_bits;
    if (first >= p.cycles) return;
    uint count = uint(metal::min(ulong(1) << p.cycle_bits, ulong(p.cycles) - first));
    F sums[2] = {F::zero(), F::zero()};
    for (uint j = 0; j < count; j++) {
        uint packed = operands[first + j];
        uint rs1 = packed & 0xffu, rs2 = packed >> 8;
        if (rs1 != 0xffu) sums[0] = sums[0] + e_lo[(j << p.address_bits) | rs1];
        if (rs2 != 0xffu) sums[1] = sums[1] + e_lo[(j << p.address_bits) | rs2];
    }
    partials[2 * block] = e_hi[block] * sums[0];
    partials[2 * block + 1] = e_hi[block] * sums[1];
}
