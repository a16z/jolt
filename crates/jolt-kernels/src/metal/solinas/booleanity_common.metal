#define BOOLEANITY_SOURCE_RAM_MASK 0xfffffffful

// 2-pair decoupled 5-word SoA atomic add (w0, w1, w2, w3, c1 | (c3 << 16)).
// Overflow-free when each slot receives at most 65,536 additions (enforced on host).
SOLINAS_INLINE void solinas_soa5_add_tg(
    threadgroup atomic_uint* buf,
    uint stride,
    uint idx,
    uint s0,
    uint s1,
    uint s2,
    uint s3,
    uint extra_c3)
{
    uint p0 = atomic_fetch_add_explicit(&buf[0u * stride + idx], s0, memory_order_relaxed);
    uint p2 = atomic_fetch_add_explicit(&buf[2u * stride + idx], s2, memory_order_relaxed);
    uint c0 = (uint)(p0 > 0xffffffffu - s0);
    uint c2 = (uint)(p2 > 0xffffffffu - s2);
    ulong a1 = (ulong)s1 + (ulong)c0;
    ulong a3 = (ulong)s3 + (ulong)c2;
    uint l1 = (uint)a1;
    uint l3 = (uint)a3;
    uint p1 = atomic_fetch_add_explicit(&buf[1u * stride + idx], l1, memory_order_relaxed);
    uint p3 = atomic_fetch_add_explicit(&buf[3u * stride + idx], l3, memory_order_relaxed);
    uint c1 = (uint)(a1 >> 32) | (uint)(p1 > 0xffffffffu - l1);
    uint c3 = ((uint)(a3 >> 32) | (uint)(p3 > 0xffffffffu - l3)) + extra_c3;
    uint c13 = c1 | (c3 << 16u);
    if (c13 != 0u) {
        atomic_fetch_add_explicit(&buf[4u * stride + idx], c13, memory_order_relaxed);
    }
}

SOLINAS_INLINE SolinasFp128 solinas_soa5_reduce_tg(
    threadgroup atomic_uint* buf,
    uint stride,
    uint idx,
    bool clear)
{
    uint w0 = atomic_load_explicit(&buf[0u * stride + idx], memory_order_relaxed);
    uint w1 = atomic_load_explicit(&buf[1u * stride + idx], memory_order_relaxed);
    uint w2 = atomic_load_explicit(&buf[2u * stride + idx], memory_order_relaxed);
    uint w3 = atomic_load_explicit(&buf[3u * stride + idx], memory_order_relaxed);
    uint c13 = atomic_load_explicit(&buf[4u * stride + idx], memory_order_relaxed);
    if (clear) {
        for (uint w = 0u; w < 5u; w++) {
            atomic_store_explicit(&buf[w * stride + idx], 0u, memory_order_relaxed);
        }
    }
    ulong s2 = (ulong)w2 + (ulong)(c13 & 0xffffu);
    ulong s3 = (ulong)w3 + (s2 >> 32);
    SolinasSum160 acc;
    acc.limb[0] = w0;
    acc.limb[1] = w1;
    acc.limb[2] = (uint)s2;
    acc.limb[3] = (uint)s3;
    acc.limb[4] = (c13 >> 16u) + (uint)(s3 >> 32);
    return solinas_reduce_sum160(acc);
}
