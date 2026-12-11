// Metal 4.0 NAX (mpp::tensor_ops::matmul2d) Sparse MoE Prefill Kernels for Apple M5+ (MTLGPUFamilyApple10).
// Replaces Metal 3.0 simdgroup_float8x8 in tfc_moe_{gut64,dnt64,gut,dnt,routert} on M5+ GPUs while
// keeping identical buffer ABIs and automatic Metal 3.0 fallback on M1-M4 Macs.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_fc.h"
#include "core/mometal_load.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant bool FC_M4MOE_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_M4MOE_D         [[function_constant(FC_DIM_D)]];
constant uint FC_M4MOE_E         [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_M4MOE_K         [[function_constant(FC_TOP_K)]];
constant uint FC_M4MOE_I         [[function_constant(FC_DIM_INTER)]];

struct M4MoeRt { uint M; };

inline uint4 m4m_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline uint2 m4m_ld8(const device uchar* p, bool a16) {
    if (a16) return *(const device uint2*)p;
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

// Dequantizes 16 Q4 nibbles (uint2 = 8 bytes) into half4[4] using pre-loaded sc_h / bi_h.
inline void m4m_dequant_q4_16(uint2 uq, half2 sc_h, half2 bi_h, threadgroup half4* sb_dst) {
    const uint ws[2] = {uq.x, uq.y};
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 2u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
        sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

inline void m4m_dequant_q4_32(
    const device uchar* W_row,
    const device uchar* S_row,
    const device uchar* B_row,
    threadgroup half4*  sb_dst,
    uint                k0,
    uint                h_idx,
    bool                a16
) {
    const uint g = k0 >> 6u;
    const uint byte_off = (k0 >> 1u) + h_idx * 16u;
    const half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(S_row, g))));
    const half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(B_row, g))));
    const uint4 uq = m4m_ld16(W_row + byte_off, a16);
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        sb_dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
        sb_dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

// ============================================================================
// 1. m4_moe_gut64_nax: BM=64, BN=32 (gate + up SwiGLU), BK=64 (16 KB TG, 4 SG)
//    Grid: (I / 32, n_items, 1), TG: (128, 1, 1) — drop-in for tfc_moe_gut64
// ============================================================================
kernel void m4_moe_gut64_nax(
    const device uchar* WG  [[buffer(0)]],  const device uchar* SG  [[buffer(1)]],  const device uchar* BG  [[buffer(2)]],
    const device uchar* WU  [[buffer(3)]],  const device uchar* SU  [[buffer(4)]],  const device uchar* BU  [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]],  const device uchar* SSG [[buffer(7)]],  const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]],  const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half*  X   [[buffer(12)]], const device uint* SORTED [[buffer(13)]],
    const device uint4* ITEMS [[buffer(14)]], const device uint* NIT [[buffer(15)]],
    device half*        MID [[buffer(16)]], constant M4MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint KD = FC_M4MOE_D, N = FC_M4MOE_I, E = FC_M4MOE_E, KT = FC_M4MOE_K;
    const uint KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;

    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;

    // Ping-pong double-buffered BK=32: 8,192 + 4,096 + 4,096 = 16,384 bytes TG memory!
    // Loads scale/bias ONCE per 64 K and overlaps stage-1 loads/dequant with stage-0 NAX op.run!
    threadgroup half sA[2][64][32];
    threadgroup half sBg[2][32][32];
    threadgroup half sBu[2][32][32];

    const uint ar = tid >> 1u;      // 0..63
    const uint ah = tid & 1u;       // 0..1 (16 elems each for BK=32)
    const uint ac = ah * 16u;
    const bool aok = ar < cnt;
    const uint S_tot = rt.M * KT;
    uint arow = 0u;
    if (aok) {
        const uint sl = sh ? (p0 + ar) : SORTED[p0 + ar];
        arow = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
    }
    const device half* x_base = X + ulong(arow) * KD + ac;

    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u;
    const uint br   = btid >> 1u;   // 0..31
    const uint bh   = btid & 1u;    // 0..1 (16 elems = 8 bytes each)
    const uint bc   = bh * 16u;
    const ulong wrow = tgid.x * 32u + br;
    const device uchar* Wp = (is_u ? W_U : W_G) + wrow * (KW * 4u) + bh * 8u;
    const device uchar* Sp = (is_u ? S_U : S_G) + wrow * (G * 2u);
    const device uchar* Bp = (is_u ? B_U : B_G) + wrow * (G * 2u);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tA_t tA0(&sA[0][0][0],   extents<int32_t, 32, 64>());
    tB_t tBg0(&sBg[0][0][0], extents<int32_t, 32, 32>());
    tB_t tBu0(&sBu[0][0][0], extents<int32_t, 32, 32>());
    tA_t tA1(&sA[1][0][0],   extents<int32_t, 32, 64>());
    tB_t tBg1(&sBg[1][0][0], extents<int32_t, 32, 32>());
    tB_t tBu1(&sBu[1][0][0], extents<int32_t, 32, 32>());

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) { agT[i] = 0.0f; auT[i] = 0.0f; }
    }

    // Prologue: load first BK=32 into stage 0
    half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
    half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
    uint2 wq = m4m_ld8(Wp, FC_M4MOE_ALIGNED16);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)x_base; xa0 = xp[0]; xa1 = xp[1]; }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
        ad[0] = xa0; ad[1] = xa1;
        threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
        m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = m4m_ld8(Wp + (k1 >> 1u), FC_M4MOE_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(x_base + k1); xa0 = xp[0]; xa1 = xp[1]; }

        op.run(tA0, tBg0, agT);
        op.run(tA0, tBu0, auT);

        {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[1][ar][ac]);
            ad[0] = xa0; ad[1] = xa1;
            threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[1][br][bc] : &sBg[1][br][bc]);
            m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4m_ld8(Wp + (k2 >> 1u), FC_M4MOE_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(x_base + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }

        op.run(tA1, tBg1, agT);
        op.run(tA1, tBu1, auT);

        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
            ad[0] = xa0; ad[1] = xa1;
            threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 32u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint r   = uint(idx[1]);
            if (r < cnt) {
                MID[ulong(p0 + r) * N + col] = tfc_clamp_h(tfc_silu(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// 2. m4_moe_dnt64_nax: BM=64, BN=64, BK=64 (16 KB TG, 4 SG)
//    Grid: (D / 64, n_items, 1), TG: (128, 1, 1) — drop-in for tfc_moe_dnt64
// ============================================================================
kernel void m4_moe_dnt64_nax(
    const device uchar* WD  [[buffer(0)]],  const device uchar* SD  [[buffer(1)]],  const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]],  const device uchar* SSD [[buffer(4)]],  const device uchar* BSD [[buffer(5)]],
    const device half*  MID [[buffer(6)]],  const device uint* SORTED [[buffer(7)]],
    const device uint4* ITEMS [[buffer(8)]], const device uint* NIT [[buffer(9)]],
    device half*        SO  [[buffer(10)]], constant M4MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_M4MOE_I, N = FC_M4MOE_D, E = FC_M4MOE_E;
    const uint KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;

    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;

    // Ping-pong double-buffered BK=32: 8,192 + 8,192 = 16,384 bytes TG memory!
    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    const uint r_loc = tid >> 1u;   // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (16 elems each for BK=32)
    const uint c_blk = h_idx * 16u;
    const bool aok = r_loc < cnt;
    const device half* x_base = MID + ulong(aok ? (p0 + r_loc) : p0) * KD + c_blk;

    const ulong wrow = tgid.x * 64u + r_loc;
    const device uchar* Wp = W_ + wrow * (KW * 4u) + h_idx * 8u;
    const device uchar* Sp = S_ + wrow * (G * 2u);
    const device uchar* Bp = B_ + wrow * (G * 2u);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA0(&sA[0][0][0], extents<int32_t, 32, 64>());
    tB_t tB0(&sB[0][0][0], extents<int32_t, 32, 64>());
    tA_t tA1(&sA[1][0][0], extents<int32_t, 32, 64>());
    tB_t tB1(&sB[1][0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
    half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
    uint2 wq = m4m_ld8(Wp, FC_M4MOE_ALIGNED16);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)x_base; xa0 = xp[0]; xa1 = xp[1]; }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][r_loc][c_blk]);
        ad[0] = xa0; ad[1] = xa1;
        m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][r_loc][c_blk]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = m4m_ld8(Wp + (k1 >> 1u), FC_M4MOE_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(x_base + k1); xa0 = xp[0]; xa1 = xp[1]; }

        op.run(tA0, tB0, cT);

        {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[1][r_loc][c_blk]);
            ad[0] = xa0; ad[1] = xa1;
            m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[1][r_loc][c_blk]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4m_ld8(Wp + (k2 >> 1u), FC_M4MOE_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(x_base + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }

        op.run(tA1, tB1, cT);

        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][r_loc][c_blk]);
            ad[0] = xa0; ad[1] = xa1;
            m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][r_loc][c_blk]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 64u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint r   = uint(idx[1]);
            if (r < cnt) {
                const uint slot = sh ? (p0 + r) : SORTED[p0 + r];
                SO[ulong(slot) * N + col] = tfc_clamp_h(cT[i]);
            }
        }
    }
}

// ============================================================================
// 3. m4_moe_gut32_nax: BM=32, BN=32 (gate + up SwiGLU), BK=64 (12 KB TG, 4 SG)
//    Grid: (I / 32, n_items, 1), TG: (128, 1, 1) — for 1..32-row small items
// ============================================================================
kernel void m4_moe_gut32_nax(
    const device uchar* WG  [[buffer(0)]],  const device uchar* SG  [[buffer(1)]],  const device uchar* BG  [[buffer(2)]],
    const device uchar* WU  [[buffer(3)]],  const device uchar* SU  [[buffer(4)]],  const device uchar* BU  [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]],  const device uchar* SSG [[buffer(7)]],  const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]],  const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half*  X   [[buffer(12)]], const device uint* SORTED [[buffer(13)]],
    const device uint4* ITEMS [[buffer(14)]], const device uint* NIT [[buffer(15)]],
    device half*        MID [[buffer(16)]], constant M4MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint KD = FC_M4MOE_D, N = FC_M4MOE_I, E = FC_M4MOE_E, KT = FC_M4MOE_K;
    const uint KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;

    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;

    // Ping-pong double-buffered BK=32: 4,096 + 4,096 + 4,096 = 12,288 bytes TG memory!
    threadgroup half sA[2][32][32];
    threadgroup half sBg[2][32][32];
    threadgroup half sBu[2][32][32];

    // 128 threads -> 4 threads/row for sA[32][32] (8 elems = 16 bytes = uint4 each!)
    const uint ar = tid >> 2u;      // 0..31
    const uint ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const uint S_tot = rt.M * KT;
    uint arow = 0u;
    if (aok) {
        const uint sl = sh ? (p0 + ar) : SORTED[p0 + ar];
        arow = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
    }
    const device half* x_base = X + ulong(arow) * KD + ac;

    const bool is_u = (tid >= 64u);
    const uint btid = tid & 63u;
    const uint br   = btid >> 1u;   // 0..31
    const uint bh   = btid & 1u;    // 0..1 (16 elems = 8 bytes each for BK=32)
    const uint bc   = bh * 16u;
    const ulong wrow = tgid.x * 32u + br;
    const device uchar* Wp = (is_u ? W_U : W_G) + wrow * (KW * 4u) + bh * 8u;
    const device uchar* Sp = (is_u ? S_U : S_G) + wrow * (G * 2u);
    const device uchar* Bp = (is_u ? B_U : B_G) + wrow * (G * 2u);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tA_t tA0(&sA[0][0][0],   extents<int32_t, 32, 32>());
    tB_t tBg0(&sBg[0][0][0], extents<int32_t, 32, 32>());
    tB_t tBu0(&sBu[0][0][0], extents<int32_t, 32, 32>());
    tA_t tA1(&sA[1][0][0],   extents<int32_t, 32, 32>());
    tB_t tBg1(&sBg[1][0][0], extents<int32_t, 32, 32>());
    tB_t tBu1(&sBu[1][0][0], extents<int32_t, 32, 32>());

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) { agT[i] = 0.0f; auT[i] = 0.0f; }
    }

    half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
    half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
    uint2 wq = m4m_ld8(Wp, FC_M4MOE_ALIGNED16);
    uint4 xa = aok ? *(const device uint4*)x_base : uint4(0u);
    {
        *(threadgroup uint4*)(&sA[0][ar][ac]) = xa;
        threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
        m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = m4m_ld8(Wp + (k1 >> 1u), FC_M4MOE_ALIGNED16);
        xa = aok ? *(const device uint4*)(x_base + k1) : uint4(0u);
        op.run(tA0, tBg0, agT);
        op.run(tA0, tBu0, auT);
        {
            *(threadgroup uint4*)(&sA[1][ar][ac]) = xa;
            threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[1][br][bc] : &sBg[1][br][bc]);
            m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4m_ld8(Wp + (k2 >> 1u), FC_M4MOE_ALIGNED16);
            xa = aok ? *(const device uint4*)(x_base + k2) : uint4(0u);
        }
        op.run(tA1, tBg1, agT);
        op.run(tA1, tBu1, auT);
        if (nxt) {
            *(threadgroup uint4*)(&sA[0][ar][ac]) = xa;
            threadgroup half4* bd = (threadgroup half4*)(is_u ? &sBu[0][br][bc] : &sBg[0][br][bc]);
            m4m_dequant_q4_16(wq, sc_h, bi_h, bd);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 32u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            auto idx = agT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint r   = uint(idx[1]);
            if (r < cnt) {
                MID[ulong(p0 + r) * N + col] = tfc_clamp_h(tfc_silu(agT[i]) * auT[i]);
            }
        }
    }
}

// ============================================================================
// 4. m4_moe_dnt32_nax: BM=32, BN=64, BK=64 (12 KB TG, 4 SG)
//    Grid: (D / 64, n_items, 1), TG: (128, 1, 1) — for 1..32-row small items
// ============================================================================
kernel void m4_moe_dnt32_nax(
    const device uchar* WD  [[buffer(0)]],  const device uchar* SD  [[buffer(1)]],  const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]],  const device uchar* SSD [[buffer(4)]],  const device uchar* BSD [[buffer(5)]],
    const device half*  MID [[buffer(6)]],  const device uint* SORTED [[buffer(7)]],
    const device uint4* ITEMS [[buffer(8)]], const device uint* NIT [[buffer(9)]],
    device half*        SO  [[buffer(10)]], constant M4MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_M4MOE_I, N = FC_M4MOE_D, E = FC_M4MOE_E;
    const uint KW = KD >> 3u, G = KD >> 6u;
    const ulong EW = ulong(N) * KW * 4u, ES = ulong(N) * G * 2u;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;

    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;

    // Ping-pong double-buffered BK=32: 4,096 + 8,192 = 12,288 bytes TG memory!
    threadgroup half sA[2][32][32];
    threadgroup half sB[2][64][32];

    const uint ar = tid >> 2u;      // 0..31
    const uint ac = (tid & 3u) * 8u;
    const bool aok = ar < cnt;
    const device half* x_base = MID + ulong(aok ? (p0 + ar) : p0) * KD + ac;

    const uint br = tid >> 1u;      // 0..63
    const uint bh = tid & 1u;       // 0..1 (16 elems = 8 bytes each for BK=32)
    const uint bc = bh * 16u;
    const ulong wrow = tgid.x * 64u + br;
    const device uchar* Wp = W_ + wrow * (KW * 4u) + bh * 8u;
    const device uchar* Sp = S_ + wrow * (G * 2u);
    const device uchar* Bp = B_ + wrow * (G * 2u);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA0(&sA[0][0][0], extents<int32_t, 32, 32>());
    tB_t tB0(&sB[0][0][0], extents<int32_t, 32, 64>());
    tA_t tA1(&sA[1][0][0], extents<int32_t, 32, 32>());
    tB_t tB1(&sB[1][0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
    half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
    uint2 wq = m4m_ld8(Wp, FC_M4MOE_ALIGNED16);
    uint4 xa = aok ? *(const device uint4*)x_base : uint4(0u);
    {
        *(threadgroup uint4*)(&sA[0][ar][ac]) = xa;
        m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][br][bc]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = m4m_ld8(Wp + (k1 >> 1u), FC_M4MOE_ALIGNED16);
        xa = aok ? *(const device uint4*)(x_base + k1) : uint4(0u);
        op.run(tA0, tB0, cT);
        {
            *(threadgroup uint4*)(&sA[1][ar][ac]) = xa;
            m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[1][br][bc]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4m_ld8(Wp + (k2 >> 1u), FC_M4MOE_ALIGNED16);
            xa = aok ? *(const device uint4*)(x_base + k2) : uint4(0u);
        }
        op.run(tA1, tB1, cT);
        if (nxt) {
            *(threadgroup uint4*)(&sA[0][ar][ac]) = xa;
            m4m_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][br][bc]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 64u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint r   = uint(idx[1]);
            if (r < cnt) {
                const uint slot = sh ? (p0 + r) : SORTED[p0 + r];
                SO[ulong(slot) * N + col] = tfc_clamp_h(cT[i]);
            }
        }
    }
}

// ============================================================================
// 5. m4_moe_routert_nax: BM=32, BN=64, BK=64 BF16 Router Prefill (Metal 4 NAX)
//    Grid: (E / 64, ceil_div(M, 32), 1), TG: (128, 1, 1) — drop-in for tfc_moe_routert
// ============================================================================
kernel void m4_moe_routert_nax(
    const device uchar* WR [[buffer(0)]],
    const device half*  X  [[buffer(1)]],
    device float*       L  [[buffer(2)]],
    constant M4MoeRt&   rt [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint D = FC_M4MOE_D, E = FC_M4MOE_E;
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 64u;
    if (m0 >= rt.M) return;

    // 4,096 + 8,192 = 12,288 bytes TG memory
    threadgroup half sA[32][64];
    threadgroup half sB[64][64];

    const uint ar = tid >> 2u;       // 0..31
    const uint ac = (tid & 3u) * 16u;
    const bool aok = (m0 + ar) < rt.M;
    const device half* x_base = X + ulong(aok ? (m0 + ar) : 0u) * D;

    const uint br = tid >> 1u;       // 0..63
    const uint bh = tid & 1u;        // 0..1 (32 BF16 elems = 64 bytes each)
    const uint bc = bh * 32u;
    const device uchar* wr_base = WR + ulong(n0 + br) * D * 2u;

    threadgroup half4* sa_dst = (threadgroup half4*)(&sA[ar][ac]);
    threadgroup half4* sb_dst = (threadgroup half4*)(&sB[br][bc]);

    using tA_t = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>;
    tA_t tA(&sA[0][0], extents<int32_t, 64, 32>());
    tB_t tB(&sB[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < D; k0 += 64u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aok) {
            const device half4* xp = (const device half4*)(x_base + k0 + ac);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) sa_dst[j] = xp[j];
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) sa_dst[j] = half4(0.0h);
        }
        const device uchar* wp = wr_base + (k0 + bc) * 2u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint4 wv = m4m_ld16(wp + j * 16u, FC_M4MOE_ALIGNED16);
            sb_dst[j * 2u + 0u] = half4(
                half(as_type<float>(wv.x << 16u)), half(as_type<float>(wv.x & 0xFFFF0000u)),
                half(as_type<float>(wv.y << 16u)), half(as_type<float>(wv.y & 0xFFFF0000u)));
            sb_dst[j * 2u + 1u] = half4(
                half(as_type<float>(wv.z << 16u)), half(as_type<float>(wv.z & 0xFFFF0000u)),
                half(as_type<float>(wv.w << 16u)), half(as_type<float>(wv.w & 0xFFFF0000u)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint gm  = m0 + uint(idx[1]);
            if (gm < rt.M) L[ulong(gm) * E + col] = cT[i];
        }
    }
}
