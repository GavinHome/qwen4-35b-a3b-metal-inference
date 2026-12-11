// Stage 5 Lever 3: Metal 4.0 NAX (mpp::tensor_ops::matmul2d) Mixed-Precision 3-bit Routed MoE Prefill
// for Apple M5+ (MTLGPUFamilyApple10). Routed experts (e < E) use fast lo16/hi16 Q3 (gs=64, 24 B/64),
// shared experts (e == E) stay at Q4 (gs=64, 32 B/64). Automatic Metal 3.0 fallback via tfc_moe_q3.metal on M1-M4.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_fc.h"
#include "core/mometal_load.h"
#include "core/mometal_q3.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant bool FC_M4Q3_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_M4Q3_D         [[function_constant(FC_DIM_D)]];
constant uint FC_M4Q3_E         [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_M4Q3_K         [[function_constant(FC_TOP_K)]];
constant uint FC_M4Q3_I         [[function_constant(FC_DIM_INTER)]];

struct M4Q3MoeRt { uint M; };

inline uint4 m4q3_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline void m4q3_dequant_q4_32(uint4 uq, half2 sc_h, half2 bi_h, threadgroup half4* dst) {
    const uint ws[4] = {uq.x, uq.y, uq.z, uq.w};
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        const uint u = ws[w];
        const half2 h0 = fma(as_type<half2>(( u         & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h1 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h2 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        const half2 h3 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
        dst[w * 2u + 0u] = half4(h0.x, h1.x, h2.x, h3.x);
        dst[w * 2u + 1u] = half4(h0.y, h1.y, h2.y, h3.y);
    }
}

// ============================================================================
// 1. m4_moe_q3_gut_nax_impl<BM>: BM in {64, 32}, BN=32, BK=32 double-buffered (16 KB TG)
// ============================================================================
template <uint BM>
kernel void m4_moe_q3_gut_nax_impl(
    const device uchar* WG  [[buffer(0)]],  const device uchar* SG  [[buffer(1)]],  const device uchar* BG  [[buffer(2)]],
    const device uchar* WU  [[buffer(3)]],  const device uchar* SU  [[buffer(4)]],  const device uchar* BU  [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]],  const device uchar* SSG [[buffer(7)]],  const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]],  const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half*  X   [[buffer(12)]], const device uint* SORTED [[buffer(13)]],
    const device uint4* ITEMS [[buffer(14)]], const device uint* NIT [[buffer(15)]],
    device half*        MID [[buffer(16)]], constant M4Q3MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint KD = FC_M4Q3_D, N = FC_M4Q3_I, E = FC_M4Q3_E, KT = FC_M4Q3_K, G = KD >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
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

    threadgroup half sA[2][BM][32];
    threadgroup half sBg[2][32][32];
    threadgroup half sBu[2][32][32];

    const uint ar = (BM == 64u) ? (tid >> 1u) : (tid >> 2u);
    const uint ac = (BM == 64u) ? ((tid & 1u) * 16u) : ((tid & 3u) * 8u);
    const bool aok = ar < cnt;
    const uint S_tot = rt.M * KT;
    uint arow = 0u;
    if (aok) {
        const uint sl = sh ? (p0 + ar) : SORTED[p0 + ar];
        arow = (sl < S_tot) ? (sl / KT) : (sl - S_tot);
    }
    const device half* x_base = X + ulong(arow) * KD + ac;

    // Threads 0..63 load all 32 gate rows (0..31) and 32 up rows (32..63), 32 weights per thread.
    const bool b_active = (tid < 64u);
    const bool is_u = (tid >= 32u);
    const uint br = tid & 31u;
    const ulong wrow = tgid.x * 32u + br;
    const device uchar* Wp = (is_u ? W_U : W_G) + wrow * (sh ? ROW_Q4 : ROW_Q3);
    const device uchar* Sp = (is_u ? S_U : S_G) + wrow * (G * 2ul);
    const device uchar* Bp = (is_u ? B_U : B_G) + wrow * (G * 2ul);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, int32_t(BM)>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;
    tA_t tA0(&sA[0][0][0],   extents<int32_t, 32, int32_t(BM)>());
    tB_t tBg0(&sBg[0][0][0], extents<int32_t, 32, 32>());
    tB_t tBu0(&sBu[0][0][0], extents<int32_t, 32, 32>());
    tA_t tA1(&sA[1][0][0],   extents<int32_t, 32, int32_t(BM)>());
    tB_t tBg1(&sBg[1][0][0], extents<int32_t, 32, 32>());
    tB_t tBu1(&sBu[1][0][0], extents<int32_t, 32, 32>());

    constexpr auto desc = matmul2d_descriptor(
        int32_t(BM), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto agT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
    auto auT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) { agT[i] = 0.0f; auT[i] = 0.0f; }
    }

    // Prologue: load first BK=32 into stage 0
    half2 sc_h = half2(0.0h), bi_h = half2(0.0h);
    Q3Word3 w3{0u, 0u, 0u};
    uint4 w4 = uint4(0u);
    if (b_active) {
        sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
        bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
        if (sh) w4 = m4q3_ld16(Wp, FC_M4Q3_ALIGNED16);
        else    w3 = q3_ld12(Wp);
    }
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) {
        const device uint4* xp = (const device uint4*)x_base;
        xa0 = xp[0];
        if (BM == 64u) xa1 = xp[1];
    }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
        ad[0] = xa0;
        if (BM == 64u) ad[1] = xa1;
        if (b_active) {
            threadgroup half* bd = is_u ? &sBu[0][br][0] : &sBg[0][br][0];
            if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)bd);
            else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)bd);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u, g0 = k0 >> 6u;
        if (b_active) {
            if (sh) w4 = m4q3_ld16(Wp + ulong(g0) * 32ul + 16ul, FC_M4Q3_ALIGNED16);
            else    w3 = q3_ld12(Wp + ulong(g0) * 24ul + 12ul);
        }
        if (aok) {
            const device uint4* xp = (const device uint4*)(x_base + k1);
            xa0 = xp[0];
            if (BM == 64u) xa1 = xp[1];
        }

        op.run(tA0, tBg0, agT);
        op.run(tA0, tBu0, auT);

        {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[1][ar][ac]);
            ad[0] = xa0;
            if (BM == 64u) ad[1] = xa1;
            if (b_active) {
                threadgroup half* bd = is_u ? &sBu[1][br][0] : &sBg[1][br][0];
                if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)bd);
                else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)bd);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            if (b_active) {
                sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
                bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
                if (sh) w4 = m4q3_ld16(Wp + ulong(g2) * 32ul, FC_M4Q3_ALIGNED16);
                else    w3 = q3_ld12(Wp + ulong(g2) * 24ul);
            }
            if (aok) {
                const device uint4* xp = (const device uint4*)(x_base + k2);
                xa0 = xp[0];
                if (BM == 64u) xa1 = xp[1];
            }
        }

        op.run(tA1, tBg1, agT);
        op.run(tA1, tBu1, auT);

        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
            ad[0] = xa0;
            if (BM == 64u) ad[1] = xa1;
            if (b_active) {
                threadgroup half* bd = is_u ? &sBu[0][br][0] : &sBg[0][br][0];
                if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)bd);
                else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)bd);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 32u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < agT.get_capacity(); ++i) {
        if (agT.is_valid_element(i)) {
            const auto idx = agT.get_multidimensional_index(i);
            const uint col = uint(idx[0]), row = uint(idx[1]);
            if (row < cnt) {
                const float g = agT[i], u = auT[i];
                const float v = (g / (1.0f + precise::exp(-g))) * u;
                MID[ulong(p0 + row) * N + n0 + col] = tfc_clamp_h(v);
            }
        }
    }
}

// ============================================================================
// 2. m4_moe_q3_dnt_nax_impl<BM>: BM in {64, 32}, BN=64, BK=32 double-buffered (16 KB TG)
// ============================================================================
template <uint BM>
kernel void m4_moe_q3_dnt_nax_impl(
    const device uchar* WD  [[buffer(0)]],  const device uchar* SD  [[buffer(1)]],  const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]],  const device uchar* SSD [[buffer(4)]],  const device uchar* BSD [[buffer(5)]],
    const device half*  MID [[buffer(6)]],  const device uint* SORTED [[buffer(7)]],
    const device uint4* ITEMS [[buffer(8)]], const device uint* NIT [[buffer(9)]],
    device half*        SO  [[buffer(10)]], constant M4Q3MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    (void)rt;
    const uint KD = FC_M4Q3_I, N = FC_M4Q3_D, E = FC_M4Q3_E, G = KD >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
    if (tgid.y >= NIT[0]) return;
    const uint4 item = ITEMS[tgid.y];
    const uint e = item.x, p0 = item.y, cnt = item.z;
    const bool sh = e >= E;

    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;

    threadgroup half sA[2][BM][32];
    threadgroup half sB[2][64][32];

    const uint ar = (BM == 64u) ? (tid >> 1u) : (tid >> 2u);
    const uint ac = (BM == 64u) ? ((tid & 1u) * 16u) : ((tid & 3u) * 8u);
    const bool aok = ar < cnt;
    const device half* m_base = MID + ulong(p0 + (aok ? ar : 0u)) * KD + ac;

    const bool b_active = (tid < 64u);
    const uint br = tid;
    const ulong wrow = tgid.x * 64u + br;
    const device uchar* Wp = W_ + wrow * (sh ? ROW_Q4 : ROW_Q3);
    const device uchar* Sp = S_ + wrow * (G * 2ul);
    const device uchar* Bp = B_ + wrow * (G * 2ul);

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, int32_t(BM)>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA0(&sA[0][0][0], extents<int32_t, 32, int32_t(BM)>());
    tB_t tB0(&sB[0][0][0], extents<int32_t, 32, 64>());
    tA_t tA1(&sA[1][0][0], extents<int32_t, 32, int32_t(BM)>());
    tB_t tB1(&sB[1][0][0], extents<int32_t, 32, 64>());

    constexpr auto desc = matmul2d_descriptor(
        int32_t(BM), 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    half2 sc_h = half2(0.0h), bi_h = half2(0.0h);
    Q3Word3 w3{0u, 0u, 0u};
    uint4 w4 = uint4(0u);
    if (b_active) {
        sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, 0u))));
        bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, 0u))));
        if (sh) w4 = m4q3_ld16(Wp, FC_M4Q3_ALIGNED16);
        else    w3 = q3_ld12(Wp);
    }
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) {
        const device uint4* xp = (const device uint4*)m_base;
        xa0 = xp[0];
        if (BM == 64u) xa1 = xp[1];
    }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
        ad[0] = xa0;
        if (BM == 64u) ad[1] = xa1;
        if (b_active) {
            if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)(&sB[0][br][0]));
            else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)(&sB[0][br][0]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < KD; k0 += 64u) {
        const uint k1 = k0 + 32u, g0 = k0 >> 6u;
        if (b_active) {
            if (sh) w4 = m4q3_ld16(Wp + ulong(g0) * 32ul + 16ul, FC_M4Q3_ALIGNED16);
            else    w3 = q3_ld12(Wp + ulong(g0) * 24ul + 12ul);
        }
        if (aok) {
            const device uint4* xp = (const device uint4*)(m_base + k1);
            xa0 = xp[0];
            if (BM == 64u) xa1 = xp[1];
        }

        op.run(tA0, tB0, cT);

        {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[1][ar][ac]);
            ad[0] = xa0;
            if (BM == 64u) ad[1] = xa1;
            if (b_active) {
                if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)(&sB[1][br][0]));
                else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)(&sB[1][br][0]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < KD);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            if (b_active) {
                sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
                bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
                if (sh) w4 = m4q3_ld16(Wp + ulong(g2) * 32ul, FC_M4Q3_ALIGNED16);
                else    w3 = q3_ld12(Wp + ulong(g2) * 24ul);
            }
            if (aok) {
                const device uint4* xp = (const device uint4*)(m_base + k2);
                xa0 = xp[0];
                if (BM == 64u) xa1 = xp[1];
            }
        }

        op.run(tA1, tB1, cT);

        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][ar][ac]);
            ad[0] = xa0;
            if (BM == 64u) ad[1] = xa1;
            if (b_active) {
                if (sh) m4q3_dequant_q4_32(w4, sc_h, bi_h, (threadgroup half4*)(&sB[0][br][0]));
                else    q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)(&sB[0][br][0]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n0 = tgid.x * 64u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto idx = cT.get_multidimensional_index(i);
            const uint col = uint(idx[0]), row = uint(idx[1]);
            if (row < cnt) {
                const uint sl = sh ? (p0 + row) : SORTED[p0 + row];
                SO[ulong(sl) * N + n0 + col] = tfc_clamp_h(cT[i]);
            }
        }
    }
}

template [[host_name("m4_moe_q3_gut64_nax")]] kernel void m4_moe_q3_gut_nax_impl<64u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant M4Q3MoeRt&, uint2, uint);
template [[host_name("m4_moe_q3_gut32_nax")]] kernel void m4_moe_q3_gut_nax_impl<32u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant M4Q3MoeRt&, uint2, uint);
template [[host_name("m4_moe_q3_dnt64_nax")]] kernel void m4_moe_q3_dnt_nax_impl<64u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant M4Q3MoeRt&, uint2, uint);
template [[host_name("m4_moe_q3_dnt32_nax")]] kernel void m4_moe_q3_dnt_nax_impl<32u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant M4Q3MoeRt&, uint2, uint);
