// Metal 4.0 NAX (mpp::tensor_ops::matmul2d) HyperConnections Prefill Kernels for Apple M5+ (MTLGPUFamilyApple10).
// Drop-in Metal 4.0 NAX replacements for tfc_hc_down_t and tfc_hc_up_t (64x64x64 tiles, 16 KB TG, 4 SG).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mometal_fc.h"
#include "core/mometal_load.h"

using namespace metal;
using namespace mpp::tensor_ops;

constant bool FC_M4HC_ALIGNED16 [[function_constant(FC_ALIGNED16)]];
constant uint FC_M4HC_DIM_D     [[function_constant(FC_DIM_D)]];
constant uint FC_M4HC_HC        [[function_constant(FC_HC_BRANCHES)]];
constant uint FC_M4HC_DIM_N     [[function_constant(FC_DIM_N)]];

inline uint4 m4hc_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline void m4hc_dequant_q4_32(
    const device uchar* W_row,
    const device uchar* S_row,
    const device uchar* B_row,
    threadgroup half4*  sb_dst,
    uint                k_abs,
    uint                h_idx,
    bool                a16
) {
    const uint g = k_abs >> 6u;
    const uint byte_off = (k_abs >> 1u) + h_idx * 16u;
    const half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(S_row, g))));
    const half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(B_row, g))));
    const uint4 uq = m4hc_ld16(W_row + byte_off, a16);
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

inline uint2 m4hc_ld8(const device uchar* p, bool a16) {
    if (a16) return *(const device uint2*)p;
    return uint2(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u)))
    );
}

inline void m4hc_dequant_q4_16(uint2 uq, half2 sc_h, half2 bi_h, threadgroup half4* sb_dst) {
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

// ============================================================================
// 1. m4_hc_down_t_nax: Ping-Pong Double-Buffered BM=64, BN=64, BK=32 (16 KB TG, 4 SG)
//    Drop-in Metal 4.0 NAX replacement for tfc_hc_down_t
// ============================================================================
kernel void m4_hc_down_t_nax(
    const device uchar* W   [[buffer(0)]],
    const device uchar* S   [[buffer(1)]],
    const device uchar* B   [[buffer(2)]],
    const device half*  A   [[buffer(3)]],
    device half*        OUT [[buffer(4)]],
    constant uint&      M   [[buffer(5)]],
    device float*       P   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 n_tg [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint HC = FC_M4HC_HC, R = FC_M4HC_DIM_N, KA = HC * FC_M4HC_DIM_D;
    const uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    const uint kb = tgid.z * (KA / n_tg.z), ke = kb + KA / n_tg.z;

    threadgroup half sA[2][64][32];
    threadgroup half sB[2][64][32];

    const uint r_loc = tid >> 1u;   // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (16 elems each for BK=32)
    const uint c_blk = h_idx * 16u;
    const bool aok = (m0 + r_loc) < M;
    const device half* x_base = A + ulong(aok ? (m0 + r_loc) : 0u) * KA + c_blk;
    const ulong wrow = ulong(n0 + r_loc);
    const device uchar* Wp = W + wrow * (KA >> 1u) + h_idx * 8u;
    const device uchar* Sp = S + wrow * (KA >> 6u) * 2u;
    const device uchar* Bp = B + wrow * (KA >> 6u) * 2u;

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

    half2 sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, kb >> 6u))));
    half2 bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, kb >> 6u))));
    uint2 wq = m4hc_ld8(Wp + (kb >> 1u), FC_M4HC_ALIGNED16);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)(x_base + kb); xa0 = xp[0]; xa1 = xp[1]; }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][r_loc][c_blk]);
        ad[0] = xa0; ad[1] = xa1;
        m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][r_loc][c_blk]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k_abs = kb; k_abs < ke; k_abs += 64u) {
        const uint k1 = k_abs + 32u;
        wq = m4hc_ld8(Wp + (k1 >> 1u), FC_M4HC_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(x_base + k1); xa0 = xp[0]; xa1 = xp[1]; }
        op.run(tA0, tB0, cT);
        {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[1][r_loc][c_blk]);
            ad[0] = xa0; ad[1] = xa1;
            m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[1][r_loc][c_blk]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k_abs + 64u;
        const bool nxt = (k2 < ke);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4hc_ld8(Wp + (k2 >> 1u), FC_M4HC_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(x_base + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        op.run(tA1, tB1, cT);
        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(&sA[0][r_loc][c_blk]);
            ad[0] = xa0; ad[1] = xa1;
            m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(&sB[0][r_loc][c_blk]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float inv_hc = 1.0f / float(HC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint col = n0 + uint(idx[0]);
            const uint r   = m0 + uint(idx[1]);
            if (r < M) {
                const float v = cT[i];
                if (n_tg.z == 1u) {
                    OUT[ulong(r) * R + col] = half(tfc_silu(v * inv_hc));
                } else {
                    P[(ulong(tgid.z) * M + r) * R + col] = v;
                }
            }
        }
    }
}

// ============================================================================
// 2. m4_hc_up_t_nax: Ping-Pong Double-Buffered BM=64, BN=64, BK=32 (16 KB TG, 4 SG)
//    Drop-in Metal 4.0 NAX replacement for tfc_hc_up_t
// ============================================================================
kernel void m4_hc_up_t_nax(
    const device uchar* W  [[buffer(0)]],
    const device uchar* S  [[buffer(1)]],
    const device uchar* B  [[buffer(2)]],
    const device half*  A  [[buffer(3)]],
    const device half*  NO [[buffer(4)]],
    device half*        X  [[buffer(5)]],
    constant uint&      M  [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const uint D = FC_M4HC_DIM_D, HC = FC_M4HC_HC, R = FC_M4HC_DIM_N, BD = 64u / HC, KH = HC * D;
    const uint d0 = tgid.x * BD, m0 = tgid.y * 64u;

    // 16,384 bytes shared between ping-pong staging (2*(4KB+4KB)=16KB) and output epilogue (sC float[64][64]=16KB)
    threadgroup uchar smem[16384];
    threadgroup half* sA0 = (threadgroup half*)(smem + 0);
    threadgroup half* sA1 = (threadgroup half*)(smem + 4096);
    threadgroup half* sB0 = (threadgroup half*)(smem + 8192);
    threadgroup half* sB1 = (threadgroup half*)(smem + 12288);

    const uint r_loc = tid >> 1u;   // 0..63
    const uint h_idx = tid & 1u;    // 0..1 (16 elems each for BK=32)
    const uint c_blk = h_idx * 16u;
    const bool aok = (m0 + r_loc) < M;
    const device half* x_base = A + ulong(aok ? (m0 + r_loc) : 0u) * R + c_blk;
    const ulong wrow = ulong((r_loc / BD) * D + d0 + (r_loc % BD));
    const device uchar* Wp = W + wrow * (R >> 1u) + h_idx * 8u;
    const device uchar* Sp = S + wrow * (R >> 6u) * 2u;
    const device uchar* Bp = B + wrow * (R >> 6u) * 2u;

    using tA_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    using tB_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
    tA_t tA0(sA0, extents<int32_t, 32, 64>());
    tB_t tB0(sB0, extents<int32_t, 32, 64>());
    tA_t tA1(sA1, extents<int32_t, 32, 64>());
    tB_t tB1(sB1, extents<int32_t, 32, 64>());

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
    uint2 wq = m4hc_ld8(Wp, FC_M4HC_ALIGNED16);
    uint4 xa0 = uint4(0u), xa1 = uint4(0u);
    if (aok) { const device uint4* xp = (const device uint4*)x_base; xa0 = xp[0]; xa1 = xp[1]; }
    {
        threadgroup uint4* ad = (threadgroup uint4*)(sA0 + r_loc * 32u + c_blk);
        ad[0] = xa0; ad[1] = xa1;
        m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(sB0 + r_loc * 32u + c_blk));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < R; k0 += 64u) {
        const uint k1 = k0 + 32u;
        wq = m4hc_ld8(Wp + (k1 >> 1u), FC_M4HC_ALIGNED16);
        if (aok) { const device uint4* xp = (const device uint4*)(x_base + k1); xa0 = xp[0]; xa1 = xp[1]; }
        op.run(tA0, tB0, cT);
        {
            threadgroup uint4* ad = (threadgroup uint4*)(sA1 + r_loc * 32u + c_blk);
            ad[0] = xa0; ad[1] = xa1;
            m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(sB1 + r_loc * 32u + c_blk));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k2 = k0 + 64u;
        const bool nxt = (k2 < R);
        if (nxt) {
            const uint g2 = k2 >> 6u;
            sc_h = half2(half(tfc_bf16f(tfc_ld_u16(Sp, g2))));
            bi_h = half2(half(tfc_bf16f(tfc_ld_u16(Bp, g2))));
            wq = m4hc_ld8(Wp + (k2 >> 1u), FC_M4HC_ALIGNED16);
            if (aok) { const device uint4* xp = (const device uint4*)(x_base + k2); xa0 = xp[0]; xa1 = xp[1]; }
        }
        op.run(tA1, tB1, cT);
        if (nxt) {
            threadgroup uint4* ad = (threadgroup uint4*)(sA0 + r_loc * 32u + c_blk);
            ad[0] = xa0; ad[1] = xa1;
            m4hc_dequant_q4_16(wq, sc_h, bi_h, (threadgroup half4*)(sB0 + r_loc * 32u + c_blk));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sC = (threadgroup float*)smem;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            sC[uint(idx[1]) * 64u + uint(idx[0])] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iters = (64u * BD) / 128u;
    const float inv_hc = 1.0f / float(HC);
    for (uint i = 0u; i < n_iters; ++i) {
        const uint c = tid + i * 128u, r = c / BD, dd = c % BD, gm = m0 + r;
        if (gm >= M) continue;
        float acc_x = 0.0f;
        for (uint s = 0u; s < HC; ++s) {
            const uint k = s * D + d0 + dd;
            acc_x += tfc_sigmoid(sC[r * 64u + s * BD + dd]) * float(NO[ulong(gm) * KH + k]);
        }
        X[ulong(gm) * D + d0 + dd] = half(acc_x * inv_hc);
    }
}
