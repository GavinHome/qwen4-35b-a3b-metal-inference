// Stage 5 Lever 3: Mixed-Precision 3-bit Routed MoE Kernels (Metal 3.0 — works on all Apple Silicon M1-M5).
// Routed experts (e < E) use fast lo16/hi16 packed Q3 (gs=64, 24 B / 64 weights = -25% weight DRAM),
// while shared experts (e == E) remain at full 4-bit Q4 (gs=64) for quality preservation.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "../mometal_fc.h"
#include "../core/mometal_load.h"
#include "../core/mometal_q3.h"

using namespace metal;

constant uint FC_Q3M_D  [[function_constant(FC_DIM_D)]];
constant uint FC_Q3M_E  [[function_constant(FC_NUM_EXPERTS)]];
constant uint FC_Q3M_K  [[function_constant(FC_TOP_K)]];
constant uint FC_Q3M_I  [[function_constant(FC_DIM_INTER)]];
constant uint FC_Q3M_HC [[function_constant(FC_HC_BRANCHES)]];
constant bool FC_Q3M_A16 [[function_constant(FC_ALIGNED16)]];

struct Q3MoeRt { uint M; };

inline float q3m_bf(const device uchar* p) {
    return as_type<float>(uint(*(const device ushort*)p) << 16u);
}

inline float q3m_silu(float x) { return x / (1.0f + precise::exp(-x)); }

inline uint4 q3m_ld16(const device uchar* p, bool a16) {
    if (a16) return *(const device uint4*)p;
    return uint4(
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 0u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 4u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 8u))),
        as_type<uint>(uchar4(*(const device packed_uchar4*)(p + 12u)))
    );
}

inline float q3m_dot32_q4(uint4 uq, const thread half4* xv) {
    return tfc_dot32_q4_f16_ptr(uq, xv);
}

inline void q3m_dequant_q4_32(uint4 uq, half2 sc_h, half2 bi_h, threadgroup half4* dst) {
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
// 1. Decode Fused Routed Gate+Up (M=1..8): 1 lane = 32 weights (12 bytes Q3)
//    Half the register pressure of 64-weight lanes -> full occupancy on Apple10!
// ============================================================================
template <uint R, uint NSG>
kernel void tfc_q3d_moe_gu_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X   [[buffer(6)]], const device uint* IDX [[buffer(7)]],
    device half* MID       [[buffer(8)]], constant Q3MoeRt& rt   [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint D = FC_Q3M_D, I = FC_Q3M_I, KT = FC_Q3M_K, B32 = D >> 5u, G = D >> 6u;
    const ulong ROW_BYTES = ulong(B32) * 12ul;
    const ulong EW = ulong(I) * ROW_BYTES, ES = ulong(I) * G * 2ul;
    const uint slot = tgid.y, m = slot / KT;
    const uint e = IDX[slot];
    const device uchar* W_G = WG + ulong(e) * EW;
    const device uchar* S_G = SG + ulong(e) * ES;
    const device uchar* B_G = BG + ulong(e) * ES;
    const device uchar* W_U = WU + ulong(e) * EW;
    const device uchar* S_U = SU + ulong(e) * ES;
    const device uchar* B_U = BU + ulong(e) * ES;
    const uint o0 = (tgid.x * NSG + sg) * R;
    const device half* xr = X + ulong(m) * D;

    float ag[R], au[R];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (uint b32 = lane; b32 < B32; b32 += 32u) {
        const uint g = b32 >> 1u;
        const device half4* xp = (const device half4*)(xr + b32 * 32u);
        half4 xv[8];
        float xs = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 h = xp[j]; xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const ulong woff = o * ROW_BYTES + ulong(b32) * 12ul;
            const ulong sboff = (o * G + g) * 2ul;
            const Q3Word3 qg = q3_ld12(W_G + woff);
            const Q3Word3 qu = q3_ld12(W_U + woff);
            const float scg = q3m_bf(S_G + sboff), big = q3m_bf(B_G + sboff) - 1024.0f * scg;
            const float scu = q3m_bf(S_U + sboff), biu = q3m_bf(B_U + sboff) - 1024.0f * scu;
            ag[r] = fma(scg, q3_dot32_biased_f16(qg, xv), fma(big, xs, ag[r]));
            au[r] = fma(scu, q3_dot32_biased_f16(qu, xv), fma(biu, xs, au[r]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[ulong(slot) * I + o0 + r] = tfc_clamp_h(q3m_silu(gv) * uv);
    }
}

template [[host_name("tfc_q3d_moe_gu_r2_nsg4")]] kernel void tfc_q3d_moe_gu_impl<2u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint);
template [[host_name("tfc_q3d_moe_gu_r1_nsg4")]] kernel void tfc_q3d_moe_gu_impl<1u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint);
template [[host_name("tfc_q3d_moe_gu_r1_nsg8")]] kernel void tfc_q3d_moe_gu_impl<1u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint);

// Stage 6 Lever 3: Fused Top-K + Q3 Routed Gate+Up (eliminates 40 standalone topk dispatches + barriers!)
template <uint R, uint NSG>
kernel void tfc_q3d_moe_topk_gu_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device half* X   [[buffer(6)]], const device float* L [[buffer(7)]],
    device uint* IDX [[buffer(8)]], device float* WT [[buffer(9)]],
    device half* MID       [[buffer(10)]], constant Q3MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    const uint D = FC_Q3M_D, I = FC_Q3M_I, KT = FC_Q3M_K, E = FC_Q3M_E, EPL = E >> 5u, B32 = D >> 5u, G = D >> 6u;
    const ulong ROW_BYTES = ulong(B32) * 12ul;
    const ulong EW = ulong(I) * ROW_BYTES, ES = ulong(I) * G * 2ul;
    const uint slot = tgid.y, m = slot / KT, k_slot = slot - m * KT;

    threadgroup uint s_idx[8];
    if (sg == 0u) {
        float v[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (j < EPL) {
                const float lv = L[(ulong)m * E + j * 32u + lane];
                v[j] = isfinite(lv) ? lv : -INFINITY;
            } else {
                v[j] = -INFINITY;
            }
        }
        uint sel_i[8];
        float sel_v[8];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 8u; ++t) {
            if (t < KT) {
                float bv = -INFINITY;
                uint bi = 0xFFFFFFFFu;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && v[j] > bv) { bv = v[j]; bi = j * 32u + lane; }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const uint oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bi == 0xFFFFFFFFu) { bi = t; bv = 0.0f; }
                sel_i[t] = bi;
                sel_v[t] = bv;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    if (j < EPL && bi == j * 32u + lane) v[j] = -INFINITY;
                }
            } else {
                sel_i[t] = 0xFFFFFFFFu;
                sel_v[t] = -INFINITY;
            }
        }
        uint my_i = 0u;
        float my_v = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 8u; ++t) {
            if (t < KT && lane == t) { my_i = sel_i[t]; my_v = sel_v[t]; }
        }
        uint rank = 0u;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 8u; ++t) {
            if (t < KT) rank += (sel_i[t] < my_i) ? 1u : 0u;
        }
        if (lane < KT) s_idx[rank] = my_i;
        if (tgid.x == 0u && k_slot == 0u) {
            const float ex = (lane < KT) ? precise::exp(my_v - sel_v[0]) : 0.0f;
            const float tot = simd_sum(ex);
            if (lane < KT) {
                IDX[(ulong)m * KT + rank] = my_i;
                WT[(ulong)m * KT + rank] = ex / tot;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = s_idx[k_slot];
    const device uchar* W_G = WG + ulong(e) * EW;
    const device uchar* S_G = SG + ulong(e) * ES;
    const device uchar* B_G = BG + ulong(e) * ES;
    const device uchar* W_U = WU + ulong(e) * EW;
    const device uchar* S_U = SU + ulong(e) * ES;
    const device uchar* B_U = BU + ulong(e) * ES;
    const uint o0 = (tgid.x * NSG + sg) * R;
    const device half* xr = X + ulong(m) * D;

    float ag[R], au[R];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (uint b32 = lane; b32 < B32; b32 += 32u) {
        const uint g = b32 >> 1u;
        const device half4* xp = (const device half4*)(xr + b32 * 32u);
        half4 xv[8];
        float xs = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const half4 h = xp[j]; xv[j] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const ulong woff = o * ROW_BYTES + ulong(b32) * 12ul;
            const ulong sboff = (o * G + g) * 2ul;
            const Q3Word3 qg = q3_ld12(W_G + woff);
            const Q3Word3 qu = q3_ld12(W_U + woff);
            const float scg = q3m_bf(S_G + sboff), big = q3m_bf(B_G + sboff) - 1024.0f * scg;
            const float scu = q3m_bf(S_U + sboff), biu = q3m_bf(B_U + sboff) - 1024.0f * scu;
            ag[r] = fma(scg, q3_dot32_biased_f16(qg, xv), fma(big, xs, ag[r]));
            au[r] = fma(scu, q3_dot32_biased_f16(qu, xv), fma(biu, xs, au[r]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[ulong(slot) * I + o0 + r] = tfc_clamp_h(q3m_silu(gv) * uv);
    }
}

template [[host_name("tfc_q3d_moe_topk_gu_r1_nsg4")]] kernel void tfc_q3d_moe_topk_gu_impl<1u, 4u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, device uint*, device float*, device half*, constant Q3MoeRt&, uint2, uint, uint);
template [[host_name("tfc_q3d_moe_topk_gu_r1_nsg8")]] kernel void tfc_q3d_moe_topk_gu_impl<1u, 8u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device float*, device uint*, device float*, device half*, constant Q3MoeRt&, uint2, uint, uint);

// ============================================================================
// 2. Decode Fused Down + Shared Expert (Q4) + HC Inject (M=1..8)
//    ZERO threadgroup memory (0 B!) -> max occupancy, LPR=16 (32 weights/lane),
//    mirrors tfc_q4d_moe_dn_impl exactly with -25% routed weight DRAM!
// ============================================================================
template <uint NP, uint NSG>
kernel void tfc_q3d_moe_dn_impl(
    const device uchar* WD  [[buffer(0)]],  const device uchar* SD  [[buffer(1)]],  const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]],  const device uchar* SSD [[buffer(4)]],  const device uchar* BSD [[buffer(5)]],
    const device half* MID  [[buffer(6)]],  const device uint* IDX  [[buffer(7)]],  const device float* WT  [[buffer(8)]],
    const device float* SGT [[buffer(9)]],  device float* Y         [[buffer(10)]], constant Q3MoeRt& rt    [[buffer(11)]],
    device float* H         [[buffer(12)]], const device float* INJ [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_Q3M_D, I = FC_Q3M_I, KT = FC_Q3M_K, HC = FC_Q3M_HC;
    const uint B32 = I >> 5u, G = I >> 6u, KW_SH = I >> 3u;
    const uint LPR = B32, RPP = 32u / LPR, R = NP * RPP;
    const ulong ROW_BYTES_Q3 = ulong(B32) * 12ul;
    const ulong EW = ulong(D) * ROW_BYTES_Q3, ES = ulong(D) * G * 2ul;
    const uint m = tgid.y, S = rt.M * KT;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;

    const uint hl = lane % LPR, sub = lane / LPR;
    const uint ob = (tgid.x * NSG + sg) * R;
    float acc[NP];
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < NP; ++p) acc[p] = 0.0f;

    // Routed experts (Q3)
    for (uint j = 0u; j < KT; ++j) {
        const ulong e = ulong(IDX[ulong(m) * KT + j]);
        const float wj = WT[ulong(m) * KT + j];
        const device uchar* W_D = WD + e * EW;
        const device uchar* S_D = SD + e * ES;
        const device uchar* B_D = BD + e * ES;
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + ulong(m * KT + j) * I + hl * 32u);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const Q3Word3 q = q3_ld12(W_D + o * ROW_BYTES_Q3 + ulong(hl) * 12ul);
            const ulong sboff = (o * G + (hl >> 1u)) * 2ul;
            const float sc = q3m_bf(S_D + sboff), bi = q3m_bf(B_D + sboff) - 1024.0f * sc;
            acc[p] = fma(wj, fma(sc, q3_dot32_biased_f16(q, xv), bi * xs), acc[p]);
        }
    }

    // Shared expert (Q4)
    {
        const float sgw = SGT[m];
        half4 xv[8];
        float xs = 0.0f;
        const device half4* xp = (const device half4*)(MID + ulong(S + m) * I + hl * 32u);
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 8u; ++t) {
            const half4 h = xp[t]; xv[t] = h;
            xs += (float(h.x) + float(h.y)) + (float(h.z) + float(h.w));
        }
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < NP; ++p) {
            const ulong o = ob + p * RPP + sub;
            const uint4 q = q3m_ld16(WSD + (o * KW_SH + hl * 4u) * 4ul, a16);
            const ulong sboff = (o * G + (hl >> 1u)) * 2ul;
            const float sc = q3m_bf(SSD + sboff), bi = q3m_bf(BSD + sboff);
            acc[p] = fma(sgw, fma(sc, q3m_dot32_q4(q, xv), bi * xs), acc[p]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint p = 0u; p < NP; ++p) {
        float v = acc[p];
        for (ushort off = ushort(LPR >> 1u); off > 0u; off >>= 1) v += simd_shuffle_xor(v, off);
        if (hl == 0u) {
            const uint o = ob + p * RPP + sub;
            Y[ulong(m) * D + o] = v;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < HC; ++s) {
                const ulong ho = (ulong(m) * HC + s) * D + o;
                H[ho] = fma(v, INJ[ulong(m) * HC + s], H[ho]);
            }
        }
    }
}

template [[host_name("tfc_q3d_moe_dn_np1_nsg2")]] kernel void tfc_q3d_moe_dn_impl<1u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant Q3MoeRt&, device float*, const device float*, uint2, uint, uint);
template [[host_name("tfc_q3d_moe_dn_np2_nsg2")]] kernel void tfc_q3d_moe_dn_impl<2u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant Q3MoeRt&, device float*, const device float*, uint2, uint, uint);
template [[host_name("tfc_q3d_moe_dn_np4_nsg2")]] kernel void tfc_q3d_moe_dn_impl<4u, 2u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device float*, const device float*, device float*, constant Q3MoeRt&, device float*, const device float*, uint2, uint, uint);

// ============================================================================
// 3. Non-Inject Decode Path (encode() M=1..8): tfc_q3_moe_gu1 / tfc_q3_moe_dn1
// ============================================================================
kernel void tfc_q3_moe_gu1(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* IDX [[buffer(13)]], device half* MID [[buffer(14)]],
    constant Q3MoeRt& rt [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint R = 2u;
    const uint D = FC_Q3M_D, I = FC_Q3M_I, KT = FC_Q3M_K, G = D >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW_Q3 = ulong(I) * ROW_Q3, ES = ulong(I) * G * 2ul;
    const uint slot = tgid.y, S = rt.M * KT;
    const bool sh = slot >= S;
    const uint m = sh ? (slot - S) : (slot / KT), e = sh ? 0u : IDX[slot];
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW_Q3;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW_Q3;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;

    const uint o0 = (tgid.x * 4u + sg) * R;
    const device half* xr = X + ulong(m) * D;
    float ag[R] = {0.0f, 0.0f}, au[R] = {0.0f, 0.0f};
    for (uint g = lane; g < G; g += 32u) {
        const device half4* xp = (const device half4*)(xr + g * 64u);
        half4 x0[8], x1[8];
        float xs = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; x0[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[8u+j]; x1[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
            const ulong o = o0 + r;
            const ulong sbo = (o * G + g) * 2ul;
            const float scg = q3m_bf(S_G + sbo), big = q3m_bf(B_G + sbo);
            const float scu = q3m_bf(S_U + sbo), biu = q3m_bf(B_U + sbo);
            if (sh) {
                const ulong wo = o * ROW_Q4 + ulong(g) * 32ul;
                const float dg = q3m_dot32_q4(q3m_ld16(W_G + wo, a16), x0) + q3m_dot32_q4(q3m_ld16(W_G + wo + 16ul, a16), x1);
                const float du = q3m_dot32_q4(q3m_ld16(W_U + wo, a16), x0) + q3m_dot32_q4(q3m_ld16(W_U + wo + 16ul, a16), x1);
                ag[r] = fma(scg, dg, fma(big, xs, ag[r]));
                au[r] = fma(scu, du, fma(biu, xs, au[r]));
            } else {
                const ulong wo = o * ROW_Q3 + ulong(g) * 24ul;
                const float dg = q3_dot32_biased_f16(q3_ld12(W_G + wo), x0) + q3_dot32_biased_f16(q3_ld12(W_G + wo + 12ul), x1);
                const float du = q3_dot32_biased_f16(q3_ld12(W_U + wo), x0) + q3_dot32_biased_f16(q3_ld12(W_U + wo + 12ul), x1);
                ag[r] = fma(scg, dg, fma(big - 1024.0f * scg, xs, ag[r]));
                au[r] = fma(scu, du, fma(biu - 1024.0f * scu, xs, au[r]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < R; ++r) {
        const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
        if (lane == 0u) MID[ulong(slot) * I + o0 + r] = tfc_clamp_h(q3m_silu(gv) * uv);
    }
}

kernel void tfc_q3_moe_dn1(
    const device uchar* WD  [[buffer(0)]],  const device uchar* SD  [[buffer(1)]],  const device uchar* BD  [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]],  const device uchar* SSD [[buffer(4)]],  const device uchar* BSD [[buffer(5)]],
    const device half* MID  [[buffer(6)]],  const device uint* IDX  [[buffer(7)]],  const device float* WT  [[buffer(8)]],
    const device float* SGT [[buffer(9)]],  device float* Y         [[buffer(10)]], constant Q3MoeRt& rt    [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint D = FC_Q3M_D, I = FC_Q3M_I, KT = FC_Q3M_K, G = I >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW = ulong(D) * ROW_Q3, ES = ulong(D) * G * 2ul;
    const uint m = tgid.y, S = rt.M * KT;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;

    threadgroup half smid[12288];
    const uint i8 = I >> 3u;
    for (uint i = tid; i < (KT + 1u) * i8; i += 128u) {
        const uint j = i / i8, c = i % i8;
        const uint slot = (j < KT) ? (m * KT + j) : (S + m);
        ((threadgroup uint4*)smid)[i] = *(const device uint4*)(MID + ulong(slot) * I + c * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs x 4 rows/SG = 16 rows/TG (grid.x = D / 16)
    const uint sub_r = lane >> 3u, gl = lane & 7u;
    const uint o = (tgid.x * 4u + sg) * 4u + sub_r;
    float acc = 0.0f;
    for (uint j = 0u; j < KT; ++j) {
        const uint e = IDX[ulong(m) * KT + j];
        const float wj = WT[ulong(m) * KT + j];
        const device uchar* W_D = WD + ulong(e) * EW + ulong(o) * ROW_Q3;
        const device uchar* S_D = SD + ulong(e) * ES + ulong(o) * G * 2ul;
        const device uchar* B_D = BD + ulong(e) * ES + ulong(o) * G * 2ul;
        for (uint g = gl; g < G; g += 8u) {
            const threadgroup half4* xp = (const threadgroup half4*)(smid + j * I + g * 64u);
            half4 x0[8], x1[8]; float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; x0[t] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[8u+t]; x1[t] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
            const float sc = q3m_bf(S_D + g * 2u), bi = q3m_bf(B_D + g * 2u) - 1024.0f * sc;
            const float dot = q3_dot32_biased_f16(q3_ld12(W_D + ulong(g)*24ul), x0)
                            + q3_dot32_biased_f16(q3_ld12(W_D + ulong(g)*24ul + 12ul), x1);
            acc = fma(wj, fma(sc, dot, bi * xs), acc);
        }
    }
    {
        const float sgw = SGT[m];
        const device uchar* W_D = WSD + ulong(o) * ROW_Q4;
        const device uchar* S_D = SSD + ulong(o) * G * 2ul;
        const device uchar* B_D = BSD + ulong(o) * G * 2ul;
        for (uint g = gl; g < G; g += 8u) {
            const threadgroup half4* xp = (const threadgroup half4*)(smid + KT * I + g * 64u);
            half4 x0[8], x1[8]; float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[t]; x0[t] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 8u; ++t) { const half4 h = xp[8u+t]; x1[t] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
            const float sc = q3m_bf(S_D + g * 2u), bi = q3m_bf(B_D + g * 2u);
            const float dot = q3m_dot32_q4(q3m_ld16(W_D + ulong(g)*32ul, a16), x0)
                            + q3m_dot32_q4(q3m_ld16(W_D + ulong(g)*32ul + 16ul, a16), x1);
            acc = fma(sgw, fma(sc, dot, bi * xs), acc);
        }
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (gl == 0u) Y[ulong(m) * D + o] = acc;
}

// ============================================================================
// 4. Grouped GEMV (M = 9..96): tfc_q3_moe_guv & tfc_q3_moe_dnv (BMV=8)
// ============================================================================
kernel void tfc_q3_moe_guv(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant Q3MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= NIT[0]) return;
    const uint4 it = ITEMS[tgid.y];
    const uint e = it.x, p0 = it.y, cnt = it.z;
    const uint KD = FC_Q3M_D, N = FC_Q3M_I, E = FC_Q3M_E, KT = FC_Q3M_K, G = KD >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const bool sh = (e == E);
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;
    const uint S = rt.M * KT;

    // Grid: (I / 8, n_items, 1), TG: (128, 1, 1) -> 4 SGs x 2 rows/SG = 8 rows/TG
    const uint o0 = (tgid.x * 4u + sg) * 2u;
    uint m_id[8];
    for (uint r = 0u; r < cnt; ++r) {
        const uint sl = SORTED[p0 + r];
        m_id[r] = (sl >= S) ? (sl - S) : (sl / KT);
    }
    float ag[2][8], au[2][8];
    for (uint rr = 0u; rr < 2u; ++rr) for (uint r = 0u; r < 8u; ++r) { ag[rr][r] = 0.0f; au[rr][r] = 0.0f; }

    for (uint g = lane; g < G; g += 32u) {
        for (uint rr = 0u; rr < 2u; ++rr) {
            const ulong o = o0 + rr;
            const ulong sbo = (o * G + g) * 2ul;
            const float scg = q3m_bf(S_G + sbo), big = q3m_bf(B_G + sbo);
            const float scu = q3m_bf(S_U + sbo), biu = q3m_bf(B_U + sbo);
            if (sh) {
                const ulong wo = o * ROW_Q4 + ulong(g) * 32ul;
                const uint4 g0 = q3m_ld16(W_G + wo, a16), g1 = q3m_ld16(W_G + wo + 16ul, a16);
                const uint4 u0 = q3m_ld16(W_U + wo, a16), u1 = q3m_ld16(W_U + wo + 16ul, a16);
                for (uint r = 0u; r < cnt; ++r) {
                    const device half4* xp = (const device half4*)(X + ulong(m_id[r]) * KD + g * 64u);
                    half4 x0[8], x1[8]; float xs = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; x0[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[8u+j]; x1[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                    ag[rr][r] = fma(scg, q3m_dot32_q4(g0, x0) + q3m_dot32_q4(g1, x1), fma(big, xs, ag[rr][r]));
                    au[rr][r] = fma(scu, q3m_dot32_q4(u0, x0) + q3m_dot32_q4(u1, x1), fma(biu, xs, au[rr][r]));
                }
            } else {
                const ulong wo = o * ROW_Q3 + ulong(g) * 24ul;
                const Q3Word3 g0 = q3_ld12(W_G + wo), g1 = q3_ld12(W_G + wo + 12ul);
                const Q3Word3 u0 = q3_ld12(W_U + wo), u1 = q3_ld12(W_U + wo + 12ul);
                const float big_a = big - 1024.0f * scg, biu_a = biu - 1024.0f * scu;
                for (uint r = 0u; r < cnt; ++r) {
                    const device half4* xp = (const device half4*)(X + ulong(m_id[r]) * KD + g * 64u);
                    half4 x0[8], x1[8]; float xs = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; x0[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[8u+j]; x1[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                    ag[rr][r] = fma(scg, q3_dot32_biased_f16(g0, x0) + q3_dot32_biased_f16(g1, x1), fma(big_a, xs, ag[rr][r]));
                    au[rr][r] = fma(scu, q3_dot32_biased_f16(u0, x0) + q3_dot32_biased_f16(u1, x1), fma(biu_a, xs, au[rr][r]));
                }
            }
        }
    }
    for (uint rr = 0u; rr < 2u; ++rr) {
        for (uint r = 0u; r < cnt; ++r) {
            const float gv = simd_sum(ag[rr][r]), uv = simd_sum(au[rr][r]);
            if (lane == 0u) MID[ulong(p0 + r) * N + o0 + rr] = tfc_clamp_h(q3m_silu(gv) * uv);
        }
    }
}

kernel void tfc_q3_moe_dnv(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant Q3MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    if (tgid.y >= NIT[0]) return;
    const uint4 it = ITEMS[tgid.y];
    const uint e = it.x, p0 = it.y, cnt = it.z;
    const uint KD = FC_Q3M_I, N = FC_Q3M_D, E = FC_Q3M_E, G = KD >> 6u;
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const bool sh = (e == E);
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;

    // Grid: (D / 16, n_items, 1), TG: (128, 1, 1) -> 4 SGs x 4 rows/SG = 16 rows/TG
    const uint sub_r = lane >> 3u, gl = lane & 7u;
    const uint o = (tgid.x * 4u + sg) * 4u + sub_r;
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    for (uint g = gl; g < G; g += 8u) {
        const ulong sbo = (ulong(o) * G + g) * 2ul;
        const float sc = q3m_bf(S_ + sbo), bi = q3m_bf(B_ + sbo);
        if (sh) {
            const ulong wo = ulong(o) * ROW_Q4 + ulong(g) * 32ul;
            const uint4 q0 = q3m_ld16(W_ + wo, a16), q1 = q3m_ld16(W_ + wo + 16ul, a16);
            for (uint r = 0u; r < cnt; ++r) {
                const device half4* xp = (const device half4*)(MID + ulong(p0 + r) * KD + g * 64u);
                half4 x0[8], x1[8]; float xs = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; x0[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[8u+j]; x1[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                acc[r] = fma(sc, q3m_dot32_q4(q0, x0) + q3m_dot32_q4(q1, x1), fma(bi, xs, acc[r]));
            }
        } else {
            const ulong wo = ulong(o) * ROW_Q3 + ulong(g) * 24ul;
            const Q3Word3 w0 = q3_ld12(W_ + wo), w1 = q3_ld12(W_ + wo + 12ul);
            const float bi_a = bi - 1024.0f * sc;
            for (uint r = 0u; r < cnt; ++r) {
                const device half4* xp = (const device half4*)(MID + ulong(p0 + r) * KD + g * 64u);
                half4 x0[8], x1[8]; float xs = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[j]; x0[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) { const half4 h = xp[8u+j]; x1[j] = h; xs += (float(h.x)+float(h.y))+(float(h.z)+float(h.w)); }
                acc[r] = fma(sc, q3_dot32_biased_f16(w0, x0) + q3_dot32_biased_f16(w1, x1), fma(bi_a, xs, acc[r]));
            }
        }
    }
    for (uint r = 0u; r < cnt; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (gl == 0u) SO[ulong(SORTED[p0 + r]) * N + o] = tfc_clamp_h(v);
    }
}

// ============================================================================
// 5. Metal 3.0 Tiled Prefill Fallback (M1-M4 Macs): BM=64/32, BN=32/64, BK=32
//    Uses simdgroup_float8x8 (same grid & ABI as m4_moe_q3_*_nax).
// ============================================================================
template <uint BM>
kernel void tfc_q3_moe_gut_m3_impl(
    const device uchar* WG [[buffer(0)]], const device uchar* SG [[buffer(1)]], const device uchar* BG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]], const device uchar* SU [[buffer(4)]], const device uchar* BU [[buffer(5)]],
    const device uchar* WSG [[buffer(6)]], const device uchar* SSG [[buffer(7)]], const device uchar* BSG [[buffer(8)]],
    const device uchar* WSU [[buffer(9)]], const device uchar* SSU [[buffer(10)]], const device uchar* BSU [[buffer(11)]],
    const device half* X [[buffer(12)]], const device uint* SORTED [[buffer(13)]], const device uint4* ITEMS [[buffer(14)]],
    const device uint* NIT [[buffer(15)]], device half* MID [[buffer(16)]], constant Q3MoeRt& rt [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= NIT[0]) return;
    const uint4 it = ITEMS[tgid.y];
    const uint e = it.x, p0 = it.y, cnt = it.z;
    const uint KD = FC_Q3M_D, N = FC_Q3M_I, E = FC_Q3M_E, KT = FC_Q3M_K, G = KD >> 6u;
    const bool sh = (e == E);
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
    const device uchar* W_G = sh ? WSG : WG + ulong(e) * EW;
    const device uchar* S_G = sh ? SSG : SG + ulong(e) * ES;
    const device uchar* B_G = sh ? BSG : BG + ulong(e) * ES;
    const device uchar* W_U = sh ? WSU : WU + ulong(e) * EW;
    const device uchar* S_U = sh ? SSU : SU + ulong(e) * ES;
    const device uchar* B_U = sh ? BSU : BU + ulong(e) * ES;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;
    const uint S = rt.M * KT, n0 = tgid.x * 32u;

    threadgroup half sA[BM][32];
    threadgroup half sB[64][32]; // [0..31] gate, [32..63] up
    constexpr uint NRB = (BM == 64u) ? 4u : 2u;
    const uint sg_m = (sg >> 1u) * (BM / 2u), sg_is_up = sg & 1u;
    simdgroup_float8x8 acc[NRB][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NRB; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < KD; k0 += 32u) {
        // Load A: 128 threads load BM x 32 halfs
        for (uint idx = tid; idx < BM * 4u; idx += 128u) {
            const uint r = idx >> 2u, c = (idx & 3u) * 8u;
            uint4 v = uint4(0u);
            if (r < cnt) {
                const uint sl = SORTED[p0 + r];
                const uint mr = (sl >= S) ? (sl - S) : (sl / KT);
                v = *(const device uint4*)(X + ulong(mr) * KD + k0 + c);
            }
            *(threadgroup uint4*)(&sA[r][c]) = v;
        }
        // Load B: threads 0..63 load gate(0..31) & up(32..63), 32 weights per thread
        if (tid < 64u) {
            const bool is_u = (tid >= 32u);
            const uint row = n0 + (tid & 31u);
            const uint g = k0 >> 6u, hi_half = (k0 >> 5u) & 1u;
            const device uchar* Wp = is_u ? W_U : W_G;
            const device uchar* Sp = is_u ? S_U : S_G;
            const device uchar* Bp = is_u ? B_U : B_G;
            const ulong sbo = (ulong(row) * G + g) * 2ul;
            const half2 sc_h = half2(half(q3m_bf(Sp + sbo)));
            const half2 bi_h = half2(half(q3m_bf(Bp + sbo)));
            if (sh) {
                const uint4 uq = q3m_ld16(Wp + ulong(row) * ROW_Q4 + ulong(g) * 32ul + hi_half * 16ul, a16);
                q3m_dequant_q4_32(uq, sc_h, bi_h, (threadgroup half4*)(&sB[tid][0]));
            } else {
                const Q3Word3 w3 = q3_ld12(Wp + ulong(row) * ROW_Q3 + ulong(g) * 24ul + hi_half * 12ul);
                q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)(&sB[tid][0]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 bm[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg_is_up * 32u + j * 8u][kk], 32u, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NRB; ++i) {
                simdgroup_half8x8 a;
                simdgroup_load(a, &sA[sg_m + i * 8u][kk], 32u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a, bm[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store gate in sA? Reuse sA[BM][32] for SwiGLU combine across sg_is_up=0 and sg_is_up=1
    threadgroup float* fg = (threadgroup float*)&sB[0][0]; // 64*32*2 = 4096 bytes = 1024 floats = 32x32
    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (uint i = 0u; i < NRB; ++i) {
        const uint r = sg_m + i * 8u + fm;
        if (sg_is_up == 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint row_idx = (sg >> 1u) * 8u + fm;
                fg[(row_idx) * 32u + j * 8u + fn + 0u] = acc[i][j].thread_elements()[0];
                fg[(row_idx) * 32u + j * 8u + fn + 1u] = acc[i][j].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_is_up == 1u && r < cnt) {
            const uint row_idx = (sg >> 1u) * 8u + fm;
            device half* yr = MID + ulong(p0 + r) * N + n0;
            for (uint j = 0u; j < 4u; ++j) {
                const float g0 = fg[row_idx * 32u + j * 8u + fn + 0u];
                const float g1 = fg[row_idx * 32u + j * 8u + fn + 1u];
                const float u0 = acc[i][j].thread_elements()[0];
                const float u1 = acc[i][j].thread_elements()[1];
                *(device half2*)(yr + j * 8u + fn) = half2(tfc_clamp_h(q3m_silu(g0) * u0), tfc_clamp_h(q3m_silu(g1) * u1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
kernel void tfc_q3_moe_dnt_m3_impl(
    const device uchar* WD [[buffer(0)]], const device uchar* SD [[buffer(1)]], const device uchar* BD [[buffer(2)]],
    const device uchar* WSD [[buffer(3)]], const device uchar* SSD [[buffer(4)]], const device uchar* BSD [[buffer(5)]],
    const device half* MID [[buffer(6)]], const device uint* SORTED [[buffer(7)]], const device uint4* ITEMS [[buffer(8)]],
    const device uint* NIT [[buffer(9)]], device half* SO [[buffer(10)]], constant Q3MoeRt& rt [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    (void)rt;
    if (tgid.y >= NIT[0]) return;
    const uint4 it = ITEMS[tgid.y];
    const uint e = it.x, p0 = it.y, cnt = it.z;
    const uint KD = FC_Q3M_I, N = FC_Q3M_D, E = FC_Q3M_E, G = KD >> 6u;
    const bool sh = (e == E);
    const ulong ROW_Q3 = ulong(G) * 24ul, ROW_Q4 = ulong(G) * 32ul;
    const ulong EW = ulong(N) * ROW_Q3, ES = ulong(N) * G * 2ul;
    const device uchar* W_ = sh ? WSD : WD + ulong(e) * EW;
    const device uchar* S_ = sh ? SSD : SD + ulong(e) * ES;
    const device uchar* B_ = sh ? BSD : BD + ulong(e) * ES;
    const bool a16 = is_function_constant_defined(FC_Q3M_A16) && FC_Q3M_A16;
    const uint n0 = tgid.x * 64u;

    threadgroup half sA[BM][32];
    threadgroup half sB[64][32];
    constexpr uint NRB = (BM == 64u) ? 4u : 2u;
    const uint sg_m = (sg >> 1u) * (BM / 2u), sg_n = (sg & 1u) * 32u;
    simdgroup_float8x8 acc[NRB][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NRB; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < KD; k0 += 32u) {
        for (uint idx = tid; idx < BM * 4u; idx += 128u) {
            const uint r = idx >> 2u, c = (idx & 3u) * 8u;
            const uint4 v = (r < cnt) ? *(const device uint4*)(MID + ulong(p0 + r) * KD + k0 + c) : uint4(0u);
            *(threadgroup uint4*)(&sA[r][c]) = v;
        }
        if (tid < 64u) {
            const uint row = n0 + tid;
            const uint g = k0 >> 6u, hi_half = (k0 >> 5u) & 1u;
            const ulong sbo = (ulong(row) * G + g) * 2ul;
            const half2 sc_h = half2(half(q3m_bf(S_ + sbo)));
            const half2 bi_h = half2(half(q3m_bf(B_ + sbo)));
            if (sh) {
                const uint4 uq = q3m_ld16(W_ + ulong(row) * ROW_Q4 + ulong(g) * 32ul + hi_half * 16ul, a16);
                q3m_dequant_q4_32(uq, sc_h, bi_h, (threadgroup half4*)(&sB[tid][0]));
            } else {
                const Q3Word3 w3 = q3_ld12(W_ + ulong(row) * ROW_Q3 + ulong(g) * 24ul + hi_half * 12ul);
                q3_dequant32_tg(w3, sc_h, bi_h, (threadgroup half2*)(&sB[tid][0]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 bm[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bm[j], &sB[sg_n + j * 8u][kk], 32u, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NRB; ++i) {
                simdgroup_half8x8 a;
                simdgroup_load(a, &sA[sg_m + i * 8u][kk], 32u);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], a, bm[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u, fm = (qid & 4u) + ((lane >> 1u) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NRB; ++i) {
        const uint r = sg_m + i * 8u + fm;
        if (r < cnt) {
            device half* yr = SO + ulong(SORTED[p0 + r]) * N + n0 + sg_n;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                *(device half2*)(yr + j * 8u + fn) =
                    half2(tfc_clamp_h(acc[i][j].thread_elements()[0]), tfc_clamp_h(acc[i][j].thread_elements()[1]));
            }
        }
    }
}

template [[host_name("tfc_q3_moe_gut64_m3")]] kernel void tfc_q3_moe_gut_m3_impl<64u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_q3_moe_gut32_m3")]] kernel void tfc_q3_moe_gut_m3_impl<32u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_q3_moe_dnt64_m3")]] kernel void tfc_q3_moe_dnt_m3_impl<64u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint, uint);
template [[host_name("tfc_q3_moe_dnt32_m3")]] kernel void tfc_q3_moe_dnt_m3_impl<32u>(const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device uchar*, const device half*, const device uint*, const device uint4*, const device uint*, device half*, constant Q3MoeRt&, uint2, uint, uint, uint);
