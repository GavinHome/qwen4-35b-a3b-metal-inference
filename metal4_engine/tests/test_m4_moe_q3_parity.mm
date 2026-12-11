#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_ctx.hpp"
#include "qwen4_parts.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float v) {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Pack 32 values q[0..31] (each 0..7) into lo16/hi16 Q3 format (3 x uint32).
static inline void pack_q3_32(const uint8_t* q, uint32_t* dst) {
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    for (int i = 0; i < 5; ++i) {
        w0 |= uint32_t(q[2 * i    ] & 7u) << (3 * i);
        w0 |= uint32_t(q[2 * i + 1] & 7u) << (16 + 3 * i);
        w1 |= uint32_t(q[10 + 2 * i    ] & 7u) << (3 * i);
        w1 |= uint32_t(q[10 + 2 * i + 1] & 7u) << (16 + 3 * i);
        w2 |= uint32_t(q[20 + 2 * i    ] & 7u) << (3 * i);
        w2 |= uint32_t(q[20 + 2 * i + 1] & 7u) << (16 + 3 * i);
    }
    const uint32_t q30 = q[30] & 7u;
    const uint32_t q31 = q[31] & 7u;
    w0 |= ((q30 >> 0) & 1u) << 15;
    w0 |= ((q30 >> 1) & 1u) << 31;
    w1 |= ((q30 >> 2) & 1u) << 15;
    w1 |= ((q31 >> 0) & 1u) << 31;
    w2 |= ((q31 >> 1) & 1u) << 15;
    w2 |= ((q31 >> 2) & 1u) << 31;
    dst[0] = w0;
    dst[1] = w1;
    dst[2] = w2;
}

// Generate identical mathematical weights in both Q4 (values restricted to 0..7) and Q3 formats.
struct DualQ4Q3 {
    q4m::Q4W q4;
    q4m::Q4W q3;
};

static DualQ4Q3 make_dual_q4_q3(id<MTLDevice> dev, uint32_t E, uint32_t out, uint32_t in,
                                std::mt19937& rng, size_t byte_offset = 0) {
    const size_t rows = size_t(E ? E : 1u) * out;
    const size_t kw4 = in / 8u;
    const size_t kw3 = (in / 32u) * 3u;
    const size_t kg = in / 64u;

    id<MTLBuffer> wb4 = [dev newBufferWithLength:rows * kw4 * 4 + byte_offset options:MTLResourceStorageModeShared];
    id<MTLBuffer> wb3 = [dev newBufferWithLength:rows * kw3 * 4 + byte_offset options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb  = [dev newBufferWithLength:rows * kg * 2 + byte_offset options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb  = [dev newBufferWithLength:rows * kg * 2 + byte_offset options:MTLResourceStorageModeShared];

    auto* wp4 = (uint32_t*)((uint8_t*)wb4.contents + byte_offset);
    auto* wp3 = (uint32_t*)((uint8_t*)wb3.contents + byte_offset);
    auto* sp  = (uint16_t*)((uint8_t*)sb.contents + byte_offset);
    auto* bp  = (uint16_t*)((uint8_t*)bb.contents + byte_offset);

    std::uniform_real_distribution<float> ds(0.002f, 0.01f), db(-0.04f, 0.04f);
    for (size_t i = 0; i < rows * kg; ++i) {
        const float sc = ds(rng);
        sp[i] = f32_to_bf16(sc);
        bp[i] = f32_to_bf16(-3.5f * sc + db(rng));
    }

    uint8_t qblk[32];
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < in / 32u; ++b) {
            for (int k = 0; k < 32; ++k) qblk[k] = uint8_t(rng() & 7u);
            // Pack Q3 (3 words / 32 weights)
            pack_q3_32(qblk, wp3 + r * kw3 + b * 3u);
            // Pack Q4 (4 words / 32 weights, identical 0..7 values)
            for (int w = 0; w < 4; ++w) {
                uint32_t packed = 0;
                for (int n = 0; n < 8; ++n) {
                    packed |= uint32_t(qblk[w * 8 + n] & 0xFu) << (4 * n);
                }
                wp4[r * kw4 + b * 4u + w] = packed;
            }
        }
    }

    DualQ4Q3 out_pair;
    auto fill_meta = [&](q4m::Q4W& q, id<MTLBuffer> wb, size_t kw, uint8_t bits) {
        q.experts = E; q.out = out; q.in = in; q.bits = bits;
        q.w.buffer = wb; q.w.offset = byte_offset; q.w.dtype = mi::DType::U32; q.w.nbytes = rows * kw * 4;
        q.s.buffer = sb; q.s.offset = byte_offset; q.s.dtype = mi::DType::BF16; q.s.nbytes = rows * kg * 2;
        q.b.buffer = bb; q.b.offset = byte_offset; q.b.dtype = mi::DType::BF16; q.b.nbytes = rows * kg * 2;
        if (E) {
            q.w.shape = {E, out, (int64_t)kw}; q.s.shape = {E, out, (int64_t)kg}; q.b.shape = {E, out, (int64_t)kg};
        } else {
            q.w.shape = {out, (int64_t)kw}; q.s.shape = {out, (int64_t)kg}; q.b.shape = {out, (int64_t)kg};
        }
    };
    fill_meta(out_pair.q4, wb4, kw4, 4);
    fill_meta(out_pair.q3, wb3, kw3, 3);
    return out_pair;
}

static q4m::Q4W make_q4_only(id<MTLDevice> dev, uint32_t E, uint32_t out, uint32_t in,
                             std::mt19937& rng, size_t byte_offset = 0) {
    return make_dual_q4_q3(dev, E, out, in, rng, byte_offset).q4;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        std::mt19937 rng(54321);

        q4m::Dims d;
        d.D = 2048; d.HC = 4; d.R = 256; d.E = 256; d.K = 8; d.I = 512; d.SI = 512; d.max_rows = 256;

        // Shared router + shared expert (Q4)
        id<MTLBuffer> rb = [dev newBufferWithLength:d.E * d.D * 2 options:MTLResourceStorageModeShared];
        std::uniform_real_distribution<float> dr(-0.5f, 0.5f);
        auto* rp = (uint16_t*)rb.contents;
        for (size_t i = 0; i < d.E * d.D; ++i) rp[i] = f32_to_bf16(dr(rng));

        auto gate_pair = make_dual_q4_q3(dev, d.E, d.I, d.D, rng, 0);
        auto up_pair   = make_dual_q4_q3(dev, d.E, d.I, d.D, rng, 4); // test non-zero offset!
        auto down_pair = make_dual_q4_q3(dev, d.E, d.D, d.I, rng, 0);

        auto sh_gate   = make_q4_only(dev, 0, d.SI, d.D, rng, 0);
        auto sh_up     = make_q4_only(dev, 0, d.SI, d.D, rng, 4);
        auto sh_down   = make_q4_only(dev, 0, d.D, d.SI, rng, 0);
        auto sh_router = make_q4_only(dev, 0, 1, d.D, rng, 0);

        auto build_mw = [&](bool gu_q3, bool dn_q3) {
            q4m::MoeWeights mw;
            mw.router.buffer = rb; mw.router.offset = 0; mw.router.dtype = mi::DType::BF16;
            mw.router.shape = {d.E, d.D}; mw.router.nbytes = d.E * d.D * 2;
            mw.gate = gu_q3 ? gate_pair.q3 : gate_pair.q4;
            mw.up   = gu_q3 ? up_pair.q3   : up_pair.q4;
            mw.down = dn_q3 ? down_pair.q3 : down_pair.q4;
            mw.sh_gate   = sh_gate;
            mw.sh_up     = sh_up;
            mw.sh_down   = sh_down;
            mw.sh_router = sh_router;
            return mw;
        };

        q4m::MoeWeights mw_q4  = build_mw(false, false);
        q4m::MoeWeights mw_q3  = build_mw(true,  true);
        q4m::MoeWeights mw_mix = build_mw(true,  false);

        // Initialize M3 (Metal 3.0 fallback) and M4 (native Metal 4.0 NAX on Apple10)
        setenv("MOMETAL_DISABLE_METAL4", "1", 1);
        q4m::Moe moe_m3; moe_m3.init(dev, d);
        unsetenv("MOMETAL_DISABLE_METAL4");
        q4m::Moe moe_m4; moe_m4.init(dev, d);

        id<MTLBuffer> x     = [dev newBufferWithLength:d.max_rows * d.D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_ref = [dev newBufferWithLength:d.max_rows * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_got = [dev newBufferWithLength:d.max_rows * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_ref = [dev newBufferWithLength:d.max_rows * d.HC * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_got = [dev newBufferWithLength:d.max_rows * d.HC * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> inj   = [dev newBufferWithLength:d.max_rows * d.HC * 4 options:MTLResourceStorageModeShared];

        auto* xp = (__fp16*)x.contents;
        for (size_t i = 0; i < d.max_rows * d.D; ++i) xp[i] = (__fp16)(dr(rng) * 0.25f);
        for (size_t m = 0; m < 8; ++m) {
            for (size_t j = 0; j < d.D; ++j) xp[m * d.D + j] = (__fp16)(dr(rng) * (0.5f + 0.1f * float(m)));
            xp[m * d.D + 0] = (__fp16)(10.0f);
        }
        for (size_t e = 0; e < 8; ++e) rp[e * d.D + 0] = f32_to_bf16(50.0f);
        auto* ip = (float*)inj.contents;
        for (size_t i = 0; i < d.max_rows * d.HC; ++i) ip[i] = 0.5f + 0.1f * (i % 4);

        int failures = 0;

        // 1. Decode/Verify encode_inject M = 1..8 (All routed Q3 vs Q4 reference)
        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            memset(h_ref.contents, 0, M * d.HC * d.D * 4);
            memset(h_got.contents, 0, M * d.HC * d.D * 4);
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_got.contents, 0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode_inject(enc, mw_q4, x, y_ref, h_ref, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode_inject(enc, mw_q3, x, y_got, h_got, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f, max_h = 0.0f;
            auto* yr = (float*)y_ref.contents; auto* yg = (float*)y_got.contents;
            auto* hr = (float*)h_ref.contents; auto* hg = (float*)h_got.contents;
            for (size_t i = 0; i < M * d.D; ++i) max_y = std::max(max_y, std::fabs(yr[i] - yg[i]));
            for (size_t i = 0; i < M * d.HC * d.D; ++i) max_h = std::max(max_h, std::fabs(hr[i] - hg[i]));
            bool ok = (max_y < 0.01f && max_h < 0.01f);
            printf("[TEST] Q3 encode_inject (all)  M=%u: max_diff_y=%.6f max_diff_h=%.6f -> %s\n",
                   M, max_y, max_h, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // 2. Decode/Verify encode_inject M = 1, 4, 8 (Mixed: gate+up Q3, down Q4)
        for (uint32_t M : {1u, 4u, 8u}) {
            memset(h_ref.contents, 0, M * d.HC * d.D * 4);
            memset(h_got.contents, 0, M * d.HC * d.D * 4);
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_got.contents, 0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode_inject(enc, mw_q4, x, y_ref, h_ref, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode_inject(enc, mw_mix, x, y_got, h_got, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f, max_h = 0.0f;
            auto* yr = (float*)y_ref.contents; auto* yg = (float*)y_got.contents;
            auto* hr = (float*)h_ref.contents; auto* hg = (float*)h_got.contents;
            for (size_t i = 0; i < M * d.D; ++i) max_y = std::max(max_y, std::fabs(yr[i] - yg[i]));
            for (size_t i = 0; i < M * d.HC * d.D; ++i) max_h = std::max(max_h, std::fabs(hr[i] - hg[i]));
            bool ok = (max_y < 0.01f && max_h < 0.01f);
            printf("[TEST] Q3 encode_inject (mix)  M=%u: max_diff_y=%.6f max_diff_h=%.6f -> %s\n",
                   M, max_y, max_h, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // 3. Non-inject encode M = 1, 8, 32 (exercises tfc_q3_moe_gu1/dn1 and tfc_q3_moe_guv/dnv)
        for (uint32_t M : {1u, 8u, 32u}) {
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_got.contents, 0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m3.encode(enc, mw_q4, x, y_ref, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode(enc, mw_q3, x, y_got, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f;
            auto* yr = (float*)y_ref.contents; auto* yg = (float*)y_got.contents;
            for (size_t i = 0; i < M * d.D; ++i) max_y = std::max(max_y, std::fabs(yr[i] - yg[i]));
            bool ok = (max_y < 0.02f);
            printf("[TEST] Q3 encode (M3/gemv)     M=%u: max_diff_y=%.6f -> %s\n", M, max_y, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // 4. Prefill M = 128, 256: Metal 3.0 fallback (M1-M4) AND Metal 4.0 NAX (M5)
        auto check_prefill = [&](const char* label, q4m::Moe& moe_test, const q4m::MoeWeights& mw_test, uint32_t M) {
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_got.contents, 0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m3.encode(enc, mw_q4, x, y_ref, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_test.encode(enc, mw_test, x, y_got, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f, max_rel = 0.0f;
            size_t n_bad = 0, bad_y = 0;
            auto* yr = (float*)y_ref.contents; auto* yg = (float*)y_got.contents;
            for (size_t i = 0; i < M * d.D; ++i) {
                float df = std::fabs(yr[i] - yg[i]);
                float tol = 0.05f + 0.005f * std::fabs(yr[i]);
                float rel = df / std::max(1.0f, std::fabs(yr[i]));
                if (df > tol) n_bad++;
                if (df > max_y) { max_y = df; bad_y = i; }
                if (rel > max_rel) max_rel = rel;
            }
            bool ok = (n_bad == 0);
            printf("[TEST] %-23s M=%u: max_diff_y=%.6f max_rel=%.6f (n_bad=%zu/%zu worst ref=%.4f got=%.4f) -> %s\n",
                   label, M, max_y, max_rel, n_bad, size_t(M) * d.D, yr[bad_y], yg[bad_y], ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        };

        for (uint32_t M : {128u, 256u}) {
            check_prefill("Q3 prefill M3 fallback", moe_m3, mw_q3, M);
            check_prefill("Q3 prefill M4 NAX",      moe_m4, mw_q3, M);
            check_prefill("Q3 prefill M4 NAX mix",  moe_m4, mw_mix, M);
        }

        printf("\nTotal failures: %d\n", failures);
        return failures ? 1 : 0;
    }
}
