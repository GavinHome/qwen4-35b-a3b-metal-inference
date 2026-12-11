#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_ctx.hpp"
#include "qwen4_parts.hpp"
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

static q4m::Q4W make_q4(id<MTLDevice> dev, uint32_t E, uint32_t out, uint32_t in, std::mt19937& rng, size_t byte_offset = 0) {
    const size_t rows = size_t(E ? E : 1u) * out;
    const size_t kw = in / 8u, kg = in / 64u;
    id<MTLBuffer> wb = [dev newBufferWithLength:rows * kw * 4 + byte_offset options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [dev newBufferWithLength:rows * kg * 2 + byte_offset options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:rows * kg * 2 + byte_offset options:MTLResourceStorageModeShared];
    auto* wp = (uint32_t*)((uint8_t*)wb.contents + byte_offset);
    auto* sp = (uint16_t*)((uint8_t*)sb.contents + byte_offset);
    auto* bp = (uint16_t*)((uint8_t*)bb.contents + byte_offset);
    for (size_t i = 0; i < rows * kw; ++i) wp[i] = rng();
    std::uniform_real_distribution<float> ds(0.002f, 0.01f), db(-0.08f, 0.08f);
    for (size_t i = 0; i < rows * kg; ++i) {
        const float sc = ds(rng);
        sp[i] = f32_to_bf16(sc);
        bp[i] = f32_to_bf16(-7.5f * sc + db(rng));
    }
    q4m::Q4W q;
    q.experts = E; q.out = out; q.in = in;
    q.w.buffer = wb; q.w.offset = byte_offset; q.w.dtype = mi::DType::U32; q.w.nbytes = rows * kw * 4;
    q.s.buffer = sb; q.s.offset = byte_offset; q.s.dtype = mi::DType::BF16; q.s.nbytes = rows * kg * 2;
    q.b.buffer = bb; q.b.offset = byte_offset; q.b.dtype = mi::DType::BF16; q.b.nbytes = rows * kg * 2;
    if (E) {
        q.w.shape = {E, out, (int64_t)kw}; q.s.shape = {E, out, (int64_t)kg}; q.b.shape = {E, out, (int64_t)kg};
    } else {
        q.w.shape = {out, (int64_t)kw}; q.s.shape = {out, (int64_t)kg}; q.b.shape = {out, (int64_t)kg};
    }
    return q;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> cq = [dev newCommandQueue];
        std::mt19937 rng(12345);

        q4m::Dims d;
        d.D = 2048; d.HC = 4; d.R = 256; d.E = 256; d.K = 8; d.I = 512; d.SI = 512; d.max_rows = 256;

        // Allocate synthetic MoE weights (test both aligned and unaligned offsets!)
        q4m::MoeWeights mw;
        id<MTLBuffer> rb = [dev newBufferWithLength:d.E * d.D * 2 options:MTLResourceStorageModeShared];
        std::uniform_real_distribution<float> dr(-0.5f, 0.5f);
        auto* rp = (uint16_t*)rb.contents;
        for (size_t i = 0; i < d.E * d.D; ++i) rp[i] = f32_to_bf16(dr(rng));
        mw.router.buffer = rb; mw.router.offset = 0; mw.router.dtype = mi::DType::BF16;
        mw.router.shape = {d.E, d.D}; mw.router.nbytes = d.E * d.D * 2;
        mw.gate = make_q4(dev, d.E, d.I, d.D, rng, 0);
        mw.up   = make_q4(dev, d.E, d.I, d.D, rng, 0);
        mw.down = make_q4(dev, d.E, d.D, d.I, rng, 0);
        mw.sh_gate   = make_q4(dev, 0, d.SI, d.D, rng, 0);
        mw.sh_up     = make_q4(dev, 0, d.SI, d.D, rng, 4);
        mw.sh_down   = make_q4(dev, 0, d.D, d.SI, rng, 0);
        mw.sh_router = make_q4(dev, 0, 1, d.D, rng, 0);

        // Build reference Moe (M3 + dedup OFF) and Stage 4B Moe (M4 NAX + dedup ON)
        setenv("MOMETAL_DISABLE_METAL4", "1", 1);
        setenv("QWEN4_M4_DISABLE_DEDUP", "1", 1);
        q4m::Moe moe_ref; moe_ref.init(dev, d);

        unsetenv("MOMETAL_DISABLE_METAL4");
        unsetenv("QWEN4_M4_DISABLE_DEDUP");
        q4m::Moe moe_m4; moe_m4.init(dev, d);

        id<MTLBuffer> x = [dev newBufferWithLength:d.max_rows * d.D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_ref = [dev newBufferWithLength:d.max_rows * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_m4  = [dev newBufferWithLength:d.max_rows * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_ref = [dev newBufferWithLength:d.max_rows * d.HC * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_m4  = [dev newBufferWithLength:d.max_rows * d.HC * d.D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> inj   = [dev newBufferWithLength:d.max_rows * d.HC * 4 options:MTLResourceStorageModeShared];
        auto* xp = (__fp16*)x.contents;
        for (size_t i = 0; i < d.max_rows * d.D; ++i) xp[i] = (__fp16)(dr(rng) * 0.25f);
        // Give tokens 0..7 completely different values (incl. large magnitudes), and bias router so experts 0..7 win for all 8 tokens!
        for (size_t m = 0; m < 8; ++m) {
            for (size_t j = 0; j < d.D; ++j) {
                xp[m * d.D + j] = (__fp16)(dr(rng) * (1.0f + float(m)));
            }
            xp[m * d.D + 0] = (__fp16)(10.0f);
        }
        for (size_t e = 0; e < 8; ++e) rp[e * d.D + 0] = f32_to_bf16(50.0f);
        auto* ip = (float*)inj.contents;
        for (size_t i = 0; i < d.max_rows * d.HC; ++i) ip[i] = 0.5f + 0.1f * (i % 4);

        int failures = 0;
        // Test 1: Decode / Verify M = 1..8 (encode_inject)
        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            memset(h_ref.contents, 0, M * d.HC * d.D * 4);
            memset(h_m4.contents,  0, M * d.HC * d.D * 4);
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_m4.contents,  0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_ref.encode_inject(enc, mw, x, y_ref, h_ref, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode_inject(enc, mw, x, y_m4, h_m4, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f, max_h = 0.0f;
            size_t bad_y = 0;
            auto* yr = (float*)y_ref.contents; auto* ym = (float*)y_m4.contents;
            auto* hr = (float*)h_ref.contents; auto* hm = (float*)h_m4.contents;
            for (size_t i = 0; i < M * d.D; ++i) {
                float df = std::fabs(yr[i] - ym[i]);
                if (df > max_y) { max_y = df; bad_y = i; }
            }
            for (size_t i = 0; i < M * d.HC * d.D; ++i) max_h = std::max(max_h, std::fabs(hr[i] - hm[i]));
            bool ok = (max_y < 0.05f && max_h < 0.05f);
            printf("[TEST] MoE encode_inject M=%u: max_diff_y=%.6f (at m=%zu d=%zu ref=%.4f m4=%.4f) max_diff_h=%.6f -> %s\n",
                   M, max_y, bad_y / d.D, bad_y % d.D, yr[bad_y], ym[bad_y], max_h, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // Test 2: Prefill M = 128, 256 (Metal 4.0 NAX vs Metal 3.0)
        for (uint32_t M : {128u, 256u}) {
            memset(y_ref.contents, 0, M * d.D * 4);
            memset(y_m4.contents,  0, M * d.D * 4);
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_ref.encode(enc, mw, x, y_ref, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                moe_m4.encode(enc, mw, x, y_m4, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_y = 0.0f, max_rel = 0.0f;
            size_t bad_y = 0, n_bad = 0;
            auto* yr = (float*)y_ref.contents; auto* ym = (float*)y_m4.contents;
            for (size_t i = 0; i < M * d.D; ++i) {
                float df = std::fabs(yr[i] - ym[i]);
                float tol = 0.07f + 0.005f * std::fabs(yr[i]);
                float rel = df / std::max(1.0f, std::fabs(yr[i]));
                if (df > tol) n_bad++;
                if (df > max_y) { max_y = df; bad_y = i; }
                if (rel > max_rel) max_rel = rel;
            }
            bool ok = (n_bad == 0);
            printf("[TEST] MoE NAX prefill  M=%u: max_diff_y=%.6f max_rel=%.6f (n_bad=%zu/%zu worst m=%zu d=%zu ref=%.4f m4=%.4f) -> %s\n",
                   M, max_y, max_rel, n_bad, size_t(M) * d.D, bad_y / d.D, bad_y % d.D, yr[bad_y], ym[bad_y], ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        // Test 3: HyperConn Metal 4.0 NAX Prefill M = 128, 256
        q4m::HcWeights hw;
        id<MTLBuffer> nb = [dev newBufferWithLength:d.HC * d.D * 2 options:MTLResourceStorageModeShared];
        auto* np = (uint16_t*)nb.contents;
        for (size_t i = 0; i < d.HC * d.D; ++i) np[i] = f32_to_bf16(1.0f + 0.1f * dr(rng));
        hw.norm.buffer = nb; hw.norm.offset = 0; hw.norm.dtype = mi::DType::BF16;
        hw.norm.shape = {d.HC * d.D}; hw.norm.nbytes = d.HC * d.D * 2;
        hw.down = make_q4(dev, 0, d.R + d.HC, d.HC * d.D, rng);
        hw.up   = make_q4(dev, 0, d.HC * d.D, d.R, rng);

        setenv("MOMETAL_DISABLE_METAL4", "1", 1);
        q4m::HyperConn hc_ref; hc_ref.init(dev, d);
        unsetenv("MOMETAL_DISABLE_METAL4");
        q4m::HyperConn hc_m4; hc_m4.init(dev, d);

        id<MTLBuffer> xr_out = [dev newBufferWithLength:d.max_rows * d.D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> xm_out = [dev newBufferWithLength:d.max_rows * d.D * 2 options:MTLResourceStorageModeShared];
        auto* hp = (float*)h_ref.contents;
        for (size_t i = 0; i < d.max_rows * d.HC * d.D; ++i) hp[i] = dr(rng);
        for (uint32_t M : {128u, 256u}) {
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                hc_ref.encode_mix(enc, hw, h_ref, xr_out, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            {
                id<MTLCommandBuffer> cb = [cq commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                hc_m4.encode_mix(enc, hw, h_ref, xm_out, inj, M);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            float max_x = 0.0f;
            auto* a = (__fp16*)xr_out.contents; auto* b = (__fp16*)xm_out.contents;
            for (size_t i = 0; i < M * d.D; ++i) max_x = std::max(max_x, std::fabs(float(a[i]) - float(b[i])));
            bool ok = (max_x < 0.02f);
            printf("[TEST] HC  NAX prefill  M=%u: max_diff_x=%.6f -> %s\n", M, max_x, ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }

        printf("\nTotal failures: %d\n", failures);
        return failures ? 1 : 0;
    }
}
