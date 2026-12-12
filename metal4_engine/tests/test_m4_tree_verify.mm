// Stage 6 Lever 2 parity test: 2-branch speculative tree verification (GDN + Attention)
// Verifies bit-exact / FP16-tight parity between single-pass 2-branch tree verification +
// rescue commit / KV token relocation + follow-up decode vs fresh sequential M=1 execution.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

mi::TensorView make_bf16_vec(id<MTLDevice> dev, const std::vector<float>& vals, std::vector<int64_t> shape) {
    id<MTLBuffer> buf = [dev newBufferWithLength:vals.size() * 2 options:MTLResourceStorageModeShared];
    auto* p = static_cast<uint16_t*>([buf contents]);
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
    mi::TensorView t;
    t.buffer = buf;
    t.offset = 0;
    t.dtype = mi::DType::BF16;
    t.shape = std::move(shape);
    t.nbytes = vals.size() * 2;
    return t;
}

q4m::Q4W make_q4(id<MTLDevice> dev, uint32_t out, uint32_t in, std::mt19937& rng, float scale_hi = 0.006f) {
    const size_t kw = in / 8u, kg = in / 64u;
    id<MTLBuffer> wb = [dev newBufferWithLength:size_t(out) * kw * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sb = [dev newBufferWithLength:size_t(out) * kg * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:size_t(out) * kg * 2 options:MTLResourceStorageModeShared];
    auto* wp = static_cast<uint32_t*>([wb contents]);
    auto* sp = static_cast<uint16_t*>([sb contents]);
    auto* bp = static_cast<uint16_t*>([bb contents]);
    for (size_t i = 0; i < size_t(out) * kw; ++i) wp[i] = rng();
    std::uniform_real_distribution<float> ds(0.001f, scale_hi), db(-0.02f, 0.02f);
    for (size_t i = 0; i < size_t(out) * kg; ++i) {
        const float sc = ds(rng);
        sp[i] = f32_to_bf16(sc);
        bp[i] = f32_to_bf16(-7.5f * sc + db(rng));
    }
    q4m::Q4W q;
    q.experts = 0;
    q.out = out;
    q.in = in;
    q.w.buffer = wb; q.w.offset = 0; q.w.dtype = mi::DType::U32;  q.w.shape = {out, int64_t(kw)}; q.w.nbytes = size_t(out) * kw * 4;
    q.s.buffer = sb; q.s.offset = 0; q.s.dtype = mi::DType::BF16; q.s.shape = {out, int64_t(kg)}; q.s.nbytes = size_t(out) * kg * 2;
    q.b.buffer = bb; q.b.offset = 0; q.b.dtype = mi::DType::BF16; q.b.shape = {out, int64_t(kg)}; q.b.nbytes = size_t(out) * kg * 2;
    return q;
}

q4m::TreeSpec build_2branch_tree(uint32_t M, uint32_t bp, uint32_t alt_idx) {
    q4m::TreeSpec ts{};
    ts.tree_info = (bp & 0xFu) | ((alt_idx & 0xFu) << 4u);
    uint32_t dp = 0u, mlo = 0u, mhi = 0u;
    for (uint32_t ni = 0u; ni < M; ++ni) {
        const uint32_t d_i = (ni == alt_idx) ? (bp + 1u) : ni;
        const uint32_t mask_i = (ni == alt_idx) ? (((1u << (bp + 1u)) - 1u) | (1u << ni)) : ((1u << (ni + 1u)) - 1u);
        dp |= (d_i & 0xFu) << (4u * ni);
        if (ni < 4u) mlo |= (mask_i & 0xFFu) << (8u * ni);
        else         mhi |= (mask_i & 0xFFu) << (8u * (ni - 4u));
    }
    ts.depths_pack = dp;
    ts.mask_lo = mlo;
    ts.mask_hi = mhi;
    return ts;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

}  // namespace

int main() {
    @autoreleasepool {
        mi::MetalContext ctx;
        id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
        id<MTLCommandQueue> cq = (id<MTLCommandQueue>)ctx.queue();
        std::mt19937 rng(20261211);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        q4m::BranchDims bd;
        bd.max_rows = 64;
        bd.kv_capacity = 64;
        bd.kv_bits = 16;
        bd.paged_kv = false;
        bd.qsa = false;

        // Synthetic GDN weights
        q4m::GdnWeights gw;
        gw.qkv = make_q4(dev, bd.C(), bd.D, rng);
        gw.z   = make_q4(dev, bd.Hv * bd.Dv, bd.D, rng);
        gw.a   = make_q4(dev, bd.Hv, bd.D, rng);
        gw.b   = make_q4(dev, bd.Hv, bd.D, rng);
        gw.out = make_q4(dev, bd.D, bd.Hv * bd.Dv, rng);
        {
            std::vector<float> cw(size_t(bd.C()) * bd.conv_kernel);
            for (float& v : cw) v = dist(rng);
            gw.conv_w = make_bf16_vec(dev, cw, {bd.C(), bd.conv_kernel, 1});
            std::vector<float> al(bd.Hv), db(bd.Hv), nm(bd.Dv);
            for (float& v : al) v = -1.5f + 0.5f * dist(rng);
            for (float& v : db) v = -0.2f + 0.5f * dist(rng);
            for (float& v : nm) v = 1.0f + 0.2f * dist(rng);
            gw.A_log   = make_bf16_vec(dev, al, {bd.Hv});
            gw.dt_bias = make_bf16_vec(dev, db, {bd.Hv});
            gw.norm    = make_bf16_vec(dev, nm, {bd.Dv});
        }

        // Synthetic Attention weights
        q4m::AttnWeights aw;
        aw.q = make_q4(dev, 2u * bd.Hq * bd.Dh, bd.D, rng);
        aw.k = make_q4(dev, bd.Hkv * bd.Dh, bd.D, rng);
        aw.v = make_q4(dev, bd.Hkv * bd.Dh, bd.D, rng);
        aw.o = make_q4(dev, bd.D, bd.Hq * bd.Dh, rng);
        {
            std::vector<float> qn(bd.Dh), kn(bd.Dh);
            for (float& v : qn) v = 1.0f + 0.2f * dist(rng);
            for (float& v : kn) v = 1.0f + 0.2f * dist(rng);
            aw.q_norm = make_bf16_vec(dev, qn, {bd.Dh});
            aw.k_norm = make_bf16_vec(dev, kn, {bd.Dh});
        }

        q4m::Branches br;
        br.init(dev, bd, {&gw.qkv, &gw.z, &gw.a, &gw.b, &gw.out, &aw.q, &aw.k, &aw.v, &aw.o},
                nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

        const uint32_t D = bd.D;
        // Generate 4 prefix rows + 5 tree rows [r0, r1, r2, r3, alt] + 2 follow-up rows [f0, f1] = 11 distinct tokens
        constexpr uint32_t kPrefix = 4, kTreeM = 5, kFollow = 2;
        std::vector<std::vector<__fp16>> toks(kPrefix + kTreeM + kFollow, std::vector<__fp16>(D));
        for (auto& row : toks) {
            for (uint32_t j = 0; j < D; ++j) row[j] = static_cast<__fp16>(dist(rng));
        }

        id<MTLBuffer> xb = [dev newBufferWithLength:size_t(bd.max_rows) * D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [dev newBufferWithLength:size_t(bd.max_rows) * D * 4 options:MTLResourceStorageModeShared];

        auto load_rows = [&](const std::vector<uint32_t>& ids) {
            auto* dst = static_cast<__fp16*>([xb contents]);
            for (size_t i = 0; i < ids.size(); ++i) {
                std::memcpy(dst + i * D, toks[ids[i]].data(), D * sizeof(__fp16));
            }
        };

        auto run_cb = [&](auto&& fn) {
            id<MTLCommandBuffer> cb = [cq commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "FAIL: command buffer error\n");
                std::exit(1);
            }
        };

        int failures = 0;
        const float kTol = 3e-3f;

        for (uint32_t bp : {0u, 1u}) {
            const uint32_t alt_idx = kTreeM - 1u;  // 4
            const q4m::TreeSpec ts = build_2branch_tree(kTreeM, bp, alt_idx);
            uint32_t keep_path = 0u;
            for (uint32_t p = 0u; p <= bp; ++p) keep_path |= (p & 0xFu) << (4u * p);
            keep_path |= (alt_idx & 0xFu) << (4u * (bp + 1u));
            const uint32_t keep_n = bp + 2u;

            // ---- 1. GDN parity: tree verify + rescue flush_keep_path + 2 follow-up tokens ----
            // Reference A: sequential [p0..p3, r0, r1, r2, r3]
            std::vector<float> gdn_ref_prim(size_t(alt_idx) * D);
            {
                q4m::GdnState gs = br.new_gdn_state();
                for (uint32_t i = 0; i < kPrefix; ++i) {
                    load_rows({i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                }
                for (uint32_t i = 0; i < alt_idx; ++i) {
                    load_rows({kPrefix + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                    std::memcpy(gdn_ref_prim.data() + size_t(i) * D, [yb contents], D * 4);
                }
            }
            // Reference B: sequential [p0..p3, r0..r_bp, alt, f0, f1]
            std::vector<float> gdn_ref_alt(D), gdn_ref_fu(size_t(kFollow) * D);
            {
                q4m::GdnState gs = br.new_gdn_state();
                for (uint32_t i = 0; i < kPrefix; ++i) {
                    load_rows({i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                }
                for (uint32_t i = 0; i <= bp; ++i) {
                    load_rows({kPrefix + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                }
                load_rows({kPrefix + alt_idx});
                run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                std::memcpy(gdn_ref_alt.data(), [yb contents], D * 4);
                for (uint32_t i = 0; i < kFollow; ++i) {
                    load_rows({kPrefix + kTreeM + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, 1u); });
                    std::memcpy(gdn_ref_fu.data() + size_t(i) * D, [yb contents], D * 4);
                }
            }
            // Tree run: prefix, then tree verify [r0..r3, alt], then follow-up [f0, f1] with fused flush_keep_path!
            std::vector<float> gdn_tree(size_t(kTreeM) * D), gdn_fu(size_t(kFollow) * D);
            {
                q4m::GdnState gs = br.new_gdn_state();
                q4m::GdnVerify gv = br.new_gdn_verify();
                load_rows({0, 1, 2, 3});
                run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_gdn(enc, gw, gs, xb, yb, kPrefix); });

                load_rows({kPrefix + 0, kPrefix + 1, kPrefix + 2, kPrefix + 3, kPrefix + 4});
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn(enc, gw, gs, xb, yb, kTreeM, nil, nil, &gv, 0u, nullptr, &ts, 0u);
                });
                std::memcpy(gdn_tree.data(), [yb contents], size_t(kTreeM) * D * 4);

                load_rows({kPrefix + kTreeM, kPrefix + kTreeM + 1});
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_gdn(enc, gw, gs, xb, yb, kFollow, nil, nil, nullptr, keep_n, &gv, nullptr, keep_path);
                });
                std::memcpy(gdn_fu.data(), [yb contents], size_t(kFollow) * D * 4);
            }

            const float d_gp = max_abs_diff(gdn_tree.data(), gdn_ref_prim.data(), size_t(alt_idx) * D);
            const float d_ga = max_abs_diff(gdn_tree.data() + size_t(alt_idx) * D, gdn_ref_alt.data(), D);
            const float d_gf = max_abs_diff(gdn_fu.data(), gdn_ref_fu.data(), size_t(kFollow) * D);
            const bool gdn_ok = (d_gp < kTol && d_ga < kTol && d_gf < kTol);
            if (!gdn_ok) ++failures;
            std::printf("GDN  bp=%u: prim=%.3e  alt=%.3e  followup=%.3e  %s\n", bp, d_gp, d_ga, d_gf, gdn_ok ? "PASS" : "FAIL");

            // ---- 2. Attention parity: tree verify + encode_kv_copy_token + 2 follow-up tokens ----
            std::vector<float> att_ref_prim(size_t(alt_idx) * D);
            {
                q4m::KvCache kv = br.new_kv_cache();
                uint32_t pos = 0;
                for (uint32_t i = 0; i < kPrefix; ++i) {
                    load_rows({i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                    ++pos;
                }
                for (uint32_t i = 0; i < alt_idx; ++i) {
                    load_rows({kPrefix + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                    std::memcpy(att_ref_prim.data() + size_t(i) * D, [yb contents], D * 4);
                    ++pos;
                }
            }
            std::vector<float> att_ref_alt(D), att_ref_fu(size_t(kFollow) * D);
            {
                q4m::KvCache kv = br.new_kv_cache();
                uint32_t pos = 0;
                for (uint32_t i = 0; i < kPrefix; ++i) {
                    load_rows({i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                    ++pos;
                }
                for (uint32_t i = 0; i <= bp; ++i) {
                    load_rows({kPrefix + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                    ++pos;
                }
                load_rows({kPrefix + alt_idx});
                run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                std::memcpy(att_ref_alt.data(), [yb contents], D * 4);
                ++pos;
                for (uint32_t i = 0; i < kFollow; ++i) {
                    load_rows({kPrefix + kTreeM + i});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, 1u, pos); });
                    std::memcpy(att_ref_fu.data() + size_t(i) * D, [yb contents], D * 4);
                    ++pos;
                }
            }
            std::vector<float> att_tree(size_t(kTreeM) * D), att_fu(size_t(kFollow) * D);
            {
                q4m::KvCache kv = br.new_kv_cache();
                load_rows({0, 1, 2, 3});
                run_cb([&](id<MTLComputeCommandEncoder> enc) { br.encode_attn(enc, aw, kv, xb, yb, kPrefix, 0u); });

                load_rows({kPrefix + 0, kPrefix + 1, kPrefix + 2, kPrefix + 3, kPrefix + 4});
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_attn(enc, aw, kv, xb, yb, kTreeM, kPrefix, nil, nil, nil, &ts);
                });
                std::memcpy(att_tree.data(), [yb contents], size_t(kTreeM) * D * 4);

                // Relocate rescue KV row alt_idx -> bp + 1 and run follow-up tokens
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_kv_copy_token(enc, aw, kv, nil, kPrefix + alt_idx, kPrefix + bp + 1u);
                });
                load_rows({kPrefix + kTreeM, kPrefix + kTreeM + 1});
                run_cb([&](id<MTLComputeCommandEncoder> enc) {
                    br.encode_attn(enc, aw, kv, xb, yb, kFollow, kPrefix + keep_n);
                });
                std::memcpy(att_fu.data(), [yb contents], size_t(kFollow) * D * 4);
            }

            const float d_ap = max_abs_diff(att_tree.data(), att_ref_prim.data(), size_t(alt_idx) * D);
            const float d_aa = max_abs_diff(att_tree.data() + size_t(alt_idx) * D, att_ref_alt.data(), D);
            const float d_af = max_abs_diff(att_fu.data(), att_ref_fu.data(), size_t(kFollow) * D);
            const bool att_ok = (d_ap < kTol && d_aa < kTol && d_af < kTol);
            if (!att_ok) ++failures;
            std::printf("ATTN bp=%u: prim=%.3e  alt=%.3e  followup=%.3e  %s\n", bp, d_ap, d_aa, d_af, att_ok ? "PASS" : "FAIL");
        }

        // ---- 3. Paged KV8 Attention parity: tree verify + encode_kv_copy_token_paged + follow-up ----
        {
            q4m::BranchDims bdp = bd;
            bdp.paged_kv = true;
            bdp.kv_bits = 8;
            q4m::Branches brp;
            brp.init(dev, bdp, {&aw.q, &aw.k, &aw.v, &aw.o}, nullptr, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs(), &ctx);

            auto make_paged_kv = [&]() -> std::pair<q4m::KvCache, id<MTLBuffer>> {
                q4m::KvCache kc = brp.new_kv_cache();
                const size_t num_pages = 4;
                const size_t kv_sz = num_pages * 32u * bdp.Hkv * bdp.Dh;  // 8-bit: 1 byte per elem
                const size_t sb_sz = num_pages * 32u * bdp.Hkv * (bdp.Dh / 64u) * 2u * sizeof(uint16_t);
                kc.k_slabs[0]  = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
                kc.v_slabs[0]  = [dev newBufferWithLength:kv_sz options:MTLResourceStorageModeShared];
                kc.ks_slabs[0] = [dev newBufferWithLength:sb_sz options:MTLResourceStorageModeShared];
                kc.vs_slabs[0] = [dev newBufferWithLength:sb_sz options:MTLResourceStorageModeShared];
                kc.slab_table.k_slab[0]  = [(id<MTLBuffer>)kc.k_slabs[0] gpuAddress];
                kc.slab_table.v_slab[0]  = [(id<MTLBuffer>)kc.v_slabs[0] gpuAddress];
                kc.slab_table.ks_slab[0] = [(id<MTLBuffer>)kc.ks_slabs[0] gpuAddress];
                kc.slab_table.vs_slab[0] = [(id<MTLBuffer>)kc.vs_slabs[0] gpuAddress];
                std::memcpy([(id<MTLBuffer>)kc.buf_slab_table contents], &kc.slab_table, sizeof(q4m::Q4KvSlabTableHost));
                id<MTLBuffer> pt = [dev newBufferWithLength:num_pages * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                auto* ptp = static_cast<uint32_t*>([pt contents]);
                for (uint32_t i = 0; i < num_pages; ++i) ptp[i] = i;  // slab 0, slot i
                return {kc, pt};
            };

            auto use_slabs = [&](id<MTLComputeCommandEncoder> enc, const q4m::KvCache& kc) {
                id<MTLResource> res[4] = {(id<MTLResource>)kc.k_slabs[0], (id<MTLResource>)kc.v_slabs[0],
                                          (id<MTLResource>)kc.ks_slabs[0], (id<MTLResource>)kc.vs_slabs[0]};
                [enc useResources:res count:4 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            };

            for (uint32_t bp : {0u, 1u}) {
                const uint32_t alt_idx = kTreeM - 1u;
                const q4m::TreeSpec ts = build_2branch_tree(kTreeM, bp, alt_idx);
                const uint32_t keep_n = bp + 2u;

                std::vector<float> ref_alt(D), ref_fu(size_t(kFollow) * D);
                {
                    auto [kv, pt] = make_paged_kv();
                    uint32_t pos = 0;
                    for (uint32_t i = 0; i < kPrefix; ++i) {
                        load_rows({i});
                        run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, 1u, pos, nil, nil, pt); });
                        ++pos;
                    }
                    for (uint32_t i = 0; i <= bp; ++i) {
                        load_rows({kPrefix + i});
                        run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, 1u, pos, nil, nil, pt); });
                        ++pos;
                    }
                    load_rows({kPrefix + alt_idx});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, 1u, pos, nil, nil, pt); });
                    std::memcpy(ref_alt.data(), [yb contents], D * 4);
                    ++pos;
                    for (uint32_t i = 0; i < kFollow; ++i) {
                        load_rows({kPrefix + kTreeM + i});
                        run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, 1u, pos, nil, nil, pt); });
                        std::memcpy(ref_fu.data() + size_t(i) * D, [yb contents], D * 4);
                        ++pos;
                    }
                }
                std::vector<float> got_tree(size_t(kTreeM) * D), got_fu(size_t(kFollow) * D);
                {
                    auto [kv, pt] = make_paged_kv();
                    load_rows({0, 1, 2, 3});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, kPrefix, 0u, nil, nil, pt); });
                    load_rows({kPrefix + 0, kPrefix + 1, kPrefix + 2, kPrefix + 3, kPrefix + 4});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, kTreeM, kPrefix, nil, nil, pt, &ts); });
                    std::memcpy(got_tree.data(), [yb contents], size_t(kTreeM) * D * 4);
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_kv_copy_token(enc, aw, kv, pt, kPrefix + alt_idx, kPrefix + bp + 1u); });
                    load_rows({kPrefix + kTreeM, kPrefix + kTreeM + 1});
                    run_cb([&](id<MTLComputeCommandEncoder> enc) { use_slabs(enc, kv); brp.encode_attn(enc, aw, kv, xb, yb, kFollow, kPrefix + keep_n, nil, nil, pt); });
                    std::memcpy(got_fu.data(), [yb contents], size_t(kFollow) * D * 4);
                }
                const float d_pa = max_abs_diff(got_tree.data() + size_t(alt_idx) * D, ref_alt.data(), D);
                const float d_pf = max_abs_diff(got_fu.data(), ref_fu.data(), size_t(kFollow) * D);
                const bool pok = (d_pa < kTol && d_pf < kTol);
                if (!pok) ++failures;
                std::printf("KV8P bp=%u: alt=%.3e  followup=%.3e  %s\n", bp, d_pa, d_pf, pok ? "PASS" : "FAIL");
            }
        }

        if (failures > 0) {
            std::fprintf(stderr, "test_m4_tree_verify: %d FAILURES\n", failures);
            return 1;
        }
        std::printf("test_m4_tree_verify: ALL PASSED\n");
        return 0;
    }
}
