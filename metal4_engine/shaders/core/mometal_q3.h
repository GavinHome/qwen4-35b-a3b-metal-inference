// Fast lo16/hi16 3-bit affine (gs=64) unpack, dot-product, and NAX dequant helpers.
// Packing for 32 weights q[0..31] (each 0..7) into 3 x uint32 (w0, w1, w2):
//   w0: lo16 = q[0,2,4,6,8] @ 0,3,6,9,12 | bit15 = q[30]&1
//       hi16 = q[1,3,5,7,9] @ 16,19,22,25,28 | bit31 = (q[30]>>1)&1
//   w1: lo16 = q[10,12,14,16,18] @ 0..12 | bit15 = (q[30]>>2)&1
//       hi16 = q[11,13,15,17,19] @ 16..28 | bit31 = q[31]&1
//   w2: lo16 = q[20,22,24,26,28] @ 0..12 | bit15 = (q[31]>>1)&1
//       hi16 = q[21,23,25,27,29] @ 16..28 | bit31 = (q[31]>>2)&1
// Group of 64 weights = 6 x uint32 (24 bytes, vs 32 bytes for Q4 -> -25% weight DRAM).
#ifndef MOMETAL_Q3_H
#define MOMETAL_Q3_H

#include <metal_stdlib>
using namespace metal;

struct Q3Word3 {
    uint w0, w1, w2;
};

// All Q3 U32 weight tensors have 4-byte aligned offsets and 12-byte strides (multiples of 4).
// Using 32-bit aligned loads avoids Metal emitting byte-wise loads for packed_uint3.
inline Q3Word3 q3_ld12(const device uchar* p) {
    const device uint* up = (const device uint*)p;
    return Q3Word3{up[0], up[1], up[2]};
}

// Dot product of 32 packed 3-bit weights (0..7) against half4 xv[8] (32 halfs).
// Returns sum_{i=0..31} (1024 + q_i) * x_i; caller folds -1024*sc into bi_adj = bi - 1024*sc.
// Uses 4 independent float2 accumulators to eliminate serial FMA latency chains.
inline float q3_dot32_biased_f16(Q3Word3 w, const thread half4* xv) {
    float2 s0 = float2(0.0f);
    float2 s1 = float2(0.0f);
    float2 s2 = float2(0.0f);
    float2 s3 = float2(0.0f);
    // w0 -> q[0..9]
    s0 = fma(float2(as_type<half2>(((w.w0 >>  0u) & 0x00070007u) | 0x64006400u)), float2(xv[0].xy), s0);
    s1 = fma(float2(as_type<half2>(((w.w0 >>  3u) & 0x00070007u) | 0x64006400u)), float2(xv[0].zw), s1);
    s2 = fma(float2(as_type<half2>(((w.w0 >>  6u) & 0x00070007u) | 0x64006400u)), float2(xv[1].xy), s2);
    s3 = fma(float2(as_type<half2>(((w.w0 >>  9u) & 0x00070007u) | 0x64006400u)), float2(xv[1].zw), s3);
    s0 = fma(float2(as_type<half2>(((w.w0 >> 12u) & 0x00070007u) | 0x64006400u)), float2(xv[2].xy), s0);
    // w1 -> q[10..19]
    s1 = fma(float2(as_type<half2>(((w.w1 >>  0u) & 0x00070007u) | 0x64006400u)), float2(xv[2].zw), s1);
    s2 = fma(float2(as_type<half2>(((w.w1 >>  3u) & 0x00070007u) | 0x64006400u)), float2(xv[3].xy), s2);
    s3 = fma(float2(as_type<half2>(((w.w1 >>  6u) & 0x00070007u) | 0x64006400u)), float2(xv[3].zw), s3);
    s0 = fma(float2(as_type<half2>(((w.w1 >>  9u) & 0x00070007u) | 0x64006400u)), float2(xv[4].xy), s0);
    s1 = fma(float2(as_type<half2>(((w.w1 >> 12u) & 0x00070007u) | 0x64006400u)), float2(xv[4].zw), s1);
    // w2 -> q[20..29]
    s2 = fma(float2(as_type<half2>(((w.w2 >>  0u) & 0x00070007u) | 0x64006400u)), float2(xv[5].xy), s2);
    s3 = fma(float2(as_type<half2>(((w.w2 >>  3u) & 0x00070007u) | 0x64006400u)), float2(xv[5].zw), s3);
    s0 = fma(float2(as_type<half2>(((w.w2 >>  6u) & 0x00070007u) | 0x64006400u)), float2(xv[6].xy), s0);
    s1 = fma(float2(as_type<half2>(((w.w2 >>  9u) & 0x00070007u) | 0x64006400u)), float2(xv[6].zw), s1);
    s2 = fma(float2(as_type<half2>(((w.w2 >> 12u) & 0x00070007u) | 0x64006400u)), float2(xv[7].xy), s2);
    // q[30], q[31] from top bits of w0, w1, w2
    const uint q30 = ((w.w0 >> 15u) & 1u) | (((w.w0 >> 31u) & 1u) << 1u) | (((w.w1 >> 15u) & 1u) << 2u);
    const uint q31 = ((w.w1 >> 31u) & 1u) | (((w.w2 >> 15u) & 1u) << 1u) | (((w.w2 >> 31u) & 1u) << 2u);
    s3 = fma(float2(as_type<half2>((q30 | (q31 << 16u)) | 0x64006400u)), float2(xv[7].zw), s3);
    const float2 sum = (s0 + s1) + (s2 + s3);
    return sum.x + sum.y;
}

// Dequantizes 32 packed 3-bit weights into threadgroup half2[16] (= 32 contiguous halfs).
// Caller passes sc_h = half2(sc) and bi_h = half2(bi).
inline void q3_dequant32_tg(Q3Word3 w, half2 sc_h, half2 bi_h, threadgroup half2* dst) {
    dst[ 0] = fma(as_type<half2>(((w.w0 >>  0u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 1] = fma(as_type<half2>(((w.w0 >>  3u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 2] = fma(as_type<half2>(((w.w0 >>  6u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 3] = fma(as_type<half2>(((w.w0 >>  9u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 4] = fma(as_type<half2>(((w.w0 >> 12u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);

    dst[ 5] = fma(as_type<half2>(((w.w1 >>  0u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 6] = fma(as_type<half2>(((w.w1 >>  3u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 7] = fma(as_type<half2>(((w.w1 >>  6u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 8] = fma(as_type<half2>(((w.w1 >>  9u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[ 9] = fma(as_type<half2>(((w.w1 >> 12u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);

    dst[10] = fma(as_type<half2>(((w.w2 >>  0u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[11] = fma(as_type<half2>(((w.w2 >>  3u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[12] = fma(as_type<half2>(((w.w2 >>  6u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[13] = fma(as_type<half2>(((w.w2 >>  9u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
    dst[14] = fma(as_type<half2>(((w.w2 >> 12u) & 0x00070007u) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);

    const uint q30 = ((w.w0 >> 15u) & 1u) | (((w.w0 >> 31u) & 1u) << 1u) | (((w.w1 >> 15u) & 1u) << 2u);
    const uint q31 = ((w.w1 >> 31u) & 1u) | (((w.w2 >> 15u) & 1u) << 1u) | (((w.w2 >> 31u) & 1u) << 2u);
    dst[15] = fma(as_type<half2>((q30 | (q31 << 16u)) | 0x64006400u) - half2(1024.0h), sc_h, bi_h);
}

#endif // MOMETAL_Q3_H
