# Attribution & Stage 4B Metal 4 / Apple10 NAX Architecture Notice

This directory (`metal4_engine/`) builds `qwen4-metal4`, a hardware-agnostic Apple Silicon C++20/ObjC++/Metal 4 inference engine for Qwen4-35B-A3B.

## Upstream Foundation (MIT License)
The base C++20/ObjC++/Metal runtime, safetensors loader, Radix KV cache, DFlash 2 drafter, and HTTP server are derived from `mometal` (Copyright (c) 2026 Rijad Tinjak / starmo.ai), used under the MIT License (see `LICENSE`).

## Stage 4B Original Apple M5+ Metal 4 / NAX Optimizations
Built specifically after profiling `mometal` and `oMLX` on Apple M5 Max (`MTLGPUFamilyApple10`, 40 GPU cores, 614 GB/s):

1. **Metal 4.0 NAX MoE Prefill (`shaders/m4_moe.metal` -> `m4_moe_m40.metallib`)**
   - Replaces Metal 3.0 `simdgroup_float8x8` in 64-row and 32-row MoE `gate+up+SwiGLU` and `down` prefill kernels (`m4_moe_gut64_nax`, `m4_moe_dnt64_nax`, `m4_moe_gut32_nax`, `m4_moe_dnt32_nax`) with Apple M5+ Neural Accelerator (`mpp::tensor_ops::matmul2d`) tiles.
   - Auto-gated to `MTLGPUFamilyApple10` + `MTLLanguageVersion4_0` (M5+); automatic fallback to Metal 3.0 on M1–M4 Macs.

2. **Metal 4.0 NAX HyperConnections Prefill (`shaders/m4_hc.metal` -> `m4_hc_m40.metallib`)**
   - Replaces Metal 3.0 `simdgroup_float8x8` in `tfc_hc_down_t` and `tfc_hc_up_t` with `mpp::tensor_ops::matmul2d` (`m4_hc_down_t_nax`, `m4_hc_up_t_nax`).

3. **Register-Direct `simdgroup_half8x8` MMA Expert-Grouped Deduplicated Verify MoE (`shaders/m4_moe_verify.metal`)**
   - Replaces naive per-(token, slot) MoE dispatch during DFlash 2 verification (`M = 2..8`) with:
     - `m4_moe_topk_group_m8`: single-threadgroup (256 threads) fused top-K + atomic-free deterministic ascending unique-expert grouping.
     - `m4_moe_gu_dedup_m8`: reads `W_G[e]` and `W_U[e]` ONCE per unique expert across all colliding tokens (`cnt >= 2` via zero-spill register-direct `simdgroup_half8x8` MMA; `cnt == 1` via aligned-16 GEMV).
     - `m4_moe_dn_dedup_m8`: reads `W_SD` ONCE across all `M` tokens and each unique routed `W_D[e]` ONCE across all tokens routed to `e`, with full FP32 routing weights and fused HC inject.
   - Eliminates ~40–50% of MoE DRAM reads during DFlash 2 speculative verification and recalibrates `DynHorizon` cost scaling (`scale_lut`).

4. **Aligned 128-bit `uint4` Fast-Path Decode Loads + Apple10 Prefill Policy**
   - Enables native 128-bit `uint4` loads (`FC_ALIGNED16`) on aligned decode weight pointers in `tfc_q4dec.metal` and `tfc_moe.metal`.
   - Auto-prefers Metal 4.0 NAX GPU prefill over legacy CoreML FP16 ANE prefill on Apple10 (M5+), while keeping ANE auto-enabled on M1–M4 where ANE wins.
