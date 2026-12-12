# Third-Party Notices & Attribution

This repository incorporates and builds upon the following open-source software:

## mometal (MIT License)
- **Author**: Rijad Tinjak (`starmo.ai` / `tinjakr/mometal`)
- **License**: MIT License (full text preserved in `metal4_engine/LICENSE`)
- **Scope**: The base C++20 / Objective-C++ / Metal runtime, safetensors loader, Radix KV cache, DFlash 2 drafter, and HTTP server in `metal4_engine/` are adapted from `mometal`.
- **Original Additions in This Repo (`metal4_engine/` & `scripts/`)**:
  - Double-buffered `BK=32` Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) prefill kernels for MoE (`m4_moe.metal`, `m4_moe_q3.metal`), HyperConnections (`m4_hc.metal`), and dense Q4 projections (`m4_matmul.metal`), with automatic Metal 3.0 fallback on M1–M4.
  - 128-bit `uint4` aligned decode fast paths (`FC_ALIGNED16`), Group-64 `R=4` LM head argmax (`tfc_lin_gemv1_argmax_g64_r4`), IMP-cached `mi::ComputePass`, 2-CB decode with early CB #0 flush, `MTLDispatchTypeSerial` DFlash2 draft CB, adaptive 65K draft vocab, and streak-adaptive `DynHorizon`.
  - Fast lo16/hi16 3-bit affine (`gs=64`) routed MoE kernels (`mometal_q3.h`, high-occupancy zero-TG-memory `tfc_moe_q3.metal`, Metal 4.0 NAX `m4_moe_q3.metal`), per-projection auto-detection (`qwen4_parts.hpp`), BF16-aware MSE+OLS converter (`scripts/quantize_mixed_moe.py`), and 32-case GPU parity suites (`test_m4_moe_parity.mm`, `test_m4_moe_q3_parity.mm`).

## Additional Ecosystem Dependencies (External / Optional)
- **MLX / `mlx-lm`** (Apple, MIT License) — optional `--engine mlx` backend and Stage 3 custom fused Metal kernels (`kernels/metal4_ops.py`).
- **`llama.cpp`** (Georgi Gerganov & contributors, MIT License) — optional `--engine llamacpp` backend.
- **Qwen4-35B-A3B & RadixArk DFlash2 checkpoints** — downloaded separately by the user; no model weights are distributed in this repository.
