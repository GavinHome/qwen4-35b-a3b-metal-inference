# Qwen4-35B-A3B Metal 4 Inference — Stage 0 → Stage 3 Benchmark & Quality Comparison

Comprehensive empirical benchmark, profiling, and deterministic 16-task quality evaluation of **`Qwen4-35B-A3B`** on Apple Silicon (**Apple M5 Max, 40-core Metal 4 GPU, 18 CPU cores [6 Super + 12 Performance], 128 GB unified RAM, 614 GB/s memory bus, macOS 26.4**).

All primary results below were measured on a **0%-idle GPU** (`Lattice.app` closed) using identical OpenAI HTTP harnesses (`scripts/benchmark.py` + `scripts/eval_quality.py` v2 16-task suite: 5 executed Python/SQL coding tasks, 5 math/logic CoT tasks with thinking enabled, 2 strict JSON/constraint tasks, 8K single-needle + 24K triple-needle retrieval, and 2 technical/debugging tasks).

---

## Stage 0 → Stage 3 Progression Matrix (Idle Apple M5 Max 128 GB)

| Stage & Config | Engine & Quant | Peak Decode (Code/Think) | Median Decode (No-Think Prose) | Warm TTFT | Prefill 4K | Prefill 12K | 4x Conc Agg | Peak Spec Accept | RSS | Quality Gate (v2) | Est. Bus Util (of 614 GB/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **BEFORE Baseline** (`baseline_q8_idle`) | `llama.cpp 1.1.1` `UD-Q8_K_XL` defaults | 45.78 tok/s | 45.78 tok/s | 285.7 ms | 954.5 tok/s | 1,152.6 tok/s | 105.92 tok/s | off | 43.29 GB | **15/16** | ~28% |
| **Stage 0 Q8+MTP** (`q8_cpu_mtp_d3_idle`) | `llama.cpp` `UD-Q8_K_XL` + CPU PLE + MTP `d=3` | 91.13 tok/s | 77.85 tok/s | 220.5 ms | 774.1 tok/s | 915.3 tok/s | 104.34 tok/s | 64.0% | 61.74 GB | **15/16** | ~48% |
| **Stage 0 Q4 Plain** (`q4_no_mtp_idle`) | `llama.cpp` `UD-Q4_K_XL` + CPU PLE + Q8 KV | 88.07 tok/s* | **81.72 tok/s** | 155.0 ms | 812.2 tok/s | 952.9 tok/s | 132.36 tok/s | off | 37.15 GB | **16/16** | ~32% |
| **Stage 1 IQ3 Plain** (`s1_iq3_no_spec`) | `llama.cpp` `SC117 GSQ-RCO IQ3_XXS` + `f16` KV | 62.86 tok/s | 62.86 tok/s | 307.6 ms | 956.2 tok/s | 1,093.8 tok/s | **136.66 tok/s** | off | 39.40 GB | **16/16** | ~20% |
| **Stage 1 Q4 + DFlash2** (`s1_q4_dflash2_n4`) | `llama.cpp` `UD-Q4_K_XL` + `DFlash2 Q8_0` (`n=4`) | 109.77 tok/s | 46.94 tok/s | 264.6 ms | 848.4 tok/s | 920.7 tok/s | 61.02 tok/s | 79.5% | 40.04 GB | **15/16** | ~40% |
| **Stage 1 IQ3 + DFlash2** (`s1_iq3_dflash2_n4`) | `llama.cpp` `GSQ-RCO IQ3_XXS` + `DFlash2 Q8_0` (`n=4`) | 123.05 tok/s | 52.65 tok/s | 201.4 ms | 982.3 tok/s | 1,050.0 tok/s | 70.80 tok/s | 79.5% | 40.47 GB | **16/16** | ~39% |
| **Stage 2 Stock MLX** (`s2_mlx_mxfp4_plain`) | `mlx 0.32.5` `Uncensored-MLX-MXFP4` (stock) | 67.27 tok/s | 64.36 tok/s | 67.0 ms | 1,460.9 tok/s | 1,993.8 tok/s | 64.31 tok/s | off | **25.54 GB** | **15/16** | ~24% |
| **Stage 2 MLX + DFlash2** (`s2_mlx_mxfp4_dflash2_n4`) | `mlx` `MXFP4` + native `RadixArk DFlash2 Q8` (`n=4`) | 111.61 tok/s | 49.87 tok/s | 71.9 ms | 1,848.8 tok/s | 1,761.5 tok/s | 55.07 tok/s | **84.1%** | 26.28 GB | **16/16** | ~40% |
| **Stage 3 Fused Metal 4 Plain** (`s3_mlx_mxfp4_fused_plain`) | `mlx` `MXFP4` + **8 Fused Metal 4 Kernels + Weight Fusion** | 80.44 tok/s† | 69.49 tok/s | 72.2 ms | 1,529.1 tok/s | 1,903.9 tok/s | 68.24 tok/s | off | **25.54 GB** | **15/16** | ~29% |
| **Stage 3 Fused + DFlash2 `n=4`** (`s3_mlx_mxfp4_fused_dflash2_n4`) | `mlx` `MXFP4` + **Fused Metal 4 + Batched DFlash2 `n=4`** | **129.18 tok/s** | 62.91 tok/s | 69.0 ms | **2,113.8 tok/s** | **2,205.1 tok/s** | 59.40 tok/s | **84.1%** | 26.28 GB | **15/16** | ~46% |
| **Stage 3 Fused + DFlash2 `n=7`** (`s3_mlx_mxfp4_fused_dflash2_n7`) | `mlx` `MXFP4` + **Fused Metal 4 + Batched DFlash2 `n=7`** | **137.64 tok/s (3.01×)** | 50.44 tok/s | **66.6 ms (4.3×↓)** | 2,031.4 tok/s | 2,147.1 tok/s | 56.64 tok/s | 48.1% | 26.27 GB | **15/16** | **~49%** |

*\*`llama-bench` raw `tg128 = 88.07 tok/s` (`pp512 = 2,420.4 tok/s`). †In-process `MLXEngine` measured `80.44 tok/s` (`77.84 tok/s` peak over HTTP SSE).*

---

## Stage 3 Custom Fused Metal 4 Kernels & Profiling Breakdown

Profiling `mlx_lm.models.qwen4_exp` on M5 Max revealed two key facts:
1. **Hardware MXFP4 (`gs=32`) crushes Affine 4-bit (`gs=64`) by 2.44×** on Qwen4's 256-expert top-8 `SwitchGLU` (`0.191 ms/layer` vs `0.467 ms/layer`).
2. Stock MLX executes **>1,300 small elementwise/norm/projection dispatches per decode token** across 40 layers (81 `GatedResidual` HC mixers, 30 `GatedDeltaNet` layers, 10 sparse attention layers, 40 `SparseMoeBlock` layers).

We implemented **8 custom fused Metal kernels (`kernels/metal4_ops.py`) + 4 bit-exact weight-level projection fusions** (verified by **55/55 unit tests passing in `tests/test_kernels.py`**):

| Optimization | Calls / Token | Microbench Speedup (Standalone) | Effect on End-to-End Model |
|---|---:|---:|---|
| 1. `fused_grouped_rmsnorm` (SIMD `simd_sum` grouped RMSNorm) | 84× | 1.08× (`-1.18 ms/tok`) | Eliminates 252 reshape/mul dispatches/tok |
| 2. `fused_hc_mix` (fused `sigmoid` + stream mean) | 81× | 1.24× (`-3.17 ms/tok`) | Zero `[B,S,4,2048]` sigmoid buffer writes |
| 3. `fused_hc_inject` (fused `2*sigmoid(inj/4)*x + h`) | 80× | 1.33× (`-4.32 ms/tok`) | Eliminates 240 broadcast/add dispatches/tok |
| 4. `fused_rms_norm_gated` (per-head RMSNorm + SiLU/Sigmoid) | 30× | 1.24× (`-1.18 ms/tok`) | 1 pass per GDN head, zero fp32 intermediate |
| 5. `fused_moe_combine_shared` (Top-8 combine + gated shared expert) | 40× | 1.23× (`-1.47 ms/tok`) | Zero `[B,S,8,2048]` scaled MoE intermediate |
| 6. `fused_gdn_conv_silu_normqk` (4-tap conv1d + SiLU + Q/K L2 norm) | 30× | 1.17× (`-0.73 ms/tok`) | Eliminates 180 conv/split/norm ops/tok |
| 7. `fused_gdn_recurrent_step` (register-resident 32-lane SIMD GDN + bf16 rollback snapshots) | 30× | Batched verify: **3× faster** | Enables **0.11 ms O(1) zero-recompute rollback** for DFlash2! |
| 8. `fused_swiglu_split` + Weight-fused projections (`GDN qkvzba`, `Attn qkvi`, `SharedMLP`, `SwitchGLU gate+up`) | 120× | Kills **160 matmuls/tok** | Plain MLX: **64.4 → 69.5 HTTP / 68.5 → 80.4 direct (+17.4%)**; DFlash2 `n=4`: **49.9 → 62.9 median (+26.1%)**, **111.6 → 129.2 peak (+15.7%)**, 12K prefill **1,762 → 2,205 tok/s (+25.2%)**! |

### Physics Gap to 400+ tok/s (Measured Ceiling Analysis)
- Stage 3 reached **137.6 tok/s peak decode** (**3.01× over Q8 baseline**), **2,205 tok/s 12K prefill (1.91×)**, **66.6 ms warm TTFT (4.29× lower)**, and **11.4s 24K triple-needle retrieval (3.03× faster)** at just **26.3 GB RSS** (~49% effective M5 Max bandwidth).
- Breaking past **200–350+ tok/s** requires two things beyond Python/MLX operator fusion:
  1. **Target-matched DFlash2**: `RadixArk/Qwen4-35B-A3B-Dflash2` was trained on official `Qwen/Qwen4-35B-A3B` (AL 4.9–5.8); against the uncensored `Chungulus` MXFP4 target, acceptance peaks at 84% on coding/SQL but drops to ~25% on non-thinking prose.
  2. **Persistent Metal 4 Megakernel MoE (`gather_qmm`)**: Even with 8 custom fused kernels + 160 fused matmuls, 40 sequential `SwitchGLU` `gather_qmm` launches + 81 HC projections still cost ~12 ms/step on `S=1` (`~19 ms` on `S=5` verify).

---

## Reference: Earlier Contended-GPU Runs (`Lattice.app` at ~58% GPU)
Earlier 14 runs with `Lattice.app` (`Live-Neural-Face-Swap`) holding ~58% M5 Max GPU ran 2.5–3.5× slower (`baseline_q8` 18.40 tok/s, `q8_cpu_mtp_d3` 23.05 tok/s, `q4_opt_mtp_d3` 30.58 tok/s). All raw JSON artifacts across all 30+ runs are preserved in `results/`.
