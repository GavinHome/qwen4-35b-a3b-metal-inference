# Qwen4-35B-A3B Metal 4 Inference — Stage 0 → Stage 4B Benchmark & Quality Comparison

Comprehensive empirical benchmark, profiling, and deterministic 16-task quality evaluation of **`Qwen4-35B-A3B`** on Apple Silicon (**Apple M5 Max, 40-core Metal 4 GPU `MTLGPUFamilyApple10`, 18 CPU cores [6 Super + 12 Performance], 128 GB unified RAM, 614 GB/s memory bus, macOS 26.4**).

All primary results below were measured on an **idle GPU** (`Lattice.app` closed) using identical OpenAI HTTP harnesses (`scripts/benchmark.py` + `scripts/eval_quality.py` v2 16-task suite: 5 executed Python/SQL coding tasks, 5 math/logic CoT tasks with thinking enabled, 2 strict JSON/constraint tasks, 8K single-needle + 24K triple-needle retrieval, and 2 technical/debugging tasks).

---

## Full Head-to-Head Matrix: Stage 0 → Stage 4B (Idle Apple M5 Max 128 GB)

| Stage & Config | Engine & Quant | Median Decode (1-Stream) | Peak Decode | Warm TTFT | Prefill 4K | Prefill 12K | 4x Conc Agg | RSS | 16-Task Eval (Score / Wall) | Bus Util (of 614 GB/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **BEFORE Baseline** (`baseline_q8_idle`) | `llama.cpp 1.1.1` `UD-Q8_K_XL` | 45.78 tok/s (`21.84 ms/tok`) | 47.40 tok/s | 285.7 ms | 954.5 tok/s | 1,152.6 tok/s | 105.92 tok/s | 43.29 GB | 15/16 | ~28% |
| **Stage 0 Best Plain** (`q4_no_mtp_idle`) | `llama.cpp` `UD-Q4_K_XL` + CPU PLE + Q8 KV | 81.72 tok/s (`12.24 ms/tok`) | 88.07 tok/s* | 155.0 ms | 812.1 tok/s | 952.9 tok/s | 132.36 tok/s | 37.15 GB | **16/16** | ~32% |
| **Stage 1 IQ3 + DFlash2** (`s1_iq3_dflash2_n4`) | `llama.cpp` `GSQ-RCO IQ3_XXS` + `DFlash2 Q8` | 52.65 tok/s (`18.99 ms/tok`) | 123.05 tok/s | 201.4 ms | 982.3 tok/s | 1,050.0 tok/s | 70.80 tok/s | 40.47 GB | **16/16** (`56.4s`) | ~39% |
| **Stage 2 Stock MLX** (`s2_mlx_mxfp4_plain`) | `mlx 0.32.5` `Uncensored-MLX-MXFP4` | 64.36 tok/s (`15.54 ms/tok`) | 67.27 tok/s | 67.0 ms | 1,460.9 tok/s | 1,993.8 tok/s | 64.31 tok/s | 25.54 GB | 15/16 (`58.5s`) | ~24% |
| **Stage 3 Fused MLX + DF2** (`s3_mlx_mxfp4_fused_dflash2_n7`) | `mlx` `MXFP4` + 8 Fused Metal 4 Kernels + DF2 `n=7` | 50.44 tok/s (`19.83 ms/tok`) | 137.64 tok/s | **66.6 ms** | 2,031.4 tok/s | 2,147.1 tok/s | 56.64 tok/s | 26.27 GB | 15/16 (`46.6s`) | ~49% |
| **Stage 4A `oMLX` Plain** (`s4a_omlx_4bit_plain`) | `oMLX 0.8.6rc1` `Qwen4-35B-A3B-4bit` | 97.67 tok/s (`10.24 ms/tok`) | 99.98 tok/s | 157.5 ms | 1,101.0 tok/s | 2,139.5 tok/s | 139.32 tok/s | 19.09 GB | 15/16 (`36.1s`) | ~36% |
| **Stage 4A `oMLX` + DF2** (`s4a_omlx_4bit_dflash2`) | `oMLX 0.8.6rc1` `4bit` + `RadixArk DFlash2` | 114.14 tok/s (`8.76 ms/tok`) | 122.41 tok/s | 81.4 ms | 2,132.1 tok/s | **2,563.5 tok/s** | 105.41 tok/s | 19.34 GB | 15/16 (`26.1s`) | ~42% |
| **Stage 4A `mometal` Plain** (`s4a_mometal_plain_gpu`) | `mometal` C++/Metal `4bit`, KV8, GPU-only | 176.92 tok/s (`5.65 ms/tok`) | 185.53 tok/s | 71.8 ms | 1,895.2 tok/s | 1,864.9 tok/s | 161.46 tok/s | 2.70 GB† | 15/16 (`36.2s`) | ~65.7% |
| **Stage 4A `mometal` + DF2 ANE** (`s4a_mometal_dflash2_ane`) | `mometal` `4bit` + `DFlash2` + CoreML ANE | 229.03 tok/s (`4.37 ms/tok`) | 333.79 tok/s | 74.9 ms | 918.8 tok/s | 1,239.3 tok/s | 107.23 tok/s | 4.15 GB† | 15/16 (`37.7s`) | — |
| **Stage 4A `mometal` + DF2 GPU** (`s4a_mometal_dflash2_gpu`) | `mometal` `4bit` + `DFlash2`, KV8, GPU-only | **238.69 tok/s** (`4.19 ms/tok`) | 348.28 tok/s | 71.7 ms | 1,644.8 tok/s | 1,493.4 tok/s | 168.31 tok/s | 3.61 GB† | 15/16 (`37.0s`) | — |
| **Stage 4B `qwen4-metal4` Plain** (`s4b_metal4_plain`) | **`qwen4-metal4` Metal 4 NAX + Aligned-16**, KV8 | **182.18 tok/s** (`5.49 ms/tok`) | **186.38 tok/s** (`5.37 ms/tok`) | 67.0 ms | **2,618.9 tok/s (+38.2%)** | **2,430.6 tok/s (+30.3%)** | 163.39 tok/s | **2.63 GB†** | 15/16 (`30.4s`) | **~67.6% (69.2% peak)** |
| **Stage 4B `qwen4-metal4` + DF2** (`s4b_metal4_dflash2`) | **`qwen4-metal4` Metal 4 NAX + Aligned-16 + DFlash2**, KV8 | 232.80 tok/s (`4.29 ms/tok`) | **336.47 tok/s** *(498.6 tok/s code‡)* | 67.6 ms | **2,513.6 tok/s (+52.8%)** | **2,417.3 tok/s (+61.9%)** | **215.04 tok/s (+27.8%)** | 3.63 GB† | **15/16 (`25.9s`, #1 fastest)** | — |

*\*`llama-bench` raw `tg128 = 88.07 tok/s`. †`mometal` / `qwen4-metal4` use `mmap` (`18.16 GB` weights mapped, `~2.6–3.6 GB` resident working set RSS). ‡`s4b_metal4_dflash2` reached `498.6 tok/s` on `code_merge_intervals` (90% DFlash2 acceptance) and `430–446 tok/s` on `code_dijkstra` / `code_lru_cache`, completing all 16 eval tasks in `25.89s` vs `36.99s` for `mometal` (`1.43×` faster end-to-end).*

> **Bus Utilization Math (M=1 Plain Decode on Apple M5 Max, 614 GB/s theoretical bus)**:
> Each Qwen4-35B-A3B 4-bit (`gs=64`) decode token reads ~`2.14 GB` of active weights (40 layers × [8 routed + 1 shared experts, 30 GDN + 10 Attn projections, 80 HyperConnections] + 248K LM head) plus ~`0.14 GB` of GDN SSM state + KV8 cache + activations (`~2.28 GB/tok` total).
> - `s4b_metal4_plain` median (`182.18 tok/s`, `5.49 ms/tok`): `2.28 GB / 5.49 ms = 415.3 GB/s` (**67.6%** of 614 GB/s theoretical bus; ~76% of Apple Silicon's ~545 GB/s achievable streaming ceiling).
> - `s4b_metal4_plain` peak (`186.38 tok/s`, `5.37 ms/tok`): `2.28 GB / 5.37 ms = 424.6 GB/s` (**69.2%** of 614 GB/s).

---

## Stage 4B Architecture & Metal 4.0 NAX Optimizations (`metal4_engine/`)

Built in `metal4_engine/` (C++20 / Objective-C++ / Metal 4.0, MIT-attributed to `tinjakr/mometal` in `metal4_engine/NOTICE.md`), binary `metal4_engine/build/qwen4-metal4`. Verified by **100% pass across all 23 CTest targets** including our dedicated parity suite `test_m4_moe_parity` (`12/12` pass: `M=1..8` decode bit-exact `0.000000`, `M=128/256` NAX MoE & HC prefill within FP16 MMA tolerance).

1. **Ping-Pong Double-Buffered `BK=32` Metal 4.0 NAX MoE Prefill (`shaders/m4_moe.metal` → `m4_moe_m40.metallib`)**:
   - Replaces Metal 3.0 `simdgroup_matrix` MoE prefill (`GUT64`, `DNT64`, `GUT`, `DNT`, and BF16 `ROUTERT`) on `MTLGPUFamilyApple10` (M5+) with hardware `mpp::tensor_ops::matmul2d` NAX kernels (`m4_moe_gut64_nax`, `m4_moe_dnt64_nax`, `m4_moe_gut32_nax`, `m4_moe_dnt32_nax`, `m4_moe_routert_nax`).
   - Double-buffered `BK=32` shared-memory staging keeps threadgroup memory at `16 KB` (matching single-buffered `BK=64` occupancy), loads Q4 scale/bias once per 64-K group, and overlaps stage-1 load+dequant with stage-0 NAX `op.run()`.
   - Direct `qwen4-metal4 bench` 4K prefill jumped from **`2,036.8 → 2,879.6 tok/s` (+41.4%)** Plain and **`1,984.4 → 2,819.2 tok/s` (+42.1%)** DFlash2.
2. **Ping-Pong Double-Buffered `BK=32` Metal 4.0 NAX HyperConnections Prefill (`shaders/m4_hc.metal` → `m4_hc_m40.metallib`)**:
   - Upgrades `HC_DOWN_T` and `HC_UP_T` (80 calls per prefill pass across 40 layers) to double-buffered `BK=32` Metal 4.0 NAX (`m4_hc_down_t_nax`, `m4_hc_up_t_nax`) in `src/models/qwen4/qwen4_hc.mm`, with automatic Metal 3.0 fallback on M1–M4.
3. **Ping-Pong Double-Buffered `BK=32` Metal 4.0 NAX Dense Prefill (`shaders/m4_matmul.metal` → `m4_matmul_m40.metallib`)**:
   - Upgrades `qmm_q4_g64_tiled_f16x_m4` with a double-buffered `BK=32` NAX fast path (`(K & 63) == 0`), accelerating all 30 GDN (`qkv`/`z`/`out`) and 10 Attn (`q`/`k`/`v`/`o`) dense prefill projections.
4. **128-bit `uint4` Aligned Weight Loads (`FC_ALIGNED16`) Across All Decode Kernels (`M=1..8`)**:
   - Specialized `[2]` (`aligned16 = false/true`) pipelines across MoE decode (`tfc_moe.metal` + `qwen4_moe.mm`: `router1`, `router_m`, `router_nb`, `gu1`, `gu`, `dn1`, `dn`), dense GDN/Attn decode & fused HC output inject (`tfc_q4dec.metal` + `qwen4_branches.mm`), and the 248K LM head (`tfc_linear.metal`: fixed hardcoded `false` in `tfc_lin_gemv1_accum` to honor `FC_LIN_A16`).
   - Lifts Plain `M=1` HTTP decode from **`176.92 → 182.18 tok/s` (+3.0%, `5.65 → 5.49 ms/tok`)**, warm TTFT from **`71.8 → 67.0 ms` (-6.7%)**, and 4x concurrent DFlash2 throughput from **`168.31 → 215.04 tok/s` (+27.8%)**.
5. **Apple10/M5+ Auto-Preference for Metal 4.0 NAX Over Legacy CoreML FP16 ANE (`src/core/runtime.mm`)**:
   - On M5+ (`Apple10` + Metal 4), `--ane-models auto` automatically disables CoreML FP16 ANE prefill (which was `1.8×` slower at `918.8 tok/s` and added `~0.5–5 GB` RAM), while preserving automatic ANE and Metal 3.0 fallback on M1–M4 Macs.

---

## Stage 3 Custom Fused Metal 4 MLX Kernels (Reference)

In Stage 3 (`kernels/metal4_ops.py`, `tests/test_kernels.py` — 55/55 pytest), we implemented 8 custom fused Metal kernels (`mx.fast.metal_kernel`) + 4 weight-level projection fusions for `mlx-lm` MXFP4, reaching **137.64 tok/s peak decode** (`2,205 tok/s` 12K prefill, `26.3 GB` RSS). Stage 4B's native C++20 / Metal 4.0 NAX engine (`qwen4-metal4`) surpasses Stage 3 by **+162% on plain decode** (`182.2` vs `69.5 tok/s`), **+270% on median DFlash2 decode** (`232.8` vs `62.9 tok/s`), **+29% on 4K prefill** (`2,618.9` vs `2,031.4 tok/s`), and **-86% lower RSS** (`3.63 GB` vs `26.27 GB`).

---

## Reference: Earlier Contended-GPU Runs (`Lattice.app` at ~58% GPU)
Earlier Stage 0 runs with `Lattice.app` holding ~58% M5 Max GPU ran 2.5–3.5× slower (`baseline_q8` 18.40 tok/s, `q8_cpu_mtp_d3` 23.05 tok/s). All raw JSON artifacts across all 35+ runs are preserved in `results/`.
