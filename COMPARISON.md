# Qwen4-35B-A3B Metal 4 Inference — Stage 0 → Stage 6 Benchmark & Quality Comparison

Comprehensive empirical benchmark, profiling, and deterministic 16-task quality evaluation of **`Qwen4-35B-A3B`** on Apple Silicon (**Apple M5 Max, 40-core Metal 4 GPU `MTLGPUFamilyApple10`, 18 CPU cores [6 Super + 12 Performance], 128 GB unified RAM, 614 GB/s memory bus, macOS 26.4**).

All HTTP results below use identical OpenAI harnesses (`scripts/benchmark.py` + `scripts/eval_quality.py` v2 16-task suite: 5 executed Python/SQL coding tasks, 5 math/logic CoT tasks with thinking enabled, 2 strict JSON/constraint tasks, 8K single-needle + 24K triple-needle retrieval, and 2 technical/debugging tasks).

---

## Full Head-to-Head Matrix: Stage 0 → Stage 6 (Apple M5 Max 128 GB)

| Stage & Config | Engine & Quant | Median Decode (1-Stream) | Peak Decode *(Coding Peak)* | Warm TTFT | Prefill 4K | Prefill 12K | 4x Conc Agg | RSS | 16-Task Eval (Score / Wall) | Bus Util (of 614 GB/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **BEFORE Baseline** (`baseline_q8_idle`) | `llama.cpp 1.1.1` `UD-Q8_K_XL` | 45.78 tok/s (`21.84 ms/tok`) | 47.40 tok/s | 285.7 ms | 954.5 tok/s | 1,152.6 tok/s | 105.92 tok/s | 43.29 GB | 15/16 | ~28% |
| **Stage 0 Best Plain** (`q4_no_mtp_idle`) | `llama.cpp` `UD-Q4_K_XL` + CPU PLE + Q8 KV | 81.72 tok/s (`12.24 ms/tok`) | 88.07 tok/s* | 155.0 ms | 812.1 tok/s | 952.9 tok/s | 132.36 tok/s | 37.15 GB | **16/16** | ~32% |
| **Stage 1 IQ3 + DF2** (`s1_iq3_dflash2_n4`) | `llama.cpp` `GSQ-RCO IQ3_XXS` + `DFlash2 Q8` | 52.65 tok/s (`18.99 ms/tok`) | 123.05 tok/s | 201.4 ms | 982.3 tok/s | 1,050.0 tok/s | 70.80 tok/s | 40.47 GB | **16/16** (`56.4s`) | ~39% |
| **Stage 2 Stock MLX** (`s2_mlx_mxfp4_plain`) | `mlx 0.32.5` `Uncensored-MLX-MXFP4` | 64.36 tok/s (`15.54 ms/tok`) | 67.27 tok/s | 67.0 ms | 1,460.9 tok/s | 1,993.8 tok/s | 64.31 tok/s | 25.54 GB | 15/16 (`58.5s`) | ~24% |
| **Stage 3 Fused MLX + DF2** (`s3_mlx_mxfp4_fused_dflash2_n7`) | `mlx` `MXFP4` + 8 Fused Metal 4 Kernels + DF2 `n=7` | 50.44 tok/s (`19.83 ms/tok`) | 137.64 tok/s | 66.6 ms | 2,031.4 tok/s | 2,147.1 tok/s | 56.64 tok/s | 26.27 GB | 15/16 (`46.6s`) | ~49% |
| **Stage 4A `oMLX` + DF2** (`s4a_omlx_4bit_dflash2`) | `oMLX 0.8.6rc1` `4bit` + `RadixArk DFlash2` | 114.14 tok/s (`8.76 ms/tok`) | 122.41 tok/s | 81.4 ms | 2,132.1 tok/s | **2,563.5 tok/s** | 105.41 tok/s | 19.34 GB | 15/16 (`26.1s`) | ~42% |
| **Stage 4A `mometal` Plain** (`s4a_mometal_plain_gpu`) | `mometal` C++/Metal `4bit`, KV8, GPU-only | 176.92 tok/s (`5.65 ms/tok`) | 185.53 tok/s | 71.8 ms | 1,895.2 tok/s | 1,864.9 tok/s | 161.46 tok/s | 2.70 GB† | 15/16 (`36.2s`) | ~65.7% |
| **Stage 4A `mometal` + DF2** (`s4a_mometal_dflash2_gpu`) | `mometal` `4bit` + `DFlash2`, KV8, GPU-only | 238.69 tok/s (`4.19 ms/tok`) | 348.28 tok/s | 71.7 ms | 1,644.8 tok/s | 1,493.4 tok/s | 168.31 tok/s | 3.61 GB† | 15/16 (`37.0s`) | — |
| **Stage 4B Plain** (`s4b_metal4_plain`) | `qwen4-metal4` NAX + A16 (`4bit`, KV8) | **182.18 tok/s** (`5.49 ms/tok`) | **186.38 tok/s** (`5.37 ms/tok`) | 67.0 ms | **2,618.9 tok/s** | **2,430.6 tok/s** | 163.39 tok/s | 2.63 GB† | 15/16 (`30.44s`) | **67.6% (69.2% pk)** |
| **Stage 4B + DF2** (`s4b_metal4_dflash2`) | `qwen4-metal4` NAX + A16 + `DFlash2` (`4bit`, KV8) | 232.80 tok/s (`4.29 ms/tok`) | 336.47 tok/s *(498.6 code)* | 67.6 ms | 2,513.6 tok/s | 2,417.3 tok/s | **215.04 tok/s** | 3.63 GB† | 15/16 (`25.89s`) | — |
| **Stage 5 Lever 1 Plain** (`s5_l1_metal4_plain`)§ | + Early CB0 flush + Serial DF2 + 65K vocab + `DynHorizon` | 178.11 tok/s (`5.61 ms/tok`) | 180.65 tok/s | 71.2 ms | 979.3 tok/s§ | 1,176.8 tok/s§ | 97.36 tok/s§ | 2.58 GB† | 15/16 (`49.16s`§) | 66.1%§ |
| **Stage 5 Lever 1 + DF2** (`s5_l1_metal4_dflash2`)§ | + Lever 1 (`4bit`, KV8, 3.16 vs 3.01 tok/rnd) | 120.01 tok/s§ | 329.01 tok/s | 89.9 ms§ | 1,275.4 tok/s§ | 1,348.2 tok/s§ | 119.40 tok/s§ | 3.66 GB† | 15/16 (`40.13s`§) | — |
| **Stage 5 Lever 2 Plain** (`s5_l2_metal4_plain`) | **+ G64 `R=4` LM Head + IMP `ComputePass` + 2-CB (`4bit`, 100% lossless)** | 182.07 tok/s (`5.49 ms/tok`) | 185.67 tok/s (`5.39 ms/tok`) | 67.0 ms | 2,118.9 tok/s | 2,350.9 tok/s | 162.81 tok/s | 2.62 GB† | 15/16 (`30.34s`) | 67.6% (**89.5% head**) |
| **Stage 5 Lever 2 + DF2** (`s5_l2_metal4_dflash2`) | **Stage 5 Lossless Winner (`4bit` + `DFlash2`, KV8)** | **257.23 tok/s** (`3.89 ms/tok`, **+10.5%**) | 317.53 tok/s *(471.2 code)* | 71.1 ms | 2,474.7 tok/s | 2,199.6 tok/s | 205.64 tok/s | 3.54 GB† | **15/16 (`23.86s`, 1.55× vs mometal)** | — |
| **Stage 5 Lever 3 Mixed-Q3 Plain** (`s5_l3_mixed_q3_plain`)§ | **Quality-Gated Mixed-Q3 (`gate+up` Q3, `down`+rest Q4; 15.62 GB mmap)** | 174.82 tok/s§ (`5.72 ms/tok`) | 180.96 tok/s§ | **64.9 ms** | 1,190.0 tok/s§ | 1,582.0 tok/s§ | 122.66 tok/s§ | **2.49 GB†** | **15/16 (`38.18s`§)** | 62.6%§ (64.8% pk) |
| **Stage 5 Lever 3 Mixed-Q3 + DF2** (`s5_l3_mixed_q3_dflash2`)§ | **Quality-Gated Mixed-Q3 + `DFlash2` (`15.62 GB` mmap, -14% weights)** | 234.61 tok/s§ (`4.26 ms/tok`) | 305.75 tok/s§ *(**507.8 code**)* | **63.2 ms** | 1,927.3 tok/s§ | 1,541.5 tok/s§ | 157.03 tok/s§ | 3.51 GB† | **15/16 (`31.63s`§)** | — |
| **Stage 6 Final Lossless Q4 Plain** (`s6_final_q4_plain`)§ | **+ Fused MoE TopK+GU (-40 bar) + 16B HC (+25%) + 2-CB (`18.16 GB`)** | 97.68 tok/s§ *(179.8 CLI pk)* | 107.25§ *(**195.3 single-step**)* | 175.4 ms§ | 1,341.1 tok/s§ | 1,407.8 tok/s§ | 98.72 tok/s§ | 2.60 GB† | — *(15/16 DF2)* | **72.5%** (`5.12 ms` CLI min) |
| **Stage 6 Final Lossless Q4 + DF2** (`s6_final_q4_dflash2`)§ | **+ 2-Branch Tree Verify (40L) + Fused TopK+GU + 16B HC (`18.16 GB`)** | 127.18 tok/s§ *(**316.6 CLI med**)* | **324.79 HTTP** *(**327.5 CLI** / 398.4 code)* | 96.2 ms§ | 1,301.9 tok/s§ | 1,378.2 tok/s§ | 120.58 tok/s§ | 3.70 GB† | **15/16 (`40.85s`§)** | — |
| **Stage 6 Final Surgical Q3-4L Plain** (`s6_final_q3s4_plain`)§ | **Surgical 4L Mixed-Q3 (`--keep-down-q4-layers 0,1,38,39`, `14.49 GB`, -20.2%)** | 116.38 tok/s§ *(**185.4 CLI pk**)* | 118.98§ *(**201.6 single-step**)* | 157.7 ms§ | 1,287.5 tok/s§ | 1,577.5 tok/s§ | 117.94 tok/s§ | **2.52 GB†** | **16/16 L1 / 15/16 Final** (`43.27s`§) | **70.8%** (`4.96 ms` CLI min) |
| **Stage 6 Final Surgical Q3-4L + DF2** (`s6_final_q3s4_dflash2`)§ | **Surgical 4L Mixed-Q3 (`14.49 GB`) + Tree Verify + Fused TopK+GU** | **160.58 tok/s§** *(+26.3% vs Q4)* | **348.55 HTTP** *(**536.4 code**)* | **67.7 ms§** | 1,598.5 tok/s§ | 1,627.6 tok/s§ | 151.50 tok/s§ | 3.62 GB† | **15/16 (`34.01s`§, -16.7% vs Q4)** | — |

*\*`llama-bench` raw `tg128 = 88.07 tok/s`. †`mometal` / `qwen4-metal4` use `mmap` (`18.16 GB` 4-bit weights or `15.62 GB` Mixed-Q3 weights mapped; `~2.5–3.6 GB` resident RSS). §Display was awake with an active WebGPU desktop renderer (~75–85% CPU) during these HTTP runs, throttling GPU prefill/concurrency relative to 0%-idle runs; see direct back-to-back apples-to-apples CLI comparisons below.*

---

## Direct Back-to-Back Apples-to-Apples CLI Benchmarks (`qwen4-metal4 bench`)

Measured sequentially in the same terminal session (identical GPU state) to isolate each Stage 5 lever without display-renderer drift:

| Comparison | Mode | Baseline (Q4) | Candidate | Delta |
|---|---|---:|---:|---|
| **Lever 2 Profiled M=1 GPU Sum** (`MOMETAL_QWEN4_PROFILE=1`) | Plain M=1 | `6.34 ms` (Stage 4B) | **`5.57 ms`** (`head 0.52 ms = 550 GB/s`) | **-12.1% GPU time** (`89.5%` bus on head!) |
| **Lever 2 Direct CLI 128p/256g** (`mometal` vs `qwen4-metal4`) | DFlash2 | `286.28 tok/s` (`87 rnds`) | **`313.21 tok/s`** (`3.19 ms/tok`, `81 rnds`) | **+9.4% faster** (`3.16` vs `3.01 tok/rnd`) |
| **Lever 3 Quality-Gated Mixed-Q3** (`gate+up` Q3, `down` Q4, `15.62 GB`, **15/16 both arms**) | DFlash2 (same session) | `147.83 tok/s` (`2.78 tok/rnd`) | **`182.51 tok/s`** (`3.37 tok/rnd`, `64.3%` acc) | **+23.5% faster**, `-2.54 GB` (-14.0%) weights |
| **Lever 3 Full-Routed-Q3 Ablation** (`gate+up+down` Q3, `14.37 GB`, `15/16` plain / `14/16` DF2‡) | Plain M=1 (same session) | `175.59 tok/s` (`min 5.15 ms`) | **`183.02 tok/s`** (**`min 4.94 ms = 202.4 tok/s`**) | **+4.2% faster**, breaks `<5.0 ms/tok` (**71.0% bus**) |
| **Lever 3 Full-Routed-Q3 Ablation** (`gate+up+down` Q3, `14.37 GB`) | DFlash2 (same session) | `268.32 tok/s` (`2.78 tok/rnd`) | **`350.59 tok/s`** (`2.85 ms/tok`, `3.56 tok/rnd`) | **+30.7% faster**; HTTP coding peak **`613.1 tok/s`**, 16-task wall **`21.91s`**, 4x conc **`217.49 tok/s`** |
| **Stage 6 Lossless Q4 Plain** (`567f058`, Fused TopK+GU + 16B HC + 2-CB) | Plain M=1 (CLI) | `172.0 tok/s` (Stage 5) | **`179.80 tok/s` peak** (`min 5.12 ms = 195.3 tok/s`) | **+4.5% peak** (**72.5% bus** single-step), `-40` barriers/tok |
| **Stage 6 Lossless Q4 + DF2** (`567f058`, + 2-Branch Tree Verify) | DFlash2 `128p/256g` | `313.21 tok/s` (`3.16 tok/rnd`) | **`316.63 med / 327.53 peak`** (`3.32 tok/rnd`, `66.3%` acc) | **+4.6% peak**, `+5.1%` tok/rnd, `398.4 tok/s` coding CLI |
| **Stage 6 Surgical 4L Mixed-Q3 Plain** (`567f058`, `14.49 GB` = -20.2%) | Plain M=1 (CLI) | `179.9 tok/s` (Stage 5 Q3) | **`185.41 tok/s` peak** (`min 4.96 ms = 201.6 tok/s`) | Breaks `<5.0 ms/tok` (**70.8% bus**), **`16/16 (100%)`** plain L1 / **`15/16`** Final |
| **Stage 6 Surgical 4L Mixed-Q3 + DF2** (`567f058`, same-session vs Q4) | DFlash2 (under 40% WebGPU§) | `175.29 med / 189.91 pk` (Q4) | **`228.19 med / 261.50 pk`** (`348.55` HTTP pk, **`536.4`** code pk) | **+30.2% CLI med / +37.7% CLI pk** (`+26.3%` HTTP med, `-20.2%` weights, **`15/16`**) |

*‡Why `--keep-down-q4` (`gate+up` Q3, `down` Q4) is the default Lever 3 checkpoint instead of full routed Q3: Full routed Q3 passed `15/16` plain and answered `**4**` accurately on line 1 of `math_modular_exp` under DFlash2, then appended an explanation mentioning `mod 13` which tripped the strict last-number regex (`14/16`). Keeping `down_proj` at 4-bit preserves the residual stream fed to DFlash2 tap layers `[19, 23, 27, 31, 35]`, passing **strict `15/16 (93.8%)` on BOTH plain and DFlash2** while still saving `2.54 GB` (`-14%`) and lifting coding acceptance to `86–87%` (`507.8 tok/s` coding peak).*

> **Bus Utilization Math (M=1 Plain Decode on Apple M5 Max, 614 GB/s theoretical bus)**:
> - **4-bit Q4 (`~2.28 GB/tok` active)**: `182.18 tok/s` (`5.49 ms/tok`) = `415.3 GB/s` (**67.6%**); `186.38 tok/s` peak (`5.37 ms/tok`) = `424.6 GB/s` (**69.2%**).
> - **Lever 2 Group-64 `R=4` LM Head (`286 MB` per token)**: `0.52 ms` = **`550 GB/s` (89.5% of 614 GB/s)**.
> - **Lever 3 Quality-Gated Mixed-Q3 (`~2.20 GB/tok` active, `-83.9 MB/tok`)**: `180.96 tok/s` peak = `398 GB/s` (**64.8%** under Renderer contention).
> - **Lever 3 Full-Q3 Ablation (`~2.15 GB/tok` active, `-125.8 MB/tok`)**: `202.4 tok/s` CLI peak (`4.94 ms/rnd`) = **`436.0 GB/s` (71.0% of 614 GB/s)**.

---

---

## Stage 6 Engineering Breakdown (`5494d51`, `0e3d976`, `567f058`)

Verified by **25/25 CTest targets passing (14 runnable executed & passed, 11 fixture-skipped, 0 failures)** across both Apple M5 Max Metal 4.0 and `MOMETAL_DISABLE_METAL4=1` Metal 3.0 fallback.

### Lever 1 — Surgical 4-Layer Mixed-Q3 (`5494d51`, `scripts/quantize_mixed_moe.py`)
- Added `--keep-down-q4-layers 0,1,38,39` keeping only the first 2 and last 2 MoE `down_proj` layers at 4-bit while quantizing 116/120 routed MoE projections (96.7%) to lo16/hi16 3-bit (`gs=64`).
- Shrinks mmap footprint from **`18.16 GB → 14.49 GB (-3.67 GB / -20.2%)`** (vs `15.62 GB` in Stage 5), passes **`16/16 (100.0%)`** plain (`eval_s6_l1_q3s4_plain.json`) and **`15/16 (93.8%)`** DFlash 2 (`eval_s6_l1_q3s4_dflash2.json`, `eval_s6_final_q3s4_dflash2.json`), breaks `<5.0 ms` single-step (`4.96 ms = 201.6 tok/s`), and achieves **`536.4 tok/s`** verified HTTP coding peak (`code_merge_intervals`, 86% accept).

### Lever 2 — 100% Lossless 2-Branch Speculative Tree Verify (`0e3d976`)
- Single-pass 2-branch speculative tree verification across all 40 layers: GDN recurrent state (`tfc_q4dec.metal`), Flat & Paged KV8 Attention (`qwen4_branches.mm`), and Per-Layer Embedding (`TfcPleRt::tree_depths` / `keep_path` in `tfc_ops.metal`, `qwen4_ple.mm`).
- MoE-aware Bayes-optimal fork gate (`qwen4_spec.mm`): forks strictly at `bp=0` in the `M=3 → M=4` MoE sweet spot (`primary_k == 2, 0.15 <= c1 <= 0.52, p_alt >= 0.28`, non-blocking same-page KV relocate), achieving 25% rescue hit rate (`+4.0%` tok/rnd on prose, 0.0% regression on code/math/json). Runtime flags: `MOMETAL_DISABLE_TREE_VERIFY=1` and `MOMETAL_TREE_VERIFY_AGGRESSIVE=1`.
- Added 25th CTest target `test_m4_tree_verify` (`6/6` assertions passing to `5e-5–1.9e-4` max diff across GDN, Flat Attn, and Paged KV8 on both Metal 4 and Metal 3.0 fallback).

### Lever 3 — Fused MoE Top-K+Gate/Up, 16B Coalesced HyperConn & 2-CB Decode (`567f058`)
- **Fused MoE Top-K + Gate/Up** (`tfc_q4d_moe_topk_gu_impl` in `tfc_moe.metal`, `tfc_q3d_moe_topk_gu_impl` in `tfc_moe_q3.metal`, wired into `qwen4_moe.mm`): eliminates **40 standalone 1-simdgroup `f_topk` dispatches + 40 serial GPU barriers per token/verify round** on both Q4 and Q3 (`M=1..8`), bit-exact (`max_diff_y = 0.000000` in `test_m4_moe_parity`).
- **16-Byte Coalesced `uint4` HyperConnections** (`tfc_hc_ple.metal`, `qwen4_hc.mm`): switching `M=1` `HC_DOWNV` from `SPS=4 → 2` (`SPAN=1024`) activated the previously unreachable 16-byte `uint4` `hc_w16` path while halving TG threads (`512 → 256`), and `up_nsg` `8 → 4` improved 40-core wave balance (`128` TGs) — dropping 81× HyperConn `M=1` from **`1.04–1.18 ms → 0.834 ms` (+25%)**.
- **Strict 2-CB Decode** (`qwen4_forward.mm`): removed the redundant layer-1 CB flush (`next_si == 2u && !late_ple`), keeping decode/verify at strictly 2 CBs.
- **Empirical Negative Results (Abstained After Microbenchmarking)**:
  - `MTL4CommandBuffer` rewrite: microbenchmarked 500 dispatches on M5 Max (`macOS 26.4`) — `MTL4 Barrier` (`0.990 ms` = `1.98 µs/disp`) matched `MTL3 Serial` (`1.005 ms` / `0.738 ms` GPU), confirming barrier elimination via fusion beats API rewriting.
  - Multi-token MoE expert-deduplicating decode (`M=2..8`): slower (`3.99–7.59 ms` vs `3.42–5.82 ms`) because M5 Max's 48 MB SLC already caches shared experts across concurrent zero-branch TGs while in-kernel multi-token loops added 32+ live registers and 8-way divergence.

---

## Stage 5 Engineering Breakdown (`metal4_engine/` + `scripts/quantize_mixed_moe.py`)

Verified by **24/24 CTest targets passing (13 executed, 11 fixture-skipped, 0 failures)** including `test_m4_moe_parity` (`12/12` pass) and `test_m4_moe_q3_parity` (**`20/20` pass** covering `M=1..8` full-Q3 & mixed `gate+up`-Q3/`down`-Q4 decode, `M=32` grouped GEMV, `M=128/256` Metal 3.0 fallback for M1–M4, and `M=128/256` Metal 4.0 NAX for Apple10/M5+, max diff `0.000002–0.000118`).

### Lever 1 — Host/Pipeline Overhead & Speculative Decoding (`02141a7`, 100% Lossless)
1. **Early CB #0 Flush (`qwen4_forward.mm`)**: Flushes CB #0 after layer 2 (`next_si == 2u`, `~0.02 ms` encode) instead of waiting 20 layers (`~0.25 ms`), overlapping GPU execution with CPU command encoding.
2. **`MTLDispatchTypeSerial` DFlash2 Draft CB (`qwen4_spec.mm`)**: Eliminates ~40 explicit `memoryBarrierWithScope` calls across the 5-layer DFlash2 drafter.
3. **Adaptive 65K DFlash2 Draft Vocab (`qwen4_load.mm`)**: `-33%` draft head DRAM (`small_vocab = 65536`) with automatic lossless fallback to full 248K BitScreen when any token `>= 65536`.
4. **Streak-Adaptive `DynHorizon` (`src/spec/dyn_horizon.hpp`)**: Adds `k=0` bail-out when `confs[0] < 0.05` plus upward streak multiplier clamped to `[1.00, 1.25]` (`3.01 → 3.16 tok/round`, 81 vs 85 rounds).

### Lever 2 — LM Head Bandwidth & Encode Overhead (`bdf1f9a`, 100% Lossless)
1. **Group-64 `R=4` LM Head Argmax (`tfc_lin_gemv1_argmax_g64_r4` in `tfc_linear.metal` + `qwen4_branches.mm`)**: 16 rows/TG with 1 complete 64-element group per lane halves scale/bias loads, activation loads, and TG/parts count — cutting profiled LM head to **`0.52 ms` (`550 GB/s` = 89.5% of 614 GB/s)** and M=1 GPU sum from `6.34 → 5.57 ms` (`-12.1%`).
2. **IMP-Cached `mi::ComputePass` (`qwen4_moe.mm`, `qwen4_branches.mm`)**: Eliminates `>1,000` Objective-C `objc_msgSend` calls per token.
3. **2-CB Decode (`qwen4_forward.mm`)**: Drops redundant Layer-20 flush for `M <= 8` (layers 0..1 → layers 2..39 + head).

### Lever 3 — Mixed-Precision 3-Bit Routed MoE (`mometal_q3.h`, `tfc_moe_q3.metal`, `m4_moe_q3.metal`, `scripts/quantize_mixed_moe.py`)
1. **Fast lo16/hi16 3-Bit Affine (`gs=64`) Format (`shaders/core/mometal_q3.h`)**: Packs 32 3-bit weights into `3 × uint32` (`24 B` / 64 weights = `-25%` weight DRAM, `-22.2%` total with BF16 scales/biases) with 32-bit aligned `q3_ld12` loads and 4-way independent `float2` FMA accumulators.
2. **High-Occupancy Zero-TG-Memory Q3 Decode + Metal 4.0 NAX Q3 Prefill (`tfc_moe_q3.metal`, `m4_moe_q3.metal`, `qwen4_moe.mm`)**:
   - Auto-detects `bits = 3` per projection in `qwen4_parts.hpp` (`load_q4w`), supporting any per-layer / per-projection mixed Q3/Q4 recipe seamlessly.
   - `tfc_q3d_moe_gu_r1_nsg{4,8}` (32 weights/lane, low register pressure) and zero-TG-memory `tfc_q3d_moe_dn_np{1,2}_nsg2` (`LPR=16`, full occupancy) + Metal 3.0 fallback prefill (`M1–M4`) + double-buffered `BK=32` Metal 4.0 NAX prefill (`M5+`).
3. **BF16-Aware MSE-Optimal + OLS Quantizer (`scripts/quantize_mixed_moe.py`)**: Pure Python + NumPy parallel shard converter supporting `--keep-down-q4` (default quality-gated `15/16` recipe) and `--keep-edge-layers N`.

---

## Stage 4B Architecture Reference (`24877c1`)

Built in `metal4_engine/` (C++20 / Objective-C++ / Metal 4.0, MIT-attributed to `tinjakr/mometal` in `metal4_engine/NOTICE.md`):
- Ping-pong double-buffered `BK=32` Metal 4.0 NAX prefill for MoE (`m4_moe.metal`), HyperConnections (`m4_hc.metal`), and dense GDN/Attn (`m4_matmul.metal`), lifting 4K prefill `+38–53%` over `mometal`.
- 128-bit `uint4` aligned weight loads (`FC_ALIGNED16`) across decode & LM head kernels.
- Apple10/M5+ automatic Metal 4.0 NAX preference over CoreML FP16 ANE (`runtime.mm`), with automatic Metal 3.0 fallback on M1–M4 Macs.
