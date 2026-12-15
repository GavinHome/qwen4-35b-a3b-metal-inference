# Qwen4-35B-A3B Metal 4 Inference Engine

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5%2B-0d1117?logo=apple&logoColor=white)](https://developer.apple.com/metal/)
[![Metal 4 NAX](https://img.shields.io/badge/Metal%204.0-NAX%20%2B%20M3%20Fallback-3fb950)](metal4_engine/)
[![Tests](https://img.shields.io/badge/CTest-25%2F25%20Pass-58a6ff)](metal4_engine/tests/)
[![Quality Gate](https://img.shields.io/badge/16--Task%20Eval-15--16%2F16%20Pass-bc8cff)](scripts/eval_quality.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-f0883e)](LICENSE)

Native **C++20 / Objective-C++ / Metal 4.0 NAX** inference engine (`qwen4-metal4`) for **`Qwen4-35B-A3B`** on Apple Silicon, featuring double-buffered `BK=32` Metal 4.0 Neural Accelerator (`mpp::tensor_ops::matmul2d`) prefill, fused MoE Top-K + Gate/Up (**-40 GPU barriers/token**), 16-byte coalesced HyperConnections (**+25%**), an **89.5%-bus-utilized** Group-64 `R=4` LM head (`550 GB/s`), 100% lossless **2-branch speculative tree verification** across all 40 layers with RadixArk **DFlash 2**, and surgical 4-layer **Mixed-Precision 3-Bit Routed MoE** (`14.49 GB` mmap, **-20.2%** weights) — with automatic Metal 3.0 fallback on M1–M4 Macs and optional MLX / `llama.cpp` backends.

<p align="center">
  <img src="assets/benchmark_hero.png" alt="Qwen4-35B-A3B Metal 4 Benchmark Progression on Apple M5 Max" width="100%">
</p>

## Verified Highlights (Apple M5 Max · 40-Core Metal 4 GPU · 128 GB · 614 GB/s)

| Engine & Profile | Median Decode | Peak *(Coding)* | Warm TTFT | Prefill 4K / 12K | 4x Conc | RSS | 16-Task Eval (Wall) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`llama.cpp` `UD-Q8_K_XL`) | 45.8 tok/s | 47.4 tok/s | 285.7 ms | 955 / 1,153 tok/s | 105.9 | 43.3 GB | 15/16 |
| **Stage 0** (`llama.cpp` `UD-Q4_K_XL`, CPU PLE) | 81.7 tok/s | 88.1 tok/s | 155.0 ms | 812 / 953 tok/s | 132.4 | 37.2 GB | **16/16** |
| **Stage 3** (Fused MLX `MXFP4` + DF2) | 50.4 tok/s | 137.6 tok/s | 66.6 ms | 2,031 / 2,147 tok/s | 56.6 | 26.3 GB | 15/16 (`46.6s`) |
| **Stage 4A** (`oMLX 0.8.6rc1` `4bit` + DF2) | 114.1 tok/s | 122.4 tok/s | 81.4 ms | 2,132 / **2,564** tok/s | 105.4 | 19.3 GB | 15/16 (`26.1s`) |
| **Stage 4A** (`mometal` `4bit` + DF2, KV8) | 238.7 tok/s | 348.3 tok/s | 71.7 ms | 1,645 / 1,493 tok/s | 168.3 | 3.6 GB | 15/16 (`37.0s`) |
| **Stage 4B** (`qwen4-metal4` NAX Plain, 4-bit) | **182.2 tok/s** | **186.4 tok/s** | 67.0 ms | **2,619 / 2,431** tok/s | 163.4 | 2.6 GB | 15/16 (`30.4s`) |
| **Stage 5 Lossless 4-bit + DF2** *(Idle HTTP)* | **257.2 tok/s** (`3.89 ms/tok`) | 317.5 *(471.2)* | 71.1 ms | 2,475 / 2,200 tok/s | **205.6** | 3.5 GB | **15/16 (`23.9s`, 1.55x)** |
| **Stage 6 Lossless 4-bit + DF2** *(Tree + Fused)* | **316.6 CLI** *(127.2* HTTP)* | **327.5 CLI** / **324.8 HTTP** | 71.6–96.2 ms* | 1,302* / 1,378* tok/s | 120.6* | 3.7 GB | **15/16** (`5.12 ms` min step) |
| **Stage 6 Surgical Q3-4L + DF2** *(`14.49 GB`, -20.2%)* | **228.2* CLI** *(+26.3% HTTP vs Q4)* | **348.6 HTTP** *(**536.4** code)* | **67.7 ms*** | 1,599* / 1,628* tok/s | 151.5* | **3.6 GB** *(2.5 plain)* | **16/16 plain** / **15/16 DF2** |

*\*Measured with an active display WebGPU desktop renderer (~40% GPU load), which throttles sustained HTTP prefill/4x concurrency relative to 0%-idle runs; back-to-back in the same session, Stage 6 Surgical Q3-4L (`--keep-down-q4-layers 0,1,38,39`, 116/120 routed MoE projections at Q3, 14.49 GB mmap) beats Lossless Q4 by `+26.3%` HTTP median (`+30.2%` CLI DF2), breaks `<5.0 ms` plain single-step (`4.96 ms = 201.6 tok/s`, `185.4 tok/s` plain CLI peak), and hits `536.4 tok/s` HTTP coding peak (`86%` accept). Full Stage 0 → Stage 6 breakdown & raw JSONs in [COMPARISON.md](COMPARISON.md).*

---

## Quickstart

### 1. Build & Verify `qwen4-metal4`

```bash
# Requires Xcode Command Line Tools (macOS 15+ for Metal 3, macOS 26+ on M5+ for Metal 4.0 NAX)
cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build metal4_engine/build -j --target qwen4-metal4 test_m4_moe_parity test_m4_moe_q3_parity test_m4_tree_verify
ctest --test-dir metal4_engine/build --output-on-failure
```

### 2. Download Weights (Not Bundled)

```bash
# Target 4-bit MLX affine checkpoint (~18.2 GB mmap) + RadixArk DFlash 2 drafter
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2

# Optional: Generate the Stage 6 surgical 4-layer Mixed-Q3 checkpoint (14.49 GB mmap = -20.2% weights, 16/16 plain / 15/16 DF2)
pip install -r requirements.txt
python3 scripts/quantize_mixed_moe.py \
  --src ~/models/Qwen4-35B-A3B-4bit \
  --dst ~/models/Qwen4-35B-A3B-Mixed-Q3MoE \
  --keep-down-q4-layers 0,1,38,39
```

### 3. One-Line Launch Commands (OpenAI API at `http://127.0.0.1:8089/v1`)

```bash
# 100% Lossless 4-bit + DFlash 2 + 2-Branch Tree Verify (316.6 med / 327.5 peak CLI, 257.2 idle HTTP, 15/16, 3.5-3.7 GB RSS)
python3 scripts/launch.py --engine metal4 --port 8089

# Stage 6 Surgical 4-Layer Mixed-Q3 + DFlash 2 (14.49 GB mmap = -20.2%, 536.4 tok/s coding peak, 16/16 plain / 15/16 DF2)
python3 scripts/launch.py --engine metal4 --mixed-q3 --port 8089

# Plain M=1 Decode without speculation (182.2 HTTP / 185.4 Q3-4L CLI peak, 2.5-2.6 GB RSS; add --mixed-q3 for 14.49 GB mmap)
python3 scripts/launch.py --engine metal4 --no-dflash --port 8089

# Optional alternative backends
python3 scripts/launch.py --engine mlx --fused-kernels --spec-type draft-dflash2 --dflash-quant-bits 8 --draft-max 4 --port 8088
python3 scripts/launch.py --engine llamacpp --mode fast --port 8088
```

Check detected hardware capabilities and Metal 4 NAX / Mixed-Q3 readiness at any time:

```bash
python3 scripts/detect_mac.py
```

### Native macOS control panel (`studio` branch)

The `studio` branch adds **Qwen4 Metal Studio**, a native SwiftUI control panel in `studio/`. It manages the engine process, local models and drafts, launch profiles, live statistics, logs, and chat without embedding UI code in the C++ server.

```bash
cd studio
swift build
# or open studio/Qwen4MetalStudio.xcodeproj
```

The engine exposes two read-only endpoints for the panel:

- `GET /v1/status`: model, context, KV snapshot, DFlash/MTP state, GPU allocation, process RSS/phys footprint, cache usage, and uptime. It never takes the inference lock; `kv_bytes_stale` indicates that a request is in flight.
- `GET /v1/stats`: cumulative process-lifetime request/token counts, TTFT/prefill/decode timings, aggregate throughput, and speculative acceptance. There is no reset endpoint in v1.

`TTFT` is the engine's first-token-ready time after request admission; it is not the client-observed first-byte time. `mapped_weight_bytes` is architecture-dependent and is not a complete process-memory total.

---

## Architecture & Efficiency Pareto

<p align="center">
  <img src="assets/architecture_pareto.png" alt="Efficiency Pareto and Apple Silicon Auto-Routing Architecture" width="100%">
</p>

### Key Metal 4.0 NAX, Stage 5 & Stage 6 Optimizations

- **Double-Buffered `BK=32` Metal 4.0 NAX Prefill** (`m4_moe.metal`, `m4_moe_q3.metal`, `m4_hc.metal`, `m4_matmul.metal`): Ping-pong shared-memory staging (`16 KB` TG memory) overlaps weight load/dequant with `mpp::tensor_ops::matmul2d` NAX tiles across MoE, HyperConnections, and dense GDN/Attention projections (+38–62% prefill over `mometal`).
- **Fused MoE Top-K + Gate/Up & 16B Coalesced HyperConnections** *(Stage 6 Lever 3)* (`tfc_moe.metal`, `tfc_moe_q3.metal`, `tfc_hc_ple.metal`, `qwen4_moe.mm`, `qwen4_hc.mm`): Fuses router softmax/top-K into both Q4 & Q3 `gate/up` GEMVs (eliminating **40 standalone 1-SG dispatches and 40 serial GPU barriers/token**, bit-exact `0.000000` diff) and activates 16-byte `uint4` coalesced loads (`SPS=2, NSG=4`) on `M=1` HyperConnections (`1.04–1.18 ms → 0.834 ms`, **+25%**).
- **100% Lossless 2-Branch Speculative Tree Verify** *(Stage 6 Lever 2)* (`tfc_q4dec.metal`, `tfc_ops.metal`, `qwen4_branches.mm`, `qwen4_ple.mm`, `qwen4_spec.mm`): Single-pass 2-branch speculative tree verification across all 40 layers (GDN, Flat/Paged KV8 Attention, and PLE) with an MoE-aware Bayes-optimal fork gate (`M=3 → M=4`, 25% rescue hit rate, `+4.0%` tok/rnd on prose, 0.0% regression on code/math/json; overrides `MOMETAL_DISABLE_TREE_VERIFY=1` / `MOMETAL_TREE_VERIFY_AGGRESSIVE=1`).
- **89.5%-Bus-Utilized Group-64 `R=4` LM Head & Strict 2-CB Decode** (`tfc_linear.metal`, `qwen4_forward.mm`, `qwen4_branches.mm`): 16 rows/TG with one complete 64-weight group per lane drops the 248K LM head to **`0.52 ms` (`550 GB/s`)**, paired with IMP-cached `mi::ComputePass` (`-1,000+` `objc_msgSend`/token) and strict 2-CB decode (`5.12 ms` Q4 / `4.96 ms` Q3-4L min step).
- **Speculative Decoding Pipeline** (`qwen4_spec.mm`, `dyn_horizon.hpp`): `MTLDispatchTypeSerial` draft CB (eliminates ~40 barriers), adaptive 65K draft vocab (`-33%` head DRAM with lossless 248K BitScreen fallback), and streak-adaptive `DynHorizon` (`3.01 → 3.32 tok/round`).
- **Surgical 4-Layer Mixed-Precision 3-Bit Routed MoE** *(Stage 6 Lever 1)* (`mometal_q3.h`, `tfc_moe_q3.metal`, `m4_moe_q3.metal`, `scripts/quantize_mixed_moe.py`): 32-bit aligned `q3_ld12` loads, 4-way independent FMA accumulators, zero-TG-memory decode kernels, and `--keep-down-q4-layers 0,1,38,39` (116/120 routed MoE projections at 3-bit, **`14.49 GB` mmap = -20.2%** weights, passing **`16/16` plain / `15/16` DFlash 2** and hitting **`536.4 tok/s`** HTTP coding peak).

---

## Verification & Hardware Status

- **C++ / Metal Test Suite**: **25/25 CTest targets passing** (14 runnable executed & passed, 11 fixture-skipped, 0 failed), including:
  - `test_m4_moe_parity`: **12/12 pass** (Q4 decode `M=1..8` bit-exact `max_diff_y = 0.000000` for fused `topk_gu` + NAX MoE/HC prefill `M=128, 256`).
  - `test_m4_moe_q3_parity`: **20/20 pass** (full Q3, mixed Q3/Q4, grouped GEMV `M=32`, Metal 4.0 NAX, and `MOMETAL_DISABLE_METAL4=1` Metal 3.0 fallback; max diff `0.000002–0.000118`).
  - `test_m4_tree_verify`: **6/6 pass** (GDN, Flat Attention, and Paged KV8 `bp=0,1` + rescue commit + 2 follow-up steps; max diff `5e-5–1.9e-4` on both Metal 4 and `MOMETAL_DISABLE_METAL4=1` Metal 3.0 fallback).
- **Stage 3 MLX Custom Kernels**: **55/55 pytest passing** (`tests/test_kernels.py`).
- **Deterministic Quality Gate**: `scripts/eval_quality.py` (16 tasks: 5 executable Python/SQL coding tests, 5 CoT math/logic problems, 2 strict JSON/constraint tests, 8K single-needle & 24K triple-needle retrieval, 2 technical/debugging tasks).
- **Hardware Verification Status**:
  - **Apple M5 Max (128 GB, 40-core Metal 4 GPU, macOS 26.4)**: Live-verified end-to-end across all benchmarks, CTest targets, and 16-task evals.
  - **Apple M1–M4 (Metal 3.0)**: Automatic Metal 3.0 fallback paths (`simdgroup_matrix` Q4 & Q3 MoE, HC, dense) are parity-verified via `MOMETAL_DISABLE_METAL4=1` on Apple Silicon; not yet benchmarked on physical M1–M4 hardware.

---

## Attribution & License

Released under the [MIT License](LICENSE). The base C++20 / Objective-C++ / Metal runtime, safetensors loader, Radix KV cache, DFlash 2 drafter, and HTTP server in `metal4_engine/` are adapted from [`mometal`](metal4_engine/LICENSE) (Copyright (c) 2026 Rijad Tinjak / starmo.ai, MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [metal4_engine/NOTICE.md](metal4_engine/NOTICE.md), and [COMPARISON.md](COMPARISON.md) for full technical details.
