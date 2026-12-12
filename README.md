# Qwen4-35B-A3B Metal 4 Inference Engine

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%E2%80%93M5%2B-0d1117?logo=apple&logoColor=white)](https://developer.apple.com/metal/)
[![Metal 4 NAX](https://img.shields.io/badge/Metal%204.0-NAX%20%2B%20M3%20Fallback-3fb950)](metal4_engine/)
[![Tests](https://img.shields.io/badge/CTest-24%2F24%20Pass-58a6ff)](metal4_engine/tests/)
[![Quality Gate](https://img.shields.io/badge/16--Task%20Eval-15%2F16%20Pass-bc8cff)](scripts/eval_quality.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-f0883e)](LICENSE)

Native **C++20 / Objective-C++ / Metal 4.0 NAX** inference engine (`qwen4-metal4`) for **`Qwen4-35B-A3B`** on Apple Silicon, featuring double-buffered `BK=32` Metal 4.0 Neural Accelerator (`mpp::tensor_ops::matmul2d`) prefill, an **89.5%-bus-utilized** Group-64 `R=4` LM head (`550 GB/s`), RadixArk **DFlash 2** speculative decoding, and quality-gated **Mixed-Precision 3-Bit Routed MoE** — with automatic Metal 3.0 fallback on M1–M4 Macs and optional MLX / `llama.cpp` backends.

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
| **Stage 5 Lossless 4-bit + DF2** *(Recommended)* | **257.2 tok/s** (`3.89 ms/tok`) | 317.5 *(471.2)* | 71.1 ms | 2,475 / 2,200 tok/s | **205.6** | 3.5 GB | **15/16 (`23.9s`, 1.55x)** |
| **Stage 5 Mixed-Q3 + DF2** *(`gate+up` Q3, 15.6 GB)* | 234.6 tok/s* *(+23.5% CLI)* | 305.8 *(**507.8**)* | **63.2 ms** | 1,927* / 1,542* tok/s | 157.0* | **3.5 GB** *(2.5 plain)* | **15/16** |

*\*Measured with an active display WebGPU renderer; same-session direct CLI DFlash2 is `+23.5%` faster than Q4 (`182.5` vs `147.8 tok/s`), and the full-routed-Q3 ablation (`14.4 GB`) reaches `202.4 tok/s` plain CLI peak (`4.94 ms/tok`), `350.6 tok/s` CLI DF2, and `613.1 tok/s` HTTP coding peak. Full breakdown & raw JSONs in [COMPARISON.md](COMPARISON.md).*

---

## Quickstart

### 1. Build & Verify `qwen4-metal4`

```bash
# Requires Xcode Command Line Tools (macOS 15+ for Metal 3, macOS 26+ on M5+ for Metal 4.0 NAX)
cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build metal4_engine/build -j --target qwen4-metal4 test_m4_moe_parity test_m4_moe_q3_parity
ctest --test-dir metal4_engine/build --output-on-failure
```

### 2. Download Weights (Not Bundled)

```bash
# Target 4-bit MLX affine checkpoint (~18.2 GB mmap) + RadixArk DFlash 2 drafter
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2

# Optional: Generate the quality-gated Mixed-Q3 checkpoint (15.62 GB mmap = -14% weights, pure Python + NumPy)
pip install -r requirements.txt
python3 scripts/quantize_mixed_moe.py \
  --src ~/models/Qwen4-35B-A3B-4bit \
  --dst ~/models/Qwen4-35B-A3B-Mixed-Q3MoE \
  --keep-down-q4
```

### 3. One-Line Launch Commands (OpenAI API at `http://127.0.0.1:8089/v1`)

```bash
# 100% Lossless 4-bit + DFlash 2 Winner (257.2 tok/s HTTP median, 313.2 tok/s CLI, 15/16 in 23.9s, 3.5 GB RSS)
python3 scripts/launch.py --engine metal4 --port 8089

# Quality-Gated Mixed-Q3 Routed MoE + DFlash 2 (15.62 GB mmap, 63.2 ms TTFT, 507.8 tok/s coding, 15/16)
python3 scripts/launch.py --engine metal4 --mixed-q3 --port 8089

# Plain M=1 Decode without speculation (182.2 tok/s, 2.6 GB RSS; add --mixed-q3 for 2.5 GB RSS)
python3 scripts/launch.py --engine metal4 --no-dflash --port 8089

# Optional alternative backends
python3 scripts/launch.py --engine mlx --fused-kernels --spec-type draft-dflash2 --dflash-quant-bits 8 --draft-max 4 --port 8088
python3 scripts/launch.py --engine llamacpp --mode fast --port 8088
```

Check detected hardware capabilities and Metal 4 NAX / Mixed-Q3 readiness at any time:

```bash
python3 scripts/detect_mac.py
```

---

## Architecture & Efficiency Pareto

<p align="center">
  <img src="assets/architecture_pareto.png" alt="Efficiency Pareto and Apple Silicon Auto-Routing Architecture" width="100%">
</p>

### Key Metal 4.0 NAX & Stage 5 Optimizations

- **Double-Buffered `BK=32` Metal 4.0 NAX Prefill** (`m4_moe.metal`, `m4_moe_q3.metal`, `m4_hc.metal`, `m4_matmul.metal`): Ping-pong shared-memory staging (`16 KB` TG memory) overlaps weight load/dequant with `mpp::tensor_ops::matmul2d` NAX tiles across MoE, HyperConnections, and dense GDN/Attention projections (+38–62% prefill over `mometal`).
- **89.5%-Bus-Utilized Group-64 `R=4` LM Head** (`tfc_lin_gemv1_argmax_g64_r4` in `tfc_linear.metal`): 16 rows/TG with one complete 64-weight group per lane halves scale/bias/activation traffic, dropping the 248K LM head to **`0.52 ms` (`550 GB/s`)** and M=1 GPU sum from `6.34 → 5.57 ms` (`-12.1%`).
- **2-CB Early Flush + IMP-Cached `ComputePass`** (`qwen4_forward.mm`, `qwen4_moe.mm`, `qwen4_branches.mm`): Flushes CB #0 after layer 2 (`~0.02 ms`) to overlap GPU execution with CPU command encoding and eliminates `>1,000` `objc_msgSend` calls per token.
- **Speculative Decoding Pipeline** (`qwen4_spec.mm`, `dyn_horizon.hpp`): `MTLDispatchTypeSerial` draft CB (eliminates ~40 barriers), adaptive 65K draft vocab (`-33%` head DRAM with lossless 248K BitScreen fallback), and streak-adaptive `DynHorizon` (`3.01 → 3.16 tok/round`).
- **Mixed-Precision lo16/hi16 3-Bit Routed MoE** (`mometal_q3.h`, `tfc_moe_q3.metal`, `m4_moe_q3.metal`, `scripts/quantize_mixed_moe.py`): 32-bit aligned `q3_ld12` loads, 4-way independent FMA accumulators, zero-TG-memory decode kernels, per-projection auto-detection in `qwen4_parts.hpp`, and BF16-aware MSE + OLS quantization (`--keep-down-q4` keeps `down_proj` at 4-bit to preserve DFlash 2 residual-stream taps and 15/16 quality on both arms).

---

## Verification & Hardware Status

- **C++ / Metal Test Suite**: **24/24 CTest targets passing** (13 executed, 11 fixture-skipped, 0 failed), including:
  - `test_m4_moe_parity`: **12/12 pass** (Q4 decode `M=1..8` bit-exact + NAX MoE/HC prefill `M=128, 256`).
  - `test_m4_moe_q3_parity`: **20/20 pass** (full Q3, mixed `gate+up` Q3 / `down` Q4, grouped GEMV `M=32`, Metal 4.0 NAX, and `MOMETAL_DISABLE_METAL4=1` Metal 3.0 fallback; max diff `0.000002–0.000118`).
- **Stage 3 MLX Custom Kernels**: **55/55 pytest passing** (`tests/test_kernels.py`).
- **Deterministic Quality Gate**: `scripts/eval_quality.py` (16 tasks: 5 executable Python/SQL coding tests, 5 CoT math/logic problems, 2 strict JSON/constraint tests, 8K single-needle & 24K triple-needle retrieval, 2 technical/debugging tasks).
- **Hardware Verification Status**:
  - **Apple M5 Max (128 GB, 40-core Metal 4 GPU, macOS 26.4)**: Live-verified end-to-end across all benchmarks, CTest targets, and 16-task evals.
  - **Apple M1–M4 (Metal 3.0)**: Automatic Metal 3.0 fallback paths (`simdgroup_matrix` Q4 & Q3 MoE, HC, dense) are parity-verified via `MOMETAL_DISABLE_METAL4=1` on Apple Silicon; not yet benchmarked on physical M1–M4 hardware.

---

## Attribution & License

Released under the [MIT License](LICENSE). The base C++20 / Objective-C++ / Metal runtime, safetensors loader, Radix KV cache, DFlash 2 drafter, and HTTP server in `metal4_engine/` are adapted from [`mometal`](metal4_engine/LICENSE) (Copyright (c) 2026 Rijad Tinjak / starmo.ai, MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [metal4_engine/NOTICE.md](metal4_engine/NOTICE.md), and [COMPARISON.md](COMPARISON.md) for full technical details.
