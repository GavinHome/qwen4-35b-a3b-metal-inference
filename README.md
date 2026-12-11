# Qwen4-35B-A3B Metal 4 Inference Engine (Apple Silicon)

Native **C++20 / Objective-C++ / Metal 4.0 NAX inference engine (`metal4_engine/` → `qwen4-metal4`)** with Stage 5 host/pipeline optimizations, 89.5%-bus-utilized Group-64 `R=4` LM head, and **Mixed-Precision 3-Bit Routed MoE** (plus MLX Metal 4 fused kernels, `llama.cpp` launcher, benchmark harness, and 16-task deterministic quality gate) for **`Qwen4-35B-A3B`** on Apple Silicon.

Empirically engineered and benchmarked on an **Apple M5 Max (40-core Metal 4 GPU `MTLGPUFamilyApple10`, 18 CPU cores, 128 GB unified RAM, 614 GB/s, macOS 26.4)** — with automatic Metal 3.0 fallback on M1–M4 Macs. See [COMPARISON.md](COMPARISON.md) for the complete Stage 0 → Stage 5 matrix, profiling breakdown, and ablations.

## Headline Results (Apple M5 Max 128 GB)

| Engine & Profile | Median Decode | Peak Decode *(Coding)* | Warm TTFT | Prefill 4K | Prefill 12K | 4x Conc Agg | RSS | 16-Task Quality (Wall) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **BEFORE Baseline** (`llama.cpp` `UD-Q8_K_XL`) | 45.78 tok/s | 47.40 tok/s | 285.7 ms | 954.5 tok/s | 1,152.6 tok/s | 105.92 tok/s | 43.29 GB | 15/16 |
| **Stage 0 Best `llama.cpp`** (`UD-Q4_K_XL`, CPU PLE, Q8 KV) | 81.72 tok/s | 88.07 tok/s | 155.0 ms | 812.1 tok/s | 952.9 tok/s | 132.36 tok/s | 37.15 GB | **16/16** |
| **Stage 3 Fused MLX + DF2** (`MXFP4`, 8 Fused Kernels) | 50.44 tok/s | 137.64 tok/s | 66.6 ms | 2,031.4 tok/s | 2,147.1 tok/s | 56.64 tok/s | 26.27 GB | 15/16 (`46.6s`) |
| **Stage 4A `mometal` + DF2** (`4bit` + `DFlash2`, KV8) | 238.69 tok/s | 348.28 tok/s | 71.7 ms | 1,644.8 tok/s | 1,493.4 tok/s | 168.31 tok/s | 3.61 GB | 15/16 (`37.0s`) |
| **Stage 4B `qwen4-metal4` Plain** *(NAX + Aligned-16, 4bit)* | **182.18 tok/s** | **186.38 tok/s** | 67.0 ms | **2,618.9 tok/s** | **2,430.6 tok/s** | 163.39 tok/s | 2.63 GB | 15/16 (`30.44s`) |
| **Stage 4B `qwen4-metal4` + DF2** *(NAX + Aligned-16, 4bit)* | 232.80 tok/s | 336.47 tok/s *(498.6)* | 67.6 ms | 2,513.6 tok/s | 2,417.3 tok/s | **215.04 tok/s** | 3.63 GB | 15/16 (`25.89s`) |
| **Stage 5 Lever 2 Winner (100% Lossless 4-bit + DF2)** | **257.23 tok/s** (`3.89 ms/tok`) | 317.53 tok/s *(471.2)* | 71.1 ms | 2,474.7 tok/s | 2,199.6 tok/s | 205.64 tok/s | 3.54 GB | **15/16 (`23.86s`, #1)** |
| **Stage 5 Lever 3 Mixed-Q3 + DF2** *(`gate+up` Q3, `down` Q4, 15.62 GB)* | 234.61 tok/s* *(+23.5% CLI)* | 305.75 tok/s* *(**507.8**)* | **63.2 ms** | 1,927.3 tok/s* | 1,541.5 tok/s* | 157.03 tok/s* | **3.51 GB** *(2.49 plain)* | **15/16 (`31.63s`*)** |

*\*Measured with active MacBook display / WebGPU renderer; same-session direct CLI DFlash2 is `+23.5%` faster than Q4 (and full-routed-Q3 ablation reaches `202.4 tok/s` plain CLI peak / `350.6 tok/s` DF2 CLI / `613.1 tok/s` HTTP coding peak).*

---

## Quick Start

### 1. Build & Test `qwen4-metal4` (Metal 4.0 NAX on M5+, automatic Metal 3.0 fallback on M1–M4)

```bash
cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build metal4_engine/build -j --target qwen4-metal4 test_m4_moe_parity test_m4_moe_q3_parity
ctest --test-dir metal4_engine/build --output-on-failure
```

### 2. Winning One-Line Launch Commands

```bash
# Stage 5 Lossless 4-bit Winner (257.2 tok/s HTTP median, 313.2 tok/s CLI, 15/16 in 23.9s, 3.54 GB RSS)
python3 scripts/launch.py --engine metal4 --port 8089

# Stage 5 Lever 3 Quality-Gated Mixed-Q3 MoE (15.62 GB mmap = -14% weights, 63.2 ms TTFT, 507.8 tok/s code, 15/16)
python3 scripts/launch.py --engine metal4 --mixed-q3 --port 8089
```

Generate the quality-gated Mixed-Q3 checkpoint (`gate+up` Q3, `down`+shared+dense Q4, pure Python + NumPy):

```bash
python3 scripts/quantize_mixed_moe.py --src ~/models/Qwen4-35B-A3B-4bit --dst ~/models/Qwen4-35B-A3B-Mixed-Q3MoE --keep-down-q4 --workers 7
```

Other modes:

```bash
# Stage 5 Plain M=1 Decode (100% lossless 4-bit: 182.1 tok/s, 2.62 GB RSS)
python3 scripts/launch.py --engine metal4 --no-dflash --port 8089

# Stage 5 Plain M=1 Decode (Mixed-Q3: 2.49 GB RSS, 64.9 ms TTFT)
python3 scripts/launch.py --engine metal4 --mixed-q3 --no-dflash --port 8089

# Stage 3 Native MLX MXFP4 + 8 Fused Metal 4 Kernels + DFlash2
python3 scripts/launch.py --engine mlx --fused-kernels --spec-type draft-dflash2 --dflash-quant-bits 8 --draft-max 4 --port 8088

# Stage 0/1 llama.cpp (UD-Q4_K_XL, 16/16 quality)
python3 scripts/launch.py --engine llamacpp --mode fast --port 8088
```

API endpoint: `http://127.0.0.1:8089/v1/chat/completions`

### 3. Hardware Detection (`scripts/detect_mac.py`)

```bash
python3 scripts/detect_mac.py
```

- **M5+ (`MTLGPUFamilyApple10`, Metal 4)**: Automatically enables double-buffered `BK=32` Metal 4.0 NAX (`m4_moe_m40`, `m4_moe_q3_m40`, `m4_hc_m40`, `m4_matmul_m40`) and prefers pure GPU NAX prefill over CoreML FP16 ANE.
- **M1–M4 (Metal 3)**: Automatically falls back to compiled Metal 3.0 kernels (including Q3 MoE) with zero configuration changes.

---

## Repo Layout

- `metal4_engine/` — Native C++20/ObjC++/Metal 4.0 NAX inference engine (`qwen4-metal4`, MIT-attributed to `tinjakr/mometal` in `metal4_engine/NOTICE.md`)
  - `shaders/core/mometal_q3.h` — Fast lo16/hi16 3-bit affine (`gs=64`) 32-bit aligned unpack, 4-way ILP dot-product, and NAX dequant helpers
  - `shaders/tfc/tfc_moe_q3.metal` — High-occupancy zero-TG-memory Q3 decode + Metal 3.0 fallback prefill (M1–M5)
  - `shaders/m4_moe_q3.metal` — Double-buffered `BK=32` Metal 4.0 NAX Q3 MoE prefill (Apple10/M5+)
  - `shaders/m4_{moe,hc,matmul}.metal` — Double-buffered `BK=32` Metal 4.0 NAX Q4 prefill
  - `shaders/tfc/tfc_{moe,q4dec,linear}.metal` — Aligned-16 decode + Group-64 `R=4` LM head (`89.5%` bus utilization)
  - `tests/test_m4_moe_parity.mm` & `tests/test_m4_moe_q3_parity.mm` — 32 total GPU parity sub-tests across Q4, full-Q3, mixed-Q3, Metal 3.0 fallback, and Metal 4.0 NAX
- `scripts/quantize_mixed_moe.py` — Pure-Python/NumPy BF16-aware MSE-optimal + OLS routed-MoE Q3 converter
- `scripts/detect_mac.py` & `scripts/launch.py` — Hardware detector & unified `--engine metal4 [--mixed-q3]|llamacpp|mlx` launcher
- `scripts/benchmark.py` & `scripts/eval_quality.py` — OpenAI HTTP benchmark & 16-task deterministic v2 quality gate
- `results/` — Committed JSON benchmark & quality artifacts across Stages 0 → 5
- `COMPARISON.md` — Complete head-to-head results and optimization breakdown
