# Qwen4-35B-A3B Metal 4 Inference Engine (Apple Silicon)

Native **C++20 / Objective-C++ / Metal 4.0 NAX inference engine (`metal4_engine/` → `qwen4-metal4`)** plus MLX Metal 4 fused kernels, `llama.cpp` launcher, benchmark harness, and 16-task deterministic quality gate for **`Qwen4-35B-A3B`** on Apple Silicon.

Empirically engineered and benchmarked on an **Apple M5 Max (40-core Metal 4 GPU `MTLGPUFamilyApple10`, 18 CPU cores, 128 GB unified RAM, 614 GB/s, macOS 26.4)** — with automatic Metal 3.0 fallback on M1–M4 Macs. See [COMPARISON.md](COMPARISON.md) for the complete Stage 0 → Stage 4B head-to-head matrix and Metal 4 NAX profiling breakdown.

## Headline Results (Idle Apple M5 Max 128 GB)

| Engine & Profile | Median Decode | Peak Decode | Warm TTFT | Prefill 4K | Prefill 12K | 4x Conc Agg | RSS | 16-Task Quality (Wall) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **BEFORE Baseline** (`llama.cpp` `UD-Q8_K_XL`) | 45.78 tok/s | 47.40 tok/s | 285.7 ms | 954.5 tok/s | 1,152.6 tok/s | 105.92 tok/s | 43.29 GB | 15/16 |
| **Stage 0 Best `llama.cpp`** (`UD-Q4_K_XL`, CPU PLE, Q8 KV) | 81.72 tok/s | 88.07 tok/s | 155.0 ms | 812.1 tok/s | 952.9 tok/s | 132.36 tok/s | 37.15 GB | **16/16** |
| **Stage 3 Fused MLX + DF2** (`MXFP4`, 8 Fused Kernels) | 50.44 tok/s | 137.64 tok/s | **66.6 ms** | 2,031.4 tok/s | 2,147.1 tok/s | 56.64 tok/s | 26.27 GB | 15/16 (`46.6s`) |
| **Stage 4A `oMLX 0.8.6rc1` + DF2** (`4bit` + `DFlash2`) | 114.14 tok/s | 122.41 tok/s | 81.4 ms | 2,132.1 tok/s | **2,563.5 tok/s** | 105.41 tok/s | 19.34 GB | 15/16 (`26.1s`) |
| **Stage 4A `mometal` Plain** (`4bit`, KV8, GPU-only) | 176.92 tok/s | 185.53 tok/s | 71.8 ms | 1,895.2 tok/s | 1,864.9 tok/s | 161.46 tok/s | 2.70 GB | 15/16 (`36.2s`) |
| **Stage 4A `mometal` + DF2** (`4bit` + `DFlash2`, KV8) | **238.69 tok/s** | 348.28 tok/s | 71.7 ms | 1,644.8 tok/s | 1,493.4 tok/s | 168.31 tok/s | 3.61 GB | 15/16 (`37.0s`) |
| **Stage 4B `qwen4-metal4` Plain** *(Metal 4 NAX + Aligned-16)* | **182.18 tok/s** (`5.49 ms/tok`) | **186.38 tok/s** (`5.37 ms/tok`) | 67.0 ms | **2,618.9 tok/s** | **2,430.6 tok/s** | 163.39 tok/s | **2.63 GB** | 15/16 (`30.4s`) |
| **Stage 4B `qwen4-metal4` + DF2** *(Metal 4 NAX + Aligned-16 + DFlash2)* | 232.80 tok/s (`4.29 ms/tok`) | **336.47 tok/s** *(498.6 tok/s code)* | 67.6 ms | **2,513.6 tok/s** | **2,417.3 tok/s** | **215.04 tok/s** | 3.63 GB | **15/16 (`25.9s`, #1)** |

---

## Quick Start

### 1. Build `qwen4-metal4` (Metal 4.0 NAX on M5+, automatic Metal 3.0 fallback on M1–M4)

```bash
cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build metal4_engine/build -j --target qwen4-metal4 test_m4_moe_parity
ctest --test-dir metal4_engine/build --output-on-failure
```

### 2. Winning One-Line Launch Command

```bash
# Stage 4B Winner: Native Metal 4.0 NAX + Aligned-16 + RadixArk DFlash2 + KV8 (up to 498.6 tok/s code, 2,514 tok/s 4K prefill, 215 tok/s 4x conc, 3.63 GB RSS)
python3 scripts/launch.py --engine metal4 --port 8089
```

Other modes:

```bash
# Stage 4B Plain M=1 Decode (182.2 tok/s median / 186.4 tok/s peak, 2,619 tok/s 4K prefill, 2.63 GB RSS)
python3 scripts/launch.py --engine metal4 --no-dflash --port 8089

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

- **M5+ (`MTLGPUFamilyApple10`, Metal 4)**: Automatically precompiles and enables double-buffered `BK=32` Metal 4.0 NAX (`m4_moe_m40`, `m4_hc_m40`, `m4_matmul_m40`) and prefers pure GPU NAX prefill over CoreML FP16 ANE.
- **M1–M4 (Metal 3)**: Automatically falls back to compiled Metal 3.0 kernels with zero configuration changes.

---

## Repo Layout

- `metal4_engine/` — Stage 4B native C++20/ObjC++/Metal 4.0 NAX inference engine (`qwen4-metal4`, MIT-attributed to `tinjakr/mometal` in `metal4_engine/NOTICE.md`)
  - `shaders/m4_moe.metal` — Double-buffered `BK=32` Metal 4.0 NAX MoE prefill (`GUT64`, `DNT64`, `GUT32`, `DNT32`, BF16 `ROUTERT`)
  - `shaders/m4_hc.metal` — Double-buffered `BK=32` Metal 4.0 NAX HyperConnections prefill (`HC_DOWN_T`, `HC_UP_T`)
  - `shaders/m4_matmul.metal` — Double-buffered `BK=32` Metal 4.0 NAX dense Q4 prefill
  - `shaders/tfc/tfc_{moe,q4dec,linear}.metal` — 128-bit `uint4` aligned (`FC_ALIGNED16`) decode & LM head kernels
  - `tests/test_m4_moe_parity.mm` — 12-case MoE decode (`M=1..8`) + NAX MoE/HC prefill (`M=128/256`) parity suite
- `kernels/metal4_ops.py` & `tests/test_kernels.py` — Stage 3 custom fused MLX Metal 4 kernels (55/55 pytest)
- `scripts/detect_mac.py` — Hardware-agnostic Apple Silicon chip/RAM/Metal 4 NAX detector
- `scripts/launch.py` — Unified `--engine metal4|llamacpp|mlx` launcher
- `scripts/benchmark.py` & `scripts/eval_quality.py` — Identical OpenAI HTTP benchmark & 16-task deterministic v2 quality gate
- `results/` — Committed JSON benchmark & quality artifacts across Stages 0 → 4B
- `COMPARISON.md` — Complete head-to-head results and optimization breakdown
