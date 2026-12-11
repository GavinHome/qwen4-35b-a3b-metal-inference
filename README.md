# Qwen4-35B-A3B Metal 4 Inference Engine (Apple Silicon)

Hardware-agnostic Apple Silicon inference engine, **8 custom fused Metal 4 kernels**, native **MLX DFlash2 block-diffusion speculative decoder**, benchmark harness, and **16-task deterministic quality gate** for **`Qwen4-35B-A3B`**.

Empirically engineered and benchmarked on an **Apple M5 Max (40-core Metal 4 GPU, 18 CPU cores, 128 GB unified RAM, 614 GB/s)** — see [COMPARISON.md](COMPARISON.md) for the full Stage 0 → Stage 3 benchmark matrix and profiling breakdown.

## Headline Results (Idle Apple M5 Max 128 GB)

| Engine & Profile | Peak Decode (Code/Think) | Median Decode (No-Think) | Warm TTFT | 12K Prefill | 4x Conc Agg | RSS | Quality Gate (16 tasks) |
|---|---:|---:|---:|---:|---:|---:|---|
| **BEFORE Baseline** (`llama.cpp` `UD-Q8_K_XL` defaults) | 45.78 tok/s | 45.78 tok/s | 285.7 ms | 1,152.6 tok/s | 105.92 tok/s | 43.29 GB | 15/16 (93.8%) |
| **Stage 0 Best Plain** (`llama.cpp` `UD-Q4_K_XL`, CPU PLE, Q8 KV) | 88.07 tok/s | **81.72 tok/s** | 155.0 ms | 952.9 tok/s | 132.36 tok/s | 37.15 GB | **16/16 (100%)** |
| **Stage 1 Best 3-bit / Batch** (`llama.cpp` `SC117 GSQ-RCO IQ3_XXS` + DFlash2) | 123.05 tok/s | 52.65 tok/s | 201.4 ms | 1,050.0 tok/s | **136.66 tok/s** *(no-spec)* | 40.47 GB | **16/16 (100%)** |
| **Stage 3 Winner (`--engine mlx --fused-kernels --spec-type draft-dflash2`)** | **137.64 tok/s (3.01×)** | 62.91 tok/s (`n=4`) | **66.6 ms (4.3×↓)** | **2,205.1 tok/s (1.91×)** | 68.24 tok/s *(plain)* | **26.27 GB** | **15/16 (93.8%)** *(16/16 stock DF2)* |

> **Which launch command should you pick?**
> - **Fastest interactive coding / reasoning / long-context & lowest RAM (26 GB, 67 ms TTFT, 2,205 tok/s prefill, up to 137.6 tok/s decode)**: Stage 3 MLX Metal 4 + Fused Kernels + DFlash2 (`n=4` balanced or `n=7` peak).
> - **Fastest non-thinking prose decode (81.7 tok/s steady) & 100% quality**: `llama.cpp` `--mode fast` (`UD-Q4_K_XL`, MTP off).
> - **Fastest 4x multi-user batching (136.7 tok/s agg) & 100% quality**: `llama.cpp` `--quant GSQ-RCO-IQ3_XXS --spec-type none`.

---

## Quick Start

### 1. Recommended Launch Commands

```bash
# 1) Stage 3 Winner: Native MLX MXFP4 + 8 Fused Metal 4 Kernels + DFlash2 (n=4 balanced, up to 129 tok/s, 2205 tok/s prefill, 69ms TTFT)
python3 scripts/launch.py --engine mlx --fused-kernels --spec-type draft-dflash2 --dflash-quant-bits 8 --draft-max 4 --port 8088

# 2) Stage 3 Peak Coding/Thinking Burst (n=7, up to 137.6 tok/s, 66.6ms TTFT)
python3 scripts/launch.py --engine mlx --fused-kernels --spec-type draft-dflash2 --dflash-quant-bits 8 --draft-max 7 --port 8088

# 3) Stage 3 Plain MLX MXFP4 + Fused Metal 4 Kernels (80.4 tok/s direct / 69.5 HTTP, 25.5 GB RSS)
python3 scripts/launch.py --engine mlx --fused-kernels --port 8088

# 4) llama.cpp Best All-Round Plain (UD-Q4_K_XL, 81.7 tok/s steady prose, 132.4 tok/s 4x conc, 16/16 quality)
python3 scripts/launch.py --engine llamacpp --mode fast --port 8088

# 5) llama.cpp Max Quality 8-bit + Native MTP (UD-Q8_K_XL, 77.9 tok/s, 15/16 quality)
python3 scripts/launch.py --engine llamacpp --mode quality --port 8088

# 6) llama.cpp SC117 GSQ-RCO IQ3_XXS + DFlash2 (123.1 tok/s peak coding, 16/16 quality)
python3 scripts/launch.py --engine llamacpp --quant GSQ-RCO-IQ3_XXS --ple cpu --kv-cache f16 --spec-type draft-dflash2 --draft-max 4 --port 8088
```

API endpoint: `http://127.0.0.1:8088/v1/chat/completions`

### 2. Setup & Tests

```bash
# Install llama.cpp >= 1.1.1 (Metal 4)
brew upgrade llama.cpp

# Set up MLX Metal 4 virtual environment
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python mlx "git+https://github.com/ml-explore/mlx-lm.git" tiktoken pytest huggingface_hub

# Run all 55 numerical equivalence unit tests for the 8 custom fused Metal 4 kernels
PYTHONPATH=. .venv/bin/pytest -v tests/test_kernels.py
```

### 3. Hardware-Agnostic Tiering (`scripts/detect_mac.py`)

```bash
python3 scripts/detect_mac.py --mode fast
```

- **M5+ (Metal 4)**: Automatically enables MXFP4 + Stage 3 custom fused Metal 4 kernels (`has_metal4 = True`).
- **M1–M4 (Metal 3)**: Clean automatic fallback to `llama.cpp` (`UD-Q4_K_XL` / `GSQ-RCO-IQ3_XXS` / `UD-Q3_K_XL`) or standard MLX (`--engine mlx`).

---

## Repo Layout

- `kernels/metal4_ops.py` — 8 custom fused Metal 4 kernels (`mx.fast.metal_kernel`) + 4 bit-exact weight-level projection fusions (`GDN qkvzba`, `Attn qkvi`, `SharedMLP`, `SwitchGLU gate+up`)
- `tests/test_kernels.py` — 55 strict numerical equivalence & mid-step GDN rollback unit tests (`pytest`)
- `scripts/mlx_server.py` — Native Apple Silicon MLX Metal 4 OpenAI-compatible server with dedicated single-thread `GPUWorker`
- `scripts/mlx_dflash2.py` — Bit-exact native MLX `RadixArk/Qwen4-35B-A3B-Dflash2` drafter + batched zero-recompute O(1) rollback verify
- `scripts/detect_mac.py` — Hardware-agnostic Apple Silicon chip/RAM/Metal 4 detector & profile recommender
- `scripts/launch.py` — Unified `--engine mlx|llamacpp` launcher
- `scripts/benchmark.py` — Streaming 1-stream decode, warm TTFT, uncached 4K/12K prefill, 4x concurrent aggregate, RSS & spec acceptance
- `scripts/eval_quality.py` — 16-task deterministic v2 quality gate (executed Python/SQL, CoT math/logic, JSON/constraints, 8K & 24K triple-needle, debugging)
- `scripts/sweep.py` & `scripts/compare_runs.py` — Automated sweep runner & comparison table generator
- `results/` — Committed JSON benchmark & quality artifacts across all stages
- `COMPARISON.md` — Full Stage 0 → Stage 3 analysis, kernel microbenchmarks, and bandwidth ceiling audit
