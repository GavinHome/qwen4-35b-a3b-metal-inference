# Qwen4-35B-A3B Metal Inference Engine (Apple Silicon)

Hardware-agnostic Apple Silicon inference launcher, benchmark suite, and deterministic quality gate for **`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`** powered by native **`llama.cpp` (Metal 4 / Metal 3)** with quant-aware **Multi-Token Prediction (MTP)** speculative decoding.

Empirically tuned on an **Apple M5 Max (40-core GPU Metal 4, 18 CPU cores, 128 GB unified RAM)** — see [COMPARISON.md](COMPARISON.md) for the full clean idle-GPU and GPU-contended benchmark & quality matrices.

## Headline Results (Clean Idle M5 Max 128 GB)

| Profile | Config | 1-Stream Decode | Warm TTFT | 4x Concurrent | RSS | Quality Gate |
|---|---|---:|---:|---:|---:|---|
| **BEFORE Baseline** | `UD-Q8_K_XL`, `llama-server` defaults | 45.78 tok/s | 285.7 ms | 105.92 tok/s | 43.29 GB | 7/10 |
| **AFTER (`--mode quality`)** | `UD-Q8_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, **MTP `d=3`** | **77.85 tok/s (+70.1%)** | 220.5 ms | 104.34 tok/s | 61.74 GB | 7/10 |
| **AFTER (`--mode fast` — Fastest)** | `UD-Q4_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, `MTP off` | **81.72 tok/s (+78.5%)** | **155.0 ms** | 132.36 tok/s | **37.15 GB** | **8/10** |
| **Batch / Multi-User (`--mode balanced --mtp off`)** | `UD-Q6_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, `MTP off` | 60.31 tok/s | 200.5 ms | **135.22 tok/s** | 51.83 GB | 7/10 |

> **Recommendation**:
> - **Fastest overall + lowest RAM**: `--mode fast` (`UD-Q4_K_XL`, MTP off) → **81.72 tok/s**, **155 ms TTFT**, **37.2 GB RSS**, **8/10 quality**.
> - **Best full-precision Q8**: `--mode quality` (`UD-Q8_K_XL` + native MTP `d=3`) → **77.85 tok/s (+70.1% over Q8 baseline)** — nearly as fast as Q4 at full 8-bit fidelity!

---

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5, 32 GB to 512 GB unified RAM)
- `llama.cpp >= 1.1.1` (`brew install llama.cpp` or `brew upgrade llama.cpp`)
- Python 3.10+ (standard library only for launching/benchmarking; `huggingface_hub` for downloading weights)

## Quick Start

### 1. Inspect Hardware & Recommended Profile

```bash
python3 scripts/detect_mac.py --mode quality
python3 scripts/detect_mac.py --mode fast
```

| Unified RAM Tier | `--mode quality` (MTP `d=3`) | `--mode balanced` (MTP `d=3`) | `--mode fast` (MTP off) | Per-Slot Context |
|---|---|---|---|---|
| **128 GB+ (Max / Ultra)** | `UD-Q8_K_XL` (62.3 GB) | `UD-Q6_K_XL` (52.2 GB) | `UD-Q4_K_XL` (36.2 GB) | 32K × 4 slots (`-c 131072 -np 4`) |
| **64 GB (Pro / Max)** | `UD-Q6_K_XL` (52.2 GB) | `UD-Q4_K_XL` (36.2 GB) | `UD-Q4_K_XL` (36.2 GB) | 32K × 2 slots (`-c 65536 -np 2`) |
| **32–48 GB (Base / Pro)** | `UD-Q4_K_XL` (36.2 GB) | `UD-Q3_K_XL` (30.1 GB) | `UD-Q3_K_XL` (30.1 GB) | 16K × 1 slot (`-c 16384 -np 1`) |

### 2. Download Weights (Stored Outside Git)

```bash
hf download SC117/Qwen4-35B-A3B-abliterated-UD-GGUF \
  --include "UD-Q8_K_XL/*" "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
  --local-dir ~/models/Qwen4-35B-A3B-abliterated-UD-GGUF
```

*(All Shard-1 files in `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` already embed the Qwen4 MTP layer — no extra patching is required.)*

### 3. Launch OpenAI-Compatible Server

```bash
# Fastest overall (UD-Q4_K_XL, 81.7 tok/s, 37.2 GB RSS)
python3 scripts/launch.py --mode fast --port 8088

# Full-precision Q8 with native MTP d=3 (UD-Q8_K_XL, 77.9 tok/s, 61.7 GB RSS)
python3 scripts/launch.py --mode quality --port 8088

# Add multimodal vision support (mmproj-BF16.gguf) or run detached
python3 scripts/launch.py --mode quality --vision --background --port 8088

# Max 4x concurrent throughput (UD-Q6_K_XL, 135.2 tok/s agg)
python3 scripts/launch.py --mode balanced --mtp off --port 8088
```

API endpoint: `http://127.0.0.1:8088/v1/chat/completions`

---

## Reproducing Benchmarks & Quality Gate

```bash
python3 scripts/sweep.py --name my_test --port 8088 --eval -- \
  --quant UD-Q8_K_XL --ple cpu --kv-cache q8_0 --flash-attn on --mtp on --draft-max 3 --ctx 131072 --parallel 4

python3 scripts/compare_runs.py
```

## Repo Layout

- `scripts/detect_mac.py` — Apple Silicon hardware probe & RAM-tiered quant/MTP recommender
- `scripts/launch.py` — One-command `llama-server` (and optional `mlx_lm.server`) launcher
- `scripts/benchmark.py` — Streaming 1-stream decode, warm TTFT, uncached 4K/12K prefill, 4x concurrent aggregate, RSS & MTP acceptance bench
- `scripts/eval_quality.py` — 10-task deterministic (`temp=0, seed=42`) quality gate
- `scripts/sweep.py` — Clean server start/health/bench/eval/teardown runner
- `scripts/compare_runs.py` — Markdown comparison table generator
- `results/` — Committed JSON benchmark & quality artifacts (idle-GPU + contended sweeps)
- `COMPARISON.md` — Detailed Before → After analysis and knob-by-knob findings
