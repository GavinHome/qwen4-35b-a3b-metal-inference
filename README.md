# Qwen4-35B-A3B Metal Inference Engine (Apple Silicon)

Hardware-agnostic Apple Silicon inference launcher, benchmark suite, and deterministic quality gate for **`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`** powered by native **`llama.cpp` (Metal 4 / Metal 3)** with built-in **Multi-Token Prediction (MTP)** speculative decoding.

Empirically tuned on an **Apple M5 Max (40-core GPU, 18 CPU cores, 128 GB unified RAM)** — see [COMPARISON.md](COMPARISON.md) for the full 14-run Before → After benchmark and quality matrix.

## Headline Results (M5 Max 128 GB, under active GPU multitasking)

| Profile | Config | 1-Stream Decode | 4x Concurrent | RSS | Quality Gate |
|---|---|---:|---:|---:|---|
| **BEFORE Baseline** | `UD-Q8_K_XL`, `llama-server` defaults | 18.40 tok/s | 40.24 tok/s | 43.88 GB | 7/10 |
| **AFTER (`--mode quality`)** | `UD-Q8_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, `MTP d=3` | **23.05 tok/s (+25.3%)** | 32.41 tok/s | 62.04 GB | 7/10 |
| **AFTER (`--mode fast` — Recommended)** | `UD-Q4_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, `MTP d=3` | **30.58 tok/s (+66.2%)** | 39.15 tok/s | **37.84 GB** | **8/10** |
| **Batch / Multi-User (`--mtp off`)** | `UD-Q6_K_XL`, `PLE cpu`, `FA on`, `Q8` KV, `MTP off` | 26.35 tok/s | **45.33 tok/s** | 52.56 GB | 7/10 |

> **Recommendation**: Use **`--mode fast` (`UD-Q4_K_XL` + MTP `d=3`)** for interactive single-user work (+66.2% faster than Q8 baseline, 8/10 quality gate, 37.8 GB RAM). Use **`--mode quality` (`UD-Q8_K_XL` + MTP `d=3`)** for maximum precision. Pass **`--mtp off`** when serving 4+ concurrent requests.

---

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4 / M5, 32 GB to 512 GB unified RAM)
- `llama.cpp >= 1.1.1` (`brew install llama.cpp` or `brew upgrade llama.cpp`)
- Python 3.10+ (standard library only for launching/benchmarking; `huggingface_hub` for downloading weights)

## Quick Start

### 1. Inspect Hardware & Recommended Profile

```bash
python3 scripts/detect_mac.py --mode fast
```

| Unified RAM Tier | `--mode quality` | `--mode balanced` | `--mode fast` | Per-Slot Context |
|---|---|---|---|---|
| **128 GB+ (Max / Ultra)** | `UD-Q8_K_XL` (62.3 GB) | `UD-Q6_K_XL` (52.2 GB) | `UD-Q4_K_XL` (36.2 GB) | 32K × 4 slots (`-c 131072 -np 4`) |
| **64 GB (Pro / Max)** | `UD-Q6_K_XL` (52.2 GB) | `UD-Q4_K_XL` (36.2 GB) | `UD-Q4_K_XL` (36.2 GB) | 32K × 2 slots (`-c 65536 -np 2`) |
| **32–48 GB (Base / Pro)** | `UD-Q4_K_XL` (36.2 GB) | `UD-Q3_K_XL` (30.1 GB) | `UD-Q3_K_XL` (30.1 GB) | 16K × 1 slot (`-c 16384 -np 1`) |

### 2. Download Weights (Stored Outside Git)

```bash
hf download SC117/Qwen4-35B-A3B-abliterated-UD-GGUF \
  --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
  --local-dir ~/models/Qwen4-35B-A3B-abliterated-UD-GGUF
```

*(All Shard-1 files in `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` already embed the Qwen4 MTP layer — no extra patching is required.)*

### 3. Launch OpenAI-Compatible Server

```bash
# Recommended interactive mode (UD-Q4_K_XL + PLE CPU + FA on + Q8 KV + MTP d=3)
python3 scripts/launch.py --mode fast --port 8088

# Maximum quality mode (UD-Q8_K_XL + MTP d=3)
python3 scripts/launch.py --mode quality --port 8088

# Add multimodal vision support (mmproj-BF16.gguf) or run detached
python3 scripts/launch.py --mode fast --vision --background --port 8088

# High-concurrency batch mode (disable MTP for 4+ parallel streams)
python3 scripts/launch.py --mode balanced --mtp off --port 8088
```

API endpoint: `http://127.0.0.1:8088/v1/chat/completions`

---

## Reproducing Benchmarks & Quality Gate

```bash
# Run a full isolated server lifecycle: launch -> benchmark -> 10-task quality eval -> shutdown
python3 scripts/sweep.py --name my_test --port 8088 --eval -- \
  --quant UD-Q4_K_XL --ple cpu --kv-cache q8_0 --flash-attn on --mtp on --draft-max 3 --ctx 131072 --parallel 4

# Regenerate comparison Markdown table from results/*.json
python3 scripts/compare_runs.py
```

## Repo Layout

- `scripts/detect_mac.py` — Apple Silicon hardware probe & RAM-tiered profile recommender
- `scripts/launch.py` — One-command `llama-server` (and optional `mlx_lm.server`) launcher
- `scripts/benchmark.py` — Streaming 1-stream decode, warm TTFT, uncached 4K/12K prefill, 4x concurrent aggregate, RSS & MTP acceptance bench
- `scripts/eval_quality.py` — 10-task deterministic (`temp=0, seed=42`) quality gate (coding with execution, math, logic, strict JSON, constraints, 8K needle, technical)
- `scripts/sweep.py` — Clean server start/health/bench/eval/teardown runner
- `scripts/compare_runs.py` — Markdown comparison table generator
- `results/` — Committed JSON benchmark & quality artifacts from all 14 runs
- `COMPARISON.md` — Detailed Before → After analysis and knob-by-knob findings
