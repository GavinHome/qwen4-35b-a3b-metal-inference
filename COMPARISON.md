# Qwen4-35B-A3B Metal Inference — Before → After Comparison

Empirical benchmark and deterministic quality evaluation of **`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`** on Apple Silicon using native **`llama.cpp 1.1.1` (build 12977, `ggml 1.2.0`, Metal 4)**.

## Test Environment

- **Machine**: `MacBook-Pro-2` — **Apple M5 Max** (`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`, 40-core GPU, `has tensor = true`)
- **CPU**: 18 cores (6 Super cores + 12 Performance cores, 0 E-cores; `-t 12`)
- **Memory**: 128 GB unified RAM (`recommendedMaxWorkingSetSize = 115.4 GB`)
- **Context**: `-c 131072 -np 4` (**32,768 tokens per slot** across 4 parallel slots), uncached prefill (`cache_prompt: false`)
- **GPU State**: Primary table below measured on a **clean 0%-idle GPU** (`Lattice.app` closed). An earlier 14-run sweep under ~58% GPU contention from `Lattice.app` is preserved in `results/` and summarized at the bottom for multitasking reference.

---

## Clean Idle-GPU Benchmark & Quality Matrix (Primary Results)

| Run | Quant | Key Flags | 1-Stream Decode | vs Baseline | Warm TTFT | Prefill ~4K | Prefill ~12K | 4x Conc Agg | MTP Accept | RSS | Quality Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`baseline_q8_idle`** (BEFORE) | `UD-Q8_K_XL` | defaults (`f16` KV, `ple=auto`, `fa=auto`, `mtp=off`) | **45.78 tok/s** | 1.00× | 285.7 ms | 954.50 tok/s | **1152.61 tok/s** | 105.92 tok/s | off | 43.29 GB | **7/10** |
| **`q8_cpu_mtp_d3_idle`** (Quality winner) | `UD-Q8_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, **MTP `d=3`** | **77.85 tok/s** | **1.70× (+70.1%)** | 220.5 ms | 774.12 tok/s | 915.34 tok/s | 104.34 tok/s | 53.5% | 61.74 GB | **7/10** |
| **`q6_no_mtp_idle`** (4x conc winner) | `UD-Q6_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, `mtp=off` | 60.31 tok/s | 1.32× | 200.5 ms | **976.01 tok/s** | 1079.44 tok/s | **135.22 tok/s** | off | 51.83 GB | — |
| `q6_opt_mtp_d3_idle` | `UD-Q6_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, MTP `d=3` | 66.99 tok/s | 1.46× | 181.0 ms | 901.37 tok/s | 962.34 tok/s | 117.65 tok/s | 52.8% | 53.00 GB | **7/10** |
| **`q4_no_mtp_idle`** (Fastest overall) | `UD-Q4_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, **`mtp=off`** | **81.72 tok/s** | **1.79× (+78.5%)** | **155.0 ms** | 812.15 tok/s | 952.93 tok/s | 132.36 tok/s | off | **37.15 GB** | **8/10*** |
| `q4_opt_mtp_d3_idle` | `UD-Q4_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, MTP `d=3` | 69.57 tok/s | 1.52× | 242.7 ms | 851.62 tok/s | 920.82 tok/s | 116.93 tok/s | 56.0% | 38.20 GB | **8/10** |
| `q4_gpu_mtp_d3_idle` | `UD-Q4_K_XL` | `PLE gpu` (`--lazy-mode off`), `FA on`, `Q8` KV, MTP `d=3` | 66.32 tok/s | 1.45× | 183.8 ms | 856.88 tok/s | 916.26 tok/s | 117.51 tok/s | 56.0% | 38.21 GB | — |

*\*MTP is lossless speculative decoding (identical target distribution at `temp=0, seed=42`), so `q4_no_mtp_idle` shares `UD-Q4_K_XL`'s verified 8/10 quality gate.*

---

## Key Empirical Findings (Idle M5 Max)

1. **MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 3`) is quant-dependent on idle M5 Max**:
   - **On `UD-Q8_K_XL` (bandwidth-bound)**: MTP `d=3` delivers a massive **+70.1% decode speedup (45.78 → 77.85 tok/s)** at 53.5% acceptance with zero quality loss (`7/10`). At **77.85 tok/s**, full 8-bit `UD-Q8_K_XL` runs nearly as fast as 4-bit!
   - **On `UD-Q6_K_XL`**: MTP `d=3` lifts 1-stream decode **+11.1% (60.31 → 66.99 tok/s)**, while disabling MTP yields the highest 4x concurrent aggregate throughput (**135.22 tok/s**).
   - **On `UD-Q4_K_XL` (already 81.7 tok/s / ~12 ms/tok)**: Disabling MTP (`--mtp off`) wins **every metric** on an idle M5 Max — **81.72 tok/s** 1-stream vs 69.57 tok/s, **155.0 ms** warm TTFT vs 242.7 ms, and **132.36 tok/s** 4x concurrent vs 116.93 tok/s — because 3 sequential draft steps + 4-token verification overhead exceeds the savings at 4-bit bandwidth.
   - `scripts/detect_mac.py` now automatically enables MTP `d=3` for `UD-Q8_K_XL` / `UD-Q6_K_XL` / `UD-Q5_K_XL` and disables MTP for `UD-Q4_K_XL` / `UD-Q3_K_XL`.

2. **CPU PLE (`-ot per_layer_token_embd=CPU --lazy-mode off`) beats GPU PLE even on a 0%-idle GPU**:
   - `q4_opt_mtp_d3_idle` (`PLE cpu`, **69.57 tok/s**) outperformed `q4_gpu_mtp_d3_idle` (`PLE gpu`, **66.32 tok/s**), matching the earlier Q8 sweep (`23.05` vs `21.95 tok/s`). Keeping the 11.5–21.8 GB `per_layer_token_embd` table in CPU RAM keeps the Metal residency set lean with zero slowdown.

3. **KV Cache & Batch Knobs (verified in 14-run ablation sweep)**:
   - **`-ctk q8_0 -ctv q8_0`** beat `q4_0` on decode speed, MTP acceptance (53.5% vs 50.7%), and 4x concurrent throughput while saving RAM vs `f16` with 100% 8K needle retention (`ORION-7492-KESTREL`).
   - **`--spec-draft-n-max 3`** beat `d=5` (acceptance dropped 53.5% → 39.6%) and `d=2` for Q8 1-stream decode.
   - **`mmap` + `-b 2048 -ub 512`** beat `--load-mode none` + `-b 4096 -ub 1024`.

4. **Best Speed-vs-Quality Recommendations**:
   - **Top overall (Max Speed + Quality)**: `UD-Q4_K_XL` + `PLE cpu` + `FA on` + `Q8` KV + `MTP off` (`--mode fast`) → **81.72 tok/s**, **155 ms TTFT**, **132.4 tok/s 4x conc**, **37.2 GB RSS**, **8/10 quality**.
   - **Top full-precision (Near-lossless Q8 at ~78 tok/s!)**: `UD-Q8_K_XL` + `PLE cpu` + `FA on` + `Q8` KV + `MTP d=3` (`--mode quality`) → **77.85 tok/s (+70.1% over Q8 baseline)**, **61.7 GB RSS**, **7/10 quality**.

---

## Reference: Earlier 14-Run Sweep Under ~58% GPU Contention (`Lattice.app` Active)

Before closing `Lattice.app` (`Live-Neural-Face-Swap` idling at ~58–60% M5 Max GPU utilization), the same configs ran 2.5–3.5× slower:
- `baseline_q8`: 18.40 tok/s (vs **45.78 tok/s** idle)
- `q8_cpu_mtp_d3`: 23.05 tok/s (vs **77.85 tok/s** idle)
- `q4_opt_mtp_d3`: 30.58 tok/s (vs **69.57 tok/s** idle; `q4_no_mtp_idle` reached **81.72 tok/s**)
- `q6_no_mtp`: 45.33 tok/s 4x conc (vs **135.22 tok/s** idle)

All 21 raw JSON benchmark & eval files are committed in `results/`.
