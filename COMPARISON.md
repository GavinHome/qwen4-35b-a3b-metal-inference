# Qwen4-35B-A3B Metal Inference — Before → After Comparison

Empirical benchmark and deterministic quality evaluation of **`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`** on Apple Silicon using native **`llama.cpp 1.1.1` (build 12977, `ggml 1.2.0`, Metal 4)**.

## Test Environment

- **Machine**: `MacBook-Pro-2` — **Apple M5 Max** (`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`, 40-core GPU, `has tensor = true`)
- **CPU**: 18 cores (6 Super cores + 12 Performance cores, 0 E-cores; `-t 12`)
- **Memory**: 128 GB unified RAM (`recommendedMaxWorkingSetSize = 115.4 GB`)
- **Context**: `-c 131072 -np 4` (**32,768 tokens per slot** across 4 parallel slots), uncached prefill (`cache_prompt: false`)
- **GPU Contention Note**: `Lattice.app` remained running throughout all 14 runs (~130–195% Renderer CPU, ~45–88% Metal Helper CPU, holding **~58% baseline M5 Max GPU Device Utilization** and ~9.4 GB GPU allocations). Numbers below therefore represent **real-world multitasking throughput under heavy concurrent GPU load**; idle-GPU throughput will be substantially higher.

---

## Full Benchmark & Quality Matrix (14 Runs)

| Run | Quant | Key Flags | 1-Stream Decode (tok/s) | vs Baseline | Warm TTFT (ms) | Prefill ~4K (tok/s) | Prefill ~12K (tok/s) | 4x Conc Agg (tok/s) | MTP Accept | RSS (GB) | Quality Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`baseline_q8`** (BEFORE) | `UD-Q8_K_XL` | defaults (`f16` KV, `ple=auto`, `fa=auto`, `mtp=off`) | **18.40** | 1.00× | 535.7 | 634.44 | 675.27 | 40.24 | off | 43.88 | **7/10** |
| `q8_ple_gpu` | `UD-Q8_K_XL` | `FA on`, `Q8` KV, `PLE gpu` (`--lazy-mode off`), `mtp=off` | 17.61 | 0.96× | 534.2 | 554.30 | 516.65 | 39.40 | off | 60.66 | — |
| `q8_ple_cpu` | `UD-Q8_K_XL` | `FA on`, `Q8` KV, `PLE cpu`, `mtp=off` | 17.90 | 0.97× | 580.4 | **711.55** | 498.76 | 38.97 | off | 61.31 | — |
| `q8_ple_lazy` | `UD-Q8_K_XL` | `FA on`, `Q8` KV, `PLE lazy` (`--lazy-mode on`), `mtp=off` | 18.20 | 0.99× | 594.6 | 511.13 | 508.40 | 38.43 | off | 42.23 | — |
| `q8_gpu_mtp_d3` | `UD-Q8_K_XL` | `FA on`, `Q8` KV, `PLE gpu`, **MTP `d=3`** | 21.95 | 1.19× | 630.5 | 445.76 | 420.16 | 33.99 | 53.5% | 62.00 | **7/10** |
| **`q8_cpu_mtp_d3`** (Q8 winner) | `UD-Q8_K_XL` | `FA on`, `Q8` KV, **`PLE cpu`**, **MTP `d=3`** | **23.05** | **1.25×** | 594.7 | 436.22 | 430.77 | 32.41 | 53.5% | 62.04 | **7/10** |
| `q8_cpu_mtp_d5` | `UD-Q8_K_XL` | `PLE cpu`, `Q8` KV, MTP `d=5` | 20.40 | 1.11× | 397.5 | 562.66 | 460.70 | 22.70 | 39.6% | 62.16 | — |
| `q8_cpu_q4kv_mtp` | `UD-Q8_K_XL` | `PLE cpu`, `Q4_0` KV, MTP `d=3` | 22.14 | 1.20× | 547.6 | 413.10 | 477.49 | 27.06 | 50.7% | 61.17 | **8/10** |
| `q8_cpu_mtp_b4096` | `UD-Q8_K_XL` | `PLE cpu`, `Q8` KV, MTP `d=3`, `--load-mode none`, `b4096/ub1024` | 21.16 | 1.15× | 417.6 | 470.49 | 460.05 | 27.38 | 53.5% | 42.91 | — |
| `q6_opt_mtp_d3` | `UD-Q6_K_XL` | `PLE cpu`, `Q8` KV, MTP `d=3` *(Lattice spiked 188%)* | 22.05 | 1.20× | 606.5 | 458.94 | 402.63 | 36.34 | 52.8% | 52.51 | **7/10** |
| **`q6_no_mtp`** (4x conc winner) | `UD-Q6_K_XL` | `PLE cpu`, `Q8` KV, `mtp=off` | 26.35 | 1.43× | **296.9** | 491.59 | 471.27 | **45.33** | off | 52.56 | — |
| `q4_no_mtp` | `UD-Q4_K_XL` | `PLE cpu`, `Q8` KV, `mtp=off` | 19.19 | 1.04× | 558.6 | 470.37 | 462.82 | 43.66 | off | 37.68 | — |
| `q4_opt_mtp_d2` | `UD-Q4_K_XL` | `PLE cpu`, `Q8` KV, MTP `d=2` | 29.45 | 1.60× | 508.2 | 439.16 | 471.94 | 41.96 | **67.1%** | 38.16 | — |
| **`q4_opt_mtp_d3`** (AFTER winner) | `UD-Q4_K_XL` | `PLE cpu`, `FA on`, `Q8` KV, **MTP `d=3`** | **30.58** | **1.66×** | 567.8 | 427.56 | 411.98 | 39.15 | 56.0% | **37.84** | **8/10** |

Raw JSON artifacts for every run are committed in `results/bench_*.json` and `results/eval_*.json`.

---

## Key Empirical Findings

1. **MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 3`) is the #1 single-stream accelerator**:
   - All `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` Shard-1 files embed the official Qwen4 MTP layer (`blk.40.nextn.*`) out of the box.
   - On `UD-Q8_K_XL`, MTP `d=3` lifted 1-stream decode from **17.90 → 23.05 tok/s (+28.8%)** with **53.5% draft acceptance** and **0 quality loss** (`7/10`).
   - On `UD-Q4_K_XL`, MTP `d=3` lifted 1-stream decode from **19.19 → 30.58 tok/s (+59.4% from MTP alone, +66.2% vs Q8 baseline)** with **56.0% acceptance** and **`8/10` quality**.
   - **`d=3` beats `d=5` and `d=2` for 1-stream decode**: `d=5` dropped acceptance to 39.6% (20.40 tok/s); `d=2` hit 67.1% acceptance (29.45 tok/s, slightly better 4x concurrent at 41.96 tok/s).
   - **Tradeoff for multi-user batching**: For 4x concurrent workloads, disabling MTP (`--mtp off`) gives higher aggregate throughput (**45.33 tok/s** on Q6, **43.66 tok/s** on Q4) because speculative verification competes with parallel decode slots.

2. **PLE Placement (`-ot per_layer_token_embd=CPU --lazy-mode off`) beats GPU and Lazy**:
   - Qwen4-35B-A3B carries a 20.5B per-layer embedding table (21.76 GB in Q8, 11.52 GB in Q4).
   - Keeping PLE resident in CPU RAM (`--ple cpu`) beat Metal GPU residency (`23.05` vs `21.95 tok/s` with MTP) and gave the highest 4K prefill (**711.55 tok/s** without MTP), while freeing ~21.8 GB from the Metal residency set.
   - Note: `llama.cpp 1.1.1` defaults `--lazy-mode` to `auto` (on-demand disk reads for tensors >4 GiB), so passing `--lazy-mode off` is required to keep PLE resident.

3. **KV Cache Quantization (`-ctk q8_0 -ctv q8_0`) beats `q4_0` and `f16`**:
   - Qwen4's hybrid DeltaNet/GQA architecture already has a compact KV cache, so `q4_0` only saved ~0.9 GB RSS while hurting decode speed (22.14 vs 23.05 tok/s), MTP acceptance (50.7% vs 53.5%), and 4x concurrent throughput (27.06 vs 32.41 tok/s).
   - `q8_0` KV is the clear sweet spot with zero quality regression (8K needle `ORION-7492-KESTREL` passed on every eval).

4. **`mmap` + `-b 2048 -ub 512` beats `--load-mode none` + `-b 4096 -ub 1024`**:
   - Disabling mmap (`--load-mode none`) and doubling batch/ubatch reduced 1-stream decode from 23.05 → 21.16 tok/s and 4x concurrent from 32.41 → 27.38 tok/s.

5. **Quant Pareto Winner — `UD-Q4_K_XL` (`q4_opt_mtp_d3`)**:
   - **+66.2% faster 1-stream decode** than `baseline_q8` (**30.58 vs 18.40 tok/s**)
   - **-24.2 GB lower RSS** than resident Q8 (**37.84 vs 62.04 GB**)
   - **8/10 deterministic quality gate** (3/3 Python coding tasks executed and passed, strict JSON, word/letter constraints, 8K needle retrieval, technical explanation — matching or beating `baseline_q8`'s 7/10).
   - Use **`UD-Q8_K_XL` + MTP `d=3`** (`--mode quality`, 23.05 tok/s) only when maximum weight fidelity is required; use **`UD-Q6_K_XL` with `--mtp off`** (45.33 tok/s agg) for heavy concurrent batch workloads.
