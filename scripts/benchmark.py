#!/usr/bin/env python3
"""Standardized throughput, prefill, TTFT, concurrency, and memory benchmark
for Qwen4-35B-A3B OpenAI-compatible servers (llama.cpp / MLX).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from detect_mac import detect_hardware


def _server_rss_gb(port: int) -> float | None:
    try:
        pid_out = subprocess.check_output(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], stderr=subprocess.DEVNULL).decode().strip()
        pid = int(pid_out.splitlines()[0])
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).decode().strip())
        return round(rss_kb / (1024 * 1024), 2)
    except Exception:
        return None


def stream_chat(
    base_url: str,
    messages: list[dict[str, str]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 42,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "cache_prompt": False,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    text_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    text_parts.append(piece)

    t_end = time.perf_counter()
    ttft_ms = round(((first_tok_t or t_end) - t0) * 1000.0, 1)
    total_s = t_end - t0
    decode_s = max(1e-6, t_end - (first_tok_t or t0))

    comp_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or chunks
    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n") or 0

    decode_tps = timings.get("predicted_per_second") or (comp_tokens / decode_s)
    prompt_tps = timings.get("prompt_per_second") or (
        prompt_tokens / max(1e-6, ((first_tok_t or t_end) - t0)) if prompt_tokens else 0.0
    )

    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(comp_tokens),
        "ttft_ms": ttft_ms,
        "total_s": round(total_s, 3),
        "decode_tps": round(float(decode_tps), 2),
        "prompt_tps": round(float(prompt_tps), 2),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "output_preview": "".join(text_parts)[:120],
    }


def make_long_prompt(target_tokens: int) -> str:
    # ~83 tokens per paragraph, varied enough to prevent trivial prefix/ngram shortcuts
    base = (
        "Section {i}: In distributed heterogeneous inference systems, memory bandwidth, "
        "KV-cache quantization error, speculative draft acceptance rates, and Metal shader "
        "threadgroup occupancy jointly determine end-to-end latency. Observed telemetry for "
        "node-{i} recorded {v1} GB/s effective bandwidth, {v2} ms queue wait, and checksum "
        "HEX-{h:04X} across {v3} active mixture-of-experts routing slots.\n"
    )
    paras = []
    n_paras = max(1, target_tokens // 83)
    for i in range(n_paras):
        paras.append(base.format(i=i, v1=380 + (i * 17) % 140, v2=12 + (i * 7) % 35, h=(i * 2654435761) & 0xFFFF, v3=8))
    return (
        f"[PREFILL-BENCH-{target_tokens}] Analyze the following system telemetry log and summarize the three main bottlenecks "
        "in 2 concise bullet points:\n\n" + "".join(paras)
    )


def run_benchmark(base_url: str, port: int, name: str, notes: str = "") -> dict[str, Any]:
    hw = detect_hardware()

    # Warmup
    _ = stream_chat(
        base_url,
        [{"role": "user", "content": "Say ready in one word."}],
        max_tokens=16,
    )

    # 1. Single-stream decode (3 runs, 256 tokens each)
    decode_prompts = [
        "Write a clean, well-commented Python implementation of an LRU cache with O(1) get and put operations using a doubly linked list and hash map, plus a short usage example.",
        "Explain how Mixture-of-Experts routing, KV-cache quantization, and Multi-Token Prediction (MTP) speculative decoding interact on Apple Silicon unified memory.",
        "Write a step-by-step guide to profiling Metal GPU kernels on macOS and diagnosing memory-bandwidth vs compute-bound bottlenecks in transformer inference.",
    ]
    decode_runs = []
    for p in decode_prompts:
        r = stream_chat(base_url, [{"role": "user", "content": p}], max_tokens=256)
        decode_runs.append(r)

    med_decode_tps = round(statistics.median(r["decode_tps"] for r in decode_runs), 2)
    med_warm_ttft_ms = round(statistics.median(r["ttft_ms"] for r in decode_runs), 1)

    # MTP acceptance ratio if available
    draft_total = sum(r["draft_n"] or 0 for r in decode_runs)
    draft_acc = sum(r["draft_n_accepted"] or 0 for r in decode_runs)
    mtp_accept_pct = round(100.0 * draft_acc / draft_total, 1) if draft_total > 0 else None

    # 2. Prompt prefill 4K
    prefill_4k = stream_chat(
        base_url,
        [{"role": "user", "content": make_long_prompt(4000)}],
        max_tokens=32,
    )

    # 3. Prompt prefill 12K
    prefill_12k = stream_chat(
        base_url,
        [{"role": "user", "content": make_long_prompt(12000)}],
        max_tokens=32,
    )

    # 4. 4x concurrent aggregate throughput
    conc_prompts = [
        f"Provide a detailed technical explanation of topic #{i}: "
        + [
            "lock-free ring buffers in C++",
            "Flash Attention tiling on Apple Metal",
            "B+ tree page splits in storage engines",
            "quantized matrix multiplication error bounds",
        ][i]
        for i in range(4)
    ]
    t_conc_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_chat, base_url, [{"role": "user", "content": p}], 200)
            for p in conc_prompts
        ]
        conc_runs = [f.result() for f in futs]
    conc_wall_s = time.perf_counter() - t_conc_start
    conc_total_tokens = sum(r["completion_tokens"] for r in conc_runs)
    conc_agg_tps = round(conc_total_tokens / max(1e-6, conc_wall_s), 2)

    rss_gb = _server_rss_gb(port)

    return {
        "name": name,
        "notes": notes,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": {
            "chip": hw.chip,
            "gpu_cores": hw.gpu_cores,
            "ram_gb": hw.ram_gb,
            "llama_server_version": hw.llama_server_version,
            "gpu_contention": hw.gpu_contention_notes,
        },
        "summary": {
            "decode_1stream_tps": med_decode_tps,
            "warm_ttft_ms": med_warm_ttft_ms,
            "prefill_4k_tps": prefill_4k["prompt_tps"],
            "prefill_4k_ttft_ms": prefill_4k["ttft_ms"],
            "prefill_4k_tokens": prefill_4k["prompt_tokens"],
            "prefill_12k_tps": prefill_12k["prompt_tps"],
            "prefill_12k_ttft_ms": prefill_12k["ttft_ms"],
            "prefill_12k_tokens": prefill_12k["prompt_tokens"],
            "concurrent_4x_agg_tps": conc_agg_tps,
            "concurrent_4x_wall_s": round(conc_wall_s, 2),
            "peak_rss_gb": rss_gb,
            "mtp_accept_pct": mtp_accept_pct,
        },
        "details": {
            "decode_runs": decode_runs,
            "prefill_4k": prefill_4k,
            "prefill_12k": prefill_12k,
            "concurrent_4x": conc_runs,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B inference server")
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--name", required=True, help="Run label (e.g. baseline_q8)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    res = run_benchmark(args.base_url, args.port, args.name, args.notes)
    out_path = args.out or (Path("results") / f"bench_{args.name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))

    s = res["summary"]
    print(f"\n=== BENCHMARK: {args.name} ===")
    print(f"  1-stream decode:   {s['decode_1stream_tps']} tok/s (warm TTFT {s['warm_ttft_ms']} ms)")
    print(f"  Prefill ~4K:       {s['prefill_4k_tps']} tok/s ({s['prefill_4k_tokens']} tok, TTFT {s['prefill_4k_ttft_ms']} ms)")
    print(f"  Prefill ~12K:      {s['prefill_12k_tps']} tok/s ({s['prefill_12k_tokens']} tok, TTFT {s['prefill_12k_ttft_ms']} ms)")
    print(f"  4x concurrent agg: {s['concurrent_4x_agg_tps']} tok/s ({s['concurrent_4x_wall_s']} s wall)")
    print(f"  Server RSS:        {s['peak_rss_gb']} GB | MTP accept: {s['mtp_accept_pct']}%")
    if res["hardware"]["gpu_contention"]:
        print(f"  GPU contention:    {', '.join(res['hardware']['gpu_contention'])}")
    print(f"  Saved:             {out_path}")


if __name__ == "__main__":
    main()
