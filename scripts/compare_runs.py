#!/usr/bin/env python3
"""Compare benchmark and quality-eval JSON runs in results/ as a Markdown table."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    res_dir = Path("results")
    benches = sorted(res_dir.glob("bench_*.json"))
    evals = {p.stem.replace("eval_", "", 1): json.loads(p.read_text()) for p in res_dir.glob("eval_*.json")}

    if not benches:
        print("No benchmark files found in results/bench_*.json")
        return

    print("| Run | 1-Stream Decode (tok/s) | Warm TTFT (ms) | Prefill 4K (tok/s) | Prefill 12K (tok/s) | 4x Conc Agg (tok/s) | MTP Accept | RSS (GB) | Quality Gate |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for bp in benches:
        b = json.loads(bp.read_text())
        name = b["name"]
        s = b["summary"]
        ev = evals.get(name)
        if ev:
            q_str = ev.get("score") or f"{ev['passed']}/{ev['total']}"
        else:
            q_str = "—"
        mtp_str = f"{s['mtp_accept_pct']}%" if s.get("mtp_accept_pct") is not None else "off"
        rss_str = f"{s['peak_rss_gb']}" if s.get("peak_rss_gb") is not None else "—"
        print(
            f"| `{name}` | {s['decode_1stream_tps']} | {s['warm_ttft_ms']} | "
            f"{s['prefill_4k_tps']} | {s['prefill_12k_tps']} | {s['concurrent_4x_agg_tps']} | "
            f"{mtp_str} | {rss_str} | {q_str} |"
        )


if __name__ == "__main__":
    main()
