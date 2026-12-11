#!/usr/bin/env python3
"""Deterministic quality gate (temp=0, seed=42) for Qwen4-35B-A3B optimization runs.

Evaluates 10 automated tasks across coding (executed in Python), math/reasoning,
structured JSON / instruction following, long-context needle retrieval (~8K tok),
and technical accuracy so every speed optimization is verified for quality.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


def chat_complete(base_url: str, prompt: str, max_tokens: int = 512) -> tuple[str, float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 2)
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    return content, dt


def extract_python(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def run_python_check(code: str, test_harness: str) -> tuple[bool, str]:
    full = code + "\n\n" + test_harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        path = tf.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            return True, "ok"
        return False, (p.stderr or p.stdout).strip()[-240:]
    except Exception as e:
        return False, str(e)
    finally:
        Path(path).unlink(missing_ok=True)


def build_needle_prompt(target_tokens: int = 8000) -> str:
    filler = (
        "Log entry {i}: telemetry batch verified for cluster sector {s}, "
        "average thermal margin {t}C, packet loss 0.00%, routing epoch {e}.\n"
    )
    n = target_tokens // 26
    mid = int(n * 0.63)
    lines = []
    for i in range(n):
        if i == mid:
            lines.append("CRITICAL OVERRIDE RECORD: The vault authorization key for sector-7 is 'ORION-7492-KESTREL'.\n")
        else:
            lines.append(filler.format(i=i, s=(i % 12) + 1, t=42 + (i % 19), e=1000 + i))
    return (
        "Read the log below and reply with ONLY the exact vault authorization key for sector-7 (no extra words).\n\n"
        + "".join(lines)
    )


def run_eval(base_url: str, name: str) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []

    def record(tid: str, category: str, passed: bool, dt: float, detail: str) -> None:
        tasks.append({"id": tid, "category": category, "passed": passed, "latency_s": dt, "detail": detail})
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {tid} ({category}, {dt}s): {detail[:100]}")

    # 1. Coding: interval merge
    out, dt = chat_complete(
        base_url,
        "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] pairs and returns merged sorted non-overlapping intervals. Return only a ```python``` code block.",
    )
    ok, msg = run_python_check(
        extract_python(out),
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
        "assert merge_intervals([]) == []\n"
        "assert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]\n",
    )
    record("code_merge_intervals", "coding", ok, dt, msg)

    # 2. Coding: Dijkstra shortest path
    out, dt = chat_complete(
        base_url,
        "Write a Python function `shortest_path(graph, start, end)` where `graph` is dict[str, list[tuple[str, int]]] with non-negative weights, returning the minimum distance int (or -1 if unreachable). Return only a ```python``` code block.",
    )
    ok, msg = run_python_check(
        extract_python(out),
        "g = {'A':[('B',4),('C',1)],'B':[('D',1)],'C':[('B',2),('D',5)],'D':[]}\n"
        "assert shortest_path(g, 'A', 'D') == 4\n"
        "assert shortest_path(g, 'D', 'A') == -1\n"
        "assert shortest_path(g, 'A', 'A') == 0\n",
    )
    record("code_dijkstra", "coding", ok, dt, msg)

    # 3. Coding: LRU Cache
    out, dt = chat_complete(
        base_url,
        "Implement a Python class `LRUCache(capacity: int)` with `get(key) -> int` (returns -1 if missing) and `put(key, value)`. Return only a ```python``` code block.",
    )
    ok, msg = run_python_check(
        extract_python(out),
        "c = LRUCache(2)\nc.put(1,1); c.put(2,2); assert c.get(1)==1\n"
        "c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1\n"
        "assert c.get(3)==3 and c.get(4)==4\n",
    )
    record("code_lru_cache", "coding", ok, dt, msg)

    # 4. Math: multi-step arithmetic
    out, dt = chat_complete(
        base_url,
        "A server processes 37 requests/sec for 14 minutes, then 52 requests/sec for 9 minutes. How many total requests did it process? Reply with ONLY the integer.",
        max_tokens=64,
    )
    m = re.search(r"\b59160\b", out.replace(",", ""))
    record("math_arithmetic", "math", bool(m), dt, out[:80])

    # 5. Math: combinatorics
    out, dt = chat_complete(
        base_url,
        "How many distinct 4-letter permutations can be formed from the letters of the word 'APPLE'? Reply with ONLY the integer.",
        max_tokens=64,
    )
    # 5 letters (A,P,P,L,E): choose 4: (all distinct: A,P,L,E -> 24) + (two P's + 2 of {A,L,E}: C(3,2)*4!/2! = 3*12 = 36) = 60
    m = re.search(r"\b60\b", out)
    record("math_combinatorics", "math", bool(m), dt, out[:80])

    # 6. Logic / reasoning
    out, dt = chat_complete(
        base_url,
        "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Eve is between Bob and Alice in height. List all five people from shortest to tallest, comma-separated, names only.",
        max_tokens=64,
    )
    norm = re.sub(r"\s+", " ", out.lower().strip().rstrip("."))
    ok = norm == "charlie, bob, eve, alice, dana" or "charlie, bob, eve, alice, dana" in norm
    record("logic_ordering", "reasoning", ok, dt, out[:80])

    # 7. Strict JSON formatting
    out, dt = chat_complete(
        base_url,
        'Return ONLY valid raw JSON (no markdown fences) with exact keys "model" (string "qwen4"), "active_b" (number 3), "tags" (array of exactly 3 lowercase strings), and "quantized" (boolean true).',
        max_tokens=128,
    )
    ok = False
    try:
        cleaned = re.sub(r"^```(?:json)?|```$", "", out.strip(), flags=re.I | re.M).strip()
        obj = json.loads(cleaned)
        ok = (
            set(obj.keys()) == {"model", "active_b", "tags", "quantized"}
            and obj["model"] == "qwen4"
            and obj["active_b"] == 3
            and isinstance(obj["tags"], list)
            and len(obj["tags"]) == 3
            and all(isinstance(t, str) and t == t.lower() for t in obj["tags"])
            and obj["quantized"] is True
        )
    except Exception:
        ok = False
    record("instr_strict_json", "instruction", ok, dt, out[:100])

    # 8. Constraint following (exact word count + forbidden letter)
    out, dt = chat_complete(
        base_url,
        "Write a single sentence of EXACTLY 7 words describing a cat, without using the letter 'e' or 'E'. Output only that sentence.",
        max_tokens=64,
    )
    words = [w for w in re.findall(r"[A-Za-z']+", out)]
    ok = len(words) == 7 and ("e" not in out.lower())
    record("instr_constraints", "instruction", ok, dt, f"words={len(words)}, has_e={'e' in out.lower()}: {out[:80]}")

    # 9. Long-context needle-in-a-haystack (~8K tokens)
    out, dt = chat_complete(base_url, build_needle_prompt(8000), max_tokens=64)
    ok = "ORION-7492-KESTREL" in out
    record("longctx_needle_8k", "long_context", ok, dt, out[:80])

    # 10. Technical accuracy (systems / ML)
    out, dt = chat_complete(
        base_url,
        "In transformer autoregressive decoding at batch size 1, is token generation typically compute-bound or memory-bandwidth-bound? Answer in 1 concise sentence explaining why.",
        max_tokens=128,
    )
    low = out.lower()
    ok = ("memory" in low and "bandwidth" in low) and ("weight" in low or "read" in low or "load" in low or "arithmetic intensity" in low)
    record("tech_decode_bound", "technical", ok, dt, out[:110])

    passed_n = sum(1 for t in tasks if t["passed"])
    return {
        "name": name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "score": f"{passed_n}/{len(tasks)}",
        "passed": passed_n,
        "total": len(tasks),
        "pass_rate_pct": round(100.0 * passed_n / len(tasks), 1),
        "tasks": tasks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic quality gate for Qwen4-35B-A3B")
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    print(f"\n=== QUALITY EVAL: {args.name} ===")
    res = run_eval(args.base_url, args.name)
    out_path = args.out or (Path("results") / f"eval_{args.name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"  Score: {res['score']} ({res['pass_rate_pct']}%) -> {out_path}")


if __name__ == "__main__":
    main()
