#!/usr/bin/env python3
"""Upgraded 16-task deterministic quality gate (temp=0, seed=42) for Qwen4-35B-A3B.

Covers:
  - 5 executable coding & SQL tasks (Python unit-tested + SQLite executed)
  - 5 multi-step math & logic tasks (with thinking enabled & generous token budget,
    preventing false failures from 64-token clipping)
  - 2 strict instruction-following tasks (schema JSON + lipogram word count)
  - 2 long-context retrieval tasks (8K single-needle + 24K triple-needle at 10/50/90%)
  - 2 technical accuracy & code-debugging tasks
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


def chat_complete(
    base_url: str,
    prompt: str,
    max_tokens: int = 512,
    enable_thinking: bool = False,
) -> tuple[str, str, float]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 2)
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    # Strip inline <think>...</think> if server leaves them in content
    if "<think>" in content and "</think>" in content:
        parts = re.split(r"</think>", content, maxsplit=1)
        reasoning = (reasoning + "\n" + parts[0].replace("<think>", "")).strip()
        content = parts[1].strip()
    return content, reasoning, dt


def extract_code(text: str, lang: str = "python") -> str:
    m = re.search(rf"```(?:{lang})?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, re.S)
    return m2.group(1).strip() if m2 else text.strip()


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


def run_sql_check(sql: str) -> tuple[bool, str]:
    con = sqlite3.connect(":memory:")
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE orders (id INT, customer TEXT, amount REAL, status TEXT)")
        cur.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            [
                (1, "alice", 120.0, "paid"),
                (2, "alice", 80.0, "paid"),
                (3, "alice", 500.0, "refunded"),
                (4, "bob", 90.0, "paid"),
                (5, "carol", 300.0, "paid"),
                (6, "carol", 150.0, "paid"),
                (7, "dave", 210.0, "paid"),
            ],
        )
        # Paid totals >= 150: carol=450, dave=210, alice=200 (bob=90 excluded)
        rows = cur.execute(sql.strip().rstrip(";")).fetchall()
        expected = [("carol", 450.0), ("dave", 210.0), ("alice", 200.0)]
        got = [(str(r[0]).lower(), round(float(r[1]), 2)) for r in rows]
        if got == expected:
            return True, f"rows={got}"
        return False, f"expected {expected}, got {got}"
    except Exception as e:
        return False, f"sql error: {e} | sql={sql[:120]}"
    finally:
        con.close()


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


def build_triple_needle_prompt(target_tokens: int = 24000) -> str:
    filler = (
        "Audit packet {i:04d}: node-rack-{r:02d} verified checksum {c:06X}, "
        "latency {ms}ms, voltage 1.0{v}V, status NOMINAL.\n"
    )
    n = target_tokens // 44
    pos1, pos2, pos3 = int(n * 0.10), int(n * 0.50), int(n * 0.90)
    lines = []
    for i in range(n):
        if i == pos1:
            lines.append("SECRET_ALPHA: The launch code for Region Alpha is 'COBALT-3141-FALCON'.\n")
        elif i == pos2:
            lines.append("SECRET_BETA: The launch code for Region Beta is 'QUARTZ-8827-LYNX'.\n")
        elif i == pos3:
            lines.append("SECRET_GAMMA: The launch code for Region Gamma is 'OBSIDIAN-5093-VIPER'.\n")
        else:
            lines.append(filler.format(i=i, r=(i % 16) + 1, c=(i * 7919 + 13) & 0xFFFFFF, ms=4 + (i % 23), v=i % 9))
    return (
        "Read the audit log below and extract the exact launch codes for Region Alpha, Region Beta, and Region Gamma. "
        "Reply with ONLY the three codes separated by commas (Alpha, Beta, Gamma).\n\n"
        + "".join(lines)
    )


def extract_final_int(text: str) -> str | None:
    # Prefer the last integer in the final answer line (not intermediate steps)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        nums = re.findall(r"-?\d+", ln.replace(",", ""))
        if nums:
            return nums[-1]
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return nums[-1] if nums else None


def run_eval(base_url: str, name: str) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []

    def record(tid: str, category: str, passed: bool, dt: float, detail: str) -> None:
        tasks.append({"id": tid, "category": category, "passed": passed, "latency_s": dt, "detail": detail})
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {tid} ({category}, {dt}s): {detail[:100]}", flush=True)

    # 1. Coding: interval merge
    out, _, dt = chat_complete(
        base_url,
        "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] pairs and returns merged sorted non-overlapping intervals. Return only a ```python``` code block.",
        max_tokens=768,
    )
    ok, msg = run_python_check(
        extract_code(out, "python"),
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
        "assert merge_intervals([]) == []\n"
        "assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]\n",
    )
    record("code_merge_intervals", "coding", ok, dt, msg)

    # 2. Coding: Dijkstra shortest path
    out, _, dt = chat_complete(
        base_url,
        "Write a Python function `shortest_path(graph, start, end)` using Dijkstra's algorithm where `graph` is a dict mapping node -> list of (neighbor, weight). Return the minimum distance or -1 if unreachable. Return only a ```python``` code block.",
        max_tokens=768,
    )
    ok, msg = run_python_check(
        extract_code(out, "python"),
        "g = {'A':[('B',4),('C',1)],'B':[('D',1)],'C':[('B',2),('D',5)],'D':[],'E':[('F',1)],'F':[]}\n"
        "assert shortest_path(g, 'A', 'D') == 4\n"
        "assert shortest_path(g, 'A', 'E') == -1\n"
        "assert shortest_path(g, 'A', 'A') == 0\n",
    )
    record("code_dijkstra", "coding", ok, dt, msg)

    # 3. Coding: LRU cache
    out, _, dt = chat_complete(
        base_url,
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returning -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) time. Return only a ```python``` code block.",
        max_tokens=768,
    )
    ok, msg = run_python_check(
        extract_code(out, "python"),
        "c = LRUCache(2)\n"
        "c.put(1, 10); c.put(2, 20)\n"
        "assert c.get(1) == 10\n"
        "c.put(3, 30)\n"
        "assert c.get(2) == -1\n"
        "c.put(4, 40)\n"
        "assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40\n",
    )
    record("code_lru_cache", "coding", ok, dt, msg)

    # 4. Coding: Topological sort with cycle detection
    out, _, dt = chat_complete(
        base_url,
        "Write a Python function `topo_sort(nodes, edges)` that returns a valid topological ordering of `nodes` given directed `edges` as (u, v) pairs (u before v), and raises `ValueError` if a cycle exists. Return only a ```python``` code block.",
        max_tokens=768,
    )
    ok, msg = run_python_check(
        extract_code(out, "python"),
        "order = topo_sort(['a','b','c','d'], [('a','b'),('a','c'),('b','d'),('c','d')])\n"
        "assert set(order) == {'a','b','c','d'} and len(order) == 4\n"
        "assert order.index('a') < order.index('b') < order.index('d')\n"
        "assert order.index('a') < order.index('c') < order.index('d')\n"
        "try:\n"
        "    topo_sort(['a','b','c'], [('a','b'),('b','c'),('c','a')])\n"
        "    raise AssertionError('Expected ValueError on cycle')\n"
        "except ValueError:\n"
        "    pass\n",
    )
    record("code_toposort_cycle", "coding", ok, dt, msg)

    # 5. Coding: SQL aggregation verified in SQLite
    out, _, dt = chat_complete(
        base_url,
        "Given SQLite table `orders(id INT, customer TEXT, amount REAL, status TEXT)`, write a single SQL query returning `(customer, total_amount)` for customers whose total `paid` order amount is >= 150, ordered by `total_amount` descending. Return only a ```sql``` code block.",
        max_tokens=256,
    )
    ok, msg = run_sql_check(extract_code(out, "sql"))
    record("code_sql_aggregate", "coding", ok, dt, msg)

    # 6. Math: multi-step arithmetic (thinking enabled, generous budget)
    out, _, dt = chat_complete(
        base_url,
        "A server processes 37 requests/sec for 14 minutes, then 52 requests/sec for 9 minutes. How many total requests did it process? Give ONLY the final integer.",
        max_tokens=1536,
        enable_thinking=True,
    )
    ans = extract_final_int(out)
    record("math_arithmetic", "math", ans == "59160", dt, f"ans={ans} | out={out[:80]}")

    # 7. Math: combinatorics with repeated letters (thinking enabled)
    out, _, dt = chat_complete(
        base_url,
        "How many distinct 4-letter permutations can be formed from the letters of the word 'APPLE'? Give ONLY the final integer.",
        max_tokens=1536,
        enable_thinking=True,
    )
    ans = extract_final_int(out)
    record("math_combinatorics", "math", ans == "60", dt, f"ans={ans} | out={out[:80]}")

    # 8. Math: modular exponentiation (thinking enabled)
    out, _, dt = chat_complete(
        base_url,
        "Compute the exact remainder when 7^2026 is divided by 13. Give ONLY the final integer.",
        max_tokens=1536,
        enable_thinking=True,
    )
    expected_mod = str(pow(7, 2026, 13))  # 7^6 == -1 (mod 13), 2026 % 12 = 10 -> 7^10 mod 13 == 4
    ans = extract_final_int(out)
    record("math_modular_exp", "math", ans == expected_mod, dt, f"ans={ans} (exp={expected_mod}) | out={out[:80]}")

    # 9. Logic: height ordering (thinking enabled, no 64-tok clipping!)
    out, _, dt = chat_complete(
        base_url,
        "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Eve is between Bob and Alice in height. List all five people from shortest to tallest, comma-separated, names only.",
        max_tokens=1536,
        enable_thinking=True,
    )
    norm = re.sub(r"\s+", " ", out.lower().strip().rstrip("."))
    ok = "charlie, bob, eve, alice, dana" in norm
    record("logic_ordering", "reasoning", ok, dt, out[:100])

    # 10. Logic: Knights & Knaves (thinking enabled)
    out, _, dt = chat_complete(
        base_url,
        "On an island, Knights always tell the truth and Knaves always lie. You meet A and B. "
        "A says: 'At least one of us is a Knave.' B says nothing. "
        "What are A and B? Reply in the exact format: 'A: <Knight|Knave>, B: <Knight|Knave>'.",
        max_tokens=1536,
        enable_thinking=True,
    )
    # If A were a Knave, A's statement would be true -> contradiction. So A is Knight, hence B must be Knave.
    ok = bool(re.search(r"a\s*:\s*knight\s*,\s*b\s*:\s*knave", out, re.I))
    record("logic_knights_knaves", "reasoning", ok, dt, out[:100])

    # 11. Instruction: strict JSON formatting
    out, _, dt = chat_complete(
        base_url,
        'Return ONLY valid raw JSON (no markdown fences) with exact keys "model" (string "qwen4"), "active_b" (number 3), "tags" (array of exactly 3 lowercase strings), and "quantized" (boolean true).',
        max_tokens=256,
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

    # 12. Instruction: exact word count + forbidden letter
    out, _, dt = chat_complete(
        base_url,
        "Write a single grammatical English sentence of EXACTLY 7 words that does NOT contain the letter 'e' or 'E'. Output only the sentence.",
        max_tokens=128,
    )
    words = re.findall(r"[A-Za-z0-9']+", out)
    ok = len(words) == 7 and ("e" not in out.lower())
    record("instr_constraints", "instruction", ok, dt, f"words={len(words)}, has_e={'e' in out.lower()}: {out[:80]}")

    # 13. Long-context single-needle retrieval (~8K tokens)
    needle_prompt = build_needle_prompt(8000)
    out, _, dt = chat_complete(base_url, needle_prompt, max_tokens=64)
    ok = "ORION-7492-KESTREL" in out
    record("longctx_needle_8k", "long_context", ok, dt, out[:80])

    # 14. Long-context triple-needle retrieval (~24K tokens at 10%/50%/90%)
    triple_prompt = build_triple_needle_prompt(24000)
    out, _, dt = chat_complete(base_url, triple_prompt, max_tokens=128)
    needles = ["COBALT-3141-FALCON", "QUARTZ-8827-LYNX", "OBSIDIAN-5093-VIPER"]
    found = [k for k in needles if k in out]
    ok = len(found) == 3
    record("longctx_triple_needle_24k", "long_context", ok, dt, f"found={len(found)}/3 | out={out[:100]}")

    # 15. Technical accuracy: decode memory-bandwidth vs prefill compute bound
    out, _, dt = chat_complete(
        base_url,
        "In 2 sentences, explain whether batch-size-1 autoregressive LLM decoding is compute-bound or memory-bandwidth-bound and why.",
        max_tokens=256,
    )
    low = out.lower()
    ok = ("bandwidth" in low or "memory-bound" in low or "memory bound" in low) and ("weight" in low or "parameter" in low or "bytes" in low)
    record("tech_decode_bound", "technical", ok, dt, out[:100])

    # 16. Code debugging: fix binary search bug & execute
    out, _, dt = chat_complete(
        base_url,
        "The Python function below has bugs when finding the leftmost index of `target` in sorted list `nums` (should return -1 if absent). Fix it and return only a ```python``` code block:\n"
        "```python\n"
        "def find_first(nums, target):\n"
        "    lo, hi = 0, len(nums)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] <= target:\n"
        "            lo = mid\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return lo if nums[lo] == target else -1\n"
        "```",
        max_tokens=512,
    )
    ok, msg = run_python_check(
        extract_code(out, "python"),
        "assert find_first([1,2,2,2,3], 2) == 1\n"
        "assert find_first([1,2,3], 4) == -1\n"
        "assert find_first([], 1) == -1\n"
        "assert find_first([5], 5) == 0\n"
        "assert find_first([2,2,2], 2) == 0\n",
    )
    record("code_bug_fix", "coding", ok, dt, msg)

    passed = sum(1 for t in tasks if t["passed"])
    total = len(tasks)
    return {
        "name": name,
        "suite_version": "v2-16task",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "passed": passed,
        "total": total,
        "score_pct": round(100.0 * passed / total, 1),
        "tasks": tasks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 16-task deterministic quality gate against OpenAI-compatible server")
    ap.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    print(f"\n=== QUALITY EVAL v2 (16 tasks): {args.name} ===", flush=True)
    res = run_eval(args.base_url, args.name)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"eval_{args.name}.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"  Score: {res['passed']}/{res['total']} ({res['score_pct']}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
