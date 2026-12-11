#!/usr/bin/env python3
"""Automated sweep runner for Qwen4-35B-A3B Metal optimization experiments.

Launches llama-server with each config, waits for /health 200, runs benchmark.py
(and optionally eval_quality.py), captures server logs, and cleanly terminates
the server before moving to the next config.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from launch import wait_for_health


def kill_port(port: int) -> None:
    try:
        out = subprocess.check_output(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], stderr=subprocess.DEVNULL).decode().strip()
        for line in out.splitlines():
            pid = int(line)
            os.kill(pid, signal.SIGTERM)
        time.sleep(2.0)
    except Exception:
        pass


def run_single(
    name: str,
    launch_args: list[str],
    port: int,
    run_eval: bool,
    notes: str = "",
) -> bool:
    kill_port(port)
    log_path = Path("logs") / f"server_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "scripts/launch.py", "--port", str(port)] + launch_args
    print(f"\n{'='*70}\n[SWEEP] Starting {name}\n  cmd: {' '.join(cmd)}\n{'='*70}", flush=True)

    log_fh = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    try:
        if not wait_for_health("127.0.0.1", port, timeout_s=240):
            print(f"[SWEEP] FAILED: {name} did not become healthy. Tail of {log_path}:", flush=True)
            log_fh.flush()
            tail = Path(log_path).read_text(errors="replace").splitlines()[-25:]
            print("\n".join(tail), flush=True)
            return False

        # Run benchmark
        b_cmd = [
            sys.executable, "scripts/benchmark.py",
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--port", str(port),
            "--name", name,
            "--notes", notes,
        ]
        subprocess.check_call(b_cmd)

        if run_eval:
            e_cmd = [
                sys.executable, "scripts/eval_quality.py",
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--name", name,
            ]
            subprocess.check_call(e_cmd)

        ok = True
    except Exception as e:
        print(f"[SWEEP] ERROR in {name}: {e}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
        kill_port(port)
        log_fh.close()
        time.sleep(2.0)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a single named sweep config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--notes", default="")
    ap.add_argument("--eval", action="store_true", help="Also run deterministic quality gate")
    ap.add_argument("launch_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    l_args = args.launch_args
    if l_args and l_args[0] == "--":
        l_args = l_args[1:]
    if not run_single(args.name, l_args, args.port, args.eval, args.notes):
        sys.exit(1)


if __name__ == "__main__":
    main()
