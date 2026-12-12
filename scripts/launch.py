#!/usr/bin/env python3
"""One-command launcher for Qwen4-35B-A3B on Apple Silicon (Metal / llama.cpp or MLX).

Supports:
  --mode quality|balanced|fast
  --engine llamacpp|mlx
  --quant UD-Q8_K_XL|UD-Q6_K_XL|UD-Q5_K_XL|UD-Q4_K_XL|UD-Q4_K_M|UD-Q3_K_XL
  --ple gpu|cpu|lazy
  --kv-cache f16|q8_0|q4_0
  --mtp on|off
  --draft-max N
  --batch N --ubatch N --ctx N --parallel N
  --no-mmap / --mmap
  --vision (attach mmproj-BF16.gguf)
  --background (daemonize and wait for /health 200)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from detect_mac import (
    DEFAULT_DFLASH2_DIR,
    DEFAULT_DFLASH2_Q8,
    DEFAULT_METAL4_BIN,
    DEFAULT_METAL4_MIXED_Q3_DIR,
    DEFAULT_METAL4_MODEL_DIR,
    DEFAULT_MODEL_DIR,
    QUANT_CATALOG,
    REPO_ID,
    detect_hardware,
    recommend_profile,
)


def resolve_gguf_path(model_dir: Path, quant: str) -> Path:
    if quant not in QUANT_CATALOG:
        raise ValueError(f"Unknown quant '{quant}'. Choose from: {', '.join(QUANT_CATALOG)}")
    entry = QUANT_CATALOG[quant]
    shard1 = Path(entry["abs_shard1"]) if "abs_shard1" in entry else (model_dir / entry["shard1"])
    if not shard1.exists():
        raise FileNotFoundError(
            f"Model shard not found: {shard1}\n"
            f"Download with:\n"
            f"  hf download {REPO_ID} --include \"{quant}/*\" \"mmproj-BF16.gguf\" --local-dir \"{model_dir}\""
        )
    return shard1


def wait_for_health(host: str, port: int, timeout_s: int = 180) -> bool:
    urls = [f"http://{host}:{port}/health", f"http://{host}:{port}/v1/models"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
        time.sleep(1.0)
    return False


def build_metal4_cmd(args: argparse.Namespace) -> list[str]:
    m4_bin = Path(os.environ.get("QWEN4_METAL4_BIN") or DEFAULT_METAL4_BIN)
    if not m4_bin.exists():
        raise FileNotFoundError(
            f"qwen4-metal4 binary not found: {m4_bin}\n"
            f"Build with:\n"
            f"  cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release && "
            f"cmake --build metal4_engine/build -j --target qwen4-metal4"
        )
    model_dir = Path(DEFAULT_METAL4_MIXED_Q3_DIR) if args.mixed_q3 else Path(args.metal4_model)
    if not model_dir.exists():
        if args.mixed_q3:
            raise FileNotFoundError(
                f"Mixed-Q3 MoE checkpoint not found: {model_dir}\n"
                f"Generate the Stage 6 surgical 4-layer Mixed-Q3 checkpoint (14.49 GB mmap, 16/16 plain / 15/16 DF2) with:\n"
                f"  python3 scripts/quantize_mixed_moe.py --src \"{DEFAULT_METAL4_MODEL_DIR}\" --dst \"{model_dir}\" --keep-down-q4-layers 0,1,38,39"
            )
        raise FileNotFoundError(
            f"Metal 4 model directory not found: {model_dir}\n"
            f"Download with:\n"
            f"  hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir \"{model_dir}\""
        )
    kv_bits = "8"
    if args.kv_cache == "f16":
        kv_bits = "16"
    elif args.kv_cache == "q4_0":
        kv_bits = "4"

    cmd = [
        str(m4_bin), "serve", str(model_dir),
        "--host", args.host,
        "--port", str(args.port),
        "--kv-bits", kv_bits,
    ]
    if args.no_dflash or args.spec_type == "none":
        cmd += ["--no-dflash", "--mtp", "off"]
    else:
        df_dir = Path(args.dflash_model) if args.dflash_model else DEFAULT_DFLASH2_DIR
        if df_dir.exists():
            cmd += ["--dflash", str(df_dir)]
        else:
            print(f"[warn] DFlash2 drafter not found at {df_dir}; starting plain Metal 4 decode.", file=sys.stderr)
            cmd += ["--no-dflash", "--mtp", "off"]
    return cmd


def build_llamacpp_cmd(args: argparse.Namespace, rec: dict, model_path: Path) -> list[str]:
    llama_bin = os.environ.get("LLAMA_SERVER_BIN") or "llama-server"
    cmd = [
        llama_bin,
        "-m", str(model_path),
        "--host", args.host,
        "--port", str(args.port),
        "-c", str(args.ctx or rec["ctx_size"]),
        "-np", str(args.parallel or rec["parallel"]),
        "-ngl", str(args.ngl if args.ngl is not None else rec["n_gpu_layers"]),
        "-fa", args.flash_attn or rec["flash_attn"],
        "-ctk", args.kv_cache or rec["kv_cache_k"],
        "-ctv", args.kv_cache or rec["kv_cache_v"],
        "-b", str(args.batch or rec["batch_size"]),
        "-ub", str(args.ubatch or rec["ubatch_size"]),
        "-t", str(args.threads or rec["threads"]),
        "--metrics",
    ]

    ple = args.ple or rec["ple_placement"]
    if ple == "cpu":
        cmd += ["-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off"]
    elif ple == "lazy":
        cmd += ["--lazy-mode", "on"]
    elif ple == "gpu":
        # Explicitly disable lazy-mode (which defaults to 'auto' for >4 GiB tensors)
        # so per_layer_token_embd stays resident in unified GPU memory.
        cmd += ["--lazy-mode", "off"]
    # ple == "auto": omit --lazy-mode to preserve llama-server's default behavior

    spec_type = args.spec_type
    if spec_type is None:
        if args.mtp == "on":
            spec_type = "draft-mtp"
        elif args.mtp == "off":
            spec_type = "none"
        else:
            spec_type = rec.get("spec_type", "none")

    if spec_type == "draft-dflash2":
        dflash_path = Path(args.dflash_model) if args.dflash_model else DEFAULT_DFLASH2_Q8
        if not dflash_path.exists():
            raise FileNotFoundError(f"DFlash2 draft GGUF not found: {dflash_path}")
        cmd += [
            "--spec-type", "draft-dflash2",
            "--spec-draft-model", str(dflash_path),
            "--spec-draft-n-max", str(args.draft_max if args.draft_max is not None else 4),
            "--spec-draft-p-min", "0",
        ]
    elif spec_type == "draft-mtp":
        cmd += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(args.draft_max if args.draft_max is not None else rec.get("spec_draft_max", 3)),
        ]
    else:
        cmd += ["--spec-type", "none"]

    if args.qsa_topk is not None:
        cmd += ["--override-kv", f"qwen4exp.attention.indexer.top_k=int:{args.qsa_topk}"]

    if args.load_mode:
        cmd += ["--load-mode", args.load_mode]
    elif args.no_mmap and args.mlock:
        cmd += ["--load-mode", "mlock"]
    elif args.no_mmap:
        cmd += ["--load-mode", "none"]
    elif args.mlock:
        cmd += ["--load-mode", "mmap+mlock"]
    if args.reasoning_off:
        cmd += ["--reasoning-budget", "0"]

    if args.vision:
        mmproj = Path(args.model_dir) / "mmproj-BF16.gguf"
        if mmproj.exists():
            cmd += ["--mmproj", str(mmproj)]
        else:
            print(f"[warn] --vision requested but {mmproj} not found; continuing text-only.", file=sys.stderr)

    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch Qwen4-35B-A3B inference server on Apple Silicon")
    ap.add_argument("--mode", choices=["quality", "balanced", "fast"], default="balanced")
    ap.add_argument("--engine", choices=["metal4", "llamacpp", "mlx"], default="metal4")
    ap.add_argument("--metal4-model", type=str, default=str(DEFAULT_METAL4_MODEL_DIR), help="4-bit MLX affine model dir for --engine metal4")
    ap.add_argument("--mixed-q3", action="store_true", help="Use Stage 6 surgical 4-layer Mixed-Q3 routed MoE checkpoint (14.49 GB mmap, ~/models/Qwen4-35B-A3B-Mixed-Q3MoE)")
    ap.add_argument("--no-dflash", action="store_true", help="Disable DFlash2 speculative decoding (--engine metal4)")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--quant", type=str, default=None, help="Override quant tier (e.g. UD-Q8_K_XL, UD-Q6_K_XL, UD-Q4_K_XL)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--ngl", type=int, default=None)
    ap.add_argument("--flash-attn", choices=["on", "off", "auto"], default=None)
    ap.add_argument("--kv-cache", choices=["f16", "q8_0", "q4_0"], default=None)
    ap.add_argument("--ple", choices=["gpu", "cpu", "lazy", "auto"], default=None)
    ap.add_argument("--mtp", choices=["on", "off"], default=None)
    ap.add_argument("--spec-type", choices=["none", "draft-mtp", "draft-dflash2"], default=None)
    ap.add_argument("--dflash-model", type=str, default=None, help="Path to DFlash2 GGUF or safetensors drafter")
    ap.add_argument("--dflash-quant-bits", type=int, choices=[4, 8], default=None, help="Quantize MLX DFlash2 draft linear layers (4 or 8)")
    ap.add_argument("--mlx-model", type=str, default=str(Path.home() / "models" / "Qwen4-35B-A3B-Uncensored-MLX-MXFP4"), help="Local MLX model dir or HF repo for --engine mlx")
    ap.add_argument("--fused-kernels", action="store_true", help="Enable Stage 3 custom fused Metal 4 kernels (--engine mlx)")
    ap.add_argument("--draft-max", type=int, default=None)
    ap.add_argument("--qsa-topk", type=int, default=None, help="Override qwen4exp.attention.indexer.top_k (e.g. 256)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--ubatch", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--load-mode", choices=["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"], default=None)
    ap.add_argument("--no-mmap", action="store_true")
    ap.add_argument("--mlock", action="store_true")
    ap.add_argument("--reasoning-off", action="store_true", help="Set --reasoning-budget 0")
    ap.add_argument("--vision", action="store_true", help="Attach mmproj-BF16.gguf if present")
    ap.add_argument("--background", action="store_true", help="Start detached, wait for /health 200, write PID")
    ap.add_argument("--log-file", type=Path, default=Path("logs/server.log"))
    ap.add_argument("--pid-file", type=Path, default=Path("logs/server.pid"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hw = detect_hardware()
    rec = recommend_profile(hw, mode=args.mode)
    quant = args.quant or rec["quant"]

    if args.engine == "metal4":
        cmd = build_metal4_cmd(args)
    elif args.engine == "mlx":
        repo_root = Path(__file__).resolve().parent.parent
        venv_py = repo_root / ".venv" / "bin" / "python"
        py_bin = str(venv_py) if venv_py.exists() else sys.executable
        cmd = [
            py_bin, "-u", str(repo_root / "scripts" / "mlx_server.py"),
            "--model", args.mlx_model,
            "--host", args.host,
            "--port", str(args.port),
        ]
        if args.spec_type == "draft-dflash2" or args.dflash_model:
            df_dir = args.dflash_model or str(Path.home() / "models" / "Qwen4-35B-A3B-Dflash2")
            cmd += ["--dflash-model", df_dir]
            if args.draft_max is not None:
                cmd += ["--dflash-n-draft", str(args.draft_max)]
            if args.dflash_quant_bits is not None:
                cmd += ["--dflash-quant-bits", str(args.dflash_quant_bits)]
        if args.fused_kernels:
            cmd += ["--fused-kernels"]
    else:
        model_path = resolve_gguf_path(args.model_dir, quant)
        cmd = build_llamacpp_cmd(args, rec, model_path)

    print("Launch command:")
    print("  " + " ".join(cmd))
    if args.dry_run:
        return

    if args.background:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        args.pid_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(args.log_file, "w")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
        args.pid_file.write_text(str(proc.pid))
        print(f"Started PID {proc.pid}, waiting for http://{args.host}:{args.port}/health ...")
        if wait_for_health(args.host, args.port, timeout_s=240):
            print(f"READY: http://{args.host}:{args.port}/v1 (PID {proc.pid})")
        else:
            proc.terminate()
            sys.exit(f"Server failed to become healthy within 240s. Check {args.log_file}")
    else:
        proc = subprocess.Popen(cmd)
        def _stop(_sig, _frame):
            proc.terminate()
        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        sys.exit(proc.wait())


if __name__ == "__main__":
    main()
