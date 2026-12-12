#!/usr/bin/env python3
"""Hardware-agnostic Apple Silicon detector & Qwen4-35B-A3B config recommender.

Detects chip model, GPU cores, Metal version, unified RAM, free disk space,
installed inference engines (llama.cpp / mlx-lm), and active GPU contention,
then outputs the optimal quant and runtime flags for the machine tier.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REPO_ID = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
DEFAULT_MODEL_DIR = Path.home() / "models" / "Qwen4-35B-A3B-abliterated-UD-GGUF"
DEFAULT_GSQ_DIR = Path.home() / "models" / "Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"
DEFAULT_DFLASH2_Q8 = Path.home() / "models" / "Qwen4-35B-A3B-DFlash2-GGUF" / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
DEFAULT_METAL4_MODEL_DIR = Path.home() / "models" / "Qwen4-35B-A3B-4bit"
DEFAULT_METAL4_MIXED_Q3_DIR = Path.home() / "models" / "Qwen4-35B-A3B-Mixed-Q3MoE"
DEFAULT_DFLASH2_DIR = Path.home() / "models" / "Qwen4-35B-A3B-Dflash2"
DEFAULT_METAL4_BIN = Path(__file__).resolve().parent.parent / "metal4_engine" / "build" / "qwen4-metal4"

QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "UD-Q8_K_XL": {
        "gb": 62.3,
        "min_ram_gb": 96,
        "shard1": "UD-Q8_K_XL/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf",
        "quality_note": "Near-lossless reference (8-bit dynamic + full PLE)",
    },
    "UD-Q6_K_XL": {
        "gb": 52.2,
        "min_ram_gb": 64,
        "shard1": "UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf",
        "quality_note": "High quality, ~16% smaller footprint than Q8",
    },
    "UD-Q5_K_XL": {
        "gb": 43.2,
        "min_ram_gb": 64,
        "shard1": "UD-Q5_K_XL/Qwen4-35B-A3B-abliterated-UD-Q5_K_XL-00001-of-00002.gguf",
        "quality_note": "Strong quality-to-speed balance",
    },
    "UD-Q4_K_XL": {
        "gb": 36.2,
        "min_ram_gb": 48,
        "shard1": "UD-Q4_K_XL/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf",
        "quality_note": "Fastest high-quality quant, ideal for 48-64GB Macs or max tok/s",
    },
    "UD-Q4_K_M": {
        "gb": 34.0,
        "min_ram_gb": 48,
        "shard1": "UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf",
        "quality_note": "Compact 4-bit standard quant",
    },
    "GSQ-RCO-IQ3_XXS": {
        "gb": 15.5,
        "min_ram_gb": 24,
        "abs_shard1": str(DEFAULT_GSQ_DIR / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf"),
        "shard1": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf",
        "quality_note": "SC117 abliterated GSQ-RCO IQ3_XXS (15.5 GB Shard-1 + shared PLE Shard-2)",
    },
    "UD-Q3_K_XL": {
        "gb": 28.0,
        "min_ram_gb": 32,
        "shard1": "UD-Q3_K_XL/Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf",
        "quality_note": "Fits 32-36GB Macs with PLE on CPU",
    },
}


def _run(cmd: list[str], timeout: int = 8) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


@dataclass
class MacHardware:
    chip: str
    cpu_cores: int
    perf_cores: int
    gpu_cores: int | None
    metal_version: str
    has_metal4: bool
    has_metal4_nax: bool
    metal4_engine_path: str | None
    ram_gb: int
    disk_free_gb: float
    macos_version: str
    llama_server_path: str | None
    llama_server_version: str | None
    mlx_lm_available: bool
    gpu_contention_notes: list[str]


def detect_hardware() -> MacHardware:
    chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    cpu_cores = int(_run(["sysctl", "-n", "hw.ncpu"]) or os.cpu_count() or 8)
    fast_cores = 0
    for lvl in (0, 1):
        name = _run(["sysctl", "-n", f"hw.perflevel{lvl}.name"]).lower()
        cnt = _run(["sysctl", "-n", f"hw.perflevel{lvl}.logicalcpu"])
        if cnt.isdigit() and (lvl == 0 or name in ("super", "performance")):
            fast_cores += int(cnt)
    perf_cores = fast_cores if fast_cores > 0 else max(4, cpu_cores // 2)
    ram_bytes = int(_run(["sysctl", "-n", "hw.memsize"]) or "0")
    ram_gb = round(ram_bytes / (1024**3)) if ram_bytes else 0

    gpu_cores = None
    metal_version = "unknown"
    disp = _run(["system_profiler", "SPDisplaysDataType"])
    for line in disp.splitlines():
        s = line.strip()
        if s.startswith("Total Number of Cores:"):
            val = s.split(":", 1)[1].strip()
            if val.isdigit():
                gpu_cores = int(val)
        elif s.startswith("Metal Support:"):
            metal_version = s.split(":", 1)[1].strip()

    du = shutil.disk_usage(Path.home())
    disk_free_gb = round(du.free / (1024**3), 1)
    macos_version = _run(["sw_vers", "-productVersion"]) or platform.mac_ver()[0]

    llama_path = shutil.which("llama-server")
    llama_ver = None
    if llama_path:
        v = _run([llama_path, "--version"])
        llama_ver = v.splitlines()[0] if v else None

    mlx_ok = False
    try:
        __import__("mlx_lm")
        mlx_ok = True
    except Exception:
        mlx_ok = False

    contention: list[str] = []
    ps_out = _run(["ps", "-Ao", "pcpu,comm"])
    for line in ps_out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        try:
            cpu = float(parts[0])
        except ValueError:
            continue
        comm = parts[1]
        if cpu >= 25.0 and any(k in comm for k in ("Lattice", "Blender", "ComfyUI", "ffmpeg", "llama-server")):
            contention.append(f"{Path(comm).name} ({cpu:.0f}% CPU)")

    has_metal4 = "Metal 4" in metal_version
    has_metal4_nax = has_metal4 and any(m in chip for m in ("M5", "M6", "M7"))
    m4_bin = str(DEFAULT_METAL4_BIN) if DEFAULT_METAL4_BIN.exists() else None

    return MacHardware(
        chip=chip,
        cpu_cores=cpu_cores,
        perf_cores=perf_cores,
        gpu_cores=gpu_cores,
        metal_version=metal_version,
        has_metal4=has_metal4,
        has_metal4_nax=has_metal4_nax,
        metal4_engine_path=m4_bin,
        ram_gb=ram_gb,
        disk_free_gb=disk_free_gb,
        macos_version=macos_version,
        llama_server_path=llama_path,
        llama_server_version=llama_ver,
        mlx_lm_available=mlx_ok,
        gpu_contention_notes=contention,
    )


def recommend_profile(hw: MacHardware, mode: str = "balanced") -> dict[str, Any]:
    """Return recommended quant & llama.cpp Metal flags for a given Mac tier & mode."""
    mode = mode.lower()
    if mode not in ("quality", "balanced", "fast"):
        raise ValueError(f"Unsupported mode: {mode}")

    # Tier selection based on unified memory (defaults empirically verified on M5 Max 128 GB)
    if hw.ram_gb >= 96:
        tier = "128GB+ Ultra/Max"
        quant_by_mode = {"quality": "UD-Q8_K_XL", "balanced": "UD-Q6_K_XL", "fast": "UD-Q4_K_XL"}
        parallel = 4
        ctx_size = 131072  # 32,768 tokens per slot across 4 parallel slots
        ple_mode = "cpu"   # -ot per_layer_token_embd=CPU --lazy-mode off beat GPU & lazy under Metal MTP
        kv_cache = "q8_0"  # beat q4_0 on decode speed, MTP acceptance, and 4x concurrent throughput
    elif hw.ram_gb >= 64:
        tier = "64GB Pro/Max"
        quant_by_mode = {"quality": "UD-Q6_K_XL", "balanced": "UD-Q4_K_XL", "fast": "UD-Q4_K_XL"}
        parallel = 2
        ctx_size = 65536  # 32,768 tokens per slot across 2 parallel slots
        ple_mode = "cpu"
        kv_cache = "q8_0"
    else:
        tier = "32-48GB Base/Pro"
        quant_by_mode = {"quality": "UD-Q4_K_XL", "balanced": "UD-Q3_K_XL", "fast": "UD-Q3_K_XL"}
        parallel = 1
        ctx_size = 16384
        ple_mode = "cpu"
        kv_cache = "q8_0"

    quant = quant_by_mode[mode]
    # Empirically verified on idle Apple M5 Max:
    # - UD-Q8_K_XL & UD-Q6_K_XL are bandwidth-bound -> MTP d=3 gives +70% (Q8) / +11% (Q6) decode boost.
    # - UD-Q4_K_XL already decodes at 81.7 tok/s -> MTP overhead hurts (69.6 tok/s), so MTP off wins both 1x and 4x.
    use_mtp = quant in ("UD-Q8_K_XL", "UD-Q6_K_XL", "UD-Q5_K_XL")
    return {
        "tier": tier,
        "mode": mode,
        "engine": "llamacpp",
        "quant": quant,
        "quant_gb": QUANT_CATALOG[quant]["gb"],
        "ctx_size": ctx_size,
        "flash_attn": "on",
        "kv_cache_k": kv_cache,
        "kv_cache_v": kv_cache,
        "ple_placement": ple_mode,
        "spec_type": "draft-mtp" if use_mtp else "none",
        "spec_draft_max": 3,
        "batch_size": 2048,
        "ubatch_size": 512,
        "threads": min(12, hw.perf_cores),
        "n_gpu_layers": 99,
        "parallel": parallel,
        "fused_metal4_kernels": hw.has_metal4,
        "metal4_nax_prefill": hw.has_metal4_nax,
        "recommended_metal4_model": str(DEFAULT_METAL4_MODEL_DIR),
        "recommended_metal4_mixed_q3_model": str(DEFAULT_METAL4_MIXED_Q3_DIR),
        "recommended_mlx_model": str(Path.home() / "models" / "Qwen4-35B-A3B-Uncensored-MLX-MXFP4"),
        "recommended_dflash2_dir": str(DEFAULT_DFLASH2_DIR),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect Apple Silicon hardware and recommend Qwen4-35B-A3B config")
    ap.add_argument("--mode", choices=["quality", "balanced", "fast"], default="balanced")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args()

    hw = detect_hardware()
    rec = recommend_profile(hw, mode=args.mode)

    if args.json:
        print(json.dumps({"hardware": asdict(hw), "recommendation": rec}, indent=2))
        return

    print(f"Chip:         {hw.chip} ({hw.gpu_cores or '?'} GPU cores, {hw.metal_version})")
    print(f"Memory:       {hw.ram_gb} GB unified RAM | Free disk: {hw.disk_free_gb} GB")
    print(f"CPU cores:    {hw.cpu_cores} total ({hw.perf_cores} performance)")
    print(f"llama-server: {hw.llama_server_path or 'NOT FOUND'} ({hw.llama_server_version or '-'})")
    print(f"qwen4-metal4: {hw.metal4_engine_path or 'not built (cmake -B metal4_engine/build && cmake --build metal4_engine/build -j)'}")
    print(f"Metal 4 NAX:  {'ENABLED (Apple10/M5+)' if hw.has_metal4_nax else 'automatic Metal 3.0 fallback (M1-M4)'}")
    print(f"Mixed-Q3 MoE: {'ready (' + str(DEFAULT_METAL4_MIXED_Q3_DIR) + ')' if DEFAULT_METAL4_MIXED_Q3_DIR.exists() else 'not generated (run scripts/quantize_mixed_moe.py --keep-down-q4-layers 0,1,38,39)'}")
    print(f"mlx-lm:       {'installed' if hw.mlx_lm_available else 'not installed'}")
    if hw.gpu_contention_notes:
        print(f"Contention:   {', '.join(hw.gpu_contention_notes)}")
    print(f"\nRecommended ({rec['tier']} / mode={rec['mode']}):")
    print(f"  Quant:      {rec['quant']} (~{rec['quant_gb']} GB)")
    print(f"  Flags:      -ngl {rec['n_gpu_layers']} -fa {rec['flash_attn']} -ctk {rec['kv_cache_k']} -ctv {rec['kv_cache_v']} "
          f"--spec-type {rec['spec_type']} --draft-max {rec['spec_draft_max']} "
          f"-b {rec['batch_size']} -ub {rec['ubatch_size']} -c {rec['ctx_size']} -np {rec['parallel']}")


if __name__ == "__main__":
    main()
