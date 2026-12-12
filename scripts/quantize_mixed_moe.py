#!/usr/bin/env python3
"""
Convert a Qwen4-35B-A3B 4-bit (MLX affine gs=64) safetensors checkpoint into a
Mixed-Precision Q3-Routed-MoE checkpoint for qwen4-metal4 (Stage 5 Lever 3).

What stays 4-bit / BF16 (100% untouched):
  - Embeddings, LM head, GDN/Attention projections, HyperConnections, Norms,
    Routers, and Shared Experts.

What gets quantized to lo16/hi16 3-bit affine (gs=64, -25% weight DRAM):
  - Routed MoE experts: model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj
    (optionally keeping down_proj and/or edge layers at Q4 via CLI flags).

Each 64-weight group uses BF16-aware MSE-optimal clipping + 1-step affine OLS
refinement so quality stays >= 15/16 on the deterministic 16-task eval gate.
Pure Python + NumPy (no PyTorch or MLX required).
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

SWITCH_RE = re.compile(
    r"^(model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate|up|down)_proj)\.(weight|scales|biases)$"
)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32, copy=False).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16)


def unpack_q4_group64(w_u32: np.ndarray) -> np.ndarray:
    """w_u32: [..., G, 8] uint32 -> [..., G, 64] float32 (nibbles 0..15)."""
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    nibbles = (w_u32[..., None] >> shifts) & np.uint32(0xF)
    return nibbles.reshape(w_u32.shape[:-1] + (64,)).astype(np.float32)


def pack_q3_lo16_hi16(q_u8: np.ndarray) -> np.ndarray:
    """
    Pack q_u8 of shape [..., N32, 32] (values 0..7) into mometal_q3.h lo16/hi16
    format of shape [..., N32 * 3] uint32.
    """
    q = q_u8.astype(np.uint32)
    q30 = q[..., 30]
    q31 = q[..., 31]

    w0 = (
        q[..., 0]
        | (q[..., 2] << 3)
        | (q[..., 4] << 6)
        | (q[..., 6] << 9)
        | (q[..., 8] << 12)
        | ((q30 & 1) << 15)
        | (q[..., 1] << 16)
        | (q[..., 3] << 19)
        | (q[..., 5] << 22)
        | (q[..., 7] << 25)
        | (q[..., 9] << 28)
        | (((q30 >> 1) & 1) << 31)
    )
    w1 = (
        q[..., 10]
        | (q[..., 12] << 3)
        | (q[..., 14] << 6)
        | (q[..., 16] << 9)
        | (q[..., 18] << 12)
        | (((q30 >> 2) & 1) << 15)
        | (q[..., 11] << 16)
        | (q[..., 13] << 19)
        | (q[..., 15] << 22)
        | (q[..., 17] << 25)
        | (q[..., 19] << 28)
        | ((q31 & 1) << 31)
    )
    w2 = (
        q[..., 20]
        | (q[..., 22] << 3)
        | (q[..., 24] << 6)
        | (q[..., 26] << 9)
        | (q[..., 28] << 12)
        | (((q31 >> 1) & 1) << 15)
        | (q[..., 21] << 16)
        | (q[..., 23] << 19)
        | (q[..., 25] << 22)
        | (q[..., 27] << 25)
        | (q[..., 29] << 28)
        | (((q31 >> 2) & 1) << 31)
    )
    stacked = np.stack([w0, w1, w2], axis=-1)
    return stacked.reshape(q.shape[:-2] + (q.shape[-2] * 3,))


def unpack_q3_lo16_hi16(packed: np.ndarray) -> np.ndarray:
    """Reference unpacker matching mometal_q3.h bit-for-bit (used by self-test)."""
    p = packed.reshape(packed.shape[:-1] + (-1, 3))
    w0, w1, w2 = p[..., 0], p[..., 1], p[..., 2]
    out = np.empty(p.shape[:-1] + (32,), dtype=np.uint8)
    for i in range(5):
        sh = 3 * i
        out[..., 2 * i] = (w0 >> sh) & 7
        out[..., 2 * i + 1] = (w0 >> (16 + sh)) & 7
        out[..., 10 + 2 * i] = (w1 >> sh) & 7
        out[..., 10 + 2 * i + 1] = (w1 >> (16 + sh)) & 7
        out[..., 20 + 2 * i] = (w2 >> sh) & 7
        out[..., 20 + 2 * i + 1] = (w2 >> (16 + sh)) & 7
    out[..., 30] = ((w0 >> 15) & 1) | (((w0 >> 31) & 1) << 1) | (((w1 >> 15) & 1) << 2)
    out[..., 31] = ((w1 >> 31) & 1) | (((w2 >> 15) & 1) << 1) | (((w2 >> 31) & 1) << 2)
    return out


def quantize_groups_q3_mse(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Quantize float32 W of shape [G, 64] to affine 3-bit (q in 0..7) with BF16 scales & biases
    using MSE-optimal clip search + 1-step closed-form OLS refinement.
    Returns (q_u8 [G, 64], sc_u16 [G], bi_u16 [G]).
    """
    wmin = W.min(axis=-1, keepdims=True)
    wmax = W.max(axis=-1, keepdims=True)
    mid = 0.5 * (wmin + wmax)
    half = 0.5 * (wmax - wmin)

    G = W.shape[0]
    best_err = np.full(G, np.inf, dtype=np.float32)
    best_q = np.zeros((G, 64), dtype=np.uint8)
    best_sc = np.zeros(G, dtype=np.uint16)
    best_bi = np.zeros(G, dtype=np.uint16)

    for ratio in (1.00, 0.95, 0.90, 0.85, 0.80):
        lo = mid - ratio * half
        hi = mid + ratio * half
        sc_u16 = f32_to_bf16_u16(np.maximum((hi - lo) / 7.0, 1e-8).squeeze(-1))
        bi_u16 = f32_to_bf16_u16(lo.squeeze(-1))
        sc_f = bf16_u16_to_f32(sc_u16)[:, None]
        bi_f = bf16_u16_to_f32(bi_u16)[:, None]

        q_f = np.clip(np.rint((W - bi_f) / np.maximum(sc_f, 1e-12)), 0.0, 7.0)
        diff = W - (q_f * sc_f + bi_f)
        err = np.einsum("ij,ij->i", diff, diff)

        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_q[better] = q_f[better].astype(np.uint8)
            best_sc[better] = sc_u16[better]
            best_bi[better] = bi_u16[better]

    # 1-step affine OLS refinement on the winning integer assignments (BF16-aware)
    qf = best_q.astype(np.float32)
    q_mean = qf.mean(axis=-1, keepdims=True)
    w_mean = W.mean(axis=-1, keepdims=True)
    dq = qf - q_mean
    var_q = np.einsum("ij,ij->i", dq, dq)
    cov_wq = np.einsum("ij,ij->i", W - w_mean, dq)
    valid = var_q > 1e-6
    if np.any(valid):
        sc_ols = np.where(valid, np.maximum(cov_wq / np.maximum(var_q, 1e-6), 1e-8), 1e-8)
        bi_ols = w_mean.squeeze(-1) - sc_ols * q_mean.squeeze(-1)
        sc_u16 = f32_to_bf16_u16(sc_ols)
        bi_u16 = f32_to_bf16_u16(bi_ols)
        sc_f = bf16_u16_to_f32(sc_u16)[:, None]
        bi_f = bf16_u16_to_f32(bi_u16)[:, None]
        q_new = np.clip(np.rint((W - bi_f) / np.maximum(sc_f, 1e-12)), 0.0, 7.0)
        diff = W - (q_new * sc_f + bi_f)
        err = np.einsum("ij,ij->i", diff, diff)
        better = valid & (err < best_err)
        if np.any(better):
            best_q[better] = q_new[better].astype(np.uint8)
            best_sc[better] = sc_u16[better]
            best_bi[better] = bi_u16[better]

    return best_q, best_sc, best_bi


def quantize_switch_proj(
    w_u32: np.ndarray,
    s_u16: np.ndarray,
    b_u16: np.ndarray,
    chunk_experts: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [E, out, in//8] Q4 + BF16 scales/biases -> [E, out, (in//32)*3] Q3."""
    E, out_dim, kw4 = w_u32.shape
    in_dim = kw4 * 8
    kg = in_dim // 64
    kw3 = (in_dim // 32) * 3

    out_w = np.empty((E, out_dim, kw3), dtype=np.uint32)
    out_s = np.empty((E, out_dim, kg), dtype=np.uint16)
    out_b = np.empty((E, out_dim, kg), dtype=np.uint16)

    for e0 in range(0, E, chunk_experts):
        e1 = min(e0 + chunk_experts, E)
        cE = e1 - e0
        w_sub = w_u32[e0:e1].reshape(cE, out_dim, kg, 8)
        s_sub = bf16_u16_to_f32(s_u16[e0:e1])
        b_sub = bf16_u16_to_f32(b_u16[e0:e1])

        W = unpack_q4_group64(w_sub) * s_sub[..., None] + b_sub[..., None]
        G = cE * out_dim * kg
        q_u8, sc_u16, bi_u16 = quantize_groups_q3_mse(W.reshape(G, 64))

        out_w[e0:e1] = pack_q3_lo16_hi16(q_u8.reshape(cE, out_dim, in_dim // 32, 32))
        out_s[e0:e1] = sc_u16.reshape(cE, out_dim, kg)
        out_b[e0:e1] = bi_u16.reshape(cE, out_dim, kg)

    return out_w, out_s, out_b


def should_quantize(
    layer_idx: int,
    proj: str,
    num_layers: int,
    keep_down_q4: bool,
    keep_edge_layers: int,
    keep_down_q4_layers: frozenset[int] = frozenset(),
) -> bool:
    if proj == "down" and (keep_down_q4 or layer_idx in keep_down_q4_layers):
        return False
    if keep_edge_layers > 0:
        if layer_idx < keep_edge_layers or layer_idx >= (num_layers - keep_edge_layers):
            return False
    return True


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return hdr, 8 + hdr_len


def process_shard(
    src_path: Path,
    dst_path: Path,
    num_layers: int,
    keep_down_q4: bool,
    keep_edge_layers: int,
    keep_down_q4_layers: frozenset[int] = frozenset(),
) -> tuple[str, int, int, int]:
    """Process one safetensors shard, quantizing selected switch_mlp triplets in-flight."""
    hdr, data_start = read_safetensors_header(src_path)
    meta = hdr.pop("__metadata__", None)

    # Identify switch_mlp triplets to quantize in this shard
    triplets: dict[str, tuple[int, str]] = {}
    for k in hdr:
        m = SWITCH_RE.match(k)
        if m and m.group(4) == "weight":
            prefix = m.group(1)
            layer_idx = int(m.group(2))
            proj = m.group(3)
            if should_quantize(layer_idx, proj, num_layers, keep_down_q4, keep_edge_layers, keep_down_q4_layers):
                triplets[prefix] = (layer_idx, proj)

    src_bytes = src_path.stat().st_size
    new_tensors: dict[str, tuple[str, list[int], bytes | tuple[int, int]]] = {}
    # Store either raw bytes (for quantized tensors) or (src_off, nbytes) to stream-copy untouched tensors!

    q_count = 0
    with open(src_path, "rb") as fin:
        # First quantize the selected triplets
        for prefix in sorted(triplets):
            kw, ks, kb = prefix + ".weight", prefix + ".scales", prefix + ".biases"
            iw, is_, ib = hdr[kw], hdr[ks], hdr[kb]

            def load_arr(info, dtype):
                off0, off1 = info["data_offsets"]
                fin.seek(data_start + off0)
                buf = fin.read(off1 - off0)
                return np.frombuffer(buf, dtype=dtype).reshape(info["shape"])

            w_u32 = load_arr(iw, np.uint32)
            s_u16 = load_arr(is_, np.uint16)
            b_u16 = load_arr(ib, np.uint16)

            qw, qs, qb = quantize_switch_proj(w_u32, s_u16, b_u16)
            new_tensors[kw] = ("U32", list(qw.shape), qw.tobytes())
            new_tensors[ks] = ("BF16", list(qs.shape), qs.tobytes())
            new_tensors[kb] = ("BF16", list(qb.shape), qb.tobytes())
            q_count += 1

        # All other tensors are stream-copied verbatim
        for k, info in hdr.items():
            if k not in new_tensors:
                off0, off1 = info["data_offsets"]
                new_tensors[k] = (info["dtype"], info["shape"], (data_start + off0, off1 - off0))

        # Build output safetensors header (deterministic key order)
        out_hdr = {}
        if meta is not None:
            out_hdr["__metadata__"] = meta
        cur = 0
        ordered_keys = sorted(new_tensors.keys())
        for k in ordered_keys:
            dtype, shape, payload = new_tensors[k]
            nbytes = len(payload) if isinstance(payload, (bytes, bytearray)) else payload[1]
            out_hdr[k] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cur, cur + nbytes],
            }
            cur += nbytes

        hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
        # Pad header with spaces so data starts on an 8-byte boundary
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tmp_path = dst_path.with_suffix(".safetensors.tmp")
        with open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for k in ordered_keys:
                _, _, payload = new_tensors[k]
                if isinstance(payload, (bytes, bytearray)):
                    fout.write(payload)
                else:
                    src_off, nbytes = payload
                    fin.seek(src_off)
                    rem = nbytes
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {k} from {src_path}")
                        fout.write(chunk)
                        rem -= len(chunk)
        os.replace(tmp_path, dst_path)

    dst_bytes = dst_path.stat().st_size
    return src_path.name, q_count, src_bytes, dst_bytes


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    q = rng.integers(0, 8, size=(4, 7, 16, 32), dtype=np.uint8)
    packed = pack_q3_lo16_hi16(q)
    unpacked = unpack_q3_lo16_hi16(packed)
    assert np.array_equal(q, unpacked), "pack/unpack round-trip mismatch!"
    W = rng.normal(0.0, 0.05, size=(128, 64)).astype(np.float32)
    q3, sc, bi = quantize_groups_q3_mse(W)
    W_hat = q3.astype(np.float32) * bf16_u16_to_f32(sc)[:, None] + bf16_u16_to_f32(bi)[:, None]
    rmse = float(np.sqrt(np.mean((W - W_hat) ** 2)))
    assert rmse < 0.015, f"unexpectedly high quantization RMSE: {rmse}"
    print(f"[self-test] PASS (pack/unpack exact, Q3 RMSE={rmse:.5f})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Create Mixed Q3-Routed-MoE Qwen4 checkpoint for qwen4-metal4.")
    ap.add_argument("--src", type=Path, required=True, help="Source 4-bit MLX checkpoint dir")
    ap.add_argument("--dst", type=Path, required=True, help="Destination Mixed-Q3 checkpoint dir")
    ap.add_argument("--keep-down-q4", action="store_true", help="Keep all routed switch_mlp.down_proj at Q4 (only gate+up Q3)")
    ap.add_argument(
        "--keep-down-q4-layers",
        type=str,
        default="",
        help="Comma-separated layer indices whose switch_mlp.down_proj stays Q4 (e.g. '0,1,38,39')",
    )
    ap.add_argument("--keep-edge-layers", type=int, default=0, help="Keep first N and last N layers' routed MoE at Q4")
    ap.add_argument("--workers", type=int, default=4, help="Parallel shard workers (default: 4)")
    ap.add_argument("--self-test", action="store_true", help="Run pack/unpack self-test and exit")
    args = ap.parse_args()

    run_self_test()
    if args.self_test:
        return 0

    src = args.src.expanduser().resolve()
    dst = args.dst.expanduser().resolve()
    if src == dst:
        print("ERROR: --src and --dst must differ", file=sys.stderr)
        return 1
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    num_layers = int(cfg.get("text_config", cfg).get("num_hidden_layers", 40))

    # Copy all non-safetensors metadata/tokenizer/config files
    for item in src.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, dst / item.name)

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        print(f"ERROR: no .safetensors files in {src}", file=sys.stderr)
        return 1

    keep_down_layers = frozenset(
        int(tok.strip()) for tok in args.keep_down_q4_layers.split(",") if tok.strip()
    )

    t0 = time.perf_counter()
    print(
        f"Quantizing {len(shards)} shards from {src.name} -> {dst.name} "
        f"(layers={num_layers}, keep_down_q4={args.keep_down_q4}, "
        f"keep_down_q4_layers={sorted(keep_down_layers)}, keep_edge_layers={args.keep_edge_layers}, workers={args.workers})"
    )

    tot_src = 0
    tot_dst = 0
    tot_q = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as pool:
        futs = [
            pool.submit(
                process_shard, s, dst / s.name, num_layers, args.keep_down_q4, args.keep_edge_layers, keep_down_layers
            )
            for s in shards
        ]
        for fut in concurrent.futures.as_completed(futs):
            name, q_cnt, sb, db = fut.result()
            tot_src += sb
            tot_dst += db
            tot_q += q_cnt
            print(f"  {name}: {q_cnt} routed MoE tensors -> Q3 | {sb/1e9:.2f} GB -> {db/1e9:.2f} GB", flush=True)

    # Update model.safetensors.index.json if present
    idx_src = src / "model.safetensors.index.json"
    if idx_src.exists():
        idx = json.loads(idx_src.read_text())
        if "metadata" in idx and "total_size" in idx["metadata"]:
            idx["metadata"]["total_size"] = tot_dst
        (dst / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")

    # Record quantization recipe manifest
    recipe = {
        "source": str(src),
        "format": "qwen4-metal4-mixed-q3-moe",
        "routed_moe_bits": 3,
        "routed_moe_packing": "lo16_hi16_u32x3_per_32",
        "group_size": 64,
        "keep_down_q4": args.keep_down_q4,
        "keep_down_q4_layers": sorted(keep_down_layers),
        "keep_edge_layers": args.keep_edge_layers,
        "quantized_tensors": tot_q,
        "src_bytes": tot_src,
        "dst_bytes": tot_dst,
    }
    (dst / "mixed_q3_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")

    dt = time.perf_counter() - t0
    print(
        f"DONE in {dt:.1f}s | {tot_q} routed MoE projections quantized to Q3 | "
        f"{tot_src/1e9:.2f} GB -> {tot_dst/1e9:.2f} GB (-{(1.0 - tot_dst/tot_src)*100:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
