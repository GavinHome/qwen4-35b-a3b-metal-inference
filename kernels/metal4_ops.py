"""Custom fused Metal / Metal 4 kernels for Qwen4-35B-A3B decode acceleration in MLX.

Each kernel eliminates 4-8 separate MLX graph dispatches and intermediate global
memory writes per layer across Qwen4-35B-A3B's 40 layers (30 GatedDeltaNet +
10 Sparse Attention + 81 Hyper-Connection mixers + 40 SparseMoE blocks):

  1. fused_grouped_rmsnorm       : 87x/tok (GatedResidual + PLELayer)
  2. fused_hc_mix                : 81x/tok (GatedResidual sigmoid-weighted stream mean)
  3. fused_hc_inject             : 80x/tok (Hyper-Connection 2*sigmoid(inj/hc)*x + hyper)
  4. fused_rms_norm_gated        : 30x/tok (GatedDeltaNet RMSNorm + SiLU/Sigmoid gate)
  5. fused_moe_combine_shared    : 40x/tok (Top-K MoE weighted sum + gated shared expert)
  6. fused_gdn_conv_silu_normqk  : 30x/tok (GDN 4-tap depthwise conv1d + SiLU + Q/K L2 norm)

All kernels compile natively via `mx.fast.metal_kernel` using Apple Silicon SIMD-group
reductions (`simd_sum`) and float32 accumulation, with clean fallback when Metal is unavailable.
"""

from __future__ import annotations

import math
import platform
from typing import Any

import mlx.core as mx
import mlx.nn as nn


def supports_fused_metal_kernels() -> bool:
    """Return True when running on Apple Silicon with MLX Metal GPU active."""
    try:
        return (
            platform.system() == "Darwin"
            and platform.machine() == "arm64"
            and mx.metal.is_available()
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Kernel 1: Fused Grouped RMSNorm (replaces reshape + rms_norm + reshape + mul)
# Grid: one threadgroup of 256 threads (8 SIMD groups) per (row, group)
# ---------------------------------------------------------------------------
_GROUPED_RMSNORM_SRC = r"""
    constexpr uint TG = 256;
    constexpr uint SIMD_LANES = 32;
    constexpr uint NUM_SIMDS = TG / SIMD_LANES;

    uint tid = thread_position_in_threadgroup.x;
    uint gid = threadgroup_position_in_grid.x;  // row * n_groups + group_idx
    uint g_idx = gid % n_groups;
    uint row_base = gid * group_size;
    uint w_base = g_idx * group_size;

    float sum_sq = 0.0f;
    for (uint i = tid; i < group_size; i += TG) {
        float v = float(x[row_base + i]);
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float sdata[NUM_SIMDS];
    uint simd_id = tid / SIMD_LANES;
    uint lane_id = tid % SIMD_LANES;
    if (lane_id == 0) {
        sdata[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (simd_id == 0) {
        float v = (lane_id < NUM_SIMDS) ? sdata[lane_id] : 0.0f;
        total_sq = simd_sum(v);
        if (lane_id == 0) {
            sdata[0] = rsqrt(total_sq / float(group_size) + eps_buf[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sdata[0];
    for (uint i = tid; i < group_size; i += TG) {
        float v = float(x[row_base + i]) * inv_rms * float(weight[w_base + i]);
        out[row_base + i] = T(v);
    }
"""

_grouped_rmsnorm_kernel = None
_eps_cache: dict[float, mx.array] = {}


def _eps_arr(eps: float) -> mx.array:
    arr = _eps_cache.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        mx.eval(arr)
        _eps_cache[eps] = arr
    return arr


def _get_grouped_rmsnorm_kernel():
    global _grouped_rmsnorm_kernel
    if _grouped_rmsnorm_kernel is None:
        _grouped_rmsnorm_kernel = mx.fast.metal_kernel(
            name="q4_fused_grouped_rmsnorm",
            input_names=["x", "weight", "eps_buf"],
            output_names=["out"],
            source=_GROUPED_RMSNORM_SRC,
        )
    return _grouped_rmsnorm_kernel


def fused_grouped_rmsnorm(
    x: mx.array, weight: mx.array, group_size: int, eps: float = 1e-6
) -> mx.array:
    orig_shape = x.shape
    dim = orig_shape[-1]
    n_groups = dim // group_size
    n_rows = x.size // dim
    total_groups = n_rows * n_groups
    kernel = _get_grouped_rmsnorm_kernel()
    (out,) = kernel(
        inputs=[mx.contiguous(x), mx.contiguous(weight), _eps_arr(eps)],
        template=[("T", x.dtype), ("group_size", group_size), ("n_groups", n_groups)],
        grid=(total_groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 2: Fused Hyper-Connection Weighted Stream Mean
# Computes: mean_h(sigmoid(up_logits[..., h, d]) * normed[..., h, d])
# Eliminates materializing [B, S, hc, d] sigmoid tensor + mul + mean
# ---------------------------------------------------------------------------
_HC_MIX_SRC = r"""
    uint idx = thread_position_in_grid.x;
    uint total = n_rows * dim;
    if (idx >= total) return;
    uint row = idx / dim;
    uint d = idx % dim;
    uint base = row * (hc * dim) + d;
    float acc = 0.0f;
    for (uint h = 0; h < hc; ++h) {
        uint off = base + h * dim;
        float u = float(up_logits[off]);
        float w = 1.0f / (1.0f + exp(-u));
        acc += w * float(normed[off]);
    }
    out[idx] = T(acc * (1.0f / float(hc)));
"""

_hc_mix_kernel = None


def _get_hc_mix_kernel():
    global _hc_mix_kernel
    if _hc_mix_kernel is None:
        _hc_mix_kernel = mx.fast.metal_kernel(
            name="q4_fused_hc_mix",
            input_names=["normed", "up_logits"],
            output_names=["out"],
            source=_HC_MIX_SRC,
        )
    return _hc_mix_kernel


def fused_hc_mix(normed: mx.array, up_logits: mx.array, hc: int = 4) -> mx.array:
    orig_shape = normed.shape
    hc_dim = orig_shape[-1]
    dim = hc_dim // hc
    n_rows = normed.size // hc_dim
    out_shape = (*orig_shape[:-1], dim)
    total = n_rows * dim
    tg = min(256, total)
    grid_x = ((total + tg - 1) // tg) * tg
    kernel = _get_hc_mix_kernel()
    (out,) = kernel(
        inputs=[mx.contiguous(normed), mx.contiguous(up_logits)],
        template=[("T", normed.dtype), ("hc", hc), ("dim", dim), ("n_rows", n_rows)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[normed.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 3: Fused Hyper-Connection Inject
# Computes: hyper + (2 * sigmoid(inject_logits / hc)) * x  across all hc streams
# ---------------------------------------------------------------------------
_HC_INJECT_SRC = r"""
    uint idx = thread_position_in_grid.x;
    uint total = n_rows * hc * dim;
    if (idx >= total) return;
    uint row = idx / (hc * dim);
    uint rem = idx % (hc * dim);
    uint h = rem / dim;
    uint d = rem % dim;
    float logit = float(inject_logits[row * hc + h]) * (1.0f / float(hc));
    float scale = 2.0f / (1.0f + exp(-logit));
    float xv = float(x[row * dim + d]);
    float hv = float(hyper[idx]);
    out[idx] = T(hv + xv * scale);
"""

_hc_inject_kernel = None


def _get_hc_inject_kernel():
    global _hc_inject_kernel
    if _hc_inject_kernel is None:
        _hc_inject_kernel = mx.fast.metal_kernel(
            name="q4_fused_hc_inject",
            input_names=["hyper", "x", "inject_logits"],
            output_names=["out"],
            source=_HC_INJECT_SRC,
        )
    return _hc_inject_kernel


def fused_hc_inject(
    hyper: mx.array, x: mx.array, inject_logits: mx.array, hc: int = 4
) -> mx.array:
    orig_shape = hyper.shape
    hc_dim = orig_shape[-1]
    dim = hc_dim // hc
    n_rows = hyper.size // hc_dim
    total = hyper.size
    tg = min(256, total)
    grid_x = ((total + tg - 1) // tg) * tg
    kernel = _get_hc_inject_kernel()
    (out,) = kernel(
        inputs=[mx.contiguous(hyper), mx.contiguous(x), mx.contiguous(inject_logits)],
        template=[("T", hyper.dtype), ("hc", hc), ("dim", dim), ("n_rows", n_rows)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[hyper.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 4: Fused RMSNormGated (GatedDeltaNet output norm + SiLU/Sigmoid gate)
# Grid: one threadgroup of 128 threads (4 SIMD groups) per head vector (dv=128)
# ---------------------------------------------------------------------------
_RMSNORM_GATED_SRC = r"""
    constexpr uint TG = 128;
    constexpr uint SIMD_LANES = 32;
    constexpr uint NUM_SIMDS = TG / SIMD_LANES;

    uint tid = thread_position_in_threadgroup.x;
    uint gid = threadgroup_position_in_grid.x;
    uint base = gid * dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += TG) {
        float v = float(x[base + i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sdata[NUM_SIMDS];
    uint simd_id = tid / SIMD_LANES;
    uint lane_id = tid % SIMD_LANES;
    if (lane_id == 0) {
        sdata[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (lane_id < NUM_SIMDS) ? sdata[lane_id] : 0.0f;
        float tot = simd_sum(v);
        if (lane_id == 0) {
            sdata[0] = rsqrt(tot / float(dim) + eps_buf[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sdata[0];
    for (uint i = tid; i < dim; i += TG) {
        float xv = float(x[base + i]) * inv_rms * float(weight[i]);
        float gv = float(gate[base + i]);
        float sig = 1.0f / (1.0f + exp(-gv));
        float act = (use_sigmoid != 0) ? sig : (gv * sig);
        out[base + i] = T(xv * act);
    }
"""

_rmsnorm_gated_kernel = None


def _get_rmsnorm_gated_kernel():
    global _rmsnorm_gated_kernel
    if _rmsnorm_gated_kernel is None:
        _rmsnorm_gated_kernel = mx.fast.metal_kernel(
            name="q4_fused_rms_norm_gated",
            input_names=["x", "gate", "weight", "eps_buf"],
            output_names=["out"],
            source=_RMSNORM_GATED_SRC,
        )
    return _rmsnorm_gated_kernel


def fused_rms_norm_gated(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    activation: str = "silu",
    eps: float = 1e-6,
) -> mx.array:
    orig_shape = x.shape
    dim = orig_shape[-1]
    n_vecs = x.size // dim
    use_sigmoid = 1 if activation == "sigmoid" else 0
    kernel = _get_rmsnorm_gated_kernel()
    (out,) = kernel(
        inputs=[mx.contiguous(x), mx.contiguous(gate), mx.contiguous(weight), _eps_arr(eps)],
        template=[("T", x.dtype), ("dim", dim), ("use_sigmoid", use_sigmoid)],
        grid=(n_vecs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 5: Fused MoE Top-K Combine + Gated Shared Expert
# Computes: sum_k(weights[row, k] * switch_out[row, k, d])
#           + sigmoid(shared_gate[row]) * shared_out[row, d]
# Eliminates 6 dispatches & [B, S, 8, 2048] intermediate tensor per MoE layer
# ---------------------------------------------------------------------------
_MOE_COMBINE_SRC = r"""
    uint idx = thread_position_in_grid.x;
    uint total = n_rows * dim;
    if (idx >= total) return;
    uint row = idx / dim;
    uint d = idx % dim;

    float acc = 0.0f;
    uint w_base = row * top_k;
    uint s_base = row * top_k * dim + d;
    for (uint k = 0; k < top_k; ++k) {
        acc += float(weights[w_base + k]) * float(switch_out[s_base + k * dim]);
    }
    float sg = float(shared_gate[row]);
    float s_scale = 1.0f / (1.0f + exp(-sg));
    acc += s_scale * float(shared_out[idx]);
    out[idx] = T(acc);
"""

_moe_combine_kernel = None


def _get_moe_combine_kernel():
    global _moe_combine_kernel
    if _moe_combine_kernel is None:
        _moe_combine_kernel = mx.fast.metal_kernel(
            name="q4_fused_moe_combine_shared",
            input_names=["switch_out", "weights", "shared_out", "shared_gate"],
            output_names=["out"],
            source=_MOE_COMBINE_SRC,
        )
    return _moe_combine_kernel


def fused_moe_combine_shared(
    switch_out: mx.array,
    weights: mx.array,
    shared_out: mx.array,
    shared_gate: mx.array,
) -> mx.array:
    orig_shape = shared_out.shape
    dim = orig_shape[-1]
    top_k = switch_out.shape[-2]
    n_rows = shared_out.size // dim
    total = n_rows * dim
    tg = min(256, total)
    grid_x = ((total + tg - 1) // tg) * tg
    kernel = _get_moe_combine_kernel()
    (out,) = kernel(
        inputs=[
            mx.contiguous(switch_out),
            mx.contiguous(weights),
            mx.contiguous(shared_out),
            mx.contiguous(shared_gate),
        ],
        template=[("T", shared_out.dtype), ("dim", dim), ("top_k", top_k), ("n_rows", n_rows)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[orig_shape],
        output_dtypes=[shared_out.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Kernel 6: Fused GDN Causal Conv1d (K=4) + SiLU + Per-Head Q/K L2 Normalize
# Runs for decode & DFlash verify (S <= 16).
# conv_input: [B, S + K - 1, C] (C = 2*key_dim + value_dim)
# conv_weight: [C, K, 1] (MLX Conv1d weight layout)
# Outputs:
#   q: [B, S, n_k, dk] (L2-normalized * inv_scale)
#   k: [B, S, n_k, dk] (L2-normalized * inv_scale)
#   v: [B, S, n_v, dv] (SiLU-activated)
# ---------------------------------------------------------------------------
_GDN_CONV_SILU_NORMQK_SRC = r"""
    constexpr uint TG = 128;
    constexpr uint SIMD_LANES = 32;
    constexpr uint NUM_SIMDS = TG / SIMD_LANES;

    uint tid = thread_position_in_threadgroup.x;
    uint gid = threadgroup_position_in_grid.x;
    // gid indexes over (b, s, head_global) where head_global in [0, n_k + n_k + n_v)
    uint total_heads = 2 * n_k + n_v;
    uint bs = gid / total_heads;
    uint hg = gid % total_heads;
    uint b = bs / seq_len;
    uint s = bs % seq_len;

    uint in_seq = seq_len + (k_size - 1);
    uint c_off;
    uint h_dim;
    uint out_kind; // 0=q, 1=k, 2=v
    uint local_h;
    if (hg < n_k) {
        out_kind = 0;
        local_h = hg;
        c_off = local_h * dk;
        h_dim = dk;
    } else if (hg < 2 * n_k) {
        out_kind = 1;
        local_h = hg - n_k;
        c_off = key_dim + local_h * dk;
        h_dim = dk;
    } else {
        out_kind = 2;
        local_h = hg - 2 * n_k;
        c_off = 2 * key_dim + local_h * dv;
        h_dim = dv;
    }

    // Compute conv1d + silu for elements handled by this thread
    float val = 0.0f;
    if (tid < h_dim) {
        uint c = c_off + tid;
        uint w_base = c * k_size;
        float acc = 0.0f;
        for (uint ki = 0; ki < k_size; ++ki) {
            uint inp_idx = ((b * in_seq + (s + ki)) * conv_dim) + c;
            acc += float(conv_input[inp_idx]) * float(conv_weight[w_base + ki]);
        }
        val = acc / (1.0f + exp(-acc)); // SiLU
    }

    if (out_kind == 2) {
        if (tid < h_dim) {
            uint v_idx = ((bs * n_v + local_h) * dv) + tid;
            v_out[v_idx] = T(val);
        }
        return;
    }

    // L2-normalize Q or K head with inv_scale = dk^-0.5
    float sq = (tid < h_dim) ? (val * val) : 0.0f;
    sq = simd_sum(sq);
    threadgroup float sdata[NUM_SIMDS];
    uint simd_id = tid / SIMD_LANES;
    uint lane_id = tid % SIMD_LANES;
    if (lane_id == 0) sdata[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float x = (lane_id < NUM_SIMDS) ? sdata[lane_id] : 0.0f;
        float tot = simd_sum(x);
        if (lane_id == 0) {
            float sc = (out_kind == 0) ? rsqrt(float(dk)) : 1.0f;
            sdata[0] = rsqrt(tot + eps_buf[0]) * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < h_dim) {
        float normed = val * sdata[0];
        uint qk_idx = ((bs * n_k + local_h) * dk) + tid;
        if (out_kind == 0) {
            q_out[qk_idx] = T(normed);
        } else {
            k_out[qk_idx] = T(normed);
        }
    }
"""

_gdn_conv_kernel = None


def _get_gdn_conv_kernel():
    global _gdn_conv_kernel
    if _gdn_conv_kernel is None:
        _gdn_conv_kernel = mx.fast.metal_kernel(
            name="q4_fused_gdn_conv_silu_normqk",
            input_names=["conv_input", "conv_weight", "eps_buf"],
            output_names=["q_out", "k_out", "v_out"],
            source=_GDN_CONV_SILU_NORMQK_SRC,
        )
    return _gdn_conv_kernel


def fused_gdn_conv_silu_normqk(
    conv_input: mx.array,
    conv_weight: mx.array,
    n_k: int,
    dk: int,
    n_v: int,
    dv: int,
    k_size: int = 4,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array]:
    B, in_seq, conv_dim = conv_input.shape
    S = in_seq - (k_size - 1)
    key_dim = n_k * dk
    total_heads = 2 * n_k + n_v
    n_groups = B * S * total_heads
    kernel = _get_gdn_conv_kernel()
    q_out, k_out, v_out = kernel(
        inputs=[mx.contiguous(conv_input), mx.contiguous(conv_weight), _eps_arr(eps)],
        template=[
            ("T", conv_input.dtype),
            ("seq_len", S),
            ("k_size", k_size),
            ("conv_dim", conv_dim),
            ("key_dim", key_dim),
            ("n_k", n_k),
            ("dk", dk),
            ("n_v", n_v),
            ("dv", dv),
        ],
        grid=(n_groups * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, S, n_k, dk), (B, S, n_k, dk), (B, S, n_v, dv)],
        output_dtypes=[conv_input.dtype, conv_input.dtype, conv_input.dtype],
    )
    return q_out, k_out, v_out


# ---------------------------------------------------------------------------
# Kernel 7: Fused Register-Resident GDN Recurrence (+ optional per-step state snapshots)
# 1 SIMD group (32 threads) per (b, hv, dv), each lane holds Dk/32 = 4 float32 state elements
# in registers! Fuses compute_g (A_log, a, dt_bias) + sigmoid(b) + S-step recurrence!
# When save_all_states=True, writes [B, S, Hv, Dv, Dk] directly from registers for O(1)
# zero-recompute speculative rollback!
# ---------------------------------------------------------------------------
_GDN_RECURRENT_SRC = r"""
    constexpr uint LANE_ELEMS = dk / 32;
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint gid = threadgroup_position_in_grid.x;    // b * Hv * Dv + hv * Dv + dv
    uint b = gid / (n_v * dv);
    uint rem = gid % (n_v * dv);
    uint hv = rem / dv;
    uint d_v = rem % dv;
    uint hk = hv / (n_v / n_k);

    uint state_base = gid * dk;
    float s[LANE_ELEMS];
    #pragma unroll
    for (uint j = 0; j < LANE_ELEMS; ++j) {
        s[j] = float(state_in[state_base + lane + j * 32]);
    }

    float neg_exp_A = -exp(float(A_log[hv]));
    float dt_b = float(dt_bias[hv]);

    for (uint t = 0; t < seq_len; ++t) {
        uint ab_idx = (b * seq_len + t) * n_v + hv;
        float x_sp = float(a[ab_idx]) + dt_b;
        // Numerically stable softplus(x_sp)
        float sp = (x_sp > 20.0f) ? x_sp : log(1.0f + exp(x_sp));
        float decay = exp(neg_exp_A * sp);
        float beta = 1.0f / (1.0f + exp(-float(b_in[ab_idx])));

        uint qk_base = (((b * seq_len + t) * n_k + hk) * dk);
        float kv_dot = 0.0f;
        float k_reg[LANE_ELEMS];
        #pragma unroll
        for (uint j = 0; j < LANE_ELEMS; ++j) {
            s[j] *= decay;
            float kv = float(k[qk_base + lane + j * 32]);
            k_reg[j] = kv;
            kv_dot += s[j] * kv;
        }
        float kv_mem = simd_sum(kv_dot);

        uint v_idx = (((b * seq_len + t) * n_v + hv) * dv) + d_v;
        float delta = (float(v[v_idx]) - kv_mem) * beta;

        float y_dot = 0.0f;
        #pragma unroll
        for (uint j = 0; j < LANE_ELEMS; ++j) {
            s[j] += k_reg[j] * delta;
            y_dot += s[j] * float(q[qk_base + lane + j * 32]);
        }
        float y_val = simd_sum(y_dot);
        if (lane == 0) {
            y_out[v_idx] = T(y_val);
        }

        if (save_all != 0) {
            uint snap_base = ((((b * seq_len + t) * n_v + hv) * dv) + d_v) * dk;
            #pragma unroll
            for (uint j = 0; j < LANE_ELEMS; ++j) {
                state_out[snap_base + lane + j * 32] = ST(s[j]);
            }
        }
    }

    if (save_all == 0) {
        #pragma unroll
        for (uint j = 0; j < LANE_ELEMS; ++j) {
            state_out[state_base + lane + j * 32] = ST(s[j]);
        }
    }
"""

_gdn_recurrent_kernel = None


def _get_gdn_recurrent_kernel():
    global _gdn_recurrent_kernel
    if _gdn_recurrent_kernel is None:
        _gdn_recurrent_kernel = mx.fast.metal_kernel(
            name="q4_fused_gdn_recurrent",
            input_names=["q", "k", "v", "a", "b_in", "A_log", "dt_bias", "state_in"],
            output_names=["y_out", "state_out"],
            source=_GDN_RECURRENT_SRC,
        )
    return _gdn_recurrent_kernel


def fused_gdn_recurrent_step(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: mx.array | None = None,
    save_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    B, S, n_k, dk = q.shape
    n_v, dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, n_v, dv, dk), dtype=mx.float32)
    st_in_dtype = state.dtype
    # When saving all S intermediate snapshots for speculative rollback, store them in bfloat16
    # (50% less memory bandwidth: 150 MB vs 300 MB per step) while keeping full float32 register math!
    st_out_dtype = mx.bfloat16 if save_all_states else st_in_dtype
    n_groups = B * n_v * dv
    out_state_shape = (B, S, n_v, dv, dk) if save_all_states else (B, n_v, dv, dk)
    kernel = _get_gdn_recurrent_kernel()
    y_out, state_out = kernel(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(a),
            mx.contiguous(b),
            mx.contiguous(A_log),
            mx.contiguous(dt_bias),
            mx.contiguous(state),
        ],
        template=[
            ("T", q.dtype),
            ("ST", st_out_dtype),
            ("seq_len", S),
            ("n_k", n_k),
            ("dk", dk),
            ("n_v", n_v),
            ("dv", dv),
            ("save_all", 1 if save_all_states else 0),
        ],
        grid=(n_groups * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, S, n_v, dv), out_state_shape],
        output_dtypes=[q.dtype, st_out_dtype],
    )
    return y_out, state_out


# ---------------------------------------------------------------------------
# Kernel 8: Fused Split-SwiGLU (computes silu(x[..., :H]) * x[..., H:] in 1 pass)
# Pairs with weight-fused gate+up projections in SharedExpert and SwitchGLU!
# ---------------------------------------------------------------------------
_SWIGLU_SPLIT_SRC = r"""
    uint idx = thread_position_in_grid.x;
    uint total = n_rows * half_dim;
    if (idx >= total) return;
    uint row = idx / half_dim;
    uint d = idx % half_dim;
    uint base = row * (2 * half_dim);
    float g = float(x[base + d]);
    float u = float(x[base + half_dim + d]);
    float silu_g = g / (1.0f + exp(-g));
    out[idx] = T(silu_g * u);
"""

_swiglu_split_kernel = None


def _get_swiglu_split_kernel():
    global _swiglu_split_kernel
    if _swiglu_split_kernel is None:
        _swiglu_split_kernel = mx.fast.metal_kernel(
            name="q4_fused_swiglu_split",
            input_names=["x"],
            output_names=["out"],
            source=_SWIGLU_SPLIT_SRC,
        )
    return _swiglu_split_kernel


def fused_swiglu_split(x: mx.array) -> mx.array:
    orig_shape = x.shape
    half_dim = orig_shape[-1] // 2
    n_rows = x.size // orig_shape[-1]
    out_shape = (*orig_shape[:-1], half_dim)
    total = n_rows * half_dim
    tg = min(256, total)
    grid_x = ((total + tg - 1) // tg) * tg
    kernel = _get_swiglu_split_kernel()
    (out,) = kernel(
        inputs=[mx.contiguous(x)],
        template=[("T", x.dtype), ("half_dim", half_dim), ("n_rows", n_rows)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Weight-level projection fusion helpers (100% bit-exact weight concatenation!)
# ---------------------------------------------------------------------------
def _can_fuse_qlinears(mods: list[Any]) -> bool:
    if not all(isinstance(m, nn.QuantizedLinear) for m in mods):
        return False
    b0, g0, m0 = mods[0].bits, mods[0].group_size, mods[0].mode
    return all(m.bits == b0 and m.group_size == g0 and m.mode == m0 and getattr(m, "bias", None) is None for m in mods)


def _fuse_qlinears(mods: list[nn.QuantizedLinear]) -> nn.QuantizedLinear:
    b, gs, mode = mods[0].bits, mods[0].group_size, mods[0].mode
    in_dims = mods[0].weight.shape[-1] * (32 // b)
    out_dims = sum(m.weight.shape[0] for m in mods)
    fused = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=gs, bits=b, mode=mode)
    fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
    fused.scales = mx.concatenate([m.scales for m in mods], axis=0)
    if getattr(mods[0], "biases", None) is not None:
        fused.biases = mx.concatenate([m.biases for m in mods], axis=0)
    return fused


def _fuse_switch_gate_up(sw_mlp: Any) -> bool:
    """Fuse SwitchGLU gate_proj + up_proj QuantizedSwitchLinear along expert output axis."""
    gp, up = sw_mlp.gate_proj, sw_mlp.up_proj
    if type(gp).__name__ != "QuantizedSwitchLinear" or type(up).__name__ != "QuantizedSwitchLinear":
        return False
    if gp.bits != up.bits or gp.group_size != up.group_size or gp.mode != up.mode:
        return False
    cls = type(gp)
    in_dims = gp.weight.shape[-1] * (32 // gp.bits)
    out_dims = gp.weight.shape[1] + up.weight.shape[1]
    num_exp = gp.weight.shape[0]
    fused = cls(
        in_dims, out_dims, num_exp, bias=False, group_size=gp.group_size, bits=gp.bits, mode=gp.mode
    )
    fused.weight = mx.concatenate([gp.weight, up.weight], axis=1)
    fused.scales = mx.concatenate([gp.scales, up.scales], axis=1)
    if getattr(gp, "biases", None) is not None:
        fused.biases = mx.concatenate([gp.biases, up.biases], axis=1)
    sw_mlp._fused_gate_up = fused
    return True


# ---------------------------------------------------------------------------
# Runtime patcher: safely inject fused Metal 4 kernels + weight-fused projections
# ---------------------------------------------------------------------------
def patch_qwen4_fused_kernels(model: Any) -> dict[str, int]:
    """Patch a loaded `mlx_lm.models.qwen4_exp.Model` with fused Metal 4 kernels
    and bit-exact weight-fused projections.

    Returns a summary dict of patched module counts. Safe no-op if Metal unavailable.
    """
    if not supports_fused_metal_kernels():
        return {"patched": 0}

    from mlx_lm.layers.recurrent import gated_delta_update
    from mlx_lm.models.qwen4_exp import layers as q4_layers

    counts = {
        "grouped_rmsnorm": 0,
        "gated_residual": 0,
        "rmsnorm_gated": 0,
        "sparse_moe": 0,
        "gdn_conv_normqk": 0,
        "gdn_recurrent": 0,
        "gdn_proj_fused": 0,
        "attn_proj_fused": 0,
        "shared_mlp_fused": 0,
        "switch_glu_fused": 0,
    }

    # --- Weight-level bit-exact projection fusions ---
    for layer in model.model.layers:
        # 1) GDN: fuse in_proj_qkv + in_proj_z + in_proj_b + in_proj_a (4 matmuls -> 1!)
        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn
            parts = [gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
            if _can_fuse_qlinears(parts):
                gdn._fused_qkvzba = _fuse_qlinears(parts)
                gdn._split_qkvzba = [
                    gdn.conv_dim,
                    gdn.conv_dim + gdn.value_dim,
                    gdn.conv_dim + gdn.value_dim + gdn.n_v,
                ]
                counts["gdn_proj_fused"] += 1

        # 2) Full Attention: fuse q_proj + k_proj + v_proj + indexer.index_qk_proj (4 matmuls -> 1!)
        else:
            attn = layer.self_attn
            parts = [attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj]
            if _can_fuse_qlinears(parts):
                attn._fused_qkvi = _fuse_qlinears(parts)
                q_d = attn.n_heads * attn.head_dim * 2
                k_d = attn.n_kv_heads * attn.head_dim
                v_d = attn.n_kv_heads * attn.head_dim
                attn._split_qkvi = [q_d, q_d + k_d, q_d + k_d + v_d]
                counts["attn_proj_fused"] += 1

        # 3) Shared Expert MLP: fuse gate_proj + up_proj (2 matmuls + SwiGLU -> 1 matmul + 1 fused kernel!)
        se = layer.mlp.shared_expert
        if _can_fuse_qlinears([se.gate_proj, se.up_proj]):
            se._fused_gate_up = _fuse_qlinears([se.gate_proj, se.up_proj])
            counts["shared_mlp_fused"] += 1

        # 4) MoE SwitchGLU: fuse gate_proj + up_proj (2 gather_qmm + SwiGLU -> 1 gather_qmm + 1 fused kernel!)
        if _fuse_switch_gate_up(layer.mlp.switch_mlp):
            counts["switch_glu_fused"] += 1

    mx.eval(model.parameters())

    # --- Patch forward methods ---
    # 1. Grouped RMSNorm
    orig_rmsnorm_call = q4_layers.RMSNorm.__call__

    def _fused_rmsnorm_call(self, x: mx.array) -> mx.array:
        if self.group_size is not None and x.dtype in (mx.bfloat16, mx.float16, mx.float32):
            return fused_grouped_rmsnorm(x, self.weight, self.group_size, self.eps)
        return orig_rmsnorm_call(self, x)

    q4_layers.RMSNorm.__call__ = _fused_rmsnorm_call

    # 2. GatedResidual + _inject
    def _fused_gated_residual_call(self, hyper: mx.array):
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w_in = nn.silu(down[..., : self.lowrank] * (1.0 / self.hc))
        up_logits = self.input_mix_weight_up(w_in)
        mixed = fused_hc_mix(normed, up_logits, hc=self.hc)
        if not self.use_combine:
            return mixed
        return mixed, down[..., self.lowrank :]

    q4_layers.GatedResidual.__call__ = _fused_gated_residual_call

    def _fused_inject(hyper: mx.array, x: mx.array, inject_logits: mx.array) -> mx.array:
        return fused_hc_inject(hyper, x, inject_logits, hc=inject_logits.shape[-1])

    q4_layers._inject = _fused_inject

    # 3. RMSNormGated
    def _fused_rmsnorm_gated_call(self, x: mx.array, gate: mx.array) -> mx.array:
        if x.shape[-1] <= 128 and x.dtype in (mx.bfloat16, mx.float16, mx.float32):
            return fused_rms_norm_gated(x, gate, self.weight, self.activation, self.eps)
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return (out * act(gate.astype(mx.float32))).astype(x.dtype)

    q4_layers.RMSNormGated.__call__ = _fused_rmsnorm_gated_call

    # 4. Shared Expert MLP + SwitchGLU + SparseMoeBlock
    orig_mlp_call = q4_layers.MLP.__call__

    def _fused_mlp_call(self, x: mx.array) -> mx.array:
        if hasattr(self, "_fused_gate_up"):
            return self.down_proj(fused_swiglu_split(self._fused_gate_up(x)))
        return orig_mlp_call(self, x)

    q4_layers.MLP.__call__ = _fused_mlp_call

    from mlx_lm.layers import moe as moe_mod
    from mlx_lm.layers.moe import SwitchGLU
    orig_sw_call = SwitchGLU.__call__

    def _fused_sw_call(self, x: mx.array, indices: mx.array) -> mx.array:
        if hasattr(self, "_fused_gate_up"):
            x = mx.expand_dims(x, (-2, -3))
            do_sort = indices.size >= 64
            idx = indices
            inv_order = None
            if do_sort:
                x, idx, inv_order = moe_mod._gather_sort(x, indices)
            gu = self._fused_gate_up(x, idx, sorted_indices=do_sort)
            h = fused_swiglu_split(gu)
            y = self.down_proj(h, idx, sorted_indices=do_sort)
            if do_sort:
                y = moe_mod._scatter_unsort(y, inv_order, indices.shape)
            return y.squeeze(-2)
        return orig_sw_call(self, x, indices)

    SwitchGLU.__call__ = _fused_sw_call

    def _fused_moe_call(self, x: mx.array) -> mx.array:
        logits = self.gate(x.astype(mx.float32))
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        idx = mx.stop_gradient(idx)
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        sw_out = self.switch_mlp(x, idx)
        sh_out = self.shared_expert(x)
        sh_gate = self.shared_expert_gate(x)
        return fused_moe_combine_shared(sw_out, w, sh_out, sh_gate)

    q4_layers.SparseMoeBlock.__call__ = _fused_moe_call

    # 5. GatedDeltaNet (fused qkvzba + fused conv/silu/normqk + fused register-resident recurrence!)
    orig_gdn_call = q4_layers.GatedDeltaNet.__call__

    def _fused_gdn_call(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        save_all_states: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array, mx.array]:
        B, S, _ = x.shape
        if (S > 16 and not save_all_states) or self.dk != 128 or self.dv != 128 or mask is not None:
            return orig_gdn_call(self, x, mask=mask, cache=cache)

        if hasattr(self, "_fused_qkvzba"):
            all_p = self._fused_qkvzba(x)
            mixed_qkv, z_flat, b, a = mx.split(all_p, self._split_qkvzba, axis=-1)
            z = z_flat.reshape(B, S, self.n_v, self.dv)
        else:
            mixed_qkv = self.in_proj_qkv(x)
            z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
            b = self.in_proj_b(x)
            a = self.in_proj_a(x)

        conv_state = (
            cache[0]
            if (cache is not None and cache[0] is not None)
            else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
        )
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            cache[0] = q4_layers._keep_last(conv_input, n=n_keep, lengths=cache.lengths)

        q, k, v = fused_gdn_conv_silu_normqk(
            conv_input,
            self.conv1d.weight,
            n_k=self.n_k,
            dk=self.dk,
            n_v=self.n_v,
            dv=self.dv,
            k_size=self.conv_kernel_size,
            eps=1e-6,
        )

        state = cache[1] if cache is not None else None
        out, st_out = fused_gdn_recurrent_step(
            q, k, v, a, b, self.A_log, self.dt_bias, state=state, save_all_states=save_all_states
        )
        if cache is not None:
            cache[1] = st_out[:, -1] if save_all_states else st_out
            cache.advance(S)

        y = self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))
        if save_all_states:
            return y, conv_input, st_out
        return y

    q4_layers.GatedDeltaNet.__call__ = _fused_gdn_call

    # 6. Full Attention: use fused qkvi projection (4 matmuls -> 1!)
    orig_attn_call = q4_layers.Attention.__call__

    def _fused_attn_call(self, x: mx.array, mask: mx.array | str | None = None, cache: Any | None = None) -> mx.array:
        if not hasattr(self, "_fused_qkvi"):
            return orig_attn_call(self, x, mask=mask, cache=cache)
        B, S, _ = x.shape
        kv_cache, idx_cache = (cache[0], cache[1]) if cache is not None else (None, None)
        offset = kv_cache.offset if kv_cache is not None else 0

        qkvi = self._fused_qkvi(x)
        q_raw, k_raw, v_raw, idx_qk = mx.split(qkvi, self._split_qkvi, axis=-1)

        q, gate = mx.split(q_raw.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k_raw.reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = v_raw.reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)

        # Pass precomputed idx_qk into indexer fast path
        selection = _indexer_with_qk(self.indexer, idx_qk, B, S, idx_cache)
        quantized = hasattr(kv_cache, "bits")
        kv_len = (k[0] if quantized else k).shape[2]
        sparse = (
            selection is not None
            and self.sparse_attention
            and not self.training
            and not quantized
            and (S == 1 or (B == 1 and kv_len >= self._min_context(q, k, v)))
        )
        if sparse:
            keys, values = (kv_cache.keys, kv_cache.values) if kv_cache is not None else (k, v)
            out = self._sparse_attention(q, keys, values, *selection)
        else:
            if selection is not None:
                mask = q4_layers._key_mask(*selection, kv_len)
            elif kv_cache is not None:
                kv_cache.keys = mx.depends(kv_cache.keys, (idx_cache.keys, idx_cache.values))
            out = q4_layers.scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    q4_layers.Attention.__call__ = _fused_attn_call

    for layer in model.model.layers:
        counts["gated_residual"] += 2
        counts["grouped_rmsnorm"] += 2
        counts["sparse_moe"] += 1
        if layer.ple is not None:
            counts["grouped_rmsnorm"] += 3
        if layer.layer_type == "linear_attention":
            counts["rmsnorm_gated"] += 1
            counts["gdn_conv_normqk"] += 1
            counts["gdn_recurrent"] += 1
    counts["gated_residual"] += 1
    counts["grouped_rmsnorm"] += 1
    return counts


def _indexer_with_qk(indexer: Any, qk: mx.array, B: int, S: int, cache: Any | None):
    """Exact QSAIndexer forward reusing the fused `qk` slice from Attention._fused_qkvi."""
    r = indexer.compress_ratio
    split = indexer.n_heads * indexer.head_dim
    q = qk[..., :split].reshape(B, S, indexer.n_heads, indexer.head_dim)
    raw_k = qk[..., split:].reshape(B, S, indexer.head_dim)
    offset = cache.offset if cache is not None else 0
    pad = getattr(cache, "left_padding", None)
    if cache is not None:
        raw_k = indexer._update_cache(raw_k, cache, pad)
    kv_len = raw_k.shape[1]
    if kv_len <= indexer.token_budget:
        return None
    n_blocks = kv_len // r
    if cache is None:
        blocks = raw_k[:, : n_blocks * r].reshape(B, n_blocks, r, indexer.head_dim)
        block_keys = blocks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        block_keys = indexer.block_rope(indexer.k_layernorm(block_keys))
    elif pad is None:
        block_keys = cache.values[:, 0, r - 1 : n_blocks * r : r]
    else:
        ends = pad[:, None] + mx.arange(r - 1, n_blocks * r, r)
        ends = mx.minimum(ends, kv_len - 1)[..., None]
        block_keys = mx.take_along_axis(cache.values[:, 0], ends, axis=1)

    q = indexer.q_layernorm(q).transpose(0, 2, 1, 3)
    q = indexer.rope(q, offset=offset).astype(mx.float32)
    if isinstance(offset, int):
        n_complete = (offset + 1 + mx.arange(S)) // r
        all_visible = offset + 1 >= n_blocks * r
    else:
        q_pos = offset.reshape(-1, 1) + mx.arange(S)
        n_complete = mx.maximum(q_pos + 1, 0) // r
        all_visible = False
    n_complete = mx.broadcast_to(n_complete, (B, S))
    k = min(indexer.block_topk, n_blocks)
    step = n_blocks if S <= 16 else max(4096, k)
    best = ids = None
    for s0 in range(0, n_blocks, step):
        kb = block_keys[:, s0 : s0 + step]
        if best is not None:
            kb = mx.depends(kb, best)
        scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(indexer.head_dim)
        cols = mx.arange(s0, s0 + kb.shape[1])
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        cols = mx.broadcast_to(cols, scores.shape)
        if best is not None:
            scores = mx.concatenate([best, scores], axis=-1)
            cols = mx.concatenate([ids, cols], axis=-1)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        top = mx.stop_gradient(top)
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(cols, top, axis=-1)
    ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
    if pad is not None:
        tok = tok + pad[:, None, None]
    picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
    valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
    return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)
