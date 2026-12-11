"""Strict numerical equivalence & microbenchmark tests for custom fused Metal 4 kernels."""

from __future__ import annotations

import time
import mlx.core as mx
import mlx.nn as nn
import pytest

from kernels.metal4_ops import (
    fused_gdn_conv_silu_normqk,
    fused_gdn_recurrent_step,
    fused_grouped_rmsnorm,
    fused_hc_inject,
    fused_hc_mix,
    fused_moe_combine_shared,
    fused_rms_norm_gated,
    fused_swiglu_split,
    supports_fused_metal_kernels,
)

pytestmark = pytest.mark.skipif(
    not supports_fused_metal_kernels(),
    reason="Requires Apple Silicon Metal GPU",
)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(1, 1, 8192), (1, 8, 8192), (4, 1, 8192)])
def test_fused_grouped_rmsnorm(dtype, shape):
    mx.random.seed(42)
    x = mx.random.normal(shape).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((8192,))).astype(dtype)

    ref = mx.fast.rms_norm(x.reshape(*shape[:-1], 4, 2048), None, eps=1e-6).reshape(shape) * w
    got = fused_grouped_rmsnorm(x, w, group_size=2048, eps=1e-6)
    mx.eval(ref, got)

    if dtype == mx.float32:
        max_diff = float(mx.max(mx.abs(ref - got)))
        assert max_diff < 1e-5, f"grouped_rmsnorm f32 mismatch ({shape}): max_diff={max_diff}"
    else:
        assert bool(mx.allclose(ref.astype(mx.float32), got.astype(mx.float32), rtol=2e-2, atol=2e-2)), (
            f"grouped_rmsnorm {dtype} mismatch ({shape})"
        )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 8192), (1, 8, 8192), (4, 1, 8192)])
def test_fused_hc_mix(dtype, shape):
    mx.random.seed(43)
    normed = mx.random.normal(shape).astype(dtype)
    up_logits = mx.random.normal(shape).astype(dtype)

    w = mx.sigmoid(up_logits).reshape(*shape[:-1], 4, 2048)
    ref = (w * normed.reshape(*shape[:-1], 4, 2048)).mean(axis=-2)
    got = fused_hc_mix(normed, up_logits, hc=4)
    mx.eval(ref, got)

    tol = 1e-5 if dtype == mx.float32 else 2e-2
    max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))))
    assert max_diff < tol, f"hc_mix mismatch ({dtype}, {shape}): max_diff={max_diff}"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("B,S", [(1, 1), (1, 8), (4, 1)])
def test_fused_hc_inject(dtype, B, S):
    mx.random.seed(44)
    hyper = mx.random.normal((B, S, 8192)).astype(dtype)
    x = mx.random.normal((B, S, 2048)).astype(dtype)
    inj_logits = mx.random.normal((B, S, 4)).astype(dtype)

    inject = 2 * mx.sigmoid(inj_logits / 4)
    ref = hyper + (x[..., None, :] * inject[..., None]).reshape(B, S, -1)
    got = fused_hc_inject(hyper, x, inj_logits, hc=4)
    mx.eval(ref, got)

    if dtype == mx.float32:
        max_diff = float(mx.max(mx.abs(ref - got)))
        assert max_diff < 1e-5, f"hc_inject f32 mismatch ({B},{S}): max_diff={max_diff}"
    else:
        assert bool(mx.allclose(ref.astype(mx.float32), got.astype(mx.float32), rtol=2e-2, atol=2e-2)), (
            f"hc_inject bf16 mismatch ({B},{S})"
        )


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fused_rms_norm_gated(activation, dtype):
    mx.random.seed(45)
    x = mx.random.normal((1, 8, 32, 128)).astype(dtype)
    gate = mx.random.normal((1, 8, 32, 128)).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((128,))).astype(dtype)

    act_fn = mx.sigmoid if activation == "sigmoid" else nn.silu
    ref = (mx.fast.rms_norm(x, w, eps=1e-6) * act_fn(gate.astype(mx.float32))).astype(dtype)
    got = fused_rms_norm_gated(x, gate, w, activation=activation, eps=1e-6)
    mx.eval(ref, got)

    if dtype == mx.float32:
        max_diff = float(mx.max(mx.abs(ref - got)))
        assert max_diff < 1e-5, f"rms_norm_gated f32 mismatch ({activation}): max_diff={max_diff}"
    else:
        assert bool(mx.allclose(ref.astype(mx.float32), got.astype(mx.float32), rtol=2e-2, atol=2e-2)), (
            f"rms_norm_gated {dtype} mismatch ({activation})"
        )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("B,S", [(1, 1), (1, 8), (4, 1)])
def test_fused_moe_combine_shared(dtype, B, S):
    mx.random.seed(46)
    sw_out = mx.random.normal((B, S, 8, 2048)).astype(dtype)
    weights = mx.softmax(mx.random.normal((B, S, 8)), axis=-1)
    sh_out = mx.random.normal((B, S, 2048)).astype(dtype)
    sh_gate = mx.random.normal((B, S, 1)).astype(dtype)

    ref = (sw_out * weights[..., None]).sum(axis=-2).astype(dtype) + mx.sigmoid(sh_gate) * sh_out
    got = fused_moe_combine_shared(sw_out, weights, sh_out, sh_gate)
    mx.eval(ref, got)

    tol = 1e-4 if dtype == mx.float32 else 3e-2
    max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))))
    assert max_diff < tol, f"moe_combine_shared mismatch ({dtype}, {B},{S}): max_diff={max_diff}"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("B,S", [(1, 1), (1, 8), (2, 4)])
def test_fused_gdn_conv_silu_normqk(dtype, B, S):
    from mlx_lm.layers.recurrent import normalize_qk

    mx.random.seed(47)
    n_k, dk, n_v, dv, k_size = 16, 128, 32, 128, 4
    key_dim = n_k * dk
    val_dim = n_v * dv
    conv_dim = 2 * key_dim + val_dim

    conv_in = mx.random.normal((B, S + k_size - 1, conv_dim)).astype(dtype)
    conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=k_size, groups=conv_dim, bias=False)
    conv1d.weight = mx.random.normal((conv_dim, k_size, 1)).astype(dtype)

    conv_out = nn.silu(conv1d(conv_in))
    q_ref, k_ref, v_ref = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q_ref = q_ref.reshape(B, S, n_k, dk)
    k_ref = k_ref.reshape(B, S, n_k, dk)
    v_ref = v_ref.reshape(B, S, n_v, dv)
    q_ref, k_ref = normalize_qk(q_ref, k_ref, inv_scale=dk**-0.5, eps=1e-6)

    q_got, k_got, v_got = fused_gdn_conv_silu_normqk(
        conv_in, conv1d.weight, n_k=n_k, dk=dk, n_v=n_v, dv=dv, k_size=k_size, eps=1e-6
    )
    mx.eval(q_ref, k_ref, v_ref, q_got, k_got, v_got)

    for tag, r, g in [("q", q_ref, q_got), ("k", k_ref, k_got), ("v", v_ref, v_got)]:
        if dtype == mx.float32:
            diff = float(mx.max(mx.abs(r - g)))
            assert diff < 1e-4, f"gdn_conv_silu_normqk {tag} f32 mismatch ({B},{S}): max_diff={diff}"
        else:
            assert bool(mx.allclose(r.astype(mx.float32), g.astype(mx.float32), rtol=2e-2, atol=3e-2)), (
                f"gdn_conv_silu_normqk {tag} bf16 mismatch ({B},{S})"
            )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1, 1024), (1, 8, 8, 1024), (4, 1, 1024)])
def test_fused_swiglu_split(dtype, shape):
    mx.random.seed(48)
    x = mx.random.normal(shape).astype(dtype)
    h = shape[-1] // 2
    ref = nn.silu(x[..., :h]) * x[..., h:]
    got = fused_swiglu_split(x)
    mx.eval(ref, got)
    if dtype == mx.float32:
        assert float(mx.max(mx.abs(ref - got))) < 1e-5
    else:
        assert bool(mx.allclose(ref.astype(mx.float32), got.astype(mx.float32), rtol=2e-2, atol=3e-2))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("S", [1, 5, 8])
@pytest.mark.parametrize("save_all", [False, True])
def test_fused_gdn_recurrent_step(dtype, S, save_all):
    from mlx_lm.layers.recurrent import gated_delta_update

    mx.random.seed(49)
    B, n_k, dk, n_v, dv = 1, 16, 128, 32, 128
    q = (mx.random.normal((B, S, n_k, dk)) * 0.1).astype(dtype)
    k = (mx.random.normal((B, S, n_k, dk)) * 0.1).astype(dtype)
    v = (mx.random.normal((B, S, n_v, dv)) * 0.5).astype(dtype)
    a = mx.random.normal((B, S, n_v)).astype(dtype)
    b = mx.random.normal((B, S, n_v)).astype(dtype)
    A_log = mx.random.normal((n_v,)).astype(mx.float32) * 0.2
    dt_bias = mx.random.normal((n_v,)).astype(mx.float32) * 0.2
    state0 = (mx.random.normal((B, n_v, dv, dk)) * 0.1).astype(mx.float32)

    y_ref, st_ref = gated_delta_update(
        q, k, v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state0, use_kernel=False
    )
    y_got, st_got = fused_gdn_recurrent_step(
        q, k, v, a, b, A_log, dt_bias, state=state0, save_all_states=save_all
    )
    mx.eval(y_ref, st_ref, y_got, st_got)

    st_last = st_got[:, -1].astype(mx.float32) if save_all else st_got
    if dtype == mx.float32 and not save_all:
        assert float(mx.max(mx.abs(y_ref - y_got))) < 1e-4
        assert float(mx.max(mx.abs(st_ref - st_last))) < 1e-4
    else:
        assert bool(mx.allclose(y_ref.astype(mx.float32), y_got.astype(mx.float32), rtol=2e-2, atol=2e-2))
        assert bool(mx.allclose(st_ref, st_last, rtol=2e-2, atol=2e-2))

    # When save_all=True and S > 1, also verify mid-step rollback state matches exact prefix run!
    if save_all and S > 1:
        k_mid = S // 2
        _, st_mid_ref = gated_delta_update(
            q[:, :k_mid], k[:, :k_mid], v[:, :k_mid],
            a=a[:, :k_mid], b=b[:, :k_mid],
            A_log=A_log, dt_bias=dt_bias, state=state0, use_kernel=False,
        )
        mx.eval(st_mid_ref)
        assert bool(mx.allclose(st_mid_ref, st_got[:, k_mid - 1].astype(mx.float32), rtol=2e-2, atol=2e-2)), "mid-step rollback mismatch"
