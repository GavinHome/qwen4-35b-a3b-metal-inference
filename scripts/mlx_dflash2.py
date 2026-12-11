#!/usr/bin/env python3
"""Native Apple Silicon MLX Metal 4 DFlash2 Speculative Decoding Engine for Qwen4-35B-A3B.

Implements the exact `RadixArk/Qwen4-35B-A3B-Dflash2` architecture:
  - Target hidden-state taps at `target_layer_ids = [19, 23, 27, 31, 35]` via
    `hc_stream_mean(h)` BEFORE each target layer (matching llama.cpp qwen4exp.cpp)
  - Feature fusion (`fc` + `hidden_norm`) injected into 5-layer sliding-window GQA KV cache
  - Dynamic grouped local convolutions (`attention_conv`, `mlp_conv`, K=2, group=16)
  - Low-rank bilinear `candidate_selector` (rank=256, top_k=16) greedy lattice walk
  - Exact O(1) zero-recompute cache rollback across QSA KV caches, GatedDeltaNet recurrent
    & conv states, and PLE n-gram/conv states!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn


class DFlash2Conv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.n_groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.n_groups, bias=False)

    def project(self, x: mx.array) -> mx.array:
        # x: [B, L, D] -> dyn: [B, L, 2, K, n_groups]
        B, L, _ = x.shape
        return self.kernel_projection(x).reshape(B, L, 2, self.kernel_size, self.n_groups)

    def apply(self, x: mx.array, dyn: mx.array, side: int) -> mx.array:
        # x: [B, L, D], dyn: [B, L, 2, K, n_groups], base_kernel: [2, K, D]
        B, L, D = x.shape
        K = min(self.kernel_size, L)
        # dyn_side: [B, L, K, n_groups, 1] -> broadcast to [B, L, K, n_groups, group_size] -> [B, L, K, D]
        d_side = dyn[:, :, side, :K, :, None]
        d_full = mx.broadcast_to(d_side, (B, L, K, self.n_groups, self.group_size)).reshape(B, L, K, D)
        w_all = d_full + self.base_kernel[side, :K][None, None, :, :]

        out = w_all[:, :, 0, :] * x
        for tap in range(1, K):
            shifted = mx.concatenate(
                [mx.zeros((B, tap, D), dtype=x.dtype), x[:, : L - tap, :]], axis=1
            )
            out = out + w_all[:, :, tap, :] * shifted
        return out


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.scale = self.head_dim**-0.5
        self.sliding_window = cfg.get("sliding_window", 2048)

        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.get("rms_norm_eps", 1e-6))
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.get("rms_norm_eps", 1e-6))
        self.rope = nn.RoPE(self.head_dim, base=cfg.get("rope_theta", 10000000))

    def project_ctx_kv(self, inp_g: mx.array, offset: int) -> tuple[mx.array, mx.array]:
        B, T, _ = inp_g.shape
        k = self.k_proj(inp_g).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(inp_g).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.rope(self.k_norm(k), offset=offset)
        return k, v

    def __call__(
        self,
        x: mx.array,
        ctx_k: mx.array | None,
        ctx_v: mx.array | None,
        pos_offset: int,
    ) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = self.rope(self.q_norm(q), offset=pos_offset)
        k = self.rope(self.k_norm(k), offset=pos_offset)

        if ctx_k is not None and ctx_v is not None:
            k_full = mx.concatenate([ctx_k, k], axis=2)
            v_full = mx.concatenate([ctx_v, v], axis=2)
        else:
            k_full, v_full = k, v

        # Non-causal attention over [context KV, current block KV]
        attn = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=None)
        return self.o_proj(attn.transpose(0, 2, 1, 3).reshape(B, L, -1))


class DFlash2MLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        d = cfg["hidden_size"]
        dc = cfg["dflash_config"]
        eps = cfg.get("rms_norm_eps", 1e-6)
        k_sz = dc.get("conv_kernel_size", 2)
        g_sz = dc.get("conv_group_size", 16)

        self.input_layernorm = nn.RMSNorm(d, eps=eps)
        self.attention_conv = DFlash2Conv(d, k_sz, g_sz)
        self.self_attn = DFlash2Attention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(d, eps=eps)
        self.mlp_conv = DFlash2Conv(d, k_sz, g_sz)
        self.mlp = DFlash2MLP(d, cfg["intermediate_size"])

    def __call__(
        self,
        h: mx.array,
        ctx_k: mx.array | None,
        ctx_v: mx.array | None,
        pos_offset: int,
    ) -> mx.array:
        xn = self.input_layernorm(h)
        a_dyn = self.attention_conv.project(xn)
        a_in = self.attention_conv.apply(xn, a_dyn, side=0)
        a_out = self.self_attn(a_in, ctx_k, ctx_v, pos_offset)
        a_out = self.attention_conv.apply(a_out, a_dyn, side=1)
        h = h + a_out

        fn = self.post_attention_layernorm(h)
        m_dyn = self.mlp_conv.project(fn)
        m_in = self.mlp_conv.apply(fn, m_dyn, side=0)
        m_out = self.mlp(m_in)
        m_out = self.mlp_conv.apply(m_out, m_dyn, side=1)
        return h + m_out


class CandidateSelector(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, rank: int = 256, top_k: int = 16):
        super().__init__()
        self.rank = rank
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.predecessor_codebook = mx.zeros((vocab_size, rank))
        self.successor_codebook = mx.zeros((vocab_size, rank))

    def select_chain(
        self, anchor_id: int, hidden_states: mx.array, logits: mx.array
    ) -> list[int]:
        """Compute full top-k unary + pairwise bilinear transition lattice in ONE batched GPU
        pass (matching llama.cpp dflash2.cpp), then walk the greedy chain in 1 GPU->CPU sync.

        hidden_states: [B_blk, D], logits: [B_blk, vocab]
        Returns list of B_blk - 1 drafted token IDs.
        """
        B_blk = logits.shape[0]
        if B_blk <= 1:
            return []
        L = B_blk - 1
        k = self.top_k

        sub_logits = logits[1:]  # [L, V]
        sub_h = hidden_states[1:]  # [L, D]
        part = mx.argpartition(-sub_logits, k - 1, axis=-1)[:, :k]  # [L, k]
        unary = mx.take_along_axis(sub_logits, part, axis=-1).astype(mx.float32)  # [L, k]
        gates = self.hidden_projection(sub_h).astype(mx.float32)  # [L, rank]
        succ = self.successor_codebook[part].astype(mx.float32)  # [L, k, rank]

        # Position 0 (first drafted token): predecessor is the single anchor_id
        anchor_prev = self.predecessor_codebook[anchor_id].astype(mx.float32) * gates[0]  # [rank]
        scores_0 = unary[0] + (succ[0] @ anchor_prev)  # [k]

        if L == 1:
            best0 = int(mx.argmax(scores_0).item())
            return [int(part[0, best0].item())]

        # Positions 1..L-1: predecessors are the k candidates from previous position -> ONE batched matmul!
        prev_ids = part[:-1]  # [L-1, k]
        prev_vecs = self.predecessor_codebook[prev_ids].astype(mx.float32)  # [L-1, k, rank]
        cond = prev_vecs * gates[1:, None, :]  # [L-1, k, rank]
        # Pairwise transition matrix: [L-1, k_prev, k_next]
        trans = mx.matmul(cond, succ[1:].swapaxes(-1, -2)) + unary[1:, None, :]

        # Single GPU->CPU sync of tiny lattice (~2 KB) and 10-microsecond chain walk
        best0_arr = mx.argmax(scores_0)
        best_next = mx.argmax(trans, axis=-1)  # [L-1, k_prev]
        mx.eval(part, best0_arr, best_next)

        part_list = part.tolist()
        prev_slot = int(best0_arr.item())
        next_table = best_next.tolist()

        draft_ids = [int(part_list[0][prev_slot])]
        for p in range(L - 1):
            prev_slot = int(next_table[p][prev_slot])
            draft_ids.append(int(part_list[p + 1][prev_slot]))
        return draft_ids


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        dc = cfg["dflash_config"]
        d = cfg["hidden_size"]
        self.target_layer_ids: list[int] = list(dc["target_layer_ids"])
        self.block_size: int = int(dc.get("block_size", cfg.get("block_size", 8)))
        self.mask_token_id: int = int(dc["mask_token_id"])
        self.sliding_window: int = int(cfg.get("sliding_window", 2048))

        self.fc = nn.Linear(len(self.target_layer_ids) * d, d, bias=False)
        self.hidden_norm = nn.RMSNorm(d, eps=cfg.get("rms_norm_eps", 1e-6))
        self.layers = [DFlash2Layer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(d, eps=cfg.get("rms_norm_eps", 1e-6))
        self.candidate_selector = CandidateSelector(
            d,
            cfg["vocab_size"],
            rank=int(dc.get("selector_rank", 256)),
            top_k=int(dc.get("selector_top_k", 16)),
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, quantize_bits: int | None = None) -> "DFlash2DraftModel":
        d = Path(model_dir)
        cfg = json.loads((d / "config.json").read_text())
        model = cls(cfg)
        weights = mx.load(str(d / "model.safetensors"))
        model.load_weights(list(weights.items()), strict=True)
        if quantize_bits in (4, 8):
            # Quantize only draft transformer Linear layers (keep codebooks & norms bf16)
            nn.quantize(
                model,
                group_size=64,
                bits=quantize_bits,
                class_predicate=lambda path, m: isinstance(m, nn.Linear) and "candidate_selector" not in path,
            )
        mx.eval(model.parameters())
        return model

    def make_draft_cache(self) -> dict[str, Any]:
        return {
            "k": [None] * len(self.layers),
            "v": [None] * len(self.layers),
            "offset": 0,
        }

    def inject_features(self, target_feats: mx.array, dcache: dict[str, Any]) -> None:
        """Append target hidden features [1, T, 5*D] into draft sliding-window KV cache."""
        T = target_feats.shape[1]
        if T == 0:
            return
        offset = dcache["offset"]
        inp_g = self.hidden_norm(self.fc(target_feats))
        for i, layer in enumerate(self.layers):
            k_new, v_new = layer.self_attn.project_ctx_kv(inp_g, offset=offset)
            if dcache["k"][i] is None:
                k_cat, v_cat = k_new, v_new
            else:
                k_cat = mx.concatenate([dcache["k"][i], k_new], axis=2)
                v_cat = mx.concatenate([dcache["v"][i], v_new], axis=2)
            if k_cat.shape[2] > self.sliding_window:
                k_cat = k_cat[:, :, -self.sliding_window :, :]
                v_cat = v_cat[:, :, -self.sliding_window :, :]
            dcache["k"][i] = k_cat
            dcache["v"][i] = v_cat
        dcache["offset"] = offset + T

    def draft_block(
        self,
        anchor_id: int,
        embed_fn,
        lm_head_fn,
        dcache: dict[str, Any],
        n_draft: int = 4,
    ) -> list[int]:
        """Draft `n_draft` tokens in ONE parallel pass using DFlash2."""
        b_len = min(self.block_size, n_draft + 1)
        tok_ids = mx.array([[anchor_id] + [self.mask_token_id] * (b_len - 1)], dtype=mx.int32)
        h = embed_fn(tok_ids)
        pos_offset = dcache["offset"]
        for i, layer in enumerate(self.layers):
            h = layer(h, dcache["k"][i], dcache["v"][i], pos_offset=pos_offset)
        h = self.norm(h)
        # Compute logits only for positions 1..b_len-1 (position 0 is the known anchor)
        logits = lm_head_fn(h[:, 1:, :])  # [1, b_len-1, V]
        # Pad dummy row 0 to match select_chain indexing [b_len, ...]
        full_h = h[0]  # [b_len, D]
        dummy = mx.zeros((1, logits.shape[-1]), dtype=logits.dtype)
        full_logits = mx.concatenate([dummy, logits[0]], axis=0)
        return self.candidate_selector.select_chain(anchor_id, full_h, full_logits)


def _ple_forward_batched_with_snap(ple: Any, hidden: mx.array, ids: mx.array, cache: Any) -> tuple[mx.array, mx.array, mx.array]:
    """Run PLELayer 100% batched across all S tokens, returning (out, ngram_history, conv_full)
    so rollback to ANY accepted length k in 1..S is an O(1) slice with zero recompute!"""
    ng = ple.ple_embedding
    n, eos = ng.ngram_size, ng.eos_token_id
    prev_ng = (cache[3] ^ eos) if (cache[3] is not None) else mx.full((ids.shape[0], n - 1), eos, ids.dtype)
    history = mx.concatenate([prev_ng, ids], axis=1)
    cache[3] = mx.contiguous(history[:, -(n - 1) :]) ^ eos

    tokens = ng._ngram_tokens(history.astype(mx.int64))
    mixed = tokens[0] * ng._mults[0]
    rows = []
    for s in range(1, n):
        mixed = mx.bitwise_xor(mixed, tokens[s] * ng._mults[s])
        lo = (s - 1) * ng.heads_per_ngram
        rows.append(mixed[..., None] % ng._sizes[lo : lo + ng.heads_per_ngram])
    rows = mx.concatenate(rows, axis=-1)
    emb = mx.concatenate([table(rows[..., h]) for h, table in enumerate(ng.ngram_embedding)], axis=-1)

    key = ple.norm_key(ple.key_proj(emb)).reshape(*emb.shape[:-1], ple.hc, ple.d)
    value = ple.value_proj(emb)
    query = ple.norm_query(hidden).reshape(*hidden.shape[:-1], ple.hc, ple.d)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*hidden.shape[:-1], -1)

    cn = ple.short_conv_state_len
    c_state = cache[2] if (cache[2] is not None) else mx.zeros((gated.shape[0], cn, gated.shape[-1]), dtype=gated.dtype)
    conv_full = mx.concatenate([c_state, ple.norm_conv(gated)], axis=1)
    cache[2] = mx.contiguous(conv_full[:, -cn:])
    out = gated + nn.silu(ple.conv1d(conv_full))
    return out, history, conv_full


def target_forward_with_taps(
    model: Any,
    ids: mx.array,
    cache: list[Any],
    tap_layers: set[int],
    record_linear_steps: bool = False,
) -> tuple[mx.array, mx.array, dict[int, Any] | None]:
    """Run Qwen4Exp target forward 100% BATCHED across all S tokens, capturing:
      - logits: [B, S, vocab]
      - tapped_feats: [B, S, len(tap_layers)*D] (hc_stream_mean BEFORE each tap layer)
      - rollback_snaps (optional): per-layer dict holding O(1) sliceable batched states
        (conv_input, all_gdn_states [B, S, Hv, Dv, Dk], optional ple_history, ple_conv_full)
        so rolling back to ANY accepted length k in 1..S costs ZERO recompute!
    """
    from kernels.metal4_ops import fused_gdn_conv_silu_normqk, fused_gdn_recurrent_step
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    from mlx_lm.models.qwen4_exp import layers as q4_layers

    core = model.model
    B, S = ids.shape
    h = core.embed_tokens(ids)

    attn_cache = cache[core.first_attention]
    mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = create_ssm_mask(h, cache=cache[core.first_linear])

    h = mx.tile(h, (1, 1, core.hc))
    taps: list[mx.array] = []
    rb_snaps: dict[int, Any] | None = {} if (record_linear_steps and S > 1) else None

    for idx, (layer, c) in enumerate(zip(core.layers, cache, strict=True)):
        if idx in tap_layers:
            taps.append(h.reshape(B, S, core.hc, -1).mean(axis=-2))

        if rb_snaps is not None and layer.layer_type == "linear_attention":
            ple_hist = ple_cfull = None
            if layer.ple is not None:
                ple_out, ple_hist, ple_cfull = _ple_forward_batched_with_snap(layer.ple, h, ids, c)
                h = h + ple_out

            x_a, inj_a = layer.attn_hyper_connection(h)
            gdn = layer.linear_attn
            if hasattr(gdn, "_fused_qkvzba"):
                all_p = gdn._fused_qkvzba(x_a)
                mixed_qkv, z_flat, b_in, a_in = mx.split(all_p, gdn._split_qkvzba, axis=-1)
                z = z_flat.reshape(B, S, gdn.n_v, gdn.dv)
            else:
                mixed_qkv = gdn.in_proj_qkv(x_a)
                z = gdn.in_proj_z(x_a).reshape(B, S, gdn.n_v, gdn.dv)
                b_in = gdn.in_proj_b(x_a)
                a_in = gdn.in_proj_a(x_a)

            conv_state = c[0] if c[0] is not None else mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=x_a.dtype)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            c[0] = mx.contiguous(conv_input[:, -(gdn.conv_kernel_size - 1) :])

            q, k, v = fused_gdn_conv_silu_normqk(
                conv_input, gdn.conv1d.weight, gdn.n_k, gdn.dk, gdn.n_v, gdn.dv, gdn.conv_kernel_size, 1e-6
            )
            gdn_y, all_states = fused_gdn_recurrent_step(
                q, k, v, a_in, b_in, gdn.A_log, gdn.dt_bias, state=c[1], save_all_states=True
            )
            c[1] = all_states[:, -1]
            c.advance(S)
            x_a = gdn.out_proj(gdn.norm(gdn_y, gate=z).reshape(B, S, -1))
            h = q4_layers._inject(h, x_a, inj_a)

            rb_snaps[idx] = (conv_input, all_states, gdn.conv_kernel_size - 1, ple_hist, ple_cfull)

            x_m, inj_m = layer.mlp_hyper_connection(h)
            h = q4_layers._inject(h, layer.mlp(x_m), inj_m)
        else:
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)

    out = core.hyper_connection_mixer(h)
    if model.args.text.tie_word_embeddings:
        logits = core.embed_tokens.as_linear(out)
    else:
        logits = model.lm_head(out)

    tapped = mx.concatenate(taps, axis=-1) if taps else mx.zeros((B, S, 0), dtype=h.dtype)
    return logits, tapped, rb_snaps


def rollback_qwen4_cache(
    model: Any,
    cache: list[Any],
    n_trim: int,
    accepted_idx: int,
    rb_snaps: dict[int, Any] | None,
) -> None:
    """Exact O(1) zero-recompute rollback of Qwen4 full-attention, GDN, and PLE caches."""
    if n_trim <= 0:
        return
    k_keep = accepted_idx + 1  # number of verified tokens kept (1..S)
    for idx, (layer, c) in enumerate(zip(model.model.layers, cache, strict=True)):
        if layer.layer_type == "full_attention":
            c[0].trim(n_trim)
            c[1].trim(n_trim)
        elif rb_snaps is not None and idx in rb_snaps:
            conv_input, all_states, n_conv, ple_hist, ple_cfull = rb_snaps[idx]
            # conv_input has length (n_conv + S); state after k_keep tokens is slice [k_keep : k_keep + n_conv]
            c[0] = mx.contiguous(conv_input[:, k_keep : k_keep + n_conv])
            c[1] = all_states[:, accepted_idx]
            if layer.ple is not None and ple_hist is not None and ple_cfull is not None:
                ng = layer.ple.ple_embedding
                n_ng = ng.ngram_size - 1
                cn = layer.ple.short_conv_state_len
                c[2] = mx.contiguous(ple_cfull[:, k_keep : k_keep + cn])
                c[3] = mx.contiguous(ple_hist[:, k_keep : k_keep + n_ng]) ^ ng.eos_token_id
