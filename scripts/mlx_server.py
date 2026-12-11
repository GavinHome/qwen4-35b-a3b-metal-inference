#!/usr/bin/env python3
"""OpenAI-compatible native Apple Silicon MLX Metal 4 server for Qwen4-35B-A3B.

Supports:
  - Native MLX MXFP4 / 4-bit / 6-bit / 8-bit `qwen4_exp` (mapped from `qwen4_moe`)
  - Optional Stage 2 native MLX DFlash2 speculative decoding (`--dflash-model`)
  - Optional Stage 3 custom fused Metal 4 kernels (`--fused-kernels`)
  - Optional KV cache quantization (`--kv-bits 8`)
  - Streaming SSE + non-streaming `/v1/chat/completions`, `/health`, `/v1/models`
  - Exact `timings` payload (`prompt_per_second`, `predicted_per_second`,
    `draft_n`, `draft_n_accepted`) compatible with `scripts/benchmark.py` and `scripts/eval_quality.py`.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Ensure repo root is importable for `kernels`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mlx.core as mx
import mlx_lm
import mlx_lm.utils as mlx_utils

# Register HF `qwen4_moe` checkpoints to mlx-lm's native `qwen4_exp` architecture
mlx_utils.MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"

from kernels.metal4_ops import patch_qwen4_fused_kernels, supports_fused_metal_kernels
from mlx_dflash2 import DFlash2DraftModel, rollback_qwen4_cache, target_forward_with_taps


def _trim_draft_cache(dcache: dict[str, Any], n_trim: int) -> None:
    if n_trim <= 0:
        return
    dcache["offset"] = max(0, dcache["offset"] - n_trim)
    for i in range(len(dcache["k"])):
        if dcache["k"][i] is not None:
            new_len = dcache["k"][i].shape[2] - n_trim
            if new_len <= 0:
                dcache["k"][i] = None
                dcache["v"][i] = None
            else:
                dcache["k"][i] = dcache["k"][i][:, :, :new_len, :]
                dcache["v"][i] = dcache["v"][i][:, :, :new_len, :]


class MLXEngine:
    def __init__(
        self,
        model_path: str,
        dflash_path: str | None = None,
        dflash_n_draft: int = 4,
        dflash_quant_bits: int | None = None,
        fused_kernels: bool = False,
        prefill_step_size: int = 2048,
    ):
        t0 = time.perf_counter()
        print(f"[MLX] Loading target model: {model_path}", flush=True)
        self.model_path = model_path
        self.model, self.tokenizer = mlx_lm.load(model_path)
        self.prefill_step_size = prefill_step_size
        self.dflash_n_draft = dflash_n_draft
        self.lock = threading.Lock()

        # Patch fused Metal 4 kernels if requested
        self.fused_counts: dict[str, int] = {}
        if fused_kernels and supports_fused_metal_kernels():
            self.fused_counts = patch_qwen4_fused_kernels(self.model)
            print(f"[MLX] Patched custom fused Metal 4 kernels: {self.fused_counts}", flush=True)

        # Load DFlash2 draft model if requested
        self.draft_model: DFlash2DraftModel | None = None
        self.tap_layers: set[int] = set()
        if dflash_path:
            print(f"[MLX] Loading DFlash2 draft model: {dflash_path} (n_draft={dflash_n_draft}, q={dflash_quant_bits})", flush=True)
            self.draft_model = DFlash2DraftModel.from_pretrained(dflash_path, quantize_bits=dflash_quant_bits)
            # RadixArk DFlash2 target_layer_ids=[19,23,27,31,35] are 0-indexed layer OUTPUTS
            # (= input to layers [20,24,28,32,36]); verified +14% acceptance & +30% tok/s vs pre-layer taps.
            self.tap_layers = {i + 1 for i in self.draft_model.target_layer_ids}

        self.eos_ids: set[int] = set()
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            self.eos_ids.update(int(x) for x in self.tokenizer.eos_token_ids)
        elif getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        # Also include Qwen4 <|im_end|>
        try:
            im_end = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
            if len(im_end) == 1:
                self.eos_ids.add(int(im_end[0]))
        except Exception:
            pass

        self.embed_fn = self.model.model.embed_tokens
        if self.model.args.text.tie_word_embeddings:
            self.lm_head_fn = self.model.model.embed_tokens.as_linear
        else:
            self.lm_head_fn = self.model.lm_head

        print(
            f"[MLX] Ready in {time.perf_counter() - t0:.2f}s | "
            f"active_mem={mx.get_active_memory()/1e9:.2f}GB | "
            f"dflash2={'on' if self.draft_model else 'off'} | "
            f"fused={'on' if self.fused_counts else 'off'}",
            flush=True,
        )

    def _build_prompt_ids(self, messages: list[dict], chat_template_kwargs: dict | None) -> list[int]:
        kwargs = dict(chat_template_kwargs or {})
        kwargs.setdefault("add_generation_prompt", True)
        try:
            prompt_str = self.tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            prompt_str = self.tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
        return self.tokenizer.encode(prompt_str)

    def _sample(self, logits_1d: mx.array, temperature: float) -> int:
        if temperature <= 0.0:
            return int(mx.argmax(logits_1d).item())
        return int(mx.random.categorical(logits_1d / temperature).item())

    def generate_stream(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.0,
        chat_template_kwargs: dict | None = None,
    ):
        """Yield (text_delta, done, stats_dict) tuples."""
        with self.lock:
            prompt_ids = self._build_prompt_ids(messages, chat_template_kwargs)
            prompt_n = len(prompt_ids)
            cache = self.model.make_cache()
            dcache = self.draft_model.make_draft_cache() if self.draft_model else None

            # --- Prefill (chunked for low peak memory) ---
            t_pf0 = time.perf_counter()
            step = self.prefill_step_size
            logits = None
            for start in range(0, prompt_n, step):
                chunk = mx.array([prompt_ids[start : start + step]], dtype=mx.int32)
                if self.draft_model is not None:
                    logits, tapped, _ = target_forward_with_taps(self.model, chunk, cache, self.tap_layers, record_linear_steps=False)
                    self.draft_model.inject_features(tapped, dcache)
                    mx.eval(logits, dcache["k"], dcache["v"])
                else:
                    logits = self.model(chunk, cache=cache)
                    mx.eval(logits)
            t_pf1 = time.perf_counter()
            pf_s = max(1e-6, t_pf1 - t_pf0)

            first_tok = self._sample(logits[0, -1, :], temperature)
            detok = self.tokenizer.detokenizer
            detok.reset()

            gen_tokens = 0
            draft_total = 0
            draft_accepted = 0
            t_dec0 = time.perf_counter()

            def _emit(tok_id: int) -> str:
                detok.add_token(tok_id)
                return detok.last_segment

            if first_tok in self.eos_ids or max_tokens <= 0:
                detok.finalize()
                yield "", True, {
                    "prompt_n": prompt_n,
                    "predicted_n": 0,
                    "prompt_per_second": round(prompt_n / pf_s, 2),
                    "predicted_per_second": 0.0,
                    "draft_n": draft_total if self.draft_model else None,
                    "draft_n_accepted": draft_accepted if self.draft_model else None,
                }
                return

            gen_tokens = 1
            seg = _emit(first_tok)
            if seg:
                yield seg, False, None

            cur_tok = first_tok

            if self.draft_model is None:
                # --- Standard native MLX decode (async pipelined!) ---
                next_inp = mx.array([[cur_tok]], dtype=mx.int32)
                next_logits = self.model(next_inp, cache=cache)
                mx.async_eval(next_logits)

                while gen_tokens < max_tokens:
                    tok = self._sample(next_logits[0, -1, :], temperature)
                    if tok in self.eos_ids:
                        break
                    gen_tokens += 1
                    if gen_tokens < max_tokens:
                        next_inp = mx.array([[tok]], dtype=mx.int32)
                        next_logits = self.model(next_inp, cache=cache)
                        mx.async_eval(next_logits)
                    seg = _emit(tok)
                    if seg:
                        yield seg, False, None
            else:
                # --- Native MLX DFlash2 parallel block speculative decoding ---
                n_draft = self.dflash_n_draft
                while gen_tokens < max_tokens:
                    rem = max_tokens - gen_tokens
                    cur_n_draft = min(n_draft, rem)
                    if cur_n_draft <= 0:
                        break
                    drafts = self.draft_model.draft_block(
                        cur_tok, self.embed_fn, self.lm_head_fn, dcache, n_draft=cur_n_draft
                    )
                    block_ids = [cur_tok] + drafts
                    M = len(block_ids)
                    inp = mx.array([block_ids], dtype=mx.int32)
                    v_logits, v_tapped, step_snaps = target_forward_with_taps(
                        self.model, inp, cache, self.tap_layers, record_linear_steps=True
                    )
                    # Greedy / exact verification of positions 0..M-1
                    # target_preds[i] is target's prediction AFTER seeing block_ids[0..i]
                    target_preds = mx.argmax(v_logits[0], axis=-1).tolist()

                    n_acc = 0
                    for i in range(len(drafts)):
                        if int(target_preds[i]) == int(drafts[i]):
                            n_acc += 1
                        else:
                            break

                    draft_total += len(drafts)
                    draft_accepted += n_acc

                    # Number of tokens consumed into target cache = 1 (anchor) + n_acc
                    n_keep = 1 + n_acc
                    n_trim = M - n_keep
                    if n_trim > 0:
                        rollback_qwen4_cache(self.model, cache, n_trim, n_keep - 1, step_snaps)

                    # Inject accepted target features into draft cache (fused lazily with next draft_block, zero extra sync!)
                    self.draft_model.inject_features(v_tapped[:, :n_keep, :], dcache)

                    # Emit the n_acc accepted draft tokens + 1 bonus token from target_preds[n_acc]
                    new_tokens = drafts[:n_acc] + [int(target_preds[n_acc])]
                    hit_eos = False
                    out_buf = []
                    for tok in new_tokens:
                        if tok in self.eos_ids:
                            hit_eos = True
                            break
                        gen_tokens += 1
                        s = _emit(tok)
                        if s:
                            out_buf.append(s)
                        cur_tok = tok
                        if gen_tokens >= max_tokens:
                            hit_eos = True
                            break
                    if out_buf:
                        yield "".join(out_buf), False, None
                    if hit_eos:
                        break

            detok.finalize()
            if detok.last_segment:
                yield detok.last_segment, False, None

            t_dec1 = time.perf_counter()
            dec_s = max(1e-6, t_dec1 - t_dec0)
            dec_tps = (gen_tokens - 1) / dec_s if gen_tokens > 1 else gen_tokens / dec_s
            acc_str = f" | dflash_acc={100.0*draft_accepted/max(1,draft_total):.1f}% ({draft_accepted}/{draft_total})" if self.draft_model else ""
            print(f"[MLX-REQ] prompt={prompt_n} ({prompt_n/pf_s:.1f} t/s) | gen={gen_tokens} ({dec_tps:.2f} t/s){acc_str}", flush=True)

            yield "", True, {
                "prompt_n": prompt_n,
                "predicted_n": gen_tokens,
                "prompt_per_second": round(prompt_n / pf_s, 2),
                "predicted_per_second": round(dec_tps, 2),
                "draft_n": draft_total if self.draft_model else None,
                "draft_n_accepted": draft_accepted if self.draft_model else None,
            }


def make_handler(engine: MLXEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages") or []
            max_tokens = int(req.get("max_tokens", 256))
            temperature = float(req.get("temperature", 0.0))
            stream = bool(req.get("stream", False))
            ct_kwargs = req.get("chat_template_kwargs") or {}
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for delta, done, stats in engine.generate_stream(messages, max_tokens, temperature, ct_kwargs):
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    if done:
                        final = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": stats["prompt_n"],
                                "completion_tokens": stats["predicted_n"],
                                "total_tokens": stats["prompt_n"] + stats["predicted_n"],
                            },
                            "timings": stats,
                        }
                        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
            else:
                parts = []
                stats = {}
                for delta, done, st in engine.generate_stream(messages, max_tokens, temperature, ct_kwargs):
                    if delta:
                        parts.append(delta)
                    if done and st:
                        stats = st
                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": "qwen4-35b-a3b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(parts)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": stats.get("prompt_n", 0),
                        "completion_tokens": stats.get("predicted_n", 0),
                        "total_tokens": stats.get("prompt_n", 0) + stats.get("predicted_n", 0),
                    },
                    "timings": stats,
                }
                self._send_json(200, resp)

    return Handler


class GPUWorker:
    """Runs MLXEngine creation and all inference turns on ONE dedicated OS thread
    so MLX Metal streams & custom metal_kernel caches always stay on the same thread."""

    def __init__(self, **engine_kwargs):
        self._jobs: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_err: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, args=(engine_kwargs,), daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_err is not None:
            raise self._init_err

    def _loop(self, engine_kwargs: dict):
        try:
            engine = MLXEngine(**engine_kwargs)
        except BaseException as e:
            self._init_err = e
            self._ready.set()
            return
        self._ready.set()
        while True:
            args, out_q = self._jobs.get()
            try:
                for item in engine.generate_stream(*args):
                    out_q.put(("item", item))
            except BaseException as e:
                out_q.put(("error", e))
            finally:
                out_q.put(("end", None))

    def generate_stream(self, messages, max_tokens=256, temperature=0.0, chat_template_kwargs=None):
        out_q: queue.Queue = queue.Queue()
        self._jobs.put(((messages, max_tokens, temperature, chat_template_kwargs), out_q))
        while True:
            kind, payload = out_q.get()
            if kind == "item":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break


def main() -> None:
    ap = argparse.ArgumentParser(description="Native MLX Metal 4 Qwen4-35B-A3B OpenAI server")
    ap.add_argument("--model", required=True, help="Local path or HF repo for MLX Qwen4 model")
    ap.add_argument("--dflash-model", default=None, help="Path to RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--dflash-n-draft", type=int, default=4, help="Tokens drafted per DFlash2 step (1..7)")
    ap.add_argument("--dflash-quant-bits", type=int, choices=[4, 8], default=None)
    ap.add_argument("--fused-kernels", action="store_true", help="Enable custom Stage 3 fused Metal 4 kernels")
    ap.add_argument("--prefill-step-size", type=int, default=2048)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    args = ap.parse_args()

    worker = GPUWorker(
        model_path=args.model,
        dflash_path=args.dflash_model,
        dflash_n_draft=args.dflash_n_draft,
        dflash_quant_bits=args.dflash_quant_bits,
        fused_kernels=args.fused_kernels,
        prefill_step_size=args.prefill_step_size,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker))
    print(f"[MLX] Listening on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
