"""Live OpenAI-Compatible HTTP/SSE Server for Qwen4-35B-A3B on 2 Blackhole Cards (Cards 0 + 3, Port 8089).

Runs q4/ctx-ladder-fast (Q4_LONG_BF8=1, single-copy native bf4_bf8, SharedFusedBF8 HiFi4,
DF2_MAXC=768, seamless 0..256k context) with dual generation modes:
  - temperature <= 0.05: Fast DFlash2 (M=8) speculative greedy decode (~180-250 tok/s) with warm prefill tap seeding
  - temperature >  0.05: Creative Plain (M=1) decode with exact on-card Top-128 (2x64) logit sampling
                         (temperature, top_p, top_k, repetition_penalty) at ~58-60 tok/s

Endpoints (0.0.0.0:8089):
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream: true | false)
  POST /v1/completions        (stream: true | false)
"""
import gc
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/w")
sys.path.insert(0, "/w/model")

_DEFAULTS = {
    "Q4_PRESET": "off",
    "FLASH_ND": "2",
    "FLASH_MESH": "1,2",
    "FLASH_EXPERTS": "bsfp4",
    # 3-pillar zero-copy blk4 bfloat8_b 1M KV + 1-pass bf8 indexer (seamless 0..256k!)
    "Q4_LONG_BF8": "1",
    "Q4_LONG_BF8_LAYOUT": "blk4",
    "Q4_LONG_IDX_TURBO": "1",
    "Q4_DF2_SEED_PREFILL_TAPS": "1",
    # Single-copy universal bf4_bf8 MoE pool + SharedFusedBF8 (HiFi4)
    "Q4_EMMV_BF4BF8": "1",
    "Q4_EMMV_BF_CACHE": "1",
    "Q4_SH9": "0",
    "Q4_SH_FUSE_BF8": "1",
    # On-card Top-64/card (128 global) logit sampling for fast creative temperature sampling
    "Q4_LMH_AMAX": "1",
    "Q4_LMH_TOPK": "64",
    # 2-card 4-link CCL & DFlash2 M=8 verified stack
    "PFL_CCL_LINKS": "4",
    "Q4_DF2_LONG_CTX": "1",
    "Q4_DF2_MOE": "1",
    "Q4_DF2_MOE_FS": "1",
    "Q4_DF2_MOE_OPT": "1",
    "Q4_RT9_M8": "1",
    "Q4_HCFUSE2": "1",
    "Q4_HCFUSE2_INJ": "1",
    "Q4_HCFUSE2_L1": "1",
    "Q4_HCFUSE2_M8": "1",
    "Q4_DF2_SDPA": "1",
    "Q4_DF2_HPROJ_CARD": "1",
    "Q4_DF2_WALK_NOBLAS": "1",
    "Q4_DF2_DEV_PLE": "1",
    "Q4_DF2_DEV_PREP": "1",
    "Q4_DF2_VER_PREP": "0",
    "Q4_DF2_PLE_FAST": "1",
    "Q4_DF2_FUSED_ATTN": "1",
    "Q4_DF2_LMH_FAST": "1",
    "Q4_DF2_SHARD_HANDOFF": "1",
    "Q4_GDN5C_HIFI2": "1",
    "Q4_GDN6C": "1",
    "Q4_GDN6C_CS4": "1",
    "Q4_DENSE_SDPA": "0",
    "Q4_STK_ROPEHF": "1",
    "Q4_ATT_OUT": "1",
    "Q4_ATRW": "1",
    "DF2_DRAFT_HEAD": "bf4",
    "DF2_MAXC": "768",
    "SPEC_THINK_IDS": "248068,248069",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

import torch
import ttnn
from tokenizers import Tokenizer

import flash_cfg as C_
import flash_tp as ft
from flash_tp_moe2 import TPPrefillB
from flash_tp_dec import TPDecoder
from df2_engine import DF2Verify
from df2_fast_opt import FastDFlash2Runner, DF2SlidingCtx

MODEL_ID = os.environ.get("SERVE_MODEL_ID", "qwen4-35b-a3b")
HOST = os.environ.get("SERVE_HOST", "0.0.0.0")
PORT = int(os.environ.get("SERVE_PORT", "8089"))
CHUNK = 8192
MAX_CTX = int(os.environ.get("SERVE_MAX_CTX", "262144"))
assert MAX_CTX % CHUNK == 0
DF2_MAXC = int(os.environ.get("DF2_MAXC", "768"))
SEED_TAIL_N = int(os.environ.get("DF2_SEED_TAIL", "384"))
TOK_PATH = os.environ.get("SERVE_TOK_PATH", "/w/ref/tok/tokenizer.json")


def log(*a):
    print("[q4-serve]", *a, flush=True)


def render_content(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for item in c:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return json.dumps(c)


def format_chat_prompt(messages, enable_thinking=False):
    out = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = render_content(msg.get("content", ""))
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        out.append("<|im_start|>assistant\n<think>")
    else:
        out.append("<|im_start|>assistant\n<think></think>")
    return "".join(out)


def sample_from_topk(topk_pair, temperature=0.8, top_p=0.95, top_k=40, repetition_penalty=1.0, seen_ids=None, gen=None):
    vals, ids = topk_pair
    logits = vals.float().clone()
    if repetition_penalty and repetition_penalty != 1.0 and seen_ids:
        for idx_i, tid in enumerate(ids.tolist()):
            if tid in seen_ids:
                if logits[idx_i] > 0:
                    logits[idx_i] /= repetition_penalty
                else:
                    logits[idx_i] *= repetition_penalty
    # Sort descending across merged 2-card top-128 candidates
    order = torch.argsort(logits, descending=True)
    logits = logits[order]
    ids_s = ids[order]

    if top_k is not None and int(top_k) > 0:
        k_eff = min(int(top_k), int(logits.numel()))
        logits = logits[:k_eff]
        ids_s = ids_s[:k_eff]

    t_eff = max(float(temperature), 1e-4)
    logits = logits / t_eff
    probs = torch.softmax(logits, dim=-1)

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        keep = cdf <= float(top_p)
        keep[0] = True
        # Include the token that crosses top_p threshold
        if keep.sum().item() < probs.numel():
            keep[int(keep.sum().item())] = True
        probs = probs[keep]
        ids_s = ids_s[keep]
        probs = probs / probs.sum()

    pick = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
    return int(ids_s[pick].item())


def release_dec1_traces(dec1, mesh, m=None):
    for _, (tids, _) in list(dec1.traces.items()):
        for tid in tids:
            ttnn.release_trace(mesh, tid)
    dec1.traces.clear()
    if m is not None:
        for p in m.pools:
            if p is not None and getattr(p, "_out1", None) is not None:
                ttnn.deallocate(p._out1)
                p._out1 = None


class Qwen4Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self._job_q = queue.Queue()
        self.ready = False
        self.dram_gb = 0.0
        self.load_s = 0.0
        self.active_trace = None  # None | "df2" | "sample"
        self.req_count = 0

        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(TOK_PATH)
        self.eos_ids = {
            x for x in (
                self.tok.token_to_id("<|im_end|>"),
                self.tok.token_to_id("<|endoftext|>"),
                248044,
                248046,
            ) if x is not None
        }
        log(f"Loading Qwen4-35B-A3B TP2 on Cards {os.environ.get('TT_VISIBLE_DEVICES', '0,3')} (MAX_CTX={MAX_CTX})...")
        self.mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "96")))
        self.m = ft.TPModel(self.mc, sessions=1, max_ctx=MAX_CTX, kv_fmt="bf16", chunk=CHUNK, counts=None)
        self.dec1 = TPDecoder(self.m)
        self.ver = DF2Verify(self.m, self.dec1.lmh_ink, R=8, gdn_hifi2=True)
        self.drafter = FastDFlash2Runner(
            self.mc.mesh, self.dec1.lmh_ink, vocab_real=C_.VOCAB,
            ckpt_path="/models/df2/model.safetensors", maxc=DF2_MAXC,
        )

        # Capture commit traces, drafter trace, and default unified DF2 verify trace!
        log("Running startup kernel warmup & trace capture...")
        self.m.reset(0)
        self.ver.sync_after_prefill(0)
        self.ver.capture_commit_traces_once(warm_eager=True)
        self.drafter.load_prompt_taps(torch.zeros(1, 1, 1, 5 * C_.H, dtype=torch.bfloat16), 1)
        self.drafter.warmup_and_capture(tap_bufs=self.ver.tap_bufs)
        self.drafter.reset_ctx()
        self.ver.set_long_depth_and_recapture(0, sample_tok=100)
        self.active_trace = "df2"
        self.m.reset(0)
        self.ver.sync_after_prefill(0)
        ttnn.synchronize_device(self.mc.mesh)

        # Quick 2-second main-thread self-test of BOTH modes (DF2 greedy + Top-128 sampling)
        log("Running startup self-test (DF2 greedy + Top-128 sampling)...")
        _st_ids = self.tok.encode(format_chat_prompt([{"role": "user", "content": "Say hello in 3 words."}], False)).ids
        _t_df2 = "".join(d for d, _, _ in self._generate_stream_main(_st_ids, max_tokens=12, temperature=0.0))
        _t_smp = "".join(d for d, _, _ in self._generate_stream_main(_st_ids, max_tokens=10, temperature=0.8))
        log(f"Self-test OK | df2={_t_df2!r} | sample={_t_smp!r}")
        # Re-arm DF2 trace as default ready state
        self._ensure_df2_trace()
        self.m.reset(0)
        self.ver.sync_after_prefill(0)
        ttnn.synchronize_device(self.mc.mesh)

        self.dram_gb = round(self.m._dram(), 2)
        self.load_s = round(time.perf_counter() - t0, 1)
        self.ready = True
        log(f"READY in {self.load_s}s | DRAM={self.dram_gb} GiB/card | MAX_CTX={MAX_CTX} | Listening on {HOST}:{PORT}")

    def submit_generate(self, **kwargs):
        """Thread-safe bridge: enqueue request for main-thread TT-Metal execution and stream results back."""
        out_q = queue.Queue()
        cancel_ev = threading.Event()
        self._job_q.put((kwargs, out_q, cancel_ev))
        try:
            while True:
                tag, payload = out_q.get()
                if tag == "item":
                    yield payload
                elif tag == "err":
                    raise payload
                elif tag == "done":
                    break
        finally:
            cancel_ev.set()

    def run_worker_loop(self):
        """Main-thread GPU worker loop (keeps 100% of TT-Metal calls on the MeshDevice owner thread)."""
        while True:
            job = self._job_q.get()
            if job is None:
                break
            kwargs, out_q, cancel_ev = job
            try:
                for item in self._generate_stream_main(cancel_ev=cancel_ev, **kwargs):
                    out_q.put(("item", item))
                    if cancel_ev.is_set():
                        break
            except Exception as e:
                traceback.print_exc()
                out_q.put(("err", e))
            finally:
                out_q.put(("done", None))

    def _release_all_step_traces(self):
        release_dec1_traces(self.dec1, self.mc.mesh, m=self.m)
        self.ver.release_step_traces()
        self.active_trace = None

    def _ensure_df2_trace(self):
        if self.active_trace == "sample":
            release_dec1_traces(self.dec1, self.mc.mesh, m=self.m)
            self.active_trace = None
        if self.ver._tid_all is None:
            self.ver.set_long_depth_and_recapture(int(self.m.pos[0]), sample_tok=100)
            self.active_trace = "df2"

    def _ensure_sample_ready(self):
        if self.active_trace == "df2":
            self.ver.release_step_traces()
            self.active_trace = None

    def _prefill_chunks(self, ids_prefix, capture_tail_taps=False):
        """Prefill 128-aligned prefix via TPPrefillB (releases step traces first for zero L1 clash)."""
        n_pf = len(ids_prefix)
        assert n_pf > 0 and n_pf % 128 == 0
        self._release_all_step_traces()
        taps = None
        taps_n = 0
        pos = 0
        while pos < n_pf:
            rem = n_pf - pos
            take = min(CHUNK, rem)
            is_last = (pos + take == n_pf)
            if is_last and capture_tail_taps:
                self.pf.arm_tail_taps(SEED_TAIL_N)
            ch_ids = ids_prefix[pos:pos + take]
            if take < CHUNK:
                ch_ids = ch_ids + [0] * (CHUNK - take)
            self.pf.prefill(0, pos, ch_ids, take)
            if is_last and capture_tail_taps:
                taps, taps_n, _ = self.pf.take_prefill_taps()
            pos += take
        ttnn.synchronize_device(self.mc.mesh)
        return taps, taps_n

    def _generate_stream_main(
        self,
        prompt_ids,
        max_tokens=2048,
        temperature=0.0,
        top_p=0.95,
        top_k=40,
        repetition_penalty=1.0,
        stop=None,
        seed=None,
        cancel_ev=None,
        _dbg=False,
    ):
        """Generator yielding (delta_text, finish_reason, stats_dict_or_None)."""
        if stop is None:
            stop_list = []
        elif isinstance(stop, str):
            stop_list = [stop] if stop else []
        else:
            stop_list = [str(s) for s in stop if s]

        max_tokens = max(1, min(int(max_tokens), MAX_CTX - len(prompt_ids) - 16))
        if len(prompt_ids) == 0:
            prompt_ids = [self.tok.token_to_id("<|im_start|>") or 1]
        if len(prompt_ids) >= MAX_CTX - 32:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds server MAX_CTX {MAX_CTX}")

        use_greedy_df2 = (float(temperature) <= 0.05) and (float(repetition_penalty) == 1.0)
        rng = None
        if not use_greedy_df2 and seed is not None:
            rng = torch.Generator()
            rng.manual_seed(int(seed))

        with self.lock:
            self.req_count += 1
            req_id = self.req_count
            t_req0 = time.perf_counter()
            self.m.reset(0)

            gen_ids = []
            prev_text = ""
            finish_reason = None
            al_sum = 0
            df2_steps = 0

            def emit_tokens(new_toks):
                nonlocal prev_text, finish_reason
                for tid in new_toks:
                    if tid in self.eos_ids:
                        finish_reason = "stop"
                        break
                    gen_ids.append(tid)
                    if len(gen_ids) >= max_tokens:
                        finish_reason = "length"
                        break
                full_text = self.tok.decode(gen_ids, skip_special_tokens=True)
                # Check stop strings
                for st in stop_list:
                    idx = full_text.find(st)
                    if idx != -1:
                        full_text = full_text[:idx]
                        finish_reason = "stop"
                        break
                # Avoid emitting trailing UTF-8 replacement char until multi-byte sequence finishes
                if finish_reason is None and full_text.endswith("\ufffd"):
                    safe_text = full_text[:-1]
                else:
                    safe_text = full_text
                delta = safe_text[len(prev_text):] if len(safe_text) >= len(prev_text) else ""
                if delta:
                    prev_text = safe_text
                return delta

            if use_greedy_df2:
                # ---- FAST DFLASH2 M=8 GREEDY MODE (~180-250 tok/s) ----
                t_pf0 = time.perf_counter()
                tail_ids = prompt_ids

                self.ver.sync_after_prefill(0)
                self._ensure_df2_trace()
                self.m.reset(0)
                self.ver.sync_after_prefill(0)

                sctx = DF2SlidingCtx(self.drafter, keep_w=self.drafter.maxc // 2, track_ring=True)

                # Feed prompt in fast R=8 traced batches
                cur_anchor = int(tail_ids[-1])
                off = 0
                n_tail = len(tail_ids)
                while off < n_tail:
                    batch = tail_ids[off:off + 8]
                    k_real = len(batch)
                    if k_real < 8:
                        batch_pad = batch + [batch[-1]] * (8 - k_real)
                    else:
                        batch_pad = batch
                    v_ids = self.ver.step(batch_pad, trace=True)
                    self.ver.commit(k_real, trace=True)
                    sctx.append(self.ver.tap_bufs, k_real, trace=True, update_rope=True)
                    cur_anchor = int(v_ids[k_real - 1])
                    off += k_real
                ttnn.synchronize_device(self.mc.mesh)
                prefill_s = time.perf_counter() - t_pf0

                # Emit first generated token!
                t_dec0 = time.perf_counter()
                delta0 = emit_tokens([cur_anchor])
                if delta0:
                    yield delta0, None, None

                # Speculative DFlash2 M=8 decode loop!
                while finish_reason is None and not (cancel_ev and cancel_ev.is_set()):
                    prop = sctx.draft(cur_anchor, self.m.embed, trace=True)
                    v_ids = self.ver.step([cur_anchor] + prop, trace=True)
                    keep = 1
                    for k_i in range(len(prop)):
                        if v_ids[k_i] == prop[k_i]:
                            keep += 1
                        else:
                            break
                    self.ver.commit(keep, trace=True)
                    sctx.append(self.ver.tap_bufs, keep, trace=True, update_rope=False)
                    accepted = [int(v_ids[k_i]) for k_i in range(keep)]
                    cur_anchor = accepted[-1]
                    al_sum += keep
                    df2_steps += 1
                    delta = emit_tokens(accepted)
                    if delta:
                        yield delta, None, None

                ttnn.synchronize_device(self.mc.mesh)
                decode_s = max(1e-6, time.perf_counter() - t_dec0)
                mode_name = "dflash2_greedy"
            else:
                # ---- CREATIVE TOP-128 SAMPLING MODE (Plain M=1, ~58-60 tok/s) ----
                t_pf0 = time.perf_counter()
                self._ensure_sample_ready()
                tail_ids = prompt_ids

                self.m.use_session(0, "fast")
                # Ensure dec1 trace is captured cleanly (1 eager warmup on token 0 if not yet traced)
                need_cap = (0, True) not in self.dec1.traces
                for idx_t, tid in enumerate(tail_ids):
                    use_tr = not (need_cap and idx_t == 0)
                    self.dec1.step(0, int(tid), trace=use_tr)
                    if need_cap and idx_t == 0:
                        need_cap = False
                self.active_trace = "sample"
                ttnn.synchronize_device(self.mc.mesh)
                prefill_s = time.perf_counter() - t_pf0

                t_dec0 = time.perf_counter()
                seen = set(prompt_ids[-256:])
                cur_tok = sample_from_topk(
                    self.dec1._last_topk, temperature=temperature, top_p=top_p,
                    top_k=top_k, repetition_penalty=repetition_penalty, seen_ids=seen, gen=rng,
                )
                seen.add(cur_tok)
                delta0 = emit_tokens([cur_tok])
                if delta0:
                    yield delta0, None, None

                while finish_reason is None and not (cancel_ev and cancel_ev.is_set()):
                    self.dec1.step(0, cur_tok, trace=True)
                    cur_tok = sample_from_topk(
                        self.dec1._last_topk, temperature=temperature, top_p=top_p,
                        top_k=top_k, repetition_penalty=repetition_penalty, seen_ids=seen, gen=rng,
                    )
                    seen.add(cur_tok)
                    delta = emit_tokens([cur_tok])
                    if delta:
                        yield delta, None, None

                ttnn.synchronize_device(self.mc.mesh)
                decode_s = max(1e-6, time.perf_counter() - t_dec0)
                mode_name = "sample_topk128"

            # Final flush if anything remained buffered
            full_text = self.tok.decode(gen_ids, skip_special_tokens=True)
            for st in stop_list:
                idx = full_text.find(st)
                if idx != -1:
                    full_text = full_text[:idx]
                    break
            rem_delta = full_text[len(prev_text):] if len(full_text) > len(prev_text) else ""
            n_comp = len(gen_ids)
            stats = dict(
                mode=mode_name,
                prompt_tokens=len(prompt_ids),
                completion_tokens=n_comp,
                total_tokens=len(prompt_ids) + n_comp,
                prefill_s=round(prefill_s, 3),
                prefill_tok_s=round(len(prompt_ids) / max(1e-6, prefill_s), 1),
                decode_s=round(decode_s, 3),
                decode_tok_s=round(n_comp / max(1e-6, decode_s), 2),
                mean_al=round(al_sum / df2_steps, 2) if df2_steps > 0 else 1.0,
                total_s=round(time.perf_counter() - t_req0, 3),
            )
            log(
                f"req#{req_id} mode={mode_name} P={len(prompt_ids)} C={n_comp} "
                f"pf={stats['prefill_s']:.2f}s dec={stats['decode_tok_s']:.1f} tok/s "
                f"AL={stats['mean_al']} fin={finish_reason}"
            )
            yield rem_delta, (finish_reason or "stop"), stats


ENGINE = None


class OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            self._send_json(200, {
                "status": "ok" if (ENGINE and ENGINE.ready) else "loading",
                "ready": bool(ENGINE and ENGINE.ready),
                "model": MODEL_ID,
                "cards": os.environ.get("TT_VISIBLE_DEVICES", "0,3"),
                "max_ctx": MAX_CTX,
                "dram_gb_per_card": ENGINE.dram_gb if ENGINE else 0.0,
                "load_s": ENGINE.load_s if ENGINE else 0.0,
            })
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local-blackhole-tp2",
                    "max_model_len": MAX_CTX,
                }],
            })
            return
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/v1/chat/completions", "/v1/completions", "/chat/completions", "/completions"):
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
            return
        if ENGINE is None or not ENGINE.ready:
            self._send_json(503, {"error": {"message": "Model is still loading", "type": "server_error"}})
            return
        try:
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
            return

        is_chat = "chat" in path
        stream = bool(req.get("stream", False))
        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.95))
        top_k = int(req.get("top_k", 40))
        rep_pen = float(req.get("repetition_penalty", 1.0))
        stop = req.get("stop")
        seed = req.get("seed")
        req_model = str(req.get("model") or MODEL_ID)

        # Support enable_thinking via top-level, chat_template_kwargs, or extra_body
        ctk = req.get("chat_template_kwargs") or {}
        eb = req.get("extra_body") or {}
        if isinstance(eb, dict) and isinstance(eb.get("chat_template_kwargs"), dict):
            ctk = {**eb["chat_template_kwargs"], **ctk}
        enable_thinking = bool(req.get("enable_thinking", ctk.get("enable_thinking", False)))

        if is_chat:
            messages = req.get("messages")
            if not isinstance(messages, list) or len(messages) == 0:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
                return
            prompt_str = format_chat_prompt(messages, enable_thinking=enable_thinking)
        else:
            prompt_val = req.get("prompt", "")
            prompt_str = prompt_val[0] if isinstance(prompt_val, list) else str(prompt_val)

        prompt_ids = ENGINE.tok.encode(prompt_str).ids
        cid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:16]
        created = int(time.time())

        if not stream:
            try:
                chunks = []
                fin = "stop"
                stats = {}
                for delta, fin_r, st in ENGINE.submit_generate(
                    prompt_ids=prompt_ids, max_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop=stop, seed=seed,
                ):
                    if delta:
                        chunks.append(delta)
                    if fin_r is not None:
                        fin = fin_r
                    if st is not None:
                        stats = st
                text = "".join(chunks)
                usage = {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                }
                if is_chat:
                    resp = {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": fin,
                        }],
                        "usage": usage,
                        "timings": stats,
                    }
                else:
                    resp = {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "text": text,
                            "finish_reason": fin,
                        }],
                        "usage": usage,
                        "timings": stats,
                    }
                self._send_json(200, resp)
            except Exception as e:
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
            return

        # ---- SSE Streaming Response ----
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

        def sse_send(obj):
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        try:
            if is_chat:
                sse_send({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })
            fin = "stop"
            stats = {}
            for delta, fin_r, st in ENGINE.submit_generate(
                prompt_ids=prompt_ids, max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop=stop, seed=seed,
            ):
                if delta:
                    if is_chat:
                        sse_send({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        })
                    else:
                        sse_send({
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                        })
                if fin_r is not None:
                    fin = fin_r
                if st is not None:
                    stats = st

            final_obj = {
                "id": cid,
                "object": "chat.completion.chunk" if is_chat else "text_completion",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                },
                "timings": stats,
            }
            if is_chat:
                del final_obj["choices"][0]["text"]
            else:
                del final_obj["choices"][0]["delta"]
            sse_send(final_obj)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            log("Client disconnected during SSE stream")
        except Exception as e:
            traceback.print_exc()
            try:
                sse_send({"error": {"message": str(e), "type": "server_error"}})
            except Exception:
                pass


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    global ENGINE
    ENGINE = Qwen4Engine()
    srv = ReusableHTTPServer((HOST, PORT), OpenAIHandler)
    t_http = threading.Thread(target=srv.serve_forever, name="http-server", daemon=True)
    t_http.start()
    try:
        ENGINE.run_worker_loop()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        ENGINE.mc.close()


if __name__ == "__main__":
    main()
