"""Unified OpenAI-Compatible HTTP/SSE Server for Qwen4-35B-A3B on 1, 2, or 4 Blackhole Cards.

Runs q4/megakernel + Phase-4 Turbo Prefill + seamless 0..1M Q4_LONG_BF8=1 with 1024-token shared paged KV:
  - Quantization (Q4_QUANT):
      * bf4 (default on 1card):    Pure bf4 Turbo (bf4_bf4 MoE + bf4 dense + LoFi, fits 256k on 1 card)
      * bf4_bf8 (default on >1c):  Lossless native bf4_bf8 (zero target requantization, BF8 dense + HiFi2, 1M on 2/4c)
  - Topologies (FLASH_ND=1|2|4) with Unified DFlash2 + TPPrefillB:
      * Prompts >= 512 tokens use lazy chunked TPPrefillB prefill + DF2SlidingCtx tap seeding
      * Greedy (temperature <= 0.05 & repetition_penalty == 1.0): DFlash2 (M=8) exact greedy verify
      * Sampling (temperature > 0.05 or rep_pen != 1.0): DFlash2 (M=8) on-card Top-K speculative rejection sampling

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream: true | false)
  POST /v1/completions        (stream: true | false)
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if os.path.isdir("/w") and "/w" not in sys.path:
    sys.path.append("/w")
if os.path.isdir("/w/model") and "/w/model" not in sys.path:
    sys.path.append("/w/model")


def _configure_env() -> tuple[int, str]:
    cards_env = os.environ.get("TT_VISIBLE_DEVICES", "0,3")
    nd = int(os.environ.get("FLASH_ND") or len([c for c in cards_env.split(",") if c.strip()]))
    default_quant = "bf4" if nd == 1 else "bf4_bf8"
    quant = os.environ.get("Q4_QUANT", "").strip().lower() or default_quant
    if quant not in ("bf4", "bf4_bf8"):
        raise ValueError(f"Unsupported Q4_QUANT={quant!r}; expected 'bf4' or 'bf4_bf8'")

    defaults: dict[str, str] = {
        "Q4_PRESET": "off",
        "FLASH_ND": str(nd),
        "FLASH_MESH": f"1,{nd}",
        "FLASH_EXPERTS": "bsfp4",
        "OMP_NUM_THREADS": "2",
        # Seamless 0..1M blk4 bfloat8_b KV + 1-pass bf8 indexer + fused QKV/RoPE
        "Q4_LONG_BF8": "1",
        "Q4_LONG_BF8_LAYOUT": "blk4",
        "Q4_LONG_IDX_TURBO": "1",
        "Q4_LONG_QKV_FUSE": "1",
        "Q4_DF2_LONG_CTX": "1",
        "Q4_DF2_SEED_PREFILL_TAPS": "1",
        "Q4_DENSE_SDPA": "0",
        "Q4_DENSE_NOIDX": "1",
        "Q4_QSA_FUSE": "0",
        "Q4_DPOS": "0",
        # Single-copy native universal MoE + DFlash2 multi-row Top-K verify
        "Q4_EMMV_BF4BF8": "1",
        "Q4_EMMV_BF_CACHE": "1",
        "Q4_EMMV_BF_FP32": "1",
        "Q4_GQB": "0",
        "Q4_QSA_BSFP4": "0",
        "Q4_LMH_AMAX": "1",
        "Q4_LMH_TOPK": "0",
        "Q4_PAGED_LONG": "1",
        "Q4_DF2_VER_TOPK": "32",
        "Q4_DF2_TOPK": "16",
        # DFlash2 megakernel decode stack (ND=1/2/4)
        "Q4_DF2_FAST_RMSN": "32c",
        "Q4_DF2_DRAFTER_BF4": "1",
        "Q4_DF2_DFT_FID": "lofi",
        "Q4_DF2_SDPA_L1": "1",
        "Q4_DF2_SDPA_KC": "64",
        "DF2_DRAFT_HEAD": "bf4",
        "DF2_DRAFT_TRACE": "1",
        "DF2_MAXC": "768",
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
        "Q4_DF2_HPROJ_L1": "1",
        "Q4_DF2_WALK_NOBLAS": "1",
        "Q4_DF2_C_WALK": "1",
        "Q4_DF2_DEV_PLE": "1",
        "Q4_DF2_DEV_PREP": "1",
        "Q4_DF2_PLE_FAST": "1",
        "Q4_DF2_FUSED_ATTN": "1",
        "Q4_DF2_LMH_FAST": "1",
        "Q4_DF2_SHARD_HANDOFF": "1",
        "Q4_PLE_RAM_CACHE": "1",
        "Q4_GDN5C_HIFI2": "1",
        "Q4_GDN6C": "1",
        "Q4_GDN6C_CS4": "1",
        "Q4_GDN6C_DA": "1",
        "Q4_STK_ROPEHF": "1",
        "Q4_ATT_OUT": "1",
        "Q4_ATRW": "1",
        "SPEC_THINK_IDS": "248068,248069",
        # Phase-4 Turbo Prefill defaults (common across ND=1/2/4; CCL SP-HC / GDN / PLE / SH scoped by ND below)
        "PFL_QSA_OPT": "1",
        "PFL_QSA_TURBO": "1",
        "PFL_QSA_IDX_SP": "0",
        "Q4_LONG_IDX_SP2": "0",
        "PFL_QSA_WALL_FID": "LoFi",
        "PFL_QSA_SDPA_FID": "LoFi",
        "PFL_QSA_SDPA_GRID": "8,8",
        "PFL_QSA_SDPA_QCM": "384",
        "PFL_DENSE_ATT": "1",
        "PFL_DENSE_MAX_LK": "8192",
        "PFL_MM2D": "1",
        "PFL_MM_BW32": "1",
        "PFL_HC_FAST": "1",
        "PFL_HC_1PASS": "1",
        "PFL_HC_1P_FID": "LoFi",
        "PFL_HC_1P_BF4": "0",
        "PFL_HC_1P_SIGMODE": "4",
        "PFL_HC_X_BF8": "1",
        "PFL_HC_XM_BF8": "1",
        "PFL_MOE_FAST": "1",
        "PFL_MOE_V4": "1",
        "PFL_MOE_V5": "1",
        "PFL_MOE_NATIVE_BF4": "1",
        "PFL_MOE_NATIVE_MODE": "bf4_bf4" if quant == "bf4" else "bf4_bf8",
        "PFL_MOE_CROUTE": "1",
        "PFL_MOE_SP_ROUTE": "0",
        "PFL_CROUTE_V6": "1",
        "PFL_GU_NAT_PG": "8,8,4,10,28",
        "PFL_MOECOMB_BLK": "32",
        "PFL_MOECOMB_LOFI": "1",
        "PFL_EMB_FAST": "1",
        "PFL_TAIL_FAST": "1",
        "PFL_FINAL_FAST": "1",
        "PFL_LMH_FAST": "1",
        "PFL_OVERLAP": "1",
        "PFL_PFG_FID": "HiFi2",
    }

    if quant == "bf4":
        defaults.update({
            "Q4_EMMV_BF_MODE": "bf4_bf4",
            "Q4_EMMV_FID": "LoFi",
            "Q4_EMMV_BF_FID": "LoFi",
            "Q4_DENSE_BF4": "1",
            "Q4_DENSE_LOFI": "1",
        })
    else:
        defaults.update({
            "Q4_EMMV_BF_MODE": "bf4_bf8",
            "Q4_EMMV_FID": "HiFi2",
            "Q4_EMMV_BF_FID": "HiFi2",
            "Q4_DENSE_BF4": "0",
            "Q4_DENSE_LOFI": "0",
        })

    if nd == 1:
        defaults.update({
            "Q4_SH9": "0",
            "Q4_SH_FUSE_BF8": "1",
            "Q4_COMBFUSE": "1",
            "FLASH_NOREAD": "1",
            "FLASH_DEVROUTE_V": "1",
            "FLASH_OVERLAP": "0",
            "Q4_EMMV_BU_U": "2",
            "Q4_MEGA_DIRECT_MM": "0",
            "Q4_DF2_VER_PREP": "0",
            "CROUTE_EP_N": "1",
            "PFL_GDN_FAST": "1",
            "PFL_GDN_TURBO": "1",
            "PFL_GDN_TURBO_V2": "1",
            "PFL_GDN_TURBO_FID": "LoFi",
            "PFL_GDN_MAXC": "8192",
            "PFL_GDN_IN_BW": "8",
            "PFL_MOE_SHFUSE": "1",
            "PFL_ROUTE_SH_FUSE": "1",
            "PFL_RF_W_BF8": "1",
            "PFL_RF_FP32": "0",
            "PFL_SH_FAST": "1",
            "PFL_SH_V2": "1",
            "PFL_SH_O_BF8": "1",
            "PFL_SH_FID": "LoFi",
            "PFL_PLE_FAST": "1",
            "PFL_PLE_CQ1": "1",
            "PFL_PLE_U8": "1",
            "PFL_PLE_ASYNC_CB": "1",
            "PFL_PLE_C_FAST": "1",
            "PFL_PLE_DEFER_L0": "1",
            "PFL_EMB_DEV": "1",
            "PFL_EMB_FUSE": "1",
        })
        if quant == "bf4_bf8":
            # Native bf4_bf8 weights take ~28.3 GB on 1 card (~34.08 GB usable DRAM):
            # use PFL_HC_FAST (avoids ~1 GB duplicate 1-pass HC cache) and 4096-token chunks so
            # 64k paged bf8 KV + DFlash2 + Phase-4 prefill fit comfortably without DRAM OOM.
            defaults["PFL_HC_1PASS"] = "0"
            defaults["PFL_DENSE_MAX_LK"] = "4096"
            defaults["PFL_GDN_MAXC"] = "4096"
    elif nd == 2:
        defaults.update({
            "FLASH_EPMODE": "ep2",
            "Q4_DF2_EP2": "1",
            "Q4_SH9": "0",
            "Q4_SH_FUSE_BF8": "1",
            "Q4_COMBFUSE": "1",
            "FLASH_NOREAD": "1",
            "FLASH_DEVROUTE_V": "1",
            "FLASH_OVERLAP": "0",
            "Q4_EMMV_BU_U": "2",
            "Q4_MEGA_DIRECT_MM": "0",
            "Q4_DF2_VER_PREP": "0",
            "Q4_DF2_CCL_TOPO": "linear",
            "Q4_DF2_CCL_LINKS": os.environ.get("PFL_CCL_LINKS", "4"),
            "PFL_TP2_FAST": "1",
            "PFL_EP2": "1",
            "PFL_SP_HC": "1",
            "PFL_SP_HC_L0": "1",
            "PFL_CCL_FAST": "1",
            "PFL_CCL_LINKS": os.environ.get("PFL_CCL_LINKS", "4"),
            "PFL_AG_NW": "4",
            "PFL_RS_CPS": "8",
            "PFL_RS_BF8": "1",
            "PFL_GDN_FAST": "1",
            "PFL_GDN_TURBO": "1",
            "PFL_GDN_TURBO_V2": "1",
            "PFL_GDN_TURBO_FID": "LoFi",
            "PFL_GDN_MAXC": "8192",
            "PFL_GDN_IN_BW": "8",
            "PFL_MOE_SHFUSE": "1",
            "PFL_ROUTE_SH_FUSE": "1",
            "PFL_RF_W_BF8": "1",
            "PFL_RF_FP32": "0",
            "PFL_SH_FAST": "1",
            "PFL_SH_V2": "1",
            "PFL_SH_O_BF8": "1",
            "PFL_SH_FID": "LoFi",
            "PFL_PLE_FAST": "1",
            "PFL_PLE_CQ1": "1",
            "PFL_PLE_U8": "1",
            "PFL_PLE_ASYNC_CB": "1",
            "PFL_PLE_C_FAST": "1",
            "PFL_PLE_DEFER_L0": "1",
            "PFL_EMB_DEV": "1",
            "PFL_EMB_FUSE": "1",
            "CROUTE_EP_N": "2",
        })
    elif nd == 4:
        defaults.update({
            "FLASH_EPMODE": "ep4",
            "Q4_DF2_EP4": "1",
            "Q4_COMBFUSE": "1",
            "FLASH_NOREAD": "1",
            "FLASH_DEVROUTE_V": "1",
            "FLASH_OVERLAP": "0",
            "Q4_TP_MOE": "1",
            "Q4_SH9": "1",
            "Q4_EMMV_BU_U": "8",
            "Q4_EMMV_TP4_V2": "1",
            "Q4_EMMV_BF_ABF8": "1",
            "Q4_TP4_FAST_CCL": "1",
            "Q4_TP4_SMALL_CCL": "1",
            "Q4_TP4_FAST_IO": "1",
            "Q4_TP4_PERSIST_CCL": "1",
            "Q4_DF2_CCL_TOPO": "ring",
            "Q4_DF2_CCL_LINKS": "2",
            "Q4_DF2_DRAFT_TP4": "1",
            "Q4_DF2_HOST_OPT": "2",
            "Q4_DF2_PACK_D2H": "1",
            "Q4_DF2_PACK_PREP": "1",
            "Q4_MEGA_DIRECT_MM": "1",
            "Q4_DF2_VER_PREP": "0",
            "Q4_HC2_XM_BF8": "1",
            "Q4_HCFUSE2_M8_OPT": "1",
            "Q4_HCFUSE2_M8_OPT_AR": "1",
            "Q4_HCFUSE2_FID": "HiFi2",
            "Q4_GDN_COMMIT_FUSE": "1",
            "Q4_GDN_IN_1D": "1",
            "Q4_GDN_OUT_1D": "1",
            "Q4_SKIP_ZERO_RY": "1",
            "Q4_HC2_SHARD_MO": "1",
            "Q4_GDNQ_OPT": "1",
            "Q4_GDNQ_HIFI2": "1",
            "Q4_GDN_OUT_L1": "0",
            "Q4_DEMB_TP4": "1",
            "Q4_DEMB": "1",
            "Q4_RT9_FUSE": "1",
            "Q4_DEV3": "1",
            "Q4_PLE_DEV3": "1",
            "Q4_DEV_PLE_FUSE": "0",
            "Q4_HC2_FUSE_AG4": "0",
            "Q4_AG4_M8_HALF": "0",
            "Q4_EP4_K4_REP2": "0",
            "PFL_AG_BFP8": "1",
            "PFL_AG_CPS": "8",
            "PFL_MOE_SHFUSE": "0",
            "PFL_TP2_FAST": "0",
            "PFL_SP_HC": "0",
            "PFL_GDN_FAST": "0",
            "PFL_GDN_TURBO": "0",
            "PFL_SH_FAST": "0",
            "PFL_PLE_FAST": "0",
            "PFL_EMB_DEV": "0",
            "PFL_RS_BF8": "0",
            "CROUTE_EP_N": "1",
        })
    else:
        raise ValueError(f"Unsupported FLASH_ND={nd}; expected 1, 2, or 4")

    for k, v in defaults.items():
        os.environ.setdefault(k, v)
    return nd, quant


ND, QUANT_MODE = _configure_env()

import torch  # noqa: E402
import ttnn  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import flash_cfg as C_  # noqa: E402
import flash_tp as ft  # noqa: E402
from flash_tp_dec import TPDecoder  # noqa: E402
from flash_tp_moe2 import TPPrefillB  # noqa: E402
from df2_engine import DF2Verify  # noqa: E402
from df2_fast_opt import FastDFlash2Runner, DF2SlidingCtx  # noqa: E402
import fl_long_bf8_hooks  # noqa: E402
from prefix_tree_kv import (  # noqa: E402
    KV_PAGE_TOKENS,
    PagedPrefixTree,
    extract_gdn_ple_state,
    restore_gdn_ple_state,
)

MODEL_ID = os.environ.get("SERVE_MODEL_ID", "qwen4-35b-a3b")
HOST = os.environ.get("SERVE_HOST", "0.0.0.0")
PORT = int(os.environ.get("SERVE_PORT", "8089"))
CHUNK = int(os.environ.get("SERVE_CHUNK", "4096" if (ND == 1 and QUANT_MODE == "bf4_bf8") else "8192"))
PREFILL_BUCKETS = tuple(b for b in (512, 1024, 1536, 2048, 4096, 6144, 8192) if b <= CHUNK)
SERVE_MAX_CTX_RAW = os.environ.get("SERVE_MAX_CTX", "auto").strip().lower()
DRAM_HEADROOM_GB = float(os.environ.get("SERVE_DRAM_HEADROOM_GB", "4.5"))
MAX_CTX_CAP = int(os.environ.get("SERVE_MAX_CTX_CAP", "0"))
DF2_MAXC = int(os.environ.get("DF2_MAXC", "768"))
SEED_TAIL_N = int(os.environ.get("DF2_SEED_TAIL", "384"))
PREFILL_CHUNK_THRESH = int(os.environ.get("SERVE_PREFILL_THRESH", "512"))
def _resolve_tok_path() -> str:
    env_p = os.environ.get("SERVE_TOK_PATH") or os.environ.get("TOK")
    if env_p:
        return env_p
    for cand in (
        os.path.join(C_.MD, "tokenizer-compat", "tokenizer.json"),
        os.path.join(C_.MD, "tokenizer.json"),
        "/models/qwen4/tokenizer-compat/tokenizer.json",
        "/w/ref/tok/tokenizer.json",
    ):
        if os.path.isfile(cand):
            return cand
    return os.path.join(C_.MD, "tokenizer-compat", "tokenizer.json")

TOK_PATH = _resolve_tok_path()
PREFIX_CACHE_ENABLED = os.environ.get("Q4_PREFIX_CACHE", "1") == "1"
PREFIX_MAX_GDN_CKPTS = int(os.environ.get("Q4_PREFIX_MAX_GDN_CKPTS", "64"))
PREFIX_MAX_PAGES_RAW = int(os.environ.get("Q4_PREFIX_MAX_PAGES", "0"))
PREFIX_CKPT_STRIDE = int(os.environ.get("Q4_PREFIX_CKPT_STRIDE", "0"))


def log(*a) -> None:
    print("[q4-serve]", *a, flush=True)


def render_content(c) -> str:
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


def _render_tools(tools: list) -> str:
    lines = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    ]
    for tool in tools:
        if not isinstance(tool, dict):
            lines.append(json.dumps(tool, ensure_ascii=False))
        elif tool.get("type") == "function" and "function" in tool:
            lines.append(json.dumps(tool, ensure_ascii=False))
        elif "function" in tool:
            lines.append(json.dumps({"type": "function", "function": tool["function"]}, ensure_ascii=False))
        else:
            lines.append(json.dumps({"type": "function", "function": tool}, ensure_ascii=False))
    lines.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def _render_tool_calls(tool_calls: list) -> str:
    parts = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", ""))
        args = fn.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                pass
        chunks = [f"<tool_call>\n<function={name}>\n"]
        if isinstance(args, dict):
            for k, v in args.items():
                v_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                chunks.append(f"<parameter={k}>\n{v_s}\n</parameter>\n")
        chunks.append("</function>\n</tool_call>")
        parts.append("".join(chunks))
    return "".join(parts)


def format_chat_prompt_with_sys(
    messages,
    enable_thinking: bool = False,
    tools=None,
    reasoning_effort=None,
    preserve_thinking: bool = True,
) -> tuple[str, str]:
    """Render chat messages into prompt text and also return the leading system/tools prefix."""
    re_s = str(reasoning_effort).strip().lower() if reasoning_effort is not None else None
    if re_s in ("xhigh", "high", "low", "off"):
        effort = re_s if enable_thinking or re_s == "off" else "off"
    else:
        effort = "high" if enable_thinking else "off"

    out = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        out.append(f"\n\n{_render_tools(tools)}")
    out.append("<|im_end|>\n")
    sys_end_idx = len(out)
    saw_non_sys = False

    last_user = -1
    if not preserve_thinking:
        for i, msg in enumerate(messages):
            if str(msg.get("role", "")).strip() == "user":
                last_user = i

    for i, msg in enumerate(messages):
        raw_role = str(msg.get("role", "user")).strip()
        role = "system" if raw_role == "developer" else raw_role
        content = render_content(msg.get("content", ""))
        if role in ("system", "user"):
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            if role == "system" and not saw_non_sys:
                sys_end_idx = len(out)
            else:
                saw_non_sys = True
        elif role == "assistant":
            saw_non_sys = True
            reasoning = ""
            if preserve_thinking or i >= last_user:
                r_raw = msg.get("reasoning_content") if "reasoning_content" in msg else msg.get("reasoning", "")
                reasoning = render_content(r_raw).strip()
            out.append("<|im_start|>assistant\n<think>")
            if effort == "off" and not reasoning:
                out.append("</think>")
            else:
                out.append(f"{reasoning}</think>")
            out.append(content.strip())
            if msg.get("tool_calls"):
                out.append(_render_tool_calls(msg["tool_calls"]))
            out.append("<|im_end|>\n")
        elif role == "tool":
            saw_non_sys = True
            out.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
        else:
            saw_non_sys = True
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    out.append("<|im_start|>assistant\n<think>")
    if effort == "off":
        out.append("</think>")
    return "".join(out), "".join(out[:sys_end_idx])


def format_chat_prompt(
    messages,
    enable_thinking: bool = False,
    tools=None,
    reasoning_effort=None,
    preserve_thinking: bool = True,
) -> str:
    prompt_str, _ = format_chat_prompt_with_sys(
        messages,
        enable_thinking=enable_thinking,
        tools=tools,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    return prompt_str


def _decode_gen_tokens(tok, gen_ids: list[int]) -> str:
    """Decode generated tokens keeping <think>/<tool_call> tags while stripping turn boundaries."""
    text = tok.decode(gen_ids, skip_special_tokens=False)
    for boundary in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        text = text.replace(boundary, "")
    return text


def target_dist_from_topk(
    vals_row: np.ndarray,
    ids_row: np.ndarray,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 40,
    repetition_penalty: float = 1.0,
    seen_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute filtered, normalized target probabilities over on-card Top-K candidates."""
    logits = vals_row.astype(np.float64, copy=True)
    if repetition_penalty and repetition_penalty != 1.0 and seen_ids:
        rp = float(repetition_penalty)
        for idx_i, tid in enumerate(ids_row.tolist()):
            if tid in seen_ids:
                logits[idx_i] = (logits[idx_i] / rp) if logits[idx_i] > 0.0 else (logits[idx_i] * rp)

    order = np.argsort(-logits, kind="mergesort")
    logits = logits[order]
    ids_s = ids_row[order]

    if top_k is not None and int(top_k) > 0:
        k_eff = min(int(top_k), int(logits.shape[0]))
        logits = logits[:k_eff]
        ids_s = ids_s[:k_eff]

    t_eff = max(float(temperature), 1e-4)
    scaled = logits / t_eff
    scaled -= np.max(scaled)
    exp_l = np.exp(scaled)
    s_exp = float(exp_l.sum())
    probs = (exp_l / s_exp) if s_exp > 0.0 else np.eye(1, logits.shape[0], dtype=np.float64)[0]

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        cdf = np.cumsum(probs)
        n_keep = int(np.sum(cdf <= float(top_p)))
        if n_keep < probs.shape[0]:
            n_keep = max(1, n_keep + 1)
        probs = probs[:n_keep]
        ids_s = ids_s[:n_keep]
        probs = probs / float(probs.sum())

    return ids_s, probs


def _choice_from_dist(ids_arr: np.ndarray, probs_arr: np.ndarray, rng: np.random.Generator) -> int:
    total = float(probs_arr.sum())
    if total <= 0.0 or ids_arr.shape[0] <= 1:
        return int(ids_arr[0])
    cdf = np.cumsum(probs_arr)
    idx = int(np.searchsorted(cdf, float(rng.random()) * total, side="right"))
    return int(ids_arr[min(idx, int(ids_arr.shape[0]) - 1)])


def speculative_verify_sample(
    prop,
    vals_all: np.ndarray,
    ids_all: np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    seen_ids: set[int] | None,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """Exact speculative rejection sampling over a DFlash2 draft block."""
    accepted: list[int] = []
    for j, d_tok in enumerate(prop):
        d_id = int(d_tok)
        ids_j, probs_j = target_dist_from_topk(
            vals_all[j], ids_all[j], temperature, top_p, top_k, repetition_penalty, seen_ids,
        )
        matches = np.nonzero(ids_j == d_id)[0]
        p_d = float(probs_j[matches[0]]) if matches.size > 0 else 0.0
        if p_d > 0.0 and (p_d >= 1.0 or float(rng.random()) < p_d):
            accepted.append(d_id)
            if seen_ids is not None:
                seen_ids.add(d_id)
            continue
        if matches.size > 0:
            probs_rem = probs_j.copy()
            probs_rem[matches[0]] = 0.0
        else:
            probs_rem = probs_j
        t_new = int(ids_j[0]) if float(probs_rem.sum()) <= 1e-12 else _choice_from_dist(ids_j, probs_rem, rng)
        accepted.append(t_new)
        if seen_ids is not None:
            seen_ids.add(t_new)
        return accepted, j + 1

    ids_b, probs_b = target_dist_from_topk(
        vals_all[len(prop)], ids_all[len(prop)], temperature, top_p, top_k, repetition_penalty, seen_ids,
    )
    t_bonus = _choice_from_dist(ids_b, probs_b, rng)
    accepted.append(t_bonus)
    if seen_ids is not None:
        seen_ids.add(t_bonus)
    return accepted, len(prop) + 1


class Qwen4Engine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._job_q: queue.Queue = queue.Queue()
        self.ready = False
        self.max_ctx = 0
        self.dram_gb = 0.0
        self.dram_total_gb = 0.0
        self.headroom_gb = DRAM_HEADROOM_GB
        self.load_s = 0.0
        self._trace_depth_cap = 0
        self.pf = None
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
        cards_str = os.environ.get("TT_VISIBLE_DEVICES", "0,3")
        log(f"Loading Qwen4-35B-A3B ND={ND} quant={QUANT_MODE} on Cards {cards_str} (MAX_CTX={SERVE_MAX_CTX_RAW}, headroom={DRAM_HEADROOM_GB} GB)...")
        self.mc = ft.MeshCtx(trace_mb=int(os.environ.get("TRACE_MB", "96")))
        self.m = ft.TPModel(self.mc, sessions=1, max_ctx=0, kv_fmt="bf16", chunk=CHUNK, counts=None)
        self.dec1 = TPDecoder(self.m)
        self.ver = DF2Verify(self.m, self.dec1.lmh_ink, R=8, gdn_hifi2=True)
        self.drafter = FastDFlash2Runner(
            self.mc.mesh, self.dec1.lmh_ink, vocab_real=C_.VOCAB,
            ckpt_path=os.environ.get("DF2_CKPT", "/models/df2/model.safetensors"), maxc=DF2_MAXC, mc=self.mc,
        )

        req_ctx = "auto" if SERVE_MAX_CTX_RAW in ("", "auto", "0") else int(SERVE_MAX_CTX_RAW)
        kv_info = self.m.alloc_long_kv(
            max_ctx=req_ctx,
            chunk=CHUNK,
            headroom_gb=DRAM_HEADROOM_GB,
            max_cap=MAX_CTX_CAP,
            steps_to_refresh=[self.dec1.st] + list(self.ver.st_long),
        )
        self.max_ctx = int(kv_info["max_ctx"])
        self.dram_total_gb = round(kv_info["total_gb"], 2)
        self.headroom_gb = round(kv_info["headroom_gb"], 2)
        self._pt_cap = max(1, self.max_ctx // KV_PAGE_TOKENS)
        self._phys_pages = (
            min(self._pt_cap, PREFIX_MAX_PAGES_RAW) if PREFIX_MAX_PAGES_RAW > 0 else self._pt_cap
        )
        self.prefix_cache_enabled = PREFIX_CACHE_ENABLED
        self.ptree = (
            PagedPrefixTree(self._phys_pages, max_gdn_ckpts=PREFIX_MAX_GDN_CKPTS)
            if self.prefix_cache_enabled
            else None
        )
        self._install_page_table(list(range(self._pt_cap)))
        log(
            f"Allocated paged KV MAX_CTX={self.max_ctx} ({self._phys_pages}x{KV_PAGE_TOKENS}t pages, "
            f"prefix_cache={'on' if self.prefix_cache_enabled else 'off'}) | "
            f"free_before={kv_info['free_before_gb']:.2f} GB | kv_alloc={kv_info['kv_alloc_gb']:.2f} GB "
            f"| headroom={self.headroom_gb:.2f} GB ({kv_info['dram_after_gb']:.2f}/{self.dram_total_gb:.2f} GB/card)"
        )

        log("Running startup kernel warmup & trace capture...")
        self.m.reset(0)
        if ND > 1:
            for c_b in (32,) + PREFILL_BUCKETS:
                _z_ar = ttnn.zeros([1, 1, c_b, C_.H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                _out_ar = self.mc.allreduce(_z_ar)
                ttnn.deallocate(_z_ar)
                ttnn.deallocate(_out_ar)
            if os.environ.get("PFL_RS_BF8", "0") == "1":
                for c_b in (32, 4096, 6144, 8192):
                    _z_bf8 = ttnn.zeros([1, 1, c_b, C_.H], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                    _out_bf8 = self.mc.allreduce(_z_bf8)
                    ttnn.deallocate(_z_bf8)
                    ttnn.deallocate(_out_bf8)
            if ND == 2 and os.environ.get("PFL_SP_HC", "0") == "1":
                for c_b in (4096, 6144, 8192):
                    for _dt in (ttnn.bfloat16, ttnn.bfloat8_b):
                        _z_rs = ttnn.zeros([1, 1, c_b, C_.H], dtype=_dt, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                        _out_rs = self.mc.reduce_scatter_seq(_z_rs)
                        ttnn.deallocate(_z_rs)
                        ttnn.deallocate(_out_rs)
                        _z_ag = ttnn.zeros([1, 1, c_b // ND, C_.H], dtype=_dt, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                        _out_ag = self.mc.allgather_seq(_z_ag)
                        ttnn.deallocate(_z_ag)
                        ttnn.deallocate(_out_ag)
                    _z_sh = ttnn.zeros([1, C_.HC, c_b, C_.H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                    _out_sh = self.mc.shard_h_seq(_z_sh)
                    ttnn.deallocate(_z_sh)
                    ttnn.deallocate(_out_sh)
                for _shp in ([1, 1, 32, C_.H], [1, C_.HC, 32, C_.H]):
                    _z_t = ttnn.zeros(_shp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
                    _out_t = self.mc.allgather_seq(_z_t)
                    ttnn.deallocate(_z_t)
                    ttnn.deallocate(_out_t)
            ttnn.synchronize_device(self.mc.mesh)

        _t_pw = time.perf_counter()
        log("Running pre-trace Phase-4 prefill warmup across buckets...")
        _pf = self._get_pf()
        for c_b in PREFILL_BUCKETS:
            self.m.reset(0)
            _pf.prefill(0, 0, [100] * c_b, c_b)
        # Immediately run one sparse QSA chunk after C=CHUNK (no reset) so sparse scratch/caches pre-allocate before traces.
        _pf.prefill(0, CHUNK, [100] * CHUNK, CHUNK)
        # Warm start=CHUNK sparse path across all remaining buckets so resumed suffix chunks never lazy-alloc after traces.
        for c_b in PREFILL_BUCKETS:
            if c_b != CHUNK:
                self.m.reset(0)
                _pf.prefill(0, CHUNK, [100] * c_b, c_b)
        # Warm partial-chunk paths (is_partial=True, sp_l0=False) on SP buckets so _ple_cq1_bufs/GDN partial helpers pre-allocate before traces.
        for c_b in (4096, 6144, 8192):
            if c_b in PREFILL_BUCKETS:
                self.m.reset(0)
                _pf.arm_tail_taps(min(c_b - 64, SEED_TAIL_N))
                _pf.prefill(0, 0, [100] * c_b, c_b - 64)
                _pf.take_prefill_taps()
        if 4096 in PREFILL_BUCKETS:
            self.m.reset(0)
            _pf.arm_tail_taps(min(4096 - 64, SEED_TAIL_N))
            _pf.prefill(0, CHUNK, [100] * 4096, 4096 - 64)
            _pf.take_prefill_taps()
        self.m.reset(0)
        ttnn.synchronize_device(self.mc.mesh)
        log(
            f"Prefill prewarm done in {time.perf_counter() - _t_pw:.1f}s "
            f"| DRAM={self.m._dram():.2f}/{self.dram_total_gb:.2f} GiB/card"
        )

        self.ver.sync_after_prefill(0)
        self.ver.capture_commit_traces_once(warm_eager=True)
        self.drafter.load_prompt_taps(torch.zeros(1, 1, 1, 5 * C_.H, dtype=torch.bfloat16), 1)
        self.drafter.warmup_and_capture(tap_bufs=self.ver.tap_bufs)
        self.drafter.reset_ctx()
        self._ensure_df2_trace(depth_cap=4096)
        self.m.reset(0)
        self.ver.sync_after_prefill(0)
        ttnn.synchronize_device(self.mc.mesh)

        log(f"Running startup self-test (DFlash2 greedy + speculative Top-{ND * max(1, self.ver._ver_topk)} sampling)...")
        _st_ids = self.tok.encode(format_chat_prompt([{"role": "user", "content": "Say hello in 3 words."}], False)).ids
        _t_df2 = "".join(d for d, _, _ in self._generate_stream_main(_st_ids, max_tokens=12, temperature=0.0))
        _t_smp = "".join(d for d, _, _ in self._generate_stream_main(_st_ids, max_tokens=12, temperature=0.8))
        log(f"Self-test OK | df2_greedy={_t_df2!r} | df2_sample={_t_smp!r}")

        self._ensure_df2_trace(depth_cap=4096)
        self.m.reset(0)
        self.ver.sync_after_prefill(0)
        ttnn.synchronize_device(self.mc.mesh)
        if self.prefix_cache_enabled:
            self.ptree = PagedPrefixTree(self._phys_pages, max_gdn_ckpts=PREFIX_MAX_GDN_CKPTS)
        self._install_page_table(list(range(self._pt_cap)))

        self.dram_gb = round(self.m._dram(), 2)
        self.load_s = round(time.perf_counter() - t0, 1)
        self.ready = True
        log(f"READY in {self.load_s}s | ND={ND} quant={QUANT_MODE} | DRAM={self.dram_gb}/{self.dram_total_gb} GiB/card | MAX_CTX={self.max_ctx} | Listening on {HOST}:{PORT}")

    def submit_generate(self, **kwargs):
        """Thread-safe bridge: enqueue request for main-thread TT-Metal execution and stream results back."""
        out_q: queue.Queue = queue.Queue()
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

    def run_worker_loop(self) -> None:
        """Main-thread GPU worker loop (keeps 100% of TT-Metal calls on the MeshDevice owner thread)."""
        while True:
            job = self._job_q.get()
            if job is None:
                break
            kwargs, out_q, cancel_ev = job
            if cancel_ev.is_set():
                out_q.put(("done", None))
                continue
            try:
                for item in self._generate_stream_main(cancel_ev=cancel_ev, **kwargs):
                    out_q.put(("item", item))
                    if cancel_ev.is_set():
                        break
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                out_q.put(("err", e))
            finally:
                out_q.put(("done", None))

    def _get_pf(self) -> TPPrefillB:
        if self.pf is None:
            for pool in self.m.pools:
                if pool is not None and not hasattr(pool, "gu"):
                    pool.gu = SimpleNamespace(K=2048, N=1024)
                    pool.dn = SimpleNamespace(K=512, N=2048)
            pf = TPPrefillB(self.m)
            if hasattr(pf, "dm") and hasattr(pf.dm, "_native_w"):
                for L, pool in enumerate(self.m.pools):
                    if pool is not None and hasattr(pool, "native_w"):
                        pf.dm._native_w[L] = pool.native_w
            self.pf = pf
        return self.pf

    def _install_page_table(self, logical_to_phys) -> None:
        fl_long_bf8_hooks.set_model_page_table(self.m, logical_to_phys)

    def _zero_idx_ring(self) -> None:
        for lay in getattr(self.m, "layers", ()):
            if lay.get("type") == "full_attention":
                lb = getattr(lay["mix"], "_long_bf8", None)
                if lb is not None and lb.idx_store is not None and hasattr(lb.idx_store, "zero_ring"):
                    lb.idx_store.zero_ring()

    def _prefill_chunks(self, ids_prefix: list[int], cancel_ev=None):
        self.ver.release_step_traces()
        self.m.reset(0)
        pf = self._get_pf()
        n_tot = len(ids_prefix)
        for st in range(0, n_tot, CHUNK):
            if cancel_ev is not None and cancel_ev.is_set():
                pf.release_prefill_taps()
                return None, 0
            ch = [int(x) for x in ids_prefix[st:st + CHUNK]]
            take = len(ch)
            c_rows = next((b for b in PREFILL_BUCKETS if b >= take), CHUNK)
            is_last = (st + CHUNK >= n_tot)
            if is_last:
                pf.arm_tail_taps(min(n_tot, SEED_TAIL_N))
            if c_rows > take:
                ch = ch + [ch[-1]] * (c_rows - take)
            pf.prefill(0, st, ch, take)
        ttnn.synchronize_device(self.mc.mesh)
        pf_taps, pf_taps_n, _ = pf.take_prefill_taps()
        return pf_taps, pf_taps_n

    def _prefill_suffix(
        self,
        ids_all: list[int],
        start_tok: int,
        end_pf: int,
        ckpt_pages: set[int],
        lease,
        cancel_ev=None,
    ):
        """Prefill `[start_tok .. end_pf)`, saving GDN+PLE checkpoints at `ckpt_pages` boundaries."""
        self.ver.release_step_traces()
        if start_tok == 0:
            self.m.reset(0)
        pf = self._get_pf()
        stops = sorted({p * KV_PAGE_TOKENS for p in ckpt_pages if start_tok < p * KV_PAGE_TOKENS < end_pf} | {end_pf})
        cur_pos = start_tok
        for stop_pos in stops:
            while cur_pos < stop_pos:
                if cancel_ev is not None and cancel_ev.is_set():
                    pf.release_prefill_taps()
                    return None, 0
                rem_seg = stop_pos - cur_pos
                if rem_seg >= CHUNK:
                    take = CHUNK
                    c_rows = CHUNK
                elif stop_pos < end_pf:
                    take = max((b for b in PREFILL_BUCKETS if b <= rem_seg), default=rem_seg)
                    c_rows = next((b for b in PREFILL_BUCKETS if b >= take), CHUNK)
                else:
                    take = rem_seg
                    c_rows = next((b for b in PREFILL_BUCKETS if b >= take), CHUNK)
                is_very_last = (cur_pos + take >= end_pf)
                ch = [int(x) for x in ids_all[cur_pos:cur_pos + take]]
                if is_very_last:
                    pf.arm_tail_taps(min(end_pf, SEED_TAIL_N))
                if c_rows > len(ch):
                    ch = ch + [ch[-1]] * (c_rows - len(ch))
                pf.prefill(0, cur_pos, ch, take)
                cur_pos += take

            if stop_pos % KV_PAGE_TOKENS == 0:
                up_pages = stop_pos // KV_PAGE_TOKENS
                if up_pages in ckpt_pages:
                    ttnn.synchronize_device(self.mc.mesh)
                    self.ptree.commit_full_pages(
                        lease,
                        ids_all,
                        up_to_pages=up_pages,
                        ckpt_pages={up_pages},
                        save_ckpt_fn=lambda _k, _p: extract_gdn_ple_state(self.m, session=0),
                    )
                    self._install_page_table(lease.logical_to_phys)

        ttnn.synchronize_device(self.mc.mesh)
        pf_taps, pf_taps_n, _ = pf.take_prefill_taps()
        full_pf_pages = end_pf // KV_PAGE_TOKENS
        if full_pf_pages > lease.committed_pages:
            self.ptree.commit_full_pages(lease, ids_all, up_to_pages=full_pf_pages)
            self._install_page_table(lease.logical_to_phys)
        return pf_taps, pf_taps_n

    def _ensure_df2_trace(self, depth_cap: int = 4096) -> bool:
        has_trace = (self.ver._tid_all is not None) or (self.ver._tid0 is not None)
        need_recap = (
            (not has_trace)
            or (depth_cap > self._trace_depth_cap)
            or (depth_cap <= 8192 and self._trace_depth_cap > 32768)
        )
        if need_recap:
            self.ver.set_long_depth_and_recapture(depth_cap, sample_tok=100)
            self._trace_depth_cap = depth_cap
            return True
        return False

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
        sys_boundary_pages: int = 0,
    ):
        """Generator yielding (delta_text, finish_reason, stats_dict_or_None)."""
        if stop is None:
            stop_list = []
        elif isinstance(stop, str):
            stop_list = [stop] if stop else []
        else:
            stop_list = [str(s) for s in stop if s]

        max_ctx_lim = self._phys_pages * KV_PAGE_TOKENS if self.ptree is not None else self.max_ctx
        max_tokens = max(1, min(int(max_tokens), max_ctx_lim - len(prompt_ids) - 16))
        if len(prompt_ids) == 0:
            prompt_ids = [self.tok.token_to_id("<|im_start|>") or 1]
        if len(prompt_ids) >= max_ctx_lim - 32:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds server MAX_CTX {max_ctx_lim}")

        use_greedy_df2 = (float(temperature) <= 0.05) and (float(repetition_penalty) == 1.0)
        mode_name = "dflash2_greedy" if use_greedy_df2 else f"dflash2_sample_topk{ND * max(1, self.ver._ver_topk)}"
        rng = None
        if not use_greedy_df2:
            rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()

        needed_depth = min(max_ctx_lim - 256, max(len(prompt_ids) + max_tokens + 64, 4096))

        with self.lock:
            self.req_count += 1
            req_id = self.req_count
            p_len = len(prompt_ids)
            log(f"req#{req_id} START mode={mode_name} P={p_len} max_tok={max_tokens}")
            t_req0 = time.perf_counter()

            gen_ids = []
            prev_text = ""
            finish_reason = None
            al_sum = 0
            df2_steps = 0
            hit_tok = 0
            evict_before = self.ptree.stats()["evictions"] if self.ptree is not None else 0
            shared_before = self.ptree.stats()["shared_stops"] if self.ptree is not None else 0
            lease = None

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
                full_text = _decode_gen_tokens(self.tok, gen_ids)
                for st in stop_list:
                    idx = full_text.find(st)
                    if idx != -1:
                        full_text = full_text[:idx]
                        finish_reason = "stop"
                        break
                if finish_reason is None and full_text.endswith("\ufffd"):
                    safe_text = full_text[:-1]
                else:
                    safe_text = full_text
                delta = safe_text[len(prev_text):] if len(safe_text) >= len(prev_text) else ""
                if delta:
                    prev_text = safe_text
                return delta

            try:
                t_pf0 = time.perf_counter()
                if self.ptree is not None:
                    match = self.ptree.match_prefix(prompt_ids)
                    snap = self.ptree.get_gdn_ckpt(match.ckpt_key) if match.ckpt_hit_pages > 0 else None
                    start_pages = match.ckpt_hit_pages if (match.ckpt_hit_pages > 0 and snap is not None) else 0
                    start_tok = start_pages * KV_PAGE_TOKENS
                    hit_tok = start_tok
                    init_pages = max(1, (p_len + min(max_tokens, 512) + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS)
                    lease = self.ptree.acquire_for_request(prompt_ids, init_pages, match=match)
                    self._install_page_table(lease.logical_to_phys)

                    rem = p_len - start_tok
                    n_full = (p_len - 1) // KV_PAGE_TOKENS
                    use_chunked = (start_tok == 0 and p_len >= PREFILL_CHUNK_THRESH) or (start_tok > 0 and rem >= 256)

                    if use_chunked:
                        if start_tok > 0:
                            restore_gdn_ple_state(self.m, snap, prompt_ids[:start_tok], session=0)
                        ckpt_set: set[int] = set()
                        if sys_boundary_pages and start_pages < sys_boundary_pages <= n_full:
                            ckpt_set.add(int(sys_boundary_pages))
                        if match.kv_hit_pages and start_pages < match.kv_hit_pages <= n_full:
                            ckpt_set.add(int(match.kv_hit_pages))
                        if PREFIX_CKPT_STRIDE > 0:
                            for cp in range(start_pages + PREFIX_CKPT_STRIDE, n_full + 1, PREFIX_CKPT_STRIDE):
                                ckpt_set.add(cp)
                        if n_full > start_pages:
                            ckpt_set.add(n_full)

                        if n_full > start_pages and (p_len - n_full * KV_PAGE_TOKENS) < 256:
                            end_pf = n_full * KV_PAGE_TOKENS
                        else:
                            end_pf = start_tok + ((rem - 1) // 128) * 128

                        pf_taps, pf_taps_n = self._prefill_suffix(
                            prompt_ids, start_tok, end_pf, ckpt_set, lease, cancel_ev=cancel_ev,
                        )
                        if cancel_ev and cancel_ev.is_set():
                            if pf_taps is not None:
                                for t_dev in pf_taps:
                                    ttnn.deallocate(t_dev)
                            log(f"req#{req_id} CANCELLED during prefill after {time.perf_counter() - t_req0:.2f}s")
                            yield "", "stop", {"cancelled": True, "prompt_tokens": p_len, "completion_tokens": 0, "total_tokens": p_len}
                            return
                        tail_ids = prompt_ids[end_pf:]
                        recap = self._ensure_df2_trace(depth_cap=needed_depth)
                        if recap and end_pf > 0 and (end_pf % 64 == 0):
                            self._zero_idx_ring()
                        self.ver.sync_after_prefill(0)
                        sctx = DF2SlidingCtx(self.drafter, keep_w=self.drafter.maxc // 2, track_ring=True)
                        if pf_taps is not None:
                            if pf_taps_n > 0:
                                sctx.seed_from_prefill_dev(pf_taps, pf_taps_n)
                            for t_dev in pf_taps:
                                ttnn.deallocate(t_dev)
                    else:
                        tail_ids = prompt_ids[start_tok:]
                        if start_tok > 0:
                            self.m.pos[0] = start_tok
                            self._ensure_df2_trace(depth_cap=needed_depth)
                            restore_gdn_ple_state(self.m, snap, prompt_ids[:start_tok], session=0)
                        else:
                            self._ensure_df2_trace(depth_cap=needed_depth)
                            self.m.reset(0)
                        self.ver.sync_after_prefill(0)
                        sctx = DF2SlidingCtx(self.drafter, keep_w=self.drafter.maxc // 2, track_ring=True)
                else:
                    if p_len >= PREFILL_CHUNK_THRESH:
                        n_pf = ((p_len - 1) // 128) * 128
                        pf_taps, pf_taps_n = self._prefill_chunks(prompt_ids[:n_pf], cancel_ev=cancel_ev)
                        if cancel_ev and cancel_ev.is_set():
                            if pf_taps is not None:
                                for t_dev in pf_taps:
                                    ttnn.deallocate(t_dev)
                            log(f"req#{req_id} CANCELLED during prefill after {time.perf_counter() - t_req0:.2f}s")
                            yield "", "stop", {"cancelled": True, "prompt_tokens": p_len, "completion_tokens": 0, "total_tokens": p_len}
                            return
                        tail_ids = prompt_ids[n_pf:]
                        self._ensure_df2_trace(depth_cap=needed_depth)
                        self.ver.sync_after_prefill(0)
                        sctx = DF2SlidingCtx(self.drafter, keep_w=self.drafter.maxc // 2, track_ring=True)
                        if pf_taps is not None:
                            if pf_taps_n > 0:
                                sctx.seed_from_prefill_dev(pf_taps, pf_taps_n)
                            for t_dev in pf_taps:
                                ttnn.deallocate(t_dev)
                    else:
                        tail_ids = prompt_ids
                        self._ensure_df2_trace(depth_cap=needed_depth)
                        self.m.reset(0)
                        self.ver.sync_after_prefill(0)
                        sctx = DF2SlidingCtx(self.drafter, keep_w=self.drafter.maxc // 2, track_ring=True)

                cur_anchor = int(tail_ids[-1])
                off = 0
                n_tail = len(tail_ids)
                last_k_real = 1
                while off < n_tail:
                    if lease is not None and (int(self.m.pos[0]) + 16) >= len(lease.logical_to_phys) * KV_PAGE_TOKENS:
                        self.ptree.grow_lease(lease, extra_pages=1)
                        self._install_page_table(lease.logical_to_phys)
                    batch = tail_ids[off:off + 8]
                    k_real = len(batch)
                    last_k_real = k_real
                    batch_pad = batch + [batch[-1]] * (8 - k_real) if k_real < 8 else batch
                    v_ids = self.ver.step(batch_pad, trace=True)
                    self.ver.commit(k_real, trace=True)
                    sctx.append(self.ver.tap_bufs, k_real, trace=True, update_rope=True)
                    cur_anchor = int(v_ids[k_real - 1])
                    off += k_real
                ttnn.synchronize_device(self.mc.mesh)
                prefill_s = time.perf_counter() - t_pf0

                t_dec0 = time.perf_counter()
                seen = None
                if not use_greedy_df2:
                    seen = set(int(x) for x in prompt_ids[-256:])
                    if self.ver._last_topk is not None:
                        vals_all, ids_all = self.ver._last_topk
                        ids_0, probs_0 = target_dist_from_topk(
                            vals_all[last_k_real - 1], ids_all[last_k_real - 1],
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            repetition_penalty=repetition_penalty, seen_ids=seen,
                        )
                        cur_anchor = _choice_from_dist(ids_0, probs_0, rng)
                    seen.add(cur_anchor)

                delta0 = emit_tokens([cur_anchor])
                if delta0:
                    yield delta0, None, None

                while finish_reason is None and not (cancel_ev and cancel_ev.is_set()):
                    if lease is not None and (int(self.m.pos[0]) + 16) >= len(lease.logical_to_phys) * KV_PAGE_TOKENS:
                        try:
                            self.ptree.grow_lease(lease, extra_pages=1)
                            self._install_page_table(lease.logical_to_phys)
                        except RuntimeError:
                            finish_reason = "length"
                            break
                    prop = sctx.draft(cur_anchor, self.m.embed, trace=True)
                    v_ids = self.ver.step([cur_anchor] + prop, trace=True)
                    if use_greedy_df2 or self.ver._last_topk is None:
                        keep = 1
                        for k_i in range(len(prop)):
                            if v_ids[k_i] == prop[k_i]:
                                keep += 1
                            else:
                                break
                        accepted = [int(v_ids[k_i]) for k_i in range(keep)]
                    else:
                        vals_all, ids_all = self.ver._last_topk
                        accepted, keep = speculative_verify_sample(
                            prop, vals_all, ids_all,
                            temperature=temperature, top_p=top_p, top_k=top_k,
                            repetition_penalty=repetition_penalty, seen_ids=seen, rng=rng,
                        )
                    self.ver.commit(keep, trace=True)
                    sctx.append(self.ver.tap_bufs, keep, trace=True, update_rope=False)
                    cur_anchor = accepted[-1]
                    al_sum += keep
                    df2_steps += 1
                    delta = emit_tokens(accepted)
                    if delta:
                        yield delta, None, None

                ttnn.synchronize_device(self.mc.mesh)
                decode_s = max(1e-6, time.perf_counter() - t_dec0)

                full_text = _decode_gen_tokens(self.tok, gen_ids)
                for st in stop_list:
                    idx = full_text.find(st)
                    if idx != -1:
                        full_text = full_text[:idx]
                        break
                rem_delta = full_text[len(prev_text):] if len(full_text) > len(prev_text) else ""
                n_comp = len(gen_ids)
                new_tok = p_len - hit_tok
                pt_stats = self.ptree.stats() if self.ptree is not None else {}
                stats = dict(
                    mode=mode_name,
                    quant=QUANT_MODE,
                    nd=ND,
                    prompt_tokens=p_len,
                    cached_tokens=hit_tok,
                    new_prompt_tokens=new_tok,
                    completion_tokens=n_comp,
                    total_tokens=p_len + n_comp,
                    prefill_s=round(prefill_s, 3),
                    prefill_tok_s=round(p_len / max(1e-6, prefill_s), 1),
                    decode_s=round(decode_s, 3),
                    decode_tok_s=round(n_comp / max(1e-6, decode_s), 2),
                    mean_al=round(al_sum / df2_steps, 2) if df2_steps > 0 else 1.0,
                    total_s=round(time.perf_counter() - t_req0, 3),
                )
                kv_log = ""
                if self.ptree is not None:
                    ev_delta = pt_stats["evictions"] - evict_before
                    sh_delta = pt_stats["shared_stops"] - shared_before
                    kv_log = (
                        f" hit_tok={hit_tok} new_tok={new_tok}"
                        f" kv={pt_stats['tree_pages']}/{pt_stats['total_pages']}"
                        f" shared={sh_delta} evict={ev_delta}"
                    )
                log(
                    f"req#{req_id} mode={mode_name} quant={QUANT_MODE} P={p_len} C={n_comp}"
                    f"{kv_log} pf={stats['prefill_s']:.2f}s dec={stats['decode_tok_s']:.1f} tok/s"
                    f" AL={stats['mean_al']} fin={finish_reason}"
                )
                yield rem_delta, (finish_reason or "stop"), stats
            finally:
                if lease is not None and self.ptree is not None:
                    self.ptree.release_lease(lease)


ENGINE = None


class OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:
        pass

    def _send_json(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            self._send_json(200, {
                "status": "ok" if (ENGINE and ENGINE.ready) else "loading",
                "ready": bool(ENGINE and ENGINE.ready),
                "engine": "q4_megakernel",
                "quant": QUANT_MODE,
                "nd": ND,
                "model": MODEL_ID,
                "cards": os.environ.get("TT_VISIBLE_DEVICES", "0,3"),
                "max_ctx": ENGINE.max_ctx if ENGINE else 0,
                "dram_gb_per_card": ENGINE.dram_gb if ENGINE else 0.0,
                "dram_total_gb": ENGINE.dram_total_gb if ENGINE else 0.0,
                "dram_headroom_gb": ENGINE.headroom_gb if ENGINE else DRAM_HEADROOM_GB,
                "load_s": ENGINE.load_s if ENGINE else 0.0,
                "prefix_cache": ENGINE.ptree.stats() if (ENGINE and ENGINE.ptree is not None) else None,
            })
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": f"local-blackhole-tp{ND}",
                    "max_model_len": ENGINE.max_ctx if ENGINE else 0,
                }],
            })
            return
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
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
        except Exception as e:  # noqa: BLE001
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

        ctk = req.get("chat_template_kwargs") or {}
        eb = req.get("extra_body") or {}
        if isinstance(eb, dict) and isinstance(eb.get("chat_template_kwargs"), dict):
            ctk = {**eb["chat_template_kwargs"], **ctk}
        enable_thinking = bool(req.get("enable_thinking", ctk.get("enable_thinking", False)))
        reasoning_effort = req.get("reasoning_effort", ctk.get("reasoning_effort"))
        preserve_thinking = bool(ctk.get("preserve_thinking", True))
        tools = None if req.get("tool_choice") == "none" else req.get("tools")

        if is_chat:
            messages = req.get("messages")
            if not isinstance(messages, list) or len(messages) == 0:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
                return
            prompt_str, sys_str = format_chat_prompt_with_sys(
                messages,
                enable_thinking=enable_thinking,
                tools=tools,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
            sys_boundary_pages = len(ENGINE.tok.encode(sys_str).ids) // KV_PAGE_TOKENS
        else:
            prompt_val = req.get("prompt", "")
            prompt_str = prompt_val[0] if isinstance(prompt_val, list) else str(prompt_val)
            sys_boundary_pages = 0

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
                    sys_boundary_pages=sys_boundary_pages,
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
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

        def sse_send(obj) -> None:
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
                sys_boundary_pages=sys_boundary_pages,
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
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                sse_send({"error": {"message": str(e), "type": "server_error"}})
            except Exception:  # noqa: BLE001
                pass


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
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
