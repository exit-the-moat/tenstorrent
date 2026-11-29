# SPDX-License-Identifier: Apache-2.0
# ep5 (tp3): load-time TP padding for Qwen 3.x on any mesh size N. QWEN36_TP_PAD=auto (default) | 0 (off).
# The padding itself is tp_pad.py (vendored copy of models/tt_dit/utils/tp_pad.py, the shared library; keep in sync):
# qwen38_pad_config(N) picks the padded sizes (None when N divides everything), pad_qwen38_state pads the raw HF state
# dict (zeros / duplicated heads, exact; works on meta tensors for the lazy load).
import os

from models.demos.blackhole.qwen36.tt import tp_pad as _P


def plan(hf_config, n):
    if n <= 1 or os.environ.get("QWEN36_TP_PAD", "auto") == "0":
        return None
    tc = hf_config.get_text_config()
    if getattr(tc, "tp_pad_applied", False):  # an offline-padded checkpoint (tp3pad.py)
        return None
    cfg = _P.qwen38_pad_config(
        n, hidden=tc.hidden_size, intermediate=tc.intermediate_size, n_q=tc.num_attention_heads,
        n_kv=tc.num_key_value_heads, head_dim=tc.head_dim, gdn_k=tc.linear_num_key_heads,
        gdn_v=tc.linear_num_value_heads, gdn_dk=tc.linear_key_head_dim, gdn_dv=tc.linear_value_head_dim,
        vocab=tc.vocab_size, align=int(os.environ.get("QWEN36_TP_PAD_ALIGN", "8")))
    if cfg is not None:
        from loguru import logger

        logger.info(f"ep5 QWEN36_TP_PAD: TP={n} pads hidden {cfg['hidden']} mlp {cfg['intermediate']} vocab "
                    f"{cfg['vocab']} q/kv {cfg['n_q']}/{cfg['n_kv']} gdn k/v {cfg['gdn_k']}/{cfg['gdn_v']}")
    return cfg


def config_update(cfg):
    return _P.qwen38_text_config_update(cfg)


def pad(raw, cfg):
    return _P.pad_qwen38_state(raw, cfg)
