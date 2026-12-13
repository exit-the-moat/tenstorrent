# SPDX-License-Identifier: Apache-2.0
"""Unified opt-in/auto presets for Qwen4-35B-A3B on Tenstorrent Blackhole (p150a).

Controlled by Q4_PRESET (default: "auto"):
  - "off" / "0": disable all preset defaults (1-flag revert to stock baseline).
  - "auto" (default): selects "2card" if ND == 2 (FLASH_ND=2 or FLASH_MESH product == 2), else "1card".
  - "1card": certified 1-card co-resident zero-reload stack (BsPool shared across plain decode 115.3 tok/s,
             DFlash2 241.5/363.5 tok/s, and 8k prefill 12,945+ tok/s).
  - "1card_prefill_fast": optional 1-card heroic prefill preset (14,716 tok/s, native bf4_bf4, DROP_BS=1).
  - "2card": certified 2-card 4-eth-link (Cards 0+3) stack (25,136 med / 25,156 min tok/s, DROP_BS=0).

All values are applied via os.environ.setdefault(...) so explicit CLI/env overrides ALWAYS win.
"""
import os

_APPLIED = [None]


def _detect_nd():
    nd_s = os.environ.get("FLASH_ND")
    if nd_s is not None and nd_s != "":
        try:
            return int(nd_s)
        except ValueError:
            pass
    mesh_s = os.environ.get("FLASH_MESH")
    if mesh_s:
        try:
            p = 1
            for tok in mesh_s.split(","):
                p *= int(tok.strip())
            if p >= 1:
                return p
        except ValueError:
            pass
    return 1


# Certified 1-card co-resident zero-reload defaults (dec-merge f73fdb6 + df2-merge b75a26c + p4-merge-v2 28888a1)
_PRESET_1CARD = {
    "FLASH_ND": "1",
    "FLASH_MESH": "1,1",
    "FLASH_EXPERTS": "bsfp4",
    "Q4_COMBFUSE": "1",
    "Q4_GDNFAST": "1",
    "FLASH_GDN_CS": "2",
    "SPEC_THINK_IDS": "248068,248069",
    # Plain decode v3 (115.26 tok/s, GSM-60 60/60)
    "Q4_DENSE_SDPA": "1",
    "Q4_STK_ROPEHF": "1",
    "Q4_ATT_OUT": "1",
    "Q4_ATRW": "1",
    "Q4_DENSE_NOIDX": "1",
    "Q4_PLE_OVL": "1",
    "Q4_QSA_FUSE": "1",
    "Q4_LMH_AMAX": "1",
    "Q4_HCFUSE2": "1",
    "Q4_HCFUSE2_INJ": "1",
    "Q4_HCFUSE2_L1": "1",
    "Q4_RT8SM": "1",
    "Q4_SH9": "1",
    "Q4_RT9_FUSE": "1",
    "Q4_HC2_SHARD_MO": "1",
    "Q4_PLE_FUSE": "1",
    "Q4_MOESKEL": "1",
    "Q4_MOETAIL": "1",
    "Q4_SKIP_ZERO_RY": "1",
    "Q4_GDNQ_OPT": "1",
    "Q4_GDN_OUT_L1": "1",
    "Q4_GDN_L1_MO": "1",
    "Q4_GQB": "1",
    "Q4_GQB_FAST": "1",
    "Q4_QSA_BSFP4": "1",
    "Q4_QSA_KVWRITE": "1",
    "Q4_WODRAM": "1",
    # DFlash2 certified fast stack (241.5 agg / 363.45 peak, GSM-60 59/60; dormant unless DF2SpecEngine is built)
    "Q4_DF2_FAST": "1",
    "Q4_DF2_MOE": "1",
    "Q4_DF2_MOE_FS": "1",
    "Q4_DF2_MOE_OPT": "1",
    "Q4_RT9_M8": "1",
    "Q4_HCFUSE2_M8": "1",
    "Q4_DF2_SDPA": "1",
    "Q4_DF2_HPROJ_CARD": "1",
    "Q4_DF2_WALK_NOBLAS": "1",
    "Q4_DF2_DEV_PLE": "1",
    "Q4_DF2_DEV_PREP": "1",
    "Q4_DF2_VER_PREP": "1",
    "Q4_DF2_PLE_FAST": "1",
    "Q4_DF2_FUSED_ATTN": "1",
    "Q4_DF2_LMH_FAST": "1",
    "Q4_DF2_SHARD_HANDOFF": "1",
    "Q4_GDN5C_HIFI2": "1",
    "Q4_GDN6C": "1",
    "DF2_DRAFT_HEAD": "bf4",
    "DF2_DRAFT_TRACE": "1",
    "Q4_HCFUSE2_M8_OPT": "0",
    "Q4_DF2_GQB_M8": "0",
    "Q4_GDN_OUT_1D": "0",
    # 1-card 8k prefill Gate B2 co-resident zero-reload (12,945+ tok/s, GSM-10 10/10)
    "PFL_HC_FAST": "1",
    "PFL_HC_1PASS": "1",
    "PFL_HC_X_BF8": "1",
    "PFL_HC_XM_BF8": "1",
    "PFL_QSA_OPT": "1",
    "PFL_QSA_TURBO": "1",
    "PFL_QSA_SDPA_FID": "LoFi",
    "PFL_MM2D": "1",
    "PFL_GDN_FAST": "1",
    "PFL_GDN_TURBO": "1",
    "PFL_GDN_TURBO_V2": "1",
    "PFL_GDN_MAXC": "8192",
    "PFL_MOE_FAST": "1",
    "PFL_MOE_V4": "1",
    "PFL_MOE_V5": "1",
    "PFL_MOE_SHFUSE": "1",
    "PFL_ROUTE_SH_FUSE": "1",
    "PFL_CROUTE_V6": "1",
    "PFL_MOE_TOPO": "1",
    "PFL_MOE_NATIVE_BF4": "0",
    "PFL_SH_FAST": "1",
    "PFL_SH_V2": "1",
    "PFL_SH_O_BF8": "1",
    "PFL_PLE_FAST": "1",
    "PFL_PLE_CQ1": "1",
    "PFL_PLE_U8": "1",
    "PFL_PLE_ASYNC_CB": "1",
    "PFL_PLE_C_DEDUP": "1",
    "PFL_PLE_C_FAST": "1",
    "PFL_PLE_DEFER_L0": "1",
    "PFL_EMB_FAST": "1",
    "PFL_EMB_DEV": "1",
    "PFL_EMB_FUSE": "1",
    "PFL_TAIL_FAST": "1",
    "PFL_FINAL_FAST": "1",
    "PFL_LMH_FAST": "1",
    "PFL_OVERLAP": "1",
}

# Optional 1-card heroic prefill preset (14,716 tok/s, native bf4_bf4, DROP_BS=1)
_PRESET_1CARD_PF_FAST = dict(
    _PRESET_1CARD,
    PFL_MOE_NATIVE_BF4="1",
    PFL_MOE_NATIVE_MODE="bf4_bf4",
    PFL_MOE_NATIVE_SRC="bs",
    PFL_MOE_NATIVE_DROP_BS="1",
    PFL_HC_1P_FID="LoFi",
    PFL_HC_1P_APPROX="1",
    PFL_QSA_WALL_FID="LoFi",
    PFL_SH_FID="LoFi",
    PFL_RF_FID="LoFi",
    PFL_RF_W_BF8="1",
    PFL_RF_FP32="0",
    PFL_MOECOMB_LOFI="1",
    PFL_MOECOMB_BLK="32",
    PFL_PLE_FID="LoFi",
)

# Certified 2-card 4-eth-link (Cards 0+3) defaults (launch_cert_25k.sh @ 0e153c0: 25,136 med / 25,156 min tok/s, GSM-10 10/10)
_PRESET_2CARD = {
    "FLASH_ND": "2",
    "FLASH_MESH": "1,2",
    "FLASH_EXPERTS": "bsfp4",
    "FLASH_EPMODE": "slot",
    "Q4_COMBFUSE": "0",
    "G4B_OPDS": "0",
    "Q4_WODRAM": "0",
    "G4B_INPROJ": "0",
    "Q4_GQB": "0",
    "Q4_SH9": "0",
    "Q4_RT9_FUSE": "0",
    "Q4_GDNQ_OPT": "0",
    "Q4_QSA_FUSE": "0",
    "Q4_QSA_BSFP4": "0",
    "Q4_HCFUSE2": "0",
    "Q4_HCFUSE2_M8": "0",
    "Q4_PLE_OVL": "0",
    "Q4_PLE_FUSE": "0",
    "Q4_LMH_AMAX": "0",
    "Q4_DF2_FAST": "0",
    "Q4_MOESKEL": "0",
    "Q4_MOETAIL": "0",
    # 2-card 25k+ prefill stack
    "PFL_TP2_FAST": "1",
    "PFL_EP2": "1",
    "PFL_SP_HC": "1",
    "PFL_SP_HC_L0": "1",
    "PFL_CCL_FAST": "1",
    "PFL_CCL_LINKS": "4",
    "PFL_AG_NW": "4",
    "PFL_AG_CPS": "0",
    "PFL_RS_CPS": "8",
    "PFL_RS_BF8": "1",
    "PFL_HC_FAST": "1",
    "PFL_HC_1PASS": "1",
    "PFL_HC_1P_FID": "LoFi",
    "PFL_HC_1P_APPROX": "1",
    "PFL_HC_X_BF8": "1",
    "PFL_HC_XM_BF8": "1",
    "PFL_QSA_OPT": "1",
    "PFL_QSA_TURBO": "1",
    "PFL_QSA_IDX_SP": "1",
    "PFL_QSA_WALL_FID": "LoFi",
    "PFL_QSA_SDPA_FID": "LoFi",
    "PFL_QSA_SDPA_GRID": "8,8",
    "PFL_QSA_SDPA_QCM": "384",
    "PFL_MM2D": "1",
    "PFL_MM_BW32": "1",
    "PFL_GDN_FAST": "1",
    "PFL_GDN_TURBO": "1",
    "PFL_GDN_TURBO_V2": "1",
    "PFL_GDN_TURBO_FID": "LoFi",
    "PFL_GDN_MAXC": "8192",
    "PFL_MOE_FAST": "1",
    "PFL_MOE_V4": "1",
    "PFL_MOE_V5": "1",
    "PFL_MOE_NATIVE_BF4": "1",
    "PFL_MOE_NATIVE_MODE": "bf4_bf4",
    "PFL_MOE_NATIVE_SRC": "bs",
    "PFL_MOE_NATIVE_DROP_BS": "0",
    "PFL_GU_NAT_PG": "8,8,4,10,28",
    "PFL_MOECOMB_BLK": "32",
    "PFL_MOECOMB_LOFI": "1",
    "PFL_MOE_SHFUSE": "1",
    "PFL_ROUTE_SH_FUSE": "1",
    "PFL_RF_FID": "LoFi",
    "PFL_RF_W_BF8": "1",
    "PFL_RF_FP32": "0",
    "PFL_CROUTE_V6": "1",
    "PFL_SH_FAST": "1",
    "PFL_SH_V2": "1",
    "PFL_SH_O_BF8": "1",
    "PFL_SH_FID": "LoFi",
    "PFL_PLE_FAST": "1",
    "PFL_PLE_CQ1": "1",
    "PFL_PLE_U8": "1",
    "PFL_PLE_ASYNC_CB": "1",
    "PFL_PLE_C_DEDUP": "1",
    "PFL_PLE_C_FAST": "1",
    "PFL_PLE_DEFER_L0": "1",
    "PFL_PLE_FID": "LoFi",
    "PFL_EMB_FAST": "1",
    "PFL_EMB_DEV": "1",
    "PFL_EMB_FUSE": "1",
    "PFL_TAIL_FAST": "1",
    "PFL_FINAL_FAST": "1",
    "PFL_LMH_FAST": "1",
    "PFL_OVERLAP": "1",
}


def apply_defaults():
    """Apply Q4_PRESET defaults via os.environ.setdefault() (idempotent)."""
    if _APPLIED[0] is not None:
        return _APPLIED[0]
    mode = os.environ.get("Q4_PRESET", "auto").strip().lower()
    if mode in ("off", "0", "none", "false"):
        _APPLIED[0] = "off"
        return "off"
    if mode in ("auto", "1", "on", "default", ""):
        nd = _detect_nd()
        mode = "2card" if nd == 2 else "1card"
    if mode == "1card":
        tbl = _PRESET_1CARD
    elif mode == "1card_prefill_fast":
        tbl = _PRESET_1CARD_PF_FAST
    elif mode == "2card":
        tbl = _PRESET_2CARD
    else:
        raise ValueError(f"Unknown Q4_PRESET={mode!r} (expected auto, off, 1card, 1card_prefill_fast, 2card)")
    for k, v in tbl.items():
        os.environ.setdefault(k, v)
    _APPLIED[0] = mode
    if os.environ.get("Q4_PRESET_QUIET", "0") != "1":
        print(f"[Q4_PRESET active] mode={mode} (ND={os.environ.get('FLASH_ND', '1')}, set Q4_PRESET=off to revert)", flush=True)
    return mode
