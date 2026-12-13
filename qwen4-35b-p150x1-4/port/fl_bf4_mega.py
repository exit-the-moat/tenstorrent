"""Opt-in BF4_BF4 & Pure-BF4 Megakernel preset helper (Q4_MEGA_BF4_BF4=1, default OFF).

Never imports q4_presets and never modifies defaults unless Q4_MEGA_BF4_BF4=1 is set.
NOTE: Quantizing MoE w_dn to bfloat4_b degrades exact long-context needle recall (8k->64k NIAH 0/4),
while preserving strong math/reasoning accuracy (GSM-12 12/12, GSM-60 58/60 = 96.7%) and delivering
peak decode speed (4c TP4 DF2: 11.06 ms/step, 493.5 agg / 534.3 med / 663.2 peak tok/s, 6.69 GB/card;
1c DF2: 21.77 ms/step, 250.5 agg / 244.7 med / 334.9 peak tok/s, 20.31 GB).
Therefore native bf4_bf8 remains the lossless default in fl_tp4_fast.py, and Pure bf4 stays opt-in.

Two clean tiers:
  - tier1_moe:      Native bf4_bf4 MoE (w_gu + w_dn in bfloat4_b) + bf8 dense + megakernel opts
  - tier2_pure_bf4: Native bf4_bf4 MoE + native bfloat4_b dense + LoFi + FastRMSNorm32 + PACK_D2H
"""
import os


def apply_bf4_mega_defaults(mode: str = "df2", tier: str = "tier2_pure_bf4", nd: int = 4) -> dict:
    """Apply opt-in env defaults when Q4_MEGA_BF4_BF4=1. Returns applied dict."""
    if os.environ.get("Q4_MEGA_BF4_BF4", "0") != "1":
        return {}
    tier_eff = os.environ.get("Q4_MEGA_BF4_TIER", tier)
    defs = {
        "Q4_EMMV_BF4BF8": "1",
        "Q4_EMMV_BF_MODE": "bf4_bf4",
        "Q4_EMMV_FID": "LoFi",
        "Q4_EMMV_BU_U": "8" if nd == 4 else "2",
        "Q4_MEGA_DIRECT_MM": "1" if nd == 4 else "0",
        "Q4_HC2_XM_BF8": "1" if mode == "df2" else "0",
    }
    if mode == "df2":
        defs.update({
            "Q4_DF2_FAST_RMSN": "32c",
            "Q4_DF2_DRAFTER_BF4": "1",
            "Q4_DF2_DFT_FID": "lofi",
            "Q4_DF2_SDPA_L1": "1",
            "Q4_DF2_SDPA_KC": "64",
        })
        if nd == 4:
            defs["Q4_DF2_HOST_OPT"] = "2"
            defs["Q4_DF2_PACK_D2H"] = "1"
    if tier_eff == "tier2_pure_bf4":
        defs["Q4_DENSE_BF4"] = "1"
        defs["Q4_DENSE_LOFI"] = "1"
    applied = {}
    for k, v in defs.items():
        if k not in os.environ:
            os.environ[k] = v
            applied[k] = v
    return applied
