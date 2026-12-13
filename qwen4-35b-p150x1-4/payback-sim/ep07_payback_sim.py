"""Episode 7 — Realistic 24/7 Agentic Coding Payback Monte Carlo Simulator.

Simulates multi-hour, multi-compaction agentic coding sessions on a 256k context
window (Qwen 4 35B-A3B on a €7,936 4x Tenstorrent Blackhole p150a rig)
vs. live OpenRouter `qwen/qwen4-35b-a3b` API pricing.

Grounded in:
  1. Measured Blackhole p150a hardware performance curves:
     - ../results/qwen4-night-report-2026-12-10.md (Section 4 & 5:
       2c 8k->1M prefill/decode ladder, blk4_bf8 KV 5.70 GiB/card @ 1M,
       Host-RAM L2 PCIe Gen3 x1 0.83 GB/s restore)
     - ../results/qwen4-tp4-fast-report-2026-12-12.md (Live 4c B=1/4/8/16/32)
     - ../results/qwen4-megakernel-report.md (Pure bf4 Turbo 493.5 B=1,
       892.7 B=4, 974.8 B=8, 1,577.5 B=16)
  2. Real empirical session telemetry from internal agentic coding harnesses
     (771 web-bench sessions, 107 long compacted sessions up to 526 turns & 9 compactions;
     22 ticket-bench sessions, up to 152 turns & 2 compactions).

Usage:
    python payback-sim/ep07_payback_sim.py
"""
from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


# =============================================================================
# 1. Pricing, Power, Hardware & Memory Constants
# =============================================================================

RIG_COST_EUR = 7_936.0
EUR_PER_KWH = 0.35
HOURS_PER_MONTH = 730.0  # 365 * 24 / 12
SECONDS_PER_DAY = 86_400.0
DAYS_PER_MONTH = 365.0 / 12.0  # 30.4167

# OpenRouter qwen/qwen4-35b-a3b (live 12 Dec 2026)
USD_TO_EUR = 0.92
OR_FRESH_IN_PER_1M_EUR = 0.024 * USD_TO_EUR     # €0.02208 / 1M
OR_CACHED_IN_PER_1M_EUR = 0.0012 * USD_TO_EUR   # €0.001104 / 1M (5% of fresh)
OR_OUT_PER_1M_EUR = 0.144 * USD_TO_EUR          # €0.13248 / 1M

# Qwen 4 35B-A3B FP8 (blk4_bf8) KV + k_idx footprint (Section 5 of night report):
# 2-card TP2 1M (1,048,576) tokens = 5.36 GiB KV + 0.34 GiB k_idx = 5.70 GiB/card = 11.40 GiB total
KV_BYTES_PER_TOK = (11.40 * (1024 ** 3)) / 1_048_576  # ~11,674 B/tok (~11.4 KiB/tok)
GDN_STATE_GIB_PER_SESSION = 0.12  # 30 GDN layers recurrent state (fixed per session, O(1) vs ctx)
KV_GIB_PER_256K_SESSION = (KV_BYTES_PER_TOK * 262_144) / (1024 ** 3) + GDN_STATE_GIB_PER_SESSION  # ~2.97 GiB

HOST_L2_GIB = 32.0
PCIE_GEN3_X1_GBS = 0.83  # Measured worst-case Card 3 pinned H2D/D2H on blackhole-host


# =============================================================================
# 2. Measured Blackhole Prefill & Decode Curves
# =============================================================================

# 2-card TP2 marginal 8k prefill speed (tok/s) from ctx_ladder_fast (82e65bc)
_PF_2C_DEPTHS = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144]
_PF_2C_MARG_TOKS = [23_463.0, 17_383.0, 15_063.0, 13_425.0, 12_070.0, 10_807.0]
_PF_2C_CUM_TOKS = [23_463.0, 19_970.0, 17_430.0, 15_479.0, 14_016.0, 12_500.0]


def _interp_curve(x: float, xs: list[int], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def marginal_prefill_2c(ctx: float) -> float:
    return _interp_curve(ctx, _PF_2C_DEPTHS, _PF_2C_MARG_TOKS)


def cumulative_prefill_2c(ctx: float) -> float:
    return _interp_curve(ctx, _PF_2C_DEPTHS, _PF_2C_CUM_TOKS)


def long_ctx_decode_factor(ctx: float) -> float:
    """Measured step-time growth from 8k -> 256k on blk4_bf8 sparse QSA (24.88 -> 26.86 ms)."""
    if ctx <= 8_192:
        return 1.0
    frac = min(1.0, (ctx - 8_192) / (262_144 - 8_192))
    return 1.0 / (1.0 + 0.08 * frac)  # ~0.926x at 256k (very flat!)


@dataclass(frozen=True)
class ServingConfig:
    name: str
    concurrency: int
    topology: str
    # Per-agent decode speed at 8k long-ctx (tok/s) and short-ctx peak (tok/s)
    dec_per_user_8k: float
    dec_per_user_short: float
    # Prefill speed multiplier vs 2-card TP2 ladder (per prefilling agent)
    pf_scale_vs_2c: float
    # Number of independent DP replicas (determines prefill/decode parallelism)
    dp_replicas: int
    # Average wall power (W) at 24/7 load (Ep6 PSU measurements)
    watts: float
    # On-card memory math
    model_gib_per_card: float
    cards_per_replica: int
    nkv_replicated_factor: float  # 1.0 for 1c/2c, 2.0 for TP4 (NKV=2 pair-replicated)
    # Whether B/dp_replicas concurrent 256k sessions exceed on-card KV and trigger L2 swap
    l2_swap_prob_above_ctx: int  # 0 means never swaps (fits 100% on-card)

    @property
    def free_vram_total_gib(self) -> float:
        return 4.0 * (31.5 - self.model_gib_per_card)

    @property
    def max_256k_sessions_on_card(self) -> float:
        per_sess = KV_GIB_PER_256K_SESSION * self.nkv_replicated_factor
        return self.free_vram_total_gib / per_sess

    @property
    def max_256k_sessions_with_l2(self) -> float:
        return self.max_256k_sessions_on_card + (HOST_L2_GIB / KV_GIB_PER_256K_SESSION)


# All 4 serving regimes grounded in Dec 10–13 live measurements:
CONFIGS: list[ServingConfig] = [
    ServingConfig(
        name="B=1 (1 agent · 4c TP4 Pure bf4)",
        concurrency=1,
        topology="1x4c TP4 (Pure bf4 Turbo)",
        # Live 4c TP4 long-ctx 8k->64k: 251 -> 235 tok/s; short: 493.5 agg
        dec_per_user_8k=240.0,
        dec_per_user_short=493.5,
        pf_scale_vs_2c=1.165,  # 29.3k / 25.15k
        dp_replicas=1,
        watts=500.0,
        model_gib_per_card=6.7,
        cards_per_replica=4,
        nkv_replicated_factor=2.0,
        l2_swap_prob_above_ctx=0,
    ),
    ServingConfig(
        name="B=4 (4 agents · 4x1c Pure bf4)",
        concurrency=4,
        topology="4x1c DP (Pure bf4 Turbo)",
        # Live 4x1c short: 892.7 agg (223/user); 1c long-ctx bf8 KV ~160/user @ 8k (~640 agg)
        dec_per_user_8k=160.0,
        dec_per_user_short=223.2,
        pf_scale_vs_2c=0.591,  # 14.87k / 25.15k per card (4 cards independent!)
        dp_replicas=4,
        watts=900.0,
        model_gib_per_card=20.3,
        cards_per_replica=1,
        nkv_replicated_factor=1.0,
        l2_swap_prob_above_ctx=0,
    ),
    ServingConfig(
        name="B=8 (8 agents · 2xTP2 bf4_bf8)",
        concurrency=8,
        topology="2xTP2 DP (bf4_bf8, B=4/pair)",
        # Live 2xTP2 short: 974.8 (122/user), 4k: 883.4 (110/user); long 8k->256k ~100/user (800 agg)
        dec_per_user_8k=100.0,
        dec_per_user_short=121.9,
        pf_scale_vs_2c=1.0,
        dp_replicas=2,
        watts=950.0,
        model_gib_per_card=13.9,
        cards_per_replica=2,
        nkv_replicated_factor=1.0,
        l2_swap_prob_above_ctx=0,
    ),
    ServingConfig(
        name="B=16 (16 agents · 2xTP2 on-card)",
        concurrency=16,
        topology="2xTP2 DP (bf4_bf8, B=8/pair, 100% VRAM)",
        # 2xTP2 B=8/pair sits between live B=4/pair (1,080-1,165) and B=16/pair (1,630-1,970)
        # Short: ~1,380 agg (86/user); long 8k->256k: ~72/user (~1,150 agg), ZERO L2 swap!
        dec_per_user_8k=72.0,
        dec_per_user_short=86.3,
        pf_scale_vs_2c=1.0,
        dp_replicas=2,
        watts=1000.0,
        model_gib_per_card=13.9,
        cards_per_replica=2,
        nkv_replicated_factor=1.0,
        l2_swap_prob_above_ctx=0,
    ),
    ServingConfig(
        name="B=16 (16 agents · 4x1c + L2 swap)",
        concurrency=16,
        topology="4x1c DP (bf4_bf8, B=4/c + Host L2)",
        # Live 4x1c short: 1,577.5 (98.6/user); long 8k->256k: ~78/user (~1,248 agg),
        # BUT only ~3.7 GiB free/card -> 4 agents/card overflow VRAM above ~85k ctx & swap to L2!
        dec_per_user_8k=78.0,
        dec_per_user_short=98.6,
        pf_scale_vs_2c=0.591,
        dp_replicas=4,
        watts=1000.0,
        model_gib_per_card=27.8,
        cards_per_replica=1,
        nkv_replicated_factor=1.0,
        l2_swap_prob_above_ctx=85_000,
    ),
]


# =============================================================================
# 3. Workload Profiles (256k Multi-Compaction Agentic Coding)
# =============================================================================

@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    desc: str
    init_ctx_range: tuple[int, int]         # initial repo + system + schema tokens
    new_in_range: tuple[int, int]           # fresh tokens/turn (tool output + diff + test logs)
    out_tok_range: tuple[int, int]          # output tokens/turn (reasoning + tool call + edit)
    compact_thresh_range: tuple[int, int]   # compaction trigger inside 256k window
    compact_post_range: tuple[int, int]     # post-compaction [system + pinned task + summary + tail]
    compactions_per_task: tuple[int, int]   # number of compaction cycles per coding task
    compact_summary_in_frac: float          # fraction of compacted middle sent as fresh summary prompt
    compact_summary_out_tok: int            # tokens generated for the compaction summary
    tool_wait_s_range: tuple[float, float]  # local tool execution / test / build wait per turn (s)
    task_gap_s_range: tuple[float, float]   # gap between finished task and next queued task (s)


PROFILES: dict[str, WorkloadProfile] = {
    "standard_256k": WorkloadProfile(
        name="Standard 256k Multi-Compaction (Sebastian spec)",
        desc="15–25k start, 3–8k new in/turn, 400–1,200 out/turn, 2–5 compactions @ 220–240k -> 25–45k",
        init_ctx_range=(15_000, 25_000),
        new_in_range=(3_000, 8_000),
        out_tok_range=(400, 1_200),
        compact_thresh_range=(220_000, 240_000),
        compact_post_range=(25_000, 45_000),
        compactions_per_task=(2, 5),
        compact_summary_in_frac=0.35,  # matches compact.ts renderForSummary truncation (600-800 chars/tool)
        compact_summary_out_tok=1_500,
        tool_wait_s_range=(1.5, 4.5),
        task_gap_s_range=(15.0, 45.0),
    ),
    "heavy_tool_256k": WorkloadProfile(
        name="Concise Tool-Loop 256k (web-bench S12 style)",
        desc="18–25k start, 3–7k new in/turn, 300–600 out/turn (low-think), 3–6 compactions @ 225–240k",
        init_ctx_range=(18_000, 25_000),
        new_in_range=(3_000, 7_000),
        out_tok_range=(300, 600),
        compact_thresh_range=(225_000, 240_000),
        compact_post_range=(25_000, 40_000),
        compactions_per_task=(3, 6),
        compact_summary_in_frac=0.35,
        compact_summary_out_tok=1_400,
        tool_wait_s_range=(1.5, 4.0),
        task_gap_s_range=(15.0, 45.0),
    ),
    "thinking_256k": WorkloadProfile(
        name="Deep Thinking 256k (web-bench empirical avg)",
        desc="15–25k start, 2.5–6k new in/turn, 1,000–2,400 out/turn (thinking ON), 2–5 compactions",
        init_ctx_range=(15_000, 25_000),
        new_in_range=(2_500, 6_000),
        out_tok_range=(1_000, 2_400),
        compact_thresh_range=(220_000, 240_000),
        compact_post_range=(25_000, 45_000),
        compactions_per_task=(2, 5),
        compact_summary_in_frac=0.35,
        compact_summary_out_tok=1_500,
        tool_wait_s_range=(1.5, 4.5),
        task_gap_s_range=(15.0, 45.0),
    ),
}


# =============================================================================
# 4. Single-Agent 24-Hour Monte Carlo Turn-by-Turn Simulator
# =============================================================================

@dataclass
class DayResult:
    turns: int
    tasks_completed: float
    compactions: int
    fresh_in_tokens: int
    cached_in_tokens: int
    out_tokens: int
    prefill_s: float
    decode_s: float
    swap_s: float
    tool_s: float
    sum_ctx_tokens: int  # for computing average context per turn

    @property
    def openrouter_eur_day(self) -> float:
        return (
            (self.fresh_in_tokens / 1e6) * OR_FRESH_IN_PER_1M_EUR
            + (self.cached_in_tokens / 1e6) * OR_CACHED_IN_PER_1M_EUR
            + (self.out_tokens / 1e6) * OR_OUT_PER_1M_EUR
        )


def _sample_skewed(rng: random.Random, lo: float, hi: float) -> float:
    """Triangular/beta-like right-skewed sample within [lo, hi] (realistic tool/token lengths)."""
    # Beta(1.8, 2.5) has mode slightly below midpoint and a heavier right tail
    u = rng.betavariate(1.8, 2.5)
    return lo + u * (hi - lo)


def simulate_agent_day(
    cfg: ServingConfig,
    prof: WorkloadProfile,
    rng: random.Random,
    use_short_decode: bool = False,
) -> DayResult:
    """Simulate 1 agent running continuously for 86,400 seconds (24h) on `cfg`.

    For multi-agent configs (B > 1), each agent shares its DP replica's prefill
    pipeline (modeled with mild contention factor when multiple agents share a
    replica) and decodes at its measured concurrent per-user throughput.
    """
    agents_per_replica = cfg.concurrency / cfg.dp_replicas
    # Prefill contention: when an agent prefills on a shared replica, decode pauses
    # briefly or prefills queue slightly; model effective prefill serialization factor:
    # 1.0 when 1 agent/replica (B=1, B=4), ~1.15 at 4/replica, ~1.30 at 8/replica.
    pf_contention = 1.0 + 0.04 * max(0.0, agents_per_replica - 1.0)

    t = 0.0
    turns = 0
    tasks_done = 0.0
    compactions = 0
    fresh_in = 0
    cached_in = 0
    out_toks = 0
    prefill_s = 0.0
    decode_s = 0.0
    swap_s = 0.0
    tool_s = 0.0
    sum_ctx = 0

    while t < SECONDS_PER_DAY:
        # Start a new multi-compaction coding task
        init_ctx = int(rng.uniform(*prof.init_ctx_range))
        target_compactions = rng.randint(*prof.compactions_per_task)
        task_compactions = 0
        # After the final compaction, run another partial cycle (30%–85% of window) to finish
        final_cycle_target_ctx = int(rng.uniform(90_000, 210_000))

        ctx = init_ctx
        kv_hot = False  # first turn of a new task must prefill init_ctx (fresh input)

        while t < SECONDS_PER_DAY:
            thresh = int(rng.uniform(*prof.compact_thresh_range))

            # Check compaction trigger
            if ctx >= thresh:
                if task_compactions < target_compactions:
                    # 1) Compaction summarization call (compact.ts style: fresh summary prompt)
                    comp_in = int(ctx * prof.compact_summary_in_frac)
                    comp_out = int(prof.compact_summary_out_tok * rng.uniform(0.75, 1.30))
                    pf_rate = cumulative_prefill_2c(comp_in) * cfg.pf_scale_vs_2c / pf_contention
                    t_pf = comp_in / pf_rate
                    dec_base = cfg.dec_per_user_short if use_short_decode else cfg.dec_per_user_8k
                    t_dec = comp_out / (dec_base * long_ctx_decode_factor(comp_in))

                    t += t_pf + t_dec
                    prefill_s += t_pf
                    decode_s += t_dec
                    fresh_in += comp_in
                    out_toks += comp_out
                    compactions += 1
                    task_compactions += 1

                    # 2) Splice transcript down to [system, pinnedTask, summary, tail]
                    # Prefix changed -> KV cache is cold on next turn (re-prefill + fresh billing)
                    ctx = int(rng.uniform(*prof.compact_post_range))
                    kv_hot = False
                    if t >= SECONDS_PER_DAY:
                        break
                else:
                    # Task finished!
                    tasks_done += 1.0
                    gap = rng.uniform(*prof.task_gap_s_range)
                    t += gap
                    tool_s += gap
                    break

            # Normal agent turn
            new_in = int(_sample_skewed(rng, *prof.new_in_range))
            out_t = int(_sample_skewed(rng, *prof.out_tok_range))

            if not kv_hot:
                # Cold prefix (task start or post-compaction): entire ctx + new_in is fresh
                turn_fresh = ctx + new_in
                turn_cached = 0
                pf_rate = cumulative_prefill_2c(turn_fresh) * cfg.pf_scale_vs_2c / pf_contention
                t_pf = turn_fresh / pf_rate
                kv_hot = True
            else:
                # Warm KV hit: ctx is cached, only new_in is prefilled
                turn_cached = ctx
                turn_fresh = new_in
                pf_rate = marginal_prefill_2c(ctx) * cfg.pf_scale_vs_2c / pf_contention
                t_pf = turn_fresh / pf_rate

                # Host-RAM L2 swap penalty if this topology overflows card VRAM at high ctx
                if cfg.l2_swap_prob_above_ctx > 0 and ctx > cfg.l2_swap_prob_above_ctx:
                    # Probability of eviction rises with context depth
                    p_swap = min(0.65, 0.20 + 0.45 * (ctx - cfg.l2_swap_prob_above_ctx) / 150_000)
                    if rng.random() < p_swap:
                        kv_gb = (ctx * KV_BYTES_PER_TOK) / 1e9
                        t_sw = kv_gb / PCIE_GEN3_X1_GBS
                        t += t_sw
                        swap_s += t_sw

            # Decode time at current context depth
            dec_base = cfg.dec_per_user_short if use_short_decode else cfg.dec_per_user_8k
            dec_rate = dec_base * long_ctx_decode_factor(ctx + new_in)
            t_dec = out_t / dec_rate

            # Local tool execution time (file read/write, tsc, pytest, browser)
            t_tool = _sample_skewed(rng, *prof.tool_wait_s_range)

            t += t_pf + t_dec + t_tool
            prefill_s += t_pf
            decode_s += t_dec
            tool_s += t_tool

            fresh_in += turn_fresh
            cached_in += turn_cached
            out_toks += out_t
            sum_ctx += (turn_cached + turn_fresh)
            turns += 1

            # Context grows by new_in + assistant output (reasoning is stripped on next turn
            # in web-bench-harness, keeping ~45% of output as tool_call/text in transcript)
            ctx += new_in + int(out_t * 0.45)

            # Check if final cycle after last compaction reached completion
            if task_compactions >= target_compactions and ctx >= final_cycle_target_ctx:
                tasks_done += 1.0
                gap = rng.uniform(*prof.task_gap_s_range)
                t += gap
                tool_s += gap
                break

    return DayResult(
        turns=turns,
        tasks_completed=tasks_done,
        compactions=compactions,
        fresh_in_tokens=fresh_in,
        cached_in_tokens=cached_in,
        out_tokens=out_toks,
        prefill_s=prefill_s,
        decode_s=decode_s,
        swap_s=swap_s,
        tool_s=tool_s,
        sum_ctx_tokens=sum_ctx,
    )


def run_monte_carlo(
    cfg: ServingConfig,
    prof: WorkloadProfile,
    n_days: int = 1_000,
    seed: int = 20261213,
    use_short_decode: bool = False,
) -> dict:
    """Run `n_days` independent 24h agent-days and aggregate to box-level 24/7 monthly economics."""
    rng = random.Random(seed)
    days = [simulate_agent_day(cfg, prof, rng, use_short_decode=use_short_decode) for _ in range(n_days)]

    power_eur_mo = (cfg.watts / 1000.0) * HOURS_PER_MONTH * EUR_PER_KWH

    # Scale each simulated agent-day by concurrency B and DAYS_PER_MONTH
    or_mo_samples = [d.openrouter_eur_day * cfg.concurrency * DAYS_PER_MONTH for d in days]
    out_m_mo_samples = [(d.out_tokens / 1e6) * cfg.concurrency * DAYS_PER_MONTH for d in days]
    tot_in_m_mo_samples = [((d.fresh_in_tokens + d.cached_in_tokens) / 1e6) * cfg.concurrency * DAYS_PER_MONTH for d in days]
    avg_ctx_samples = [d.sum_ctx_tokens / max(1, d.turns) for d in days]
    eff_eur_per_1m_out = [
        (d.openrouter_eur_day / max(1e-9, d.out_tokens / 1e6)) for d in days
    ]
    in_out_ratio = [
        (d.fresh_in_tokens + d.cached_in_tokens) / max(1, d.out_tokens) for d in days
    ]
    cache_hit_pct = [
        100.0 * d.cached_in_tokens / max(1, d.fresh_in_tokens + d.cached_in_tokens) for d in days
    ]

    payback_samples = []
    for or_mo in or_mo_samples:
        net = or_mo - power_eur_mo
        payback_samples.append(RIG_COST_EUR / net if net > 0 else float("inf"))

    def pctile(arr: list[float], p: float) -> float:
        s = sorted(arr)
        idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
        return s[idx]

    # Time breakdown averages
    tot_s = [d.prefill_s + d.decode_s + d.swap_s + d.tool_s for d in days]
    pf_pct = statistics.mean(100.0 * d.prefill_s / s for d, s in zip(days, tot_s))
    dec_pct = statistics.mean(100.0 * d.decode_s / s for d, s in zip(days, tot_s))
    sw_pct = statistics.mean(100.0 * d.swap_s / s for d, s in zip(days, tot_s))
    tool_pct = statistics.mean(100.0 * d.tool_s / s for d, s in zip(days, tot_s))

    # Effective aggregate output tok/s across the whole box (wall-clock including prefill/tool/swap)
    eff_agg_out_toks = statistics.mean(d.out_tokens / SECONDS_PER_DAY for d in days) * cfg.concurrency

    return {
        "config": cfg.name,
        "topology": cfg.topology,
        "B": cfg.concurrency,
        "watts": cfg.watts,
        "power_eur_mo": power_eur_mo,
        "or_mo_p50": pctile(or_mo_samples, 0.50),
        "or_mo_p10": pctile(or_mo_samples, 0.10),
        "or_mo_p90": pctile(or_mo_samples, 0.90),
        "payback_p50": pctile(payback_samples, 0.50),
        "payback_p10": pctile(payback_samples, 0.10),  # faster payback (high API spend = P90 spend)
        "payback_p90": pctile(payback_samples, 0.90),  # slower payback (low API spend = P10 spend)
        "out_m_mo_p50": pctile(out_m_mo_samples, 0.50),
        "in_m_mo_p50": pctile(tot_in_m_mo_samples, 0.50),
        "eff_agg_out_toks": eff_agg_out_toks,
        "avg_ctx_p50": pctile(avg_ctx_samples, 0.50),
        "eff_eur_per_1m_out_p50": pctile(eff_eur_per_1m_out, 0.50),
        "in_out_ratio_p50": pctile(in_out_ratio, 0.50),
        "cache_hit_pct_p50": pctile(cache_hit_pct, 0.50),
        "turns_per_agent_day": statistics.mean(d.turns for d in days),
        "compactions_per_agent_day": statistics.mean(d.compactions for d in days),
        "tasks_per_agent_day": statistics.mean(d.tasks_completed for d in days),
        "time_pct": {"prefill": pf_pct, "decode": dec_pct, "swap": sw_pct, "tool": tool_pct},
        "free_vram_gib": cfg.free_vram_total_gib,
        "max_256k_on_card": cfg.max_256k_sessions_on_card,
        "max_256k_with_l2": cfg.max_256k_sessions_with_l2,
    }


def fmt_pb(m: float) -> str:
    return "Power > API" if math.isinf(m) or m > 999 else f"{m:.1f} mo"


def old_simplistic_40k_formula() -> list[tuple[str, float, float, float, str]]:
    """Reproduce the earlier Scene 8 simplistic 40k-fixed formula for direct comparison.
    40k cached + 4k fresh + 400 out/turn => €0.4637 / 1M output tokens, 100% decode duty cycle.
    """
    eur_per_1m_out = (
        (4_000 / 400) * OR_FRESH_IN_PER_1M_EUR
        + (40_000 / 400) * OR_CACHED_IN_PER_1M_EUR
        + OR_OUT_PER_1M_EUR
    )  # €0.46368 / 1M out
    rows = []
    for label, agg_toks, watts in [
        ("1 agent @ 50 tok/s", 50.0, 500.0),
        ("B=4 @ 893 tok/s", 892.7, 900.0),
        ("B=8 @ 975 tok/s", 974.8, 950.0),
        ("B=16 @ 1,578 tok/s", 1577.5, 1000.0),
    ]:
        out_m_mo = agg_toks * (HOURS_PER_MONTH * 3600.0) / 1e6
        or_mo = out_m_mo * eur_per_1m_out
        pwr_mo = (watts / 1000.0) * HOURS_PER_MONTH * EUR_PER_KWH
        net = or_mo - pwr_mo
        pb = RIG_COST_EUR / net if net > 0 else float("inf")
        rows.append((label, out_m_mo, or_mo, pwr_mo, fmt_pb(pb)))
    return rows


def print_table(title: str, results: list[dict]) -> None:
    print(f"\n{'=' * 112}")
    print(title)
    print(f"{'=' * 112}")
    hdr = (
        f"{'Config':<34} | {'AvgCtx':>7} | {'€/1Mout':>7} | {'OutM/mo':>7} | "
        f"{'OR €/mo (P10-P90)':>19} | {'Pwr€':>5} | {'Payback P50 (P10-P90)':>21}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        or_str = f"€{r['or_mo_p50']:,.0f} ({r['or_mo_p10']:,.0f}-{r['or_mo_p90']:,.0f})"
        pb_str = (
            "Power > API"
            if math.isinf(r["payback_p50"])
            else f"{r['payback_p50']:.1f}m ({fmt_pb(r['payback_p10']).replace(' mo','')}-{fmt_pb(r['payback_p90']).replace(' mo','')}m)"
        )
        print(
            f"{r['config']:<34} | {r['avg_ctx_p50']/1000:>6.0f}k | "
            f"€{r['eff_eur_per_1m_out_p50']:>6.2f} | {r['out_m_mo_p50']:>7,.0f} | "
            f"{or_str:>19} | €{r['power_eur_mo']:>4.0f} | {pb_str:>21}"
        )

    print("\n  Wall-Clock Time Breakdown & Agent Activity (P50 / Mean per agent-day):")
    for r in results:
        tp = r["time_pct"]
        print(
            f"    {r['config']:<34} | eff_out={r['eff_agg_out_toks']:6.0f} tok/s | "
            f"turns/d={r['turns_per_agent_day']:5.0f} | comp/d={r['compactions_per_agent_day']:4.1f} | "
            f"in:out={r['in_out_ratio_p50']:5.0f}x ({r['cache_hit_pct_p50']:.1f}% cached) | "
            f"pf={tp['prefill']:4.1f}% dec={tp['decode']:4.1f}% sw={tp['swap']:4.1f}% tool={tp['tool']:4.1f}%"
        )


def main() -> None:
    N_DAYS = 1_000
    print(f"Episode 7 — 24/7 Agentic Coding Payback Monte Carlo Simulation (N = {N_DAYS:,} agent-days / config)")
    print(f"Rig: €{RIG_COST_EUR:,.0f} (4x Blackhole p150a, 128 GB VRAM + 32 GB Host L2) | Power: €{EUR_PER_KWH:.2f}/kWh")
    print(
        f"OpenRouter qwen/qwen4-35b-a3b (0.92 EUR/USD): "
        f"€{OR_FRESH_IN_PER_1M_EUR:.5f}/1M fresh in | €{OR_CACHED_IN_PER_1M_EUR:.6f}/1M cached in | €{OR_OUT_PER_1M_EUR:.5f}/1M out"
    )

    # 1. Memory / KV Capacity Audit at 256k Context
    print(f"\n{'=' * 112}")
    print(f"1. MEMORY / KV CAPACITY AUDIT AT 256k CONTEXT ({KV_GIB_PER_256K_SESSION:.2f} GiB/session = 2.85 GiB blk4_bf8 KV+idx + 0.12 GiB GDN)")
    print(f"{'=' * 112}")
    print(f"{'Topology':<42} | {'Model/c':>8} | {'FreeVRAM':>8} | {'Max 256k VRAM':>13} | {'Max 256k +L2':>12} | {'Fit Verdict'}")
    print("-" * 112)
    for cfg in CONFIGS:
        verdict = (
            "100% ON-CARD (zero swap)"
            if cfg.max_256k_sessions_on_card >= cfg.concurrency
            else f"OVERFLOWS VRAM -> swaps to 32G L2 ({PCIE_GEN3_X1_GBS} GB/s)"
        )
        print(
            f"{cfg.topology:<42} | {cfg.model_gib_per_card:>6.1f} G | {cfg.free_vram_total_gib:>6.1f} G | "
            f"{cfg.max_256k_sessions_on_card:>10.1f} sx | {cfg.max_256k_sessions_with_l2:>9.1f} sx | {verdict}"
        )

    # 2. Baseline: Standard 256k Multi-Compaction (Long-Ctx Hardware-Derated)
    all_out: dict[str, list[dict]] = {}
    for key, prof in PROFILES.items():
        res = [run_monte_carlo(cfg, prof, n_days=N_DAYS, seed=20261213 + i) for i, cfg in enumerate(CONFIGS)]
        all_out[key] = res
        print_table(f"SCENARIO [{key}]: {prof.name}\n  ({prof.desc})", res)

    # 3. Reference: Old Simplistic 40k-Fixed Formula
    print(f"\n{'=' * 112}")
    print("COMPARISON: Earlier Simplistic 40k-Fixed Formula (100% decode duty cycle, 0 prefill/compaction/tool time)")
    print(f"{'=' * 112}")
    for label, out_m, or_mo, pwr_mo, pb in old_simplistic_40k_formula():
        print(f"  {label:<24} | €0.46/1M out | {out_m:>7,.0f}M out/mo | OR €{or_mo:>6,.0f}/mo | Pwr €{pwr_mo:>4.0f} | Payback: {pb}")

    # Save structured JSON for downstream charts/tables
    out_path = Path(__file__).resolve().parent / "ep07_payback_sim_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
