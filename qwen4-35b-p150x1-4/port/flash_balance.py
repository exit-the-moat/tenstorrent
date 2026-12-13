from flash_cfg import NL, PLE_LAYERS
# flash1: decode expert-miss balance (Sebastian, 15 Nov). Per layer, after routing, the m missing experts are split:
# k streamed into a small miss-slot ring on the cards (uploaded over PCIe, computed on Tensix), m - k computed on the
# host CPU while the card runs the resident experts (option B, FLASH_OVERLAP). k comes from a deterministic rule over a
# load-time profile table (CPU ms per expert, upload ms per expert, the card window it can hide behind), never from
# runtime timings, so runs stay reproducible. The table is stored per CPU model / core count / kernel threads and
# re-measured when that changes. FLASH_SPLIT = cpu | card | auto (default auto).
import json, os, time
import numpy as np

TABLE = os.environ.get("FLASH_BALANCE_TABLE", "/out/balance_table.json")
SPLIT = os.environ.get("FLASH_SPLIT", "auto")
RING = int(os.environ.get("FLASH_MISS_RING", "4"))           # miss slots per card (used when the split can stream)


def cpu_key():
    import bfp
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    return f"{cpu} | cores {os.cpu_count()} | threads {bfp.lib().bfp_threads(-1)} | v2"   # v2: 256 experts over 4 layers


def profile_cpu(maps_list, H, I, n_max=6):
    """CPU lane, RAM-resident but cache-cold like real decode misses: 256 distinct experts spread over the given layers
    (~700 MB, far beyond the L3), each touched once for page residency, then cycled so no expert repeats within ~40
    calls; fixed + per-expert ms for one row. (v1 cycled 64 experts of one layer: 0.133 ms/expert vs ~0.185 measured
    in decode, s115.)"""
    import bfp
    x = np.random.default_rng(0).standard_normal(H).astype(np.float32)
    pool = []
    per = max(1, 256 // len(maps_list))
    for gu, dn in maps_list:
        pool += [(gu, dn, e) for e in range(3, 3 + 2 * per, 2)]
    for gu, dn, e in pool:
        _ = np.asarray(gu[e]).sum(); _ = np.asarray(dn[e]).sum()
    pos, ts = 0, []
    for n in range(1, n_max + 1):
        t = []
        for _ in range(7):
            sel = [pool[(pos + j) % len(pool)] for j in range(n)]; pos += n
            t0 = time.perf_counter()
            bfp.experts([g[e] for g, d, e in sel], 4, [d[e] for g, d, e in sel], 4, np.full(n, 0.1, np.float32), H, I, x)
            t.append(time.perf_counter() - t0)
        ts.append(float(np.median(t)) * 1e3)
    slope, icpt = np.polyfit(np.arange(1, n_max + 1), ts, 1)
    return dict(cpu_ms_fixed=round(float(icpt), 4), cpu_ms_per_expert=round(float(slope), 4))


def profile_card(model, reps=15):
    """Upload of one expert into a pool slot (both cards, the TPUploader path) and the resident-expert call (window)."""
    import ttnn, torch
    from flash_cfg import H
    mc = model.mc
    L = next(L for L in range(NL) if model.pools[L] is not None)
    pool, (gu, dn) = model.pools[L], model.experts.maps[L]
    sync = lambda: ttnn.synchronize_device(mc.mesh)
    slot = pool.S - 1
    keep = [int(pool.expert_at[c, slot]) for c in range(2)]
    t = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter()
        model.upl(pool, slot, [gu[e] for e in keep], [dn[e] for e in keep]); sync()
        t.append(time.perf_counter() - t0)
    up = float(np.median(t)) * 1e3
    xm = mc.rep(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16))
    t = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); pool(xm); sync(); t.append(time.perf_counter() - t0)
    win = float(np.median(t)) * 1e3
    return dict(upload_ms_per_expert=round(up, 4), window_ms_1row=round(win, 4), window_ms_2row=round(2 * win, 4))


def load_or_profile(model, log=print):
    key = cpu_key()
    tab = {}
    if os.path.exists(TABLE):
        try:
            tab = json.load(open(TABLE))
        except Exception:
            tab = {}
    if key not in tab:
        from flash_card import H, I
        L = next(L for L in range(NL) if model.pools[L] is not None)
        t0 = time.time()
        Ls = [l for l in range(NL) if model.pools[l] is not None][:: max(1, NL // 4)][:4]
        ent = profile_cpu([model.experts.maps[l] for l in Ls], H, I)
        ent.update(profile_card(model))
        ent["measured"] = time.strftime("%Y-%m-%d %H:%M"); ent["seconds"] = round(time.time() - t0, 1)
        tab[key] = ent
        try:
            json.dump(tab, open(TABLE, "w"), indent=1)
        except Exception as e:
            log(f"[balance] could not store the table: {e}")
    ent = tab[key]
    log(f"[balance] {key}: {json.dumps(ent)}; split {SPLIT}, ring {RING} slots/card")
    return ent


def choose_k(m, ent, rows=1, split=None):
    """Deterministic split of m misses (one card's share, one layer): number streamed to the card ring."""
    split = split or SPLIT
    if split == "cpu" or m == 0:
        return 0
    if split == "card":
        return min(m, RING)
    W = ent["window_ms_2row" if rows == 2 else "window_ms_1row"]
    best_k, best = 0, None
    for k in range(0, min(m, RING) + 1):
        cpu = (ent["cpu_ms_fixed"] + ent["cpu_ms_per_expert"] * (m - k) * rows) if m - k > 0 else 0.0
        up = ent["upload_ms_per_expert"] * k                    # serial before the ring call (1 command queue)
        cost = max(0.0, cpu - W) + up
        if best is None or cost < best - 1e-9:
            best_k, best = k, cost
    return best_k


def auto_streams(ent, rows=1, m_max=10):
    """Whether the auto rule ever streams on this machine (decides if the ring call goes into the traces)."""
    return any(choose_k(m, ent, rows, "auto") > 0 for m in range(1, m_max + 1))
