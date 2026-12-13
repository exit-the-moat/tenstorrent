# flash1: program configs for the one-row decode matmuls (sweep in bcfg.log: the auto configs of these shapes use
# in0_block_w 1 and few cores; e.g. 10240x320 124 -> 26 us, 6144x2560 126 -> 49 us, 2560x512 38 -> 12 us).
import os
import ttnn

# (K, N) -> in0_block_w, from the sweep
BEST_BW = {(2560, 5120): 20, (2560, 3072): 40, (3072, 2560): 8, (2560, 6144): 20,
           (2560, 256): 40, (2560, 672): 40, (320, 2560): 10, (10240, 352): 40, (10240, 320): 40, (320, 10240): 5, (2560, 320): 40, (320, 2560): 5, (2560, 1344): 40,
           (2560, 1280): 40, (640, 2560): 10, (2560, 512): 20, (6144, 2560): 8, (2560, 640): 40, (2560, 32): 40,
           (2560, 2560): 40,
           (8192, 256): 32,
           # G4a-2a: attention linears (eager sweep, bw 8 best for K 2048 N 512/640 and K 4096 N 2048: wo 130.8 -> 80.2 us)
           (2048, 512): 8, (2048, 640): 8, (4096, 2048): 8,
           # MK2 Q4_ATT_QKV: fused wq|wk|wv|wi padded to 14080 (110 x 4 tiles, 11 x 10 grid), K 2560
           (2560, 14080): 40}  # Qwen4 HC mm1 (K 8192, N 256): block-width sweep p2_bw_sweep, 26.5 us vs 183 at bw 1
# dmo Q4_SHMM (default off): Qwen4 shared-expert 1D matmul configs, sweep in runs/dm/dm_sh_bench.py
if os.environ.get("Q4_SHMM", "1") == "1":
    BEST_BW.update({(2048, 1056): int(os.environ.get("Q4_SHMM_BWG", "8")),
                    (512, 2048): int(os.environ.get("Q4_SHMM_BWD", "8")),
                    (32, 2048): int(os.environ.get("Q4_SHMM_BWGATE", "1"))})
    print("[LEVER SHMM_MMCFG active]", flush=True)
if os.environ.get("FLASH_BWA", "1") == "0":   # G4c: FLASH_BWA=0 drops the G4a-2a attention keys (base preset)
    for _k in ((2048, 512), (2048, 640), (4096, 2048)):
        BEST_BW.pop(_k, None)
ENABLED = os.environ.get("FLASH_MMCFG", "1") == "1"
# rows that still use the one-row configs (per_core_M = 1 tile = up to 32 rows): 1 = decode only (default); the
# speculative verify (2 rows) sets 32, its 2-row matmuls otherwise fall back to the slow auto configs
ROWS = int(os.environ.get("FLASH_MMCFG_ROWS", "32"))
_cache = {}


def cfg1d(dev, n, k, bw=None):
    key = (n, k, bw)
    if key in _cache:
        return _cache[key]
    grid = dev.compute_with_storage_grid_size()
    nt, kt = n // 32, k // 32
    if bw is None:
        bw = BEST_BW.get((k, n), 1)
    while kt % bw:
        bw -= 1
    best = 1
    for c in range(1, min(grid.x * grid.y, nt) + 1):
        if nt % c == 0:
            for cx in range(min(c, grid.x), 0, -1):
                if c % cx == 0 and c // cx <= grid.y:
                    best = c
                    break
    cx = next(x for x in range(min(best, grid.x), 0, -1) if best % x == 0 and best // x <= grid.y)
    cy = best // cx
    pcn = nt // best
    c = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=min(pcn, 4) if pcn % min(pcn, 4) == 0 else 1, out_block_h=1, out_block_w=pcn, per_core_M=1,
        per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
    _cache[key] = c
    return c


def mm(x, w, **kw):
    """ttnn.matmul with the swept config when x is one row and (K, N) is a known shape."""
    if ENABLED and "program_config" not in kw:
        ws = tuple(w.shape)
        if len(ws) == 4 and ws[0] == 1 and ws[1] == 1:
            ws = ws[2:]
        xs = tuple(x.shape)
        if len(ws) == 2 and xs[-2] <= ROWS and all(d == 1 for d in xs[:-2]) and (ws[0], ws[1]) in BEST_BW:
            kw["program_config"] = cfg1d(x.device(), ws[1], ws[0])
    return ttnn.matmul(x, w, **kw)


class _Proxy:
    """Stands in for the `ttnn` module inside a model file: linear/matmul get the swept configs, rest unchanged."""

    def __getattr__(self, name):
        return getattr(ttnn, name)

    @staticmethod
    def linear(x, w, *a, **kw):
        if a or "bias" in kw and kw["bias"] is not None:
            return ttnn.linear(x, w, *a, **kw)
        ws, xs = tuple(w.shape), tuple(x.shape)
        if len(ws) == 4 and ws[0] == 1 and ws[1] == 1:
            ws = ws[2:]
        if ENABLED and "program_config" not in kw and len(ws) == 2 and xs[-2] <= ROWS and all(d == 1 for d in xs[:-2]) \
                and (ws[0], ws[1]) in BEST_BW:
            kw["program_config"] = cfg1d(x.device(), ws[1], ws[0])
        return ttnn.linear(x, w, **kw)

    @staticmethod
    def matmul(x, w, *a, **kw):
        if a:
            return ttnn.matmul(x, w, *a, **kw)
        return mm(x, w, **kw)


def patch_module(mod):
    if ENABLED:
        mod.ttnn = _Proxy()
