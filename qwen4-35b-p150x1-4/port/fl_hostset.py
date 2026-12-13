# flash2 lever 3b (FLASH_HOSTSET=1): host memory for the expert store.
#  - the experts that are NOT resident on their owner card (CPU lane, prefill stream, swap promotions read them) are
#    locked in RAM: mlock on their memmapped file pages (rows are page-aligned: 1,843,200 / 921,600 bytes); fallback
#    without a lock limit (FLASH_HOSTSET_LOCK=0): MADV_WILLNEED;
#  - the card-resident experts are dropped from the page cache once after the init upload (madvise DONTNEED +
#    posix_fadvise DONTNEED); per swap (TPPool._set wrapped): the promoted expert is unlocked + dropped after its upload,
#    the evicted one is locked again (background thread, off the pass path);
#  - drop_dense(): posix_fadvise DONTNEED on the model safetensors (except the PLE n-gram shards) and the ttnn weight
#    cache once the model and the MTP are built.
# The locked total is constant (every swap moves one expert in and one out); FLASH_HOSTSET_GB caps it.
import ctypes
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LOCK = os.environ.get("FLASH_HOSTSET_LOCK", "1") == "1"
CAP_GB = float(os.environ.get("FLASH_HOSTSET_GB", "24"))
THREADS = int(os.environ.get("FLASH_HOSTSET_THREADS", "1"))
RELOCK = os.environ.get("FLASH_HOSTSET_RELOCK", "1") == "1"     # re-lock evicted experts per swap (else WILLNEED only)
DENSE = os.environ.get("FLASH_HOSTSET_DENSE", "1") == "1"       # drop the dense files after the build
_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
for _f in ("mlock", "munlock", "madvise"):
    getattr(_LIBC, _f).argtypes = [ctypes.c_void_p, ctypes.c_size_t] + ([ctypes.c_int] if _f == "madvise" else [])
MADV_DONTNEED, MADV_WILLNEED = 4, 3


class HostSet:
    def __init__(self, model, ND, E):
        self.m, self.ND, self.E = model, ND, E
        self.ex = ThreadPoolExecutor(THREADS)
        self.lk = threading.Lock()
        self.locked = {}                  # (L, e) -> bytes
        self.fds = {}
        self.stats = dict(locked_gb=0.0, lock_fail=0, dropped_gb=0.0, swaps=0, lock_s=0.0)

    def _fd(self, fn):
        fd = self.fds.get(fn)
        if fd is None:
            fd = self.fds[fn] = os.open(fn, os.O_RDONLY)
        return fd

    @staticmethod
    def _row(mm, e):
        B = mm.shape[1]
        return mm[int(e)].ctypes.data, B, getattr(mm, "offset", 0) + int(e) * B

    def lock(self, L, e):
        gu, dn = self.m.experts.maps[L]
        with self.lk:
            if (L, e) in self.locked:
                return
            nb = gu.shape[1] + dn.shape[1]
            if (self.stats["locked_gb"] + nb / 1e9) > CAP_GB:
                self.stats["lock_fail"] += 1
                return
            self.locked[(L, e)] = nb
            self.stats["locked_gb"] += nb / 1e9
        for mm in (gu, dn):
            a, B, _ = self._row(mm, e)
            if LOCK:
                if _LIBC.mlock(ctypes.c_void_p(a), ctypes.c_size_t(B)) != 0:
                    with self.lk:
                        self.stats["lock_fail"] += 1
            else:
                _LIBC.madvise(ctypes.c_void_p(a), ctypes.c_size_t(B), MADV_WILLNEED)
                np.asarray(mm[int(e)])[::4096].sum()          # touch: populate now

    def drop(self, L, e):
        gu, dn = self.m.experts.maps[L]
        with self.lk:
            nb = self.locked.pop((L, e), None)
            if nb is not None:
                self.stats["locked_gb"] -= nb / 1e9
        for mm in (gu, dn):
            a, B, off = self._row(mm, e)
            if nb is not None and LOCK:
                _LIBC.munlock(ctypes.c_void_p(a), ctypes.c_size_t(B))
            _LIBC.madvise(ctypes.c_void_p(a), ctypes.c_size_t(B), MADV_DONTNEED)
            os.posix_fadvise(self._fd(mm.filename), off, B, os.POSIX_FADV_DONTNEED)
        with self.lk:
            self.stats["dropped_gb"] += (gu.shape[1] + dn.shape[1]) / 1e9

    def willneed(self, L, e):
        gu, dn = self.m.experts.maps[L]
        for mm in (gu, dn):
            a, B, _ = self._row(mm, e)
            _LIBC.madvise(ctypes.c_void_p(a), ctypes.c_size_t(B), MADV_WILLNEED)

    def install(self):
        """After the pools exist (init upload done): lock the non-resident experts, drop the resident ones; wrap _set."""
        t0 = time.time()
        jobs = []
        for L, pool in enumerate(self.m.pools):
            if pool is None:
                continue
            for e in range(self.E):
                c = e % self.ND
                if pool.slot_of[c, e] >= 0:
                    jobs.append(self.ex.submit(self.drop, L, e))
                else:
                    jobs.append(self.ex.submit(self.lock, L, e))
            self._wrap(L, pool)
        for j in jobs:
            j.result()
        self.stats["lock_s"] = round(time.time() - t0, 1)
        return self.stats

    def _wrap(self, L, pool):
        orig = getattr(pool, "_set", None)
        if orig is None:
            return  # pools without expert swapping (bsfp4: every expert resident on its card) have no promotion hook
        hs = self

        def _set(slot, experts):
            olds = [int(pool.expert_at[c, slot]) for c in range(hs.ND)]
            orig(slot, experts)                                  # the upload reads the promoted expert (locked: RAM)
            hs.stats["swaps"] += 1
            for c, e in enumerate(experts):
                e = int(e)
                if e % hs.ND == c and pool.slot_of[c, e] >= 0:
                    hs.ex.submit(hs.drop, L, e)                  # now resident: out of RAM
            for c, o in enumerate(olds):
                if o >= 0 and o % hs.ND == c and pool.slot_of[c, o] < 0:
                    if RELOCK:
                        hs.ex.submit(hs.lock, L, o)              # evicted: back into the locked set
                    else:
                        hs.ex.submit(hs.willneed, L, o)
        pool._set = _set


def drop_dense(model_dir, ple_files, extra_dirs=()):
    """posix_fadvise DONTNEED on the model safetensors except the PLE shards, and on every file of extra_dirs."""
    n = 0
    files = [p for p in Path(model_dir).glob("*.safetensors") if p.name not in ple_files]
    for d in extra_dirs:
        if d and Path(d).exists():
            files += [p for p in Path(d).rglob("*") if p.is_file()]
    for p in files:
        try:
            fd = os.open(str(p), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            n += 1
        except OSError:
            pass
    return n


_INST = None


def install(model):
    global _INST
    from flash_tp import ND
    from flash_card import E
    _INST = HostSet(model, ND, E)
    return _INST.install()


def after_build(model):
    """Once the model and the MTP are built: drop the dense files from the page cache."""
    if not DENSE:
        return 0
    from flash_card import WMAP
    md = os.environ.get("FLASH_MODEL", "/models/qwen38-flash-next")
    ple = {f for k, f in WMAP.items() if ".ngram_embedding.shard_" in k}
    from flash_tp import CACHE_TP
    return drop_dense(md, ple, extra_dirs=(str(CACHE_TP),))
