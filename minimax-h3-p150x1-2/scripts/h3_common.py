"""MiniMax H3 port (ep6/h3, device 2): shared helpers for the CPU side (reference, prep, decode).

Weights are read tensor by tensor from the HF safetensors (no full-model load: the 33B DiT and the 32B text
encoder do not fit the host's 62 GB RAM next to the other jobs).
"""
import json
import os

import torch
from safetensors import safe_open

H3_DIR = os.environ.get("H3_DIR", "/opt/llm/hf/minimax-h3")


class StWeights:
    """Lazy reader over a sharded safetensors checkpoint (index.json)."""

    def __init__(self, subdir, index_name=None):
        d = os.path.join(H3_DIR, subdir)
        if index_name is None:
            cands = [f for f in os.listdir(d) if f.endswith(".safetensors.index.json")]
            assert len(cands) == 1, cands
            index_name = cands[0]
        self.dir = d
        self.map = json.load(open(os.path.join(d, index_name)))["weight_map"]
        self._h = {}

    def _handle(self, fn):
        h = self._h.get(fn)
        if h is None:
            h = safe_open(os.path.join(self.dir, fn), framework="pt", device="cpu")
            self._h[fn] = h
        return h

    def get(self, key):
        return self._handle(self.map[key]).get_tensor(key)

    def keys(self, prefix=""):
        return [k for k in self.map if k.startswith(prefix)]

    def prefix(self, p, dtype=None):
        out = {}
        for k in self.keys(p):
            t = self.get(k)
            if dtype is not None and t.is_floating_point():
                t = t.to(dtype)
            out[k[len(p):]] = t
        return out

    def drop_cache(self):
        """fadvise DONTNEED on all shard files (keep the page cache for the other jobs' weights)."""
        for fn in set(self.map.values()):
            p = os.path.join(self.dir, fn)
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
        self._h = {}


def load_module(module, state, strict=True):
    """Materialise a meta module from a state dict (assign=True keeps the given dtype)."""
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(f"missing={missing[:8]} unexpected={unexpected[:8]}")
    return module


def to_meta(module):
    module.to("meta")


def pcc(a, b):
    a = a.detach().double().flatten()
    b = b.detach().double().flatten()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def relerr(a, b):
    a = a.detach().double()
    b = b.detach().double()
    return float((a - b).norm() / (b.norm() + 1e-30))
