# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3-Image on Blackhole p150a: shared constants, lazy safetensors loader, and PCC metrics."""
import json
import os
import torch
from safetensors import safe_open

H3IMG_DIR = os.environ.get("H3IMG_DIR", "/mnt/nvme/h3img/hf/minimax-h3-image")
H3_TE_DIR = os.environ.get("H3_TE_DIR", "/opt/llm/hf/minimax-h3/text_encoder")

# Fixed 6-step PDD sampling schedule (pdd_config.json / modular_model_index.json)
SAMPLE_SIGMAS = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]
REFERENCE_NOISE_AUG = 0.999

# Exact diffusers float32 round-trip schedule (before_denoise.py lines 679-680)
TIMESTEPS = torch.tensor([1.0 - s for s in SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
SIGMAS = torch.cat([1.0 - TIMESTEPS, torch.zeros(1, dtype=torch.float32)])
FIXED_VALS = torch.cat([TIMESTEPS, torch.tensor([REFERENCE_NOISE_AUG], dtype=torch.float32)])

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
IMAGE_TAG = 0
TEXT_TAG = 1
MODALITY_NUM = 3


class StWeights:
    """Lazy reader over a sharded (*.safetensors.index.json) OR single-file (*.safetensors) checkpoint."""

    def __init__(self, subdir, root=None, index_name=None):
        base = root or H3IMG_DIR
        d = os.path.join(base, subdir) if subdir else base
        self.dir = d
        self._h = {}
        if index_name is not None:
            self.map = json.load(open(os.path.join(d, index_name)))["weight_map"]
        else:
            idx = [f for f in os.listdir(d) if f.endswith(".safetensors.index.json")]
            if len(idx) == 1:
                self.map = json.load(open(os.path.join(d, idx[0])))["weight_map"]
            else:
                sts = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
                assert len(sts) == 1, f"Expected 1 safetensors or index in {d}, got {sts}"
                fn = sts[0]
                h = safe_open(os.path.join(d, fn), framework="pt", device="cpu")
                self._h[fn] = h
                self.map = {k: fn for k in h.keys()}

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
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if strict and (missing or unexpected):
        raise RuntimeError(f"missing={missing[:8]} unexpected={unexpected[:8]}")
    return module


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
