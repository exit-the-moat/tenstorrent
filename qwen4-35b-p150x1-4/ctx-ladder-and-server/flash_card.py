# flash1: Qwen3.8-Flash-Next (qwen4_exp) on Tenstorrent, phase 1 (single stream, decode-step path).
# Card: Gated Residual blocks, GDN (qwen36 module, sigmoid output gate), attention (qwen36 concat path; exact QSA
# for <= 2,051 tokens), shared expert, final mixer, LM head. Host: embedding, PLE (n-gram rows from the
# safetensors shards by mmap), router + routed experts (CPU lane, AVX2 kernel on the converted bfp tiles).
# Expert tiers come later (slot pool on the cards); here every routed expert is computed by the CPU from the
# page cache of the NVMe store, which is the "first correct token" baseline.
import json, math, os, struct, time
from pathlib import Path
import numpy as np
import torch
import ttnn

import bfp

from flash_cfg import MD, NL, PLE_LAYERS
from flash_cfg import HC_W, HC_PAD, HC_ZW, HC_LOWRANK, SH_PAD, GDN_QD, GDN_VD, GDN_KH, GDN_VH, GDN_DK, GDN_DV, NH, NKV, HD
_OUT_ROOT = os.environ.get("Q4_CACHE_DIR", "/out")
CONV = os.environ.get("FLASH_CONV", f"{_OUT_ROOT}/conv")
CACHE = Path(os.environ.get("FLASH_TTCACHE", f"{_OUT_ROOT}/ttcache"))
PFX = "model.language_model."
PLE_FAST_Q4 = os.environ.get("Q4_PLE_FAST", "1") == "1"   # ep2h lever: LUT + readahead row fetch (default on, ep2i)
from flash_cfg import H, HC, I, E, K

_cfg = json.load(open(f"{MD}/config.json"))["text_config"]
WMAP = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
LAYER_TYPES = _cfg["layer_types"]
EPS = _cfg["rms_norm_eps"]
EOS = _cfg["eos_token_id"]


def hf(names):
    """full checkpoint keys -> dict of torch tensors (bf16)."""
    from safetensors import safe_open
    byf = {}
    for n in names:
        byf.setdefault(WMAP[n], []).append(n)
    out = {}
    for f, ns in byf.items():
        with safe_open(f"{MD}/{f}", framework="pt") as fh:
            for n in ns:
                out[n] = fh.get_tensor(n)
    from wload import FP8_DTYPES, load_bf16          # FP8 checkpoints (Qwen4): dequantise to BF16 here
    def _get(k):
        with safe_open(f"{MD}/{WMAP[k]}", framework="pt") as fh:
            return fh.get_tensor(k)
    for n in names:
        if out[n].dtype in FP8_DTYPES:
            out[n] = load_bf16(_get, n)
    return out


# ---- GDN: sigmoid output gate instead of qwen36's SiLU (Qwen4ExpTextRMSNormGated, output_gate_type=sigmoid) ----
import models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_deltanet as _gdn_mod


def _rms_norm_gated_sigmoid(x, gate, weight, eps=1e-5, memory_config=None):
    mc = memory_config
    x_normed = ttnn.rms_norm(x, weight=weight, epsilon=eps, memory_config=mc)
    return ttnn.multiply(x_normed, ttnn.sigmoid(gate, memory_config=mc), memory_config=mc)


_gdn_mod.rms_norm_gated_ttnn = _rms_norm_gated_sigmoid
os.environ.pop("QWEN36_GDN_DECODE_NOCLIP", None)

from models.demos.blackhole.qwen36.tt.gdn import GDNConfig, Qwen36GatedDeltaNet
from models.demos.blackhole.qwen36.tt.attention import AttentionConfig, Qwen36GatedAttention
from models.demos.blackhole.qwen36.tt.rope import compute_rope_freqs

HIFI = None
PFL_ON = [False]        # worker pfl: prefill-only math fidelity override (PFL_FID)
_PFL = {}


def ckc():
    global HIFI
    if PFL_ON[0] and os.environ.get("PFL_FID"):
        f = os.environ["PFL_FID"]
        if f not in _PFL:
            _PFL[f] = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, f), fp32_dest_acc_en=True, packer_l1_acc=False)
        return _PFL[f]
    if HIFI is None:
        HIFI = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
    return HIFI


def up(dev, t, dtype=ttnn.bfloat16, cache=None):
    return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG, cache_file_name=str(cache) if cache else None)


import mmcfg
mmcfg.patch_module(_gdn_mod)
import models.experimental.gated_attention_gated_deltanet.tt.ttnn_gated_attention as _attn_mod
mmcfg.patch_module(_attn_mod)


class GatedResidual:
    """Qwen4ExpTextGatedResidual on the card; the hyper state is [1, 4, 1, 2560] (stream on dim 1). The matmuls run
    on the flat 10240 vector (reshape is a 7 us view-like op) with swept 1-D configs: down + inject logits fused into
    one [10240, 352] matmul, up [320, 10240] (bmm form was 2 x 126 us)."""

    def __init__(self, dev, sd, prefix, cdir, combine=True, E4=None):
        nw = sd[f"{prefix}.hc_norm.weight"].float().view(HC, H) + 1.0                 # (1 + w), per stream
        self.nw = up(dev, nw.view(1, HC, 1, H).to(torch.bfloat16), cache=cdir / f"{prefix}.nw1")
        wd = sd[f"{prefix}.input_mix_weight_down.weight"].T                            # [10240, 320], row = g*2560 + d
        self.combine = combine
        if combine:
            wi = sd[f"{prefix}.block_inject_weight.weight"].T                          # [10240, 4]
            wdi = torch.cat([wd, torch.nn.functional.pad(wi, (0, HC_PAD - HC))], dim=1)    # [10240, 352]
        else:
            wdi = wd
        self.ncols = wdi.shape[1]
        self.wdi = up(dev, wdi, ttnn.bfloat8_b, cdir / f"{prefix}.wdi_flat")
        self.wu = up(dev, sd[f"{prefix}.input_mix_weight_up.weight"].T, ttnn.bfloat8_b, cdir / f"{prefix}.wu_flat")   # [320, 10240]
        self.E4 = E4

    def __call__(self, h):
        if os.environ.get("FLASH_HC_FUSED", "1") == "1":                # fused HC mix (fl_hc, flash2)
            import fl_hc
            return fl_hc.get(self, h.device())(h)
        c = ckc()
        hn = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS), self.nw)                    # [1,4,1,2560]
        zl = mmcfg.mm(ttnn.reshape(hn, (1, 1, 1, HC * H)), self.wdi, compute_kernel_config=c)
        z = zl if not self.combine else ttnn.slice(zl, [0, 0, 0, 0], [1, 1, 1, HC_LOWRANK])
        z = ttnn.silu(ttnn.multiply(z, 1.0 / HC))
        g = ttnn.sigmoid(mmcfg.mm(z, self.wu, compute_kernel_config=c))                # [1,1,1,10240]
        g = ttnn.reshape(g, (1, HC, 1, H))
        mixed = ttnn.multiply(ttnn.sum(ttnn.multiply(g, hn), dim=1, keepdim=True), 1.0 / HC)   # [1,1,1,2560]
        if not self.combine:
            return mixed, None
        l = ttnn.slice(zl, [0, 0, 0, HC_LOWRANK], [1, 1, 1, HC_ZW])                              # [1,1,1,32]
        inj = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(l, 1.0 / HC)), 2.0)
        injb = ttnn.matmul(ttnn.repeat(inj, ttnn.Shape([1, HC, 1, 1])), self.E4, compute_kernel_config=c)   # [1,4,1,2560]
        return mixed, injb

    @staticmethod
    def inject(h, injb, out):
        """h + inj_j * out for every stream j."""
        if os.environ.get("Q4_TO4", "1") == "1":   # pb14 lever 4: one addcmul instead of multiply + add
            return ttnn.addcmul(h, injb, out, value=1.0)
        if os.environ.get("G3A_INJ", "0") == "1":                    # G3a-1: broadcast out over the streams (no repeat)
            return ttnn.add(h, ttnn.multiply(injb, out))
        if os.environ.get("Q4_TO1", "1") == "1":   # pb13 lever 1: broadcast out over the streams (no repeat program)
            return ttnn.add(h, ttnn.multiply(injb, out))
        return ttnn.add(h, ttnn.multiply(injb, ttnn.repeat(out, ttnn.Shape([1, HC, 1, 1]))))


class SharedExpert:
    """gate | up | shared-expert-gate fused into one [2560, 1344] matmul, down [640, 2560]."""

    def __init__(self, dev, sd, p, cdir, E1):
        g = sd[f"{p}.mlp.shared_expert.gate_proj.weight"].T
        u = sd[f"{p}.mlp.shared_expert.up_proj.weight"].T
        sg = sd[f"{p}.mlp.shared_expert_gate.weight"].T                                # [2560, 1]
        f = torch.cat([g, u, torch.nn.functional.pad(sg, (0, SH_PAD - 1))], dim=1)             # [2560, 1344], col 1280 = gate
        self.f = up(dev, f, ttnn.bfloat8_b, cdir / "sh.fused1344")
        self.d = up(dev, sd[f"{p}.mlp.shared_expert.down_proj.weight"].T, ttnn.bfloat8_b, cdir / "sh.d")
        self.E1 = E1                                                                   # row 0 = ones: broadcast a scalar

    def __call__(self, x):
        c = ckc()
        M = x.shape[-2]
        y = mmcfg.mm(x, self.f, compute_kernel_config=c)                               # [1,1,M,1344]
        a = ttnn.multiply(ttnn.silu(ttnn.slice(y, [0, 0, 0, 0], [1, 1, M, I])), ttnn.slice(y, [0, 0, 0, I], [1, 1, M, 2 * I]))
        o = mmcfg.mm(a, self.d, compute_kernel_config=c)
        s = ttnn.sigmoid(ttnn.slice(y, [0, 0, 0, 2 * I], [1, 1, M, 2 * I + 32]))       # col 0 = gate, rest unused
        s = ttnn.matmul(s, self.E1, compute_kernel_config=c)                           # [1,1,1,2560]
        return ttnn.multiply(o, s)


class HostExperts:
    """Router + routed experts on the CPU. Expert bytes: mmap of the converted store (page cache)."""

    def __init__(self, fmt="4/4"):
        fmt_path = f"{CONV}/FORMATS.json"
        if not os.path.exists(fmt_path):
            self.gk = self.dk = ""
            self.gfmt = self.dfmt = 4
            self.maps = [None] * NL
            self.router = [None] * NL
            self.stats = np.zeros((NL, E), np.int64)
            return
        fm = json.load(open(fmt_path))[fmt]
        self.gk, self.dk = fm["gate_up"], fm["down"]
        self.gfmt, self.dfmt = int(self.gk[2:]), int(self.dk[2:])
        self.maps = []
        for L in range(NL):
            man = json.load(open(f"{CONV}/L{L:02d}.manifest.json"))
            mg, md = man[self.gk], man[self.dk]
            self.maps.append((np.memmap(f"{CONV}/{mg['file']}", np.uint8, "r").reshape(E, mg["bytes_per_expert"]),
                              np.memmap(f"{CONV}/{md['file']}", np.uint8, "r").reshape(E, md["bytes_per_expert"])))
        self.router = [None] * NL
        self.stats = np.zeros((NL, E), np.int64)

    def load_router(self, L, w):
        self.router[L] = w.float().numpy()                                             # [512, 2560]

    def route(self, L, x):
        return self.route_logits(self.router[L] @ x)

    @staticmethod
    def route_logits(logits):
        p = np.exp(logits - logits.max()); p /= p.sum()
        idx = np.argpartition(-p, K)[:K]
        idx = idx[np.argsort(-p[idx])]
        w = p[idx] / p[idx].sum()
        return idx, w.astype(np.float32)

    def __call__(self, L, x):
        idx, w = self.route(L, x)
        self.stats[L, idx] += 1
        gu, dn = self.maps[L]
        y = bfp.experts([gu[e] for e in idx], self.gfmt, [dn[e] for e in idx], self.dfmt, w, H, I, x)
        return y, idx, w


class HostPLE:
    """Qwen4ExpTextPLELayer for one decode row on the host (fp32 math, bf16 weights/inputs as in the reference)."""

    def __init__(self, L):
        p = f"{PFX}layers.{L}.ple."
        sd = hf([k for k in WMAP if k.startswith(p) and ".ngram_embedding.shard_" not in k])
        g = lambda n: sd[p + n].float()
        self.key_proj, self.value_proj = g("key_proj.weight"), g("value_proj.weight")
        self.nk, self.nq, self.nc = g("norm_key.weight"), g("norm_query.weight"), g("norm_conv.weight")
        self.conv = g("conv1d.weight")[:, 0, :]                                        # [10240, 4]
        self.mult = sd[p + "ple_embedding.layer_multipliers"].long()
        self.vs = sd[p + "ple_embedding.ngram_heads_vocab_sizes"].long()
        self.off = sd[p + "ple_embedding.ngram_heads_offsets"].long()
        base = p + "ple_embedding.ngram_embedding.shard_"
        names = sorted([k for k in WMAP if k.startswith(base)], key=lambda k: int(k[len(base):].split(".")[0]))
        self.maps, hdrs = [], {}
        for n in names:
            f = f"{MD}/{WMAP[n]}"
            if f not in hdrs:
                with open(f, "rb") as fh:
                    ln = struct.unpack("<Q", fh.read(8))[0]
                    hdrs[f] = (8 + ln, json.loads(fh.read(ln)))
            b0, hd = hdrs[f]
            rows, dim = hd[n]["shape"]
            self.fp8 = hd[n]["dtype"] == "F8_E4M3"             # Qwen4 FP8 checkpoint: 1-byte rows, scaled per table
            self.raw_dtype = np.uint8 if self.fp8 else np.uint16
            self.maps.append(np.memmap(f, self.raw_dtype, "r", offset=b0 + hd[n]["data_offsets"][0], shape=(rows, dim)))
            if f not in getattr(self, "_fds", {}):
                self._fds = getattr(self, "_fds", {}); self._fds[f] = os.open(f, os.O_RDONLY)
            self.shard_io = getattr(self, "shard_io", []) + [(self._fds[f], b0 + hd[n]["data_offsets"][0])]
        self.scale = float(sd[p + "ple_embedding.ngram_embedding.weight_scale"].float()) if self.fp8 else 1.0
        self.rows = self.maps[0].shape[0]
        self.reset()

    def reset(self):
        self.hist = []                       # token history (for the n-gram hash with EOS segment resets)
        self.cbuf = torch.zeros(9, HC * H)   # last (k-1)*dilation = 9 rows of the normalised gated value
        self._f_last_eos = -1
        self._f_seen = 0

    @staticmethod
    def gnorm(x, w):
        xs = x.view(HC, H)
        return (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS)).view(-1) * (1.0 + w)

    def ngram_ids(self):
        h = self.hist
        seg_start = 0
        for i in range(len(h) - 1, -1, -1):
            if i < len(h) - 1 and h[i] == EOS:
                seg_start = i + 1
                break
        t = len(h) - 1
        sh = [h[t - s] if t - s >= seg_start else EOS for s in range(3)]
        ids = []
        for n in (2, 3):
            mixed = sh[0] * int(self.mult[0])
            for p in range(1, n):
                mixed ^= sh[p] * int(self.mult[p])
            mixed = (mixed + (1 << 63)) % (1 << 64) - (1 << 63)
            for hd in range((n - 2) * 8, (n - 1) * 8):
                ids.append(int(np.remainder(np.int64(mixed), np.int64(self.vs[hd]))) + int(self.off[hd]))
        return ids

    def _decode(self, raw):
        """Raw table rows (uint16 bf16 bits, or uint8 FP8 e4m3 with the table scale) -> float tensor of BF16 values."""
        if self.fp8:
            t = torch.from_numpy(np.ascontiguousarray(raw)).view(torch.float8_e4m3fn).float() * self.scale
            return t.to(torch.bfloat16).float()
        return torch.from_numpy(np.ascontiguousarray(raw).view(np.int16)).view(torch.bfloat16).float()

    def fetch_rows(self, ids):
        """Rows of the n-gram table for global ids, read with parallel preads (the table is 102 GB on the NVMe;
        a prefill chunk needs 16 random 320-byte rows per token)."""
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self, "_pool"):
            self._pool = ThreadPoolExecutor(32)
        rb = self.maps[0].shape[1] * self.maps[0].itemsize

        def rd(i):
            fd, base = self.shard_io[i // self.rows]
            return os.pread(fd, rb, base + (i % self.rows) * rb)
        bufs = list(self._pool.map(rd, ids, chunksize=64))
        a = np.frombuffer(b"".join(bufs), dtype=self.raw_dtype).reshape(len(ids), -1)
        return self._decode(a)

    def ngram_rows(self):
        h = self.hist
        # tokens at shift 0,1,2 within the current EOS segment; EOS before the segment start / sequence start
        seg_start = 0
        for i in range(len(h) - 1, -1, -1):
            if i < len(h) - 1 and h[i] == EOS:
                seg_start = i + 1
                break
        t = len(h) - 1
        sh = [h[t - s] if t - s >= seg_start else EOS for s in range(3)]
        ids = []
        for n in (2, 3):
            mixed = sh[0] * int(self.mult[0])
            for p in range(1, n):
                mixed ^= sh[p] * int(self.mult[p])
            mixed = (mixed + (1 << 63)) % (1 << 64) - (1 << 63)        # int64 wrap like torch
            for hd in range((n - 2) * 8, (n - 1) * 8):
                ids.append(int(np.remainder(np.int64(mixed), np.int64(self.vs[hd]))) + int(self.off[hd]))
        rows = np.stack([self.maps[i // self.rows][i % self.rows] for i in ids])        # [16, 160] bf16 bits
        return self._decode(rows).reshape(-1)   # [2560]

    def embed_rows(self, token):
        """Append the token and return its n-gram embedding [2560] (bf16 values as float)."""
        self.hist.append(int(token))
        return self.ngram_rows().to(torch.bfloat16).float()

    def finish(self, key_raw, val, hyper):
        """key_raw = key_proj(emb) [10240], val = value_proj(emb) [2560] (from the card), hyper [10240] (layer-1
        input). Returns the PLE delta [10240]."""
        key = self.gnorm(key_raw.to(torch.bfloat16).float(), self.nk).to(torch.bfloat16).float()
        val = val.to(torch.bfloat16).float()
        q = self.gnorm(hyper, self.nq).to(torch.bfloat16).float()
        gate = (key.view(HC, H) * q.view(HC, H)).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.view(1, H)).to(torch.bfloat16).float().view(-1)   # [10240]
        gvn = self.gnorm(gv, self.nc).to(torch.bfloat16).float()
        hist = torch.cat([self.cbuf, gvn.view(1, -1)])                                 # rows t-9 .. t
        self.cbuf = hist[1:]
        taps = hist[[0, 3, 6, 9]]                                                      # dilation 3, kernel 4
        conv = (taps.T * self.conv).sum(-1)
        return (gv + torch.nn.functional.silu(conv).to(torch.bfloat16).float())

    @staticmethod
    def gnorm_rows(x, w):
        xs = x.view(-1, HC, H)
        return (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + EPS)).view(x.shape[0], -1) * (1.0 + w)

    def ngram_ids_batch(self, tokens):
        """Vectorised ngram_ids for several appended tokens (same ids as calling ngram_ids after each append):
        EOS segment resets, int64 wrap of the XOR-mixed products (uint64 arithmetic keeps the low 64 bits)."""
        n0 = len(self.hist)
        if not hasattr(self, "_eos_seen") or self._eos_seen[0] > n0:
            self._eos_seen = (0, -1)
        k, le = self._eos_seen                                   # hist[:k] scanned, last EOS index there
        for i in range(k, n0):
            if self.hist[i] == EOS:
                le = i
        prev = self.hist[max(0, n0 - 2):n0]
        w = np.array(prev + [int(t) for t in tokens], dtype=np.int64)        # positions n0-len(prev) ..
        base = n0 - len(prev)
        pos = base + np.arange(len(w))
        e = np.where(w == EOS, pos, -1)
        cx = np.concatenate([[-1], np.maximum.accumulate(e)[:-1]])          # last EOS at window index < j
        last_before = np.maximum(cx, le)                         # only used for new tokens (position >= n0 > le)
        seg = last_before + 1
        j = np.arange(len(prev), len(w))                          # window indices of the new tokens
        t = pos[j]
        sh = []
        for s_ in range(3):
            src = j - s_
            ok = (t - s_) >= seg[j]
            sh.append(np.where(ok, w[np.clip(src, 0, None)], EOS).astype(np.uint64))
        mult = [np.uint64(int(x) & 0xFFFFFFFFFFFFFFFF) for x in self.mult[:3].tolist()]
        out = np.empty((len(tokens), 16), np.int64)
        with np.errstate(over="ignore"):
            for n in (2, 3):
                mixed = sh[0] * mult[0]
                for q in range(1, n):
                    mixed = mixed ^ (sh[q] * mult[q])
                mixed = mixed.view(np.int64)
                for hd in range((n - 2) * 8, (n - 1) * 8):
                    out[:, hd] = np.remainder(mixed, np.int64(int(self.vs[hd]))) + int(self.off[hd])
        self.hist.extend(int(x) for x in tokens)
        self._eos_seen = (n0, le)
        return out.reshape(-1)

    def fetch_rows_lut(self, ids):
        """ep2h (Q4_PLE_FAST=1): the n-gram rows with one serial pread each, after posix_fadvise(WILLNEED) on every
        row's range (the kernel queues the cold reads at once, so they overlap). FP8 bytes -> bf16 values through a
        256-entry table built with the same torch ops as _decode, so the values are bit-identical to fetch_rows_fast."""
        assert self.fp8
        if getattr(self, "_lut", None) is None:
            self._lut = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * self.scale
                         ).to(torch.bfloat16).float().numpy()
        rb = self.maps[0].shape[1] * self.maps[0].itemsize
        loc = []
        for g in ids:
            g = int(g)
            fd, b = self.shard_io[g // self.rows]
            loc.append((fd, b + (g % self.rows) * rb))
        for fd, o in loc:
            os.posix_fadvise(fd, o, rb, os.POSIX_FADV_WILLNEED)
        out = np.empty((len(loc), rb), np.uint8)
        for i, (fd, o) in enumerate(loc):
            out[i] = np.frombuffer(os.pread(fd, rb, o), np.uint8)
        return torch.from_numpy(self._lut[out])

    def fetch_rows_fast(self, ids):
        """Batched preads: 32 workers, each a contiguous slice of the (offset-sorted) ids, into one array."""
        from concurrent.futures import ThreadPoolExecutor
        if not hasattr(self, "_pool"):
            self._pool = ThreadPoolExecutor(32)
        ids = np.asarray(ids, np.int64)
        rb = self.maps[0].shape[1] * self.maps[0].itemsize
        out = np.empty((len(ids), self.maps[0].shape[1]), self.raw_dtype)
        order = np.argsort(ids, kind="stable")
        parts = np.array_split(order, 32)

        def work(ix):
            for i in ix:
                g = int(ids[i]); fd, b = self.shard_io[g // self.rows]
                out[i] = np.frombuffer(os.pread(fd, rb, b + (g % self.rows) * rb), self.raw_dtype)
        list(self._pool.map(work, parts))
        return self._decode(out)

    def embed_rows_batch_u8(self, tokens):
        """Append several tokens; returns raw uint8 n-gram embeddings [n, H] (for PFL_PLE_U8=1)."""
        import pf_fast_c
        if os.environ.get("PFL_PLE_C_FAST", "0") == "1":
            return pf_fast_c.ple_ngram_fetch_u8(self, tokens, EOS)
        return pf_fast_c.ple_fetch_u8(self, self.ngram_ids_batch(tokens)).reshape(len(tokens), -1)

    def embed_rows_batch(self, tokens):
        """Append several tokens; returns their n-gram embeddings [n, 2560]."""
        if os.environ.get("PFL_PLE_U8", "0") == "1" and os.environ.get("PFL_PLE_FAST", "0") == "1" and self.fp8 and len(tokens) >= 32:
            return self.embed_rows_batch_u8(tokens)
        if os.environ.get("PFL_PLE_FAST", "0") == "1" and self.fp8 and len(tokens) >= 8:
            import pf_fast_c
            return pf_fast_c.ple_fetch_bf16(self, self.ngram_ids_batch(tokens)).reshape(len(tokens), -1)
        if PLE_FAST_Q4:
            return self.fetch_rows_lut(self.ngram_ids_batch(tokens)).reshape(len(tokens), -1).to(torch.bfloat16).float()
        if os.environ.get("PLE_FAST", "1") == "1":
            return self.fetch_rows_fast(self.ngram_ids_batch(tokens)).reshape(len(tokens), -1).to(torch.bfloat16).float()
        ids = []
        for t in tokens:
            self.hist.append(int(t))
            ids.extend(self.ngram_ids())
        return self.fetch_rows(ids).reshape(len(tokens), -1).to(torch.bfloat16).float()

    def ngram_ids_one(self, token):
        """Q4_PLE_OVL: pure-Python O(1) single-token n-gram ids (bit-identical to ngram_ids_batch([token]))."""
        tok = int(token)
        h = self.hist
        n = len(h)
        if not hasattr(self, "_f_last_eos") or self._f_seen > n:
            le = -1
            for i in range(n - 1, -1, -1):
                if h[i] == EOS:
                    le = i
                    break
            self._f_last_eos = le
            self._f_seen = n
        else:
            for i in range(self._f_seen, n):
                if h[i] == EOS:
                    self._f_last_eos = i
            self._f_seen = n
        seg = self._f_last_eos + 1
        t0 = tok
        t1 = h[n - 1] if (n - 1) >= seg else EOS
        t2 = h[n - 2] if (n - 2) >= seg else EOS
        h.append(tok)
        self._f_seen = n + 1
        if tok == EOS:
            self._f_last_eos = n
        if not hasattr(self, "_f_mult"):
            self._f_mult = [int(x) & 0xFFFFFFFFFFFFFFFF for x in self.mult[:3].tolist()]
            self._f_vs = [int(x) for x in self.vs.tolist()]
            self._f_off = [int(x) for x in self.off.tolist()]
        m0, m1, m2 = self._f_mult
        vs, off = self._f_vs, self._f_off
        mask, sign = 0xFFFFFFFFFFFFFFFF, 1 << 63
        x0 = (t0 * m0) & mask
        mix2 = x0 ^ ((t1 * m1) & mask)
        if mix2 >= sign:
            mix2 -= 1 << 64
        mix3 = (mix2 & mask) ^ ((t2 * m2) & mask)
        if mix3 >= sign:
            mix3 -= 1 << 64
        ids = [0] * 16
        for hd in range(8):
            ids[hd] = (mix2 % vs[hd]) + off[hd]
        for hd in range(8, 16):
            ids[hd] = (mix3 % vs[hd]) + off[hd]
        return ids

    def _embed_c_ram_u16(self, tokens, out_u16):
        self._ensure_c_ple()
        n = len(tokens)
        h = self.hist
        nh = len(h)
        if not hasattr(self, "_f_last_eos") or self._f_seen > nh:
            le = -1
            for i_h in range(nh - 1, -1, -1):
                if h[i_h] == EOS:
                    le = i_h
                    break
            self._f_last_eos = le
            self._f_seen = nh
        else:
            for i_h in range(self._f_seen, nh):
                if h[i_h] == EOS:
                    self._f_last_eos = i_h
            self._f_seen = nh
        seg = self._f_last_eos + 1
        t1_i = h[nh - 1] if (nh - 1) >= seg else EOS
        t2_i = h[nh - 2] if (nh - 2) >= seg else EOS
        tok_arr = getattr(self, "_c_tok_arr", None)
        if tok_arr is None or tok_arr.size < n:
            tok_arr = self._c_tok_arr = np.empty(max(32, n), dtype=np.int64)
        for idx_t, tk_v in enumerate(tokens):
            iv = int(tk_v)
            tok_arr[idx_t] = iv
            h.append(iv)
            if iv == EOS:
                self._f_last_eos = nh + idx_t
        self._f_seen = len(h)
        self._c_ple.ple_mmap_gather_u16(
            n, tok_arr.ctypes.data, t1_i, t2_i,
            self._c_mult.ctypes.data, self._c_vs.ctypes.data, self._c_off.ctypes.data,
            self._c_ptrs.ctypes.data, self._c_fds.ctypes.data, self._c_bases.ctypes.data,
            self._n_ram_shards, self.rows, self._rb,
            self._lut_u16.ctypes.data, out_u16.ctypes.data, 1,
        )

    def embed_into_u16(self, token, out_u16):
        """Q4_PLE_OVL: decode single-token PLE embedding directly into pre-allocated uint16 (bf16 bit) buffer
        [1, 1, 1, H] (4 KB), zero allocations, bit-identical to embed_rows_batch([token]).to(torch.bfloat16)."""
        if not self.fp8:
            er = self.embed_rows_batch([token]).reshape(-1).to(torch.bfloat16)
            out_u16.reshape(-1)[:] = er.view(torch.uint16).numpy()
            return
        if os.environ.get("Q4_PLE_RAM_CACHE", "0") == "1":
            self._embed_c_ram_u16([int(token)], out_u16)
            return
        if not hasattr(self, "_lut_u16"):
            bf = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * self.scale).to(torch.bfloat16)
            self._lut_u16 = bf.view(torch.uint16).numpy().copy()
            self._rb = self.maps[0].shape[1] * self.maps[0].itemsize
            self._raw_buf = np.empty((16, self._rb), dtype=np.uint8)
        ids = self.ngram_ids_one(token)
        rb, rows, sio = self._rb, self.rows, self.shard_io
        loc = []
        for g in ids:
            fd, b = sio[g // rows]
            loc.append((fd, b + (g % rows) * rb))
        for fd, o in loc:
            os.posix_fadvise(fd, o, rb, os.POSIX_FADV_WILLNEED)
        raw = self._raw_buf
        for i, (fd, o) in enumerate(loc):
            raw[i] = np.frombuffer(os.pread(fd, rb, o), np.uint8)
        np.take(self._lut_u16, raw, out=out_u16.reshape(16, rb))

    def warm_ram_cache(self, keep_free_mb=None):
        """Q4_PLE_RAM_CACHE=1: sequentially pre-fault HostPLE mmap shards into RAM page cache keeping MemAvailable >= keep_free_mb."""
        if not self.fp8 or getattr(self, "_ram_warmed", False):
            return
        if keep_free_mb is None:
            keep_free_mb = int(os.environ.get("Q4_PLE_RAM_KEEP_MB", "6144"))
        self._ensure_c_ple()
        avail_kb = 0
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    avail_kb = int(ln.split()[1])
                    break
        avail_mb = avail_kb // 1024
        sh_mb = max(1, self.maps[0].nbytes // (1024 * 1024))
        n_want = max(0, min(len(self.maps), (avail_mb - keep_free_mb) // sh_mb))
        sink = np.zeros(1, dtype=np.uint64)
        for i in range(n_want):
            self._c_ple.ple_prefault_shard(self.maps[i].ctypes.data, self.maps[i].nbytes, sink.ctypes.data)
        self._n_ram_shards = n_want
        self._ram_warmed = True
        print(f"[LEVER PLE_RAM_CACHE active] pre-faulted {n_want}/{len(self.maps)} PLE shards ({n_want*sh_mb/1024:.2f} GB, MemAvail={avail_mb/1024:.1f} GB)", flush=True)

    def _ensure_c_ple(self):
        if hasattr(self, "_c_ple"):
            return
        import ctypes, subprocess
        d_here = os.path.dirname(os.path.abspath(__file__))
        so_p = os.path.join(d_here, "libple_fast.so")
        if not os.path.exists(so_p):
            c_p = os.path.join(d_here, "ple_fast.c")
            if not os.access(d_here, os.W_OK):
                so_p = "/tmp/libple_fast.so"
            if not os.path.exists(so_p) and os.path.exists(c_p):
                subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-pthread", "-shared", "-fPIC", c_p, "-o", so_p])
        lib = ctypes.CDLL(so_p)
        lib.ple_pool_init(8)
        lib.ple_mmap_gather_u16.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.ple_prefault_shard.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        if not hasattr(self, "_lut_u16"):
            bf = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * self.scale).to(torch.bfloat16)
            self._lut_u16 = bf.view(torch.uint16).numpy().copy()
            self._rb = self.maps[0].shape[1] * self.maps[0].itemsize
        self._c_mult = np.array([int(x) & 0xFFFFFFFFFFFFFFFF for x in self.mult[:3].tolist()], dtype=np.uint64)
        self._c_vs = np.array([int(x) for x in self.vs.tolist()], dtype=np.int64)
        self._c_off = np.array([int(x) for x in self.off.tolist()], dtype=np.int64)
        self._c_ptrs = np.array([m.ctypes.data for m in self.maps], dtype=np.uint64)
        self._c_fds = np.array([fd for fd, _ in self.shard_io], dtype=np.int32)
        self._c_bases = np.array([b for _, b in self.shard_io], dtype=np.int64)
        self._n_ram_shards = getattr(self, "_n_ram_shards", 0)
        self._c_ple = lib

    def embed_batch_into_u16(self, tokens, out_u16):
        """Q4_DF2_PLE_FAST=1: zero-alloc batched n-gram PLE decode directly into pre-allocated uint16 (bf16 bit)
        buffer [1, 1, R, H] via batched fadvise(WILLNEED) + memmap + u16 LUT. Bit-identical to
        embed_rows_batch(tokens).to(torch.bfloat16) without ThreadPoolExecutor(32) overhead (~0.37ms warm / 1.18ms cold vs 2.35ms)."""
        n = len(tokens)
        if not self.fp8:
            er = self.embed_rows_batch(tokens).to(torch.bfloat16)
            out_u16.reshape(-1)[:] = er.view(torch.uint16).reshape(-1).numpy()
            return
        if os.environ.get("Q4_PLE_RAM_CACHE", "0") == "1":
            self._embed_c_ram_u16(tokens, out_u16)
            return
        if not hasattr(self, "_lut_u16"):
            bf = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * self.scale).to(torch.bfloat16)
            self._lut_u16 = bf.view(torch.uint16).numpy().copy()
            self._rb = self.maps[0].shape[1] * self.maps[0].itemsize
        nrows = n * 16
        rb = self._rb
        raw = getattr(self, "_raw_buf_batch", None)
        if raw is None or raw.shape != (nrows, rb):
            raw = np.empty((nrows, rb), dtype=np.uint8)
            self._raw_buf_batch = raw
        ids = []
        for tok in tokens:
            ids.extend(self.ngram_ids_one(tok))
        rows_sh, sio, maps = self.rows, self.shard_io, self.maps
        for g in ids:
            fd, b = sio[g // rows_sh]
            os.posix_fadvise(fd, b + (g % rows_sh) * rb, rb, os.POSIX_FADV_WILLNEED)
        for i, g in enumerate(ids):
            raw[i] = maps[g // rows_sh][g % rows_sh]
        np.take(self._lut_u16, raw, out=out_u16.reshape(nrows, rb))

    def finish_rows(self, key_raw, val, hyper):
        """Batched finish over n consecutive rows (prefill): key_raw [n,10240], val [n,2560], hyper [n,10240]."""
        n = key_raw.shape[0]
        key = self.gnorm_rows(key_raw.to(torch.bfloat16).float(), self.nk).to(torch.bfloat16).float()
        val = val.to(torch.bfloat16).float()
        q = self.gnorm_rows(hyper, self.nq).to(torch.bfloat16).float()
        gate = (key.view(n, HC, H) * q.view(n, HC, H)).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.view(n, 1, H)).to(torch.bfloat16).float().view(n, -1)
        gvn = self.gnorm_rows(gv, self.nc).to(torch.bfloat16).float()
        hist = torch.cat([self.cbuf, gvn])                                             # 9 history rows + n
        self.cbuf = hist[-9:]
        conv = sum(hist[3 * k: 3 * k + n] * self.conv[:, k] for k in range(4))
        return gv + torch.nn.functional.silu(conv).to(torch.bfloat16).float()

    def __call__(self, token, hyper):
        """Host-only path (slow matvecs; the stage computes the two projections on the card)."""
        emb = self.embed_rows(token)
        return self.finish(self.key_proj @ emb, self.value_proj @ emb, hyper)


class FlashModel:
    def __init__(self, dev, layers=NL, log=print, fmt="4/4"):
        self.dev, self.nl, self.log = dev, layers, log
        # D3a debug taps: layer ids whose hidden (the next layer's mixed input) is kept
        self.taps = tuple(int(x) for x in os.environ.get("FLASH_TAPS", "").split(",") if x.strip())
        t0 = time.time()
        E4 = torch.zeros(1, HC, HC_PAD, H)
        for j in range(HC):
            E4[0, j, j, :] = 1.0
        self.E4 = up(dev, E4, cache=CACHE / "E4")
        E1 = torch.zeros(HC_PAD, H); E1[0] = 1.0
        self.E1 = up(dev, E1, cache=CACHE / "E1")
        self.experts = HostExperts(fmt)
        self.layers = []
        gcfg = GDNConfig(num_heads=GDN_KH, num_v_heads=GDN_VH, head_k_dim=GDN_DK, head_v_dim=GDN_DV, conv_kernel_size=4, norm_eps=EPS,
                         q_dim=GDN_QD, k_dim=GDN_QD, v_dim=GDN_VD)
        acfg = AttentionConfig(num_heads=NH, num_kv_heads=NKV, head_dim=HD, norm_eps=EPS, max_seq_len=4096)
        for L in range(layers):
            p = f"{PFX}layers.{L}"
            names = [k for k in WMAP if k.startswith(p + ".") and ".experts." not in k and ".ple." not in k]
            sd = {k: v for k, v in hf(names).items()}
            cdir = CACHE / f"L{L:02d}"
            cdir.mkdir(parents=True, exist_ok=True)
            lay = dict(type=LAYER_TYPES[L])
            lay["gra"] = GatedResidual(dev, sd, f"{p}.attn_hyper_connection", cdir, E4=self.E4)
            lay["grm"] = GatedResidual(dev, sd, f"{p}.mlp_hyper_connection", cdir, E4=self.E4)
            if LAYER_TYPES[L] == "linear_attention":
                la = f"{p}.linear_attn."
                conv = sd[la + "conv1d.weight"]
                gsd = {"qkv_proj.weight": sd[la + "in_proj_qkv.weight"], "in_proj_a.weight": sd[la + "in_proj_a.weight"],
                       "in_proj_b.weight": sd[la + "in_proj_b.weight"], "in_proj_z.weight": sd[la + "in_proj_z.weight"],
                       "out_proj.weight": sd[la + "out_proj.weight"], "q_conv.weight": conv[:2048], "k_conv.weight": conv[2048:4096],
                       "v_conv.weight": conv[4096:], "A_log": sd[la + "A_log"], "dt_bias": sd[la + "dt_bias"],
                       "norm.weight": sd[la + "norm.weight"]}
                lay["mix"] = Qwen36GatedDeltaNet(dev, gcfg, gsd, cdir)
            else:
                sa = f"{p}.self_attn."
                asd = {n: sd[sa + n] for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight")}
                lay["mix"] = Qwen36GatedAttention(dev, acfg, asd, cdir)
            lay["shared"] = SharedExpert(dev, sd, p, cdir, self.E1)
            self.experts.load_router(L, sd[f"{p}.mlp.gate.weight"])
            self.layers.append(lay)
            if L % 8 == 7:
                log(f"[load] layer {L} {time.time()-t0:.0f}s")
        fin = hf([k for k in WMAP if k.startswith(PFX + "hyper_connection_mixer.")])
        self.final = GatedResidual(dev, fin, PFX + "hyper_connection_mixer", CACHE, combine=False)
        self.head = up(dev, hf(["lm_head.weight"])["lm_head.weight"].T, ttnn.bfloat8_b, CACHE / "lm_head")
        self.embed = hf([PFX + "embed_tokens.weight"])[PFX + "embed_tokens.weight"]
        self.ple = HostPLE(1)
        self.cos, self.sin = compute_rope_freqs(64, 4096, 1e7)
        self.load_s = time.time() - t0
        self.reset()

    def reset(self):
        for lay in self.layers:
            if lay["type"] == "linear_attention":
                g = lay["mix"]
                g.reset_state(1)
                if os.environ.get("QWEN_GDN_FP32_STATE", "0") == "1":   # reference keeps the GDN state in fp32
                    g.recurrent_state = ttnn.from_torch(torch.zeros(1, GDN_VH, GDN_DV, GDN_DK), dtype=ttnn.float32,
                                                        layout=ttnn.TILE_LAYOUT, device=self.dev)
                # zero conv history, so the first token already takes the FIR decode path (the conv1d prefill path
                # needs >1.5 MB of L1 at T=1 and uses config_tensors_in_dram, which hung cards in Episode 0)
                z = lambda d: ttnn.from_torch(torch.zeros(1, 3, d), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
                g.conv_state_q, g.conv_state_k, g.conv_state_v = z(GDN_QD), z(GDN_QD), z(GDN_VD)
            else:
                lay["mix"].reset_cache()
        self.ple.reset()
        self.pos = 0
        self.last_taps = {}

    @staticmethod
    def _dram(t):
        if t is None or not hasattr(t, "memory_config") or t.memory_config().buffer_type == ttnn.BufferType.DRAM:
            return t
        d = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(t)
        return d

    def _state_to_dram(self, lay):
        """Keep the per-layer recurrent / conv / KV state in DRAM (the T=1 paths leave it in L1, which fills the L1
        that later programs need for their circular buffers)."""
        m = lay["mix"]
        if lay["type"] == "linear_attention":
            m.recurrent_state = self._dram(m.recurrent_state)
            m.fused_conv_state = self._dram(m.fused_conv_state)
            if isinstance(m.split_conv_state, list):
                m.split_conv_state = [self._dram(s) for s in m.split_conv_state]
        else:
            m.past_key = self._dram(m.past_key)
            m.past_value = self._dram(m.past_value)

    def _host_row(self, t):
        """[1, n, 1, 2560] device tensor -> [n*2560] fp32 (row 0 of each)."""
        return ttnn.to_torch(t).float().reshape(-1)

    def step(self, token, collect=False):
        """One token through the model; returns logits [vocab] fp32 (and per-layer hyper states if collect)."""
        dev, c = self.dev, ckc()
        tm = dict(host_exp=0.0, ple=0.0)
        e = self.embed[token].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous()
        h = ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        cos = ttnn.from_torch(self.cos[self.pos:self.pos + 1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        sin = ttnn.from_torch(self.sin[self.pos:self.pos + 1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        per = []
        self.last_taps = {}
        for L, lay in enumerate(self.layers):
            if L == 1:
                t = time.time()
                hy = self._host_row(h)
                d = self.ple(token, hy)
                hb = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16)
                h = ttnn.from_torch(hb.view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                tm["ple"] += time.time() - t
            h4 = None
            if self.taps and ((L - 1) in self.taps or L in self.taps):
                h4 = self._host_row(h).numpy().copy().reshape(HC, H)   # 4-stream layer input
            x, injb = lay["gra"](h)
            if self.taps:
                if (L - 1) in self.taps:     # mixed attn input of layer L = "a" for tap L-1
                    d = self.last_taps.setdefault(L - 1, {})
                    d["a"] = self._host_row(x).numpy().copy()
                    d["h4"] = h4
                if L in self.taps:           # mixed attn input of layer L itself = "p"
                    self.last_taps.setdefault(L, {})["p"] = self._host_row(x).numpy().copy()
            x3 = ttnn.reshape(x, (1, 1, H))
            if lay["type"] == "linear_attention":
                o = lay["mix"].forward(x3, mode="recurrent")
            else:
                o = lay["mix"].forward(x3, cos, sin)
            self._state_to_dram(lay)
            o = ttnn.reshape(o, (1, 1, 1, H))
            if self.taps and L in self.taps:   # attention output of the tap layer = "c"
                self.last_taps.setdefault(L, {})["c"] = self._host_row(o).numpy().copy()
            h = GatedResidual.inject(h, injb, o)
            xm, injm = lay["grm"](h)
            if self.taps and L in self.taps:   # mlp mixed input of the tap layer = "m"
                self.last_taps.setdefault(L, {})["m"] = self._host_row(xm).numpy().copy()
            sh = lay["shared"](xm)
            t = time.time()
            xh = ttnn.to_torch(xm).float().reshape(-1)[:H].numpy()
            y, idx, w = self.experts(L, np.ascontiguousarray(xh))
            ry = ttnn.from_torch(torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            tm["host_exp"] += time.time() - t
            moe = ttnn.add(sh, ry)
            h = GatedResidual.inject(h, injm, moe)
            if collect:
                per.append(self._host_row(h))
        fx, _ = self.final(h)
        logits = ttnn.matmul(fx, self.head, compute_kernel_config=c, dtype=ttnn.float32)
        lg = ttnn.to_torch(logits).float().reshape(-1)
        self.pos += 1
        return lg, per, tm
