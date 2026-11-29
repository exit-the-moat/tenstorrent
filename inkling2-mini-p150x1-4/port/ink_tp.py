"""ink2: Inkling-2-Mini with tensor parallelism over a 1 x N mesh (Track B: N = 2 on tt-metal devices 0 + 3).

Split (research/inkling2-port-plan-2026-11-22.md section 5):
- attention by heads: NH/N q heads and NKV/N kv heads per card (GQA groups stay on one card), own KV + conv caches;
  wq/wk/wv/wr/gate/sink and the k/v sconv taps column-sharded, wo row-sharded -> all-reduce;
- experts TP along the intermediate dim: I/N per card (gate and up halves of every expert), down rows -> all-reduce
  after the weighted combine;
- LM head vocab-sharded (200,064 / N per card), logits concatenated on the host;
- everything else (embedding norm, attention-residual reads, controllers, norms, 2304-wide sconvs, router + top-8)
  replicated; it reads the 1-card cache files unchanged.
All-reduces in fp32 (INK_TP_RED=bf16 for bf16). Sharded weights cache in INK_CACHE_TP (default /out/cache_tp2).
"""
import os, re, time
from pathlib import Path
import torch
import ttnn

import ink_w as W
import ink_tt as T
from ink_tt import InklingTT, Dev, dtname, BF16, F32, TILE, DRAM
from ink_moe import ExpertMM
from ink_comb8 import Comb8P
from ink_bsfp4 import ExpertMM4, load_tp as bs_load_tp, is_nvfp4

CACHE_TP = Path(os.environ.get("INK_CACHE_TP", "/out/cache_tp2"))
TOPO = ttnn.Topology.Linear
LINKS = int(os.environ.get("INK_TP_LINKS", "1"))
XAG = os.environ.get("INK_XAG", "0") == "1"
XC_RB = os.environ.get("INK_XC_RB", "0") == "1"   # ink2: the exchange chain's conv reads the AGX receive buffer (no scatter)
RED = os.environ.get("INK_TP_RED", "f32")   # f32 | bf16 (stock all_reduce) | agc (all-gather + fp32 sum, bf16 out) | agcf (sum inside the next conv)


def _cat(t, dim, n):
    return list(torch.chunk(t, n, dim=dim))


def _pad_last(t, w):
    return torch.nn.functional.pad(t, (0, w - t.shape[-1]))


# name -> function(full 4D tensor, n) -> list of n per-card 4D tensors
RULES = [
    (re.compile(r"^l\d+\.(wq|wk|wv|wr|wg|ws)$"), lambda t, n: _cat(t, -1, n)),
    (re.compile(r"^l\d+\.wo$"), lambda t, n: _cat(t, -2, n)),
    (re.compile(r"^l\d+\.(qscale|rscale)$"), lambda t, n: _cat(t, -2, n)),
    (re.compile(r"^l\d+\.[kv](conv|static)(\d|W|S\d)$"), lambda t, n: _cat(t, -1, n)),
    (re.compile(r"^l\d+\.[kv]wproj$"), lambda t, n: [_pad_last(p, 32) for p in _cat(t, -1, n)]),
    (re.compile(r"^lm_head$"), lambda t, n: _cat(t, -1, n)),
    (re.compile(r"^l\d+\.wqm$"), lambda t, n: _split_qm(t, n)),
    (re.compile(r"^l\d+\.wkv$"), lambda t, n: [torch.cat([a, b], dim=-1) for a, b in zip(_cat(t[..., :1024], -1, n), _cat(t[..., 1024:2048], -1, n))]),
]


def _split_qm(t, n):
    """merged [q 3072 | r 384 | gate 3072 | sink 24 (+8 pad)] -> per card [q/n | r/n | gate/n | sink/n padded to 32]."""
    q, r, g, sk = t[..., :3072], t[..., 3072:3456], t[..., 3456:6528], t[..., 6528:6552]
    return [torch.cat([a, b, c, _pad_last(e, 32)], dim=-1) for a, b, c, e in
            zip(_cat(q, -1, n), _cat(r, -1, n), _cat(g, -1, n), _cat(sk, -1, n))]


class DevTP(Dev):
    """Dev on a 1 x N mesh: replicated weights come from the 1-card cache; RULES names are sharded (own cache)."""

    def __init__(self, mesh, n):
        super().__init__(mesh)
        self.n = n
        self.rep = ttnn.ReplicateTensorToMesh(mesh)
        self.shard0 = ttnn.ShardTensorToMesh(mesh, dim=0)

    def rule(self, name):
        for rx, fn in RULES:
            if rx.match(name):
                return fn
        return None

    def shard(self, name, dtype, parts):
        """parts: list of n 4D torch tensors [1, ...] -> one mesh tensor, card i holds parts[i]."""
        fn = CACHE_TP / f"{name}.tp{self.n}.{dtname(dtype)}"
        cf = Path(f"{fn}_dtype_{dtype.name}_layout_TILE.tensorbin")
        t = torch.zeros(1) if cf.exists() else torch.cat([p.contiguous() for p in parts], dim=0)
        return ttnn.as_tensor(t, dtype=dtype, layout=TILE, device=self.dev, memory_config=DRAM, cache_file_name=str(fn),
                              mesh_mapper=self.shard0)

    def has_shard(self, name, dtype):
        fn = CACHE_TP / f"{name}.tp{self.n}.{dtname(dtype)}"
        return Path(f"{fn}_dtype_{dtype.name}_layout_TILE.tensorbin").exists()

    def small(self, name, t, dtype=F32):
        r = self.rule(name)
        if r is None:
            return self.up(t, dtype)
        while t.dim() < 4:
            t = t.unsqueeze(0)
        return ttnn.from_torch(torch.cat([p.contiguous() for p in r(t, self.n)], dim=0), dtype=dtype, layout=TILE,
                               device=self.dev, memory_config=DRAM, mesh_mapper=self.shard0)

    def cached(self, name, dtype, make):
        r = self.rule(name)
        if r is None:
            return super().cached(name, dtype, make)
        if self.has_shard(name, dtype):
            return self.shard(name, dtype, None)
        t = make().contiguous()
        while t.dim() < 4:
            t = t.unsqueeze(0)
        return self.shard(name, dtype, r(t, self.n))


class _XCPending:
    """ink2 INK_FUSE_XC: a not yet gathered partial row; Conv4N.res launches [AGX || conv] as one program per card."""
    _xc_pending = True

    def __init__(self, model, x):
        self.model, self.x = model, x
        self.dtype, self.shape = x.dtype, x.shape   # d.bf() passes it through (bf16)

    def is_sharded(self):
        return False

    def resolve(self):
        return self.model._xag(self.x)

    def launch(self, conv, hist, taps, res, rnd, out_dtype, consumer=None):
        """consumer = (cores, fn(conv_out, n_conv_cores) -> (kernels, cbs, ios, sems, result)): a third part (INK_FUSE_XC3)
        that the conv signals (semaphore 4) after its writes; returns (conv_out, result) then."""
        m, xag = self.model, self.model._xag
        key = "_xc_pool3" if consumer is not None else "_xc_pool"
        if not hasattr(m, key):
            g = m.d.dev.compute_with_storage_grid_size()
            own = {(c.x, c.y) for c in xag.cores()} | ({(c.x, c.y) for c in consumer[0]} if consumer is not None else set())
            setattr(m, key, [ttnn.CoreCoord(x_, y_) for y_ in range(g.y) for x_ in range(g.x) if (x_, y_) not in own][:72])
        pool = getattr(m, key)
        H = self.x.shape[-1]
        g_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, xag.N, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m.d.dev,
                                               ttnn.DRAM_MEMORY_CONFIG)
        if XC_RB and consumer is None:   # INK_XC_RB: the conv reads the receive buffer, per card (its own index)
            parts, out = {}, None
            for c in range(xag.N):   # one output tensor for all cards' parts (out_t)
                parts[c] = conv.res_build(self.x, hist, taps, res, rnd, out_dtype, cores=pool, wait=(3, 1),
                                          rb=(xag.rb, xag.N, xag.NP, xag.PB, c), out_t=out)
                out = parts[c][4]
            cc = pool[:conv.res_ncores]
            xag(self.x, extra=lambda c: parts[c][:4], signal=(3, cc), out=g_out, noscat=True)
            return out
        k_, c_, io_, s_, out = conv.res_build(g_out, hist, taps, res, rnd, out_dtype, cores=pool,
                                              wait=(3, len(xag.cores())), signal=(4, consumer[0]) if consumer is not None else None)
        cc = pool[:conv.res_ncores]
        r = None
        if consumer is not None:
            k2, c2, i2, s2, r = consumer[1](out, conv.res_ncores)
            k_, c_, io_, s_ = list(k_) + list(k2), list(c_) + list(c2), list(io_) + list(i2), list(s_) + list(s2)
        xag(self.x, extra=(k_, c_, io_, s_), signal=(3, cc), out=g_out)
        return out if consumer is None else (out, r)


class InklingTP(InklingTT):
    def __init__(self, mesh, log=print):
        self.n = mesh.get_num_devices()
        assert W.NH % self.n == 0 and W.NKV % self.n == 0 and W.I % (32 * self.n) == 0
        self.d = DevTP(mesh, self.n)
        self.nh, self.nkv = W.NH // self.n, W.NKV // self.n
        # expert intermediate per card; padded with zero rows/cols to an even tile count (ExpertMM splits each weight
        # block into even / odd K tiles over its two data-movement RISCs, so the down-proj K must be even in tiles):
        # TP=2 576 (18 tiles, no pad), TP=4 288 -> 320 (9 -> 10 tiles)
        self.ils = W.I // self.n
        self.il = -(-self.ils // 64) * 64
        self.red_dt = {"f32": F32, "bf16": BF16, "agc": BF16, "agcf": BF16}[RED]
        super().__init__(mesh, log)
        if RED == "agcf":
            from ink_conv4n import Conv4N
            self.conv4 = Conv4N(self.d.dev)

    # ---- TP hooks
    def reduce(self, x):
        if self.n == 1:   # 1x1 mesh (ink2 shape emulation): nothing to reduce, no fabric
            return x if x.dtype == self.red_dt else ttnn.typecast(x, self.red_dt)
        if RED == "agc":
            return self._agc(x)
        if RED == "agcf":   # gather only; the consuming conv step (Conv4N) sums the rows
            x = x if x.dtype == BF16 else ttnn.typecast(x, BF16)
            if XAG:   # ink2: one program with an in-kernel fabric exchange (ink_xag.AGX, 5.7 vs 8.8 us)
                if not hasattr(self, "_xag"):
                    from ink_xag import AGX
                    self._xag = AGX(self.d.dev)
                return self._xag(x)
            return ttnn.all_gather(x, 1, topology=TOPO)
        if x.dtype != self.red_dt:
            x = ttnn.typecast(x, self.red_dt)
        return ttnn.all_reduce(x, num_links=LINKS, topology=TOPO)

    def _xc_pending(self, x):
        """ink2 INK_FUSE_XC (agcf + XAG only): the partial row x, gathered later inside the consuming Conv4N.res launch."""
        if not (RED == "agcf" and XAG and self.n > 1):
            return self.reduce(x)
        if not hasattr(self, "_xag"):
            from ink_xag import AGX
            self._xag = AGX(self.d.dev)
        return _XCPending(self, x)

    def _agc(self, x):
        """INK_TP_RED=agc: all-gather the bf16 partial rows ([1,1,1,H] -> [1,N,1,H], one fabric op, ~9 us at N = 2) and sum
        them in fp32 with the packed combine kernel (weights 1.0) -> bf16. The stock all_reduce (reduce-scatter + all-gather,
        ~21 us) has a large fixed cost and its fp32 path is only bf16-accurate (max err 0.0045 on N(0,2) rows)."""
        if x.dtype != BF16:
            x = ttnn.typecast(x, BF16)
        if not hasattr(self, "_gsum"):
            self._gsum = Comb8P(self.d.dev)
            self._ones = self.d.up(torch.ones(1, 1, self.n, 1), F32)
        g = ttnn.all_gather(x, 1, topology=TOPO)
        return self._gsum(g, self._ones, BF16)

    def host(self, t):
        parts = [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]
        if t.shape[-1] * self.n == 200064:          # vocab-sharded logits
            return torch.cat(parts, dim=-1)
        return parts[0]

    def host_parts(self, t):
        return [ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]

    def hostin(self, t, dtype, layout=TILE):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=self.d.rep)

    # ---- experts: gate/up columns and down rows split along the intermediate dim
    def _load_experts_stacked(self):
        d, n, IL, ILP = self.d, self.n, self.ils, self.il
        sfx = "" if ILP == IL else f".p{ILP}"
        pc = lambda t: torch.nn.functional.pad(t, (0, ILP - IL))                      # noqa: E731  cols
        pr = lambda t: torch.nn.functional.pad(t, (0, 0, 0, ILP - IL))                # noqa: E731  rows
        self.EXP = []
        self.emm = ExpertMM(d.dev, kb=int(os.environ.get("INK_TP_KB", "12")))
        dt = T.DT_EXP
        self.emm4 = ExpertMM4(d.dev) if T.BSFP4 else None
        KP = -(-IL // 128) * 128                       # bsfp4 down K per card: a multiple of 4 tiles (A has ILP / 32 tiles)
        for l in range(W.NL):
            t0 = time.time()
            if T.BSFP4 and is_nvfp4(l):
                self.EXP.append((bs_load_tp(d.dev, n, l, "gu", IL, ILP, KP), bs_load_tp(d.dev, n, l, "dn", IL, ILP, KP)))
                self.L[l]["rbias_d"] = d.up(self.L[l]["rbias"].reshape(1, 1, 1, W.E), F32)
                continue
            gn, dnn = f"l{l}.gu_all{sfx}", f"l{l}.dn_all{sfx}"
            if not (d.has_shard(gn, dt) and d.has_shard(dnn, dt)):
                gu, dn = self._full_experts(l, dt)                       # [1,128,H,2I], [1,128,I,H]
                gup = [torch.cat([pc(gu[..., c * IL:(c + 1) * IL]), pc(gu[..., W.I + c * IL: W.I + (c + 1) * IL])], dim=-1)
                       for c in range(n)]
                dnp = [pr(dn[:, :, c * IL:(c + 1) * IL, :]) for c in range(n)]
                del gu, dn
                gut = d.shard(gn, dt, gup); del gup
                dnt = d.shard(dnn, dt, dnp); del dnp
                self.log(f"  experts layer {l}: TP{n} shards written {time.time()-t0:.0f}s")
            else:
                gut = d.shard(gn, dt, None)
                dnt = d.shard(dnn, dt, None)
            self.EXP.append((gut, dnt))
            self.L[l]["rbias_d"] = d.up(self.L[l]["rbias"].reshape(1, 1, 1, W.E), F32)

    def _full_experts(self, l, dt):
        """the 1-card stacked experts as torch (from the 1-card cache when present: tile-aligned re-shard is exact)."""
        out = []
        for nm in ("gu_all", "dn_all"):
            cf = T.CACHE / f"l{l}.{nm}.{dtname(dt)}_dtype_{dt.name}_layout_TILE.tensorbin"
            if cf.exists():
                ht = ttnn._ttnn.tensor.load_tensor_flatbuffer(str(cf))
                out.append(ttnn.to_torch(ht).float())
            else:
                gus, dns = [], []
                for s0 in range(0, W.E, 16):
                    a, b = W.experts(l, list(range(s0, s0 + 16)))
                    gus.append(a.transpose(1, 2).contiguous()); dns.append(b.transpose(1, 2).contiguous())
                out.append((torch.cat(gus) if nm == "gu_all" else torch.cat(dns)).unsqueeze(0))
        return out
