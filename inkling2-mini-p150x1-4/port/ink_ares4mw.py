"""ink2 S96: ARes4MW = ARes4MS with two tokens per tile (kernels/ares4w_*, mk_ares4w.py): a token uses rows 0-15 of its A /
G tiles only, so the pair's second token goes to rows 16-31 (G face 3) and one partial / exchange / post-gather chain
serves two tokens. Block-diagonal constants (mask, rowmask, Dm, Pm, Sel_j) and a packed query tile (ARes4W). Bitwise per
row vs the one-token ARes4 (the FPU / SFPU results are position-invariant, probe_face3.py). Same call as ARes4M."""
import os
import torch
import ttnn
from ink_ares4 import ARes4, KDIR
from ink_ares4m import ARes4M


def _bd(x, fill=0.0):
    """block-diagonal 32 x 32 from the top-left 16 x 16 block (other entries = fill)."""
    y = torch.full((32, 32), fill)
    y[:16, :16] = x[:16, :16]
    y[16:, 16:] = x[:16, :16]
    return y


class ARes4W(ARes4):
    """ARes4 with the pair layout's constants (the one-token constants keep everything in rows / cols 0-15)."""

    def __init__(self, mesh, dim=2304, n_cores=8, row=0, eps=1e-6):
        super().__init__(mesh, dim=dim, n_cores=n_cores, row=row, eps=eps)
        if os.environ.get("A4W_ORIGC") == "1":   # debug: the one-token constants
            return
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh)  # noqa: E731
        self._dm_host = _bd(self._dm_host)
        self._pm_host = _bd(self._pm_host)
        self.dm, self.pm = up(self._dm_host, ttnn.float32), up(self._pm_host, ttnn.bfloat16)
        for key, (mk, rk) in list(self._mk_host.items()):
            mk2, rk2 = _bd(mk, -1e30), _bd(rk)
            self._mk_host[key] = (mk2, rk2)
            self.masks[key] = (up(mk2, ttnn.float32), up(rk2, ttnn.float32))

    @staticmethod
    def _sel():
        sel = torch.zeros(4, 32, 32)
        for j in range(4):
            sel[j, 0, j] = 1.0
            if os.environ.get("A4W_ORIGC") != "1":
                sel[j, 16, 16 + j] = 1.0   # row 16 <- row 16 + j (the pair's second token)
        return sel

    def _bf(self):
        bd = torch.zeros(32, 32)
        bd[:16, :16] = 1.0
        bd[16:, 16:] = 1.0
        if os.environ.get("A4W_BD") == "1":   # debug only: + BD (the decode's L1 budget is tight: keep 192 rows)
            return torch.cat([torch.ones(32, 32), self._pm_host, self._sel().reshape(128, 32), bd], 0)   # [224, 32]
        return torch.cat([torch.ones(32, 32), self._pm_host, self._sel().reshape(128, 32)], 0)   # [192, 32]

    def consts(self, k, n):
        key = (k, n)
        if key not in self._cst:
            mk, rk = self._mk_host[key]
            f = torch.cat([mk, rk, self._dm_host], 0)

            def shard(t, dt):
                mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                       ttnn.ShardSpec(self.crs, [t.shape[0], 32], ttnn.ShardOrientation.ROW_MAJOR))
                rep = t.reshape(1, 1, -1, 32).repeat(1, 1, self.nc, 1)
                return ttnn.from_torch(rep, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc)
            if getattr(self, "_cstb", None) is None:
                self._cstb = shard(self._bf(), ttnn.bfloat16)
            self._cst[key] = (shard(f, ttnn.float32), self._cstb)
        return self._cst[key]

    def consts_bf(self, k, n):
        if getattr(self, "_bf_one", None) is None:
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                   ttnn.ShardSpec(self.crs, [self._bf().shape[0], 32], ttnn.ShardOrientation.ROW_MAJOR))
            self._bf_one = ttnn.from_torch(self._bf().reshape(1, 1, -1, 32).repeat(1, 1, self.nc, 1), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=mc)
        return self._bf_one

    def qpad(self, q):
        e = self._qpad.get(id(q))
        if e is None:
            k = q.shape[-2]
            qd = (ttnn.get_device_tensors(q)[0] if hasattr(self.mesh, "get_num_devices") and self.mesh.get_num_devices() > 1
                  else q)
            t = ttnn.to_torch(qd).float().reshape(1, 1, -1, self.dim)[:, :, :k]
            p = torch.zeros(1, 1, 32, self.dim)
            for j in range(k):
                p[:, :, 2 * j + 1] = t[:, :, j]
                if os.environ.get("A4W_NOQ2") != "1":
                    p[:, :, 16 + 2 * j + 1] = t[:, :, j]   # the pair's second token
                    if os.environ.get("A4W_Q2RAND") == "1":   # debug
                        g_ = torch.Generator().manual_seed(7)
                        p[:, :, 16 + 2 * j + 1] = torch.randn(1, 1, self.dim, generator=g_) * 0.02
            e = (q, ttnn.from_torch(p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh))
            self._qpad[id(q)] = e
        return e[1]


class ARes4MW(ARes4M):
    def __init__(self, mesh, dim=2304, M=10, eps=1e-6):
        g = mesh.compute_with_storage_grid_size()
        self.mesh, self.dim, self.M = mesh, dim, min(M, g.y)
        self.parts = [ARes4W(mesh, dim=dim, n_cores=8, row=m, eps=eps) for m in range(self.M)]
        self._outs = {}

    def __call__(self, q, srcs, M, norm=None, key=None):
        from ink_crs import rect_crs
        assert 1 <= M <= 32
        k = q.shape[-2]
        nk = norm is not None
        outs = self.outs(k, ttnn.bfloat16 if nk else ttnn.float32, key)
        T = int(os.environ.get("A4MW_T", "0")) or next(t for t in (2, 4) if -(-M // t) <= len(self.parts))
        P = -(-M // T)
        crs = rect_crs([c for pt in self.parts[:P] for c in pt.cores])
        ios_u, rts = [], []
        for p in range(P):
            kd, cb, ios, sems, _ = self.parts[p].build(q, srcs, split=True, norm=norm, srow=p * T, outs_m=outs, rtrow=True, crs=crs)
            nt = min(T, M - p * T)
            rr, rw = self.parts[p]._rt_py
            rts.append(({c_: v_ + [nt, 1] for c_, v_ in rr.items()}, {c_: v_ + [nt, 1] for c_, v_ in rw.items()},
                        {(c_.x, c_.y): [(nt + 1) // 2] for c_ in self.parts[p].cores}))   # the compute loops over pairs
            for t in ios:
                if all(t is not u for u in ios_u):
                    ios_u.append(t)
            if p == 0:
                cb0, sems0, spec0 = cb, sems, list(self.parts[0]._kspec)
        kernels = []
        for ki, (src, ct, cfg, dfs) in enumerate(spec0):
            ra = ttnn.RuntimeArgs()
            for rt in rts:
                for (x_, y_), v_ in rt[ki].items():
                    ra[x_][y_] = v_
            kernels.append(ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src.replace('ares4_', os.environ.get('A4MW_PREFIX', 'ares4w_'))}",
                                                 source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                                 core_ranges=crs, compile_time_args=ct, runtime_args=ra, config=cfg,
                                                 defines=list(dfs) + [("A4_NTOK", "1"), ("A4_RC", "1")] + [(d_, "1") for d_ in os.environ.get("A4MW_DEFS", "").split("+") if d_]))
        cbs = []
        NP = -(-T // 2)   # pairs per part
        ahead = os.environ.get("A4W_AHEAD", "1") == "1"
        dbl = {1, 3, 4, 5, 13, 17, 20, 21, 25}   # S96b: reader-pushed inputs (A, constants, A32, W, Sel): one slot per pair
        for c in cb0:   # the gather CB (7) holds two pair halves (parity)
            if any(f.buffer_index == 7 for f in c.format_descriptors):
                c.total_size = 2 * c.total_size
            elif ahead and NP > 1 and any(f.buffer_index in dbl for f in c.format_descriptors):
                c.total_size = NP * c.total_size
            cbs.append(c)
        if nk and os.environ.get("A4W_BD") == "1":   # S96 (debug): 28 = BD (bf16, one per pair)
            cbs.append(ttnn.CBDescriptor(total_size=2048, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=28, data_format=ttnn.bfloat16, page_size=2048)]))
        stg = lambda i, n: ttnn.CBDescriptor(total_size=n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=n)])
        per = self.parts[0].per
        cbs += [stg(30, per * 2048 + 4 * per * 2 * 6 * 64 + 3 * per * 128), stg(31, 4 * per * 2 * 6 * 64)]
        sems = list(sems0) + [ttnn.SemaphoreDescriptor(id=3, core_ranges=crs, initial_value=0)]
        ttnn.generic_op(ios_u, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return outs
