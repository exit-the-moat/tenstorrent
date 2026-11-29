"""ink2 S53 (verify): the attention-residual read for M token rows, bitwise per row vs the decode ARes4: one launch with M
parts, part m = the unchanged ARes4 program on grid row m (8 cores) reading token row m of the [1,1,32,H] sources
(define A4_SROW) and writing row m of the k [1,1,32,H] outputs (A4_OROW). M <= 8 (8 cores x M rows)."""
import os
import ttnn
from ink_ares4 import ARes4, KDIR


class ARes4M:
    def __init__(self, mesh, dim=2304, M=8, eps=1e-6):
        self.mesh, self.dim, self.M = mesh, dim, M
        self.parts = [ARes4(mesh, dim=dim, n_cores=8, row=m, eps=eps) for m in range(M)]
        self._outs = {}

    def outs(self, k, odt, key=None):
        """persistent zeroed outputs (rows >= M stay zero): k tensors [1,1,32,H]."""
        kk = (k, odt, key)
        if kk not in self._outs:
            import torch
            self._outs[kk] = [ttnn.from_torch(torch.zeros(1, 1, 32, self.dim), dtype=odt, layout=ttnn.TILE_LAYOUT, device=self.mesh)
                              for _ in range(k)]
        return self._outs[kk]

    def __call__(self, q, srcs, M, norm=None, key=None, wait=None, pre=None):
        """q: [1,1,k,H] query rows (as ARes4); srcs: n tensors [1,1,32,H] (rows = tokens); norm: as ARes4 (k weight
        rows) -> bf16 outputs, else fp32. Returns k tensors [1,1,32,H] (row m = token m)."""
        from ink_hnorm import launch
        k = q.shape[-2]
        nk = norm is not None
        outs = self.outs(k, ttnn.bfloat16 if nk else ttnn.float32, key)
        if os.environ.get("INK_A4M_MERGE", "1") == "1":   # S67: one kernel set over the 8M cores, the row a runtime arg
            from ink_crs import rect_crs
            crs = rect_crs([c for pt in self.parts[:M] for c in pt.cores])
            ios_u, rts = [], []
            for m in range(M):
                kd, cb, ios, sems, _ = self.parts[m].build(q, srcs, split=True, norm=norm, srow=m, outs_m=outs, rtrow=True, crs=crs, wait=wait)
                rts.append(self.parts[m]._rt_py)
                for t in ios:
                    if all(t is not u for u in ios_u):
                        ios_u.append(t)
                if m == 0:
                    cb0, sems0, spec0 = cb, sems, list(self.parts[0]._kspec)
            kernels = []
            for ki, (src, ct, cfg, dfs) in enumerate(spec0):
                ra = ttnn.RuntimeArgs()
                if ki < 2:
                    for rt in rts:
                        for (x_, y_), v_ in rt[ki].items():
                            ra[x_][y_] = v_
                kernels.append(ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                                     core_ranges=crs, compile_time_args=ct, runtime_args=ra if ki < 2 else [],
                                                     config=cfg, defines=dfs))
            if pre:   # ink2 mk (CRA-M): co-scheduled producer parts (disjoint cores) in the same launch
                for part in pre:
                    kernels = kernels + list(part[0])
                    cb0 = list(cb0) + list(part[1])
                    for t in part[2]:
                        if all(t is not u for u in ios_u):
                            ios_u.append(t)
                    if len(part) > 3:
                        sems0 = list(sems0) + list(part[3])
            ttnn.generic_op(ios_u, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems0, cbs=cb0))
            return outs
        parts = []
        for m in range(M):
            kd, cb, ios, sems, _ = self.parts[m].build(q, srcs, split=True, norm=norm, srow=m, outs_m=outs)
            parts.append((kd, cb, ios, sems))
        launch(parts)
        return outs
