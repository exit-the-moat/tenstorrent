"""bsfp4 S70: HNormMP, the M-row q norm in the decode's PACKED form (ink2 hnorm HN_PACK + HN_SPACK, the default q / r
norm of the decode): bitwise per (token, head) vs the decode's packed hnorm (the unpacked HNormM differs in rare
elements: S69 bitgate, 1 of 3072 by 1 ulp). Each core packs up to 4 (token, head) rows (kernels/hnormm_preader.cpp),
runs the unchanged hnorm_compute.cpp with HN_PACK, and writes the rows into the AttD-M q layout
(kernels/hnormm_pwriter.cpp: row t * NG + j of row tile g = head g * NG + j of token t)."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class HNormMP:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        self.ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        self._sc, self._out = {}, {}

    def plan(self, M, NKV, NG):
        """entries (t, h, output row) grouped 4 per core, token-major."""
        ents = [(t, g * NG + j, g * 32 + t * NG + j) for t in range(M) for g in range(NKV) for j in range(NG)]
        return [ents[i:i + 4] for i in range(0, len(ents), 4)]

    def stile(self, scale, groups):
        key = (id(scale), len(groups))
        if key not in self._sc:
            qs = (scale if isinstance(scale, torch.Tensor) else ttnn.to_torch(scale)).float().reshape(-1, 128)
            t = torch.zeros(len(groups), 32, 32)
            for i, grp in enumerate(groups):
                for k, (_, h, _) in enumerate(grp):
                    for c in range(4):
                        t[i, 4 * c + k] = qs[h, 32 * c:32 * c + 32]
            self._sc[key] = (ttnn.from_torch(t.reshape(1, 1, 32 * len(groups), 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                             device=self.mesh), scale)
        return self._sc[key][0]

    def out(self, NKV, key):
        if key not in self._out:   # persistent, zeroed (the padding rows stay zero)
            self._out[key] = ttnn.from_torch(torch.zeros(1, 1, NKV * 32, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                             device=self.mesh)
        return self._out[key]

    def attdm_q(self, x, p, scale, M, NKV, NG, p0=0, key=None, row0=0):
        """x [1,1,M,*] bf16 TILE (q columns from page p0); l2 clip p, per-head scale -> [1,1,NKV*32,128] bf16."""
        kernels, cbs, ios, out = self.build(x, p, scale, M, NKV, NG, p0, key, row0=row0)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def ncores(self, M, NKV, NG):
        return len(self.plan(M, NKV, NG))

    def build(self, x, p, scale, M, NKV, NG, p0=0, key=None, cores=None, row0=0):
        """S75: the launch() part (kernels, cbs, ios, out); cores = an explicit core list (co-scheduling)."""
        groups = self.plan(M, NKV, NG)
        nc = len(groups)
        assert nc <= self.gx * self.gy
        cores = list(cores[:nc]) if cores is not None else [ttnn.CoreCoord(i % self.gx, i // self.gx) for i in range(nc)]
        assert len(cores) == nc
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        s = self.stile(scale, groups)
        out = self.out(NKV, key)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, (c, grp) in enumerate(zip(cores, groups)):
            ent = [((row0 + t) << 8) | h for (t, h, _) in grp] + [0xFFFF] * (4 - len(grp))   # S89: y row = row0 + t
            rows = [R for (_, _, R) in grp] + [0xFFFF] * (4 - len(grp))
            rr[c.x][c.y] = [x.buffer_address(), s.buffer_address(), self.ones.buffer_address(), p0, i] + ent
            rw[c.x][c.y] = [out.buffer_address()] + rows
        dfs = [("HN_PACK", "1"), ("HN_NTP", "4"), ("HN_SPACK", "1")]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=dfs)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (1, 24, 26):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        NT = 4
        kernels = [kd("hnormm_preader.cpp", acc(x, s, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                   kd("hnormm_pwriter.cpp", acc(out), rw, ttnn.WriterConfigDescriptor()),
                   kd("hnorm_compute.cpp", [NT, 1, 0, 0, _bits(p), 0], [], cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, NT, ttnn.bfloat16, 2048), cb(1, NT, ttnn.float32, 4096), cb(2, 1, ttnn.bfloat16, 2048), cb(3, 1, ttnn.bfloat16, 2048),
               cb(16, NT, ttnn.bfloat16, 2048), cb(24, NT, ttnn.float32, 4096), cb(25, NT, ttnn.float32, 4096),
               cb(26, 1, ttnn.float32, 4096), cb(4, 1, ttnn.bfloat16, 2048), cb(5, 1, ttnn.bfloat16, 64)]
        return kernels, cbs, [x, s, self.ones, out], out
