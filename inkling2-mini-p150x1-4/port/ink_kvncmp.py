"""ink2 S63: KVNCMP, KVNCM with the norm in the decode's PACKED form. KVNCM (bsfp4 S57) = Conv4M + the unpacked HNormM;
the unpacked norm sums the squares by matmul accumulation over the 4 head tiles in DEST, while the decode's KVNC
(KVNC_PACK) sums one packed tile and adds the 4 partials on the SFPU. The fp32 sum differs in its last bits, and rarely
a bf16 output lands on the other side of a rounding midpoint (vbisect on c82caa7: V visit 6 row 4 head 1 col 102, 1 ulp).
Here the norm + cache write is bsfp4's packed reader (hnormm_preader.cpp, up to 4 (token, head) entries per core), the
unchanged hnorm_compute.cpp with HN_PACK / HN_NTP=4 (the decode's packed chain, no scale) and kernels/hnormm_pcwriter.cpp
(packed rows -> cache slot pos + t, (pos + t) % win on a ring). Same call as KVNCM: __call__(jobs, cidx, M)."""
import os
import struct
import torch
import ttnn
from ink_conv4m import Conv4M

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class KVNCMP:
    CHAIN_SID = 3   # S136: the BF8 chain semaphore (norm launches carry no other semaphores)
    def __init__(self, mesh, hd=128):
        assert hd == 128
        self.mesh, self.hd = mesh, hd
        self.cm = Conv4M(mesh)
        self.ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        self._s = {}

    def dummy_s(self, n):   # the packed reader always reads one fp32 scale page per core (HAS_S = 0: unused)
        if n not in self._s:
            self._s[n] = ttnn.from_torch(torch.zeros(1, 1, 32 * n, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                         device=self.mesh)
        return self._s[n]

    def norm_build(self, mode, x, p, M, nh, cache, pos, win, cores, wait=None):
        """x = [1,1,32,nh*128] bf16 rows = tokens (Conv4M out); entries (t, h) token-major, 4 per core."""
        from ink_crs import rect_crs
        c8 = cache.dtype == ttnn.bfloat8_b   # ink2 S130: BF8 rows; one head's tokens never on two cores (shared tiles)
        self.sems8 = []
        chain = c8 and M > 4
        if c8 and not chain:
            hp = 4 // M
            groups = [[(t, h) for h in range(h0, min(h0 + hp, nh)) for t in range(M)] for h0 in range(0, nh, hp)]
        elif chain:   # S136: chunks of 4 tokens per head, the head's cores chained by a semaphore (chunk order)
            nq = -(-M // 4)
            groups = [[(t, h) for t in range(4 * q, min(4 * q + 4, M))] for h in range(nh) for q in range(nq)]
        else:
            ents = [(t, h) for t in range(M) for h in range(nh)]
            groups = [ents[i:i + 4] for i in range(0, len(ents), 4)]
        assert len(groups) <= len(cores)
        cores = cores[:len(groups)]
        crs = rect_crs(cores)
        s = self.dummy_s(len(groups))
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, (c, grp) in enumerate(zip(cores, groups)):
            ent = [(t << 8) | h for (t, h) in grp] + [0xFFFF] * (4 - len(grp))
            rr[c.x][c.y] = [x.buffer_address(), s.buffer_address(), self.ones.buffer_address(), 0, i] + ent + (list(wait) if wait else [])
            chn = []
            if chain:
                q_ = i % nq
                sc = cores[i + 1] if q_ + 1 < nq else None
                sn = self.mesh.worker_core_from_logical_core(sc) if sc is not None else None
                chn = [int(q_ > 0), sn.x if sn else 0xFFFF, sn.y if sn else 0xFFFF]
            rw[c.x][c.y] = [cache.buffer_address(), pos.buffer_address()] + ent + chn
        dfs = [("HN_PACK", "1"), ("HN_NTP", "4")] + ([("HN_BF8", "1")] if c8 else [])
        if chain:
            dfs = dfs + [("HN_CHAIN", str(self.CHAIN_SID))]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=dfs + ([("HNM_WAIT", "1")] if (wait and src == "hnormm_preader.cpp") else []))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (1, 24, 26):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        if chain:
            self.sems8 = [ttnn.SemaphoreDescriptor(id=self.CHAIN_SID, core_ranges=crs, initial_value=0)]
        NT = 4
        ct = [NT, 0, 0, 0, _bits(p), 0] if mode == "l2" else [NT, 0, 0, 1, _bits(1.0 / self.hd), _bits(p)]
        kernels = [kd("hnormm_preader.cpp", acc(x, s, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                   kd("hnormm_pcwriter.cpp", [cache.shape[-2] // 32, win] + acc(cache, pos), rw, ttnn.WriterConfigDescriptor()),
                   kd("hnorm_compute.cpp", ct, [], cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, NT, ttnn.bfloat16, 2048), cb(1, NT, ttnn.float32, 4096), cb(2, 1, ttnn.bfloat16, 2048), cb(3, 1, ttnn.bfloat16, 2048),
               (cb(16, NT, ttnn.bfloat8_b, 1088) if c8 else cb(16, NT, ttnn.bfloat16, 2048)), cb(24, NT, ttnn.float32, 4096), cb(25, NT, ttnn.float32, 4096),
               cb(26, 1, ttnn.float32, 4096), cb(4, 1, ttnn.bfloat16, 2048), cb(5, 1, ttnn.bfloat16, 64)] + ([cb(6, 1, ttnn.bfloat16, 64)] if c8 else [])
        if wait:
            self._last_sems = [ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=crs, initial_value=0)]
            self._last_cores = list(cores)
        return kernels, cbs, [x, s, self.ones, cache, pos], len(groups)

    def __call__(self, jobs, cidx, M):
        """two programs for all jobs (the convs, then the packed norms + cache writes), each job on its own cores."""
        from ink_hnorm import launch
        g = self.mesh.compute_with_storage_grid_size()
        pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        parts, rs, pi = [], [], 0
        for j in jobs:
            k, c, ios, r = self.cm.build(j["x"], j["E"], cidx, j["taps"], M, out_dtype=ttnn.bfloat16, x_page0=j["xp0"],
                                         cores=pool[pi:pi + 24], x_row0=j.get("xrow", 0))
            pi += self.cm.ncores
            parts.append((k, c, ios))
            rs.append(r)
        launch(parts)
        parts, pi = [], 0
        for j, r in zip(jobs, rs):
            k, c, ios, n = self.norm_build(j["mode"], r, j["p"], M, j["nh"], j["cache"], j["pos"], j.get("win", 0), pool[pi:])
            pi += n
            parts.append((k, c, ios, self.sems8))
        launch(parts)
