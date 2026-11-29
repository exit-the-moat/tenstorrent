"""ink2 S120: BiasT, the local-visit attention bias of a prefill chunk as a matmul on the matrix engine (no RISC shift).

bias[i][j] = sum_c r_c(i) * P_c(d) + mask(d), d = D + i - j (D = the key tile's base distance), so per key tile
  bias = sum_{c<16} diag(r_c) @ T[D][c] + I @ T[D][16]
with T[D][c][i][j] = P_c(D + i - j) (0 outside [0, WIN)) and T[D][16] the mask tile (0 / -1e30): a static table per
layer, D = 0, 32, .., 32 (NDV - 1). The products are the same bf16 x bf16 -> fp32 as BiasPF's table matmul.
Kernels: bt_reader (diag / sink tiles, table tiles per computed key tile), bt_compute (17 accumulating matmuls per tile
and head), bt_writer (the mask layout, partial / masked chunk tiles; p0 / n from the chunk-params tensor: trace-safe).
Output: the SDPA attn_mask [1, NH, QT*32, NK*32] bf16, as BiasPF."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
DIVS = (1, 2, 3, 4, 6, 8)


def _bf16_bits(x):
    b = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def kind(kt, qt, p0, AT, MT, win, ndv, glob=0, bs0=0):
    """host twin of bt_types.h: (0 computed | 1 masked | 2 sink | 3 zero (global, past the table), dv)."""
    KO = AT + 1
    if kt < AT and glob:
        D0 = p0 - (bs0 + kt) * 32
    elif kt < AT:
        s = kt * 32
        if p0 < win and s >= p0:
            return 1, 0
        kp = p0 - 1 - ((p0 - 1 - s) % win)
        D0 = p0 - kp
    elif kt == AT:
        return 2, 0
    elif kt - KO < MT:
        D0 = -(kt - KO) * 32
    else:
        return 1, 0
    D = D0 + qt * 32
    if D < 0:
        return 1, 0
    if D >= 32 * ndv:
        return (3 if glob else 1), 0
    return 0, D // 32


class BiasT:
    def __init__(self, mesh, win, drel):
        self.mesh, self.win, self.drel = mesh, win, drel
        self.NDV = win // 32 + 1
        self.MV = _bf16_bits(-1.0e30)
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self._tab = {}
        # S123: table dtype (bf8 halves the table traffic, the cost at M = 2048); page size follows
        self.TDT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[os.environ.get("INK_BT_DT", "bf8")]
        self.TPG = 2048 if self.TDT == ttnn.bfloat16 else 1088
        self.GMAX = 8

    def table(self, key, Pf, glob=False):
        """Pf: callable -> host P [DREL, >= WIN]; device table [1, 1, NDV*17*32, 32] bf16 (page dv*17 + c), cached."""
        t = self._tab.get((key, glob))
        if t is None:
            P = Pf()[:self.drel, :self.win].float()
            i = torch.arange(32).reshape(32, 1)
            j = torch.arange(32).reshape(1, 32)
            T = torch.zeros(self.NDV, 17, 32, 32)
            for dv in range(self.NDV):
                d = dv * 32 + i - j
                ok = (d >= 0) & (d < self.win)
                dc = d.clamp(0, self.win - 1)
                T[dv, :16] = torch.where(ok, P[:, dc], torch.zeros(()))
                # S130: global visits mask only the future (d < 0); distances >= WIN (= REXT) have bias 0
                T[dv, 16] = torch.where(ok | ((d >= self.win) if glob else torch.zeros_like(ok)), torch.zeros(()), torch.full((), -1.0e30))
            t = ttnn.from_torch(T.reshape(1, 1, -1, 32), dtype=self.TDT, layout=ttnn.TILE_LAYOUT, device=self.mesh)
            self._tab[(key, glob)] = t
        return t

    def __call__(self, raug, tab, cp, p0, A, M, NK, NH, qt0, QT, out=None, pool=None, kt0=0, glob=0, bs=0):
        """S130: glob = a global visit with the cache band [bs, A) first (A, bs in tokens)."""
        """p0: the chunk start, for the shape-level counts only (identical for every p0 >= WIN of one (A, M));
        the kernels take p0 / n from cp. S128b: the shape-level parts are cached (untraced host cost)."""
        pool = pool or self.pool
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, QT * 32, NK * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        st = self._static(p0 if glob else min(p0, self.win), A, M, NK, NH, qt0, QT, kt0, len(pool), pool, raug, tab, cp, out, glob, bs)
        ra, ta, ca, oa = raug.buffer_address(), tab.buffer_address(), cp.buffer_address(), out.buffer_address()
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (cx, cy, nm, enc, cnts) in st["cores"]:
            rr[cx][cy] = [ra, ta, ca, nm] + enc
            rw[cx][cy] = [oa, qt0, QT, ca, nm] + enc
            rc[cx][cy] = cnts
        kd = lambda src, a, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=st["crs"],
            compile_time_args=a, runtime_args=rt, config=cfg)
        kernels = [kd("bt_reader.cpp", st["ctr"], rr, ttnn.ReaderConfigDescriptor()),
                   kd("bt_writer.cpp", st["ctw"], rw, ttnn.WriterConfigDescriptor()),
                   kd("bt_compute.cpp", st["ctc"], rc, st["cc"])]
        ttnn.generic_op([raug, tab, cp, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=st["cbs"]))
        return out

    def _static(self, p0c, A, M, NK, NH, qt0, QT, kt0, npool, pool, raug, tab, cp, out, glob=0, bs=0):
        key = (p0c, A, M, NK, NH, qt0, QT, kt0, npool, glob, bs,
               tuple(str(t.memory_config().buffer_type) for t in (raug, tab, cp, out)))
        st = self._st.get(key) if hasattr(self, "_st") else None
        if st is not None:
            return st
        from ink_crs import rect_crs
        AT, MT = (A - bs) // 32, M // 32   # S130: global: the band's cache tiles
        want = max(1, -(-NH * QT // npool))
        HB = next((d for d in DIVS if d >= want and NH % d == 0), 8)
        groups = [(qt, h0) for qt in range(qt0, qt0 + QT) for h0 in range(0, NH, HB)]
        per = -(-len(groups) // npool)
        assert per <= self.GMAX, f"biast: {len(groups)} groups on {npool} cores"
        nc = -(-len(groups) // per)
        cores = pool[:nc]
        crs = rect_crs(cores)
        cnt = {qt: sum(1 for kt in range(kt0, kt0 + NK) if kind(kt, qt, p0c, AT, MT, self.win, self.NDV, glob, bs // 32)[0] == 0)
               for qt in range(qt0, qt0 + QT)}
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cl = []
        for i, c in enumerate(cores):
            mine = groups[i * per:(i + 1) * per]
            enc = [(qt << 8) | h0 for (qt, h0) in mine] + [0] * (self.GMAX - len(mine))
            cl.append((c.x, c.y, len(mine), enc, [len(mine)] + [cnt[qt] for (qt, _) in mine] + [0] * (self.GMAX - len(mine))))
        ct = [AT, MT, self.win, self.NDV, NK, HB, self.MV, kt0, self.TPG, glob, bs // 32]   # S122 window; S130 global
        B16 = ttnn.bfloat16
        cb = lambda i, n, page=2048: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=B16, page_size=page)])
        cbt = ttnn.CBDescriptor(total_size=self.TPG * 34, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=self.TDT, page_size=self.TPG)])
        st = dict(cores=cl, crs=crs, ctr=ct + acc(raug, tab, cp), ctw=ct + acc(out, cp), ctc=[HB],
                  cc=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False),
                  cbs=[cbt, cb(2, 32), cb(4, 1), cb(5, HB * 17), cb(6, HB), cb(7, 1, 64), cb(8, 1, 64), cb(16, 4)]
                  + ([cb(9, 1)] if glob else []) + [ttnn.CBDescriptor(total_size=64, core_ranges=crs, format_descriptors=[
                      ttnn.CBFormatDescriptor(buffer_index=10, data_format=ttnn.uint32, page_size=64)])])   # S130: counts
        if not hasattr(self, "_st"):
            self._st = {}
        self._st[key] = st
        return st
