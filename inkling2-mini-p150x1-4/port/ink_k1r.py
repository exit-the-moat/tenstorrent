"""bsfp4 K1r: BiasT's per-token rows [1, M, NH, 32] bf16 = [l2clip(r * rscale) | sink | 1 | 0...] (Prefill._raug of the
clipped r) straight from the projection y in one program (kernels/k1r_*.cpp). Replaces the r / sink slices, the r
l2clip chain and _raug on the local visits. The row sum of squares goes through the FPU: PCC gate vs the op chain."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class K1R:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
        self.J = up(torch.ones(1, 1, 32, 32), ttnn.bfloat16)
        self.ONE = up(torch.ones(1, 1, 32, 32), ttnn.float32)
        self._R = {}

    def rtile(self, rscale, NH, DR, host=None):
        e = self._R.get(id(rscale))
        if e is None:   # per card (the attention split by heads: each card its own heads' rscale)
            from ink_k1q import per_card, to_cards
            tiles = []
            for part in per_card(self.dev, rscale):
                t = torch.zeros(1, 1, 32, 32)
                t[0, 0, :NH, :DR] = part.float().reshape(NH, DR)
                tiles.append(t)
            e = (to_cards(self.dev, tiles, ttnn.float32), rscale)
            self._R[id(rscale)] = e
        return e[0]

    def __call__(self, y, rscale, thr, NH, HD, DR, host=None, tau32=None):
        """tau32 (ink2 S147): the tau rows [1, 1, M, 32] fp32 of a global visit: r = bf16(bf16(clip) * tau), as the eager chain."""
        from ink_crs import rect_crs
        assert DR == 16 and NH % 2 == 0 and NH <= 32
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        M, YT = int(y.padded_shape[-2]), int(y.padded_shape[-1]) // 32
        MT = M // 32
        RT0 = NH * HD // 32
        ST0 = (2 * NH * HD + NH * DR) // 32
        R = self.rtile(rscale, NH, DR, host)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, NH, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        nc = min(MT, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(MT, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        r0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, r0, y.buffer_address(), out.buffer_address(), R.buffer_address(), self.J.buffer_address(),
                            self.ONE.buffer_address()] + ([tau32.buffer_address()] if tau32 is not None else [])
            rc[c.x][c.y] = [n_ * 32]
            r0 += n_
        ct = [YT, RT0, ST0, NH] + acc(y, out, R, self.J, self.ONE) + (acc(tau32) if tau32 is not None else [])
        dfs = [("K1R_TAU", "1")] if tau32 is not None else []
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in (3, 5, 24, 26):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        ks = [kd("k1r_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()), kd("k1r_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("k1r_compute.cpp", [_bits(thr)], rc, cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        B16, F32 = ttnn.bfloat16, ttnn.float32
        cbs = [cb(0, NH // 2 + 1, B16, 2048), cb(1, 2, B16, 2048), cb(2, 2, B16, 2048), cb(3, 1, F32, 4096), cb(4, 1, B16, 2048),
               cb(5, 1, F32, 4096), cb(16, 2, B16, 2048), cb(24, 1, F32, 4096), cb(25, 2, F32, 4096), cb(26, 1, F32, 4096)]
        if tau32 is not None:
            cbs += [cb(6, 2, ttnn.uint32, 64), cb(7, 1, F32, 4096)]
        ttnn.generic_op([y, R, self.J, self.ONE, out] + ([tau32] if tau32 is not None else []),
                        ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        return out
