"""bsfp4 RMSK: the prefill rms norms (Dev.rms + bf16: unorm / wnorm) as one program per call (kernels/rmsk_*.cpp):
y [1,1,M,H] bf16 = bf16(x * rsqrt(mean(x^2) + eps) [* w]). x bf16 or fp32 TILE; the row count comes from x. The row
sum of squares goes through one FPU matmul per row tile (tf32 partials): PCC gate vs the op chain."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class RmsK:
    def __init__(self, dev, eps):
        self.dev, self.eps = dev, eps
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self.J = ttnn.from_torch(torch.ones(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self._W = {}

    def wrow(self, w, H, host=None):
        """[1, 1, 32, H] fp32: the weight row in every row (built once per weight tensor, outside any capture)."""
        e = self._W.get(id(w))
        if e is None:   # per card (a weight may differ per card on the mesh)
            from ink_k1q import per_card, to_cards
            rows = [t.float().reshape(1, 1, 1, -1)[..., :H].repeat(1, 1, 32, 1) for t in per_card(self.dev, w)]
            e = (to_cards(self.dev, rows, ttnn.float32), w)
            self._W[id(w)] = e
        return e[0]

    def __call__(self, x, w=None, host=None):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        M, H = int(x.padded_shape[-2]), int(x.padded_shape[-1])
        MT, KT = M // 32, H // 32
        xf = x.dtype == ttnn.float32
        XB = 4096 if xf else 2048
        WR = self.wrow(w, H, host) if w is not None else self.J
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        nc = min(MT, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(MT, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        r0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, r0, x.buffer_address(), WR.buffer_address(), self.J.buffer_address(), y.buffer_address()]
            rc[c.x][c.y] = [n_]
            r0 += n_
        hw = int(w is not None)
        ct = [KT, XB, hw] + acc(x, WR, self.J, y)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in ((0, 1, 25) if xf else (1, 25)):   # not cb 24: it feeds the matmul (srcA)
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=cta, runtime_args=rt, config=cfg)
        ks = [kd("rmsk_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()), kd("rmsk_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("rmsk_compute.cpp", [KT, hw, _bits(1.0 / H), _bits(self.eps)], rc, cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        B16, F32 = ttnn.bfloat16, ttnn.float32
        cbs = [cb(0, 4, F32 if xf else B16, XB), cb(1, 4, F32, 4096), cb(2, 1, B16, 2048), cb(16, 2, B16, 2048),
               cb(24, 2, F32, 4096), cb(25, 1, F32, 4096)]
        ttnn.generic_op([x, WR, self.J, y], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        return y
