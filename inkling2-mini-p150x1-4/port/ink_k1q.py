"""bsfp4 K1a: the q side in one program (kernels/k1q_*.cpp): from the projection y [1, 1, M, YT*32] (q | r | gate |
sink) straight to qh [1, NH, M, HD] bf16 in the SDPA layout, q = l2clip(y_q * qscale, thr) per (row, head) (the
INK_L2R form: x * min(1, thr * rsqrt(sum x^2))). Replaces slice + heads + l2clip + bf16 + the SDPA permute.
Not bitwise: the row sum of squares goes through the FPU (tf32 squares): PCC gate vs the op chain."""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def per_card(dev, t):
    """the per-card torch copies of a device tensor (one for a single device)."""
    if hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1:
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]
    return [ttnn.to_torch(t)]


def to_cards(dev, parts, dtype):
    """one device tensor holding parts[c] on card c (replicated if one part)."""
    if len(parts) == 1:
        return ttnn.from_torch(parts[0], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    import torch as _t
    return ttnn.from_torch(_t.cat(parts, 0), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class K1Q:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
        self.J = up(torch.ones(1, 1, 32, 32), ttnn.bfloat16)
        self.ONE = up(torch.ones(1, 1, 32, 32), ttnn.float32)
        self._S = {}

    def scales(self, qscale, NH, HD, host=None):
        """[1, 1, 32, NH*HD] fp32: qscale (flattened) in every row; built once per scale tensor."""
        e = self._S.get(id(qscale))
        if e is None:   # per card: with the attention split by heads every card has its own heads' scales
            parts = per_card(self.dev, qscale)
            rows = [t.float().reshape(1, 1, 1, NH * HD).repeat(1, 1, 32, 1) for t in parts]
            e = (to_cards(self.dev, rows, ttnn.float32), qscale)
            self._S[id(qscale)] = e
        return e[0]

    def __call__(self, y, qscale, thr, NH, HD, host=None, tau32=None):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        M, YT = int(y.padded_shape[-2]), int(y.padded_shape[-1]) // 32
        MT, CT = M // 32, HD // 32
        S = self.scales(qscale, NH, HD, host)
        qh = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NH, M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG)
        NJ = MT * NH
        nc = min(NJ, len(self.cores))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        per, ex = divmod(NJ, nc)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(cores):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, j0, y.buffer_address(), S.buffer_address(), self.J.buffer_address(), self.ONE.buffer_address(),
                            qh.buffer_address()] + ([tau32.buffer_address()] if tau32 is not None else [])
            rc[c.x][c.y] = [n_]
            j0 += n_
        ct = [MT, CT, YT] + acc(y, S, self.J, self.ONE, qh) + (acc(tau32) if tau32 is not None else [])
        dfs = [("K1_TAU", "1")] if tau32 is not None else []
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in ((1, 3, 4, 24, 26) if tau32 is not None else (1, 3, 24, 26)):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        ks = [kd("k1q_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()), kd("k1q_dm.cpp", [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("k1q_compute.cpp", [CT, _bits(thr)], rc, cc)]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        B16, F32 = ttnn.bfloat16, ttnn.float32
        cbs = [cb(0, 2 * CT, B16, 2048), cb(1, 2 * CT, F32, 4096), cb(2, 1, B16, 2048), cb(3, 1, F32, 4096), cb(16, 2, B16, 2048),
               cb(24, CT, F32, 4096), cb(25, 2 * CT, F32, 4096), cb(26, 1, F32, 4096)]
        if tau32 is not None:
            cbs += [cb(4, 2, F32, 4096), cb(27, 1, B16, 2048)]
        ttnn.generic_op([y, S, self.J, self.ONE, qh] + ([tau32] if tau32 is not None else []), ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        return qh
