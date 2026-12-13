"""bsfp4 ARES-PF: the prefill attention-residual read (Prefill.attn_res after the rms rows) in two programs.

outs[k] [1,1,M,H] fp32 = sum_s softmax_s(R_s . q_k) R_s for k < NK, with R_s [1,1,M,H] bf16 (rms-normed sources) and
qm [1,1,H,NK] bf16 (q^T / sqrt(H), Prefill.qmat). Program A (kernels/arspf_*.cpp, one core per 32-row tile): scores
(HiFi4 matmul, fp32), softmax over the sources (SFPU, fp32), diagonal weight tiles D [1,1,M,NS*NK*32] fp32. Program B
(kernels/arwpf_*.cpp, all cores, jobs (row tile, column tile)): out_k = sum_s D_sk @ R_s (fp32 DEST). The matmul operands are
tf32, so the weights go through them as hi + lo pairs (~2^-21 relative): PCC gate, not bitwise."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
NKMAX = 4


class AResPF:
    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        e = torch.zeros(1, 1, 32, NKMAX * 32)
        for k in range(NKMAX):
            e[0, 0, k, k * 32:(k + 1) * 32] = 1.0
        self.E = ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.I = ttnn.from_torch(torch.eye(32).reshape(1, 1, 32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

    @staticmethod
    def _cc(fp32_cbs=()):
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32_cbs:
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        return cc

    def __call__(self, R, qm, nk):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        NS, NK = len(R), nk
        M, H = int(R[0].padded_shape[-2]), int(R[0].padded_shape[-1])
        MT, KT = M // 32, H // 32
        dev = self.dev
        D = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, 2 * NS * NK * 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                           ttnn.DRAM_MEMORY_CONFIG)
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                               ttnn.DRAM_MEMORY_CONFIG) for _ in range(NK)]
        B16, F32 = ttnn.bfloat16, ttnn.float32

        def cbd(crs, i, n, fmt, page):
            return ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])

        def kd(src, crs, cta, rt, cfg):
            return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=cta, runtime_args=rt, config=cfg)

        # ---- program A: one row tile per core (MT <= cores; else consecutive row tiles per core)
        nca = min(MT, len(self.cores))
        ca = self.cores[:nca]
        crs = rect_crs(ca)
        per, ex = divmod(MT, nca)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        r0 = 0
        for i, c in enumerate(ca):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, r0, qm.buffer_address(), self.E.buffer_address(), self.I.buffer_address(), D.buffer_address()] \
                + [r.buffer_address() for r in R]
            rc[c.x][c.y] = [n_]
            r0 += n_
        ct = [KT, NS, NK] + acc(R[0], qm, self.E, self.I, D)
        ks = [kd("arspf_dm.cpp", crs, [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
              kd("arspf_dm.cpp", crs, [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("arspf_compute.cpp", crs, [KT, NS, NK], rc, self._cc((3, 24, 25, 26, 27)))]
        cbs = [cbd(crs, 0, 4, B16, 2048), cbd(crs, 1, KT, B16, 2048), cbd(crs, 2, NKMAX, B16, 2048), cbd(crs, 3, 1, F32, 4096),
               cbd(crs, 16, 4, F32, 4096), cbd(crs, 24, NS, F32, 4096), cbd(crs, 25, 1, F32, 4096), cbd(crs, 26, NS, F32, 4096),
               cbd(crs, 27, 1, F32, 4096), cbd(crs, 28, 2, F32, 4096)]
        ttnn.generic_op(list(R) + [qm, self.E, self.I, D], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        # ---- program B: jobs (rt, j), consecutive per core
        NJ = MT * KT
        ncb = min(NJ, len(self.cores))
        cb_ = self.cores[:ncb]
        crs = rect_crs(cb_)
        per, ex = divmod(NJ, ncb)
        rr, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(cb_):
            n_ = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [n_, j0, D.buffer_address()] + [o.buffer_address() for o in outs] + [r.buffer_address() for r in R]
            rc[c.x][c.y] = [n_, j0]
            j0 += n_
        ct = [KT, NS, NK] + acc(R[0], D, outs[0])
        ks = [kd("arwpf_dm.cpp", crs, [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
              kd("arwpf_dm.cpp", crs, [1] + ct, rr, ttnn.WriterConfigDescriptor()),
              kd("arwpf_compute.cpp", crs, [KT, NS, NK], rc, self._cc())]
        cbs = [cbd(crs, 0, 2 * NS * NK, F32, 4096), cbd(crs, 1, 2 * NS, B16, 2048), cbd(crs, 16, 2, F32, 4096)]
        ttnn.generic_op(list(R) + [D] + outs, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        return outs
