"""ink2-small: router logits + top-8 selection in one program (kernels/rtx_*.cpp): ET = E/32 cores, core j computes
logit tile j = x @ router[:, 32j:32j+32] (bf16 x bf16, fp32 accumulation), row 0 goes to core 0, which runs the
route8 selection (sigmoid, + bias, scalar top-K, renormalised weights). x bf16 [1,1,1,H] TILE, router bf16 [H, E] TILE,
bias fp32 [1,1,1,E] -> ids uint16 ROW_MAJOR [1,1,1,K], w fp32 TILE [1,1,K,1]. Replaces router matmul + route8."""
import os
import struct
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class Route8X:
    def __init__(self, mesh, E=128, K=8, scale=8.0, ch=6, kq=None, origin=(0, 0)):
        self.mesh, self.E, self.K, self.scale, self.ch = mesh, E, K, scale, ch
        self.ET = E // 32
        self.kq = kq or int(os.environ.get("INK_RTX_KQ", "4"))   # K parts per logit tile: ET x KQ cores
        ox, oy = self.origin = origin
        self.cores = [ttnn.CoreCoord(ox + j, oy + q) for q in range(self.kq) for j in range(self.ET)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(ox, oy), ttnn.CoreCoord(ox + self.ET - 1, oy + self.kq - 1))])
        self.n0 = mesh.worker_core_from_logical_core(self.cores[0])

    def __call__(self, x, router, bias):
        k, c, ios, sems, r = self.build(x, router, bias)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=sems, cbs=c))
        return r

    def build(self, x, router, bias, wait=None):
        """launch() part: wait = (semaphore id, count): the writer waits before it reads x (x from a co-scheduled program)."""
        E, K, ET, CH = self.E, self.K, self.ET, self.ch
        KQ = self.kq
        KT = x.shape[-1] // 32 // KQ          # K tiles per core
        assert (x.shape[-1] // 32) % KQ == 0 and KT % CH == 0 and router.dtype == ttnn.bfloat16
        DR = ttnn.DRAM_MEMORY_CONFIG
        ids = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, K]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DR)
        w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, DR)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        par2 = os.environ.get("INK_RTX_PAR2", "0") == "1" and os.environ.get("INK_RTX_SPLIT", "1") == "1" and E // 32 == 4 and K <= 8
        n1 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(self.origin[0] + 1, self.origin[1]))
        for c in self.cores:
            j, q = c.x - self.origin[0], c.y - self.origin[1]
            s = 1 if (j == 0 and q == 0) else (2 if (par2 and j == 1 and q == 0) else 0)
            rr[c.x][c.y] = [x.buffer_address(), router.buffer_address(), bias.buffer_address(), j, s, q * KT]
            rw[c.x][c.y] = [x.buffer_address(), ids.buffer_address(), w.buffer_address(), j, s, self.n0.x, self.n0.y, q * KT,
                            j * KQ + q, ET * KQ] + ([n1.x, n1.y] if par2 else [0, 0]) + (list(wait) if wait else [0, 0])
            rc[c.x][c.y] = [s]
        sb = struct.unpack("<I", struct.pack("<f", float(self.scale)))[0]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg,
            defines=[(d_, "1") for d_ in os.environ.get("INK_RTX_DEFS", "").split("+") if d_] + ([("RTX_XROW0", "1")] if os.environ.get("INK_RTX_XROW0", "1") == "1" else []) + ([("RTX_ROWS", "1")] if os.environ.get("INK_RTX_ROWS", "1") == "1" and self.E // 32 <= 4 else [])
            + ([("RTX_SPLIT", "1"), ("RTX_K", str(K))] if os.environ.get("INK_RTX_SPLIT", "1") == "1" else [])
            + ([("RTX_PAR2", "1")] if par2 else []))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[2] = utd[4] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        F32, B16 = ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2 * CH, B16, 2048), cb(1, 2 * CH, B16, 2048), cb(2, 1, F32, 4096), cb(3, 1, F32, 4096),
               cb(4, KQ, F32, 4096), cb(16, 1, F32, 4096), cb(17, 1, F32, 4096), cb(18, 1, F32, 4096),
               cb(19, 1, ttnn.uint16, 64), cb(21, 1, ttnn.uint32, 128)] + ([cb(22, 1, ttnn.uint32, 128), cb(23, 1, ttnn.uint32, 128)] if par2 else [])
        kernels = [
            kd("rtx_reader.cpp", [KT, ET, CH, 2048] + acc(router, bias), rr, ttnn.ReaderConfigDescriptor()),
            kd("rtx_writer.cpp", [KT, ET, CH, E, K, sb, KQ] + acc(x, ids, w), rw, ttnn.WriterConfigDescriptor()),
            kd("rtx_compute.cpp", [KT, ET, CH, KQ], rc, cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in ((0,) + ((wait[0],) if wait else ()))]
        return kernels, cbs, [x, router, bias, ids, w], sems, (ids, w)
