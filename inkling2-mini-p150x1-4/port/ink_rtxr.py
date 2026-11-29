"""ink2 S83: Route8XR, the router logits + top-8 for the M token rows of a verify pass in ONE program with the rows in
the tile (kernels/rtxr_*): the 16 Route8X cores read the router weights once, every logit tile carries all M token rows,
the selector sums / sigmoids / biases the 4 M packed rows (token t, logit tile e at row 4 t + e), and token t's top-K
runs on core t. Same call and output layout as Route8XM (ids [1,1,1,8M] uint16 RM, w [1,1,8M,1] fp32 TILE, L1);
every row bitwise vs the one-token Route8X. M <= 32 (S86: ceil(M / 8) selector tiles, tokens scanned round-robin on the 16 cores)."""
import os
import struct
import ttnn
from ink_rtx import Route8X, KDIR


class Route8XR(Route8X):
    def __call__(self, x, router, bias, M, ids=None, w=None):
        assert 1 <= M <= 32
        E, K, ET, CH, KQ = self.E, self.K, self.ET, self.ch, self.kq
        KT = x.shape[-1] // 32 // KQ
        assert (x.shape[-1] // 32) % KQ == 0 and KT % CH == 0 and router.dtype == ttnn.bfloat16
        L1 = ttnn.L1_MEMORY_CONFIG
        ids = ids or ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, K * M]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, L1)
        w = w or ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K * M, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, L1)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nscan = min(M, len(self.cores))
        ST = -(-M // 8)
        scan = [self.mesh.worker_core_from_logical_core(c) for c in self.cores[:nscan]]
        snoc = [v for n in scan for v in (n.x, n.y)]
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            j, q = c.x - self.origin[0], c.y - self.origin[1]
            s = 1 if i == 0 else 0
            tok = i if i < nscan else 0xFFFF
            rr[c.x][c.y] = [x.buffer_address(), router.buffer_address(), bias.buffer_address(), j, s, q * KT, tok, nscan]
            rw[c.x][c.y] = [x.buffer_address(), ids.buffer_address(), w.buffer_address(), j, s, self.n0.x, self.n0.y, q * KT,
                            j * KQ + q, ET * KQ, tok, nscan] + (snoc if s else [])
            rc[c.x][c.y] = [s]
        sb = struct.unpack("<I", struct.pack("<f", float(self.scale)))[0]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg, defines=[("RTXR_M", str(M))])
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[2] = utd[4] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        F32, B16 = ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2 * CH, B16, 2048), cb(1, 2 * CH, B16, 2048), cb(2, 1, F32, 4096), cb(3, 1, F32, 4096),
               cb(4, KQ * ST, F32, 4096), cb(16, ST, F32, 4096), cb(17, ST, F32, 4096), cb(18, 1, F32, 4096),
               cb(19, 1, ttnn.uint16, 64), cb(21, 1, ttnn.uint32, 128), cb(24, 2, F32, 4096)]
        kernels = [
            kd("rtxr_reader.cpp", [KT, ET, CH, 2048, K, M] + acc(router, bias), rr, ttnn.ReaderConfigDescriptor()),
            kd("rtxr_writer.cpp", [KT, ET, CH, E, K, sb, KQ, M] + acc(x, ids, w), rw, ttnn.WriterConfigDescriptor()),
            kd("rtxr_compute.cpp", [KT, ET, CH, KQ], rc, cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(4)]
        ttnn.generic_op([x, router, bias, ids, w], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return ids, w
