"""ink2: Inkling router selection in one program (kernels/route8_*.cpp; data-movement top-k idea from tt-kernels
moe_decode/router_topk, here fp32 keys + sigmoid + bias + renormalised weights): logits [1,1,1,E] fp32 TILE ->
ids uint16 ROW_MAJOR [1,1,1,K] (ExpertMM gather list) and weights fp32 TILE [1,1,K,1]
(w = s[ids] / sum s[ids] * scale, s = sigmoid(logits), ids = top-K of s + bias). Replaces ~14 ttnn ops."""
import os
import struct
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class Route8:
    def __init__(self, mesh, E=128, K=8, scale=8.0, core=(0, 0)):
        self.mesh, self.E, self.K, self.scale = mesh, E, K, scale
        c = ttnn.CoreCoord(*core)
        self.core, self.crs = c, ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])

    def __call__(self, logits, bias):
        E, K, ET = self.E, self.K, self.E // 32
        L1 = ttnn.DRAM_MEMORY_CONFIG
        ids = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, K]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, L1)
        w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, L1)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        c = self.core
        rr[c.x][c.y] = [logits.buffer_address(), bias.buffer_address()]
        rw[c.x][c.y] = [ids.buffer_address(), w.buffer_address()]
        sb = struct.unpack("<I", struct.pack("<f", float(self.scale)))[0]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[0] = utd[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, ET, ttnn.float32, 4096), cb(1, ET, ttnn.float32, 4096), cb(16, ET, ttnn.float32, 4096),
               cb(17, ET, ttnn.float32, 4096), cb(18, 1, ttnn.float32, 4096), cb(19, 1, ttnn.uint16, 64)]
        kernels = [
            kd("route8_reader.cpp", [ET] + acc(logits, bias), rr, ttnn.ReaderConfigDescriptor()),
            kd("route8_writer.cpp", [E, K, sb] + acc(ids, w), rw, ttnn.WriterConfigDescriptor()),
            kd("route8_compute.cpp", [ET], [], cc),
        ]
        ttnn.generic_op([logits, bias, ids, w], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return ids, w
