"""ink2: weighted combine of the K routed expert outputs in one program (kernels/comb8_*.cpp; job split as the library
moe_decode/moe_combine, here without the shared expert and with SFPU fp32 products): d [1,K,1,H] bf16 (slot rows,
ExpertMM output), w [1,1,K,1] fp32 -> out [1,1,1,H] (bf16 or fp32). Replaces typecast + reshape + mul + sum + typecast."""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", "/w/kernels")


class Comb8P:
    """combine as W @ D_t per output tile (slot rows packed into one tile; FPU matmul, fp32 accumulation; weights
    enter the FPU as tf32)."""

    def __init__(self, mesh, max_cores=12):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, dd, w, out_dtype=ttnn.bfloat16):
        K, H = dd.shape[1], dd.shape[-1]
        HT = H // 32
        nc = min(self.max_cores, HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, dd.buffer_address(), w.buffer_address()]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        o32 = out_dtype == ttnn.float32
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, per, ttnn.bfloat16, 2048), cb(1, 1, ttnn.float32, 4096), cb(2, 1, ttnn.float32, 4096),
               cb(3, 1, ttnn.bfloat16, per * K * 128), cb(16, 2, out_dtype, 4096 if o32 else 2048)]
        kernels = [
            kd("comb8p_reader.cpp", [K, HT] + acc(dd, w), rr, ttnn.ReaderConfigDescriptor()),
            kd("comb8_writer.cpp", [4096 if o32 else 2048] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("comb8p_compute.cpp", [], rc, cc),
        ]
        ttnn.generic_op([dd, w, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


class Comb8:
    def __init__(self, mesh, max_cores=12):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, dd, w, out_dtype=ttnn.bfloat16):
        K, H = dd.shape[1], dd.shape[-1]
        HT = H // 32
        nc = min(self.max_cores, HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), out_dtype, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, dd.buffer_address(), w.buffer_address()]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        o32 = out_dtype == ttnn.float32
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2 * K, ttnn.bfloat16, 2048), cb(1, K, ttnn.float32, 4096), cb(2, 1, ttnn.float32, 4096),
               cb(16, 2, out_dtype, 4096 if o32 else 2048)]
        kernels = [
            kd("comb8_reader.cpp", [K, HT] + acc(dd, w), rr, ttnn.ReaderConfigDescriptor()),
            kd("comb8_writer.cpp", [4096 if o32 else 2048] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("comb8_compute.cpp", [K], rc, cc),
        ]
        ttnn.generic_op([dd, w, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
