"""ink2: Inkling capped SwiGLU over the routed slots in one program (kernels/cswiglu_*.cpp; same job split as the
library's moe_decode/swiglu, new SFPU math): a = tanh(g/4) sigmoid(g) tanh(u/25) (the 4 * 25 on the routing weights,
INK_ALG). y: [1, S, 1, 2*I] (gate | up per slot) bf16 or fp32 TILE -> a: [1, S, 1, I] bf16 TILE.
Replaces slice x2 + typecast x2 + 6 eltwise + typecast."""
import os
import struct
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", "/w/kernels")


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class CSwiGLUPacked:
    """same math, slots packed as rows (S x fewer SFPU tiles); only row 0 of each output tile is written."""

    def __init__(self, mesh, n_cores=12, gcap=4.0, ucap=25.0):
        self.mesh, self.nc = mesh, n_cores
        self.g = mesh.compute_with_storage_grid_size()
        self.gs, self.us = 1.0 / gcap, 1.0 / ucap

    def __call__(self, y, out=None):
        S = y.shape[1]
        IT = y.shape[-1] // 64
        assert y.dtype == ttnn.bfloat16 and S <= 16
        nc = min(self.nc, IT)
        while IT % nc:
            nc -= 1
        per = IT // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, 1, IT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, y.buffer_address()]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, per, ttnn.bfloat16, 2048), cb(1, per, ttnn.bfloat16, 2048), cb(2, 1, ttnn.bfloat16, per * S * 256),
               cb(3, 1, ttnn.bfloat16, per * S * 128), cb(16, per, ttnn.bfloat16, 2048)]
        kernels = [
            kd("cswip_reader.cpp", [IT, S] + acc(y), rr, ttnn.ReaderConfigDescriptor()),
            kd("cswip_writer.cpp", [IT, S] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("cswip_compute.cpp", [_bits(self.gs), _bits(self.us)], rc, cc),
        ]
        ttnn.generic_op([y, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


class CSwiGLU:
    def __init__(self, mesh, n_cores=32, gcap=4.0, ucap=25.0, full=False):
        """full (S27): y [1, S, 32, 2*I] with 32 token rows per slot tile (prefill); out [1, S, 32, I]."""
        self.mesh, self.nc, self.full = mesh, n_cores, full
        self.g = mesh.compute_with_storage_grid_size()
        self.gs, self.us = 1.0 / gcap, 1.0 / ucap

    def __call__(self, y, out=None):
        S = y.shape[1]
        IT = y.shape[-1] // 64
        jobs = S * IT
        nc = min(self.nc, jobs)
        while jobs % nc:
            nc -= 1
        per = jobs // nc
        cores = [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        y32 = y.dtype == ttnn.float32
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, 32 if self.full else 1, IT * 32]), ttnn.bfloat16,
                                                 ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, y.buffer_address()]
            rw[c.x][c.y] = [i * per, per, out.buffer_address()]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        if y32:
            utd = [ttnn.UnpackToDestMode.Default] * 64
            utd[0] = utd[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
        fmt, tb = (ttnn.float32, 4096) if y32 else (ttnn.bfloat16, 2048)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2, fmt, tb), cb(1, 2, fmt, tb), cb(16, 2, ttnn.bfloat16, 2048)]
        kernels = [
            kd("cswiglu_reader.cpp", [IT, int(y32)] + acc(y) + [int(self.full)], rr, ttnn.ReaderConfigDescriptor()),
            kd("cswiglu_writer.cpp", [2048] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("cswiglu_compute.cpp", [_bits(self.gs), _bits(self.us)], rc, cc),
        ]
        ttnn.generic_op([y, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
