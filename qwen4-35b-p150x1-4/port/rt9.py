"""Q4_RT9_FUSE (default off): single-program (9*KS)-core fused Router9 matmul + parallel top-8 + fused softmax + sigmoid(col 256).

Replaces:
  1. ttnn.matmul(xm, lay["router_sh9"], ...)   (~10.7 us)
  2. RouterTopK8(sh9=True)(lg)                 (~10.6 us)
with ONE ProgramDescriptor (kernels_rt9/rt9_{dm,compute}.cpp):
  - xm [1,1,1,2048] bf16 TILE (L1 or DRAM)
  - w_pk [1,1,32,576*32] bf16 or bfloat8_b TILE (DRAM, packed N-major: 9 N-tiles x 64 K-tiles)
  -> val [1,1,1,9] bf16 TILE (L1), idx [1,1,1,9] uint16 RM (L1).
"""
import os
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_rt9")


def pack_w_rt9(w_2048x288):
    """Pack [2048, 288] (KT=64, NT=9) into N-major tile stream [1, 1, 32, 576*32] (page nt*64 + k = tile (k, nt))."""
    assert tuple(w_2048x288.shape) == (2048, 288), w_2048x288.shape
    T = w_2048x288.reshape(64, 32, 9, 32).permute(2, 0, 1, 3).contiguous()  # [9, 64, 32, 32]
    return T.reshape(576, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 576 * 32).contiguous()


class Router9Fused:
    """Single-program (9*KS)-core router matmul + parallel top-8 + fused softmax + sigmoid(col 256)."""

    def __init__(self, mesh, dtype=None, fid=None, ks=None, out_l1=True):
        self.mesh = mesh
        self.dtype = dtype if dtype is not None else (
            ttnn.bfloat8_b if os.environ.get("Q4_RT9_BF8", "1") == "1" else ttnn.bfloat16
        )
        self.wpage = 1088 if self.dtype == ttnn.bfloat8_b else 2048
        fid_s = fid or os.environ.get("Q4_RT9_FID", "HiFi2")
        self.fid = getattr(ttnn.MathFidelity, fid_s)
        self.ks = int(ks if ks is not None else os.environ.get("Q4_RT9_KS", "8"))
        assert self.ks in (4, 8), self.ks
        self.half = 32 // self.ks
        self.out_l1 = out_l1
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, self.ks - 1))])
        self.reds = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(nt, 0)) for nt in range(9)]
        self.c0 = self.reds[0]

    def _alloc_out(self):
        mem = ttnn.L1_MEMORY_CONFIG if self.out_l1 else ttnn.DRAM_MEMORY_CONFIG
        val = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 9]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mem)
        idx = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 9]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mem)
        return val, idx

    def __call__(self, xm, w_pk):
        val, idx = self._alloc_out()
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct_base = [self.wpage, self.c0.x, self.c0.y, self.ks] + acc(xm, w_pk, val, idx)
        crta = [xm.buffer_address(), w_pk.buffer_address(), val.buffer_address(), idx.buffer_address()]

        rt_dm = ttnn.RuntimeArgs()
        rt_c = ttnn.RuntimeArgs()
        for nt in range(9):
            rx, ry = self.reds[nt].x, self.reds[nt].y
            for ks in range(self.ks):
                rt_dm[nt][ks] = [nt, ks, rx, ry]
                rt_c[nt][ks] = [nt, ks]

        kdd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct, runtime_args=rt, common_runtime_args=crta, config=cfg)
        kdc = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=ct, runtime_args=rt, config=cfg)

        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)
        kernels = [
            kdd("rt9_dm.cpp", [0] + ct_base, rt_dm, ttnn.ReaderConfigDescriptor()),
            kdd("rt9_dm.cpp", [1] + ct_base, rt_dm, ttnn.WriterConfigDescriptor()),
            kdc("rt9_compute.cpp", [self.ks], rt_c, ccfg),
        ]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(
            total_size=page * n, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        bf = ttnn.bfloat16
        cbs = [
            cb(0, self.half, bf, 2048),
            cb(1, self.half, bf, 2048),
            cb(2, self.half, self.dtype, self.wpage),
            cb(3, self.half, self.dtype, self.wpage),
            cb(4, 1, bf, 2048),
            cb(5, self.ks - 1, bf, 2048),
            cb(6, 1, bf, 2048),
            cb(7, 1, bf, 2048),
            cb(8, 1, ttnn.uint16, 64),
            cb(9, 1, bf, 2048),
            cb(10, 1, bf, 2048),
            cb(11, 1, bf, 2048),
            cb(12, 1, bf, 2048),
            cb(14, 1, bf, 2048),
            cb(15, 1, bf, 2048),
            cb(16, 1, bf, 2048),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(2)]
        ttnn.generic_op([xm, w_pk, val, idx], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return val, idx
