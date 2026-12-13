"""1-op 32-core (4x8) Interleaved-to-Interleaved RMSNorm wrapper (M<=32, H=2048, target < 8 us)."""
import os
import struct
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_mega")


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class FastRMSNorm32:
    """1-op 32-core (4x8, (0,0)..(3,7)) L1/DRAM interleaved RMSNorm for [1, 1, M<=32, 2048] bf16 TILE."""

    def __init__(self, dev):
        self.dev = dev
        self.is_mesh = hasattr(dev, "shape") and hasattr(dev, "get_num_devices")
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 7))])
        self.cores = [ttnn.CoreCoord(i % 4, i // 4) for i in range(32)]
        self.p0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        self.p1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(3, 7))
        # Verify single contiguous physical rectangle on Blackhole
        rect_area = (self.p1.x - self.p0.x + 1) * (self.p1.y - self.p0.y + 1)
        assert rect_area == 32, f"Expected 32-core single phys rect, got ({self.p0.x},{self.p0.y})..({self.p1.x},{self.p1.y}) area={rect_area}"
        self.cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )

    def _build_prog(self, x_d, w_d, o_d, eps: float):
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cta_base = acc(x_d, w_d, o_d)
        inv_h = _f32_bits(1.0 / 2048.0)
        eps_b = _f32_bits(eps)

        rta_dm = ttnn.RuntimeArgs()
        rta_c = ttnn.RuntimeArgs()
        xa, wa, oa = x_d.buffer_address(), w_d.buffer_address(), o_d.buffer_address()
        for cid, c in enumerate(self.cores):
            rta_dm[c.x][c.y] = [cid, xa, wa, oa, self.p0.x, self.p0.y, self.p0.x, self.p0.y, self.p1.x, self.p1.y]
            rta_c[c.x][c.y] = [1 if cid == 0 else 0, inv_h, eps_b]

        cb = lambda idx, nt: ttnn.CBDescriptor(
            total_size=nt * 2048, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)],
        )
        cbs = [cb(0, 2), cb(1, 2), cb(2, 1), cb(3, 1), cb(4, 32), cb(5, 1), cb(6, 2), cb(7, 2)]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=self.crs, initial_value=0),
        ]
        return ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fast_rmsn32_dm.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs, compile_time_args=[0] + cta_base,
                    runtime_args=rta_dm, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fast_rmsn32_dm.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs, compile_time_args=[1] + cta_base,
                    runtime_args=rta_dm, config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fast_rmsn32_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.crs, compile_time_args=[],
                    runtime_args=rta_c, config=self.cc,
                ),
            ],
            cbs=cbs,
            semaphores=sems,
        )

    def __call__(self, x, w, out=None, eps: float = 1e-6):
        if out is None:
            out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG)
        if not self.is_mesh:
            return ttnn.generic_op([x, w, out], self._build_prog(x, w, out, eps))
        mp = ttnn.MeshProgramDescriptor()
        x_dts = ttnn.get_device_tensors(x)
        w_dts = ttnn.get_device_tensors(w)
        o_dts = ttnn.get_device_tensors(out)
        sh = self.dev.shape
        for idx, (xd, wd, od) in enumerate(zip(x_dts, w_dts, o_dts)):
            mc = ttnn.MeshCoordinate(idx // sh[1], idx % sh[1])
            mp[ttnn.MeshCoordinateRange(mc, mc)] = self._build_prog(xd, wd, od, eps)
        return ttnn.generic_op([x, w, out], mp)
