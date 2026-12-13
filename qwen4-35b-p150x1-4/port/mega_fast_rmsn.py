"""1-Op 64-Core Custom RMSNorm (FastRMSNorm64) for [1, 1, M<=8, 2048] (L1 interleaved -> L1 interleaved).

Eliminates the ~12 us sharding/resharding overhead of ttnn.rms_norm on [1, 1, 8, 2048],
targeting ~3-4 us vs 22.56 us 1-core ttnn.rms_norm (-228 us/step across 12 drafter calls on DFlash2).
Supports both single device (ND=1) and MeshDevice (ND=4).
"""
import os
import ttnn

KDIR_MEGA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_mega")


class FastRMSNorm64:
    """64-core (8x8) L1-interleaved RMSNorm for H=2048, M<=8."""

    def __init__(self, dev):
        self.dev = dev
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self.cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(64)]
        p0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        p7 = dev.worker_core_from_logical_core(ttnn.CoreCoord(7, 7))
        self.c0 = (p0.x, p0.y)
        self.mc_box = (min(p0.x, p7.x), min(p0.y, p7.y), max(p0.x, p7.x), max(p0.y, p7.y))

    def __call__(self, x_l1, w_t, out_l1=None, m_rows: int = 8):
        if out_l1 is None:
            out_l1 = ttnn.allocate_tensor_on_device(
                x_l1.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG
            )
        w_dram = 1 if w_t.memory_config().buffer_type == ttnn.BufferType.DRAM else 0
        nd = self.dev.get_num_devices() if hasattr(self.dev, "get_num_devices") else 1

        rt_dm = ttnn.RuntimeArgs()
        for m, c in enumerate(self.cores):
            rt_dm[c.x][c.y] = [m]

        cbs = [
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(2)]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

        def _mk_prog(x_a, w_a, o_a):
            crta = [x_a, w_a, o_a, self.c0[0], self.c0[1], self.mc_box[0], self.mc_box[1], self.mc_box[2], self.mc_box[3]]
            kernels = [
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "fast_rmsn_dm.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[0, m_rows, w_dram], runtime_args=rt_dm, common_runtime_args=crta, config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "fast_rmsn_dm.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[1, m_rows, w_dram], runtime_args=rt_dm, common_runtime_args=crta, config=ttnn.WriterConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "fast_rmsn_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[m_rows], config=ccfg),
            ]
            return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

        if nd == 1:
            ttnn.generic_op([x_l1, w_t, out_l1], _mk_prog(x_l1.buffer_address(), w_t.buffer_address(), out_l1.buffer_address()))
        else:
            x_dts, w_dts, o_dts = ttnn.get_device_tensors(x_l1), ttnn.get_device_tensors(w_t), ttnn.get_device_tensors(out_l1)
            mpd = ttnn.MeshProgramDescriptor()
            ms = self.dev.shape
            for d in range(nd):
                coord = ttnn.MeshCoordinate(d // ms[1], d % ms[1])
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = _mk_prog(
                    x_dts[d].buffer_address(), w_dts[d].buffer_address(), o_dts[d].buffer_address()
                )
            ttnn.generic_op([x_l1, w_t, out_l1], mpd)
        return out_l1
