# SPDX-License-Identifier: Apache-2.0
"""1-program 110-core fused Qwen-Image 2.1 (optional addcmul) + FP32 LayerNorm + Scale + bf8/bf16 pack."""
from __future__ import annotations

import os
import torch
import ttnn

HID = 4096
WT = HID // 32  # 128
_KDIR = os.path.dirname(os.path.abspath(__file__))
_READER = os.path.join(_KDIR, "reader_qi21_ln_mod.cpp")
_WRITER = os.path.join(_KDIR, "writer_qi21_ln_mod.cpp")
_COMPUTE = os.path.join(_KDIR, "compute_qi21_ln_mod.cpp")

_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
    ttnn.bfloat8_b: 1088,
}


class FusedQi21LnMod:
    """Reusable 1-program 110-core fused (addcmul +) LayerNorm + Scale + bf8 pack (SPMD on 1/2/4 cards)."""

    def __init__(self, device, eps=1e-6, chunk: int = 4, bchunk: int = 8, io_chunk: int = 8):
        self.dev = device
        self.grid = device.compute_with_storage_grid_size()
        assert chunk == 4 and bchunk % chunk == 0 and WT % bchunk == 0 and WT % io_chunk == 0
        self.chunk = chunk
        self.bchunk = bchunk
        self.io_chunk = io_chunk
        scal = torch.full((32, 32), 1.0 / HID, dtype=torch.float32)
        epst = torch.full((32, 32), float(eps), dtype=torch.float32)
        _mm = ttnn.ReplicateTensorToMesh(device) if getattr(device, 'get_num_devices', lambda: 1)() > 1 else None
        self.scal = ttnn.from_torch(scal, mesh_mapper=_mm, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        self.eps = ttnn.from_torch(epst, mesh_mapper=_mm, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    def deallocate(self):
        ttnn.deallocate(self.scal)
        ttnn.deallocate(self.eps)

    def ln_mod(self, x, s, out_dtype=ttnn.bfloat8_b):
        """h = LayerNorm(x) * s -> out_dtype (bf8 or bf16)."""
        return self._run(x, s, y=None, g=None, out_dtype=out_dtype)[0]

    def addcmul_ln_mod(self, x, y, g, s, out_dtype=ttnn.bfloat8_b):
        """x2 = x + y * g (bf16); h = LayerNorm(x2) * s (out_dtype). y may be bf16 or bf8. Returns (h, x2)."""
        return self._run(x, s, y=y, g=g, out_dtype=out_dtype)

    def _run(self, x, s, y=None, g=None, out_dtype=ttnn.bfloat8_b):
        do_addcmul = 1 if y is not None else 0
        S = x.shape[-2]
        Sp = x.padded_shape[-2]
        Ht = Sp // 32
        dev = self.dev
        gx, gy = self.grid.x, self.grid.y
        ncores = gx * gy

        out_shape = ttnn.Shape([1, 1, S, HID])
        h_out = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        if do_addcmul:
            res_out = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        else:
            res_out = h_out
            y = x
            g = s

        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

        def mk_cb(idx, dtype, ntiles):
            ps = _TILE_BYTES[dtype]
            return ttnn.CBDescriptor(
                total_size=ntiles * ps,
                core_ranges=all_cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)],
            )

        io_buf = max(2 * self.io_chunk, self.bchunk + self.io_chunk if self.bchunk > self.io_chunk else 2 * self.bchunk)
        out_buf = max(2 * self.io_chunk, self.bchunk)
        cbs = [
            mk_cb(0, ttnn.bfloat16, io_buf if do_addcmul else WT),
            mk_cb(1, ttnn.bfloat16, WT),
            mk_cb(2, ttnn.float32, 1),
            mk_cb(3, ttnn.float32, 1),
            mk_cb(16, out_dtype, out_buf),
            mk_cb(25, ttnn.bfloat16, WT),
            mk_cb(26, ttnn.float32, 32),
            mk_cb(27, ttnn.float32, 1),
            mk_cb(28, ttnn.float32, 1),
            mk_cb(29, ttnn.float32, 1),
            mk_cb(30, ttnn.bfloat16, self.bchunk),
        ]
        if do_addcmul:
            cbs.extend([
                mk_cb(4, y.dtype, io_buf),
                mk_cb(5, ttnn.bfloat16, WT),
                mk_cb(18, ttnn.bfloat16, out_buf),
                mk_cb(24, ttnn.bfloat16, WT),
            ])

        reader_ct = [WT, do_addcmul, self.io_chunk]
        for t in (x, s, self.scal, self.eps, y, g):
            reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        writer_ct = [WT, do_addcmul, self.io_chunk]
        for t in (h_out, res_out):
            writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        compute_ct = [WT, do_addcmul, self.chunk, self.bchunk]

        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = Ht // ncores
        rem = Ht % ncores
        cur, cidx = 0, 0
        addrs_r = [t.buffer_address() for t in (x, s, self.scal, self.eps, y, g)]
        addrs_w = [h_out.buffer_address(), res_out.buffer_address()]
        for cx in range(gx):
            for cy in range(gy):
                cnt = base + (1 if cidx < rem else 0)
                r0, r1 = cur, cur + cnt
                cur = r1
                cidx += 1
                r_rt[cx][cy] = addrs_r + [r0, r1]
                w_rt[cx][cy] = addrs_w + [r0, r1]
                c_rt[cx][cy] = [cnt]

        r_kd = ttnn.KernelDescriptor(
            kernel_source=_READER, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=reader_ct, runtime_args=r_rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        w_kd = ttnn.KernelDescriptor(
            kernel_source=_WRITER, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=writer_ct, runtime_args=w_rt,
            config=ttnn.WriterConfigDescriptor(),
        )
        ccfg = ttnn.ComputeConfigDescriptor()
        ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
        ccfg.fp32_dest_acc_en = True
        ccfg.dst_full_sync_en = (self.chunk == 8)
        ccfg.math_approx_mode = False
        c_kd = ttnn.KernelDescriptor(
            kernel_source=_COMPUTE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=compute_ct, runtime_args=c_rt,
            config=ccfg,
        )
        prog = ttnn.ProgramDescriptor(kernels=[r_kd, w_kd, c_kd], semaphores=[], cbs=cbs)
        io = [x, s, self.scal, self.eps, h_out]
        if do_addcmul:
            io.extend([y, g, res_out])
        ttnn.generic_op(io, prog)
        return (h_out, res_out) if do_addcmul else (h_out, None)
