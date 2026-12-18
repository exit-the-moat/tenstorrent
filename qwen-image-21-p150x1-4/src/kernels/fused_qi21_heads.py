# SPDX-License-Identifier: Apache-2.0
"""1-program 110-core fused Qwen-Image 2.1 QKV-split + QK-RMSNorm + Interleaved RoPE + bf8/bf16 pack."""
from __future__ import annotations

import os
import torch
import ttnn

NH = 32
HD = 128
WT = 4
_KDIR = os.path.dirname(os.path.abspath(__file__))
_READER = os.path.join(_KDIR, "reader_qi21_heads.cpp")
_WRITER = os.path.join(_KDIR, "writer_qi21_heads.cpp")
_COMPUTE = os.path.join(_KDIR, "compute_qi21_heads.cpp")

_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.float32: 4096,
    ttnn.bfloat8_b: 1088,
}


class FusedQi21Heads:
    """Reusable 1-program 110-core fused QKV split + QK RMSNorm + RoPE + bf8 pack (SPMD on 1/2/4 cards)."""

    def __init__(self, device, trans_mat, eps=1e-6, fidelity=ttnn.MathFidelity.HiFi4):
        self.dev = device
        self.grid = device.compute_with_storage_grid_size()
        self.trans_mat = trans_mat
        self.fidelity = fidelity
        scal = torch.full((32, 32), 1.0 / HD, dtype=torch.bfloat16)
        epst = torch.full((32, 32), float(eps), dtype=torch.float32)
        _mm = ttnn.ReplicateTensorToMesh(device) if getattr(device, 'get_num_devices', lambda: 1)() > 1 else None
        self.scal = ttnn.from_torch(scal, mesh_mapper=_mm, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        self.eps = ttnn.from_torch(epst, mesh_mapper=_mm, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    def deallocate(self):
        ttnn.deallocate(self.scal)
        ttnn.deallocate(self.eps)

    def __call__(self, qkv, qn, kn, cos, sin, out_dtype=ttnn.bfloat8_b, pack_kv: bool = False):
        S = qkv.shape[-2]
        Sp = qkv.padded_shape[-2]
        Ht = Sp // 32
        dev = self.dev
        gx, gy = self.grid.x, self.grid.y
        ncores = gx * gy

        # Adaptive H_GRP for NH=32: maximize cos/sin reuse while saturating all 110 cores
        if Ht >= 440:
            h_grp = 32
        elif Ht >= 220:
            h_grp = 16
        elif Ht >= 64:
            h_grp = 8
        else:
            h_grp = 4
        n_grps = NH // h_grp
        total_units = Ht * n_grps

        out_shape = ttnn.Shape([1, NH, S, HD])
        q_out = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        if pack_kv:
            kv_shape = ttnn.Shape([1, 2 * NH, S, HD])
            kv_out = ttnn.allocate_tensor_on_device(kv_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        else:
            k_out = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            v_out = ttnn.allocate_tensor_on_device(out_shape, out_dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

        def mk_cb(idx, dtype, ntiles):
            ps = _TILE_BYTES[dtype]
            return ttnn.CBDescriptor(
                total_size=ntiles * ps,
                core_ranges=all_cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)],
            )

        cbs = [
            mk_cb(0, qkv.dtype, 16),       # cb_x
            mk_cb(1, ttnn.bfloat16, 4),    # cb_qn
            mk_cb(2, ttnn.bfloat16, 4),    # cb_kn
            mk_cb(3, ttnn.bfloat16, 8),    # cb_cos
            mk_cb(4, ttnn.bfloat16, 8),    # cb_sin
            mk_cb(5, ttnn.bfloat16, 1),    # cb_tmat
            mk_cb(6, ttnn.bfloat16, 1),    # cb_scal
            mk_cb(7, ttnn.float32, 1),     # cb_eps
            mk_cb(16, out_dtype, 16),      # cb_out
            mk_cb(24, ttnn.float32, 4),    # cb_x2
            mk_cb(25, ttnn.float32, 1),    # cb_mean
            mk_cb(26, ttnn.float32, 1),    # cb_inv
            mk_cb(27, ttnn.bfloat16, 4),   # cb_tmp
            mk_cb(28, ttnn.bfloat16, 4),   # cb_norm
            mk_cb(29, ttnn.bfloat16, 4),   # cb_rot
            mk_cb(30, ttnn.bfloat16, 4),   # cb_c
            mk_cb(31, ttnn.bfloat16, 4),   # cb_s
        ]

        reader_ct = [h_grp, n_grps]
        for t in (qkv, qn, kn, cos, sin, self.trans_mat, self.scal, self.eps):
            reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        writer_ct = [h_grp, n_grps, 1 if pack_kv else 0]
        w_tensors = (q_out, kv_out) if pack_kv else (q_out, k_out, v_out)
        for t in w_tensors:
            writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        compute_ct = [h_grp]

        addrs_r = [
            qkv.buffer_address(), qn.buffer_address(), kn.buffer_address(),
            cos.buffer_address(), sin.buffer_address(), self.trans_mat.buffer_address(),
            self.scal.buffer_address(), self.eps.buffer_address(),
        ]
        if pack_kv:
            addrs_w = [q_out.buffer_address(), kv_out.buffer_address(), kv_out.buffer_address()]
        else:
            addrs_w = [q_out.buffer_address(), k_out.buffer_address(), v_out.buffer_address()]

        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        base = total_units // ncores
        rem = total_units % ncores
        cur, cidx = 0, 0
        for cx in range(gx):
            for cy in range(gy):
                cnt = base + (1 if cidx < rem else 0)
                u0, u1 = cur, cur + cnt
                cur = u1
                cidx += 1
                r_rt[cx][cy] = addrs_r + [Ht, u0, u1]
                w_rt[cx][cy] = addrs_w + [Ht, u0, u1]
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
        ccfg.math_fidelity = self.fidelity
        ccfg.fp32_dest_acc_en = True
        ccfg.math_approx_mode = False
        c_kd = ttnn.KernelDescriptor(
            kernel_source=_COMPUTE, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=all_cores, compile_time_args=compute_ct, runtime_args=c_rt,
            config=ccfg,
        )
        prog = ttnn.ProgramDescriptor(kernels=[r_kd, w_kd, c_kd], semaphores=[], cbs=cbs)
        io = [qkv, qn, kn, cos, sin, self.trans_mat, self.scal, self.eps] + list(w_tensors)
        ttnn.generic_op(io, prog)
        return (q_out, kv_out) if pack_kv else (q_out, k_out, v_out)
