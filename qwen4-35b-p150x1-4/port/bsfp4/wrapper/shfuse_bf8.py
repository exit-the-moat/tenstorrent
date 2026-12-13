# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# bsfp4/wrapper/shfuse_bf8.py: 1-Program 68-Core (64 spread10 + 4 sg) Fused BF8 TPShared.
# Replaces TPShared.__call__'s 8 unfused TTNN ops (~50 us/L) with ONE Dual-NOC program (~10-15 us/L).
# Supports M=1 (decode), M=8 (DFlash2), AND M=32 (B=4 batched DFlash2) across ND=1, 2, 4!
# Opt-in via Q4_SH_FUSE_BF8=1 (default OFF).

import os
import torch
import ttnn

_KDIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels"))
H, I_FULL = 2048, 512
_RUNNERS = {}


def sh_fuse_bf8_enabled() -> bool:
    return os.environ.get("Q4_SH_FUSE_BF8", "0") == "1"


def pack_shfuse_p1(gp_shard: torch.Tensor, up_shard: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    """Pack [I_loc, 2048] gate + [I_loc, 2048] up + [1, 2048] sg -> [1, 1, (2*IT+1)*32, 64*32] tile-col-major."""
    i_loc = gp_shard.shape[0]
    it = i_loc // 32
    sg_bcast = sg.T.repeat(1, 32)  # [2048, 32]: every column equals sg -> zero col-bcast in kernel!
    w_full = torch.cat([gp_shard.T, up_shard.T, sg_bcast], dim=1)  # [2048, (2*it+1)*32]
    return (
        w_full.reshape(64, 32, 2 * it + 1, 32)
        .permute(2, 1, 0, 3)
        .contiguous()
        .reshape(1, 1, (2 * it + 1) * 32, 64 * 32)
    )


def pack_shfuse_p2(dn_shard: torch.Tensor) -> torch.Tensor:
    """Pack [2048, I_loc] down_proj -> [1, 1, 64*32, IT*32] tile-col-major."""
    i_loc = dn_shard.shape[1]
    it = i_loc // 32
    return (
        dn_shard.T.reshape(it, 32, 64, 32)
        .permute(2, 1, 0, 3)
        .contiguous()
        .reshape(1, 1, 64 * 32, it * 32)
    )


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


class SharedFusedBF8:
    """1-Program 68-Core Fused BF8 TPShared (SwiGLU + sigmoid gate) for M=1..32, ND=1/2/4."""

    def __init__(self, dev, nd: int = 1, fid: str = None, fp32_acc: bool = True):
        self.dev = dev
        self.nd = int(nd)
        assert self.nd in (1, 2, 4), f"Unsupported nd={nd}"
        self.it = (I_FULL // self.nd) // 32       # 16, 8, 4
        self.ks = 2 * self.nd                     # 2, 4, 8
        self.k_per = 64 // self.ks                # 32, 16, 8
        self.n_kred_cb = 2 * self.ks - 1          # 3, 7, 15
        self.fid = str(fid if fid is not None else os.environ.get("Q4_SH_FUSE_FID", "HiFi4"))
        self.fp32_acc = bool(fp32_acc)

        g = dev.compute_with_storage_grid_size()
        assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 Blackhole grid, got {g.x}x{g.y}"

        def phys(x, y):
            c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            return c.x, c.y

        # 64 spread10 cores (3 physically contiguous rectangles) + 4 sg cores (3, 0..3)
        self.crs = ttnn.CoreRangeSet({
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 9)),    # 30 West
            ttnn.CoreRange(ttnn.CoreCoord(7, 0), ttnn.CoreCoord(9, 9)),    # 30 East A
            ttnn.CoreRange(ttnn.CoreCoord(10, 0), ttnn.CoreCoord(10, 3)),  # 4 East B
            ttnn.CoreRange(ttnn.CoreCoord(3, 0), ttnn.CoreCoord(3, 3)),    # 4 sg
        })

        # Verify physical contiguity of the 3 NOC_0 multicast rectangles
        w_x0, w_y0 = phys(0, 0)
        w_x1, w_y1 = phys(2, 9)
        ea_x0, ea_y0 = phys(7, 0)
        ea_x1, ea_y1 = phys(9, 9)
        eb_x0, eb_y0 = phys(10, 0)
        eb_x1, eb_y1 = phys(10, 3)
        assert w_x1 - w_x0 == 2 and w_y1 - w_y0 == 9
        assert ea_x1 - ea_x0 == 2 and ea_y1 - ea_y0 == 9
        assert eb_x1 - eb_x0 == 0 and eb_y1 - eb_y0 == 3

        # Build spread10 logical coord list (cid = 0..63, cid=0 is (0,0)!)
        sp_cores = []
        for y in range(10):
            cols = [0, 1, 2, 7, 8, 9, 10] if y < 4 else [0, 1, 2, 7, 8, 9]
            for x in cols:
                sp_cores.append((x, y))
        assert len(sp_cores) == 64 and sp_cores[0] == (0, 0)

        sg_cores = [(3, s) for s in range(4)]
        c0_x, c0_y = phys(0, 0)
        s0_x, s0_y = phys(3, 0)
        self._geom_crta = [
            c0_x, c0_y, s0_x, s0_y,
            w_x0, w_y0, w_x1, w_y1,
            ea_x0, ea_y0, ea_x1, ea_y1,
            eb_x0, eb_y0, eb_x1, eb_y1,
        ]

        # Build per-core RTAs for DM and Compute
        rt_dm = ttnn.RuntimeArgs()
        rt_cp = ttnn.RuntimeArgs()
        for cid, (x, y) in enumerate(sp_cores):
            col = cid // self.ks
            kh = cid % self.ks
            k_start = kh * self.k_per
            is_red = 1 if (col < self.it and kh == 0) else 0
            i_pair = col if col < self.it else (col - self.it)
            red_cid = i_pair * self.ks
            rx, ry = phys(*sp_cores[red_cid])
            if col < self.it:
                kred_slot = (kh - 1) if kh > 0 else 0
            else:
                kred_slot = (self.ks - 1) + kh
            rt_dm[x][y] = [0, cid, col, k_start, self.k_per, is_red, rx, ry, kred_slot, cid]
            rt_cp[x][y] = [0, self.k_per, is_red]

        for s, (x, y) in enumerate(sg_cores):
            is_red = 1 if s == 0 else 0
            kred_slot = (s - 1) if s > 0 else 0
            rt_dm[x][y] = [1, s, 2 * self.it, s * 16, 16, is_red, s0_x, s0_y, kred_slot, 0]
            rt_cp[x][y] = [1, 16, is_red]

        self._rt_dm = rt_dm
        self._rt_cp = rt_cp
        self._dm_src = os.path.join(_KDIR, "shfuse_bf8_dm.cpp")
        self._cp_src = os.path.join(_KDIR, "shfuse_bf8_compute.cpp")
        self._sems = [
            ttnn.SemaphoreDescriptor(id=sid, core_ranges=self.crs, initial_value=0)
            for sid in range(5)
        ]

        def cb(idx, n, dt, ps):
            return ttnn.CBDescriptor(
                total_size=n * ps,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        self._cbs = [
            cb(0,  8,              ttnn.bfloat16, 2048),  # cb_x (double-buffered 4-tile bursts)
            cb(1,  8,              ttnn.bfloat8_b, 1088), # cb_w1 (double-buffered 4-tile bursts)
            cb(2,  1,              ttnn.bfloat16, 2048),  # cb_p1
            cb(3,  self.n_kred_cb, ttnn.bfloat16, 2048),  # cb_kred
            cb(4,  1,              ttnn.bfloat16, 2048),  # cb_a_out
            cb(5,  self.it + 1,    ttnn.bfloat16, 2048),  # cb_act_all
            cb(6,  self.it,        ttnn.bfloat8_b, 1088), # cb_w2
            cb(16, 1,              ttnn.bfloat16, 2048),  # cb_out
            cb(17, 1,              ttnn.uint32,   64),    # cb_val
        ]

    def __call__(self, x, w_p1, w_p2, out=None, memory_config=None):
        m_rows = int(x.shape[-2])
        assert 1 <= m_rows <= 32, f"SharedFusedBF8 supports M=1..32, got {m_rows}"
        if out is None:
            mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_rows, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc
            )

        io = [x, w_p1, w_p2, out]
        acc_ctas = _acc(*io)
        base_cta = [self.it, self.ks, self.k_per, self.n_kred_cb]
        crta = [x.buffer_address(), w_p1.buffer_address(), w_p2.buffer_address(), out.buffer_address()] + self._geom_crta

        k0 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[0] + base_cta + acc_ctas,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=self._dm_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[1] + base_cta + acc_ctas,
            runtime_args=self._rt_dm,
            common_runtime_args=crta,
            config=ttnn.WriterConfigDescriptor(),
        )
        fl = self.fid.lower()
        if fl == "lofi":
            mf, defs = ttnn.MathFidelity.LoFi, [("SHFUSE_BF8_LOFI", "1")]
        elif fl == "hifi2":
            mf, defs = ttnn.MathFidelity.HiFi2, [("SHFUSE_BF8_HIFI2", "1")]
        else:
            mf, defs = ttnn.MathFidelity.HiFi4, []
        kc = ttnn.KernelDescriptor(
            kernel_source=self._cp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[self.it, self.ks, self.n_kred_cb],
            runtime_args=self._rt_cp,
            defines=defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=mf,
                fp32_dest_acc_en=self.fp32_acc,
                math_approx_mode=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=self._sems, cbs=self._cbs)
        ttnn.generic_op(io, prog)
        return out


def get_shfuse_runner(dev, nd: int, fid: str = None, fp32_acc: bool = True) -> SharedFusedBF8:
    fid_s = str(fid if fid is not None else os.environ.get("Q4_SH_FUSE_FID", "HiFi4"))
    key = (id(dev), int(nd), fid_s, bool(fp32_acc))
    r = _RUNNERS.get(key)
    if r is None:
        r = SharedFusedBF8(dev, nd=nd, fid=fid_s, fp32_acc=fp32_acc)
        _RUNNERS[key] = r
    return r
