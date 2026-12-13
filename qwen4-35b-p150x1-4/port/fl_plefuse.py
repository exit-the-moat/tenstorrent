"""Q4_PLE_FUSE (default off): fused PLE projection ([ple_kp | ple_vp] as ONE 16-core DramLin) + single-program 68-core
DevPLEFinish (replacing 37 ttnn ops + 9 shift copies + trailing ple_buf copy).

2 programs total (~60 us vs ~316 us in 40 ops -> -0.255 ms/token):
  1. pkv_dl: DramLin([ple_kp | ple_vp] [2048, 10240] bf8, ncore=16) -> WIDTH_SHARDED L1 pkv [1, 1, 10240]
  2. ple_finish (64 workers + 4 stream reducers): reads WIDTH_SHARDED pkv + ple_h_in -> writes ple_buf & shifts cb_all in place.
"""
import math
import os
import struct
import torch
import ttnn

from flash_card import H, HC, EPS, ckc
from fl_dram import DramLin

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_ple")

_W64 = [ttnn.CoreCoord(i % 8, i // 8) for i in range(64)]
_R4  = [ttnn.CoreCoord(8, s) for s in range(4)]
_WCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
_RCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3))])
_ALLCRS = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
                             ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3))])


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def build_w_kv(model):
    """Concat [ple_kp | ple_vp] ([2048, 10240] bf8 DRAM) -> single 1-matmul weight (call before trace capture)."""
    return ttnn.concat([model.ple_kp, model.ple_vp], dim=-1)


def build_pkv_dl(model):
    """Concat [ple_kp | ple_vp] ([2048, 10240] bf8) -> ONE 16-core DramLin (call before trace capture)."""
    w_kv = ttnn.concat([model.ple_kp, model.ple_vp], dim=-1)
    dl = DramLin(w_kv, H, (HC + 1) * H, ckc(), ncore=16)
    ttnn.deallocate(w_kv)
    grid = model.mc.mesh.compute_with_storage_grid_size()
    crs16 = ttnn.num_cores_to_corerangeset(16, grid, True)
    dl.omc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs16, (32, (HC + 1) * H // 16), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return dl


class FusedPLEFinish:
    """Single-program 68-core replacement for DevPLEFinish.finish_tile + 9 shift copies."""

    def __init__(self, mc, ple):
        self.mc, self.mesh = mc, mc.mesh
        # Pack static weights [gk, gq, gc, w0, w1, w2, w3] -> [1, 28, 1, H] bf16 TILE DRAM
        gk = (1.0 + ple.nk.float()).reshape(1, HC, 1, H)
        gq = (1.0 + ple.nq.float()).reshape(1, HC, 1, H)
        gc = (1.0 + ple.nc.float()).reshape(1, HC, 1, H)
        ws = [ple.conv[:, k].float().reshape(1, HC, 1, H) for k in range(4)]
        w_all = torch.cat([gk, gq, gc] + ws, dim=1).to(torch.bfloat16).contiguous()
        rep = ttnn.ReplicateTensorToMesh(mc.mesh)
        self.w_all = ttnn.from_torch(w_all, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self.cb_all = ttnn.from_torch(torch.zeros(1, 9 * HC, 1, H, dtype=torch.bfloat16),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      device=mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self._pw = [mc.mesh.worker_core_from_logical_core(c) for c in _W64]
        self._pr = [mc.mesh.worker_core_from_logical_core(c) for c in _R4]

    def load_cbuf(self, cbuf):
        """cbuf: host torch [9, HC*H]. Outside the trace only."""
        t = cbuf.reshape(1, 9 * HC, 1, H).to(torch.bfloat16).contiguous()
        src = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        ttnn.copy_host_to_device_tensor(src, self.cb_all)

    def read_cbuf(self):
        return ttnn.to_torch(ttnn.get_device_tensors(self.cb_all)[0]).float().reshape(9, HC * H)

    def run(self, pkv, hr, out_buf):
        """pkv [1,1,10240] (L1 sharded or interleaved), hr [1,4,1,2048] DRAM -> writes out_buf [1,4,1,2048] & shifts cb_all."""
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        acc5 = acc(pkv, hr, self.w_all, self.cb_all, out_buf)
        crta = [pkv.buffer_address(), hr.buffer_address(), self.w_all.buffer_address(),
                self.cb_all.buffer_address(), out_buf.buffer_address()]

        rt_w = ttnn.RuntimeArgs()
        for m, c in enumerate(_W64):
            rp = self._pr[m >> 4]
            rt_w[c.x][c.y] = [m, rp.x, rp.y]

        rt_r = ttnn.RuntimeArgs()
        for s, c in enumerate(_R4):
            coords = []
            for k in range(16):
                wp = self._pw[s * 16 + k]
                coords.extend([wp.x, wp.y])
            rt_r[c.x][c.y] = coords

        kd = lambda src, ct, rt, cfg, crs, cr=None: ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt,
            common_runtime_args=(cr if cr is not None else []), config=cfg)

        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc_r.unpack_to_dest_mode = utd

        kernels = [
            kd("ple_worker_dm.cpp", [0] + acc5, rt_w, ttnn.ReaderConfigDescriptor(), _WCRS, crta),
            kd("ple_worker_dm.cpp", [1] + acc5, rt_w, ttnn.WriterConfigDescriptor(), _WCRS, crta),
            kd("ple_worker_compute.cpp", [], ttnn.RuntimeArgs(), cc_w, _WCRS),
            kd("ple_red_dm.cpp", [0, _bits(1.0 / H), _bits(1.0 / math.sqrt(H))], rt_r, ttnn.ReaderConfigDescriptor(), _RCRS),
            kd("ple_red_dm.cpp", [1, _bits(1.0 / H), _bits(1.0 / math.sqrt(H))], ttnn.RuntimeArgs(), ttnn.WriterConfigDescriptor(), _RCRS),
            kd("ple_red_compute.cpp", [_bits(EPS)], ttnn.RuntimeArgs(), cc_r, _RCRS),
        ]

        cb = lambda i, n, fmt, page, crs: ttnn.CBDescriptor(
            total_size=page * n, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        bf, f32 = ttnn.bfloat16, ttnn.float32
        # Shared-address CBs 20 & 21 declared FIRST on _ALLCRS so L1 offsets match on all 68 cores!
        cbs = [
            cb(20, 1, f32, 4096, _ALLCRS),
            cb(21, 1, f32, 4096, _ALLCRS),
            # Worker CBs
            cb(0, 4, bf, 2048, _WCRS), cb(1, 4, bf, 2048, _WCRS), cb(2, 4, bf, 2048, _WCRS),
            cb(3, 4, bf, 2048, _WCRS), cb(4, 4, bf, 2048, _WCRS), cb(5, 4, bf, 2048, _WCRS),
            cb(6, 4, bf, 2048, _WCRS), cb(7, 4, bf, 2048, _WCRS), cb(8, 4, bf, 2048, _WCRS),
            cb(9, 4, bf, 2048, _WCRS), cb(10, 4, bf, 2048, _WCRS), cb(11, 4, bf, 2048, _WCRS),
            cb(12, 4, bf, 2048, _WCRS), cb(13, 1, bf, 2048, _WCRS), cb(14, 3, f32, 4096, _WCRS),
            cb(15, 2, bf, 2048, _WCRS), cb(16, 1, f32, 4096, _WCRS), cb(17, 2, bf, 2048, _WCRS),
            cb(18, 4, bf, 2048, _WCRS), cb(19, 4, bf, 2048, _WCRS), cb(22, 32, bf, 2048, _WCRS),
            cb(23, 4, bf, 2048, _WCRS), cb(24, 4, bf, 2048, _WCRS),
            # Reducer CBs
            cb(0, 3, f32, 4096, _RCRS), cb(1, 1, bf, 2048, _RCRS), cb(2, 1, f32, 4096, _RCRS),
            cb(3, 1, bf, 2048, _RCRS), cb(4, 1, f32, 4096, _RCRS), cb(5, 1, f32, 4096, _RCRS),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_ALLCRS, initial_value=0) for i in range(4)]
        ttnn.generic_op([pkv, hr, self.w_all, self.cb_all, out_buf],
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out_buf
