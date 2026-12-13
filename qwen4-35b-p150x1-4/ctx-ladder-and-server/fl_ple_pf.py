# PFL_PLE_FAST: 110-core fused PLE prefill (fast RM H2D + device tilize + 2D-mcast kp/vp +
# ple_gate_pf + ple_conv_pf with L1 NOC DMA shifts & cached RuntimeArgs).
import math
import os
import q4_presets as _q4p; _q4p.apply_defaults()
import struct
from pathlib import Path
import torch
import ttnn

from flash_card import EPS, H, HC, ckc
import mmcfg

_KDIR = Path(__file__).resolve().parent / "kernels_ple_pf"
_TB = 2048
_TF = 4096
_GRID_CACHE = {}
_CK_CACHE = {}
_GATE_PLAN = {}
_CONV_PLAN = {}
_U8_PLAN = {}


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _grid_cores(dev):
    k = id(dev)
    if k not in _GRID_CACHE:
        g = dev.compute_with_storage_grid_size()
        gx, gy = g.x, g.y
        cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        cores = [ttnn.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
        _GRID_CACHE[k] = (cr, cores)
    return _GRID_CACHE[k]


def _split_work(total, ncores):
    base, rem = divmod(total, ncores)
    out = []
    cur = 0
    for i in range(ncores):
        n = base + (1 if i < rem else 0)
        out.append((cur, cur + n))
        cur += n
    return out


def _ple_ck(dev):
    fid_name = os.environ.get("PFL_PLE_FID", os.environ.get("PFL_MM2D_FID", "HiFi2"))
    key = (id(dev), fid_name)
    if key not in _CK_CACHE:
        fid = getattr(ttnn.MathFidelity, fid_name)
        _CK_CACHE[key] = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )
    return _CK_CACHE[key]


class DevPLEFast:
    """Drop-in fast replacement for flash_tp_ple.DevPLE (opt-in PFL_PLE_FAST=1)."""

    def __init__(self, model):
        self.m = model
        self.mc = mc = model.mc
        ple = model.ples[0]
        wkq = torch.empty(1, HC, 32, H, dtype=torch.bfloat16)
        wc = torch.empty(1, HC, 32, H, dtype=torch.bfloat16)
        cw = torch.empty(HC, 4, 32, H, dtype=torch.bfloat16)
        for j in range(HC):
            s0, s1 = j * H, (j + 1) * H
            wk_j = 1.0 + ple.nk[s0:s1].float()
            wq_j = 1.0 + ple.nq[s0:s1].float()
            wc_j = 1.0 + ple.nc[s0:s1].float()
            wkq[0, j] = (wk_j * wq_j).to(torch.bfloat16).unsqueeze(0).expand(32, H)
            wc[0, j] = wc_j.to(torch.bfloat16).unsqueeze(0).expand(32, H)
            for k in range(4):
                cw[j, k] = ple.conv[s0:s1, k].to(torch.bfloat16).unsqueeze(0).expand(32, H)
        self.wkq = mc.rep(wkq, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.wc = mc.rep(wc, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.cw = mc.rep(cw, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.ones = mc.rep(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        lut_bf = (torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float() * ple.scale).to(torch.bfloat16)
        self.lut_dev = mc.rep(lut_bf.reshape(1, 1, 1, 256).contiguous(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self._pend_cb = None
        self._sp_m0 = None
        self._sp_m1 = None
        if mc.mesh.get_num_devices() == 2:
            m0 = torch.zeros(2, HC, 9, H, dtype=torch.bfloat16); m0[0] = 1.0
            m1 = torch.zeros(2, HC, 9, H, dtype=torch.bfloat16); m1[1] = 1.0
            self._sp_m0 = ttnn.from_torch(m0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh,
                                          mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
            self._sp_m1 = ttnn.from_torch(m1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh,
                                          mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))

    def _run_gate(self, h, kr, vr, C):
        dev = h.device()
        MT, NT = C // 32, H // 32
        cr, cores = _grid_cores(dev)
        ranges = _split_work(HC * MT, len(cores))

        gvn = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HC, C, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        gate = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HC, C, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )

        h_a, kr_a, vr_a = h.buffer_address(), kr.buffer_address(), vr.buffer_address()
        wkq_a, wc_a, one_a = self.wkq.buffer_address(), self.wc.buffer_address(), self.ones.buffer_address()
        gvn_a, gate_a = gvn.buffer_address(), gate.buffer_address()

        rt_r = [[c, [h_a, kr_a, vr_a, wkq_a, wc_a, one_a, s, e]] for c, (s, e) in zip(cores, ranges)]
        rt_c = [[c, [s, e]] for c, (s, e) in zip(cores, ranges)]
        rt_w = [[c, [gvn_a, gate_a, s, e]] for c, (s, e) in zip(cores, ranges)]

        pk = (id(dev), C)
        cbs = _GATE_PLAN.get(pk)
        if cbs is None:
            cbs = [
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(1, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(NT * _TB, cr, [ttnn.CBFormatDescriptor(2, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(3, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(4, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(1 * _TB,  cr, [ttnn.CBFormatDescriptor(5, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(NT * _TB, cr, [ttnn.CBFormatDescriptor(6, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(NT * _TB, cr, [ttnn.CBFormatDescriptor(7, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(NT * _TB, cr, [ttnn.CBFormatDescriptor(8, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(NT * _TB, cr, [ttnn.CBFormatDescriptor(9, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(10, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TF,  cr, [ttnn.CBFormatDescriptor(11, ttnn.float32, _TF)]),
                ttnn.CBDescriptor(2 * _TB,  cr, [ttnn.CBFormatDescriptor(12, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(16 * _TB, cr, [ttnn.CBFormatDescriptor(16, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(2 * _TB,  cr, [ttnn.CBFormatDescriptor(17, ttnn.bfloat16, _TB)]),
            ]
            _GATE_PLAN[pk] = cbs
        ct_r = [
            MT, NT,
            *ttnn.TensorAccessorArgs(h).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(kr).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(vr).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(self.wkq).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(self.wc).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(self.ones).get_compile_time_args(),
        ]
        ct_c = [
            NT,
            _f32_bits(1.0 / H),
            _f32_bits(1.0 / math.sqrt(H)),
            _f32_bits(EPS),
            _f32_bits(1e30),
        ]
        ct_w = [
            MT, NT,
            *ttnn.TensorAccessorArgs(gvn).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(gate).get_compile_time_args(),
        ]
        kd_r = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "ple_gate_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_r, runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        kd_c = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "ple_gate_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_c, runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=str(_KDIR / "ple_gate_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_w, runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([h, kr, vr, self.wkq, self.wc, self.ones, gvn, gate], prog)
        return gvn, gate

    def _run_conv(self, h, gvn, vr, gate, cbt, C, valid):
        dev = h.device()
        MT, NT, RB = C // 32, H // 32, H * 2

        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HC, C, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        newcb = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, HC, 9, H]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )

        pk = (id(dev), C)
        plan = _CONV_PLAN.get(pk)
        if plan is None:
            cr, cores = _grid_cores(dev)
            ranges = _split_work(HC * NT, len(cores))
            rta = ttnn.RuntimeArgs()
            for c, (s, e) in zip(cores, ranges):
                rta[c.x][c.y] = [s, e]
            cbs = [
                ttnn.CBDescriptor(8 * _TB, cr, [ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TB, cr, [ttnn.CBFormatDescriptor(1, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TB, cr, [ttnn.CBFormatDescriptor(2, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TB, cr, [ttnn.CBFormatDescriptor(3, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TB, cr, [ttnn.CBFormatDescriptor(4, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(1 * _TB, cr, [ttnn.CBFormatDescriptor(5, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(4 * _TB, cr, [ttnn.CBFormatDescriptor(6, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(8 * _TB, cr, [ttnn.CBFormatDescriptor(16, ttnn.bfloat16, _TB)]),
            ]
            ct_r = [
                MT, NT, RB,
                *ttnn.TensorAccessorArgs(h).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(gvn).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(vr).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(gate).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(self.cw).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(cbt).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(newcb).get_compile_time_args(),
            ]
            ct_w = [MT, NT, *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
            kd_c = ttnn.KernelDescriptor(
                kernel_source=str(_KDIR / "ple_conv_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cr, compile_time_args=[MT], runtime_args=rta,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            plan = (cr, rta, cbs, ct_r, ct_w, kd_c,
                    ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor(),
                    str(_KDIR / "ple_conv_reader.cpp"), str(_KDIR / "ple_conv_writer.cpp"))
            _CONV_PLAN[pk] = plan

        cr, rta, cbs, ct_r, ct_w, kd_c, cfg_r, cfg_w, src_r, src_w = plan
        kd_r = ttnn.KernelDescriptor(
            kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_r, runtime_args=rta,
            common_runtime_args=[
                h.buffer_address(), gvn.buffer_address(), vr.buffer_address(), gate.buffer_address(),
                self.cw.buffer_address(), cbt.buffer_address(), newcb.buffer_address(), valid,
            ],
            config=cfg_r,
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_w, runtime_args=rta,
            common_runtime_args=[out.buffer_address()], config=cfg_w,
        )
        prog = ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([h, gvn, vr, gate, self.cw, cbt, newcb, out], prog)
        return out, newcb

    def _run_u8_tilize(self, raw_u8_bf16, C, valid):
        """110-core fused u8->bf16 LUT decode + hardware tilize_block -> [1, 1, C, H] bf16 TILE."""
        dev = raw_u8_bf16.device()
        MT, NT, HT_BLK = C // 32, H // 32, 16
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, C, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        pk = (id(dev), C, H)
        plan = _U8_PLAN.get(pk)
        if plan is None:
            cr, cores = _grid_cores(dev)
            ranges = _split_work(MT, len(cores))
            rta = ttnn.RuntimeArgs()
            for c, (s0, s1) in zip(cores, ranges):
                rta[c.x][c.y] = [s0, s1]
            cbs = [
                ttnn.CBDescriptor(2 * HT_BLK * _TB, cr, [ttnn.CBFormatDescriptor(0, ttnn.bfloat16, _TB)]),
                ttnn.CBDescriptor(512, cr, [ttnn.CBFormatDescriptor(1, ttnn.bfloat16, 512)]),
                ttnn.CBDescriptor(32 * H, cr, [ttnn.CBFormatDescriptor(2, ttnn.bfloat16, 32 * H)]),
                ttnn.CBDescriptor(2 * HT_BLK * _TB, cr, [ttnn.CBFormatDescriptor(16, ttnn.bfloat16, _TB)]),
            ]
            ct_r = [
                NT, HT_BLK,
                *ttnn.TensorAccessorArgs(raw_u8_bf16).get_compile_time_args(),
                *ttnn.TensorAccessorArgs(self.lut_dev).get_compile_time_args(),
            ]
            ct_w = [NT, HT_BLK, *ttnn.TensorAccessorArgs(out).get_compile_time_args()]
            kd_c = ttnn.KernelDescriptor(
                kernel_source=str(_KDIR / "ple_u8_tilize_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cr, compile_time_args=[NT, HT_BLK], runtime_args=rta,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            plan = (cr, rta, cbs, ct_r, ct_w, ttnn.ReaderConfigDescriptor(), kd_c, ttnn.WriterConfigDescriptor(),
                    str(_KDIR / "ple_u8_tilize_reader.cpp"), str(_KDIR / "ple_u8_tilize_writer.cpp"))
            _U8_PLAN[pk] = plan
        cr, rta, cbs, ct_r, ct_w, cfg_r, kd_c, cfg_w, src_r, src_w = plan
        kd_r = ttnn.KernelDescriptor(
            kernel_source=src_r, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_r, runtime_args=rta,
            common_runtime_args=[raw_u8_bf16.buffer_address(), self.lut_dev.buffer_address(), valid],
            config=cfg_r,
        )
        kd_w = ttnn.KernelDescriptor(
            kernel_source=src_w, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cr, compile_time_args=ct_w, runtime_args=rta,
            common_runtime_args=[out.buffer_address()],
            config=cfg_w,
        )
        ttnn.generic_op([raw_u8_bf16, self.lut_dev, out], ttnn.ProgramDescriptor(kernels=[kd_r, kd_c, kd_w], semaphores=[], cbs=cbs))
        return out

    def flush_cb(self):
        if self._pend_cb is not None:
            s_, newcb, sp_sh = self._pend_cb
            self._pend_cb = None
            raw = ttnn.to_torch(ttnn.get_device_tensors(newcb)[-1]) if sp_sh else self.mc.host0(newcb)
            nc = raw.float().view(HC, 9, H).permute(1, 0, 2).contiguous()
            self.m.ples[s_].cbuf = nc.reshape(9, HC * H)
            ttnn.deallocate(newcb)

    def __call__(self, s, emb, h, C, valid, et_rm=None, is_u8=False, sp_shard=False):
        self.flush_cb()
        mdl, mc = self.m, self.mc
        ple = mdl.ples[s]
        dev = h.device()
        C_loc = int(h.shape[-2]) if sp_shard else C
        v_loc = C_loc if sp_shard else valid
        # 1) Fast RM H2D + device tilize (or 2x smaller u8 CQ1 + fused LUT tilize!)
        if is_u8 or (et_rm is None and emb is not None and emb.dtype == torch.uint8):
            if et_rm is None:
                if sp_shard:
                    et_rm = ttnn.from_torch(
                        emb.contiguous().view(torch.bfloat16).view(1, 1, C, H // 2),
                        dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=2),
                    )
                else:
                    et_rm = mc.rep(emb.contiguous().view(torch.bfloat16).view(1, 1, C, H // 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            et = self._run_u8_tilize(et_rm, C_loc, v_loc)
        else:
            if et_rm is None:
                if sp_shard:
                    et_rm = ttnn.from_torch(
                        emb.view(1, 1, C, H).to(torch.bfloat16).contiguous(),
                        dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mc.mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=2),
                    )
                else:
                    et_rm = mc.rep(emb.view(1, 1, C, H).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            et = ttnn.tilize(et_rm)
        # 2) 2D-mcast kp / vp projections
        ck = _ple_ck(dev)
        if os.environ.get("PFL_FINAL_FAST", "0") == "1":
            from fl_gdn_turbo import cfg2d_turbo
            kr = ttnn.matmul(et, mdl.ple_kp, program_config=cfg2d_turbo(dev, C_loc, H, HC * H, et.dtype, ttnn.bfloat16, max_bw=16), compute_kernel_config=ck)
            vr = ttnn.matmul(et, mdl.ple_vp, program_config=cfg2d_turbo(dev, C_loc, H, H, et.dtype, ttnn.bfloat16, max_bw=16), compute_kernel_config=ck)
        else:
            kr = ttnn.matmul(et, mdl.ple_kp, program_config=mmcfg.cfg2d(dev, C_loc, H, HC * H), compute_kernel_config=ck)
            vr = ttnn.matmul(et, mdl.ple_vp, program_config=mmcfg.cfg2d(dev, C_loc, H, H), compute_kernel_config=ck)
        ttnn.deallocate(et)
        # 3) Fused 110-core gate+rms_norm
        gvn, gate = self._run_gate(h, kr, vr, C_loc)
        ttnn.deallocate(kr)
        # 4) Conv history buffer (replicated or exact cross-card 9-row exchange when sp_shard=True!)
        if sp_shard:
            cb0 = ple.cbuf.view(9, HC, H).permute(1, 0, 2).contiguous().view(1, HC, 9, H).to(torch.bfloat16)
            cbt0_t = mc.rep(cb0, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            gvn_tail = ttnn.slice(gvn, [0, 0, C_loc - 32, 0], [1, HC, C_loc, H])
            gvn_ag = mc.allgather_seq(gvn_tail)
            ttnn.deallocate(gvn_tail)
            gvn_c0_rm = ttnn.to_layout(ttnn.slice(gvn_ag, [0, 0, 0, 0], [1, HC, 32, H]), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(gvn_ag)
            cbt1_rm = ttnn.slice(gvn_c0_rm, [0, 0, 23, 0], [1, HC, 32, H])
            ttnn.deallocate(gvn_c0_rm)
            cbt1_t = ttnn.to_layout(cbt1_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(cbt1_rm)
            m0_t = ttnn.multiply(cbt0_t, self._sp_m0); m1_t = ttnn.multiply(cbt1_t, self._sp_m1)
            ttnn.deallocate(cbt0_t); ttnn.deallocate(cbt1_t)
            cbt_mix_t = ttnn.add(m0_t, m1_t)
            ttnn.deallocate(m0_t); ttnn.deallocate(m1_t)
            cbt = ttnn.to_layout(cbt_mix_t, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(cbt_mix_t)
        else:
            cb = ple.cbuf.view(9, HC, H).permute(1, 0, 2).contiguous().view(1, HC, 9, H).to(torch.bfloat16)
            cbt = mc.rep(cb, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        # 5) Dilated-3 4-tap conv+silu+add
        hn, newcb = self._run_conv(h, gvn, vr, gate, cbt, C_loc, v_loc)
        ttnn.deallocate(gvn); ttnn.deallocate(vr); ttnn.deallocate(gate); ttnn.deallocate(cbt)
        # 6) Deferred or immediate 144 KB readback for updated 9-row conv history
        if os.environ.get("PFL_PLE_ASYNC_CB", "0") == "1":
            self._pend_cb = (s, newcb, sp_shard)
        else:
            raw = ttnn.to_torch(ttnn.get_device_tensors(newcb)[-1]) if sp_shard else mc.host0(newcb)
            nc = raw.float().view(HC, 9, H).permute(1, 0, 2).contiguous()
            ple.cbuf = nc.reshape(9, HC * H)
            ttnn.deallocate(newcb)
        return hn
