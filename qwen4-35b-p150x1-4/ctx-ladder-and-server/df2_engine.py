# SPDX-License-Identifier: Apache-2.0
"""Q4_DF2_FAST=1 (default OFF): End-to-end fast DFlash2 speculative decode engine for Qwen4-35B-A3B on 1 Blackhole card.

Combines all verified Phase-2 R=8 verify & fast draft building blocks:
  - FastDFlash2Runner (df2_fast_opt.py): 5-layer bf8 1D drafter + 64-core df2_gconv + 2-level ink_lmh topk16 (~2.97-3.42 ms)
    + 16-core O(1) incremental context KV appender (~0.49 ms) + O(S*K*R) CPU greedy walk (~0.05 ms).
  - GDNChain5 (fl_gdnq5c.py): 64-core chained R=8 GDN verify (79 us/L HiFi4) + 64-core commit/rollback (~5 us/L).
  - QSAFusedVerify (fl_qsa8.py): 5-op batched R=8 dense QSA verify (137 us/L @ L=64, 192 us/L @ L=1024, bit-exact, 0 KV rollback).
  - ExpertMMVQ4 + Route8Verify (ink_emmv_q4.py, Card 1): 100% on-card R=8 router + deduped K=9 bsfp4 MoE + fused tail HC inject
    (205.7 us/L @ U=21, zero host routing round-trip!).
  - LMHead (ink_lmh.py): R=8 fused argmax + LMH_NOOUT (0.79 ms bf4, 8/8 bit-exact).
  - Pluggable HC: calls fl_hc.get(gr, dev)(h) at M=8 so Card 1's hc2_m8 drops in automatically!
"""
import math
import os
import sys
import time
import numpy as np
import torch
import ttnn

import flash_cfg as C_
from flash_card import H, HC, E, K, I, EPS, ckc
from flash_long import gr_rows, inject_rows

_HERE = os.path.dirname(os.path.abspath(__file__))
_KDIR = os.path.join(_HERE, "kernels")
_WRAP = os.path.join(_HERE, "bsfp4", "wrapper")
if _WRAP not in sys.path:
    sys.path.insert(0, _WRAP)
_LMH = os.path.join(_HERE, "ink_lmh")
if _LMH not in sys.path:
    sys.path.insert(0, _LMH)

ENABLED = os.environ.get("Q4_DF2_FAST", "0") == "1"
TAPS = (19, 23, 27, 31, 35)
TAP_LAYERS = tuple(t + 1 for t in TAPS)   # (20, 24, 28, 32, 36): "a" tap point (AL=5.54!)
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT


class DF2Verify:
    """Traced 2-segment R=8 verify pass for Qwen4-35B-A3B (1 card, short context p + R <= DENSE_ROWS).

    Segment 0: Layer 0 (GDN + MoE) + Layer-1 PLE projections.
    Host step: 1-layer PLE finish for R=8 rows (~0.15 ms) + rollback snapshots.
    Segment 1: Layers 1..39 (GDN/QSA + on-card MoE + 5 DFlash2 taps) + final HC + ink_lmh R=8 amax noout.
    """

    def __init__(self, model, lmh, R=8, gdn_hifi2=False):
        assert R == 8, "DF2Verify currently targets R=8 (DFlash2 block=8)"
        assert model.sessions == 1 and C_.ND in (1, 2, 4)
        self.nd = C_.ND
        self._rep = ttnn.ReplicateTensorToMesh(model.mc.mesh)
        self.m = mdl = model
        self.mc = mc = model.mc
        self.dev = dev = mc.mesh
        self.lmh = lmh
        self.R = R
        self.ckc = ckc()
        self.tap_map = {L: idx for idx, L in enumerate(TAP_LAYERS)}

        # Ensure InProjDS, opds, fl_hc, QSAFusedDecode are built before trace capture
        import fl_inproj, fl_dram, fl_hc, fl_qsafuse, fl_qsa8, fl_gdnq5c
        import ink_emmv_q4 as emq4
        fl_inproj.build_all(mdl)
        fl_dram.build_opds(mdl)
        if not any(getattr(lay.get("mix"), "wod", None) is not None for lay in mdl.layers if lay["type"] == "full_attention"):
            fl_dram.build_wodram(mdl)
        if os.environ.get("Q4_DF2_LONG_CTX", "0") != "1":
            if not any(getattr(lay.get("mix"), "qsafuse", None) is not None for lay in mdl.layers if lay["type"] == "full_attention"):
                fl_qsafuse.build_all(mdl)
        elif os.environ.get("Q4_LONG_QKV_FUSE", "0") == "1":
            import fl_long_bf8_hooks
            fl_long_bf8_hooks.build_qkv_fuse(mdl)
        for lay in mdl.layers:
            for k in ("gra", "grm"):
                if k in lay:
                    fl_hc.get(lay[k], dev)
        fl_hc.get(mdl.final, dev)

        # Build GDNChain5 or opt-in GDNChain6 (Q4_GDN6C=1) for all 30 GDN layers
        self.use_gdn6c = os.environ.get("Q4_GDN6C", "0") == "1"
        if self.use_gdn6c:
            import fl_gdnq6c
            gdn_cls = fl_gdnq6c.GDNChain6
            print(f"[LEVER GDN6C active] batched-prepass decoupled-NOC gdnq6c (hifi2={int(gdn_hifi2)})", flush=True)
        else:
            gdn_cls = fl_gdnq5c.GDNChain5
        self.gch5 = {}
        self.conv_pk = {}
        self.conv_hist = {}
        self.gdn_bufs = {}
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "linear_attention":
                q = lay["gq"]
                gch = gdn_cls(q, hifi2=gdn_hifi2)
                self.gch5[L] = gch
                self.conv_pk[L] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([q.Nv * gch.CS, 3 * 512]), ttnn.bfloat16, RM, dev, DRAM
                )
                self.conv_hist[L] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([q.Nv * gch.CS, (3 + R) * 512]), ttnn.bfloat16, RM, dev, DRAM
                )
                rec = lay["states"][0][0]
                self.gdn_bufs[L] = [
                    ttnn.allocate_tensor_on_device(rec.shape, rec.dtype, TILE, dev, DRAM)
                    for _ in range(R)
                ]

        # Build QSAFusedVerify (short-ctx dense) OR QSAStep[R] (opt-in Q4_DF2_LONG_CTX=1 sparse 8k..1M!)
        self.long_ctx = os.environ.get("Q4_DF2_LONG_CTX", "0") == "1"
        if self.long_ctx:
            from flash_qsa import QSAStep
            self.qsa8 = {}
            self.st8 = None
            _rep_fn = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, mesh_mapper=self._rep)
            self.st_long = [QSAStep(dev, 1, (mdl.cos_all, mdl.sin_all), rep=_rep_fn) for _ in range(R)]
            print(f"[LEVER DF2_LONG_CTX active] sparse QSA R={R} verify via qsa.decode_rows (8k..1M)", flush=True)
        else:
            self.qsa8 = {}
            dr = 2080
            for L, lay in enumerate(mdl.layers):
                if lay["type"] == "full_attention":
                    qf = lay["mix"].qsafuse
                    self.qsa8[L] = fl_qsa8.QSAFusedVerify(qf, R=R)
                    dr = int(lay["mix"].kd[0].shape[2])
            self.st8 = fl_qsa8.QSAStepR8(dev, (mdl.cos_all, mdl.sin_all), R=R, dense_rows=dr)
            self.st_long = None

        # Build on-card R=8 MoE (Card 1's Route8Verify/Router9M8Fused + ExpertMMVQ4/ExpertMMVFSQ4)
        self.use_sh9 = all("router_sh9" in lay for lay in mdl.layers if "router" in lay) and os.environ.get("Q4_SH9", "0") == "1"
        K_eff = K + 1 if self.use_sh9 else K
        E_max = E + 1 if self.use_sh9 else E
        self.use_rt9m8 = (os.environ.get("Q4_RT9_M8", "0") == "1") and (R <= 8) and (self.use_sh9 or os.environ.get("Q4_EMMV_BF4BF8", "0") == "1")
        if self.use_rt9m8:
            self.rt9m8 = emq4.Router9M8Fused(dev, M=R, k_out=K_eff)
            self.rt9_w = {}
            for L, lay in enumerate(mdl.layers):
                if self.use_sh9 and "router_sh9" in lay:
                    rw_h = ttnn.to_torch(ttnn.get_device_tensors(lay["router_sh9"])[0]).float().reshape(H, 288)
                    self.rt9_w[L] = ttnn.from_torch(emq4.pack_w_rt9_m8(rw_h), dtype=self.rt9m8.dtype,
                                                    layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
                elif (not self.use_sh9) and "router" in lay:
                    rw256 = ttnn.to_torch(ttnn.get_device_tensors(lay["router"])[0]).float().reshape(H, 256)
                    rw_h = torch.nn.functional.pad(rw256, (0, 32))
                    self.rt9_w[L] = ttnn.from_torch(emq4.pack_w_rt9_m8(rw_h), dtype=self.rt9m8.dtype,
                                                    layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self.rt8v = None
            self._rt_cfg = None
            print(f"[LEVER RT9_M8 active] 72-core 1-prog M={R} K={K_eff} fused router ({self.rt9m8.dtype}, {self.rt9m8.fid})", flush=True)
        else:
            self.rt9m8 = None
            self.rt9_w = None
            self.rt8v = emq4.Route8Verify(dev, M=R, K=K_eff, E_routed=E)
            self._rt_cfg = emq4.fast_router_mm_cfg(n_cols=(288 if self.use_sh9 else E), k_dim=H, m_tiles=1)
        self.use_emmv_bf = os.environ.get("Q4_EMMV_BF4BF8", "0") == "1"
        if self.use_emmv_bf:
            import fl_bf4bf8
            tp_moe = 4 if (fl_bf4bf8.TP_MOE and self.nd == 4) else 1
            eff_ep = 1 if tp_moe > 1 else self.nd
            self.ep_cfg = None
            self.emmv = None
            self.emmv_bf = fl_bf4bf8.get_runner(dev, ep_n=eff_ep, k=K_eff, tp_moe=tp_moe)
            print(f"[LEVER DF2_EMMV_BF4BF8 active] single-copy native {fl_bf4bf8.BF_MODE} ExpertMMV_BF4BF8 "
                  f"(EP={eff_ep}, TP_MOE={tp_moe}, K={K_eff}, fid={self.emmv_bf.fid}, fp32={int(self.emmv_bf.fp32_acc)})", flush=True)
            if (not self.use_sh9) and os.environ.get("Q4_SH_FUSE_BF8", "0") == "1":
                print(f"[LEVER SH_FUSE_BF8 active] 68-core 1-prog fused bf8 TPShared (ND={self.nd}, M={R})", flush=True)
        else:
            self.emmv_bf = None
            self.ep_cfg = emq4.make_ep_cfg(dev, ep_n=self.nd) if self.nd > 1 else None
            self.emmv = emq4.make_verify_moe(dev, M=R, K=K_eff, E_max=E_max)
            if os.environ.get("Q4_DF2_MOE_FS", "0") == "1":
                print(f"[LEVER DF2_MOE_FS active] ExpertMMVFSQ4 K-split P1 + HiFi2 + SEP_MUL (K={K_eff})", flush=True)

        # Persistent DRAM I/O buffers (fixed addresses across trace replays)
        self.h_in = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, R, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, R, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_pk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, int(mdl.ple_kp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_pv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, int(mdl.ple_vp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_hrm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, HC, H]), ttnn.bfloat16, RM, dev, DRAM)
        self.tap_bufs = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, H]), ttnn.bfloat16, TILE, dev, DRAM)
            for _ in TAPS
        ]
        self._ver_topk = int(os.environ.get("Q4_DF2_VER_TOPK", "0"))
        self._am_w = (2 * self._ver_topk) if self._ver_topk > 0 else 16
        self.amax8 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, self._am_w]), ttnn.uint32, RM, dev, DRAM)
        self.fast_io = os.environ.get("Q4_TP4_FAST_IO", "0") == "1"
        self.small_ccl = (os.environ.get("Q4_TP4_SMALL_CCL", "0") == "1") and (os.environ.get("Q4_TP4_FAST_CCL", "0") == "1") and self.nd == 4
        self._use_ag4_amax = self.small_ccl and (R * self._am_w * 4 <= 2048)
        if self.fast_io and self.nd > 1:
            if self._use_ag4_amax:
                self._ag4 = mdl.mc._get_ring_ag4()
                self.amax8_ag = self._ag4.alloc_small_out_l1(dev, R, self._am_w, ttnn.uint32)
            else:
                self._ag4 = None
                self.amax8_ag = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.nd, R, self._am_w]), ttnn.uint32, RM, dev, DRAM)
        else:
            self._ag4 = None
            self.amax8_ag = None
        self._last_topk = None
        self._amax8_ag_c0 = ttnn.get_device_tensors(self.amax8_ag)[0] if self.amax8_ag is not None else None
        self._host_opt = os.environ.get("Q4_DF2_HOST_OPT", "0")
        self._ver_blk = not (self._host_opt in ("1", "2") and self.amax8_ag is not None)
        self._long_bf8 = (os.environ.get("Q4_LONG_BF8", "0") == "1")
        self._emmv_bf_abf8 = (os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1")
        self._r_idx = np.arange(self.R)
        self._emb_u16 = mdl.embed.view(torch.uint16).numpy() if isinstance(mdl.embed, torch.Tensor) else None
        self.mega_rt9_emmv = None
        if (os.environ.get("Q4_MEGA_RT9_EMMV_M8", "0") == "1") and self.use_rt9m8 and self.use_emmv_bf:
            from mega_rt9_emmv_m8 import MegaRt9EmmvM8
            self.mega_rt9_emmv = MegaRt9EmmvM8(dev, self.rt9m8, self.emmv_bf)
            print(f"[LEVER MEGA_RT9_EMMV_M8 active] 1-prog 110c fused rt9m8+emmv_bf (M={R}, 40 fewer launches/step)", flush=True)
        self.hc2_fuse_ag4 = (os.environ.get("Q4_HC2_FUSE_AG4", "0") == "1") and (os.environ.get("Q4_TP4_FAST_CCL", "0") == "1") and self.nd == 4
        self._ag4_fuse = mdl.mc._get_ring_ag4() if self.hc2_fuse_ag4 else None
        if self.hc2_fuse_ag4:
            print("[LEVER HC2_FUSE_AG4 active] 4-core EDM (9,0..3) fused into hc2m8o2 (WIDTH_SHARDED direct + ping-pong L1)", flush=True)

        self._tid0 = None
        self._tid1 = None
        self._tid_all = None
        self._tid_commit = {}
        self._ple_snaps = []
        self._ple_hist_len = 0
        self._last_p0 = 0
        self.ple_layer = C_.PLE_LAYERS[0] if C_.PLE_LAYERS else -1

        # Opt-in 200+ tok/s levers (all default OFF, preserving 29db4a4 behavior when unset)
        self.dev_ple = (os.environ.get("Q4_DF2_DEV_PLE", "0") == "1") and (self.ple_layer > 0)
        self.ver_prep = os.environ.get("Q4_DF2_VER_PREP", "0") == "1"
        self.ple_fast = os.environ.get("Q4_DF2_PLE_FAST", "0") == "1"
        self.shard_handoff = os.environ.get("Q4_DF2_SHARD_HANDOFF", "0") == "1"
        self.hc2_xm_bf8 = (os.environ.get("Q4_HC2_XM_BF8", "0") == "1") and self.use_emmv_bf and self.use_rt9m8 and (os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1")
        if self.hc2_xm_bf8:
            print("[LEVER HC2_XM_BF8 active] fused bfloat8_b pre-MoE HC output (skips 40 standalone typecast ops)", flush=True)
        self.use_gqb_m8 = os.environ.get("Q4_DF2_GQB_M8", "0") == "1"
        self.gqb_m8 = None
        if self.use_gqb_m8:
            import ink_gqb_m8
            sel_shared = self.emmv.sel_dev if getattr(self.emmv, "opt", False) else None
            self.gqb_m8 = ink_gqb_m8.GqbM8(dev, M=R, sel_dev=sel_shared)
            print("[LEVER DF2_GQB_M8 active] 110-core M<=8 bsfp4 GDN in-proj (0 extra DRAM, 110-bank L1 output)", flush=True)
        self.gdn_out_1d = os.environ.get("Q4_GDN_OUT_1D", "0") == "1"
        self.gdn_in_1d = os.environ.get("Q4_GDN_IN_1D", "0") == "1" and self.nd > 1
        self.gdn_in_1d_lofi = os.environ.get("Q4_GDN_IN_1D_LOFI", "0") == "1"
        self.gdn_commit_fuse = (os.environ.get("Q4_GDN_COMMIT_FUSE", "0") == "1") and len(self.gch5) > 0
        self._ck_lofi = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
        )
        self._ip_w1d = {}
        self._gdn_in_pc = None
        if self.gdn_in_1d:
            for L_, lay_ in enumerate(mdl.layers):
                if lay_["type"] == "linear_attention" and "gq" in lay_ and getattr(lay_["gq"], "ipds", None) is not None:
                    w_il = ttnn.to_memory_config(lay_["gq"].ipds.w, DRAM)
                    self._ip_w1d[L_] = w_il
            if self._ip_w1d:
                any_w = next(iter(self._ip_w1d.values()))
                nt_ip = int(any_w.shape[-1]) // 32
                gs = dev.compute_with_storage_grid_size()
                gy_ip = 8
                while nt_ip % gy_ip != 0 and gy_ip > 1:
                    gy_ip -= 1
                gx_ip = nt_ip // gy_ip
                pcn_ip = 1
                if gx_ip > gs.x or gy_ip > gs.y:
                    if nt_ip % 2 == 0 and (nt_ip // 2) <= gs.x * 6:
                        pcn_ip, gx_ip, gy_ip = 2, min(gs.x, 11), 6
                    else:
                        pcn_ip, gx_ip, gy_ip = 1, gs.x, gs.y
                self._gdn_in_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx_ip, gy_ip),
                    in0_block_w=8, out_subblock_h=1, out_subblock_w=pcn_ip,
                    out_block_h=1, out_block_w=pcn_ip, per_core_M=1, per_core_N=pcn_ip,
                    fuse_batch=True, fused_activation=None, mcast_in0=True,
                )
                print(f"[LEVER GDN_IN_1D active] {gx_ip}x{gy_ip} pcn={pcn_ip} 1D-mcast bf8 {'LoFi' if self.gdn_in_1d_lofi else 'HiFi2'} GDN in-proj (nt={nt_ip})", flush=True)
        if self.shard_handoff:
            print("[LEVER DF2_SHARD_HANDOFF active] zero-copy L1 shard handoffs (hc2_m8 <-> ipds/qkv/gdnq5c/opds/wod <-> hc2_m8_inj)", flush=True)
        g = dev.compute_with_storage_grid_size()
        self._cores64 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
        self._crs64 = ttnn.num_cores_to_corerangeset(64, g, True)
        self._rr64_tile4 = ttnn.RuntimeArgs()
        self._rr64_cid = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores64):
            self._rr64_tile4[c.x][c.y] = [i * 4, 4]
            self._rr64_cid[c.x][c.y] = [i]

        if self.dev_ple:
            ple0 = mdl.ples[0]
            rep_t = lambda t: ttnn.from_torch(t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._ple_gk = rep_t((1.0 + ple0.nk.float()).reshape(1, HC, 1, H))
            self._ple_gq = rep_t((1.0 + ple0.nq.float()).reshape(1, HC, 1, H))
            self._ple_gc = rep_t((1.0 + ple0.nc.float()).reshape(1, HC, 1, H))
            self._ple_w = [rep_t(ple0.conv[:, k].float().reshape(1, HC, 1, H)) for k in range(4)]
            self._ple_cbuf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_chist = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            _tap_mc = DRAM if self.long_ctx else L1
            self._ple_tap0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, R, H]), ttnn.bfloat16, TILE, dev, _tap_mc)
            self._ple_tap1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, R, H]), ttnn.bfloat16, TILE, dev, _tap_mc)
            self._ple_tap2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, R, H]), ttnn.bfloat16, TILE, dev, _tap_mc)
            self._ple_cb6 = [ttnn.CBDescriptor(total_size=6 * 2048, core_ranges=self._crs64,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]
            self._ple_cb2 = [ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self._crs64,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]
            self.dev_ple_fuse = os.environ.get("Q4_DEV_PLE_FUSE", "0") == "1"
            if self.dev_ple_fuse:
                self._init_dev_ple_fuse(ple0)
            print(f"[LEVER DF2_DEV_PLE active] 64-core on-card R=8 PLE + unified 40-layer verify trace (fuse={int(self.dev_ple_fuse)})", flush=True)

        if self.ver_prep:
            if not self.long_ctx:
                self._vp_ct64 = ttnn.from_torch(mdl.cos_all[:, :C_.ROT_DIM].to(torch.bfloat16).contiguous(),
                                                dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
                self._vp_st64 = ttnn.from_torch(mdl.sin_all[:, :C_.ROT_DIM].to(torch.bfloat16).contiguous(),
                                                dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            else:
                self._vp_ct64 = self._vp_st64 = None
            self._vp_cbs = [ttnn.CBDescriptor(total_size=6 * 2048, core_ranges=self._crs64,
                            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]
            if self.fast_io:
                self._vp_pack = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 2 * R + 1, H]), ttnn.bfloat16, RM, dev, DRAM)
                self._vp_pack_h = torch.zeros(1, 1, 2 * R + 1, H, dtype=torch.bfloat16)
                self._vp_pack_mt = ttnn.from_torch(self._vp_pack_h, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep)
                self._vp_erm_h = self._vp_pack_h[:, :, :R, :]
                self._vp_erm_u16 = self._vp_erm_h[0, 0].view(torch.uint16).numpy()
                self._vp_prm_h = self._vp_pack_h[:, :, R:2 * R, :]
                self._vp_prm_u16 = self._vp_prm_h.view(torch.uint16).numpy()
                self._vp_p0_h = self._vp_pack_h[:, :, 2 * R:2 * R + 1, :32].view(torch.int32)
                self._vp_erm = self._vp_prm = self._vp_p0 = None
                if self.ple_fast:
                    print("[LEVER DF2_PLE_FAST active] zero-alloc fadvise+mmap u16 LUT PLE + prealloc embed gather", flush=True)
                print(f"[LEVER TP4_FAST_IO active] packed borrowed H2D ([1,1,{2*R+1},{H}]) + Card-0 AG D2H + fused post trace", flush=True)
            else:
                self._vp_erm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, H]), ttnn.bfloat16, RM, dev, DRAM)
                self._vp_prm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, H]), ttnn.bfloat16, RM, dev, DRAM)
                self._vp_p0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, RM, dev, DRAM)
                self._vp_p0_h = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._vp_p0_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._vp_p0)
                if self.ple_fast:
                    self._vp_erm_h = torch.empty(1, 1, R, H, dtype=torch.bfloat16)
                    self._vp_prm_h = torch.empty(1, 1, R, H, dtype=torch.bfloat16)
                    self._vp_prm_u16 = self._vp_prm_h.view(torch.uint16).numpy()
                    print("[LEVER DF2_PLE_FAST active] zero-alloc fadvise+mmap u16 LUT PLE + prealloc embed gather", flush=True)
            print("[LEVER DF2_VER_PREP active] 64-core on-card R=8 verify input prep (0 CPU tilizes)", flush=True)
        if os.environ.get("Q4_PLE_RAM_CACHE", "0") == "1" and getattr(mdl, "ples", None):
            mdl.ples[0].warm_ram_cache()

        if self.gdn_out_1d:
            self._gdn_out_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 6),
                in0_block_w=8, out_subblock_h=1, out_subblock_w=1,
                out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1,
                fuse_batch=True, fused_activation=None, mcast_in0=True,
            )
            print("[LEVER GDN_OUT_1D active] 11x6 1D-mcast bf8 LoFi GDN out-proj (0 extra DRAM)", flush=True)

    def sync_after_prefill(self, session=0):
        """Sync GDN conv_pk and QSA paged KV caches ONCE after prompt prefill (zero device allocs!)."""
        import fl_gdnq5c
        for L, gch in self.gch5.items():
            lay = self.m.layers[L]
            auth = lay.get("auth", ["fused"])[session]
            if auth == "fast" and "conv_pk" in lay and gch.CS == 2:
                ttnn.copy(lay["conv_pk"][session], self.conv_pk[L])
            elif auth == "fast" and "fast" in lay:
                fs = lay["fast"][session]
                nd_f = len(ttnn.get_device_tensors(fs[1]))
                Nk, Nv, CS = gch.Nk, gch.Nv, gch.CS
                NC, RF, KT0, VT0 = 4 // CS, Nv // Nk, 4 * Nk, 8 * Nk
                outs = []
                for d_i in range(nd_f):
                    f3 = torch.cat([ttnn.to_torch(ttnn.get_device_tensors(fs[k])[d_i]).to(torch.bfloat16).reshape(1, -1, 32)
                                    for k in (1, 2, 3)], dim=0)
                    out = torch.zeros(Nv * CS, 3 * 512, dtype=torch.bfloat16)
                    for i in range(Nv * CS):
                        hv, ci = i // CS, i % CS
                        hk, c0 = hv // RF, ci * NC
                        for m in range(3):
                            t16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                            t16[0:4] = f3[m, 4 * hk:4 * hk + 4]
                            t16[4:8] = f3[m, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                            t16[8 + c0:8 + c0 + NC] = f3[m, VT0 + 4 * hv + c0:VT0 + 4 * hv + c0 + NC]
                            out[i, m * 512:(m + 1) * 512] = fl_gdnq5c._pack_faces01(t16)
                    outs.append(out)
                if nd_f == 1:
                    src_cpk = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep)
                else:
                    src_cpk = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=RM,
                                              mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0))
                ttnn.copy_host_to_device_tensor(src_cpk, self.conv_pk[L])
            else:
                fused_st = lay["states"][session][1]
                fl_gdnq5c.fused_to_conv_pk(fused_st, self.conv_pk[L], gch.Nk, gch.Nv, CS=gch.CS)
        for L, q8 in self.qsa8.items():
            q8.sync_from_dense(session)
        if self.dev_ple:
            cb_t = torch.zeros(1, HC, 32, H, dtype=torch.bfloat16)
            cb_t[0, :, :9, :] = self.m.ples[session].cbuf.view(9, HC, H).permute(1, 0, 2).to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(cb_t, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self._ple_cbuf)

    def _run_layer(self, L, h, prev_moe=None, flush_moe=False):
        import fl_hc
        lay = self.m.layers[L]
        hcf_a = fl_hc.get(lay["gra"], self.dev)
        hcf_m = fl_hc.get(lay["grm"], self.dev)
        use_hc2m8 = hcf_a.hc2_m8 and hcf_m.hc2_m8
        nd2 = (self.nd > 1)

        def call_pre_hc(out_mc=None, l1_out=True):
            nonlocal h
            if prev_moe is not None:
                hp, ivp, ymag = prev_moe
                use_fag = self.hc2_fuse_ag4 and hcf_a.hc2_m8_opt and (len(ymag.shape) < 4 or int(ymag.shape[1]) == 1)
                x_, iv_, h = hcf_a.call_hc2_m8_inj(hp, ivp, ymag, write_h=True, compact_inj=True,
                                                   l1_out=l1_out, out_mc=out_mc, fuse_ar=nd2, ag4=(self._ag4_fuse if use_fag else None))
                return x_, iv_
            return hcf_a.call_hc2_m8(h, compact_inj=True, l1_out=l1_out, out_mc=out_mc)

        # 1-2. Pre-mixer HC + GDN or QSA mixer (with optional zero-copy L1 shard handoffs!)
        if lay["type"] == "linear_attention":
            ipds = lay["gq"].ipds
            opds = lay["gq"].opds
            if self.use_gqb_m8 and use_hc2m8 and getattr(ipds, "lev", None) is not None and not nd2:
                x, injb = call_pre_hc(l1_out=True)
                if L in self.tap_map:
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                u = self.gqb_m8(x, ipds.lev.w, nt_act=386)
                rec = lay["states"][0][0]
                if self.shard_handoff and hasattr(opds, "amc") and hasattr(opds, "omc"):
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L],
                                     conv_hist=self.conv_hist[L], out_mc=opds.amc)
                    mo = ttnn.linear(o, opds.w, program_config=opds.pcfg, memory_config=opds.omc,
                                     compute_kernel_config=opds.ckc)
                else:
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L], conv_hist=self.conv_hist[L])
                    mo = ttnn.reshape(opds(o), (1, 1, self.R, H))
            elif self.gdn_in_1d and use_hc2m8 and L in self._ip_w1d:
                x, injb = call_pre_hc(l1_out=True)
                if L in self.tap_map:
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                x3 = ttnn.reshape(x, (1, self.R, H))
                u = ttnn.matmul(x3, self._ip_w1d[L], program_config=self._gdn_in_pc,
                                compute_kernel_config=(self._ck_lofi if self.gdn_in_1d_lofi else self.ckc), memory_config=L1)
                rec = lay["states"][0][0]
                if self.gdn_out_1d:
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L], conv_hist=self.conv_hist[L])
                    mo = ttnn.reshape(
                        ttnn.matmul(o, lay["mix"].weights.o_proj_weight, program_config=self._gdn_out_pc,
                                    compute_kernel_config=self._ck_lofi, memory_config=L1),
                        (1, 1, self.R, H),
                    )
                else:
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L],
                                     conv_hist=self.conv_hist[L], out_mc=opds.amc)
                    mo = ttnn.linear(o, opds.w, program_config=opds.pcfg, memory_config=opds.omc,
                                     compute_kernel_config=opds.ckc)
            elif self.shard_handoff and use_hc2m8 and hasattr(opds, "amc") and hasattr(opds, "omc") and getattr(ipds, "direct_mm", None) is None:
                if L in self.tap_map:
                    x, injb = call_pre_hc(l1_out=True)
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                    xs = ttnn.to_memory_config(ttnn.reshape(x, (1, self.R, H)), ipds.amc)
                else:
                    xs, injb = call_pre_hc(out_mc=ipds.amc, l1_out=True)
                u = ttnn.linear(xs, ipds.w, program_config=ipds.pcfg, memory_config=ipds.omc,
                                compute_kernel_config=ipds.ckc)
                rec = lay["states"][0][0]
                if self.gdn_out_1d:
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L], conv_hist=self.conv_hist[L])
                    mo = ttnn.reshape(
                        ttnn.matmul(o, lay["mix"].weights.o_proj_weight, program_config=self._gdn_out_pc,
                                    compute_kernel_config=self._ck_lofi, memory_config=L1),
                        (1, 1, self.R, H),
                    )
                else:
                    o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L],
                                     conv_hist=self.conv_hist[L], out_mc=opds.amc)
                    mo = ttnn.linear(o, opds.w, program_config=opds.pcfg, memory_config=opds.omc,
                                     compute_kernel_config=opds.ckc)
            else:
                if use_hc2m8:
                    x, injb = call_pre_hc(l1_out=True)
                else:
                    x, injb = gr_rows(lay["gra"], h)
                if L in self.tap_map:
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                x3 = ttnn.reshape(x, (1, self.R, H))
                if x3.memory_config().buffer_type != ttnn.BufferType.L1:
                    x3 = ttnn.to_memory_config(x3, L1)
                u = ipds._bf8_call(x3)
                rec = lay["states"][0][0]
                o = self.gch5[L](u, self.conv_pk[L], rec, self.gdn_bufs[L], conv_hist=self.conv_hist[L])
                if self.gdn_out_1d:
                    mo = ttnn.reshape(
                        ttnn.matmul(o, lay["mix"].weights.o_proj_weight, program_config=self._gdn_out_pc,
                                    compute_kernel_config=self._ck_lofi, memory_config=L1),
                        (1, 1, self.R, H),
                    )
                else:
                    mo = ttnn.reshape(opds(o), (1, 1, self.R, H))
        elif self.long_ctx:
            lb = getattr(lay["mix"], "_long_bf8", None)
            if lb is not None and getattr(lb, "use_qkv_fuse", False):
                lb.ensure_qkv_fuse()
                if self.shard_handoff and use_hc2m8 and L not in self.tap_map:
                    xs, injb = call_pre_hc(out_mc=lb._qkv_dl.amc, l1_out=True)
                    mo = lay["mix"]._long_bf8.decode_rows(xs, 0, self.st_long, [True] * self.R, in_sharded=True)
                else:
                    x, injb = call_pre_hc(l1_out=True) if use_hc2m8 else gr_rows(lay["gra"], h)
                    if L in self.tap_map:
                        ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                    mo = lay["mix"]._long_bf8.decode_rows(x, 0, self.st_long, [True] * self.R)
            else:
                if use_hc2m8:
                    x, injb = call_pre_hc(l1_out=True)
                else:
                    x, injb = gr_rows(lay["gra"], h)
                if L in self.tap_map:
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                x_dr = x if x.memory_config().buffer_type == ttnn.BufferType.DRAM else ttnn.to_memory_config(x, DRAM)
                mo = lay["mix"].decode_rows(x_dr, 0, self.st_long, [True] * self.R)
        else:
            q8 = self.qsa8[L]
            if self.shard_handoff and use_hc2m8 and (q8.qsa.wod is not None or getattr(q8, "qsa_1d", False)):
                if getattr(q8, "qsa_1d", False) or L in self.tap_map:
                    x, injb = call_pre_hc(l1_out=True)
                    if L in self.tap_map:
                        ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                    mo = q8(x, self.st8, in_sharded=False, out_sharded=(not nd2 and not getattr(q8, "qsa_1d", False)))
                else:
                    xs, injb = call_pre_hc(out_mc=q8.qf.qkv_dl.amc, l1_out=True)
                    mo = q8(xs, self.st8, in_sharded=True, out_sharded=(not nd2))
            else:
                if use_hc2m8:
                    x, injb = call_pre_hc(l1_out=True)
                else:
                    x, injb = gr_rows(lay["gra"], h)
                if L in self.tap_map:
                    ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                x_l1 = x if x.memory_config().buffer_type == ttnn.BufferType.L1 else ttnn.to_memory_config(x, L1)
                mo = q8(x_l1, self.st8)

        # 3. Post-mixer AllGather (ND=2) + inject + pre-MoE HC (fused into ONE 68-core call_hc2_m8_inj!)
        if nd2:
            if self.hc2_fuse_ag4 and hcf_m.hc2_m8_opt:
                xm, injm, h = hcf_m.call_hc2_m8_inj(h, injb, mo, write_h=True, compact_inj=(not flush_moe),
                                                    l1_out=True, fuse_ar=True, out_bf8=self.hc2_xm_bf8, ag4=self._ag4_fuse)
            else:
                if mo.memory_config().is_sharded():
                    mo = ttnn.to_memory_config(mo, L1)
                mo4 = ttnn.reshape(mo, (1, 1, self.R, H)) if len(mo.shape) != 4 else mo
                mo_ag = self.mc.all_gather_l1(mo4)
                xm, injm, h = hcf_m.call_hc2_m8_inj(h, injb, mo_ag, write_h=True, compact_inj=(not flush_moe),
                                                    l1_out=True, fuse_ar=True, out_bf8=self.hc2_xm_bf8)
        elif use_hc2m8:
            xm, injm, h = hcf_m.call_hc2_m8_inj(h, injb, mo, write_h=True,
                                                compact_inj=(self.use_emmv_bf and not flush_moe), l1_out=True,
                                                out_bf8=self.hc2_xm_bf8)
        else:
            h = inject_rows(h, injb, mo)
            xm, injm = gr_rows(lay["grm"], h)

        # 4. On-card R=8 Router + Deduped bsfp4 MoE (+ fused tail HC inject on ND=1, or EP2 + AllGather on ND=2!)
        xm_l1 = xm if xm.memory_config().buffer_type == ttnn.BufferType.L1 else ttnn.to_memory_config(xm, L1)
        pool = self.m.pools[L]
        if self.mega_rt9_emmv is not None:
            y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.R, H]), ttnn.bfloat16, TILE, self.dev, L1)
            sh_t = None if self.use_sh9 else lay["shared"](xm_l1)
            xm_in = xm_l1 if xm_l1.dtype == ttnn.bfloat8_b else (ttnn.typecast(xm_l1, ttnn.bfloat8_b, memory_config=L1) if self._emmv_bf_abf8 else xm_l1)
            self.mega_rt9_emmv(xm_in, self.rt9_w[L], pool.w_gu, pool.w_dn, m_rows=self.R, sh=sh_t, out=y_l1)
            lg = ids_l1 = wts_l1 = None
        else:
            if self.use_rt9m8:
                ids_l1, wts_l1 = self.rt9m8(xm_l1, self.rt9_w[L])
                lg = None
            else:
                rw = lay["router_sh9"] if self.use_sh9 else lay["router"]
                lg = ttnn.matmul(xm_l1, rw, program_config=self._rt_cfg, compute_kernel_config=self.ckc,
                                 dtype=ttnn.float32, memory_config=L1)
                ids_l1, wts_l1 = self.rt8v.alloc_outputs()
                self.rt8v(lg, ids_l1, wts_l1)
        if self.use_emmv_bf:
            if self.mega_rt9_emmv is None:
                y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.R, H]), ttnn.bfloat16, TILE, self.dev, L1)
                sh_t = None if self.use_sh9 else lay["shared"](xm_l1)
                xm_in = xm_l1 if xm_l1.dtype == ttnn.bfloat8_b else (ttnn.typecast(xm_l1, ttnn.bfloat8_b, memory_config=L1) if self._emmv_bf_abf8 else xm_l1)
                self.emmv_bf(xm_in, pool.w_gu, pool.w_dn, ids_l1, wts_l1, m_rows=self.R, sh=sh_t, out=y_l1)
            next_pend = None
            if nd2:
                if flush_moe:
                    ym_ag = self.mc.all_gather_l1(y_l1)
                    ym = ttnn.sum(ym_ag, dim=1, keepdim=True)
                    h = inject_rows(h, injm, ym)
                elif self.hc2_fuse_ag4 and hcf_m.hc2_m8_opt:
                    next_pend = (h, injm, y_l1)
                else:
                    ym_ag = self.mc.all_gather_l1(y_l1)
                    next_pend = (h, injm, ym_ag)
            elif use_hc2m8 and not flush_moe:
                next_pend = (h, injm, y_l1)
            else:
                h = inject_rows(h, injm, y_l1)
            del lg, ids_l1, wts_l1, y_l1
            if sh_t is not None:
                del sh_t
            if xm_in is not xm_l1:
                del xm_in
            return h, next_pend
        mid_l1, out_l1, y_l1 = self.emmv.alloc_scratch(I=I, H=H)
        next_pend = None
        if nd2:
            self.emmv(xm_l1, pool.gu, pool.dn, ids_l1, wts_l1, mid_l1, out_l1, y_l1, ep_cfg=self.ep_cfg)
            ym_ag = self.mc.all_gather_l1(y_l1)
            if flush_moe:
                ym = ttnn.sum(ym_ag, dim=1, keepdim=True)
                h = inject_rows(h, injm, ym)
            else:
                next_pend = (h, injm, ym_ag)
        elif self.use_sh9:
            h_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.R, H]), ttnn.bfloat16, TILE, self.dev, DRAM)
            self.emmv(xm_l1, pool.gu, pool.dn, ids_l1, wts_l1, mid_l1, out_l1, y_l1,
                      h_in=h, injb_in=injm, h_out=h_out)
            h = h_out
        else:
            sh = lay["shared"](xm_l1)
            self.emmv(xm_l1, pool.gu, pool.dn, ids_l1, wts_l1, mid_l1, out_l1, y_l1)
            part = ttnn.add(sh, y_l1)
            h = inject_rows(h, injm, part)
        del lg, ids_l1, wts_l1, mid_l1, out_l1, y_l1
        return h, next_pend

    def _run_ver_prep(self):
        do_rope = 0 if self.long_ctx else 1
        ct_t = self._vp_ct64 if do_rope else self.h_in
        st_t = self._vp_st64 if do_rope else self.h_in
        cp_t = self.st8.curpos if do_rope else self.h_in
        c64_t = self.st8.cos64 if do_rope else self.h_in
        s64_t = self.st8.sin64 if do_rope else self.h_in
        if self.fast_io:
            io_vp = [self._vp_pack, self._vp_pack, self._vp_pack, ct_t, st_t,
                     self.h_in, self.ple_emb, cp_t, c64_t, s64_t]
        else:
            io_vp = [self._vp_erm, self._vp_prm, self._vp_p0, ct_t, st_t,
                     self.h_in, self.ple_emb, cp_t, c64_t, s64_t]
        acc = [v for t in io_vp for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/verify_prep_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64,
                compile_time_args=[1 if self.ple_layer > 0 else 0, 1 if self.fast_io else 0, do_rope] + acc,
                runtime_args=self._rr64_cid,
                common_runtime_args=[t.buffer_address() for t in io_vp],
                config=ttnn.ReaderConfigDescriptor(),
            )],
            semaphores=[], cbs=self._vp_cbs,
        )
        ttnn.generic_op(io_vp, pd)


    def _init_dev_ple_fuse(self, ple0):
        import struct
        import fl_plefuse
        self._ple_pkv_dl = fl_plefuse.build_pkv_dl(self.m)
        gk = (1.0 + ple0.nk.float()).reshape(1, HC, 1, H).expand(1, HC, 8, H)
        gq = (1.0 + ple0.nq.float()).reshape(1, HC, 1, H).expand(1, HC, 8, H)
        gc = (1.0 + ple0.nc.float()).reshape(1, HC, 1, H).expand(1, HC, 8, H)
        ws = [ple0.conv[:, k].float().reshape(1, HC, 1, H).expand(1, HC, 8, H) for k in range(4)]
        w_all = torch.cat([gk, gq, gc] + ws, dim=1).to(torch.bfloat16).contiguous()
        self._ple_w_all = ttnn.from_torch(
            w_all, dtype=ttnn.bfloat16, layout=TILE, device=self.dev, memory_config=DRAM, mesh_mapper=self._rep
        )
        self._pf_w64 = [ttnn.CoreCoord(i % 8, i // 8) for i in range(64)]
        self._pf_r4 = [ttnn.CoreCoord(8, s) for s in range(4)]
        self._pf_wcrs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
        self._pf_rcrs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3))])
        self._pf_acrs = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7)),
            ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(8, 3)),
        ])
        pw = [self.dev.worker_core_from_logical_core(c) for c in self._pf_w64]
        pr = [self.dev.worker_core_from_logical_core(c) for c in self._pf_r4]
        self._pf_rtw = ttnn.RuntimeArgs()
        for m, c in enumerate(self._pf_w64):
            rp = pr[m >> 4]
            self._pf_rtw[c.x][c.y] = [m, rp.x, rp.y]
        self._pf_rtr = ttnn.RuntimeArgs()
        for s, c in enumerate(self._pf_r4):
            coords = []
            for k in range(16):
                wp = pw[s * 16 + k]
                coords.extend([wp.x, wp.y])
            self._pf_rtr[c.x][c.y] = coords
        _bits = lambda x: struct.unpack("<I", struct.pack("<f", float(x)))[0]
        self._pf_invh = _bits(1.0 / H)
        self._pf_invsh = _bits(1.0 / math.sqrt(H))
        self._pf_epsb = _bits(EPS)
        cb = lambda i, n, fmt, page, crs: ttnn.CBDescriptor(
            total_size=page * n, core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
        )
        bf, f32 = ttnn.bfloat16, ttnn.float32
        wcrs, rcrs, acrs = self._pf_wcrs, self._pf_rcrs, self._pf_acrs
        self._pf_cbs = [
            cb(20, 1, f32, 4096, acrs),
            cb(21, 1, f32, 4096, acrs),
            cb(0, 4, bf, 2048, wcrs), cb(1, 4, bf, 2048, wcrs), cb(2, 4, bf, 2048, wcrs),
            cb(3, 4, bf, 2048, wcrs), cb(4, 4, bf, 2048, wcrs), cb(5, 4, bf, 2048, wcrs),
            cb(6, 4, bf, 2048, wcrs), cb(7, 4, bf, 2048, wcrs), cb(8, 4, bf, 2048, wcrs),
            cb(9, 4, bf, 2048, wcrs), cb(10, 4, bf, 2048, wcrs), cb(11, 4, bf, 2048, wcrs),
            cb(12, 4, bf, 2048, wcrs), cb(13, 1, bf, 2048, wcrs), cb(14, 3, f32, 4096, wcrs),
            cb(15, 2, bf, 2048, wcrs), cb(16, 1, f32, 4096, wcrs), cb(17, 2, bf, 2048, wcrs),
            cb(18, 4, bf, 2048, wcrs), cb(19, 4, bf, 2048, wcrs), cb(22, 4, bf, 2048, wcrs),
            cb(23, 4, bf, 2048, wcrs), cb(24, 4, bf, 2048, wcrs), cb(25, 4, bf, 2048, wcrs),
            cb(0, 3, f32, 4096, rcrs), cb(1, 1, bf, 2048, rcrs), cb(2, 1, f32, 4096, rcrs),
            cb(3, 1, bf, 2048, rcrs), cb(4, 1, f32, 4096, rcrs), cb(5, 1, f32, 4096, rcrs),
        ]
        self._pf_sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=acrs, initial_value=0) for i in range(4)]

    def _run_dev_ple_fused(self, h, pkv):
        io = [pkv, h, self._ple_w_all, self._ple_cbuf, self._ple_chist, self.ple_buf]
        acc6 = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        crta = [t.buffer_address() for t in io]
        cc_w = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cc_r = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        utd[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc_r.unpack_to_dest_mode = utd
        kd = lambda src, ct, rt, cfg, crs, cr=None: ttnn.KernelDescriptor(
            kernel_source=f"{_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=ct, runtime_args=rt,
            common_runtime_args=(cr if cr is not None else []), config=cfg)
        kernels = [
            kd("ple_r8_fused_worker_dm.cpp", [0] + acc6, self._pf_rtw, ttnn.ReaderConfigDescriptor(), self._pf_wcrs, crta),
            kd("ple_r8_fused_worker_dm.cpp", [1] + acc6, self._pf_rtw, ttnn.WriterConfigDescriptor(), self._pf_wcrs, crta),
            kd("ple_r8_fused_worker_compute.cpp", [], ttnn.RuntimeArgs(), cc_w, self._pf_wcrs),
            kd("ple_r8_fused_red_dm.cpp", [0, self._pf_invh, self._pf_invsh], self._pf_rtr, ttnn.ReaderConfigDescriptor(), self._pf_rcrs),
            kd("ple_r8_fused_red_dm.cpp", [1, self._pf_invh, self._pf_invsh], ttnn.RuntimeArgs(), ttnn.WriterConfigDescriptor(), self._pf_rcrs),
            kd("ple_r8_fused_red_compute.cpp", [self._pf_epsb], ttnn.RuntimeArgs(), cc_r, self._pf_rcrs),
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=self._pf_sems, cbs=self._pf_cbs))
        return self.ple_buf

    def _run_dev_ple(self, h):
        if getattr(self, "dev_ple_fuse", False):
            if getattr(self._ple_pkv_dl, "direct_mm", None) is not None:
                pkv = self._ple_pkv_dl(self.ple_emb)
                out = self._run_dev_ple_fused(h, pkv)
                del pkv
                return out
            xs = ttnn.to_memory_config(self.ple_emb, self._ple_pkv_dl.amc)
            pkv = ttnn.linear(
                xs, self._ple_pkv_dl.w,
                program_config=self._ple_pkv_dl.pcfg,
                memory_config=self._ple_pkv_dl.omc,
                compute_kernel_config=self._ple_pkv_dl.ckc,
            )
            out = self._run_dev_ple_fused(h, pkv)
            del xs, pkv
            return out
        pk = ttnn.matmul(self.ple_emb, self.m.ple_kp, compute_kernel_config=self.ckc, memory_config=L1)
        pv = ttnn.matmul(self.ple_emb, self.m.ple_vp, compute_kernel_config=self.ckc, memory_config=L1)
        pks = [ttnn.slice(pk, [0, 0, 0, s * H], [1, 1, self.R, (s + 1) * H], memory_config=L1) for s in range(HC)]
        pk4 = ttnn.concat(pks, dim=1, memory_config=L1)
        key = ttnn.multiply(ttnn.rms_norm(pk4, epsilon=EPS, memory_config=L1), self._ple_gk, memory_config=L1)
        q_ = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS, memory_config=L1), self._ple_gq, memory_config=L1)
        gg = ttnn.multiply(ttnn.sum(ttnn.multiply(key, q_, memory_config=L1), dim=3, keepdim=True, memory_config=L1),
                           1.0 / math.sqrt(H), memory_config=L1)
        gg = ttnn.multiply(ttnn.sign(gg, memory_config=L1),
                           ttnn.sqrt(ttnn.clamp(ttnn.abs(gg, memory_config=L1), min=1e-6, memory_config=L1), memory_config=L1),
                           memory_config=L1)
        gv = ttnn.multiply(ttnn.sigmoid(gg, memory_config=L1), pv, memory_config=L1)
        gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS, memory_config=L1), self._ple_gc, memory_config=L1)
        io_p = [self._ple_cbuf, gvn, self._ple_chist, self._ple_tap0, self._ple_tap1, self._ple_tap2]
        acc = [v for t in io_p for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/ple_r8_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64,
                compile_time_args=[0, 256, 0] + acc,
                runtime_args=self._rr64_tile4,
                common_runtime_args=[t.buffer_address() for t in io_p],
                config=ttnn.ReaderConfigDescriptor(),
            )],
            semaphores=[], cbs=self._ple_cb6,
        )
        ttnn.generic_op(io_p, pd)
        pw = self._ple_w
        conv = ttnn.add(
            ttnn.add(ttnn.multiply(self._ple_tap0, pw[0], memory_config=L1), ttnn.multiply(self._ple_tap1, pw[1], memory_config=L1), memory_config=L1),
            ttnn.add(ttnn.multiply(self._ple_tap2, pw[2], memory_config=L1), ttnn.multiply(gvn, pw[3], memory_config=L1), memory_config=L1),
            memory_config=L1,
        )
        out = ttnn.add(h, ttnn.add(gv, ttnn.silu(conv, memory_config=L1), memory_config=L1), memory_config=DRAM)
        del pk, pv, pks, pk4, key, q_, gg, gv, gvn, conv
        return out

    def _run_ple_commit(self, keep):
        rr = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores64):
            rr[c.x][c.y] = [i * 4, 4, keep]
        io_c = [self._ple_chist, self._ple_cbuf]
        acc = [v for t in io_c for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/ple_r8_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64,
                compile_time_args=[1, 256, 0] + acc,
                runtime_args=rr,
                common_runtime_args=[t.buffer_address() for t in io_c],
                config=ttnn.ReaderConfigDescriptor(),
                defines=[("PLE_COMMIT", "1")],
            )],
            semaphores=[], cbs=self._ple_cb2,
        )
        ttnn.generic_op(io_c, pd)

    def _run_final_head(self, h, prev_moe=None):
        import fl_hc
        hcf_fin = fl_hc.get(self.m.final, self.dev)
        if prev_moe is not None:
            hp, ivp, ymag = prev_moe
            use_fag = self.hc2_fuse_ag4 and hcf_fin.hc2_m8_opt and (len(ymag.shape) < 4 or int(ymag.shape[1]) == 1)
            fx, _ = hcf_fin.call_hc2_m8_inj(hp, ivp, ymag, write_h=False, compact_inj=True, l1_out=True, fuse_ar=(self.nd > 1), ag4=(self._ag4_fuse if use_fag else None))
        elif hcf_fin.hc2_m8:
            fx, _ = hcf_fin.call_hc2_m8(h, compact_inj=True, l1_out=True)
        else:
            fx, _ = gr_rows(self.m.final, h)
        fx_l1 = fx if fx.memory_config().buffer_type == ttnn.BufferType.L1 else ttnn.to_memory_config(fx, L1)
        v_loc = min(C_.VOCAB, self.lmh.V)
        if self._ver_topk > 0:
            self.lmh(fx_l1, amax=self.amax8, valid=v_loc, rows=self.R, topk=self._ver_topk, noout=True)
        else:
            self.lmh(fx_l1, amax=self.amax8, valid=v_loc, rows=self.R, noout=True, af=88)
        if self.amax8_ag is not None:
            if self._ag4 is not None:
                self._ag4.ag_small_rm(self.amax8, self.amax8_ag)
            else:
                mc = self.m.mc
                ag_out = ttnn.experimental.all_gather_async(
                    self.amax8, persistent_output_buffer=self.amax8_ag, dim=1,
                    multi_device_global_semaphore=mc.ccl.get_and_cycle_ag_semaphore_handles(mc.tp_axis),
                    num_links=mc._ccl_links(), cluster_axis=mc.tp_axis,
                    topology=mc._ccl_topo(), memory_config=DRAM,
                    barrier_semaphore=mc.ccl.get_and_cycle_barrier_semaphore_handle(mc.tp_axis),
                )
                if ag_out.buffer_address() != self.amax8_ag.buffer_address():
                    ttnn.copy(ag_out, self.amax8_ag)

    def _run_unified(self):
        if self.ver_prep:
            self._run_ver_prep()
        h, pend = self.h_in, None
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_moe=pend, flush_moe=(L == self.ple_layer - 1))
        h = self._run_dev_ple(h)
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_moe=pend, flush_moe=False)
        self._run_final_head(h, prev_moe=pend)

    def _run_seg0(self):
        if self.ver_prep:
            self._run_ver_prep()
        h, pend = self.h_in, None
        end0 = self.ple_layer if self.ple_layer > 0 else 0
        for L in range(end0):
            h, pend = self._run_layer(L, h, prev_moe=pend, flush_moe=(L == end0 - 1))
        if self.ple_layer > 0:
            pk = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.m.ple_kp, compute_kernel_config=self.ckc), RM)
            pv = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.m.ple_vp, compute_kernel_config=self.ckc), RM)
            hrm = ttnn.to_layout(ttnn.permute(h, (0, 2, 1, 3)), RM)
            ttnn.copy(pk, self.ple_pk)
            ttnn.copy(pv, self.ple_pv)
            ttnn.copy(hrm, self.ple_hrm)

    def _run_seg1(self):
        h, pend = (self.ple_buf if self.ple_layer > 0 else self.h_in), None
        start1 = self.ple_layer if self.ple_layer > 0 else 0
        for L in range(start1, C_.NL):
            h, pend = self._run_layer(L, h, prev_moe=pend, flush_moe=False)
        self._run_final_head(h, prev_moe=pend)

    def _host_ple(self):
        ple = self.m.ples[0]
        hy = self.mc.host0(self.ple_hrm).float().reshape(self.R, HC * H)
        pk = self.mc.host0(self.ple_pk).float().reshape(self.R, -1)
        pv = self.mc.host0(self.ple_pv).float().reshape(self.R, -1)
        ds, snaps = [], []
        for r in range(self.R):
            ds.append(ple.finish(pk[r], pv[r], hy[r]))
            if r < self.R - 1:
                snaps.append((len(ple.hist) - (self.R - 1 - r), ple.cbuf.clone()))
        self._ple_snaps = snaps
        rows = [(hy[r].to(torch.bfloat16).float() + d).to(torch.bfloat16) for r, d in enumerate(ds)]
        hn = torch.stack(rows).view(1, self.R, HC, H).permute(0, 2, 1, 3).contiguous()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(hn, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.ple_buf)

    def release_step_traces(self):
        for attr in ("_tid_all", "_tid0", "_tid1"):
            tid = getattr(self, attr, None)
            if tid is not None:
                ttnn.release_trace(self.dev, tid)
                setattr(self, attr, None)

    def capture_commit_traces_once(self, warm_eager=False):
        if self._tid_commit:
            return
        if warm_eager:
            for keep_w in range(1, self.R + 1):
                self._run_commit_ops(keep_w)
            ttnn.synchronize_device(self.dev)
        for keep in range(1, self.R + 1):
            tid_c = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_commit_ops(keep)
            ttnn.end_trace_capture(self.dev, tid_c, cq_id=0)
            self._tid_commit[keep] = tid_c
        ttnn.synchronize_device(self.dev)

    def set_long_depth_and_recapture(self, depth_pos, sample_tok=0):
        """Set depth-scoped QSA indexer chunk_start_idx for depth_pos and capture fresh trace."""
        nb_cap = (((int(depth_pos) + 256) // 4 + 31) // 32) * 32
        for lay in self.m.layers:
            if lay["type"] != "linear_attention":
                qmix = lay["mix"]
                qmix._score_nb_override = min(nb_cap, qmix.nb + qmix.kpad - 32)
                if getattr(qmix, "_long_bf8", None) is not None:
                    qmix._long_bf8.set_depth_cap(depth_pos)
        self.release_step_traces()
        from flash_qsa import bump_views
        p_save = int(self.m.pos[0])
        ple_h_save = len(self.m.ples[0].hist) if self.ple_layer > 0 else 0
        bump_views(self.st_long)
        self.step([sample_tok] * self.R, trace=False)
        self.m.pos[0] = p_save
        if self.ple_layer > 0:
            self.m.ples[0].hist = self.m.ples[0].hist[:ple_h_save]
        ttnn.synchronize_device(self.dev)
        bump_views(self.st_long)
        if self.dev_ple:
            self._tid_all = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_unified()
            ttnn.end_trace_capture(self.dev, self._tid_all, cq_id=0)
        else:
            self._tid0 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg0()
            ttnn.end_trace_capture(self.dev, self._tid0, cq_id=0)
            self._tid1 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg1()
            ttnn.end_trace_capture(self.dev, self._tid1, cq_id=0)
        self.capture_commit_traces_once(warm_eager=False)
        ttnn.synchronize_device(self.dev)

    def warmup_and_capture(self, sample_tok=0):
        """Eager warm-up of verify + commit + 1-shot trace capture (call BEFORE real prompt/decode)."""
        self.m.reset(0)
        self.sync_after_prefill(0)
        self.step([sample_tok] * self.R, trace=False)
        self.commit(1, trace=False)
        ttnn.synchronize_device(self.dev)
        if self.dev_ple:
            self._tid_all = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_unified()
            ttnn.end_trace_capture(self.dev, self._tid_all, cq_id=0)
        else:
            self._tid0 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg0()
            ttnn.end_trace_capture(self.dev, self._tid0, cq_id=0)
            self._tid1 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg1()
            ttnn.end_trace_capture(self.dev, self._tid1, cq_id=0)
        for keep in range(1, self.R + 1):
            tid_c = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_commit_ops(keep)
            ttnn.end_trace_capture(self.dev, tid_c, cq_id=0)
            self._tid_commit[keep] = tid_c
        ttnn.synchronize_device(self.dev)
        self.m.reset(0)

    def step(self, tokens, trace=True, dbg=False):
        """Verify R=8 tokens at current model pos p0..p0+7. Returns list[int] of 8 greedy next token IDs."""
        mdl = self.m
        p0 = mdl.pos[0]
        self._last_p0 = p0

        if self.ver_prep:
            if self.long_ctx:
                if self._long_bf8:
                    import fl_long_bf8_hooks
                    fl_long_bf8_hooks.prepare_model_step(mdl, [p0 + r for r in range(self.R)], R=self.R)
                else:
                    for r in range(self.R):
                        self.st_long[r].prepare(p0 + r)
            if self.fast_io:
                if self._emb_u16 is not None:
                    self._vp_erm_u16[:] = self._emb_u16[tokens]
                else:
                    erm_h = self._vp_erm_h
                    emb_tbl = mdl.embed
                    for r, t in enumerate(tokens):
                        erm_h[0, 0, r] = emb_tbl[t]
                if self.ple_layer > 0:
                    ple = mdl.ples[0]
                    self._ple_hist_len = len(ple.hist)
                    if self.ple_fast:
                        ple.embed_batch_into_u16(tokens, self._vp_prm_u16)
                    else:
                        self._vp_prm_h[0, 0].copy_(ple.embed_rows_batch(tokens).to(torch.bfloat16))
                self._vp_p0_h[0, 0, 0, 0] = p0
                ttnn.copy_host_to_device_tensor(self._vp_pack_mt, self._vp_pack)
            elif self.ple_fast:
                erm_h = self._vp_erm_h
                emb_tbl = mdl.embed
                for r, t in enumerate(tokens):
                    erm_h[0, 0, r] = emb_tbl[t]
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(erm_h, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self._vp_erm)
                if self.ple_layer > 0:
                    ple = mdl.ples[0]
                    self._ple_hist_len = len(ple.hist)
                    ple.embed_batch_into_u16(tokens, self._vp_prm_u16)
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._vp_prm_h, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self._vp_prm)
                self._vp_p0_h[0, 0, 0, 0] = p0
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._vp_p0_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._vp_p0)
            else:
                e_rm = torch.stack([mdl.embed[t] for t in tokens]).view(1, 1, self.R, H).contiguous().to(torch.bfloat16)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(e_rm, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self._vp_erm)
                if self.ple_layer > 0:
                    ple = mdl.ples[0]
                    self._ple_hist_len = len(ple.hist)
                    emb = ple.embed_rows_batch(tokens).view(1, 1, self.R, H).contiguous().to(torch.bfloat16)
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep), self._vp_prm)
                self._vp_p0_h[0, 0, 0, 0] = p0
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._vp_p0_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._vp_p0)
        else:
            if self.long_ctx:
                if os.environ.get("Q4_LONG_BF8", "0") == "1":
                    import fl_long_bf8_hooks
                    fl_long_bf8_hooks.prepare_model_step(mdl, [p0 + r for r in range(self.R)], R=self.R)
                else:
                    for r in range(self.R):
                        self.st_long[r].prepare(p0 + r)
            else:
                self.st8.prepare(p0)
            e = torch.stack([mdl.embed[t] for t in tokens]).view(1, 1, self.R, H).expand(1, HC, self.R, H).contiguous().to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.h_in)
            if self.ple_layer > 0:
                ple = mdl.ples[0]
                self._ple_hist_len = len(ple.hist)
                emb = ple.embed_rows_batch(tokens).view(1, 1, self.R, H).to(torch.bfloat16)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.ple_emb)

        if self.dev_ple:
            if dbg:
                print(f"[df2-dbg] verify: prep OK (p0={p0}), running unified trace (trace={trace})...", flush=True)
            if trace and self._tid_all is not None:
                ttnn.execute_trace(self.dev, self._tid_all, cq_id=0, blocking=self._ver_blk)
            else:
                self._run_unified()
                ttnn.synchronize_device(self.dev)
        else:
            if dbg:
                print(f"[df2-dbg] verify: prep OK (p0={p0}), running tid0 (trace={trace})...", flush=True)
            if trace and self._tid0 is not None:
                ttnn.execute_trace(self.dev, self._tid0, cq_id=0, blocking=(self.ple_layer > 0))
                if dbg:
                    print(f"[df2-dbg] verify: tid0 OK, running _host_ple...", flush=True)
                if self.ple_layer > 0:
                    self._host_ple()
                if dbg:
                    print(f"[df2-dbg] verify: _host_ple OK, running tid1...", flush=True)
                ttnn.execute_trace(self.dev, self._tid1, cq_id=0, blocking=self._ver_blk)
                if dbg:
                    print(f"[df2-dbg] verify: tid1 OK, reading amax8...", flush=True)
            else:
                self._run_seg0()
                if self.ple_layer > 0:
                    ttnn.synchronize_device(self.dev)
                    self._host_ple()
                self._run_seg1()
                ttnn.synchronize_device(self.dev)

        tk = self._ver_topk
        if tk > 0:
            if self.amax8_ag is not None:
                dt_am = self._amax8_ag_c0 if self._amax8_ag_c0 is not None else ttnn.get_device_tensors(self.amax8_ag)[0]
                a = ttnn.to_torch(dt_am).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.R, 2 * tk)
            else:
                am_dts = ttnn.get_device_tensors(self.amax8)
                a = np.stack(
                    [ttnn.to_torch(dt).view(torch.int32).numpy().view(np.uint32).reshape(self.R, 2 * tk) for dt in am_dts],
                    axis=0,
                )
            vals_list = []
            ids_list = []
            for c_ in range(self.nd):
                vc = a[c_, :, :tk].view(np.float32).copy()
                rc = a[c_, :, tk:2 * tk]
                ic = rc.astype(np.int64) + c_ * self.lmh.V
                bad = (rc == 0xFFFFFFFF) | (ic >= C_.VOCAB)
                if np.any(bad):
                    vc[bad] = -1e30
                    ic[bad] = 0
                vals_list.append(vc)
                ids_list.append(ic)
            vals_all = np.concatenate(vals_list, axis=1)
            ids_all = np.concatenate(ids_list, axis=1)
            self._last_topk = (vals_all, ids_all)
            best_i = np.argmax(vals_all, axis=1)
            v_ids = ids_all[self._r_idx, best_i].tolist()
        elif self.amax8_ag is not None:
            dt_am = self._amax8_ag_c0 if self._amax8_ag_c0 is not None else ttnn.get_device_tensors(self.amax8_ag)[0]
            a = ttnn.to_torch(dt_am).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.R, 16)
            best_c = np.argmax(a[:, :, 0], axis=0)
            v_ids = (a[best_c, self._r_idx, 1].astype(np.int64) + best_c * self.lmh.V).tolist()
        else:
            am_dts = ttnn.get_device_tensors(self.amax8)
            if len(am_dts) == 1:
                v_ids = ttnn.to_torch(am_dts[0]).reshape(self.R, 16)[:, 1].to(torch.int64).tolist()
            else:
                import numpy as _np
                a0 = ttnn.to_torch(am_dts[0]).view(torch.int32).numpy().view(_np.uint32).reshape(self.R, 16)
                best_k = a0[:, 0].copy()
                best_id = a0[:, 1].astype(_np.int64)
                for c_ in range(1, len(am_dts)):
                    ac = ttnn.to_torch(am_dts[c_]).view(torch.int32).numpy().view(_np.uint32).reshape(self.R, 16)
                    better = ac[:, 0] > best_k
                    best_k = _np.where(better, ac[:, 0], best_k)
                    best_id = _np.where(better, ac[:, 1].astype(_np.int64) + c_ * self.lmh.V, best_id)
                v_ids = best_id.tolist()
        if dbg:
            print(f"[df2-dbg] verify: amax8 OK v_ids={v_ids}", flush=True)
        return v_ids

    def _run_commit_all30(self, keep):
        layers = list(self.gch5.keys())
        g0 = self.gch5[layers[0]]
        NV, CS, T = g0.Nv, g0.CS, len(self.gdn_bufs[layers[0]])
        NC = 4 // CS
        n = NV * CS
        cores = [ttnn.CoreCoord(i % g0.grid.x, i // g0.grid.x) for i in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, g0.grid, True)
        ch0 = self.conv_hist[layers[0]]
        cp0 = self.conv_pk[layers[0]]
        bs0 = self.gdn_bufs[layers[0]][keep - 1]
        rc0 = self.m.layers[layers[0]]["states"][0][0]
        acc = [v for t in (ch0, cp0, bs0, rc0) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ct0 = [0, NV, CS, T, len(layers)] + acc
        ct1 = [1, NV, CS, T, len(layers)] + acc
        rr = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i, i // CS, i % CS]
        crta = [keep]
        for L in layers:
            rec = self.m.layers[L]["states"][0][0]
            crta.extend([
                self.conv_hist[L].buffer_address(),
                self.conv_pk[L].buffer_address(),
                self.gdn_bufs[L][keep - 1].buffer_address(),
                rec.buffer_address(),
            ])
        cbs = [
            ttnn.CBDescriptor(total_size=4 * 3072, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=3072)]),
            ttnn.CBDescriptor(total_size=4 * 4 * NC * 2048, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)]),
        ]
        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=f"{_KDIR}/gdn_commit_all_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=ct0, runtime_args=rr,
                    common_runtime_args=crta, config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{_KDIR}/gdn_commit_all_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs, compile_time_args=ct1, runtime_args=rr,
                    common_runtime_args=crta, config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([ch0, cp0, bs0, rc0], pd)

    def _run_commit_ops(self, keep):
        if self.gdn_commit_fuse:
            self._run_commit_all30(keep)
        else:
            for L, gch in self.gch5.items():
                rec = self.m.layers[L]["states"][0][0]
                gch.commit(self.conv_hist[L], self.conv_pk[L], self.gdn_bufs[L], rec, keep)
        if self.dev_ple:
            self._run_ple_commit(keep)

    def _update_host_commit(self, keep):
        if self.ple_layer > 0:
            ple = self.m.ples[0]
            if self.dev_ple:
                del ple.hist[self._ple_hist_len + keep:]
            elif keep < self.R:
                n, cb = self._ple_snaps[keep - 1]
                del ple.hist[n:]
                ple.cbuf = cb
        new_pos = self._last_p0 + keep
        self.m.pos[0] = new_pos
        for lay in self.m.layers:
            if lay["type"] != "linear_attention":
                lay["mix"].pos[0] = new_pos

    def commit(self, keep, trace=True):
        """Commit `keep` (1..8) accepted rows: GDN state+conv_pk commit (1 trace!), PLE rollback, pos advance."""
        assert 1 <= keep <= self.R, (keep, self.R)
        if trace and keep in self._tid_commit:
            ttnn.execute_trace(self.dev, self._tid_commit[keep], cq_id=0, blocking=False)
        else:
            self._run_commit_ops(keep)
        self._update_host_commit(keep)

    def get_taps8(self):
        """Concatenate the 5 captured tap buffers [1,1,8,H] -> [1,1,8,5*H] on device."""
        return ttnn.concat(self.tap_bufs, dim=3)


class DF2SpecEngine:
    """Complete DFlash2 speculative decode driver on 1 card (prefill + traced draft + traced R=8 verify)."""

    def __init__(self, model, dec1, ckpt_path="/models/df2/model.safetensors",
                 maxc=None, draft_head="bf4", gdn_hifi2=None):
        from df2_fast_opt import FastDFlash2Runner
        from ink_lmh import LMHead
        self.m = model
        self.dec1 = dec1
        self.dev = model.mc.mesh
        self.maxc = maxc or int(os.environ.get("DF2_MAXC", "512"))
        lmh_ver = dec1.lmh_ink

        if draft_head == "bf8":
            hdts = ttnn.get_device_tensors(model.head)
            if len(hdts) == 1:
                hw = ttnn.to_torch(hdts[0])
                H_, V_ = int(hw.shape[0]), int(hw.shape[-1])
                hn8 = ttnn.from_torch(LMHead.nmajor(hw), dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev,
                                      memory_config=DRAM)
                del hw
            else:
                parts = []
                for dt in hdts:
                    hw = ttnn.to_torch(dt)
                    H_, V_ = int(hw.shape[0]), int(hw.shape[-1])
                    parts.append(LMHead.nmajor(hw).unsqueeze(0))
                    del hw
                hn8 = ttnn.from_torch(torch.cat(parts, dim=0), dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev,
                                      mesh_mapper=ttnn.ShardTensorToMesh(self.dev, dim=0), memory_config=DRAM)
                del parts
            lmh_dft = LMHead(self.dev, hn8, H_, V_, bk=4)
        else:
            lmh_dft = lmh_ver

        if gdn_hifi2 is None:
            gdn_hifi2 = os.environ.get("Q4_GDN5C_HIFI2", "0") == "1"
        self.verify = DF2Verify(model, lmh_ver, R=8, gdn_hifi2=gdn_hifi2)
        self.drafter = FastDFlash2Runner(self.dev, lmh_dft, vocab_real=C_.VOCAB,
                                         ckpt_path=ckpt_path, maxc=self.maxc, mc=model.mc)
        self.fast_io = os.environ.get("Q4_TP4_FAST_IO", "0") == "1"
        self._tid_post = {}
        self._warmed = False

    def warmup(self, sample_tok=0):
        if self._warmed:
            return
        # 1. Warm up eager dec1.step (allocates DPOS/DEMB/M=1 persistent bufs) & build_ctx_kv BEFORE any trace capture!
        self.m.reset(0)
        self.dec1.step(0, int(sample_tok), trace=False)
        ttnn.synchronize_device(self.dev)
        self.drafter.load_prompt_taps(torch.zeros(1, 1, 1, 5 * H, dtype=torch.bfloat16), 1)
        self.m.reset(0)
        # 2. Warm up + capture verify and drafter traces
        self.verify.warmup_and_capture(sample_tok=sample_tok)
        self.drafter.warmup_and_capture(tap_bufs=self.verify.tap_bufs)
        if self.fast_io and self.drafter._tid_app is not None:
            for keep in range(1, self.verify.R + 1):
                tid_p = ttnn.begin_trace_capture(self.dev, cq_id=0)
                self.verify._run_commit_ops(keep)
                self.drafter._run_append_body(self.verify.tap_bufs)
                ttnn.end_trace_capture(self.dev, tid_p, cq_id=0)
                self._tid_post[keep] = tid_p
            ttnn.synchronize_device(self.dev)
        # 3. Verify 1 full traced smoke cycle (draft -> verify -> commit -> append_ctx) right now!
        self.m.reset(0)
        self.verify.sync_after_prefill(0)
        prop_w = self.drafter.draft(int(sample_tok), 1, self.m.embed, trace=True)
        v_w = self.verify.step([int(sample_tok)] + prop_w, trace=True)
        if self.fast_io and self._tid_post:
            self.drafter.prepare_append_host(1, 1)
            ttnn.execute_trace(self.dev, self._tid_post[1], cq_id=0, blocking=False)
            self.verify._update_host_commit(1)
        else:
            self.verify.commit(1, trace=True)
            self.drafter.append_ctx(self.verify.tap_bufs, 1, 1, trace=True)
        ttnn.synchronize_device(self.dev)
        self.m.reset(0)
        self.drafter.reset_ctx()
        print(f"[df2] traced smoke cycle OK (prop0={prop_w[0]} v0={v_w[0]})", flush=True)
        self._warmed = True

    def prefill_with_taps(self, ids, dbg=False):
        """Run prompt prefill via dec1 while capturing DFlash2 tap rows at layers (20,24,28,32,36)."""
        mdl = self.m
        mdl.reset(0)
        import fl_hc
        tap_rows = [[] for _ in TAP_LAYERS]
        orig_cls = {}
        for idx, L in enumerate(TAP_LAYERS):
            gr = mdl.layers[L]["gra"]
            hcf = fl_hc.get(gr, self.dev)
            base_cls = hcf.__class__
            orig_cls[L] = (hcf, base_cls)
            lst = tap_rows[idx]

            class _TapHCF(base_cls):
                def _rec_tap(self_h, fn, *a, _lst=lst, **kw):
                    if getattr(self_h, "_in_tap", False):
                        return fn(*a, **kw)
                    self_h._in_tap = True
                    try:
                        res = fn(*a, **kw)
                        _lst.append(ttnn.to_torch(ttnn.get_device_tensors(res[0])[0]).to(torch.bfloat16).reshape(1, 1, 1, H))
                        return res
                    finally:
                        self_h._in_tap = False

                def __call__(self_h, *a, **kw):
                    return self_h._rec_tap(super().__call__, *a, **kw)

                def call_hc2(self_h, *a, **kw):
                    return self_h._rec_tap(super().call_hc2, *a, **kw)

                def call_hc2_inj(self_h, *a, **kw):
                    return self_h._rec_tap(super().call_hc2_inj, *a, **kw)

            hcf.__class__ = _TapHCF

        try:
            lg = None
            for t in ids:
                lg = self.dec1.step(0, int(t), trace=False)
        finally:
            for L, (hcf, base_cls) in orig_cls.items():
                hcf.__class__ = base_cls

        f = lg.reshape(-1)
        y0 = int(f[0]) if f.numel() == 1 else int(f.argmax())
        P = len(ids)
        assert all(len(r) == P for r in tap_rows), [len(r) for r in tap_rows]
        if dbg:
            print(f"[df2-dbg] prefill {P} toks done -> y0={y0}, syncing states+taps...", flush=True)
        taps_h = torch.cat([torch.cat(r, dim=2) for r in tap_rows], dim=3).contiguous()  # [1, 1, P, 5*H]
        self.verify.sync_after_prefill(0)
        self.drafter.load_prompt_taps(taps_h, P)
        if dbg:
            print(f"[df2-dbg] sync_after_prefill + load_prompt_taps OK!", flush=True)
        return y0

    def generate(self, ids, max_new=128, trace=True, dbg=False):
        """Generate up to max_new tokens using traced DFlash2 draft + R=8 verify. Returns (tokens, stats)."""
        stop = set(C_.STOP)
        if trace and not self._warmed:
            self.warmup(sample_tok=int(ids[0]))

        t_pre0 = time.perf_counter()
        anchor = self.prefill_with_taps(ids, dbg=dbg)
        t_pre = time.perf_counter() - t_pre0

        out = [anchor]
        L = len(ids)
        steps = 0
        accepted_total = 0
        t_draft = t_verify = t_commit = t_ctx = 0.0
        t_dec0 = time.perf_counter()

        while len(out) < max_new and anchor not in stop and L + 8 < self.maxc:
            d0 = dbg and steps == 0
            if d0:
                print(f"[df2-dbg] s0: before draft(anchor={anchor}, L={L})", flush=True)
            td0 = time.perf_counter()
            prop = self.drafter.draft(anchor, L, self.m.embed, trace=trace, dbg=d0)
            t_draft += time.perf_counter() - td0
            if d0:
                print(f"[df2-dbg] s0: draft OK prop={prop}", flush=True)

            tv0 = time.perf_counter()
            v_ids = self.verify.step([anchor] + prop, trace=trace, dbg=d0)
            t_verify += time.perf_counter() - tv0

            acc = 0
            for j in range(7):
                if prop[j] != v_ids[j]:
                    break
                acc += 1
            keep = acc + 1
            emitted = v_ids[:keep]

            if self.fast_io and trace and self._tid_post:
                tc0 = time.perf_counter()
                self.drafter.prepare_append_host(L, keep)
                ttnn.execute_trace(self.dev, self._tid_post[keep], cq_id=0, blocking=False)
                self.verify._update_host_commit(keep)
                t_commit += time.perf_counter() - tc0
            else:
                if d0:
                    print(f"[df2-dbg] s0: before commit(keep={keep})", flush=True)
                tc0 = time.perf_counter()
                self.verify.commit(keep, trace=trace)
                t_commit += time.perf_counter() - tc0

                if d0:
                    print(f"[df2-dbg] s0: commit OK, before append_ctx(L={L}, keep={keep})", flush=True)
                tx0 = time.perf_counter()
                self.drafter.append_ctx(self.verify.tap_bufs, L, keep, trace=trace)
                t_ctx += time.perf_counter() - tx0

            if dbg and steps < 3:
                print(f"[df2-dbg] step {steps}: L={L} keep={keep} anchor={anchor} prop={prop[:3]} v={v_ids[:3]}", flush=True)

            steps += 1
            accepted_total += keep
            L += keep
            for tok in emitted:
                out.append(int(tok))
                if tok in stop or len(out) >= max_new:
                    break
            anchor = int(v_ids[acc])
            if any(t in stop for t in emitted):
                break

        t_dec = time.perf_counter() - t_dec0
        n_gen = max(0, len(out) - 1)
        stats = dict(
            prefill_s=round(t_pre, 3),
            decode_s=round(t_dec, 3),
            gen_tokens=len(out),
            steps=steps,
            AL=round(accepted_total / max(1, steps), 3),
            tok_s=round(n_gen / max(t_dec, 1e-9), 2),
            ms_per_step=round(t_dec / max(1, steps) * 1e3, 2),
            draft_ms=round(t_draft / max(1, steps) * 1e3, 2),
            verify_ms=round(t_verify / max(1, steps) * 1e3, 2),
            commit_ms=round(t_commit / max(1, steps) * 1e3, 2),
            ctx_append_ms=round(t_ctx / max(1, steps) * 1e3, 2),
        )
        return out, stats
