# SPDX-License-Identifier: Apache-2.0
"""Q4_TP4_BATCH32=1 (default OFF): ND=4 Plain B=16/32, R=1 (M=16/32) Batched Decode Engine.

Adapts the M<=32 Tensix-tile batched architecture from df2_batched_b4.py to ND=4 autoregressive
plain decode (B in {16, 32} concurrent sessions x R=1 token = 16 or 32 rows in 1 Tensix tile):
  - HC: FUSE_INJ=4 in hc2m32_worker_{dm,compute}.cpp + fl_hc.py (4-shard AllGather sum fused)
  - GDN: GDNChain6BatchTurbo(B=16|32, R=1) with 0.00 ms lazy-commit (Q4_GDN6C_TURBO=1) or GDNChain6Batch
  - QSA: QSAPagedVerifyB4(B=16|32, R=1) with qs=min(4, max(1, NH//2))=2 (64-B aligned DRAM q_dec)
         backed by DevicePagedKVPool (supports >8k zero-fallback tile32 prefill capture via c//2 KV mapping!)
  - MoE: Route8Verify(M=16|32, K=8) + TPShared + ExpertMMV_BF4BF8(tp_moe=4/ep_n=1 or ep_n=4)
  - LMHead: ink_lmh(rows=16|32, amax=amax32, noout=True) + RingAG4.ag_small_rm (1024/2048 B) -> Card-0 L1 D2H
"""
import math
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

import paged_kv_pool as pkv

ENABLED = os.environ.get("Q4_TP4_BATCH32", "0") == "1"
_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


class TP4PlainBatchVerify:
    """Traced B=16|32 x R=1 (M=16|32) Batched Decode Runner on ND=4 (or ND=1/2)."""

    def __init__(
        self,
        model,
        lmh,
        kv_mgr: pkv.PagedKVManager,
        kv_pool: pkv.DevicePagedKVPool,
        B: int = 32,
        R: int = 1,
        max_blocks_per_seq: int = 128,
        gdn_hifi2: bool = True,
    ):
        import ttnn
        import flash_cfg as C_
        from flash_card import H, HC, E, K, ckc
        from flash_tp import HostPLE
        import fl_inproj, fl_dram, fl_hc, fl_qsafuse, fl_bf4bf8
        import fl_qsa_paged_b4, fl_gdnq6c_batch, fl_gdnq6c_batch_turbo

        _wrap = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsfp4", "wrapper")
        if _wrap not in sys.path:
            sys.path.insert(0, _wrap)
        import ink_emmv_q4 as emq4

        assert B in (16, 32) and R == 1 and (B * R) in (16, 32) and C_.ND in (1, 2, 4), (B, R, C_.ND)
        self.m = mdl = model
        self.mc = model.mc
        self.dev = dev = model.mc.mesh
        self.nd = C_.ND
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self.lmh = lmh
        self.kv_mgr = kv_mgr
        self.kv_pool = kv_pool
        self.B = B
        self.R = R
        self.M = B * R
        self.max_blocks_per_seq = max_blocks_per_seq
        self.ckc = ckc()
        self.ple_layer = C_.PLE_LAYERS[0] if C_.PLE_LAYERS else 0
        self.use_gdn_turbo = os.environ.get("Q4_GDN6C_TURBO", "1") == "1"
        assert self.use_gdn_turbo, "TP4PlainBatchVerify requires Q4_GDN6C_TURBO=1 (GDNChain6BatchTurbo with R=1)"
        # ple_b4_dm.cpp hardcodes R_S = 32 / B_S (requires B * R == 32), so DevPLE only runs at M == 32
        self.dev_ple = (self.ple_layer > 0) and (os.environ.get("Q4_DF2_B4_DEV_PLE", "0") == "1") and (self.M == 32)

        fl_inproj.build_all(mdl)
        fl_dram.build_opds(mdl)
        if not any(getattr(lay.get("mix"), "wod", None) is not None for lay in mdl.layers if lay["type"] == "full_attention"):
            fl_dram.build_wodram(mdl)
        if not any(getattr(lay.get("mix"), "qsafuse", None) is not None for lay in mdl.layers if lay["type"] == "full_attention"):
            fl_qsafuse.build_all(mdl)

        for lay in mdl.layers:
            for k in ("gra", "grm"):
                if k in lay:
                    fl_hc.get(lay[k], dev)
        fl_hc.get(mdl.final, dev)

        # QSA layers (0..9) -> QSAPagedVerifyB4(B=32, R=1) with qs=2 on ND=4
        self.qsa_b4 = {}
        self.qsa_idx_map = {}
        qsa_i = 0
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "full_attention":
                qf = lay["mix"].qsafuse
                self.qsa_b4[L] = fl_qsa_paged_b4.QSAPagedVerifyB4(
                    qf, kv_pool.k_pool[qsa_i], kv_pool.v_pool[qsa_i],
                    B=B, R=R, block_size=kv_mgr.block_size,
                )
                self.qsa_idx_map[L] = qsa_i
                qsa_i += 1
        self.step_b4 = fl_qsa_paged_b4.QSAPagedStepB4(
            dev, (mdl.cos_all, mdl.sin_all), B=B, R=R, max_blocks_per_seq=max_blocks_per_seq,
        )

        # GDN layers (0..29) -> GDNChain6BatchTurbo(B=32, R=1)
        self.gdn_b4 = {}
        self.gdn_idx_map = {}
        self.gdn_turbo_st = {}
        self.gdn_meta = fl_gdnq6c_batch_turbo.GDNBatchMeta(dev, B=B) if (self.use_gdn_turbo or self.dev_ple) else None
        gdn_i = 0
        for L, lay in enumerate(mdl.layers):
            if lay["type"] == "linear_attention":
                if self.use_gdn_turbo:
                    g = fl_gdnq6c_batch_turbo.GDNChain6BatchTurbo(lay["gq"], hifi2=gdn_hifi2)
                    self.gdn_b4[L] = g
                    self.gdn_turbo_st[L] = fl_gdnq6c_batch_turbo.GDNBatchTurboState(dev, B=B, Nv=g.Nv, R=R)
                else:
                    self.gdn_b4[L] = fl_gdnq6c_batch.GDNChain6Batch(lay["gq"], hifi2=gdn_hifi2)
                self.gdn_idx_map[L] = gdn_i
                gdn_i += 1

        # MoE: Route8Verify(M=32, K=8) + TPShared + ExpertMMV_BF4BF8 (matches pool's TP_MOE / EP config!)
        self.rt8v = emq4.Route8Verify(dev, M=self.M, K=K, E_routed=E)
        self._rt_cfg = emq4.fast_router_mm_cfg(n_cols=E, k_dim=H, m_tiles=1)
        tp_moe = 4 if (fl_bf4bf8.TP_MOE and self.nd == 4) else 1
        eff_ep = 1 if tp_moe > 1 else self.nd
        self.emmv_bf = fl_bf4bf8.get_runner(dev, ep_n=eff_ep, k=K, tp_moe=tp_moe)

        self.ples = [HostPLE(self.ple_layer) for _ in range(B)] if self.ple_layer > 0 else []
        self._ple_pre = [None] * B
        self._ple_hist_lens = [0] * B
        self._ple_u16 = [torch.zeros(self.R, H, dtype=torch.bfloat16) for _ in range(B)]
        self._ple_u16_np = [t.view(torch.uint16).numpy() for t in self._ple_u16]

        DRAM, TILE, RM = ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        self.h_in = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_pk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, int(mdl.ple_kp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_pv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, int(mdl.ple_vp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_h_tile = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.amax32 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, 16]), ttnn.uint32, RM, dev, DRAM)

        self.small_ccl = (
            self.nd == 4
            and os.environ.get("Q4_TP4_SMALL_CCL", "1") == "1"
            and os.environ.get("Q4_TP4_FAST_CCL", "1") == "1"
        )
        if self.small_ccl:
            self._ag4 = self.mc._get_ring_ag4()
            self.amax32_ag = self._ag4.alloc_small_out_l1(dev, self.M, 16, ttnn.uint32)
            self._amax32_ag_c0 = ttnn.get_device_tensors(self.amax32_ag)[0]
        else:
            self._ag4 = None
            self.amax32_ag = None
            self._amax32_ag_c0 = None

        if self.dev_ple:
            g = dev.compute_with_storage_grid_size()
            cores64 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
            self._crs64 = ttnn.num_cores_to_corerangeset(64, g, True)
            self._rr64_tile4 = ttnn.RuntimeArgs()
            for i, c in enumerate(cores64):
                self._rr64_tile4[c.x][c.y] = [i * 4, 4]
            ple0 = mdl.ples[0]
            rep_t = lambda t: ttnn.from_torch(t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=TILE, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._ple_gk = rep_t((1.0 + ple0.nk.float()).reshape(1, HC, 1, H))
            self._ple_gq = rep_t((1.0 + ple0.nq.float()).reshape(1, HC, 1, H))
            self._ple_gc = rep_t((1.0 + ple0.nc.float()).reshape(1, HC, 1, H))
            self._ple_w = [rep_t(ple0.conv[:, k].float().reshape(1, HC, 1, H)) for k in range(4)]
            self._ple_cbuf = ttnn.allocate_tensor_on_device(ttnn.Shape([B, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_chist = ttnn.allocate_tensor_on_device(ttnn.Shape([B, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_cb6 = [ttnn.CBDescriptor(total_size=6 * 2048, core_ranges=self._crs64, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]
            self._ple_cb3 = [ttnn.CBDescriptor(total_size=3 * 2048, core_ranges=self._crs64, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)])]

        self._fixed_slots = list(range(B))
        self._tid_all = None
        self._tid0 = None
        self._tid1 = None
        self._tid_ple_commit = None

    def sync_dev_ple_cbufs(self, cbuf_list: Sequence[torch.Tensor]):
        import ttnn
        from flash_card import H, HC
        if not self.dev_ple:
            return
        cb_t = torch.zeros(self.B, HC, 32, H, dtype=torch.bfloat16)
        for b in range(self.B):
            cb_t[b, :, :9, :] = cbuf_list[b].view(9, HC, H).permute(1, 0, 2).to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(cb_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self._ple_cbuf,
        )

    def _run_dev_ple_b32(self, h):
        import ttnn
        from flash_card import H, HC, EPS
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        pk = ttnn.matmul(self.ple_emb, self.m.ple_kp, compute_kernel_config=self.ckc, memory_config=L1)
        pv = ttnn.matmul(self.ple_emb, self.m.ple_vp, compute_kernel_config=self.ckc, memory_config=L1)
        pks = [ttnn.slice(pk, [0, 0, 0, s * H], [1, 1, self.M, (s + 1) * H], memory_config=L1) for s in range(HC)]
        pk4 = ttnn.concat(pks, dim=1, memory_config=L1)
        key = ttnn.multiply(ttnn.rms_norm(pk4, epsilon=EPS, memory_config=L1), self._ple_gk, memory_config=L1)
        q_ = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS, memory_config=L1), self._ple_gq, memory_config=L1)
        gg = ttnn.multiply(ttnn.sum(ttnn.multiply(key, q_, memory_config=L1), dim=3, keepdim=True, memory_config=L1), 1.0 / math.sqrt(H), memory_config=L1)
        gg = ttnn.multiply(ttnn.sign(gg, memory_config=L1), ttnn.sqrt(ttnn.clamp(ttnn.abs(gg, memory_config=L1), min=1e-6, memory_config=L1), memory_config=L1), memory_config=L1)
        gv = ttnn.multiply(ttnn.sigmoid(gg, memory_config=L1), pv, memory_config=L1)
        gvn = ttnn.multiply(ttnn.rms_norm(gv, epsilon=EPS, memory_config=L1), self._ple_gc, memory_config=L1)
        io_p = [self._ple_cbuf, gvn, self._ple_chist, self._ple_tap0, self._ple_tap1, self._ple_tap2]
        acc = [v for t in io_p for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/ple_b4_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64,
                compile_time_args=[0, 256, self.B] + acc,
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

    def _run_ple_commit_b32(self):
        import ttnn
        io_c = [self._ple_chist, self._ple_cbuf, self.gdn_meta.buf_d]
        acc = [v for t in io_c for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/ple_b4_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64,
                compile_time_args=[1, 256, self.B] + acc,
                runtime_args=self._rr64_tile4,
                common_runtime_args=[t.buffer_address() for t in io_c],
                config=ttnn.ReaderConfigDescriptor(),
                defines=[("PLE_COMMIT", "1")],
            )],
            semaphores=[], cbs=self._ple_cb3,
        )
        ttnn.generic_op(io_c, pd)

    def _run_layer(self, L: int, h, prev_pend=None):
        import ttnn
        import fl_hc
        from flash_card import H
        from flash_long import inject_rows

        L1 = ttnn.L1_MEMORY_CONFIG
        nd_multi = (self.nd > 1)
        fuse_ar_val = self.nd if nd_multi else False
        lay = self.m.layers[L]
        hcf_a = fl_hc.get(lay["gra"], self.dev)
        hcf_m = fl_hc.get(lay["grm"], self.dev)
        slots = self._fixed_slots

        if lay["type"] == "linear_attention":
            ipds = lay["gq"].ipds
            opds = lay["gq"].opds
            opds_dl = getattr(opds, "fall", opds)
            if prev_pend is not None:
                hp, ivp, yp = prev_pend
                xs, injb, h = hcf_a.call_hc2_m32_inj(hp, ivp, yp, write_h=True, compact_inj=True, out_mc=ipds.amc, fuse_ar=fuse_ar_val)
            else:
                xs, injb = hcf_a.call_hc2_m32(h, compact_inj=True, out_mc=ipds.amc)
            u = ttnn.linear(xs, ipds.w, program_config=ipds.pcfg, memory_config=ipds.omc, compute_kernel_config=ipds.ckc)
            if self.use_gdn_turbo:
                o = self.gdn_b4[L].forward_turbo(
                    u, self.gdn_turbo_st[L], self.gdn_meta,
                    out_mc=getattr(opds_dl, "amc", None),
                )
            else:
                gi = self.gdn_idx_map[L]
                base_recs = [self.kv_pool.gdn_rec[gi][sl] for sl in slots]
                conv_pks = [self.kv_pool.gdn_conv[gi][sl] for sl in slots]
                o = self.gdn_b4[L].forward_batch(
                    u, conv_pks, base_recs, self.kv_pool.gdn_snap_bufs[gi],
                    conv_hists=self.kv_pool.gdn_conv_hist[gi],
                    out_mc=getattr(opds_dl, "amc", None),
                )
            if hasattr(opds_dl, "amc") and hasattr(opds_dl, "omc"):
                mo = ttnn.linear(o, opds_dl.w, program_config=opds_dl.pcfg, memory_config=opds_dl.omc, compute_kernel_config=opds_dl.ckc)
                mo = ttnn.reshape(ttnn.to_memory_config(mo, L1), (1, 1, self.M, H))
            else:
                mo = ttnn.reshape(opds(o), (1, 1, self.M, H))
        else:
            qb = self.qsa_b4[L]
            if prev_pend is not None:
                hp, ivp, yp = prev_pend
                xs, injb, h = hcf_a.call_hc2_m32_inj(hp, ivp, yp, write_h=True, compact_inj=True, out_mc=qb.qf.qkv_dl.amc, fuse_ar=fuse_ar_val)
            else:
                xs, injb = hcf_a.call_hc2_m32(h, compact_inj=True, out_mc=qb.qf.qkv_dl.amc)
            mo = qb(xs, self.step_b4, in_sharded=True, out_sharded=False)

        need_mat_h = (L == self.ple_layer - 1)
        if nd_multi:
            if mo.memory_config().is_sharded():
                mo = ttnn.to_memory_config(mo, L1)
            mo_ag = self.mc.all_gather_l1(mo)
            xm, injm, h = hcf_m.call_hc2_m32_inj(h, injb, mo_ag, write_h=True, compact_inj=(not need_mat_h), l1_out=True, fuse_ar=fuse_ar_val)
        else:
            xm, injm, h = hcf_m.call_hc2_m32_inj(h, injb, mo, write_h=True, compact_inj=(not need_mat_h), l1_out=True)

        pool = self.m.pools[L]
        lg = ttnn.matmul(xm, lay["router"], program_config=self._rt_cfg, compute_kernel_config=self.ckc, dtype=ttnn.float32, memory_config=L1)
        ids_l1, wts_l1 = self.rt8v.alloc_outputs()
        self.rt8v(lg, ids_l1, wts_l1)
        sh_t = lay["shared"](xm)
        y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
        xm_in = ttnn.typecast(xm, ttnn.bfloat8_b, memory_config=L1) if os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1" else xm
        self.emmv_bf(xm_in, pool.w_gu, pool.w_dn, ids_l1, wts_l1, m_rows=self.M, sh=sh_t, out=y_l1)
        del lg, ids_l1, wts_l1, sh_t
        if xm_in is not xm:
            del xm_in

        if nd_multi:
            ym_ag = self.mc.all_gather_l1(y_l1)
            del y_l1
            if need_mat_h:
                ym = ttnn.sum(ym_ag, dim=1, keepdim=True)
                h_out = inject_rows(h, injm, ym)
                del ym_ag, ym
                return h_out, None
            return None, (h, injm, ym_ag)

        if need_mat_h:
            h_out = inject_rows(h, injm, y_l1)
            del y_l1
            return h_out, None
        return None, (h, injm, y_l1)

    def _run_final_head(self, h, pend=None):
        import fl_hc
        import flash_cfg as C_
        hcf_f = fl_hc.get(self.m.final, self.dev)
        fuse_ar_val = self.nd if self.nd > 1 else False
        if pend is not None:
            hp, ivp, yp = pend
            fx, _ = hcf_f.call_hc2_m32_inj(hp, ivp, yp, write_h=False, compact_inj=True, l1_out=True, fuse_ar=fuse_ar_val)
        else:
            fx, _ = hcf_f.call_hc2_m32(h, compact_inj=True, l1_out=True)
        v_loc = min(C_.VOCAB, self.lmh.V)
        self.lmh(fx, amax=self.amax32, valid=v_loc, rows=self.M, noout=True, af=88)
        if self.amax32_ag is not None:
            self._ag4.ag_small_rm(self.amax32, self.amax32_ag)

    def _run_unified(self):
        import flash_cfg as C_
        h, pend = self.h_in, None
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        h = self._run_dev_ple_b32(h)
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        self._run_final_head(h, pend=pend)

    def _run_seg0(self):
        import ttnn
        RM = ttnn.ROW_MAJOR_LAYOUT
        h, pend = self.h_in, None
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        if self.ple_layer > 0:
            pk = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.m.ple_kp, compute_kernel_config=self.ckc), RM)
            pv = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.m.ple_vp, compute_kernel_config=self.ckc), RM)
            ttnn.copy(pk, self.ple_pk)
            ttnn.copy(pv, self.ple_pv)
            ttnn.copy(h, self.ple_h_tile)

    def _run_seg1(self):
        import flash_cfg as C_
        h = self.ple_buf if self.ple_layer > 0 else self.h_in
        pend = None
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        self._run_final_head(h, pend=pend)

    def _host_ple_b32(self):
        import ttnn
        from flash_card import H, HC
        pk = self.mc.host0(self.ple_pk).float()[:, :, :self.M, :].reshape(self.B, -1)
        pv = self.mc.host0(self.ple_pv).float()[:, :, :self.M, :].reshape(self.B, -1)
        hy = ttnn.to_torch(ttnn.get_device_tensors(self.ple_h_tile)[0]).float()[:, :, :self.M, :].permute(0, 2, 1, 3).reshape(self.B, HC * H)
        rows_all = []
        for b in range(self.B):
            ple = self.ples[b]
            self._ple_pre[b] = (len(ple.hist), ple.cbuf.clone())
            d = ple.finish(pk[b], pv[b], hy[b])
            rows_all.append((hy[b].to(torch.bfloat16).float() + d).to(torch.bfloat16))
        hn = torch.stack(rows_all).view(1, self.M, HC, H).permute(0, 2, 1, 3).contiguous()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(hn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self.ple_buf,
        )

    def prepare_batch_step(self, session_ids: Sequence[int]):
        assert len(session_ids) == self.B
        pt, cur_pos, write_plan, cows = self.kv_mgr.build_spec_step_metadata(
            session_ids, R=1, max_blocks_per_seq=self.max_blocks_per_seq,
        )
        if cows:
            self.kv_pool.apply_cow_copies([op for _, op in cows])
        self.step_b4.prepare(pt, cur_pos, write_plan)
        return pt, cur_pos, write_plan

    def step_batch(self, tokens_b32: Sequence[int], session_ids: Sequence[int], trace: bool = True) -> List[int]:
        """Run 1 plain decode step for B=32 concurrent streams -> returns list[int] of 32 next token IDs."""
        import ttnn
        from flash_card import H, HC

        assert len(tokens_b32) == self.B
        self.prepare_batch_step(session_ids)

        flat_toks = [int(t) for t in tokens_b32]
        e = self.m.embed[flat_toks].view(1, 1, self.M, H).expand(1, HC, self.M, H).contiguous().to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self.h_in,
        )
        if self.ple_layer > 0:
            for b in range(self.B):
                self._ple_hist_lens[b] = len(self.ples[b].hist)
                self.ples[b].embed_batch_into_u16([flat_toks[b]], self._ple_u16_np[b])
            pe = torch.cat(self._ple_u16, dim=0).view(1, 1, self.M, H).contiguous()
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pe, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.ple_emb,
            )

        if self.dev_ple:
            if trace and self._tid_all is not None:
                ttnn.execute_trace(self.dev, self._tid_all, cq_id=0, blocking=True)
            else:
                self._run_unified()
                ttnn.synchronize_device(self.dev)
        else:
            if trace and self._tid0 is not None:
                ttnn.execute_trace(self.dev, self._tid0, cq_id=0, blocking=(self.ple_layer > 0))
                if self.ple_layer > 0:
                    self._host_ple_b32()
                ttnn.execute_trace(self.dev, self._tid1, cq_id=0, blocking=True)
            else:
                self._run_seg0()
                if self.ple_layer > 0:
                    ttnn.synchronize_device(self.dev)
                    self._host_ple_b32()
                self._run_seg1()
                ttnn.synchronize_device(self.dev)

        if self.amax32_ag is not None:
            dt_am = self._amax32_ag_c0 if self._amax32_ag_c0 is not None else ttnn.get_device_tensors(self.amax32_ag)[0]
            a = ttnn.to_torch(dt_am).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.M, 16)
            best_c = np.argmax(a[:, :, 0], axis=0)
            v_ids = (a[best_c, np.arange(self.M), 1].astype(np.int64) + best_c * self.lmh.V).tolist()
            return v_ids

        am_dts = ttnn.get_device_tensors(self.amax32)
        if len(am_dts) == 1:
            return ttnn.to_torch(am_dts[0]).reshape(self.M, 16)[:, 1].to(torch.int64).tolist()
        a0 = ttnn.to_torch(am_dts[0]).view(torch.int32).numpy().view(np.uint32).reshape(self.M, 16)
        best_k = a0[:, 0].copy()
        best_id = a0[:, 1].astype(np.int64)
        for c_ in range(1, len(am_dts)):
            ac = ttnn.to_torch(am_dts[c_]).view(torch.int32).numpy().view(np.uint32).reshape(self.M, 16)
            better = ac[:, 0] > best_k
            best_k = np.where(better, ac[:, 0], best_k)
            best_id = np.where(better, ac[:, 1].astype(np.int64) + c_ * self.lmh.V, best_id)
        return best_id.tolist()

    def commit_batch_step(self, session_ids: Sequence[int], new_tokens: Sequence[int], active_mask: Optional[Sequence[bool]] = None, trace: bool = True):
        """Commit 1 token per active stream (keep=1) across PagedKVManager, GDN, and PLE."""
        import ttnn
        assert len(session_ids) == self.B and len(new_tokens) == self.B
        keeps = [1 if (active_mask is None or active_mask[b]) else 0 for b in range(self.B)]
        for b, (sid, kp, tok) in enumerate(zip(session_ids, keeps, new_tokens)):
            self.kv_mgr.commit_spec_tokens(sid, kp, [int(tok)] if kp else [])
        if self.gdn_meta is not None:
            self.gdn_meta.set_keeps_and_flip(keeps, flip=self.use_gdn_turbo)
        if self.ple_layer > 0:
            if self.dev_ple:
                if trace and self._tid_ple_commit is not None:
                    ttnn.execute_trace(self.dev, self._tid_ple_commit, cq_id=0, blocking=False)
                else:
                    self._run_ple_commit_b32()
                for b, kp in enumerate(keeps):
                    del self.ples[b].hist[self._ple_hist_lens[b] + int(kp):]
            else:
                for b, kp in enumerate(keeps):
                    if kp == 0 and self._ple_pre[b] is not None:
                        n, cb = self._ple_pre[b]
                        del self.ples[b].hist[n:]
                        self.ples[b].cbuf = cb
                        self._ple_pre[b] = None

    def warmup_and_capture(self, sample_tok: int = 0):
        import ttnn
        sids = [900 + b for b in range(self.B)]
        self.kv_mgr._free_gdn_slots = list(reversed(range(self.B)))
        for b, sid in enumerate(sids):
            self.kv_mgr.create_session(sid, prompt_tokens=[sample_tok])
            if self.ple_layer > 0:
                self.ples[b].reset()
        if self.gdn_meta is not None:
            self.gdn_meta.reset()
        if self.dev_ple:
            self.sync_dev_ple_cbufs([p.cbuf for p in self.ples])

        toks = [sample_tok] * self.B
        _ = self.step_batch(toks, sids, trace=False)
        self.commit_batch_step(sids, toks, trace=False)
        ttnn.synchronize_device(self.dev)

        self.prepare_batch_step(sids)
        if self.dev_ple:
            self._tid_all = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_unified()
            ttnn.end_trace_capture(self.dev, self._tid_all, cq_id=0)
            self._tid_ple_commit = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_ple_commit_b32()
            ttnn.end_trace_capture(self.dev, self._tid_ple_commit, cq_id=0)
        else:
            self._tid0 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg0()
            ttnn.end_trace_capture(self.dev, self._tid0, cq_id=0)
            self._tid1 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg1()
            ttnn.end_trace_capture(self.dev, self._tid1, cq_id=0)
        ttnn.synchronize_device(self.dev)
        if self.gdn_meta is not None:
            self.gdn_meta.reset()
        for sid in sids:
            self.kv_mgr.commit_spec_tokens(sid, 0, [])
            self.kv_mgr.free_session(sid)
        self.kv_mgr.check_invariants()
        assert self.kv_mgr.num_active_blocks == 0, f"warmup leaked {self.kv_mgr.num_active_blocks} KV blocks"
        assert self.kv_mgr.num_free_blocks == self.kv_mgr.num_blocks


class TP4PlainBatchEngine:
    """High-level B=16/32, R=1 Plain Decode Engine on ND=4 with >8k zero-fallback tile32 prefill capture."""

    def __init__(
        self,
        model,
        dec1,
        num_blocks: int = 512,
        block_size: int = 64,
        kv_dtype: str = "bf8",
        max_kv_len: int = 8192,
        gdn_hifi2: bool = True,
        B: int = 32,
    ):
        import flash_cfg as C_

        assert B in (16, 32), f"TP4PlainBatchEngine supports B in (16, 32) with R=1 (got B={B})"
        assert block_size >= 32 and block_size % 32 == 0, f"block_size={block_size} must be a multiple of 32"
        assert num_blocks >= B, f"num_blocks={num_blocks} < B={B}"
        self.m = model
        self.dec1 = dec1
        self.dev = model.mc.mesh
        self.nd = C_.ND
        self.B = B
        self.kv_limit = int(max_kv_len)
        use_turbo = os.environ.get("Q4_GDN6C_TURBO", "1") == "1"
        assert use_turbo, "TP4PlainBatchEngine requires Q4_GDN6C_TURBO=1"

        if os.environ.get("Q4_LONG_BF8", "0") == "1":
            for L, lay in enumerate(model.layers):
                if lay["type"] != "linear_attention":
                    lb = getattr(lay.get("mix"), "_long_bf8", None)
                    assert lb is not None, f"Layer {L}: Q4_LONG_BF8=1 requires _long_bf8 backend (no fallback)"
                    assert lb.kv_store.layout == "tile32", (
                        f"Layer {L}: TP4PlainBatchEngine requires Q4_LONG_BF8_LAYOUT=tile32, got {lb.kv_store.layout}"
                    )

        geom = pkv.ModelGeom(n_qsa_layers=10, n_gdn_layers=30, nd=self.nd)
        self.kv_mgr = pkv.PagedKVManager(
            num_blocks=num_blocks, block_size=block_size, max_sessions=self.B,
            geom=geom, enable_prefix_cache=True,
        )
        self.kv_pool = pkv.DevicePagedKVPool(
            self.dev, self.kv_mgr, kv_dtype=kv_dtype, layout_mode="split",
            alloc_kc=False, alloc_gdn=False, active_verify_B=self.B, verify_R=1,
        )
        need_blks = max(16, (self.kv_limit + block_size) // block_size + 2)
        max_blks_32 = ((need_blks + 31) // 32) * 32
        self.runner = TP4PlainBatchVerify(
            model, dec1.lmh_ink, self.kv_mgr, self.kv_pool,
            B=self.B, R=1, max_blocks_per_seq=max_blks_32, gdn_hifi2=gdn_hifi2,
        )
        self._warmed = False

    def warmup(self, sample_tok: int = 0):
        import ttnn
        if self._warmed:
            return
        has_lbf8 = any(getattr(lay.get("mix"), "_long_bf8", None) is not None for lay in self.m.layers if lay["type"] != "linear_attention")
        if not has_lbf8:
            self.m.reset(0)
            self.dec1.step(0, int(sample_tok), trace=False)
            ttnn.synchronize_device(self.dev)
        self.m.reset(0)
        self.runner.warmup_and_capture(sample_tok=sample_tok)
        self._warmed = True

    def _prefill_one(self, ids: Sequence[int]) -> int:
        import ttnn
        import flash_cfg as C_
        from types import SimpleNamespace
        from flash_tp_moe2 import TPPrefillB
        import fl_bf4bf8

        mdl = self.m
        qsa_layers = [lay for lay in mdl.layers if lay["type"] != "linear_attention"]
        has_lbf8 = all(getattr(lay.get("mix"), "_long_bf8", None) is not None for lay in qsa_layers)
        if len(ids) >= 1024 and has_lbf8:
            for lay in qsa_layers:
                lb = lay["mix"]._long_bf8
                assert lb.kv_store.layout == "tile32", f"tile32 layout required, got {lb.kv_store.layout}"
                assert len(ids) <= lb.max_ctx, f"Prompt len {len(ids)} exceeds _long_bf8 max_ctx={lb.max_ctx}"
            os.environ.setdefault("PFL_QSA_TURBO", "1")
            os.environ.setdefault("PFL_QSA_IDX_SP", "0")
            os.environ.setdefault("PFL_DENSE_MAX_LK", "8192")
            os.environ.setdefault("PFL_MOE_FAST", "1")
            os.environ.setdefault("PFL_MOE_NATIVE_BF4", "1")
            os.environ.setdefault("PFL_MOE_NATIVE_MODE", "bf4_bf8")
            os.environ.setdefault("PFL_MOE_V5", "1")
            os.environ.setdefault("PFL_MOE_CROUTE", "1")
            os.environ.setdefault("PFL_EMB_FAST", "1")
            os.environ.setdefault("PFL_OVERLAP", "1")
            os.environ.setdefault("PFL_PFG_FID", "HiFi2")
            if self.nd == 4:
                if not fl_bf4bf8.TP_MOE:
                    os.environ.setdefault("PFL_EP2", "1")
                os.environ.setdefault("CROUTE_EP_N", "1" if fl_bf4bf8.TP_MOE else "4")
            elif self.nd == 2:
                os.environ.setdefault("PFL_EP2", "1")
                os.environ.setdefault("CROUTE_EP_N", "2")
            else:
                os.environ.setdefault("CROUTE_EP_N", "1")
            for pool in mdl.pools:
                if pool is not None and not hasattr(pool, "gu"):
                    pool.gu = SimpleNamespace(K=2048, N=1024)
                    pool.dn = SimpleNamespace(K=512, N=2048)
            pf = getattr(self, "_tp_pf", None)
            if pf is None:
                pf = TPPrefillB(mdl)
                if hasattr(pf, "dm") and hasattr(pf.dm, "_native_w"):
                    for L, pool in enumerate(mdl.pools):
                        if pool is not None and hasattr(pool, "native_w"):
                            pf.dm._native_w[L] = pool.native_w
                self._tp_pf = pf
            mdl.reset(0)
            P = len(ids)
            CHUNK = 8192
            last_lg = None
            for off in range(0, P, CHUNK):
                ch = [int(x) for x in ids[off:off + CHUNK]]
                valid = len(ch)
                C = max(128, ((valid + 127) // 128) * 128)
                if C > valid:
                    ch = ch + [ch[-1]] * (C - valid)
                last_lg = pf.prefill(0, off, ch, valid)
            ttnn.synchronize_device(self.dev)
            f = last_lg.reshape(-1)
            return int(f[0]) if f.numel() == 1 else int(f[:C_.VOCAB].argmax())

        if len(ids) > 8192:
            raise RuntimeError(f"Prefill len {len(ids)} > 8192 requires tile32 _long_bf8 (no >8k fallback)")
        mdl.reset(0)
        lg = None
        for t in ids:
            lg = self.dec1.step(0, int(t), trace=False)
        if hasattr(self.dec1, "_pf") and 0 in self.dec1._pf:
            mdl.ples[0].cbuf = self.dec1._pf[0].read_cbuf()
        elif hasattr(self.dec1, "_d3") and 0 in self.dec1._d3:
            mdl.ples[0].cbuf = self.dec1._d3[0].read_cbuf()
        ttnn.synchronize_device(self.dev)
        f = lg.reshape(-1)
        return int(f[0]) if f.numel() == 1 else int(f[:C_.VOCAB].argmax())

    def _capture_prefill_slot(self, b: int, st: pkv.SessionState, P: int, gdn_recs_acc, gdn_convs_acc):
        """Capture QSA KV (zero-fallback tile32 on ND=4), GDN rec/conv, and HostPLE state into batch slot b."""
        import ttnn
        mdl = self.m
        slot = st.gdn_slot
        assert slot == b

        for L, qi in self.runner.qsa_idx_map.items():
            mix = mdl.layers[L]["mix"]
            if getattr(mix, "_long_bf8", None) is not None:
                ks = mix._long_bf8.kv_store
                assert ks.layout == "tile32", f"Paged KV capture from _long_bf8 requires tile32 layout, got {ks.layout}"
                nb_p = (P + 31) // 32
                k_dts = ttnn.get_device_tensors(ks.k)
                v_dts = ttnn.get_device_tensors(ks.v)
                k_h = torch.cat([ttnn.to_torch(d)[:nb_p].to(torch.bfloat16).permute(1, 0, 2, 3).reshape(1, mix.nkv, nb_p * 32, 256)[:, :, :P, :] for d in k_dts], dim=1)
                v_h = torch.cat([ttnn.to_torch(d)[:nb_p].to(torch.bfloat16).permute(1, 0, 2, 3).reshape(1, mix.nkv, nb_p * 32, 256)[:, :, :P, :] for d in v_dts], dim=1)
            else:
                k_dts = ttnn.get_device_tensors(mix.kd[0])
                v_dts = ttnn.get_device_tensors(mix.vd[0])
                k_h = torch.cat([ttnn.to_torch(d).to(torch.bfloat16)[:, :, :P, :] for d in k_dts], dim=1)
                v_h = torch.cat([ttnn.to_torch(d).to(torch.bfloat16)[:, :, :P, :] for d in v_dts], dim=1)
            assert k_h.shape[2] == P and v_h.shape == k_h.shape, (k_h.shape, v_h.shape, P)
            self.kv_pool.write_prefill_blocks(qi, st.block_ids, k_h, v_h, P)

        for L, gch in self.runner.gdn_b4.items():
            lay = mdl.layers[L]
            r_dts = ttnn.get_device_tensors(lay["states"][0][0])
            gdn_recs_acc[L].append([ttnn.to_torch(d).to(torch.bfloat16).reshape(1, gch.Nv, 128, 128) for d in r_dts])
            auth = lay.get("auth", ["fused"])[0]
            if auth == "fast" and "fast" in lay:
                fs = lay["fast"][0]
                nd_f = len(ttnn.get_device_tensors(fs[1]))
                gdn_convs_acc[L].append([
                    torch.cat([ttnn.to_torch(ttnn.get_device_tensors(fs[k])[d_i]).to(torch.bfloat16).reshape(1, -1, 32)
                               for k in (1, 2, 3)], dim=0)
                    for d_i in range(nd_f)
                ])
            else:
                f_dts = ttnn.get_device_tensors(lay["states"][0][1])
                gdn_convs_acc[L].append([ttnn.to_torch(d).to(torch.bfloat16).reshape(3, -1, 32) for d in f_dts])

        if self.runner.ple_layer > 0:
            self.runner.ples[b].cbuf = mdl.ples[0].cbuf.clone()
            self.runner.ples[b].hist = list(mdl.ples[0].hist)

    def generate_batch(
        self,
        prompts_ids: Sequence[Sequence[int]],
        max_new: int = 256,
        trace: bool = True,
        pre_sync_fn=None,
        return_stats: bool = False,
    ):
        """Prefill B prompts, capture paged KV/GDN/PLE states, and decode all B streams in lockstep."""
        import ttnn
        import flash_cfg as C_
        import fl_gdnq6c_batch_turbo

        assert len(prompts_ids) == self.B, f"Expected {self.B} prompts, got {len(prompts_ids)}"
        assert max_new >= 1, max_new
        assert len(self.kv_mgr.sessions) == 0, f"Active sessions not empty: {list(self.kv_mgr.sessions)}"
        for b, ids in enumerate(prompts_ids):
            assert 1 <= len(ids) and len(ids) + max_new <= self.kv_limit, (
                f"Prompt {b} len {len(ids)} + max_new {max_new} exceeds kv_limit={self.kv_limit}"
            )
        if not self._warmed:
            self.warmup(sample_tok=int(prompts_ids[0][0]))

        self.kv_mgr._free_gdn_slots = list(reversed(range(self.B)))
        sids = list(range(self.B))
        created_sids: List[int] = []
        y0s = []
        gdn_recs_acc = {L: [] for L in self.runner.gdn_b4}
        gdn_convs_acc = {L: [] for L in self.runner.gdn_b4}

        try:
            t_pre0 = time.perf_counter()
            for b, (sid, ids) in enumerate(zip(sids, prompts_ids)):
                y0 = self._prefill_one(ids)
                st, _ = self.kv_mgr.create_session(sid, prompt_tokens=list(ids))
                created_sids.append(sid)
                self._capture_prefill_slot(b, st, len(ids), gdn_recs_acc, gdn_convs_acc)
                y0s.append(y0)

            self.runner.gdn_meta.reset()
            for L, gch in self.runner.gdn_b4.items():
                st_b = self.runner.gdn_turbo_st[L]
                fl_gdnq6c_batch_turbo.host_recs_to_base_rec(gdn_recs_acc[L], st_b.base_rec, gch.Nv)
                fl_gdnq6c_batch_turbo.fused_list_to_cs1_hist(gdn_convs_acc[L], st_b.conv_hist0, gch.Nk, gch.Nv, R=1)

            if self.runner.dev_ple:
                self.runner.sync_dev_ple_cbufs([p.cbuf for p in self.runner.ples])
            t_pre = time.perf_counter() - t_pre0

            outs = [[int(y0s[b])] for b in range(self.B)]
            done = [outs[b][-1] in C_.STOP for b in range(self.B)]
            cur_toks = [outs[b][-1] for b in range(self.B)]
            steps = 0
            all_active_steps = 0
            all_active_toks = 0
            all_active_dt = 0.0
            tot_gen_toks = 0

            if pre_sync_fn is not None:
                pre_sync_fn()
            t_dec0 = time.perf_counter()

            for _ in range(max_new - 1):
                if all(done):
                    break
                active_before = sum(1 for d in done if not d)
                t_s0 = time.perf_counter()
                nxt = self.runner.step_batch(cur_toks, sids, trace=trace)
                active = [not d for d in done]
                self.runner.commit_batch_step(sids, nxt, active_mask=active, trace=trace)
                dt_step = time.perf_counter() - t_s0
                step_toks = 0
                for b in range(self.B):
                    if not done[b]:
                        outs[b].append(int(nxt[b]))
                        cur_toks[b] = int(nxt[b])
                        step_toks += 1
                        if cur_toks[b] in C_.STOP:
                            done[b] = True
                tot_gen_toks += step_toks
                steps += 1
                if active_before == self.B:
                    all_active_steps += 1
                    all_active_toks += step_toks
                    all_active_dt += dt_step

            ttnn.synchronize_device(self.dev)
            t_dec = time.perf_counter() - t_dec0
            t_dec_end = time.time()
            peak_blocks = self.kv_mgr.num_active_blocks
        finally:
            for sid in created_sids:
                if sid in self.kv_mgr.sessions:
                    st_f = self.kv_mgr.sessions[sid]
                    if st_f.spec_reserved_tokens > 0:
                        self.kv_mgr.abort_spec_tokens(sid)
                    self.kv_mgr.free_session(sid)

        self.kv_mgr.check_invariants()
        leaked_blocks = self.kv_mgr.num_active_blocks
        assert leaked_blocks == 0, f"PagedKVPool leak detected: {leaked_blocks} blocks still active!"
        assert self.kv_mgr.num_free_blocks == self.kv_mgr.num_blocks

        if not return_stats:
            return outs
        steady_tok_s = float(all_active_toks / max(1e-9, all_active_dt)) if all_active_steps > 0 else float(tot_gen_toks / max(1e-9, t_dec))
        stats = {
            "nd": self.nd,
            "B": self.B,
            "R": 1,
            "steps": steps,
            "total_gen_toks": tot_gen_toks,
            "prefill_s": t_pre,
            "decode_s": t_dec,
            "decode_end_wall": t_dec_end,
            "agg_tok_s": float(tot_gen_toks / max(1e-9, t_dec)),
            "steady_all_active_steps": all_active_steps,
            "steady_all_active_toks": all_active_toks,
            "steady_tok_s": steady_tok_s,
            "steady_per_stream_tok_s": steady_tok_s / self.B,
            "ms_per_step": 1e3 * t_dec / max(1, steps),
            "peak_kv_blocks": peak_blocks,
            "leaked_kv_blocks": leaked_blocks,
        }
        return outs, stats
