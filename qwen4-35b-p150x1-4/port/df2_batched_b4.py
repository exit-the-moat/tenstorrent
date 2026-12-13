# SPDX-License-Identifier: Apache-2.0
"""Q4_DF2_BATCH4=1 (default OFF): B=4 x R=8 (M=32 = 1 exact Tensix tile!) Batched DFlash2 Engine
backed by the handwired Global Shared FP8/BF8 PagedKVPool + single-copy native BF4/BF8 ExpertMMV_BF4BF8.

Supports BOTH ND=1 (1 card) and ND=2 (2-card TP2 + EP2, 2-cable 4-link AllGather fused into hc2_m32_inj!).
Opt-in Phase-3 acceleration levers (all default OFF, preserving baseline behavior):
  - Q4_GDN6C_TURBO=1:    110-core CS=1 GDNChain6BatchTurbo + zero-copy Rank-K Fused Lazy-Commit (commit=0.00 ms!)
  - Q4_DF2_B4_DEV_PLE=1: 64-core on-card B=4 DevPLE (ple_b4_dm.cpp) + ONE unified 40-layer verify trace (-3.5 ms!)
  - Q4_SH_FUSE_BF8=1:    68-core 1-prog fused BF8 TPShared (HiFi4 via Q4_SH_FUSE_FID=HiFi4, 13.9 us/L on ND=2!)
"""
import math
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

import paged_kv_pool as pkv

ENABLED = os.environ.get("Q4_DF2_BATCH4", "0") == "1"
TAPS = (19, 23, 27, 31, 35)
TAP_LAYERS = tuple(t + 1 for t in TAPS)
_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


def _tile_rowoff(r: int, half: int) -> int:
    """Exact byte offset of row r (0..31), col-half (0: cols 0..15, 1: cols 16..31) inside a 2048-B bf16 tile."""
    return (r >> 4) * 1024 + half * 512 + (r & 15) * 32


def cpu_ref_kv_write_paged_b4(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    write_plan: torch.Tensor,
    B: int = 4,
    R: int = 8,
    block_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit CPU reference for kv_write_paged_b4_dm.cpp."""
    kp = k_pool.clone()
    vp = v_pool.clone()
    for b in range(B):
        valid = int(write_plan[b, 3])
        if valid == 0:
            continue
        p0 = int(write_plan[b, 0])
        phys_blk0 = int(write_plan[b, 1])
        phys_blk1 = int(write_plan[b, 2])
        lb0 = p0 // block_size
        for r in range(R):
            pos = p0 + r
            phys_blk = phys_blk0 if (pos // block_size) == lb0 else phys_blk1
            off = pos % block_size
            kp[phys_blk, :, off, :] = k_src[0, b * R + r, :, :]
            vp[phys_blk, :, off, :] = v_src[0, b * R + r, :, :]
    return kp, vp


class DF2BatchVerifyB4:
    """Traced B=4 x R=8 (M=32) Batched DFlash2 Verify Engine backed by DevicePagedKVPool + ExpertMMV_BF4BF8.
    Supports ND=1 and ND=2 (TP2 + EP2), Q4_GDN6C_TURBO=1, Q4_DF2_B4_DEV_PLE=1, and Q4_SH_FUSE_BF8=1."""

    def __init__(
        self,
        model,
        lmh,
        kv_mgr: pkv.PagedKVManager,
        kv_pool: pkv.DevicePagedKVPool,
        B: int = 4,
        R: int = 8,
        max_blocks_per_seq: int = 32,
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

        assert B * R == 32 and B in (4, 8, 16) and R in (2, 4, 8) and C_.ND in (1, 2, 4), (B, R, C_.ND)
        if B > 4 or R != 8:
            assert os.environ.get("Q4_GDN6C_TURBO", "0") == "1", (
                f"B={B}, R={R} requires Q4_GDN6C_TURBO=1 (GDNChain6Batch only supports B<=4, R=8)"
            )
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
        self.tap_map = {L: idx for idx, L in enumerate(TAP_LAYERS)}
        self.ple_layer = C_.PLE_LAYERS[0] if C_.PLE_LAYERS else 0
        self.use_gdn_turbo = os.environ.get("Q4_GDN6C_TURBO", "0") == "1"
        self.dev_ple = (self.ple_layer > 0) and (os.environ.get("Q4_DF2_B4_DEV_PLE", "0") == "1")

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

        # QSA layers (0..9) -> QSAPagedVerifyB4 backed by shared DevicePagedKVPool (BF8 or BF16)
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

        # GDN layers (0..29) -> GDNChain6BatchTurbo (Q4_GDN6C_TURBO=1) or GDNChain6Batch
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

        # On-card M=32 Router (K=8, Q4_SH9=0) + crisp bf8 TPShared (+SharedFusedBF8!) + ExpertMMV_BF4BF8(EP=ND, K=8, HAS_SH=1)
        self.rt8v = emq4.Route8Verify(dev, M=self.M, K=K, E_routed=E)
        self._rt_cfg = emq4.fast_router_mm_cfg(n_cols=E, k_dim=H, m_tiles=1)
        tp_moe = 4 if (fl_bf4bf8.TP_MOE and self.nd == 4) else 1
        eff_ep = 1 if tp_moe > 1 else self.nd
        self.emmv_bf = fl_bf4bf8.get_runner(dev, ep_n=eff_ep, k=K, tp_moe=tp_moe)
        sh_str = "SharedFusedBF8" if os.environ.get("Q4_SH_FUSE_BF8", "0") == "1" else "TPShared"
        gdn_str = "GDNChain6BatchTurbo" if self.use_gdn_turbo else "GDNChain6Batch"
        ple_str = "DevPLE_B4" if self.dev_ple else "HostPLE"
        moe_tag = f"TP_MOE={tp_moe}" if tp_moe > 1 else f"EP={eff_ep}"
        print(f"[LEVER DF2_BATCH4 active] ND={self.nd} B={B}xR={R} (M={self.M}) | KV={kv_pool.kv_dtype} ({kv_mgr.num_blocks}x{kv_mgr.block_size}) | "
              f"GDN={gdn_str} | PLE={ple_str} | SH={sh_str} | MoE=ExpertMMV_BF4BF8({moe_tag}, K={K}, HAS_SH=1, {fl_bf4bf8.BF_MODE})",
              flush=True)

        # Per-stream HostPLE states (still used for prefill & embed lookup; full finish when not dev_ple)
        self.ples = [HostPLE(self.ple_layer) for _ in range(B)] if self.ple_layer > 0 else []
        self._ple_snaps = [[] for _ in range(B)]
        self._ple_pre = [(0, None) for _ in range(B)]
        self._ple_u16 = [torch.zeros(self.R, H, dtype=torch.bfloat16) for _ in range(B)]
        self._ple_u16_np = [t.view(torch.uint16).numpy() for t in self._ple_u16]
        self._ple_hist_lens = [0] * B

        # Persistent M=32 DRAM I/O buffers (fixed addresses for trace capture!)
        DRAM, TILE, RM = ttnn.DRAM_MEMORY_CONFIG, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
        self.h_in = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.ple_pk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, int(mdl.ple_kp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_pv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, int(mdl.ple_vp.shape[-1])]), ttnn.bfloat16, RM, dev, DRAM)
        self.ple_h_tile = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
        self.tap_bufs = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            for _ in TAPS
        ]
        self.amax32 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, 16]), ttnn.uint32, RM, dev, DRAM)
        self.small_ccl = (
            self.nd == 4
            and (self.M * 16 * 4) <= 2048
            and os.environ.get("Q4_TP4_SMALL_CCL", "0") == "1"
            and os.environ.get("Q4_TP4_FAST_CCL", "0") == "1"
        )
        if self.small_ccl:
            self._ag4 = self.mc._get_ring_ag4()
            self.amax32_ag = self._ag4.alloc_small_out_l1(dev, self.M, 16, ttnn.uint32)
            self._amax32_ag_c0 = ttnn.get_device_tensors(self.amax32_ag)[0]
        else:
            self._ag4 = None
            self.amax32_ag = None
            self._amax32_ag_c0 = None
        self.ver_prep = os.environ.get("Q4_DF2_B4_VER_PREP", "0") == "1"
        self.dev_emb = self.ver_prep and (os.environ.get("Q4_DF2_B4_DEV_EMB", "0") == "1")
        if self.ver_prep:
            g_vp = dev.compute_with_storage_grid_size()
            cores64_vp = [ttnn.CoreCoord(i % g_vp.x, i // g_vp.x) for i in range(64)]
            self._vp_crs64 = ttnn.num_cores_to_corerangeset(64, g_vp, True)
            self._vp_rr64 = ttnn.RuntimeArgs()
            for i_vp, c_vp in enumerate(cores64_vp):
                self._vp_rr64[c_vp.x][c_vp.y] = [i_vp]
            self._vp_cbs = [ttnn.CBDescriptor(
                total_size=6 * 2048, core_ranges=self._vp_crs64,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]
            self._vp_ct64 = ttnn.from_torch(
                mdl.cos_all[:, :64].to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=RM,
                device=dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            self._vp_st64 = ttnn.from_torch(
                mdl.sin_all[:, :64].to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=RM,
                device=dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            if self.dev_emb:
                self._vp_dev_emb = ttnn.from_torch(
                    mdl.embed.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=RM,
                    device=dev, memory_config=DRAM, mesh_mapper=self._rep,
                )
                self._vp_tok_h = torch.zeros(1, 1, 1, self.M, dtype=torch.int32)
                self._vp_pack = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.M]), ttnn.uint32, RM, dev, DRAM)
                self._vp_prm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, RM, dev, DRAM)
                self._vp_prm_h = torch.zeros(self.M, H, dtype=torch.bfloat16)
                self._vp_prm_u16 = self._vp_prm_h.view(torch.uint16).numpy()
            else:
                self._vp_dev_emb = None
                self._vp_prm = None
                n_pk_rows = (2 * self.M) if self.ple_layer > 0 else self.M
                self._vp_pack_h = torch.zeros(1, 1, n_pk_rows, H, dtype=torch.bfloat16)
                self._vp_pack_u16 = self._vp_pack_h.view(torch.uint16).numpy().reshape(n_pk_rows, H)
                self._vp_pack = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n_pk_rows, H]), ttnn.bfloat16, RM, dev, DRAM)

        # On-card B=4 DevPLE buffers & 64-core geometry
        if self.dev_ple:
            g = dev.compute_with_storage_grid_size()
            self._cores64 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
            self._crs64 = ttnn.num_cores_to_corerangeset(64, g, True)
            self._rr64_tile4 = ttnn.RuntimeArgs()
            for i, c in enumerate(self._cores64):
                self._rr64_tile4[c.x][c.y] = [i * 4, 4]
            ple0 = mdl.ples[0]
            rep_t = lambda t: ttnn.from_torch(
                t.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16, layout=TILE,
                device=dev, memory_config=DRAM, mesh_mapper=self._rep,
            )
            self._ple_gk = rep_t((1.0 + ple0.nk.float()).reshape(1, HC, 1, H))
            self._ple_gq = rep_t((1.0 + ple0.nq.float()).reshape(1, HC, 1, H))
            self._ple_gc = rep_t((1.0 + ple0.nc.float()).reshape(1, HC, 1, H))
            self._ple_w = [rep_t(ple0.conv[:, k].float().reshape(1, HC, 1, H)) for k in range(4)]
            self._ple_cbuf = ttnn.allocate_tensor_on_device(ttnn.Shape([B, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_chist = ttnn.allocate_tensor_on_device(ttnn.Shape([B, HC, 32, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_tap2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, self.M, H]), ttnn.bfloat16, TILE, dev, DRAM)
            self._ple_cb6 = [ttnn.CBDescriptor(
                total_size=6 * 2048, core_ranges=self._crs64,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]
            self._ple_cb3 = [ttnn.CBDescriptor(
                total_size=3 * 2048, core_ranges=self._crs64,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]

        self._fixed_slots = list(range(B))
        self._tid_all = None
        self._tid0 = None
        self._tid1 = None
        self._tid_ple_commit = None
        self._tid_commit = {}

    def sync_dev_ple_cbufs(self, cbuf_list: Sequence[torch.Tensor]):
        """Upload B host PLE cbuf tensors [9, 8192] -> self._ple_cbuf [B, 4, 32, 2048] (replicated across ND)."""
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

    def _run_dev_ple_b4(self, h):
        """On-card B=4 (M=32) DevPLE: exact math + 64-core ple_b4_dm.cpp -> DRAM [1, 4, 32, 2048]."""
        import ttnn
        from flash_card import H, HC, EPS
        L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
        pk = ttnn.matmul(self.ple_emb, self.m.ple_kp, compute_kernel_config=self.ckc, memory_config=L1)
        pv = ttnn.matmul(self.ple_emb, self.m.ple_vp, compute_kernel_config=self.ckc, memory_config=L1)
        pks = [ttnn.slice(pk, [0, 0, 0, s * H], [1, 1, self.M, (s + 1) * H], memory_config=L1) for s in range(HC)]
        pk4 = ttnn.concat(pks, dim=1, memory_config=L1)
        key = ttnn.multiply(ttnn.rms_norm(pk4, epsilon=EPS, memory_config=L1), self._ple_gk, memory_config=L1)
        q_ = ttnn.multiply(ttnn.rms_norm(h, epsilon=EPS, memory_config=L1), self._ple_gq, memory_config=L1)
        gg = ttnn.multiply(
            ttnn.sum(ttnn.multiply(key, q_, memory_config=L1), dim=3, keepdim=True, memory_config=L1),
            1.0 / math.sqrt(H), memory_config=L1,
        )
        gg = ttnn.multiply(
            ttnn.sign(gg, memory_config=L1),
            ttnn.sqrt(ttnn.clamp(ttnn.abs(gg, memory_config=L1), min=1e-6, memory_config=L1), memory_config=L1),
            memory_config=L1,
        )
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

    def _run_ple_commit_b4(self):
        """1-op 64-core heterogeneous-keep PLE cbuf commit reading keeps[0..3] from L1 gdn_meta.buf_d!"""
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

    def _run_ver_prep(self):
        """64-core on-card M=32 RM->TILE prep (eliminates host tilization & 4x h_in PCIe expansion)."""
        import ttnn
        do_ple = 1 if self.ple_layer > 0 else 0
        do_rope = 1
        do_dev_emb = 1 if self.dev_emb else 0
        emb_t = self._vp_dev_emb if self.dev_emb else self.h_in
        prm_t = self._vp_prm if (self.dev_emb and self.ple_layer > 0) else self.h_in
        io_vp = [
            self._vp_pack, emb_t, prm_t, self.step_b4.curpos, self._vp_ct64, self._vp_st64,
            self.h_in, self.ple_emb, self.step_b4.cos64, self.step_b4.sin64,
        ]
        acc = [v for t in io_vp for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{_KDIR}/df2_b4_verify_prep_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._vp_crs64,
                compile_time_args=[do_ple, do_rope, do_dev_emb, self.M] + acc,
                runtime_args=self._vp_rr64,
                common_runtime_args=[t.buffer_address() for t in io_vp],
                config=ttnn.ReaderConfigDescriptor(),
            )],
            semaphores=[], cbs=self._vp_cbs,
        )
        ttnn.generic_op(io_vp, pd)

    def _run_layer(self, L: int, h, prev_pend=None):
        """Run layer L on M=32 with fused post-MoE inject (+ RingAG4 AllGather sum on ND=2/4!) into next gra."""
        import ttnn
        import fl_hc
        from flash_card import H
        from flash_long import inject_rows

        L1, TILE = ttnn.L1_MEMORY_CONFIG, ttnn.TILE_LAYOUT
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
            if L in self.tap_map:
                if prev_pend is not None:
                    hp, ivp, yp = prev_pend
                    x, injb, h = hcf_a.call_hc2_m32_inj(hp, ivp, yp, write_h=True, compact_inj=True, l1_out=True, fuse_ar=fuse_ar_val)
                else:
                    x, injb = hcf_a.call_hc2_m32(h, compact_inj=True, l1_out=True)
                ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                xs = ttnn.to_memory_config(ttnn.reshape(x, (1, self.M, H)), ipds.amc)
            else:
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
                mo = ttnn.linear(o, opds_dl.w, program_config=opds_dl.pcfg, memory_config=opds_dl.omc,
                                 compute_kernel_config=opds_dl.ckc)
                mo = ttnn.reshape(ttnn.to_memory_config(mo, L1), (1, 1, self.M, H))
            else:
                mo = ttnn.reshape(opds(o), (1, 1, self.M, H))
        else:
            qb = self.qsa_b4[L]
            if L in self.tap_map:
                if prev_pend is not None:
                    hp, ivp, yp = prev_pend
                    x, injb, h = hcf_a.call_hc2_m32_inj(hp, ivp, yp, write_h=True, compact_inj=True, l1_out=True, fuse_ar=fuse_ar_val)
                else:
                    x, injb = hcf_a.call_hc2_m32(h, compact_inj=True, l1_out=True)
                ttnn.copy(x, self.tap_bufs[self.tap_map[L]])
                mo = qb(x, self.step_b4, in_sharded=False, out_sharded=False)
            else:
                if prev_pend is not None:
                    hp, ivp, yp = prev_pend
                    xs, injb, h = hcf_a.call_hc2_m32_inj(hp, ivp, yp, write_h=True, compact_inj=True, out_mc=qb.qf.qkv_dl.amc, fuse_ar=fuse_ar_val)
                else:
                    xs, injb = hcf_a.call_hc2_m32(h, compact_inj=True, out_mc=qb.qf.qkv_dl.amc)
                mo = qb(xs, self.step_b4, in_sharded=True, out_sharded=False)

        # Post-mixer AllGather (ND=2/4) + inject + pre-MoE HC in ONE 68-core kernel!
        need_mat_h = (L == self.ple_layer - 1)
        if nd_multi:
            if mo.memory_config().is_sharded():
                mo = ttnn.to_memory_config(mo, L1)
            mo_ag = self.mc.all_gather_l1(mo)
            xm, injm, h = hcf_m.call_hc2_m32_inj(h, injb, mo_ag, write_h=True, compact_inj=(not need_mat_h),
                                                 l1_out=True, fuse_ar=fuse_ar_val)
        else:
            xm, injm, h = hcf_m.call_hc2_m32_inj(h, injb, mo, write_h=True, compact_inj=(not need_mat_h), l1_out=True)

        # On-card M=32 Router (K=8) + crisp bf8 TPShared/SharedFusedBF8 + Single-Copy ExpertMMV_BF4BF8(EP=ND, K=8, HAS_SH=1)
        pool = self.m.pools[L]
        lg = ttnn.matmul(xm, lay["router"], program_config=self._rt_cfg, compute_kernel_config=self.ckc,
                         dtype=ttnn.float32, memory_config=L1)
        ids_l1, wts_l1 = self.rt8v.alloc_outputs()
        self.rt8v(lg, ids_l1, wts_l1)
        sh_t = lay["shared"](xm)
        y_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, TILE, self.dev, L1)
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
        if self.ver_prep:
            self._run_ver_prep()
        h, pend = self.h_in, None
        for L in range(self.ple_layer):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        h = self._run_dev_ple_b4(h)
        for L in range(self.ple_layer, C_.NL):
            h, pend = self._run_layer(L, h, prev_pend=pend)
        self._run_final_head(h, pend=pend)

    def _run_seg0(self):
        import ttnn
        RM = ttnn.ROW_MAJOR_LAYOUT
        if self.ver_prep:
            self._run_ver_prep()
        h = self.h_in
        pend = None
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

    def _host_ple_b4(self):
        import ttnn
        from flash_card import H, HC
        hy = self.mc.host0(self.ple_h_tile).float().reshape(HC, self.B, self.R, H).permute(1, 2, 0, 3).reshape(self.B, self.R, HC * H)
        pk = self.mc.host0(self.ple_pk).float().reshape(self.B, self.R, -1)
        pv = self.mc.host0(self.ple_pv).float().reshape(self.B, self.R, -1)
        rows_all = []
        for b in range(self.B):
            ple = self.ples[b]
            self._ple_pre[b] = (len(ple.hist) - self.R, ple.cbuf.clone())
            snaps = []
            for r in range(self.R):
                d = ple.finish(pk[b, r], pv[b, r], hy[b, r])
                if r < self.R - 1:
                    snaps.append((len(ple.hist) - (self.R - 1 - r), ple.cbuf.clone()))
                rows_all.append((hy[b, r].to(torch.bfloat16).float() + d).to(torch.bfloat16))
            self._ple_snaps[b] = snaps
        hn = torch.stack(rows_all).view(1, self.M, HC, H).permute(0, 2, 1, 3).contiguous()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(hn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self.ple_buf,
        )

    def prepare_batch_step(self, session_ids: Sequence[int]):
        """Reserve R=8 spec KV slots per session, run on-card COW if any, upload page_table/plan."""
        assert len(session_ids) == self.B
        pt, cur_pos, write_plan, cows = self.kv_mgr.build_spec_step_metadata(
            session_ids, R=self.R, max_blocks_per_seq=self.max_blocks_per_seq,
        )
        if cows:
            self.kv_pool.apply_cow_copies([op for _, op in cows])
        if self.ver_prep:
            import ttnn
            RM = ttnn.ROW_MAJOR_LAYOUT
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(cur_pos.contiguous(), dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep),
                self.step_b4.curpos,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pt.contiguous(), dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep),
                self.step_b4.pt,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(write_plan.reshape(1, 1, 1, self.B * 4).contiguous(), dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep),
                self.step_b4.write_plan,
            )
        else:
            self.step_b4.prepare(pt, cur_pos, write_plan)
        return pt, cur_pos, write_plan

    def step_batch(self, tokens_b4: Sequence[Sequence[int]], session_ids: Sequence[int], trace: bool = True):
        """Verify B=4 x R=8 tokens simultaneously -> returns list[list[int]] of shape [4][8]."""
        import ttnn
        from flash_card import H, HC

        assert len(tokens_b4) == self.B and all(len(t) == self.R for t in tokens_b4)
        self.prepare_batch_step(session_ids)

        flat_toks = [int(t) for row in tokens_b4 for t in row]
        if self.ver_prep:
            RM = ttnn.ROW_MAJOR_LAYOUT
            if self.dev_emb:
                for idx_t, tv in enumerate(flat_toks):
                    self._vp_tok_h[0, 0, 0, idx_t] = tv
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(self._vp_tok_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep),
                    self._vp_pack,
                )
                if self.ple_layer > 0:
                    for b in range(self.B):
                        self._ple_hist_lens[b] = len(self.ples[b].hist)
                        self.ples[b].embed_batch_into_u16(
                            [int(t) for t in tokens_b4[b]],
                            self._vp_prm_u16[b * self.R:(b + 1) * self.R],
                        )
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(self._vp_prm_h.view(1, 1, self.M, H), dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep),
                        self._vp_prm,
                    )
            else:
                e_rm = self.m.embed[flat_toks].view(self.M, H).to(torch.bfloat16)
                self._vp_pack_h[0, 0, :self.M, :] = e_rm
                if self.ple_layer > 0:
                    for b in range(self.B):
                        self._ple_hist_lens[b] = len(self.ples[b].hist)
                        self.ples[b].embed_batch_into_u16(
                            [int(t) for t in tokens_b4[b]],
                            self._vp_pack_u16[self.M + b * self.R:self.M + (b + 1) * self.R],
                        )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(self._vp_pack_h, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep),
                    self._vp_pack,
                )
        else:
            e = self.m.embed[flat_toks].view(1, 1, self.M, H).expand(1, HC, self.M, H).contiguous().to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(e, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.h_in,
            )
            if self.ple_layer > 0:
                for b in range(self.B):
                    self._ple_hist_lens[b] = len(self.ples[b].hist)
                    self.ples[b].embed_batch_into_u16([int(t) for t in tokens_b4[b]], self._ple_u16_np[b])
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
                    self._host_ple_b4()
                ttnn.execute_trace(self.dev, self._tid1, cq_id=0, blocking=True)
            else:
                self._run_seg0()
                if self.ple_layer > 0:
                    ttnn.synchronize_device(self.dev)
                    self._host_ple_b4()
                self._run_seg1()
                ttnn.synchronize_device(self.dev)

        if self.amax32_ag is not None:
            dt_am = self._amax32_ag_c0 if self._amax32_ag_c0 is not None else ttnn.get_device_tensors(self.amax32_ag)[0]
            a = ttnn.to_torch(dt_am).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, self.B, self.R, 16)
            best_c = np.argmax(a[:, :, :, 0], axis=0)
            bi = np.arange(self.B)[:, None]
            ri = np.arange(self.R)[None, :]
            return (a[best_c, bi, ri, 1].astype(np.int64) + best_c * self.lmh.V).tolist()

        am_dts = ttnn.get_device_tensors(self.amax32)
        if len(am_dts) == 1:
            v_all = ttnn.to_torch(am_dts[0]).reshape(self.B, self.R, 16)[:, :, 1].to(torch.int64).tolist()
        else:
            best_k = ttnn.to_torch(am_dts[0]).view(torch.int32).numpy().view(np.uint32).reshape(self.B, self.R, 16)[:, :, 0].copy()
            best_id = ttnn.to_torch(am_dts[0]).view(torch.int32).numpy().view(np.uint32).reshape(self.B, self.R, 16)[:, :, 1].astype(np.int64)
            for c_ in range(1, len(am_dts)):
                ac = ttnn.to_torch(am_dts[c_]).view(torch.int32).numpy().view(np.uint32).reshape(self.B, self.R, 16)
                better = ac[:, :, 0] > best_k
                best_k = np.where(better, ac[:, :, 0], best_k)
                best_id = np.where(better, ac[:, :, 1].astype(np.int64) + c_ * self.lmh.V, best_id)
            v_all = best_id.tolist()
        return v_all

    def commit_batch_step(
        self,
        session_ids: Sequence[int],
        keeps: Sequence[int],
        accepted_tokens: Sequence[Sequence[int]],
        trace: bool = True,
    ):
        """Commit heterogeneous keeps[0..3] across PagedKVManager, GDN (zero-copy turbo or traced!), and PLE."""
        import ttnn
        assert len(session_ids) == self.B and len(keeps) == self.B and len(accepted_tokens) == self.B
        for sid, kp, toks in zip(session_ids, keeps, accepted_tokens):
            self.kv_mgr.commit_spec_tokens(sid, kp, toks)

        if self.gdn_meta is not None:
            self.gdn_meta.set_keeps_and_flip([int(k) for k in keeps], flip=self.use_gdn_turbo)

        if not self.use_gdn_turbo:
            slots = [self.kv_mgr.sessions[sid].gdn_slot for sid in session_ids]
            if trace and self._tid_commit:
                for b, (sl, kp) in enumerate(zip(slots, keeps)):
                    if kp > 0:
                        assert sl == b, (sl, b)
                        ttnn.execute_trace(self.dev, self._tid_commit[(b, int(kp))], cq_id=0, blocking=False)
            else:
                for L, gch in self.gdn_b4.items():
                    gi = self.gdn_idx_map[L]
                    base_recs = [self.kv_pool.gdn_rec[gi][sl] for sl in slots]
                    conv_pks = [self.kv_pool.gdn_conv[gi][sl] for sl in slots]
                    gch.commit_batch(base_recs, self.kv_pool.gdn_snap_bufs[gi], conv_pks, self.kv_pool.gdn_conv_hist[gi], keeps)

        if self.ple_layer > 0:
            if self.dev_ple:
                if trace and self._tid_ple_commit is not None:
                    ttnn.execute_trace(self.dev, self._tid_ple_commit, cq_id=0, blocking=False)
                else:
                    self._run_ple_commit_b4()
                for b, kp in enumerate(keeps):
                    del self.ples[b].hist[self._ple_hist_lens[b] + int(kp):]
            else:
                for b, kp in enumerate(keeps):
                    ple = self.ples[b]
                    if kp == 0:
                        n, cb = self._ple_pre[b]
                        del ple.hist[n:]
                        ple.cbuf = cb
                    elif kp < self.R:
                        n, cb = self._ple_snaps[b][kp - 1]
                        del ple.hist[n:]
                        ple.cbuf = cb

    def warmup_and_capture(self, sample_tok: int = 0):
        """Eager warm-up + 1-shot trace capture (unified 40L trace when Q4_DF2_B4_DEV_PLE=1, zero leaks)."""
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
        toks = [[sample_tok] * self.R for _ in range(self.B)]
        self.step_batch(toks, sids, trace=False)
        self.commit_batch_step(sids, [1] * self.B, [[sample_tok] for _ in range(self.B)], trace=False)
        ttnn.synchronize_device(self.dev)

        self.prepare_batch_step(sids)
        if self.dev_ple:
            self._tid_all = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_unified()
            ttnn.end_trace_capture(self.dev, self._tid_all, cq_id=0)
            self._tid_ple_commit = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_ple_commit_b4()
            ttnn.end_trace_capture(self.dev, self._tid_ple_commit, cq_id=0)
        else:
            self._tid0 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg0()
            ttnn.end_trace_capture(self.dev, self._tid0, cq_id=0)
            self._tid1 = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_seg1()
            ttnn.end_trace_capture(self.dev, self._tid1, cq_id=0)

        if not self.use_gdn_turbo:
            for b in range(self.B):
                for kp in range(1, self.R + 1):
                    tid_c = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    for L, gch in self.gdn_b4.items():
                        gi = self.gdn_idx_map[L]
                        gch.commit(self.kv_pool.gdn_conv_hist[gi][b], self.kv_pool.gdn_conv[gi][b],
                                   self.kv_pool.gdn_snap_bufs[gi][b], self.kv_pool.gdn_rec[gi][b], kp)
                    ttnn.end_trace_capture(self.dev, tid_c, cq_id=0)
                    self._tid_commit[(b, kp)] = tid_c
        ttnn.synchronize_device(self.dev)
        if self.gdn_meta is not None:
            self.gdn_meta.reset()
        for sid in sids:
            self.kv_mgr.commit_spec_tokens(sid, 0, [])
            self.kv_mgr.free_session(sid)
        self.kv_mgr.check_invariants()
        assert self.kv_mgr.num_active_blocks == 0


class DF2BatchEngineB4:
    """Complete live B=4 concurrent DFlash2 engine backed by Shared FP8 PagedKVPool + Batched FastDFlash2.
    Supports ND=1 and ND=2 (2-card TP2 + EP2)!"""

    def __init__(
        self,
        model,
        dec1,
        num_blocks: int = 96,
        block_size: int = 64,
        kv_dtype: str = "bf8",
        maxc: int = 768,
        ckpt_path: str = "/models/df2/model.safetensors",
        gdn_hifi2: bool = True,
        max_kv_len: Optional[int] = None,
        B: int = 4,
        R: int = 8,
    ):
        import flash_cfg as C_
        from df2_fast_batch import FastDFlash2BatchRunner

        assert B * R == 32 and B in (4, 8, 16) and R in (2, 4, 8), (B, R)
        self.m = model
        self.dec1 = dec1
        self.dev = model.mc.mesh
        self.nd = C_.ND
        self.B = B
        self.R = R
        self.maxc = maxc
        self.kv_limit = max(int(maxc), int(max_kv_len)) if max_kv_len is not None else int(maxc)
        use_turbo = os.environ.get("Q4_GDN6C_TURBO", "0") == "1"

        geom = pkv.ModelGeom(n_qsa_layers=10, n_gdn_layers=30, nd=self.nd)
        self.kv_mgr = pkv.PagedKVManager(
            num_blocks=num_blocks, block_size=block_size, max_sessions=self.B,
            geom=geom, enable_prefix_cache=True,
        )
        self.kv_pool = pkv.DevicePagedKVPool(
            self.dev, self.kv_mgr, kv_dtype=kv_dtype, layout_mode="split",
            alloc_kc=False, alloc_gdn=(not use_turbo), active_verify_B=self.B, verify_R=self.R,
        )
        need_blks = max(16, (self.kv_limit + block_size) // block_size + 2)
        max_blks_32 = ((need_blks + 31) // 32) * 32
        self.verify = DF2BatchVerifyB4(
            model, dec1.lmh_ink, self.kv_mgr, self.kv_pool,
            B=self.B, R=self.R, max_blocks_per_seq=max_blks_32,
            gdn_hifi2=gdn_hifi2,
        )
        self.drafter = FastDFlash2BatchRunner(
            self.dev, dec1.lmh_ink, vocab_real=C_.VOCAB, B=self.B,
            ckpt_path=ckpt_path, maxc=maxc, wdtype="bf8", hifi=2, block=self.R,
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

        self.verify.warmup_and_capture(sample_tok=sample_tok)
        self.drafter.warmup_and_capture(tap_bufs=self.verify.tap_bufs)
        self._warmed = True

    def _prefill_fast_long(self, ids: Sequence[int], n_tail: int = 384):
        """Fast chunked prefill via TPPrefillB when P >= 1024 and LongBF8Backend is active (zero dense KV)."""
        import ttnn
        import flash_cfg as C_
        from types import SimpleNamespace
        from flash_tp_moe2 import TPPrefillB
        import fl_bf4bf8
        mdl = self.m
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
            is_last = (off + CHUNK >= P)
            if is_last:
                pf.arm_tail_taps(min(P, int(n_tail)))
            if C > valid:
                ch = ch + [ch[-1]] * (C - valid)
            last_lg = pf.prefill(0, off, ch, valid)
        ttnn.synchronize_device(self.dev)
        f = last_lg.reshape(-1)
        y0 = int(f[0]) if f.numel() == 1 else int(f[:C_.VOCAB].argmax())
        pf_taps, _pf_n, meta = pf.take_prefill_taps()
        r0, r1, v_last, k_tail = meta
        t_off = (v_last - k_tail) - r0
        taps_h = torch.cat(
            [ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16)[:, :, t_off:t_off + k_tail, :].contiguous()
             for t in pf_taps],
            dim=3,
        ).contiguous()
        for t in pf_taps:
            ttnn.deallocate(t)
        return y0, taps_h

    def _prefill_one_with_taps(self, ids: Sequence[int]):
        """Prefill one prompt via dec1 (or fast TPPrefillB for P>=1024) capturing tail taps & y0."""
        import ttnn
        import fl_hc
        from flash_card import H
        mdl = self.m
        has_lbf8 = any(getattr(lay.get("mix"), "_long_bf8", None) is not None for lay in mdl.layers if lay["type"] != "linear_attention")
        if has_lbf8:
            seed_cap = min(self.maxc - 64, max(256, self.maxc // 2))
            return self._prefill_fast_long(ids, n_tail=seed_cap)
        mdl.reset(0)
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
        taps_h = torch.cat([torch.cat(r, dim=2) for r in tap_rows], dim=3).contiguous()
        if hasattr(self.dec1, "_pf") and 0 in self.dec1._pf:
            mdl.ples[0].cbuf = self.dec1._pf[0].read_cbuf()
        elif hasattr(self.dec1, "_d3") and 0 in self.dec1._d3:
            mdl.ples[0].cbuf = self.dec1._d3[0].read_cbuf()
        ttnn.synchronize_device(self.dev)
        return y0, taps_h

    def _capture_prefill_slot(self, b: int, st: pkv.SessionState, P: int, gdn_recs_acc, gdn_convs_acc):
        """Copy QSA K/V -> shared DevicePagedKVPool (ND-aware!), capture GDN & PLE state for slot b."""
        import ttnn
        import fl_gdnq5c
        mdl = self.m
        slot = st.gdn_slot
        assert slot == b, f"Expected deterministic slot {b}, got {slot}"

        # 1. QSA K/V -> shared DevicePagedKVPool blocks (concat across ND devices on dim=1 -> write_prefill_blocks shards back!)
        for L, qi in self.verify.qsa_idx_map.items():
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
            self.kv_pool.write_prefill_blocks(qi, st.block_ids, k_h, v_h, P)

        # 2. GDN rec + conv state
        if self.verify.use_gdn_turbo:
            for L, gch in self.verify.gdn_b4.items():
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
        else:
            for L, gi in self.verify.gdn_idx_map.items():
                lay = mdl.layers[L]
                ttnn.copy(lay["states"][0][0], self.kv_pool.gdn_rec[gi][slot])
                auth = lay.get("auth", ["fused"])[0]
                dst_cpk = self.kv_pool.gdn_conv[gi][slot]
                gch = self.verify.gdn_b4[L]
                if auth == "fast" and "conv_pk" in lay:
                    ttnn.copy(lay["conv_pk"][0], dst_cpk)
                elif auth == "fast" and "fast" in lay:
                    fs = lay["fast"][0]
                    nd_f = len(ttnn.get_device_tensors(fs[1]))
                    Nk, Nv, CS = gch.Nk, gch.Nv, 2
                    NC, RF, KT0, VT0 = 4 // CS, Nv // Nk, 4 * Nk, 8 * Nk
                    outs = []
                    for d_i in range(nd_f):
                        f3 = torch.cat([ttnn.to_torch(ttnn.get_device_tensors(fs[k])[d_i]).to(torch.bfloat16).reshape(1, -1, 32)
                                        for k in (1, 2, 3)], dim=0)
                        out = torch.zeros(Nv * CS, 3 * 512, dtype=torch.bfloat16)
                        for i in range(Nv * CS):
                            hv, ci = i // CS, i % CS
                            hk, c0 = hv // RF, ci * NC
                            for m_ in range(3):
                                t16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                                t16[0:4] = f3[m_, 4 * hk:4 * hk + 4]
                                t16[4:8] = f3[m_, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                                t16[8 + c0:8 + c0 + NC] = f3[m_, VT0 + 4 * hv + c0:VT0 + 4 * hv + c0 + NC]
                                out[i, m_ * 512:(m_ + 1) * 512] = fl_gdnq5c._pack_faces01(t16)
                        outs.append(out)
                    mm = ttnn.ReplicateTensorToMesh(self.dev) if nd_f == 1 else ttnn.ShardTensorToMesh(self.dev, dim=0)
                    src = outs[0] if nd_f == 1 else torch.cat(outs, dim=0)
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(src, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm), dst_cpk)
                else:
                    fl_gdnq5c.fused_to_conv_pk(lay["states"][0][1], dst_cpk, gch.Nk, gch.Nv)

        # 3. HostPLE state -> verify.ples[b]
        if self.verify.ple_layer > 0:
            src_ple = mdl.ples[0]
            dst_ple = self.verify.ples[b]
            dst_ple.hist = list(src_ple.hist)
            dst_ple.cbuf = src_ple.cbuf.clone()
        ttnn.synchronize_device(self.dev)

    def generate_batch(self, prompts_ids: Sequence[Sequence[int]], max_new: int = 512, trace: bool = True, dbg: bool = False, pre_sync_fn=None):
        """Run B=4 prompts concurrently through Shared FP8 PagedKVPool + Batched DFlash2!
        Returns (outputs_list[4], stats_dict)."""
        import ttnn
        import flash_cfg as C_
        import fl_gdnq6c_batch_turbo as gbt

        assert len(prompts_ids) == self.B
        stop = set(C_.STOP)
        if trace and not self._warmed:
            self.warmup(sample_tok=int(prompts_ids[0][0]))

        assert len(self.kv_mgr.sessions) == 0
        self.kv_mgr._free_gdn_slots = list(reversed(range(self.B)))

        t_pre0 = time.perf_counter()
        sids = list(range(self.B))
        anchors = []
        taps_list = []
        Ps = []
        gdn_recs_acc = {L: [] for L in self.verify.gdn_b4}
        gdn_convs_acc = {L: [] for L in self.verify.gdn_b4}
        prefix_hits_before = self.kv_mgr.stats["prefix_hits"]

        for b in range(self.B):
            ids_b = [int(x) for x in prompts_ids[b]]
            y0, taps_h = self._prefill_one_with_taps(ids_b)
            st, _cached = self.kv_mgr.create_session(sids[b], prompt_tokens=ids_b)
            self._capture_prefill_slot(b, st, len(ids_b), gdn_recs_acc, gdn_convs_acc)
            anchors.append(y0)
            taps_list.append(taps_h)
            Ps.append(len(ids_b))

        # Upload unified GDNBatchTurboState + reset GDNBatchMeta + upload DevPLE cbufs in ONE shot!
        if self.verify.use_gdn_turbo:
            for L, gch in self.verify.gdn_b4.items():
                st_t = self.verify.gdn_turbo_st[L]
                gbt.host_recs_to_base_rec(gdn_recs_acc[L], st_t.base_rec, gch.Nv)
                gbt.fused_list_to_cs1_hist(gdn_convs_acc[L], st_t.conv_hist0, gch.Nk, gch.Nv, R=self.R)
        if self.verify.gdn_meta is not None:
            self.verify.gdn_meta.reset()
        if self.verify.dev_ple:
            self.verify.sync_dev_ple_cbufs([p.cbuf for p in self.verify.ples])

        seed_cap = min(self.maxc - 64, max(256, self.maxc - min(max_new, self.maxc // 2)))
        taps_seed = []
        dft_Ps = []
        for b, th in enumerate(taps_list):
            t_len = int(th.shape[2])
            if t_len > seed_cap:
                t_b = th[:, :, t_len - seed_cap:t_len, :].contiguous()
                taps_seed.append(t_b)
                dft_Ps.append(seed_cap)
            else:
                taps_seed.append(th[:, :, :t_len, :].contiguous())
                dft_Ps.append(t_len)
        self.drafter.load_prompt_taps_batch(taps_seed, dft_Ps)
        t_pre = time.perf_counter() - t_pre0

        outs = [[anchors[b]] for b in range(self.B)]
        done = [anchors[b] in stop for b in range(self.B)]
        ctx_lens = list(Ps)
        dft_lens = list(dft_Ps)
        als = [[] for _ in range(self.B)]

        t_dft = t_ver = t_com = t_ctx = 0.0
        if pre_sync_fn is not None:
            pre_sync_fn()
        steps = 0
        t_dec0 = time.perf_counter()
        all_active_steps = 0
        all_active_toks = 0
        all_active_dt = 0.0

        while not all(done):
            active_before = sum(1 for d in done if not d)
            t_s0 = time.perf_counter()
            if all(len(outs[b]) >= max_new or done[b] for b in range(self.B)):
                break

            # Slide/reset any drafter stream slot approaching maxc (independent of target KV ctx_lens up to kv_limit)
            for b in range(self.B):
                if not done[b] and dft_lens[b] + self.R > self.maxc:
                    self.drafter._mask_h[b, :, :, :self.maxc] = float("-inf")
                    dft_lens[b] = 0

            # 1. Batched Draft (all 4 streams in 1 traced forward!)
            t0 = time.perf_counter()
            props = self.drafter.draft_batch(anchors, dft_lens, self.m.embed, trace=trace)
            t_dft += time.perf_counter() - t0

            # 2. Batched Verify (all 4 x 8 = 32 rows in ONE unified 40-layer trace!)
            cand = [[anchors[b]] + props[b] for b in range(self.B)]
            t0 = time.perf_counter()
            v_all = self.verify.step_batch(cand, sids, trace=trace)
            t_ver += time.perf_counter() - t0

            # 3. Heterogeneous per-stream acceptance & EOS check
            keeps = [0] * self.B
            acc_toks = [[] for _ in range(self.B)]
            L0s = list(dft_lens)
            for b in range(self.B):
                if done[b]:
                    keeps[b] = 0
                    continue
                v = v_all[b]
                prop = props[b]
                acc = []
                for j in range(self.R - 1):
                    tok_j = int(v[j])
                    acc.append(tok_j)
                    if tok_j != int(prop[j]) or tok_j in stop or len(outs[b]) + len(acc) >= max_new:
                        break
                else:
                    tok_last = int(v[self.R - 1])
                    if len(outs[b]) + len(acc) < max_new:
                        acc.append(tok_last)
                keep = len(acc)
                keeps[b] = keep
                acc_toks[b] = acc
                outs[b].extend(acc)
                als[b].append(keep)
                anchors[b] = acc[-1]
                ctx_lens[b] += keep
                dft_lens[b] += keep
                if anchors[b] in stop or len(outs[b]) >= max_new or ctx_lens[b] + self.R >= self.kv_limit:
                    done[b] = True

            # 4. Heterogeneous commit (320-B GDNBatchMeta upload + 1-op DevPLE commit!)
            t0 = time.perf_counter()
            self.verify.commit_batch_step(sids, keeps, acc_toks, trace=trace)
            t_com += time.perf_counter() - t0

            # 5. Batched drafter context KV append
            t0 = time.perf_counter()
            if any(not d for d in done) and any(k > 0 for k in keeps):
                self.drafter.append_ctx_batch(self.verify.tap_bufs, L0s, keeps, trace=trace)
            t_ctx += time.perf_counter() - t0

            steps += 1
            dt_step = time.perf_counter() - t_s0
            if active_before == self.B:
                all_active_steps += 1
                all_active_toks += sum(keeps)
                all_active_dt += dt_step
            if dbg and steps <= 5:
                print(f"  [b4-step {steps}] keeps={keeps} dt={dt_step*1e3:.2f}ms ctx={ctx_lens}", flush=True)

        ttnn.synchronize_device(self.dev)
        t_dec = time.perf_counter() - t_dec0
        t_dec_end = time.time()

        # Free all B sessions and verify 0 block leaks!
        peak_blocks = self.kv_mgr.num_active_blocks
        for sid in sids:
            self.kv_mgr.free_session(sid)
        self.kv_mgr.check_invariants()
        leaked_blocks = self.kv_mgr.num_active_blocks
        assert leaked_blocks == 0, f"PagedKVPool leak detected: {leaked_blocks} blocks still active!"

        gen_toks = [len(o) - 1 for o in outs]
        tot_toks = sum(gen_toks)
        all_als = [x for row in als for x in row]
        stats = {
            "nd": self.nd,
            "B": self.B,
            "steps": steps,
            "gen_toks_per_stream": gen_toks,
            "total_gen_toks": tot_toks,
            "mean_AL": float(sum(all_als) / max(1, len(all_als))),
            "al_per_stream": [float(sum(a) / max(1, len(a))) for a in als],
            "prefill_s": t_pre,
            "decode_s": t_dec,
            "decode_end_wall": t_dec_end,
            "agg_tok_s": float(tot_toks / max(1e-9, t_dec)),
            "steady_4active_steps": all_active_steps,
            "steady_4active_toks": all_active_toks,
            "steady_4active_tok_s": float(all_active_toks / max(1e-9, all_active_dt)),
            "steady_per_stream_tok_s": float((all_active_toks / max(1e-9, all_active_dt)) / self.B),
            "ms_per_step": 1e3 * t_dec / max(1, steps),
            "draft_ms": 1e3 * t_dft / max(1, steps),
            "verify_ms": 1e3 * t_ver / max(1, steps),
            "commit_ms": 1e3 * t_com / max(1, steps),
            "ctx_ms": 1e3 * t_ctx / max(1, steps),
            "peak_kv_blocks": peak_blocks,
            "leaked_kv_blocks": leaked_blocks,
            "prefix_hits_delta": self.kv_mgr.stats["prefix_hits"] - prefix_hits_before,
        }
        return outs, stats
