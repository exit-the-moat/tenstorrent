import sys
# flash1: traced decode for the TP/EP model (flash_tp.TPModel). One trace per segment between host steps; one trace
# set per (session, short/long context). Host steps: expert routing + CPU lane after every layer, PLE at layer 1,
# block-to-token index expansion after the indexer of each QSA layer (long contexts only).
import os, time
import numpy as np
import torch
import ttnn
from flash_cfg import NL, PLE_LAYERS

import bfp
import mmcfg
from flash_card import E, H, HC, I, K, GatedResidual, ckc

# P2g-1: greedy argmax on the card inside the trace (padding above the real vocab masked); one int read back per token
ONCARD = os.environ.get("FLASH_ONCARD_ARGMAX", "0") == "1"
# P2g-1b: "cols" = argmax per column of the logits viewed as [R, 32] (multi-core NC path; per-column argmax and max read back,
# 64 values, the host picks the column: token = row * 32 + col); "hw" = one ttnn.argmax over the whole vocab (slow, 8 ms)
# "mask" (default): M = global max (max over the [R, 32] view), hits = (logits == M), score = max of hit * (index + 1) per
# column; 32 values read back, host token = max(score) - 1. ttnn.argmax itself is slow here (8.7 ms hw, 5.2 ms cols, probe).
ARGMAX_MODE = os.environ.get("FLASH_ARGMAX_MODE", "mask")
VOCAB_REAL = int(os.environ.get("FLASH_VOCAB_REAL", "248077"))     # tokenizer ids 0..248076 (248320 incl. padding)


def greedy(lg):
    """Next token of a greedy step: the card's argmax (ONCARD) or the host argmax of the fp32 logits."""
    return int(lg.reshape(-1)[0]) if ONCARD else int(lg.argmax())


HOSTPROF = os.environ.get("Q4T_HOSTPROF", "0") == "1"   # ep2f: per-piece host timers (no behaviour change)
Q4_ROUTE = os.environ.get("Q4_MOE_ROUTE", "1") == "1"   # mk3 lever 1: routing on the card, no host read (= DEVROUTE_V + NOREAD)
COMBFUSE = os.environ.get("Q4_COMBFUSE", "1") == "1"   # dmo: fused combine + shared (bsfp4 BsPool)
DEVROUTE = os.environ.get("FLASH_DEVROUTE_TP", "0") == "1" or os.environ.get("FLASH_DEVROUTE_V", "0") == "1" or Q4_ROUTE
# pb27 Q4_RTDS (default off): router logits from an explicit 8-core 1-D matmul (K 2048, N 256) with bf16 output,
# so RT8 reads them without the fp32 -> bf16 typecast. Decode (1 row) on the RT8 path only.
RTDS = os.environ.get("Q4_RTDS", "1") == "1"
DPOS = os.environ.get("Q4_DPOS", "1") == "1"   # pb42: device position counter, position inputs gathered on the card
DEMB = os.environ.get("Q4_DEMB", "1") == "1"   # pb42: next token embedding gathered on the card from the on-card argmax
DEV3 = os.environ.get("Q4_DEV3", "1") == "1"                  # pb35: PLE finish on the card, one trace per token
DEV3_CHECK = os.environ.get("Q4_DEV3_CHECK", "0") == "1"      # pb35 standalone check (eager): device vs host finish
# s3 levers (default off):
#   Q4_PLE_OVL=1: 2-segment trace (seg0 = DPOS+DEMB+Layer 0, seg1 = PLE+Layers 1..39+OUT); overlaps fast borrowed 4 KB
#                 RM HostPLE lookup/upload with Layer 0 on CQ0, and runs DevPLEFinish directly in TILE layout.
#   Q4_QSA_FUSE=1: fused short-ctx dense QSA (DramLin wq|wk|wv + attnp2 + attnpo -> wod).
#   Q4_LMH_AMAX=1: fused LMHead greedy argmax + LMH_NOOUT (skip 31.7 MB DRAM logit write, to_layout RM, slice+argmax).
PLE_OVL = os.environ.get("Q4_PLE_OVL", "0") == "1"
QSA_FUSE = os.environ.get("Q4_QSA_FUSE", "0") == "1"
LMH_AMAX = os.environ.get("Q4_LMH_AMAX", "0") == "1"
LMH_TOPK = int(os.environ.get("Q4_LMH_TOPK", "0"))
_RTDS_CFG = {}


def _rtds_cfg(dev, w):
    k, n = int(w.shape[-2]), int(w.shape[-1])
    if (k, n) not in _RTDS_CFG:
        grid = dev.compute_with_storage_grid_size()
        nt = n // 32
        cores = max(c for c in range(1, min(11, grid.x * grid.y, nt) + 1) if nt % c == 0)
        cx = min(cores, grid.x)
        cy = -(-cores // cx)
        while cx * cy != cores:
            cx -= 1
            cy = -(-cores // cx)
        pcn = nt // cores
        _RTDS_CFG[(k, n)] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy), in0_block_w=min(8, k // 32), out_subblock_h=1,
            out_subblock_w=1 if pcn % 2 else min(pcn, 4), out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn,
            fuse_batch=True, fused_activation=None, mcast_in0=True)
    return _RTDS_CFG[(k, n)]


DEVROUTE_ROWS = os.environ.get("FLASH_DEVROUTE_V", "0") == "1" or Q4_ROUTE   # route_dev_rows (same op chain as the verify)
NOREAD = os.environ.get("FLASH_NOREAD", "0") == "1" or Q4_ROUTE   # G3c: no host read per expert layer (routing on the card, all experts resident)
OVERLAP = os.environ.get("FLASH_OVERLAP", "0") == "1"   # option B: CPU-lane misses while the card runs the resident experts   # bf16 top-k on the card: -14 ms host, +9 ms device, KL 0.140 -> 0.165
# D4 (9 Dec 2026): Q4_SHMERGE (default off) - the shared-expert chain-30 (b23: mm20 x8-9 + elw10 x10,
# sems 0-3) runs CONCURRENTLY with the captured routed ExpertMM4 (A, x0-7) inside ONE ProgramDescriptor
# during trace capture. fl_shmerge.py builds one ShmergeLayer per layer at init (bf16 weights dequantized
# once from the production bf8 shards - b24a: the typecast mm is bit-identical); _post stores it in o["smL"]
# and sets o["sh"] = its outbuf; the B op passes it to BsPool, whose fused() is captured (emm._run patched
# to skip) and re-issued MERGED. The first eager single-row step runs it eagerly (commits the workload -
# tt-metal cannot load binaries during capture); _capture then records it. Prefill (rows>1), long_ctx
# plans and SHMERGE=0 keep the production serial chain. A win ships as opt-in, never a default flip.
SHMERGE = os.environ.get("Q4_SHMERGE", "0") == "1"
RT8SM = os.environ.get("Q4_RT8SM", "0") == "1"       # s2_sh9 (default off): fused router top-8 + softmax in 1 program
SH9 = os.environ.get("Q4_SH9", "0") == "1"           # s2_sh9 (default off): shared expert as 9th bsfp4 slot + folded router gate
RT9_FUSE = os.environ.get("Q4_RT9_FUSE", "0") == "1" # dec_merge (default off): 1-prog fused Router9 matmul + top-8 + softmax + sigmoid
HC2_SHARD_MO = os.environ.get("Q4_HC2_SHARD_MO", "0") == "1"  # dec_merge (default off): hc2 reads WIDTH_SHARDED L1 mo directly (-40 copies)
HC2_SHARD_HANDOFF = os.environ.get("Q4_HC2_SHARD_HANDOFF", "0") == "1"  # opt-in: hc2 writes WIDTH_SHARDED L1 directly into ipds.amc / qkv_dl.amc
PLE_FUSE = os.environ.get("Q4_PLE_FUSE", "0") == "1" # dec_merge (default off): 1-matmul [kp|vp] + 1-prog 68-core DevPLEFinish (40 -> 2 ops)
DEMB_TP4 = os.environ.get("Q4_DEMB_TP4", "0") == "1" # tp4_fast (default off): on-card embedding on ND=4 from 4B tok_dev
TP4_FAST_CCL = os.environ.get("Q4_TP4_FAST_CCL", "0") == "1"
TP4_SMALL_CCL = os.environ.get("Q4_TP4_SMALL_CCL", "0") == "1"
TP4_FAST_IO = os.environ.get("Q4_TP4_FAST_IO", "0") == "1"
SKIP_ZERO_RY = os.environ.get("Q4_SKIP_ZERO_RY", "0") == "1"
MOETAIL = os.environ.get("Q4_MOETAIL", "0") == "1"
if RT8SM:
    print("[LEVER RT8SM active] fused router top-8 + softmax", flush=True)
if SH9:
    print("[LEVER SH9 active] 9-slot bsfp4 MoE (shared as slot 256) + folded router gate", flush=True)
if RT9_FUSE:
    print("[LEVER RT9_FUSE active] single-program fused Router9 matmul + top-8 + softmax + sigmoid", flush=True)
if HC2_SHARD_MO:
    print("[LEVER HC2_SHARD_MO active] direct WIDTH_SHARDED L1 mo -> hc2 Phase 0 (skip 40 to_L1 copies)", flush=True)
if SKIP_ZERO_RY:
    print("[LEVER SKIP_ZERO_RY active] skip ttnn.add(part, ry[L]) when ry is permanently zero", flush=True)


try:
    from flash_tp import SETR_RM as SETR_RM_ON, ND
except Exception:
    SETR_RM_ON = False
    ND = 1
if ND > 1 and not DEMB_TP4:
    DEMB = False


LMH = os.environ.get("FLASH_LMHEAD", "bf4")
LMH_OUT = ttnn.bfloat16 if os.environ.get("FLASH_LMHEAD_OUT", "bf16") == "bf16" else ttnn.float32
# mk5 lever 2 (Q4_ARGMAX=1, default off): greedy argmax on the card: ttnn.argmax over the ROW-MAJOR lm_head logits sliced to
# the real vocab (tt-kernels mm3_music RECIPES sec. 4). First index on ties (= torch.argmax). One int read back (4 bytes).
ARGMAX_ON = os.environ.get("Q4_ARGMAX", "1") == "1"
# mk6 (Q4_LMH_INK=1, needs Q4_ARGMAX=1): the Inkling LMHead kernel (ink_lmh/, from tt-kernels inkling2/verify) replaces the
# bf4 1D-multicast matmul on the argmax path. Standalone (mk6 bench): 699 us vs 1134 us; bank-aware reads, AF 56, bk 4.
LMH_INK = os.environ.get("Q4_LMH_INK", "1") == "1"
if LMH_INK:
    assert ARGMAX_ON, "Q4_LMH_INK needs Q4_ARGMAX=1"
    _ink_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ink_lmh")
    os.environ.setdefault("INK_KDIR", os.path.join(_ink_dir, "kernels"))
    os.environ.setdefault("INK_LMH_BANK", "1")
    os.environ.setdefault("INK_LMH_AF", "56")
    sys.path.insert(0, _ink_dir)


def head_mm(fx, head, c):
    """lm_head matmul: default as before; bf4 = 1D multicast over 11x10 cores (microbench G4a-1c: 1.27 ms vs 1.75 bf8)."""
    if LMH != "bf4":
        return ttnn.matmul(fx, head, compute_kernel_config=c, dtype=ttnn.float32)
    pcn = int(head.shape[-1]) // 32 // 110
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10), in0_block_w=1, out_subblock_h=1, out_subblock_w=1,
        out_block_h=1, out_block_w=pcn, per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
    return ttnn.matmul(fx, head, program_config=pc, compute_kernel_config=c, dtype=LMH_OUT)


class TPDecoder:
    def __init__(self, model):
        from flash_qsa import QSAStep
        self.m = mdl = model
        if os.environ.get("G4B_INPROJ", "1") == "1":          # G4b-2, default on (M1): DRAM-sharded in-proj, before capture
            import fl_inproj
            fl_inproj.build_all(model)
        if os.environ.get("G4B_OPDS", "1") == "1":            # G4b-1, default on (M1): DRAM-sharded o_proj, before capture
            import fl_dram
            fl_dram.build_opds(model)
        if os.environ.get("Q4_WODRAM", "1") == "1":           # Q4_WODRAM, default off: attention wo on the DRAM-sharded linears
            import fl_dram
            fl_dram.build_wodram(model)
        if QSA_FUSE:                                          # s3: fused dense QSA (before trace capture)
            import fl_qsafuse
            fl_qsafuse.build_all(model)
        if os.environ.get("Q4_LONG_QKV_FUSE", "0") == "1" and os.environ.get("Q4_LONG_BF8", "0") == "1":
            import fl_long_bf8_hooks
            fl_long_bf8_hooks.build_qkv_fuse(model)
        mc = mdl.mc
        self.mc = mc
        rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=mc.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.hrep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.st = QSAStep(mc.mesh, mdl.sessions, (mdl.cos_all, mdl.sin_all), rep=rep)
        z4 = torch.zeros(1, HC, 1, H, dtype=torch.bfloat16)
        self.h_in = rep(z4, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if LMH_INK:
            from ink_lmh import LMHead
            assert ND in (1, 2, 4), f"mk6 Inkling head: ND={ND} unsupported"
            if ND == 1:
                hw = ttnn.to_torch(mdl.head)        # bf4 values: re-tiling to N-major and re-quantising is exact
                H_, V_ = int(hw.shape[0]), int(hw.shape[-1])
                hn = ttnn.from_torch(LMHead.nmajor(hw), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mc.mesh,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                del hw
                self.lmh_ink = LMHead(mc.mesh, hn, H_, V_, bk=4)
            else:
                dts_h = ttnn.get_device_tensors(mdl.head)
                V_tot = int(mdl.embed.shape[0])
                assert V_tot % (ND * 32) == 0, V_tot
                V_ = V_tot // ND
                parts = []
                for dt in dts_h:
                    hw = ttnn.to_torch(dt)[:, :V_].contiguous()
                    H_ = int(hw.shape[0])
                    parts.append(LMHead.nmajor(hw).unsqueeze(0))
                    del hw
                hn = ttnn.from_torch(torch.cat(parts, dim=0), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mc.mesh,
                                     mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                del parts
                self.lmh_ink = LMHead(mc.mesh, hn, H_, V_, bk=4)
            if LMH_TOPK > 0:
                self.lmh_topk_buf = rep(torch.zeros(1, 1, 1, 2 * LMH_TOPK, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                self.lmh_dummy_out = rep(torch.zeros(1, 1, 1, 32, dtype=torch.float32), ttnn.float32, ttnn.TILE_LAYOUT)
                self._last_topk = None
                print(f"[LEVER LMH_TOPK active] fused LMHead top-{LMH_TOPK} logits+ids + LMH_NOOUT", flush=True)
            elif LMH_AMAX:
                self.lmh_amax_buf = rep(torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                self.lmh_dummy_out = rep(torch.zeros(1, 1, 1, 32, dtype=torch.float32), ttnn.float32, ttnn.TILE_LAYOUT)
                print("[LEVER LMH_AMAX active] fused LMHead argmax + LMH_NOOUT", flush=True)
        self.ple_buf = rep(z4, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.ple_emb = rep(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if os.environ.get("Q4_PLE_RAM_CACHE", "0") == "1" and getattr(mdl, "ples", None):
            mdl.ples[0].warm_ram_cache()
        if PLE_OVL and DEV3 and not DEV3_CHECK:
            self.ple_h_in = rep(z4, ttnn.bfloat16, ttnn.TILE_LAYOUT)
            self.ple_emb_rm = rep(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            self._ple_host_buf = torch.zeros(1, 1, 1, H, dtype=torch.bfloat16)
            self._ple_host_u16 = self._ple_host_buf.view(torch.uint16).numpy()
            self._ple_host_rm = self.hrep(self._ple_host_buf, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            self._ple_host_buf[0, 0, 0, 0] = 3.5
            chk = ttnn.to_torch(ttnn.get_device_tensors(self._ple_host_rm)[0])
            self._ple_host_borrowed = float(chk.reshape(-1)[0]) == 3.5
            self._ple_host_buf.zero_()
            print(f"[LEVER PLE_OVL active] 2-seg Layer-0 overlap + 4KB RM borrowed={self._ple_host_borrowed} + TILE-direct DEV3", flush=True)
            if PLE_FUSE:
                import fl_plefuse
                self._fl_plefuse = fl_plefuse
                if os.environ.get("Q4_PLE_FUSE_DL", "1") == "1":
                    self._pkv_dl = fl_plefuse.build_pkv_dl(mdl)
                    print("[LEVER PLE_FUSE active] 16c DramLin pkv_dl + 68-core single-program DevPLEFinish (40 -> 2 ops)", flush=True)
                else:
                    self._ple_wkv = fl_plefuse.build_w_kv(mdl)
                    print("[LEVER PLE_FUSE active] fused [ple_kp|ple_vp] matmul + 68-core single-program DevPLEFinish (40 -> 2 ops)", flush=True)
        if LMH_INK and LMH_AMAX and LMH_TOPK <= 0 and ND == 4 and TP4_SMALL_CCL and TP4_FAST_CCL and TP4_FAST_IO:
            self._ag4 = mc._get_ring_ag4()
            self.lmh_amax_ag = self._ag4.alloc_small_out_l1(mc.mesh, 1, 16, ttnn.uint32)
            self._lmh_amax_ag_c0 = ttnn.get_device_tensors(self.lmh_amax_ag)[0]
            print("[LEVER PLAIN_SMALL_CCL active] 1-op 2-core RingAG4 + Card-0 L1 lmh_amax D2H", flush=True)
        else:
            self._ag4 = None
            self.lmh_amax_ag = None
            self._lmh_amax_ag_c0 = None
        self._gdn_in_1d = (os.environ.get("Q4_GDN_IN_1D", "0") == "1") and (ND > 1)
        self._gdn_in_1d_lofi = os.environ.get("Q4_GDN_IN_1D_LOFI", "0") == "1"
        self._gdn_out_1d = os.environ.get("Q4_GDN_OUT_1D", "0") == "1"
        self._ip_w1d = {}
        self._gdn_in_pc = None
        self._gdn_out_pc = None
        self._gdn_ck_lofi = None
        if self._gdn_in_1d or self._gdn_out_1d:
            self._gdn_ck_lofi = ttnn.init_device_compute_kernel_config(
                mc.mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
            )
        if self._gdn_in_1d:
            for L_, lay_ in enumerate(mdl.layers):
                if lay_["type"] == "linear_attention" and "gq" in lay_ and getattr(lay_["gq"], "ipds", None) is not None:
                    self._ip_w1d[L_] = ttnn.to_memory_config(lay_["gq"].ipds.w, ttnn.DRAM_MEMORY_CONFIG)
            if self._ip_w1d:
                nt_ip = int(next(iter(self._ip_w1d.values())).shape[-1]) // 32
                gs = mc.mesh.compute_with_storage_grid_size()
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
                fid_s = "LoFi" if self._gdn_in_1d_lofi else "HiFi2"
                print(f"[LEVER PLAIN_GDN_IN_1D active] {gx_ip}x{gy_ip} pcn={pcn_ip} 1D-mcast bf8 ({fid_s})", flush=True)
        if self._gdn_out_1d:
            self._gdn_out_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 6),
                in0_block_w=8, out_subblock_h=1, out_subblock_w=1,
                out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1,
                fuse_batch=True, fused_activation=None, mcast_in0=True,
            )
            print("[LEVER PLAIN_GDN_OUT_1D active] 11x6 1D-mcast GDN out-proj LoFi", flush=True)
        if RT9_FUSE and SH9:
            import rt9
            self._rt9 = rt9.Router9Fused(mc.mesh)
            rep_rt9 = ttnn.ReplicateTensorToMesh(mc.mesh)
            for lay_ in mdl.layers:
                if "router_sh9" in lay_ and "router_sh9_pk" not in lay_:
                    rw_h = ttnn.to_torch(ttnn.get_device_tensors(lay_["router_sh9"])[0]).float().reshape(H, 288)
                    lay_["router_sh9_pk"] = ttnn.from_torch(
                        rt9.pack_w_rt9(rw_h), dtype=self._rt9.dtype, layout=ttnn.TILE_LAYOUT,
                        device=mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep_rt9,
                    )
        if DPOS:
            self.st.build_dpos(rep, (mdl.cos_all, mdl.sin_all), int(os.environ.get("Q4_DPOS_LIM", "4096")))
        if DEMB:
            assert ARGMAX_ON and not ONCARD, "Q4_DEMB needs the on-card argmax (Q4_ARGMAX=1, FLASH_ONCARD_ARGMAX=0)"
            self.emb_dev = rep(mdl.embed.reshape(-1, H).to(torch.bfloat16).contiguous(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            self.tok_dev = rep(torch.zeros(1, 1, 1, 1, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            self._tok_dev_h = torch.zeros(1, 1, 1, 1, dtype=torch.int32)
            self._tok_dev_mt = self.hrep(self._tok_dev_h, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            self._tok_dev_val = None
            self._demb_said = False
        self.ry = [mc.dev_parts(mdl.zrow, ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(NL)]
        self.ry_zero = [True] * NL
        self.traces = {}
        self.ring = None
        self.argmax_mask = None
        if ONCARD:
            Wv = int(mdl.head.shape[-1])
            mk = torch.zeros(1, 1, 1, Wv, dtype=torch.float32)
            mk[..., VOCAB_REAL:] = -1e9
            self.argmax_mask = rep(mk, ttnn.float32, ttnn.TILE_LAYOUT)
            self.argmax_iota = rep((torch.arange(Wv, dtype=torch.float32) + 1).reshape(1, Wv // 32, 1, 32), ttnn.float32, ttnn.TILE_LAYOUT)
        if OVERLAP and mdl.experts is not None:
            import flash_balance as fb
            from flash_tp import TPPool
            self.fb = fb
            self.bal = fb.load_or_profile(mdl, log=print)
            streams = fb.SPLIT == "card" or (fb.SPLIT == "auto" and fb.auto_streams(self.bal))
            print(f"[balance] decode miss split: {'ring + CPU lane' if streams else 'CPU lane only (k = 0 for every m)'}", flush=True)
            if streams:
                self.ring = TPPool(mc, 0, list(range(E)), fb.RING, mdl.upl, mdl.experts.maps[0])
                self.ring_at = [[None] * fb.RING for _ in range(ND)]     # (layer, expert) per card and ring slot
                self.rt_ring = mc.dev_parts([torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                n_ = fb.RING
                self.ring_idx = mc.dev_parts([torch.arange(n_, dtype=torch.int32).view(1, 1, 1, n_)] * ND, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        if NOREAD:
            assert DEVROUTE_ROWS and not OVERLAP and (ND == 1 or os.environ.get("Q4_DF2_EP2", "0") == "1" or os.environ.get("Q4_DF2_EP4", "0") == "1") and mdl.swaps_per_token == 0 and self.ring is None, \
                "FLASH_NOREAD needs FLASH_DEVROUTE_V=1, FLASH_OVERLAP=0, FLASH_ND=1 (or Q4_DF2_EP2=1), FLASH_SWAPS=0"
        self.plans = {lg: self._plan(lg) for lg in (False, True)}
        self.tm = {}
        self._capturing = False      # D4 SHMERGE: bookkeeping only since the b24b fix (_sm_for is no longer capture-gated; the first eager step warms the merged workload)
        self._long_ctx = False       # D4 SHMERGE: the current step's plan kind (long-ctx plans keep the serial chain)
        self._sm = {}                # D4 SHMERGE: layer index -> fl_shmerge.ShmergeLayer
        if SHMERGE:
            self._sm_init()
        self._hc2_inj = False        # s0_hc6: Q4_HCFUSE2_INJ=1 (requires Q4_HCFUSE2=1, default OFF)
        if os.environ.get("Q4_HCFUSE2", "0") == "1" and os.environ.get("FLASH_HC_FUSED", "1") == "1":
            import fl_hc
            self._fl_hc = fl_hc
            # Pre-pack all 81 HC weight layouts once at init before any trace capture
            for lay in self.m.layers:
                fl_hc.get(lay["gra"], self.mc.mesh)
                fl_hc.get(lay["grm"], self.mc.mesh)
            hc_fin = fl_hc.get(self.m.final, self.mc.mesh)
            if os.environ.get("Q4_HCFUSE2_INJ", "0") == "1" and hc_fin.hc2:
                self._hc2_inj = True
                self._ple_at = PLE_LAYERS[0] if PLE_LAYERS else -1
                self._ple_prev = (PLE_LAYERS[0] - 1) if PLE_LAYERS else -1
                print("[LEVER HCFUSE2_INJ active] 79/80 GatedResidual.inject fused into hc2 Phase 0 + compact inj_v", flush=True)
        self._hc2_fuse_ag4 = (os.environ.get("Q4_HC2_FUSE_AG4", "0") == "1") and (ND == 4) and TP4_FAST_CCL and self._hc2_inj
        self._ag4_fuse = mc._get_ring_ag4() if self._hc2_fuse_ag4 else None
        if self._hc2_fuse_ag4:
            print("[LEVER HC2_FUSE_AG4 active] 4-core Row-0 EDM (9,0..3) fused into M=1 hc2", flush=True)

    PLAIN_AQ = os.environ.get("FLASH_PLAIN_AQ", "1") == "1"
    PLAIN_SETR_C = os.environ.get("FLASH_PLAIN_SETR_C", "0") == "1"

    def _plan(self, long_ctx):
        segs, cur = [], []

        def end(tag):
            nonlocal cur
            segs.append(dict(ops=cur, end=tag)); cur = []

        def A(L):
            if self.m.layers[L]["type"] != "linear_attention" and long_ctx and self.PLAIN_AQ:
                cur.append(("AQ", L))                       # indices on the card (decode_rows, R = 1): no host step
            elif self.m.layers[L]["type"] != "linear_attention" and long_ctx:
                cur.append(("A1", L)); end(("blocks", L)); cur.append(("A2", L))
            else:
                cur.append(("A", L))
            if self.m.pools[L] is not None and not NOREAD:   # routing host step only for expert layers
                end(("xm", L))
        if DPOS:
            cur.append(("DPOS", None))
        if DEMB:
            cur.append(("DEMB_IN", None))
        A(0)
        for L in range(NL):
            if OVERLAP and self.m.pools[L] is not None:
                cur.append(("B1", L)); end(("b1", L)); cur.append(("B2", L))
            else:
                cur.append(("B", L))
            if L == PLE_LAYERS[0] - 1:
                if PLE_OVL and DEV3 and not DEV3_CHECK and not long_ctx:
                    cur.append(("PLE_SAVE", None))
                    end("ple_ovl")
                cur.append(("PLE", None))
                if not DEV3: end("h_ple")
            if L + 1 < NL:
                A(L + 1)
        cur.append(("OUT", None))
        if DEMB and ND == 1 and LMH_TOPK <= 0:
            cur.append(("DEMB_OUT", None))
        end("out")
        return segs

    def _sm_init(self):
        """D4 (Q4_SHMERGE, default off): one ShmergeLayer per layer, built HERE (init, not capture):
        the bf16 dequant of the production bf8 shared weights (b24a: bit-identical mm numerics) and
        persistent zeroed chain buffers - no new device allocation inside trace capture. Static guards
        checked once; the per-step guards live in _sm_for."""
        import fl_bsfp4 as FB
        why = []
        nd = globals().get("ND")
        if nd != 1:
            why.append(f"ND={nd}")
        if not COMBFUSE:
            why.append("COMBFUSE off")
        if not DEVROUTE or not DEVROUTE_ROWS:
            why.append("DEVROUTE/ROWS off")
        if OVERLAP:
            why.append("OVERLAP on")
        if not FB.EXF:
            why.append("EXF off")
        if FB.EPMODE_SLOT:
            why.append("EPMODE_SLOT")
        if why:
            print(f"[SHMERGE off: {'; '.join(why)}]", flush=True)
            return
        import fl_shmerge
        for lay in self.m.layers:
            if "router" in lay and "shared" in lay:
                self._sm[lay["L"]] = fl_shmerge.ShmergeLayer(self.mc, lay["shared"], lay["L"])
        if not self._sm:
            print("[SHMERGE off: no layers with router + shared]", flush=True)
            return
        print(f"[LEVER SHMERGE active] chain-30 merged with the captured ExpertMM4 on {len(self._sm)} layers"
              " (eager warmup + capture; o[sh] = the chain outbuf)", flush=True)

    def _sm_for(self, lay, xm):
        """D4: the ShmergeLayer for this _post, or None = the production serial shared chain. ONE decision
        point: _post stores it in o["smL"] and sets o["sh"] accordingly, so the B op can never disagree
        with the shared output it combines. Runtime guards: the pool must be a BsPool (the only __call__
        that takes sm) without dedup, one token row, short ctx. NOT capture-gated (b24b fix): the first
        EAGER single-row decode step must run the merged dispatch eagerly - tt-metal refuses to load new
        binaries during trace capture (mesh_workload.cpp load_binaries) and the program cache is keyed
        by the FULL merged PD hash, so the eager step commits the workload and the later capture hits
        the op cache (the same pattern production's fused() relies on)."""
        if self._long_ctx:
            return None
        sm = self._sm.get(lay["L"])
        if sm is None or xm.shape[-2] != 1:
            return None
        pool = self.m.pools[lay["L"]]
        if type(pool).__name__ != "BsPool" or getattr(pool, "dedup", None) is not None:
            return None
        return sm

    def _use_moetail(self, L, x_like, smL=None):
        if not (MOETAIL and ND == 1 and COMBFUSE and DEVROUTE and DEVROUTE_ROWS
                and x_like.shape[-2] == 1 and self.ry_zero[L] and smL is None):
            return False
        pool = self.m.pools[L]
        if (pool is None or type(pool).__name__ != "BsPool"
                or getattr(pool, "dedup", None) is not None or not getattr(pool, "ident_tab", False)):
            return False
        import fl_bsfp4 as _fb
        return _fb.EXF and not _fb.EPMODE_SLOT

    def _gra_call(self, L, lay, o, out_mc=None):
        if self._hc2_inj:
            hcf = self._fl_hc.get(lay["gra"], self.mc.mesh)
            if L == 0:
                h = self.h_in
                x, injb = hcf.call_hc2(h, compact_inj=True, out_mc=out_mc)
            elif L == self._ple_at:
                h = self.ple_buf
                x, injb = hcf.call_hc2(h, compact_inj=True, out_mc=out_mc)
            elif "pend_inj" in o:
                hp, ivp, op, *rest = o.pop("pend_inj")
                use_fag = self._hc2_fuse_ag4 and (len(op.shape) < 4 or int(op.shape[1]) == 1)
                x, injb, h = hcf.call_hc2_inj(hp, ivp, op, write_h=True, compact_inj=True, out_mc=out_mc, fuse_ar=(rest[0] if rest else False), ag4=(self._ag4_fuse if use_fag else None))
            else:
                h = o["h"]
                x, injb = hcf.call_hc2(h, compact_inj=True, out_mc=out_mc)
            o.update(h=h, injb=injb, x=x)
            return x
        h = self.h_in if L == 0 else (self.ple_buf if L == PLE_LAYERS[0] else o["h"])
        x, injb = lay["gra"](h)
        o.update(h=h, injb=injb, x=x)
        return x

    def _post(self, lay, o):
        mc, c = self.mc, ckc()
        fuse_ar_mo = False
        if globals().get("ND") == 1 and (
            (os.environ.get("Q4_GDN_L1_MO", "0") == "1" and not o["mo"].memory_config().is_sharded())
            or (self._hc2_inj and HC2_SHARD_MO and o["mo"].memory_config().is_sharded())
        ):
            if not getattr(self, "_l1mo_said", False):
                self._l1mo_said = True
                print("[LEVER GDN_L1_MO active] ND=1: skipping redundant mo -> DRAM reshard before inject", flush=True)
            mo = o["mo"]
        elif globals().get("ND") > 1 and TP4_FAST_CCL and self._hc2_inj:
            mo_raw = o["mo"]
            mo_l1 = mo_raw if mo_raw.memory_config().buffer_type == ttnn.BufferType.L1 else ttnn.to_memory_config(mo_raw, ttnn.L1_MEMORY_CONFIG)
            if self._hc2_fuse_ag4:
                mo = mo_l1
            else:
                if mo_l1.memory_config().is_sharded():
                    mo_l1 = ttnn.to_memory_config(mo_l1, ttnn.L1_MEMORY_CONFIG)
                if len(mo_l1.shape) != 4 or int(mo_l1.shape[1]) != 1:
                    mo_l1 = ttnn.reshape(mo_l1, (1, 1, 1, H))
                mo = mc.all_gather_l1(mo_l1)
            fuse_ar_mo = True
        else:
            mo = mc.allreduce(ttnn.to_memory_config(o["mo"], ttnn.DRAM_MEMORY_CONFIG))
        if self._hc2_inj:
            hcf = self._fl_hc.get(lay["grm"], self.mc.mesh)
            L_ = lay["L"]
            fin_patched = (L_ == NL - 1 and type(self.m.final) is not GatedResidual)
            sm_may = None if SH9 else self._sm.get(L_)
            grm_compact = (L_ != self._ple_prev) and (not fin_patched) and (not self._use_moetail(L_, o["h"], sm_may))
            use_fag = self._hc2_fuse_ag4 and fuse_ar_mo
            xm, injm, h = hcf.call_hc2_inj(o["h"], o["injb"], mo, write_h=True, compact_inj=grm_compact, fuse_ar=fuse_ar_mo, ag4=(self._ag4_fuse if use_fag else None))
        else:
            h = GatedResidual.inject(o["h"], o["injb"], mo)
            xm, injm = lay["grm"](h)
        if "router" not in lay:                           # dense model: no routing, no host step
            o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm), smL=None)
            return
        pool = self.m.pools[lay["L"]] if DEVROUTE else None
        is_bf = type(pool).__name__ == "Bf4Bf8Pool"
        if (SH9 and (ND == 1 or is_bf) and RTDS and DEVROUTE and DEVROUTE_ROWS and COMBFUSE
                and xm.shape[-2] == 1 and ("router_sh9_pk" in lay or "router_sh9" in lay)
                and type(pool).__name__ in ("BsPool", "Bf4Bf8Pool") and getattr(pool, "dedup", None) is None
                and (is_bf or getattr(pool, "ident_tab", False))):
            if RT9_FUSE and "router_sh9_pk" in lay:
                v, ids = self._rt9(xm, lay["router_sh9_pk"])
            else:
                lg = ttnn.matmul(xm, lay["router_sh9"], program_config=_rtds_cfg(xm.device(), lay["router_sh9"]),
                                 compute_kernel_config=c, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
                ids, v, _ = pool.route_dev_rows(lg, sh9=True)
            o.update(h=h, xm=xm, injm=injm, pslots=ids, pw=v, sh=None, smL=None, sh9=True)
            return
        if RTDS and DEVROUTE and DEVROUTE_ROWS and xm.shape[-2] == 1 and os.environ.get("Q4_RT8", "1") == "1"                 and getattr(self.m.pools[lay["L"]], "ident_tab", False):
            lg = ttnn.matmul(xm, lay["router"], program_config=_rtds_cfg(xm.device(), lay["router"]), compute_kernel_config=c,
                             dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        else:
            lg = mmcfg.mm(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)
        if DEVROUTE:
            if DEVROUTE_ROWS:
                ids, v, info = pool.route_dev_rows(lg)
                o.update(pids=ttnn.to_memory_config(ids, ttnn.DRAM_MEMORY_CONFIG), pv=ttnn.to_memory_config(v, ttnn.DRAM_MEMORY_CONFIG),
                         pslots=ids, pw=(v if (COMBFUSE or getattr(pool, "flat_pw", False)) else ttnn.reshape(v, (1, K, 1, 1))))
                if not NOREAD:
                    o["xr"] = ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), info], dim=-1), ttnn.ROW_MAJOR_LAYOUT)
            else:
                slots, wd, info = pool.route_dev(lg)                                           # routing on the cards
                o.update(pslots=slots, pw=wd, xr=ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), info], dim=-1), ttnn.ROW_MAJOR_LAYOUT))
        else:
            o["xr"] = ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), lg], dim=-1), ttnn.ROW_MAJOR_LAYOUT)
        sm = self._sm_for(lay, xm)                        # D4 SHMERGE: None unless capturing + short ctx + BsPool path
        o.update(h=h, xm=xm, injm=injm, smL=sm, sh9=False,
                 sh=(sm.outbuf if sm is not None else lay["shared"](xm)))

    def _run(self, ops, s, o):
        mdl, mc = self.m, self.mc
        c = ckc()
        for kind, L in ops:
            lay = mdl.layers[L] if L is not None else None
            if kind == "DPOS":
                if not getattr(self, "_dpos_said", False):
                    self._dpos_said = True; print("[LEVER DPOS active]", flush=True)
                self.st.dpos_ops()
                continue
            if kind == "DEMB_IN":
                if not self._demb_said:
                    self._demb_said = True; print("[LEVER DEMB active]", flush=True)
                e = ttnn.embedding(self.tok_dev, self.emb_dev, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
                ttnn.copy(ttnn.repeat(ttnn.reshape(e, (1, 1, 1, H)), (1, HC, 1, 1)), self.h_in)
                continue
            if kind == "DEMB_OUT":
                ttnn.copy(o["out"], self.tok_dev)
                continue
            if kind in ("A", "A1"):
                if lay["type"] == "linear_attention":
                    gq = lay.get("gq")
                    use_ip_sh = (self._hc2_inj and HC2_SHARD_HANDOFF and not self._gdn_in_1d
                                 and gq is not None and getattr(gq, "ipds", None) is not None
                                 and getattr(gq.ipds, "lev", None) is None)
                    x = self._gra_call(L, lay, o, out_mc=(gq.ipds.amc if use_ip_sh else None))
                    if gq is not None:
                        if use_ip_sh:
                            import fl_gdnq as _fg
                            row = gq.ipds.call_sharded(x, out_sharded=_fg.OPT)
                            if self._gdn_out_1d:
                                mo_raw = ttnn.matmul(gq(row), lay["mix"].weights.o_proj_weight, program_config=self._gdn_out_pc, compute_kernel_config=self._gdn_ck_lofi, memory_config=ttnn.L1_MEMORY_CONFIG)
                            else:
                                opds = getattr(gq, "opds", None)
                                if _fg.OPT and _fg.OUT_L1 and opds is not None and getattr(opds, "gdn_shard_div", 0) > 0:
                                    mo_raw = opds.call_sharded(gq(row, out_amc=opds.amc, out_sharded_noc=opds.amc_noc, shard_div=opds.gdn_shard_div))
                                else:
                                    mo_raw = opds(gq(row)) if opds is not None else ttnn.linear(gq(row), lay["mix"].weights.o_proj_weight, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=lay["mix"].compute_kernel_config_decode)
                        elif (self._gdn_in_1d or self._gdn_out_1d) and getattr(gq.ipds, "direct_mm", None) is None:
                            x3 = ttnn.reshape(x, (1, 1, H))
                            if self._gdn_in_1d and L in self._ip_w1d:
                                ck_in = self._gdn_ck_lofi if self._gdn_in_1d_lofi else lay["mix"].compute_kernel_config_decode
                                row = ttnn.matmul(x3, self._ip_w1d[L], program_config=self._gdn_in_pc, compute_kernel_config=ck_in, memory_config=ttnn.L1_MEMORY_CONFIG)
                            else:
                                row = gq.ipds(x3)
                            if self._gdn_out_1d:
                                mo_raw = ttnn.matmul(gq(row), lay["mix"].weights.o_proj_weight, program_config=self._gdn_out_pc, compute_kernel_config=self._gdn_ck_lofi, memory_config=ttnn.L1_MEMORY_CONFIG)
                            else:
                                opds = getattr(gq, "opds", None)
                                import fl_gdnq as _fg
                                if _fg.OPT and _fg.OUT_L1 and opds is not None and getattr(opds, "gdn_shard_div", 0) > 0:
                                    mo_raw = opds.call_sharded(gq(row, out_amc=opds.amc, out_sharded_noc=opds.amc_noc, shard_div=opds.gdn_shard_div))
                                else:
                                    mo_raw = opds(gq(row)) if opds is not None else ttnn.linear(gq(row), lay["mix"].weights.o_proj_weight, memory_config=ttnn.L1_MEMORY_CONFIG, compute_kernel_config=lay["mix"].compute_kernel_config_decode)
                        else:
                            from fl_gdnq import gdn_rows_q
                            mo_raw = gdn_rows_q(lay["mix"], lay["gq"], ttnn.reshape(x, (1, 1, H)), [])
                        o["mo"] = mo_raw if mo_raw.memory_config().is_sharded() else ttnn.reshape(mo_raw, (1, 1, 1, H))
                    else:
                        o["mo"] = ttnn.reshape(lay["mix"].forward(ttnn.reshape(x, (1, 1, H)), mode="recurrent"), (1, 1, 1, H))
                else:
                    qf = getattr(lay["mix"], "qsafuse", None)
                    if QSA_FUSE and qf is not None and kind == "A":
                        use_qkv_sh = self._hc2_inj and HC2_SHARD_HANDOFF
                        x = self._gra_call(L, lay, o, out_mc=(qf.qkv_dl.amc if use_qkv_sh else None))
                        o["mo"] = qf(x, s, self.st, in_sharded=use_qkv_sh)
                    else:
                        x = self._gra_call(L, lay, o)
                        q, gate, tb = lay["mix"].decode_part1(x, s, self.st, kind == "A1")
                        o.update(q=q, gate=gate, tb=tb)
                        if kind == "A":
                            o["mo"] = lay["mix"].decode_part2(q, gate, s, self.st.idx, curpos=self.st.curpos)
                if kind == "A":
                    self._post(lay, o)
            elif kind == "A2":
                o["mo"] = lay["mix"].decode_part2(o["q"], o["gate"], s, self.st.idx)
                self._post(lay, o)
            elif kind == "AQ":
                x = self._gra_call(L, lay, o)
                lb = getattr(lay["mix"], "_long_bf8", None)
                if lb is not None and getattr(lb, "use_qkv_fuse", False):
                    o["mo"] = lb.decode_rows(x, s, [self.st], (True,))
                else:
                    o["mo"] = lay["mix"].decode_rows(x, s, [self.st], (True,))
                self._post(lay, o)
            elif kind == "B1":
                pool = mdl.pools[L]
                if getattr(pool, "dedup", None) is not None and DEVROUTE_ROWS:
                    part = ttnn.add(o["sh"], pool.dedup(pool, o["xm"], o["pids"], o["pv"], 1))
                elif getattr(pool, "dedup", None) is not None and not DEVROUTE:
                    part = ttnn.add(o["sh"], pool.dd(o["xm"]))
                else:
                    sl, pw = (o["pslots"], o["pw"]) if DEVROUTE else pool.unpack()
                    part = ttnn.add(o["sh"], pool(o["xm"], sl, pw))
                if self.ring is not None:                # streamed misses, computed in the ring slots
                    n_ = self.fb.RING                     # every ring slot once, weight 0 where nothing was streamed
                    rr = ttnn.to_layout(self.rt_ring, ttnn.TILE_LAYOUT)
                    rw = ttnn.reshape(ttnn.slice(rr, [0, 0, 1, 0], [1, 1, 2, n_]), (1, n_, 1, 1))
                    part = ttnn.add(part, self._ring_call(o["xm"], rw))
                o["part"] = part
            elif kind == "B2":
                part_b2 = mc.allreduce(ttnn.add(o["part"], self.ry[L]))
                if self._hc2_inj and L != self._ple_prev:
                    o["pend_inj"] = (o["h"], o["injm"], part_b2)
                else:
                    o["h"] = GatedResidual.inject(o["h"], o["injm"], part_b2)
            elif kind == "B":
                part = o["sh"]
                pool = mdl.pools[L]
                if self._use_moetail(L, o["xm"], o.get("smL")):
                    o["h"] = pool(o["xm"], o["pslots"], o["pw"], sh=part, sh9=o.get("sh9", False), q4_tail=(o["h"], o["injm"]))
                    continue
                if pool is not None:
                    if o.get("sh9"):
                        xm_in = o["xm"]
                        if type(pool).__name__ == "Bf4Bf8Pool" and os.environ.get("Q4_EMMV_BF_ABF8", "0") == "1" and xm_in.dtype != ttnn.bfloat8_b:
                            xm_in = ttnn.typecast(xm_in, ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)
                        part = pool(xm_in, o["pslots"], o["pw"], sh=None, sh9=True)
                    elif getattr(pool, "dedup", None) is not None and DEVROUTE_ROWS:
                        part = ttnn.add(part, pool.dedup(pool, o["xm"], o["pids"], o["pv"], 1))
                    elif getattr(pool, "dedup", None) is not None and not DEVROUTE:
                        part = ttnn.add(part, pool.dd(o["xm"]))
                    else:
                        sl, pw = (o["pslots"], o["pw"]) if DEVROUTE else pool.unpack()
                        if getattr(pool, "flat_pw", False):
                            part = pool(o["xm"], sl, pw, sh=part)
                        elif COMBFUSE and DEVROUTE and o["xm"].shape[-2] == 1:
                            sm = o.get("smL")            # D4 SHMERGE: the call is byte-identical to production when sm is None
                            part = (pool(o["xm"], sl, pw, sh=part, sm=sm) if sm is not None
                                    else pool(o["xm"], sl, pw, sh=part))
                        else:
                            part = ttnn.add(part, pool(o["xm"], sl, pw))
                is_bf = type(pool).__name__ == "Bf4Bf8Pool"
                if not (SKIP_ZERO_RY and (ND == 1 or is_bf) and self.ry_zero[L] and (pool is None or is_bf or getattr(pool, "ident_tab", False))):
                    part = ttnn.add(part, self.ry[L])
                fin_patched = (L == NL - 1 and type(mdl.final) is not GatedResidual)
                if ND > 1 and TP4_FAST_CCL:
                    if self._hc2_inj and L != self._ple_prev and not fin_patched:
                        if self._hc2_fuse_ag4:
                            o["pend_inj"] = (o["h"], o["injm"], part, True)
                        else:
                            part_ag = mc.all_gather_l1(part)
                            o["pend_inj"] = (o["h"], o["injm"], part_ag, True)
                    else:
                        part = ttnn.sum(mc.all_gather_l1(part), dim=1, keepdim=True)
                        o["h"] = GatedResidual.inject(o["h"], o["injm"], part)
                else:
                    part = mc.allreduce(part)
                    if self._hc2_inj and L != self._ple_prev and not fin_patched:
                        o["pend_inj"] = (o["h"], o["injm"], part)
                    else:
                        o["h"] = GatedResidual.inject(o["h"], o["injm"], part)
            elif kind == "PLE_SAVE":
                ttnn.copy(o["h"], self.ple_h_in)
            elif kind == "PLE":
                if PLE_OVL and DEV3 and not DEV3_CHECK and not self._long_ctx:
                    if PLE_FUSE and hasattr(self, "_pkv_dl"):
                        pe = ttnn.to_layout(self.ple_emb_rm, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                        if getattr(self._pkv_dl, "direct_mm", None) is not None:
                            pkv = self._pkv_dl(ttnn.reshape(pe, (1, 1, H)))
                        else:
                            pe_sh = ttnn.to_memory_config(ttnn.reshape(pe, (1, 1, H)), self._pkv_dl.amc)
                            pkv = ttnn.linear(pe_sh, self._pkv_dl.w, program_config=self._pkv_dl.pcfg,
                                              memory_config=self._pkv_dl.omc, compute_kernel_config=self._pkv_dl.ckc)
                        o["ple_out"] = self._pf[s].run(pkv, self.ple_h_in, self.ple_buf)
                    elif PLE_FUSE and hasattr(self, "_ple_wkv"):
                        pe = ttnn.to_layout(self.ple_emb_rm, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                        pkv = ttnn.matmul(pe, self._ple_wkv, compute_kernel_config=c, memory_config=ttnn.L1_MEMORY_CONFIG)
                        o["ple_out"] = self._pf[s].run(pkv, self.ple_h_in, self.ple_buf)
                    else:
                        pe = ttnn.to_layout(self.ple_emb_rm, ttnn.TILE_LAYOUT)
                        pk = ttnn.matmul(pe, mdl.ple_kp, compute_kernel_config=c)
                        pv = ttnn.matmul(pe, mdl.ple_vp, compute_kernel_config=c)
                        o["ple_out"] = self._d3[s].finish_tile(pk, pv, self.ple_h_in)
                        ttnn.copy(o["ple_out"], self.ple_buf)
                else:
                    o["pk"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_kp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                    o["pv"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_vp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                    o["hrm"] = ttnn.to_layout(o["h"], ttnn.ROW_MAJOR_LAYOUT)
                    if DEV3:                                       # pb35: finish on the card, writes ple_buf in the trace
                        self._ple_in = (o["pk"], o["pv"], o["hrm"])   # pb35c: check reads these, not a later segment dict
                        o["ple_out"] = self._d3[s].finish(o["pk"], o["pv"], o["hrm"])
                        ttnn.copy(o["ple_out"], self.ple_buf)
            else:
                if self._hc2_inj and "pend_inj" in o and type(mdl.final) is GatedResidual:
                    hp, ivp, op, *rest = o.pop("pend_inj")
                    use_fag = self._hc2_fuse_ag4 and (len(op.shape) < 4 or int(op.shape[1]) == 1)
                    fx, _ = self._fl_hc.get(mdl.final, self.mc.mesh).call_hc2_inj(
                        hp, ivp, op, write_h=False, compact_inj=False, fuse_ar=(rest[0] if rest else False), ag4=(self._ag4_fuse if use_fag else None)
                    )
                else:
                    fx, _ = mdl.final(o["h"])
                if ONCARD:
                    lgt = ttnn.add(ttnn.matmul(fx, mdl.head, compute_kernel_config=c, dtype=ttnn.float32), self.argmax_mask)
                    if ARGMAX_MODE == "mask":
                        X = ttnn.reshape(lgt, (1, int(lgt.shape[-1]) // 32, 1, 32))
                        M = ttnn.max(ttnn.max(X, dim=1, keepdim=True), dim=-1, keepdim=True)
                        hit = ttnn.typecast(ttnn.eq(X, M), ttnn.float32)
                        sc = ttnn.max(ttnn.multiply(hit, self.argmax_iota), dim=1, keepdim=True)   # [1,1,1,32]
                        o["out"] = ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT)
                    elif ARGMAX_MODE == "cols":
                        W_ = int(lgt.shape[-1])
                        X = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(lgt, ttnn.ROW_MAJOR_LAYOUT), (1, W_ // 32, 1, 32)), ttnn.TILE_LAYOUT)
                        ix = ttnn.to_layout(ttnn.argmax(X, dim=1, keepdim=True), ttnn.ROW_MAJOR_LAYOUT)
                        mx = ttnn.to_layout(ttnn.max(X, dim=1, keepdim=True), ttnn.ROW_MAJOR_LAYOUT)
                        o["out"] = ttnn.concat([ttnn.typecast(ix, ttnn.float32), mx], dim=-1)     # [1,1,1,64]
                    else:
                        o["out"] = ttnn.argmax(lgt, dim=-1, keepdim=True)
                elif ARGMAX_ON:
                    if LMH_INK and LMH_TOPK > 0:
                        fxb = fx if fx.dtype == ttnn.bfloat16 else ttnn.typecast(fx, ttnn.bfloat16)
                        v_loc = self.lmh_ink.V if ND > 1 else VOCAB_REAL
                        self.lmh_ink(fxb, out=self.lmh_dummy_out, amax=self.lmh_topk_buf, valid=v_loc, rows=1, topk=LMH_TOPK, noout=True)
                        o["out"] = self.lmh_topk_buf
                    elif LMH_INK and LMH_AMAX:
                        fxb = fx if fx.dtype == ttnn.bfloat16 else ttnn.typecast(fx, ttnn.bfloat16)
                        v_loc = self.lmh_ink.V if ND > 1 else VOCAB_REAL
                        self.lmh_ink(fxb, out=self.lmh_dummy_out, amax=self.lmh_amax_buf, valid=v_loc, noout=True)
                        if getattr(self, "lmh_amax_ag", None) is not None:
                            self._ag4.ag_small_rm(self.lmh_amax_buf, self.lmh_amax_ag)
                            o["out"] = self.lmh_amax_ag
                        else:
                            o["out"] = self.lmh_amax_buf if ND > 1 else ttnn.slice(self.lmh_amax_buf, [0, 0, 0, 1], [1, 1, 1, 2])
                    elif LMH_INK:
                        fxb = fx if fx.dtype == ttnn.bfloat16 else ttnn.typecast(fx, ttnn.bfloat16)
                        lg_rm = ttnn.to_layout(self.lmh_ink(fxb), ttnn.ROW_MAJOR_LAYOUT)
                        o["out"] = self.argmax_rows(lg_rm)
                    else:
                        lg_rm = ttnn.to_layout(head_mm(fx, mdl.head, c), ttnn.ROW_MAJOR_LAYOUT)
                        o["out"] = self.argmax_rows(lg_rm)
                else:
                    o["out"] = ttnn.to_layout(head_mm(fx, mdl.head, c), ttnn.ROW_MAJOR_LAYOUT)

    def argmax_rows(self, lg_rm):
        """mk5 lever 2: [1,1,1,Wv] row-major logits -> [1,1,1,1] index of the max over the real vocab (first on ties)."""
        return ttnn.argmax(ttnn.slice(lg_rm, [0, 0, 0, 0], [1, 1, 1, VOCAB_REAL]), dim=-1, keepdim=True)

    def _add(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def _hp(self, k, t0):
        # ep2f host profile (Q4T_HOSTPROF=1): perf_counter seconds per host piece, default off
        if HOSTPROF:
            self.tm[k] = self.tm.get(k, 0.0) + time.perf_counter() - t0

    def step(self, s, token, trace=True):
        mdl, mc, hrep = self.m, self.mc, self.hrep
        p = mdl.pos[s]
        mdl.use_session(s)
        mdl.tok_sel = {}
        if DEV3:
            self._dev3_sync(s)
        t0 = time.time()
        tp0 = time.perf_counter()
        if os.environ.get("Q4_LONG_BF8", "0") == "1":
            long_ctx = True
            import fl_long_bf8_hooks
            fl_long_bf8_hooks.prepare_model_step(mdl, p, R=1)
        else:
            long_ctx = self.st.prepare_dpos(p) if DPOS else self.st.prepare(p)
        self._long_ctx = long_ctx          # D4 SHMERGE: _sm_for reads this (long-ctx plans keep the serial chain)
        self._hp("h_prepare_pos", tp0); tp0 = time.perf_counter()
        if DEMB:
            # pb42: the embedding row is gathered in the trace; on ND==1 skip write if on-card argmax already matched
            if ND > 1 or self._tok_dev_val != int(token):
                ttnn.copy_host_to_device_tensor(hrep(torch.tensor(int(token), dtype=torch.int32).view(1, 1, 1, 1),
                                                     ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), self.tok_dev)
        else:
            e = mdl.embed[token].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous().to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(hrep(e, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.h_in)
        self._hp("h_embed_write", tp0); tp0 = time.perf_counter()
        ple = mdl.ples[s]
        use_ple_ovl = PLE_OVL and DEV3 and not DEV3_CHECK and not long_ctx
        if not use_ple_ovl:
            er = ple.embed_rows_batch([token]) if os.environ.get("FLASH_PLE_BATCH", "1") == "1" else ple.embed_rows(token)
            self._hp("h_ple_rows_write", tp0)
            ttnn.copy_host_to_device_tensor(hrep(er.view(1, 1, 1, H).to(torch.bfloat16), ttnn.bfloat16,
                                                 ttnn.TILE_LAYOUT), self.ple_emb)
        self._add("prep", t0)
        key = (s, long_ctx)
        segs = self.plans[long_ctx]
        traced = key in self.traces
        o = {}
        result = None
        for j, seg in enumerate(segs):
            t0 = time.time()
            if traced:
                ttnn.execute_trace(mc.mesh, self.traces[key][0][j], cq_id=0, blocking=False)
                so = self.traces[key][1][j]
            else:
                self._run(seg["ops"], s, o)
                so = dict(o)
            self._add("exec", t0)
            end = seg["end"]
            t0 = time.time()
            if end == "ple_ovl":
                tq = time.perf_counter()
                ple.embed_into_u16(token, self._ple_host_u16)
                self._hp("h_ple_rows_write", tq)
                h_ = self._ple_host_rm if self._ple_host_borrowed else hrep(self._ple_host_buf, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(h_, self.ple_emb_rm, cq_id=0)
                self._add("ple_ovl", t0)
            elif end == "h_ple":
                tq = time.perf_counter()
                hy = mc.host0(so["hrm"]).float().reshape(-1)
                pk_ = mc.host0(so["pk"]).float().reshape(-1); pv_ = mc.host0(so["pv"]).float().reshape(-1)
                self._hp("h_ple_read_wait", tq); tq = time.perf_counter()
                d = ple.finish(pk_, pv_, hy)
                self._hp("h_ple_cpu_finish", tq); tq = time.perf_counter()
                ttnn.copy_host_to_device_tensor(hrep((hy.to(torch.bfloat16).float() + d).to(torch.bfloat16).view(1, HC, 1, H),
                                                     ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ple_buf)
                self._hp("h_ple_write", tq)
                self._add("ple", t0)
            elif end == "out":
                tq = time.perf_counter()
                if ONCARD:
                    arr = torch.cat([ttnn.to_torch(x).float().reshape(-1) for x in ttnn.get_device_tensors(so["out"])])
                    if ARGMAX_MODE == "mask":
                        result = torch.tensor([int(arr.max()) - 1])
                    elif ARGMAX_MODE == "cols":
                        cc = int(torch.argmax(arr[32:]))
                        result = torch.tensor([int(arr[cc]) * 32 + cc])
                    else:
                        result = arr
                else:
                    if ARGMAX_ON:
                        if LMH_INK and LMH_TOPK > 0:
                            hs = mc.hosts(so["out"])
                            vs_all, is_all = [], []
                            for di, h_t in enumerate(hs):
                                u = h_t.view(torch.int32).numpy().view(np.uint32).reshape(-1)
                                vals = torch.from_numpy(u[:LMH_TOPK].view(np.float32).copy())
                                ids = torch.from_numpy(u[LMH_TOPK:2 * LMH_TOPK].astype(np.int64)) + di * self.lmh_ink.V
                                ok = ids < VOCAB_REAL
                                vs_all.append(vals[ok])
                                is_all.append(ids[ok])
                            v_cat = torch.cat(vs_all, dim=0)
                            i_cat = torch.cat(is_all, dim=0)
                            self._last_topk = (v_cat, i_cat)
                            result = torch.tensor([int(i_cat[int(v_cat.argmax())])])
                        elif LMH_INK and LMH_AMAX and ND > 1 and getattr(self, "_lmh_amax_ag_c0", None) is not None:
                            rc = ttnn.to_torch(self._lmh_amax_ag_c0).view(torch.int32).numpy().view(np.uint32).reshape(ND, 16)
                            c_best = int(np.argmax(rc[:, 0]))
                            result = torch.tensor([int(rc[c_best, 1]) + c_best * self.lmh_ink.V])
                        elif LMH_INK and LMH_AMAX and ND > 1:
                            hs = mc.hosts(so["out"])
                            best_k, tok_w = -1, 0
                            for c_, h_ in enumerate(hs):
                                ac = h_.view(torch.int32).numpy().view(np.uint32).reshape(-1)
                                kc = int(ac[0])
                                if kc > best_k:
                                    best_k = kc
                                    tok_w = int(ac[1]) + c_ * self.lmh_ink.V
                            result = torch.tensor([tok_w])
                        else:
                            result = torch.tensor([int(mc.host0(so["out"]).reshape(-1)[0].item())])
                    else:
                        result = torch.cat([x.float().reshape(-1) for x in mc.hosts(so["out"])])
                self._hp("h_out_read_wait", tq)
                if DEMB and LMH_TOPK <= 0 and result is not None:
                    self._tok_dev_val = int(result.reshape(-1)[0])
                self._add("out", t0)
            elif end[0] == "b1":
                # the card now runs the resident experts of layer L; the CPU lane computes the misses meanwhile
                self._cpu_lane(*self._pend)
            elif end[0] == "blocks":
                blocks = mc.host0(so["tb"]).to(torch.int64).numpy().reshape(-1)[:512]
                self.st.write_indices(p, blocks)
                self._add("blocks", t0)
            else:
                L = end[1]
                xr = mc.host0(so["xr"]).float().reshape(-1).numpy()
                self._add("read", t0)
                t0 = time.time()
                pool = mdl.pools[L]
                if DEVROUTE:
                    w = xr[H:H + K].astype(np.float32)
                    idx = (2 * np.rint(xr[H + K:H + 2 * K]) + np.rint(xr[H + 2 * K:H + 3 * K])).astype(np.int64)
                    miss = ~pool.resident(idx)
                elif self.PLAIN_SETR_C and pool is not None and getattr(pool, "dedup", None) is not None and SETR_RM_ON:
                    from flash_tp_spec import _setr_lib
                    X = xr[H:H + E][None]
                    Pp = np.exp(X - X.max(1, keepdims=True)); Pp /= Pp.sum(1, keepdims=True)
                    Pp = np.ascontiguousarray(Pp, np.float32)
                    IDX = np.empty((1, K), np.int64); W = np.empty((1, K), np.float32); MS = np.empty((1, K), np.uint8)
                    rc_ = _setr_lib().setr_route(Pp.ctypes.data, 1, E, K, pool.slot_of.ctypes.data, ND, mdl.experts.stats[L].ctypes.data,
                                                 pool._rb.data_ptr(), pool._rb.shape[2], pool._rb.shape[3], IDX.ctypes.data,
                                                 W.ctypes.data, MS.ctypes.data, mdl.hits[L].ctypes.data)
                    assert rc_ == 0
                    h_ = pool._rh if pool._rh_borrowed else ttnn.from_torch(pool._rb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                            mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                    ttnn.copy_host_to_device_tensor(h_, pool.rt)
                    idx, w, miss = IDX[0], W[0], MS[0].astype(bool)
                    mdl.tok_sel[L] = idx                     # stats / hits counted in C
                else:
                    idx, w = mdl.experts.route_logits(xr[H:H + E])
                    miss = pool.set_routing_packed(idx, w)
                if not (self.PLAIN_SETR_C and pool is not None and getattr(pool, "dedup", None) is not None and SETR_RM_ON and not DEVROUTE):
                    mdl.experts.stats[L, idx] += 1
                    mdl.tok_sel[L] = idx
                    mdl.hits[L] += (int((~miss).sum()), int(miss.sum()))
                self._add("setr", t0)
                if OVERLAP and pool is not None:
                    if self.ring is not None:
                        miss = self._stream(L, idx, w, miss)      # the rule's share goes to the ring, the rest stays CPU
                    self._pend = (L, idx, w, miss, xr)          # computed at the b1 boundary, overlapped with the card
                else:
                    self._cpu_lane(L, idx, w, miss, xr)
        mdl.pos[s] = p + 1
        for lay in mdl.layers:
            if lay["type"] != "linear_attention":
                lay["mix"].pos[s] = p + 1
        if mdl.swaps_per_token > 0:
            t0 = time.time(); mdl._adapt(); self._add("swap", t0)
        if DEV3:
            if DEV3_CHECK and not traced:
                self._dev3_check(s, so)
            self._d3_n[s] = len(mdl.ples[s].hist)
        if trace and not traced and os.environ.get("FLASH_TRACE", "1") == "1":
            self._capture(s, long_ctx)
        return result

    def _dev3_sync(self, s):
        """Card cbuf must equal the host cbuf before a token. The host hist grows by one per decode step (the card
        does the same), so any other change (prefill, reset) shows up as a length mismatch: reload the card cbuf."""
        from flash_ple_dev3 import DevPLEFinish
        ple = self.m.ples[s]
        if not hasattr(self, "_d3"):
            self._d3, self._d3_n, self._pf = {}, {}, {}
        if s not in self._d3:
            self._d3[s] = DevPLEFinish(self.mc, ple)
            self._d3_n[s] = -1
        if PLE_FUSE and hasattr(self, "_fl_plefuse") and s not in self._pf:
            self._pf[s] = self._fl_plefuse.FusedPLEFinish(self.mc, ple)
        if self._d3_n[s] != len(ple.hist):
            self._d3[s].load_cbuf(ple.cbuf)
            if s in self._pf:
                self._pf[s].load_cbuf(ple.cbuf)

    def _dev3_check(self, s, so):
        """pb35 standalone gate: device finish vs the host finish on the same inputs (host cbuf is advanced here)."""
        ple, mc = self.m.ples[s], self.mc
        pk_t, pv_t, hrm_t = self._ple_in
        hy = mc.host0(hrm_t).float().reshape(-1)
        pk_ = mc.host0(pk_t).float().reshape(-1)
        pv_ = mc.host0(pv_t).float().reshape(-1)
        ref = (hy.to(torch.bfloat16).float() + ple.finish(pk_, pv_, hy)).to(torch.bfloat16).float()
        dev = mc.host0(self.ple_buf).float().reshape(-1)
        pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
        maxabs = (dev - ref).abs().max().item()
        print(f"DEV3_CHECK step {len(ple.hist)} pcc {pcc:.6f} maxabs {maxabs:.5f}", flush=True)

    def _ring_call(self, x, w):
        """TPPool.__call__ for the ring: n = ring slots (indices 0..n-1) instead of the 10 routed experts."""
        rp, n_, c = self.ring, self.fb.RING, ckc()
        ug = ttnn.sparse_matmul(x, rp.gu, sparsity=rp.sparsity, indices=self.ring_idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=rp.cfg_gu, compute_kernel_config=c, dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, n_, 1, 2 * I))
        a = ttnn.multiply(ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, n_, 1, I])), ttnn.slice(ug, [0, 0, 0, I], [1, n_, 1, 2 * I])), w)
        dn = ttnn.sparse_matmul(a, rp.dn, sparsity=rp.sparsity, indices=self.ring_idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=rp.cfg_dn, compute_kernel_config=c,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        if dn.shape[-2] != 1:
            dn = ttnn.slice(dn, [0, 0, 0, 0], [1, n_, 1, H])
        out = ttnn.sum(ttnn.reshape(dn, (1, n_, 1, H)), dim=1, keepdim=True)
        return ttnn.to_memory_config(ttnn.reshape(out, (1, 1, 1, H)), ttnn.DRAM_MEMORY_CONFIG)

    def _stream(self, L, idx, w, miss):
        """Upload the rule's k misses per card into the ring (before B1, command queue 0), write the ring routing;
        returns the misses left for the CPU lane."""
        mdl, fb = self.m, self.fb
        gu, dn = mdl.experts.maps[L]
        rows = torch.zeros(2, 1, 32, 32)
        left = miss.copy()
        picks = []
        for c in range(ND):
            mine = [j for j in range(len(idx)) if miss[j] and idx[j] % ND == c]
            picks.append(mine[: fb.choose_k(len(mine), self.bal)])
        for s_ in range(fb.RING):
            want = [(L, int(idx[picks[c][s_]])) if s_ < len(picks[c]) else self.ring_at[c][s_] for c in range(ND)]
            if any(want[c] != self.ring_at[c][s_] for c in range(ND)):
                ex = [want[c][1] if want[c] is not None else int(self.ring.expert_at[c, s_]) for c in range(ND)]
                mp = [mdl.experts.maps[want[c][0]] if want[c] is not None else (gu, dn) for c in range(ND)]
                mdl.upl(self.ring, s_, [mp[c][0][ex[c]] for c in range(ND)], [mp[c][1][ex[c]] for c in range(ND)])
                for c in range(ND):
                    self.ring_at[c][s_] = want[c]
        for c in range(ND):
            for s_, j in enumerate(picks[c]):
                rows[c, 0, 0, s_] = float(s_); rows[c, 0, 1, s_] = float(w[j]); left[j] = False
        ttnn.copy_host_to_device_tensor(self.mc.host_parts([r.view(1, 1, 32, 32).to(torch.bfloat16) for r in rows],
                                                           ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), self.rt_ring)
        self.n_streamed = getattr(self, "n_streamed", 0) + int(sum(len(p_) for p_ in picks))
        return left

    def _cpu_lane(self, L, idx, w, miss, xr):
        """Misses of layer L on the CPU lane, result into ry[L] (zero row when there are none)."""
        mdl, mc = self.m, self.mc
        if ND == 1 and miss.any():             # one card: every expert is resident, so a miss is a bug
            raise RuntimeError(f"ND=1 layer {L}: {int(miss.sum())} expert misses, no CPU lane")
        if miss.any():
            t0 = time.time()
            gu, dn = mdl.experts.maps[L]
            y = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I,
                            np.ascontiguousarray(xr[:H]))
            ttnn.copy_host_to_device_tensor(mc.host_parts([torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16), mdl.zrow[1]],
                                                          ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
            self.ry_zero[L] = False
            self._add("cpu", t0)
        elif not self.ry_zero[L]:
            ttnn.copy_host_to_device_tensor(mc.host_parts(mdl.zrow, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
            self.ry_zero[L] = True

    def _capture(self, s, long_ctx):
        from flash_qsa import bump_views
        bump_views(self.st)
        mc = self.mc
        tids, outs = [], []
        o = {}
        self._capturing = True             # D4 SHMERGE: bookkeeping (the merged dispatch is NOT capture-gated - see _sm_for)
        try:
            for seg in self.plans[long_ctx]:
                tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
                self._run(seg["ops"], s, o)
                ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
                tids.append(tid); outs.append(dict(o))
        finally:
            self._capturing = False
        if os.environ.get("D1_DROP_L1", "1") == "1":
            # as in TPDecoder2: L1 intermediates the host never reads would block later prefill kernels' L1
            def l1(t):
                if isinstance(t, (list, tuple)):
                    return any(l1(x) for x in t)
                try:
                    return t.memory_config().buffer_type == ttnn.BufferType.L1
                except Exception:
                    return False
            outs = [{k: v for k, v in d.items() if not l1(v)} for d in outs]
            o.clear()
        self.traces[(s, long_ctx)] = (tids, outs)
