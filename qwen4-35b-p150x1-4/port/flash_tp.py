# flash1: Qwen3.8-Flash-Next with tensor + expert parallelism on a (1, 2) mesh of p150a cards.
#   - hyper state, Gated Residual, router, indexer, PLE projections, final mixer: replicated (computed on both cards)
#   - GDN: 8 key / 24 value heads per card (heads are independent), out_proj row split -> all-reduce
#   - QSA attention: 12 query heads + 1 KV head per card, KV cache of that head only; indexer replicated, so both
#     cards select the same blocks; o_proj row split -> all-reduce
#   - routed experts: owner = expert id % 2; each card has an adaptive slot pool of its own experts; experts that are
#     not resident on their owner are computed by the CPU lane (one host CPU for both cards)
#   - shared expert: gate/up column split, down row split; added to the expert partials -> one all-reduce
#   - LM head: vocab split, both halves read
# All-reduce = all-gather (fabric, direct links) + sum.
import json, math, os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import ttnn
import flash_cfg as C_
from flash_cfg import NL, kblock

import bfp

DF2_GDNFUSE = os.environ.get("DF2_GDNFUSE", "0") == "1"
# Qwen4 default (adopted 7 Dec 2026, main session): the fused GDN prefill op is on by default - counted 8k
# 965 -> 1,094 tok/s (quiet host, ABBA), GSM-400 376 vs 378, needles 8k 20/20, 16k 19/20 (same miss).
# Deliberately NOT a default flip in the shared ep0 tree: Drama 3 and qwen36 use the same GDN op and are
# not gated on this change. QWEN36_GDN_FUSED_PREFILL=0 reverts.
os.environ.setdefault("QWEN36_GDN_FUSED_PREFILL", "1")
os.environ.setdefault("QWEN36_GDN_OBH", "1")
import mmcfg
from flash_card import (E, EPS, H, HC, I, K, LAYER_TYPES, PFX, WMAP, GatedResidual, HostExperts, HostPLE, ckc, hf,
                        compute_rope_freqs)
from flash_stage import GU_PAGES, DN_PAGES, PageCopy, EXPERT_BYTES

# tensor caches store mesh coordinates: one cache per mesh shape
ND = C_.ND                                             # cards (flash_cfg: FLASH_ND)
_OUT_ROOT = os.environ.get("Q4_CACHE_DIR", "/out")
CACHE_TP = Path(os.environ.get("FLASH_TTCACHE_TP", f"{_OUT_ROOT}/ttcache_tp_nd1" if ND == 1 else (
    f"{_OUT_ROOT}/ttcache_tp4" if ND == 4 else (
    f"{_OUT_ROOT}/ttcache_tp" if os.environ.get("FLASH_MESH", "1,2") == "1,2" else f"{_OUT_ROOT}/ttcache_tp21"))))
SETR_RM = os.environ.get("FLASH_SETR_RM", "1") == "1"



def fused_to_fast(fused, fs):
    """PB6g: fused history [1, 3, D] -> the four [1, 1, D] tensors (fs[0] = scratch, fs[1..3] = rows 0..2)."""
    D = int(fused.shape[2])
    for k in range(3):
        ttnn.copy(ttnn.slice(fused, [0, k, 0], [1, k + 1, D], memory_config=ttnn.DRAM_MEMORY_CONFIG), fs[k + 1])


def fast_to_fused(fs, fused):
    """PB6g: inverse of fused_to_fast (prefill writes the fused tensor)."""
    ttnn.copy(ttnn.concat([fs[1], fs[2], fs[3]], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG), fused)

class MeshCtx:
    def __init__(self, trace_mb=0):
        from models.tt_transformers.tt.ccl import TT_CCL
        # P5-prep: 4-card meshes need the descriptor in the process env (Inkling's way); unset = auto discovery (2-card pair works without it)
        if os.environ.get("FLASH_MGD"):
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = os.environ["FLASH_MGD"]
        # ND=1: one card, no fabric, no CCL (allreduce is the identity)
        if ND > 1:
            _topo_env = os.environ.get("Q4_DF2_CCL_TOPO", os.environ.get("PFL_CCL_TOPO", "")).lower()
            _mgd_s = os.environ.get("TT_MESH_GRAPH_DESC_PATH", "").lower()
            _use_ring = (_topo_env == "ring") or (not _topo_env and ND == 4 and "ring" in _mgd_s)
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if _use_ring else ttnn.FabricConfig.FABRIC_1D)
        # (1, 2) by default; (2, 1) for the DeepSeek prefill MoE ops (dispatch needs its neighbours on axis 0)
        self.shape = tuple(int(v) for v in os.environ.get("FLASH_MESH", "1,2" if ND == 2 else f"1,{ND}").split(","))
        self.tp_axis = 1 if self.shape == (1, ND) else 0     # the axis the two cards lie on
        self.one_axis = 1 - self.tp_axis                     # the size-1 axis (no sequence sharding)
        self.mesh = ttnn.open_mesh_device(ttnn.MeshShape(*self.shape), l1_small_size=32768, trace_region_size=trace_mb << 20,
                                          num_command_queues=int(os.environ.get("FLASH_NCQ", "2" if os.environ.get("FLASH_SWAP_CQ1", "1") == "1" else "1")))
        self.ccl = TT_CCL(self.mesh) if ND > 1 else None

    def close(self):
        ttnn.close_mesh_device(self.mesh)
        if ND > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    def rep(self, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, cache=None):
        return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), cache_file_name=str(cache) if cache else None)

    def shard(self, parts, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, cache=None):
        """Per-card tensors (same shape): device c gets parts[c] (concatenated along dim 0, then split along dim 0,
        so the per-card tensor keeps the part's own shape and rank)."""
        p = [x.contiguous() for x in parts]
        st = torch.cat(p, dim=0)
        return ttnn.as_tensor(st, dtype=dtype, layout=layout, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0), cache_file_name=str(cache) if cache else None)

    def host_parts(self, parts, dtype, layout):
        """Host tensor with per-card shards (for copy_host_to_device_tensor into a sharded device tensor)."""
        return ttnn.from_torch(torch.cat([x.contiguous() for x in parts], dim=0), dtype=dtype, layout=layout,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))

    def dev_parts(self, parts, dtype, layout):
        return ttnn.from_torch(torch.cat([x.contiguous() for x in parts], dim=0), dtype=dtype, layout=layout, device=self.mesh,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))

    def host0(self, t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

    def hosts(self, t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    def _ccl_topo(self):
        _topo_env = os.environ.get("Q4_DF2_CCL_TOPO", os.environ.get("PFL_CCL_TOPO", "")).lower()
        _mgd_s = os.environ.get("TT_MESH_GRAPH_DESC_PATH", "").lower()
        if _topo_env == "ring" or (not _topo_env and ND == 4 and "ring" in _mgd_s):
            return ttnn.Topology.Ring
        return ttnn.Topology.Linear

    def _ccl_links(self):
        ov = int(os.environ.get("PFL_CCL_LINKS", "0"))
        if ov > 0:
            return ov
        env_l = os.environ.get("Q4_DF2_CCL_LINKS", "")
        if env_l:
            return max(1, int(env_l))
        if ND == 4:
            return 2
        if self.ccl is not None and hasattr(self.ccl, "get_num_links"):
            try:
                return max(1, int(self.ccl.get_num_links(self.tp_axis)))
            except Exception:
                pass
        return 1


    def _get_ring_ag4(self):
        ag4 = getattr(self, "_ring_ag4", None)
        if ag4 is None:
            from fl_ccl4 import RingAG4
            ag4 = self._ring_ag4 = RingAG4(self.mesh)
            print("[LEVER TP4_FAST_CCL active] 1-prog 4c 2-link direct-EDM bidirectional mcast AG", flush=True)
        return ag4

    def all_gather_l1(self, t, num_links=None):
        """Trace-safe L1 all_gather_async along dim=1 for [1,1,M<=32,H] -> [1,ND,M,H] in L1 (Ring or Linear)."""
        if ND == 1:
            return t
        if t.memory_config().is_sharded():
            t = ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG)
        if (
            ND == 4
            and os.environ.get("Q4_TP4_FAST_CCL", "0") == "1"
            and len(t.shape) == 4
            and int(t.shape[0]) == 1
            and int(t.shape[1]) == 1
            and int(t.shape[2]) <= 32
            and int(t.shape[3]) % 128 == 0
            and t.dtype == ttnn.bfloat16
            and t.layout == ttnn.TILE_LAYOUT
        ):
            return self._get_ring_ag4()(t)
        links = num_links if num_links is not None else self._ccl_links()
        pbuf = None
        if os.environ.get("Q4_TP4_PERSIST_CCL", "0") == "1":
            bufs = getattr(self, "_ag_l1_bufs", None)
            if bufs is None:
                bufs = self._ag_l1_bufs = {}
                self._ag_l1_rot = {}
            shp = list(t.shape)
            shp[1] = ND
            key = (tuple(shp), str(t.dtype), str(t.layout))
            pair = bufs.get(key)
            if pair is None:
                pair = [
                    ttnn.allocate_tensor_on_device(ttnn.Shape(shp), t.dtype, t.layout, self.mesh, ttnn.L1_MEMORY_CONFIG),
                    ttnn.allocate_tensor_on_device(ttnn.Shape(shp), t.dtype, t.layout, self.mesh, ttnn.L1_MEMORY_CONFIG),
                ]
                bufs[key] = pair
                self._ag_l1_rot[key] = 0
            idx = self._ag_l1_rot[key]
            self._ag_l1_rot[key] = idx ^ 1
            pbuf = pair[idx]
        return ttnn.experimental.all_gather_async(
            t, persistent_output_buffer=pbuf, dim=1,
            multi_device_global_semaphore=self.ccl.get_and_cycle_ag_semaphore_handles(self.tp_axis),
            num_links=links, cluster_axis=self.tp_axis, topology=self._ccl_topo(),
            memory_config=ttnn.L1_MEMORY_CONFIG,
            barrier_semaphore=self.ccl.get_and_cycle_barrier_semaphore_handle(self.tp_axis),
        )

    def allreduce(self, t):
        """[1,1,M,N] partials -> their sum on all cards (ND=1: one card, nothing to sum)."""
        if ND == 1:
            return t
        M, N = t.shape[-2], t.shape[-1]
        links = self._ccl_links() if (M >= 256 and (os.environ.get("PFL_CCL_FAST", "0") == "1" or os.environ.get("Q4_DF2_AR_FAST", "0") == "1")) else 1
        g = ttnn.experimental.all_gather_async(t, persistent_output_buffer=None, dim=1,
                                               multi_device_global_semaphore=self.ccl.get_and_cycle_ag_semaphore_handles(self.tp_axis),
                                               num_links=links, cluster_axis=self.tp_axis, topology=self._ccl_topo(),
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                               barrier_semaphore=self.ccl.get_and_cycle_barrier_semaphore_handle(self.tp_axis))
        if M >= 256:
            acc = ttnn.slice(g, [0, 0, 0, 0], [1, 1, M, N])
            for c in range(1, ND):
                sc = ttnn.slice(g, [0, c, 0, 0], [1, c + 1, M, N])
                nacc = ttnn.add(acc, sc)
                ttnn.deallocate(acc); ttnn.deallocate(sc)
                acc = nacc
            ttnn.deallocate(g)
            return acc
        return ttnn.sum(g, dim=1, keepdim=True)

    def reduce_scatter_seq(self, t):
        """[1,1,M,N] partials -> [1,1,M//ND,N] reduced & sequence-sharded across dim=2 (opt-in PFL_SP_HC=1)."""
        if ND == 1:
            return t
        links = min(self._ccl_links(), max(1, (t.shape[-2] // ND) // 32))
        kw = dict(
            persistent_output_buffers=None, dim=2,
            multi_device_global_semaphore=self.ccl.get_and_cycle_rs_semaphore_handles(self.tp_axis),
            barrier_semaphore=self.ccl.get_and_cycle_barrier_semaphore_handle(self.tp_axis),
            num_links=links, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self._ccl_topo(), cluster_axis=self.tp_axis,
        )
        if links == 4 and t.dtype == ttnn.bfloat8_b:
            kw["chunks_per_sync"] = int(os.environ.get("PFL_RS_CPS", "4"))
            kw["num_workers_per_link"] = int(os.environ.get("PFL_RS_NW", "4"))
        return ttnn.experimental.reduce_scatter_minimal_async(t, **kw)

    def allgather_seq(self, t):
        """[1,1,M//ND,N] sequence-sharded -> [1,1,M,N] replicated across dim=2 (opt-in PFL_SP_HC=1)."""
        if ND == 1:
            return t
        links = min(self._ccl_links(), max(1, t.shape[-2] // 32))
        use_bf8 = os.environ.get("PFL_AG_BFP8", "0") == "1" and t.dtype == ttnn.bfloat16 and t.shape[-2] >= 256
        tin = ttnn.typecast(t, ttnn.bfloat8_b) if use_bf8 else t
        kw = dict(
            persistent_output_buffer=None, dim=2,
            multi_device_global_semaphore=self.ccl.get_and_cycle_ag_semaphore_handles(self.tp_axis),
            num_links=links, cluster_axis=self.tp_axis, topology=self._ccl_topo(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=self.ccl.get_and_cycle_barrier_semaphore_handle(self.tp_axis),
        )
        ag_nw = int(os.environ.get("PFL_AG_NW", "0"))
        if ag_nw > 0 and links == 4:
            kw["num_workers_per_link"] = ag_nw
            ag_cps = int(os.environ.get("PFL_AG_CPS", "0"))
            if ag_cps > 0:
                kw["chunks_per_sync"] = ag_cps
        g = ttnn.experimental.all_gather_async(tin, **kw)
        if use_bf8:
            ttnn.deallocate(tin)
            out = ttnn.typecast(g, ttnn.bfloat16)
            ttnn.deallocate(g)
            return out
        return g

    def shard_h_seq(self, h):
        """Replicated [1,HC,C,H] -> sequence-sharded [1,HC,C//ND,H] along dim=2 (device-only, 1.72 ms direct RS)."""
        if ND == 1:
            return h
        hs = ttnn.multiply(h, 1.0 / ND)
        out = self.reduce_scatter_seq(hs)
        ttnn.deallocate(hs)
        return out


# ---------------- GDN: per-card head shard on the stock functional path ----------------
def build_gdn_tp(mc, sd, la, cdir):
    from models.demos.blackhole.qwen36.tt.gdn import GDNConfig, Qwen36GatedDeltaNet
    from models.demos.blackhole.qwen36.tt.gdn.weights import GDNWeights
    from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_seq import create_chunk_masks_seq
    m = mc.mesh
    qkv = sd[la + "in_proj_qkv.weight"]; conv = sd[la + "conv1d.weight"]
    QK, V, QKT = C_.GDN_QK_CARD, C_.GDN_V_CARD, C_.GDN_KH * C_.GDN_DK          # 1024, 3072, 2048 for Flash-Next
    rows = lambda c: torch.cat([torch.arange(c * QK, (c + 1) * QK), torch.arange(QKT + c * QK, QKT + (c + 1) * QK),
                                torch.arange(2 * QKT + c * V, 2 * QKT + (c + 1) * V)])
    R = [rows(c) for c in range(ND)]
    vh = C_.GDN_VH // ND
    vs = lambda c: slice(c * vh, (c + 1) * vh)
    zs = lambda c: slice(c * V, (c + 1) * V)
    w = dict(
        qkv=mc.shard([qkv[R[c]].T for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b), cache=cdir / ("gdn.qkv.dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else "gdn.qkv")),
        a=mc.shard([sd[la + "in_proj_a.weight"][vs(c)].T for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b), cache=cdir / ("gdn.a.dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else "gdn.a")),
        b=mc.shard([sd[la + "in_proj_b.weight"][vs(c)].T for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b), cache=cdir / ("gdn.b.dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else "gdn.b")),
        z=mc.shard([sd[la + "in_proj_z.weight"][zs(c)].T for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b), cache=cdir / ("gdn.z.dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else "gdn.z")),
        o=mc.shard([sd[la + "out_proj.weight"][:, zs(c)].T for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b), cache=cdir / ("gdn.o.dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else "gdn.o")),
        ab=mc.shard([torch.cat([sd[la + "in_proj_a.weight"][vs(c)].T, sd[la + "in_proj_b.weight"][vs(c)].T], 1) for c in range(ND)], dtype=(ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b),
                    cache=cdir / "gdn.ab"),
    )
    A_log = mc.shard([sd[la + "A_log"][vs(c)].float() for c in range(ND)], dtype=ttnn.bfloat16, cache=cdir / "gdn.alog")
    dt_bias = mc.shard([sd[la + "dt_bias"][vs(c)].float() for c in range(ND)], dtype=ttnn.bfloat16, cache=cdir / "gdn.dtb")
    taps = lambda sel: [mc.shard([conv[R[c][sel]][:, 0, k].float().view(1, 1, -1) for c in range(ND)], dtype=ttnn.bfloat16)
                        for k in range(4)]
    fused_taps = taps(slice(None))
    gw = GDNWeights(
        qkv_proj_weight=w["qkv"], q_proj_weight=None, k_proj_weight=None, v_proj_weight=None,
        a_proj_weight=w["a"], b_proj_weight=w["b"], g_proj_weight=w["z"], o_proj_weight=w["o"],
        q_conv_weight=None, k_conv_weight=None, v_conv_weight=None, q_conv_bias=None, k_conv_bias=None, v_conv_bias=None,
        A_log=A_log, dt_bias=dt_bias, o_norm_weight=mc.rep(sd[la + "norm.weight"], cache=cdir / "gdn.norm"),
        A_neg=ttnn.neg(ttnn.exp(A_log)),
        q_weight_taps=taps(slice(0, QK)), k_weight_taps=taps(slice(QK, 2 * QK)), v_weight_taps=taps(slice(2 * QK, 2 * QK + V)),
        q_bias_dev=None, k_bias_dev=None, v_bias_dev=None, fused_conv_weight_taps=fused_taps, fused_conv_bias_dev=None,
        ab_proj_weight=w["ab"], mega_fused_weight=None, mega_qkv_dim=None, mega_a_dim=None, mega_b_dim=None, mega_g_dim=None,
        use_chunk_seq_prefill=True, chunk_seq_masks_long=create_chunk_masks_seq(128, m))
    g = Qwen36GatedDeltaNet.__new__(Qwen36GatedDeltaNet)
    cfg = GDNConfig(num_heads=C_.GDN_KH // ND, num_v_heads=vh, head_k_dim=C_.GDN_DK, head_v_dim=C_.GDN_DV,
                    conv_kernel_size=C_.GDN_CONV, norm_eps=EPS, q_dim=QK, k_dim=QK, v_dim=V)
    g.device, g.cfg = m, cfg
    g.num_heads, g.num_v_heads, g.head_k_dim, g.head_v_dim = C_.GDN_KH // ND, vh, C_.GDN_DK, C_.GDN_DV
    g.conv_kernel_size, g.norm_eps, g.long_prefill_chunk_size = C_.GDN_CONV, EPS, 128
    lofi = getattr(ttnn.MathFidelity, os.environ.get("QWEN36_DECODE_MATH_FIDELITY", "LoFi"))
    g.compute_kernel_config = ttnn.WormholeComputeKernelConfig(math_fidelity=lofi, fp32_dest_acc_en=True, packer_l1_acc=False)
    g.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(math_fidelity=lofi, fp32_dest_acc_en=True, packer_l1_acc=True)
    g.weights = gw
    g.recurrent_state = None
    g.conv_state_q = g.conv_state_k = g.conv_state_v = None
    g.fused_conv_state = g.split_conv_state = None
    g.use_inplace_state = False
    g._chunk_inplace_state = False
    return g


E1B = os.environ.get("Q4_E1B", "1") == "1"   # stk2: shared-expert gate as a broadcast sigmoid (no E1 matmul)


class TPShared:
    """Shared expert: [gate|up] columns split (320 + 320 per card) + the gate column; down rows split -> partial."""

    def __init__(self, mc, sd, p, cdir, E1):
        gp, up_, dn = (sd[f"{p}.mlp.shared_expert.{n}_proj.weight"] for n in ("gate", "up", "down"))
        sg = sd[f"{p}.mlp.shared_expert_gate.weight"].T
        h = I // ND
        f = [torch.cat([gp[c * h:(c + 1) * h].T, up_[c * h:(c + 1) * h].T, torch.nn.functional.pad(sg, (0, 31))], 1) for c in range(ND)]
        self.dl = None
        SHMM = os.environ.get("Q4_SHMM", "1") == "1"
        if os.environ.get("Q4_SHDS", "1") == "1" and not SHMM:   # pb21 lever A: gate|up as a DRAM-sharded matmul (fl_dram.DramLin), N padded to 256
            from fl_dram import DramLin
            NP = -(-f[0].shape[1] // 256) * 256
            f = [torch.nn.functional.pad(t, (0, NP - t.shape[1])) for t in f]
            self.f = mc.shard(f, cache=cdir / "tp.sh.fp")
            self.dl = DramLin(self.f, f[0].shape[0], NP, ckc(), ncore=8)
        else:
            NP = -(-f[0].shape[1] // 32) * 32
            f = [torch.nn.functional.pad(t, (0, NP - t.shape[1])) for t in f]
            if SHMM:
                print("[LEVER SHMM active] shared gate|up 1D matmul N", NP, "down key on", flush=True)
            self.f = mc.shard(f, cache=cdir / ("tp.sh.fmm" if SHMM else "tp.sh.f"))                              # [2560, 672] per card
        self.d = mc.shard([dn[:, c * h:(c + 1) * h].T for c in range(ND)], cache=cdir / "tp.sh.d")   # [320, 2560]
        self.E1, self.h = E1, h
        self._shf_p1 = self._shf_p2 = self._shf_run = None
        if os.environ.get("Q4_SH_FUSE_BF8", "0") == "1" and ND in (1, 2, 4):
            import sys as _sys
            _wdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsfp4", "wrapper")
            if _wdir not in _sys.path:
                _sys.path.insert(0, _wdir)
            from shfuse_bf8 import pack_shfuse_p1, pack_shfuse_p2, get_shfuse_runner
            sg_1 = sd[f"{p}.mlp.shared_expert_gate.weight"]
            p1s = [pack_shfuse_p1(gp[c * h:(c + 1) * h], up_[c * h:(c + 1) * h], sg_1) for c in range(ND)]
            p2s = [pack_shfuse_p2(dn[:, c * h:(c + 1) * h]) for c in range(ND)]
            self._shf_p1 = mc.shard(p1s, dtype=ttnn.bfloat8_b, cache=cdir / "tp.shf.p1")
            self._shf_p2 = mc.shard(p2s, dtype=ttnn.bfloat8_b, cache=cdir / "tp.shf.p2")
            self._shf_run = get_shfuse_runner(mc.mesh, ND)

    def __call__(self, x):
        c, M, h = ckc(), x.shape[-2], self.h
        if self._shf_run is not None and 1 <= M <= 32 and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT:
            return self._shf_run(x, self._shf_p1, self._shf_p2)
        if os.environ.get("PFL_SH_FAST", "0") == "1" and ND == 1 and M >= 128 and M % 32 == 0:
            import fl_sh_pf
            return fl_sh_pf.sh_forward(self, x)
        if self.dl is not None and M == 1:
            y = ttnn.reshape(self.dl(ttnn.reshape(x, (1, 1, x.shape[-1]))), (1, 1, M, self.dl.N))
        else:
            y = mmcfg.mm(x, self.f, compute_kernel_config=c)
        if os.environ.get("Q4_TO2", "1") == "1":   # pb13 lever 2: silu fused into the multiply (shared expert only)
            a = ttnn.multiply(ttnn.slice(y, [0, 0, 0, 0], [1, 1, M, h]), ttnn.slice(y, [0, 0, 0, h], [1, 1, M, 2 * h]),
                              input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        else:
            a = ttnn.multiply(ttnn.silu(ttnn.slice(y, [0, 0, 0, 0], [1, 1, M, h])), ttnn.slice(y, [0, 0, 0, h], [1, 1, M, 2 * h]))
        o = mmcfg.mm(a, self.d, compute_kernel_config=c)
        if E1B:
            # stk2 Q4_E1B (default 0): E1 is a [32, 2048] matrix with one 1.0 in row 0, i.e. the matmul copies the gate
            # column 2h to every output column. The broadcast sigmoid of that one column is the same values
            # (op-survey-b 3b: bit-identical) without the matmul.
            s = ttnn.sigmoid(ttnn.slice(y, [0, 0, 0, 2 * h], [1, 1, M, 2 * h + 1]))
            return ttnn.multiply(o, s)
        s = mmcfg.mm(ttnn.sigmoid(ttnn.slice(y, [0, 0, 0, 2 * h], [1, 1, M, 2 * h + 32])), self.E1, compute_kernel_config=c)
        return ttnn.multiply(o, s)


class TPDenseMLP:
    """Dense SwiGLU MLP for models without routed experts: gate / up columns split over the cards, down rows split ->
    partial sum (all-reduced by the caller, like the shared expert). FLASH_DENSE_TEST uses the shared expert's weights."""

    def __init__(self, mc, sd, p, cdir):
        names = ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj") if C_.DENSE_TEST \
            else ("gate_proj", "up_proj", "down_proj")
        gp, up_, dn = (sd[f"{p}.mlp.{n}.weight"] for n in names)
        h = gp.shape[0] // ND
        self.f = mc.shard([torch.cat([gp[c * h:(c + 1) * h].T, up_[c * h:(c + 1) * h].T], 1) for c in range(ND)],
                          cache=cdir / "tp.dense.f")
        self.d = mc.shard([dn[:, c * h:(c + 1) * h].T for c in range(ND)], cache=cdir / "tp.dense.d")
        self.h = h

    def __call__(self, x):
        c, M, h = ckc(), x.shape[-2], self.h
        y = mmcfg.mm(x, self.f, compute_kernel_config=c)
        a = ttnn.multiply(ttnn.silu(ttnn.slice(y, [0, 0, 0, 0], [1, 1, M, h])), ttnn.slice(y, [0, 0, 0, h], [1, 1, M, 2 * h]))
        return mmcfg.mm(a, self.d, compute_kernel_config=c)


SWAP_ASYNC = os.environ.get("FLASH_SWAP_ASYNC", "1") == "1"
DBG_STAGE = os.environ.get("DF2_DBG", "0") == "1"   # D3c: capture per-layer stages into self._dbg_dec
SWAP_CQ1 = os.environ.get("FLASH_SWAP_CQ1", "1") == "1"   # swap uploads on CQ1, overlapped with the MTP / compute   # expert swap reads in the background


DROP_RESIDENT = os.environ.get("FLASH_DROP_RESIDENT", "0") == "1"
_DROP_FD = {}
_DROP_STATS = {"dropped_mb": 0.0, "willneed_mb": 0.0}


_DROP_EX = None
_LIBC = None


def _expert_range_now(addr, B, fn, off, advice):
    import ctypes
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    if advice == "drop" and addr:
        _LIBC.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(B), 4)          # MADV_DONTNEED
    fd = _DROP_FD.get(fn)
    if fd is None:
        fd = _DROP_FD[fn] = os.open(fn, os.O_RDONLY)
    os.posix_fadvise(fd, off, B, os.POSIX_FADV_DONTNEED if advice == "drop" else os.POSIX_FADV_WILLNEED)
    _DROP_STATS["dropped_mb" if advice == "drop" else "willneed_mb"] += B / 1e6


def _expert_range(mm, e, advice):
    """Queue madvise / fadvise of one expert row of a memmapped [E, B] store (offset 0) on a background thread."""
    global _DROP_EX
    fn = getattr(mm, "filename", None)
    if fn is None or getattr(mm, "_mmap", None) is None:
        return
    B = mm.shape[1]
    row = mm[int(e)]
    addr = row.ctypes.data if advice == "drop" else 0
    if _DROP_EX is None:
        from concurrent.futures import ThreadPoolExecutor
        _DROP_EX = ThreadPoolExecutor(1)
    _DROP_EX.submit(_expert_range_now, addr, B, fn, getattr(mm, "offset", 0) + int(e) * B, advice)


class TPUploader:
    """Raw tile bytes -> slot `slot` of a pool on both cards at once (card c gets bytes[c]); staging + page copy."""

    def __init__(self, mc):
        self.mc = mc
        self.sg = mc.dev_parts([torch.zeros(1, 1, GU_PAGES, 144, dtype=torch.int32)] * ND, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self.sd = mc.dev_parts([torch.zeros(1, 1, DN_PAGES, 144, dtype=torch.int32)] * ND, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self.copy = PageCopy(mc.mesh)
        self.n = 0; self.s = 0.0
        self.staged_i = None
        if SWAP_CQ1:
            ns = int(os.environ.get("FLASH_SWAP_STAGES", "8"))
            self.sg_s = [mc.dev_parts([torch.zeros(1, 1, GU_PAGES, 144, dtype=torch.int32)] * ND, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(ns)]
            self.sd_s = [mc.dev_parts([torch.zeros(1, 1, DN_PAGES, 144, dtype=torch.int32)] * ND, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(ns)]

    @staticmethod
    def stage(gus, dns):
        """Host only, thread-safe: the per-card byte rows of one slot (reads the expert pages), as host_parts concatenates them."""
        g = torch.cat([torch.from_numpy(np.asarray(x)[: GU_PAGES * 576].view(np.int32)).view(1, 1, GU_PAGES, 144).contiguous() for x in gus], dim=0)
        d = torch.cat([torch.from_numpy(np.asarray(x)[: DN_PAGES * 576].view(np.int32)).view(1, 1, DN_PAGES, 144).contiguous() for x in dns], dim=0)
        return g, d

    def __call__(self, pool, slot, gus, dns):
        t = time.time()
        if self.staged_i is not None:             # SWAP_CQ1: bytes already in staging slot staged_i (written on CQ1)
            i, self.staged_i = self.staged_i, None
            self.copy(self.sg_s[i], pool.gu, GU_PAGES, slot * GU_PAGES)
            self.copy(self.sd_s[i], pool.dn, DN_PAGES, slot * DN_PAGES)
            self.n += 1; self.s += time.time() - t
            return
        pre, self.pre = getattr(self, "pre", None), None
        g, d = pre if pre is not None else self.stage(gus, dns)
        shard = ttnn.ShardTensorToMesh(self.mc.mesh, dim=0)
        hg = ttnn.from_torch(g, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard)
        hd = ttnn.from_torch(d, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard)
        ttnn.copy_host_to_device_tensor(hg, self.sg)
        self.copy(self.sg, pool.gu, GU_PAGES, slot * GU_PAGES)
        ttnn.copy_host_to_device_tensor(hd, self.sd)
        self.copy(self.sd, pool.dn, DN_PAGES, slot * DN_PAGES)
        self.n += 1; self.s += time.time() - t


class TPPool:
    """Per-card slot pools of one layer: card c holds S slots of its own experts (id % 2 == c)."""

    def __init__(self, mc, L, order, S, upl, maps):
        self.mc, self.L, self.S, self.upl, self.maps = mc, L, S, upl, maps
        m = mc.mesh
        self.gu = ttnn.empty([1, S, H, 2 * I], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.dn = ttnn.empty([1, S, I, H], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.slot_of = np.full((ND, E), -1, np.int64)
        self.expert_at = np.full((ND, S), -1, np.int64)
        own = [[e for e in order if e % ND == c][:S] for c in range(ND)]
        self.tab = mc.dev_parts([torch.zeros(E, 32, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self._defer_tab = True
        for s in range(S):
            self._set(s, [own[c][s] if s < len(own[c]) else own[c][0] for c in range(ND)])
        self._defer_tab = False
        self.update_table()
        self.sparsity = mc.rep(torch.ones(1, 1, 1, S, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT)
        from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
        self.cfg_gu = _build_sparse_matmul_config(1, 2 * I, in0_block_w=kblock(H, 10))
        self.cfg_dn = _build_sparse_matmul_config(1, H, in0_block_w=kblock(I, 10))
        self.idx = mc.dev_parts([torch.zeros(1, 1, 1, K, dtype=torch.int32)] * ND, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        self.w = mc.dev_parts([torch.zeros(1, K, 1, 1, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        # packed routing input (one host write per layer): row 0 = slot ids (bf16-exact, < 256), row 1 = weights
        self.rt = mc.dev_parts([torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)] * ND, ttnn.bfloat16,
                               ttnn.ROW_MAJOR_LAYOUT if SETR_RM else ttnn.TILE_LAYOUT)
        if SETR_RM:
            # one persistent row-major host buffer per pool (both cards, the host_parts layout): from_torch borrows it,
            # so a routing write is an in-place fill + one copy (no torch.zeros / tilize / shard mapping per layer).
            # Per pool, so the previous write of this buffer (one token earlier) has long been consumed.
            self._rb = torch.zeros(ND, 1, 32, 32, dtype=torch.bfloat16)
            self._rh = ttnn.from_torch(self._rb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                       mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
            self._rb[ND - 1, 0, 0, 0] = 7.0                     # last card (ND=2: card 1, as before; ND=1: card 0)
            chk = ttnn.to_torch(ttnn.get_device_tensors(self._rh)[ND - 1])
            self._rh_borrowed = float(chk.reshape(-1)[0]) == 7.0
            self._rb.zero_()
            self._cards = np.arange(ND).reshape(ND, 1)

    def _set(self, slot, experts):
        gu, dn = self.maps
        for c in range(ND):
            old = self.expert_at[c, slot]
            if old >= 0 and self.slot_of[c, old] == slot:
                self.slot_of[c, old] = -1
        olds = [int(self.expert_at[c, slot]) for c in range(ND)]
        self.upl(self, slot, [gu[e] for e in experts], [dn[e] for e in experts])
        for c, e in enumerate(experts):
            self.expert_at[c, slot] = e
            self.slot_of[c, e] = slot
        if DROP_RESIDENT:
            for c, e in enumerate(experts):
                if int(e) % ND == c:                          # resident on its owner card: the host never needs it
                    _expert_range(gu, e, "drop"); _expert_range(dn, e, "drop")
            for c, o in enumerate(olds):
                if o >= 0 and o != int(experts[c]) and self.slot_of[c, o] < 0 and o % ND == c:
                    _expert_range(gu, o, "willneed"); _expert_range(dn, o, "willneed")
        if not getattr(self, "_defer_tab", False):
            self.update_table()

    def resident(self, idx):
        """Mask over the 10 experts: resident on their owner card (the card computes them)."""
        own = idx % ND
        return self.slot_of[own, idx] >= 0

    def update_table(self):
        """Per-card expert table [512, 32]: col 0 slot, col 1 = 1 if this card owns and holds the expert, col 2/3 =
        expert id // 2 and % 2 (bf16-exact), read back by the host with the routing."""
        e = np.arange(E)
        parts = []
        for c in range(ND):
            t = torch.zeros(E, 32)
            sl = self.slot_of[c]
            on = (e % ND == c) & (sl >= 0)
            t[:, 0] = torch.from_numpy(np.where(on, sl, 0).astype(np.float32))
            t[:, 1] = torch.from_numpy(on.astype(np.float32))
            t[:, 2] = torch.from_numpy((e // 2).astype(np.float32)); t[:, 3] = torch.from_numpy((e % 2).astype(np.float32))
            parts.append(t.to(torch.bfloat16))
        ttnn.copy_host_to_device_tensor(self.mc.host_parts(parts, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), self.tab)

    def route_dev(self, lg):
        """Router logits [1,1,1,512] fp32 -> (slot ids uint16 [1,1,1,10], masked weights [1,10,1,1], host info [1,1,1,30]
        = weights | id // 2 | id % 2)."""
        if os.environ.get("FLASH_MTP_ROUTE_EXACT", "1") == "1":   # fp32 top-k + exact softmax over the 10 (the host formula)
            vals, ix = ttnn.topk(lg, k=K, dim=-1)
            e_ = ttnn.slice(ttnn.exp(ttnn.subtract(vals, ttnn.max(vals, dim=-1, keepdim=True)), fast_and_approximate_mode=False),
                            [0, 0, 0, 0], [1, 1, 1, K])
            w = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
        else:
            vals, ix = ttnn.topk(ttnn.typecast(lg, ttnn.bfloat16), k=K, dim=-1)
            w = ttnn.softmax(ttnn.typecast(vals, ttnn.float32), dim=-1)                       # [1,1,1,10]
        ix32 = ttnn.typecast(ttnn.reshape(ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT), (1, K)), ttnn.uint32)
        emb = ttnn.transpose(ttnn.embedding(ix32, self.tab, layout=ttnn.TILE_LAYOUT), -2, -1)   # [1,32,10]
        row = lambda r: ttnn.reshape(ttnn.slice(emb, [0, r, 0], [1, r + 1, K]), (1, 1, 1, K))
        slots = ttnn.to_layout(ttnn.typecast(row(0), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        wd = ttnn.reshape(ttnn.multiply(ttnn.typecast(w, ttnn.bfloat16), row(1)), (1, K, 1, 1))
        info = ttnn.concat([w, ttnn.typecast(row(2), ttnn.float32), ttnn.typecast(row(3), ttnn.float32)], dim=-1)
        return slots, wd, info

    def promote(self, c, slot, e):
        ex = [int(self.expert_at[d, slot]) for d in range(ND)]
        ex[c] = int(e)
        self._set(slot, ex)

    def set_routing_packed(self, idx, w):
        """Host routing (fp32 softmax/top-10 like the reference); one write of slots + weights per card."""
        if SETR_RM:
            sl = self.slot_of[:, idx]                                              # [ND, K]
            on = (idx % ND == self._cards) & (sl >= 0)
            rows = np.zeros((ND, 2, K), np.float32)
            if getattr(self, "dedup", None) is not None:
                import fl_moe
                ids, v = fl_moe.pack(np.asarray(sl)[:, None, :], np.broadcast_to(w[None, None, :], (ND, 1, K)), on[:, None, :])
                rows[:, 0] = ids; rows[:, 1] = v[:, 0]
            else:
                rows[:, 0] = np.where(on, sl, 0); rows[:, 1] = np.where(on, w[None, :], 0.0)
            self._rb[:, 0, :2, :K] = torch.from_numpy(rows).to(torch.bfloat16)
            h = self._rh if self._rh_borrowed else ttnn.from_torch(self._rb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                                   mesh_mapper=ttnn.ShardTensorToMesh(self.mc.mesh, dim=0))
            ttnn.copy_host_to_device_tensor(h, self.rt)
            return ~on.any(0)
        parts, miss = [], np.ones(K, bool)
        for c in range(ND):
            sl = self.slot_of[c, idx]
            on = (idx % ND == c) & (sl >= 0)
            miss &= ~on
            t = torch.zeros(1, 1, 32, 32)
            t[0, 0, 0, :K] = torch.from_numpy(np.where(on, sl, 0).astype(np.float32))
            t[0, 0, 1, :K] = torch.from_numpy(np.where(on, w, 0.0).astype(np.float32))
            parts.append(t.to(torch.bfloat16))
        ttnn.copy_host_to_device_tensor(self.mc.host_parts(parts, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.rt)
        return miss

    def route_dev_rows(self, lg, sh9=False):
        """Routing of R rows on the card: lg [1,1,R,512] fp32 -> (ids uint16 [1,1,1,R*K] RM, weights [1,1,R,K] bf16 TILE
        masked to this card's resident experts, info [1,1,R,3K] fp32 TILE = weights | id // 2 | id % 2)."""
        R = lg.shape[-2]
        if sh9 and R == 1 and getattr(self, "ident_tab", False):
            # s2_sh9 (Q4_SH9=1): fused top-K + softmax + sigmoid(col E) in one 1-core program; emits K+1 weights & ids (slot K = E)
            if getattr(self, "_rt8_sh9", None) is None:
                from rt8 import RouterTopK8
                self._rt8_sh9 = RouterTopK8(lg.device(), E=E, k=K, softmax=True, sh9=True)
            v, ix = self._rt8_sh9(lg if lg.dtype == ttnn.bfloat16 else ttnn.typecast(lg, ttnn.bfloat16))
            return ix, v, None
        if os.environ.get("Q4_RT8", "1") == "1" and R == 1 and getattr(self, "ident_tab", False):
            if os.environ.get("Q4_RT8SM", "0") == "1":
                # s2_sh9 (Q4_RT8SM=1): fused top-K + softmax in one 1-core program (eliminates separate ttnn.softmax op)
                if getattr(self, "_rt8_sm", None) is None:
                    from rt8 import RouterTopK8
                    self._rt8_sm = RouterTopK8(lg.device(), E=lg.shape[-1], k=K, softmax=True, sh9=False)
                v, ix = self._rt8_sm(lg if lg.dtype == ttnn.bfloat16 else ttnn.typecast(lg, ttnn.bfloat16))
                return ix, v, None
            # pb4b lever 2: one-core top-k kernel (rt8.py, kernels_rt8/router_topk.cpp) replaces ttnn.topk; ids come out
            # uint16 ROW_MAJOR. Softmax over the K selected logits in fp32, as in the lever-1 path.
            if getattr(self, "_rt8", None) is None:
                from rt8 import RouterTopK8
                self._rt8 = RouterTopK8(lg.device(), E=lg.shape[-1], k=K)
            vals, ix = self._rt8(lg if lg.dtype == ttnn.bfloat16 else ttnn.typecast(lg, ttnn.bfloat16))   # pb27 RTDS: bf16 in already
            if os.environ.get("Q4_RTF", "1") == "1":   # pb27 RTF (default off): softmax on the bf16 RT8 values, bf16 out (no fp32 round trip)
                return ix, ttnn.softmax(vals, dim=-1), None
            v32 = ttnn.typecast(vals, ttnn.float32)
            if os.environ.get("Q4_TO3", "1") == "1":   # pb13 lever 3: one softmax op instead of max/sub/exp/sum/div
                w = ttnn.softmax(v32, dim=-1)
            else:
                e_ = ttnn.exp(ttnn.subtract(v32, ttnn.max(v32, dim=-1, keepdim=True)), fast_and_approximate_mode=False)
                w = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
            return ix, ttnn.typecast(w, ttnn.bfloat16), None
        if os.environ.get("Q4_RTGLUE", "1") == "1" and getattr(self, "ident_tab", False):
            # pb3 lever 1: identity table (slot = expert id, every expert resident): ids and weights come straight
            # from topk; no embedding, row() slices or info rows (~680 router programs per token in the census).
            vals, ix = ttnn.topk(lg, k=K, dim=-1)
            e_ = ttnn.exp(ttnn.subtract(vals, ttnn.max(vals, dim=-1, keepdim=True)), fast_and_approximate_mode=False)
            w = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
            ix32 = ttnn.reshape(ttnn.to_layout(ttnn.typecast(ix, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, R * K))
            return ttnn.typecast(ix32, ttnn.uint16), ttnn.typecast(w, ttnn.bfloat16), None
        if os.environ.get("FLASH_DEVROUTE_FP32", "1") == "1":     # fp32 logits: the host weights (bf16 logits moved them by percent)
            vals, ix = ttnn.topk(lg, k=K, dim=-1)
            # exact softmax over the K selected logits (s134: ttnn.softmax was off by up to 0.0105, HiFi 7e-4, this 1e-7)
            e_ = ttnn.slice(ttnn.exp(ttnn.subtract(vals, ttnn.max(vals, dim=-1, keepdim=True)), fast_and_approximate_mode=False),
                            [0, 0, 0, 0], [1, 1, R, K])
            w = ttnn.divide(e_, ttnn.sum(e_, dim=-1, keepdim=True))
        else:
            vals, ix = ttnn.topk(ttnn.typecast(lg, ttnn.bfloat16), k=K, dim=-1)                 # [1,1,R,K]
            w = ttnn.softmax(ttnn.typecast(vals, ttnn.float32), dim=-1)
        ix32 = ttnn.reshape(ttnn.to_layout(ttnn.typecast(ix, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), (1, R * K))   # uint16 cannot be reshaped
        emb = ttnn.transpose(ttnn.embedding(ix32, self.tab, layout=ttnn.TILE_LAYOUT), -2, -1)   # [1,32,R*K]
        row = lambda r: ttnn.reshape(ttnn.slice(emb, [0, r, 0], [1, r + 1, R * K]), (1, 1, 1, R * K))
        ids = ttnn.to_layout(ttnn.typecast(row(0), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        v = ttnn.multiply(ttnn.typecast(w, ttnn.bfloat16), ttnn.reshape(row(1), (1, 1, R, K)))
        info = ttnn.concat([w, ttnn.typecast(ttnn.reshape(row(2), (1, 1, R, K)), ttnn.float32),
                            ttnn.typecast(ttnn.reshape(row(3), (1, 1, R, K)), ttnn.float32)], dim=-1)
        return ids, v, info

    def dd(self, x):
        """Resident experts of one decode row via the dedup kernels (FLASH_DEDUP_MOE): ids / weights from self.rt."""
        rt = ttnn.to_layout(self.rt, ttnn.TILE_LAYOUT)
        ids = ttnn.to_layout(ttnn.typecast(ttnn.slice(rt, [0, 0, 0, 0], [1, 1, 1, K]), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        v = ttnn.slice(rt, [0, 0, 1, 0], [1, 1, 2, K])
        return self.dedup(self, x, ids, v, 1)

    def unpack(self):
        """Device side of set_routing_packed (ops, trace-safe): -> (slot ids uint16 [1,1,1,10], weights [1,10,1,1])."""
        rt = ttnn.to_layout(self.rt, ttnn.TILE_LAYOUT) if SETR_RM else self.rt
        sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(rt, [0, 0, 0, 0], [1, 1, 1, K]), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        w = ttnn.reshape(ttnn.slice(rt, [0, 0, 1, 0], [1, 1, 2, K]), (1, K, 1, 1))
        return sl, w

    def set_routing(self, idx, w):
        """idx/w: the token's 10 experts; card c computes the resident ones it owns."""
        ip, wp, miss = [], [], np.ones(K, bool)
        for c in range(ND):
            sl = self.slot_of[c, idx]
            on = (idx % ND == c) & (sl >= 0)
            miss &= ~on
            ip.append(torch.tensor(np.where(on, sl, 0), dtype=torch.int32).view(1, 1, 1, K))
            wp.append(torch.tensor(np.where(on, w, 0.0), dtype=torch.float32).view(1, K, 1, 1).to(torch.bfloat16))
        ttnn.copy_host_to_device_tensor(self.mc.host_parts(ip, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), self.idx)
        ttnn.copy_host_to_device_tensor(self.mc.host_parts(wp, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.w)
        return miss

    def __call__(self, x, idx=None, w=None):
        c = ckc()
        idx = self.idx if idx is None else idx
        w = self.w if w is None else w
        ug = ttnn.sparse_matmul(x, self.gu, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_gu, compute_kernel_config=c, dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, K, 1, 2 * I))
        a = ttnn.multiply(ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, K, 1, I])), ttnn.slice(ug, [0, 0, 0, I], [1, K, 1, 2 * I])), w)
        dn = ttnn.sparse_matmul(a, self.dn, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_dn, compute_kernel_config=c,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        if dn.shape[-2] != 1:
            dn = ttnn.slice(dn, [0, 0, 0, 0], [1, K, 1, H])
        out = ttnn.sum(ttnn.reshape(dn, (1, K, 1, H)), dim=1, keepdim=True)
        return ttnn.to_memory_config(ttnn.reshape(out, (1, 1, 1, H)), ttnn.DRAM_MEMORY_CONFIG)

    def rows(self, x, idx, w, R):
        """R rows in one call: x [1,1,R,H], idx = the R*K slot ids (row r's at r*K..), w [1,R*K,1,1] -> [1,1,R,H];
        row r = sum over its own K slots, same order as __call__ (bit-identical per row)."""
        c = ckc()
        n = R * K
        ug = ttnn.sparse_matmul(x, self.gu, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_gu, compute_kernel_config=c, dtype=ttnn.bfloat16)
        M = int(np.prod(list(ug.shape))) // (n * 2 * I)
        ug = ttnn.reshape(ug, (1, n, M, 2 * I))
        a = ttnn.multiply(ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, n, M, I])), ttnn.slice(ug, [0, 0, 0, I], [1, n, M, 2 * I])), w)
        dn = ttnn.sparse_matmul(a, self.dn, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_dn, compute_kernel_config=c,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        Md = int(np.prod(list(dn.shape))) // (n * H)
        dn = ttnn.reshape(dn, (1, n, Md, H))
        outs = [ttnn.sum(ttnn.slice(dn, [0, r * K, r, 0], [1, (r + 1) * K, r + 1, H]), dim=1, keepdim=True) for r in range(R)]
        return ttnn.to_memory_config(ttnn.reshape(ttnn.concat(outs, dim=2), (1, 1, R, H)), ttnn.DRAM_MEMORY_CONFIG)


def compute_auto_max_ctx(
    free_bytes: int,
    largest_contig_bytes: int,
    n_qsa: int,
    nkv_card: int,
    chunk: int = 8192,
    headroom_gb: float = 3.0,
    min_ctx: int = 65536,
    max_cap: int = 0,
    layout: str = "blk4",
) -> int:
    """Compute max paged-KV context filling stable free DRAM while reserving headroom for dynamic scratch."""
    del layout
    assert n_qsa > 0 and nkv_card > 0 and chunk > 0
    kv_b_per_tok = n_qsa * 2 * nkv_card * 272
    idx_b_per_tok = n_qsa * 34
    fixed_idx_pad = n_qsa * int(chunk) * 34
    avail_total = max(0, int(free_bytes) - int(float(headroom_gb) * 1e9) - fixed_idx_pad)
    raw_toks = int(avail_total / ((kv_b_per_tok + idx_b_per_tok) * 1.02))
    per_tensor_b_per_tok = nkv_card * 272
    max_by_contig = int((int(largest_contig_bytes) * 0.90) / per_tensor_b_per_tok)
    toks = min(raw_toks, max_by_contig)
    if max_cap and int(max_cap) > 0:
        toks = min(toks, int(max_cap))
    ctx = (toks // int(chunk)) * int(chunk)
    min_fit = ((min_ctx * (kv_b_per_tok + idx_b_per_tok)) + fixed_idx_pad) < int(free_bytes)
    if ctx < min_ctx and min_fit:
        return (min_ctx // int(chunk)) * int(chunk)
    return max(int(chunk), ctx)


class TPModel:
    def __init__(self, mc, sessions=1, max_ctx=4096, kv_fmt="bf16", chunk=1024, slots=None, counts=None, log=print):
        from flash_qsa import QSAAttention
        self.mc, self.log = mc, log
        self.chunk_rows = chunk
        m = mc.mesh
        t0 = time.time()
        self.sessions, self.max_ctx = sessions, max_ctx
        E4 = torch.zeros(1, HC, 32, H)
        for j in range(HC):
            E4[0, j, j, :] = 1.0
        CACHE_TP.mkdir(parents=True, exist_ok=True)
        self.E4 = mc.rep(E4, cache=CACHE_TP / "E4")
        E1 = torch.zeros(32, H); E1[0] = 1.0
        self.E1 = mc.rep(E1, cache=CACHE_TP / "E1")
        self.cos_all, self.sin_all = compute_rope_freqs(C_.ROT_DIM, max(max_ctx, 4096) + 64, C_.ROPE_THETA)
        self.experts = HostExperts("4/4") if C_.MOE else None
        self.layers = []
        for L in range(NL):
            p = f"{PFX}layers.{L}"
            sd = hf([k for k in WMAP if k.startswith(p + ".") and ".experts." not in k and ".ple." not in k])
            cdir = CACHE_TP / f"L{L:02d}"; cdir.mkdir(parents=True, exist_ok=True)
            lay = dict(type=LAYER_TYPES[L], L=L)
            lay["gra"] = GatedResidual(m, sd, f"{p}.attn_hyper_connection", cdir, E4=self.E4)
            lay["grm"] = GatedResidual(m, sd, f"{p}.mlp_hyper_connection", cdir, E4=self.E4)
            if lay["type"] == "linear_attention":
                g = build_gdn_tp(mc, sd, f"{p}.linear_attn.", cdir)
                sdt = ttnn.float32 if os.environ.get("QWEN_GDN_FP32_STATE", "0") == "1" else ttnn.bfloat16
                lay["states"] = [(ttnn.zeros([1, C_.GDN_VH // ND, C_.GDN_DK, C_.GDN_DV], dtype=sdt, layout=ttnn.TILE_LAYOUT, device=m),
                                  ttnn.zeros([1, C_.GDN_CONV - 1, 2 * C_.GDN_QK_CARD + C_.GDN_V_CARD], dtype=ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=m))
                                 for _ in range(sessions)]
                if os.environ.get("Q4_GDNFAST", "1") == "1":  # PB6g: four [1, 1, D] conv tensors per session
                    D_ = int(lay["states"][0][1].shape[2])
                    lay["fast"] = [[ttnn.zeros([1, 1, D_], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m)
                                    for _ in range(4)] for _ in range(sessions)]
                    lay["auth"] = ["fused"] * sessions
                    if os.environ.get("Q4_GDNQ_OPT", "0") == "1":  # gdnq5: compact per-core [nv_loc*2, 1536] RM conv history
                        nv_loc = C_.GDN_VH // ND
                        lay["conv_pk"] = [ttnn.from_torch(
                            torch.zeros((ND * nv_loc * 2 if ND > 1 else nv_loc * 2), 3 * 512, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=(ttnn.ShardTensorToMesh(m, dim=0) if ND > 1 else None),
                        ) for _ in range(sessions)]
                g.set_external_state(*lay["states"][0])
                if "fast" in lay:
                    g.fast_st = lay["fast"][0]
                if "conv_pk" in lay:
                    g.conv_pk = lay["conv_pk"][0]
                lay["mix"] = g
                if (os.environ.get("PFL_GDN_FAST", "0") == "1" or os.environ.get("PFL_GDN_TURBO", "0") == "1") and ND in (1, 2):
                    import fl_gdn_pf
                    g._gdn_pf = fl_gdn_pf.build_gdn_pf(mc, g, sd, f"{p}.linear_attn.", cdir)
                import fl_gdnq
                if fl_gdnq.ENABLED:
                    lay["gq"] = fl_gdnq.GDNQ(g, mc)
            else:
                sa = f"{p}.self_attn."
                q, k_, v, o = (sd[sa + f"{n}_proj.weight"] for n in ("q", "k", "v", "o"))
                qc, kc, oc = C_.Q_PER_CARD, C_.KV_PER_CARD, C_.O_PER_CARD
                kv_c = lambda c: (c * C_.NKV) // ND if C_.NKV < ND else c
                parts = dict(q=[q[c * qc:(c + 1) * qc].T for c in range(ND)], k=[k_[kv_c(c) * kc:(kv_c(c) + 1) * kc].T for c in range(ND)],
                             v=[v[kv_c(c) * kc:(kv_c(c) + 1) * kc].T for c in range(ND)], o=[o[:, c * oc:(c + 1) * oc].T for c in range(ND)])
                up_fn = lambda n, parts=parts, cdir=cdir: mc.shard(parts[n], dtype=(ttnn.bfloat4_b if (os.environ.get("Q4_DENSE_BF4", "0") == "1" and os.environ.get("Q4_DENSE_BF4_NO_QSA", "0") != "1") else ttnn.bfloat8_b), cache=cdir / (f"tp.qsa.{n}.dbf4" if (os.environ.get("Q4_DENSE_BF4", "0") == "1" and os.environ.get("Q4_DENSE_BF4_NO_QSA", "0") != "1") else f"tp.qsa.{n}"))
                import flash_qsa as _fq
                if _fq.ATT_QKV and ND == 1:                 # MK2 Q4_ATT_QKV: wq | wk | wv | wi | zero pad as one weight
                    wi_t = sd[sa + "indexer.index_qk_proj.weight"].T
                    fused = torch.cat([parts["q"][0], parts["k"][0], parts["v"][0], wi_t.to(parts["q"][0].dtype)], dim=1)
                    fused = torch.nn.functional.pad(fused, (0, _fq.QKV_PAD - fused.shape[1]))
                    parts["qkvi"] = [fused.contiguous()]
                    up_fn = lambda n, parts=parts, cdir=cdir: mc.shard(parts[n], dtype=(ttnn.bfloat4_b if (os.environ.get("Q4_DENSE_BF4", "0") == "1" and os.environ.get("Q4_DENSE_BF4_NO_QSA", "0") != "1") else ttnn.bfloat8_b), cache=cdir / (f"tp.qsa.{n}.dbf4" if (os.environ.get("Q4_DENSE_BF4", "0") == "1" and os.environ.get("Q4_DENSE_BF4_NO_QSA", "0") != "1") else f"tp.qsa.{n}"))
                    up_fn.qkv = True
                lay["mix"] = QSAAttention(m, sd, sa, cdir, sessions=sessions, max_ctx=max_ctx, kv_fmt=kv_fmt, ckc=ckc(), mm=mmcfg.mm,
                                          rope_tab=(self.cos_all, self.sin_all), chunk=chunk, nh=C_.NH_CARD, nkv=C_.NKV_CARD, proj_up=up_fn, host=mc.host0, kv_axis=mc.one_axis)
                lay["mix"]._mc = mc
                lay["mix"]._mc = mc
            if C_.MOE:
                lay["shared"] = TPShared(mc, sd, p, cdir, self.E1)
                lay["router"] = mc.rep(sd[f"{p}.mlp.gate.weight"].T, cache=cdir / "router.bf16")
                if os.environ.get("Q4_SH9", "0") == "1" and (ND == 1 or os.environ.get("Q4_DF2_EP2", "0") == "1" or os.environ.get("Q4_DF2_EP4", "0") == "1" or os.environ.get("FLASH_EPMODE", "") in ("ep2", "ep4")):
                    rt_w = sd[f"{p}.mlp.gate.weight"].T
                    sg_w = sd[f"{p}.mlp.shared_expert_gate.weight"].T
                    lay["router_sh9"] = mc.rep(torch.cat([rt_w, sg_w.to(rt_w.dtype), torch.zeros(H, 31, dtype=rt_w.dtype)], dim=1))
                self.experts.load_router(L, sd[f"{p}.mlp.gate.weight"])
            else:
                lay["shared"] = TPDenseMLP(mc, sd, p, cdir)
            self.layers.append(lay)
            if L % 8 == 7:
                log(f"[tp] layer {L} {time.time()-t0:.0f}s")
        fin = hf([k for k in WMAP if k.startswith(PFX + "hyper_connection_mixer.")])
        self.final = GatedResidual(m, fin, PFX + "hyper_connection_mixer", CACHE_TP, combine=False)
        head = hf(["lm_head.weight"])["lm_head.weight"]
        hv = head.shape[0] // ND
        self.head_hv = hv
        if os.environ.get("FLASH_LMHEAD", "bf4") == "bf4":
            # G4a-1: BFP4 head, vocab padded with zero rows to a multiple of 110 cores x 32 (zero logits never win the host argmax)
            import math as _m
            Np = _m.ceil(hv / (110 * 32)) * 110 * 32
            parts = []
            for c in range(ND):
                hp = head[c * hv:(c + 1) * hv]
                parts.append(torch.nn.functional.pad(hp, (0, 0, 0, Np - hv)).T)
            self.head = mc.shard(parts, dtype=ttnn.bfloat4_b, cache=CACHE_TP / f"lm_head_bf4_p{Np}")
        else:
            self.head = mc.shard([head[c * hv:(c + 1) * hv].T for c in range(ND)], cache=CACHE_TP / "lm_head")
        self.embed = hf([PFX + "embed_tokens.weight"])[PFX + "embed_tokens.weight"]
        self.embed_dev = (
            mc.rep(self.embed.to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            if (os.environ.get("PFL_EMB_DEV", "0") == "1" and ND in (1, 2)) else None
        )
        pl = C_.PLE_LAYERS[0]                                   # the PLE n-gram layer (index 1 for Flash-Next)
        self.ples = [HostPLE(pl) for _ in range(sessions)]
        psd = hf([f"{PFX}layers.{pl}.ple.key_proj.weight", f"{PFX}layers.{pl}.ple.value_proj.weight"])
        _pdt = ttnn.bfloat4_b if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ttnn.bfloat8_b
        _psx = ".dbf4" if os.environ.get("Q4_DENSE_BF4", "0") == "1" else ""
        self.ple_kp = mc.rep(psd[f"{PFX}layers.{pl}.ple.key_proj.weight"].T, _pdt, cache=CACHE_TP / f"ple.kp{_psx}")
        self.ple_vp = mc.rep(psd[f"{PFX}layers.{pl}.ple.value_proj.weight"].T, _pdt, cache=CACHE_TP / f"ple.vp{_psx}")
        self.dense_gb = self._dram()
        log(f"[tp] dense + KV/state per card {self.dense_gb:.2f} GB, {time.time()-t0:.0f}s")
        # expert pools: per-card slots from what is left (or a fixed count)
        if not C_.MOE:
            slots = 0
        if slots is None:
            # reserve for prefill intermediates grows with the chunk (bigger chunks borrow resident expert slots)
            ck = getattr(self, "chunk_rows", 1024)
            rsv = os.environ.get("FLASH_RESERVE_GB") or str(2.0 + float(os.environ.get("FLASH_RESERVE_PER_K", "0.6")) * max(0, ck / 1024 - 1))
            budget = float(os.environ.get("FLASH_DRAM_GB", "33.0")) - float(rsv)
            self.reserve_gb = float(rsv)
            slots = int(min(E // ND, max(0, (budget - self.dense_gb) * 1e9 // (NL * EXPERT_BYTES))))
            if ND == 1 and slots < E // ND:       # one card has no CPU lane: every expert must be resident
                raise RuntimeError(f"ND=1: only {slots} of {E} experts fit per layer (budget {budget:.1f} GB, dense {self.dense_gb:.1f} GB)")
        self.slots = slots
        self.upl = TPUploader(mc)
        order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] if counts is not None else list(range(E)) for L in range(NL)}
        if os.environ.get("Q4_EMMV_BF4BF8", "0") == "1":
            import fl_bf4bf8
            assert ND in (1, 2, 4), f"Q4_EMMV_BF4BF8 requires ND in (1,2,4), got {ND}"
            print(f"[LEVER EMMV_BF4BF8 active] single-copy native {fl_bf4bf8.BF_MODE} pool (EP={ND}, sh9={int(fl_bf4bf8.SH9)}, zero BsPool)", flush=True)
            self.pools = [fl_bf4bf8.Bf4Bf8Pool(mc, L) for L in range(NL)]
        elif os.environ.get("FLASH_EXPERTS", "bsfp4") == "bsfp4":   # P2e: Inkling's bsfp4 ExpertMM4 (fl_bsfp4.py)
            import fl_bsfp4
            if os.environ.get("FLASH_EPMODE", "") == "slot":     # P4d: slot EP, all experts on every card
                assert K % ND == 0, "slot EP: routed slots must split evenly over the cards"
            elif (os.environ.get("Q4_DF2_EP2", "0") == "1" or os.environ.get("Q4_DF2_EP4", "0") == "1"
                  or os.environ.get("FLASH_EPMODE", "") in ("ep2", "ep4")):
                assert ND in (2, 4) and slots == E // ND, f"bsfp4 EP: ND={ND} slots={slots}"
            else:
                assert ND == 1 and slots == E, "bsfp4 path: one card, all experts resident"
            self.pools = [fl_bsfp4.BsPool(mc, L) for L in range(NL)]
        else:
            self.pools = [TPPool(mc, L, order[L], slots, self.upl, self.experts.maps[L]) if slots > 0 else None for L in range(NL)]
        self.total_gb = self._dram()
        log(f"[tp] {slots} slots per card and layer ({100 * ND * slots / E:.1f} % of experts resident), DRAM per card {self.total_gb:.2f} GB, {time.time()-t0:.0f}s")
        if os.environ.get("FLASH_HOSTSET", "0") == "1" and slots > 0:   # flash2 lever 3b: host set locked, resident dropped
            import fl_hostset
            st_ = fl_hostset.install(self)
            log(f"[tp] host set: {json.dumps(st_)}, dense files dropped: {fl_hostset.after_build(self)}")
        self.score = np.zeros((NL, E))
        if counts is not None:
            for L in range(NL):
                self.score[L] = counts[L] / max(1, counts[L].sum()) * 50
        self.swaps_per_token = int(os.environ.get("FLASH_SWAPS", "0")); self.decay = float(os.environ.get("FLASH_DECAY", "0.99"))
        import fl_moe
        self.dedup = fl_moe.DedupMoE(mc, H, I, K) if fl_moe.ENABLED and slots > 0 else None
        for p_ in self.pools:
            if p_ is not None:
                p_.dedup = self.dedup
        self.hits = np.zeros((NL, 2), np.int64)
        self.pos = [0] * sessions
        self.zrow = [torch.zeros(1, 1, 1, H, dtype=torch.bfloat16)] * ND
        self.ry = mc.dev_parts(self.zrow, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.tm = {}

    def _dram(self):
        v = ttnn.get_memory_view(self.mc.mesh, ttnn.BufferType.DRAM)
        return v.num_banks * v.total_bytes_allocated_per_bank / 1e9

    def alloc_long_kv(self, max_ctx="auto", chunk: int = 8192, headroom_gb: float = 3.0, max_cap: int = 0, steps_to_refresh=None):
        """Allocate deferred LongBF8Backend stores, sizing context to fill remaining stable DRAM when max_ctx='auto'."""
        v = ttnn.get_memory_view(self.mc.mesh, ttnn.BufferType.DRAM)
        total_b = int(v.num_banks * v.total_bytes_per_bank)
        used_before_b = int(v.num_banks * v.total_bytes_allocated_per_bank)
        free_b = int(v.num_banks * v.total_bytes_free_per_bank)
        contig_b = int(v.num_banks * v.largest_contiguous_bytes_free_per_bank)
        qsa_layers = [lay["mix"] for lay in self.layers if lay["type"] != "linear_attention"]
        auto_mode = (str(max_ctx).strip().lower() == "auto") or (int(max_ctx) <= 0)
        if auto_mode:
            ctx = compute_auto_max_ctx(
                free_b, contig_b, len(qsa_layers), C_.NKV_CARD,
                chunk=chunk, headroom_gb=headroom_gb, max_cap=max_cap,
            )
        else:
            ctx = int(max_ctx)
            assert ctx % chunk == 0, f"max_ctx={ctx} must be a multiple of chunk={chunk}"

        self.max_ctx = ctx
        self.cos_all, self.sin_all = compute_rope_freqs(C_.ROT_DIM, max(ctx, 4096) + 64, C_.ROPE_THETA)
        rope_tab = (self.cos_all, self.sin_all)
        for qsa in qsa_layers:
            qsa.T = ctx
            qsa.nb = ctx // C_.CR
            qsa.rope_tab = rope_tab
            lb = getattr(qsa, "_long_bf8", None)
            if lb is not None:
                lb.alloc_stores(ctx)
                if not lb.has_idx_mod and qsa.kc is None:
                    qsa.kc = ttnn.zeros([self.sessions, 1, qsa.nb + qsa.kpad, C_.IDXD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mc.mesh)
        for st in (steps_to_refresh or ()):
            if st is not None:
                st.rope_tab = rope_tab

        dram_after = self._dram()
        self.total_gb = dram_after
        kv_alloc_gb = max(0.0, dram_after - (used_before_b / 1e9))
        return {
            "max_ctx": ctx,
            "total_gb": total_b / 1e9,
            "free_before_gb": free_b / 1e9,
            "dram_after_gb": dram_after,
            "kv_alloc_gb": kv_alloc_gb,
            "headroom_gb": (total_b / 1e9) - dram_after,
        }

    def _t(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def use_session(self, s, mode=None):
        self.flush_swaps()
        for lay in self.layers:
            if lay["type"] == "linear_attention":
                rec, conv = lay["states"][s]
                g = lay["mix"]
                g.recurrent_state, g.fused_conv_state, g.split_conv_state = rec, conv, None
                g.use_inplace_state = True
                if "fast" in lay:  # PB6g: "fused" after prefill / reset, "fast" in decode (default)
                    want = "fused" if mode == "fused" else "fast"
                    if lay["auth"][s] != want:
                        if "conv_pk" in lay:
                            import fl_gdnq
                            if want == "fast":
                                fl_gdnq.fused_to_conv_pk(conv, lay["conv_pk"][s], g.num_heads, g.num_v_heads)
                            else:
                                fl_gdnq.conv_pk_to_fused(lay["conv_pk"][s], conv, g.num_heads, g.num_v_heads)
                        else:
                            if want == "fast":
                                fused_to_fast(conv, lay["fast"][s])
                            else:
                                fast_to_fused(lay["fast"][s], conv)
                        lay["auth"][s] = want
                    g.fast_st = lay["fast"][s]
                    if "conv_pk" in lay:
                        g.conv_pk = lay["conv_pk"][s]

    def reset(self, s):
        for lay in self.layers:
            if lay["type"] == "linear_attention":
                for t in lay["states"][s]:
                    ttnn.copy_host_to_device_tensor(self.mc.host_parts([torch.zeros(tuple(t.shape))] * ND, t.dtype, ttnn.TILE_LAYOUT)
                                                    if False else ttnn.from_torch(torch.zeros(tuple(t.shape)), dtype=t.dtype, layout=ttnn.TILE_LAYOUT,
                                                                                  mesh_mapper=ttnn.ReplicateTensorToMesh(self.mc.mesh)), t)
            else:
                lay["mix"].reset(s)
        for lay in self.layers:  # PB6g: the zeroed fused history is authoritative; the next decode converts it
            if "auth" in lay:
                lay["auth"][s] = "fused"
        self.ples[s].reset()
        self.pos[s] = 0

    def _rope(self, start, n):
        c = self.cos_all[start:start + n].view(1, 1, n, 64).to(torch.bfloat16)
        s_ = self.sin_all[start:start + n].view(1, 1, n, 64).to(torch.bfloat16)
        return self.mc.rep(c), self.mc.rep(s_)

    def _moe_decode(self, L, xm, sh):
        mc = self.mc
        if not C_.MOE:
            return mc.allreduce(sh)
        t0 = time.time()
        xr = mc.host0(ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32),
                                                   mmcfg.mm(xm, self.layers[L]["router"], compute_kernel_config=ckc(), dtype=ttnn.float32)], dim=-1),
                                      ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1).numpy()
        self._t("read", t0)
        idx, w = self.experts.route_logits(xr[H:H + E])
        self.experts.stats[L, idx] += 1
        self.tok_sel[L] = idx
        pool = self.pools[L]
        t0 = time.time()
        miss = pool.set_routing(idx, w) if pool is not None else np.ones(K, bool)
        self.hits[L] += (int((~miss).sum()), int(miss.sum()))
        part = ttnn.add(sh, pool(xm)) if pool is not None else sh
        self._t("setr", t0)
        if miss.any():
            t0 = time.time()
            gu, dn = self.experts.maps[L]
            y = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I,
                            np.ascontiguousarray(xr[:H]))
            ttnn.copy_host_to_device_tensor(mc.host_parts([torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16)] + [self.zrow[-1]] * (ND - 1),
                                                          ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry)
            part = ttnn.add(part, self.ry)
            self._t("cpu", t0)
        return mc.allreduce(part)

    def _adapt(self):
        cand = []
        for L, idx in self.tok_sel.items():
            self.score[L] *= self.decay
            self.score[L, idx] += 1.0
            pool = self.pools[L]
            if pool is None:
                continue
            sc = self.score[L]
            for c in range(ND):
                mine = idx[idx % ND == c]
                if (pool.slot_of[c, mine] >= 0).all():
                    continue
                cands = np.where((np.arange(E) % ND == c) & (pool.slot_of[c] < 0), sc, -1.0)
                b = int(np.argmax(cands))
                ws = int(np.argmin(sc[pool.expert_at[c]]))
                gain = sc[b] - 1.1 * sc[pool.expert_at[c, ws]] - 0.05
                if gain > 0:
                    cand.append((gain, L, c, b, ws))
        chosen = sorted(cand, reverse=True)[: self.swaps_per_token]
        if os.environ.get("SPEC_LOG"):
            self.dbg_log = getattr(self, "dbg_log", []); self.dbg_log.append(("swap", [(int(L), int(c), int(b), int(ws)) for _, L, c, b, ws in chosen]))
        if SWAP_ASYNC:
            self._stage_swaps(chosen)
            return
        for gain, L, c, b, ws in chosen:
            self.pools[L].promote(c, ws, b)

    def _stage_swaps(self, chosen):
        """Background reads of the chosen swaps (decision order kept: a second swap into the same slot builds on the first)."""
        from concurrent.futures import ThreadPoolExecutor
        self.flush_swaps()
        if not hasattr(self, "_swpool"):
            self._swpool = ThreadPoolExecutor(4)
        ea = {}
        for gain, L, c, b, ws in chosen:
            pool = self.pools[L]
            ex = list(ea.get((L, ws)) or [int(pool.expert_at[d, ws]) for d in range(ND)])
            ex[c] = int(b)
            ea[(L, ws)] = ex
            gu, dn = pool.maps
            fut = self._swpool.submit(TPUploader.stage, [gu[e] for e in ex], [dn[e] for e in ex])
            self._pending.append((L, ws, ex, fut))
        if os.environ.get("FLASH_SWAP_IMMEDIATE", "0") == "1":   # debug: same path, applied at once
            self.flush_swaps()

    def swap_issue(self):
        """SWAP_CQ1: write the staged swaps into their staging slots on CQ1 (after the last flush's page copies)."""
        pend = getattr(self, "_pending", None)
        if not SWAP_CQ1 or not pend or getattr(self, "_issued", False):
            return
        t0 = time.time()
        mesh = self.mc.mesh
        if getattr(self, "_ev_c", None) is not None:
            ttnn.wait_for_event(1, self._ev_c)
        shard = ttnn.ShardTensorToMesh(mesh, dim=0)
        assert len(pend) <= len(self.upl.sg_s), (len(pend), len(self.upl.sg_s))
        for i, (L, ws, ex, fut) in enumerate(pend):
            g, d = fut.result()
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(g, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard), self.upl.sg_s[i], cq_id=1)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(d, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=shard), self.upl.sd_s[i], cq_id=1)
        self._ev_w = ttnn.record_event(mesh, 1)
        self._issued = True
        self._t("swap_issue", t0)

    def flush_swaps(self):
        if os.environ.get("SPEC_LOG") and getattr(self, "_pending", None):
            self.dbg_log.append(("flush", len(self._pending)))
        """Apply the staged swaps (uploads, page copies, slot maps, tables) in decision order."""
        pend = getattr(self, "_pending", None)
        if not pend:
            self._pending = []
            return
        t0 = time.time()
        if SWAP_CQ1:
            self.swap_issue()                       # no-op if the MTP already issued it
            ttnn.wait_for_event(0, self._ev_w)
            self._pending, self._issued = [], False
            for i, (L, ws, ex, fut) in enumerate(pend):
                self.upl.staged_i = i
                self.pools[L]._set(ws, ex)
            self._ev_c = ttnn.record_event(self.mc.mesh, 0)
            self._t("swap_flush", t0)
            return
        self._pending = []
        for L, ws, ex, fut in pend:
            self.upl.pre = fut.result()
            self.pools[L]._set(ws, ex)
        self._t("swap_flush", t0)

    def _dbg_cap(self, L, **kw):
        d = getattr(self, "_dbg_dec", None)
        if d is None:
            d = self._dbg_dec = {}
        e = d.setdefault(L, {})
        for k, t in kw.items():
            e[k] = [x.float().clone() for x in self.mc.hosts(ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT))]

    def decode(self, s, token):
        """One token for session s (eager). Returns logits [vocab] fp32."""
        mc = self.mc
        p = self.pos[s]
        self.use_session(s)
        self.tok_sel = {}
        e = self.embed[token].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous()
        h = mc.rep(e.to(torch.bfloat16))
        cos, sin = self._rope(p, 1)
        for L, lay in enumerate(self.layers):
            if L == C_.PLE_LAYERS[0]:
                t0 = time.time()
                ple = self.ples[s]
                et = mc.rep(ple.embed_rows(token).view(1, 1, 1, H).to(torch.bfloat16))
                pk = mc.host0(ttnn.to_layout(ttnn.matmul(et, self.ple_kp, compute_kernel_config=ckc()), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)
                pv = mc.host0(ttnn.to_layout(ttnn.matmul(et, self.ple_vp, compute_kernel_config=ckc()), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)
                hy = mc.host0(ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1)
                d = ple.finish(pk, pv, hy)
                h = mc.rep((hy.to(torch.bfloat16).float() + d).to(torch.bfloat16).view(1, HC, 1, H))
                self._t("ple", t0)
            t0 = time.time()
            x, injb = lay["gra"](h)
            if lay["type"] == "linear_attention":
                o = ttnn.reshape(lay["mix"].forward(ttnn.reshape(x, (1, 1, H)), mode="recurrent"), (1, 1, 1, H))
            else:
                o = lay["mix"].decode(x, s, p, cos, sin)
            o = mc.allreduce(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG))
            if DBG_STAGE:
                self._dbg_cap(L, x=x, o=o)
            h = GatedResidual.inject(h, injb, o)
            if DBG_STAGE:
                self._dbg_cap(L, h1=h)
            xm, injm = lay["grm"](h)
            sh = lay["shared"](xm)
            self._t("dense", t0)
            moe = self._moe_decode(L, xm, sh)
            if DBG_STAGE:
                self._dbg_cap(L, xm=xm, sh=sh, moe=moe)
            h = GatedResidual.inject(h, injm, moe)
            if DBG_STAGE:
                self._dbg_cap(L, h2=h)
        self.pos[s] = p + 1
        fx, _ = self.final(h)
        lg = ttnn.to_layout(ttnn.matmul(fx, self.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        out = torch.cat([x.float().reshape(-1) for x in mc.hosts(lg)])
        if self.swaps_per_token > 0:
            t0 = time.time(); self._adapt(); self._t("swap", t0)
        return out
