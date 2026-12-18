# SPDX-License-Identifier: Apache-2.0
# img21: Qwen-Image 2.1 denoising transformer (QwenImage21Transformer2DModel, 7.1B single-stream DiT) on ONE Tenstorrent
# p150a with ttnn. Written for the Exit the Moat port (2026-11-29); math follows diffusers' transformer_qwenimage21.py
# (Apache-2.0) and is checked against it on the CPU (ref_dit.py / pcc_dit.py).
#
# Structure (T2I, causal_condition=True, prefix KV cache = the diffusers default use_kv_cache=True):
#   * prefix pass, once per prompt: the text tokens run through all 32 blocks with the t=0 modulation and causal
#     attention; each block keeps the text K/V (after q/k RMSNorm + RoPE).
#   * image pass, once per denoising step: only the target-image tokens run; their attention is full attention over
#     [image ; cached text]. Step 0 of diffusers is the joint "extract" forward, which computes exactly this split.
#   * modulation (shared over blocks) depends on the timestep only: computed on the host in fp32 for every schedule
#     timestep once per process (EP3-style modulation cache), uploaded as rows.
# Levers are switches in Cfg (one per lever, default = the first correct version).
import json, math, os, time
from dataclasses import dataclass, field

import torch
import ttnn
from safetensors.torch import load_file

from models.tt_dit.utils.matmul import get_matmul_config
from models.tt_dit.utils.mochi import get_rot_transformation_mat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

DIM, HEADS, HD, MLP, NB = 4096, 32, 128, 12288, 32
EPS = 1e-6




def model_paths(model: str = "full"):
    m = (model or "full").lower()
    if m == "turbo":
        return dict(
            name="turbo",
            mdir="/models/qwen-image-2.1-turbo",
            cache_dir=os.environ.get("QI21_TURBO_CACHE", "/mnt/nvme/qi21_work/cache_turbo"),
            cache_ro="",
            steps=8,
            ref_dir="/mnt/nvme/qi21_work/ref_turbo",
        )
    return dict(
        name="full",
        mdir="/models/qwen-image-2.1",
        cache_dir=os.environ.get("QI21_CACHE", "/mnt/nvme/qi21_work/cache"),
        cache_ro=os.environ.get("QI21_CACHE_RO", "/mnt/nvme/qi21/cache"),
        steps=40,
        ref_dir="/opt/ep3/qi21/ref",
    )


def turbo_schedule(steps: int = 8, mdir: str = "/models/qwen-image-2.1-turbo"):
    mi = json.load(open(f"{mdir}/model_index.json"))
    raw = list(mi["sample_sigmas"])
    if steps != len(raw):
        import numpy as np
        raw = [float(x) for x in np.linspace(1.0, 1.0 / steps, steps)]
    ts = torch.tensor([float(s) * 1000.0 for s in raw], dtype=torch.float32)
    sigs = torch.tensor(raw + [0.0], dtype=torch.float32)
    return ts, sigs


def apply_cli_cfg(cfg, items):
    d = dict(items)
    if d.get("turbo") == "1":
        cfg.turbo = True
        cfg.__post_init__()
    for k, v in items:
        if k == "turbo":
            continue
        cur = getattr(cfg, k)
        setattr(cfg, k, (v == "1") if isinstance(cur, bool) else json.loads(v) if isinstance(cur, dict) else type(cur)(v))
    return cfg


def _fid(name):
    return getattr(ttnn.MathFidelity, name)


@dataclass
class Cfg:
    wdtype: str = "bf8"          # block linear weights: bf16 / bf8 / bf4
    mm_fid: str = "HiFi2"        # block matmul fidelity
    act8: bool = False           # 8-bit activations into the block matmuls (minimal_matmul needs equal dtypes)
    mm: str = "linear"           # linear (ttnn.linear) / minimal (ttnn.experimental.minimal_matmul)
    swiglu_fused: bool = False   # minimal_matmul fuse_swiglu for gate/proj
    sdpa_fid: str = "HiFi2"
    sdpa_q: int = 256
    sdpa_k: int = 512
    sdpa_exp_approx: bool = False
    sdpa_math_approx: bool = False
    att8: bool = False           # q/k/v in BF8 into SDPA (after RoPE)
    attout8: bool = False        # SDPA output in BF8 into to_out
    norm_fid: str = "HiFi4"
    rope_fid: str = "HiFi4"
    fp32_acc: bool = True
    mm_blocks: dict = field(default_factory=dict)   # (M,K,N) -> (mb,kb,nb,sh,sw)
    fuse_qk: bool = False        # q/k per-head RMSNorm + RoPE (+ head split) in one op (tt_dit dit_fused_distributed_rmsnorm)
    qkv_split: bool = False      # qkv matmul writes q / k / v as three tensors (minimal_matmul_split)
    ln_fused: bool = False       # modulated LayerNorm as tt_dit's fused Welford op, output straight in the matmul dtype
    mm_tuned: bool = False       # blockings from the mmbench sweep (11x10 grid, BF8, HiFi2) instead of the 8x8x8 default
    fuse_res: bool = False       # to_out / ff2 as dit_minimal_matmul_addcmul_fused: x + gate * (h @ W) in the matmul epilogue
    kvbuf: bool = False          # img21 edit: K/V buffers [image slot | cached prefix] built once per prompt; per step fill_cache writes the image K/V in place
    pfx_nomask: bool = False     # img21 edit: prefix chunks inside one image block run unmasked (logical key length = block end)
    kv8: bool = False            # q/k (fused norm output) and v in BF8 before the K/V concat; prefix K/V kept in BF8
    fa_bf8: bool = False         # custom 110-core zero-concat target+prefix FlashAttention (qi21_fa_bf8)
    fa_fid: str = "auto"         # qi21_fa_bf8 math fidelity: auto (LoFi <=20k, HiFi2 >20k) / LoFi / HiFi2
    fa_exp_approx: bool = True   # qi21_fa_bf8 exp approx mode
    fa_mcast: str = "auto"       # qi21_fa_bf8 mcast mode: auto / row11 / col5 / col2
    fa_concat_out: bool = True   # qi21_fa_bf8 direct [1,1,N,4096] output (eliminates concatenate_heads + typecast)
    fa_pfx: bool = False         # use qi21_fa_bf8 on unmasked prefix blocks in prefix_joint
    fused_heads_k: bool = False  # custom 1-program 110-core FusedQi21Heads (QKV split + QK RMSNorm + RoPE + bf8)
    fused_ln_k: bool = False     # custom 1-program 110-core FusedQi21LnMod (addcmul + FP32 LayerNorm + scale + bf8)
    qkv8: bool = False           # output QKV matmul in bfloat8_b for FusedQi21Heads
    res8: bool = False           # output to_out & ff2 matmuls in bfloat8_b for FusedQi21LnMod
    swiglu_k: bool = False       # ff1 without fuse_swiglu + custom 110-core FusedQi21Swiglu
    pack_kv: bool = False        # on SP>1, pack K+V into [1,64,N_local,128] for single AllGather
    fa_sparse: float = 0.0       # 0=dense; >0=dynamic B=128 block-sparse FA keep ratio (prefix+blk0/last always dense)
    fa_qchunk: int = 0           # explicit FA q_chunk_tiles (0=auto)
    fa_kchunk: int = 0           # explicit FA k_chunk_tiles (0=auto)
    mm_best_acc: bool = False    # per-shape optimal fp32_dest_acc_en in MM_TUNED_BEST
    turbo: bool = False          # preset: full 110-core custom kernel Turbo stack

    def __post_init__(self):
        if self.turbo:
            self.mm = "minimal"
            self.swiglu_fused = True
            self.act8 = True
            self.att8 = True
            self.kv8 = True
            self.mm_tuned = True
            self.mm_fid = "LoFi"
            self.rope_fid = "HiFi2"
            self.fa_bf8 = True
            self.fused_heads_k = True
            self.fused_ln_k = True
            self.qkv8 = True
            self.res8 = True
            self.swiglu_k = True
            self.pack_kv = False
            self.mm_best_acc = True
            self.pfx_nomask = True
            self.fa_pfx = True
            self.fuse_qk = False
            self.qkv_split = False
            self.ln_fused = False


# mmbench_HiFi2.json (29 Nov, card 1): best (M_block, K_block, N_block, sub_h, sub_w) per DiT shape on the 11x10 grid
MM_TUNED = {(8160, 4096, 24576): (4, 16, 8, 4, 1), (8160, 12288, 4096): (8, 8, 8, 4, 1), (8160, 4096, 12288): (4, 16, 4, 4, 1),
            (8160, 4096, 4096): (8, 8, 8, 4, 1)}


# mmbench_LoFi.json (29 Nov, card 1): the same sweep at LoFi
MM_TUNED_LOFI = {
    (8160, 4096, 24576): (16, 8, 8, 1, 4), (8160, 12288, 4096): (8, 8, 8, 4, 1),
    (8160, 4096, 12288): (4, 16, 16, 1, 4), (8160, 4096, 4096): (8, 4, 8, 4, 1),
    (4080, 4096, 24576): (8, 8, 8, 1, 4), (4080, 12288, 4096): (8, 8, 8, 4, 1),
    (4080, 4096, 12288): (4, 16, 8, 1, 4), (4080, 4096, 4096): (8, 4, 8, 4, 1),
    (4096, 4096, 24576): (8, 8, 8, 1, 4), (4096, 12288, 4096): (8, 8, 8, 4, 1),
    (4096, 4096, 12288): (4, 16, 8, 1, 4), (4096, 4096, 4096): (8, 4, 8, 4, 1),
}
MM_TUNED_LOFI_FP16 = {
    (8160, 4096, 24576): (16, 8, 8, 2, 4), (8160, 12288, 4096): (8, 8, 8, 4, 2),
    (8160, 4096, 12288): (8, 8, 16, 2, 4), (8160, 4096, 4096): (12, 8, 8, 4, 2),
    (4080, 4096, 24576): (8, 8, 8, 2, 4), (4080, 12288, 4096): (8, 8, 16, 2, 4),
    (4080, 4096, 12288): (8, 4, 8, 2, 4), (4080, 4096, 4096): (8, 8, 16, 2, 4),
    (4096, 4096, 24576): (8, 8, 8, 2, 4), (4096, 12288, 4096): (8, 8, 16, 2, 4),
    (4096, 4096, 12288): (8, 4, 8, 2, 4), (4096, 4096, 4096): (8, 8, 16, 2, 4),
}

# Measured best (M_block, K_block, N_block, sub_h, sub_w, fp32_dest_acc_en) on 11x10 LoFi for ff1_nosw + bf8 outs
MM_TUNED_BEST = {
    (160, 4096, 12288):  (1, 16, 8, 1, 4, 0),  (160, 4096, 4096):  (1, 16, 8, 1, 4, 0),
    (160, 4096, 24576):  (1, 16, 8, 1, 4, 0),  (160, 12288, 4096): (4, 16, 8, 2, 4, 0),
    (320, 4096, 12288):  (2, 16, 8, 2, 4, 0),  (320, 4096, 4096):  (1, 16, 8, 1, 4, 0),
    (320, 4096, 24576):  (2, 16, 8, 2, 2, 0),  (320, 12288, 4096): (2, 8, 16, 2, 4, 0),
    (1024, 4096, 12288): (4, 8, 12, 2, 4, 0),  (1024, 4096, 4096): (4, 8, 8, 2, 4, 0),
    (1024, 4096, 24576): (8, 8, 12, 4, 2, 0),  (1024, 12288, 4096):(4, 16, 8, 2, 4, 0),
    (2048, 4096, 12288): (8, 8, 8, 1, 4, 1),   (2048, 4096, 4096): (8, 4, 8, 1, 4, 1),
    (2048, 4096, 24576): (8, 8, 8, 1, 4, 1),   (2048, 12288, 4096):(8, 8, 8, 1, 4, 1),
    (3072, 4096, 12288): (8, 8, 8, 2, 4, 0),   (3072, 4096, 4096): (6, 8, 16, 1, 4, 0),
    (3072, 4096, 24576): (16, 8, 8, 2, 4, 0),  (3072, 12288, 4096):(6, 8, 16, 2, 4, 0),
    (4096, 4096, 12288): (8, 4, 8, 2, 4, 0),   (4096, 4096, 4096): (8, 4, 16, 2, 4, 0),
    (4096, 4096, 24576): (8, 8, 16, 2, 4, 0),  (4096, 12288, 4096):(8, 8, 16, 2, 4, 0),
    (8160, 4096, 12288): (6, 8, 8, 2, 4, 0),   (8160, 4096, 4096): (8, 8, 8, 4, 1, 1),
    (8160, 4096, 24576): (6, 8, 16, 2, 4, 0),  (8160, 12288, 4096):(8, 8, 8, 4, 1, 1),
    (16384, 4096, 12288):(16, 8, 12, 1, 4, 0), (16384, 4096, 4096):(8, 8, 8, 4, 1, 1),
    (16384, 4096, 24576):(8, 8, 12, 4, 2, 0),  (16384, 12288, 4096):(8, 8, 8, 4, 1, 1),
}


def open_dev(sp=None):
    """1xSP mesh device; auto-detects SP=2 or SP=4 from TT_VISIBLE_DEVICES or QI21_SP."""
    if sp is None:
        env_sp = os.environ.get("QI21_SP")
        if env_sp is not None:
            sp = int(env_sp)
        else:
            tvd = os.environ.get("TT_VISIBLE_DEVICES", "1")
            sp = len([x for x in tvd.split(",") if x.strip()])
    if sp > 1:
        topo = os.environ.get("QI21_SP_TOPOLOGY", "linear").lower()
        fcfg = ttnn.FabricConfig.FABRIC_1D_RING if topo == "ring" else ttnn.FabricConfig.FABRIC_1D
        ttnn.set_fabric_config(fcfg)
        return ttnn.open_mesh_device(ttnn.MeshShape(1, sp), l1_small_size=32768, trace_region_size=200_000_000)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=200_000_000)


def close_dev(dev):
    ndev = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
    ttnn.close_mesh_device(dev)
    if ndev > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def to_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]) if hasattr(ttnn, "get_device_tensors") else ttnn.to_torch(t)


def to_t_sharded(t, N=None, dim=2):
    if hasattr(ttnn, "get_device_tensors"):
        dts = ttnn.get_device_tensors(t)
        if len(dts) > 1:
            out = torch.cat([ttnn.to_torch(d) for d in dts], dim=dim)
        else:
            out = ttnn.to_torch(dts[0])
    else:
        out = ttnn.to_torch(t)
    if N is not None:
        sl = [slice(None)] * out.ndim
        sl[dim] = slice(0, N)
        out = out[tuple(sl)]
    return out


class QI21:
    def __init__(self, dev, mdir, cfg, cache_dir=None, cache_ro=None, log=print):
        self.dev, self.cfg, self.log = dev, cfg, log
        self.sp = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
        self._rep = ttnn.ReplicateTensorToMesh(dev) if self.sp > 1 else None
        self._shard2 = ttnn.ShardTensor2dMesh(dev, mesh_shape=(1, self.sp), dims=(None, 2)) if self.sp > 1 else None
        self.sp_ccl = None
        if self.sp > 1:
            from kernels.sp_ccl import SpCCL
            self.sp_ccl = SpCCL(dev)
        is_turbo = "turbo" in str(mdir).lower()
        self.is_turbo = is_turbo
        if cache_dir is not None:
            self.cache_dir = cache_dir
        elif is_turbo:
            self.cache_dir = os.environ.get("QI21_TURBO_CACHE", "/mnt/nvme/qi21_work/cache_turbo")
        else:
            self.cache_dir = os.environ.get("QI21_CACHE", "/mnt/nvme/qi21_work/cache")
        if cache_ro is not None:
            self.cache_ro = cache_ro
        elif is_turbo:
            self.cache_ro = ""
        else:
            self.cache_ro = os.environ.get("QI21_CACHE_RO", "/mnt/nvme/qi21/cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        t0 = time.time()
        self.sd_files = mdir + "/transformer"
        self._sd = None
        self.grid = dev.compute_with_storage_grid_size()
        wdt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[cfg.wdtype]
        self.wdt = wdt
        self.blocks = []
        for i in range(NB):
            p = f"transformer_blocks.{i}."
            qkv = lambda: torch.cat([self.sd(p + "attn.to_q.weight"), self.sd(p + "attn.to_k.weight"), self.sd(p + "attn.to_v.weight")], 0).T
            if cfg.swiglu_fused:
                ff1 = lambda: prepare_for_fused_swiglu(torch.cat([self.sd(p + "img_mlp.gate_layer.weight"), self.sd(p + "img_mlp.proj.weight")], 0).T,
                                                       ndev=1, gate_is_first=True)
                b = dict(ff1=self.w(f"b{i}_ff1_sw", ff1, wdt))
            else:
                b = dict(gate=self.w(f"b{i}_gate", lambda: self.sd(p + "img_mlp.gate_layer.weight").T, wdt),
                         proj=self.w(f"b{i}_proj", lambda: self.sd(p + "img_mlp.proj.weight").T, wdt))
            b.update(qkv=self.w(f"b{i}_qkv", qkv, wdt),
                     o=self.w(f"b{i}_o", lambda: self.sd(p + "attn.to_out.0.weight").T, ttnn.bfloat16 if cfg.fuse_res else wdt),
                     ff2=self.w(f"b{i}_ff2", lambda: self.sd(p + "img_mlp.out.weight").T, ttnn.bfloat16 if cfg.fuse_res else wdt),
                     nq=self.w(f"b{i}_nq", lambda: self.sd(p + "attn.norm_q.weight").reshape(1, HD), ttnn.bfloat16),
                     nk=self.w(f"b{i}_nk", lambda: self.sd(p + "attn.norm_k.weight").reshape(1, HD), ttnn.bfloat16))
            self.blocks.append(b)
        bf = ttnn.bfloat16
        if cfg.fuse_qk:
            from models.tt_dit.layers.normalization import DistributedRMSNorm
            from models.tt_dit.parallel.manager import CCLManager
            self.ccl = CCLManager(dev, num_links=1, topology=ttnn.Topology.Linear)
            for i, b in enumerate(self.blocks):
                for nm in ("q", "k"):
                    n = DistributedRMSNorm(embedding_dim=DIM, norm_eps=EPS, norm_elementwise_affine=True, bias=False, mesh_axis=0,
                                           mesh_device=dev, ccl_manager=self.ccl)
                    n.load_torch_state_dict({"weight": to_t(b["n" + nm]).reshape(HD).float().repeat(HEADS).to(torch.bfloat16)})
                    b["fn" + nm] = n
        if cfg.ln_fused:
            from models.tt_dit.layers.normalization import DistributedLayerNorm
            from models.tt_dit.parallel.manager import CCLManager
            if not hasattr(self, "ccl"):
                self.ccl = CCLManager(dev, num_links=1, topology=ttnn.Topology.Linear)
            self.ln = DistributedLayerNorm(DIM, norm_eps=EPS, norm_elementwise_affine=False, bias=False, mesh_axis=0, mesh_device=dev,
                                           ccl_manager=self.ccl)
            self.zero_row = ttnn.from_torch(torch.zeros(1, DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.img_in = self.w("img_in", lambda: self.sd("img_in.weight").T, bf)
        self.proj_out = self.w("proj_out", lambda: self.sd("proj_out.weight").T, bf)
        self.txt_in1 = self.w("txt_in1", lambda: self.sd("txt_in.in_layer.weight").T, bf)
        self.txt_in2 = self.w("txt_in2", lambda: self.sd("txt_in.out_layer.weight").T, bf)
        self.txt_norm = self.w("txt_norm", lambda: (self.sd("txt_in.text_norm.weight").float() + 1).reshape(1, DIM), bf)
        # host-side (fp32) timestep tower + shared modulation + final-norm scale
        self.t_l1 = self.sd("time_text_embed.timestep_embedder.linear_1.weight").float()
        self.t_l2 = self.sd("time_text_embed.timestep_embedder.linear_2.weight").float()
        self.mod_w = self.sd("modulation.1.weight").float()
        self.out_w = self.sd("norm_out.linear.weight").float()
        self._sd = None
        self.tm = ttnn.from_torch(get_rot_transformation_mat(), dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev)
        self.fheads = None
        if cfg.fused_heads_k:
            from kernels.fused_qi21_heads import FusedQi21Heads
            self.fheads = FusedQi21Heads(dev, self.tm, eps=EPS, fidelity=_fid(cfg.rope_fid))
        self.fln = None
        if cfg.fused_ln_k:
            from kernels.fused_qi21_ln_mod import FusedQi21LnMod
            self.fln = FusedQi21LnMod(dev, eps=EPS)
        self.fswiglu = None
        if cfg.swiglu_k:
            from kernels.fused_qi21_swiglu import FusedQi21Swiglu
            self.fswiglu = FusedQi21Swiglu(dev, fast_schraudolph=True, fp32_dest_acc_en=False)
        self.mod_cache = {}
        c = cfg
        self.cc_mm = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.mm_fid), math_approx_mode=False,
                                                            fp32_dest_acc_en=c.fp32_acc, packer_l1_acc=True)
        self.cc_mm_t = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.mm_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_mm_f = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.mm_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=False, packer_l1_acc=True)
        self.cc_hi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                            fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_norm = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.norm_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=False)
        self.cc_rope = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.rope_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_sdpa = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.sdpa_fid), math_approx_mode=c.sdpa_math_approx,
                                                              fp32_dest_acc_en=False, packer_l1_acc=False)
        self.pc_sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=c.sdpa_q,
                                              k_chunk_size=c.sdpa_k, exp_approx_mode=c.sdpa_exp_approx)
        self.pc_sdpa_txt = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=64,
                                                  k_chunk_size=64, exp_approx_mode=False)
        log(f"QI21 weights ready {time.time()-t0:.1f}s (wdtype {c.wdtype}, sp={self.sp})")

    # ---------------------------------------------------------------- weights
    def sd(self, k):
        if self._sd is None:
            self._sd = {}
            for f in sorted(os.listdir(self.sd_files)):
                if f.endswith(".safetensors"):
                    self._sd.update(load_file(os.path.join(self.sd_files, f)))
        return self._sd[k]

    def w(self, name, fn, dtype):
        tag = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bf8", ttnn.bfloat4_b: "bf4"}[dtype]
        ro_path = f"{self.cache_ro}/{name}_{tag}.tensorbin" if self.cache_ro else None
        if ro_path and os.path.exists(ro_path):
            return ttnn.load_tensor(ro_path, device=self.dev)
        path = f"{self.cache_dir}/{name}_{tag}.tensorbin"
        if os.path.exists(path):
            return ttnn.load_tensor(path, device=self.dev)
        t = fn().contiguous().to(torch.bfloat16)
        h = ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        ttnn.dump_tensor(path[:-10] + ".tmp.tensorbin", h)
        os.replace(path[:-10] + ".tmp.tensorbin", path)
        return ttnn.to_device(h, self.dev)

    # ---------------------------------------------------------------- host-side timestep tables
    def modrows(self, t):
        """t = scheduler timestep in [0, 1000]. Returns device rows (1+s1, tanh g1, 1+s2, tanh g2, 1+s_out)."""
        key = round(float(t), 6)
        if key not in self.mod_cache:
            half = 128
            freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
            # diffusers: timestep/1000 in bf16 (pipeline), *1000 in fp32 inside the embedding
            tt = torch.tensor([float(t)], dtype=torch.float32).to(torch.bfloat16).float() / 1000
            tt = torch.tensor([tt.item()]).to(torch.bfloat16).float() * 1000
            a = tt[:, None] * freqs[None]
            emb = torch.cat([torch.cos(a), torch.sin(a)], -1).to(torch.bfloat16).float()
            temb = (torch.nn.functional.silu((emb @ self.t_l1.T).to(torch.bfloat16).float()).to(torch.bfloat16).float() @ self.t_l2.T).to(torch.bfloat16).float()
            st = torch.nn.functional.silu(temb).to(torch.bfloat16).float()
            mod = (st @ self.mod_w.T).to(torch.bfloat16).float()
            s1, g1, s2, g2 = mod.chunk(4, -1)
            so = (st @ self.out_w.T).to(torch.bfloat16).float()
            rows = [1 + s1, torch.tanh(g1), 1 + s2, torch.tanh(g2), 1 + so]
            up = lambda r, sh: ttnn.from_torch(r.to(torch.bfloat16).reshape(*sh), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
            # norm weights as [1, DIM] (layer_norm), gates as [1, 1, 1, DIM] (addcmul broadcast)
            self.mod_cache[key] = [up(rows[0], (1, DIM)), up(rows[1], (1, 1, 1, DIM)), up(rows[2], (1, DIM)), up(rows[3], (1, 1, 1, DIM)),
                                   up(rows[4], (1, DIM))]
        return self.mod_cache[key]

    @staticmethod
    def rope_angles(pos3):
        """pos3: [S, 3] (frame, h, w) positions -> [S, 64] angles (axes 16/56/56, theta 10000)."""
        outs = []
        for ax, d in enumerate((16, 56, 56)):
            inv = 1.0 / torch.pow(10000, torch.arange(0, d, 2).to(torch.float32).div(d))
            outs.append(torch.outer(pos3[:, ax].float(), inv))
        return torch.cat(outs, -1)

    def rope_dev(self, ang, S_pad, shard=False):
        cos = torch.cos(ang).repeat_interleave(2, -1)
        sin = torch.sin(ang).repeat_interleave(2, -1)
        if cos.shape[0] < S_pad:
            z = torch.zeros(S_pad - cos.shape[0], HD)
            cos, sin = torch.cat([cos, z + 1]), torch.cat([sin, z])
        mm = (self._shard2 if shard else self._rep) if self.sp > 1 else None
        f = lambda x: ttnn.from_torch(x.reshape(1, 1, S_pad, HD).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                      layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=mm)
        return f(cos), f(sin)

    # ---------------------------------------------------------------- ops
    def mod_ln(self, x, w):
        """LayerNorm(x) * w (w = 1 + scale row)."""
        if self.cfg.ln_fused:
            return self.ln(x, dynamic_weight=w, dynamic_bias=self.zero_row, dtype=ttnn.bfloat8_b if self.cfg.act8 else None)
        return ttnn.layer_norm(x, epsilon=EPS, weight=w, compute_kernel_config=self.cc_norm)

    def gelu_tanh(self, x):
        """0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), as torch's GELU(approximate='tanh')."""
        x3 = ttnn.multiply(ttnn.multiply(x, x), x)
        inner = ttnn.multiply(ttnn.add(x, ttnn.multiply(x3, 0.044715)), math.sqrt(2 / math.pi))
        return ttnn.multiply(ttnn.multiply(x, 0.5), ttnn.add(ttnn.tanh(inner), 1.0))

    def _mm_lookup(self, M, K, N):
        if self.cfg.mm_fid == "LoFi" and self.cfg.mm_best_acc and (not self.cfg.swiglu_fused or self.cfg.swiglu_k or N != 24576):
            M_q = M if (M, K, N) in MM_TUNED_BEST else (
                8160 if M >= 6144 else (4096 if M >= 3600 else (3072 if M >= 2560 else (2048 if M >= 1536 else (1024 if M >= 512 else (320 if M >= 200 else 160)))))
            )
            entry = MM_TUNED_BEST.get((M_q, K, N))
            if entry is not None:
                return entry[:5], (self.cc_mm_t if entry[5] else self.cc_mm_f)
        if self.cfg.mm_fid == "LoFi":
            tab = MM_TUNED_LOFI if self.cfg.fp32_acc else MM_TUNED_LOFI_FP16
        else:
            tab = MM_TUNED
        M_q = M if (M, K, N) in tab else (4096 if M == 4080 else (8160 if M == 8192 else M))
        blk = self.cfg.mm_blocks.get((M, K, N)) or (tab.get((M_q, K, N)) if self.cfg.mm_tuned else None)
        return blk, self.cc_mm

    def mmcfg(self, M, K, N):
        blk, _ = self._mm_lookup(M, K, N)
        if blk is None:
            return get_matmul_config(M, K, N, self.grid)
        return ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2], subblock_h=blk[3], subblock_w=blk[4],
                                        compute_with_storage_grid_size=self.grid)

    def _mm_cfg_cc(self, M, K, N):
        blk, cc = self._mm_lookup(M, K, N)
        if blk is None:
            return get_matmul_config(M, K, N, self.grid), cc
        return ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2], subblock_h=blk[3], subblock_w=blk[4],
                                        compute_with_storage_grid_size=self.grid), cc

    def mm_res(self, x, w, res, gate):
        """res + gate * (x @ w), fused when cfg.fuse_res."""
        if not self.cfg.fuse_res:
            y = self.mm(x, w); out = ttnn.addcmul(res, y, gate); ttnn.deallocate(y); return out
        if x.get_dtype() != w.get_dtype():
            x = ttnn.typecast(x, w.get_dtype())
        M, K, N = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
        cfg, cc = self._mm_cfg_cc(M, K, N)
        out = ttnn.experimental.dit_minimal_matmul_addcmul_fused(x, w, 1.0, res, gate, config=cfg, compute_kernel_config=cc, dtype=res.get_dtype())
        return out if len(out.shape) == 4 else ttnn.reshape(out, (1, 1, out.shape[-2], out.shape[-1]))

    def mm(self, x, w, out_dtype=None):
        c = self.cfg
        if c.mm == "minimal":
            if x.get_dtype() != w.get_dtype():
                x = ttnn.typecast(x, w.get_dtype())
            M, K, N = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
            cfg, cc = self._mm_cfg_cc(M, K, N)
            return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=cc,
                                                    dtype=out_dtype or ttnn.bfloat16)
        if c.act8 and x.get_dtype() != ttnn.bfloat8_b:
            x = ttnn.typecast(x, ttnn.bfloat8_b)
        return ttnn.linear(x, w, compute_kernel_config=self.cc_mm, dtype=out_dtype or ttnn.bfloat16,
                           core_grid=ttnn.CoreGrid(y=self.grid.y, x=self.grid.x))

    def ffn(self, b, h, out_dtype=None):
        c = self.cfg
        if c.swiglu_fused:
            M, K, N = h.padded_shape[-2], h.padded_shape[-1], b["ff1"].padded_shape[-1]
            if h.get_dtype() != b["ff1"].get_dtype():
                h = ttnn.typecast(h, b["ff1"].get_dtype())
            cfg, cc = self._mm_cfg_cc(M, K, N)
            f_dt = ttnn.bfloat8_b if (c.act8 and not c.fuse_res) else ttnn.bfloat16
            if self.fswiglu is not None:
                ff1_out = ttnn.experimental.minimal_matmul(input_tensor=h, weight_tensor=b["ff1"], config=cfg, compute_kernel_config=cc,
                                                           dtype=f_dt, fuse_swiglu=False)
                f = self.fswiglu(ff1_out, out_dtype=f_dt)
                ttnn.deallocate(ff1_out)
            else:
                f = ttnn.experimental.minimal_matmul(input_tensor=h, weight_tensor=b["ff1"], config=cfg, compute_kernel_config=cc,
                                                     dtype=f_dt, fuse_swiglu=True)
        else:
            g = self.mm(h, b["gate"]); u = self.mm(h, b["proj"])
            f = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU])
            ttnn.deallocate(g); ttnn.deallocate(u)
        if getattr(self, "_ffn_res", None) is not None:
            res, gate = self._ffn_res; self._ffn_res = None
            y = self.mm_res(f, b["ff2"], res, gate)
        else:
            y = self.mm(f, b["ff2"], out_dtype=out_dtype)
        ttnn.deallocate(f)
        return y

    def qkv_heads(self, b, h, cos, sin, qk_dtype=None, pack_kv=False):
        c = self.cfg
        if c.fused_heads_k:
            qkv_dt = ttnn.bfloat8_b if c.qkv8 else ttnn.bfloat16
            qkv = self.mm(h, b["qkv"], out_dtype=qkv_dt)
            res = self.fheads(qkv, b["nq"], b["nk"], cos, sin, out_dtype=qk_dtype or ttnn.bfloat16, pack_kv=pack_kv)
            ttnn.deallocate(qkv)
            return res
        if c.fuse_qk:
            if c.qkv_split:
                x = h if h.get_dtype() == b["qkv"].get_dtype() else ttnn.typecast(h, b["qkv"].get_dtype())
                M, K, N = x.padded_shape[-2], x.padded_shape[-1], b["qkv"].padded_shape[-1]
                q_f, k_f, v_f = ttnn.experimental.minimal_matmul_split(x, b["qkv"], chunks=3, dim=-1, compute_kernel_config=self.cc_mm,
                                                                        config=self.mmcfg(M, K, N), dtype=ttnn.bfloat16)
            else:
                qkv = self.mm(h, b["qkv"])
                q_f = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, qkv.shape[2], DIM]); k_f = ttnn.slice(qkv, [0, 0, 0, DIM], [1, 1, qkv.shape[2], 2 * DIM])
                v_f = ttnn.slice(qkv, [0, 0, 0, 2 * DIM], [1, 1, qkv.shape[2], 3 * DIM]); ttnn.deallocate(qkv)
            q = b["fnq"](q_f, num_heads_per_device=HEADS, rope_cos=cos, rope_sin=sin, trans_mat=self.tm, per_head_norm=True, dtype=qk_dtype)
            k = b["fnk"](k_f, num_heads_per_device=HEADS, rope_cos=cos, rope_sin=sin, trans_mat=self.tm, per_head_norm=True, dtype=qk_dtype)
            ttnn.deallocate(q_f); ttnn.deallocate(k_f)
            if qk_dtype is not None and v_f.get_dtype() != qk_dtype:
                v8 = ttnn.typecast(v_f, qk_dtype); ttnn.deallocate(v_f); v_f = v8
            v, _, _ = ttnn.experimental.nlp_create_qkv_heads(v_f, num_heads=HEADS, num_kv_heads=0, transpose_k_heads=False)
            ttnn.deallocate(v_f)
            return q, k, v
        qkv = self.mm(h, b["qkv"])
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=HEADS, num_kv_heads=HEADS, transpose_k_heads=False)
        ttnn.deallocate(qkv)
        q = ttnn.rms_norm(q, epsilon=EPS, weight=b["nq"], compute_kernel_config=self.cc_norm)
        k = ttnn.rms_norm(k, epsilon=EPS, weight=b["nk"], compute_kernel_config=self.cc_norm)
        q = ttnn.experimental.rotary_embedding_llama(q, cos, sin, self.tm, compute_kernel_config=self.cc_rope)
        k = ttnn.experimental.rotary_embedding_llama(k, cos, sin, self.tm, compute_kernel_config=self.cc_rope)
        return q, k, v

    # ---------------------------------------------------------------- prefix (text) pass
    def prefix(self, emb):
        """emb: torch [1, P, 4096] bf16 (Qwen3-VL hidden states). Builds the per-block text K/V cache."""
        P = emb.shape[1]; Pp = -(-P // 32) * 32
        self.P, self.Pp = P, Pp
        x = torch.zeros(1, 1, Pp, DIM, dtype=torch.bfloat16); x[0, 0, :P] = emb[0].to(torch.bfloat16)
        x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        # txt_in: zero-centred RMSNorm, Linear, GELU(tanh), Linear
        x = ttnn.rms_norm(x, epsilon=EPS, weight=self.txt_norm, compute_kernel_config=self.cc_hi)
        x = ttnn.linear(x, self.txt_in1, compute_kernel_config=self.cc_hi)
        x = self.gelu_tanh(x)
        x = ttnn.linear(x, self.txt_in2, compute_kernel_config=self.cc_hi)
        pos = torch.arange(P)[:, None].expand(P, 3)
        cos, sin = self.rope_dev(self.rope_angles(pos), Pp)
        s1, g1, s2, g2, _ = self.modrows(0.0)
        self.kv = []
        pf_act_dt = ttnn.bfloat8_b if self.cfg.act8 else ttnn.bfloat16
        for b in self.blocks:
            h = self.fln.ln_mod(x, s1, out_dtype=pf_act_dt) if self.cfg.fused_ln_k else ttnn.layer_norm(x, epsilon=EPS, weight=s1, compute_kernel_config=self.cc_norm)
            q, k, v = self.qkv_heads(b, h, cos, sin)
            ttnn.deallocate(h)
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, program_config=self.pc_sdpa_txt,
                                                              compute_kernel_config=self.cc_hi)
            if self.cfg.kv8:
                k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b); ttnn.deallocate(k); ttnn.deallocate(v); k, v = k8, v8
            self.kv.append((k, v))
            ttnn.deallocate(q)
            o = ttnn.transformer.concatenate_heads(o)
            y = self.mm(o, b["o"]); ttnn.deallocate(o)
            if self.cfg.fused_ln_k:
                h, x2 = self.fln.addcmul_ln_mod(x, y, g1, s2, out_dtype=pf_act_dt)
                ttnn.deallocate(y); ttnn.deallocate(x); x = x2
            else:
                x = ttnn.addcmul(x, y, g1); ttnn.deallocate(y)
                h = ttnn.layer_norm(x, epsilon=EPS, weight=s2, compute_kernel_config=self.cc_norm)
            y = self.ffn(b, h); ttnn.deallocate(h)
            x = ttnn.addcmul(x, y, g2); ttnn.deallocate(y)
        ttnn.deallocate(x)

    # ---------------------------------------------------------------- joint prefix pass (text + condition images)
    def prefix_joint(self, xj, pos3, limit, C=None):
        """loa-qi21 reference images with 32-aligned boundary chunking + coalesced unmasked FA + fln."""
        S = xj.shape[0]
        use_balign = os.environ.get("QI21_BALIGN", "1") == "1" and self.cfg.pfx_nomask and self.cfg.fa_pfx
        C_chunk = 32 if use_balign else (C or int(os.environ.get("QI21_PCHUNK", "1024")))
        Sd = -(-S // C_chunk) * C_chunk
        Pp = -(-S // 32) * 32
        self.P, self.Pp = S, Pp
        tu = time.time()
        x = torch.zeros(1, 1, Sd, DIM, dtype=torch.bfloat16); x[0, 0, :S] = xj.to(torch.bfloat16)
        x = ttnn.to_layout(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev), ttnn.TILE_LAYOUT)
        cos, sin = self.rope_dev(self.rope_angles(pos3), Sd)
        ttnn.synchronize_device(self.dev); self.upload_s = round(time.time() - tu, 2)
        lim = torch.ones(Sd, dtype=torch.long); lim[:S] = limit

        t0 = time.time()
        if use_balign:
            raw_segs = []
            for a in range(0, Sd, 32):
                la = lim[a:a + 32]
                lmin, lmax = int(la.min()), int(la.max())
                if a + 32 <= S and lmin == lmax and lmin >= a + 32:
                    if raw_segs and raw_segs[-1][3] is None and raw_segs[-1][2] == lmin:
                        raw_segs[-1][1] += 32
                    else:
                        raw_segs.append([a, 32, lmin, None])
                else:
                    kend = min(Sd, -(-lmax // 32) * 32)
                    if raw_segs and raw_segs[-1][3] == "M" and raw_segs[-1][1] < 256:
                        raw_segs[-1][1] += 32
                        raw_segs[-1][2] = max(raw_segs[-1][2], kend)
                    else:
                        raw_segs.append([a, 32, kend, "M"])
            max_mlq = max((lq for _, lq, _, fl in raw_segs if fl == "M"), default=32)
        else:
            raw_segs = []
            for a in range(0, Sd, C_chunk):
                la = lim[a:a + C_chunk]
                if self.cfg.pfx_nomask and a + C_chunk <= S and int(la.min()) == int(la.max()) and int(la.min()) >= a + C_chunk:
                    L = int(la.min())
                    if raw_segs and raw_segs[-1][3] is None and raw_segs[-1][2] == L and raw_segs[-1][0] + raw_segs[-1][1] == a:
                        raw_segs[-1][1] += C_chunk
                    else:
                        raw_segs.append([a, C_chunk, L, None])
                else:
                    kend = min(Sd, -(-int(la.max()) // 512) * 512)
                    raw_segs.append([a, C_chunk, kend, "M"])
            max_mlq = C_chunk

        dev_masks = os.environ.get("QI21_DEV_MASKS", "1") == "1"
        if dev_masks and (getattr(self, "_colidx", None) is None or self._colidx_w < Sd or self._colidx_c < max_mlq):
            if getattr(self, "_colidx", None) is not None: ttnn.deallocate(self._colidx)
            ci = torch.arange(Sd, dtype=torch.float32).expand(max_mlq, Sd).reshape(1, 1, max_mlq, Sd).contiguous()
            self._colidx = ttnn.from_torch(ci, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev)
            self._colidx_w, self._colidx_c = Sd, max_mlq

        chunks = []
        for a, lq, kend, fl in raw_segs:
            if fl is None:
                chunks.append((a, lq, kend, None))
                continue
            if dev_masks:
                ci = self._colidx if (lq == self._colidx_c and kend == self._colidx_w) else ttnn.slice(self._colidx, [0, 0, 0, 0], [1, 1, lq, kend])
                lc = ttnn.from_torch(lim[a:a + lq].float().reshape(1, 1, lq, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev)
                lt = ttnn.lt(ci, lc)
                mk = ttnn.typecast(ttnn.multiply(ttnn.subtract(lt, 1.0), 1e30), ttnn.bfloat4_b)
                ttnn.deallocate(lt); ttnn.deallocate(lc)
                if ci is not self._colidx: ttnn.deallocate(ci)
            else:
                m = torch.arange(kend)[None, :] < lim[a:a + lq, None]
                mk = torch.zeros(1, 1, lq, kend, dtype=torch.bfloat16).masked_fill_(~m[None, None], float("-inf"))
                mk = ttnn.from_torch(mk, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.dev)
            chunks.append((a, lq, kend, mk))
        ttnn.synchronize_device(self.dev)
        self.mask_s = round(time.time() - t0, 2)

        qc, kc_ = (int(v) for v in os.environ.get("QI21_PSDPA", "256x256").split("x"))
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=qc, k_chunk_size=kc_, exp_approx_mode=False)
        cc = self.cc_hi if os.environ.get("QI21_PREFIX_FID", "HiFi4") == "HiFi4" else self.cc_sdpa
        qu, ku = (int(v) for v in os.environ.get("QI21_PSDPA_U", f"{qc}x{kc_}").split("x"))
        pcu = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=qu, k_chunk_size=ku, exp_approx_mode=False)
        s1, g1, s2, g2, _ = self.modrows(0.0)
        act_dt = ttnn.bfloat8_b if self.cfg.act8 else ttnn.bfloat16
        res_dt = ttnn.bfloat8_b if (self.cfg.res8 and self.fln is not None) else None
        self.kv = []
        pf8 = (os.environ.get("QI21_PFX8", "0") == "1") or self.cfg.fa_pfx

        h = self.fln.ln_mod(x, s1, out_dtype=act_dt) if self.fln is not None else None
        for bi, b in enumerate(self.blocks):
            if h is None:
                h = ttnn.layer_norm(x, epsilon=EPS, weight=s1, compute_kernel_config=self.cc_norm)
            q, k, v = self.qkv_heads(b, h, cos, sin, qk_dtype=ttnn.bfloat8_b if pf8 else None)
            ttnn.deallocate(h)
            outs = []
            kvs = {}
            for a, lq, kend, mk in chunks:
                qa = ttnn.slice(q, [0, 0, a, 0], [1, HEADS, a + lq, HD])
                if mk is None:
                    L = kend; Lp = -(-L // 32) * 32
                    if self.cfg.fa_pfx:
                        from kernels.qi21_fa_bf8 import qi21_fa_bf8
                        qt, kt, mc = self._pick_fa_cfg(lq, L)
                        outs.append(qi21_fa_bf8(self.dev, qa, k, v, logical_nk_img=L, concat_out=False,
                                                out_dtype=qa.dtype, q_chunk_tiles=qt, k_chunk_tiles=kt,
                                                math_fidelity=self._pick_fa_fid(),
                                                exp_approx=self.cfg.fa_exp_approx, mcast_mode=mc))
                        ttnn.deallocate(qa)
                        continue
                    if ("u", L) not in kvs:
                        ka = ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, Lp, HD]); va = ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, Lp, HD])
                        if L != Lp:
                            ka = ttnn.reshape(ka, ttnn.Shape([1, HEADS, L, HD]), ttnn.Shape([1, HEADS, Lp, HD]))
                            va = ttnn.reshape(va, ttnn.Shape([1, HEADS, L, HD]), ttnn.Shape([1, HEADS, Lp, HD]))
                        kvs[("u", L)] = (ka, va)
                    ka, va = kvs[("u", L)]
                    outs.append(ttnn.transformer.scaled_dot_product_attention(qa, ka, va, is_causal=False, program_config=pcu, compute_kernel_config=cc))
                    ttnn.deallocate(qa)
                    continue
                ka = k if kend == Sd else ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, kend, HD])
                va = v if kend == Sd else ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, kend, HD])
                o_sd = ttnn.transformer.scaled_dot_product_attention(qa, ka, va, attn_mask=mk, is_causal=False, program_config=pc, compute_kernel_config=cc)
                if o_sd.get_dtype() != qa.dtype:
                    o_sd8 = ttnn.typecast(o_sd, qa.dtype); ttnn.deallocate(o_sd); o_sd = o_sd8
                outs.append(o_sd)
                ttnn.deallocate(qa)
                if kend != Sd: ttnn.deallocate(ka); ttnn.deallocate(va)
            for ka_, va_ in kvs.values(): ttnn.deallocate(ka_); ttnn.deallocate(va_)
            o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
            if len(outs) > 1:
                for t_ in outs: ttnn.deallocate(t_)
            ttnn.deallocate(q)
            kc = k if Pp == Sd else ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, Pp, HD])
            vc = v if Pp == Sd else ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, Pp, HD])
            if Pp != Sd: ttnn.deallocate(k); ttnn.deallocate(v)
            if self.cfg.kv8 and kc.get_dtype() != ttnn.bfloat8_b:
                k8, v8 = ttnn.typecast(kc, ttnn.bfloat8_b), ttnn.typecast(vc, ttnn.bfloat8_b); ttnn.deallocate(kc); ttnn.deallocate(vc); kc, vc = k8, v8
            self.kv.append((kc, vc))
            o = ttnn.transformer.concatenate_heads(o)
            y = self.mm(o, b["o"], out_dtype=res_dt); ttnn.deallocate(o)
            if self.fln is not None:
                h, x2 = self.fln.addcmul_ln_mod(x, y, g1, s2, out_dtype=act_dt)
                ttnn.deallocate(y); ttnn.deallocate(x); x = x2
            else:
                x = ttnn.addcmul(x, y, g1); ttnn.deallocate(y)
                h = ttnn.layer_norm(x, epsilon=EPS, weight=s2, compute_kernel_config=self.cc_norm)
            y = self.ffn(b, h, out_dtype=(res_dt if (self.fln is not None and bi < NB - 1) else None)); ttnn.deallocate(h)
            if self.fln is not None and bi < NB - 1:
                h, x2 = self.fln.addcmul_ln_mod(x, y, g2, s1, out_dtype=act_dt)
                ttnn.deallocate(y); ttnn.deallocate(x); x = x2
            else:
                x = ttnn.addcmul(x, y, g2); ttnn.deallocate(y); h = None
            if getattr(self, "ptap", None) is not None:
                self.ptap(len(self.kv) - 1, x)
        ttnn.deallocate(x)
        for _, _, _, mk in chunks:
            if mk is not None: ttnn.deallocate(mk)
        ttnn.synchronize_device(self.dev); self.prefix_compute_s = round(time.time() - t0 - self.mask_s, 2)
        ttnn.deallocate(cos); ttnn.deallocate(sin)

    # ---------------------------------------------------------------- image pass (one denoising step)
    def sp_n_local(self, N):
        if self.sp <= 1:
            return N
        return -(-((N + self.sp - 1) // self.sp) // 32) * 32

    def set_image(self, lh, lw, frame=None):
        self.lh, self.lw, self.N = lh, lw, lh * lw
        self.N_local = self.sp_n_local(self.N)
        self.N_sp_pad = self.sp * self.N_local
        fr = self.P if frame is None else frame
        hh = torch.arange(-(lh - lh // 2), lh // 2); ww = torch.arange(-(lw - lw // 2), lw // 2)
        pos = torch.stack([torch.full((lh, lw), fr), hh[:, None].expand(lh, lw), ww[None, :].expand(lh, lw)], -1).reshape(-1, 3)
        self.icos, self.isin = self.rope_dev(self.rope_angles(pos), self.N_sp_pad, shard=(self.sp > 1))

    def upload_lat(self, lat):
        """Upload [1, N, 64] or [N, 64] latents sharded along dim=2 when sp > 1 (tail-only zero padding)."""
        t = lat.reshape(1, 1, -1, 64).to(torch.bfloat16)
        N = t.shape[2]
        n_pad = self.sp * self.sp_n_local(N)
        if n_pad > N:
            z = torch.zeros(1, 1, n_pad, 64, dtype=torch.bfloat16)
            z[:, :, :N, :] = t
            t = z
        mm = self._shard2 if self.sp > 1 else None
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, mesh_mapper=mm)

    def build_kvbuf(self):
        """img21 edit: per block K/V buffers [N image rows | Pp prefix rows], logical length N + P; image rows filled per step."""
        N, P, Pp = self.N, self.P, self.Pp
        dt = self.kv[0][0].get_dtype()
        z = ttnn.from_torch(torch.zeros(1, HEADS, N, HD, dtype=torch.bfloat16), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev)
        self.kvb = []
        for kp, vp in self.kv:
            pair = []
            for t_ in (kp, vp):
                if P != Pp:
                    t_ = ttnn.reshape(t_, ttnn.Shape([1, HEADS, Pp, HD]), ttnn.Shape([1, HEADS, Pp, HD]))
                pair.append(ttnn.concat([z, t_], dim=2))
            ttnn.deallocate(kp); ttnn.deallocate(vp)   # free each block as it is moved, so the peak is one block
            self.kvb.append(pair)
        ttnn.deallocate(z)
        self.kv = []

    def kvb_view(self, t_):
        N, P, Pp = self.N, self.P, self.Pp
        return ttnn.reshape(t_, ttnn.Shape([1, HEADS, N + P, HD]), ttnn.Shape([1, HEADS, N + Pp, HD])) if P != Pp else t_

    def kv_cat(self, k, kp):
        N, P, Pp = self.N, self.P, self.Pp
        if P != Pp:
            kp = ttnn.reshape(kp, ttnn.Shape([1, HEADS, Pp, HD]), ttnn.Shape([1, HEADS, Pp, HD]))
        c = ttnn.concat([k, kp], dim=2)
        return ttnn.reshape(c, ttnn.Shape([1, HEADS, N + P, HD]), ttnn.Shape([1, HEADS, N + Pp, HD])) if P != Pp else c

    def _pick_fa_fid(self):
        env_fid = os.environ.get("QI21_FA_FID", "").strip()
        if env_fid:
            return env_fid
        if self.cfg.fa_fid != "auto":
            return self.cfg.fa_fid
        return "HiFi2" if (getattr(self, "is_turbo", False) or getattr(self, "P", 0) > 20000) else "LoFi"

    def _pick_fa_mcast(self, nq):
        if self.cfg.fa_mcast != "auto":
            return self.cfg.fa_mcast
        if self.cfg.fa_sparse > 0:
            return "col2"
        q_chunks = -(-((nq + 31) // 32) // 8)
        if q_chunks <= 6:
            return "col2"
        if q_chunks <= 16:
            return "col5"
        return "row11"

    def _pick_fa_cfg(self, nq, P):
        c = self.cfg
        if c.fa_sparse > 0:
            mc = "col2" if c.fa_mcast == "auto" else c.fa_mcast
            return (c.fa_qchunk or 8), (c.fa_kchunk or 32), mc
        qt = c.fa_qchunk
        kt = c.fa_kchunk
        mc = None if c.fa_mcast == "auto" else c.fa_mcast
        fid = self._pick_fa_fid()
        if fid == "LoFi" and qt == 0 and kt == 0 and mc is None:
            if nq >= 12000:
                return 8, 32, "row11"
            if nq >= 6000 and P <= 2000:
                return 4, 24, "col5"
            if nq == 4096 and P <= 2000:
                return 4, 24, "row11"
            if nq == 4096 and P <= 20000:
                return 8, 24, "col2"
            if nq == 2048 and P <= 2000:
                return 8, 24, "col5"
            if nq == 2048 and P <= 20000:
                return 8, 16, "col5"
        elif fid == "HiFi2" and qt == 0 and kt == 0 and mc is None:
            if nq >= 12000:
                return 8, 32, "row11"
            if nq >= 6000 and P <= 5000:
                return 4, 24, "col5"
            if nq == 4096 and P <= 5000:
                return 4, 24, "row11"
            if nq == 2048 and P <= 2000:
                return 4, 24, "col5"
            if nq == 2048 and P <= 8000:
                return 4, 16, "col2"
            if nq == 2048 and P <= 20000:
                return 4, 24, "col2"
            if nq == 2048:
                return 4, 32, "col2"
        return (qt or 8), (kt or 32), (mc or self._pick_fa_mcast(nq))

    def step(self, lat_dev, t, rows=None):
        """lat_dev: ttnn [1,1,N,64] bf16 latents. Returns the velocity prediction [1,1,N,64] (bf16, on device)."""
        c = self.cfg
        s1, g1, s2, g2, so = rows if rows is not None else self.modrows(t)
        x = ttnn.linear(lat_dev, self.img_in, compute_kernel_config=self.cc_hi)
        act_dt = ttnn.bfloat8_b if c.act8 else ttnn.bfloat16
        qk_dt = ttnn.bfloat8_b if (c.kv8 or c.fa_bf8) else None
        res_dt = ttnn.bfloat8_b if (c.res8 and c.fused_ln_k) else None
        if c.fa_bf8:
            use_sparse = c.fa_sparse > 0 and self.N >= 1024
            if use_sparse:
                from kernels.qi21_fa_bf8_sparse import qi21_fa_bf8_sparse as _fa_fn
            else:
                from kernels.qi21_fa_bf8 import qi21_fa_bf8 as _fa_fn
            fa_qt, fa_kt, fa_mc = self._pick_fa_cfg(int(lat_dev.shape[-2]), getattr(self, "P", 0))
            fa_fid = self._pick_fa_fid()
            fa_out_dt = ttnn.bfloat8_b if (c.act8 and not c.fuse_res) else ttnn.bfloat16
            do_pack_kv = (self.sp > 1) and c.pack_kv and c.fused_heads_k
        else:
            do_pack_kv = False

        h = self.fln.ln_mod(x, s1, out_dtype=act_dt) if c.fused_ln_k else None

        for i, b in enumerate(self.blocks):
            if not c.fused_ln_k:
                h = self.mod_ln(x, s1)
            qkv_res = self.qkv_heads(b, h, self.icos, self.isin, qk_dtype=qk_dt, pack_kv=do_pack_kv)
            ttnn.deallocate(h)
            if c.fa_bf8:
                kp, vp = self.kv[i]
                if do_pack_kv:
                    q, kv_local = qkv_res
                    kv_full = self.sp_ccl.all_gather_persistent(kv_local, dim=2)
                    ttnn.deallocate(kv_local)
                    fa_kw = dict(logical_nk_img=self.N, logical_nk_pfx=self.P, concat_out=c.fa_concat_out,
                                 out_dtype=fa_out_dt, q_chunk_tiles=fa_qt, k_chunk_tiles=fa_kt,
                                 math_fidelity=fa_fid, exp_approx=c.fa_exp_approx, mcast_mode=fa_mc,
                                 v_head_off=HEADS)
                    if use_sparse:
                        fa_kw["keep_ratio"] = float(c.fa_sparse)
                    o2 = _fa_fn(self.dev, q, kv_full, None, kp, vp, **fa_kw)
                    ttnn.deallocate(q)
                else:
                    q, k, v = qkv_res
                    if self.sp > 1:
                        k_full = self.sp_ccl.all_gather_persistent(k, dim=2)
                        v_full = self.sp_ccl.all_gather_persistent(v, dim=2)
                    else:
                        k_full, v_full = k, v
                    fa_kw = dict(logical_nk_img=self.N, logical_nk_pfx=self.P, concat_out=c.fa_concat_out,
                                 out_dtype=fa_out_dt, q_chunk_tiles=fa_qt, k_chunk_tiles=fa_kt,
                                 math_fidelity=fa_fid, exp_approx=c.fa_exp_approx, mcast_mode=fa_mc)
                    if use_sparse:
                        fa_kw["keep_ratio"] = float(c.fa_sparse)
                    o2 = _fa_fn(self.dev, q, k_full, v_full, kp, vp, **fa_kw)
                    ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
                if not c.fa_concat_out:
                    o_cat = ttnn.transformer.concatenate_heads(o2); ttnn.deallocate(o2); o2 = o_cat
            else:
                if c.kvbuf and getattr(self, "kvb", None):
                    KB, VB = self.kvb[i]
                    ttnn.fill_cache(KB, k, 0); ttnn.fill_cache(VB, v, 0)
                    ttnn.deallocate(k); ttnn.deallocate(v)
                    K, V = self.kvb_view(KB), self.kvb_view(VB)
                else:
                    kp, vp = self.kv[i]
                    K = self.kv_cat(k, kp); V = self.kv_cat(v, vp)
                    ttnn.deallocate(k); ttnn.deallocate(v)
                if c.att8 and not c.kv8:
                    q, K, V = (ttnn.typecast(t_, ttnn.bfloat8_b) for t_ in (q, K, V))
                o = ttnn.transformer.scaled_dot_product_attention(q, K, V, is_causal=False, program_config=self.pc_sdpa,
                                                                  compute_kernel_config=self.cc_sdpa)
                ttnn.deallocate(q)
                if not (c.kvbuf and getattr(self, "kvb", None)):
                    ttnn.deallocate(K); ttnn.deallocate(V)
                o2 = ttnn.transformer.concatenate_heads(o); ttnn.deallocate(o)
                if c.attout8:
                    o2 = ttnn.typecast(o2, ttnn.bfloat8_b)

            if c.fused_ln_k:
                y = self.mm(o2, b["o"], out_dtype=res_dt); ttnn.deallocate(o2)
                h, x2 = self.fln.addcmul_ln_mod(x, y, g1, s2, out_dtype=act_dt)
                ttnn.deallocate(y); ttnn.deallocate(x); x = x2
                self._ffn_res = None
                y = self.ffn(b, h, out_dtype=res_dt); ttnn.deallocate(h)
                s_next = s1 if i < NB - 1 else so
                dt_next = act_dt if i < NB - 1 else ttnn.bfloat16
                h, x2 = self.fln.addcmul_ln_mod(x, y, g2, s_next, out_dtype=dt_next)
                ttnn.deallocate(y); ttnn.deallocate(x); x = x2
                if getattr(self, "tap", None) is not None:
                    self.tap(i, x)
            else:
                x2 = self.mm_res(o2, b["o"], x, g1); ttnn.deallocate(o2); ttnn.deallocate(x); x = x2
                h = self.mod_ln(x, s2)
                self._ffn_res = (x, g2)
                x2 = self.ffn(b, h); ttnn.deallocate(h); ttnn.deallocate(x); x = x2
                if getattr(self, "tap", None) is not None:
                    self.tap(i, x)

        if not c.fused_ln_k:
            h = ttnn.layer_norm(x, epsilon=EPS, weight=so, compute_kernel_config=self.cc_norm)
        ttnn.deallocate(x)
        v = ttnn.linear(h, self.proj_out, compute_kernel_config=self.cc_hi)
        ttnn.deallocate(h)
        return v


class Sampler:
    """The 40-step Euler loop, optionally as one traced step (QI21 model + Euler update) replayed per timestep.
    Everything a replay reads is allocated before its capture: the latent buffer, the five modulation rows and the
    step size (copied in from per-timestep tables precomputed at set_schedule), the prefix K/V and the RoPE tables of
    the current prompt. The trace is re-captured when the prompt changes (new prefix buffers / length)."""

    def __init__(self, m: QI21, traced=True):
        self.m, self.dev, self.traced = m, m.dev, traced
        self.tid = None; self.sched = None; self.compiled = set()

    def set_schedule(self, timesteps, sigmas, N):
        m, dev = self.m, self.dev
        key = (tuple(round(float(t), 4) for t in timesteps), N)
        if self.sched == key:
            return
        self.release()
        self.rows = [m.modrows(float(t)) for t in timesteps]
        self.dts = [ttnn.from_torch(torch.full((1, 1, 1, 64), float(sigmas[i + 1] - sigmas[i]), dtype=torch.float32), dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, device=dev) for i in range(len(timesteps))]
        self.cur = [ttnn.clone(r) for r in self.rows[0]]
        self.dtcur = ttnn.clone(self.dts[0])
        n_pad = m.sp * m.sp_n_local(N)
        self.lat = ttnn.from_torch(torch.zeros(1, 1, n_pad, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=(m._shard2 if m.sp > 1 else None))
        self.sched = key

    def release(self):
        if self.tid is not None:
            ttnn.release_trace(self.dev, self.tid); self.tid = None

    def _body(self):
        m = self.m
        v = m.step(self.lat, None, rows=self.cur)
        lf = ttnn.typecast(self.lat, ttnn.float32); vf = ttnn.typecast(v, ttnn.float32); ttnn.deallocate(v)
        upd = ttnn.add(lf, ttnn.multiply(vf, self.dtcur)); ttnn.deallocate(lf); ttnn.deallocate(vf)
        new = ttnn.typecast(upd, ttnn.bfloat16); ttnn.deallocate(upd)
        ttnn.copy(new, self.lat); ttnn.deallocate(new)

    def _load(self, i):
        for d, s_ in zip(self.cur, self.rows[i]):
            ttnn.copy(s_, d)
        ttnn.copy(self.dts[i], self.dtcur)

    def run(self, noise, emb, lh, lw, step_cb=None, joint=None):
        """noise: torch [1, N, 64] bf16; emb: torch [1, P, 4096]. Returns final latents (torch [1, N, 64] bf16) and timings."""
        m, dev = self.m, self.dev
        self.release()
        if getattr(m, "kv", None):
            for k_, v_ in m.kv: ttnn.deallocate(k_); ttnn.deallocate(v_)
            m.kv = []
        for pr in getattr(m, "kvb", None) or []:
            for t_ in pr: ttnn.deallocate(t_)
        m.kvb = None
        for a in ("icos", "isin"):
            if getattr(m, a, None) is not None: ttnn.deallocate(getattr(m, a))
        t0 = time.time()
        if joint is not None:   # loa-qi21: text + condition images (refs_tt.joint_layout + host projections)
            m.prefix_joint(joint["xj"], joint["pos3"], joint["limit"]); m.set_image(lh, lw, frame=joint["frame"])
        else:
            m.prefix(emb); m.set_image(lh, lw)
        if m.cfg.kvbuf:
            m.build_kvbuf()
        tmp = m.upload_lat(noise)
        ttnn.copy(tmp, self.lat); ttnn.deallocate(tmp)
        ttnn.synchronize_device(dev); tpre = time.time() - t0
        n = len(self.rows); st = []
        t1 = time.time()
        if self.traced:
            key = (m.P, m.N)
            if key not in self.compiled:   # programs of this prompt length compile in an eager step on a scratch copy
                keep = ttnn.clone(self.lat); self._load(0); self._body(); ttnn.copy(keep, self.lat); ttnn.deallocate(keep)
                ttnn.synchronize_device(dev); self.compiled.add(key)
            self._load(0)
            self.tid = ttnn.begin_trace_capture(dev, cq_id=0); self._body(); ttnn.end_trace_capture(dev, self.tid, cq_id=0)
            ttnn.synchronize_device(dev)
            tcap = time.time() - t1; t1 = time.time()
            for i in range(n):
                self._load(i)
                ttnn.execute_trace(dev, self.tid, cq_id=0, blocking=False)
                if step_cb: step_cb(i)
        else:
            tcap = 0.0
            for i in range(n):
                self._load(i); self._body()
                if step_cb: step_cb(i)
        ttnn.synchronize_device(dev); tden = time.time() - t1
        out = to_t_sharded(self.lat, m.N, dim=2)[0, 0].reshape(1, -1, 64).to(torch.bfloat16)
        return out, dict(prefix_s=round(tpre, 3), capture_s=round(tcap, 3), denoise_s=round(tden, 4), s_per_step=round(tden / n, 4), steps=n)
