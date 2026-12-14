"""Fast DFlash2 5-layer drafter + on-card ink_lmh top-16 (opt-in, standalone Card-2 building block).

Optimizations vs Dec 6 dft_fast.py (3.39 ms block + 4.45 ms head+topk = 7.84 ms):
  1. Custom 64-core fused df2_gconv kernel (kernels/df2_gconv_{reader,writer,compute}.cpp):
     replaces 20 x 11 = 220 grouped_conv ops (incl. 40 expand matmuls + 10 residual adds) with 20 x ~4 us.
  2. Fused QKV ([2048, 2560]), fused gate+SiLU (or DramLin DRAM-width-sharded bf8 matmuls at M=8!).
  3. All block intermediates kept in L1_MEMORY_CONFIG + ttnn.rms_norm (1 op instead of 6).
  4. On-card ink_lmh (LMH_TOPK=16, LMH_ROW0=1, LMH_NOOUT): replaces 4.45 ms head+topk with ~1.1 ms (bf4) / ~1.5 ms (bf8).
  5. Separate incremental ctx_append (only new accepted tokens, ~0.2 ms) vs steady block_fwd + lmh_topk16 in ONE trace!
"""
import os
import struct
import sys
import numpy as np
import torch
import ttnn

_FAST_RMSN_VAL = os.environ.get("Q4_DF2_FAST_RMSN", "0")
_FAST_RMSN = _FAST_RMSN_VAL not in ("0", "")
_FAST_RMSN_64 = _FAST_RMSN_VAL == "64"
_FAST_RMSN_32C = _FAST_RMSN_VAL == "32c"
_RMSN_SH_MC = {}
_RMSN_PCFG = {}
_RMSN_32C = {}

def _fast_rmsn(x, weight=None, epsilon=1e-5, memory_config=None):
    """Multi-core WIDTH_SHARDED ttnn.rms_norm for [..., M<=32, 2048] (Q4_DF2_FAST_RMSN=1 [32c] or 64 [64c], default 0)."""
    if not _FAST_RMSN or int(x.shape[-1]) != 2048 or int(x.shape[-2]) > 32:
        kw = {"epsilon": epsilon}
        if weight is not None:
            kw["weight"] = weight
        if memory_config is not None:
            kw["memory_config"] = memory_config
        return ttnn.rms_norm(x, **kw)
    dev = x.device()
    key = id(dev)
    if _FAST_RMSN_32C and weight is not None:
        if key not in _RMSN_32C:
            from mega_fast_rmsn32 import FastRMSNorm32
            _RMSN_32C[key] = FastRMSNorm32(dev)
            print("[LEVER DF2_FAST_RMSN=32c active] 1-op 32-core (4x8) interleaved RMSNorm (7.4 us)", flush=True)
        out = _RMSN_32C[key](x, weight, eps=epsilon)
        if memory_config is not None and memory_config != ttnn.L1_MEMORY_CONFIG:
            out = ttnn.to_memory_config(out, memory_config)
        return out
    if key not in _RMSN_SH_MC:
        if _FAST_RMSN_64:
            # 64 cores (8x8): 2048 / 64 = 32 cols/core (block_w=1 tile/core, block_h=1)
            gx, gy, sw, bw = 8, 8, 32, 1
        else:
            # 32 cores (8x4): 2048 / 32 = 64 cols/core (block_w=2 tiles/core, block_h=1)
            gx, gy, sw, bw = 8, 4, 64, 2
        cg = ttnn.CoreGrid(x=gx, y=gy)
        _RMSN_SH_MC[key] = ttnn.create_sharded_memory_config(
            shape=(32, sw),
            core_grid=cg,
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        _RMSN_PCFG[key] = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            subblock_w=1,
            block_h=1,
            block_w=bw,
            inplace=False,
        )
    xs = ttnn.to_memory_config(x, _RMSN_SH_MC[key])
    kw = {"epsilon": epsilon, "program_config": _RMSN_PCFG[key], "memory_config": _RMSN_SH_MC[key]}
    if weight is not None:
        kw["weight"] = weight
    ys = ttnn.rms_norm(xs, **kw)
    out_mc = memory_config if memory_config is not None else ttnn.L1_MEMORY_CONFIG
    return ttnn.to_memory_config(ys, out_mc)

from safetensors.torch import load_file

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")

H = 2048
FF = 6144
NL = 5
NH = 16
NKV = 2
HD = 128
TAPS = 2
GROUPS = 128
GS = H // GROUPS
BLOCK = 8
EPS = 1e-6
SCALE = HD ** -0.5
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def pack_gconv_base(base_2x2xH, dev):
    """Pack base_kernel [2, 2, H] -> (side0_dev, side1_dev), each [64, 64] bf16 RM L1 (8 KB).
    Row c holds [tap0 cols 32c..32c+31, tap1 cols 32c..32c+31] (128 B, 64B aligned)."""
    out = []
    for side in range(2):
        b0 = base_2x2xH[side, 0].to(torch.bfloat16).reshape(64, 32)
        b1 = base_2x2xH[side, 1].to(torch.bfloat16).reshape(64, 32)
        pk = torch.cat([b0, b1], dim=1).contiguous()  # [64, 64] = 64 rows x 128 B
        out.append(ttnn.from_torch(pk, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=dev, memory_config=DRAM, mesh_mapper=ttnn.ReplicateTensorToMesh(dev)))
    return out[0], out[1]


class GConvFused:
    """64-core fused DFlash2 grouped_conv (+ optional residual add on side=1)."""

    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
        self.crs = ttnn.num_cores_to_corerangeset(64, g, True)
        _dft_lofi = os.environ.get("Q4_DF2_DFT_FID", "").lower() == "lofi"
        self.cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi if _dft_lofi else ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=not _dft_lofi, math_approx_mode=False,
        )

    def __call__(self, x, proj, base_pk, side, res=None, sum_nd=1):
        """x [1,sum_nd,8,2048] L1, proj [1,1,8,512] L1, base_pk [64,64] RM L1, side in (0,1), optional res [1,1,8,2048] L1."""
        has_res = 1 if res is not None else 0
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             self.dev, L1)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, pa, ba, oa = x.buffer_address(), proj.buffer_address(), base_pk.buffer_address(), out.buffer_address()
        ra = res.buffer_address() if has_res else 0
        for c_idx, c in enumerate(self.cores):
            rr[c.x][c.y] = [c_idx, xa, pa, ba, ra] if has_res else [c_idx, xa, pa, ba]
            rw[c.x][c.y] = [c_idx, oa]
            rc[c.x][c.y] = []
        rct = [side, has_res, BLOCK, sum_nd] + acc(x, proj, base_pk, res if has_res else x)
        wct = acc(out)
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, config=cfg)
        kernels = [
            kd("df2_gconv_reader.cpp", rct, rr, ttnn.ReaderConfigDescriptor()),
            kd("df2_gconv_writer.cpp", wct, rw, ttnn.WriterConfigDescriptor()),
            kd("df2_gconv_compute.cpp", [has_res, sum_nd], rc, self.cc),
        ]
        cb = lambda idx, nt=1, ps=2048: ttnn.CBDescriptor(  # noqa: E731
            total_size=nt * ps, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=ps)])
        cbs = [cb(0, sum_nd), cb(1, sum_nd), cb(2), cb(3), cb(4), cb(5), cb(7, 1, 1024), cb(16)]
        if has_res:
            cbs.append(cb(6))
        io = [x, proj, base_pk] + ([res] if has_res else []) + [out]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


class DraftDramLin:
    """DRAM-width-sharded linear for M <= 32 (works for BLOCK=8 because per_core_M=1 tile = 32 rows!)."""

    def __init__(self, dev, w_kn_torch, ckc, wdtype=ttnn.bfloat8_b, act=None, nc=8):
        K, N = w_kn_torch.shape
        DC = 8
        assert N % (32 * DC) == 0 and K % (32 * nc) == 0, (K, N, nc)
        self.K, self.N, self.ckc, self.nc = K, N, ckc, nc
        dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DC - 1, 0))})
        wmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                ttnn.ShardSpec(dgrid, (K, N // DC), ttnn.ShardOrientation.ROW_MAJOR))
        self.w = ttnn.from_torch(w_kn_torch.contiguous(), dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=wmc, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        cg = ttnn.CoreGrid(x=nc, y=1)
        self.amc = ttnn.create_sharded_memory_config(shape=(32, K // nc), core_grid=cg,
                                                     strategy=ttnn.ShardStrategy.WIDTH,
                                                     orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                     use_height_and_width_as_shard_shape=True)
        ibw = K // (32 * nc)
        while ibw > 16 or (K // (32 * nc)) % ibw:
            ibw -= 1
        pcn = N // (32 * nc)
        fa = None if act is None else ttnn.UnaryWithParam(act)
        self.pcfg = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw, per_core_M=1, per_core_N=pcn, fused_activation=fa)
        crs_o = ttnn.num_cores_to_corerangeset(nc, dev.compute_with_storage_grid_size(), True)
        self.omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                     ttnn.ShardSpec(crs_o, (32, 32 * pcn), ttnn.ShardOrientation.ROW_MAJOR))

    def __call__(self, x):
        xs = ttnn.to_memory_config(x, self.amc)
        y = ttnn.linear(xs, self.w, program_config=self.pcfg, memory_config=self.omc, compute_kernel_config=self.ckc)
        return ttnn.to_memory_config(y, L1)


def _cfg1d(dev, n, k, bw=4, act=None):
    grid = dev.compute_with_storage_grid_size()
    nt, kt = n // 32, k // 32
    while kt % bw:
        bw -= 1
    best = 1
    for c in range(1, min(grid.x * grid.y, nt) + 1):
        if nt % c == 0:
            for cx in range(min(c, grid.x), 0, -1):
                if c % cx == 0 and c // cx <= grid.y:
                    best = c
                    break
    cx = next(x for x in range(min(best, grid.x), 0, -1) if best % x == 0 and best // x <= grid.y)
    cy = best // cx
    pcn = nt // best
    fa = None if act is None else ttnn.UnaryWithParam(act)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=min(pcn, 4) if pcn % min(pcn, 4) == 0 else 1, out_block_h=1, out_block_w=pcn,
        per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=fa, mcast_in0=True)


class DraftLin1D:
    """1D mcast L1 matmul for M <= 32."""

    def __init__(self, dev, w_kn_torch, ckc, wdtype=ttnn.bfloat8_b, act=None, bw=4, mapper=None):
        K, N = w_kn_torch.shape[-2], w_kn_torch.shape[-1]
        mm = mapper if mapper is not None else ttnn.ReplicateTensorToMesh(dev)
        self.w = ttnn.from_torch(w_kn_torch.contiguous(), dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=DRAM, mesh_mapper=mm)
        self.ckc = ckc
        self.pcfg = _cfg1d(dev, N, K, bw=bw, act=act)

    def __call__(self, x):
        return ttnn.matmul(x, self.w, program_config=self.pcfg, compute_kernel_config=self.ckc,
                           dtype=ttnn.bfloat16, memory_config=L1)


class FastDFlash2:
    """Fast 5-layer DFlash2 drafter on 1 Blackhole card (bf8 weights, fused gconv, fused QKV, L1 intermediates)."""

    def __init__(self, dev, ckpt_path="/models/df2/model.safetensors",
                 wdtype="bf8", lin_mode="1d", use_gconv=True, use_sdpa=False, hifi=2, mc=None):
        self.dev = dev
        self.mc = mc
        self.nd = dev.get_num_devices()
        self.tp4 = (os.environ.get("Q4_DF2_DRAFT_TP4", "0") == "1") and (self.nd == 4) and (mc is not None)
        self.nh_loc = NH // 4 if self.tp4 else NH
        self.nkv_loc = 1 if self.tp4 else NKV
        self.sd = load_file(ckpt_path)
        _dft_bf4 = os.environ.get("Q4_DF2_DRAFTER_BF4", "0") == "1"
        self.wd = ttnn.bfloat4_b if _dft_bf4 else {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[wdtype]
        self.lin_mode = lin_mode
        self.use_gconv = use_gconv
        self.fused_attn = os.environ.get("Q4_DF2_FUSED_ATTN", "0") == "1"
        self.use_sdpa = use_sdpa or self.fused_attn or (os.environ.get("Q4_DF2_SDPA", "0") == "1")
        _sdpa_kc = int(os.environ.get("Q4_DF2_SDPA_KC", "128"))
        self.sdpa_mc = L1 if os.environ.get("Q4_DF2_SDPA_L1", "0") == "1" else DRAM
        self._sdpa_pcfg = (
            ttnn.SDPAProgramConfig(compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
                                   q_chunk_size=32, k_chunk_size=_sdpa_kc)
            if self.use_sdpa else None
        )
        _dft_fid_env = os.environ.get("Q4_DF2_DFT_FID", "").lower()
        if _dft_fid_env == "lofi":
            fid = ttnn.MathFidelity.LoFi
            _fp32_acc = False
        else:
            fid = ttnn.MathFidelity.HiFi2 if hifi == 2 else ttnn.MathFidelity.HiFi4
            _fp32_acc = True
        if _dft_bf4: fid = ttnn.MathFidelity.LoFi
        self.ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False,
                                                    fp32_dest_acc_en=_fp32_acc, packer_l1_acc=True)
        if _dft_fid_env == "lofi" or self.sdpa_mc == L1 or _sdpa_kc != 128:
            print(f"[LEVER DF2_DFT_FAST active] fid={fid} fp32={int(_fp32_acc)} sdpa_mc={'L1' if self.sdpa_mc == L1 else 'DRAM'} kc={_sdpa_kc}", flush=True)
        self.gconv = GConvFused(dev) if use_gconv else None

        def mk_lin(w_nk, act=None, bw=4, nc=8):
            w_kn = w_nk.float().T.contiguous()
            if lin_mode == "dram":
                return DraftDramLin(dev, w_kn, self.ckc, wdtype=self.wd, act=act, nc=nc)
            return DraftLin1D(dev, w_kn, self.ckc, wdtype=self.wd, act=act, bw=bw)

        rep = ttnn.ReplicateTensorToMesh(dev)
        sh0 = ttnn.ShardTensorToMesh(dev, dim=0) if self.tp4 else None
        def mk_lin_sh(parts_kn, act=None, bw=4):
            w_sh = torch.stack([x.float().contiguous() for x in parts_kn], dim=0)
            return DraftLin1D(dev, w_sh, self.ckc, wdtype=self.wd, act=act, bw=bw, mapper=sh0)
        def up_norm(w):
            return ttnn.from_torch(w.float().reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)

        self.fc = ttnn.from_torch(self.sd["fc.weight"].float().T.contiguous(), dtype=self.wd,
                                  layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
        self.hn = up_norm(self.sd["hidden_norm.weight"])
        self.fn = up_norm(self.sd["norm.weight"])

        self.layers = []
        for i in range(NL):
            p = f"layers.{i}."
            q_w = self.sd[p + "self_attn.q_proj.weight"]
            k_w = self.sd[p + "self_attn.k_proj.weight"]
            v_w = self.sd[p + "self_attn.v_proj.weight"]
            o_w = self.sd[p + "self_attn.o_proj.weight"]
            g_w = self.sd[p + "mlp.gate_proj.weight"]
            u_w = self.sd[p + "mlp.up_proj.weight"]
            d_w = self.sd[p + "mlp.down_proj.weight"]
            ab0, ab1 = pack_gconv_base(self.sd[p + "attention_conv.base_kernel"], dev)
            mb0, mb1 = pack_gconv_base(self.sd[p + "mlp_conv.base_kernel"], dev)
            if self.tp4:
                qh, kh, vh = self.nh_loc * HD, self.nkv_loc * HD, self.nkv_loc * HD
                ff_loc = FF // 4
                qkv_parts = [
                    torch.cat([q_w[c * qh:(c + 1) * qh],
                               k_w[(c // 2) * kh:((c // 2) + 1) * kh],
                               v_w[(c // 2) * vh:((c // 2) + 1) * vh]], dim=0).T
                    for c in range(4)
                ]
                kv_parts = torch.stack([
                    torch.cat([k_w[(c // 2) * kh:((c // 2) + 1) * kh],
                               v_w[(c // 2) * vh:((c // 2) + 1) * vh]], dim=0).float().T.contiguous()
                    for c in range(4)
                ], dim=0)
                qkv_lin = mk_lin_sh(qkv_parts, bw=8)
                kv_ctx_t = ttnn.from_torch(kv_parts, dtype=self.wd, layout=ttnn.TILE_LAYOUT,
                                          device=dev, memory_config=DRAM, mesh_mapper=sh0)
                o_lin = mk_lin_sh([o_w[:, c * qh:(c + 1) * qh].T for c in range(4)], bw=8)
                gate_lin = mk_lin_sh([g_w[c * ff_loc:(c + 1) * ff_loc].T for c in range(4)], act=ttnn.UnaryOpType.SILU, bw=8)
                up_lin = mk_lin_sh([u_w[c * ff_loc:(c + 1) * ff_loc].T for c in range(4)], bw=8)
                down_lin = mk_lin_sh([d_w[:, c * ff_loc:(c + 1) * ff_loc].T for c in range(4)], bw=16)
            else:
                qkv_w = torch.cat([q_w, k_w, v_w], dim=0)  # [2560, 2048]
                kv_w = torch.cat([k_w, v_w], dim=0)        # [512, 2048]
                qkv_lin = mk_lin(qkv_w, bw=8, nc=8)
                kv_ctx_t = ttnn.from_torch(kv_w.float().T.contiguous(), dtype=self.wd,
                                          layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
                o_lin = mk_lin(o_w, bw=8, nc=8)
                gate_lin = mk_lin(g_w, act=ttnn.UnaryOpType.SILU, bw=8, nc=8)
                up_lin = mk_lin(u_w, bw=8, nc=8)
                down_lin = mk_lin(d_w, bw=16, nc=8)
            self.layers.append(dict(
                in_norm=up_norm(self.sd[p + "input_layernorm.weight"]),
                post_norm=up_norm(self.sd[p + "post_attention_layernorm.weight"]),
                akp=mk_lin(self.sd[p + "attention_conv.kernel_projection.weight"], bw=(int(os.environ.get("Q4_DF2_KP_BW", "4")) if os.environ.get("Q4_DF2_DFT_OPT", "0") == "1" else 16), nc=8),
                ab0=ab0, ab1=ab1,
                qkv=qkv_lin,
                kv_ctx=kv_ctx_t,
                qn=up_norm(self.sd[p + "self_attn.q_norm.weight"]),
                kn=up_norm(self.sd[p + "self_attn.k_norm.weight"]),
                o=o_lin,
                mkp=mk_lin(self.sd[p + "mlp_conv.kernel_projection.weight"], bw=(int(os.environ.get("Q4_DF2_KP_BW", "4")) if os.environ.get("Q4_DF2_DFT_OPT", "0") == "1" else 16), nc=8),
                mb0=mb0, mb1=mb1,
                gate=gate_lin,
                up=up_lin,
                down=down_lin,
            ))
        if self.fused_attn:
            ks_w, vs_w, kns = [], [], []
            for i in range(NL):
                p = f"layers.{i}.self_attn."
                ks_w.append(self.sd[p + "k_proj.weight"].float().T)
                vs_w.append(self.sd[p + "v_proj.weight"].float().T)
                kns.append(self.sd[p + "k_norm.weight"].float().reshape(1, 1, 1, HD))
            self._fc_lin = DraftLin1D(dev, self.sd["fc.weight"].float().T.contiguous(), self.ckc, wdtype=self.wd, bw=8)
            if self.tp4:
                kh = self.nkv_loc * HD
                kv_all_sh = torch.stack([
                    torch.cat([w[:, (c // 2) * kh:((c // 2) + 1) * kh] for w in ks_w] +
                              [w[:, (c // 2) * kh:((c // 2) + 1) * kh] for w in vs_w], dim=1).contiguous()
                    for c in range(4)
                ], dim=0)
                self._kv_all_lin = DraftLin1D(dev, kv_all_sh, self.ckc, wdtype=self.wd, bw=8, mapper=sh0)
            else:
                self._kv_all_lin = DraftLin1D(dev, torch.cat(ks_w + vs_w, dim=1).contiguous(), self.ckc, wdtype=self.wd, bw=8)
            self._kn_all_d = ttnn.from_torch(torch.cat(kns, dim=0).contiguous(), dtype=ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
            g_ = dev.compute_with_storage_grid_size()
            self._nfa_qkv = self.nh_loc + 2 * self.nkv_loc
            self._ncomp_qkv = self.nh_loc + self.nkv_loc
            self._nfa_app = 2 * NL * self.nkv_loc
            self._ncomp_app = NL * self.nkv_loc
            def _mk_fa(nc):
                cs = [ttnn.CoreCoord(i % g_.x, i // g_.x) for i in range(nc)]
                crs = ttnn.num_cores_to_corerangeset(nc, g_, True)
                rr = ttnn.RuntimeArgs()
                for i, c_ in enumerate(cs):
                    rr[c_.x][c_.y] = [i]
                cb_ = lambda idx, n, fmt, pg: ttnn.CBDescriptor(
                    total_size=pg * n, core_ranges=crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
                )
                bcbs = [
                    cb_(0, 4, ttnn.bfloat16, 2048), cb_(1, 4, ttnn.bfloat16, 2048), cb_(2, 4, ttnn.bfloat16, 2048),
                    cb_(3, 4, ttnn.bfloat16, 2048), cb_(4, 1, ttnn.bfloat16, 2048), cb_(5, 4, ttnn.bfloat16, 2048),
                    cb_(12, 4, ttnn.float32, 4096), cb_(13, 1, ttnn.float32, 4096), cb_(14, 4, ttnn.float32, 4096),
                    cb_(15, 4, ttnn.float32, 4096), cb_(16, 4, ttnn.bfloat16, 2048), cb_(17, 4, ttnn.float32, 4096),
                    cb_(18, 4, ttnn.float32, 4096),
                ]
                return cs, crs, rr, cb_, bcbs
            self._fa_cores_qkv, self._fa_crs_qkv, self._fa_rr_qkv, _, self._fa_cbs_qkv = _mk_fa(self._nfa_qkv)
            self._fa_cores_app, self._fa_crs_app, self._fa_rr_app, cb_app_, bcbs_app = _mk_fa(self._nfa_app)
            self._fa_cbs_app = bcbs_app[:6] + [cb_app_(6, 8, ttnn.bfloat16, 2048), cb_app_(7, 1, ttnn.uint32, 64)] + bcbs_app[6:]
            self._eps_bits = struct.unpack("<I", struct.pack("<f", EPS))[0]
            print(f"[LEVER DF2_FUSED_ATTN active] {self._nfa_qkv}-core qkv_rope_kvtail + {self._nfa_app}-core 5L append_fused (tp4={int(self.tp4)})", flush=True)

    def _rope(self, x, cos, sin):
        seq = int(x.shape[2])
        y = ttnn.experimental.rotary_embedding(x, cos, sin, memory_config=L1)
        if int(y.shape[2]) != seq:
            y = ttnn.slice(y, [0, 0, 0, 0], [1, int(x.shape[1]), seq, HD], memory_config=L1)
        return y

    def _softmax_l1(self, scores, mask):
        x = ttnn.add(ttnn.multiply(scores, SCALE, memory_config=L1), mask, memory_config=L1)
        return ttnn.softmax(x, dim=-1, memory_config=L1, compute_kernel_config=self.ckc)

    def build_ctx_kv(self, taps_dev, cos_ctx, sin_ctx):
        """Build context KV cache [1, NKV, TPAD, HD] per layer from taps [1,1,TPAD,5*H]."""
        T = int(taps_dev.shape[2])
        ctx = _fast_rmsn(ttnn.matmul(taps_dev, self.fc, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16),
                            epsilon=EPS, weight=self.hn)
        kv = []
        for lay in self.layers:
            kv_p = ttnn.matmul(ctx, lay["kv_ctx"], compute_kernel_config=self.ckc, dtype=ttnn.bfloat16)
            if self.nkv_loc == 1:
                k = ttnn.slice(kv_p, [0, 0, 0, 0], [1, 1, T, HD])
                v = ttnn.slice(kv_p, [0, 0, 0, HD], [1, 1, T, 2 * HD])
            else:
                k0 = ttnn.slice(kv_p, [0, 0, 0, 0], [1, 1, T, HD])
                k1 = ttnn.slice(kv_p, [0, 0, 0, HD], [1, 1, T, 2 * HD])
                v0 = ttnn.slice(kv_p, [0, 0, 0, 2 * HD], [1, 1, T, 3 * HD])
                v1 = ttnn.slice(kv_p, [0, 0, 0, 3 * HD], [1, 1, T, 4 * HD])
                k = ttnn.concat([k0, k1], dim=1)
                v = ttnn.concat([v0, v1], dim=1)
            k = _fast_rmsn(k, epsilon=EPS, weight=lay["kn"])
            k = self._rope(k, cos_ctx, sin_ctx)
            kv.append((ttnn.to_memory_config(k, DRAM), ttnn.to_memory_config(v, DRAM)))
        return kv

    def block_fwd(self, emb_l1, kv_ctx, TPAD, cos_b, sin_b, mask_l1, dbg=False):
        """5-layer DFlash2 block forward on emb_l1 [1,1,8,2048] -> hidden [1,1,8,2048] L1.
        100% tile-native (ZERO reshape_tiled on BLOCK=8): uses nlp_create_qkv_heads + nlp_concat_heads + GQA broadcast."""
        TA = TPAD + BLOCK
        residual = emb_l1
        def _ck(tag):
            if dbg:
                ttnn.synchronize_device(self.dev)
                print(f"[df2-bf] {tag}", flush=True)
        for i, lay in enumerate(self.layers):
            d0 = dbg and i == 0
            k_ctx, v_ctx = kv_ctx[i]
            h = _fast_rmsn(residual, epsilon=EPS, weight=lay["in_norm"], memory_config=L1)
            if d0: _ck("L0 in_norm")
            proj = lay["akp"](h)
            if d0: _ck("L0 akp")
            h_attn = self.gconv(h, proj, lay["ab0"], side=0)
            if d0: _ck("L0 gconv0")
            qkv = lay["qkv"](h_attn)
            del h_attn, h
            if d0: _ck("L0 qkv")

            if self.fused_attn:
                nt_h = (int(k_ctx.shape[2]) + 31) // 32
                q_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.nh_loc, BLOCK, HD]), ttnn.bfloat16,
                                                      ttnn.TILE_LAYOUT, self.dev, DRAM)
                io20 = [qkv, cos_b, sin_b, lay["qn"], lay["kn"], q_dr, k_ctx, v_ctx]
                acc_ = [v for t in io20 for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
                cr20 = [t.buffer_address() for t in io20]
                pd20 = ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_kvtail_dm.cpp",
                                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                              core_ranges=self._fa_crs_qkv, compile_time_args=[0, nt_h, self.nh_loc, self.nkv_loc] + acc_,
                                              runtime_args=self._fa_rr_qkv, common_runtime_args=cr20,
                                              config=ttnn.ReaderConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_kvtail_dm.cpp",
                                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                              core_ranges=self._fa_crs_qkv, compile_time_args=[1, nt_h, self.nh_loc, self.nkv_loc] + acc_,
                                              runtime_args=self._fa_rr_qkv, common_runtime_args=cr20,
                                              config=ttnn.WriterConfigDescriptor()),
                        ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_kvtail_compute.cpp",
                                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                              core_ranges=self._fa_crs_qkv, compile_time_args=[self._eps_bits, self._ncomp_qkv],
                                              runtime_args=self._fa_rr_qkv,
                                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                                  fp32_dest_acc_en=True, math_approx_mode=False)),
                    ],
                    semaphores=[], cbs=self._fa_cbs_qkv,
                )
                ttnn.generic_op(io20, pd20)
                del qkv
                if d0: _ck("L0 qkv_rope_kvtail")
                oc_dr = ttnn.transformer.scaled_dot_product_attention(
                    q_dr, k_ctx, v_ctx, attn_mask=mask_l1, is_causal=False, scale=SCALE,
                    program_config=self._sdpa_pcfg, compute_kernel_config=self.ckc, memory_config=self.sdpa_mc
                )
                del q_dr
                oc = oc_dr if self.sdpa_mc == L1 else ttnn.to_memory_config(oc_dr, L1)
                if oc is not oc_dr:
                    del oc_dr
                if d0: _ck("L0 sdpa")
            else:
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qkv, num_heads=self.nh_loc, num_kv_heads=self.nkv_loc, transpose_k_heads=False, memory_config=L1
                )
                del qkv
                if d0: _ck("L0 qkv_heads")

                q = _fast_rmsn(q, epsilon=EPS, weight=lay["qn"], memory_config=L1)
                q = self._rope(q, cos_b, sin_b)
                if d0: _ck("L0 q_rope")

                k = _fast_rmsn(k, epsilon=EPS, weight=lay["kn"], memory_config=L1)
                k = self._rope(k, cos_b, sin_b)
                if d0: _ck("L0 k_rope")

                if self.use_sdpa:
                    k_all = ttnn.concat([k_ctx, ttnn.to_memory_config(k, DRAM)], dim=2, memory_config=DRAM)
                    v_all = ttnn.concat([v_ctx, ttnn.to_memory_config(v, DRAM)], dim=2, memory_config=DRAM)
                    q_dr = ttnn.to_memory_config(q, DRAM)
                    del q, k, v
                    if d0: _ck("L0 kv_concat_dram")
                    oc_dr = ttnn.transformer.scaled_dot_product_attention(
                        q_dr, k_all, v_all, attn_mask=mask_l1, is_causal=False, scale=SCALE,
                        program_config=self._sdpa_pcfg, compute_kernel_config=self.ckc, memory_config=DRAM
                    )
                    del q_dr, k_all, v_all
                    oc = ttnn.to_memory_config(oc_dr, L1)
                    del oc_dr
                    if d0: _ck("L0 sdpa")
                else:
                    k_all = ttnn.concat([k_ctx, k], dim=2, memory_config=L1)
                    v_all = ttnn.concat([v_ctx, v], dim=2, memory_config=L1)
                    del k, v
                    if d0: _ck("L0 kv_concat")

                    # GQA (NH=16, NKV=2 -> 2 groups of 8 heads) with ZERO reshape_tiled!
                    q_g0 = ttnn.slice(q, [0, 0, 0, 0], [1, NH // 2, BLOCK, HD], memory_config=L1)
                    q_g1 = ttnn.slice(q, [0, NH // 2, 0, 0], [1, NH, BLOCK, HD], memory_config=L1)
                    del q
                    k_g0 = ttnn.slice(k_all, [0, 0, 0, 0], [1, 1, TA, HD], memory_config=L1)
                    k_g1 = ttnn.slice(k_all, [0, 1, 0, 0], [1, 2, TA, HD], memory_config=L1)
                    del k_all
                    v_g0 = ttnn.slice(v_all, [0, 0, 0, 0], [1, 1, TA, HD], memory_config=L1)
                    v_g1 = ttnn.slice(v_all, [0, 1, 0, 0], [1, 2, TA, HD], memory_config=L1)
                    del v_all

                    s0 = ttnn.matmul(q_g0, k_g0, transpose_b=True, compute_kernel_config=self.ckc, memory_config=L1)
                    s1 = ttnn.matmul(q_g1, k_g1, transpose_b=True, compute_kernel_config=self.ckc, memory_config=L1)
                    del q_g0, q_g1, k_g0, k_g1
                    if d0: _ck("L0 scores")
                    p0 = self._softmax_l1(s0, mask_l1)
                    p1 = self._softmax_l1(s1, mask_l1)
                    del s0, s1
                    if d0: _ck("L0 softmax")
                    o0 = ttnn.matmul(p0, v_g0, compute_kernel_config=self.ckc, memory_config=L1)
                    o1 = ttnn.matmul(p1, v_g1, compute_kernel_config=self.ckc, memory_config=L1)
                    del p0, p1, v_g0, v_g1
                    oc = ttnn.concat([o0, o1], dim=1, memory_config=L1)
                    del o0, o1
            attn = lay["o"](ttnn.experimental.nlp_concat_heads(oc, memory_config=L1))
            del oc
            if self.tp4:
                attn_ag = self.mc.all_gather_l1(attn)
                del attn
                residual = self.gconv(attn_ag, proj, lay["ab1"], side=1, res=residual, sum_nd=4)
                del attn_ag, proj
            else:
                residual = self.gconv(attn, proj, lay["ab1"], side=1, res=residual)
                del attn, proj
            if d0: _ck("L0 attn_out+gconv1")

            h = _fast_rmsn(residual, epsilon=EPS, weight=lay["post_norm"], memory_config=L1)
            mproj = lay["mkp"](h)
            h_mlp = self.gconv(h, mproj, lay["mb0"], side=0)
            g = lay["gate"](h_mlp)   # fused SiLU!
            u = lay["up"](h_mlp)
            mlp = lay["down"](ttnn.multiply(g, u, memory_config=L1))
            del h, h_mlp, g, u
            if self.tp4:
                mlp_ag = self.mc.all_gather_l1(mlp)
                del mlp
                residual = self.gconv(mlp_ag, mproj, lay["mb1"], side=1, res=residual, sum_nd=4)
                del mlp_ag, mproj
            else:
                residual = self.gconv(mlp, mproj, lay["mb1"], side=1, res=residual)
                del mlp, mproj
            if d0: _ck("L0 mlp_done")
        return _fast_rmsn(residual, epsilon=EPS, weight=self.fn, memory_config=L1)

    def append_ctx_kv(self, taps8_dev, cos8_d, sin8_d, kv_buf, pos_dev):
        """Trace-safe O(1) append of `keep` (1..8) committed tap rows at L0..L0+keep-1 into kv_buf.
        pos_dev is uint32 RM [1, 1, 1, 16] with pos_dev[0]=L0, pos_dev[1]=keep."""
        if self.fused_attn:
            nt_h = (int(kv_buf[0][0].shape[2]) + 31) // 32
            ctx = _fast_rmsn(self._fc_lin(taps8_dev), epsilon=EPS, weight=self.hn, memory_config=L1)
            kv_all = self._kv_all_lin(ctx)
            io_a = [kv_all, cos8_d, sin8_d, self._kn_all_d, pos_dev, kv_buf[0][0]]
            acc_ = [v for t in io_a for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            cr_a = [kv_all.buffer_address(), cos8_d.buffer_address(), sin8_d.buffer_address(),
                    self._kn_all_d.buffer_address(), pos_dev.buffer_address()]
            rr20 = ttnn.RuntimeArgs()
            n_k_tot = NL * self.nkv_loc
            for i, c in enumerate(self._fa_cores_app):
                is_v = 1 if i >= n_k_tot else 0
                idx = i - n_k_tot if is_v else i
                L_, h_ = idx // self.nkv_loc, idx % self.nkv_loc
                rr20[c.x][c.y] = [i, L_, h_, kv_buf[L_][is_v].buffer_address()]
            ct_dm = [nt_h, self.nkv_loc] + acc_
            pd_a = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_fused_dm.cpp",
                                          source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=self._fa_crs_app, compile_time_args=[0] + ct_dm,
                                          runtime_args=rr20, common_runtime_args=cr_a,
                                          config=ttnn.ReaderConfigDescriptor()),
                    ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_fused_dm.cpp",
                                          source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=self._fa_crs_app, compile_time_args=[1] + ct_dm,
                                          runtime_args=rr20, common_runtime_args=cr_a,
                                          config=ttnn.WriterConfigDescriptor()),
                    ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_kvtail_compute.cpp",
                                          source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                          core_ranges=self._fa_crs_app, compile_time_args=[self._eps_bits, self._ncomp_app],
                                          runtime_args=self._fa_rr_app,
                                          config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                              fp32_dest_acc_en=True, math_approx_mode=False)),
                ],
                semaphores=[], cbs=self._fa_cbs_app,
            )
            ttnn.generic_op(io_a + [t for pair in kv_buf for t in pair], pd_a)
            return
        MAXC = int(kv_buf[0][0].shape[2])
        nt_h = MAXC // 32
        ctx = _fast_rmsn(ttnn.matmul(taps8_dev, self.fc, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16, memory_config=L1),
                            epsilon=EPS, weight=self.hn, memory_config=L1)
        if not hasattr(self, "_kv_app_cores"):
            g = self.dev.compute_with_storage_grid_size()
            self._kv_app_cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(16)]
            self._kv_app_crs = ttnn.num_cores_to_corerangeset(16, g, True)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        pa = pos_dev.buffer_address()
        for i, lay in enumerate(self.layers):
            kv_p = ttnn.matmul(ctx, lay["kv_ctx"], compute_kernel_config=self.ckc, dtype=ttnn.bfloat16, memory_config=L1)
            k0 = ttnn.slice(kv_p, [0, 0, 0, 0], [1, 1, BLOCK, HD], memory_config=L1)
            k1 = ttnn.slice(kv_p, [0, 0, 0, HD], [1, 1, BLOCK, 2 * HD], memory_config=L1)
            v0 = ttnn.slice(kv_p, [0, 0, 0, 2 * HD], [1, 1, BLOCK, 3 * HD], memory_config=L1)
            v1 = ttnn.slice(kv_p, [0, 0, 0, 3 * HD], [1, 1, BLOCK, 4 * HD], memory_config=L1)
            k = ttnn.concat([k0, k1], dim=1, memory_config=L1)
            k = _fast_rmsn(k, epsilon=EPS, weight=lay["kn"], memory_config=L1)
            k = self._rope(k, cos8_d, sin8_d)
            v = ttnn.concat([v0, v1], dim=1, memory_config=L1)
            kd, vd = kv_buf[i]
            ct = [nt_h] + acc(k, v, kd, vd, pos_dev)
            rr = ttnn.RuntimeArgs()
            ka, va, kda, vda = k.buffer_address(), v.buffer_address(), kd.buffer_address(), vd.buffer_address()
            for cid, c in enumerate(self._kv_app_cores):
                rr[c.x][c.y] = [ka, va, kda, vda, pa, cid]
            cbs = [
                ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self._kv_app_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
                ttnn.CBDescriptor(total_size=64, core_ranges=self._kv_app_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=64)]),
            ]
            pd = ttnn.ProgramDescriptor(
                kernels=[ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_kv_append_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._kv_app_crs, compile_time_args=ct, runtime_args=rr,
                    config=ttnn.ReaderConfigDescriptor())],
                semaphores=[], cbs=cbs,
            )
            ttnn.generic_op([k, v, kd, vd, pos_dev], pd)


ROPE_THETA = 1e7
MASK_TOKEN_ID = 248077


def df2_cos_sin(positions):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


class FastDFlash2Runner:
    """Traced end-to-end DFlash2 drafter (5 layers + ink_lmh topk16 + fast CPU greedy selector walk)."""

    def __init__(self, dev, lmh, vocab_real, ckpt_path="/models/df2/model.safetensors",
                 maxc=512, wdtype="bf8", hifi=2, af=None, mc=None):
        assert maxc % 32 == 0
        self.dev = dev
        self.mc = mc
        self.nd = dev.get_num_devices()
        self.fast_io = os.environ.get("Q4_TP4_FAST_IO", "0") == "1"
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self.lmh = lmh
        self.vocab_real = vocab_real
        self.maxc = maxc
        lmh_fast = os.environ.get("Q4_DF2_LMH_FAST", "0") == "1" and lmh.w.dtype == ttnn.bfloat4_b
        self.af = af if af is not None else (
            int(os.environ.get("DF2_LMH_AF", "94")) if lmh_fast else (100 if lmh.w.dtype == ttnn.bfloat4_b else 88)
        )
        self.dft = FastDFlash2(dev, ckpt_path=ckpt_path, wdtype=wdtype, lin_mode="1d", hifi=hifi, mc=mc)
        if self.dft.tp4:
            print("[LEVER DF2_DRAFT_TP4 active] 4-card TP4-sharded 5-layer drafter (NH=4, NKV=1, FF=1536, gconv_sum4)", flush=True)

        # Cache CPU selector codebooks (fast O(S*K*R) numpy batched walk ~0.10 ms!)
        sd = self.dft.sd
        if os.environ.get("Q4_DF2_C_WALK", "0") == "1":
            self.pred_cb = sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16).clone().contiguous()
            self.succ_cb = sd["candidate_selector.successor_codebook"].to(torch.bfloat16).clone().contiguous()
        else:
            self.pred_cb = sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16)
            self.succ_cb = sd["candidate_selector.successor_codebook"].to(torch.bfloat16)
        self._pred_u16 = self.pred_cb.view(torch.uint16).numpy()
        self._succ_u16 = self.succ_cb.view(torch.uint16).numpy()
        self.proj_w_t = sd["candidate_selector.hidden_projection.weight"].float().T.contiguous()
        self.hproj_on_card = os.environ.get("Q4_DF2_HPROJ_CARD", "0") == "1"
        self.walk_noblas = self.hproj_on_card or (os.environ.get("Q4_DF2_WALK_NOBLAS", "0") == "1")
        self._pack_d2h_en = os.environ.get("Q4_DF2_PACK_D2H", "0") == "1"
        self._hproj_l1 = (os.environ.get("Q4_DF2_HPROJ_L1", "0") == "1") or self._pack_d2h_en
        if self.hproj_on_card:
            self._proj_lin = DraftLin1D(dev, self.proj_w_t.contiguous(), self.dft.ckc, wdtype=ttnn.bfloat16, bw=8)
            if self._hproj_l1:
                hp_mc = ttnn.create_sharded_memory_config(
                    (BLOCK, int(self.proj_w_t.shape[1])),
                    ttnn.CoreGrid(x=1, y=1),
                    ttnn.ShardStrategy.HEIGHT,
                    ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                )
            else:
                hp_mc = DRAM
            self.hproj_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, int(self.proj_w_t.shape[1])]),
                                                            ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, hp_mc)
            print("[LEVER DF2_HPROJ_CARD active] on-card 1D-mcast hidden_projection -> 4 KB RM D2H + zero-BLAS walk", flush=True)
        else:
            self._proj_lin = None
            self.hproj_out = None

        # Precompute RoPE table up to maxc + 64
        self.cos_tab, self.sin_tab = df2_cos_sin(torch.arange(maxc + 64))

        # Persistent device buffers for traced draft pass
        kv_len = (maxc + BLOCK) if self.dft.fused_attn else maxc
        nkv_d = self.dft.nkv_loc
        self.kv_buf = [
            (ttnn.allocate_tensor_on_device(ttnn.Shape([1, nkv_d, kv_len, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM),
             ttnn.allocate_tensor_on_device(ttnn.Shape([1, nkv_d, kv_len, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM))
            for _ in range(NL)
        ]
        self._kv_zero_tail = (
            ttnn.from_torch(torch.zeros(1, nkv_d, BLOCK, HD, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM,
                            mesh_mapper=self._rep)
            if self.dft.fused_attn else None
        )
        self.emb_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.cos_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.sin_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.TA = maxc + BLOCK
        self.mask_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, self.TA]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.topk = int(os.environ.get("Q4_DF2_TOPK", "16"))
        assert self.topk in (8, 16)
        self.pack_prep = os.environ.get("Q4_DF2_PACK_PREP", "0") == "1"
        self.c_walk = os.environ.get("Q4_DF2_C_WALK", "0") == "1"
        if self.c_walk:
            import ctypes, subprocess
            d_here = os.path.dirname(os.path.abspath(__file__))
            so_p = os.path.join(d_here, "libple_fast.so")
            if not os.path.exists(so_p):
                c_p = os.path.join(d_here, "ple_fast.c")
                if not os.access(d_here, os.W_OK):
                    so_p = "/tmp/libple_fast.so"
                if not os.path.exists(so_p) and os.path.exists(c_p):
                    subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-pthread", "-shared", "-fPIC", c_p, "-o", so_p])
            libw = ctypes.CDLL(so_p)
            libw.fast_walk_hproj.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
            ]
            libw.fast_walk_ag_hproj.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
            ]
            libw.fast_walk_ag_hproj_u16.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
            ]
            self._c_walk_lib = libw
            self._c_walk_out = np.empty(7, dtype=np.int32)
        tk_w = 2 * self.topk
        self.topk_buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 7, tk_w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
        self.small_ccl = (os.environ.get("Q4_TP4_SMALL_CCL", "0") == "1") and (os.environ.get("Q4_TP4_FAST_CCL", "0") == "1") and self.nd == 4 and (self.mc is not None)
        if self.fast_io and self.nd > 1 and self.mc is not None:
            if self.small_ccl:
                self._ag4 = self.mc._get_ring_ag4()
                self.topk_ag = self._ag4.alloc_small_out_l1(dev, 7, tk_w, ttnn.uint32)
            else:
                self._ag4 = None
                self.topk_ag = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.nd, 7, tk_w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
        else:
            self._ag4 = None
            self.topk_ag = None
        self._topk_ag_c0 = ttnn.get_device_tensors(self.topk_ag)[0] if self.topk_ag is not None else None
        self._pack_d2h = None
        self._pack_d2h_c0 = None
        if (self._pack_d2h_en and self.small_ccl and self.topk_ag is not None and self.c_walk
                and self.hproj_on_card and self._hproj_l1 and self.nd == 4 and self.topk == 16
                and int(self.proj_w_t.shape[1]) == 256):
            _pk_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            _pk_mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(_pk_crs, (14, 256), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._pack_d2h = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 14, 256]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, _pk_mc
            )
            self._pack_d2h_c0 = ttnn.get_device_tensors(self._pack_d2h)[0]
            self._pack_d2h_crs = _pk_crs
            print("[LEVER DF2_PACK_D2H active] 1-core L1 raw-byte pack (topk_ag 3.5KB + hproj[1:] 3.5KB -> 1x 7KB D2H)", flush=True)
        self.hid_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.app_pos = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
        self._app_pos_h = torch.zeros(1, 1, 1, 16, dtype=(torch.uint32 if self.fast_io else torch.int32))
        self._app_pos_mt = (
            ttnn.from_torch(self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep)
            if self.fast_io else None
        )
        self._taps_full = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, maxc, 5 * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self._cos_c = ttnn.from_torch(self.cos_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._sin_c = ttnn.from_torch(self.sin_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._tid_app = None
        self._tap_bufs = None

        # Reusable host mask template [1, 1, BLOCK, TA] (16x smaller! broadcasts over all 8 heads per GQA group!)
        self._mask_h = torch.full((1, 1, BLOCK, self.TA), float("-inf"), dtype=torch.bfloat16)
        for r in range(BLOCK):
            self._mask_h[0, 0, r, maxc:maxc + r + 1] = 0.0
        self._mask_L = 0
        self._tid = None
        self._emb_buf = torch.zeros(1, 1, BLOCK, H, dtype=torch.bfloat16)

        # Opt-in Q4_DF2_DEV_PREP=1 (default OFF): 64-core on-card emb/cos/sin/mask prep inside draft trace
        # (eliminates 4 CPU tilizes + 4 H2D transfers + 4 to_memory_config(L1); host uploads only 4 KB RM + 64 B L).
        self.dev_prep = os.environ.get("Q4_DF2_DEV_PREP", "0") == "1"
        if self.dev_prep:
            RM = ttnn.ROW_MAJOR_LAYOUT
            anc_rows = 2 if self.pack_prep else 1
            self._anc_rm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, anc_rows, H]), ttnn.bfloat16, RM, dev, DRAM)
            self._msk_rm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, RM, dev, DRAM)
            self._prep_pos = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, RM, dev, DRAM)
            self._prep_pos_h = torch.zeros(1, 1, 1, 16, dtype=(torch.uint32 if self.fast_io else torch.int32))
            self._prep_pos_mt = ttnn.from_torch(self._prep_pos_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep) if self.fast_io else None
            if self.fast_io:
                self._anc_rm_h = torch.zeros(1, 1, anc_rows, H, dtype=torch.bfloat16)
                self._anc_rm_pos_u32 = self._anc_rm_h[0, 0, 1].view(torch.uint32) if self.pack_prep else None
                self._anc_rm_mt = ttnn.from_torch(self._anc_rm_h, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep)
                ttnn.copy_host_to_device_tensor(self._prep_pos_mt, self._prep_pos)
            else:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._prep_pos_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._prep_pos)
            self._ctab_d = ttnn.from_torch(self.cos_tab.contiguous(), dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._stab_d = ttnn.from_torch(self.sin_tab.contiguous(), dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
            self._msk_loaded = None
            g = dev.compute_with_storage_grid_size()
            cores64 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
            self._prep_crs = ttnn.num_cores_to_corerangeset(64, g, True)
            self._prep_rr = ttnn.RuntimeArgs()
            for i, c in enumerate(cores64):
                self._prep_rr[c.x][c.y] = [i]
            self._prep_cbs = [ttnn.CBDescriptor(
                total_size=7 * 2048, core_ranges=self._prep_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )]
            self._anc_rm_row0_u16 = self._anc_rm_h[0, 0, 0].view(torch.uint16).numpy() if self.fast_io else None
            print(f"[LEVER DF2_DEV_PREP active] 64-core on-card emb/cos/sin/mask prep (maxc={maxc})", flush=True)
        else:
            self._anc_rm_row0_u16 = None
        self._draft_trace_env = (os.environ.get("DF2_DRAFT_TRACE", "1") == "1")
        self._host_opt = os.environ.get("Q4_DF2_HOST_OPT", "0")
        self._hproj_first = (self._host_opt == "2") and self.hproj_on_card
        self._dft_blk = not (self._host_opt == "2" and self.topk_ag is not None)

    def reset_ctx(self):
        self._mask_h[:, :, :, :self.maxc] = float("-inf")
        self._mask_L = 0

    def load_prompt_taps(self, taps_in, P):
        """Load P prompt tap rows [1, 1, P, 5*H] (torch host OR device bf16 TILE) into kv_buf[0..4] positions 0..P-1."""
        assert P <= self.maxc, (P, self.maxc)
        self.reset_ctx()
        if isinstance(taps_in, torch.Tensor):
            t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
            t_pad[:, :, :P] = taps_in.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
            )
            taps_full = self._taps_full
        else:
            t_h = ttnn.to_torch(ttnn.get_device_tensors(taps_in)[0]).to(torch.bfloat16)
            t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
            t_pad[:, :, :P] = t_h[:, :, :P]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
            )
            taps_full = self._taps_full
        kvs = self.dft.build_ctx_kv(taps_full, self._cos_c, self._sin_c)
        for i in range(NL):
            if self.dft.fused_attn:
                k_ext = ttnn.concat([kvs[i][0], self._kv_zero_tail], dim=2, memory_config=DRAM)
                v_ext = ttnn.concat([kvs[i][1], self._kv_zero_tail], dim=2, memory_config=DRAM)
                ttnn.copy(k_ext, self.kv_buf[i][0])
                ttnn.copy(v_ext, self.kv_buf[i][1])
                del k_ext, v_ext
            else:
                ttnn.copy(kvs[i][0], self.kv_buf[i][0])
                ttnn.copy(kvs[i][1], self.kv_buf[i][1])
        del kvs
        ttnn.synchronize_device(self.dev)
        self._mask_h[:, :, :, :P] = 0.0
        self._mask_L = P

    def load_prompt_taps_dev(self, tap_list_5, P):
        """Zero-D2H on-device seeding of P (P % 32 == 0, P <= maxc) prefill tail taps (5x [1,1,P,H] bf16 TILE)."""
        assert len(tap_list_5) == 5, len(tap_list_5)
        assert 0 < P <= self.maxc and P % 32 == 0, (P, self.maxc)
        self.reset_ctx()
        cat_t = ttnn.concat(list(tap_list_5), dim=3, memory_config=DRAM)
        if P < self.maxc:
            taps_full = ttnn.pad(cat_t, padding=[(0, 0), (0, 0), (0, self.maxc - P), (0, 0)], value=0.0)
            ttnn.deallocate(cat_t)
        else:
            taps_full = cat_t
        kvs = self.dft.build_ctx_kv(taps_full, self._cos_c, self._sin_c)
        ttnn.deallocate(taps_full)
        for i in range(NL):
            if self.dft.fused_attn:
                k_ext = ttnn.concat([kvs[i][0], self._kv_zero_tail], dim=2, memory_config=DRAM)
                v_ext = ttnn.concat([kvs[i][1], self._kv_zero_tail], dim=2, memory_config=DRAM)
                ttnn.copy(k_ext, self.kv_buf[i][0])
                ttnn.copy(v_ext, self.kv_buf[i][1])
                del k_ext, v_ext
            else:
                ttnn.copy(kvs[i][0], self.kv_buf[i][0])
                ttnn.copy(kvs[i][1], self.kv_buf[i][1])
        del kvs
        ttnn.synchronize_device(self.dev)
        self._mask_h[:, :, :, :P] = 0.0
        self._mask_L = P

    def _run_append_body(self, tap_bufs):
        taps8 = ttnn.concat(tap_bufs, dim=3, memory_config=L1)
        c8 = ttnn.to_memory_config(self.cos_b, L1)
        s8 = ttnn.to_memory_config(self.sin_b, L1)
        self.dft.append_ctx_kv(taps8, c8, s8, self.kv_buf, self.app_pos)

    def prepare_append_host(self, L0, keep, update_rope=False):
        assert L0 + keep <= self.maxc, (L0, keep, self.maxc)
        if update_rope:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self.cos_tab[L0:L0 + BLOCK].view(1, 1, BLOCK, HD).contiguous(),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.cos_b,
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self.sin_tab[L0:L0 + BLOCK].view(1, 1, BLOCK, HD).contiguous(),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.sin_b,
            )
        self._app_pos_h[0, 0, 0, 0] = L0
        self._app_pos_h[0, 0, 0, 1] = keep
        mt = self._app_pos_mt if self._app_pos_mt is not None else ttnn.from_torch(
            self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep
        )
        ttnn.copy_host_to_device_tensor(mt, self.app_pos)
        self._mask_h[:, :, :, L0:L0 + keep] = 0.0
        self._mask_L = L0 + keep

    def append_ctx(self, tap_bufs, L0, keep, trace=True, update_rope=False):
        """Trace-captured O(1) append of `keep` (1..8) committed rows from tap_bufs (5x [1,1,8,H]) at L0..L0+keep-1."""
        self.prepare_append_host(L0, keep, update_rope=update_rope)
        if trace and self._tid_app is not None:
            ttnn.execute_trace(self.dev, self._tid_app, cq_id=0, blocking=False)
        else:
            self._run_append_body(tap_bufs)

    def _run_body(self, dbg=False):
        if self.dev_prep:
            emb_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
            cb_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
            sb_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, BLOCK, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, L1)
            io_p = [self._anc_rm, self._msk_rm, self._prep_pos, self._ctab_d, self._stab_d,
                    emb_l1, cb_l1, sb_l1, self.cos_b, self.sin_b, self.mask_d]
            acc = [v for t in io_p for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
            mt = (self.TA + 31) // 32
            pd_p = ttnn.ProgramDescriptor(
                kernels=[ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/df2_prep_dm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._prep_crs,
                    compile_time_args=[self.maxc, self.TA, mt] + acc,
                    runtime_args=self._prep_rr,
                    common_runtime_args=[t.buffer_address() for t in io_p],
                    defines=([("DF2_PACK_PREP", "1")] if self.pack_prep else []),
                    config=ttnn.ReaderConfigDescriptor(),
                )],
                semaphores=[], cbs=self._prep_cbs,
            )
            ttnn.generic_op(io_p, pd_p)
            mk_in = self.mask_d if self.dft.use_sdpa else ttnn.to_memory_config(self.mask_d, L1)
        else:
            emb_l1 = ttnn.to_memory_config(self.emb_d, L1)
            cb_l1 = ttnn.to_memory_config(self.cos_b, L1)
            sb_l1 = ttnn.to_memory_config(self.sin_b, L1)
            mk_in = self.mask_d if self.dft.use_sdpa else ttnn.to_memory_config(self.mask_d, L1)
        if dbg:
            print("[df2-dft] _run_body: before block_fwd", flush=True)
        hid = self.dft.block_fwd(emb_l1, self.kv_buf, self.maxc, cb_l1, sb_l1, mk_in, dbg=dbg)
        if dbg:
            ttnn.synchronize_device(self.dev)
            print("[df2-dft] _run_body: block_fwd OK, before lmh", flush=True)
        v_loc = min(self.vocab_real, self.lmh.V)
        self.lmh(hid, amax=self.topk_buf, valid=v_loc, rows=7, topk=self.topk, row0=1, noout=True, af=self.af)
        _hproj_first = self._hproj_first
        if _hproj_first:
            hp = self._proj_lin(hid)
            if self._hproj_l1:
                hp_rm = ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT, memory_config=L1)
                hp_sh = ttnn.to_memory_config(hp_rm, self.hproj_out.memory_config())
                ttnn.copy(hp_sh, self.hproj_out)
                ttnn.deallocate(hp_rm); ttnn.deallocate(hp_sh)
            else:
                ttnn.copy(ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM), self.hproj_out)
        if self.topk_ag is not None:
            if self._ag4 is not None:
                self._ag4.ag_small_rm(self.topk_buf, self.topk_ag)
            else:
                ag_out = ttnn.experimental.all_gather_async(
                    self.topk_buf, persistent_output_buffer=self.topk_ag, dim=1,
                    multi_device_global_semaphore=self.mc.ccl.get_and_cycle_ag_semaphore_handles(self.mc.tp_axis),
                    num_links=self.mc._ccl_links(), cluster_axis=self.mc.tp_axis,
                    topology=self.mc._ccl_topo(), memory_config=DRAM,
                    barrier_semaphore=self.mc.ccl.get_and_cycle_barrier_semaphore_handle(self.mc.tp_axis),
                )
                if ag_out.buffer_address() != self.topk_ag.buffer_address():
                    ttnn.copy(ag_out, self.topk_ag)
        if dbg:
            ttnn.synchronize_device(self.dev)
            print("[df2-dft] _run_body: lmh OK, before copy hid", flush=True)
        if not _hproj_first:
            if self.hproj_on_card:
                hp = self._proj_lin(hid)
                if self._hproj_l1:
                    hp_rm = ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT, memory_config=L1)
                    hp_sh = ttnn.to_memory_config(hp_rm, self.hproj_out.memory_config())
                    ttnn.copy(hp_sh, self.hproj_out)
                    ttnn.deallocate(hp_rm); ttnn.deallocate(hp_sh)
                else:
                    ttnn.copy(ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM), self.hproj_out)
            else:
                ttnn.copy(hid, self.hid_out)
        if self._pack_d2h is not None:
            _tk_dts = ttnn.get_device_tensors(self.topk_ag)
            _hp_dts = ttnn.get_device_tensors(self.hproj_out)
            _pk_dts = ttnn.get_device_tensors(self._pack_d2h)
            _mpd = ttnn.MeshProgramDescriptor()
            _pk_src = os.path.join(_HERE, "kernels_mega", "pack_d2h_dm.cpp")
            for _r in range(self.nd):
                _rta = ttnn.RuntimeArgs()
                _rta[0][0] = [_tk_dts[_r].buffer_address(), _hp_dts[_r].buffer_address(), _pk_dts[_r].buffer_address(), 896, 512, 896]
                _kd = ttnn.KernelDescriptor(
                    kernel_source=_pk_src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self._pack_d2h_crs,
                    compile_time_args=[],
                    runtime_args=_rta,
                    config=ttnn.ReaderConfigDescriptor(),
                )
                _mc = ttnn.MeshCoordinate(0, _r)
                _mpd[ttnn.MeshCoordinateRange(_mc, _mc)] = ttnn.ProgramDescriptor(kernels=[_kd], semaphores=[], cbs=[])
            ttnn.generic_op([self.topk_ag, self.hproj_out, self._pack_d2h], _mpd)

    def warmup_and_capture(self, tap_bufs=None):
        """Eager warm-up followed by 1-shot trace capture (draft + optional incremental ctx_append)."""
        self._run_body()
        ttnn.synchronize_device(self.dev)
        if self._tid is None:
            self._tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_body()
            ttnn.end_trace_capture(self.dev, self._tid, cq_id=0)
        if tap_bufs is not None and self._tid_app is None:
            self._app_pos_h[0, 0, 0, 0] = 0
            self._app_pos_h[0, 0, 0, 1] = 1
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.app_pos
            )
            self._run_append_body(tap_bufs)
            ttnn.synchronize_device(self.dev)
            self._tid_app = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_append_body(tap_bufs)
            ttnn.end_trace_capture(self.dev, self._tid_app, cq_id=0)
            ttnn.synchronize_device(self.dev)

    def _fast_walk_hproj(self, ids_n, vals_n, hp_n, anchor):
        """Exact O(S*K*R) numpy batched greedy selector walk (~0.10 ms CPU, bit-exact vs df2_selector_ref)."""
        s_all = (self._succ_u16[ids_n].astype(np.uint32) << 16).view(np.float32)  # [7, 16, 256]
        tokens = []
        prev_id = int(anchor)
        for e in range(7):
            p_vec = (self._pred_u16[prev_id].astype(np.uint32) << 16).view(np.float32) * hp_n[e]
            ed = (s_all[e] * p_vec).sum(axis=1) if self.walk_noblas else (s_all[e] @ p_vec)
            u = ed.view(np.uint32)
            ed_bf = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
            best = int(np.argmax(ed_bf + vals_n[e]))
            prev_id = int(ids_n[e, best])
            tokens.append(prev_id)
        return tokens

    def _fast_walk(self, cand_ids, unary_vals, hid7, anchor):
        """Exact O(S*K*R) greedy selector walk (~0.10 ms on CPU, bit-exact vs df2_selector_ref.greedy_walk)."""
        hproj = (hid7.float() @ self.proj_w_t).to(torch.bfloat16).float().numpy()  # [7, 256]
        return self._fast_walk_hproj(cand_ids.numpy(), unary_vals.numpy(), hproj, anchor)

    def draft(self, anchor_tok, L, emb_table, trace=True, mask_tok=MASK_TOKEN_ID, dbg=False):
        """Draft 7 candidate tokens for anchor_tok at position L. Returns list[int] of length 7."""
        if self.dev_prep:
            RM = ttnn.ROW_MAJOR_LAYOUT
            if self._msk_loaded != mask_tok:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(emb_table[mask_tok].view(1, 1, 1, H).to(torch.bfloat16).contiguous(),
                                    dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep),
                    self._msk_rm,
                )
                self._msk_loaded = mask_tok
            if self.fast_io:
                self._anc_rm_h[0, 0, 0] = emb_table[anchor_tok]
                if self.pack_prep:
                    self._anc_rm_pos_u32[0] = L
                    ttnn.copy_host_to_device_tensor(self._anc_rm_mt, self._anc_rm)
                else:
                    ttnn.copy_host_to_device_tensor(self._anc_rm_mt, self._anc_rm)
                    self._prep_pos_h[0, 0, 0, 0] = L
                    ttnn.copy_host_to_device_tensor(self._prep_pos_mt, self._prep_pos)
            else:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(emb_table[anchor_tok].view(1, 1, 1, H).to(torch.bfloat16).contiguous(),
                                    dtype=ttnn.bfloat16, layout=RM, mesh_mapper=self._rep),
                    self._anc_rm,
                )
                self._prep_pos_h[0, 0, 0, 0] = L
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(self._prep_pos_h, dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep), self._prep_pos,
                )
            self._mask_L = L
        else:
            if L != self._mask_L:
                self._mask_h[:, :, :, :self.maxc] = float("-inf")
                self._mask_h[:, :, :, :L] = 0.0
                self._mask_L = L
            self._emb_buf[0, 0, 0] = emb_table[anchor_tok]
            m_row = emb_table[mask_tok]
            self._emb_buf[0, 0, 1:BLOCK] = m_row
            if dbg:
                print("[df2-dft] before h2d", flush=True)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._emb_buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.emb_d)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self.cos_tab[L:L + BLOCK].view(1, 1, BLOCK, HD).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.cos_b)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self.sin_tab[L:L + BLOCK].view(1, 1, BLOCK, HD).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.sin_b)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._mask_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.mask_d)
        use_tr = trace and self._draft_trace_env
        if dbg:
            print(f"[df2-dft] h2d OK, before run (trace={use_tr})", flush=True)

        if use_tr:
            if self._tid is None:
                self.warmup_and_capture()
            ttnn.execute_trace(self.dev, self._tid, cq_id=0, blocking=self._dft_blk)
        else:
            self._run_body(dbg=dbg)
            ttnn.synchronize_device(self.dev)
        if dbg:
            print("[df2-dft] run OK, before to_torch", flush=True)

        tk = self.topk
        if self.topk_ag is not None:
            if self._pack_d2h_c0 is not None:
                _raw = ttnn.to_torch(self._pack_d2h_c0).view(torch.uint16).numpy().reshape(14, 256)
                rc = np.ascontiguousarray(_raw[:7]).view(np.uint32).reshape(self.nd, 7, 2 * tk)
                hp_u16 = np.ascontiguousarray(_raw[7:])
                self._c_walk_lib.fast_walk_ag_hproj_u16(
                    self.nd, 7, tk, hp_u16.shape[1],
                    rc.ctypes.data, hp_u16.ctypes.data,
                    self._pred_u16.ctypes.data, self._succ_u16.ctypes.data,
                    self.lmh.V, int(anchor_tok), self._c_walk_out.ctypes.data,
                )
                return self._c_walk_out.tolist()
            dt_tk = self._topk_ag_c0 if self._topk_ag_c0 is not None else ttnn.get_device_tensors(self.topk_ag)[0]
            rc_np = ttnn.to_torch(dt_tk).view(torch.int32).numpy().view(np.uint32).reshape(self.nd, 7, 2 * tk)
            rc = rc_np if rc_np.flags.c_contiguous else np.ascontiguousarray(rc_np)
            if self.c_walk and self.hproj_on_card:
                hp_c0 = getattr(self, "_hproj_out_c0", None)
                if hp_c0 is None:
                    hp_c0 = self._hproj_out_c0 = ttnn.get_device_tensors(self.hproj_out)[0]
                hp_u16 = ttnn.to_torch(hp_c0).view(torch.uint16).numpy().reshape(BLOCK, -1)[1:]
                if not hp_u16.flags.c_contiguous:
                    hp_u16 = np.ascontiguousarray(hp_u16)
                self._c_walk_lib.fast_walk_ag_hproj_u16(
                    self.nd, 7, tk, hp_u16.shape[1],
                    rc.ctypes.data, hp_u16.ctypes.data,
                    self._pred_u16.ctypes.data, self._succ_u16.ctypes.data,
                    self.lmh.V, int(anchor_tok), self._c_walk_out.ctypes.data,
                )
                return self._c_walk_out.tolist()
            vs = rc[:, :, :tk].view(np.float32).transpose(1, 0, 2).reshape(7, -1)
            ids_ = (rc[:, :, tk:].astype(np.int64) + np.arange(self.nd, dtype=np.int64)[:, None, None] * self.lmh.V).transpose(1, 0, 2).reshape(7, -1)
            ordk = np.argsort(-vs, axis=1, kind="mergesort")[:, :tk]
            ri = np.arange(7)[:, None]
            tk_vals_np = vs[ri, ordk]
            tk_ids_np = ids_[ri, ordk]
        else:
            tk_dts = ttnn.get_device_tensors(self.topk_buf)
            if len(tk_dts) == 1:
                tk_raw = ttnn.to_torch(tk_dts[0]).reshape(7, 2 * tk)
                tk_vals_np = tk_raw[:, :tk].view(torch.float32).numpy()
                tk_ids_np = tk_raw[:, tk:].to(torch.int64).numpy()
            else:
                vs, ids_ = [], []
                for c_, dt_ in enumerate(tk_dts):
                    rc = ttnn.to_torch(dt_).view(torch.int32).numpy().view(np.uint32).reshape(7, 2 * tk)
                    vs.append(rc[:, :tk].view(np.float32))
                    ids_.append(rc[:, tk:].astype(np.int64) + c_ * self.lmh.V)
                va = np.concatenate(vs, axis=1)
                ia = np.concatenate(ids_, axis=1)
                ordk = np.argsort(-va, axis=1, kind="mergesort")[:, :tk]
                ri = np.arange(7)[:, None]
                tk_vals_np = va[ri, ordk]
                tk_ids_np = ia[ri, ordk]
        if self.hproj_on_card:
            hp_c0 = getattr(self, "_hproj_out_c0", None)
            if hp_c0 is None:
                hp_c0 = self._hproj_out_c0 = ttnn.get_device_tensors(self.hproj_out)[0]
            hp7 = np.ascontiguousarray(ttnn.to_torch(hp_c0).float().reshape(BLOCK, -1)[1:].numpy())
            if self.c_walk:
                ids_i32 = np.ascontiguousarray(tk_ids_np, dtype=np.int32)
                vals_f32 = np.ascontiguousarray(tk_vals_np, dtype=np.float32)
                self._c_walk_lib.fast_walk_hproj(
                    7, tk, hp7.shape[1],
                    ids_i32.ctypes.data, vals_f32.ctypes.data, hp7.ctypes.data,
                    self._pred_u16.ctypes.data, self._succ_u16.ctypes.data,
                    int(anchor_tok), self._c_walk_out.ctypes.data,
                )
                return self._c_walk_out.tolist()
            if dbg:
                print(f"[df2-dft] to_torch OK (hproj_card), tk_ids[0][:4]={tk_ids_np[0,:4].tolist()}, before _fast_walk", flush=True)
            return self._fast_walk_hproj(tk_ids_np, tk_vals_np, hp7, anchor_tok)
        hid7 = ttnn.to_torch(ttnn.get_device_tensors(self.hid_out)[0]).float().reshape(BLOCK, H)[1:]
        if dbg:
            print(f"[df2-dft] to_torch OK, tk_ids[0][:4]={tk_ids_np[0,:4].tolist()}, before _fast_walk", flush=True)
        return self._fast_walk(torch.from_numpy(tk_ids_np), torch.from_numpy(tk_vals_np), hid7, anchor_tok)



class DF2SlidingCtx:
    """True sliding-window context manager over FastDFlash2Runner (zero cold-reset AL cliff up to 1M tokens!)."""

    def __init__(self, runner: FastDFlash2Runner, keep_w: int = None, track_ring: bool = True):
        self.r = runner
        self.maxc = int(runner.maxc)
        self.keep_w = int(keep_w) if keep_w is not None else (self.maxc // 2)
        assert 32 <= self.keep_w < self.maxc - 16
        self.track_ring = bool(track_ring)
        self._ring = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16) if self.track_ring else None
        self.L = 0
        self.slides = 0

    def reset(self):
        self.r.reset_ctx()
        self.L = 0
        self.slides = 0

    def seed_from_prefill_dev(self, tap_list_5, P):
        if P > self.maxc - 64:
            P_use = ((self.maxc - 64) // 32) * 32
            sliced = [ttnn.slice(t, [0, 0, P - P_use, 0], [1, 1, P, H]) for t in tap_list_5]
            self.r.load_prompt_taps_dev(sliced, P_use)
            if self.track_ring:
                parts = [ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16)[:, :, :P_use, :] for t in sliced]
                self._ring[:, :, :P_use] = torch.cat(parts, dim=3)
            for t in sliced:
                ttnn.deallocate(t)
            self.L = P_use
        else:
            self.r.load_prompt_taps_dev(tap_list_5, P)
            if self.track_ring:
                parts = [ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.bfloat16)[:, :, :P, :] for t in tap_list_5]
                self._ring[:, :, :P] = torch.cat(parts, dim=3)
            self.L = P
        return self.L

    def seed_from_host(self, taps_h, P):
        if P > self.maxc - 64:
            P_use = self.maxc - 64
            taps_h = taps_h[:, :, P - P_use:P]
            P = P_use
        self.r.load_prompt_taps(taps_h, P)
        if self.track_ring:
            self._ring[:, :, :P] = taps_h.to(torch.bfloat16)
        self.L = P
        return self.L

    def _slide_if_needed(self, incoming=8):
        if self.L + incoming <= self.maxc:
            return False
        if self.track_ring and self.L >= self.keep_w:
            tail = self._ring[:, :, self.L - self.keep_w:self.L].clone()
            self.r.load_prompt_taps(tail, self.keep_w)
            self._ring[:, :, :self.keep_w] = tail
            self.L = self.keep_w
            self.slides += 1
            return True
        self.r.reset_ctx()
        self.L = 0
        self.slides += 1
        return True

    def append(self, tap_bufs, keep, trace=True, update_rope=False):
        self._slide_if_needed(keep)
        self.r.append_ctx(tap_bufs, self.L, keep, trace=trace, update_rope=update_rope)
        if self.track_ring:
            parts = [ttnn.to_torch(ttnn.get_device_tensors(tb)[0]).to(torch.bfloat16)[:, :, :keep, :] for tb in tap_bufs]
            self._ring[:, :, self.L:self.L + keep] = torch.cat(parts, dim=3)
        self.L += keep
        return self.L

    def draft(self, anchor_tok, emb_table, trace=True):
        self._slide_if_needed(BLOCK)
        return self.r.draft(anchor_tok, self.L, emb_table, trace=trace)
