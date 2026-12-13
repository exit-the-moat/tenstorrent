"""Batched Fast DFlash2 5-layer drafter + batched ink_lmh top-16 + vectorized selector walk (B = 4, 8, 16, 32).

Opt-in behind Q4_DF2_BATCH_DRAFT=1 (default OFF).
Packs B = 4 * nt_m independent streams (BLOCK=8 draft tokens/stream => M = 32 * nt_m exact full Tensix tiles):
  - B=4  => M=32  (nt_m=1: 1 exact 32x32 tile -> 4x streams at 1x linear weight reads!)
  - B=8  => M=64  (nt_m=2)
  - B=16 => M=128 (nt_m=4)
  - B=32 => M=256 (nt_m=8)
"""
import os
import struct
import numpy as np
import torch
import ttnn
from safetensors.torch import load_file

from df2_fast_opt import (
    _fast_rmsn,
    H, FF, NL, NH, NKV, HD, BLOCK, EPS, SCALE, MASK_TOKEN_ID,
    L1, DRAM, pack_gconv_base, df2_cos_sin,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")


class GConvFusedBatch:
    """64-core batched DFlash2 grouped_conv (+ optional residual add) for M = 32 * nt_m (B = 4 * nt_m)."""

    def __init__(self, dev):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
        self.crs = ttnn.num_cores_to_corerangeset(64, g, True)
        self.rr = ttnn.RuntimeArgs()
        for c_idx, c in enumerate(self.cores):
            self.rr[c.x][c.y] = [c_idx]
        self.cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        cb = lambda idx, n, ps=2048: ttnn.CBDescriptor(  # noqa: E731
            total_size=n * ps, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=ps)],
        )
        self.cbs_nores = [cb(0, 2), cb(1, 2), cb(2, 1), cb(3, 2), cb(4, 1), cb(5, 2), cb(7, 1, 2560), cb(16, 2)]
        self.cbs_res = self.cbs_nores + [cb(6, 2)]

    def __call__(self, x, proj, base_pk, side, res=None, out_mc=None, block=8):
        M = int(x.shape[2])
        assert M % 32 == 0, M
        nt_m = M // 32
        has_res = 1 if res is not None else 0
        mc = out_mc if out_mc is not None else x.memory_config()
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cra_r = [x.buffer_address(), proj.buffer_address(), base_pk.buffer_address()] + ([res.buffer_address()] if has_res else [])
        cra_w = [out.buffer_address()]
        rct = [side, has_res, nt_m] + acc(x, proj, base_pk, res if has_res else x)
        wct = [nt_m] + acc(out)
        kd = lambda src, cta, rt, cra, cfg, dfs=None: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=cta, runtime_args=rt, common_runtime_args=cra, config=cfg,
            defines=dfs or [],
        )
        kernels = [
            kd("df2_gconv_batch_reader.cpp", rct, self.rr, cra_r, ttnn.ReaderConfigDescriptor(),
               dfs=[("DF2_BLOCK_SZ", f"{int(block)}u")]),
            kd("df2_gconv_batch_writer.cpp", wct, self.rr, cra_w, ttnn.WriterConfigDescriptor()),
            kd("df2_gconv_batch_compute.cpp", [has_res, nt_m], [], [], self.cc),
        ]
        io = [x, proj, base_pk] + ([res] if has_res else []) + [out]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self.cbs_res if has_res else self.cbs_nores))
        return out


def _cfg_batch(dev, m, n, k, bw=8, act=None):
    """Build 1D-mcast (M<=64) or 2D-mcast (M>=128) matmul config with fp32-safe subblock (sh*sw <= 4)."""
    grid = dev.compute_with_storage_grid_size()
    mt, nt, kt = m // 32, n // 32, k // 32
    while kt % bw:
        bw -= 1
    fa = None if act is None else ttnn.UnaryWithParam(act)
    if mt <= 2:
        # 1D mcast over N (all available cores dividing nt)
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
        sh = 1
        sw = max(d for d in (4, 3, 2, 1) if pcn % d == 0)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
            in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
            out_block_h=mt, out_block_w=pcn,
            per_core_M=mt, per_core_N=pcn,
            fuse_batch=True, fused_activation=fa, mcast_in0=True,
        )
    # 2D mcast over (cy divides mt, cx divides nt)
    best_score, best_xy = -1, (1, 1)
    for cy in range(1, min(grid.y, mt) + 1):
        if mt % cy:
            continue
        for cx in range(1, min(grid.x, nt) + 1):
            if nt % cx:
                continue
            sc = cx * cy
            if sc > best_score:
                best_score, best_xy = sc, (cx, cy)
    cx, cy = best_xy
    pcm, pcn = mt // cy, nt // cx
    # Choose sh * sw <= 4 for fp32 dest acc
    sh = 2 if (pcm % 2 == 0 and pcn <= 2) else 1
    sw = max(d for d in range(min(4 // sh, pcn), 0, -1) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
        in0_block_w=bw, out_subblock_h=sh, out_subblock_w=sw,
        per_core_M=pcm, per_core_N=pcn,
        transpose_mcast=False, fused_activation=fa,
    )


class DraftLinBatch:
    """Batched 1D/2D-mcast drafter linear for M = 32, 64, 128, 256."""

    def __init__(self, dev, w_kn_torch, ckc, wdtype=ttnn.bfloat8_b, act=None, bw=8):
        self.dev = dev
        self.K, self.N = w_kn_torch.shape
        self.w = ttnn.from_torch(w_kn_torch.contiguous(), dtype=wdtype, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=DRAM, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
        self.ckc = ckc
        self.act = act
        self.bw = bw
        self._cfgs = {}

    def __call__(self, x, out_mc=None):
        M = int(x.shape[2])
        cfg = self._cfgs.get(M)
        if cfg is None:
            cfg = _cfg_batch(self.dev, M, self.N, self.K, bw=self.bw, act=self.act)
            self._cfgs[M] = cfg
        mc = out_mc if out_mc is not None else L1
        return ttnn.matmul(x, self.w, program_config=cfg, compute_kernel_config=self.ckc,
                           dtype=ttnn.bfloat16, memory_config=mc)


class FastDFlash2Batch:
    """Batched 5-layer DFlash2 drafter for B = 4, 8, 16, 32 (M = B * 8 = 32, 64, 128, 256)."""

    def __init__(self, dev, ckpt_path="/models/df2/model.safetensors", wdtype="bf8", hifi=2):
        self.dev = dev
        self.sd = load_file(ckpt_path)
        if os.environ.get("Q4_DF2_DRAFTER_BF4", "0") == "1":
            wdtype = "bf4"
        self.wd = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[wdtype]
        _dft_lofi = os.environ.get("Q4_DF2_DFT_FID", "").lower() == "lofi"
        fid = ttnn.MathFidelity.LoFi if _dft_lofi else (ttnn.MathFidelity.HiFi2 if hifi == 2 else ttnn.MathFidelity.HiFi4)
        self.ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.gconv = GConvFusedBatch(dev)
        self._sdpa_pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=dev.compute_with_storage_grid_size(),
            q_chunk_size=32, k_chunk_size=128,
        )

        def mk_lin(w_nk, act=None, bw=8):
            return DraftLinBatch(dev, w_nk.float().T.contiguous(), self.ckc, wdtype=self.wd, act=act, bw=bw)

        rep = ttnn.ReplicateTensorToMesh(dev)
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
            qkv_w = torch.cat([q_w, k_w, v_w], dim=0)
            kv_w = torch.cat([k_w, v_w], dim=0)
            ab0, ab1 = pack_gconv_base(self.sd[p + "attention_conv.base_kernel"], dev)
            mb0, mb1 = pack_gconv_base(self.sd[p + "mlp_conv.base_kernel"], dev)
            self.layers.append(dict(
                in_norm=up_norm(self.sd[p + "input_layernorm.weight"]),
                post_norm=up_norm(self.sd[p + "post_attention_layernorm.weight"]),
                akp=mk_lin(self.sd[p + "attention_conv.kernel_projection.weight"], bw=8),
                ab0=ab0, ab1=ab1,
                qkv=mk_lin(qkv_w, bw=8),
                kv_ctx=ttnn.from_torch(kv_w.float().T.contiguous(), dtype=self.wd,
                                       layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep),
                qn=up_norm(self.sd[p + "self_attn.q_norm.weight"]),
                kn=up_norm(self.sd[p + "self_attn.k_norm.weight"]),
                o=mk_lin(self.sd[p + "self_attn.o_proj.weight"], bw=8),
                mkp=mk_lin(self.sd[p + "mlp_conv.kernel_projection.weight"], bw=8),
                mb0=mb0, mb1=mb1,
                gate=mk_lin(self.sd[p + "mlp.gate_proj.weight"], act=ttnn.UnaryOpType.SILU, bw=8),
                up=mk_lin(self.sd[p + "mlp.up_proj.weight"], bw=8),
                down=mk_lin(self.sd[p + "mlp.down_proj.weight"], bw=8),
            ))

        # Static kernel descriptors for 20-core df2_qkv_rope_batch and 64-core df2_attn_pack
        g = dev.compute_with_storage_grid_size()
        self._cores20 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(20)]
        self._crs20 = ttnn.num_cores_to_corerangeset(20, g, True)
        self._rr20 = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores20):
            self._rr20[c.x][c.y] = [i]
        cb20 = lambda idx, n, fmt, pg: ttnn.CBDescriptor(  # noqa: E731
            total_size=pg * n, core_ranges=self._crs20,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=pg)],
        )
        self._cbs20 = [
            cb20(0, 8, ttnn.bfloat16, 2048), cb20(1, 8, ttnn.bfloat16, 2048), cb20(2, 8, ttnn.bfloat16, 2048),
            cb20(3, 4, ttnn.bfloat16, 2048), cb20(4, 1, ttnn.bfloat16, 2048), cb20(5, 8, ttnn.bfloat16, 2048),
            cb20(6, 4, ttnn.bfloat16, 2048),
            cb20(12, 4, ttnn.float32, 4096), cb20(13, 1, ttnn.float32, 4096), cb20(14, 4, ttnn.float32, 4096),
            cb20(15, 4, ttnn.float32, 4096), cb20(16, 8, ttnn.bfloat16, 2048), cb20(17, 4, ttnn.float32, 4096),
            cb20(18, 4, ttnn.float32, 4096),
        ]
        self._cc20 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False,
        )
        self._eps_bits = struct.unpack("<I", struct.pack("<f", EPS))[0]

        self._cores64 = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(64)]
        self._crs64 = ttnn.num_cores_to_corerangeset(64, g, True)
        self._rr64 = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores64):
            self._rr64[c.x][c.y] = [i]
        self._cbs64 = [ttnn.CBDescriptor(
            total_size=2048, core_ranges=self._crs64,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )]

        # Fused 5-layer batched ctx-KV append weights & CBs
        ks_w, vs_w, kns = [], [], []
        for i in range(NL):
            p = f"layers.{i}.self_attn."
            ks_w.append(self.sd[p + "k_proj.weight"].float().T)
            vs_w.append(self.sd[p + "v_proj.weight"].float().T)
            kns.append(self.sd[p + "k_norm.weight"].float().reshape(1, 1, 1, HD))
        self._fc_lin = DraftLinBatch(dev, self.sd["fc.weight"].float().T.contiguous(), self.ckc, wdtype=self.wd, bw=8)
        self._kv_all_lin = DraftLinBatch(dev, torch.cat(ks_w + vs_w, dim=1).contiguous(), self.ckc, wdtype=self.wd, bw=8)
        self._kn_all_d = ttnn.from_torch(torch.cat(kns, dim=0).contiguous(), dtype=ttnn.bfloat16,
                                         layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=rep)
        self._cbs_app20 = [
            cb20(0, 4, ttnn.bfloat16, 2048), cb20(1, 4, ttnn.bfloat16, 2048), cb20(2, 4, ttnn.bfloat16, 2048),
            cb20(3, 4, ttnn.bfloat16, 2048), cb20(4, 1, ttnn.bfloat16, 2048), cb20(5, 4, ttnn.bfloat16, 2048),
            cb20(6, 8, ttnn.bfloat16, 2048), cb20(7, 1, ttnn.uint32, 128),
            cb20(12, 4, ttnn.float32, 4096), cb20(13, 1, ttnn.float32, 4096), cb20(14, 4, ttnn.float32, 4096),
            cb20(15, 4, ttnn.float32, 4096), cb20(16, 4, ttnn.bfloat16, 2048), cb20(17, 4, ttnn.float32, 4096),
            cb20(18, 4, ttnn.float32, 4096),
        ]

    def build_ctx_kv_one(self, taps_dev, cos_ctx, sin_ctx):
        """Build context KV [1, NKV, MAXC, HD] per layer for one stream from taps [1, 1, MAXC, 5*H]."""
        T = int(taps_dev.shape[2])
        ctx = ttnn.rms_norm(ttnn.matmul(taps_dev, self.fc, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16),
                            epsilon=EPS, weight=self.hn)
        kv = []
        for lay in self.layers:
            kv_p = ttnn.matmul(ctx, lay["kv_ctx"], compute_kernel_config=self.ckc, dtype=ttnn.bfloat16)
            k0 = ttnn.slice(kv_p, [0, 0, 0, 0], [1, 1, T, HD])
            k1 = ttnn.slice(kv_p, [0, 0, 0, HD], [1, 1, T, 2 * HD])
            v0 = ttnn.slice(kv_p, [0, 0, 0, 2 * HD], [1, 1, T, 3 * HD])
            v1 = ttnn.slice(kv_p, [0, 0, 0, 3 * HD], [1, 1, T, 4 * HD])
            k = ttnn.rms_norm(ttnn.concat([k0, k1], dim=1), epsilon=EPS, weight=lay["kn"])
            k = ttnn.experimental.rotary_embedding(k, cos_ctx, sin_ctx)
            if int(k.shape[2]) != T:
                k = ttnn.slice(k, [0, 0, 0, 0], [1, NKV, T, HD])
            v = ttnn.concat([v0, v1], dim=1)
            kv.append((k, v))
        return kv

    def append_ctx_kv_batch(self, taps_m32, cos_b, sin_b, kv_buf, pos_dev, B=4):
        """Trace-safe O(1) batched append of keep[b] committed tap rows per stream into kv_buf[0..4]."""
        assert B in (4, 8, 16), "append_ctx_kv_batch supports B in (4, 8, 16) (M=32)"
        nt_h = (int(kv_buf[0][0].shape[2]) + 31) // 32
        ctx = _fast_rmsn(self._fc_lin(taps_m32, out_mc=L1), epsilon=EPS, weight=self.hn, memory_config=L1)
        kv_all = self._kv_all_lin(ctx, out_mc=L1)
        io_a = [kv_all, cos_b, sin_b, self._kn_all_d, pos_dev, kv_buf[0][0]]
        acc_ = [v for t in io_a for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cr_a = [kv_all.buffer_address(), cos_b.buffer_address(), sin_b.buffer_address(),
                self._kn_all_d.buffer_address(), pos_dev.buffer_address()]
        rr20 = ttnn.RuntimeArgs()
        for i, c in enumerate(self._cores20):
            is_v = 1 if i >= 10 else 0
            idx = i - 10 if is_v else i
            L_, h_ = idx >> 1, idx & 1
            rr20[c.x][c.y] = [i, L_, h_, kv_buf[L_][is_v].buffer_address()]
        ct_dm = [nt_h, B] + acc_
        pd_a = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[0] + ct_dm,
                                      runtime_args=rr20, common_runtime_args=cr_a,
                                      config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_append_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[1] + ct_dm,
                                      runtime_args=rr20, common_runtime_args=cr_a,
                                      config=ttnn.WriterConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_compute.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[self._eps_bits, 10, 1],
                                      runtime_args=self._rr20, config=self._cc20),
            ],
            semaphores=[], cbs=self._cbs_app20,
        )
        ttnn.generic_op(io_a + [t for pair in kv_buf for t in pair], pd_a)

    def _qkv_rope_batch(self, qkv, cos_b, sin_b, qn, kn, k_buf, v_buf, B, block=8):
        nt_m = (B * block) // 32
        nt_h = (int(k_buf.shape[2]) + 31) // 32
        q_dr = ttnn.allocate_tensor_on_device(ttnn.Shape([B, NH, block, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, DRAM)
        io = [qkv, cos_b, sin_b, qn, kn, q_dr, k_buf, v_buf]
        acc = [v for t in io for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        cra = [t.buffer_address() for t in io]
        pd = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[0, nt_h, nt_m] + acc,
                                      runtime_args=self._rr20, common_runtime_args=cra,
                                      config=ttnn.ReaderConfigDescriptor(), defines=[("DF2_BLOCK_SZ", f"{int(block)}u")]),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_dm.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[1, nt_h, nt_m] + acc,
                                      runtime_args=self._rr20, common_runtime_args=cra,
                                      config=ttnn.WriterConfigDescriptor(), defines=[("DF2_BLOCK_SZ", f"{int(block)}u")]),
                ttnn.KernelDescriptor(kernel_source=f"{KDIR}/df2_qkv_rope_batch_compute.cpp",
                                      source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=self._crs20, compile_time_args=[self._eps_bits, 18, nt_m],
                                      runtime_args=self._rr20, config=self._cc20),
            ],
            semaphores=[], cbs=self._cbs20,
        )
        ttnn.generic_op(io, pd)
        return q_dr

    def _attn_pack(self, oc_dr, B, out_mc=None, block=8):
        M = B * block
        nt_m = M // 32
        mc = out_mc if out_mc is not None else L1
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        acc = [v for t in (oc_dr, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/df2_attn_pack_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._crs64, compile_time_args=[nt_m] + acc,
                runtime_args=self._rr64, common_runtime_args=[oc_dr.buffer_address(), out.buffer_address()],
                config=ttnn.ReaderConfigDescriptor(),
                defines=[("DF2_BLOCK_SZ", f"{int(block)}u")],
            )],
            semaphores=[], cbs=self._cbs64,
        )
        ttnn.generic_op([oc_dr, out], pd)
        return out

    def block_fwd(self, emb_in, kv_ctx, cos_b, sin_b, mask_b, B, block=8):
        """5-layer batched DFlash2 forward: emb_in [1,1,B*block,2048] -> hid [1,1,B*block,2048]."""
        M = B * block
        assert M % 32 == 0 and int(emb_in.shape[2]) == M
        # Keep intermediates in L1 for B<=16 (M<=128), DRAM for B=32 (M=256) to stay well inside L1 budget
        imc = L1 if M <= 128 else DRAM
        residual = emb_in
        for i, lay in enumerate(self.layers):
            k_ctx, v_ctx = kv_ctx[i]
            h = _fast_rmsn(residual, epsilon=EPS, weight=lay["in_norm"], memory_config=imc)
            proj = lay["akp"](h, out_mc=imc)
            h_attn = self.gconv(h, proj, lay["ab0"], side=0, out_mc=imc, block=block)
            qkv = lay["qkv"](h_attn, out_mc=imc)
            del h_attn, h

            q_dr = self._qkv_rope_batch(qkv, cos_b, sin_b, lay["qn"], lay["kn"], k_ctx, v_ctx, B, block=block)
            del qkv
            oc_dr = ttnn.transformer.scaled_dot_product_attention(
                q_dr, k_ctx, v_ctx, attn_mask=mask_b, is_causal=False, scale=SCALE,
                program_config=self._sdpa_pcfg, compute_kernel_config=self.ckc, memory_config=DRAM,
            )
            del q_dr
            oc_flat = self._attn_pack(oc_dr, B, out_mc=imc, block=block)
            del oc_dr
            attn = lay["o"](oc_flat, out_mc=imc)
            del oc_flat
            residual = self.gconv(attn, proj, lay["ab1"], side=1, res=residual, out_mc=imc, block=block)
            del attn, proj

            h = _fast_rmsn(residual, epsilon=EPS, weight=lay["post_norm"], memory_config=imc)
            mproj = lay["mkp"](h, out_mc=imc)
            h_mlp = self.gconv(h, mproj, lay["mb0"], side=0, out_mc=imc, block=block)
            g = lay["gate"](h_mlp, out_mc=imc)
            u = lay["up"](h_mlp, out_mc=imc)
            mlp = lay["down"](ttnn.multiply(g, u, memory_config=imc), out_mc=imc)
            residual = self.gconv(mlp, mproj, lay["mb1"], side=1, res=residual, out_mc=imc, block=block)
            del h, mproj, h_mlp, g, u, mlp
        return _fast_rmsn(residual, epsilon=EPS, weight=self.fn, memory_config=imc)


class FastDFlash2BatchRunner:
    """Traced batched DFlash2 drafter for B = 4, 8, 16, 32 (5 layers + batched LMH top-16 + vectorized selector walk)."""

    def __init__(self, dev, lmh, vocab_real, B=4, ckpt_path="/models/df2/model.safetensors",
                 maxc=512, wdtype="bf8", hifi=2, af=None, block=8):
        assert block in (2, 4, 8) and (B * block) % 32 == 0 and maxc % 32 == 0
        self.dev = dev
        self.lmh = lmh
        self.vocab_real = vocab_real
        self.B = B
        self.block = int(block)
        self.M = B * self.block
        self.nt_m = self.M // 32
        self.maxc = maxc
        self.TA = maxc + BLOCK  # >= maxc + 8 keeps tail tile intact
        self.af = af if af is not None else (94 if lmh.w.dtype == ttnn.bfloat4_b else 88)
        self.dft = FastDFlash2Batch(dev, ckpt_path=ckpt_path, wdtype=wdtype, hifi=hifi)

        sd = self.dft.sd
        self.pred_cb = sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16)
        self.succ_cb = sd["candidate_selector.successor_codebook"].to(torch.bfloat16)
        self._pred_u16 = self.pred_cb.view(torch.uint16).numpy()
        self._succ_u16 = self.succ_cb.view(torch.uint16).numpy()
        self.proj_w_t = sd["candidate_selector.hidden_projection.weight"].float().T.contiguous()
        self._proj_lin = DraftLinBatch(dev, self.proj_w_t, self.dft.ckc, wdtype=ttnn.bfloat16, bw=8)
        self.hproj_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.M, int(self.proj_w_t.shape[1])]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM,
        )

        self.cos_tab, self.sin_tab = df2_cos_sin(torch.arange(maxc + 64))
        self.kv_buf = [
            (ttnn.allocate_tensor_on_device(ttnn.Shape([B, NKV, self.TA, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM),
             ttnn.allocate_tensor_on_device(ttnn.Shape([B, NKV, self.TA, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM))
            for _ in range(NL)
        ]
        self.emb_d = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.cos_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.sin_b = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.M, HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self.mask_d = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, self.block, self.TA]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        # One topk buffer per 32-row tile (32 rows x 32 u32 = [vals16, ids16])
        self.topk_bufs = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
            for _ in range(self.nt_m)
        ]
        pos_w = 32 if B > 8 else 16
        self.app_pos = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, pos_w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DRAM)
        self._app_pos_h = torch.zeros(1, 1, 1, pos_w, dtype=torch.int32)
        self._taps_full = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, maxc, 5 * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, DRAM)
        self._rep = ttnn.ReplicateTensorToMesh(dev)
        self._cos_c = ttnn.from_torch(self.cos_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._sin_c = ttnn.from_torch(self.sin_tab[:maxc].view(1, 1, maxc, HD).contiguous(),
                                      dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM, mesh_mapper=self._rep)
        self._mask_h = torch.full((B, 1, self.block, self.TA), float("-inf"), dtype=torch.bfloat16)
        for rr in range(self.block):
            self._mask_h[:, 0, rr, maxc:maxc + rr + 1] = 0.0
        self._emb_h = torch.zeros(1, 1, self.M, H, dtype=torch.bfloat16)
        self._tid = None
        self._tid_block = None
        self._tid_app = None

    def load_prompt_taps_batch(self, taps_list, Ps):
        """Load B prompt tap tensors [1, 1, P_b, 5*H] (host torch) into kv_buf[0..4] & reset masks."""
        assert len(taps_list) == self.B and len(Ps) == self.B
        self._mask_h[:, :, :, :self.maxc] = float("-inf")
        k_layers = [[] for _ in range(NL)]
        v_layers = [[] for _ in range(NL)]
        for b, (th, P) in enumerate(zip(taps_list, Ps)):
            assert P <= self.maxc, (P, self.maxc)
            t_pad = torch.zeros(1, 1, self.maxc, 5 * H, dtype=torch.bfloat16)
            t_pad[:, :, :P] = th.to(torch.bfloat16)[:, :, :P]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self._taps_full
            )
            kvs = self.dft.build_ctx_kv_one(self._taps_full, self._cos_c, self._sin_c)
            for i in range(NL):
                k_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                v_h = torch.zeros(1, NKV, self.TA, HD, dtype=torch.bfloat16)
                k_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][0])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                v_h[:, :, :self.maxc] = ttnn.to_torch(ttnn.get_device_tensors(kvs[i][1])[0]).to(torch.bfloat16)[:, :, :self.maxc]
                k_layers[i].append(k_h)
                v_layers[i].append(v_h)
            del kvs
            self._mask_h[b, :, :, :P] = 0.0
        for i in range(NL):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.cat(k_layers[i], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.kv_buf[i][0],
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.cat(v_layers[i], dim=0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                self.kv_buf[i][1],
            )
        ttnn.synchronize_device(self.dev)

    def _run_block_only(self):
        imc = L1 if self.M <= 128 else DRAM
        emb_in = ttnn.to_memory_config(self.emb_d, imc)
        cb_in = ttnn.to_memory_config(self.cos_b, imc)
        sb_in = ttnn.to_memory_config(self.sin_b, imc)
        return self.dft.block_fwd(emb_in, self.kv_buf, cb_in, sb_in, self.mask_d, self.B, block=self.block)

    def _run_body(self):
        hid = self._run_block_only()
        v_loc = min(self.vocab_real, self.lmh.V)
        if self.nt_m == 1:
            self.lmh(hid, amax=self.topk_bufs[0], valid=v_loc, rows=32, topk=16, row0=0, noout=True, af=self.af)
        else:
            for tm in range(self.nt_m):
                h_sub = ttnn.slice(hid, [0, 0, tm * 32, 0], [1, 1, (tm + 1) * 32, H], memory_config=L1)
                self.lmh(h_sub, amax=self.topk_bufs[tm], valid=v_loc, rows=32, topk=16, row0=0, noout=True, af=self.af)
                del h_sub
        hp = self._proj_lin(hid, out_mc=L1)
        ttnn.copy(ttnn.to_layout(hp, ttnn.ROW_MAJOR_LAYOUT), self.hproj_out)
        del hid, hp

    def _run_append_body(self, tap_bufs):
        taps32 = ttnn.concat(tap_bufs, dim=3, memory_config=L1)
        c32 = ttnn.to_memory_config(self.cos_b, L1)
        s32 = ttnn.to_memory_config(self.sin_b, L1)
        self.dft.append_ctx_kv_batch(taps32, c32, s32, self.kv_buf, self.app_pos, B=4 if self.M > 32 else self.B)

    def warmup_and_capture(self, tap_bufs=None):
        self._run_body()
        ttnn.synchronize_device(self.dev)
        if self._tid is None:
            self._tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_body()
            ttnn.end_trace_capture(self.dev, self._tid, cq_id=0)
        if tap_bufs is not None and self.M == 32 and self._tid_app is None:
            self._app_pos_h.zero_()
            for b in range(self.B):
                self._app_pos_h[0, 0, 0, 2 * b] = 0
                self._app_pos_h[0, 0, 0, 2 * b + 1] = 1
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.app_pos
            )
            self._run_append_body(tap_bufs)
            ttnn.synchronize_device(self.dev)
            self._tid_app = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_append_body(tap_bufs)
            ttnn.end_trace_capture(self.dev, self._tid_app, cq_id=0)
            ttnn.synchronize_device(self.dev)

    def draft_batch(self, anchors, Ls, emb_table, trace=True, mask_tok=MASK_TOKEN_ID):
        """Draft 7 candidate tokens for each of B streams at positions Ls[b]."""
        m_row = emb_table[mask_tok].to(torch.bfloat16)
        cos_l, sin_l = [], []
        blk = self.block
        for b in range(self.B):
            L = int(Ls[b])
            self._emb_h[0, 0, b * blk] = emb_table[int(anchors[b])]
            self._emb_h[0, 0, b * blk + 1:(b + 1) * blk] = m_row
            cos_l.append(self.cos_tab[L:L + blk])
            sin_l.append(self.sin_tab[L:L + blk])
            self._mask_h[b, :, :, :self.maxc] = float("-inf")
            self._mask_h[b, :, :, :L] = 0.0
        cos_m = torch.cat(cos_l, dim=0).view(1, 1, self.M, HD).contiguous()
        sin_m = torch.cat(sin_l, dim=0).view(1, 1, self.M, HD).contiguous()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._emb_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.emb_d)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(cos_m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.cos_b)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(sin_m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.sin_b)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._mask_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.mask_d)
        if trace and self._tid is not None:
            ttnn.execute_trace(self.dev, self._tid, cq_id=0, blocking=True)
        else:
            self._run_body()
            ttnn.synchronize_device(self.dev)
        return self.extract_draft_tokens(anchors)

    def _run_append_body_wave(self, tap_bufs_w, cos_w, sin_w):
        taps32 = ttnn.concat(tap_bufs_w, dim=3, memory_config=L1)
        self.dft.append_ctx_kv_batch(taps32, cos_w, sin_w, self.kv_buf, self.app_pos, B=4)

    def append_ctx_batch(self, tap_bufs, L0s, keeps, trace=True):
        """Trace-captured O(1) batched append of keeps[b] (0..8) rows per stream at L0s[b]."""
        if self.M == 32:
            self._app_pos_h.zero_()
            for b in range(self.B):
                L0, kp = int(L0s[b]), int(keeps[b])
                if kp > 0:
                    assert L0 + kp <= self.maxc, (b, L0, kp, self.maxc)
                self._app_pos_h[0, 0, 0, 2 * b] = L0
                self._app_pos_h[0, 0, 0, 2 * b + 1] = kp
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.app_pos
            )
            if trace and self._tid_app is not None:
                ttnn.execute_trace(self.dev, self._tid_app, cq_id=0, blocking=False)
            else:
                self._run_append_body(tap_bufs)
        else:
            # Multi-wave append: tap_bufs can be list[W][5] of [1,1,32,H] tensors
            n_waves = self.B // 4
            for w in range(n_waves):
                b0 = w * 4
                sub_keeps = [int(keeps[b0 + j]) for j in range(4)]
                if not any(k > 0 for k in sub_keeps):
                    continue
                self._app_pos_h.zero_()
                for j in range(4):
                    L0, kp = int(L0s[b0 + j]), sub_keeps[j]
                    if kp > 0:
                        assert L0 + kp <= self.maxc, (b0 + j, L0, kp, self.maxc)
                    self._app_pos_h[0, 0, 0, 2 * j] = L0
                    self._app_pos_h[0, 0, 0, 2 * j + 1] = kp
                self._app_pos_h[0, 0, 0, 8] = b0  # b_off
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(self._app_pos_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.app_pos
                )
                tb_w = tap_bufs[w] if isinstance(tap_bufs[0], (list, tuple)) else [
                    ttnn.slice(t, [0, 0, w * 32, 0], [1, 1, (w + 1) * 32, H], memory_config=L1) for t in tap_bufs
                ]
                cos_w = ttnn.slice(self.cos_b, [0, 0, w * 32, 0], [1, 1, (w + 1) * 32, HD], memory_config=L1)
                sin_w = ttnn.slice(self.sin_b, [0, 0, w * 32, 0], [1, 1, (w + 1) * 32, HD], memory_config=L1)
                self._run_append_body_wave(tb_w, cos_w, sin_w)
                del cos_w, sin_w
        for b in range(self.B):
            L0, kp = int(L0s[b]), int(keeps[b])
            if kp > 0:
                self._mask_h[b, :, :, L0:L0 + kp] = 0.0

    def fast_walk_batch(self, ids_n, vals_n, hp_n, anchors):
        """Vectorized O(B*S*K*R) exact bf16-rounded greedy selector walk across B streams.
        ids_n: [B, 7, 16] int64, vals_n: [B, 7, 16] float32, hp_n: [B, 7, 256] float32, anchors: [B] int64."""
        B = len(anchors)
        n_draft = self.block - 1
        s_all = (self._succ_u16[ids_n].astype(np.uint32) << 16).view(np.float32)  # [B, n_draft, 16, 256]
        prev_ids = np.asarray(anchors, dtype=np.int64)
        out = np.empty((B, n_draft), dtype=np.int64)
        ar = np.arange(B)
        for e in range(n_draft):
            p_vec = (self._pred_u16[prev_ids].astype(np.uint32) << 16).view(np.float32) * hp_n[:, e, :]  # [B, 256]
            ed = (s_all[:, e] * p_vec[:, None, :]).sum(axis=2)  # [B, 16] float32
            u = ed.view(np.uint32)
            ed_bf = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
            best = np.argmax(ed_bf + vals_n[:, e], axis=1)
            prev_ids = ids_n[ar, e, best]
            out[:, e] = prev_ids
        return out.tolist()

    def extract_draft_tokens(self, anchors):
        """Read topk_bufs + hproj_out D2H (supports ND=1, ND=2, and ND=4 vocab-split!) and run vectorized walk."""
        vals_list, ids_list = [], []
        s_per_tm = 32 // self.block
        n_draft = self.block - 1
        for tm in range(self.nt_m):
            dts = ttnn.get_device_tensors(self.topk_bufs[tm])
            if len(dts) == 1:
                raw = ttnn.to_torch(dts[0]).reshape(s_per_tm, self.block, 32)[:, 1:, :]
                vals_list.append(raw[:, :, :16].view(torch.float32).numpy())
                ids_list.append(raw[:, :, 16:].to(torch.int64).numpy())
            else:
                v_parts, id_parts = [], []
                for d_i, dt_t in enumerate(dts):
                    rd = ttnn.to_torch(dt_t).view(torch.int32).numpy().view(np.uint32).reshape(s_per_tm, self.block, 32)[:, 1:, :]
                    v_parts.append(rd[:, :, :16].view(np.float32))
                    id_parts.append(rd[:, :, 16:].astype(np.int64) + d_i * self.lmh.V)
                va = np.concatenate(v_parts, axis=2)
                ia = np.concatenate(id_parts, axis=2)
                ord16 = np.argsort(-va, axis=2, kind="mergesort")[:, :, :16]
                bi = np.arange(s_per_tm)[:, None, None]
                ei = np.arange(n_draft)[None, :, None]
                vals_list.append(va[bi, ei, ord16])
                ids_list.append(ia[bi, ei, ord16])
        vals_n = np.concatenate(vals_list, axis=0)  # [B, n_draft, 16]
        ids_n = np.concatenate(ids_list, axis=0)    # [B, n_draft, 16]
        hp_n = ttnn.to_torch(ttnn.get_device_tensors(self.hproj_out)[0]).float().reshape(self.B, self.block, -1)[:, 1:, :].numpy()
        return self.fast_walk_batch(ids_n, vals_n, hp_n, anchors)
