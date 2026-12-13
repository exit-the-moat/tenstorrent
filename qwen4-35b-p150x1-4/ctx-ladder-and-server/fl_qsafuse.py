# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Q4_QSA_FUSE (default off): fused short-context dense QSA decode for Qwen4-35B-A3B (16 Q / 2 KV heads, HD=256, ROT=64).

Replaces the ~55-op per-layer QSA decode chain (4 separate q/k/v/i matmuls, norms, _rope_hf_qk, _rope1, indexer ring/
pooled/kc/kv updates, _dense_write, reshape+gate multiply) with 7 ops per layer:
  1. qkv_dram: concatenated [wq | wk | wv] ([2048, 9216], BFP8) as ONE DRAM-sharded DramLin (16 cores), keeping output
     width-sharded in L1 (no resharding).
  2. attnp2 (kernels/attnp/attnp2_reader.cpp, attnp_compute.cpp, attnp2_writer.cpp; from Episode 2 qwen38): ONE 10-core
     program (QS=4 cores for Q, 4 for gate, 1 for K, 1 for V) reading directly from width-sharded qkv, computing fp32
     Q/K RMSNorm + 64-dim partial rotary, outputting q_dec [1,1,16,256] DRAM, height-sharded L1 k_sh/v_sh on core (0,0),
     and packed gate [1,1,16,256] L1.
  3-4. paged_update_cache(kd, k_sh, curpos) + paged_update_cache(vd, v_sh, curpos).
  5. scaled_dot_product_attention_decode(q_dec, kd, vd, curpos).
  6. attnpo (kernels/attnp/attnpo_*.cpp): ONE 8-core program computing attn * sigmoid(gate) and unpacking directly into
     wod.amc (width-sharded L1 input of wo DramLin, skipping resharding).
  7. wod linear (DRAM-sharded BFP8 wo [4096, 2048]) -> L1 interleaved output.

Short-context (p + 1 <= 2052, Q4_DENSE_SDPA=1) only: skips the unused sparse indexer and sparse KV slab writes.
"""
import os
import struct
import torch
import ttnn

from fl_dram import DramLin, _WOCKC

KDIR = os.environ.get("Q4_ATTNP_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnp"))


def enabled():
    return os.environ.get("Q4_QSA_FUSE", "0") == "1"


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _cb(crs, sizes):
    return [
        ttnn.CBDescriptor(
            total_size=(4096 if f32 else 2048) * n,
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=i,
                    data_format=ttnn.float32 if f32 else ttnn.bfloat16,
                    page_size=4096 if f32 else 2048,
                )
            ],
        )
        for i, (n, f32) in sizes.items()
    ]


def _qkv_ckc():
    fid = os.environ.get("Q4_QSA_QKV_FID", "LoFi")
    if fid == "LoFi":
        return _WOCKC
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True, packer_l1_acc=True
    )


class QSAFusedDecode:
    """One fused QSA short-context decode layer (build before any trace capture)."""

    def __init__(self, qsa, qs=4, ncore=16, layer_idx=None):
        self.qsa = qsa
        self.mesh = mesh = qsa.dev
        self.NH, self.NKV, self.HD = qsa.nh, qsa.nkv, 256
        self.QS = qs
        assert qsa.kv_fmt == "bf16", "Q4_QSA_FUSE requires bf16 dense KV cache"
        assert self.NH <= 16 and self.NH % qs == 0 and (self.NH // qs) % 2 == 0, (self.NH, qs)
        assert self.NKV <= 32

        # Concat [wq | wk | wv] -> DramLin (bf8) OR bsfp4 GqbLin when Q4_QSA_BSFP4=1 (opt-in, default OFF)
        H_in = int(qsa.wq.shape[-2])
        N_qkv = int(qsa.wq.shape[-1]) + int(qsa.wk.shape[-1]) + int(qsa.wv.shape[-1])
        grid = mesh.compute_with_storage_grid_size()
        self._ncore = ncore
        self.qkv_dl = None
        self.qkv_gqb = None
        if os.environ.get("Q4_QSA_BSFP4", "0") == "1" and layer_idx is not None:
            import fl_gqb
            name = f"qsa_qkv_L{layer_idx:02d}.N{N_qkv}.K{H_in}"
            d_cache = fl_gqb.QSA_CACHE / name
            if not ((d_cache / "ok.json").exists() and (d_cache / "codes.npy").exists() and (d_cache / "scales.npy").exists()):
                from flash_card import hf, PFX
                sa = f"{PFX}layers.{layer_idx}.self_attn."
                sd = hf([sa + "q_proj.weight", sa + "k_proj.weight", sa + "v_proj.weight"])
                wnk = torch.cat([sd[sa + "q_proj.weight"].float(), sd[sa + "k_proj.weight"].float(),
                                 sd[sa + "v_proj.weight"].float()], dim=0).contiguous()
            else:
                wnk = torch.empty((N_qkv, H_in), dtype=torch.float32)  # unused; cached on NVMe
            self.qkv_gqb = fl_gqb.make_qsa_qkv(mesh, layer_idx, wnk)
        else:
            w_cat = ttnn.concat([qsa.wq, qsa.wk, qsa.wv], dim=-1)
            self.qkv_dl = DramLin(w_cat, H_in, N_qkv, _qkv_ckc(), ncore=ncore)
            ttnn.deallocate(w_cat)
            # Align DramLin omc to tt-metal's computed row-wise CoreRangeSet (eliminates matmul mem-config warning)
            crs_nc = ttnn.num_cores_to_corerangeset(ncore, grid, True)
            self.qkv_dl.omc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(crs_nc, (32, N_qkv // ncore), ttnn.ShardOrientation.ROW_MAJOR),
            )
        if qsa.wod is not None:
            wod_nc = 16
            crs_w = ttnn.num_cores_to_corerangeset(wod_nc, grid, True)
            qsa.wod.omc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(crs_w, (32, qsa.wod.N // wod_nc), ttnn.ShardOrientation.ROW_MAJOR),
            )

        def up(t):
            return ttnn.from_torch(
                t.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

        qn = ttnn.to_torch(ttnn.get_device_tensors(qsa.qn)[0]).float().flatten()[:256].reshape(1, 1, 256)
        kn = ttnn.to_torch(ttnn.get_device_tensors(qsa.kn)[0]).float().flatten()[:256].reshape(1, 1, 256)
        self.wq = up(qn)
        self.wk = up(kn)
        self.ones = up(torch.ones(32, 32))
        self.ct = [_bits(1.0 / 256), _bits(1e-6)]

        C = ttnn.CoreCoord
        assert 2 * qs + 3 <= grid.x, (qs, grid)
        self.q_cores = [C(1 + i, 0) for i in range(qs)]
        self.ck = C(1 + qs, 0)
        self.cv = C(2 + qs, 0)
        self.g_cores = [C(3 + qs + i, 0) for i in range(qs)]
        rng = lambda a, b: ttnn.CoreRangeSet([ttnn.CoreRange(a, b)])
        self.rq = rng(self.q_cores[0], self.q_cores[-1])
        self.rk = rng(self.ck, self.ck)
        self.rv = rng(self.cv, self.cv)
        self.rg = rng(self.g_cores[0], self.g_cores[-1])
        self.rqk = rng(self.q_cores[0], self.ck)
        self.rkv = rng(self.ck, self.cv)
        self.rall = rng(self.q_cores[0], self.g_cores[-1])
        shard = ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(0, 0))}), [32, 256], ttnn.ShardOrientation.ROW_MAJOR)
        self.kv_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.post_cores = [C(j, 1) for j in range(8)]
        self.rpost = rng(self.post_cores[0], self.post_cores[-1])
        self._H_in = H_in

    @staticmethod
    def _acc(*ts):
        return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    @staticmethod
    def _kd(src, crs, ct, rt, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )

    def _pre(self, qkv, cos, sin, kd=None, vd=None, curpos=None):
        m, NH, NKV, QS = self.mesh, self.NH, self.NKV, self.QS
        hs = NH // QS
        fuse_kv = (kd is not None and vd is not None and curpos is not None)
        q_dec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.DRAM_MEMORY_CONFIG)
        k_sh = None if fuse_kv else ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, self.kv_mc)
        v_sh = None if fuse_kv else ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, self.kv_mc)
        gate = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        kd_fn, acc = self._kd, self._acc
        base_k = NH * 16
        base_v = base_k + NKV * 8
        src_xt = int(qkv.shape[-1]) // 32

        rq_rt, rk_rt, rv_rt, rg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        wq_rt, wkv_rt, wg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        qa, wqa, wka, ca, sa_, oa = (
            qkv.buffer_address(), self.wq.buffer_address(), self.wk.buffer_address(),
            cos.buffer_address(), sin.buffer_address(), self.ones.buffer_address(),
        )
        for i, c in enumerate(self.q_cores):
            h0 = i * hs
            rq_rt[c.x][c.y] = [qa, wqa, ca, sa_, oa, 0, 0, 0, h0, hs]
            wq_rt[c.x][c.y] = [q_dec.buffer_address(), 0, h0, hs, int(i == QS - 1)]
        for i, c in enumerate(self.g_cores):
            h0 = i * hs
            rg_rt[c.x][c.y] = [qa, wqa, ca, sa_, oa, 0, 0, 0, h0, hs]
            wg_rt[c.x][c.y] = [gate.buffer_address(), 0, h0, hs, int(i == QS - 1)]
        rk_rt[self.ck.x][self.ck.y] = [qa, wka, ca, sa_, oa, base_k, 0, 0, 0, NKV]
        rv_rt[self.cv.x][self.cv.y] = [qa, wka, ca, sa_, oa, base_v, 0, 0, 0, NKV]
        if fuse_kv:
            wkv_rt[self.ck.x][self.ck.y] = [kd.buffer_address(), curpos.buffer_address()]
            wkv_rt[self.cv.x][self.cv.y] = [vd.buffer_address(), curpos.buffer_address()]
        else:
            wkv_rt[self.ck.x][self.ck.y] = [k_sh.buffer_address(), 0, 0, 0, 0]
            wkv_rt[self.cv.x][self.cv.y] = [v_sh.buffer_address(), 0, 0, 0, 0]

        base_acc_q = acc(qkv, self.wq, cos, sin, self.ones) + [src_xt]
        base_acc_k = acc(qkv, self.wk, cos, sin, self.ones) + [src_xt]
        if fuse_kv:
            nt_row = int(kd.shape[-2]) // 32
            wkv_kern = kd_fn("attnp2_kv_writer.cpp", self.rkv, [NKV, nt_row] + acc(kd, curpos), wkv_rt, ttnn.WriterConfigDescriptor())
        else:
            wkv_kern = kd_fn("attnp2_writer.cpp", self.rkv, acc(k_sh), wkv_rt, ttnn.WriterConfigDescriptor())
        kernels = [
            kd_fn("attnp2_reader.cpp", self.rq, [0, NH, 16, 8] + base_acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
            kd_fn("attnp2_reader.cpp", self.rk, [1, NKV, 8, 8] + base_acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
            kd_fn("attnp2_reader.cpp", self.rv, [2, NKV, 8, 8] + base_acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
            kd_fn("attnp2_reader.cpp", self.rg, [4, NH, 16, 8] + base_acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
            kd_fn("attnp_compute.cpp", self.rqk, self.ct, [],
                  ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
            kd_fn("attnp2_writer.cpp", self.rq, acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
            wkv_kern,
            kd_fn("attnp2_writer.cpp", self.rg, acc(gate), wg_rt, ttnn.WriterConfigDescriptor()),
        ]
        sizes = {0: (8, 0), 1: (8, 0), 2: (4, 0), 3: (1, 0), 5: (12, 0), 16: (8, 0), 24: (8, 1), 25: (1, 1), 26: (8, 1), 27: (8, 1)}
        cbs = _cb(self.rall, sizes)
        if fuse_kv:
            cbs += [
                ttnn.CBDescriptor(total_size=2048 * NKV * 8, core_ranges=self.rkv,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.bfloat16, page_size=2048)]),
                ttnn.CBDescriptor(total_size=64, core_ranges=self.rkv,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=18, data_format=ttnn.uint32, page_size=64)]),
            ]
            io = [qkv, self.wq, self.wk, self.ones, cos, sin, curpos, q_dec, kd, vd, gate]
        else:
            io = [qkv, self.wq, self.wk, self.ones, cos, sin, q_dec, k_sh, v_sh, gate]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return q_dec, k_sh, v_sh, gate

    def _post(self, attn, gpk, out_mc=None):
        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.NH * 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for j, c in enumerate(self.post_cores):
            rr[c.x][c.y] = [j, attn.buffer_address(), gpk.buffer_address()]
            rw[c.x][c.y] = [j, out.buffer_address()]
        kd, acc = self._kd, self._acc
        kernels = [
            kd("attnpo_reader.cpp", self.rpost, acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
            kd("attnpo_writer.cpp", self.rpost, [self.NH] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("attnpo_compute.cpp", self.rpost, [], [],
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        sizes = {0: (1, 0), 1: (1, 0), 2: (self.NH, 0), 3: (1, 0), 16: (1, 0)}
        ttnn.generic_op([attn, gpk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(self.rpost, sizes)))
        return out

    def ensure_qkv_dl(self):
        """Lazily build DramLin [wq|wk|wv] when Q4_QSA_BSFP4=1 is co-resident with M=8 DFlash2 verify."""
        if self.qkv_dl is not None:
            return self.qkv_dl
        qsa = self.qsa
        H_in = int(qsa.wq.shape[-2])
        N_qkv = int(qsa.wq.shape[-1]) + int(qsa.wk.shape[-1]) + int(qsa.wv.shape[-1])
        grid = self.mesh.compute_with_storage_grid_size()
        w_cat = ttnn.concat([qsa.wq, qsa.wk, qsa.wv], dim=-1)
        self.qkv_dl = DramLin(w_cat, H_in, N_qkv, _qkv_ckc(), ncore=self._ncore)
        ttnn.deallocate(w_cat)
        crs_nc = ttnn.num_cores_to_corerangeset(self._ncore, grid, True)
        self.qkv_dl.omc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs_nc, (32, N_qkv // self._ncore), ttnn.ShardOrientation.ROW_MAJOR),
        )
        return self.qkv_dl

    def __call__(self, x, session, step):
        """x [1,1,1,H] -> [1,1,1,H] (L1 interleaved or sharded when Q4_HC2_SHARD_MO=1)."""
        from flash_qsa import _dense_cfg
        qsa = self.qsa
        if self.qkv_gqb is not None:
            qkv = self.qkv_gqb(x)
        else:
            dl = self.qkv_dl
            xs = ttnn.to_memory_config(ttnn.reshape(x, (1, 1, self._H_in)), dl.amc)
            qkv = ttnn.linear(xs, dl.w, program_config=dl.pcfg, memory_config=dl.omc, compute_kernel_config=dl.ckc)
        if os.environ.get("Q4_QSA_KVWRITE", "0") == "1":
            q_dec, _, _, gpk = self._pre(qkv, step.cos64, step.sin64, kd=qsa.kd[session], vd=qsa.vd[session], curpos=step.curpos)
        else:
            q_dec, k_sh, v_sh, gpk = self._pre(qkv, step.cos64, step.sin64)
            ttnn.experimental.paged_update_cache(qsa.kd[session], k_sh, update_idxs_tensor=step.curpos)
            ttnn.experimental.paged_update_cache(qsa.vd[session], v_sh, update_idxs_tensor=step.curpos)
        attn = ttnn.transformer.scaled_dot_product_attention_decode(
            q_dec, qsa.kd[session], qsa.vd[session], cur_pos_tensor=step.curpos, scale=qsa.scale,
            program_config=_dense_cfg(),
        )
        if qsa.wod is not None:
            o_sh = self._post(attn, gpk, out_mc=qsa.wod.amc)
            y = ttnn.linear(o_sh, qsa.wod.w, program_config=qsa.wod.pcfg, memory_config=qsa.wod.omc,
                            compute_kernel_config=qsa.wod.ckc)
            if os.environ.get("Q4_HC2_SHARD_MO", "0") == "1" and os.environ.get("Q4_HCFUSE2_INJ", "0") == "1":
                return y
            y = ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)
            return ttnn.reshape(y, (1, 1, 1, self._H_in))
        o_in = ttnn.reshape(self._post(attn, gpk), (1, 1, 1, self.NH * 256))
        return qsa.mm(o_in, qsa.wo, compute_kernel_config=qsa.ckc)


def build_all(model):
    """Build QSAFusedDecode for every full_attention layer (before trace capture)."""
    import flash_qsa as fq
    assert fq.DENSE_SDPA, "Q4_QSA_FUSE requires Q4_DENSE_SDPA=1"
    qs = int(os.environ.get("Q4_QSA_FUSE_QS", "4"))
    qkv_tag = "bsfp4 GqbLin" if os.environ.get("Q4_QSA_BSFP4", "0") == "1" else "DramLin"
    n = 0
    for lay in model.layers:
        if lay.get("type") == "full_attention" and "mix" in lay and getattr(lay["mix"], "qsafuse", None) is None:
            lay["mix"].qsafuse = QSAFusedDecode(lay["mix"], qs=qs, layer_idx=lay.get("L"))
            n += 1
    print(f"[LEVER QSA_FUSE active] fused dense QSA ({qkv_tag} qkv + attnp2 qs={qs} + attnpo -> wod), {n} layers", flush=True)
    return n
