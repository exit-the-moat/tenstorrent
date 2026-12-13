# SPDX-License-Identifier: Apache-2.0
"""Q4_DF2_FAST R=8 fused dense QSA verify (10 full-attention layers, short context p + R <= DENSE_ROWS).

Replaces 8x QSAFusedDecode (~972 us/L = 9.72 ms x10L) with ONE 5-op batched R=8 pipeline (~145 us/L = 1.45 ms x10L):
  1. qkv_dl: DramLin bf8 [2048 -> 9216] at M=8 (width-sharded L1, reuses QSAFusedDecode.qkv_dl!).
  2. attnp2 (existing kernels, 80 cores = 8 rows x 10 cores in 1 generic_op): Q/K RMSNorm + 64-dim RoPE ->
     q8_dec [1,8,16,256] DRAM, k8/v8 [1,8,2,256] L1, gpk8 [1,8,16,256] L1.
  3. kv_write_r8 (32-core race-free DM kernel): updates paged KV cache kd_p/vd_p [NB, 2, 32, 256] at p0..p0+7
     (handles both same-page and cross-page boundaries with zero RMW race, 100% trace-safe).
  4. paged_scaled_dot_product_attention_decode (batch=8, shared page table pt8, cur_pos=[p0..p0+7]).
  5. attnpo8 (8 cores) -> o_sh directly in wod.amc -> wod DramLin bf8 [4096 -> 2048] -> [1, 1, 8, 2048] L1.

Zero KV rollback copies needed on rejection: rejected positions p+keep..p+7 are simply overwritten next step.
"""
import os
import struct
import torch
import ttnn

KDIR = os.environ.get("Q4_ATTNP_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnp"))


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


class QSAStepR8:
    """Persistent device inputs for R-row QSAFusedVerify (shared across all 10 QSA layers)."""

    def __init__(self, mesh, rope_tab, R=8, dense_rows=2080):
        self.mesh = mesh
        self.R = R
        self.NB = dense_rows // 32
        self.cos_tab, self.sin_tab = rope_tab
        self.ROT = 64
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self._rep = rep
        self.curpos = ttnn.from_torch(
            torch.arange(R, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh, mesh_mapper=rep,
        )
        self.pt = ttnn.from_torch(
            torch.arange(self.NB, dtype=torch.int32).unsqueeze(0).expand(R, self.NB).contiguous(),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
        )
        self.cos64 = ttnn.from_torch(
            torch.zeros(1, R, 1, self.ROT, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, mesh_mapper=rep,
        )
        self.sin64 = ttnn.from_torch(
            torch.zeros(1, R, 1, self.ROT, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, mesh_mapper=rep,
        )
        self._cp_h = torch.zeros(R, dtype=torch.int32)
        self._c_h = torch.zeros(1, R, 1, self.ROT, dtype=torch.bfloat16)
        self._s_h = torch.zeros(1, R, 1, self.ROT, dtype=torch.bfloat16)

    def prepare(self, p0):
        R = self.R
        for r in range(R):
            self._cp_h[r] = p0 + r
        self._c_h[0, :, 0, :] = self.cos_tab[p0:p0 + R, :self.ROT].to(torch.bfloat16)
        self._s_h[0, :, 0, :] = self.sin_tab[p0:p0 + R, :self.ROT].to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._cp_h, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep),
            self.curpos,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._c_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self.cos64,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(self._s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
            self.sin64,
        )


class QSAFusedVerify:
    """R-row batched fused dense QSA verify layer (built from an existing QSAFusedDecode)."""

    def __init__(self, qf, R=8):
        self.qf = qf
        self.qsa = qsa = qf.qsa
        self.mesh = mesh = qf.mesh
        self.R = R
        self.NH, self.NKV, self.HD = qf.NH, qf.NKV, qf.HD
        self.QS = 2 if self.NH == 4 else 4
        assert self.NH in (4, 8, 16) and self.NKV in (1, 2) and self.NH % self.QS == 0 and (self.NH // self.QS) % 2 == 0 and self.HD == 256 and R <= 10
        DR = int(qsa.kd[0].shape[2])
        self.NB = DR // 32
        self.qsa_1d = False
        if os.environ.get("Q4_QSA_1D", "0") == "1" and getattr(qf, "qkv_dl", None) is not None and (int(qf.qkv_dl.w.shape[-1]) // 32) <= 110:
            w_il = ttnn.to_memory_config(qf.qkv_dl.w, ttnn.DRAM_MEMORY_CONFIG)
            nt_qkv = int(w_il.shape[-1]) // 32
            gy_q = 8
            while nt_qkv % gy_q != 0 and gy_q > 1:
                gy_q -= 1
            gx_q = nt_qkv // gy_q
            nt_wo = int(qsa.wo.shape[-1]) // 32
            if gx_q <= 11 and nt_wo <= 66 and (int(qf._H_in) // 32) % 8 == 0 and ((self.NH * 256) // 32) % 8 == 0:
                self._qkv_w1d = w_il
                self._qkv_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(gx_q, gy_q),
                    in0_block_w=8, out_subblock_h=1, out_subblock_w=1,
                    out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1,
                    fuse_batch=True, fused_activation=None, mcast_in0=True,
                )
                self._qkv_ckc = ttnn.init_device_compute_kernel_config(
                    mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                    math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
                )
                self._wo_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=ttnn.CoreCoord(11, 6),
                    in0_block_w=8, out_subblock_h=1, out_subblock_w=1,
                    out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1,
                    fuse_batch=True, fused_activation=None, mcast_in0=True,
                )
                self._wo_ckc = ttnn.init_device_compute_kernel_config(
                    mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True,
                )
                self.qsa_1d = True

        # Paged KV cache [NB, NKV, 32, 256] bf16 TILE in DRAM (synced once after prefill)
        self.kd_p = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.NB, self.NKV, 32, self.HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.vd_p = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.NB, self.NKV, 32, self.HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

        # Core geometry for attnp2 (rows y=0..R-1, cols x=0..2*QS+1: 80 cores for QS=4, 48 cores for QS=2)
        QS = self.QS
        C = ttnn.CoreCoord
        rng = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(C(x0, y0), C(x1, y1))])
        self.rq = rng(0, 0, QS - 1, R - 1)
        self.rk = rng(QS, 0, QS, R - 1)
        self.rv = rng(QS + 1, 0, QS + 1, R - 1)
        self.rg = rng(QS + 2, 0, 2 * QS + 1, R - 1)
        self.rqk = rng(0, 0, QS, R - 1)
        self.rkv = rng(QS, 0, QS + 1, R - 1)
        self.rall = rng(0, 0, 2 * QS + 1, R - 1)
        self.grid = mesh.compute_with_storage_grid_size()

        # 16*NKV-core kv_write_r8 geometry (32 cores for NKV=2, 16 cores for NKV=1)
        n_kvc = 16 * self.NKV
        self.kv_cores = [C(i % self.grid.x, i // self.grid.x) for i in range(n_kvc)]
        self.rkv_w = ttnn.num_cores_to_corerangeset(n_kvc, self.grid, True)

        # 8-core attnpo8 geometry
        self.post_cores = [C(j, 0) for j in range(8)]
        self.rpost = rng(0, 0, 7, 0)

    def sync_from_dense(self, session=0):
        """Copy dense [1, NKV, DR, 256] -> paged [NB, NKV, 32, 256] once after prefill (ND=1 or ND=2)."""
        for src, dst in ((self.qsa.kd[session], self.kd_p), (self.qsa.vd[session], self.vd_p)):
            dts = ttnn.get_device_tensors(src)
            if len(dts) == 1:
                h = ttnn.to_torch(dts[0])
                hp = h.reshape(1, self.NKV, self.NB, 32, self.HD).permute(2, 1, 3, 4, 0).squeeze(-1).contiguous()
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), dst
                )
            else:
                parts = [
                    ttnn.to_torch(dt).reshape(1, self.NKV, self.NB, 32, self.HD).permute(2, 1, 3, 4, 0).squeeze(-1).contiguous()
                    for dt in dts
                ]
                hp = torch.cat(parts, dim=0)
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)),
                    dst,
                )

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

    def _pre_r8(self, qkv, cos, sin):
        m, R, NH, NKV, QS = self.mesh, self.R, self.NH, self.NKV, self.QS
        hs = NH // QS
        q_dec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.DRAM_MEMORY_CONFIG)
        k8 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        v8 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        gpk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        kd, acc = self._kd, self._acc
        base_k = NH * 16
        base_v = base_k + NKV * 8
        src_xt = int(qkv.shape[-1]) // 32

        rq_rt, rk_rt, rv_rt, rg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        wq_rt, wk_rt, wv_rt, wg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        qa, wqa, wka, ca, sa_, oa = (
            qkv.buffer_address(), self.qf.wq.buffer_address(), self.qf.wk.buffer_address(),
            cos.buffer_address(), sin.buffer_address(), self.qf.ones.buffer_address(),
        )
        qa_o, ka_o, va_o, ga_o = q_dec.buffer_address(), k8.buffer_address(), v8.buffer_address(), gpk.buffer_address()
        for b in range(R):
            cs0 = 2 * b
            pg0 = 8 * b
            for i in range(QS):
                h0 = i * hs
                rq_rt[i][b] = [qa, wqa, ca, sa_, oa, 0, b, cs0, h0, hs]
                wq_rt[i][b] = [qa_o, pg0, h0, hs, int(i == QS - 1)]
                rg_rt[QS + 2 + i][b] = [qa, wqa, ca, sa_, oa, 0, b, cs0, h0, hs]
                wg_rt[QS + 2 + i][b] = [ga_o, pg0, h0, hs, int(i == QS - 1)]
            rk_rt[QS][b] = [qa, wka, ca, sa_, oa, base_k, b, cs0, 0, NKV]
            rv_rt[QS + 1][b] = [qa, wka, ca, sa_, oa, base_v, b, cs0, 0, NKV]
            wk_rt[QS][b] = [ka_o, pg0, 0, 0, 0]
            wv_rt[QS + 1][b] = [va_o, pg0, 0, 0, 0]

        base_acc_q = acc(qkv, self.qf.wq, cos, sin, self.qf.ones) + [src_xt]
        base_acc_k = acc(qkv, self.qf.wk, cos, sin, self.qf.ones) + [src_xt]
        kernels = [
            kd("attnp2_reader.cpp", self.rq, [0, NH, 16, 8] + base_acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
            kd("attnp2_reader.cpp", self.rk, [1, NKV, 8, 8] + base_acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
            kd("attnp2_reader.cpp", self.rv, [2, NKV, 8, 8] + base_acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
            kd("attnp2_reader.cpp", self.rg, [4, NH, 16, 8] + base_acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
            kd("attnp_compute.cpp", self.rqk, self.qf.ct, [],
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
            kd("attnp2_writer.cpp", self.rq, acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
            kd("attnp2_writer.cpp", self.rk, acc(k8), wk_rt, ttnn.WriterConfigDescriptor()),
            kd("attnp2_writer.cpp", self.rv, acc(v8), wv_rt, ttnn.WriterConfigDescriptor()),
            kd("attnp2_writer.cpp", self.rg, acc(gpk), wg_rt, ttnn.WriterConfigDescriptor()),
        ]
        sizes = {0: (8, 0), 1: (8, 0), 2: (4, 0), 3: (1, 0), 5: (12, 0), 16: (8, 0), 24: (8, 1), 25: (1, 1), 26: (8, 1), 27: (8, 1)}
        io = [qkv, self.qf.wq, self.qf.wk, self.qf.ones, cos, sin, q_dec, k8, v8, gpk]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(self.rall, sizes)))
        return q_dec, k8, v8, gpk

    def _kv_write_r8(self, k8, v8, curpos):
        acc = self._acc
        ct = [self.R, self.NKV] + acc(k8, v8, self.kd_p, self.vd_p, curpos)
        rr = ttnn.RuntimeArgs()
        ka, va, kda, vda, pa = (
            k8.buffer_address(), v8.buffer_address(),
            self.kd_p.buffer_address(), self.vd_p.buffer_address(), curpos.buffer_address(),
        )
        for cid, c in enumerate(self.kv_cores):
            rr[c.x][c.y] = [ka, va, kda, vda, pa, cid]
        cbs = [
            ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self.rkv_w,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
            ttnn.CBDescriptor(total_size=64, core_ranges=self.rkv_w,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=64)]),
        ]
        pd = ttnn.ProgramDescriptor(
            kernels=[self._kd("kv_write_r8_dm.cpp", self.rkv_w, ct, rr, ttnn.ReaderConfigDescriptor())],
            semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([k8, v8, self.kd_p, self.vd_p, curpos], pd)

    def _post_r8(self, attn, gpk, out_mc=None):
        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.R, self.NH * 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for j, c in enumerate(self.post_cores):
            rr[c.x][c.y] = [j, attn.buffer_address(), gpk.buffer_address()]
            rw[c.x][c.y] = [j, out.buffer_address()]
        kd, acc = self._kd, self._acc
        kernels = [
            kd("attnpo8_reader.cpp", self.rpost, [self.R] + acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
            kd("attnpo8_writer.cpp", self.rpost, [self.R, self.NH] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("attnpo8_compute.cpp", self.rpost, [self.R], [],
               ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        sizes = {0: (2, 0), 1: (2, 0), 2: (self.NH, 0), 3: (1, 0), 16: (2, 0)}
        ttnn.generic_op([attn, gpk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(self.rpost, sizes)))
        return out

    def __call__(self, x, step8, in_sharded=False, out_sharded=False):
        """x [1, 1, R, H] (or already in dl.amc if in_sharded=True) -> [1, 1, R, H] L1 (or wod.omc if out_sharded=True)."""
        from flash_qsa import _dense_cfg
        dl = self.qf.qkv_dl
        qsa = self.qsa
        if self.qsa_1d:
            x3 = x if len(x.shape) == 3 else ttnn.reshape(x, (1, self.R, self.qf._H_in))
            if x3.memory_config().buffer_type != ttnn.BufferType.L1:
                x3 = ttnn.to_memory_config(x3, ttnn.L1_MEMORY_CONFIG)
            qkv = ttnn.matmul(x3, self._qkv_w1d, program_config=self._qkv_pc,
                              compute_kernel_config=self._qkv_ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
        elif getattr(dl, "direct_mm", None) is not None:
            qkv = ttnn.reshape(dl(x), (1, self.R, dl.N))
        else:
            xs = x if in_sharded else ttnn.to_memory_config(ttnn.reshape(x, (1, self.R, self.qf._H_in)), dl.amc)
            qkv = ttnn.linear(xs, dl.w, program_config=dl.pcfg, memory_config=dl.omc, compute_kernel_config=dl.ckc)
        q_dec, k8, v8, gpk = self._pre_r8(qkv, step8.cos64, step8.sin64)
        self._kv_write_r8(k8, v8, step8.curpos)
        attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_dec, self.kd_p, self.vd_p, page_table_tensor=step8.pt, cur_pos_tensor=step8.curpos,
            scale=qsa.scale, program_config=_dense_cfg(),
        )
        if self.qsa_1d:
            o_in = ttnn.reshape(self._post_r8(attn, gpk), (1, self.R, self.NH * 256))
            y = ttnn.matmul(o_in, qsa.wo, program_config=self._wo_pc,
                            compute_kernel_config=self._wo_ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
            return ttnn.reshape(y, (1, 1, self.R, self.qf._H_in))
        if qsa.wod is not None:
            if getattr(qsa.wod, "direct_mm", None) is not None:
                y = qsa.wod(self._post_r8(attn, gpk))
                return y if not out_sharded else ttnn.to_memory_config(y, qsa.wod.omc)
            o_sh = self._post_r8(attn, gpk, out_mc=qsa.wod.amc)
            y = ttnn.linear(o_sh, qsa.wod.w, program_config=qsa.wod.pcfg, memory_config=qsa.wod.omc,
                            compute_kernel_config=qsa.wod.ckc)
            if out_sharded:
                return y
            y = ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)
            return ttnn.reshape(y, (1, 1, self.R, self.qf._H_in))
        o_in = ttnn.reshape(self._post_r8(attn, gpk), (1, 1, self.R, self.NH * 256))
        return qsa.mm(o_in, qsa.wo, compute_kernel_config=qsa.ckc)
