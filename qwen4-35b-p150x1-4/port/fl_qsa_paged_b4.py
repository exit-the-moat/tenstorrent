# SPDX-License-Identifier: Apache-2.0
"""Q4_PAGED_B4=1 (default OFF): Batched B-stream x R-token (e.g. B=4 x R=8 = 32 rows = 1 exact Tensix tile!)
QSA verify layer backed by a global shared PagedKVPool.

Pipeline per QSA layer (10 layers):
  1. qkv_dl: DramLin bf8 [2048 -> 9216] at M = B*R = 32 (1 exact M-tile -> ZERO extra weight traffic vs M=8!).
  2. _pre_batched: existing 80-core attnp2 kernel run in R-row waves writing into unified
     q_dec [1, M, NH, 256] DRAM, k_m/v_m [1, M, NKV, 256] L1, gpk_m [1, M, NH, 256] L1.
  3. kv_write_paged_b4 (64-core race-free DM kernel, common_runtime_args): writes B x R K/V rows
     directly into global shared DevicePagedKVPool k_pool/v_pool [num_blocks, NKV, block_size, 256]
     using write_plan [1, 1, 1, B*4] ({p0, phys_blk0, phys_blk1, valid}).
  4. ttnn.transformer.paged_scaled_dot_product_attention_decode(
         q_dec, k_pool, v_pool, page_table_tensor=pt, cur_pos_tensor=curpos, ...) over batch = B*R = 32!
  5. attnpo32 (8-core single call, R=32) -> wod.amc -> wod DramLin bf8 [4096 -> 2048] -> [1, 1, M, 2048] L1.
"""
import os
import torch

KDIR = os.environ.get("Q4_ATTNP_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnp"))
ENABLED = os.environ.get("Q4_PAGED_B4", "0") == "1"


def _cb(crs, sizes):
    import ttnn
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


class QSAPagedStepB4:
    """Persistent trace-safe device step buffers shared by all 10 QSA layers for B streams x R draft tokens."""

    def __init__(self, mesh, rope_tab, B=4, R=8, max_blocks_per_seq=64):
        import ttnn
        assert 1 <= B * R <= 32, f"B*R={B*R} must fit in 1 Tensix tile (<= 32)"
        assert max_blocks_per_seq % 32 == 0
        self.mesh = mesh
        self.B = B
        self.R = R
        self.M = B * R
        self.max_blocks_per_seq = max_blocks_per_seq
        self.cos_tab, self.sin_tab = rope_tab
        self.ROT = 64

        RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.curpos = ttnn.from_torch(torch.zeros(self.M, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=mesh, mesh_mapper=self._rep)
        self.pt = ttnn.from_torch(
            torch.zeros(self.M, max_blocks_per_seq, dtype=torch.int32), dtype=ttnn.int32, layout=RM, device=mesh, mesh_mapper=self._rep
        )
        # Single contiguous page [1, 1, 1, B * 4] int32 (64 B for B=4)
        self.write_plan = ttnn.from_torch(
            torch.zeros(1, 1, 1, B * 4, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=mesh, mesh_mapper=self._rep
        )
        self.cos64 = ttnn.from_torch(
            torch.zeros(1, self.M, 1, self.ROT, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE, device=mesh, mesh_mapper=self._rep
        )
        self.sin64 = ttnn.from_torch(
            torch.zeros(1, self.M, 1, self.ROT, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE, device=mesh, mesh_mapper=self._rep
        )
        self._c_h = torch.zeros(1, self.M, 1, self.ROT, dtype=torch.bfloat16)
        self._s_h = torch.zeros(1, self.M, 1, self.ROT, dtype=torch.bfloat16)

    def prepare(self, page_table: torch.Tensor, cur_pos: torch.Tensor, write_plan: torch.Tensor):
        """Upload per-step page_table [M, max_blocks], cur_pos [M], write_plan [B, 4], and RoPE tables."""
        import ttnn
        RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        assert tuple(page_table.shape) == (self.M, self.max_blocks_per_seq)
        assert tuple(cur_pos.shape) == (self.M,)
        assert tuple(write_plan.shape) == (self.B, 4)

        for idx in range(self.M):
            p = int(cur_pos[idx])
            self._c_h[0, idx, 0, :] = self.cos_tab[p, :self.ROT].to(torch.bfloat16)
            self._s_h[0, idx, 0, :] = self.sin_tab[p, :self.ROT].to(torch.bfloat16)

        ttnn.copy_host_to_device_tensor(ttnn.from_torch(cur_pos.contiguous(), dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep), self.curpos)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(page_table.contiguous(), dtype=ttnn.int32, layout=RM, mesh_mapper=self._rep), self.pt)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(write_plan.reshape(1, 1, 1, self.B * 4).contiguous(), dtype=ttnn.uint32, layout=RM, mesh_mapper=self._rep),
            self.write_plan,
        )
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._c_h, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.cos64)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._s_h, dtype=ttnn.bfloat16, layout=TILE, mesh_mapper=self._rep), self.sin64)


class QSAPagedVerifyB4:
    """B-stream x R-token batched QSA verify layer backed by global DevicePagedKVPool."""

    def __init__(self, qf, k_pool, v_pool, B=4, R=8, block_size=64):
        import ttnn
        if qf.qkv_dl is None:
            qf.ensure_qkv_dl()
        self.qf = qf
        self.qsa = qf.qsa
        self.mesh = mesh = qf.mesh
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.B = B
        self.R = R
        self.M = B * R
        self.block_size = block_size
        self.NH, self.NKV, self.HD = qf.NH, qf.NKV, qf.HD
        self.QS = min(4, max(1, self.NH // 2))
        assert self.HD == 256 and self.NKV in (1, 2) and 1 <= self.M <= 32 and block_size % 32 == 0
        assert self.NH % self.QS == 0 and (self.NH // self.QS) >= 2, (self.NH, self.QS)

        C = ttnn.CoreCoord
        rng = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(C(x0, y0), C(x1, y1))])
        self.grid = mesh.compute_with_storage_grid_size()
        self.sdpa_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=0,
            k_chunk_size=128,
            exp_approx_mode=False,
        )

        # 80-core attnp2 wave geometry (when M == 32, always run 4 waves x 8 rows across all 80 cores!)
        self.pre_r = 8 if self.M == 32 else R
        self.pre_w = 4 if self.M == 32 else B
        self.rq = rng(0, 0, self.QS - 1, self.pre_r - 1)
        self.rk = rng(self.QS, 0, self.QS, self.pre_r - 1)
        self.rv = rng(self.QS + 1, 0, self.QS + 1, self.pre_r - 1)
        self.rg = rng(self.QS + 2, 0, 2 * self.QS + 1, self.pre_r - 1)
        self.rqk = rng(0, 0, self.QS, self.pre_r - 1)
        self.rall = rng(0, 0, 2 * self.QS + 1, self.pre_r - 1)

        # Batched paged KV writer geometry: 64 cores (ND=1: 2 streams/core; ND=2: 1 stream/core)
        self.kv_is_bf8 = (k_pool.dtype == ttnn.bfloat8_b)
        b_split = min(B, 2 if self.NKV == 2 else 4)
        self.kv_ncores = 2 * self.NKV * 8 * b_split
        self.kv_cores = [C(i % self.grid.x, i // self.grid.x) for i in range(self.kv_ncores)]
        self.rkv_w = ttnn.num_cores_to_corerangeset(self.kv_ncores, self.grid, True)
        self._kv_rta = ttnn.RuntimeArgs()
        self._kv_crt = ttnn.RuntimeArgs()
        per_b = (B + b_split - 1) // b_split
        idx = 0
        for bs_i in range(b_split):
            b0 = bs_i * per_b
            b1 = min(B, b0 + per_b)
            for is_v in range(2):
                for h in range(self.NKV):
                    for j in range(8):
                        c = self.kv_cores[idx]
                        self._kv_rta[c.x][c.y] = [is_v, h, j, b0, b1]
                        self._kv_crt[c.x][c.y] = [b0, b1]
                        idx += 1

        # Post-SDPA geometry: 64 cores (4 row-chunks x 2 head-groups x 8 col-tiles) when M==32 & NH==16; else 8 cores
        self.use_post_fast = (self.M == 32 and self.NH % 8 == 0 and self.NH >= 8)
        if self.use_post_fast:
            self.post_hgrp = self.NH // 8
            self.post_ncores = 4 * self.post_hgrp * 8
            self.post_cores = [C(i % self.grid.x, i // self.grid.x) for i in range(self.post_ncores)]
            self.rpost = ttnn.num_cores_to_corerangeset(self.post_ncores, self.grid, True)
        else:
            self.post_cores = [C(j, 0) for j in range(8)]
            self.rpost = rng(0, 0, 7, 0)

    @staticmethod
    def _acc(*ts):
        import ttnn
        return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    @staticmethod
    def _kd(src, crs, ct, rt, cfg, cra=None):
        import ttnn
        kw = dict(
            kernel_source=f"{KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )
        if cra is not None:
            kw["common_runtime_args"] = cra
        return ttnn.KernelDescriptor(**kw)

    def _pre_batched(self, qkv, cos, sin):
        import ttnn
        m, B, R, M, NH, NKV, QS = self.mesh, self.B, self.R, self.M, self.NH, self.NKV, self.QS
        hs = NH // QS
        q_dec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.DRAM_MEMORY_CONFIG)
        km = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        vm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, NKV, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)
        gpkm = ttnn.allocate_tensor_on_device(ttnn.Shape([1, M, NH, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, m, ttnn.L1_MEMORY_CONFIG)

        kd, acc = self._kd, self._acc
        base_k = NH * 16
        base_v = base_k + NKV * 8
        src_xt = int(qkv.shape[-1]) // 32
        qa, wqa, wka, ca, sa_, oa = (
            qkv.buffer_address(), self.qf.wq.buffer_address(), self.qf.wk.buffer_address(),
            cos.buffer_address(), sin.buffer_address(), self.qf.ones.buffer_address(),
        )
        qa_o, ka_o, va_o, ga_o = q_dec.buffer_address(), km.buffer_address(), vm.buffer_address(), gpkm.buffer_address()
        base_acc_q = acc(qkv, self.qf.wq, cos, sin, self.qf.ones) + [src_xt]
        base_acc_k = acc(qkv, self.qf.wk, cos, sin, self.qf.ones) + [src_xt]
        sizes = {0: (8, 0), 1: (8, 0), 2: (4, 0), 3: (1, 0), 5: (12, 0), 16: (8, 0), 24: (8, 1), 25: (1, 1), 26: (8, 1), 27: (8, 1)}
        io = [qkv, self.qf.wq, self.qf.wk, self.qf.ones, cos, sin, q_dec, km, vm, gpkm]

        for wi in range(self.pre_w):
            rq_rt, rk_rt, rv_rt, rg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            wq_rt, wk_rt, wv_rt, wg_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for r in range(self.pre_r):
                srow = wi * self.pre_r + r
                cs0 = 2 * srow
                pg0 = 8 * srow
                for i in range(QS):
                    h0 = i * hs
                    rq_rt[i][r] = [qa, wqa, ca, sa_, oa, 0, srow, cs0, h0, hs]
                    wq_rt[i][r] = [qa_o, pg0, h0, hs, int(i == QS - 1)]
                    rg_rt[QS + 2 + i][r] = [qa, wqa, ca, sa_, oa, 0, srow, cs0, h0, hs]
                    wg_rt[QS + 2 + i][r] = [ga_o, pg0, h0, hs, int(i == QS - 1)]
                rk_rt[QS][r] = [qa, wka, ca, sa_, oa, base_k, srow, cs0, 0, NKV]
                rv_rt[QS + 1][r] = [qa, wka, ca, sa_, oa, base_v, srow, cs0, 0, NKV]
                wk_rt[QS][r] = [ka_o, pg0, 0, 0, 0]
                wv_rt[QS + 1][r] = [va_o, pg0, 0, 0, 0]

            kernels = [
                kd("attnp2_reader.cpp", self.rq, [0, NH, 16, 8] + base_acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
                kd("attnp2_reader.cpp", self.rk, [1, NKV, 8, 8] + base_acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
                kd("attnp2_reader.cpp", self.rv, [2, NKV, 8, 8] + base_acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
                kd("attnp2_reader.cpp", self.rg, [4, NH, 16, 8] + base_acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
                kd("attnp_compute.cpp", self.rqk, self.qf.ct, [],
                   ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
                kd("attnp2_writer.cpp", self.rq, acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
                kd("attnp2_writer.cpp", self.rk, acc(km), wk_rt, ttnn.WriterConfigDescriptor()),
                kd("attnp2_writer.cpp", self.rv, acc(vm), wv_rt, ttnn.WriterConfigDescriptor()),
                kd("attnp2_writer.cpp", self.rg, acc(gpkm), wg_rt, ttnn.WriterConfigDescriptor()),
            ]
            ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(self.rall, sizes)))
        return q_dec, km, vm, gpkm

    def _kv_write_paged_b4(self, km, vm, write_plan):
        import ttnn
        cra = [
            km.buffer_address(), vm.buffer_address(),
            self.k_pool.buffer_address(), self.v_pool.buffer_address(),
            write_plan.buffer_address(),
        ]
        plan_b = max(64, self.B * 16)
        if self.kv_is_bf8:
            acc5 = self._acc(km, vm, self.k_pool, self.v_pool, write_plan)
            ct0 = [0, self.B, self.R, self.NKV, self.block_size] + acc5
            ct1 = [1, self.B, self.R, self.NKV, self.block_size] + acc5
            cbs = [
                ttnn.CBDescriptor(total_size=2 * 1088, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat8_b, page_size=1088)]),
                ttnn.CBDescriptor(total_size=plan_b, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=plan_b)]),
                ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)]),
                ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=2048)]),
                ttnn.CBDescriptor(total_size=plan_b, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.uint32, page_size=plan_b)]),
                ttnn.CBDescriptor(total_size=2 * 1088, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat8_b, page_size=1088)]),
            ]
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False)
            pd = ttnn.ProgramDescriptor(
                kernels=[
                    self._kd("kv_write_paged_b4_bf8_dm.cpp", self.rkv_w, ct0, self._kv_rta, ttnn.ReaderConfigDescriptor(), cra=cra),
                    self._kd("kv_write_paged_b4_bf8_dm.cpp", self.rkv_w, ct1, self._kv_rta, ttnn.WriterConfigDescriptor(), cra=cra),
                    self._kd("kv_write_paged_b4_bf8_compute.cpp", self.rkv_w, [], self._kv_crt, cc),
                ],
                semaphores=[], cbs=cbs,
            )
        else:
            ct = [self.B, self.R, self.NKV, self.block_size] + self._acc(km, vm, self.k_pool, self.v_pool, write_plan)
            cbs = [
                ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
                ttnn.CBDescriptor(total_size=plan_b, core_ranges=self.rkv_w,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=plan_b)]),
            ]
            pd = ttnn.ProgramDescriptor(
                kernels=[self._kd("kv_write_paged_b4_dm.cpp", self.rkv_w, ct, self._kv_rta, ttnn.ReaderConfigDescriptor(), cra=cra)],
                semaphores=[], cbs=cbs,
            )
        ttnn.generic_op([km, vm, self.k_pool, self.v_pool, write_plan], pd)

    def _post_m32(self, attn, gpkm, out_mc=None):
        import ttnn
        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.M, self.NH * 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        kd, acc = self._kd, self._acc
        if self.use_post_fast:
            aa, ga, oa = attn.buffer_address(), gpkm.buffer_address(), out.buffer_address()
            idx = 0
            for rg in range(4):
                r0 = rg * 8
                for hg in range(self.post_hgrp):
                    h0 = hg * 8
                    for j in range(8):
                        c = self.post_cores[idx]
                        rr[c.x][c.y] = [j, r0, aa, ga]
                        rw[c.x][c.y] = [j, r0, h0, oa]
                        idx += 1
            kernels = [
                kd("attnpo32_fast_reader.cpp", self.rpost, [8] + acc(attn, gpkm), rr, ttnn.ReaderConfigDescriptor()),
                kd("attnpo32_fast_writer.cpp", self.rpost, [8, 8] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                kd("attnpo8_compute.cpp", self.rpost, [8], [],
                   ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
            ]
            sizes = {0: (2, 0), 1: (2, 0), 2: (8, 0), 3: (1, 0), 16: (2, 0)}
        else:
            for j, c in enumerate(self.post_cores):
                rr[c.x][c.y] = [j, attn.buffer_address(), gpkm.buffer_address()]
                rw[c.x][c.y] = [j, out.buffer_address()]
            kernels = [
                kd("attnpo8_reader.cpp", self.rpost, [self.M] + acc(attn, gpkm), rr, ttnn.ReaderConfigDescriptor()),
                kd("attnpo32_writer.cpp", self.rpost, [self.M, self.NH] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                kd("attnpo8_compute.cpp", self.rpost, [self.M], [],
                   ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
            ]
            sizes = {0: (2, 0), 1: (2, 0), 2: (self.NH, 0), 3: (1, 0), 16: (2, 0)}
        ttnn.generic_op([attn, gpkm, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(self.rpost, sizes)))
        return out

    def __call__(self, x, step_b4: QSAPagedStepB4, in_sharded=False, out_sharded=False):
        """x [1, 1, M, H] (M = B*R = 32) -> [1, 1, M, H] L1 (or wod.omc if out_sharded=True)."""
        import ttnn
        dl = self.qf.qkv_dl
        x3 = x if in_sharded else ttnn.to_memory_config(ttnn.reshape(x, (1, self.M, x.shape[-1])), dl.amc)
        qkv = ttnn.linear(x3, dl.w, program_config=dl.pcfg, memory_config=dl.omc, compute_kernel_config=dl.ckc)
        q_dec, km, vm, gpkm = self._pre_batched(qkv, step_b4.cos64, step_b4.sin64)
        self._kv_write_paged_b4(km, vm, step_b4.write_plan)
        attn = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_dec, self.k_pool, self.v_pool,
            page_table_tensor=step_b4.pt,
            is_causal=True,
            cur_pos_tensor=step_b4.curpos,
            scale=self.qsa.scale,
            program_config=self.sdpa_cfg,
            compute_kernel_config=self.qsa.ckc,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        wod = self.qsa.wod
        o_sh = self._post_m32(attn, gpkm, out_mc=wod.amc if wod is not None else None)
        if wod is not None:
            mo = ttnn.linear(o_sh, wod.w, program_config=wod.pcfg, memory_config=wod.omc, compute_kernel_config=wod.ckc)
            return mo if out_sharded else ttnn.reshape(ttnn.to_memory_config(mo, ttnn.L1_MEMORY_CONFIG), (1, 1, self.M, -1))
        return ttnn.reshape(ttnn.matmul(o_sh, self.qsa.wo, compute_kernel_config=self.qsa.ckc), (1, 1, self.M, -1))
