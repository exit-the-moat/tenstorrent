"""Q4_LONG_BF8=1 (default OFF): Unified 3-pillar zero-copy bfloat8_b 1M QSA integration adapter.

Connects ALL 3 Blackhole 1M-context bfloat8_b kernel modules into FlashQSA, TPDecoder (M=1),
and DF2Verify (R=8) with zero baseline regression when Q4_LONG_BF8=0:
  - Card 0 (`fl_qsa_long_bf8`):          LongKVStoreBF8(layout="blk4", 5.35 GiB/card @ 1M TP2) +
                                         qsa_write_decode_bf8 + qsa_sparse_verify_bf8 (0.44 ms M=1 / 1.35 ms R=8 x10L)
  - Card 1 (`fl_qsa_idx_turbo`):         IdxStoreBF8(340 MiB/card @ 1M) + 1-op qsa_idx_ring_pack_dm +
                                         zero-op LongStepViews + 1-pass bf8 decode indexer + 110c RISC-V Top-512 +
                                         SP2 110c SFPU bitmask prefill Top-512 (0 MB score scratch!)
  - Card 2 (`fl_qsa_prefill_sparse_bf8`): ZERO-COPY blk4 kv_write_bf8 + 110c prefill_sparse_qsa_bf8
                                         (40.9-42.7 ms x10L FLAT 16k -> 1M!)

Opt-in Q4_LONG_QKV_FUSE=1 (default OFF):
  Replaces the ~35-op per-layer QSA Long-Ctx decode chain (mm(_pf_wall) + 6 slices + 4 reshapes +
  3 rms_norm + 3 _rope1 + pack_q_r8 + DRAM SDPA + reshape + sigmoid*gate + DramLin wod) with:
  1. 16-core DramLin(padded _pf_wall) -> width-sharded L1 qkv
  2. long_qkv_pre kernel: fused Q/K/QI RMSNorm + 64-dim HF RoPE + V/gate/KI pack -> all L1 outputs
     (direct q_dec [1,R,NH,256] L1, qi_packed [1,1,32,128] L1 with q_is_packed=True, L1 k/v/ki/gate)
  3. qsa_write_decode_bf8 + idx_ring_pack_decode + idx_topk_decode(q_is_packed=True) -> L1 blk_ids
  4. qsa_sparse_verify_bf8(out_mc=L1) -> L1 attn
  5. attnpo/attnpo8 -> wod.amc -> DramLin wod -> L1 output!
"""
import importlib
import os
import struct
import torch
import ttnn

ENABLED = lambda: os.environ.get("Q4_LONG_BF8", "0") == "1"
QKV_FUSE_ENABLED = lambda: os.environ.get("Q4_LONG_QKV_FUSE", "0") == "1"

_ATTNP_KDIR = os.environ.get(
    "Q4_ATTNP_KDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnp"),
)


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


def _load_mod(name, override=None, optional=False):
    if override is not None:
        return override
    try:
        return importlib.import_module(name)
    except ImportError as e:
        if optional:
            return None
        raise ImportError(
            f"Q4_LONG_BF8=1 requires module '{name}' (from the long-context bf8 merge): {e}"
        ) from e


def set_model_page_table(mdl, logical_to_phys):
    """Update shared persistent KV + indexer page table on device before prefill/decode."""
    for lay in getattr(mdl, "layers", ()):
        if lay.get("type") == "full_attention":
            lb = getattr(lay["mix"], "_long_bf8", None)
            if lb is not None and getattr(lb, "page_table_dev", None) is not None:
                lb.kv_mod.set_page_table(lb.dev, logical_to_phys, page_table=lb.page_table_dev)
                return lb.page_table_dev
    return None


def prepare_model_step(mdl, positions, R=None):
    """Update shared persistent LongKVGatherScratch (pos_dev, curpos_dev), IdxTurbo vlen_dev,
    AND LongStepViews (cos256/sin256/cos128/sin128/bcs_rm) ONCE per step outside trace.
    Zero-cost no-op when Q4_LONG_BF8=0.
    """
    info = getattr(mdl, "_long_bf8_step_info", None)
    if info is False:
        return None
    if info is None:
        info = False
        for lay in getattr(mdl, "layers", ()):
            if lay.get("type") == "full_attention":
                lb = getattr(lay["mix"], "_long_bf8", None)
                if lb is not None:
                    info = (lb.kv_store, lb.idx_mod, lb.dev)
                    break
        mdl._long_bf8_step_info = info
        if info is False:
            return None

    store0, idx_mod, dev = info
    import fl_qsa_long_bf8
    pos_dev, curpos_dev = fl_qsa_long_bf8.prepare_sparse_step(store0, positions, R=R)
    if idx_mod is not None:
        plist = [int(positions)] if isinstance(positions, int) else [int(p) for p in positions]
        R_eff = len(plist) if R is None else int(R)
        vlens = [(p + 1) // 4 for p in plist]
        idx_mod.prepare_vlen_step(dev, vlens, R=R_eff)
        sv = idx_mod.get_step_views(dev, R=R_eff)
        sv.prepare(plist, mdl.cos_all, mdl.sin_all)
    return pos_dev, curpos_dev


def build_qkv_fuse(model):
    """Build 16-core DramLin(_pf_wall) + pre-SDPA fused kernels for all QSA layers before trace capture."""
    if not QKV_FUSE_ENABLED():
        return 0
    n = 0
    for lay in getattr(model, "layers", ()):
        if lay.get("type") == "full_attention" and "mix" in lay:
            lb = getattr(lay["mix"], "_long_bf8", None)
            if lb is not None and lb.use_qkv_fuse:
                lb.ensure_qkv_fuse()
                n += 1
    if n > 0:
        print(
            f"[LEVER LONG_QKV_FUSE active] 16c DramLin(_pf_wall) + long_qkv_pre(q/k/qi RoPE+pack) + "
            f"L1 blk_ids + L1 SDPA -> attnpo -> wod ({n} layers)",
            flush=True,
        )
    return n


class LongBF8Backend:
    """Per-QSA-layer 3-pillar zero-copy blk4 bfloat8_b 1M KV + bf8 k_idx adapter."""

    def __init__(
        self,
        qsa,
        dev,
        sessions,
        max_ctx,
        chunk,
        kv_mod=None,
        idx_mod=None,
        pf_mod=None,
        layout=None,
        defer_alloc=False,
    ):
        self.qsa = qsa
        self.dev = dev
        self.sessions = int(sessions)
        assert self.sessions == 1, f"LongBF8Backend currently supports sessions=1, got {sessions}"
        self.max_ctx = int(max_ctx)
        self.chunk = int(chunk)
        self.layout = (layout or os.environ.get("Q4_LONG_BF8_LAYOUT", "blk4")).lower()
        assert self.layout in ("blk4", "tile32"), f"Unknown Q4_LONG_BF8_LAYOUT={self.layout!r}"

        self.kv_mod = _load_mod("fl_qsa_long_bf8", kv_mod)
        self.pf_mod = _load_mod("fl_qsa_prefill_sparse_bf8", pf_mod)
        want_idx = os.environ.get("Q4_LONG_IDX_TURBO", "1") == "1"
        self.idx_mod = _load_mod("fl_qsa_idx_turbo", idx_mod, optional=True) if want_idx else None
        self.has_idx_mod = self.idx_mod is not None

        if self.has_idx_mod:
            # Cache ROW_MAJOR ikn [1, 1, 1, 128] (256 B) for 1-op qsa_idx_ring_pack_dm!
            ikn_t = ttnn.reshape(qsa.ikn, (1, 1, 1, 128))
            self.ikn_rm = ttnn.to_layout(ikn_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            self.ikn_rm = None

        self.kv_store = None
        self.idx_store = None
        qsa._sbf8_ext_kv = None
        if not defer_alloc:
            self.alloc_stores(self.max_ctx)

        self.sdpa_fid = os.environ.get("Q4_LONG_BF8_FID", "HiFi2")
        self.idx_dec_fid = os.environ.get("Q4_LONG_IDX_DEC_FID", "HiFi2")
        self.idx_pf_fid = os.environ.get("Q4_LONG_IDX_PF_FID", "LoFi")
        self.use_qkv_wall = os.environ.get("Q4_LONG_QKV_WALL", "1") == "1"
        self.use_qkv_fuse = QKV_FUSE_ENABLED() and self.has_idx_mod
        self._qkv_dl = None
        self._pre_cfg = None
        self.score_nb_override = None

    def ensure_qkv_fuse(self):
        """Lazily build 16-core DramLin(_pf_wall) + fused pre/post geometry once before trace capture."""
        if not self.use_qkv_fuse or self._qkv_dl is not None:
            return
        qsa = self.qsa
        assert qsa._pf_wall is not None, "Q4_LONG_QKV_FUSE=1 requires qsa._pf_wall"
        from fl_dram import DramLin, _WOCKC

        dev = self.dev
        grid = dev.compute_with_storage_grid_size()
        assert grid.x >= 10 and grid.y >= 8, f"Q4_LONG_QKV_FUSE requires >=10x8 grid, got {grid.x}x{grid.y}"

        H_in = int(qsa._pf_wall.shape[-2])
        N_wall = int(qsa._pf_wall.shape[-1])
        ncore = 16
        N_pad = ((N_wall + 511) // 512) * 512
        if N_pad > N_wall:
            z_pad = ttnn.zeros(
                (H_in, N_pad - N_wall),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            w_pad = ttnn.concat([qsa._pf_wall, z_pad], dim=-1)
            ttnn.deallocate(z_pad)
        else:
            w_pad = qsa._pf_wall

        fid = os.environ.get("Q4_QSA_QKV_FID", "LoFi")
        qkv_ckc = _WOCKC if fid == "LoFi" else ttnn.WormholeComputeKernelConfig(
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._qkv_dl = DramLin(w_pad, H_in, N_pad, qkv_ckc, ncore=ncore)
        if w_pad is not qsa._pf_wall:
            ttnn.deallocate(w_pad)

        crs_nc = ttnn.num_cores_to_corerangeset(ncore, grid, True)
        self._qkv_dl.omc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs_nc, (32, N_pad // ncore), ttnn.ShardOrientation.ROW_MAJOR),
        )
        if qsa.wod is not None:
            wod_nc = 16
            crs_w = ttnn.num_cores_to_corerangeset(wod_nc, grid, True)
            qsa.wod.omc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(crs_w, (32, qsa.wod.N // wod_nc), ttnn.ShardOrientation.ROW_MAJOR),
            )

        is_mesh = hasattr(dev, "get_num_devices")
        def _up(t):
            if is_mesh:
                return ttnn.from_torch(
                    t.to(torch.bfloat16).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
                )
            return ttnn.from_torch(
                t.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        qn = ttnn.to_torch(ttnn.get_device_tensors(qsa.qn)[0]).float().flatten()[:256].reshape(1, 1, 256)
        kn = ttnn.to_torch(ttnn.get_device_tensors(qsa.kn)[0]).float().flatten()[:256].reshape(1, 1, 256)
        iqn = ttnn.to_torch(ttnn.get_device_tensors(qsa.iqn)[0]).float().flatten()[:128].reshape(1, 1, 128)
        self._H_in = H_in
        self._N_pad = N_pad
        self._pre_cfg = {
            "wq": _up(qn),
            "wk": _up(kn),
            "wiq": _up(iqn),
            "ones": _up(torch.ones(32, 32)),
            "ct256": [_bits(1.0 / 256), _bits(1e-6), 8],
            "ct128": [_bits(1.0 / 128), _bits(1e-6), 4],
            "post_cores": [ttnn.CoreCoord(j, 0) for j in range(8)],
            "rpost": ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
        }

    def set_depth_cap(self, depth_pos):
        nb_cap = (((int(depth_pos) + 256) // 4 + 31) // 32) * 32
        nb_max = getattr(self.idx_store, "max_blocks", self.max_ctx // 4)
        self.score_nb_override = min(nb_cap, nb_max)
        return self.score_nb_override

    def alloc_stores(self, max_ctx: int):
        """Allocate (or reallocate) KV + indexer DRAM stores for target max_ctx."""
        self.max_ctx = int(max_ctx)
        use_paged = (self.layout == "blk4") and (os.environ.get("Q4_PAGED_LONG", "1") == "1")
        if use_paged and hasattr(self.kv_mod, "get_shared_page_table"):
            self.page_table_dev = self.kv_mod.get_shared_page_table(self.dev, (self.max_ctx + self.chunk) // 1024 + 16)
        else:
            self.page_table_dev = None
        self.kv_store = self.kv_mod.LongKVStoreBF8(
            self.dev, max_ctx=self.max_ctx, nkv=self.qsa.nkv, hd=256, max_r=8, layout=self.layout,
            page_table_dev=self.page_table_dev,
        )
        self.qsa._sbf8_ext_kv = (self.kv_store.k, self.kv_store.v, (self.layout == "tile32"))
        self.qsa._sbf8_ext_pt = self.page_table_dev
        if self.has_idx_mod:
            self.idx_store = self.idx_mod.IdxStoreBF8(
                self.dev, max_tokens=self.max_ctx + self.chunk, alloc_tail=False,
                page_table_dev=self.page_table_dev,
            )
        else:
            self.idx_store = None

    def reset(self, session=None):
        if self.kv_store is not None and hasattr(self.kv_store, "reset"):
            self.kv_store.reset(session)
        if self.idx_store is not None and hasattr(self.idx_store, "reset"):
            self.idx_store.reset()

    def prefill(self, x, session, start, valid, cos, sin):
        qsa = self.qsa
        S = int(x.shape[-2])
        dmax = int(os.environ.get("PFL_DENSE_MAX_LK", "8192"))
        if hasattr(self.pf_mod, "qsa_prefill_sparse_bf8"):
            if start + S <= dmax and hasattr(self.pf_mod, "prefill_dense_bf8"):
                out = self.pf_mod.prefill_dense_bf8(
                    qsa, self.kv_store, self.idx_store, x, session, start, valid, cos, sin
                )
            else:
                out = self.pf_mod.qsa_prefill_sparse_bf8(
                    qsa, self.kv_store, self.idx_store, self.kv_mod, self.idx_mod,
                    x, session, start, valid, cos, sin,
                )
            qsa.pos[session] = start + valid
            return out

        import fl_qsa_turbo
        if start == 0 and start + S <= dmax:
            return fl_qsa_turbo.prefill_turbo(qsa, x, session, start, valid, cos, sin)
        return fl_qsa_turbo.prefill_turbo_sparse(qsa, x, session, start, valid, cos, sin)

    @staticmethod
    def _acc(*ts):
        return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    @staticmethod
    def _kd(src, crs, ct, rt, cfg):
        return ttnn.KernelDescriptor(
            kernel_source=f"{_ATTNP_KDIR}/{src}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
        )

    def _long_qkv_pre(self, qkv, cos256, sin256, R):
        """10*R-core fused Q/K/V/gate/qi/ki RMSNorm + 64-dim HF RoPE + direct L1 packing."""
        qsa = self.qsa
        dev = self.dev
        NH, NKV = qsa.nh, qsa.nkv
        QS = 4
        assert NH % QS == 0 and NH <= 16 and (NH // QS) % 2 == 0 or NH == 4
        hs_q = NH // QS
        hs_g = NH // 2
        L1 = ttnn.L1_MEMORY_CONFIG
        TILE = ttnn.TILE_LAYOUT
        BF16 = ttnn.bfloat16

        q_dec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NH, 256]), BF16, TILE, dev, ttnn.DRAM_MEMORY_CONFIG)
        k_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, R, 256]), BF16, TILE, dev, L1)
        v_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, NKV, R, 256]), BF16, TILE, dev, L1)
        gpk = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R, NH, 256]), BF16, TILE, dev, L1)
        qi_packed = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 128]), BF16, TILE, dev, L1)
        ki_l1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 128]), BF16, TILE, dev, L1)

        cfg = self._pre_cfg
        qa = qkv.buffer_address()
        wqa, wka, wia = cfg["wq"].buffer_address(), cfg["wk"].buffer_address(), cfg["wiq"].buffer_address()
        ca, sa, oa = cos256.buffer_address(), sin256.buffer_address(), cfg["ones"].buffer_address()
        q_o, k_o, v_o, g_o, qi_o, ki_o = (
            q_dec.buffer_address(), k_l1.buffer_address(), v_l1.buffer_address(),
            gpk.buffer_address(), qi_packed.buffer_address(), ki_l1.buffer_address(),
        )

        base_k = NH * 8
        base_v = base_k + NKV * 8
        base_g = base_v + NKV * 8
        base_qi = base_g + NH * 8
        base_ki = base_qi + 16
        src_xt = int(qkv.shape[-1]) // 32

        rq_rt, rk_rt, rqi_rt, rv_rt, rg_rt, rki_rt = (
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
        )
        wq_rt, wk_rt, wqi_rt, wv_rt, wg_rt, wki_rt = (
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
            ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(),
        )
        for b in range(R):
            pg0 = 8 * b
            for i in range(QS):
                h0 = i * hs_q
                rq_rt[i][b] = [qa, wqa, ca, sa, oa, 0, b, h0, hs_q]
                wq_rt[i][b] = [q_o, pg0, h0, hs_q, int(i == QS - 1)]
            rk_rt[4][b] = [qa, wka, ca, sa, oa, base_k, b, 0, NKV]
            wk_rt[4][b] = [k_o, b, NKV, R, 0]
            rqi_rt[5][b] = [qa, wia, ca, sa, oa, base_qi, b, 0, 4]
            wqi_rt[5][b] = [qi_o, b, 4, R, 0]
            rv_rt[6][b] = [qa, wka, ca, sa, oa, base_v, b, 0, NKV]
            wv_rt[6][b] = [v_o, b, NKV, R, 0]
            for i in range(2):
                h0 = i * hs_g
                rg_rt[7 + i][b] = [qa, wqa, ca, sa, oa, base_g, b, h0, hs_g]
                wg_rt[7 + i][b] = [g_o, pg0, h0, hs_g, int(i == 1)]
            rki_rt[9][b] = [qa, wia, ca, sa, oa, base_ki, b, 0, 1]
            wki_rt[9][b] = [ki_o, b, 1, R, 0]

        C = ttnn.CoreCoord
        rng = lambda x0, y0, x1, y1: ttnn.CoreRangeSet([ttnn.CoreRange(C(x0, y0), C(x1, y1))])
        rq = rng(0, 0, 3, R - 1)
        rk = rng(4, 0, 4, R - 1)
        rqi = rng(5, 0, 5, R - 1)
        rv = rng(6, 0, 6, R - 1)
        rg = rng(7, 0, 8, R - 1)
        rki = rng(9, 0, 9, R - 1)
        rqk_c = rng(0, 0, 4, R - 1)
        rall = rng(0, 0, 9, R - 1)

        acc, kd = self._acc, self._kd
        acc_q = acc(qkv, cfg["wq"], cos256, sin256, cfg["ones"]) + [src_xt]
        acc_k = acc(qkv, cfg["wk"], cos256, sin256, cfg["ones"]) + [src_xt]
        acc_i = acc(qkv, cfg["wiq"], cos256, sin256, cfg["ones"]) + [src_xt]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        kernels = [
            kd("long_qkv_pre_reader.cpp", rq, [0, NH, 8, 8] + acc_q, rq_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rk, [1, NKV, 8, 8] + acc_k, rk_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rqi, [5, 4, 4, 4] + acc_i, rqi_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rv, [2, NKV, 8, 8] + acc_k, rv_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rg, [4, NH, 8, 8] + acc_q, rg_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_reader.cpp", rki, [6, 1, 4, 4] + acc_i, rki_rt, ttnn.ReaderConfigDescriptor()),
            kd("long_qkv_pre_compute.cpp", rqk_c, cfg["ct256"], [], cc),
            kd("long_qkv_pre_compute.cpp", rqi, cfg["ct128"], [], cc),
            kd("long_qkv_pre_writer.cpp", rq, [0] + acc(q_dec), wq_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rk, [1] + acc(k_l1), wk_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rqi, [2] + acc(qi_packed), wqi_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rv, [1] + acc(v_l1), wv_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rg, [0] + acc(gpk), wg_rt, ttnn.WriterConfigDescriptor()),
            kd("long_qkv_pre_writer.cpp", rki, [3] + acc(ki_l1), wki_rt, ttnn.WriterConfigDescriptor()),
        ]
        sizes = {
            0: (8, 0), 1: (8, 0), 2: (4, 0), 3: (1, 0), 5: (6, 0), 16: (8, 0),
            24: (8, 1), 25: (1, 1), 26: (8, 1), 27: (8, 1),
        }
        io = [
            qkv, cfg["wq"], cfg["wk"], cfg["wiq"], cfg["ones"], cos256, sin256,
            q_dec, k_l1, v_l1, gpk, qi_packed, ki_l1,
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(rall, sizes)))
        return q_dec, k_l1, v_l1, gpk, qi_packed, ki_l1

    def _attnpo(self, attn, gpk, R, out_mc=None):
        """8-core L1 SDPA * sigmoid(gate) -> out_mc (wod.amc or L1 interleaved)."""
        NH = self.qsa.nh
        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out_shape = ttnn.Shape([1, 1, NH * 256]) if R == 1 else ttnn.Shape([1, R, NH * 256])
        out = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, mc)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        cfg = self._pre_cfg
        for j, c in enumerate(cfg["post_cores"]):
            rr[c.x][c.y] = [j, attn.buffer_address(), gpk.buffer_address()]
            rw[c.x][c.y] = [j, out.buffer_address()]
        kd, acc = self._kd, self._acc
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        if R == 1:
            kernels = [
                kd("attnpo_reader.cpp", cfg["rpost"], acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
                kd("attnpo_writer.cpp", cfg["rpost"], [NH] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                kd("attnpo_compute.cpp", cfg["rpost"], [], [], cc),
            ]
            sizes = {0: (1, 0), 1: (1, 0), 2: (NH, 0), 3: (1, 0), 16: (1, 0)}
        else:
            kernels = [
                kd("attnpo8_reader.cpp", cfg["rpost"], [R] + acc(attn, gpk), rr, ttnn.ReaderConfigDescriptor()),
                kd("attnpo8_writer.cpp", cfg["rpost"], [R, NH] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                kd("attnpo8_compute.cpp", cfg["rpost"], [R], [], cc),
            ]
            sizes = {0: (2, 0), 1: (2, 0), 2: (NH, 0), 3: (1, 0), 16: (2, 0)}
        ttnn.generic_op(
            [attn, gpk, out],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=_cb(cfg["rpost"], sizes)),
        )
        return out

    def _qkv_fast(self, x, cos, sin, cos128, sin128):
        """1-matmul QKV+gate+indexer projection reusing qsa._pf_wall [H, 5248] (zero extra DRAM!)."""
        qsa = self.qsa
        from flash_qsa import HD, IDXH, IDXD, ROPE_FAST, _rope1
        S = int(x.shape[-2])
        nh, nkv = qsa.nh, qsa.nkv
        if (not self.use_qkv_wall) or (qsa._pf_wall is None) or (not ROPE_FAST):
            return qsa._qkv(x, cos, sin, cos128, sin128)
        f = qsa.mm(x, qsa._pf_wall, compute_kernel_config=qsa.ckc)
        c0 = 0
        c1 = nh * HD
        c2 = c1 + nkv * HD
        c3 = c2 + nkv * HD
        c4 = c3 + nh * HD
        c5 = c4 + IDXH * IDXD
        c6 = c5 + IDXD
        q_sl = ttnn.slice(f, [0, 0, 0, c0], [1, 1, S, c1])
        k_sl = ttnn.slice(f, [0, 0, 0, c1], [1, 1, S, c2])
        v_sl = ttnn.slice(f, [0, 0, 0, c2], [1, 1, S, c3])
        gate = ttnn.slice(f, [0, 0, 0, c3], [1, 1, S, c4])
        qi_sl = ttnn.slice(f, [0, 0, 0, c4], [1, 1, S, c5])
        ki = ttnn.slice(f, [0, 0, 0, c5], [1, 1, S, c6])
        if S == 1:
            q = ttnn.reshape(q_sl, (1, nh, 1, HD))
            k = ttnn.reshape(k_sl, (1, nkv, 1, HD))
            v = ttnn.reshape(v_sl, (1, nkv, 1, HD))
            qi = ttnn.reshape(qi_sl, (1, IDXH, 1, IDXD))
        else:
            q = ttnn.transpose(ttnn.reshape(q_sl, (1, S, nh, HD)), 1, 2)
            k = ttnn.transpose(ttnn.reshape(k_sl, (1, S, nkv, HD)), 1, 2)
            v = ttnn.transpose(ttnn.reshape(v_sl, (1, S, nkv, HD)), 1, 2)
            qi = ttnn.transpose(ttnn.reshape(qi_sl, (1, S, IDXH, IDXD)), 1, 2)
        q = _rope1(ttnn.rms_norm(q, weight=qsa.qn, epsilon=1e-6), cos, sin)
        k = _rope1(ttnn.rms_norm(k, weight=qsa.kn, epsilon=1e-6), cos, sin)
        qi = _rope1(ttnn.rms_norm(qi, weight=qsa.iqn, epsilon=1e-6), cos128, sin128)
        return q, gate, k, v, qi, ki

    def decode_rows(self, x, session, steps, longs, after_row=None, in_sharded=False, out_sharded=False):
        """Trace-safe unified M=1 (Plain decode) and R=8 (DFlash2 verify) 3-pillar zero-copy blk4 sparse QSA."""
        qsa = self.qsa
        R = int(x.shape[-2])
        from flash_qsa import ROPE_FAST, ATT_OUT, HD, IDXH, IDXD, TOPB

        if self.use_qkv_fuse and self.has_idx_mod:
            self.ensure_qkv_fuse()
            sv = self.idx_mod.get_step_views(self.dev, R=R)
            dl = self._qkv_dl
            xs = x if in_sharded else ttnn.to_memory_config(ttnn.reshape(x, (1, R, self._H_in)), dl.amc)
            qkv = ttnn.linear(xs, dl.w, program_config=dl.pcfg, memory_config=dl.omc, compute_kernel_config=dl.ckc)

            q_dec, k_l1, v_l1, gpk, qi_packed, ki_l1 = self._long_qkv_pre(qkv, sv.cos256, sv.sin256, R)
            pos_dev, curpos_dev = self.kv_store.scratch.get_step_tensors(R)
            self.kv_mod.qsa_write_decode_bf8(self.kv_store, k_l1, v_l1, pos_dev, R=R)

            self.idx_mod.idx_ring_pack_decode(
                self.dev, ki_l1, self.idx_store, self.ikn_rm, sv.bcs_rm, pos_dev, r_rows=R
            )
            if after_row is not None and R > 1:
                for r in range(R - 1):
                    after_row(r)

            vlen_dev = self.idx_mod.get_vlen_dev(self.dev, R)
            blk_ids = self.idx_mod.idx_topk_decode(
                self.dev, qi_packed, self.idx_store, vlen_dev,
                r_rows=R, q_is_packed=True, fid=self.idx_dec_fid, fp32_acc=True, topk=TOPB,
            )
            attn = self.kv_mod.qsa_sparse_verify_bf8(
                self.kv_store,
                q_dec,
                blk_ids,
                pos_dev,
                curpos_dev,
                R=R,
                scale=qsa.scale,
                fid=self.sdpa_fid,
                out_mc=ttnn.L1_MEMORY_CONFIG,
            )
            if qsa.wod is not None and R <= 32:
                o_sh = self._attnpo(attn, gpk, R, out_mc=qsa.wod.amc)
                y = ttnn.linear(
                    o_sh, qsa.wod.w, program_config=qsa.wod.pcfg,
                    memory_config=qsa.wod.omc, compute_kernel_config=qsa.wod.ckc,
                )
                if out_sharded:
                    return y
                y = ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)
                return ttnn.reshape(y, (1, 1, R, self._H_in))
            o_in = ttnn.reshape(
                self._attnpo(attn, gpk, R, out_mc=ttnn.L1_MEMORY_CONFIG),
                (1, 1, R, qsa.nh * HD),
            )
            return qsa.mm(o_in, qsa.wo, compute_kernel_config=qsa.ckc)

        if self.has_idx_mod:
            # ZERO-OP step views: cos256/sin256/cos128/sin128/bcs_rm already uploaded outside trace!
            sv = self.idx_mod.get_step_views(self.dev, R=R)
            q, gate, k, v, qi, ki = self._qkv_fast(x, sv.cos256, sv.sin256, sv.cos128, sv.sin128)

            # 1. Card 0: Zero-touch byte-patch decode write into shared blk4 1M KV store
            pos_dev, curpos_dev = self.kv_store.scratch.get_step_tensors(R)
            self.kv_mod.qsa_write_decode_bf8(self.kv_store, k, v, pos_dev, R=R)

            # 2. Card 1: 1-op fused ring + mean4 + ikn + RoPE + kcw + bf8 pack -> k_pages (~15 us!)
            self.idx_mod.idx_ring_pack_decode(self.dev, ki, self.idx_store, self.ikn_rm, sv.bcs_rm, pos_dev, r_rows=R)
            if after_row is not None and R > 1:
                for r in range(R - 1):
                    after_row(r)

            # 3. Card 1: 110c 1-pass bf8 indexer + Top-512 (L1 blk_ids output)
            vlen_dev = self.idx_mod.get_vlen_dev(self.dev, R)
            blk_ids = self.idx_mod.idx_topk_decode(
                self.dev, qi, self.idx_store, vlen_dev,
                r_rows=R, fid=self.idx_dec_fid, fp32_acc=True, topk=TOPB,
            )
        else:
            vs = [st.views() for st in steps]
            cos = vs[0].cos if R == 1 else ttnn.concat([v.cos for v in vs], dim=2)
            sin = vs[0].sin if R == 1 else ttnn.concat([v.sin for v in vs], dim=2)
            cos128 = sin128 = None
            if ROPE_FAST:
                cos128 = vs[0].cos128 if R == 1 else ttnn.concat([v.cos128 for v in vs], dim=2)
                sin128 = vs[0].sin128 if R == 1 else ttnn.concat([v.sin128 for v in vs], dim=2)
            q, gate, k, v, qi, ki = self._qkv_fast(x, cos, sin, cos128, sin128)
            pos_dev, curpos_dev = self.kv_store.scratch.get_step_tensors(R)
            self.kv_mod.qsa_write_decode_bf8(self.kv_store, k, v, pos_dev, R=R)
            for r in range(R):
                ki_r = ki if R == 1 else ttnn.slice(ki, [0, 0, r, 0], [1, 1, r + 1, IDXD])
                qsa._windows_idx(ki_r, session, vs[r])
                if after_row is not None and r < R - 1:
                    after_row(r)
            qiR = ttnn.concat([qi, qsa._zeros([1, IDXH, 32 - R, IDXD])], dim=2)
            sc_nb = self.score_nb_override or getattr(qsa, "_score_nb_override", None) or (qsa.nb + qsa.kpad - 32)
            sc = ttnn.experimental.indexer_score_dsa(
                qiR, qsa.kc, qsa._w(32), chunk_start_idx=sc_nb, cache_batch_idx=session
            )
            if sc.dtype != ttnn.bfloat16:
                sc = ttnn.typecast(sc, ttnn.bfloat16)
            if R == 1:
                sc0 = ttnn.slice(sc, [0, 0, 0, 0], [1, 1, 1, sc.shape[-1]])
                tb = ttnn.experimental.topk_large_indices(sc0, k=TOPB, valid_length_tensor=vs[0].vlen)
                blk_ids = ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB])
            else:
                bs = []
                for r in range(R):
                    scr = ttnn.slice(sc, [0, 0, r, 0], [1, 1, r + 1, sc.shape[-1]])
                    tb = ttnn.experimental.topk_large_indices(scr, k=TOPB, valid_length_tensor=vs[r].vlen)
                    bs.append(ttnn.slice(tb, [0, 0, 0, 0], [1, 1, 1, TOPB]))
                blk_ids = ttnn.concat(bs, dim=2)

        # 4. Card 0: Zero-unpack blk4 sparse gather + compact bf8 PagedSDPA -> [1, R, NH, 256]
        q_dec = ttnn.reshape(q, (1, 1, qsa.nh, HD)) if R == 1 else ttnn.transpose(q, 1, 2)
        o = self.kv_mod.qsa_sparse_verify_bf8(
            self.kv_store,
            q_dec,
            blk_ids,
            pos_dev,
            curpos_dev,
            R=R,
            scale=qsa.scale,
            fid=self.sdpa_fid,
            out_mc=ttnn.DRAM_MEMORY_CONFIG,
        )
        o = ttnn.reshape(o, (1, 1, R, qsa.nh * HD))

        # 5. Output gate + wo projection (DramLin wod if built)
        if ATT_OUT:
            o = ttnn.multiply(o, gate, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        else:
            o = ttnn.multiply(o, ttnn.sigmoid(gate))
        if qsa.wod is not None and R <= 32:
            return qsa.wod(o)
        return qsa.mm(o, qsa.wo, compute_kernel_config=qsa.ckc)
