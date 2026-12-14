# flash1 phase 1, step 3b: pipeline stage (layers [l0, l1) on one card) with a fixed paged KV cache, in-place GDN
# state, and the card expert tier (ExpertPool: resident experts computed by sparse_matmul's indexed mode). Routed
# experts that are not resident are computed by the CPU lane (AVX2 kernel on the converted BF4 store) while the
# card works on the resident ones; both lanes use the same quantised values.
import os, time
import numpy as np
import torch
import ttnn

import bfp
import mmcfg
from flash_cfg import kblock, EXPERT_BYTES, GU_PAGES, DN_PAGES, GDN_KH, GDN_VH, GDN_DV, GDN_DK, GDN_QD, GDN_VD, HC_W, HC_PAD, NL, NH, NKV, HD
from flash_card import (CACHE, E, EPS, H, HC, I, K, LAYER_TYPES, PFX, WMAP, AttentionConfig, GatedResidual, GDNConfig,
                        HostExperts, HostPLE, Qwen36GatedAttention, Qwen36GatedDeltaNet, SharedExpert, ckc,
                        compute_rope_freqs, hf, up)

BLOCK = 64
MAX_SEQ = int(os.environ.get("FLASH_MAX_SEQ", "4096"))


def dram_used_gb(dev):
    try:
        from models.demos.blackhole.drama3.tt.device_check import dram_used_gb as _d
        return _d(dev)[0]
    except Exception:
        try:
            v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
            return v.num_banks * v.total_bytes_allocated_per_bank / 1e9
        except Exception:
            return float("nan")


class PageCopy:
    """dst pages d0.. <- src pages 0.. on the card (Episode 0's row_copy.cpp, mode 0), bfp4 tile pages (576 B)."""

    def __init__(self, dev, n_cores=16):
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n_cores)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, src, dst, n, d0):
        ct = [0] + list(ttnn.TensorAccessorArgs(src).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        per = -(-n // len(self.cores))
        for i, c in enumerate(self.cores):
            i0 = min(i * per, n)
            rt[c.x][c.y] = [src.buffer_address(), dst.buffer_address(), i0, min(per, n - i0), 0, d0, 0]
        kern = ttnn.KernelDescriptor(kernel_source="models/demos/blackhole/drama3/kernels/row_copy.cpp",
                                     source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
                                     compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        cbs = [ttnn.CBDescriptor(total_size=576, core_ranges=self.crs,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=576)])]
        ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs))




class Uploader:
    """Raw tile bytes of one expert (from the converted store, the CPU lane's bytes) -> a slot of a pool:
    host bytes as an int32 row-major tensor with 576-byte rows (one page per bfp4 tile) -> staging -> page copy."""

    def __init__(self, dev):
        self.dev = dev
        self.sg = ttnn.from_torch(torch.zeros(1, 1, GU_PAGES, 144, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.sd = ttnn.from_torch(torch.zeros(1, 1, DN_PAGES, 144, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.copy = PageCopy(dev)
        self.n = 0; self.s = 0.0

    def __call__(self, pool, slot, gu_bytes, dn_bytes):
        t = time.time()
        hg = ttnn.from_torch(torch.from_numpy(np.asarray(gu_bytes)[: GU_PAGES * 576].view(np.int32)).view(1, 1, GU_PAGES, 144), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        hd = ttnn.from_torch(torch.from_numpy(np.asarray(dn_bytes)[: DN_PAGES * 576].view(np.int32)).view(1, 1, DN_PAGES, 144), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(hg, self.sg)
        self.copy(self.sg, pool.gu, GU_PAGES, slot * GU_PAGES)
        ttnn.copy_host_to_device_tensor(hd, self.sd)
        self.copy(self.sd, pool.dn, DN_PAGES, slot * DN_PAGES)
        self.n += 1; self.s += time.time() - t


class ExpertPool:
    """Card tier for one layer: S slots of [2560, 1280] gate|up and [640, 2560] down (bfp4) in one tensor each,
    filled from the converted store (byte-identical to the CPU lane). slot_of[e] = slot or -1. Always K=10 indices
    per token (misses point at slot 0 with weight 0), so the shapes stay fixed for the traces; promote() overwrites a
    slot in place (same buffer, traces stay valid)."""

    def __init__(self, dev, L, experts, upl, maps):
        self.L, self.S, self.upl, self.maps = L, len(experts), upl, maps
        self.gu = ttnn.empty([1, self.S, H, 2 * I], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.dn = ttnn.empty([1, self.S, I, H], dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.slot_of = np.full(E, -1, np.int64)
        self.expert_at = np.full(self.S, -1, np.int64)
        for s, e in enumerate(experts):
            self.promote(s, int(e))
        self.sparsity = ttnn.from_torch(torch.ones(1, 1, 1, self.S, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
        bw = int(os.environ.get("FLASH_POOL_BW", "10"))      # in0_block_w 10/10: 956 -> 203 us for 10 experts (sweep)
        self.cfg_gu = _build_sparse_matmul_config(1, 2 * I, in0_block_w=kblock(H, bw))
        self.cfg_dn = _build_sparse_matmul_config(1, H, in0_block_w=kblock(I, bw))
        self.idx = ttnn.from_torch(torch.zeros(1, 1, 1, K, dtype=torch.int32), dtype=ttnn.uint16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.w = ttnn.from_torch(torch.zeros(1, K, 1, 1, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=dev)

    def promote(self, slot, e):
        old = self.expert_at[slot]
        if old >= 0:
            self.slot_of[old] = -1
        gu, dn = self.maps
        self.upl(self, slot, gu[e], dn[e])
        self.slot_of[e] = slot
        self.expert_at[slot] = e

    def set_routing(self, slots, weights):
        ih = ttnn.from_torch(torch.tensor(slots, dtype=torch.int32).view(1, 1, 1, K), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
        wh = ttnn.from_torch(torch.tensor(weights, dtype=torch.float32).view(1, K, 1, 1).to(torch.bfloat16),
                             dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(ih, self.idx)
        ttnn.copy_host_to_device_tensor(wh, self.w)

    def __call__(self, x, idx=None, w=None):
        """x [1,1,1,2560] -> sum_k w_k * expert_{slot_k}(x)  [1,1,1,2560] (DRAM)."""
        c = ckc()
        idx = self.idx if idx is None else idx
        w = self.w if w is None else w
        ug = ttnn.sparse_matmul(x, self.gu, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_gu, compute_kernel_config=c,
                                dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, K, 1, 2 * I))
        g = ttnn.slice(ug, [0, 0, 0, 0], [1, K, 1, I])
        u = ttnn.slice(ug, [0, 0, 0, I], [1, K, 1, 2 * I])
        a = ttnn.multiply(ttnn.multiply(ttnn.silu(g), u), w)            # routing weight before down (linear)
        dn = ttnn.sparse_matmul(a, self.dn, sparsity=self.sparsity, indices=idx, memory_config=ttnn.L1_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=self.cfg_dn, compute_kernel_config=c,
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        if dn.shape[-2] != 1:
            dn = ttnn.slice(dn, [0, 0, 0, 0], [1, K, 1, H])
        out = ttnn.sum(ttnn.reshape(dn, (1, K, 1, H)), dim=1, keepdim=True)
        return ttnn.to_memory_config(ttnn.reshape(out, (1, 1, 1, H)), ttnn.DRAM_MEMORY_CONFIG)


class Stage:
    """Layers [l0, l1) on one card; the first stage also holds embedding + PLE, the last the final mixer + LM head."""

    def __init__(self, dev, l0, l1, placement=None, log=print, counts_warm=None, qsa=None, auto_slots=False):
        """qsa: None (qwen36 paged attention, short context) or dict(sessions, max_ctx, kv_fmt, chunk) for the QSA
        path with the KV of every session reserved up front. auto_slots: size the expert pools from what is left of
        FLASH_DRAM_GB after dense + KV/state, minus FLASH_RESERVE_GB (placement then gives the order)."""
        self.qsa = qsa
        self.sessions = qsa["sessions"] if qsa else 1
        self.dev, self.l0, self.l1, self.log = dev, l0, l1, log
        self.first, self.last = l0 == 0, l1 == NL
        t0 = time.time()
        E4 = torch.zeros(1, HC, 32, H)
        for j in range(HC):
            E4[0, j, j, :] = 1.0
        self.E4 = up(dev, E4, cache=CACHE / "E4")
        E1 = torch.zeros(32, H); E1[0] = 1.0
        self.E1 = up(dev, E1, cache=CACHE / "E1")
        self.experts = HostExperts("4/4")
        gcfg = GDNConfig(num_heads=GDN_KH, num_v_heads=GDN_VH, head_k_dim=GDN_DK, head_v_dim=GDN_DV, conv_kernel_size=4, norm_eps=EPS,
                         q_dim=GDN_QD, k_dim=GDN_QD, v_dim=GDN_VD)
        acfg = AttentionConfig(num_heads=NH, num_kv_heads=NKV, head_dim=HD, norm_eps=EPS, max_seq_len=MAX_SEQ)
        nb = MAX_SEQ // BLOCK
        self.page_table = ttnn.from_torch(torch.arange(nb, dtype=torch.int32).unsqueeze(0), dtype=ttnn.int32,
                                          layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.pos_buf = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        self.cos_all, self.sin_all = compute_rope_freqs(64, max(MAX_SEQ, qsa["max_ctx"] if qsa else 0) + 64, 1e7)
        self.cos_buf = ttnn.from_torch(self.cos_all[:1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.sin_buf = ttnn.from_torch(self.sin_all[:1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.layers = {}
        for L in range(l0, l1):
            p = f"{PFX}layers.{L}"
            sd = hf([k for k in WMAP if k.startswith(p + ".") and ".experts." not in k and ".ple." not in k])
            cdir = CACHE / f"L{L:02d}"
            cdir.mkdir(parents=True, exist_ok=True)
            lay = dict(type=LAYER_TYPES[L])
            lay["gra"] = GatedResidual(dev, sd, f"{p}.attn_hyper_connection", cdir, E4=self.E4)
            lay["grm"] = GatedResidual(dev, sd, f"{p}.mlp_hyper_connection", cdir, E4=self.E4)
            if LAYER_TYPES[L] == "linear_attention":
                la = f"{p}.linear_attn."
                conv = sd[la + "conv1d.weight"]
                gsd = {"qkv_proj.weight": sd[la + "in_proj_qkv.weight"], "in_proj_a.weight": sd[la + "in_proj_a.weight"],
                       "in_proj_b.weight": sd[la + "in_proj_b.weight"], "in_proj_z.weight": sd[la + "in_proj_z.weight"],
                       "out_proj.weight": sd[la + "out_proj.weight"], "q_conv.weight": conv[:2048], "k_conv.weight": conv[2048:4096],
                       "v_conv.weight": conv[4096:], "A_log": sd[la + "A_log"], "dt_bias": sd[la + "dt_bias"],
                       "norm.weight": sd[la + "norm.weight"]}
                g = Qwen36GatedDeltaNet(dev, gcfg, gsd, cdir)
                sdt = ttnn.float32 if os.environ.get("QWEN_GDN_FP32_STATE", "0") == "1" else ttnn.bfloat16
                lay["states"] = [(ttnn.zeros([1, GDN_VH, GDN_DV, GDN_DK], dtype=sdt, layout=ttnn.TILE_LAYOUT, device=dev),
                                  ttnn.zeros([1, 3, HC_W], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev))
                                 for _ in range(self.sessions)]
                g.set_external_state(*lay["states"][0])
                lay["mix"] = g
            elif qsa:
                from flash_qsa import QSAAttention
                lay["mix"] = QSAAttention(dev, sd, f"{p}.self_attn.", cdir, sessions=qsa["sessions"], max_ctx=qsa["max_ctx"],
                                          kv_fmt=qsa["kv_fmt"], ckc=ckc(), mm=mmcfg.mm, rope_tab=(self.cos_all, self.sin_all),
                                          chunk=qsa["chunk"])
            else:
                sa = f"{p}.self_attn."
                asd = {n: sd[sa + n] for n in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight")}
                a = Qwen36GatedAttention(dev, acfg, asd, cdir)
                shape = [nb, 2, BLOCK, 256]
                a.set_paged_kv_cache(ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
                                     ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev))
                lay["mix"] = a
            lay["shared"] = SharedExpert(dev, sd, p, cdir, self.E1)
            self.experts.load_router(L, sd[f"{p}.mlp.gate.weight"])
            lay["router"] = up(dev, sd[f"{p}.mlp.gate.weight"].T, ttnn.bfloat16, cdir / "router.bf16")
            self.layers[L] = lay
        if self.last:
            fin = hf([k for k in WMAP if k.startswith(PFX + "hyper_connection_mixer.")])
            self.final = GatedResidual(dev, fin, PFX + "hyper_connection_mixer", CACHE, combine=False)
            self.head = up(dev, hf(["lm_head.weight"])["lm_head.weight"].T, ttnn.bfloat8_b, CACHE / "lm_head")
        if self.first:
            self.embed = hf([PFX + "embed_tokens.weight"])[PFX + "embed_tokens.weight"]
            self.ple = HostPLE(1)
            psd = hf([f"{PFX}layers.1.ple.key_proj.weight", f"{PFX}layers.1.ple.value_proj.weight"])
            self.ple_kp = up(dev, psd[f"{PFX}layers.1.ple.key_proj.weight"].T, ttnn.bfloat8_b, CACHE / "L01" / "ple.kp")
            self.ple_vp = up(dev, psd[f"{PFX}layers.1.ple.value_proj.weight"].T, ttnn.bfloat8_b, CACHE / "L01" / "ple.vp")
            self.ple_emb = ttnn.from_torch(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=dev)
        self.dense_gb = dram_used_gb(dev)
        log(f"[stage {l0}-{l1}] dense resident {self.dense_gb:.2f} GB, {time.time()-t0:.0f}s")
        self.pools = {}
        self.upl = Uploader(dev)
        if auto_slots and placement:
            budget = float(os.environ.get("FLASH_DRAM_GB", "33.0")) - float(os.environ.get("FLASH_RESERVE_GB", "2.0"))
            free = budget - self.dense_gb
            nl = l1 - l0
            slots = int(min(E, max(0, free * 1e9 // (nl * EXPERT_BYTES))))
            log(f"[stage {l0}-{l1}] budget {budget:.2f} GB, dense+KV/state {self.dense_gb:.2f} GB -> {slots} expert slots per layer")
            placement = {L: placement[L][:slots] if len(placement[L]) >= slots else list(range(E))[:slots] for L in range(l0, l1)}
            if slots >= E:
                placement = {L: list(range(E)) for L in range(l0, l1)}
        for L in range(l0, l1):
            if placement and placement.get(L):
                self.pools[L] = ExpertPool(dev, L, placement[L], self.upl, self.experts.maps[L])
                if (L - l0) % 6 == 5:
                    log(f"[stage {l0}-{l1}] pools up to L{L}: DRAM {dram_used_gb(dev):.2f} GB, {time.time()-t0:.0f}s")
        self.pool_experts = sum(p.S for p in self.pools.values())
        if os.environ.get("FLASH_VERIFY_POOL", "0") == "1" and self.pools:
            pl = self.pools[l0]
            got = ttnn.to_torch(pl.gu)[0, 1].float().numpy()
            ref = bfp.unpack(np.asarray(self.experts.maps[l0][0][pl.expert_at[1]]), 4, H, 2 * I)
            got_d = ttnn.to_torch(pl.dn)[0, pl.S - 1].float().numpy()
            ref_d = bfp.unpack(np.asarray(self.experts.maps[l0][1][pl.expert_at[pl.S - 1]]), 4, I, H)
            log(f"[verify] pool L{l0} slot 1 gate_up equal to the CPU bytes: {np.array_equal(got, ref)}; "
                f"last slot down equal: {np.array_equal(got_d, ref_d)} (max diff {np.abs(got - ref).max():.3g})")
        # all experts of every layer resident -> route on the card, no host round trip inside the stage
        self.device_route = os.environ.get("FLASH_DEVROUTE", "1") == "1" and all(
            L in self.pools and self.pools[L].S == E for L in range(l0, l1))
        if self.device_route:
            for L in range(l0, l1):
                assert (self.pools[L].slot_of == np.arange(E)).all(), "device routing needs slot == expert id"
        log(f"[stage {l0}-{l1}] device routing: {self.device_route}")
        self.total_gb = dram_used_gb(dev)
        log(f"[stage {l0}-{l1}] {self.pool_experts} resident experts, DRAM {self.total_gb:.2f} GB, {time.time()-t0:.0f}s")
        # persistent inputs of the segment traces (allocated before any capture)
        z4 = torch.zeros(1, HC, 1, H, dtype=torch.bfloat16)
        self.h_in = ttnn.from_torch(z4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.ple_buf = ttnn.from_torch(z4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.ry = {L: ttnn.from_torch(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                      layout=ttnn.TILE_LAYOUT, device=dev) for L in range(l0, l1)}
        self.ry_zero = {L: True for L in range(l0, l1)}
        self.zrow = ttnn.from_torch(torch.zeros(1, 1, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        self.segs = self._plan()
        # adaptive card cache (Strata-style): decayed per-expert scores, a few promotions between tokens
        self.swaps_per_token = int(os.environ.get("FLASH_SWAPS", "0"))
        self.decay = float(os.environ.get("FLASH_DECAY", "0.99"))
        self.score = np.zeros((NL, E))
        if counts_warm is not None:
            for L in range(l0, l1):
                self.score[L] = counts_warm[L] / max(1, counts_warm[L].sum()) * 50
        self.swaps = 0; self.swap_s = 0.0
        self.traces = None
        self.nstep = 0
        self.load_s = time.time() - t0
        self.reset()

    # ---- segment graph: A(L) = GR, mixer, inject, GR, shared -> xm (read by the host); B(L) = experts + inject ----
    def _plan(self):
        if self.device_route:
            ops = []
            for L in range(self.l0, self.l1):
                ops += [("A", L), ("B", L)]
            return [dict(ops=ops + [("OUT", None)], end="out")]
        segs, cur = [], [("A", self.l0)]
        for L in range(self.l0, self.l1):
            cur.append(("B", L))
            if self.first and L == 0:
                cur.append(("PLE", None))
                segs.append(dict(ops=cur, end="h_ple")); cur = []
            if L + 1 < self.l1:
                cur.append(("A", L + 1))
                segs.append(dict(ops=cur, end=("xm", L + 1))); cur = []
        cur.append(("OUT", None))
        segs.append(dict(ops=cur, end="out"))
        segs[0]["end"] = ("xm", self.l0) if segs[0]["ops"] == [("A", self.l0)] else segs[0]["end"]
        # first segment is just A(l0)
        segs.insert(0, dict(ops=[("A", self.l0)], end=("xm", self.l0)))
        segs[1]["ops"] = segs[1]["ops"][1:]
        return segs

    def _run_ops(self, ops):
        c = ckc()
        o = self.o
        for kind, L in ops:
            if kind == "A":
                lay = self.layers[L]
                if L == self.l0:
                    h = self.h_in
                elif self.first and L == 1:
                    h = self.ple_buf
                else:
                    h = o["h"]
                x, injb = lay["gra"](h)
                x3 = ttnn.reshape(x, (1, 1, H))
                if lay["type"] == "linear_attention":
                    mo = lay["mix"].forward(x3, mode="recurrent")
                else:
                    mo = lay["mix"].forward(x3, self.cos_buf, self.sin_buf, position_tensor=self.pos_buf, page_table=self.page_table)
                mo = ttnn.to_memory_config(ttnn.reshape(mo, (1, 1, 1, H)), ttnn.DRAM_MEMORY_CONFIG)
                h = GatedResidual.inject(h, injb, mo)
                xm, injm = lay["grm"](h)
                lg = mmcfg.mm(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)       # [1,1,1,512]
                if self.device_route:
                    # top-10 of the logits = top-10 of the softmax; renormalised weights = softmax over the 10
                    vals, ix = ttnn.topk(ttnn.typecast(lg, ttnn.bfloat16), k=K, dim=-1)
                    wv = ttnn.softmax(ttnn.typecast(vals, ttnn.float32), dim=-1)
                    o.update(h=h, injm=injm, xm=xm, sh=lay["shared"](xm),
                             didx=ttnn.to_layout(ix, ttnn.ROW_MAJOR_LAYOUT),
                             dw=ttnn.reshape(ttnn.typecast(wv, ttnn.bfloat16), (1, K, 1, 1)))
                else:
                    xr = ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), lg], dim=-1), ttnn.ROW_MAJOR_LAYOUT)   # one 12 KB read: x | logits
                    o.update(h=h, injm=injm, xm=xm, xr=xr, sh=lay["shared"](xm))
            elif kind == "B":
                moe = ttnn.add(o["sh"], self.ry[L])
                pool = self.pools.get(L)
                if self.device_route:
                    moe = ttnn.add(moe, pool(o["xm"], o["didx"], o["dw"]))
                elif pool is not None:
                    moe = ttnn.add(moe, pool(o["xm"]))
                o["h"] = GatedResidual.inject(o["h"], o["injm"], moe)
            elif kind == "PLE":
                o["pk"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.ple_kp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["pv"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, self.ple_vp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["hrm"] = ttnn.to_layout(o["h"], ttnn.ROW_MAJOR_LAYOUT)
            else:
                if self.last:
                    fx, _ = self.final(o["h"])
                    o["out"] = ttnn.to_layout(ttnn.matmul(fx, self.head, compute_kernel_config=c, dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)   # untilize on the card: 1 MB read instead of 32 tile rows (32 MB over x4)
                else:
                    o["out"] = ttnn.to_layout(o["h"], ttnn.ROW_MAJOR_LAYOUT)

    def _exec(self, j):
        if self.traces is None:
            self._run_ops(self.segs[j]["ops"])
            self.seg_out[j] = dict(self.o)
        else:
            ttnn.execute_trace(self.dev, self.traces[j], cq_id=0, blocking=False)

    def capture(self):
        """Capture one trace per segment (after one eager step has compiled every program)."""
        self.traces = []
        self.o = {}
        keep = []
        for j, s in enumerate(self.segs):
            if j > 0:
                self.o = dict(self.cap_out[j - 1])
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self._run_ops(s["ops"])
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            self.traces.append(tid)
            self.cap_out = getattr(self, "cap_out", {})
            self.cap_out[j] = dict(self.o)
            keep.append(dict(self.o))
        self.keep = keep

    def _adapt(self):
        cand = []
        for L, idx in self.tok_sel.items():
            self.score[L] *= self.decay
            self.score[L, idx] += 1.0
            pool = self.pools.get(L)
            if pool is None or pool.S >= E or (pool.slot_of[idx] >= 0).all():
                continue
            sc = self.score[L]
            res = pool.slot_of >= 0
            b = int(np.argmax(np.where(res, -1.0, sc)))
            wslot = int(np.argmin(sc[pool.expert_at]))
            gain = sc[b] - 1.1 * sc[pool.expert_at[wslot]] - 0.05
            if gain > 0:
                cand.append((gain, L, b, wslot))
        for gain, L, b, wslot in sorted(cand, reverse=True)[: self.swaps_per_token]:
            self.pools[L].promote(wslot, b)
            self.swaps += 1

    def step_seg(self, token=None, h_host=None):
        """Segment-wise step (eager on the first call, traced afterwards when FLASH_TRACE=1)."""
        dev = self.dev
        tm = dict(cpu_exp=0.0, read=0.0, ple=0.0, ncpu=0, host=0.0)
        self._set_pos()
        e = self.embed[token].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous() if self.first else h_host.view(1, HC, 1, H)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(e.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.h_in)
        if self.first:
            t = time.time()
            emb = self.ple.embed_rows(token)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb.view(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                                            layout=ttnn.TILE_LAYOUT), self.ple_emb)
            tm["ple"] += time.time() - t
        self.tok_sel = {}
        if self.traces is None:
            self.o = {}; self.seg_out = {}
        outs = self.keep if self.traces is not None else None
        result = None
        for j, s in enumerate(self.segs):
            if self.traces is None and j > 0:
                self.o = dict(self.seg_out[j - 1])
            t = time.time()
            self._exec(j)
            tm["exec"] = tm.get("exec", 0.0) + time.time() - t
            so = outs[j] if outs is not None else self.seg_out[j]
            end = s["end"]
            if end == "h_ple":
                t = time.time()
                hy = ttnn.to_torch(so["hrm"]).float().reshape(-1)
                d = self.ple.finish(ttnn.to_torch(so["pk"]).float().reshape(-1), ttnn.to_torch(so["pv"]).float().reshape(-1), hy)
                hb = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(hb.view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.ple_buf)
                tm["ple"] += time.time() - t
            elif end == "out":
                if self.last:
                    result = ttnn.to_torch(so["out"]).float().reshape(-1)
                else:
                    result = ttnn.to_torch(so["out"]).float().reshape(-1).to(torch.bfloat16)
            else:
                L = end[1]
                t = time.time()
                xr = ttnn.to_torch(so["xr"]).float().reshape(-1).numpy()
                xh = np.ascontiguousarray(xr[:H])
                tm["read"] += time.time() - t
                t = time.time()
                idx, w = self.experts.route_logits(xr[H:H + E])
                self.tok_sel[L] = idx
                tm["route"] = tm.get("route", 0.0) + time.time() - t
                self.experts.stats[L, idx] += 1
                pool = self.pools.get(L)
                res = pool.slot_of[idx] >= 0 if pool is not None else np.zeros(K, bool)
                if pool is not None:
                    t = time.time()
                    slots = pool.slot_of[idx]
                    pool.set_routing(np.where(res, slots, 0).tolist(), np.where(res, w, 0.0).tolist())
                    tm["setr"] = tm.get("setr", 0.0) + time.time() - t
                miss = ~res
                self.hits[L] += (int(res.sum()), int(miss.sum()))
                if miss.any():
                    t = time.time()
                    gu, dn = self.experts.maps[L]
                    y = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I, xh)
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16),
                                                                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.ry[L])
                    self.ry_zero[L] = False
                    tm["cpu_exp"] += time.time() - t; tm["ncpu"] += int(miss.sum())
                elif not self.ry_zero[L]:
                    ttnn.copy_host_to_device_tensor(self.zrow, self.ry[L]); self.ry_zero[L] = True
        self.pos += 1
        self.nstep += 1
        if self.swaps_per_token > 0 and self.tok_sel:
            t = time.time()
            self._adapt()
            tm["swap"] = time.time() - t
        if self.traces is None and os.environ.get("FLASH_TRACE", "0") == "1" and self.nstep >= 1:
            self.capture()
            self.capture_pending_pos = True
        return result, [], tm

    def reset(self):
        zr = ttnn.from_torch(torch.zeros(1, GDN_VH, GDN_DV, GDN_DK), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        zc = ttnn.from_torch(torch.zeros(1, 3, HC_W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        for L, lay in self.layers.items():
            if lay["type"] == "linear_attention":
                g = lay["mix"]
                ttnn.copy_host_to_device_tensor(zr, g.recurrent_state)
                ttnn.copy_host_to_device_tensor(zc, g.fused_conv_state)
                g.split_conv_state = None
        if self.first:
            self.ple.reset()
        self.pos = 0
        self.hits = np.zeros((NL, 2), np.int64)        # per layer: card hits, CPU misses

    def _set_pos(self):
        p = self.pos
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), self.pos_buf)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.cos_all[p:p + 1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.cos_buf)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.sin_all[p:p + 1].view(1, 1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), self.sin_buf)

    def step(self, token=None, h_host=None, collect=False):
        """First stage: token in; later stages: h_host (bf16 [10240]) in. Last stage returns logits, others the
        hyper state for the next stage."""
        dev, c = self.dev, ckc()
        tm = dict(cpu_exp=0.0, read=0.0, ple=0.0, ncpu=0)
        self._set_pos()
        e = self.embed[token].view(1, 1, 1, H).expand(1, HC, 1, H).contiguous() if self.first else h_host.view(1, HC, 1, H)
        h = ttnn.from_torch(e.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        per = []
        for L in range(self.l0, self.l1):
            lay = self.layers[L]
            if L == 1 and self.first:
                t = time.time()
                hy = ttnn.to_torch(h).float().reshape(-1)
                d = self.ple(token, hy)
                hb = (hy.to(torch.bfloat16).float() + d).to(torch.bfloat16)
                h = ttnn.from_torch(hb.view(1, HC, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                tm["ple"] += time.time() - t
            x, injb = lay["gra"](h)
            x3 = ttnn.reshape(x, (1, 1, H))
            if lay["type"] == "linear_attention":
                o = lay["mix"].forward(x3, mode="recurrent")
            else:
                o = lay["mix"].forward(x3, self.cos_buf, self.sin_buf, position_tensor=self.pos_buf, page_table=self.page_table)
            o = ttnn.to_memory_config(ttnn.reshape(o, (1, 1, 1, H)), ttnn.DRAM_MEMORY_CONFIG)
            h = GatedResidual.inject(h, injb, o)
            xm, injm = lay["grm"](h)
            sh = lay["shared"](xm)
            t = time.time()
            xh = np.ascontiguousarray(ttnn.to_torch(xm).float().reshape(-1)[:H].numpy())
            tm["read"] += time.time() - t
            idx, w = self.experts.route(L, xh)
            self.experts.stats[L, idx] += 1
            pool = self.pools.get(L)
            moe = sh
            if pool is not None:
                slots = pool.slot_of[idx]
                res = slots >= 0
                pool.set_routing(np.where(res, slots, 0).tolist(), np.where(res, w, 0.0).tolist())
                moe = ttnn.add(moe, pool(xm))                   # enqueued; the CPU lane below runs meanwhile
            else:
                res = np.zeros(K, bool)
            miss = ~res
            self.hits[L] += (int(res.sum()), int(miss.sum()))
            if miss.any():
                t = time.time()
                gu, dn = self.experts.maps[L]
                y = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I, xh)
                ry = ttnn.from_torch(torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                     layout=ttnn.TILE_LAYOUT, device=dev)
                moe = ttnn.add(moe, ry)
                tm["cpu_exp"] += time.time() - t; tm["ncpu"] += int(miss.sum())
            h = GatedResidual.inject(h, injm, moe)
            if collect:
                per.append(ttnn.to_torch(h).float().reshape(-1))
        self.pos += 1
        if self.last:
            fx, _ = self.final(h)
            logits = ttnn.matmul(fx, self.head, compute_kernel_config=c, dtype=ttnn.float32)
            return ttnn.to_torch(logits).float().reshape(-1), per, tm
        return ttnn.to_torch(h).float().reshape(-1).to(torch.bfloat16), per, tm


def static_placement(counts, l0, l1, slots):
    """counts [48, 512] from the routing traces -> {L: the `slots` most used experts of layer L} (all experts in id
    order when slots >= 512, so slot == expert id and the card can route by itself)."""
    if slots >= E:
        return {L: list(range(E)) for L in range(l0, l1)}
    return {L: [int(e) for e in np.argsort(-counts[L], kind="stable")[:slots]] for L in range(l0, l1)}
