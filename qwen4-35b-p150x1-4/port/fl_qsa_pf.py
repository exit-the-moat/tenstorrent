"""Phase-3 QSA prefill optimizations (opt-in: PFL_QSA_OPT=1, default OFF).

Provides:
  - Fused, column-reordered QKV+gate+indexer projection weight [H, (nh+2*nkv)*HD + nh*HD + (IDXH+1)*IDXD]
    ordered as [Q_all | K_all | V_all | gate_all | qi | ki] so nlp_create_qkv_heads works zero-reshape.
  - 2D-multicast 11x10 ProgramConfig + HiFi2/LoFi ComputeKernelConfig (packer_l1_acc=True).
  - Custom Tensix DM kernel blk2mask_dm.cpp: tb [1,1,S,512] uint32 RM -> exact [1,1,S,Lk] bf16 TILE mask.
  - Custom Tensix DM kernel mean4_tile_dm.cpp: ki [1,1,S,128] bf16 TILE -> pooled [1,1,S/4,128] bf16 TILE.
  - Fast partial RoPE via ttnn.experimental.rotary_embedding_hf on the rotary prefix (ROT=64).
"""
import os
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_qsa_pf")

_CFG2D_CACHE = {}
_CK_CACHE = {}
_SDPA_CFG_CACHE = {}
_MASK_BUF_CACHE = {}
_CRS_CACHE = {}


def _core_range_set(dev, n_cores):
    key = (id(dev), n_cores)
    if key in _CRS_CACHE:
        return _CRS_CACHE[key]
    g = dev.compute_with_storage_grid_size()
    nc = min(n_cores, g.x * g.y)
    cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    full_rows, rem = divmod(nc, g.x)
    ranges = []
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, full_rows - 1)))
    if rem > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    crs = ttnn.CoreRangeSet(ranges)
    _CRS_CACHE[key] = (crs, cores)
    return crs, cores


def cfg2d(dev, M, K, N, bw=8):
    key = (id(dev), M, K, N, bw)
    if key in _CFG2D_CACHE:
        return _CFG2D_CACHE[key]
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    mt, kt, nt = M // 32, K // 32, N // 32
    pcm = (mt + gy - 1) // gy
    pcn = (nt + gx - 1) // gx
    obh, obw = pcm, pcn
    if obh * obw > 220:
        best = None
        for g in range(min(gy, mt), 0, -1):
            p = (mt + g - 1) // g
            hs = [d for d in range(1, p + 1) if p % d == 0 and d * pcn <= 220]
            if hs and max(hs) >= 4:
                best = (g, p, max(hs))
                break
        if best is not None:
            gy, pcm, obh = best
        else:
            obh = max(d for d in range(1, pcm + 1) if pcm % d == 0 and d * pcn <= 220) if any(pcm % d == 0 and d * pcn <= 220 for d in range(1, pcm + 1)) else 1
            if obh * obw > 220:
                obw = max(d for d in range(1, pcn + 1) if pcn % d == 0 and obh * d <= 220)
    sh, sw = 1, 1
    for h_ in (4, 2, 1):
        if obh % h_ == 0:
            for w_ in (4, 2, 1):
                if obw % w_ == 0 and h_ * w_ <= 4:
                    sh, sw = h_, w_
                    break
            break
    bw_ = min(bw, kt)
    while bw_ > 1 and (kt % bw_ or (2 * bw_ * (obh + obw) + 2 * obh * obw) * 2048 > 1150000):
        bw_ -= 1
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=bw_,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=obh,
        out_block_w=obw,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=None,
    )
    _CFG2D_CACHE[key] = pc
    return pc


def ck_pf(dev, fid_name=None):
    fid_name = fid_name or os.environ.get("PFL_QSA_FID", "HiFi2")
    key = (id(dev), fid_name)
    if key not in _CK_CACHE:
        fid = getattr(ttnn.MathFidelity, fid_name)
        _CK_CACHE[key] = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )
    return _CK_CACHE[key]


def sdpa_cfg_pf(dev):
    key = id(dev)
    if key not in _SDPA_CFG_CACHE:
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(8, 8),
            exp_approx_mode=os.environ.get("PFL_QSA_SDPA_EXPA", "1") == "1",
            q_chunk_size=256,
            k_chunk_size=128,
        )
        ck = ck_pf(dev, "HiFi2")
        _SDPA_CFG_CACHE[key] = (pc, ck)
    return _SDPA_CFG_CACHE[key]


def build_pf_wall(dev, sd, prefix, nh, nkv, hd, cdir=None, shard_idx=None):
    """Build [H, (nh+2*nkv)*hd + nh*hd + (idxh+1)*idxd] bf8 TILE tensor ordered as:
    [Q_all | K_all | V_all | gate_all | qi | ki].
    Automatically head-shards Q/K/V/gate and replicates indexer wi when TP (nd = total_kv // (nkv*hd) > 1).
    Optional shard_idx (0 or 1) allows 1-card standalone TP=2 shard parity testing.
    """
    wq_t = sd[prefix + "q_proj.weight"].T.contiguous()
    wk_t = sd[prefix + "k_proj.weight"].T.contiguous()
    wv_t = sd[prefix + "v_proj.weight"].T.contiguous()
    wi_t = sd[prefix + "indexer.index_qk_proj.weight"].T.contiguous()
    H_ = int(wq_t.shape[0])
    nh_tot = int(wq_t.shape[1]) // (2 * hd)
    nd = max(1, nh_tot // nh)
    nkv_tot = int(wk_t.shape[1]) // hd
    wq_r = wq_t.view(H_, nh_tot, 2, hd)

    def _make_part(c):
        wq_q = wq_r[:, c * nh : (c + 1) * nh, 0, :].reshape(H_, nh * hd)
        wq_g = wq_r[:, c * nh : (c + 1) * nh, 1, :].reshape(H_, nh * hd)
        kv_c = (c * nkv_tot) // (nd * nkv) if (nd * nkv) > nkv_tot else c
        wk_c = wk_t[:, kv_c * nkv * hd : (kv_c + 1) * nkv * hd]
        wv_c = wv_t[:, kv_c * nkv * hd : (kv_c + 1) * nkv * hd]
        return torch.cat([wq_q, wk_c, wv_c, wq_g, wi_t.to(wq_q.dtype)], dim=1).contiguous()

    if nd == 1 or shard_idx is not None or dev.get_num_devices() == 1:
        w_all = _make_part(0 if shard_idx is None else shard_idx)
        return ttnn.as_tensor(
            w_all, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
            cache_file_name=str(cdir / "tp.qsa.pf_wall") if cdir is not None else None,
        )
    parts = [_make_part(c) for c in range(nd)]
    st = torch.cat(parts, dim=0)
    return ttnn.as_tensor(
        st, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        cache_file_name=str(cdir / "tp.qsa.pf_wall") if cdir is not None else None,
    )


def partial_rope_hf(x, cos, sin, rot=64):
    """Apply HF partial RoPE to the leading `rot` columns of x [1, H, S, D] (S % 32 == 0)."""
    H_, S, D = int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
    c = cos if int(cos.shape[-1]) == rot else ttnn.slice(cos, [0, 0, 0, 0], [1, 1, S, rot])
    s = sin if int(sin.shape[-1]) == rot else ttnn.slice(sin, [0, 0, 0, 0], [1, 1, S, rot])
    x_rot = ttnn.experimental.rotary_embedding_hf(
        ttnn.slice(x, [0, 0, 0, 0], [1, H_, S, rot]), c, s,
        is_decode_mode=False, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.concat([x_rot, ttnn.slice(x, [0, 0, 0, rot], [1, H_, S, D])], dim=-1)


def blk2mask(dev, tb, start, Lk, topb=512, bm_w=128):
    """Build exact TILE [1, 1, S, Lk] bf16 additive attention mask from tb [1, 1, S, topb] uint32 RM."""
    S = int(tb.shape[-2])
    Rt = S // 32
    Ct = Lk // 32
    assert Lk <= bm_w * 128, f"Lk={Lk} exceeds bm_w*128={bm_w * 128}"
    key = (id(dev), S, Lk)
    out = _MASK_BUF_CACHE.get(key)
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, S, Lk]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        _MASK_BUF_CACHE[key] = out

    crs, cores = _core_range_set(dev, Rt)
    nc = len(cores)
    per, ex = divmod(Rt, nc)
    acc = [v for t in (tb, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tb_a, out_a = tb.buffer_address(), out.buffer_address()
    rt0 = 0
    for i, c in enumerate(cores):
        nrt = per + (1 if i < ex else 0)
        ncoord = dev.worker_core_from_logical_core(c)
        args = [tb_a, out_a, rt0, nrt, start, Ct, ncoord.x, ncoord.y]
        rr[c.x][c.y] = args
        rw[c.x][c.y] = args
        rt0 += nrt

    ksrc = os.path.join(KDIR, "blk2mask_dm.cpp")
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0, topb, bm_w] + acc, runtime_args=rr,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1, topb, bm_w] + acc, runtime_args=rw,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cb = lambda i, n, fmt, page: ttnn.CBDescriptor(
        total_size=page * n, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
    )
    cbs = [
        cb(0, 4, ttnn.uint32, topb * 4),
        cb(1, 1, ttnn.uint32, 32 * bm_w * 4),
        cb(2, 4, ttnn.bfloat16, 2048),
        cb(3, 4, ttnn.bfloat16, 2048),
    ]
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
    ]
    ttnn.generic_op([tb, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return out


def mean4_tile(dev, ki):
    """Average every 4 consecutive rows of ki [1, 1, S, D] TILE bf16 -> [1, 1, S//4, D] TILE bf16."""
    S, D = int(ki.shape[-2]), int(ki.shape[-1])
    assert S % 128 == 0 and D % 32 == 0
    ORt, Ct = S // 128, D // 32
    ntiles = ORt * Ct
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, S // 4, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    crs, cores = _core_range_set(dev, ntiles)
    nc = len(cores)
    per, ex = divmod(ntiles, nc)
    acc = [v for t in (ki, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    rr = ttnn.RuntimeArgs()
    in_a, out_a = ki.buffer_address(), out.buffer_address()
    t0 = 0
    for i, c in enumerate(cores):
        nt = per + (1 if i < ex else 0)
        rr[c.x][c.y] = [in_a, out_a, t0, nt]
        t0 += nt

    ksrc = os.path.join(KDIR, "mean4_tile_dm.cpp")
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[Ct] + acc, runtime_args=rr,
            config=ttnn.ReaderConfigDescriptor(),
        ),
    ]
    cb = lambda i, n, fmt, page: ttnn.CBDescriptor(
        total_size=page * n, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
    )
    cbs = [cb(0, 4, ttnn.bfloat16, 2048), cb(1, 1, ttnn.bfloat16, 2048)]
    ttnn.generic_op([ki, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out
