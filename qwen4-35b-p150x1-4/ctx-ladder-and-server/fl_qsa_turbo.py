"""Heroic Phase-4 QSA prefill turbo path (opt-in: PFL_QSA_TURBO=1, default OFF).

Crushes 1-card 8k mix_qsa (10 layers) via:
  1. Dynamic 11x10 110-core LoFi 2D-mcast matmuls (cfg2d_turbo):
     - w_all [S, 2048] @ [2048, 9856] bf16 -> bf8_b (0.87 ms/L vs 2.09 ms/L)
     - wo    [S, 4096] @ [4096, 2048] bf8_b -> bf16 (0.38 ms/L vs 0.70 ms/L)
  2. 110-core fused qsa_qkv_prep: f(bf8_b) -> V(bf8_b), K(bf8_b), Q(bf8_b, 5-way pre-split at S=8192),
     qi(bf16), AND RM bf16 self.kv slab (direct BRISC untilize) in ONE program!
     Eliminates ~26 ops (slice, nlp_create_qkv_heads, rms_norm, concat, partial_rope_hf, to_layout RM,
     update_padded_kv_cache, slice(q_sub)).
  3. 64-core fused qsa_idx_k_prep: FPU mean4 (4 sparse 0.25 matrices) + RMSNorm(ikn) + block RoPE -> direct
     write into self.kc (replaces scalar RISC-V mean4_tile + rms_norm + rope + update_padded_kv_cache).
  4. 110-core fused qsa_idx_score_mask: 4-head FPU matmul + in-DEST ReLU + in-DEST sum + causal -inf RM
     writer -> ONE topk_large_indices for all masked rows!
  5. 96/110-core blk2mask_b4_dm: writes 576-B bfloat4_b mask tiles directly (3.55x smaller than bf16)
     with tb_row0 offset (zero slice(tb)).
  6. 1-wave 4x1536 (10x10) HiFi2 q256/k256 bf8_b Q/K/V + bfloat4_b mask SDPA (and (11x10) causal).
  7. 110-core fused qsa_post_gate: 5-way/1-way o_parts + nlp_concat_heads + o * sigmoid(f[:, gate]) -> bf8_b.
"""
import math
import os
import struct
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_qsa_pf")

_CFG2D_CACHE = {}
_CK_CACHE = {}
_SDPA_CFG_CACHE = {}
_CRS_CACHE = {}
_RTA_CACHE = {}
_CONST_CACHE = {}
_NORM_BCAST_CACHE = {}
_BUF_CACHE = {}


def _f32_bits(val):
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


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


def _cb(idx, n_pages, fmt, page_size, crs):
    return ttnn.CBDescriptor(
        total_size=page_size * n_pages,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)],
    )


def _ck(dev, fid_name="LoFi", fp32_acc=False, packer_l1=True):
    key = (id(dev), fid_name, fp32_acc, packer_l1)
    if key not in _CK_CACHE:
        fid = getattr(ttnn.MathFidelity, fid_name)
        _CK_CACHE[key] = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid, math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc, packer_l1_acc=packer_l1,
        )
    return _CK_CACHE[key]


def _sdpa_cfg(dev, grid=(10, 10), qc=256, kc=256, fid="HiFi2"):
    key = (id(dev), grid, qc, kc, fid)
    if key not in _SDPA_CFG_CACHE:
        g = dev.compute_with_storage_grid_size()
        gx, gy = min(grid[0], g.x), min(grid[1], g.y)
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(gx, gy),
            exp_approx_mode=True,
            q_chunk_size=qc,
            k_chunk_size=kc,
        )
        ck = _ck(dev, fid, fp32_acc=False, packer_l1=True)
        _SDPA_CFG_CACHE[key] = (pc, ck)
    return _SDPA_CFG_CACHE[key]


def cfg2d_turbo(dev, M, K, N, in0_bf8=False, in1_bf8=True, out_bf8=False, max_bw=16):
    """Dynamic 11x10 2D-mcast matmul config avoiding tiny obh thrashing (high L1 reuse + subblock <= 8)."""
    bw32_m = os.environ.get("PFL_MM_BW32", "0")
    key = (id(dev), M, K, N, in0_bf8, in1_bf8, out_bf8, max_bw, bw32_m)
    if key in _CFG2D_CACHE:
        return _CFG2D_CACHE[key]
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    if bw32_m in ("1", "2") and gx == 11 and gy == 10 and M == 8192 and K == 2048 and in0_bf8 and in1_bf8 and out_bf8 and max_bw >= 16:
        if N == 5248:
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                in0_block_w=32, out_subblock_h=1, out_subblock_w=5,
                out_block_h=13, out_block_w=5, per_core_M=26, per_core_N=15,
                transpose_mcast=False, fused_activation=None,
            )
            _CFG2D_CACHE[key] = pc
            return pc
        if N == 2048:
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
                in0_block_w=(32 if bw32_m == "1" else 16), out_subblock_h=1, out_subblock_w=6,
                out_block_h=13, out_block_w=6, per_core_M=26, per_core_N=6,
                transpose_mcast=False, fused_activation=None,
            )
            _CFG2D_CACHE[key] = pc
            return pc
    mt, kt, nt = M // 32, K // 32, N // 32
    gy = min(gy, mt)
    gx = min(gx, nt)
    pcm = (mt + gy - 1) // gy
    pcn = (nt + gx - 1) // gx
    tb0 = 1088 if in0_bf8 else 2048
    tb1 = 1088 if in1_bf8 else 2048
    tbo = 1088 if out_bf8 else 2048
    tbi = 2048
    # Conservative Blackhole L1 CB budget (verified against dataflow_buffer L1 limit)
    budget = 1180000 if out_bf8 else 1320000
    nd_ = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
    if nd_ == 1 and os.environ.get("Q4_COMBFUSE", "0") == "1":
        budget = min(budget, 1180000)

    best = None
    for obh in [d for d in range(pcm, 0, -1) if pcm % d == 0]:
        for obw in [d for d in range(pcn, 0, -1) if pcn % d == 0]:
            out_bytes = obh * obw * (tbo if not out_bf8 else (tbi + tbo))
            if out_bytes >= budget:
                continue
            bw = 0
            for b in range(min(max_bw, kt), 0, -1):
                if kt % b == 0:
                    in_bytes = 2 * b * (obh * tb0 + obw * tb1)
                    if in_bytes + out_bytes <= budget:
                        bw = b
                        break
            if bw == 0:
                continue
            sh, sw = 1, 1
            for h_ in (8, 4, 2, 1):
                if obh % h_ == 0:
                    for w_ in (8, 7, 6, 5, 4, 3, 2, 1):
                        if obw % w_ == 0 and h_ * w_ <= 8:
                            if h_ * w_ > sh * sw or (h_ * w_ == sh * sw and w_ > sw):
                                sh, sw = h_, w_
            # Minimize outer loop passes (pcm/obh + pcn/obw), then maximize subblock, obh*obw, bw
            passes = (pcm // obh) + (pcn // obw)
            score = (-passes, obh * obw, sh * sw, bw)
            if best is None or score > best[0]:
                best = (score, obh, obw, bw, sh, sw)
    _, obh, obw, bw, sh, sw = best
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=bw,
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


def _get_ones(dev):
    key = ("ones", id(dev))
    if key not in _CONST_CACHE:
        rep = ttnn.ReplicateTensorToMesh(dev)
        _CONST_CACHE[key] = ttnn.from_torch(
            torch.ones(1, 1, 32, 32, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _CONST_CACHE[key]


def _get_avg4(dev):
    """4 sparse [32, 32] bf16 matrices M0..M3 for FPU mean4: pool[d] = sum_j M_j @ ki[j, d]."""
    key = ("avg4", id(dev))
    if key not in _CONST_CACHE:
        M = torch.zeros(1, 1, 32, 128, dtype=torch.bfloat16)
        for j in range(4):
            for k in range(8):
                M[0, 0, j * 8 + k, j * 32 + k * 4 : j * 32 + k * 4 + 4] = 0.25
        rep = ttnn.ReplicateTensorToMesh(dev)
        _CONST_CACHE[key] = ttnn.from_torch(
            M, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _CONST_CACHE[key]


def _get_norm_bcast(qsa):
    """Cache [1, 1, 32, D] row-broadcast norm weights (qn, kn, iqn, ikn) once per QSAAttention layer."""
    key = id(qsa)
    if key in _NORM_BCAST_CACHE:
        return _NORM_BCAST_CACHE[key]
    dev = qsa.dev
    rep = ttnn.ReplicateTensorToMesh(dev)

    def _bc(w_t):
        t = qsa._host(w_t).to(torch.bfloat16).reshape(1, 1, 1, -1)
        t32 = t.expand(1, 1, 32, -1).contiguous()
        return ttnn.from_torch(
            t32, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
            mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    res = (_bc(qsa.qn), _bc(qsa.kn), _bc(qsa.iqn), _bc(qsa.ikn))
    _NORM_BCAST_CACHE[key] = res
    return res


def _alloc_cached(dev, key, shape, dtype, layout=ttnn.TILE_LAYOUT):
    full_key = (id(dev),) + key
    t = _BUF_CACHE.get(full_key)
    if t is None:
        t = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), dtype, layout, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        _BUF_CACHE[full_key] = t
    return t


def qsa_qkv_prep(qsa, f, cos, sin, session, start, valid, q_split=0):
    """110-core fused Q/K/V/qi RMSNorm+RoPE + RM kv_slab write directly from f(bf8_b).
    q_split: 0 = full [S], 1 = 5-way [2048, 4x1536], 2 = 3-way [2048, 2x3072] (TP=2 1-wave qc=256!).
    """
    dev = qsa.dev
    S = int(f.shape[-2])
    Rt = S // 32
    F_CT = int(f.shape[-1]) // 32
    nh, nkv = qsa.nh, qsa.nkv
    idxh = 4
    hd, idxd = 256, 128
    q_split_mode = int(q_split)

    qn_b, kn_b, iqn_b, _ = _get_norm_bcast(qsa)
    ones = _get_ones(dev)

    # Allocate outputs (k, v are kept in qsa._pf_ks/vs across chunks -> allocate fresh k, v!)
    k_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nkv, S, hd]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    v_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nkv, S, hd]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    qi_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, idxh, S, idxd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    if q_split_mode == 1:
        assert S == 8192
        q_sizes = (2048, 1536, 1536, 1536, 1536)
        q_real = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, nh, sz, hd]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            for sz in q_sizes
        ]
        q_outs = q_real
    elif q_split_mode == 2:
        assert S == 8192
        q_sizes = (2048, 3072, 3072)
        q_real = [
            ttnn.allocate_tensor_on_device(ttnn.Shape([1, nh, sz, hd]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
            for sz in q_sizes
        ]
        q_outs = q_real + [q_real[0], q_real[0]]
    else:
        q0 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nh, S, hd]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        q_real = [q0]
        q_outs = [q0, q0, q0, q0, q0]

    n_units = Rt * 2  # 2x-finer half-split (512 units at S=8192 -> 1.07x balance on 110 cores!)
    rta_key = ("qkv_prep", id(dev), n_units)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        crs, cores = _core_range_set(dev, n_units)
        nc = len(cores)
        per, ex = divmod(n_units, nc)
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0 = 0
        for i, c in enumerate(cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [u0, nu]
            rc[c.x][c.y] = [u0, nu]
            rw[c.x][c.y] = [u0, nu]
            u0 += nu
        _RTA_CACHE[rta_key] = (crs, rr, rc, rw)
    else:
        crs, rr, rc, rw = cached_rta

    if qsa.kv is None:
        kv_dst = _CONST_CACHE.get(("dummy_kv_rm", id(dev)))
        if kv_dst is None:
            kv_dst = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
            _CONST_CACHE[("dummy_kv_rm", id(dev))] = kv_dst
        valid_kv = 0
    else:
        kv_dst = qsa.kv
        valid_kv = valid

    in_tensors = [f, cos, sin, qn_b, kn_b, iqn_b, ones]
    out_tensors = [k_out, v_out, qi_out, kv_dst] + q_outs
    acc_r = [v for t in in_tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    acc_w = [v for t in out_tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    cr_r = [t.buffer_address() for t in in_tensors]
    cr_w = [t.buffer_address() for t in out_tensors] + [Rt, start, valid_kv, qsa.T, session * nkv]

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_qkv_prep_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[nh, nkv, idxh, F_CT] + acc_r,
            runtime_args=rr,
            common_runtime_args=cr_r,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_qkv_prep_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[nh, nkv, idxh, _f32_bits(1.0 / 256.0), _f32_bits(1.0 / 128.0), _f32_bits(1e-6)],
            runtime_args=rc,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PFL_QSA_IDX_FID", "HiFi2")),
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_qkv_prep_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[nh, nkv, idxh, q_split_mode] + acc_w,
            runtime_args=rw,
            common_runtime_args=cr_w,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]

    cbs = [
        _cb(0,  16, ttnn.bfloat8_b, 1088, crs),  # cb_in8
        _cb(1,   8, ttnn.bfloat8_b, 1088, crs),  # cb_in4
        _cb(2,   8, ttnn.bfloat16,  2048, crs),  # cb_cs
        _cb(3,   8, ttnn.bfloat16,  2048, crs),  # cb_qn
        _cb(4,   8, ttnn.bfloat16,  2048, crs),  # cb_kn
        _cb(5,   4, ttnn.bfloat16,  2048, crs),  # cb_iqn
        _cb(6,   1, ttnn.bfloat16,  2048, crs),  # cb_ones
        _cb(7,   8, ttnn.bfloat16,  2048, crs),  # cb_sq8
        _cb(8,   4, ttnn.bfloat16,  2048, crs),  # cb_sq4
        _cb(9,   2, ttnn.bfloat16,  2048, crs),  # cb_r
        _cb(10,  2, ttnn.bfloat16,  2048, crs),  # cb_rot
        _cb(11,  4, ttnn.bfloat16,  2048, crs),  # cb_tmp4
        _cb(16, 16, ttnn.bfloat8_b, 1088, crs),  # cb_out8
        _cb(17, 16, ttnn.bfloat16,  2048, crs),  # cb_vb16
        _cb(18, 16, ttnn.bfloat16,  2048, crs),  # cb_kb16
        _cb(19,  8, ttnn.bfloat16,  2048, crs),  # cb_qiout
        _cb(20,  4, ttnn.bfloat16,  1024, crs),  # cb_row (4 x 1024 B RM scratch)
    ]

    all_io = in_tensors + [k_out, v_out, qi_out, kv_dst] + q_real
    ttnn.generic_op(all_io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return q_real, k_out, v_out, qi_out


def qsa_idx_k_prep(qsa, f, bc, bs, session, start, kc_dst=None, kc_start=None):
    """64-core (S/128) fused FPU mean4 + RMSNorm(ikn) + block RoPE -> direct write into kc."""
    dev = qsa.dev
    S = int(f.shape[-2])
    F_CT = int(f.shape[-1]) // 32
    KI_COL0 = (2 * qsa.nh + 2 * qsa.nkv) * 8 + 4 * 4  # 304 for Qwen4
    ORt = S // 128

    _, _, _, ikn_b = _get_norm_bcast(qsa)
    ones = _get_ones(dev)
    avg4 = _get_avg4(dev)
    dst = qsa.kc if kc_dst is None else kc_dst
    st_off = start if kc_start is None else kc_start
    kc_rt_tot = int(dst.shape[-2]) // 32
    kc_rt_base = (0 if kc_dst is not None else session * kc_rt_tot) + st_off // 128

    rta_key = ("idx_k_prep", id(dev), ORt)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        crs, cores = _core_range_set(dev, ORt)
        nc = len(cores)
        per, ex = divmod(ORt, nc)
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ort0 = 0
        for i, c in enumerate(cores):
            nort = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [ort0, nort]
            rc[c.x][c.y] = [nort]
            rw[c.x][c.y] = [ort0, nort]
            ort0 += nort
        _RTA_CACHE[rta_key] = (crs, rr, rc, rw)
    else:
        crs, rr, rc, rw = cached_rta

    in_tensors = [f, bc, bs, avg4, ikn_b, ones]
    acc_r = [v for t in in_tensors for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    acc_w = ttnn.TensorAccessorArgs(dst).get_compile_time_args()

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_k_prep_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[F_CT, KI_COL0] + acc_r,
            runtime_args=rr,
            common_runtime_args=[t.buffer_address() for t in in_tensors],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_k_prep_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[_f32_bits(1.0 / 128.0), _f32_bits(1e-6)],
            runtime_args=rc,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PFL_QSA_IDX_FID", "HiFi2")),
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_k_prep_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=acc_w,
            runtime_args=rw,
            common_runtime_args=[dst.buffer_address(), kc_rt_base],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]

    cbs = [
        _cb(0,  32, ttnn.bfloat8_b, 1088, crs),  # cb_ki (2x16)
        _cb(1,   8, ttnn.bfloat16,  2048, crs),  # cb_cs (2x4)
        _cb(2,   4, ttnn.bfloat16,  2048, crs),  # cb_avg
        _cb(3,   4, ttnn.bfloat16,  2048, crs),  # cb_ikn
        _cb(4,   1, ttnn.bfloat16,  2048, crs),  # cb_ones
        _cb(5,   4, ttnn.bfloat16,  2048, crs),  # cb_pool
        _cb(6,   4, ttnn.bfloat16,  2048, crs),  # cb_sq
        _cb(7,   2, ttnn.bfloat16,  2048, crs),  # cb_r
        _cb(8,   4, ttnn.bfloat16,  2048, crs),  # cb_xw
        _cb(9,   4, ttnn.bfloat16,  2048, crs),  # cb_tmp
        _cb(16,  8, ttnn.bfloat16,  2048, crs),  # cb_out (2x4)
    ]

    ttnn.generic_op(in_tensors + [dst], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))


def qsa_idx_score_mask(dev, qi, kc, session, qi_row_off, S_m, start_m, nb_end):
    """110-core fused 4-head indexer score + causal -inf RM writer -> sc [1, 1, S_m, nb_end] RM bf16."""
    assert S_m % 32 == 0 and nb_end % 32 == 0 and qi_row_off % 32 == 0
    Rt = S_m // 32
    Ct = nb_end // 32
    qi_rt_tot = int(qi.shape[-2]) // 32
    qi_rt_off = qi_row_off // 32
    kc_rt_tot = int(kc.shape[-2]) // 32
    kc_rt_base = session * kc_rt_tot

    sc = _alloc_cached(dev, ("idx_sc", S_m, nb_end), [1, 1, S_m, nb_end], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

    rta_key = ("idx_sc", id(dev), Rt, start_m, Ct)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        crs, cores = _core_range_set(dev, Rt)
        nc = len(cores)
        weights = [min(Ct, (((start_m + (rt << 5) + 32) >> 2) + 31) >> 5) for rt in range(Rt)]
        loads = [0] * nc
        assigns = [[] for _ in range(nc)]
        for rt in sorted(range(Rt), key=lambda r: -weights[r]):
            bi = min(range(nc), key=lambda j: loads[j])
            assigns[bi].append(rt)
            loads[bi] += weights[rt]
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rts = assigns[i]
            args = [len(rts)] + rts
            rr[c.x][c.y] = args
            rc[c.x][c.y] = args
            rw[c.x][c.y] = args
        _RTA_CACHE[rta_key] = (crs, rr, rc, rw)
    else:
        crs, rr, rc, rw = cached_rta

    acc_r = [v for t in (qi, kc) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    acc_w = ttnn.TensorAccessorArgs(sc).get_compile_time_args()

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[4] + acc_r,
            runtime_args=rr,
            common_runtime_args=[qi.buffer_address(), kc.buffer_address(), qi_rt_tot, qi_rt_off, kc_rt_base, start_m, Ct],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[_f32_bits(1.0 / math.sqrt(128.0))],
            runtime_args=rc,
            common_runtime_args=[start_m, Ct],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PFL_QSA_IDX_FID", "HiFi2")),
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=acc_w,
            runtime_args=rw,
            common_runtime_args=[sc.buffer_address(), start_m, Ct],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]

    cbs = [
        _cb(0,  16, ttnn.bfloat16, 2048, crs),  # cb_qi
        _cb(1,  16, ttnn.bfloat16, 2048, crs),  # cb_kc (2 x 8)
        _cb(16,  8, ttnn.bfloat16, 2048, crs),  # cb_out (4 x 2)
        _cb(17,  1, ttnn.bfloat16, 16640, crs), # cb_buf (2*8192 + 256 B)
    ]

    ttnn.generic_op([qi, kc, sc], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return sc



_SP2_CARD_CACHE = {}

def _get_sp2_card(dev, sim_card=None):
    nd = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
    key = (id(dev), nd, sim_card)
    t = _SP2_CARD_CACHE.get(key)
    if t is None:
        if nd >= 2 and sim_card is None:
            arr = torch.zeros((nd, 16), dtype=torch.int32)
            for c in range(nd):
                arr[c, 0] = c % 2
            t = ttnn.from_torch(arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
        else:
            arr = torch.zeros((1, 16), dtype=torch.int32)
            arr[0, 0] = int(sim_card if sim_card is not None else os.environ.get("PFL_QSA_IDX_SP_CARD", "0"))
            t = ttnn.from_torch(arr, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _SP2_CARD_CACHE[key] = t
    return t


def qsa_idx_score_mask_sp2(dev, qi, kc, session, qi_row_off, S_m, start_m, nb_end, card_dev=None):
    """110-core 2-card row-sharded (even/odd 32-row tiles + 2-way col split!) fused QSA indexer score -> [1,1,S_m//2,nb_end]."""
    assert S_m % 64 == 0 and nb_end % 32 == 0 and qi_row_off % 32 == 0 and start_m % 128 == 0
    Rt_loc = (S_m // 2) // 32  # 96 at S_m=6144
    Ct = nb_end // 32          # 64 at nb_end=2048
    qi_rt_tot = int(qi.shape[-2]) // 32
    qi_rt_off = qi_row_off // 32
    kc_rt_tot = int(kc.shape[-2]) // 32
    kc_rt_base = session * kc_rt_tot
    if card_dev is None:
        card_dev = _get_sp2_card(dev)

    sc = _alloc_cached(dev, ("idx_sc_sp2", S_m // 2, nb_end), [1, 1, S_m // 2, nb_end], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

    rta_key = ("idx_sc_sp2", id(dev), Rt_loc, start_m, Ct)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        # Split heavy row-tiles (ct_act > 36) into 2 col-halves (4-tile aligned) so all 110 cores balance to ~36 col-tiles max!
        items = []
        for lt in range(Rt_loc):
            g_rt = lt << 1
            ct_act = min(Ct, (((start_m + (g_rt << 5) + 32) >> 2) + 31) >> 5)
            if ct_act > 36:
                mid = ((ct_act // 2) + 3) & ~3
                items.append((mid, lt | (0 << 8) | (mid << 16)))
                items.append((ct_act - mid + max(0, (Ct - ct_act) // 8), lt | (mid << 8) | (Ct << 16)))
            else:
                items.append((ct_act + max(0, (Ct - ct_act) // 8), lt | (0 << 8) | (Ct << 16)))
        crs, cores = _core_range_set(dev, len(items))
        nc = len(cores)
        loads = [0] * nc
        assigns = [[] for _ in range(nc)]
        for w, pk in sorted(items, key=lambda x: -x[0]):
            bi = min(range(nc), key=lambda j: loads[j])
            assigns[bi].append(pk)
            loads[bi] += w
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            args = [len(assigns[i])] + assigns[i]
            rr[c.x][c.y] = args
            rc[c.x][c.y] = args
            rw[c.x][c.y] = args
        _RTA_CACHE[rta_key] = (crs, rr, rc, rw)
    else:
        crs, rr, rc, rw = cached_rta

    acc_r = [v for t in (qi, kc, card_dev) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    acc_w = [v for t in (sc, card_dev) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    dfs = [("QSA_IDX_SP2", "1")]

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[4] + acc_r,
            runtime_args=rr,
            common_runtime_args=[qi.buffer_address(), kc.buffer_address(), qi_rt_tot, qi_rt_off, kc_rt_base, start_m, Ct, card_dev.buffer_address()],
            config=ttnn.ReaderConfigDescriptor(),
            defines=dfs,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[_f32_bits(1.0 / math.sqrt(128.0))],
            runtime_args=rc,
            common_runtime_args=[start_m, Ct],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PFL_QSA_IDX_FID", "HiFi2")),
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
            defines=dfs,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_idx_score_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=acc_w,
            runtime_args=rw,
            common_runtime_args=[sc.buffer_address(), start_m, Ct, card_dev.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
            defines=dfs,
        ),
    ]

    cbs = [
        _cb(0,  16, ttnn.bfloat16, 2048, crs),  # cb_qi
        _cb(1,  16, ttnn.bfloat16, 2048, crs),  # cb_kc (2 x 8)
        _cb(16,  8, ttnn.bfloat16, 2048, crs),  # cb_out (4 x 2)
        _cb(17,  1, ttnn.bfloat16, 16640, crs), # cb_buf
        _cb(20,  1, ttnn.uint32,   64,   crs),  # cb_card (reader)
        _cb(21,  1, ttnn.uint32,   64,   crs),  # cb_card (writer)
    ]

    ttnn.generic_op([qi, kc, card_dev, sc], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return sc


def _all_gather_idx_tb(qsa, tb_half):
    """Gather [1,1,3072,512] uint32 topk indices along dim=2 across 2 TP cards -> [1,1,6144,512]."""
    ag_fn = getattr(qsa, "_idx_ag", None)
    if ag_fn is not None:
        return ag_fn(tb_half)
    mc = getattr(qsa, "_mc", None)
    _def_links = str(mc._ccl_links()) if (mc is not None and hasattr(mc, "_ccl_links")) else os.environ.get("Q4_DF2_CCL_LINKS", "4")
    nlinks = int(os.environ.get("PFL_QSA_IDX_AG_LINKS", os.environ.get("PFL_CCL_LINKS", _def_links)))
    if mc is not None and getattr(mc, "ccl", None) is not None:
        ag_kw = {}
        nw = int(os.environ.get("PFL_AG_NW", "0"))
        if nw > 0:
            ag_kw["num_workers_per_link"] = nw
        return ttnn.experimental.all_gather_async(
            tb_half,
            persistent_output_buffer=None,
            dim=2,
            multi_device_global_semaphore=mc.ccl.get_and_cycle_ag_semaphore_handles(mc.tp_axis),
            num_links=nlinks,
            cluster_axis=mc.tp_axis,
            topology=ttnn.Topology.Linear,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            barrier_semaphore=mc.ccl.get_and_cycle_barrier_semaphore_handle(mc.tp_axis),
            **ag_kw,
        )
    return ttnn.all_gather(tb_half, dim=2, num_links=nlinks, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def blk2mask_b4(dev, tb_all, start, tb_row0, S_sub, Lk, topb=512, bm_w=128):
    """96-110 core dual-DM bfloat4_b mask builder directly from tb_all starting at tb_row0."""
    Rt = S_sub // 32
    Ct = Lk // 32
    assert Lk <= bm_w * 128

    out = _alloc_cached(dev, ("mask_b4", S_sub, Lk), [1, 1, S_sub, Lk], ttnn.bfloat4_b, ttnn.TILE_LAYOUT)

    rta_key = ("blk2mask_b4", id(dev), Rt, Ct)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        g = dev.compute_with_storage_grid_size()
        max_cores = g.x * g.y
        k_split = 2 if (Rt * 2 <= max_cores and Ct >= 8) else 1
        n_cores = min(Rt * k_split, max_cores)
        crs, cores = _core_range_set(dev, n_cores)
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        if k_split == 2:
            ct_mid = (Ct // 2) & ~3  # multiple of 4 col-tiles -> b_lo multiple of 32 blocks!
            for i, c in enumerate(cores):
                rt = i // 2
                side = i & 1
                ct_lo = 0 if side == 0 else ct_mid
                ct_hi = ct_mid if side == 0 else Ct
                ncoord = dev.worker_core_from_logical_core(c)
                args = [rt, 1, ct_lo, ct_hi, ncoord.x, ncoord.y]
                rr[c.x][c.y] = args
                rw[c.x][c.y] = args
        else:
            per, ex = divmod(Rt, n_cores)
            rt0 = 0
            for i, c in enumerate(cores):
                nrt = per + (1 if i < ex else 0)
                ncoord = dev.worker_core_from_logical_core(c)
                args = [rt0, nrt, 0, Ct, ncoord.x, ncoord.y]
                rr[c.x][c.y] = args
                rw[c.x][c.y] = args
                rt0 += nrt
        _RTA_CACHE[rta_key] = (crs, rr, rw)
    else:
        crs, rr, rw = cached_rta

    acc = [v for t in (tb_all, out) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    common = [tb_all.buffer_address(), out.buffer_address(), start, tb_row0, Ct]
    ksrc = os.path.join(KDIR, "blk2mask_b4_dm.cpp")
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0, topb, bm_w] + acc,
            runtime_args=rr, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1, topb, bm_w] + acc,
            runtime_args=rw, common_runtime_args=common, config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    cbs = [
        _cb(0, 32, ttnn.uint32,   topb * 4, crs),
        _cb(1, 1,  ttnn.uint32,   32 * bm_w * 4, crs),
        _cb(2, 5,  ttnn.bfloat4_b, 576, crs),
        _cb(3, 5,  ttnn.bfloat4_b, 576, crs),
    ]
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
    ]
    ttnn.generic_op([tb_all, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return out


def blk2mask_b4_4way(dev, tb_all, topb=512, bm_w=128, two_way=False, sp_parity=False):
    """Build ALL bfloat4_b masks (4x1536 or 2x3072) in ONE 110-core dual-DM launch!"""
    if two_way:
        lks = (5120, 8192)
        outs = [_alloc_cached(dev, ("mask_b4", 3072, lk), [1, 1, 3072, lk], ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for lk in lks]
        out_slots = [outs[0], outs[1], outs[0], outs[1]]
    else:
        lks = (3584, 5120, 6656, 8192)
        outs = [_alloc_cached(dev, ("mask_b4", 1536, lk), [1, 1, 1536, lk], ttnn.bfloat4_b, ttnn.TILE_LAYOUT) for lk in lks]
        out_slots = outs

    rta_key = ("blk2mask_b4_4way", id(dev), int(two_way))
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        crs, cores = _core_range_set(dev, 192)
        nc = len(cores)
        if two_way:
            weights = [140 + (160 if g_rt < 96 else 256) for g_rt in range(192)]
        else:
            weights = [140 + (64 + g_rt) for g_rt in range(192)]
        loads = [0] * nc
        assigns = [[] for _ in range(nc)]
        for g_rt in sorted(range(192), key=lambda r: -weights[r]):
            bi = min(range(nc), key=lambda j: loads[j])
            assigns[bi].append(g_rt)
            loads[bi] += weights[g_rt]
        rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            items = assigns[i]
            ncoord = dev.worker_core_from_logical_core(c)
            args = [len(items), ncoord.x, ncoord.y] + items
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
        _RTA_CACHE[rta_key] = (crs, rr, rw)
    else:
        crs, rr, rw = cached_rta

    acc = [v for t in ([tb_all] + out_slots) for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    common = [tb_all.buffer_address()] + [o.buffer_address() for o in out_slots]
    ksrc = os.path.join(KDIR, "blk2mask_b4_4way_dm.cpp")
    tw_flag = 1 if two_way else 0
    bm_dfs = [("BLK2MASK_SP_PARITY", "1")] if sp_parity else []
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[0, topb, bm_w, tw_flag] + acc,
            runtime_args=rr, common_runtime_args=common, config=ttnn.ReaderConfigDescriptor(), defines=bm_dfs,
        ),
        ttnn.KernelDescriptor(
            kernel_source=ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs, compile_time_args=[1, topb, bm_w, tw_flag] + acc,
            runtime_args=rw, common_runtime_args=common, config=ttnn.WriterConfigDescriptor(), defines=bm_dfs,
        ),
    ]
    cbs = [
        _cb(0, 32, ttnn.uint32,    topb * 4, crs),
        _cb(1, 1,  ttnn.uint32,    32 * bm_w * 4, crs),
        _cb(2, 10, ttnn.bfloat4_b, 576, crs),
        _cb(3, 10, ttnn.bfloat4_b, 576, crs),
    ]
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
    ]
    ttnn.generic_op([tb_all] + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    return outs


def qsa_post_gate(dev, o_parts, f, nh=16, nkv=2):
    """110-core fused o_parts concat + nlp_concat_heads + o * sigmoid(f[:, gate]) -> bf8_b [1,1,S,nh*256]."""
    S = int(f.shape[-2])
    Rt = S // 32
    F_CT = int(f.shape[-1]) // 32
    GATE_COL0 = (nh + 2 * nkv) * 8  # Q(nh*8) + K(nkv*8) + V(nkv*8) = 160 (ND=1) or 80 (ND=2)
    if len(o_parts) == 5:
        o_split_mode = 1
        o_list = list(o_parts)
    elif len(o_parts) == 3:
        o_split_mode = 2
        o_list = list(o_parts) + [o_parts[0], o_parts[0]]
    else:
        o_split_mode = 0
        o_list = [o_parts[0]] * 5
    o_dt = o_parts[0].dtype
    o_pg = 1088 if o_dt == ttnn.bfloat8_b else 2048

    out = _alloc_cached(dev, ("o_gated", S, nh * 256), [1, 1, S, nh * 256], ttnn.bfloat8_b, ttnn.TILE_LAYOUT)

    n_units = Rt * nh
    rta_key = ("post_gate", id(dev), n_units)
    cached_rta = _RTA_CACHE.get(rta_key)
    if cached_rta is None:
        crs, cores = _core_range_set(dev, n_units)
        nc = len(cores)
        per, ex = divmod(n_units, nc)
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0 = 0
        for i, c in enumerate(cores):
            nu = per + (1 if i < ex else 0)
            rr[c.x][c.y] = [u0, nu]
            rc[c.x][c.y] = [nu]
            rw[c.x][c.y] = [u0, nu]
            u0 += nu
        _RTA_CACHE[rta_key] = (crs, rr, rc, rw)
    else:
        crs, rr, rc, rw = cached_rta

    in_r = [f] + o_list
    acc_r = [v for t in in_r for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    acc_w = ttnn.TensorAccessorArgs(out).get_compile_time_args()

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_post_gate_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[nh, F_CT, GATE_COL0, o_split_mode] + acc_r,
            runtime_args=rr,
            common_runtime_args=[t.buffer_address() for t in in_r] + [Rt],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_post_gate_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[],
            runtime_args=rc,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, os.environ.get("PFL_QSA_IDX_FID", "HiFi2")),
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "qsa_post_gate_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[nh] + acc_w,
            runtime_args=rw,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]

    cbs = [
        _cb(0,  16, o_dt,          o_pg, crs),  # cb_o
        _cb(1,  16, ttnn.bfloat8_b, 1088, crs), # cb_g
        _cb(2,   8, ttnn.bfloat16,  2048, crs), # cb_sg
        _cb(16, 16, ttnn.bfloat8_b, 1088, crs), # cb_out
    ]

    all_io = [f] + list(o_parts) + [out]
    ttnn.generic_op(all_io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
    return out


def _prime_turbo(qsa, k, v, f, session, start, P, kc_src=None):
    """Exact decode window priming (win, win2, kcw, ring) compatible with full & padded chunks."""
    from flash_qsa import ATT_WIN, CR, HD, IDXD
    S = int(k.shape[-2])
    off = (P - P % 32) - start
    if off == S:
        z512 = qsa._zeros([1, 1, 32, 2 * HD])
        for g in range(qsa.nkv):
            ttnn.copy(z512, qsa.win[session * qsa.nkv + g])
        if ATT_WIN:
            ttnn.copy(qsa._zeros([1, qsa.nkv, 32, 2 * HD]), qsa.win2[session])
    else:
        take = min(32, S - off)
        for g in range(qsa.nkv):
            vg = ttnn.typecast(ttnn.slice(v, [0, g, off, 0], [1, g + 1, off + take, HD]), ttnn.bfloat16)
            kg = ttnn.typecast(ttnn.slice(k, [0, g, off, 0], [1, g + 1, off + take, HD]), ttnn.bfloat16)
            sl = ttnn.concat([vg, kg], dim=-1)
            if take < 32:
                sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, 2 * HD])
            ttnn.copy(sl, qsa.win[session * qsa.nkv + g])
        qsa._win2_sync(session)

    j0 = P // CR
    offk = (j0 - j0 % 32) - start // CR
    Sp = S // CR
    z128 = qsa._zeros([1, 1, 32, IDXD])
    if offk == Sp:
        ttnn.copy(z128, qsa.kcw[session])
    elif kc_src is not None:
        take = min(32, Sp - offk)
        sl = ttnn.slice(kc_src, [0, 0, offk, 0], [1, 1, offk + take, IDXD])
        if take < 32:
            sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
        ttnn.copy(sl, qsa.kcw[session])
    elif qsa.kc is not None:
        take = min(32, Sp - offk)
        kc_r0 = start // CR + offk
        sl = ttnn.slice(qsa.kc, [session, 0, kc_r0, 0], [session + 1, 1, kc_r0 + take, IDXD])
        if take < 32:
            sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
        ttnn.copy(sl, qsa.kcw[session])

    rr = P % CR
    o2 = P - rr - start
    if o2 == S:
        ttnn.copy(z128, qsa.ring[session])
    else:
        take = min(32, S - o2)
        ki_c0 = (2 * qsa.nh + 2 * qsa.nkv) * HD + 4 * IDXD
        sl = ttnn.typecast(ttnn.slice(f, [0, 0, o2, ki_c0], [1, 1, o2 + take, ki_c0 + IDXD]), ttnn.bfloat16)
        if take < 32:
            sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
        ttnn.copy(sl, qsa.ring[session])


def prefill_turbo(qsa, x, session, start, valid, cos, sin):
    """Heroic PFL_QSA_TURBO=1 prefill path for QSA layers (supports C=8192, C=4096x2, C=2048, padded valid<C)."""
    from flash_qsa import CR, HD, TOPB
    dev = qsa.dev
    S = int(x.shape[-2])
    H_ = int(x.shape[-1])
    N_all = int(qsa._pf_wall.shape[-1])
    ck_wall = _ck(dev, os.environ.get("PFL_QSA_WALL_FID", "HiFi2"), fp32_acc=False, packer_l1=True)
    ck_wo = _ck(dev, os.environ.get("PFL_QSA_WO_FID", "LoFi"), fp32_acc=False, packer_l1=True)

    # 1. Fused w_all matmul [S, 2048] @ [2048, 9856] -> bf8_b (0.87-0.94 ms/L at S=8192)
    f = ttnn.matmul(
        x, qsa._pf_wall,
        program_config=cfg2d_turbo(dev, S, H_, N_all, in0_bf8=(x.dtype == ttnn.bfloat8_b), out_bf8=True, max_bw=16),
        compute_kernel_config=ck_wall,
        dtype=ttnn.bfloat8_b,
    )

    # 2. 110-core fused Q/K/V/qi RMSNorm+RoPE + direct RM self.kv slab write
    fast_8k = (S == 8192 and start == 0)
    use_2way = fast_8k and (qsa.nh <= 8) and os.environ.get("PFL_QSA_TP2_2WAY", "1") == "1"
    q_split_mode = (2 if use_2way else 1) if fast_8k else 0
    q_list, k, v, qi = qsa_qkv_prep(qsa, f, cos, sin, session, start, valid, q_split=q_split_mode)
    if os.environ.get("Q4_QSA_SPARSE_BF8", "0") == "1" or getattr(qsa, "_sbf8_ext_kv", None) is not None:
        from fl_qsa_prefill_sparse_bf8 import ensure_qsa_sparse_kv, kv_write_bf8
        _skc, _svc, _st32 = ensure_qsa_sparse_kv(qsa, session=session)
        _pt_dev = getattr(qsa, "_sbf8_ext_pt", None)
        kv_write_bf8(dev, k, v, _skc, _svc, start=start, mode_tile32=_st32, page_table=_pt_dev)

    _dmax = int(os.environ.get("PFL_DENSE_MAX_LK", "1000000000"))
    _keep_dense_kv = (start + S < _dmax)
    if _keep_dense_kv:
        if start == 0:
            qsa._pf_ks[session] = [k]
            qsa._pf_vs[session] = [v]
        else:
            qsa._pf_ks[session].append(k)
            qsa._pf_vs[session].append(v)
    else:
        qsa._pf_ks[session] = [k]
        qsa._pf_vs[session] = [v]

    # 3. 64-core fused FPU mean4 + RMSNorm(ikn) + block RoPE -> direct self.kc or shared kc_chunk + IdxStoreBF8
    if start == 0:
        bc, bs = qsa._const(("brope", start, S // CR), lambda: qsa._block_rope(start, S // CR))
    else:
        bc, bs = qsa._block_rope(start, S // CR)
    _lb = getattr(qsa, "_long_bf8", None)
    _kc_chunk = None
    if _lb is not None and _lb.idx_store is not None:
        _kc_chunk = _alloc_cached(dev, ("kc_chunk", S // CR), [1, 1, S // CR, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        qsa_idx_k_prep(qsa, f, bc, bs, session, start, kc_dst=_kc_chunk, kc_start=0)
        _lb.idx_store.append_prefill(_kc_chunk, nb_start=start // CR, n_blocks=S // CR)
        _kc_for_chunk0 = _kc_chunk
        _sess_for_chunk0 = 0
    else:
        qsa_idx_k_prep(qsa, f, bc, bs, session, start)
        _kc_for_chunk0 = qsa.kc
        _sess_for_chunk0 = session
    if start != 0:
        ttnn.deallocate(bc)
        ttnn.deallocate(bs)

    # 4. Prefix K, V (bf8_b)
    if len(qsa._pf_ks[session]) == 1:
        K, V = k, v
    else:
        K = ttnn.concat(qsa._pf_ks[session], dim=2)
        V = ttnn.concat(qsa._pf_vs[session], dim=2)

    # 5. Indexer + blk2mask_b4 + 1-wave bf8_b SDPA
    # On TP=2 (nh<=8): 2x3072 uses qc=256 (96 items = 1 full wave on 10x10 with 2x higher K/V DRAM reuse!);
    # 4x1536 uses qc=128 (96 items = 1 full wave).
    qc_m_def = "256" if (qsa.nh > 8 or use_2way) else "128"
    qc_c_def = "128" if qsa.nh <= 8 else "256"
    kc_def = "256"
    qc_m = int(os.environ.get("PFL_QSA_SDPA_QCM", qc_m_def))
    qc_c = int(os.environ.get("PFL_QSA_SDPA_QCC", qc_c_def))
    kc_s = int(os.environ.get("PFL_QSA_SDPA_KC", kc_def))
    sdpa_fid = os.environ.get("PFL_QSA_SDPA_FID", "HiFi2")
    sdpa_gm_s = os.environ.get("PFL_QSA_SDPA_GRID", "10,10")
    sdpa_gm = tuple(int(v) for v in sdpa_gm_s.split(","))
    sdpa_pc_c, sdpa_ck = _sdpa_cfg(dev, grid=(11, 10), qc=qc_c, kc=kc_s, fid=sdpa_fid)
    sdpa_pc_m15, _ = _sdpa_cfg(dev, grid=sdpa_gm, qc=qc_m, kc=kc_s, fid=sdpa_fid)
    sdpa_pc_m2k, _ = _sdpa_cfg(dev, grid=(8, 8) if qsa.nh > 8 else (10, 10), qc=qc_m, kc=kc_s, fid=sdpa_fid)

    if fast_8k:
        # Sub-chunk 0 (0..2048): pure causal SDPA
        K0 = ttnn.slice(K, [0, 0, 0, 0], [1, qsa.nkv, 2048, HD])
        V0 = ttnn.slice(V, [0, 0, 0, 0], [1, qsa.nkv, 2048, HD])
        o0 = ttnn.transformer.scaled_dot_product_attention(
            q_list[0], K0, V0, is_causal=True, scale=qsa.scale,
            program_config=sdpa_pc_c, compute_kernel_config=sdpa_ck,
        )
        ttnn.deallocate(K0); ttnn.deallocate(V0)

        # ONE fused indexer score + causal mask + ONE topk_large_indices for all 6144 masked rows!
        # Opt-in PFL_QSA_IDX_SP=1 (ND=2): each card computes 3072 balanced even/odd rows + 1 all_gather!
        nd_dev = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
        use_idx_sp = (os.environ.get("PFL_QSA_IDX_SP", "0") == "1") and (nd_dev >= 2 or getattr(qsa, "_idx_ag", None) is not None)
        if use_idx_sp:
            sc_h = qsa_idx_score_mask_sp2(dev, qi, _kc_for_chunk0, _sess_for_chunk0, qi_row_off=2048, S_m=6144, start_m=2048, nb_end=2048)
            tb_h = ttnn.experimental.topk_large_indices(sc_h, k=TOPB, valid_length=2048)
            tb_all = _all_gather_idx_tb(qsa, tb_h)
            ttnn.deallocate(tb_h)
            masks = blk2mask_b4_4way(dev, tb_all, topb=TOPB, two_way=use_2way, sp_parity=True)
            ttnn.deallocate(tb_all)
        else:
            sc = qsa_idx_score_mask(dev, qi, _kc_for_chunk0, _sess_for_chunk0, qi_row_off=2048, S_m=6144, start_m=2048, nb_end=2048)
            tb_all = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=2048)
            masks = blk2mask_b4_4way(dev, tb_all, topb=TOPB, two_way=use_2way, sp_parity=False)
            ttnn.deallocate(tb_all)

        # Masked sub-chunks: 2 x 3072 (TP=2 qc=256 1-wave) or 4 x 1536 (ND=1 qc=256 1-wave)
        o_parts = [o0]
        sub_sz = 3072 if use_2way else 1536
        n_sub = 2 if use_2way else 4
        for si in range(n_sub):
            off = 2048 + si * sub_sz
            lk = off + sub_sz
            K_sub = K if lk == 8192 else ttnn.slice(K, [0, 0, 0, 0], [1, qsa.nkv, lk, HD])
            V_sub = V if lk == 8192 else ttnn.slice(V, [0, 0, 0, 0], [1, qsa.nkv, lk, HD])
            o_sub = ttnn.transformer.scaled_dot_product_attention(
                q_list[si + 1], K_sub, V_sub, attn_mask=masks[si], is_causal=False, scale=qsa.scale,
                program_config=sdpa_pc_m15, compute_kernel_config=sdpa_ck,
            )
            if lk != 8192:
                ttnn.deallocate(K_sub); ttnn.deallocate(V_sub)
            o_parts.append(o_sub)
        o_gated = qsa_post_gate(dev, o_parts, f, nh=qsa.nh, nkv=qsa.nkv)
        for op in o_parts:
            ttnn.deallocate(op)
        for qp in q_list:
            ttnn.deallocate(qp)
    else:
        q_full = q_list[0]
        nb_end = (start + S) // CR
        if nb_end <= TOPB:
            o = ttnn.transformer.scaled_dot_product_attention(
                q_full, K, V, is_causal=True, scale=qsa.scale,
                program_config=sdpa_pc_c, compute_kernel_config=sdpa_ck,
            )
        else:
            B_c = TOPB * CR  # 2048
            o_parts = []
            if start < B_c:
                # Causal prefix rows [0 .. B_c - start)
                c_len = B_c - start
                qc0 = ttnn.slice(q_full, [0, 0, 0, 0], [1, qsa.nh, c_len, HD])
                Kc0 = ttnn.slice(K, [0, 0, 0, 0], [1, qsa.nkv, B_c, HD])
                Vc0 = ttnn.slice(V, [0, 0, 0, 0], [1, qsa.nkv, B_c, HD])
                o_parts.append(ttnn.transformer.scaled_dot_product_attention(
                    qc0, Kc0, Vc0, is_causal=True, scale=qsa.scale,
                    program_config=sdpa_pc_c, compute_kernel_config=sdpa_ck,
                ))
                ttnn.deallocate(qc0); ttnn.deallocate(Kc0); ttnn.deallocate(Vc0)
                m_off = c_len
            else:
                m_off = 0

            S_m = S - m_off
            if _lb is not None and _lb.idx_store is not None and start > 0:
                qi_m = qi if m_off == 0 else ttnn.slice(qi, [0, 0, m_off, 0], [1, int(qi.shape[1]), S, int(qi.shape[3])])
                tb_all = _lb.idx_mod.idx_topk_prefill(
                    dev, qi_m, _lb.idx_store, start_pos=start + m_off, nb_end=nb_end,
                    fid=_lb.idx_pf_fid, topk=TOPB, sp_n=1,
                )
                if qi_m is not qi:
                    ttnn.deallocate(qi_m)
            else:
                sc = qsa_idx_score_mask(dev, qi, _kc_for_chunk0, _sess_for_chunk0, qi_row_off=m_off, S_m=S_m, start_m=start + m_off, nb_end=nb_end)
                tb_all = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=nb_end)

            # Sub-chunk masked rows into 1-wave slices: 4096 -> (1536, 1536, 1024); 1536-mult -> 1536; else 2048/S_m
            if S_m == 4096:
                sub_lens = (1536, 1536, 1024)
            elif S_m % 1536 == 0 and S_m >= 1536:
                sub_lens = (1536,) * (S_m // 1536)
            elif S_m % 2048 == 0 and S_m > 2048:
                sub_lens = (2048,) * (S_m // 2048)
            else:
                sub_lens = (S_m,)
            sub_off = 0
            for b_sub in sub_lens:
                pc_m = sdpa_pc_m15 if b_sub == 1536 else sdpa_pc_m2k
                cur_off = m_off + sub_off
                st_sub = start + cur_off
                lk = st_sub + b_sub
                q_sub = q_full if (cur_off == 0 and b_sub == S) else ttnn.slice(q_full, [0, 0, cur_off, 0], [1, qsa.nh, cur_off + b_sub, HD])
                K_sub = K if lk == start + S else ttnn.slice(K, [0, 0, 0, 0], [1, qsa.nkv, lk, HD])
                V_sub = V if lk == start + S else ttnn.slice(V, [0, 0, 0, 0], [1, qsa.nkv, lk, HD])
                mask_sub = blk2mask_b4(dev, tb_all, start=st_sub, tb_row0=sub_off, S_sub=b_sub, Lk=lk, topb=TOPB)
                o_parts.append(ttnn.transformer.scaled_dot_product_attention(
                    q_sub, K_sub, V_sub, attn_mask=mask_sub, is_causal=False, scale=qsa.scale,
                    program_config=pc_m, compute_kernel_config=sdpa_ck,
                ))
                if q_sub is not q_full: ttnn.deallocate(q_sub)
                if K_sub is not K: ttnn.deallocate(K_sub); ttnn.deallocate(V_sub)
                sub_off += b_sub
            ttnn.deallocate(tb_all)
            o = o_parts[0] if len(o_parts) == 1 else ttnn.concat(o_parts, dim=2)
            if len(o_parts) > 1:
                for op in o_parts:
                    ttnn.deallocate(op)
        o_gated = qsa_post_gate(dev, [o], f, nh=qsa.nh, nkv=qsa.nkv)
        ttnn.deallocate(o)
        ttnn.deallocate(q_full)

    # 6. Fast wo matmul [S, 4096] bf8_b @ [4096, 2048] bf8_b -> bf16/bf8_b (0.388 ms/L at S=8192)
    rs_bf8 = (os.environ.get("PFL_RS_BF8", "0") == "1" and hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1 and S >= 4096)
    out = ttnn.matmul(
        o_gated, qsa.wo,
        program_config=cfg2d_turbo(dev, S, int(o_gated.shape[-1]), int(qsa.wo.shape[-1]), in0_bf8=True, out_bf8=rs_bf8, max_bw=16),
        compute_kernel_config=ck_wo,
        dtype=ttnn.bfloat8_b if rs_bf8 else ttnn.bfloat16,
    )

    # 7. Exact decode window priming
    _prime_turbo(qsa, k, v, f, session, start, start + valid, kc_src=_kc_chunk)
    ttnn.deallocate(qi)
    ttnn.deallocate(f)
    if len(qsa._pf_ks[session]) > 1:
        ttnn.deallocate(K); ttnn.deallocate(V)
    if not _keep_dense_kv:
        qsa._pf_ks[session].clear()
        qsa._pf_vs[session].clear()
        ttnn.deallocate(k)
        ttnn.deallocate(v)
    qsa.pos[session] = start + valid
    return out


_SPARSE_CAUSAL_MASK = {}


def _sparse_sub_mask(dev, s0, S_sub, S):
    """In-chunk block causality additive mask [1, 1, S_sub, S//4] bf16 TILE:
    block j (global block start//4 + j) is visible to row (start + s0 + r) iff 4*j + 3 <= s0 + r."""
    from flash_qsa import CR
    key = (id(dev), s0, S_sub, S)
    m = _SPARSE_CAUSAL_MASK.get(key)
    if m is None:
        nbc = S // CR
        r = torch.arange(s0, s0 + S_sub).view(S_sub, 1)
        j = torch.arange(nbc).view(1, nbc)
        mt = torch.where((j * CR + CR - 1) <= r, 0.0, float("-inf")).view(1, 1, S_sub, nbc).to(torch.bfloat16)
        m = ttnn.from_torch(mt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _SPARSE_CAUSAL_MASK[key] = m
    return m


def prefill_turbo_sparse(qsa, x, session, start, valid, cos, sin):
    """Long-context (start + S > PFL_DENSE_MAX_LK, 16k..1M) fast sparse QSA prefill:
    - Fused w_all matmul + 110-core qsa_qkv_prep (direct RM self.kv write) + 64-core qsa_idx_k_prep (direct self.kc write)
    - Sub-chunked indexer_score_dsa + topk_large_indices + on-card _indices_dev + sparse_sdpa (O(1) SDPA to 1M!)
    - Fused qsa_post_gate + 2D-mcast wo out_proj. Peak scratch < 1.2 GiB even at 1,048,576 tokens!
    """
    from flash_qsa import CR, HD, TOPB, ATT_PAD
    dev = qsa.dev
    S = int(x.shape[-2])
    H_ = int(x.shape[-1])
    N_all = int(qsa._pf_wall.shape[-1])
    nb0 = start // CR
    nbc = S // CR
    nb_end = (start + S) // CR

    ck_wall = _ck(dev, os.environ.get("PFL_QSA_WALL_FID", "HiFi2"), fp32_acc=False, packer_l1=True)
    ck_wo = _ck(dev, os.environ.get("PFL_QSA_WO_FID", "LoFi"), fp32_acc=False, packer_l1=True)

    # 1. Fused w_all matmul -> bf8_b
    f = ttnn.matmul(
        x, qsa._pf_wall,
        program_config=cfg2d_turbo(dev, S, H_, N_all, in0_bf8=(x.dtype == ttnn.bfloat8_b), out_bf8=True, max_bw=16),
        compute_kernel_config=ck_wall,
        dtype=ttnn.bfloat8_b,
    )

    # 2. 110-core fused Q/K/V/qi RMSNorm+RoPE + zero-copy blk4 KV write (drop k, v immediately!)
    _lb = getattr(qsa, "_long_bf8", None)
    use_sbf8 = (os.environ.get("Q4_QSA_SPARSE_BF8", "0") == "1") or (getattr(qsa, "_sbf8_ext_kv", None) is not None)
    q_list, k, v, qi = qsa_qkv_prep(qsa, f, cos, sin, session, start, valid, q_split=0)
    if use_sbf8:
        from fl_qsa_prefill_sparse_bf8 import ensure_qsa_sparse_kv, kv_write_bf8, prefill_sparse_qsa_bf8, qsa_sparse_bf8_cfg
        _skc, _svc, _st32 = ensure_qsa_sparse_kv(qsa, session=session)
        _pt_dev = getattr(qsa, "_sbf8_ext_pt", None)
        kv_write_bf8(dev, k, v, _skc, _svc, start=start, mode_tile32=_st32, page_table=_pt_dev)
    ttnn.deallocate(k)
    ttnn.deallocate(v)
    q_full = q_list[0]  # [1, nh, S, 256] bf8_b TILE

    # 3. 64-core fused FPU mean4 + RMSNorm(ikn) + block RoPE -> direct self.kc OR shared kc_chunk + IdxStoreBF8!
    bc, bs = qsa._block_rope(start, nbc)
    _kc_chunk = None
    if _lb is not None and _lb.idx_store is not None:
        _kc_chunk = _alloc_cached(dev, ("kc_chunk", nbc), [1, 1, nbc, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT)
        qsa_idx_k_prep(qsa, f, bc, bs, session, start, kc_dst=_kc_chunk, kc_start=0)
        _lb.idx_store.append_prefill(_kc_chunk, nb_start=nb0, n_blocks=nbc)
    else:
        qsa_idx_k_prep(qsa, f, bc, bs, session, start)
    ttnn.deallocate(bc)
    ttnn.deallocate(bs)

    # 4. Top-512 block selection + Sparse Attention!
    if nb_end <= 32768:
        S_sub = min(S, 2048)
    elif nb_end <= 131072:
        S_sub = min(S, 1024)
    else:
        S_sub = min(S, 512)
    S_sub = max(128, (S_sub // 128) * 128)
    if use_sbf8:
        if _lb is not None and _lb.idx_store is not None:
            # Card 1 Kernel B: 110c 1-pass bf8 indexer + SFPU bitmask Top-512 (0 MB score scratch, SP2 on ND=2!)
            nd_dev = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
            use_sp2 = (nd_dev == 2) and (S % 64 == 0) and (os.environ.get("Q4_LONG_IDX_SP2", "0") == "1")
            if use_sp2:
                tb_half = _lb.idx_mod.idx_topk_prefill(
                    dev, qi, _lb.idx_store, start_pos=start, nb_end=nb_end,
                    fid=_lb.idx_pf_fid, topk=TOPB, sp_n=2,
                )
                ttnn.deallocate(qi)
                tb_all = _all_gather_idx_tb(qsa, tb_half)
                ttnn.deallocate(tb_half)
            else:
                tb_all = _lb.idx_mod.idx_topk_prefill(
                    dev, qi, _lb.idx_store, start_pos=start, nb_end=nb_end,
                    fid=_lb.idx_pf_fid, topk=TOPB, sp_n=1,
                )
                ttnn.deallocate(qi)
        else:
            tb_parts = []
            for s0 in range(0, S, S_sub):
                se = min(S, s0 + S_sub)
                sn = se - s0
                qi_s = qi if (s0 == 0 and sn == S) else ttnn.slice(qi, [0, 0, s0, 0], [1, int(qi.shape[1]), se, int(qi.shape[3])])
                sc = ttnn.experimental.indexer_score_dsa(
                    qi_s, qsa.kc, qsa._w(sn), chunk_start_idx=nb_end, cache_batch_idx=session
                )
                if qi_s is not qi:
                    ttnn.deallocate(qi_s)
                if sc.dtype != ttnn.bfloat16:
                    sc_b = ttnn.typecast(sc, ttnn.bfloat16)
                    ttnn.deallocate(sc)
                    sc = sc_b
                reg = ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, nb0], [1, 1, sn, nb_end]), ttnn.TILE_LAYOUT)
                reg_m = ttnn.add(reg, _sparse_sub_mask(dev, s0, sn, S))
                ttnn.deallocate(reg)
                reg_rm = ttnn.to_layout(reg_m, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(reg_m)
                ttnn.experimental.slice_write(reg_rm, sc, [0, 0, 0, nb0], [1, 1, sn, nb_end], [1, 1, 1, 1])
                ttnn.deallocate(reg_rm)
                tb = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=nb_end)
                ttnn.deallocate(sc)
                tb_parts.append(tb)
            ttnn.deallocate(qi)
            tb_all = tb_parts[0] if len(tb_parts) == 1 else ttnn.concat(tb_parts, dim=2)
            if len(tb_parts) > 1:
                for tp in tb_parts:
                    ttnn.deallocate(tp)
        _, _sfid, _saprx = qsa_sparse_bf8_cfg()
        o_cat = prefill_sparse_qsa_bf8(
            dev, q_full, _skc, _svc, tb_all, start=start, nh=qsa.nh, nkv=qsa.nkv,
            mode_tile32=_st32, math_fidelity=_sfid, exp_approx=_saprx, page_table=_pt_dev,
        )
        ttnn.deallocate(tb_all)
        ttnn.deallocate(q_full)
    else:
        fmt = ttnn.transformer.SparseKVFormat.BF16 if qsa.kv_fmt == "bf16" else ttnn.transformer.SparseKVFormat.FP8_E4M3
        nh_g = qsa.nh // qsa.nkv
        q_full_bf16 = ttnn.typecast(q_full, ttnn.bfloat16) if q_full.dtype != ttnn.bfloat16 else q_full
        if q_full_bf16 is not q_full:
            ttnn.deallocate(q_full)

        o_parts = []
        for s0 in range(0, S, S_sub):
            se = min(S, s0 + S_sub)
            sn = se - s0
            qi_s = qi if (s0 == 0 and sn == S) else ttnn.slice(qi, [0, 0, s0, 0], [1, int(qi.shape[1]), se, int(qi.shape[3])])
            sc = ttnn.experimental.indexer_score_dsa(
                qi_s, qsa.kc, qsa._w(sn), chunk_start_idx=nb_end, cache_batch_idx=session
            )
            if qi_s is not qi:
                ttnn.deallocate(qi_s)
            if sc.dtype != ttnn.bfloat16:
                sc_b = ttnn.typecast(sc, ttnn.bfloat16)
                ttnn.deallocate(sc)
                sc = sc_b
            # Apply in-chunk block causality mask on cols [nb0 .. nb_end)
            reg = ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, nb0], [1, 1, sn, nb_end]), ttnn.TILE_LAYOUT)
            reg_m = ttnn.add(reg, _sparse_sub_mask(dev, s0, sn, S))
            ttnn.deallocate(reg)
            reg_rm = ttnn.to_layout(reg_m, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(reg_m)
            ttnn.experimental.slice_write(reg_rm, sc, [0, 0, 0, nb0], [1, 1, sn, nb_end], [1, 1, 1, 1])
            ttnn.deallocate(reg_rm)

            tb = ttnn.experimental.topk_large_indices(sc, k=TOPB, valid_length=nb_end)
            ttnn.deallocate(sc)
            idx_t = qsa._indices_dev(tb, list(range(start + s0, start + se)))
            ttnn.deallocate(tb)

            q_s = q_full_bf16 if (s0 == 0 and sn == S) else ttnn.slice(q_full_bf16, [0, 0, s0, 0], [1, qsa.nh, se, HD])
            g_outs = []
            for g in range(qsa.nkv):
                qg = q_s if qsa.nkv == 1 else ttnn.slice(q_s, [0, g * nh_g, 0, 0], [1, (g + 1) * nh_g, sn, HD])
                qg_rm = ttnn.to_layout(qg, ttnn.ROW_MAJOR_LAYOUT)
                if qg is not q_s:
                    ttnn.deallocate(qg)
                qp = ttnn.pad(qg_rm, padding=[(0, 0), (0, 32 - nh_g), (0, 0), (HD, 0)], value=0.0)
                ttnn.deallocate(qg_rm)
                o_g = ttnn.transformer.sparse_sdpa(
                    qp, qsa.kv, idx_t, v_dim=HD, kv_format=fmt, scale=qsa.scale,
                    k_chunk_size=128, cache_batch_idx=session * qsa.nkv + g,
                )
                ttnn.deallocate(qp)
                o_gt = ttnn.to_layout(o_g, ttnn.TILE_LAYOUT)
                ttnn.deallocate(o_g)
                o_sl = ttnn.slice(o_gt, [0, 0, 0, 0], [1, nh_g, sn, HD])
                ttnn.deallocate(o_gt)
                g_outs.append(o_sl)
            if q_s is not q_full_bf16:
                ttnn.deallocate(q_s)
            ttnn.deallocate(idx_t)
            o_sub = g_outs[0] if qsa.nkv == 1 else ttnn.concat(g_outs, dim=1)
            if qsa.nkv > 1:
                for go in g_outs:
                    ttnn.deallocate(go)
            o_parts.append(o_sub)

        ttnn.deallocate(q_full_bf16)
        ttnn.deallocate(qi)

        # 5. Fused post-gate + 2D-mcast wo out_proj
        o_cat = o_parts[0] if len(o_parts) == 1 else ttnn.concat(o_parts, dim=2)
        if len(o_parts) > 1:
            for op in o_parts:
                ttnn.deallocate(op)
    o_gated = qsa_post_gate(dev, [o_cat], f, nh=qsa.nh, nkv=qsa.nkv)
    ttnn.deallocate(o_cat)
    # Prime decode ring & kcw for non-aligned chunk boundaries (e.g. valid < S)
    if _kc_chunk is not None or qsa.kc is not None:
        from flash_qsa import IDXD
        P_end = start + valid
        z128 = qsa._zeros([1, 1, 32, IDXD])
        j0 = P_end // CR
        offk = (j0 - j0 % 32) - start // CR
        Sp = S // CR
        if offk == Sp:
            ttnn.copy(z128, qsa.kcw[session])
        elif _kc_chunk is not None:
            take = min(32, Sp - offk)
            sl = ttnn.slice(_kc_chunk, [0, 0, offk, 0], [1, 1, offk + take, IDXD])
            if take < 32:
                sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
            ttnn.copy(sl, qsa.kcw[session])
        else:
            take = min(32, Sp - offk)
            kc_r0 = start // CR + offk
            sl = ttnn.slice(qsa.kc, [session, 0, kc_r0, 0], [session + 1, 1, kc_r0 + take, IDXD])
            if take < 32:
                sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
            ttnn.copy(sl, qsa.kcw[session])
        rr = P_end % CR
        o2 = P_end - rr - start
        if o2 == S:
            ttnn.copy(z128, qsa.ring[session])
        else:
            take = min(32, S - o2)
            ki_c0 = (2 * qsa.nh + 2 * qsa.nkv) * HD + 4 * IDXD
            sl = ttnn.typecast(ttnn.slice(f, [0, 0, o2, ki_c0], [1, 1, o2 + take, ki_c0 + IDXD]), ttnn.bfloat16)
            if take < 32:
                sl = ttnn.slice(qsa._pad32(sl), [0, 0, 0, 0], [1, 1, 32, IDXD])
            ttnn.copy(sl, qsa.ring[session])
    ttnn.deallocate(f)

    rs_bf8 = (os.environ.get("PFL_RS_BF8", "0") == "1" and hasattr(dev, "get_num_devices") and dev.get_num_devices() > 1 and S >= 4096)
    out_dt = ttnn.bfloat8_b if rs_bf8 else ttnn.bfloat16
    out = ttnn.matmul(
        o_gated, qsa.wo,
        program_config=cfg2d_turbo(dev, S, qsa.nh * HD, H_, in0_bf8=True, out_bf8=(out_dt == ttnn.bfloat8_b), max_bw=16),
        compute_kernel_config=ck_wo,
        dtype=out_dt,
    )
    # NOTE: o_gated is _alloc_cached persistent scratch; never deallocate it!
    qsa.pos[session] = start + valid
    return out
