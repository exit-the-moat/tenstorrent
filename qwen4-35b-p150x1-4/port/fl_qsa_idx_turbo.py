# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# fl_qsa_idx_turbo.py: 1M-Context Compact bfloat8_b QSA Indexer + 110-Core RISC-V Top-512!
# Opt-in via Q4_QSA_IDX_TURBO=1 (default OFF).
#
# Public API:
#   - IdxStoreBF8: compact 1M bfloat8_b key-page store ([MAX_NB//32, 4352] uint8 RM DRAM = 34 MiB/L @ 1M!)
#       * append_prefill(k_tile, nb_start): pack [1, 1, N*32, 128] bf16/bf8 TILE -> k_pages @ nb_start//32
#       * append_decode(k_blk, blk_idx):    update 32-block bf16 tail slab -> pack 1 bf8 page -> k_pages
#   - pack_q_r8(dev, q_idx, out=None):      4-core trace-safe [1, 4, R<=8, 128] -> [1, 1, 32, 128] bf16 TILE
#   - idx_topk_decode(dev, q, store, vlen, r_rows=8, out=None, q_is_packed=False, fid="HiFi2"):
#       110-core 1-pass R=1..8 bfloat8_b indexer + local Top-32 min-heap + parallel R-core O(N) radix merge
#   - idx_topk_prefill(dev, q_idx, store, start_pos, nb_end, out=None, fid="LoFi"):
#       110-core 1-pass 8k/4k-chunk bfloat8_b indexer (10-row NOC_0 mcast + SFPU 32-bit hit bitmask +
#       1-load zero-skip + 2-pass relative-hist compact + P-way row-split last wave; 0 MB score DRAM scratch!)

import math
import os
import struct
import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_idx")

IDXH = 4
IDXD = 128
CR = 4
TOPB = 512
PB_K = 4352  # 4 bfloat8_b tiles = 32 compressed key blocks x 128 dims
SCALE_F32 = 1.0 / math.sqrt(float(IDXD))
SCALE_BITS = struct.unpack("<I", struct.pack("<f", SCALE_F32))[0]

RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

ENABLED = os.environ.get("Q4_QSA_IDX_TURBO", "0") == "1"

_GEOM_CACHE = {}
_VLEN_CACHE = {}
_STEP_VIEWS_CACHE = {}


def _is_mesh(dev):
    return hasattr(dev, "get_num_devices")


def _rep(dev, t, dtype, layout, mc=DRAM):
    if _is_mesh(dev):
        return ttnn.from_torch(
            t, dtype=dtype, layout=layout, device=dev, memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


def _hmk(dev, t, dtype, layout):
    if _is_mesh(dev):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    return ttnn.from_torch(t, dtype=dtype, layout=layout)


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def _get_geom(dev):
    k = id(dev)
    ginfo = _GEOM_CACHE.get(k)
    if ginfo is not None:
        return ginfo

    g = dev.compute_with_storage_grid_size()
    assert g.x >= 11 and g.y >= 10, f"Expected >=11x10 Blackhole grid, got {g.x}x{g.y}"
    gx, gy = 11, 10
    nc = gx * gy
    crs110 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    crs4 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})

    def phys(x, y):
        c = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x, c.y

    rta_cid = ttnn.RuntimeArgs()
    rta_pf = ttnn.RuntimeArgs()
    for y in range(gy):
        rx0, ry0 = phys(0, y)
        rx1, ry1 = phys(gx - 1, y)
        assert rx0 <= rx1 and ry0 == ry1
        for x in range(gx):
            cid = y * gx + x
            rta_cid[x][y] = [cid]
            rta_pf[x][y] = [cid, x, y, 1 if x == 0 else 0, rx0, ry0, rx0, ry0, rx1, ry1]

    rta_q4 = ttnn.RuntimeArgs()
    for i in range(4):
        rta_q4[i][0] = [i]

    merge_xy = []
    for r in range(8):
        mx, my = phys(r, 0)
        merge_xy.extend([mx, my])

    eye_t = torch.zeros(32, 32, dtype=torch.bfloat16)
    eye_t[0:16, 0] = 1.0
    # Persistent across traces -> MUST live in DRAM (replicated on mesh)
    eye_bf8 = _rep(dev, eye_t.reshape(1, 1, 32, 32).contiguous(), ttnn.bfloat8_b, TILE, DRAM)
    crs1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    nd = dev.get_num_devices() if _is_mesh(dev) else 1
    if nd > 1:
        cid_t = torch.zeros(nd, 1, 1, 16, dtype=torch.int32)
        for d_i in range(nd):
            cid_t[d_i, 0, 0, 0] = d_i
        card_id_dev = ttnn.from_torch(
            cid_t, dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )
    else:
        card_id_dev = _rep(dev, torch.zeros(1, 1, 1, 16, dtype=torch.int32), ttnn.uint32, RM, DRAM)

    ginfo = dict(
        gx=gx, gy=gy, nc=nc, nd=nd,
        crs110=crs110, crs4=crs4, crs1=crs1,
        rta_cid=rta_cid, rta_pf=rta_pf, rta_q4=rta_q4,
        merge_xy=merge_xy,
        eye_bf8=eye_bf8,
        card_id_dev=card_id_dev,
    )
    _GEOM_CACHE[k] = ginfo
    return ginfo


def _pack_bf8_tiles_to_pages(dev, src_bf8_tile, dst_pages, n_pages: int, page_off: int, page_table=None):
    """Pack n_pages key-tiles from bfloat8_b TILE [1, 1, n_pages*32, 128] -> dst_pages[page_off..]."""
    gi = _get_geom(dev)
    use_pt = 1 if page_table is not None else 0
    pt_bytes = int(page_table.shape[-1]) * 4 if page_table is not None else 0
    cbs = [
        ttnn.CBDescriptor(
            total_size=PB_K,
            core_ranges=gi["crs110"],
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=PB_K)],
        )
    ]
    if page_table is not None:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=pt_bytes,
                core_ranges=gi["crs110"],
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=pt_bytes)],
            )
        )
    io = [src_bf8_tile, dst_pages] + ([page_table] if page_table is not None else [])
    crta = [src_bf8_tile.buffer_address(), dst_pages.buffer_address(), int(n_pages), int(page_off)] + (
        [page_table.buffer_address()] if page_table is not None else []
    )
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "idx_pack_bf8_dm.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[gi["nc"], use_pt, pt_bytes] + _acc(*io),
        runtime_args=gi["rta_cid"],
        common_runtime_args=crta,
        config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))


class IdxStoreBF8:
    """Compact 1M-context bfloat8_b QSA compressed key store (34.0 MiB/layer at 1,048,576 tokens!).

    Layout: k_pages [1, 1, max_pages, 4352] uint8 RM in DRAM.
      Page bt (0 .. max_pages-1) holds 4 contiguous bfloat8_b tiles [32, 32] = 32 blocks x 128 dims.
    """

    def __init__(self, dev, max_tokens: int = 1_048_576, alloc_tail: bool = True, page_table_dev=None):
        self.dev = dev
        self.max_tokens = int(max_tokens)
        self.max_blocks = ((self.max_tokens // CR) + 31) // 32 * 32
        self.max_pages = self.max_blocks // 32
        self.k_pages = ttnn.empty(
            (1, 1, self.max_pages, PB_K), dtype=ttnn.uint8, layout=RM, device=dev, memory_config=DRAM
        )
        self.nb_valid = 0
        # 32-block bf16 host/device tail slab for sub-tile decode appends (8 KB)
        self._tail_host = torch.zeros(32, IDXD, dtype=torch.bfloat16) if alloc_tail else None
        self._tail_page = -1
        # Persistent ROW_MAJOR decode ring (4x128 = 1 KB) & kcw (32x128 = 8 KB) for 1-op qsa_idx_ring_pack_dm!
        self.ring_rm = ttnn.zeros((1, 1, CR, IDXD), dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM)
        self.kcw_rm = ttnn.zeros((1, 1, 32, IDXD), dtype=ttnn.bfloat16, layout=RM, device=dev, memory_config=DRAM)
        self.page_table_dev = page_table_dev

    def zero_ring(self):
        ttnn.copy_host_to_device_tensor(
            _hmk(self.dev, torch.zeros((1, 1, CR, IDXD), dtype=torch.bfloat16), ttnn.bfloat16, RM),
            self.ring_rm,
        )

    @property
    def dram_mb(self) -> float:
        return (self.max_pages * PB_K) / (1024.0 * 1024.0)

    def reset(self):
        self.nb_valid = 0
        self._tail_page = -1
        if self._tail_host is not None:
            self._tail_host.zero_()

    def append_prefill(self, k_idx_tile, nb_start: int, n_blocks: int = None):
        """Append tile-aligned prefill key blocks [1, 1, N, 128] (bf16 or bf8 TILE) at nb_start (multiple of 32)."""
        assert nb_start % 32 == 0, f"nb_start must be multiple of 32, got {nb_start}"
        nb = int(k_idx_tile.shape[-2]) if n_blocks is None else int(n_blocks)
        assert nb % 32 == 0, f"n_blocks must be multiple of 32, got {nb}"
        n_pages = nb // 32
        page_off = nb_start // 32
        assert page_off + n_pages <= self.max_pages

        if k_idx_tile.dtype == ttnn.bfloat8_b:
            src_bf8 = k_idx_tile
            own = False
        else:
            src_bf8 = ttnn.typecast(k_idx_tile, ttnn.bfloat8_b, memory_config=DRAM)
            own = True
        _pack_bf8_tiles_to_pages(self.dev, src_bf8, self.k_pages, n_pages=n_pages, page_off=page_off, page_table=getattr(self, "page_table_dev", None))
        if own:
            ttnn.deallocate(src_bf8)
        self.nb_valid = max(self.nb_valid, nb_start + nb)

    def append_prefill_torch(self, k_torch: torch.Tensor, nb_start: int = 0, chunk_blocks: int = 16384):
        """Stream-load a large [Nb, 128] torch tensor into k_pages in bounded chunks (low host/device scratch!)."""
        nb_tot = int(k_torch.shape[0])
        pad_tot = ((nb_tot + 31) // 32) * 32
        for off in range(0, pad_tot, chunk_blocks):
            end = min(off + chunk_blocks, pad_tot)
            n_c = end - off
            if end <= nb_tot:
                sub = k_torch[off:end]
            else:
                sub = torch.zeros(n_c, IDXD, dtype=k_torch.dtype)
                if off < nb_tot:
                    sub[:nb_tot - off] = k_torch[off:nb_tot]
            t_bf8 = ttnn.from_torch(
                sub.reshape(1, 1, n_c, IDXD).contiguous(),
                dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev, memory_config=DRAM,
            )
            self.append_prefill(t_bf8, nb_start=nb_start + off, n_blocks=n_c)
            ttnn.deallocate(t_bf8)
        self.nb_valid = max(self.nb_valid, nb_start + nb_tot)

    def append_decode(self, k_blk_torch: torch.Tensor, blk_idx: int):
        """Append 1 compressed key block [128] (or [1, 128]) at blk_idx; updates tail slab & packs 1 bf8 page."""
        pg = blk_idx // 32
        row = blk_idx % 32
        assert pg < self.max_pages
        if self._tail_host is None:
            self._tail_host = torch.zeros(32, IDXD, dtype=torch.bfloat16)
        if pg != self._tail_page:
            self._tail_host.zero_()
            self._tail_page = pg
        self._tail_host[row] = k_blk_torch.reshape(IDXD).to(torch.bfloat16)
        t_bf8 = ttnn.from_torch(
            self._tail_host.reshape(1, 1, 32, IDXD).contiguous(),
            dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev, memory_config=L1,
        )
        _pack_bf8_tiles_to_pages(self.dev, t_bf8, self.k_pages, n_pages=1, page_off=pg)
        ttnn.deallocate(t_bf8)
        self.nb_valid = max(self.nb_valid, blk_idx + 1)


def pack_q_r8(dev, q_idx, out=None):
    """4-core on-card trace-safe pack: [1, 4, R<=8, 128] bf16 TILE -> [1, 1, 32, 128] bf16 TILE (row h*8 + r)."""
    gi = _get_geom(dev)
    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, IDXD]), ttnn.bfloat16, TILE, dev, L1)
    cb0 = ttnn.CBDescriptor(
        total_size=2048,
        core_ranges=gi["crs4"],
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
    )
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "idx_pack_q_r8_dm.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs4"],
        compile_time_args=_acc(q_idx, out),
        runtime_args=gi["rta_q4"],
        common_runtime_args=[q_idx.buffer_address(), out.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op([q_idx, out], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb0]))
    return out


def make_vlen_dev(dev, vlens, buf=None):
    """Build or update a 64-B trace-safe uint32 RM DRAM device tensor containing vlen[0..R-1]."""
    arr = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    if isinstance(vlens, int):
        arr[0, 0, 0, 0] = int(vlens)
    else:
        for i, v in enumerate(vlens):
            arr[0, 0, 0, i] = int(v)
    if buf is None:
        return _rep(dev, arr, ttnn.uint32, RM, DRAM)
    ttnn.copy_host_to_device_tensor(_hmk(dev, arr, ttnn.uint32, RM), buf)
    return buf


def get_vlen_dev(dev, R=8):
    key = (id(dev), int(R))
    buf = _VLEN_CACHE.get(key)
    if buf is None:
        buf = make_vlen_dev(dev, [0] * int(R))
        _VLEN_CACHE[key] = buf
    return buf


def prepare_vlen_step(dev, vlens, R=None):
    R_eff = (1 if isinstance(vlens, int) else len(vlens)) if R is None else int(R)
    buf = get_vlen_dev(dev, R_eff)
    return make_vlen_dev(dev, vlens, buf=buf)


class LongStepViews:
    """Persistent zero-op-in-trace step RoPE & block-RoPE buffers shared across all 10 QSA layers."""

    def __init__(self, dev, R=8):
        self.dev = dev
        self.R = int(R)
        self.cos256 = _rep(dev, torch.zeros(1, 1, self.R, 256, dtype=torch.bfloat16), ttnn.bfloat16, TILE, DRAM)
        self.sin256 = _rep(dev, torch.zeros(1, 1, self.R, 256, dtype=torch.bfloat16), ttnn.bfloat16, TILE, DRAM)
        self.cos128 = _rep(dev, torch.zeros(1, 1, self.R, 128, dtype=torch.bfloat16), ttnn.bfloat16, TILE, DRAM)
        self.sin128 = _rep(dev, torch.zeros(1, 1, self.R, 128, dtype=torch.bfloat16), ttnn.bfloat16, TILE, DRAM)
        self.bcs_rm = _rep(dev, torch.zeros(1, 1, self.R, 128, dtype=torch.bfloat16), ttnn.bfloat16, RM, DRAM)
        self._c256_h = torch.ones(1, 1, self.R, 256, dtype=torch.bfloat16)
        self._s256_h = torch.zeros(1, 1, self.R, 256, dtype=torch.bfloat16)
        self._c128_h = torch.ones(1, 1, self.R, 128, dtype=torch.bfloat16)
        self._s128_h = torch.zeros(1, 1, self.R, 128, dtype=torch.bfloat16)
        self._bcs_h  = torch.zeros(1, 1, self.R, 128, dtype=torch.bfloat16)

    def prepare(self, positions, cos_tab, sin_tab):
        plist = [int(positions)] if isinstance(positions, int) else [int(p) for p in positions]
        assert len(plist) == self.R
        for r, p in enumerate(plist):
            cp = cos_tab[p, :64].to(torch.bfloat16)
            sp = sin_tab[p, :64].to(torch.bfloat16)
            self._c256_h[0, 0, r, :64] = cp
            self._s256_h[0, 0, r, :64] = sp
            self._c128_h[0, 0, r, :64] = cp
            self._s128_h[0, 0, r, :64] = sp
            jb = (p // 4) * 4
            self._bcs_h[0, 0, r, :64]  = cos_tab[jb, :64].to(torch.bfloat16)
            self._bcs_h[0, 0, r, 64:]  = sin_tab[jb, :64].to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(_hmk(self.dev, self._c256_h, ttnn.bfloat16, TILE), self.cos256)
        ttnn.copy_host_to_device_tensor(_hmk(self.dev, self._s256_h, ttnn.bfloat16, TILE), self.sin256)
        ttnn.copy_host_to_device_tensor(_hmk(self.dev, self._c128_h, ttnn.bfloat16, TILE), self.cos128)
        ttnn.copy_host_to_device_tensor(_hmk(self.dev, self._s128_h, ttnn.bfloat16, TILE), self.sin128)
        ttnn.copy_host_to_device_tensor(_hmk(self.dev, self._bcs_h,  ttnn.bfloat16, RM),   self.bcs_rm)


def get_step_views(dev, R=8):
    key = (id(dev), int(R))
    sv = _STEP_VIEWS_CACHE.get(key)
    if sv is None:
        sv = LongStepViews(dev, R=R)
        _STEP_VIEWS_CACHE[key] = sv
    return sv


def idx_ring_pack_decode(dev, ki_tile, store: IdxStoreBF8, ikn_rm, bcs_rm, pos_dev, r_rows: int = 8):
    """1-core trace-safe fused ring + mean4 + RMSNorm + 64-dim partial RoPE + kcw + bf8 pack -> k_pages!"""
    gi = _get_geom(dev)
    pt = getattr(store, "page_table_dev", None)
    use_pt = 1 if pt is not None else 0
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 0
    cbs = [
        ttnn.CBDescriptor(
            total_size=24576,
            core_ranges=gi["crs1"],
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=24576)],
        )
    ]
    if pt is not None:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=pt_bytes,
                core_ranges=gi["crs1"],
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=pt_bytes)],
            )
        )
    io = [ki_tile, store.ring_rm, store.kcw_rm, ikn_rm, bcs_rm, pos_dev, store.k_pages] + ([pt] if pt is not None else [])
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "qsa_idx_ring_pack_dm.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs1"],
        compile_time_args=[int(r_rows), use_pt, pt_bytes] + _acc(*io),
        common_runtime_args=[t.buffer_address() for t in io],
        config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))


def pack_bf8_page_dev(dev, kw_tile, pos_dev, store: IdxStoreBF8, r_idx: int = 0):
    """Trace-safe 1-core decode update: pack 1 page (32 blocks = 4 tiles) from kw_tile into store.k_pages[pos>>7]."""
    gi = _get_geom(dev)
    if kw_tile.dtype == ttnn.bfloat8_b:
        src_bf8 = kw_tile
        own = False
    else:
        src_bf8 = ttnn.typecast(kw_tile, ttnn.bfloat8_b, memory_config=DRAM)
        own = True
    cb0 = ttnn.CBDescriptor(
        total_size=PB_K,
        core_ranges=gi["crs1"],
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint8, page_size=PB_K)],
    )
    cb1 = ttnn.CBDescriptor(
        total_size=64,
        core_ranges=gi["crs1"],
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=64)],
    )
    kd = ttnn.KernelDescriptor(
        kernel_source=os.path.join(_KDIR, "idx_pack_bf8_dev_dm.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs1"],
        compile_time_args=[int(r_idx)] + _acc(src_bf8, pos_dev, store.k_pages),
        common_runtime_args=[src_bf8.buffer_address(), pos_dev.buffer_address(), store.k_pages.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op([src_bf8, pos_dev, store.k_pages], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb0, cb1]))
    if own:
        ttnn.deallocate(src_bf8)


def idx_topk_decode(
    dev,
    q_idx,
    store: IdxStoreBF8,
    vlen_dev,
    r_rows: int = 8,
    out=None,
    q_pack_buf=None,
    q_is_packed: bool = False,
    fid: str = "HiFi2",
    fp32_acc: bool = True,
    topk: int = TOPB,
):
    """Kernel A: 110-core 1-Pass Fused bfloat8_b Indexer + Local Top-32 Min-Heap + Parallel R-Core O(N) Radix Merge.

    Args:
      q_idx: [1, 4, R, 128] bf16 TILE (or already packed [1, 1, 32, 128] if q_is_packed=True)
      store: IdxStoreBF8
      vlen_dev: [1, 1, 1, 16] uint32 RM device tensor holding vlen[0..r_rows-1] (trace-safe!)
                OR int / list[int] (convenience for eager calls)
      r_rows: 1..8 (1 for plain decode, 8 for DFlash2 verify)
    Returns:
      out_blk [1, 1, r_rows, topk] uint32 RM block IDs (0xFFFFFFFF sentinels if vlen < topk)
    """
    assert 1 <= r_rows <= 8
    gi = _get_geom(dev)
    own_vlen = False
    if isinstance(vlen_dev, (int, list, tuple)):
        vlen_dev = make_vlen_dev(dev, vlen_dev)
        own_vlen = True

    if q_is_packed:
        q_pack = q_idx
        own_qp = False
    else:
        q_pack = pack_q_r8(dev, q_idx, out=q_pack_buf)
        own_qp = (q_pack_buf is None)

    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r_rows, topk]), ttnn.uint32, RM, dev, L1)

    pt = getattr(store, "page_table_dev", None)
    use_pt = 1 if pt is not None else 0
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 0
    io = [q_pack, store.k_pages, vlen_dev, out] + ([pt] if pt is not None else [])
    acc_ctas = _acc(*io)
    base_cta = [int(r_rows), gi["nc"], int(topk), use_pt, pt_bytes]
    crta = [
        q_pack.buffer_address(),
        store.k_pages.buffer_address(),
        vlen_dev.buffer_address(),
        out.buffer_address(),
    ] + gi["merge_xy"] + ([pt.buffer_address()] if pt is not None else [])

    dm_src = os.path.join(_KDIR, "qsa_idx_topk_r8_dm.cpp")
    cp_src = os.path.join(_KDIR, "qsa_idx_topk_r8_compute.cpp")

    k0 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[0] + base_cta + acc_ctas,
        runtime_args=gi["rta_cid"],
        common_runtime_args=crta,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k1 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[1] + base_cta + acc_ctas,
        runtime_args=gi["rta_cid"],
        common_runtime_args=crta,
        config=ttnn.WriterConfigDescriptor(),
    )
    mf = ttnn.MathFidelity.LoFi if fid.lower() == "lofi" else ttnn.MathFidelity.HiFi2
    kc = ttnn.KernelDescriptor(
        kernel_source=cp_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=mf,
            fp32_dest_acc_en=bool(fp32_acc),
            math_approx_mode=False,
        ),
    )

    def cb(idx, n, dt, ps):
        return ttnn.CBDescriptor(
            total_size=n * ps,
            core_ranges=gi["crs110"],
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
        )

    cbs = [
        cb(0,  4,  ttnn.bfloat16, 2048),              # cb_q
        cb(1,  32, ttnn.bfloat8_b, 1088),             # cb_k (2x 16-tile double buffer)
        cb(2,  1,  ttnn.uint32,   64),                # cb_ctl
        cb(3,  1,  ttnn.uint32,   64),                # cb_vlen0
        cb(4,  1,  ttnn.uint32,   64),                # cb_vlen1
        cb(5,  1,  ttnn.uint8,    r_rows * 256),      # cb_tx
        cb(6,  1,  ttnn.uint8,    gi["nc"] * 256),    # cb_merge (28160 B)
        cb(7,  1,  ttnn.uint32,   topk * 8),          # cb_outl1 (out + ties)
        cb(16, 8,  ttnn.bfloat16, 2048),              # cb_sc (2x 4-tile double buffer)
    ] + ([cb(8, 1, ttnn.uint32, pt_bytes)] if pt is not None else [])
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=gi["crs110"], initial_value=0)]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))

    if own_qp:
        ttnn.deallocate(q_pack)
    if own_vlen:
        ttnn.deallocate(vlen_dev)
    return out


def idx_topk_prefill(
    dev,
    q_idx,
    store: IdxStoreBF8,
    start_pos: int,
    nb_end: int,
    out=None,
    fid: str = "LoFi",
    topk: int = TOPB,
    sp_n: int = 1,
):
    """Kernel B: 110-core 1-Pass 8k/4k-Chunk bfloat8_b Indexer with SFPU 32-Bit Hit Bitmask + Row-Split Last Wave.

    Args:
      q_idx: [1, 4, S_full, 128] bf16 TILE (S_full multiple of 32*sp_n, e.g. 8192)
      store: IdxStoreBF8
      start_pos: full chunk start token position (multiple of 4)
      nb_end: total valid compressed key blocks available ((start_pos + S_full) // 4)
      sp_n: 1 (full chunk on each card) or 2 (SP2: Card 0 computes 0..S/2-1, Card 1 computes S/2..S-1!)
    Returns:
      out_blk [1, 1, S_full // sp_n, topk] uint32 RM DRAM block IDs.
    """
    S_full = int(q_idx.shape[-2])
    sp_n = int(sp_n)
    assert sp_n >= 1 and S_full % (32 * sp_n) == 0 and int(q_idx.shape[1]) == IDXH and int(q_idx.shape[-1]) == IDXD
    S_loc = S_full // sp_n
    gi = _get_geom(dev)
    s_t = S_loc // 32
    n_waves = (s_t + gi["nc"] - 1) // gi["nc"]

    if out is None:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S_loc, topk]), ttnn.uint32, RM, dev, DRAM)

    pt = getattr(store, "page_table_dev", None)
    use_pt = 1 if pt is not None else 0
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 0
    eye_bf8 = gi["eye_bf8"]
    card_id_dev = gi["card_id_dev"]
    io = [q_idx, store.k_pages, eye_bf8, out, card_id_dev] + ([pt] if pt is not None else [])
    acc_ctas = _acc(*io)
    crta = [
        q_idx.buffer_address(),
        store.k_pages.buffer_address(),
        eye_bf8.buffer_address(),
        out.buffer_address(),
        int(start_pos),
        int(s_t),
        int(nb_end),
        card_id_dev.buffer_address(),
    ] + ([pt.buffer_address()] if pt is not None else [])

    dm_src = os.path.join(_KDIR, "qsa_idx_prefill_bf8_dm.cpp")
    cp_src = os.path.join(_KDIR, "qsa_idx_prefill_bf8_compute.cpp")

    k0 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[0, n_waves, int(topk), sp_n, use_pt, pt_bytes] + acc_ctas,
        runtime_args=gi["rta_pf"],
        common_runtime_args=crta,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k1 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[1, n_waves, int(topk), sp_n, use_pt, pt_bytes] + acc_ctas,
        runtime_args=gi["rta_pf"],
        common_runtime_args=crta,
        config=ttnn.WriterConfigDescriptor(),
    )
    mf = ttnn.MathFidelity.LoFi if fid.lower() == "lofi" else ttnn.MathFidelity.HiFi2
    kc = ttnn.KernelDescriptor(
        kernel_source=cp_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=gi["crs110"],
        compile_time_args=[n_waves],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=mf,
            fp32_dest_acc_en=False,
            math_approx_mode=False,
        ),
    )

    def cb(idx, n, dt, ps):
        return ttnn.CBDescriptor(
            total_size=n * ps,
            core_ranges=gi["crs110"],
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
        )

    cbs = [
        cb(0,  16, ttnn.bfloat16, 2048),    # cb_q (32 KB)
        cb(1,  16, ttnn.bfloat8_b, 1088),   # cb_k (2x 8-tile ping-pong)
        cb(2,  1,  ttnn.uint32,   64),      # cb_ctl
        cb(3,  1,  ttnn.uint32,   64),      # cb_val
        cb(4,  1,  ttnn.uint8,    458752),  # cb_buf (448 KB: 32x CAP=2048 sc/bk + 64 KB out_all/tie_bk)
        cb(5,  1,  ttnn.bfloat8_b, 1088),   # cb_eye (1-tile bf8 broadcast eye[0..7,0]=1)
        cb(6,  1,  ttnn.bfloat16, 2048),    # cb_th (1-tile live per-row thresh_bf16[r])
        cb(16, 32, ttnn.bfloat16, 2048),    # cb_sc (2x 16-tile double buffer)
        cb(17, 32, ttnn.bfloat16, 2048),    # cb_mask (2x 16-tile double buffer)
    ] + ([cb(7, 1, ttnn.uint32, pt_bytes)] if pt is not None else [])
    sems = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=gi["crs110"], initial_value=0) for sid in range(4)]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k0, k1, kc], semaphores=sems, cbs=cbs))
    return out
