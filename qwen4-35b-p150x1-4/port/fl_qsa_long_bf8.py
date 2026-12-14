# SPDX-License-Identifier: Apache-2.0
"""Compact bfloat8_b 1M Block KV Store + Fast M=1 & R=8 Sparse Gather-SDPA for Qwen4-35B-A3B QSA.

Opt-in behind Q4_LONG_KV_BF8=1 (default OFF).

Architecture:
- Storage (LongKVStoreBF8):
    k_store, v_store: [NB_MAX, NKV, 32, 256] TILE bfloat8_b in DRAM (1,088 B/tile).
    For 1,056,768 tokens (NB_MAX=33,024) x 10 QSA layers:
      * TP2 (NKV=1/card): 5.35 GiB/card (vs 10.08 GiB BF16 -> frees +4.73 GiB/card!)
      * TP1 (NKV=2/card): 10.70 GiB/card (vs 20.16 GiB BF16 -> frees +9.46 GiB/card!)
- Prefill chunk write (qsa_write_prefill_bf8):
    110-core streaming writer for [1, NKV, C, 256] (bf16 or bf8) into slots [start_pos .. start_pos+C).
- Decode / DFlash2 write (qsa_write_decode_bf8):
    16*NKV-core 1-pass ZERO-TOUCH byte-patch writer for R in {1..8} rows at pos_dev[0].
    Packs ONLY the R new rows on TRISC and patches only their exp+mantissa bytes into 1 or 2 existing
    1088-B tiles -> ZERO generational drift on untouched rows, 100% trace-safe!
- Sparse Gather (qsa_sparse_gather_bf8):
    104-core Dual-NOC (DM0=K on NOC_0, DM1=V on NOC_1) ZERO-UNPACK BIT-EXACT bfloat8_b gather!
    Exploits the exact 64-B alignment of 4-token blocks (CR=4) inside TT-Metal bfloat8_b 1088-B tiles:
    reads only 192 B/4-token block (5.7x less DRAM traffic, 0 TRISC compute, 100% bit-exact!).
    Zero wave waste: 104 cores divides 65*8 = 520 tiles/row evenly for every (R, NKV).
- Sparse Verify SDPA (qsa_sparse_verify_bf8):
    Runs qsa_sparse_gather_bf8 -> paged_scaled_dot_product_attention_decode(bf8, k_chunk_size=256, HiFi2).
    Exact QSA sparse math: 512 selected 4-token blocks (2,048 tokens) + tail tokens nb*4..pos (0..3 tokens).
"""
import os
import torch
import ttnn

LONG_KV_BF8 = os.environ.get("Q4_LONG_KV_BF8", "0") == "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
_KDIR = os.path.join(_HERE, "kernels", "longkv")

TILE = ttnn.TILE_LAYOUT
RM   = ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1   = ttnn.L1_MEMORY_CONFIG

PAGES_PER_ROW = 65   # 64 tiles (512 * 4 = 2048 tokens) + 1 tail tile (0..3 tokens)
PT_COLS       = 96   # multiple of 8 pages (k_chunk_size=256 => 8 pages/chunk; >= 65)
TB8           = 1088
TB16          = 2048

_PLAN_CACHE = {}
_SCRATCH_CACHE = {}
_PAGE_TABLE_CACHE = {}
KV_PAGE_TOKENS = 1024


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
        return ttnn.from_torch(
            t, dtype=dtype, layout=layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )
    return ttnn.from_torch(t, dtype=dtype, layout=layout)


def _grid_cores(n_cores, max_x=11, max_y=10):
    """Build deterministic (CoreRangeSet, core_list) of n_cores on a max_x x max_y grid."""
    assert 1 <= n_cores <= max_x * max_y, f"n_cores={n_cores} exceeds {max_x}x{max_y}"
    cores = []
    ranges = []
    if n_cores <= max_x:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n_cores - 1, 0)))
        for x in range(n_cores):
            cores.append(ttnn.CoreCoord(x, 0))
    else:
        full_cols = n_cores // max_y
        rem_y = n_cores % max_y
        if full_cols > 0:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_cols - 1, max_y - 1)))
            for x in range(full_cols):
                for y in range(max_y):
                    cores.append(ttnn.CoreCoord(x, y))
        if rem_y > 0:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(full_cols, 0), ttnn.CoreCoord(full_cols, rem_y - 1)))
            for y in range(rem_y):
                cores.append(ttnn.CoreCoord(full_cols, y))
    return ttnn.CoreRangeSet(ranges), cores


def _make_static_rta(cores):
    """Build per-core ttnn.RuntimeArgs [[cid]] once (cached by plan!)."""
    rta = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rta[c.x][c.y] = [i]
    return rta


def _cb_desc(idx, total_size, page_size, dtype, crs):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)
        ],
    )


class LongKVGatherScratch:
    """Shared compact gather scratch + static page_tables across all 10 QSA layers (only ~9 MiB total!)."""

    def __init__(self, dev, nkv=1, hd=256, max_r=8):
        self.dev = dev
        self.nkv = int(nkv)
        self.hd = int(hd)
        self.max_r = int(max_r)
        self._gbuf = {}
        self._ptab = {}
        self._dense_ptab = {}
        self._pos = {}
        self._curpos = {}
        # Pre-allocate common R=1 and R=max_r buffers
        for r in sorted({1, self.max_r}):
            self.ensure_r(r)

    def ensure_r(self, R):
        R = int(R)
        if R in self._gbuf:
            return
        kg = ttnn.zeros([R * PAGES_PER_ROW, self.nkv, 32, self.hd],
                        dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev, memory_config=DRAM)
        vg = ttnn.zeros([R * PAGES_PER_ROW, self.nkv, 32, self.hd],
                        dtype=ttnn.bfloat8_b, layout=TILE, device=self.dev, memory_config=DRAM)
        self._gbuf[R] = (kg, vg)

        pt_h = torch.zeros(R, PT_COLS, dtype=torch.int32)
        for r in range(R):
            pt_h[r, :PAGES_PER_ROW] = torch.arange(r * PAGES_PER_ROW, (r + 1) * PAGES_PER_ROW, dtype=torch.int32)
        self._ptab[R] = _rep(self.dev, pt_h, ttnn.int32, RM, DRAM)

        pos_h = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
        self._pos[R] = _rep(self.dev, pos_h, ttnn.uint32, RM, DRAM)

        cp_h = torch.full((R,), 2047, dtype=torch.int32)
        self._curpos[R] = _rep(self.dev, cp_h, ttnn.int32, RM, DRAM)

    def get_buffers(self, R):
        self.ensure_r(R)
        return self._gbuf[R]

    def get_page_table(self, R):
        self.ensure_r(R)
        return self._ptab[R]

    def get_dense_page_table(self, R, max_dense_ctx=8192):
        key = (int(R), int(max_dense_ctx))
        pt = self._dense_ptab.get(key)
        if pt is None:
            n_pg = int(max_dense_ctx) // 32
            pt_h = torch.arange(n_pg, dtype=torch.int32).unsqueeze(0).expand(int(R), n_pg).contiguous()
            pt = _rep(self.dev, pt_h, ttnn.int32, RM, DRAM)
            self._dense_ptab[key] = pt
        return pt

    def get_step_tensors(self, R):
        self.ensure_r(R)
        return self._pos[R], self._curpos[R]

    def deallocate(self):
        for kg, vg in self._gbuf.values():
            ttnn.deallocate(kg)
            ttnn.deallocate(vg)
        for t in (list(self._ptab.values()) + list(self._dense_ptab.values())
                  + list(self._pos.values()) + list(self._curpos.values())):
            ttnn.deallocate(t)
        self._gbuf.clear(); self._ptab.clear(); self._dense_ptab.clear()
        self._pos.clear(); self._curpos.clear()


def get_shared_page_table(dev, max_pages: int = 4096):
    """Allocate or reuse one persistent trace-safe uint32 RM page table [1, 1, 1, N_PT] per device/mesh."""
    k = id(dev)
    pt = _PAGE_TABLE_CACHE.get(k)
    n_need = ((max(64, int(max_pages)) + 63) // 64) * 64
    if pt is not None and int(pt.shape[-1]) >= n_need:
        return pt
    if pt is not None:
        ttnn.deallocate(pt)
    pt_h = torch.arange(n_need, dtype=torch.int32).view(1, 1, 1, n_need).contiguous()
    pt = _rep(dev, pt_h, ttnn.uint32, RM, DRAM)
    _PAGE_TABLE_CACHE[k] = pt
    return pt


def set_page_table(dev, logical_to_phys, page_table=None):
    """Update persistent device page table in-place outside trace (~9 KB H2D, trace-safe fixed DRAM address)."""
    pt = page_table if page_table is not None else _PAGE_TABLE_CACHE.get(id(dev))
    if pt is None:
        return None
    n_pt = int(pt.shape[-1])
    pt_h = torch.arange(n_pt, dtype=torch.int32)
    n_copy = min(len(logical_to_phys), n_pt)
    if n_copy > 0:
        pt_h[:n_copy] = torch.tensor(logical_to_phys[:n_copy], dtype=torch.int32)
    ttnn.copy_host_to_device_tensor(_hmk(dev, pt_h.view(1, 1, 1, n_pt).contiguous(), ttnn.uint32, RM), pt)
    return pt


def get_shared_scratch(dev, nkv=1, hd=256, max_r=8):
    key = (id(dev), int(nkv), int(hd), int(max_r))
    sc = _SCRATCH_CACHE.get(key)
    if sc is None:
        sc = LongKVGatherScratch(dev, nkv=nkv, hd=hd, max_r=max_r)
        _SCRATCH_CACHE[key] = sc
    return sc


class LongKVStoreBF8:
    """Single-layer compact bfloat8_b 1M Block KV Store.

    Supports two zero-unpack bit-exact layouts (identical 5.35 GiB/card @ 1M TP2):
      - layout="tile32": [NB_MAX, NKV, 32, 256] TILE bfloat8_b (also supports zero-gather dense SDPA).
      - layout="blk4":   [NKV, NB_MAX_4, 1088] uint8 ROW_MAJOR (exact Card-2 qsa_kv_pack_blk4_dm.cpp layout;
                         1 contiguous 1,088-B read per 4-token block -> fastest sparse prefill & decode!).
    Pass optional k_buf/v_buf to wrap pre-existing device tensors with zero copy.
    """

    def __init__(self, dev, max_ctx=1056768, nkv=1, hd=256, max_r=8, scratch=None,
                 layout="tile32", k_buf=None, v_buf=None, page_table_dev=None):
        assert hd == 256, f"LongKVStoreBF8 requires hd=256, got {hd}"
        assert max_ctx % 32 == 0, f"max_ctx={max_ctx} must be a multiple of 32"
        assert layout in ("tile32", "blk4"), f"Unknown layout={layout!r}"
        self.dev = dev
        self.max_ctx = int(max_ctx)
        self.nb_max = self.max_ctx // 32
        self.nb_max_4 = self.max_ctx // 4
        self.nkv = int(nkv)
        self.hd = int(hd)
        self.max_r = int(max_r)
        self.layout = layout
        self.scratch = scratch if scratch is not None else get_shared_scratch(dev, nkv=nkv, hd=hd, max_r=max_r)
        self.page_table_dev = page_table_dev
        self._owns_kv = (k_buf is None and v_buf is None)

        if k_buf is not None and v_buf is not None:
            self.k, self.v = k_buf, v_buf
        elif layout == "tile32":
            # Allocate directly on device (zero host RAM spike!)
            self.k = ttnn.zeros([self.nb_max, self.nkv, 32, self.hd],
                                dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
            self.v = ttnn.zeros([self.nb_max, self.nkv, 32, self.hd],
                                dtype=ttnn.bfloat8_b, layout=TILE, device=dev, memory_config=DRAM)
        else:
            # Card-2 blk4_bf8 layout: [NKV, NB_MAX_4, 1088] uint8 RM (zero host RAM!)
            self.k = ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.nkv, self.nb_max_4, TB8]), ttnn.uint8, RM, dev, DRAM)
            self.v = ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.nkv, self.nb_max_4, TB8]), ttnn.uint8, RM, dev, DRAM)

    @property
    def dram_bytes_per_layer(self):
        return 2 * self.nb_max * self.nkv * 8 * TB8

    def deallocate(self):
        if self._owns_kv:
            ttnn.deallocate(self.k)
            ttnn.deallocate(self.v)


def dram_bytes_report(max_ctx=1056768, nkv=1, n_qsa_layers=10):
    nb = max_ctx // 32
    bf8_bytes = n_qsa_layers * 2 * nb * nkv * 8 * TB8
    bf16_bytes = n_qsa_layers * 2 * nb * nkv * 8 * TB16
    return {
        "max_ctx": max_ctx,
        "nb_max": nb,
        "nkv": nkv,
        "n_qsa_layers": n_qsa_layers,
        "bf8_gib": bf8_bytes / (1024 ** 3),
        "bf16_gib": bf16_bytes / (1024 ** 3),
        "saved_gib": (bf16_bytes - bf8_bytes) / (1024 ** 3),
    }


def prepare_sparse_step(store, positions, R=None):
    """Update persistent trace-safe pos_dev [1,1,1,16] uint32 & curpos_dev [R] int32 for step.

    positions: int (for R=1) or sequence of R ints [p_0, ..., p_{R-1}].
    Returns (pos_dev, curpos_dev).
    """
    if isinstance(positions, int):
        plist = [int(positions)]
    else:
        plist = [int(x) for x in positions]
    R = len(plist) if R is None else int(R)
    assert len(plist) == R and 1 <= R <= 16

    pos_dev, curpos_dev = store.scratch.get_step_tensors(R)
    pos_h = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    cp_h = torch.zeros(R, dtype=torch.int32)
    for r, p in enumerate(plist):
        pos_h[0, 0, 0, r] = p
        if p < 2048:
            # Seamless short-context dense attention over contiguous blk4 blocks 0..p//4
            cp_h[r] = p
        else:
            tail_len = (p + 1) & 3
            # Exact QSA sparse length = 512*4 + tail_len => cur_pos = 2048 + tail_len - 1
            cp_h[r] = 2048 + tail_len - 1

    ttnn.copy_host_to_device_tensor(_hmk(store.dev, pos_h, ttnn.uint32, RM), pos_dev)
    ttnn.copy_host_to_device_tensor(_hmk(store.dev, cp_h, ttnn.int32, RM), curpos_dev)
    return pos_dev, curpos_dev


# ---------------------------------------------------------------------------
# Kernel 1: qsa_write_prefill_bf8 (110 cores, bf16 or bf8 input -> 1M bf8 store)
# ---------------------------------------------------------------------------
def _get_prefill_plan(NT, NKV, src_is_bf8, k_in, v_in, k_store, v_store, n_cores=110):
    key = ("pf_wr", NT, NKV, src_is_bf8, n_cores,
           k_in.memory_config(), v_in.memory_config(), k_store.memory_config(), v_store.memory_config())
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    crs, cores = _grid_cores(n_cores)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
    )
    dm_src = os.path.join(_KDIR, "qsa_write_prefill_bf8_dm.cpp")
    cmp_src = os.path.join(_KDIR, "qsa_write_prefill_bf8_compute.cpp")

    if src_is_bf8:
        cbs = [
            _cb_desc(0, 4 * 1152, 1152, ttnn.uint32, crs),
            _cb_desc(1, 4 * 1152, 1152, ttnn.uint32, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, None, cbs, n_cores)
    else:
        cbs = [
            _cb_desc(0, 4 * TB16, TB16, ttnn.bfloat16, crs),
            _cb_desc(1, 4 * TB8,  TB8,  ttnn.bfloat8_b, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, cmp_src, cbs, n_cores)

    _PLAN_CACHE[key] = plan
    return plan


def _get_prefill_blk4_plan(NT, NKV, NB_MAX_4, src_is_bf8, k_in, v_in, k_store, v_store, n_cores=110):
    key = ("pf_wr_blk4", NT, NKV, NB_MAX_4, src_is_bf8, n_cores,
           k_in.memory_config(), v_in.memory_config(), k_store.memory_config(), v_store.memory_config())
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    crs, cores = _grid_cores(n_cores)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
    )
    dm_src = os.path.join(_KDIR, "qsa_write_prefill_blk4_dm.cpp")
    cmp_src = os.path.join(_KDIR, "qsa_write_prefill_blk4_compute.cpp")

    if src_is_bf8:
        cbs = [
            _cb_desc(0, 8 * TB8,  8 * TB8,  ttnn.uint32, crs),
            _cb_desc(1, 16 * TB8, 16 * TB8, ttnn.uint32, crs),
            _cb_desc(2, 8 * TB8,  8 * TB8,  ttnn.uint32, crs),
            _cb_desc(3, 16 * TB8, 16 * TB8, ttnn.uint32, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, None, cbs, n_cores)
    else:
        cbs = [
            _cb_desc(0, 16 * TB16, TB16, ttnn.bfloat16, crs),
            _cb_desc(1, 16 * TB8,  TB8,  ttnn.bfloat8_b, crs),
            _cb_desc(2, 16 * TB8,  16 * TB8, ttnn.uint32, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, cmp_src, cbs, n_cores)

    _PLAN_CACHE[key] = plan
    return plan


def qsa_write_prefill_bf8(store, k_in, v_in, start_pos, n_cores=110):
    """Write prefill chunk K, V [1, NKV, C, 256] (bf16 or bf8 TILE) into store at start_pos (multiple of 32)."""
    assert start_pos % 32 == 0, f"start_pos={start_pos} must be a multiple of 32"
    C = int(k_in.shape[-2])
    assert C % 32 == 0, f"C={C} must be a multiple of 32"
    NT = C // 32
    NKV = store.nkv
    start_tile = start_pos // 32
    assert start_tile + NT <= store.nb_max, f"Write [{start_tile}..{start_tile+NT}) exceeds nb_max={store.nb_max}"

    src_is_bf8 = 1 if k_in.dtype == ttnn.bfloat8_b else 0
    assert (v_in.dtype == ttnn.bfloat8_b) == bool(src_is_bf8), "k_in and v_in dtype mismatch"

    cra = [k_in.buffer_address(), v_in.buffer_address(),
           store.k.buffer_address(), store.v.buffer_address(), int(start_tile)]

    if store.layout == "blk4":
        crs, rta, acc_ct, dm_src, cmp_src, cbs, nc = _get_prefill_blk4_plan(
            NT, NKV, store.nb_max_4, src_is_bf8, k_in, v_in, store.k, store.v, n_cores=n_cores
        )
        ct_base = [src_is_bf8, NT, NKV, store.nb_max_4, nc]
    else:
        crs, rta, acc_ct, dm_src, cmp_src, cbs, nc = _get_prefill_plan(
            NT, NKV, src_is_bf8, k_in, v_in, store.k, store.v, n_cores=n_cores
        )
        ct_base = [src_is_bf8, NT, NKV, nc]

    k_dm0 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[0] + ct_base + acc_ct,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_dm1 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[1] + ct_base + acc_ct,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [k_dm0, k_dm1]
    if not src_is_bf8:
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=cmp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[NT, NKV, nc],
            runtime_args=rta,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        )
        kernels.append(k_cmp)

    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return ttnn.generic_op([k_in, v_in, store.k, store.v], prog)


# ---------------------------------------------------------------------------
# Kernel 2: qsa_write_decode_bf8 (16*NKV cores, 1-pass zero-touch R=1..8 writer)
# ---------------------------------------------------------------------------
def _get_decode_wr_plan(R, NKV, NB_MAX, src_is_bf8, k_in, v_in, pos_dev, k_store, v_store):
    key = ("dec_wr", R, NKV, NB_MAX, src_is_bf8,
           k_in.memory_config(), v_in.memory_config(), pos_dev.memory_config(),
           k_store.memory_config(), v_store.memory_config())
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    n_cores = 16 * NKV
    crs, cores = _grid_cores(n_cores, max_x=8, max_y=10)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(pos_dev).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
    )
    dm_src = os.path.join(_KDIR, "qsa_write_decode_bf8_dm.cpp")
    cmp_src = os.path.join(_KDIR, "qsa_write_decode_bf8_compute.cpp")

    if src_is_bf8:
        cbs = [
            _cb_desc(0, TB8,  TB8,  ttnn.bfloat8_b, crs),
            _cb_desc(2, 2368, 2368, ttnn.uint32, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, None, cbs)
    else:
        cbs = [
            _cb_desc(0, TB16, TB16, ttnn.bfloat16, crs),
            _cb_desc(1, TB8,  TB8,  ttnn.bfloat8_b, crs),
            _cb_desc(2, 2368, 2368, ttnn.uint32, crs),
        ]
        plan = (crs, rta, acc_ct, dm_src, cmp_src, cbs)

    _PLAN_CACHE[key] = plan
    return plan


def _get_decode_wr_blk4_plan(R, NKV, NB_MAX_4, src_is_bf8, k_in, v_in, pos_dev, k_store, v_store, page_table=None):
    pt_bytes = int(page_table.shape[-1]) * 4 if page_table is not None else 0
    key = ("dec_wr_blk4", R, NKV, NB_MAX_4, src_is_bf8, pt_bytes,
           k_in.memory_config(), v_in.memory_config(), pos_dev.memory_config(),
           k_store.memory_config(), v_store.memory_config(),
           page_table.memory_config() if page_table is not None else None)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    n_cores = 2 * NKV
    crs, cores = _grid_cores(n_cores, max_x=8, max_y=10)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_in).get_compile_time_args()
        + ttnn.TensorAccessorArgs(pos_dev).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
        + (ttnn.TensorAccessorArgs(page_table).get_compile_time_args() if page_table is not None else [])
    )
    dm_src = os.path.join(_KDIR, "qsa_write_decode_blk4_dm.cpp")
    cmp_src = os.path.join(_KDIR, "qsa_write_decode_blk4_compute.cpp")

    if src_is_bf8:
        cbs = [
            _cb_desc(0, 8 * TB8, TB8, ttnn.bfloat8_b, crs),
            _cb_desc(2, 3520, 3520, ttnn.uint32, crs),
        ]
    else:
        cbs = [
            _cb_desc(0, 8 * TB16, TB16, ttnn.bfloat16, crs),
            _cb_desc(1, 8 * TB8,  TB8,  ttnn.bfloat8_b, crs),
            _cb_desc(2, 3520, 3520, ttnn.uint32, crs),
        ]
    if page_table is not None:
        cbs.append(_cb_desc(3, pt_bytes, pt_bytes, ttnn.uint32, crs))
    plan = (crs, rta, acc_ct, dm_src, None if src_is_bf8 else cmp_src, cbs)

    _PLAN_CACHE[key] = plan
    return plan


def qsa_write_decode_bf8(store, k_in, v_in, pos_dev, R=1):
    """Write R contiguous decode/verify rows (R in 1..8) into store starting at pos_dev[0].

    k_in, v_in: TILE [1, NKV, <=32, 256] or [1, 1, <=32, NKV*256] (bf16 or bf8).
    Zero-touch on untouched rows -> zero generational drift, 100% trace-safe!
    """
    R = int(R)
    assert 1 <= R <= 8, f"R={R} must be in 1..8"
    src_is_bf8 = 1 if k_in.dtype == ttnn.bfloat8_b else 0
    assert (v_in.dtype == ttnn.bfloat8_b) == bool(src_is_bf8)

    pt = getattr(store, "page_table_dev", None) if store.layout == "blk4" else None
    use_pt = 1 if pt is not None else 0
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 0
    cra = [k_in.buffer_address(), v_in.buffer_address(), pos_dev.buffer_address(),
           store.k.buffer_address(), store.v.buffer_address()]
    if pt is not None:
        cra.append(pt.buffer_address())

    if store.layout == "blk4":
        crs, rta, acc_ct, dm_src, cmp_src, cbs = _get_decode_wr_blk4_plan(
            R, store.nkv, store.nb_max_4, src_is_bf8, k_in, v_in, pos_dev, store.k, store.v, page_table=pt
        )
        ct_tail = [store.nb_max_4, use_pt, pt_bytes] + acc_ct
    else:
        crs, rta, acc_ct, dm_src, cmp_src, cbs = _get_decode_wr_plan(
            R, store.nkv, store.nb_max, src_is_bf8, k_in, v_in, pos_dev, store.k, store.v
        )
        ct_tail = [store.nb_max] + acc_ct

    k_dm0 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[0, src_is_bf8, R, store.nkv] + ct_tail,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_dm1 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[1, src_is_bf8, R, store.nkv] + ct_tail,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [k_dm0, k_dm1]
    if not src_is_bf8:
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=cmp_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[],
            runtime_args=rta,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=False,
                math_approx_mode=False,
            ),
        )
        kernels.append(k_cmp)

    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = [k_in, v_in, pos_dev, store.k, store.v] + ([pt] if pt is not None else [])
    return ttnn.generic_op(io, prog)


# ---------------------------------------------------------------------------
# Kernel 3: qsa_sparse_gather_bf8 (V2.1: contiguous p_loc slicing + L1 block cache for R>1!)
# ---------------------------------------------------------------------------
def _get_gather_plan(R, NKV, NB_MAX, k_store, v_store, blk_ids, pos_dev, k_gather, v_gather, n_blks=None):
    if n_blks is None:
        n_blks = 110 // (8 * NKV)
    n_cores = n_blks * 8 * NKV
    p_max = (PAGES_PER_ROW + n_blks - 1) // n_blks
    bstride = ((p_max * 32 + 64 + 63) // 64) * 64

    key = ("gather_v21", R, NKV, NB_MAX, n_blks, bstride,
           k_store.memory_config(), v_store.memory_config(),
           blk_ids.memory_config(), pos_dev.memory_config(),
           k_gather.memory_config(), v_gather.memory_config())
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    crs, cores = _grid_cores(n_cores)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(blk_ids).get_compile_time_args()
        + ttnn.TensorAccessorArgs(pos_dev).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_gather).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_gather).get_compile_time_args()
    )
    dm_src = os.path.join(_KDIR, "qsa_sparse_gather_bf8_dm.cpp")

    work_sz = 2816                  # 2 * 1152 B output slots + 512 B exp staging
    meta_sz = R * bstride + 64      # R * bstride sliced blk_ids + 64 B pos_dev
    cbs = [
        _cb_desc(0, work_sz, work_sz, ttnn.uint32, crs),
        _cb_desc(1, meta_sz, meta_sz, ttnn.uint32, crs),
        _cb_desc(2, work_sz, work_sz, ttnn.uint32, crs),
        _cb_desc(3, meta_sz, meta_sz, ttnn.uint32, crs),
    ]
    if R > 1:
        cache_sz = 512 * 140        # 71,680 B (512 * (4 B tag + 8 B exp + 128 B mant))
        cbs.append(_cb_desc(4, cache_sz, cache_sz, ttnn.uint32, crs))
        cbs.append(_cb_desc(5, cache_sz, cache_sz, ttnn.uint32, crs))

    plan = (crs, rta, acc_ct, dm_src, cbs, n_blks, bstride)
    _PLAN_CACHE[key] = plan
    return plan


def _get_gather_blk4_plan(R, NKV, NB_MAX_4, k_store, v_store, blk_ids, pos_dev, k_gather, v_gather, page_table=None):
    n_cores = min(110, NKV * PAGES_PER_ROW)
    pt_bytes = int(page_table.shape[-1]) * 4 if page_table is not None else 0
    key = ("gather_blk4", R, NKV, NB_MAX_4, n_cores, pt_bytes,
           k_store.memory_config(), v_store.memory_config(),
           blk_ids.memory_config(), pos_dev.memory_config(),
           k_gather.memory_config(), v_gather.memory_config(),
           page_table.memory_config() if page_table is not None else None)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan

    crs, cores = _grid_cores(n_cores)
    rta = _make_static_rta(cores)
    acc_ct = (
        ttnn.TensorAccessorArgs(k_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_store).get_compile_time_args()
        + ttnn.TensorAccessorArgs(blk_ids).get_compile_time_args()
        + ttnn.TensorAccessorArgs(pos_dev).get_compile_time_args()
        + ttnn.TensorAccessorArgs(k_gather).get_compile_time_args()
        + ttnn.TensorAccessorArgs(v_gather).get_compile_time_args()
        + (ttnn.TensorAccessorArgs(page_table).get_compile_time_args() if page_table is not None else [])
    )
    dm_src = os.path.join(_KDIR, "qsa_sparse_gather_blk4_dm.cpp")

    work_sz = 24 * TB8                # 2 * 8*1088 out + 8*1088 tmp = 26,112 B
    meta_sz = R * 64 + 64             # R * 64 B blk_ids slice + 64 B pos_dev
    cbs = [
        _cb_desc(0, work_sz, work_sz, ttnn.uint32, crs),
        _cb_desc(1, meta_sz, meta_sz, ttnn.uint32, crs),
        _cb_desc(2, work_sz, work_sz, ttnn.uint32, crs),
        _cb_desc(3, meta_sz, meta_sz, ttnn.uint32, crs),
    ]
    if R > 1:
        cache_sz = 64 * (4 + TB8)     # 69,888 B (64 tags + 64 * 1,088 B records)
        cbs.append(_cb_desc(4, cache_sz, cache_sz, ttnn.uint32, crs))
        cbs.append(_cb_desc(5, cache_sz, cache_sz, ttnn.uint32, crs))
    if page_table is not None:
        cbs.append(_cb_desc(6, pt_bytes, pt_bytes, ttnn.uint32, crs))
        cbs.append(_cb_desc(7, pt_bytes, pt_bytes, ttnn.uint32, crs))

    plan = (crs, rta, acc_ct, dm_src, cbs, n_cores)
    _PLAN_CACHE[key] = plan
    return plan


def qsa_sparse_gather_bf8(store, blk_ids, pos_dev, R=1, n_blks=None):
    """Gather R * 512 selected 4-token blocks + tail block directly in bfloat8_b (ZERO TRISC, BIT-EXACT!).

    Supports both store.layout == "tile32" and store.layout == "blk4" (Card-2 compatible).
    blk_ids: [1, 1, R, 512] uint32 ROW_MAJOR (DRAM or L1).
    pos_dev: [1, 1, 1, 16] uint32 ROW_MAJOR (pos_dev[r] = position of row r).
    Returns (k_gather, v_gather) of shape [R * 65, NKV, 32, 256] bfloat8_b TILE.
    """
    R = int(R)
    k_gather, v_gather = store.scratch.get_buffers(R)
    pt = getattr(store, "page_table_dev", None) if store.layout == "blk4" else None
    use_pt = 1 if pt is not None else 0
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 0
    cra = [
        store.k.buffer_address(), store.v.buffer_address(),
        blk_ids.buffer_address(), pos_dev.buffer_address(),
        k_gather.buffer_address(), v_gather.buffer_address(),
    ]
    if pt is not None:
        cra.append(pt.buffer_address())
    if store.layout == "blk4":
        crs, rta, acc_ct, dm_src, cbs, nc = _get_gather_blk4_plan(
            R, store.nkv, store.nb_max_4, store.k, store.v, blk_ids, pos_dev, k_gather, v_gather, page_table=pt
        )
        ct_base = [R, store.nkv, store.nb_max_4, nc, use_pt, pt_bytes]
    else:
        crs, rta, acc_ct, dm_src, cbs, nb, bs = _get_gather_plan(
            R, store.nkv, store.nb_max, store.k, store.v, blk_ids, pos_dev, k_gather, v_gather, n_blks=n_blks
        )
        ct_base = [R, store.nkv, store.nb_max, nb, bs]

    k_dm0 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[0] + ct_base + acc_ct,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_dm1 = ttnn.KernelDescriptor(
        kernel_source=dm_src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[1] + ct_base + acc_ct,
        runtime_args=rta,
        common_runtime_args=cra,
        config=ttnn.WriterConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_dm0, k_dm1], semaphores=[], cbs=cbs)
    io = [store.k, store.v, blk_ids, pos_dev, k_gather, v_gather] + ([pt] if pt is not None else [])
    ttnn.generic_op(io, prog)
    return k_gather, v_gather


# ---------------------------------------------------------------------------
# End-to-End Sparse Verify: qsa_sparse_gather_bf8 + Compact BF8 PagedSDPA
# ---------------------------------------------------------------------------
def _sdpa_configs(dev, k_chunk_size=256, fid="HiFi2"):
    key = ("sdpa_cfg", id(dev), int(k_chunk_size), str(fid))
    cfg = _PLAN_CACHE.get(key)
    if cfg is not None:
        return cfg
    grid = dev.compute_with_storage_grid_size()
    mf = ttnn.MathFidelity.LoFi if str(fid).lower() == "lofi" else ttnn.MathFidelity.HiFi2
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=0,
        k_chunk_size=int(k_chunk_size),
        exp_approx_mode=False,
    )
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=mf,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    cfg = (pc, ck)
    _PLAN_CACHE[key] = cfg
    return cfg


def qsa_sparse_verify_bf8(
    store,
    q_dec,
    blk_ids,
    pos_dev,
    curpos_dev,
    R=1,
    scale=256 ** -0.5,
    k_chunk_size=256,
    fid="HiFi2",
    out_mc=L1,
    n_blks=None,
):
    """Exact QSA sparse attention over LongKVStoreBF8 for M=1 (R=1) or DFlash2 verify (R=8).

    q_dec:      [1, R, NH, 256] bfloat16 TILE (DRAM or L1).
    blk_ids:    [1, 1, R, 512] uint32 ROW_MAJOR (exact 4-token block IDs in [0, nb_r)).
    pos_dev:    [1, 1, 1, 16] uint32 ROW_MAJOR (pos_dev[r] = p_r).
    curpos_dev: [R] int32 ROW_MAJOR (curpos_dev[r] = 2048 + ((p_r + 1) & 3) - 1).
    Returns:    [1, R, NH, 256] bfloat16 TILE in out_mc.
    """
    k_g, v_g = qsa_sparse_gather_bf8(store, blk_ids, pos_dev, R=R, n_blks=n_blks)
    pt = store.scratch.get_page_table(R)
    pc, ck = _sdpa_configs(store.dev, k_chunk_size=k_chunk_size, fid=fid)
    return ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q_dec, k_g, v_g,
        page_table_tensor=pt,
        is_causal=True,
        cur_pos_tensor=curpos_dev,
        scale=scale,
        program_config=pc,
        compute_kernel_config=ck,
        memory_config=out_mc,
    )


def qsa_dense_verify_bf8(
    store,
    q_dec,
    curpos_dev,
    R=1,
    max_dense_ctx=8192,
    scale=256 ** -0.5,
    k_chunk_size=256,
    fid="HiFi2",
    out_mc=L1,
):
    """Short-context dense SDPA directly on LongKVStoreBF8 (pos < max_dense_ctx, zero gather!).

    Allows a single unified LongKVStoreBF8 from token 0 through 1,048,576 without dual KV buffers.
    curpos_dev: [R] int32 ROW_MAJOR containing actual token positions [p_0 .. p_{R-1}] (< max_dense_ctx).
    """
    pt = store.scratch.get_dense_page_table(R, max_dense_ctx=max_dense_ctx)
    pc, ck = _sdpa_configs(store.dev, k_chunk_size=k_chunk_size, fid=fid)
    return ttnn.transformer.paged_scaled_dot_product_attention_decode(
        q_dec, store.k, store.v,
        page_table_tensor=pt,
        is_causal=True,
        cur_pos_tensor=curpos_dev,
        scale=scale,
        program_config=pc,
        compute_kernel_config=ck,
        memory_config=out_mc,
    )
