# SPDX-License-Identifier: Apache-2.0
"""Handwired Global Shared Paged-KV Block Pool + GDN State Pool + Serving Capacity Calculator
for Qwen4-35B-A3B on Tenstorrent Blackhole (1, 2, or 4 cards, zero vLLM dependency).

Architecture:
  - 10 QSA (full-attention) layers share ONE global DRAM block pool per layer:
      * split layout (default for paged_scaled_dot_product_attention_decode):
          k_pool[L]: [num_blocks, nkv_card, block_size, 256] TILE (bf16 or bf8/fp8)
          v_pool[L]: [num_blocks, nkv_card, block_size, 256] TILE (bf16 or bf8/fp8)
      * packed_vk layout (for QSA sparse_sdpa / DeepSeek-DSA long-context):
          kv_pool[L]: [num_blocks, nkv_card, block_size, 512] RM [V(256) | K(256)] (bf16 or fp8_e4m3)
      * compressed indexer keys (CR=4, IDXD=128):
          kc_pool[L]: [num_blocks, 1, block_size // 4, 128] bf16
  - 30 GDN (linear-attention) layers have CONSTANT per-session state (independent of context length!):
      * rec_pool[L][slot]: [1, n_v_card, 128, 128] TILE bf16 (~1.0 MiB/L on ND=1 -> 30 MiB/session)
      * conv_pool[L][slot]: [n_v_card * 2, 3 * 512] RM bf16 (~5.6 MiB/session)
      * Speculative DFlash2 rollback snapshots (R=8) are allocated ONLY per active batch slot B (not per parked session!).
  - Pure-CPU PagedKVManager (zero ttnn dependency) handles:
      * O(1) free-list block allocation + refcounting
      * Content-hashed automatic prefix sharing (block_hash = sha256(parent_hash, block_tokens))
      * Copy-On-Write (COW) when appending into a shared partial/full block (returns explicit DeviceCopyOps)
      * LRU eviction of zero-refcount cached prefix blocks on allocation pressure
      * Speculative DFlash2 reserve_spec(sid, R) / commit_spec(sid, keep, new_tokens) with automatic boundary cleanup
      * Exact int32 page_table [B*R, max_blocks_per_seq] and kv_write_plan [B, 4] generation
"""
from __future__ import annotations

import hashlib
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# Qwen4-35B-A3B defaults (matches flash_cfg.py; overridable via ModelGeom)
@dataclass(frozen=True)
class ModelGeom:
    n_layers: int = 40
    n_qsa_layers: int = 10
    n_gdn_layers: int = 30
    nh: int = 16
    nkv: int = 2
    hd: int = 256
    cr: int = 4
    idxd: int = 128
    gdn_vh: int = 32
    gdn_dv: int = 128
    gdn_dk: int = 128
    h: int = 2048
    hc: int = 4
    nd: int = 1

    @property
    def nkv_card(self) -> int:
        # ND=1 -> 2, ND=2 -> 1, ND=4 -> 1 (KV head replicated across pairs on ND=4)
        return max(1, self.nkv // self.nd)

    @property
    def gdn_vh_card(self) -> int:
        assert self.gdn_vh % self.nd == 0
        return self.gdn_vh // self.nd


@dataclass(frozen=True)
class CowCopyOp:
    """Explicit device block copy triggered by Copy-On-Write before modifying a shared block."""
    src_block: int
    dst_block: int
    valid_tokens: int


@dataclass
class SessionState:
    session_id: int
    gdn_slot: int
    block_ids: List[int] = field(default_factory=list)
    block_hashes: List[Optional[bytes]] = field(default_factory=list)
    seq_len: int = 0
    # Pending speculative lookahead (DFlash2 R=8): extra block allocated if seq_len+R crosses boundary
    spec_reserved_tokens: int = 0
    spec_extra_blocks: List[int] = field(default_factory=list)
    # Tail token ids for the current incomplete block (for prefix hashing once full)
    tail_tokens: List[int] = field(default_factory=list)
    last_full_hash: bytes = b"\x00" * 32


def _hash_block(parent_hash: bytes, tokens: Sequence[int]) -> bytes:
    h = hashlib.blake2b(digest_size=32)
    h.update(parent_hash)
    h.update(struct.pack(f"<{len(tokens)}I", *(int(t) & 0xFFFFFFFF for t in tokens)))
    return h.digest()


class PagedKVManager:
    """Pure-CPU global shared paged-KV block allocator with prefix sharing, COW, LRU eviction,
    GDN state slot pool, and DFlash2 speculative reserve/commit support.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 64,
        max_sessions: int = 64,
        enable_prefix_cache: bool = True,
        geom: Optional[ModelGeom] = None,
    ):
        assert num_blocks >= 1, f"num_blocks={num_blocks}"
        assert block_size >= 32 and block_size % 32 == 0, f"block_size={block_size} must be a multiple of 32"
        assert max_sessions >= 1
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.max_sessions = int(max_sessions)
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.geom = geom or ModelGeom()

        # Free list (never-cached or invalidated blocks, O(1) pop/append)
        self._free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        # Refcount per physical block (0 = either in _free_blocks OR in _evictable_lru)
        self._refcount: List[int] = [0] * num_blocks
        # Prefix cache: block_hash -> physical block_id (contains BOTH active ref>0 and cached ref==0 blocks)
        self._hash_to_block: Dict[bytes, int] = {}
        self._block_to_hash: Dict[int, bytes] = {}
        # LRU of refcount==0 cached prefix blocks (oldest first for eviction)
        self._evictable_lru: OrderedDict[int, bytes] = OrderedDict()

        # GDN state slots (1 per resident session)
        self._free_gdn_slots: List[int] = list(range(max_sessions - 1, -1, -1))
        self.sessions: Dict[int, SessionState] = {}

        # Telemetry
        self.stats = dict(
            allocs=0,
            frees=0,
            prefix_hits=0,
            prefix_evictions=0,
            cow_copies=0,
            peak_active_blocks=0,
        )

    # ---------- Accounting & Health ----------

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks) + len(self._evictable_lru)

    @property
    def num_active_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    @property
    def num_cached_free_blocks(self) -> int:
        return len(self._evictable_lru)

    @property
    def num_free_gdn_slots(self) -> int:
        return len(self._free_gdn_slots)

    def check_invariants(self) -> None:
        """Exhaustive consistency check (for unit tests & debug)."""
        free_set = set(self._free_blocks)
        lru_set = set(self._evictable_lru.keys())
        assert len(free_set) == len(self._free_blocks), "Duplicate in _free_blocks"
        assert free_set.isdisjoint(lru_set), "Block in both _free_blocks and _evictable_lru"
        # Recompute refcounts from live sessions
        expected_rc = [0] * self.num_blocks
        used_gdn = set()
        for st in self.sessions.values():
            assert st.gdn_slot not in used_gdn, f"Duplicate GDN slot {st.gdn_slot}"
            used_gdn.add(st.gdn_slot)
            for b in st.block_ids:
                expected_rc[b] += 1
            for b in st.spec_extra_blocks:
                expected_rc[b] += 1
        assert expected_rc == self._refcount, f"Refcount mismatch: expected={expected_rc} actual={self._refcount}"
        for b in range(self.num_blocks):
            rc = self._refcount[b]
            if rc == 0:
                assert (b in free_set) ^ (b in lru_set), f"Zero-ref block {b} missing or duplicated"
            else:
                assert b not in free_set and b not in lru_set, f"Active block {b} in free/LRU"
        for h, b in self._hash_to_block.items():
            assert self._block_to_hash.get(b) == h
        assert len(self._hash_to_block) == len(self._block_to_hash)
        assert len(used_gdn) + len(self._free_gdn_slots) == self.max_sessions

    # ---------- Internal Block Primitives ----------

    def _alloc_one_block(self) -> int:
        if self._free_blocks:
            blk = self._free_blocks.pop()
        elif self._evictable_lru:
            blk, h = self._evictable_lru.popitem(last=False)
            self._hash_to_block.pop(h, None)
            self._block_to_hash.pop(blk, None)
            self.stats["prefix_evictions"] += 1
        else:
            raise MemoryError(
                f"PagedKVManager OOM: all {self.num_blocks} blocks ({self.num_blocks * self.block_size} tokens) active!"
            )
        assert self._refcount[blk] == 0
        self._refcount[blk] = 1
        self.stats["allocs"] += 1
        act = self.num_active_blocks
        if act > self.stats["peak_active_blocks"]:
            self.stats["peak_active_blocks"] = act
        return blk

    def _incref(self, blk: int) -> None:
        if self._refcount[blk] == 0:
            # Resurrect from evictable LRU cache!
            self._evictable_lru.pop(blk, None)
        self._refcount[blk] += 1
        act = self.num_active_blocks
        if act > self.stats["peak_active_blocks"]:
            self.stats["peak_active_blocks"] = act

    def _decref(self, blk: int) -> None:
        assert self._refcount[blk] > 0, f"Double free of block {blk}"
        self._refcount[blk] -= 1
        if self._refcount[blk] == 0:
            self.stats["frees"] += 1
            h = self._block_to_hash.get(blk)
            if self.enable_prefix_cache and h is not None:
                self._evictable_lru[blk] = h
                self._evictable_lru.move_to_end(blk)
            else:
                if h is not None:
                    self._hash_to_block.pop(h, None)
                    self._block_to_hash.pop(blk, None)
                self._free_blocks.append(blk)

    def _register_full_block_hash(self, blk: int, h: bytes) -> None:
        if not self.enable_prefix_cache:
            return
        if h in self._hash_to_block:
            # Identical block already cached elsewhere; keep existing canonical block in cache
            return
        old_h = self._block_to_hash.get(blk)
        if old_h is not None:
            self._hash_to_block.pop(old_h, None)
        self._hash_to_block[h] = blk
        self._block_to_hash[blk] = h

    def _unhash_block(self, blk: int) -> None:
        old_h = self._block_to_hash.pop(blk, None)
        if old_h is not None:
            self._hash_to_block.pop(old_h, None)
        self._evictable_lru.pop(blk, None)

    # ---------- Session Lifecycle ----------

    def create_session(self, session_id: int, prompt_tokens: Optional[Sequence[int]] = None) -> Tuple[SessionState, int]:
        """Allocate a session (GDN slot + KV blocks for prompt_tokens if given).
        Returns (session_state, num_cached_prefix_tokens).
        Caller only needs to prefill prompt_tokens[num_cached_prefix_tokens:]!
        """
        assert session_id not in self.sessions, f"Session {session_id} already exists"
        if not self._free_gdn_slots:
            raise MemoryError(f"No free GDN state slots (max_sessions={self.max_sessions})")
        gdn_slot = self._free_gdn_slots.pop()
        st = SessionState(session_id=session_id, gdn_slot=gdn_slot)
        self.sessions[session_id] = st

        if not prompt_tokens:
            return st, 0

        bs = self.block_size
        n_tok = len(prompt_tokens)
        n_full = n_tok // bs
        cached_tokens = 0
        parent_h = st.last_full_hash
        prefix_matching = self.enable_prefix_cache

        try:
            for bi in range(n_full):
                chunk = prompt_tokens[bi * bs:(bi + 1) * bs]
                h = _hash_block(parent_h, chunk)
                if prefix_matching and h in self._hash_to_block:
                    blk = self._hash_to_block[h]
                    self._incref(blk)
                    st.block_ids.append(blk)
                    st.block_hashes.append(h)
                    cached_tokens += bs
                    self.stats["prefix_hits"] += 1
                else:
                    prefix_matching = False
                    blk = self._alloc_one_block()
                    st.block_ids.append(blk)
                    st.block_hashes.append(h)
                    self._register_full_block_hash(blk, h)
                parent_h = h

            st.last_full_hash = parent_h
            rem = n_tok - n_full * bs
            if rem > 0:
                blk = self._alloc_one_block()
                st.block_ids.append(blk)
                st.block_hashes.append(None)
                st.tail_tokens = list(prompt_tokens[n_full * bs:])
            st.seq_len = n_tok
            return st, cached_tokens
        except Exception:
            # Roll back partial allocation on OOM
            self.free_session(session_id)
            raise

    def free_session(self, session_id: int) -> None:
        st = self.sessions.pop(session_id)
        for blk in st.spec_extra_blocks:
            self._decref(blk)
        for blk in st.block_ids:
            self._decref(blk)
        self._free_gdn_slots.append(st.gdn_slot)

    def ensure_writable_tail(self, session_id: int) -> Optional[CowCopyOp]:
        """If the last block of session_id is partial AND shared (refcount > 1), perform COW."""
        st = self.sessions[session_id]
        if st.seq_len == 0 or (st.seq_len % self.block_size) == 0:
            return None
        last_blk = st.block_ids[-1]
        if self._refcount[last_blk] <= 1:
            return None
        new_blk = self._alloc_one_block()
        self._decref(last_blk)
        st.block_ids[-1] = new_blk
        st.block_hashes[-1] = None
        self.stats["cow_copies"] += 1
        return CowCopyOp(src_block=last_blk, dst_block=new_blk, valid_tokens=st.seq_len % self.block_size)

    def append_tokens(self, session_id: int, new_tokens: Sequence[int]) -> List[CowCopyOp]:
        """Grow session_id by len(new_tokens) committed tokens (plain decode or chunk append)."""
        st = self.sessions[session_id]
        assert st.spec_reserved_tokens == 0, "Commit or abort pending spec reservation before append_tokens"
        cow_ops: List[CowCopyOp] = []
        bs = self.block_size

        for tok in new_tokens:
            pos_in_blk = st.seq_len % bs
            if pos_in_blk == 0:
                blk = self._alloc_one_block()
                st.block_ids.append(blk)
                st.block_hashes.append(None)
                st.tail_tokens = [int(tok)]
            else:
                op = self.ensure_writable_tail(session_id)
                if op is not None:
                    cow_ops.append(op)
                st.tail_tokens.append(int(tok))
            st.seq_len += 1
            if len(st.tail_tokens) == bs:
                h = _hash_block(st.last_full_hash, st.tail_tokens)
                blk = st.block_ids[-1]
                st.block_hashes[-1] = h
                self._register_full_block_hash(blk, h)
                st.last_full_hash = h
                st.tail_tokens = []
        return cow_ops

    # ---------- DFlash2 Speculative Reserve / Commit ----------

    def reserve_spec_tokens(self, session_id: int, R: int) -> Tuple[int, int, int, List[CowCopyOp]]:
        """Reserve R lookahead KV slots starting at p0 = seq_len (e.g. R=8 for DFlash2).
        Returns (p0, phys_blk0, phys_blk1, cow_ops):
          - phys_blk0: physical block containing p0
          - phys_blk1: physical block containing p0 + R - 1 (equals phys_blk0 if same block!)
          - cow_ops: any COW copy required on a shared partial tail block before writing
        """
        st = self.sessions[session_id]
        assert st.spec_reserved_tokens == 0, f"Session {session_id} already has pending spec reservation"
        assert 1 <= R <= self.block_size, f"R={R} must be in 1..{self.block_size}"
        cow_ops: List[CowCopyOp] = []
        bs = self.block_size
        p0 = st.seq_len
        logical_blk0 = p0 // bs
        logical_blk1 = (p0 + R - 1) // bs

        # Ensure tail block is writable if we're writing into an existing partial block
        if (p0 % bs) != 0:
            op = self.ensure_writable_tail(session_id)
            if op is not None:
                cow_ops.append(op)
            # Invalidate hash if somehow present on tail block
            self._unhash_block(st.block_ids[-1])
            st.block_hashes[-1] = None

        need_total_blocks = logical_blk1 + 1
        cur_blocks = len(st.block_ids)
        extra_needed = max(0, need_total_blocks - cur_blocks)
        try:
            for _ in range(extra_needed):
                st.spec_extra_blocks.append(self._alloc_one_block())
        except Exception:
            for blk in st.spec_extra_blocks:
                self._decref(blk)
            st.spec_extra_blocks.clear()
            raise

        st.spec_reserved_tokens = R
        all_blks = st.block_ids + st.spec_extra_blocks
        phys_blk0 = all_blks[logical_blk0]
        phys_blk1 = all_blks[logical_blk1]
        return p0, phys_blk0, phys_blk1, cow_ops

    def commit_spec_tokens(self, session_id: int, keep: int, accepted_tokens: Sequence[int]) -> None:
        """Commit `keep` (1 <= keep <= R) verified tokens from a prior reserve_spec_tokens(sid, R).
        Promotes any used speculative boundary block into block_ids and frees unused boundary blocks!
        """
        st = self.sessions[session_id]
        R = st.spec_reserved_tokens
        assert R > 0, f"Session {session_id} has no active spec reservation"
        assert 0 <= keep <= R and len(accepted_tokens) == keep, (keep, R, len(accepted_tokens))
        bs = self.block_size
        old_len = st.seq_len
        new_len = old_len + keep
        need_blocks = (new_len + bs - 1) // bs if new_len > 0 else 0
        promote_cnt = max(0, need_blocks - len(st.block_ids))
        assert promote_cnt <= len(st.spec_extra_blocks)

        # Promote needed speculative blocks; free any unneeded speculative blocks
        for i in range(promote_cnt):
            st.block_ids.append(st.spec_extra_blocks[i])
            st.block_hashes.append(None)
        for i in range(promote_cnt, len(st.spec_extra_blocks)):
            self._decref(st.spec_extra_blocks[i])
        st.spec_extra_blocks.clear()
        st.spec_reserved_tokens = 0

        # Update seq_len and register any newly completed full blocks in prefix cache
        for tok in accepted_tokens:
            st.tail_tokens.append(int(tok))
            st.seq_len += 1
            if len(st.tail_tokens) == bs:
                completed_logical = (st.seq_len // bs) - 1
                h = _hash_block(st.last_full_hash, st.tail_tokens)
                blk = st.block_ids[completed_logical]
                st.block_hashes[completed_logical] = h
                self._register_full_block_hash(blk, h)
                st.last_full_hash = h
                st.tail_tokens = []

    def abort_spec_tokens(self, session_id: int) -> None:
        self.commit_spec_tokens(session_id, 0, [])

    # ---------- Device Table Builders (Zero-Copy / Prealloc Friendly) ----------

    def session_active_blocks(self, session_id: int) -> List[int]:
        st = self.sessions[session_id]
        return st.block_ids + st.spec_extra_blocks

    def build_page_table(
        self,
        session_ids: Sequence[int],
        max_blocks_per_seq: Optional[int] = None,
        repeat_per_session: int = 1,
        pad_block_id: int = 0,
    ) -> torch.Tensor:
        """Build int32 page_table [B * repeat_per_session, max_blocks_per_seq] for
        ttnn.transformer.paged_scaled_dot_product_attention_decode.
        """
        lists = [self.session_active_blocks(sid) for sid in session_ids]
        need_max = max((len(x) for x in lists), default=1)
        if max_blocks_per_seq is None:
            # Round up to multiple of 32 for clean TILE / RM alignment
            max_blocks_per_seq = max(32, ((need_max + 31) // 32) * 32)
        assert max_blocks_per_seq >= need_max, f"max_blocks_per_seq={max_blocks_per_seq} < {need_max}"
        B = len(session_ids)
        pt = torch.full((B * repeat_per_session, max_blocks_per_seq), int(pad_block_id), dtype=torch.int32)
        for bi, blks in enumerate(lists):
            row = torch.tensor(blks, dtype=torch.int32)
            for r in range(repeat_per_session):
                pt[bi * repeat_per_session + r, :len(blks)] = row
        return pt

    def build_spec_step_metadata(
        self,
        session_ids: Sequence[int],
        R: int = 8,
        max_blocks_per_seq: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, CowCopyOp]]]:
        """Reserve R speculative tokens for each session in a batch of size B (e.g. B=4, R=8 -> 32 rows!)
        and return:
          - page_table: int32 [B * R, max_blocks_per_seq]
          - cur_pos:    int32 [B * R] (p0_b + r for b in 0..B-1, r in 0..R-1)
          - write_plan: int32 [B, 4]  ([p0_b, phys_blk0_b, phys_blk1_b, valid_b])
          - all_cows:   list of (session_id, CowCopyOp)
        """
        B = len(session_ids)
        cur_pos = torch.zeros(B * R, dtype=torch.int32)
        write_plan = torch.zeros(B, 4, dtype=torch.int32)
        all_cows: List[Tuple[int, CowCopyOp]] = []
        reserved: List[int] = []
        try:
            for bi, sid in enumerate(session_ids):
                p0, blk0, blk1, cows = self.reserve_spec_tokens(sid, R)
                reserved.append(sid)
                for op in cows:
                    all_cows.append((sid, op))
                write_plan[bi, 0] = p0
                write_plan[bi, 1] = blk0
                write_plan[bi, 2] = blk1
                write_plan[bi, 3] = 1
                for r in range(R):
                    cur_pos[bi * R + r] = p0 + r
            pt = self.build_page_table(session_ids, max_blocks_per_seq=max_blocks_per_seq, repeat_per_session=R)
            return pt, cur_pos, write_plan, all_cows
        except Exception:
            for sid in reserved:
                self.abort_spec_tokens(sid)
            raise


# ==============================================================================
# Device-Side Global Paged KV + GDN State Pool (lazy ttnn import, zero GPU on CPU)
# ==============================================================================

class DevicePagedKVPool:
    """Allocates and manages the physical DRAM tensors for all 10 QSA layers + 30 GDN layers
    backed by a PagedKVManager.
    """

    def __init__(
        self,
        mesh,
        manager: PagedKVManager,
        kv_dtype: str = "bf16",
        layout_mode: str = "split",
        alloc_kc: bool = True,
        alloc_gdn: bool = False,
        active_verify_B: int = 4,
        verify_R: int = 8,
    ):
        import ttnn

        assert kv_dtype in ("bf16", "bf8", "fp8")
        assert layout_mode in ("split", "packed_vk")
        self.mesh = mesh
        self.mgr = manager
        self.kv_dtype = kv_dtype
        self.layout_mode = layout_mode
        self.geom = g = manager.geom
        nb = manager.num_blocks
        bs = manager.block_size
        nkv = g.nkv_card

        dt = ttnn.bfloat16 if kv_dtype == "bf16" else ttnn.bfloat8_b
        DRAM = ttnn.DRAM_MEMORY_CONFIG
        TILE = ttnn.TILE_LAYOUT
        RM = ttnn.ROW_MAJOR_LAYOUT

        self.k_pool = []
        self.v_pool = []
        self.kv_pool = []
        self.kc_pool = []
        for _ in range(g.n_qsa_layers):
            if layout_mode == "split":
                self.k_pool.append(ttnn.zeros(
                    [nb, nkv, bs, g.hd], dtype=dt, layout=TILE, device=mesh, memory_config=DRAM))
                self.v_pool.append(ttnn.zeros(
                    [nb, nkv, bs, g.hd], dtype=dt, layout=TILE, device=mesh, memory_config=DRAM))
            else:
                self.kv_pool.append(ttnn.zeros(
                    [nb, nkv, bs, 2 * g.hd], dtype=dt, layout=RM if kv_dtype != "bf8" else TILE, device=mesh, memory_config=DRAM))
            if alloc_kc:
                kc_rows = max(32, bs // g.cr)
                self.kc_pool.append(ttnn.allocate_tensor_on_device(
                    ttnn.Shape([nb, 1, kc_rows, g.idxd]), ttnn.bfloat16, TILE, mesh, DRAM))

        # Optional global GDN state pool (per resident session slot)
        self.gdn_rec = []
        self.gdn_conv = []
        self.gdn_snap_bufs = []
        self.gdn_conv_hist = []
        if alloc_gdn:
            nv = g.gdn_vh_card
            for _ in range(g.n_gdn_layers):
                self.gdn_rec.append([
                    ttnn.allocate_tensor_on_device(ttnn.Shape([1, nv, g.gdn_dv, g.gdn_dk]), ttnn.bfloat16, TILE, mesh, DRAM)
                    for _ in range(manager.max_sessions)
                ])
                self.gdn_conv.append([
                    ttnn.allocate_tensor_on_device(ttnn.Shape([nv * 2, 3 * 512]), ttnn.bfloat16, RM, mesh, DRAM)
                    for _ in range(manager.max_sessions)
                ])
                # Rollback snapshots allocated ONLY for active verify batch B (not per parked session!)
                self.gdn_snap_bufs.append([
                    [ttnn.allocate_tensor_on_device(ttnn.Shape([1, nv, g.gdn_dv, g.gdn_dk]), ttnn.bfloat16, TILE, mesh, DRAM)
                     for _ in range(verify_R)]
                    for _ in range(active_verify_B)
                ])
                self.gdn_conv_hist.append([
                    ttnn.allocate_tensor_on_device(ttnn.Shape([nv * 2, (3 + verify_R) * 512]), ttnn.bfloat16, RM, mesh, DRAM)
                    for _ in range(active_verify_B)
                ])

    def _copy_block_tiles(self, src, dst, src_t0: int, dst_t0: int) -> None:
        """32-core raw tile DMA copy of one KV block (works natively for both bf16 and bfloat8_b!)."""
        import os
        import ttnn
        nkv = self.geom.nkv_card
        bs = self.mgr.block_size
        hd = self.geom.hd
        nt_blk = nkv * (bs // 32) * (hd // 32)
        pg_b = 1088 if dst.dtype == ttnn.bfloat8_b else 2048
        if not hasattr(self, "_cp_crs"):
            g = self.mesh.compute_with_storage_grid_size()
            cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nt_blk)]
            self._cp_crs = ttnn.num_cores_to_corerangeset(nt_blk, g, True)
            self._cp_rta = ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                self._cp_rta[c.x][c.y] = [i]
            self._cp_ksrc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnp", "kv_block_copy_dm.cpp")
        acc = ttnn.TensorAccessorArgs(src).get_compile_time_args() + ttnn.TensorAccessorArgs(dst).get_compile_time_args()
        cb = ttnn.CBDescriptor(
            total_size=pg_b, core_ranges=self._cp_crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=dst.dtype, page_size=pg_b)],
        )
        kd = ttnn.KernelDescriptor(
            kernel_source=self._cp_ksrc, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._cp_crs, compile_time_args=[pg_b] + acc,
            runtime_args=self._cp_rta,
            common_runtime_args=[src.buffer_address(), dst.buffer_address(), int(src_t0), int(dst_t0)],
            config=ttnn.ReaderConfigDescriptor(),
        )
        ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb]))

    def write_prefill_blocks(
        self,
        layer_i: int,
        block_ids: Sequence[int],
        k_src_h: torch.Tensor,
        v_src_h: torch.Tensor,
        n_tok: int,
    ) -> None:
        """Write prefill K/V [1, NKV, >=n_tok, HD] (host torch) into physical blocks of layer_i."""
        import ttnn
        assert self.layout_mode == "split"
        bs = self.mgr.block_size
        nkv = self.geom.nkv_card
        hd = self.geom.hd
        nt_blk = nkv * (bs // 32) * (hd // 32)
        k_pool = self.k_pool[layer_i]
        v_pool = self.v_pool[layer_i]
        dt = k_pool.dtype
        for lb, pb in enumerate(block_ids):
            s0 = lb * bs
            s1 = min(n_tok, s0 + bs)
            if s0 >= n_tok:
                break
            nkv_in = int(k_src_h.shape[1])
            kb = torch.zeros(1, nkv_in, bs, hd, dtype=torch.bfloat16)
            vb = torch.zeros(1, nkv_in, bs, hd, dtype=torch.bfloat16)
            kb[:, :, :s1 - s0, :] = k_src_h[:, :, s0:s1, :].to(torch.bfloat16)
            vb[:, :, :s1 - s0, :] = v_src_h[:, :, s0:s1, :].to(torch.bfloat16)
            if self.geom.nd > 1 and nkv_in != nkv:
                if nkv_in == nkv * self.geom.nd:
                    mm = ttnn.ShardTensorToMesh(self.mesh, dim=1)
                else:
                    grp = max(1, self.geom.nd // nkv_in)
                    kb = torch.cat([kb[:, c // grp : (c // grp) + nkv] for c in range(self.geom.nd)], dim=1).contiguous()
                    vb = torch.cat([vb[:, c // grp : (c // grp) + nkv] for c in range(self.geom.nd)], dim=1).contiguous()
                    mm = ttnn.ShardTensorToMesh(self.mesh, dim=1)
            else:
                mm = ttnn.ReplicateTensorToMesh(self.mesh)
            kd = ttnn.from_torch(kb, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm)
            vd = ttnn.from_torch(vb, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm)
            self._copy_block_tiles(kd, k_pool, 0, pb * nt_blk)
            self._copy_block_tiles(vd, v_pool, 0, pb * nt_blk)
            ttnn.deallocate(kd)
            ttnn.deallocate(vd)

    def apply_cow_copies(self, cow_ops: Sequence[CowCopyOp]) -> None:
        """Execute any Copy-On-Write block copies across all 10 QSA layers on device (zero host roundtrip!)."""
        if not cow_ops:
            return
        bs = self.mgr.block_size
        nkv = self.geom.nkv_card
        hd = self.geom.hd
        nt_blk = nkv * (bs // 32) * (hd // 32)
        for op in cow_ops:
            sb, db = op.src_block, op.dst_block
            for li in range(self.geom.n_qsa_layers):
                assert self.layout_mode == "split"
                self._copy_block_tiles(self.k_pool[li], self.k_pool[li], sb * nt_blk, db * nt_blk)
                self._copy_block_tiles(self.v_pool[li], self.v_pool[li], sb * nt_blk, db * nt_blk)


# ==============================================================================
# Serving Capacity & Memory Budget Calculator (1, 2, 4 Blackhole p150a cards)
# ==============================================================================

@dataclass
class CapacityReport:
    nd: int
    kv_dtype: str
    weight_mode: str
    block_size: int
    active_B: int
    dflash2_R: int
    dram_per_card_gb: float
    weights_per_card_gb: float
    scratch_and_trace_gb: float
    verify_snap_per_card_gb: float
    available_kv_gdn_gb: float
    bytes_per_kv_block_per_card: int
    bytes_per_kv_token_total: float
    gdn_state_mb_per_session_per_card: float
    max_global_blocks: int
    max_global_tokens: int
    max_sessions_by_ctx: Dict[int, int]


def calculate_serving_capacity(
    nd: int = 1,
    kv_dtype: str = "bf16",
    weight_mode: str = "bsfp4_coresident",
    block_size: int = 64,
    active_B: int = 4,
    dflash2_R: int = 8,
    include_kc: bool = True,
    dram_per_card_gb: float = 32.0,
    scratch_and_trace_gb: float = 2.0,
    ctx_lengths: Sequence[int] = (2048, 8192, 32768, 65536, 131072, 262144, 1048576),
) -> CapacityReport:
    """Compute exact Blackhole serving capacity for Qwen4-35B-A3B across 1, 2, or 4 cards.

    Weight modes (measured on Blackhole p150a from q4/unified):
      - "bsfp4_coresident": current Qwen4-35B-A3B layout (ND=1: 21.1 GB weights; ND=2: 11.4 GB/card; ND=4: 6.5 GB/card)
      - "bf4_bf8_single_copy": single-copy native bf4/bf8 experts shared by prefill & decode
          (ND=1: ~19.8 GB; ND=2: ~10.7 GB/card; ND=4: ~6.1 GB/card)
    Note on ND=4 QSA KV heads: Qwen4 has NKV=2, so ND=1 has 2 KV heads/card, ND=2 has 1 KV head/card,
    and ND=4 has 1 KV head/card (KV heads replicated across 2 pairs of cards; GDN VH=32 splits 8 heads/card!).
    """
    assert nd in (1, 2, 4)
    assert kv_dtype in ("bf16", "fp8", "bf8")
    g = ModelGeom(nd=nd)

    # Measured per-card resident weight footprints (dense + experts + DFlash2 5L drafter ~0.65 GB)
    weight_table = {
        "bsfp4_coresident": {1: 21.75, 2: 11.95, 4: 6.95},
        "bf4_bf8_single_copy": {1: 20.45, 2: 11.30, 4: 6.60},
    }
    weights_gb = weight_table[weight_mode][nd]

    # Active verify rollback snapshots (30 GDN layers * B * R * rec_state + conv_hist)
    # rec_state per layer per card = gdn_vh_card * 128 * 128 * 2 B
    gdn_rec_bytes_card = g.n_gdn_layers * g.gdn_vh_card * g.gdn_dv * g.gdn_dk * 2
    gdn_conv_bytes_card = g.n_gdn_layers * (g.gdn_vh_card * 2) * (3 * 512) * 2
    gdn_ple_bytes_card = 9 * g.hc * g.h * 2
    gdn_state_per_sess_card = gdn_rec_bytes_card + gdn_conv_bytes_card + gdn_ple_bytes_card
    if dflash2_R > 1:
        snap_bytes_card = active_B * (
            dflash2_R * gdn_rec_bytes_card
            + g.n_gdn_layers * (g.gdn_vh_card * 2) * ((3 + dflash2_R) * 512) * 2
        )
    else:
        snap_bytes_card = 0
    snap_gb = snap_bytes_card / (1024 ** 3)

    avail_gb = max(0.0, dram_per_card_gb - weights_gb - scratch_and_trace_gb - snap_gb)
    avail_bytes = int(avail_gb * (1024 ** 3))

    # Per-block KV + optional kc bytes per card
    elem_bytes = 2.0 if kv_dtype == "bf16" else (1.0625 if kv_dtype == "bf8" else 1.0)
    kv_block_bytes = int(math.ceil(g.n_qsa_layers * g.nkv_card * block_size * (2 * g.hd) * elem_bytes))
    kc_rows = max(32, block_size // g.cr) if include_kc else 0
    kc_block_bytes = g.n_qsa_layers * kc_rows * g.idxd * 2 if include_kc else 0
    block_bytes_card = kv_block_bytes + kc_block_bytes

    # Global max blocks (if 100% of available memory went to KV)
    max_blocks = avail_bytes // block_bytes_card if block_bytes_card > 0 else 0
    max_tokens = max_blocks * block_size

    # Max concurrent sessions at each target context length L (accounting for BOTH KV blocks AND per-session GDN state!)
    max_sess: Dict[int, int] = {}
    for ctx in ctx_lengths:
        blks_per_sess = (ctx + block_size - 1) // block_size
        per_sess_bytes = blks_per_sess * block_bytes_card + gdn_state_per_sess_card
        max_sess[ctx] = avail_bytes // per_sess_bytes if per_sess_bytes > 0 else 0

    return CapacityReport(
        nd=nd,
        kv_dtype=kv_dtype,
        weight_mode=weight_mode,
        block_size=block_size,
        active_B=active_B,
        dflash2_R=dflash2_R,
        dram_per_card_gb=dram_per_card_gb,
        weights_per_card_gb=round(weights_gb, 2),
        scratch_and_trace_gb=round(scratch_and_trace_gb, 2),
        verify_snap_per_card_gb=round(snap_gb, 3),
        available_kv_gdn_gb=round(avail_gb, 2),
        bytes_per_kv_block_per_card=block_bytes_card,
        bytes_per_kv_token_total=round(block_bytes_card / block_size, 1),
        gdn_state_mb_per_session_per_card=round(gdn_state_per_sess_card / (1024 ** 2), 2),
        max_global_blocks=max_blocks,
        max_global_tokens=max_tokens,
        max_sessions_by_ctx=max_sess,
    )


def format_capacity_table(reports: Sequence[CapacityReport]) -> str:
    ctxs = list(reports[0].max_sessions_by_ctx.keys())
    def _lbl(c):
        return f"{c // 1024}k" if c < 1048576 else f"{c // 1048576}M"
    hdr = (
        f"{'ND':>2} {'KV':>4} {'WMode':>10} {'B':>2} {'AvailGB':>7} {'KV/tok':>7} "
        f"{'GDN/s':>6} {'MaxTok':>8} | "
        + " ".join(f"{_lbl(c):>5}" for c in ctxs)
    )
    lines = [hdr, "-" * len(hdr)]
    for r in reports:
        wm = "bsfp4" if r.weight_mode == "bsfp4_coresident" else "bf4_bf8"
        cols = " ".join(f"{r.max_sessions_by_ctx[c]:>5d}" for c in ctxs)
        lines.append(
            f"{r.nd:>2d} {r.kv_dtype:>4s} {wm:>10s} {r.active_B:>2d} {r.available_kv_gdn_gb:>7.2f} "
            f"{r.bytes_per_kv_token_total/1024:>6.1f}K {r.gdn_state_mb_per_session_per_card:>5.1f}M "
            f"{r.max_global_tokens//1024:>7d}k | {cols}"
        )
    return "\n".join(lines)
