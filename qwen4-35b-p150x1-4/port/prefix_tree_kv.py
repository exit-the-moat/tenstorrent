# SPDX-License-Identifier: Apache-2.0
"""1024-token Shared Paged KV + Hybrid GDN/PLE Prefix Tree & Eviction Manager.

Architecture:
  - Physical KV pool has `num_phys_pages` pages, each holding `KV_PAGE_TOKENS = 1024` tokens
    (= 256 blk4 records in LongKVStoreBF8 and 8 32-block pages in IdxStoreBF8).
  - Shared immutable prefix tree keys full 1024-token pages with cryptographic content hashes:
      key = blake2b(parent_key + uint32[1024], digest_size=16)
  - Active/partial <1024 tail pages and in-progress decode pages use private unshared physical pages
    (never mutating shared tree nodes). Only completed full 1024-token pages are committed into
    the tree (deduplicating identically hashed concurrent branches).
  - Eviction invariant (tail-first leaf walk):
      Eviction walks upward from the LRU evictable leaf (`refcount == 0 and len(children) == 0`)
      and STOPS IMMEDIATELY at any parent with `parent.refcount > 0 or len(parent.children) > 0`
      ("the 1st shared KV page"). On an unshared branch (`parent.refcount == 0 and
      len(parent.children) == 0`), if enough pages have been freed AND `parent.has_gdn_ckpt`,
      eviction stops there so the prefix remains resumable; otherwise it continues back to the
      nearest checkpoint or the 1st shared KV page.
  - Hybrid GDN + PLE state checkpoints live in host RAM (~30 MiB/card on TP2), keyed by tree
    node key, with fork-protection and bounded LRU capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import struct
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import torch

KV_PAGE_TOKENS = 1024
_ROOT_HASH = b"\x00" * 16


def hash_kv_block(parent_key: bytes, tokens_1024: Sequence[int]) -> bytes:
    """Compute chained 16-byte blake2b content hash for a full 1024-token page."""
    if len(tokens_1024) != KV_PAGE_TOKENS:
        raise ValueError(f"Expected {KV_PAGE_TOKENS} tokens, got {len(tokens_1024)}")
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_key)
    h.update(struct.pack(f"<{KV_PAGE_TOKENS}I", *(int(t) & 0xFFFFFFFF for t in tokens_1024)))
    return h.digest()


def compute_page_hashes(tokens: Sequence[int], max_full_pages: Optional[int] = None) -> List[bytes]:
    """Compute chained block hashes for every full 1024-token page in `tokens`."""
    n_full = len(tokens) // KV_PAGE_TOKENS
    if max_full_pages is not None:
        n_full = min(n_full, int(max_full_pages))
    keys: List[bytes] = []
    cur = _ROOT_HASH
    for p in range(n_full):
        blk = tokens[p * KV_PAGE_TOKENS : (p + 1) * KV_PAGE_TOKENS]
        cur = hash_kv_block(cur, blk)
        keys.append(cur)
    return keys


@dataclass
class PrefixNode:
    key: bytes
    parent_key: Optional[bytes]
    depth: int                     # 1-indexed page depth (depth=1 => page index 0, tokens [0..1024))
    phys_page: int
    children: Set[bytes] = field(default_factory=set)
    refcount: int = 0
    last_access: int = 0
    has_gdn_ckpt: bool = False
    pinned_fork: bool = False


@dataclass
class PrefixMatch:
    kv_hit_pages: int              # Deepest full-page KV match
    ckpt_hit_pages: int            # Deepest resumable checkpointed page (<= kv_hit_pages, strictly < len(tokens)/1024)
    matched_keys: List[bytes]      # Keys [0 .. kv_hit_pages - 1]
    matched_phys_pages: List[int]  # Physical pages [0 .. kv_hit_pages - 1]
    ckpt_key: Optional[bytes]      # Key at ckpt_hit_pages - 1 (or None if ckpt_hit_pages == 0)


@dataclass
class ActiveLease:
    logical_to_phys: List[int]
    pinned_keys: List[bytes]       # Nodes whose refcount is currently incremented by this lease
    committed_pages: int           # Number of full pages already committed into the tree (0..N)
    released: bool = False


class PagedPrefixTree:
    """Shared 1024-token prefix tree with host GDN+PLE checkpoint store and strict shared-page eviction."""

    def __init__(self, num_phys_pages: int, max_gdn_ckpts: int = 64):
        if int(num_phys_pages) < 1:
            raise ValueError(f"num_phys_pages must be >= 1, got {num_phys_pages}")
        self.num_phys_pages = int(num_phys_pages)
        self.max_gdn_ckpts = max(1, int(max_gdn_ckpts))

        self._free_pages: List[int] = list(range(self.num_phys_pages - 1, -1, -1))
        self.nodes: Dict[bytes, PrefixNode] = {}
        self.gdn_ckpts: Dict[bytes, object] = {}
        self._ckpt_last_access: Dict[bytes, int] = {}
        self._tick: int = 0

        self.stats_counts = {
            "requests": 0,
            "prefix_token_hits": 0,
            "kv_page_hits": 0,
            "evictions": 0,
            "shared_stops": 0,
            "gdn_ckpt_saves": 0,
            "gdn_ckpt_trims": 0,
        }

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _touch_node(self, node: PrefixNode, tick: int) -> None:
        node.last_access = tick
        if node.key in self.gdn_ckpts:
            self._ckpt_last_access[node.key] = tick

    def match_prefix(self, tokens: Sequence[int]) -> PrefixMatch:
        """Walk the prefix tree along full 1024-token blocks of `tokens`."""
        page_keys = compute_page_hashes(tokens)
        matched_keys: List[bytes] = []
        matched_phys: List[int] = []

        for k in page_keys:
            node = self.nodes.get(k)
            if node is None:
                break
            matched_keys.append(k)
            matched_phys.append(node.phys_page)

        kv_hit_pages = len(matched_keys)
        # Must leave >= 1 token to evaluate through model forward / verify!
        max_start_pages = max(0, (len(tokens) - 1) // KV_PAGE_TOKENS)
        ckpt_hit_pages = 0
        ckpt_key: Optional[bytes] = None
        for idx in range(min(kv_hit_pages, max_start_pages) - 1, -1, -1):
            cand_k = matched_keys[idx]
            node = self.nodes.get(cand_k)
            if node is not None and node.has_gdn_ckpt and cand_k in self.gdn_ckpts:
                ckpt_hit_pages = idx + 1
                ckpt_key = cand_k
                break

        return PrefixMatch(
            kv_hit_pages=kv_hit_pages,
            ckpt_hit_pages=ckpt_hit_pages,
            matched_keys=matched_keys,
            matched_phys_pages=matched_phys,
            ckpt_key=ckpt_key,
        )

    def _alloc_phys_pages(self, need: int) -> List[int]:
        if need <= 0:
            return []
        if len(self._free_pages) < need:
            self._evict_pages(need)
        if len(self._free_pages) < need:
            raise RuntimeError(
                f"KV pool exhausted: need {need} free pages, have {len(self._free_pages)} "
                f"(total={self.num_phys_pages}, tree={len(self.nodes)})"
            )
        return [self._free_pages.pop() for _ in range(need)]

    def acquire_for_request(
        self,
        tokens: Sequence[int],
        total_pages_needed: int,
        match: Optional[PrefixMatch] = None,
    ) -> ActiveLease:
        """Pin matched prefix pages (0..ckpt_hit_pages-1) and allocate private pages for suffix + decode."""
        if match is None:
            match = self.match_prefix(tokens)
        total_pages_needed = max(1, int(total_pages_needed))
        start_pages = match.ckpt_hit_pages
        if start_pages > total_pages_needed:
            start_pages = total_pages_needed

        tick = self._next_tick()
        self.stats_counts["requests"] += 1
        self.stats_counts["prefix_token_hits"] += start_pages * KV_PAGE_TOKENS
        self.stats_counts["kv_page_hits"] += start_pages

        pinned_keys: List[bytes] = []
        logical_to_phys: List[int] = []
        for idx in range(start_pages):
            k = match.matched_keys[idx]
            node = self.nodes[k]
            node.refcount += 1
            self._touch_node(node, tick)
            pinned_keys.append(k)
            logical_to_phys.append(node.phys_page)

        priv_need = total_pages_needed - start_pages
        logical_to_phys.extend(self._alloc_phys_pages(priv_need))
        return ActiveLease(
            logical_to_phys=logical_to_phys,
            pinned_keys=pinned_keys,
            committed_pages=start_pages,
        )

    def grow_lease(self, lease: ActiveLease, extra_pages: int = 1) -> List[int]:
        """Allocate extra private physical pages for active decode growth."""
        if lease.released:
            raise RuntimeError("Cannot grow a released KV lease")
        pages = self._alloc_phys_pages(int(extra_pages))
        lease.logical_to_phys.extend(pages)
        return pages

    def commit_full_pages(
        self,
        lease: ActiveLease,
        tokens: Sequence[int],
        up_to_pages: int,
        ckpt_pages: Optional[Set[int]] = None,
        save_ckpt_fn: Optional[Callable[[bytes, int], object]] = None,
    ) -> None:
        """Promote newly filled full 1024-token pages [lease.committed_pages .. up_to_pages) into the tree."""
        if lease.released:
            return
        max_avail = len(tokens) // KV_PAGE_TOKENS
        target_pages = min(int(up_to_pages), max_avail, len(lease.logical_to_phys))
        ckpt_pages = ckpt_pages or set()
        tick = self._next_tick()

        already = min(target_pages, lease.committed_pages, len(lease.pinned_keys))
        if save_ckpt_fn is not None and ckpt_pages:
            for cp in sorted(ckpt_pages):
                if 1 <= cp <= already:
                    k_cp = lease.pinned_keys[cp - 1]
                    node_cp = self.nodes.get(k_cp)
                    if node_cp is not None:
                        self._touch_node(node_cp, tick)
                        if k_cp not in self.gdn_ckpts:
                            payload = save_ckpt_fn(k_cp, cp * KV_PAGE_TOKENS)
                            if payload is not None:
                                self.save_gdn_ckpt(k_cp, payload)

        if target_pages <= lease.committed_pages:
            return

        page_keys = compute_page_hashes(tokens, max_full_pages=target_pages)

        for p_idx in range(lease.committed_pages, target_pages):
            k = page_keys[p_idx]
            parent_k = page_keys[p_idx - 1] if p_idx > 0 else None
            existing = self.nodes.get(k)
            if existing is not None:
                # Duplicate branch raced or diverged only in private view -> reuse existing shared node!
                priv_pg = lease.logical_to_phys[p_idx]
                if priv_pg != existing.phys_page:
                    self._free_pages.append(priv_pg)
                    lease.logical_to_phys[p_idx] = existing.phys_page
                existing.refcount += 1
                self._touch_node(existing, tick)
                if len(lease.pinned_keys) == p_idx:
                    lease.pinned_keys.append(k)
                node = existing
            else:
                phys_pg = lease.logical_to_phys[p_idx]
                node = PrefixNode(
                    key=k,
                    parent_key=parent_k,
                    depth=p_idx + 1,
                    phys_page=phys_pg,
                    refcount=1,
                    last_access=tick,
                )
                self.nodes[k] = node
                if parent_k is not None:
                    parent = self.nodes[parent_k]
                    parent.children.add(k)
                    if len(parent.children) >= 2:
                        parent.pinned_fork = True
                lease.pinned_keys.append(k)

            if (p_idx + 1) in ckpt_pages and save_ckpt_fn is not None and k not in self.gdn_ckpts:
                payload = save_ckpt_fn(k, (p_idx + 1) * KV_PAGE_TOKENS)
                if payload is not None:
                    self.save_gdn_ckpt(k, payload)

        lease.committed_pages = target_pages

    def release_lease(self, lease: ActiveLease) -> None:
        """Release pinned tree nodes and return any uncommitted tail/decode pages to free pool."""
        if lease.released:
            return
        lease.released = True
        tick = self._next_tick()
        for k in lease.pinned_keys:
            node = self.nodes.get(k)
            if node is not None:
                node.refcount = max(0, node.refcount - 1)
                self._touch_node(node, tick)
        # Any pages beyond committed_pages are unshared private tail/decode buffers
        for priv_pg in lease.logical_to_phys[lease.committed_pages :]:
            self._free_pages.append(priv_pg)

    def _evict_pages(self, need: int) -> int:
        """Evict LRU unshared tails backward, STOPPING STRICTLY at the 1st shared KV page."""
        freed = 0
        while len(self._free_pages) < need:
            leaves = [n for n in self.nodes.values() if n.refcount == 0 and len(n.children) == 0]
            if not leaves:
                break
            cur: Optional[PrefixNode] = min(leaves, key=lambda n: (n.last_access, -n.depth))
            while cur is not None:
                p_key = cur.parent_key
                # Remove cur from tree and reclaim its physical KV page + checkpoint
                self.nodes.pop(cur.key, None)
                self._free_pages.append(cur.phys_page)
                freed += 1
                self.stats_counts["evictions"] += 1
                if cur.key in self.gdn_ckpts:
                    self._drop_gdn_ckpt(cur.key)

                if p_key is None:
                    break
                parent = self.nodes.get(p_key)
                if parent is None:
                    break
                parent.children.discard(cur.key)
                parent.pinned_fork = len(parent.children) >= 2

                # STRICT INVARIANT: STOP IMMEDIATELY at the 1st shared KV page!
                if parent.refcount > 0 or len(parent.children) > 0:
                    self.stats_counts["shared_stops"] += 1
                    break

                # Parent is now an unshared leaf (refcount == 0, len(children) == 0).
                # Stop here ONLY if we already freed enough AND parent has a valid GDN checkpoint
                # so the remaining prefix stays resumable without orphan KV blocks.
                if len(self._free_pages) >= need and parent.has_gdn_ckpt and (parent.key in self.gdn_ckpts):
                    break
                cur = parent
        return freed

    def save_gdn_ckpt(self, key: bytes, payload: object) -> None:
        node = self.nodes.get(key)
        if node is None:
            return
        self.gdn_ckpts[key] = payload
        node.has_gdn_ckpt = True
        self._ckpt_last_access[key] = max(node.last_access, self._next_tick())
        self.stats_counts["gdn_ckpt_saves"] += 1
        self._trim_gdn_ckpts()

    def get_gdn_ckpt(self, key: Optional[bytes]) -> Optional[object]:
        if key is None:
            return None
        val = self.gdn_ckpts.get(key)
        if val is not None:
            tick = self._next_tick()
            self._ckpt_last_access[key] = tick
            node = self.nodes.get(key)
            if node is not None:
                node.last_access = tick
        return val

    def _drop_gdn_ckpt(self, key: bytes) -> None:
        self.gdn_ckpts.pop(key, None)
        self._ckpt_last_access.pop(key, None)
        node = self.nodes.get(key)
        if node is not None:
            node.has_gdn_ckpt = False

    def _trim_gdn_ckpts(self) -> None:
        """Evict oldest interior periodic checkpoints first; protect fork & leaf checkpoints longer."""
        while len(self.gdn_ckpts) > self.max_gdn_ckpts:
            def _prio(k: bytes) -> Tuple[int, int]:
                node = self.nodes.get(k)
                if node is None:
                    return (0, 0)
                is_fork = len(node.children) >= 2 or node.pinned_fork
                is_leaf = len(node.children) == 0
                is_active = node.refcount > 0
                tier = 3 if is_fork else (2 if (is_leaf or is_active) else 1)
                return (tier, self._ckpt_last_access.get(k, node.last_access))

            victim = min(self.gdn_ckpts.keys(), key=_prio)
            self._drop_gdn_ckpt(victim)
            self.stats_counts["gdn_ckpt_trims"] += 1

    def check_invariants(self) -> None:
        """Verify disjointness, child pointers, shared-node safety, and page conservation."""
        free_set = set(self._free_pages)
        assert len(free_set) == len(self._free_pages), "Duplicate physical page in free list"
        tree_pages = [n.phys_page for n in self.nodes.values()]
        assert len(set(tree_pages)) == len(tree_pages), "Duplicate physical page in prefix tree"
        assert free_set.isdisjoint(tree_pages), "Physical page in both free list and prefix tree"

        for k, n in self.nodes.items():
            assert n.key == k
            assert n.refcount >= 0
            if n.parent_key is not None:
                p = self.nodes.get(n.parent_key)
                assert p is not None, f"Orphan node {k.hex()[:8]} missing parent"
                assert k in p.children, f"Parent missing child link for {k.hex()[:8]}"
                assert n.depth == p.depth + 1
            else:
                assert n.depth == 1
            for ck in n.children:
                assert ck in self.nodes, f"Missing child {ck.hex()[:8]} of {k.hex()[:8]}"
            if n.has_gdn_ckpt:
                assert k in self.gdn_ckpts, f"Node {k.hex()[:8]} claims has_gdn_ckpt=True without payload"

    def stats(self) -> dict:
        used_tree = len(self.nodes)
        free_n = len(self._free_pages)
        pinned_n = sum(1 for n in self.nodes.values() if n.refcount > 0)
        fork_n = sum(1 for n in self.nodes.values() if len(n.children) >= 2)
        return {
            "total_pages": self.num_phys_pages,
            "tree_pages": used_tree,
            "pinned_pages": pinned_n,
            "fork_nodes": fork_n,
            "free_pages": free_n,
            "gdn_ckpts": len(self.gdn_ckpts),
            **self.stats_counts,
        }


def extract_gdn_ple_state(model, session: int = 0) -> dict:
    """Snapshot all 30 GDN layer states (on-device -> host tensors) + PLE conv buffer for `session`."""
    import torch
    gdn_parts: List[List[List[torch.Tensor]]] = []
    for lay in model.layers:
        if lay["type"] == "linear_attention":
            layer_tensors: List[List[torch.Tensor]] = []
            for t in lay["states"][session]:
                parts = [ttnn_to_cpu(d) for d in _dev_tensors(t)]
                layer_tensors.append(parts)
            gdn_parts.append(layer_tensors)
    ple = model.ples[session]
    return {
        "pos": int(model.pos[session]),
        "gdn": gdn_parts,
        "ple_cbuf": ple.cbuf.clone(),
    }


def _dev_tensors(t):
    import ttnn
    return ttnn.get_device_tensors(t)


def ttnn_to_cpu(dt):
    import ttnn
    return ttnn.to_torch(dt).clone()


def restore_gdn_ple_state(model, snap: dict, prompt_prefix_ids: Sequence[int], session: int = 0) -> None:
    """Restore 30 GDN states, QSA positions, IdxStoreBF8 ring, and PLE history+conv at `b = snap['pos']`."""
    import torch
    import ttnn

    mc = model.mc
    b = int(snap["pos"])
    assert len(prompt_prefix_ids) == b, f"Expected prefix length {b}, got {len(prompt_prefix_ids)}"

    gdn_iter = iter(snap["gdn"])
    for lay in model.layers:
        if lay["type"] == "linear_attention":
            layer_tensors = next(gdn_iter)
            for t, parts in zip(lay["states"][session], layer_tensors):
                if len(parts) == 1:
                    ht = ttnn.from_torch(
                        parts[0].view(*t.shape).contiguous(),
                        dtype=t.dtype,
                        layout=ttnn.TILE_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh) if hasattr(mc.mesh, "get_num_devices") and mc.mesh.get_num_devices() > 1 else None,
                    )
                else:
                    ht = mc.host_parts([p.view(*t.shape) for p in parts], t.dtype, ttnn.TILE_LAYOUT)
                ttnn.copy_host_to_device_tensor(ht, t)
            if "auth" in lay:
                lay["auth"][session] = "fused"
        else:
            qsa = lay["mix"]
            qsa.pos[session] = b
            lb = getattr(qsa, "_long_bf8", None)
            if lb is not None and lb.idx_store is not None and hasattr(lb.idx_store, "zero_ring"):
                lb.idx_store.zero_ring()

    model.pos[session] = b
    ple = model.ples[session]
    ple.hist = [int(t) for t in prompt_prefix_ids]
    ple.cbuf = snap["ple_cbuf"].clone()
    ple._f_last_eos = -1
    ple._f_seen = 0
