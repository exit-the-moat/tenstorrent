# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PagedPrefixTree shared prefixing and strict shared-page eviction."""
import random
from prefix_tree_kv import KV_PAGE_TOKENS, PagedPrefixTree


def _tok_page(seed: int) -> list[int]:
    return [(seed * 10007 + i) & 0xFFFF for i in range(KV_PAGE_TOKENS)]


def _make_prompt(seeds: list[int], tail: int = 128) -> list[int]:
    out = []
    for s in seeds:
        out.extend(_tok_page(s))
    out.extend([99999] * tail)
    return out


def test_shared_system_prompt_stored_once():
    tree = PagedPrefixTree(num_phys_pages=100, max_gdn_ckpts=32)
    sys_seeds = [1, 2, 3, 4, 5]  # 5 pages = 5120 tokens

    agents = [
        _make_prompt(sys_seeds + [100 + a, 200 + a], tail=128)
        for a in range(4)
    ]

    for i, toks in enumerate(agents):
        m = tree.match_prefix(toks)
        if i == 0:
            assert m.kv_hit_pages == 0 and m.ckpt_hit_pages == 0
        else:
            assert m.kv_hit_pages == 5 and m.ckpt_hit_pages == 5, (i, m)
        lease = tree.acquire_for_request(toks, 8, m)
        tree.commit_full_pages(
            lease, toks, up_to_pages=7,
            ckpt_pages={5, 7},
            save_ckpt_fn=lambda k, pos, i=i: f"ckpt_{i}_{pos}",
        )
        tree.release_lease(lease)
        tree.check_invariants()

    # Expected: 5 shared sys pages + 4 * 2 unique agent pages = 13 tree pages total!
    st = tree.stats()
    assert st["tree_pages"] == 13, st
    assert st["pinned_pages"] == 0, st

    # Verify all 4 agents actually match those 5 exact same physical pages
    phys_sets = []
    for toks in agents:
        m = tree.match_prefix(toks)
        assert m.kv_hit_pages == 7 and m.ckpt_hit_pages == 7
        phys_sets.append(m.matched_phys_pages[:5])
    assert all(p == phys_sets[0] for p in phys_sets)
    print("test_shared_system_prompt_stored_once PASS")


def test_eviction_stops_at_first_shared_page():
    # Tight pool: 20 physical pages total
    tree = PagedPrefixTree(num_phys_pages=20, max_gdn_ckpts=32)
    sys_seeds = [1, 2, 3, 4]  # 4 shared pages
    pA = _make_prompt(sys_seeds + [11, 12, 13, 14, 15], tail=64)  # 4 shared + 5 private A = 9
    pB = _make_prompt(sys_seeds + [21, 22, 23, 24, 25], tail=64)  # +5 private B = 14 total

    # Conv A runs first
    mA = tree.match_prefix(pA)
    lA = tree.acquire_for_request(pA, 10, mA)
    tree.commit_full_pages(lA, pA, 9, ckpt_pages={4, 9}, save_ckpt_fn=lambda k, pos: f"A_{pos}")
    tree.release_lease(lA)
    tree.check_invariants()

    # Conv B runs next (newer last_access than A!)
    mB = tree.match_prefix(pB)
    assert mB.ckpt_hit_pages == 4
    lB = tree.acquire_for_request(pB, 10, mB)
    tree.commit_full_pages(lB, pB, 9, ckpt_pages={4, 9}, save_ckpt_fn=lambda k, pos: f"B_{pos}")
    tree.release_lease(lB)
    tree.check_invariants()

    # Tree now holds 14 pages (4 shared + 5 A + 5 B); 6 free pages remain.
    assert tree.stats()["tree_pages"] == 14
    assert tree.stats()["free_pages"] == 6

    # Conv C arrives needing 9 total pages (reuses 4 shared pages, needs 5 new + 1 tail = 6? Wait: let's force need=8 new pages!)
    pC = _make_prompt(sys_seeds + [31, 32, 33, 34, 35, 36, 37], tail=64)  # 4 shared + 7 priv + 1 tail = 8 allocs!
    mC = tree.match_prefix(pC)
    assert mC.ckpt_hit_pages == 4
    # Needs 8 new pages while only 6 free -> MUST evict Conv A's unshared tail and STOP at shared page #4!
    lC = tree.acquire_for_request(pC, 12, mC)
    tree.check_invariants()

    # Verify Conv A's 5 private pages were evicted, STOP at 1st shared page occurred:
    assert tree.stats()["shared_stops"] >= 1
    assert tree.match_prefix(pA).kv_hit_pages == 4, f"Expected A stopped at shared page 4, got {tree.match_prefix(pA).kv_hit_pages}"
    assert tree.match_prefix(pA).ckpt_hit_pages == 4
    # Verify Conv B is 100% untouched (still has all 9 pages + ckpt at 9!)
    mB2 = tree.match_prefix(pB)
    assert mB2.kv_hit_pages == 9 and mB2.ckpt_hit_pages == 9, mB2

    tree.commit_full_pages(lC, pC, 11, ckpt_pages={11}, save_ckpt_fn=lambda k, pos: f"C_{pos}")
    tree.release_lease(lC)
    tree.check_invariants()
    print("test_eviction_stops_at_first_shared_page PASS")


def test_partial_eviction_stops_at_checkpoint_anchor():
    tree = PagedPrefixTree(num_phys_pages=16, max_gdn_ckpts=32)
    pA = _make_prompt([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], tail=1)  # 10 pages, checkpoints at depth 4 and 10
    mA = tree.match_prefix(pA)
    lA = tree.acquire_for_request(pA, 11, mA)
    tree.commit_full_pages(lA, pA, 10, ckpt_pages={4, 10}, save_ckpt_fn=lambda k, pos: f"A_{pos}")
    tree.release_lease(lA)
    assert tree.stats()["free_pages"] == 6

    # Disjoint prompt D needs 9 pages -> only 6 free -> must evict >= 3 pages from A.
    # Walking back from 10: 10..5 have no ckpt (Wait: depth 4 HAS ckpt), so 10..5 evict -> stops at depth 4!
    pD = _make_prompt([90, 91, 92, 93, 94, 95, 96, 97], tail=1)
    lD = tree.acquire_for_request(pD, 9)
    tree.check_invariants()
    mA2 = tree.match_prefix(pA)
    assert mA2.kv_hit_pages == 4 and mA2.ckpt_hit_pages == 4, mA2
    tree.release_lease(lD)
    tree.check_invariants()
    print("test_partial_eviction_stops_at_checkpoint_anchor PASS")


def test_randomized_fuzz():
    rng = random.Random(42)
    tree = PagedPrefixTree(num_phys_pages=48, max_gdn_ckpts=16)
    pool_prompts = []
    for i in range(12):
        sys_prefix = [1, 2] if i < 8 else [3, 4]
        branch = sys_prefix + [100 + i * 10 + j for j in range(rng.randint(2, 8))]
        pool_prompts.append(_make_prompt(branch, tail=rng.randint(1, 500)))

    for step in range(500):
        toks = rng.choice(pool_prompts)
        n_full = len(toks) // KV_PAGE_TOKENS
        # Extend prompt slightly sometimes
        if rng.random() < 0.3:
            toks = toks + [777] * rng.randint(1, 1200)
            n_full = len(toks) // KV_PAGE_TOKENS
        total_need = (len(toks) + KV_PAGE_TOKENS - 1) // KV_PAGE_TOKENS + 1
        m = tree.match_prefix(toks)
        lease = tree.acquire_for_request(toks, total_need, m)
        ckpts = {n_full}
        if 2 <= n_full:
            ckpts.add(2)
        tree.commit_full_pages(lease, toks, n_full, ckpt_pages=ckpts, save_ckpt_fn=lambda k, pos: pos)
        if rng.random() < 0.2:
            tree.grow_lease(lease, 1)
        tree.release_lease(lease)
        tree.check_invariants()
        assert len(tree.nodes) + len(tree._free_pages) == 48
    print("test_randomized_fuzz PASS (500 steps)")




def test_concurrent_commit_dedup():
    tree = PagedPrefixTree(num_phys_pages=50, max_gdn_ckpts=32)
    sys_seeds = [1, 2, 3, 4, 5]
    p0 = _make_prompt(sys_seeds + [10], tail=10)
    p1 = _make_prompt(sys_seeds + [20], tail=10)
    l0 = tree.acquire_for_request(p0, 7)
    l1 = tree.acquire_for_request(p1, 7)
    tree.commit_full_pages(l0, p0, 6, ckpt_pages={5, 6}, save_ckpt_fn=lambda k, pos: f"0_{pos}")
    tree.commit_full_pages(l1, p1, 6, ckpt_pages={5, 6}, save_ckpt_fn=lambda k, pos: f"1_{pos}")
    assert l0.logical_to_phys[:5] == l1.logical_to_phys[:5]
    tree.release_lease(l0)
    tree.release_lease(l1)
    tree.check_invariants()
    assert tree.stats()["tree_pages"] == 7
    print("test_concurrent_commit_dedup PASS")


if __name__ == "__main__":
    test_shared_system_prompt_stored_once()
    test_concurrent_commit_dedup()
    test_eviction_stops_at_first_shared_page()
    test_partial_eviction_stops_at_checkpoint_anchor()
    test_randomized_fuzz()
    print("ALL CPU PREFIX TREE TESTS PASSED!")
