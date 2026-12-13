# flash1: grouped routed-expert prefill over an expert pool (slots), for chunks of C tokens.
# Pairs (token, k) whose expert is resident are grouped by slot; groups of A active slots run through sparse_matmul's
# gather mode (compact [1, A, M, H] blocks, slot ids as indices), as qwen36's prefill_grouped._compact does, with
# M bucketed. Experts that are not resident are swapped into slots that this chunk no longer needs (page copies from
# the converted store, byte-identical to the CPU lane), in batches, and computed the same way.
import numpy as np
import torch
import ttnn

TILE = 32
M_BUCKETS = (32, 64, 96, 128, 192, 256)            # capped: bigger groups are split (bounded scratch per group)
A_GROUP = 64


def _ckc():
    return ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)


def _cfg(m, n, bw):
    from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
    return _build_sparse_matmul_config(m, n, in0_block_w=bw)


class PoolPrefill:
    def __init__(self, dev, H=2560, I=640):
        self.dev, self.H, self.I = dev, H, I
        self.zero_row = ttnn.from_torch(torch.zeros(1, 1, TILE, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=dev)
        self.sp = {}
        self.stats = dict(groups=0, swaps=0)

    def _sparsity(self, S):
        if S not in self.sp:
            self.sp[S] = ttnn.from_torch(torch.ones(1, 1, 1, S, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        return self.sp[S]

    def _group(self, x_rm, pool, pairs_t, pairs_slot, pairs_w, C):
        """One compact group: pairs (token rows, slot ids, weights) over <= A_GROUP distinct slots -> [1,1,C,H]."""
        H, I = self.H, self.I
        slots = np.unique(pairs_slot)
        A = A_GROUP if len(slots) > 32 else 32
        pos = {int(s): i for i, s in enumerate(slots)}
        c = np.array([pos[int(s)] for s in pairs_slot])
        counts = np.bincount(c, minlength=A)
        need = int(counts.max())
        M = next((m for m in M_BUCKETS if m >= need), None)
        if M is None:                                              # split the pairs in halves
            h = len(pairs_t) // 2
            a = self._group(x_rm, pool, pairs_t[:h], pairs_slot[:h], pairs_w[:h], C)
            b = self._group(x_rm, pool, pairs_t[h:], pairs_slot[h:], pairs_w[h:], C)
            return ttnn.add(a, b)
        order = np.argsort(c, kind="stable")
        starts = np.cumsum(counts) - counts
        within = np.empty_like(c); within[order] = np.arange(len(c)) - starts[c[order]]
        dest = c * M + within                                      # row of each pair in the [A*M] block
        gather = np.zeros(A * M, np.int64); gather[dest] = pairs_t
        ids = np.full(A, int(slots[0]), np.int64); ids[: len(slots)] = slots
        wslot = np.zeros(A * M, np.float32); wslot[dest] = pairs_w
        gi = ttnn.from_torch(torch.from_numpy(gather.astype(np.int32)).view(1, -1), dtype=ttnn.uint32,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        xg = ttnn.reshape(ttnn.embedding(gi, x_rm, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), (1, A, M, H))
        ex = ttnn.from_torch(torch.from_numpy(ids.astype(np.int32)).view(1, A), dtype=ttnn.uint16,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        sp = self._sparsity(pool.S)
        ug = ttnn.sparse_matmul(xg, pool.gu, sparsity=sp, indices=ex, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=_cfg(M, 2 * I, 16), compute_kernel_config=_ckc(),
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        ug = ttnn.reshape(ug, (1, A, M, 2 * I))
        act = ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, A, M, I])), ttnn.slice(ug, [0, 0, 0, I], [1, A, M, 2 * I]))
        sw = ttnn.from_torch(torch.from_numpy(wslot).view(1, A, M, 1).to(torch.bfloat16), dtype=ttnn.bfloat16,
                             layout=ttnn.TILE_LAYOUT, device=self.dev)
        act = ttnn.multiply(act, sw)                               # routing weight before down (linear)
        dn = ttnn.sparse_matmul(act, pool.dn, sparsity=sp, indices=ex, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                output_tile=ttnn.Tile([32, 32]), program_config=_cfg(M, H, 10), compute_kernel_config=_ckc(),
                                is_input_a_sparse=True, dtype=ttnn.bfloat16)
        dn = ttnn.reshape(dn, (1, 1, A * M, H))
        # scatter back: each token sums its rows; tokens without pairs here read the zero row
        table = ttnn.to_layout(ttnn.reshape(ttnn.concat([dn, self.zero_row], dim=2), (A * M + TILE, H)), ttnn.ROW_MAJOR_LAYOUT)
        # every token gets up to K rows; build a [C, Kmax] index with the zero row as filler
        kmax = int(np.bincount(pairs_t, minlength=C).max())
        back = np.full((C, kmax), A * M, np.int64)
        fill = np.zeros(C, np.int64)
        for d, t in zip(dest, pairs_t):
            back[t, fill[t]] = d; fill[t] += 1
        bi = ttnn.from_torch(torch.from_numpy(back.astype(np.int32)).view(1, -1), dtype=ttnn.uint32,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        per = ttnn.embedding(bi, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)      # [1, C*kmax, H]
        out = ttnn.sum(ttnn.reshape(per, (1, C, kmax, H)), dim=2)
        self.stats["groups"] += 1
        return ttnn.reshape(out, (1, 1, C, H))

    def __call__(self, xm, idx, w, pool, valid, score=None):
        """xm [1,1,C,H] (rows >= valid ignored), idx/w [C,K] experts and weights -> [1,1,C,H]."""
        C = xm.shape[-2]
        x_rm = ttnn.to_layout(ttnn.reshape(xm, (C, self.H)), ttnn.ROW_MAJOR_LAYOUT)
        t_all = np.repeat(np.arange(valid), idx.shape[1])
        e_all = idx[:valid].reshape(-1).astype(np.int64)
        w_all = w[:valid].reshape(-1).astype(np.float32)
        out = None

        def run(sel):
            nonlocal out
            if not sel.any():
                return
            t_, e_, w_ = t_all[sel], e_all[sel], w_all[sel]
            s_ = pool.slot_of[e_]
            us = np.unique(s_)
            for g0 in range(0, len(us), A_GROUP):
                gs = set(us[g0:g0 + A_GROUP].tolist())
                m = np.array([s in gs for s in s_])
                part = self._group(x_rm, pool, t_[m], s_[m], w_[m], C)
                out = part if out is None else ttnn.add(out, part)

        resident = pool.slot_of[e_all] >= 0
        run(resident)
        missing = np.unique(e_all[~resident])
        if len(missing):
            # swap the missing experts in, in batches, over slots whose experts this chunk does not use (or used
            # already: everything resident is done), lowest adaptive score first
            used = set(np.unique(e_all).tolist())
            victims = [s for s in np.argsort(score[pool.expert_at]) if int(pool.expert_at[s]) not in used] if score is not None \
                else [s for s in range(pool.S) if int(pool.expert_at[s]) not in used]
            done_slots = [s for s in range(pool.S) if int(pool.expert_at[s]) in used]
            victims = victims + done_slots                         # resident pairs are all computed already
            B = min(len(victims), 128)
            for b0 in range(0, len(missing), B):
                batch = missing[b0:b0 + B]
                for e, s in zip(batch, victims[:len(batch)]):
                    pool.promote(int(s), int(e))
                    self.stats["swaps"] += 1
                run(np.isin(e_all, batch))
        return out
