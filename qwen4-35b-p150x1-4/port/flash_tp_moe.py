# flash1: routed experts of a prefill chunk on the cards (FLASH_MESH=2,1), with tt-metal's DeepSeek prefill ops.
#   router (columns permuted to logical ids: card c owns [256c, 256c+256), resident experts first in slot order,
#   then the ring) -> softmax -> top-10 on the card -> masked_bincount (per card, own experts only)
#   -> host reads the 2 x 512 counts (the "expert requests"), lays out 64-row blocks (resident blocks first, ring
#   blocks from a common boundary), writes region offsets + block slot ids
#   -> dispatch (tokens into expert regions, all writes local) -> block-wise sparse_matmul on the resident pool and
#   on the streamed ring -> combine -> post_combine_reduce (router weights, own experts only) -> partial [1,1,C,H].
# Decode keeps the stacked pools (same tensors).
import os, time
import numpy as np
import torch
import ttnn

from flash_card import E, H, I, K, ckc
from flash_tp import ND
from flash_cfg import NL, kblock
import mmcfg

EL = E // ND
BLK = int(os.environ.get("FLASH_MOE_BLK", "64"))


def _cfg(m, n, bw):
    from models.demos.blackhole.qwen36.tt.moe.decode import _build_sparse_matmul_config
    return _build_sparse_matmul_config(m, n, in0_block_w=bw)


class DevMoE:
    def __init__(self, model, ring, C):
        self.m = mdl = model
        self.mc = mc = model.mc
        assert mc.tp_axis == 0, "the dispatch op needs the cards on mesh axis 0 (FLASH_MESH=2,1)"
        self.ring = ring
        self.S = max(p.S for p in mdl.pools if p is not None)
        self.C = C
        self.MAXBUF = C * K + EL * BLK
        own = [torch.where((torch.arange(E) // EL) == c, c, -1).to(torch.int32) for c in range(ND)]
        self.table = mc.dev_parts([o.view(1, E) for o in own], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        self.table1 = ttnn.from_torch(torch.cat([o.view(E) for o in own]), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                      device=mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
        self.perm = [None] * NL
        self.router = [None] * NL
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False)
        self.tm = {}
        self.stats = dict(blocks=0, ring_blocks=0)

    def _t(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def logical(self, L):
        """perm[logical] = global expert id: card c: slots 0..S-1 (resident, slot order), then its ring list."""
        pool = self.m.pools[L]
        rl = self.ring.lists(L)
        perm = np.empty(E, np.int64)
        for c in range(ND):
            perm[c * EL: c * EL + self.S] = pool.expert_at[c, : self.S]
            perm[c * EL + self.S: (c + 1) * EL] = rl[c]
        if self.perm[L] is None or not np.array_equal(self.perm[L], perm):
            w = torch.from_numpy(self.m.experts.router[L][perm])                       # [512, 2560]
            self.router[L] = self.mc.rep(w.T.contiguous().to(torch.bfloat16))
            self.perm[L] = perm
        return perm

    def __call__(self, L, xm, valid, C):
        mdl, mc = self.m, self.mc
        t0 = time.time()
        perm = self.logical(L)
        lg = mmcfg.mm(xm, self.router[L], compute_kernel_config=ckc(), dtype=ttnn.float32)          # [1,1,C,512]
        p = ttnn.softmax(lg, dim=-1)
        vals, idx = ttnn.topk(ttnn.typecast(p, ttnn.bfloat16), k=K, dim=-1)                       # [1,1,C,10]
        vf = ttnn.typecast(vals, ttnn.float32)
        w = ttnn.typecast(ttnn.multiply(vf, ttnn.reciprocal(ttnn.sum(vf, dim=-1, keepdim=True))), ttnn.bfloat16)
        idx_t = ttnn.reshape(idx, (C, K))
        hist = ttnn.experimental.deepseek_prefill.masked_bincount(idx_t, self.table, E, K)
        cnt = [ttnn.to_torch(d).reshape(-1).numpy().astype(np.int64) for d in ttnn.get_device_tensors(hist)]
        self._t("route", t0)
        t0 = time.time()
        # host layout: per card, resident experts' blocks from 0, ring experts' blocks from a common boundary
        nb = [np.ceil(cnt[c][c * EL:(c + 1) * EL] / BLK).astype(np.int64) for c in range(ND)]
        nres = [int(nb[c][: self.S].sum()) for c in range(ND)]
        nring = [int(nb[c][self.S:].sum()) for c in range(ND)]
        B0, B1 = max(nres), max(nring)
        regs, ids_r, ids_g = [], [], []
        for c in range(ND):
            r = np.zeros(E, np.int64)
            b = nb[c]
            st_res = np.concatenate([[0], np.cumsum(b[: self.S])[:-1]])
            st_ring = B0 + np.concatenate([[0], np.cumsum(b[self.S:])[:-1]])
            r[c * EL: c * EL + self.S] = st_res * BLK
            r[c * EL + self.S: (c + 1) * EL] = st_ring * BLK
            regs.append(torch.from_numpy(r.astype(np.int32)).view(1, E))
            a = np.zeros(max(B0, 1), np.int64); a[: nres[c]] = np.repeat(np.arange(self.S), b[: self.S])
            g = np.zeros(max(B1, 1), np.int64); g[: nring[c]] = np.repeat(np.arange(EL - self.S), b[self.S:])
            ids_r.append(torch.from_numpy(a.astype(np.int32)).view(1, -1)); ids_g.append(torch.from_numpy(g.astype(np.int32)).view(1, -1))
        mdl.hits[L] += (int(sum(cnt[c][c * EL: c * EL + self.S].sum() for c in range(ND))),
                        int(sum(cnt[c][c * EL + self.S:(c + 1) * EL].sum() for c in range(ND))))
        for c in range(ND):
            mdl.experts.stats[L, perm[c * EL:(c + 1) * EL]] += cnt[c][c * EL:(c + 1) * EL]
        treg = mc.dev_parts(regs, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        tcnt = mc.dev_parts([torch.from_numpy(cnt[c].astype(np.int32)).view(1, E) for c in range(ND)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.stats["blocks"] += B0 + B1; self.stats["ring_blocks"] += B1
        self._t("plan", t0)
        t0 = time.time()
        x_rm = ttnn.reshape(ttnn.to_layout(xm, ttnn.ROW_MAJOR_LAYOUT), (1, C, H))
        idx3 = ttnn.reshape(ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT), (1, C, K))
        buf, meta = ttnn.experimental.deepseek_prefill.dispatch(
            input_tensor=x_rm, indices_tensor=idx3, expert_offsets_tensor=treg, expert_dispatch_table_tensor=self.table,
            dispatch_group_size=ND, experts_per_chip=EL, num_routed_experts=E, num_experts_per_tok=K, metadata_len=3,
            max_dispatch_buffer_token_size=self.MAXBUF, cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear)
        rpos = self.ring.to_ring(L)

        def ffn(r0, nbk, ids, P):
            # sparse_matmul takes at most P.S indices per call: blocks in pieces of <= S
            if nbk > P.S:
                outs = [ffn(r0 + j, min(P.S, nbk - j), [i[:, j:j + P.S] for i in ids], P) for j in range(0, nbk, P.S)]
                return ttnn.concat(outs, dim=2)
            xb = ttnn.slice(buf, [0, 0, r0 * BLK, 0], [1, 1, (r0 + nbk) * BLK, H])
            xb = ttnn.to_layout(ttnn.reshape(xb, (1, nbk, BLK, H)), ttnn.TILE_LAYOUT)
            ti = mc.dev_parts(ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
            ug = ttnn.sparse_matmul(xb, P.gu, sparsity=P.sparsity, indices=ti, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    output_tile=ttnn.Tile([32, 32]), program_config=_cfg(BLK, 2 * I, kblock(H, 16)), compute_kernel_config=self.ck,
                                    is_input_a_sparse=True, dtype=ttnn.bfloat16)
            ug = ttnn.reshape(ug, (1, nbk, BLK, 2 * I))
            a = ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, nbk, BLK, I])), ttnn.slice(ug, [0, 0, 0, I], [1, nbk, BLK, 2 * I]))
            dn = ttnn.sparse_matmul(a, P.dn, sparsity=P.sparsity, indices=ti, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    output_tile=ttnn.Tile([32, 32]), program_config=_cfg(BLK, H, kblock(I, 10)), compute_kernel_config=self.ck,
                                    is_input_a_sparse=True, dtype=ttnn.bfloat16)
            return ttnn.reshape(dn, (1, 1, nbk * BLK, H))
        parts = []
        if B0:
            parts.append(ffn(0, B0, ids_r, mdl.pools[L]))
        if B1:
            parts.append(ffn(B0, B1, ids_g, self.ring.pool_ns))
        used = (B0 + B1) * BLK
        if used < self.MAXBUF:
            parts.append(ttnn.zeros([1, 1, self.MAXBUF - used, H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh))
        out = ttnn.to_layout(ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0], ttnn.ROW_MAJOR_LAYOUT)
        comb = ttnn.experimental.deepseek_prefill.combine(
            out, meta, tcnt, treg, dispatch_group_size=ND, experts_per_chip=EL, num_experts_per_tok=K, seq_len_per_chip=C,
            cluster_axis=0, num_links=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            init_zeros=True, use_fp8_combine=False)
        w5 = ttnn.reshape(ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT), (1, 1, C, K, 1))
        idx4 = ttnn.reshape(idx3, (1, 1, C, K))
        red = ttnn.experimental.deepseek_prefill.post_combine_reduce(comb, w5, idx4, self.table1, expert_dim=3,
                                                                     output_memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in (buf, meta, out, comb):
            ttnn.deallocate(t)
        self._t("experts", t0)
        return ttnn.reshape(red, (1, 1, C, H))


from flash_tp_stream import TPPrefillS


class TPPrefillD(TPPrefillS):
    """TPPrefill with the routed experts on the cards (DevMoE) and the ring streamed on CQ1."""

    def __init__(self, model):
        super().__init__(model)
        self.dm = DevMoE(model, self.ring, model.chunk_rows)
        self.stream_min = 0

    def _experts(self, L, xm, valid, C):
        if self.m.pools[L] is None:
            return super()._experts(L, xm, valid, C)
        t0 = time.time()
        out = self.dm(L, xm, valid, C)
        self._t("experts", t0)
        t0 = time.time()
        nxt = self._next_layer(L)
        if nxt is not None:
            self.ring.write(nxt)
        self._t("stream_write", t0)
        return out
