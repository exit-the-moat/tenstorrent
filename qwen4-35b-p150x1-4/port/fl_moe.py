# flash1 lever 6: resident experts of the decode / verify rows with expert DEDUP on the card (FLASH_MOE_DEDUP=1).
# Kernels from the Episode 0 Drama 3 port (/opt/ep0/tt-metal drama3/kernels, b570e31b8; library tt-kernels moe_decode):
# expert_mm3_* / expert_mm4_writer (ExpertMMB: each unique routed expert of the R rows read and multiplied ONCE for all
# rows) and moe_combine_b3_* + moe_combine_writer (MoECombineB3: per row sum_j v[b, j] * down[slot of id[b K + j]]).
# flash1 changes: EMM_SORTED (unique list in ascending slot order in all three kernels, so a row's experts are summed
# in the same order whatever the other rows route: verify rows = one-row decode), KB chosen to divide KT (our down
# projection has 20 K tiles), H / K / core counts for Flash-Next (H 2560, top-10), SwiGLU as ttnn ops (our gate/up
# columns are [gate | up], the Drama 3 SwiGLU kernel expects [up | gate]), the shared expert added outside (zero shared
# input, so the combine's sigmoid-gated shared term is 0). Non-resident routed experts: host packing puts them first
# in the row with weight 0 and the row's first resident slot as id (dedup drops the duplicate, the combine's per-(row,
# slot) weight write ends on the real weight): no extra slot read.
import os

import numpy as np
import torch
import ttnn


def _comb_cores(h, cap=40):
    """Largest core count <= cap that divides H/32 (MoECombineB3 needs (H/32) % cores == 0): 40 for 2560, 32 for 2048."""
    return max(d for d in range(1, cap + 1) if (h // 32) % d == 0)

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "moe")
TILE_BYTES = {"BFLOAT16": 2048, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
ENABLED = os.environ.get("FLASH_DEDUP_MOE", "0") == "1"
SORTED = [("EMM_SORTED", "1")]


def _kd(crs, src, ct, rt, cfg, defines=None):
    k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    if defines:
        k.defines = list(k.defines) + defines
    return k


class ExpertMMB:
    """out[u] = A_u @ W[uq[u]] over the U unique slot ids (ascending) of the R*K routed ids; 64 cores as NG column
    groups x SG slot groups. A: [1,1,R,K] token rows (gate/up, shared_a) or [1,NSLOT,32,K] per slot (down).
    -> [1, NSLOT, 32, N] bf16 TILE in L1 (slots >= U not written)."""

    def __init__(self, mesh, NG, n_cores=64, kb=16, D=8):
        assert n_cores % NG == 0
        self.mesh, self.NG, self.SG = mesh, NG, n_cores // NG
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n_cores)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.kb, self.D = kb, D

    def __call__(self, a, w, ids, S, shared_a, msk, k, jlo=0, jhi=256):
        # jlo/jhi: this card's job range over the unique slot index u (EP); (0, 256) = every unique expert
        KT, NT = w.shape[-2] // 32, w.shape[-1] // 32
        KB = max(d for d in range(1, min(self.kb, KT) + 1) if KT % d == 0)
        assert NT % self.NG == 0 and S <= 256
        NTC, SG, D = NT // self.NG, self.SG, self.D
        C = 2 * D
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, S, 32, NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.L1_MEMORY_CONFIG)
        acc = lambda *ts: [x for t in ts for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            n0, s0 = (i % self.NG) * NTC, i // self.NG
            rr[c.x][c.y] = [a.buffer_address(), w.buffer_address(), ids.buffer_address(), n0, s0, SG, msk.buffer_address(), jlo, jhi]
            rw[c.x][c.y] = [w.buffer_address(), ids.buffer_address(), out.buffer_address(), n0, s0, SG, msk.buffer_address(), jlo, jhi]
            rc[c.x][c.y] = [s0, SG, jlo, jhi]
        fid = getattr(ttnn.MathFidelity, os.environ.get("FLASH_EMM_FIDELITY", "LoFi"))
        kernels = [
            _kd(self.crs, "expert_mm3_reader.cpp", [KT, NT, KB, int(shared_a), S, D, C, NTC] + acc(a, w, ids, msk) + [k], rr,
                ttnn.ReaderConfigDescriptor(), SORTED),
            _kd(self.crs, "expert_mm3_writer.cpp" if S <= 128 else "expert_mm4_writer.cpp", [KT, NT, KB, S, D, C, NTC] + acc(w, ids, out, msk) + [k],
                rw, ttnn.WriterConfigDescriptor(), SORTED),
            _kd(self.crs, "expert_mm3_compute.cpp", [KT, KB, int(shared_a), NTC], rc,
                ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        wt = str(w.dtype).split(".")[-1]
        max_jobs = -(-S // SG) * NTC
        cb = lambda i, n, dt=ttnn.bfloat16, page=2048: ttnn.CBDescriptor(  # noqa: E731
            total_size=page * n, core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)])
        cbs = [cb(0, KT if shared_a else 3 * KT), cb(1, C * KB // 2, w.dtype, TILE_BYTES[wt]), cb(4, C * KB // 2, w.dtype, TILE_BYTES[wt]),
               cb(2, 1), cb(5, 1), cb(6, 1, ttnn.bfloat16, 64), cb(16, max_jobs if S <= 128 else 16)]
        ttnn.generic_op([a, w, ids, msk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


class MoECombineB3:
    """out[b] = sum_j v[b, j] * down[pos[id[b K + j]]][row b] + sigmoid(g[b]) * shared[b] (pos: ascending unique ids)."""

    def __init__(self, mesh, H, k, n_cores=None):
        n_cores = n_cores or _comb_cores(H)
        self.mesh, self.H, self.k, self.HT = mesh, H, k, H // 32
        assert self.HT % n_cores == 0
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n_cores)]
        self.per = self.HT // n_cores
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, down, v, shared, g, ids, msk):
        B = v.shape[-2]
        S = B * self.k
        assert S <= 128
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, B, self.H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.L1_MEMORY_CONFIG)
        rct = [self.k, self.HT, B]
        for t in (down, v, shared, g, ids, msk):
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores):
            t0 = i * self.per
            rrt[c.x][c.y] = [t0, self.per, down.buffer_address(), v.buffer_address(), shared.buffer_address(), g.buffer_address(),
                             ids.buffer_address(), msk.buffer_address()]
            wrt[c.x][c.y] = [t0, self.per, out.buffer_address()]
        kernels = [
            _kd(self.crs, "moe_combine_b3_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor(), SORTED),
            _kd(self.crs, "moe_combine_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
            _kd(self.crs, "moe_combine_b3_compute.cpp", [S, self.per], [],
                ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        sizes = {0: (1, 2048), 1: (S, 2048), 2: (S, 2048), 3: (1, 2048), 4: (1, 2048), 5: (1, 2048), 6: (1, 64), 7: (1, 2048), 16: (2, 2048)}
        cbs = [ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=page)])
               for i, (n, page) in sizes.items()]
        ttnn.generic_op([down, v, shared, g, ids, msk, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out


class DedupMoE:
    """One model's dedup MoE parts (built once, before any trace capture)."""

    def __init__(self, mc, H, I, K, rows=(1, 2, 3, 4)):
        m = mc.mesh
        self.mc, self.H, self.I, self.K = mc, H, I, K
        self.gu = ExpertMMB(m, int(os.environ.get("FLASH_EMM_NG_GU", "8")))
        self.dn = ExpertMMB(m, int(os.environ.get("FLASH_EMM_NG_DN", "4")))
        self.mc3 = MoECombineB3(m, H, K, int(os.environ.get("FLASH_EMM_COMB_CORES", str(_comb_cores(H)))))
        rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
        self.msk = rep(torch.ones(1, 32, dtype=torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        self.zg = rep(torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.zsh = {R: rep(torch.zeros(1, 1, R, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT) for R in rows}

    def __call__(self, pool, x, ids, v, R):
        """x [1,1,R,H] bf16 TILE, ids [1,1,1,R*K] uint16 RM (packed), v [1,1,R,K] bf16 TILE -> [1,1,R,H] (DRAM)."""
        S, I = R * self.K, self.I
        ug = self.gu(x, pool.gu, ids, S, True, self.msk, self.K)                          # [1, S, 32, 2I]
        act = ttnn.multiply(ttnn.silu(ttnn.slice(ug, [0, 0, 0, 0], [1, S, 32, I])), ttnn.slice(ug, [0, 0, 0, I], [1, S, 32, 2 * I]))
        down = self.dn(act, pool.dn, ids, S, False, self.msk, self.K)                     # [1, S, 32, H]
        out = self.mc3(down, v, self.zsh[R], self.zg, ids, self.msk)                    # [1, 1, R, H]
        return ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)


def pack(slots, w, on):
    """Host packing per card: slots / w / on [ND, R, K] -> ids [ND, R*K], v [ND, R, K]. Non-resident entries go first in
    their row (original order otherwise) with weight 0 and the first resident slot of the row as id (no extra unique
    slot); a row with no resident expert gets slot 0, weight 0. Vectorised; same result as the per-row loop (pack_loop)."""
    ND, R, K = slots.shape
    on = np.asarray(on, bool)
    slots = np.asarray(slots)
    w = np.asarray(w, np.float32)
    w = w if w.ndim == 3 else np.broadcast_to(w[None], slots.shape)
    order = np.argsort(on, axis=-1, kind="stable")                    # non-resident first, original order kept
    on_s = np.take_along_axis(on, order, -1)
    sl_s = np.take_along_axis(slots, order, -1)
    w_s = np.take_along_axis(w, order, -1)
    first = np.where(on.any(-1), np.take_along_axis(slots, np.argmax(on, -1)[..., None], -1)[..., 0], 0)
    ids = np.where(on_s, sl_s, first[..., None]).astype(np.float32)
    v = np.where(on_s, w_s, 0.0).astype(np.float32)
    return ids.reshape(ND, R * K), v


def pack_loop(slots, w, on):
    """Host packing per card: slots / w / on [ND, R, K] -> ids [ND, R*K], v [ND, R, K]. Non-resident entries go first in
    their row with weight 0 and the row's first resident slot as id (no extra unique slot); a row with no resident expert
    gets slot 0, weight 0."""
    ND, R, K = slots.shape
    ids = np.zeros((ND, R, K), np.float32)
    v = np.zeros((ND, R, K), np.float32)
    for c in range(ND):
        for r in range(R):
            real = np.nonzero(on[c, r])[0]
            nph = K - real.size
            first = slots[c, r, real[0]] if real.size else 0
            ids[c, r, :nph] = first
            ids[c, r, nph:] = slots[c, r, real]
            v[c, r, nph:] = w[c, r, real] if np.ndim(w) == 3 else w[r, real]
    return ids.reshape(ND, R * K), v
