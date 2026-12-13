# P2e task 3: bsfp4 routed experts (Inkling's ExpertMM4 kernels, BS_SILU) for the Qwen4 ND=1 decode path.
# Weights: the bsfp4 conv cache (L<k>.<gu|dn>.codes.npy / .scales.npy, manifests L<k>.bsfp4.manifest.json), built by
# convert_bsfp4.py with the wrapper's own pack(), so the device layout is the wrapper's layout. BsPool replaces TPPool
# for one layer (FLASH_EXPERTS=bsfp4): the routed top-8 ids and weights go to two persistent device buffers (host write
# per token, outside the trace); gate/up (act = silu(g)*u) and down run for the 8 slots, the outputs are weighted and
# summed to [1,1,1,H] (the same value the flash1 pool returns). Run with INK_BSFP4_DEFS=BS_SILU=1.
import os, sys
import numpy as np
import torch
import ttnn
_HERE = os.path.dirname(os.path.abspath(__file__))   # the worktree root (/w/m2 in the container)
# M3: the worktree's own wrapper and kernels (not the stale /w/model copy); env defaults before the import.
os.environ.setdefault("INK_BSFP4_DEFS", "BS_SILU=1")
os.environ.setdefault("INK_BSFP4_KDIR", os.path.join(_HERE, "bsfp4", "kernels"))
sys.path.insert(0, os.path.join(_HERE, "p4b"))            # ink_w stub (E, H, I, K for the wrapper)
sys.path.insert(0, os.path.join(_HERE, "bsfp4", "wrapper"))
import ink_bsfp4 as B  # noqa: E402
import flash_cfg as C_  # noqa: E402

# P4d: slot EP on ND cards (FLASH_EPMODE=slot). Every card holds all 256 experts (bsfp4, 453 MB per layer). The routed
# top-K slots are split by slot range: card c computes slots [c*S, (c+1)*S), S = K // ND. The host writes one routing row
# pair per card, rotated so that card c's own slots come first (positions 0..S-1); the expert kernels run the job range
# [0, S*NT) on every card (same program on the mesh), and each card sums its first S slots. The layer's B all-reduce
# (shared expert + expert partials) then gives the full sum, so EP adds no CCL of its own.
EPMODE_SLOT = os.environ.get("FLASH_EPMODE", "") == "slot"
EPMODE_EP2 = (os.environ.get("Q4_DF2_EP2", "0") == "1") or (os.environ.get("FLASH_EPMODE", "") == "ep2")
EPMODE_EP4 = (os.environ.get("Q4_DF2_EP4", "0") == "1") or (os.environ.get("FLASH_EPMODE", "") == "ep4")
EPMODE_EP = EPMODE_EP2 or EPMODE_EP4
# mk3 lever 1 (Q4_MOE_ROUTE): routing on the card for this pool = TPPool.route_dev_rows with an identity table (every
# expert resident, slot = expert id: row e = [e, 1, e // 2, e % 2]).
Q4_ROUTE = os.environ.get("Q4_MOE_ROUTE", "1") == "1"

E, H, I, K = 256, 2048, 512, 8
CONV = os.environ.get("FLASH_BS_CONV", "/out/conv")
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_EMM = {}
EXF = os.environ.get("Q4_EXF", "1") == "1" and os.environ.get("Q4_EXK", "1") == "1"   # pb12c: fused routed experts
COMBMM = os.environ.get("Q4_COMBMM", "1") == "1"   # pb57: routed combine as one matmul (pw^T @ d) instead of multiply + sum over the 8 slots (default off)
if COMBMM:
    print("[LEVER COMBMM active] routed combine = matmul(pw^T, d)", flush=True)
COMBFUSE = os.environ.get("Q4_COMBFUSE", "1") == "1"   # dmo: one-program combine + shared expert (comb.CombineFused)
if COMBFUSE:
    print("[LEVER COMBFUSE active] one-program combine + shared", flush=True)
SH9 = os.environ.get("Q4_SH9", "0") == "1"           # s2_sh9: shared expert as 9th bsfp4 slot (index 256)
SH9_DIR = os.environ.get("Q4_SH9_DIR", "/out/sh9")
if SH9:
    print(f"[LEVER SH9 active] shared expert as 9th bsfp4 slot (dir={SH9_DIR})", flush=True)
MOETAIL = os.environ.get("Q4_MOETAIL", "0") == "1"     # s1_moeskel: Phase-3 combine+inject fused into ExpertMM4.fused
if MOETAIL:
    print("[LEVER MOETAIL active] Phase-3 combine+inject fused into ExpertMM4.fused", flush=True)
if os.environ.get("Q4_MOESKEL", "0") == "1":
    print("[LEVER MOESKEL active] slim RTAs + P1 in0 overlap + row-0 SiLU + ZA + FORCEON", flush=True)


def _combine(d, pw):
    if COMBMM:
        dT = ttnn.transpose(d, 1, 2)     # [1, 1, K, H]
        pT = ttnn.transpose(pw, 1, 3)    # [1, 1, 1, K]
        return ttnn.matmul(pT, dT)       # [1, 1, 1, H] = sum_k pw_k * d_k
    return ttnn.sum(ttnn.multiply(d, pw), dim=1, keepdim=True)




def _emm(mesh):
    if "e" not in _EMM:
        if os.environ.get("Q4_EXB", "1") == "1":   # pb43 lever (default off): routed-expert launch config from the pb43 sweep
            print("[LEVER EXB active]", flush=True)
            _EMM["e"] = B.ExpertMM4(mesh, rect=os.environ.get("Q4_EXB_RECT", "8x10"),
                                    D=int(os.environ.get("Q4_EXB_D", "2")), RB=int(os.environ.get("Q4_EXB_RB", "16")))
        else:
            _EMM["e"] = B.ExpertMM4(mesh, rect=(os.environ.get("Q4_EXK_RECT", "8x9") if os.environ.get("Q4_EXK", "1") == "1" else None))
    return _EMM["e"]


def _emm9(mesh):
    if "e9" not in _EMM:
        _EMM["e9"] = B.ExpertMM4(mesh, rect=os.environ.get("Q4_SH9_RECT", "9x9"),
                                 D=int(os.environ.get("Q4_EXB_D", "2")), RB=int(os.environ.get("Q4_EXB_RB", "16")))
    return _EMM["e9"]


def load_bs_ep(mesh, layer, which, ep_n=2, card_id=None):
    """EP bsfp4 bank for ND in (2, 4): Card c holds experts c::ep_n + shared (slot E//ep_n on card 0, zero dummy on c>0).
    For ND=4: E_loc = 65/card (~5.4 GB/card vs 21.1 GB on 1 card)!
    card_id != None: load a single shard onto a 1-card mesh for unit parity/timing tests."""
    Kd, Nd = (H, 2 * I) if which == "gu" else (I, H)
    KT, NT = Kd // 32, Nd // 32
    NB = KT // B.BT
    ext, goff, spg = B.s_layout(KT)
    codes = np.load(f"{CONV}/L{layer}.{which}.codes.npy", mmap_mode="r")
    scales = np.load(f"{CONV}/L{layer}.{which}.scales.npy", mmap_mode="r")
    assert codes.shape == (E, NT, KT, 512), (layer, which, codes.shape)
    assert scales.shape == (E, NT, spg), (layer, which, scales.shape, spg)
    sc = np.load(f"{SH9_DIR}/L{layer}.sh.{which}.codes.npy") if SH9 else None
    ss = np.load(f"{SH9_DIR}/L{layer}.sh.{which}.scales.npy") if SH9 else None
    E_loc = E // ep_n + (1 if SH9 else 0)
    cards = [int(card_id)] if card_id is not None else list(range(ep_n))
    c_parts, s_parts = [], []
    for c_ in cards:
        cc = np.ascontiguousarray(codes[c_::ep_n])
        ss_ = np.ascontiguousarray(scales[c_::ep_n])
        if SH9:
            cc = np.concatenate([cc, sc if c_ == 0 else np.zeros_like(sc)], axis=0)
            ss_ = np.concatenate([ss_, ss if c_ == 0 else np.zeros_like(ss)], axis=0)
        c_parts.append(torch.from_numpy(cc.reshape(E_loc * NT * NB, B.BT * 512)).view(torch.int32).reshape(1, E_loc * NT * NB, B.BT * 128))
        s_parts.append(torch.from_numpy(ss_.reshape(E_loc * NT, spg)).view(torch.int32).reshape(1, E_loc * NT, spg // 4))
    if card_id is not None:
        ct = ttnn.from_torch(c_parts[0].unsqueeze(0), dtype=ttnn.uint32, layout=RM, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        st = ttnn.from_torch(s_parts[0].unsqueeze(0), dtype=ttnn.uint32, layout=RM, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        sh0 = ttnn.ShardTensorToMesh(mesh, dim=0)
        ct = ttnn.from_torch(torch.stack(c_parts, dim=0), dtype=ttnn.uint32, layout=RM, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh0)
        st = ttnn.from_torch(torch.stack(s_parts, dim=0), dtype=ttnn.uint32, layout=RM, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh0)
    return B.BsW(ct, st, Kd, Nd, spg, goff)


def load_bs_ep2(mesh, layer, which):
    return load_bs_ep(mesh, layer, which, ep_n=2)


def load_bs(mesh, layer, which):
    """BsW for one projection of one layer from the conv cache (shapes checked against the wrapper's layout)."""
    Kd, Nd = (H, 2 * I) if which == "gu" else (I, H)
    KT, NT = Kd // 32, Nd // 32
    NB = KT // B.BT
    ext, goff, spg = B.s_layout(KT)
    codes = np.load(f"{CONV}/L{layer}.{which}.codes.npy", mmap_mode="r")
    scales = np.load(f"{CONV}/L{layer}.{which}.scales.npy", mmap_mode="r")
    assert codes.shape == (E, NT, KT, 512), (layer, which, codes.shape)
    assert scales.shape == (E, NT, spg), (layer, which, scales.shape, spg)
    if SH9:
        sc = np.load(f"{SH9_DIR}/L{layer}.sh.{which}.codes.npy")
        ss = np.load(f"{SH9_DIR}/L{layer}.sh.{which}.scales.npy")
        assert sc.shape == (1, NT, KT, 512) and ss.shape == (1, NT, spg), (layer, which, sc.shape, ss.shape)
        codes = np.concatenate([np.ascontiguousarray(codes), sc], axis=0)
        scales = np.concatenate([np.ascontiguousarray(scales), ss], axis=0)
        E2 = E + 1
    else:
        codes = np.ascontiguousarray(codes)
        scales = np.ascontiguousarray(scales)
        E2 = E
    c = torch.from_numpy(codes.reshape(E2 * NT * NB, B.BT * 512)).view(torch.int32)
    s = torch.from_numpy(scales.reshape(E2 * NT, spg)).view(torch.int32)
    ct = ttnn.as_tensor(c.reshape(1, 1, E2 * NT * NB, B.BT * 128), dtype=ttnn.uint32, layout=RM, device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    st = ttnn.as_tensor(s.reshape(1, 1, E2 * NT, spg // 4), dtype=ttnn.uint32, layout=RM, device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return B.BsW(ct, st, Kd, Nd, spg, goff)


class BsPool:
    dedup = None                                          # the B op: plain pool path (pool(xm, sl, pw), unpack())

    def __init__(self, mc, L):
        self.mc, self.L = mc, L
        self.emm = _emm(mc.mesh)
        self.comb, self.comb9, self.emm9, self._cout, self._hnew = None, None, None, None, None
        if COMBFUSE:
            from comb import CombineFused
            self.comb = CombineFused(mc.mesh, H=H, K=K)
            if SH9 and not EPMODE_SLOT:
                self.emm9 = _emm9(mc.mesh)
                self.comb9 = CombineFused(mc.mesh, H=H, K=K + 1, grid=(8, 4))
        self.ep2 = EPMODE_EP and (C_.ND in (2, 4))
        self.ep_n = C_.ND if self.ep2 else 1
        if MOETAIL and not self.ep2:
            self._hnew = ttnn.from_torch(torch.zeros(1, 4, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE,
                                         device=mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if self.ep2:
            self.gu = load_bs_ep(mc.mesh, L, "gu", ep_n=self.ep_n)
            self.dn = load_bs_ep(mc.mesh, L, "dn", ep_n=self.ep_n)
        else:
            self.gu = load_bs(mc.mesh, L, "gu")
            self.dn = load_bs(mc.mesh, L, "dn")
        # P2g-2: one packed routing input per layer, as flash_tp.TPPool (row 0 = slot ids, row 1 = weights): one
        # persistent row-major host buffer, filled in place, one copy per layer (was two from_torch + copy per layer).
        # slot EP / EP2: one routing row pair per card (sharded on dim 0); otherwise one (replicated) row pair
        nrow = C_.ND if (EPMODE_SLOT or self.ep2) else 1
        self.S = K // C_.ND if EPMODE_SLOT else K
        if EPMODE_SLOT or self.ep2:
            self.rt = ttnn.from_torch(torch.zeros(nrow, 1, 32, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=RM, device=mc.mesh,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
        else:
            self.rt = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=RM, device=mc.mesh)
        if Q4_ROUTE:
            e_ = torch.arange(E, dtype=torch.float32)
            if self.ep2:
                tabs = []
                for c_ in range(C_.ND):
                    mine = (torch.arange(E) % C_.ND == c_)
                    t_ = torch.zeros(E, 32)
                    t_[:, 0] = torch.where(mine, torch.floor(e_ / C_.ND), torch.zeros_like(e_))
                    t_[:, 1] = mine.float()
                    t_[:, 2] = torch.floor(e_ / 2); t_[:, 3] = e_ % 2
                    tabs.append(t_.to(torch.bfloat16))
                self.tab = ttnn.from_torch(torch.cat(tabs, dim=0), dtype=ttnn.bfloat16, layout=RM, device=mc.mesh,
                                           mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
                self.ident_tab = False
            else:
                t_ = torch.zeros(E, 32)
                t_[:, 0] = e_; t_[:, 1] = 1.0; t_[:, 2] = torch.floor(e_ / 2); t_[:, 3] = e_ % 2
                self.tab = ttnn.from_torch(t_.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=RM, device=mc.mesh)
                self.ident_tab = True
        self._rb = torch.zeros(nrow, 1, 32, 32, dtype=torch.bfloat16)
        self._rh = ttnn.from_torch(self._rb, dtype=ttnn.bfloat16, layout=RM, mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0))
        self._rb[0, 0, 0, 0] = 7.0
        chk = ttnn.to_torch(ttnn.get_device_tensors(self._rh)[0])
        self._rh_borrowed = float(chk.reshape(-1)[0]) == 7.0
        self._rb.zero_()
        # flash_tp compatibility: all experts resident on one card -> slot e is expert e (identity), no misses;
        # the single-row decode path calls set_routing(idx, w), the verify path reads slot_of.
        self.slot_of = np.tile(np.arange(E, dtype=np.int64), (max(1, C_.ND), 1))
        self.set_routing = self.set_routing_packed

    def route_dev_rows(self, lg, sh9=False):
        """Q4_MOE_ROUTE: the TPPool op chain (router logits -> top-K -> softmax -> ids / weights on the card)."""
        from flash_tp import TPPool
        return TPPool.route_dev_rows(self, lg, sh9=sh9)

    def set_routing_packed(self, idx, w):
        """Host write of the routing (all 256 experts are resident, so no misses): one copy into self.rt."""
        ids_ = np.asarray(idx, np.float32); w_ = np.asarray(w, np.float32)
        if EPMODE_SLOT:                                         # card c: its own slots first (rotation by c * S)
            if getattr(self, "_perm", None) is None:
                self._perm = np.stack([np.roll(np.arange(K), -c * self.S) for c in range(self._rb.shape[0])])
            self._rb[:, 0, 0, :K] = torch.from_numpy(ids_[self._perm]).to(torch.bfloat16)
            self._rb[:, 0, 1, :K] = torch.from_numpy(w_[self._perm]).to(torch.bfloat16)
        elif getattr(self, "ep2", False):
            ii = ids_.astype(np.int64)
            for c_ in range(self._rb.shape[0]):
                mine = (ii % C_.ND == c_)
                loc = np.where(mine, ii // C_.ND, 0).astype(np.float32)
                wm = np.where(mine, w_, 0.0).astype(np.float32)
                self._rb[c_, 0, 0, :K] = torch.from_numpy(loc).to(torch.bfloat16)
                self._rb[c_, 0, 1, :K] = torch.from_numpy(wm).to(torch.bfloat16)
        else:
            self._rb[0, 0, 0, :K] = torch.as_tensor(ids_).to(torch.bfloat16)   # slot ids = expert ids (< 256)
            self._rb[0, 0, 1, :K] = torch.as_tensor(w_).to(torch.bfloat16)
        h = self._rh if self._rh_borrowed else ttnn.from_torch(self._rb, dtype=ttnn.bfloat16, layout=RM,
                                                               mesh_mapper=ttnn.ShardTensorToMesh(self.mc.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(h, self.rt)
        return np.zeros(K, bool)

    def unpack(self):
        """Device side of set_routing_packed (trace-safe ops): -> (ids uint16 [1,1,1,K] RM, weights bf16 [1,K,1,1])."""
        rt = ttnn.to_layout(self.rt, TILE)
        ids = ttnn.to_layout(ttnn.typecast(ttnn.slice(rt, [0, 0, 0, 0], [1, 1, 1, K]), ttnn.uint16), RM)
        wd = ttnn.reshape(ttnn.slice(rt, [0, 0, 1, 0], [1, 1, 2, K]), (1, K, 1, 1))
        return ids, wd

    def raw(self, x, sl):
        """D3c: the expert matmul of one token row without the weighted sum (gu act + dn), [1, K, 1, H]."""
        g = self.emm(x, self.gu, sl, K, True, act=True)
        return self.emm(g, self.dn, sl, K, False)

    def raw_multi(self, x, sl, R):
        """D3c AROW: one gu + one dn call for R token rows, no weighted sum. x [1,1,R,H] (token row r in tile row r),
        sl = the R*K ids [1,1,1,R*K] in (row, slot) order -> raw expert outputs [1, R*K, 1, H] (row r's K slots at
        r*K..r*K+K-1). ND=1 only: slot EP rotates per card and does not have the rows in one tensor."""
        assert not EPMODE_SLOT, "raw_multi is the ND=1 (all experts resident) path"
        g = self.emm(x, self.gu, sl, K, True, act=True, nrow=R)
        return self.emm(g, self.dn, sl, K, False, nrow=R)

    def __call__(self, x, sl=None, pw=None, sh=None, sm=None, sh9=False, q4_tail=None):
        if sl is None:
            sl, pw = self.unpack()
        if q4_tail is not None and COMBFUSE and not EPMODE_SLOT and EXF and sm is None:
            h, injm = q4_tail
            if self._hnew is None:
                self._hnew = ttnn.from_torch(torch.zeros(1, 4, 1, H, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE,
                                             device=self.mc.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if sh9:
                return self.emm9.fused(x, self.gu, self.dn, sl, K + 1, q4_tail=(pw, None, h, injm, self._hnew))
            if sh is not None:
                return self.emm.fused(x, self.gu, self.dn, sl, K, q4_tail=(pw, sh, h, injm, self._hnew))
        if sh9 and COMBFUSE and not EPMODE_SLOT:
            d = self.emm9.fused(x, self.gu, self.dn, sl, K + 1)
            if self._cout is None:
                self._cout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                           self.mc.mesh, ttnn.L1_MEMORY_CONFIG)
            return self.comb9(d, pw, sh=None, out=self._cout)
        if COMBFUSE and sh is not None and not EPMODE_SLOT:
            if sm is not None:
                d = sm.dispatch(self.emm, x, self.gu, self.dn, sl, K)   # D4 SHMERGE: captured A + chain-30, ONE merged dispatch
            elif EXF:
                d = self.emm.fused(x, self.gu, self.dn, sl, K)
            else:
                g = self.emm(x, self.gu, sl, K, True, act=True)
                d = self.emm(g, self.dn, sl, K, False)
            if self._cout is None:
                self._cout = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                           self.mc.mesh, ttnn.L1_MEMORY_CONFIG)
            return self.comb(d, pw, sh, out=self._cout)
        if EPMODE_SLOT and self.S < K:
            # this card's slots are positions 0..S-1 (set_routing_packed): run only those jobs, sum only those
            S = self.S
            if EXF:
                d = self.emm.fused(x, self.gu, self.dn, sl, K, slots=(0, S))
            else:
                g = self.emm(x, self.gu, sl, K, True, act=True, jhi=S * self.gu.NT)
                d = self.emm(g, self.dn, sl, K, False, jhi=S * self.dn.NT)
            d = ttnn.slice(d, [0, 0, 0, 0], [1, S, 1, H])
            pw = ttnn.slice(pw, [0, 0, 0, 0], [1, S, 1, 1])
            return _combine(d, pw)
        if EXF:   # pb12c: gate_up + SwiGLU + down in one program (fused kernel)
            d = self.emm.fused(x, self.gu, self.dn, sl, K)
        else:
            g = self.emm(x, self.gu, sl, K, True, act=True)            # [1, K, 1, I] = silu(g) * u per slot
            d = self.emm(g, self.dn, sl, K, False)                     # [1, K, 1, H]
        return _combine(d, pw)
