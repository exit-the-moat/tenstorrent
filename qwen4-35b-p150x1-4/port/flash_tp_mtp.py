# flash1: the MTP (multi-token prediction) layer of Qwen3.8-Flash-Next on the TP mesh, first version for measuring the
# on-card draft acceptance. Wiring as vLLM qwen4_exp/nvidia/mtp.py:
#   e  = fc_embedding(gemma_norm_e(embed(x[t+1])))                         [H]
#   hs = fc_hidden(gemma_norm_h(h_t flattened over 4 x 2560) per stream)   [4, H]
#   in = hs + e (every stream) -> one decoder layer (QSA + MoE + shared expert, hyper connections, no PLE)
#   -> MTP hyper mixer (no inject) -> shared lm_head -> draft for x[t+2]
# The input projections run on the host (fp32, ~3 ms) in this version; the layer runs eagerly on the cards with its
# own QSA KV cache; its routed experts run on the CPU lane (no slot pool yet).
import os, time
import numpy as np
import torch
import ttnn
import flash_cfg as C_
from flash_cfg import NL

import bfp
import mmcfg
from flash_card import E, H, HC, I, K, WMAP, GatedResidual, ckc, hf, CONV
from flash_tp import TPShared, CACHE_TP, ND

PRE = "mtp."


MTP_CARD = os.environ.get("FLASH_MTP_CARD", "1") == "1"   # drafter fully on the card (one segment per call)


class TPMTP:
    def __init__(self, model):
        from flash_qsa import QSAAttention
        import json
        self.m = mdl = model
        mc = self.mc = mdl.mc
        m = mc.mesh
        p = PRE + "layers.0"
        sd = hf([k for k in WMAP if k.startswith(p + ".") and ".experts." not in k])
        cdir = CACHE_TP / "MTP"; cdir.mkdir(parents=True, exist_ok=True)
        lay = dict(type="full_attention", L=NL)
        lay["gra"] = GatedResidual(m, sd, f"{p}.attn_hyper_connection", cdir, E4=mdl.E4)
        lay["grm"] = GatedResidual(m, sd, f"{p}.mlp_hyper_connection", cdir, E4=mdl.E4)
        sa = f"{p}.self_attn."
        q, k_, v, o = (sd[sa + f"{n}_proj.weight"] for n in ("q", "k", "v", "o"))
        qc, kc, oc = C_.Q_PER_CARD, C_.KV_PER_CARD, C_.O_PER_CARD
        parts = dict(q=[q[c * qc:(c + 1) * qc].T for c in range(ND)], k=[k_[c * kc:(c + 1) * kc].T for c in range(ND)],
                     v=[v[c * kc:(c + 1) * kc].T for c in range(ND)], o=[o[:, c * oc:(c + 1) * oc].T for c in range(ND)])
        up_fn = lambda n: mc.shard(parts[n], cache=cdir / f"tp.qsa.{n}")
        lay["mix"] = QSAAttention(m, sd, sa, cdir, sessions=mdl.sessions, max_ctx=mdl.max_ctx, kv_fmt=mdl.layers[3]["mix"].kv_fmt,
                                  ckc=ckc(), mm=mmcfg.mm, rope_tab=(mdl.cos_all, mdl.sin_all), chunk=mdl.chunk_rows, nh=C_.NH_CARD, nkv=C_.NKV_CARD,
                                  proj_up=up_fn, host=mc.host0, kv_axis=mc.one_axis)
        self.moe = C_.MOE
        if self.moe:
            lay["shared"] = TPShared(mc, sd, p, cdir, mdl.E1)
            lay["router"] = mc.rep(sd[f"{p}.mlp.gate.weight"].T, cache=cdir / "router.bf16")
        else:                                              # dense model: the MTP layer has a dense MLP
            from flash_tp import TPDenseMLP
            lay["shared"] = TPDenseMLP(mc, sd, p, cdir)
        self.lay = lay
        w = hf([k for k in WMAP if k.startswith(PRE) and not k.startswith(PRE + "layers.")])
        self.fc_e = w[PRE + "fc_embedding.weight"].float()            # [H, H]
        self.fc_h = w[PRE + "fc_hidden.weight"].float()
        self.ne = w[PRE + "pre_fc_norm_embedding.weight"].float() + 1.0
        self.nh = w[PRE + "pre_fc_norm_hidden.weight"].float() + 1.0  # [4 * H]
        self.mixer = GatedResidual(m, w, PRE + "hyper_connection_mixer", cdir, combine=False)
        man = json.load(open(f"{CONV}/L{NL:02d}.manifest.json")) if self.moe else None
        if not self.moe:
            self.gu = self.dn = self.router = None
        else:
            self._load_experts(man, sd, p)
        self.eps = 1e-6
        self.tm = {}
        self._init_fast(mdl, mc, cdir)

    def _load_experts(self, man, sd, p):
        mg, md = man["gu4"], man["dn4"]
        self.gu = np.memmap(f"{CONV}/{mg['file']}", np.uint8, "r").reshape(E, mg["bytes_per_expert"])
        self.dn = np.memmap(f"{CONV}/{md['file']}", np.uint8, "r").reshape(E, md["bytes_per_expert"])
        self.router = sd[f"{p}.mlp.gate.weight"].float().numpy()

    def _init_fast(self, mdl, mc, cdir):
        # fast path (speculative decode): input projections on the cards, traced, 1 or 2 rows per call
        ccd = cdir
        self.d_fce = mc.rep(self.fc_e.T.contiguous().to(torch.bfloat16), cache=ccd / "fast.fce")
        self.d_fch = mc.rep(self.fc_h.T.contiguous().to(torch.bfloat16), cache=ccd / "fast.fch")
        self.d_ne = mc.rep(self.ne.view(1, 1, 1, H).to(torch.bfloat16), cache=ccd / "fast.ne")
        self.d_nh = mc.rep(self.nh.view(1, HC, 1, H).to(torch.bfloat16), cache=ccd / "fast.nh")
        from flash_tp_spec import R as RMAX
        from flash_qsa import QSAStep
        rr = range(1, RMAX + 1)
        self.e_in = {r: mc.rep(torch.zeros(1, 1, r, H, dtype=torch.bfloat16)) for r in rr}
        self.zr = {r: [torch.zeros(1, 1, r, H, dtype=torch.bfloat16)] * ND for r in rr}
        self.ry = {r: mc.dev_parts(self.zr[r], ttnn.bfloat16, ttnn.TILE_LAYOUT) for r in rr}
        # chained drafts: the MTP pre-mixer streams of the last row (input of the next draft row), own step buffers
        self.hbuf_out = mc.rep(torch.zeros(1, HC, 1, H, dtype=torch.bfloat16))
        rp = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=mc.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.cst = [QSAStep(mc.mesh, 1, (mdl.cos_all, mdl.sin_all), rep=rp)]
        self.traces = {}
        # MTP routed experts: a slot pool like a main layer (resident experts on the cards, misses on the CPU lane)
        self.pool = None
        if os.environ.get("MTP_POOL", "1") == "1" and mdl.slots > 0:
            from flash_tp import TPPool
            # MTP routing counts from a calibration run on held-out prompts (t_spec MTP_COUNTS_OUT=...); per model
            cf = os.environ.get("FLASH_MTP_COUNTS", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "mtp_counts_" + os.path.basename(os.environ.get("FLASH_MODEL", "qwen38-flash-next").rstrip("/")) + ".npy"))
            order = list(range(E))
            if cf and os.path.exists(cf):
                order = [int(e) for e in np.argsort(-np.load(cf), kind="stable")]
                print(f"[mtp] pool order from {cf}", flush=True)
            self.pool = TPPool(mc, NL, order, mdl.slots, mdl.upl, (self.gu, self.dn))
            self.rt_m = {r: mc.dev_parts([torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) for r in rr}
            self._rbm = {r: torch.zeros(ND, 1, 32, 32, dtype=torch.bfloat16) for r in rr}
            self._rhm = {r: ttnn.from_torch(self._rbm[r], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                            mesh_mapper=ttnn.ShardTensorToMesh(mc.mesh, dim=0)) for r in rr}
            self._cards = np.arange(ND).reshape(ND, 1)
        self.hits = np.zeros(2, np.int64)
        self.ecount = np.zeros(E, np.int64)                 # MTP routing counts (calibration)
        self.mscore = np.zeros(E)
        self._msel = []
        self.mswaps = int(os.environ.get("MTP_SWAPS", "2")); self.mdecay = float(os.environ.get("FLASH_DECAY", "0.99"))
        self.nswaps = 0

    def _t(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def _gn(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def inputs(self, h_multi, token):
        """h_multi: host fp32 [4 * H] (pre-final-mixer streams of row t), token = x[t+1] -> device [1, 4, 1, H] bf16."""
        e = self._gn(self.m.embed[token].float(), self.ne) @ self.fc_e.T                  # [H]
        hn = self._gn(h_multi.float(), self.nh).view(HC, H) @ self.fc_h.T                 # [4, H]
        x = (hn + e).to(torch.bfloat16).view(1, HC, 1, H)
        return self.mc.rep(x)

    def step(self, s, pos, h_multi, token):
        """One MTP row at position pos (eager). Returns the lm_head logits (host fp32) = the draft distribution."""
        mdl, mc, lay = self.m, self.mc, self.lay
        t0 = time.time()
        h = self.inputs(h_multi, token)
        cos, sin = mdl._rope(pos, 1)
        x, injb = lay["gra"](h)
        o = lay["mix"].decode(x, s, pos, cos, sin)
        o = mc.allreduce(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG))
        h = GatedResidual.inject(h, injb, o)
        xm, injm = lay["grm"](h)
        sh = lay["shared"](xm)
        if not self.moe:
            h = GatedResidual.inject(h, injm, mc.allreduce(sh))
            fx, _ = self.mixer(h)
            lg = ttnn.to_layout(ttnn.matmul(fx, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
            out = torch.cat([t.float().reshape(-1) for t in mc.hosts(lg)])
            self._t("step", t0)
            return out
        xr = mc.host0(ttnn.to_layout(ttnn.typecast(xm, ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)).float().reshape(-1).numpy()
        lg = self.router @ xr[:H]
        p_ = np.exp(lg - lg.max()); p_ /= p_.sum()
        idx = np.argpartition(-p_, K)[:K]; idx = idx[np.argsort(-p_[idx])]
        wts = (p_[idx] / p_[idx].sum()).astype(np.float32)
        y = bfp.experts([self.gu[e] for e in idx], 4, [self.dn[e] for e in idx], 4, wts, H, I, np.ascontiguousarray(xr[:H]))
        ry = mc.dev_parts([torch.from_numpy(y).view(1, 1, 1, H).to(torch.bfloat16), torch.zeros(1, 1, 1, H, dtype=torch.bfloat16)],
                          ttnn.bfloat16, ttnn.TILE_LAYOUT)
        moe = mc.allreduce(ttnn.add(sh, ry))
        h = GatedResidual.inject(h, injm, moe)
        fx, _ = self.mixer(h)
        lg = ttnn.to_layout(ttnn.matmul(fx, mdl.head, compute_kernel_config=ckc(), dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)
        out = torch.cat([t.float().reshape(-1) for t in mc.hosts(lg)])
        self._t("step", t0)
        return out

    def reset(self, s):
        self.lay["mix"].pos[s] = 0

    # ---------------- fast path ----------------
    def _fast_inputs(self, hb, R):
        """hb [1, 4, R, H] pre-final streams (device), self.e_in[R] raw token embeddings -> MTP layer input [1, 4, R, H]."""
        c = ckc()
        sq = ttnn.mean(ttnn.multiply(hb, hb), dim=-1, keepdim=True)                       # [1, 4, R, 1]
        ms = ttnn.multiply(ttnn.sum(sq, dim=1, keepdim=True), 1.0 / HC)                   # mean over the 4 x 2560 values
        hn = ttnn.multiply(ttnn.multiply(hb, ttnn.rsqrt(ttnn.add(ms, self.eps))), self.d_nh)
        hs = mmcfg.mm(hn, self.d_fch, compute_kernel_config=c)                          # [1, 4, R, H]
        e = ttnn.multiply(ttnn.rms_norm(self.e_in[R], epsilon=self.eps), self.d_ne)
        e = mmcfg.mm(e, self.d_fce, compute_kernel_config=c)                             # [1, 1, R, H]
        return ttnn.add(hs, ttnn.repeat(e, ttnn.Shape([1, HC, 1, 1])))

    def _run_fast(self, part, R, longs, st, hb, o):
        from flash_long import gr_rows, inject_rows
        mc, lay, c = self.mc, self.lay, ckc()
        row = lambda t, r: ttnn.slice(t, [0, 0, r, 0], [1, t.shape[1], r + 1, t.shape[-1]])
        if part == "ABQ":
            h = self._fast_inputs(hb if hb.shape[2] == R else ttnn.slice(hb, [0, 0, 0, 0], [1, HC, R, H]), R)
            x, injb = gr_rows(lay["gra"], h)
            mo = lay["mix"].decode_rows(x, 0, st[:R], tuple(longs[:R]))
            h = inject_rows(h, injb, mc.allreduce(ttnn.to_memory_config(mo, ttnn.DRAM_MEMORY_CONFIG)))
            xm, injm = gr_rows(lay["grm"], h)
            p_ = lay["shared"](xm)
            if self.moe:
                lg = mmcfg.mm(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)
                outs, infos = [], []
                for r in range(R):
                    sl, wd, info = self.pool.route_dev(row(lg, r))
                    outs.append(self.pool(row(xm, r), sl, wd))
                    infos.append(ttnn.to_layout(info, ttnn.ROW_MAJOR_LAYOUT))
                p_ = ttnn.add(p_, ttnn.concat(outs, dim=2) if R > 1 else outs[0])
                o["info"] = infos
            h = inject_rows(h, injm, mc.allreduce(p_))
            ttnn.copy(row(h, R - 1), self.hbuf_out)
            fx, _ = gr_rows(self.mixer, h)
            o["out"] = ttnn.to_layout(ttnn.matmul(row(fx, R - 1), self.m.head, compute_kernel_config=c, dtype=ttnn.float32),
                                      ttnn.ROW_MAJOR_LAYOUT)
            return
        if part in ("A", "A1"):
            h = self._fast_inputs(hb if hb.shape[2] == R else ttnn.slice(hb, [0, 0, 0, 0], [1, HC, R, H]), R)
            x, injb = gr_rows(lay["gra"], h)
            qs, gs, tbs = [], [], []
            for r in range(R):
                q, gate, tb = lay["mix"].decode_part1(row(x, r), 0, st[r], part == "A1" and longs[r])
                qs.append(q); gs.append(gate); tbs.append(tb)
            o.update(h=h, injb=injb, q=qs, gate=gs, tb=tbs)
        if part in ("A", "A2"):
            mo = ttnn.concat([lay["mix"].decode_part2(o["q"][r], o["gate"][r], 0, st[r].idx) for r in range(R)], dim=2) if R > 1                 else lay["mix"].decode_part2(o["q"][0], o["gate"][0], 0, st[0].idx)
            h = inject_rows(o["h"], o["injb"], mc.allreduce(ttnn.to_memory_config(mo, ttnn.DRAM_MEMORY_CONFIG)))
            xm, injm = gr_rows(lay["grm"], h)
            if not self.moe:
                o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm))
            else:
                lg = mmcfg.mm(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)
                o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm),
                         xr=ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), lg], dim=-1), ttnn.ROW_MAJOR_LAYOUT))
        if part == "B":
            p_ = o["sh"]
            if self.pool is not None:
                rtt = ttnn.to_layout(self.rt_m[R], ttnn.TILE_LAYOUT)
                outs = []
                for r in range(R):
                    sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(rtt, [0, 0, 2 * r, 0], [1, 1, 2 * r + 1, K]), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
                    w = ttnn.reshape(ttnn.slice(rtt, [0, 0, 2 * r + 1, 0], [1, 1, 2 * r + 2, K]), (1, K, 1, 1))
                    outs.append(self.pool(row(o["xm"], r), sl, w))
                p_ = ttnn.add(p_, ttnn.concat(outs, dim=2) if R > 1 else outs[0])
            h = inject_rows(o["h"], o["injm"], mc.allreduce(ttnn.add(p_, self.ry[R])))
            ttnn.copy(row(h, R - 1), self.hbuf_out)        # pre-mixer streams of the last row: input of a chained draft
            fx, _ = gr_rows(self.mixer, h)
            o["out"] = ttnn.to_layout(ttnn.matmul(row(fx, R - 1), self.m.head, compute_kernel_config=c, dtype=ttnn.float32),
                                      ttnn.ROW_MAJOR_LAYOUT)

    def chain(self, token, pos, trace=True):
        """One chained draft row at position pos: input = the last MTP row's pre-mixer streams + the previous draft."""
        longs = (self.cst[0].prepare(pos),)
        return self.fast(1, [token], self.hbuf_out, self.cst, longs, pos, trace=trace, tag="chain")

    def fast(self, R, tokens, hb, st, longs, pos0, trace=True, tag=""):
        """MTP rows for the last R verify positions (st[0..R-1] prepared for them, hb = pre-final streams [1, 4, 2, H] of
        the verify rows, row 0 = position of st[0]). tokens = the R next tokens. Returns the draft logits of the last row."""
        mc, mdl = self.mc, self.m
        t0 = time.time()
        self._adapt_pool()
        emb = torch.stack([mdl.embed[t] for t in tokens]).view(1, 1, R, H).to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh)), self.e_in[R])
        long_any = any(longs[:R])
        segs = ["ABQ"] if (MTP_CARD and self.pool is not None) else (["A1", "A2", "B"] if long_any else ["A", "B"])
        key = (R, tuple(longs[:R]), tag)
        traced = key in self.traces
        o, outs = {}, []
        for j, part in enumerate(segs):
            if traced:
                ttnn.execute_trace(mc.mesh, self.traces[key][0][j], cq_id=0, blocking=False)
                so = self.traces[key][1][j]
            else:
                self._run_fast(part, R, longs, st, hb, o)
                so = dict(o)
            if part == "A1":
                for r in range(R):
                    if longs[r]:
                        st[r].write_indices(pos0 + r,
                                            mc.host0(so["tb"][r]).to(torch.int64).numpy().reshape(-1)[:512])
            elif part in ("A", "A2") and self.moe:
                xr = mc.host0(so["xr"]).float().reshape(R, -1).numpy()
                ys = np.zeros((R, H), np.float32)
                rows = np.zeros((ND, 2 * R, K), np.float32)
                for r in range(R):
                    lg = xr[r, H:H + E] if xr.shape[1] >= H + E else self.router @ xr[r, :H]
                    p_ = np.exp(lg - lg.max()); p_ /= p_.sum()
                    idx = np.argpartition(-p_, K)[:K]; idx = idx[np.argsort(-p_[idx])]
                    w = (p_[idx] / p_[idx].sum()).astype(np.float32)
                    self.ecount[idx] += 1
                    self._msel.append(idx)
                    miss = np.ones(K, bool)
                    if self.pool is not None:
                        sl = self.pool.slot_of[:, idx]
                        on = (idx % ND == self._cards) & (sl >= 0)
                        rows[:, 2 * r] = np.where(on, sl, 0); rows[:, 2 * r + 1] = np.where(on, w[None, :], 0.0)
                        miss = ~on.any(0)
                    self.hits += (int((~miss).sum()), int(miss.sum()))
                    if miss.any():
                        ys[r] = bfp.experts([self.gu[e] for e in idx[miss]], 4, [self.dn[e] for e in idx[miss]], 4, w[miss], H, I,
                                            np.ascontiguousarray(xr[r, :H]))
                if self.pool is not None:
                    self._rbm[R][:, 0, :2 * R, :K] = torch.from_numpy(rows).to(torch.bfloat16)
                    ttnn.copy_host_to_device_tensor(self._rhm[R], self.rt_m[R])
                ttnn.copy_host_to_device_tensor(mc.host_parts([torch.from_numpy(ys).view(1, 1, R, H).to(torch.bfloat16), self.zr[R][1]],
                                                              ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[R])
            outs.append(so)
        cb, self.after_launch = getattr(self, "after_launch", None), None
        if cb is not None:                            # e.g. the expert-swap uploads on CQ1 while the MTP runs
            cb()
        out = torch.cat([t.float().reshape(-1) for t in mc.hosts(outs[-1]["out"])])
        if "info" in outs[-1]:                        # on-card routing: expert ids back for the pool swaps / counts
            for t in outs[-1]["info"]:
                inf = mc.host0(t).float().reshape(-1)
                idx = (2 * inf[K:2 * K] + inf[2 * K:3 * K]).round().to(torch.int64).numpy()
                self.ecount[idx] += 1
                self._msel.append(idx)
                on = (idx % ND == 0) & (self.pool.slot_of[0, idx] >= 0) | (idx % ND == 1) & (self.pool.slot_of[1 % ND, idx] >= 0)
                self.hits += (int(on.sum()), int((~on).sum()))
        if trace and not traced and os.environ.get("FLASH_TRACE", "1") == "1":
            self.capture(R, longs, st, hb, tag)
        self._t("fast", t0)
        return out

    def _adapt_pool(self):
        """LFU swaps for the MTP pool from the routing since the last call (rule of TPModel._adapt, one layer)."""
        sel, self._msel = self._msel, []
        if self.mswaps <= 0 or self.pool is None or not sel:
            return
        t0 = time.time()
        pool, sc = self.pool, self.mscore
        sc *= self.mdecay
        for idx in sel:
            sc[idx] += 1.0
        allx = np.concatenate(sel)
        cand = []
        for c in range(ND):
            mine = allx[allx % ND == c]
            if (pool.slot_of[c, mine] >= 0).all():
                continue
            cands = np.where((np.arange(E) % ND == c) & (pool.slot_of[c] < 0), sc, -1.0)
            b = int(np.argmax(cands))
            ws = int(np.argmin(sc[pool.expert_at[c]]))
            gain = sc[b] - 1.1 * sc[pool.expert_at[c, ws]] - 0.05
            if gain > 0:
                cand.append((gain, c, b, ws))
        for gain, c, b, ws in sorted(cand, reverse=True)[: self.mswaps]:
            pool.promote(c, ws, b)
            self.nswaps += 1
        self._t("pool_swap", t0)

    def capture(self, R, longs, st, hb, tag=""):
        """Capture the trace set of one (rows, long/short) variant without running it (also used at init)."""
        mc = self.mc
        key = (R, tuple(longs[:R]), tag)
        if key in self.traces:
            return
        segs = ["ABQ"] if (MTP_CARD and self.pool is not None) else (["A1", "A2", "B"] if any(longs[:R]) else ["A", "B"])
        if True:
            tids, touts, oc = [], [], {}
            for part in segs:
                tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
                self._run_fast(part, R, longs, st, hb, oc)
                ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
                tids.append(tid); touts.append(dict(oc))

            def l1(t):
                if isinstance(t, (list, tuple)):
                    return any(l1(x) for x in t)
                try:
                    return t.memory_config().buffer_type == ttnn.BufferType.L1
                except Exception:
                    return False
            touts = [{k: v for k, v in d.items() if not l1(v)} for d in touts]
            self.traces[key] = (tids, touts)

    # ---------------- prefill: the MTP layer KV / index cache over the prompt rows ----------------
    def prefill_rows(self, h, s, start, valid, C, cos, sin):
        """Called by the main prefill per chunk with the pre-final streams h [1, 4, C, H]. MTP row t gets (h_t, x[t+1]);
        only the attention caches matter for the prompt rows, so the layer stops after its attention. The last prompt
        row gets a placeholder token here and is redone by fast(1) with the first generated token."""
        from flash_long import gr_rows
        mc, c = self.mc, ckc()
        ids = self.next_ids
        nxt = [ids[t + 1] if t + 1 < len(ids) else 0 for t in range(start, start + valid)]
        ee = torch.zeros(C, H, dtype=torch.bfloat16)
        ee[:valid] = self.m.embed[torch.tensor(nxt)].to(torch.bfloat16)
        e = mc.rep(ee.view(1, 1, C, H))
        e = ttnn.matmul(ttnn.multiply(ttnn.rms_norm(e, epsilon=self.eps), self.d_ne), self.d_fce, compute_kernel_config=c)
        hs = [ttnn.slice(h, [0, j, 0, 0], [1, j + 1, C, H]) for j in range(HC)]
        ms = None
        for hj in hs:
            t = ttnn.mean(ttnn.multiply(hj, hj), dim=-1, keepdim=True)
            ms = t if ms is None else ttnn.add(ms, t)
        r = ttnn.rsqrt(ttnn.add(ttnn.multiply(ms, 1.0 / HC), self.eps))
        xs = [ttnn.add(ttnn.matmul(ttnn.multiply(ttnn.multiply(hj, r), ttnn.slice(self.d_nh, [0, j, 0, 0], [1, j + 1, 1, H])),
                                   self.d_fch, compute_kernel_config=c), e) for j, hj in enumerate(hs)]
        x = ttnn.concat(xs, dim=1)
        xg, _ = gr_rows(self.lay["gra"], x)
        self.lay["mix"]._tp_key = None                       # per-call index caches (as the main QSA layers)
        self.lay["mix"].prefill(xg, s, start, valid, cos, sin)
        self.hlast = ttnn.slice(h, [0, 0, valid - 1, 0], [1, HC, valid, H])           # row of the last prompt token so far
