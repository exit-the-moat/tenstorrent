# flash1: two sessions decoded in one step on the TP/EP model (M = 2 rows: row r = session r). The per-op fixed cost
# of the Gated Residual, GDN (batched state), shared expert, router, injections and all-reduces is shared by both
# sessions; attention (own KV, own position) and the expert pools run per row.
import os, time
import numpy as np
import torch
import ttnn

import bfp
import mmcfg
from flash_card import E, H, HC, I, K, GatedResidual, ckc
from flash_long import gr_rows, inject_rows
from flash_tp import ND
from flash_cfg import NL

NS = 2
PROF_READ = os.environ.get("PROF_READ", "0") == "1"


class TPDecoder2:
    def __init__(self, model):
        from flash_qsa import QSAStep
        self.m = mdl = model
        assert mdl.sessions == NS
        mc = self.mc = mdl.mc
        rep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=mc.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.hrep = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, mesh_mapper=ttnn.ReplicateTensorToMesh(mc.mesh))
        self.st = [QSAStep(mc.mesh, NS, (mdl.cos_all, mdl.sin_all), rep=rep) for _ in range(NS)]
        z = torch.zeros(1, HC, NS, H, dtype=torch.bfloat16)
        self.h_in, self.ple_buf = rep(z, ttnn.bfloat16, ttnn.TILE_LAYOUT), rep(z, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.ple_emb = rep(torch.zeros(1, 1, NS, H, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.zrows = [torch.zeros(1, 1, NS, H, dtype=torch.bfloat16)] * ND
        self.ry = [mc.dev_parts(self.zrows, ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(NL)]
        self.ry_zero = [True] * NL
        # packed routing for both rows: rows 2r / 2r+1 = slots / weights of session r
        self.rt = [mc.dev_parts([torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)] * ND, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                   if mdl.pools[L] is not None else None for L in range(NL)]
        # batched GDN states [2, ...] per layer (filled from the per-session states once both prefills are done)
        for lay in mdl.layers:
            if lay["type"] == "linear_attention":
                rec, conv = lay["states"][0]
                lay["bstate"] = (ttnn.zeros([NS] + list(rec.shape)[1:], dtype=rec.dtype, layout=ttnn.TILE_LAYOUT, device=mc.mesh),
                                 ttnn.zeros([NS] + list(conv.shape)[1:], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mc.mesh))
        self.traces = {}
        self.tm = {}

    def release(self):
        """Free the traces and their outputs (some decode outputs sit in L1 and clash with the prefill kernels' CBs)."""
        import gc
        for tids, outs, segs in self.traces.values():
            for t in tids:
                ttnn.release_trace(self.mc.mesh, t)
        self.traces = {}
        gc.collect()

    def gather_states(self):
        """Per-session GDN states -> the batched buffers (after the prefills)."""
        for lay in self.m.layers:
            if lay["type"] == "linear_attention":
                for i in range(2):
                    ttnn.copy(ttnn.concat([lay["states"][s][i] for s in range(NS)], dim=0), lay["bstate"][i])

    def _use_batched(self):
        for lay in self.m.layers:
            if lay["type"] == "linear_attention":
                g = lay["mix"]
                g.recurrent_state, g.fused_conv_state = lay["bstate"]
                g.split_conv_state, g.use_inplace_state = None, True

    def _plan(self, longs):
        segs, cur = [], []

        def end(tag):
            nonlocal cur
            segs.append(dict(ops=cur, end=tag)); cur = []

        def A(L):
            if self.m.layers[L]["type"] != "linear_attention" and any(longs):
                cur.append(("A1", L)); end(("blocks", L)); cur.append(("A2", L))
            else:
                cur.append(("A", L))
            end(("xm", L))
        A(0)
        for L in range(NL):
            cur.append(("B", L))
            if L == 0:
                cur.append(("PLE", None)); end("h_ple")
            if L + 1 < NL:
                A(L + 1)
        cur.append(("OUT", None)); end("out")
        return segs

    def _row(self, t, r):
        return ttnn.slice(t, [0, 0, r, 0], [1, 1, r + 1, t.shape[-1]])

    def _post(self, lay, o):
        mc, c = self.mc, ckc()
        h = inject_rows(o["h"], o["injb"], mc.allreduce(ttnn.to_memory_config(o["mo"], ttnn.DRAM_MEMORY_CONFIG)))
        xm, injm = gr_rows(lay["grm"], h)
        lg = ttnn.matmul(xm, lay["router"], compute_kernel_config=c, dtype=ttnn.float32)
        o.update(h=h, xm=xm, injm=injm, sh=lay["shared"](xm),
                 xr=ttnn.to_layout(ttnn.concat([ttnn.typecast(xm, ttnn.float32), lg], dim=-1), ttnn.ROW_MAJOR_LAYOUT))

    def _run(self, ops, longs, o):
        mdl, mc, c = self.m, self.mc, ckc()
        for kind, L in ops:
            lay = mdl.layers[L] if L is not None else None
            if kind in ("A", "A1"):
                h = self.h_in if L == 0 else (self.ple_buf if L == 1 else o["h"])
                x, injb = gr_rows(lay["gra"], h)
                o.update(h=h, injb=injb, x=x)
                if lay["type"] == "linear_attention":
                    o["mo"] = ttnn.reshape(lay["mix"].forward(ttnn.reshape(x, (NS, 1, H)), mode="recurrent"), (1, 1, NS, H))
                else:
                    qs, gs, tbs = [], [], []
                    for r in range(NS):
                        q, gate, tb = lay["mix"].decode_part1(self._row(x, r), r, self.st[r], kind == "A1" and longs[r])
                        qs.append(q); gs.append(gate); tbs.append(tb)
                    o.update(q=qs, gate=gs, tb=tbs)
                    if kind == "A":
                        o["mo"] = ttnn.concat([lay["mix"].decode_part2(qs[r], gs[r], r, self.st[r].idx) for r in range(NS)], dim=2)
                if kind == "A":
                    self._post(lay, o)
            elif kind == "A2":
                o["mo"] = ttnn.concat([lay["mix"].decode_part2(o["q"][r], o["gate"][r], r, self.st[r].idx) for r in range(NS)], dim=2)
                self._post(lay, o)
            elif kind == "B":
                part = ttnn.add(o["sh"], self.ry[L])
                pool = mdl.pools[L]
                if pool is not None:
                    outs = []
                    for r in range(NS):
                        sl = ttnn.to_layout(ttnn.typecast(ttnn.slice(self.rt[L], [0, 0, 2 * r, 0], [1, 1, 2 * r + 1, K]), ttnn.uint16),
                                            ttnn.ROW_MAJOR_LAYOUT)
                        w = ttnn.reshape(ttnn.slice(self.rt[L], [0, 0, 2 * r + 1, 0], [1, 1, 2 * r + 2, K]), (1, K, 1, 1))
                        outs.append(pool(self._row(o["xm"], r), sl, w))
                    part = ttnn.add(part, ttnn.concat(outs, dim=2))
                o["h"] = inject_rows(o["h"], o["injm"], mc.allreduce(part))
            elif kind == "PLE":
                o["pk"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_kp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["pv"] = ttnn.to_layout(ttnn.matmul(self.ple_emb, mdl.ple_vp, compute_kernel_config=c), ttnn.ROW_MAJOR_LAYOUT)
                o["hrm"] = ttnn.to_layout(ttnn.permute(o["h"], (0, 2, 1, 3)), ttnn.ROW_MAJOR_LAYOUT)
            else:
                fx, _ = gr_rows(mdl.final, o["h"])
                o["out"] = ttnn.to_layout(ttnn.matmul(fx, mdl.head, compute_kernel_config=c, dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT)

    def _add(self, k, t0):
        self.tm[k] = self.tm.get(k, 0.0) + time.time() - t0

    def step(self, tokens, trace=True):
        """tokens: [token of session 0, token of session 1] -> logits [2, vocab]."""
        mdl, mc, hrep = self.m, self.mc, self.hrep
        ps = list(mdl.pos)
        self._use_batched()
        mdl.tok_sel = {}
        t0 = time.time()
        longs = tuple(self.st[r].prepare(ps[r]) for r in range(NS))
        e = torch.stack([mdl.embed[t] for t in tokens]).view(1, 1, NS, H).expand(1, HC, NS, H).contiguous().to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(hrep(e, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.h_in)
        emb = torch.stack([mdl.ples[r].embed_rows(tokens[r]) for r in range(NS)]).view(1, 1, NS, H).to(torch.bfloat16)
        ttnn.copy_host_to_device_tensor(hrep(emb, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ple_emb)
        self._add("prep", t0)
        segs = self._plan(longs) if longs not in self.traces else None
        key = longs
        traced = key in self.traces
        plan = self.traces[key][2] if traced else segs
        o, result = {}, None
        for j, seg in enumerate(plan):
            t0 = time.time()
            if traced:
                ttnn.execute_trace(mc.mesh, self.traces[key][0][j], cq_id=0, blocking=False)
                so = self.traces[key][1][j]
            else:
                self._run(seg["ops"], longs, o)
                so = dict(o)
            self._add("exec", t0)
            end = seg["end"]
            t0 = time.time()
            if end == "h_ple":
                hy = mc.host0(so["hrm"]).float().reshape(NS, HC * H)
                pk = mc.host0(so["pk"]).float().reshape(NS, -1); pv = mc.host0(so["pv"]).float().reshape(NS, -1)
                rows = [(hy[r].to(torch.bfloat16).float() + mdl.ples[r].finish(pk[r], pv[r], hy[r])).to(torch.bfloat16) for r in range(NS)]
                hn = torch.stack(rows).view(1, NS, HC, H).permute(0, 2, 1, 3).contiguous()
                ttnn.copy_host_to_device_tensor(hrep(hn, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ple_buf)
                self._add("ple", t0)
            elif end == "out":
                parts = [x.float().reshape(NS, -1) for x in mc.hosts(so["out"])]
                result = torch.cat(parts, dim=1)
                self._add("out", t0)
            elif end[0] == "blocks":
                for r in range(NS):
                    if longs[r]:
                        self.st[r].write_indices(ps[r], mc.host0(so["tb"][r]).to(torch.int64).numpy().reshape(-1)[:512])
                self._add("blocks", t0)
            else:
                L = end[1]
                if PROF_READ:
                    ttnn.synchronize_device(mc.mesh); self._add("wait", t0); t0 = time.time()
                xr = mc.host0(so["xr"]).float().reshape(NS, -1).numpy()
                self._add("read", t0)
                t0 = time.time()
                pool = mdl.pools[L]
                rt = [torch.zeros(1, 1, 32, 32) for _ in range(ND)]
                ys, anymiss = np.zeros((NS, H), np.float32), False
                for r in range(NS):
                    idx, w = mdl.experts.route_logits(xr[r, H:H + E])
                    mdl.experts.stats[L, idx] += 1
                    mdl.tok_sel.setdefault(L, []).append(idx)
                    miss = np.ones(K, bool)
                    if pool is not None:
                        for c in range(ND):
                            sl = pool.slot_of[c, idx]
                            on = (idx % ND == c) & (sl >= 0)
                            miss &= ~on
                            rt[c][0, 0, 2 * r, :K] = torch.from_numpy(np.where(on, sl, 0).astype(np.float32))
                            rt[c][0, 0, 2 * r + 1, :K] = torch.from_numpy(np.where(on, w, 0.0).astype(np.float32))
                    mdl.hits[L] += (int((~miss).sum()), int(miss.sum()))
                    if miss.any():
                        gu, dn = mdl.experts.maps[L]
                        ys[r] = bfp.experts([gu[e] for e in idx[miss]], 4, [dn[e] for e in idx[miss]], 4, w[miss], H, I,
                                            np.ascontiguousarray(xr[r, :H]))
                        anymiss = True
                if pool is not None:
                    ttnn.copy_host_to_device_tensor(mc.host_parts([t.to(torch.bfloat16) for t in rt], ttnn.bfloat16, ttnn.TILE_LAYOUT), self.rt[L])
                self._add("setr", t0)
                t0 = time.time()
                if anymiss:
                    ttnn.copy_host_to_device_tensor(mc.host_parts([torch.from_numpy(ys).view(1, 1, NS, H).to(torch.bfloat16), self.zrows[1]],
                                                                  ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
                    self.ry_zero[L] = False
                elif not self.ry_zero[L]:
                    ttnn.copy_host_to_device_tensor(mc.host_parts(self.zrows, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.ry[L])
                    self.ry_zero[L] = True
                self._add("cpu", t0)
        for r in range(NS):
            mdl.pos[r] = ps[r] + 1
        for lay in mdl.layers:
            if lay["type"] != "linear_attention":
                for r in range(NS):
                    lay["mix"].pos[r] = ps[r] + 1
        if mdl.swaps_per_token > 0:
            t0 = time.time()
            sel = mdl.tok_sel
            mdl.tok_sel = {L: np.concatenate(v) for L, v in sel.items()}
            mdl._adapt(); self._add("swap", t0)
        if trace and not traced and os.environ.get("FLASH_TRACE", "1") == "1":
            self._capture(longs, segs)
        return result

    def _capture(self, longs, segs):
        from flash_qsa import bump_views
        bump_views(self.st)
        mc = self.mc
        tids, outs, o = [], [], {}
        for seg in segs:
            tid = ttnn.begin_trace_capture(mc.mesh, cq_id=0)
            self._run(seg["ops"], longs, o)
            ttnn.end_trace_capture(mc.mesh, tid, cq_id=0)
            tids.append(tid); outs.append(dict(o))
        if os.environ.get("D2_DROP_L1", "1") == "1":
            # drop the L1 intermediates the host never reads: kept alive they block the prefill kernels' static CBs
            # (TT_THROW clash on core 0-0). No device allocation happens between the segment replays of a step.
            def l1(t):
                if isinstance(t, (list, tuple)):
                    return any(l1(x) for x in t)
                try:
                    return t.memory_config().buffer_type == ttnn.BufferType.L1
                except Exception:
                    return False
            outs = [{k: v for k, v in d.items() if not l1(v)} for d in outs]
            o.clear()
        self.traces[longs] = (tids, outs, segs)
