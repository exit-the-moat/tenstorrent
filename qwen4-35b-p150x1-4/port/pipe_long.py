# flash1: 2-card pipeline for long contexts and several sessions (QSA KV reserved up front, pools sized from the
# rest). One process per card. Modes:
#   MODE=mem    build both stages for FLASH_SESSIONS x FLASH_CTX with FLASH_KV, report the card DRAM split
#   MODE=niah   20-needle haystack per session (niah.py), both sessions prefilled, answers decoded interleaved
#   MODE=gen    PROMPTS file, both sessions in turn
import os, sys, time, json
import multiprocessing as mp
import numpy as np

SPLIT = int(os.environ.get("SPLIT", "30"))
SESS = int(os.environ.get("FLASH_SESSIONS", "2"))
CTX = int(os.environ.get("FLASH_CTX", "262144"))
KVF = os.environ.get("FLASH_KV", "fp8")
CHUNK = int(os.environ.get("FLASH_CHUNK", "2048"))


def kv_state_gb(st):
    """Bytes reserved for KV + index keys + GDN state on this stage (from the allocated tensors)."""
    import ttnn
    vol = lambda t: int(np.prod(tuple(t.shape)))
    tot = 0
    for L, lay in st.layers.items():
        if lay["type"] == "linear_attention":
            for rec, conv in lay["states"]:
                tot += vol(rec) * (4 if rec.dtype == ttnn.float32 else 2) + vol(conv) * 2
        else:
            m = lay["mix"]
            tot += vol(m.kv) * (1 if KVF == "fp8" else 2) + vol(m.kc) * 2
            tot += sum(vol(w) * 2 for w in m.win + m.kcw + m.ring)
    return tot / 1e9


def worker(role, card, conn):
    os.environ["TT_VISIBLE_DEVICES"] = str(card)
    sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
    import torch, ttnn
    import flash_stage as fs
    from flash_long import LongRunner
    if role == "B":
        torch.set_num_threads(4)
    counts = np.load("/out/ref_c1/counts.npy")
    l0, l1 = (0, SPLIT) if role == "A" else (SPLIT, 48)
    order = {L: [int(e) for e in np.argsort(-counts[L], kind="stable")] for L in range(48)}
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=0)
    log = lambda m: print(f"[{role}] {m}", flush=True)
    if role == "A" and os.environ.get("PRETOUCH", "1") == "1":
        t = time.time(); nb = 0
        for L in range(l0, l1):
            for k in ("gu4", "dn4"):
                with open(f"/out/conv/L{L:02d}.{k}.bin", "rb", buffering=0) as f:
                    while True:
                        b = f.read(64 << 20)
                        if not b:
                            break
                        nb += len(b)
        log(f"pre-touched {nb/1e9:.1f} GB of experts in {time.time()-t:.0f}s")
    st = fs.Stage(dev, l0, l1, placement=order, log=log, counts_warm=counts,
                  qsa=dict(sessions=SESS, max_ctx=CTX, kv_fmt=KVF, chunk=CHUNK), auto_slots=True)
    run = LongRunner(st, log=log)
    kvs = kv_state_gb(st)
    slots = st.pools[l0].S if st.pools else 0
    info = dict(layers=f"{l0}-{l1}", dram_total_gb=round(st.total_gb, 3), dense_plus_kv_gb=round(st.dense_gb, 3),
                kv_state_gb=round(kvs, 3), dense_gb=round(st.dense_gb - kvs, 3),
                experts_gb=round(st.total_gb - st.dense_gb, 3), slots_per_layer=slots, resident_pct=round(100 * slots / 512, 1),
                load_s=round(st.load_s, 1))
    conn.send(info)
    while True:
        cmd, *a = conn.recv()
        t = time.time()
        if cmd == "prefill":
            s, start, rows, valid = a
            if role == "B":
                rows = torch.from_numpy(rows).view(torch.bfloat16)
            out = run.prefill(s, start, rows, valid)
            conn.send((out.view(torch.int16).numpy() if out.dtype == torch.bfloat16 else out.numpy(), time.time() - t))
        elif cmd == "decode":
            s, x = a
            if role == "B":
                x = torch.from_numpy(x).view(torch.bfloat16)
            out = run.decode(s, x)
            conn.send((out.view(torch.int16).numpy() if out.dtype == torch.bfloat16 else out.numpy(), time.time() - t))
        elif cmd == "reset":
            run.reset(a[0]); conn.send(True)
        elif cmd == "stats":
            rss = [l for l in open("/proc/self/status") if l.startswith(("VmRSS", "RssAnon", "RssFile"))]
            conn.send(dict(hits=st.hits.tolist(), tm={k: round(v, 2) for k, v in run.tm.items()}, swaps=run.pp.stats,
                           mem=" ".join(x.split(":")[0] + "=" + x.split()[1] for x in rss)))
        elif cmd == "quit":
            break
    ttnn.close_device(dev)
    conn.send("closed")


class Pipe:
    def __init__(self):
        mp.set_start_method("spawn", force=True)
        self.pa, ca = mp.Pipe(); self.pb, cb = mp.Pipe()
        self.A = mp.Process(target=worker, args=("A", 0, ca)); self.B = mp.Process(target=worker, args=("B", 1, cb))
        self.A.start(); self.B.start()
        self.ia, self.ib = self.pa.recv(), self.pb.recv()

    def reset(self, s):
        self.pa.send(("reset", s)); self.pa.recv(); self.pb.send(("reset", s)); self.pb.recv()

    def prefill(self, s, ids):
        """Whole prompt in chunks, card 0 working on chunk i+1 while card 1 works on chunk i. Returns (logits of the
        last prompt token, seconds, per-chunk (card0, card1) seconds)."""
        t0 = time.time(); times = []
        chunks = [ids[st:st + CHUNK] for st in range(0, len(ids), CHUNK)]
        def send_a(i):
            c = chunks[i]
            self.pa.send(("prefill", s, i * CHUNK, c + [0] * (CHUNK - len(c)), len(c)))
        send_a(0)
        lg = None
        for i, c in enumerate(chunks):
            h, ta = self.pa.recv()
            if i + 1 < len(chunks):
                send_a(i + 1)
            self.pb.send(("prefill", s, i * CHUNK, h, len(c))); lg, tb = self.pb.recv()
            times.append((round(ta, 2), round(tb, 2)))
        return lg, time.time() - t0, times

    def decode(self, s, tok):
        self.pa.send(("decode", s, tok)); h, ta = self.pa.recv()
        self.pb.send(("decode", s, h)); lg, tb = self.pb.recv()
        return lg, ta, tb

    def stats(self):
        self.pa.send(("stats",)); a = self.pa.recv(); self.pb.send(("stats",)); b = self.pb.recv()
        return a, b

    def close(self):
        for c in (self.pa, self.pb):
            c.send(("quit",))
        for c in (self.pa, self.pb):
            c.recv()
        self.A.join(); self.B.join()


def main():
    mode = os.environ.get("MODE", "mem")
    p = Pipe()
    rep = dict(mode=mode, sessions=SESS, ctx=CTX, kv=KVF, chunk=CHUNK, split=SPLIT, card0=p.ia, card1=p.ib)
    print(f"[pipe] card0 {p.ia}\n[pipe] card1 {p.ib}", flush=True)
    if mode == "niah":
        import niah
        rep["niah"] = niah.run(p, SESS, CTX)
    elif mode == "gen":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
        runs = []
        for q in json.load(open(os.environ.get("PROMPTS", "/w/prompts_bench.json"))):
            for s in range(SESS):
                p.reset(s)
            ttft = []
            lgs = []
            for s in range(SESS):
                lg, dt, _ = p.prefill(s, q["ids"])
                ttft.append(round(dt, 2)); lgs.append(lg)
            outs = [[int(np.argmax(l))] for l in lgs]
            t0 = time.time(); n = 0
            for _ in range(int(os.environ.get("NGEN", "32"))):
                for s in range(SESS):
                    lg, ta, tb = p.decode(s, outs[s][-1]); outs[s].append(int(np.argmax(lg))); n += 1
            dt = time.time() - t0
            runs.append(dict(prompt=q["prompt"], ttft_s=ttft, decode_tok_s_aggregate=round(n / dt, 2),
                             decode_tok_s_per_session=round(n / dt / SESS, 2), text=[tok.decode(o) for o in outs]))
            print(json.dumps(runs[-1], ensure_ascii=False), flush=True)
        rep["runs"] = runs
    a, b = p.stats()
    rep["stats_a"], rep["stats_b"] = a, b
    print(f"[pipe] stats A {json.dumps(a)[:600]}\n[pipe] stats B {json.dumps(b)[:400]}", flush=True)
    json.dump(rep, open(f"/out/long_{os.environ.get('TAG', mode)}.json", "w"), indent=1, ensure_ascii=False)
    p.close()
    print("PIPE_LONG_DONE", flush=True)


if __name__ == "__main__":
    main()
