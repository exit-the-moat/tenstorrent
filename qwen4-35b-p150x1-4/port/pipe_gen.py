# flash1: Qwen3.8-Flash-Next on 2 x p150a as a 2-stage pipeline, one process per card.
# Stage A (card 0, x16): embedding, PLE, layers 0..SPLIT-1, expert pools with the SLOTS_A most used experts per layer,
# CPU lane for the rest. Stage B (card 1, x4): layers SPLIT..47 with every expert resident, final mixer, LM head.
# The hyper state (20 KB) crosses through the host once per token.
# MODE=golden: teacher-forced check vs the CPU BF16 reference; MODE=gen: greedy generation of /w/prompts.json.
import os, sys, time, json
import multiprocessing as mp
import numpy as np

SPLIT = int(os.environ.get("SPLIT", "30"))
SLOTS_A = int(os.environ.get("SLOTS_A", "320"))
SLOTS_B = int(os.environ.get("SLOTS_B", "512"))
TRACE = os.environ.get("FLASH_TRACE", "1")


def worker(role, card, conn):
    os.environ["TT_VISIBLE_DEVICES"] = str(card)
    os.environ["FLASH_TRACE"] = TRACE
    sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
    import torch, ttnn
    import flash_stage as fs
    if role == "B":
        torch.set_num_threads(2)
    counts = np.load("/out/ref_c1/counts.npy")
    l0, l1, slots = (0, SPLIT, SLOTS_A) if role == "A" else (SPLIT, 48, SLOTS_B)
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("TRACE_MB", "256")) << 20)
    log = lambda m: print(f"[{role}] {m}", flush=True)
    if role == "A" and os.environ.get("PRETOUCH", "1") == "1":
        t = time.time(); nb = 0
        for L in range(l0, l1):                       # RAM tier = page cache of the store: read it in once
            for k in ("gu4", "dn4"):
                with open(f"/out/conv/L{L:02d}.{k}.bin", "rb", buffering=0) as f:
                    while True:
                        b = f.read(64 << 20)
                        if not b:
                            break
                        nb += len(b)
        log(f"pre-touched {nb/1e9:.1f} GB of experts into the page cache in {time.time()-t:.0f}s")
    st = fs.Stage(dev, l0, l1, placement=fs.static_placement(counts, l0, l1, slots) if slots else None, log=log,
                  counts_warm=counts)
    conn.send(dict(ready=True, dense_gb=st.dense_gb, total_gb=st.total_gb, resident=st.pool_experts, load_s=st.load_s))
    while True:
        cmd, arg = conn.recv()
        if cmd == "step":
            t = time.time()
            if role == "A":
                out, _, tm = st.step_seg(token=arg)
                conn.send((out.view(torch.int16).numpy(), tm, time.time() - t))
            else:
                h = torch.from_numpy(arg).view(torch.bfloat16)
                out, _, tm = st.step_seg(h_host=h)
                conn.send((out.numpy(), tm, time.time() - t))
        elif cmd == "reset":
            st.reset(); conn.send(True)
        elif cmd == "mem":
            rss = [l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]
            conn.send(dict(rss_gb=int(rss) / 1e6, dram_gb=fs.dram_used_gb(dev)))
        elif cmd == "stats":
            conn.send(dict(hits=st.hits.tolist(), expert_counts=st.experts.stats.tolist(), swaps=st.swaps,
                           upload_n=st.upl.n, upload_s=st.upl.s))
        elif cmd == "quit":
            break
    ttnn.close_device(dev)
    conn.send("closed")


def main():
    import torch
    mp.set_start_method("spawn")
    pa, ca = mp.Pipe(); pb, cb = mp.Pipe()
    A = mp.Process(target=worker, args=("A", 0, ca)); B = mp.Process(target=worker, args=("B", 1, cb))
    A.start(); B.start()
    ia, ib = pa.recv(), pb.recv()
    print(f"[pipe] ready A {ia} B {ib}", flush=True)

    def step(tok):
        pa.send(("step", tok)); h, tma, dta = pa.recv()
        pb.send(("step", h)); lg, tmb, dtb = pb.recv()
        return lg, tma, tmb, dta, dtb

    mode = os.environ.get("MODE", "gen")
    report = dict(split=SPLIT, slots_a=SLOTS_A, slots_b=SLOTS_B, card_a=ia, card_b=ib, runs=[])
    if mode == "golden":
        g = torch.load("/out/ref_c1/golden.pt")[0]
        ids = g["ids"].tolist()
        kl = top1 = 0.0
        for t, tok in enumerate(ids):
            lg, *_ = step(tok)
            lr = torch.log_softmax(g["logits"][t].float(), -1); lq = torch.log_softmax(torch.from_numpy(lg)[: lr.shape[0]].float(), -1)
            kl += (lr.exp() * (lr - lq)).sum().item(); top1 += int(lq.argmax() == lr.argmax())
        report["golden"] = dict(tokens=len(ids), kl_vs_ref=kl / len(ids), top1_vs_ref=top1 / len(ids))
        print(f"[pipe] golden {report['golden']}", flush=True)
    else:
        from tokenizers import Tokenizer
        tokz = Tokenizer.from_file("/models/qwen38-flash-next/tokenizer.json")
        NGEN = int(os.environ.get("NGEN", "128"))
        for p in json.load(open(os.environ.get("PROMPTS", "/w/prompts.json"))):
            pa.send(("reset", None)); pa.recv(); pb.send(("reset", None)); pb.recv()
            t0 = time.time()
            for tok in p["ids"]:
                lg, *_ = step(tok)
            ttft = time.time() - t0
            out = [int(np.argmax(lg))]
            per, ta, tb, cpu, ncpu, rda, rdb = [], [], [], [], [], [], []
            tms_a, tms_b = [], []
            t1 = time.time()
            while len(out) < NGEN and out[-1] not in (248044, 248046):
                ts = time.time()
                lg, tma, tmb, dta, dtb = step(out[-1])
                per.append(time.time() - ts); ta.append(dta); tb.append(dtb); cpu.append(tma["cpu_exp"]); ncpu.append(tma["ncpu"])
                rda.append(tma["read"]); rdb.append(tmb["read"]); tms_a.append(tma); tms_b.append(tmb)
                out.append(int(np.argmax(lg)))
            dec = time.time() - t1
            med = lambda v: round(1e3 * float(np.median(v)), 1) if v else None
            r = dict(prompt=p["prompt"], prompt_tokens=len(p["ids"]), ttft_s=round(ttft, 2),
                     prefill_tok_s=round(len(p["ids"]) / ttft, 2), gen_tokens=len(out),
                     decode_tok_s=round((len(out) - 1) / dec, 2) if dec > 0 else None,
                     step_ms_median=med(per), step_ms_mean=round(1e3 * float(np.mean(per)), 1) if per else None,
                     step_ms_p90=round(1e3 * float(np.percentile(per, 90)), 1) if per else None, stage_a_ms_median=med(ta), stage_b_ms_median=med(tb),
                     cpu_lane_ms_median=med(cpu), cpu_experts_per_token_mean=round(float(np.mean(ncpu)), 2) if ncpu else None,
                     host_a_ms={k: med([t.get(k, 0.0) for t in tms_a]) for k in ("exec", "read", "route", "setr", "cpu_exp", "ple", "swap")},
                     host_b_ms={k: med([t.get(k, 0.0) for t in tms_b]) for k in ("exec", "read")},
                     text=tokz.decode(out, skip_special_tokens=False))
            report["runs"].append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    pa.send(("mem", None)); report["mem_a"] = pa.recv(); pb.send(("mem", None)); report["mem_b"] = pb.recv()
    print(f"[pipe] mem A {report['mem_a']} B {report['mem_b']}", flush=True)
    pa.send(("stats", None)); sa = pa.recv(); pb.send(("stats", None)); sb = pb.recv()
    hits = np.array(sa["hits"]) + np.array(sb["hits"])
    report["hit_rate_card"] = float(hits[:, 0].sum() / max(1, hits.sum()))
    report["hit_rate_card_a"] = float(np.array(sa["hits"])[:, 0].sum() / max(1, np.array(sa["hits"]).sum()))
    report["hits_per_layer"] = hits.tolist()
    report["swaps_a"] = sa["swaps"]
    np.save(f"/out/pipe_counts_{os.environ.get('TAG', mode)}.npy", np.array(sa["expert_counts"]) + np.array(sb["expert_counts"]))
    json.dump(report, open(f"/out/pipe_{os.environ.get('TAG', mode)}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[pipe] card hit rate {report['hit_rate_card']:.4f} (stage A {report['hit_rate_card_a']:.4f})", flush=True)
    for c in (pa, pb):
        c.send(("quit", None))
    for c in (pa, pb):
        c.recv()
    A.join(); B.join()
    print("PIPE_DONE", flush=True)


if __name__ == "__main__":
    main()
