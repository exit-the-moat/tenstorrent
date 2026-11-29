#!/usr/bin/env python3
"""Episode 5 (27 Nov 2026): same-prompt head-to-head client for the Qwen 3.8 27B servers (DFlash2 df_server or plain vLLM).

Prompt set = the Inkling comparison prompts (code0/1/2 of the c640 set + sky),
which are also the Inkling spec_run.py / ms_run2 prompts (../inkling2-mini-p150x1-4). Greedy, thinking off.

  single: one request at a time; warm-up, then code0/1/2 to 640 tokens and sky to 64, --runs each.
          TTFT = first streamed content piece - send; decode tok/s = (completion_tokens - 1) / (last piece - first piece).
  multi:  --streams N requests sent together (code0, code1, code2, code0, ... to --ntok tokens), --runs rounds.
          AGGREGATE = all completion tokens / (last piece of any request - send); per-stream decode as above.
usage: h2h_client.py single|multi --url URL --out f.json [--runs 3] [--streams 8] [--ntok 512] [--hdr file]
Standard library only. --hdr: a file with one 'Name: value' header line (read here, never printed).
"""
import argparse, json, statistics as st, threading, time, urllib.request

PROMPTS = {
    "code0": "Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests using pytest.",
    "code1": "Implement a thread-safe LRU cache class in Python with get and put methods and O(1) operations. Explain briefly.",
    "code2": "Write a C function that reverses a singly linked list in place, plus a small main() that tests it.",
    "sky": "Explain in one sentence why the sky is usually blue.",
}
HDR = {}


def one(url, prompt, mt):
    body = {"model": "qwen38", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    rq = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json", **HDR})
    t0 = time.time(); first = last = None; n = None; txt = []; pcs = []
    with urllib.request.urlopen(rq, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            p = line[6:].strip()
            if p == b"[DONE]":
                break
            d = json.loads(p)
            if d.get("usage") and d["usage"].get("completion_tokens"):
                n = int(d["usage"]["completion_tokens"])
            if d.get("choices"):
                dl = d["choices"][0].get("delta", {})
                s = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if s:
                    now = time.time()
                    first = first if first is not None else now
                    last = now
                    txt.append(s)
                    pcs.append((now, len(s)))
    return dict(t0=t0, ttft=round(first - t0, 4) if first else None, n=n, t_first=first, t_last=last,
                tps=round((n - 1) / (last - first), 2) if n and n > 1 and last > first else None, text="".join(txt), pcs=pcs)


def single(a):
    one(a.url, PROMPTS["sky"], 32)
    res = {}
    for name, p in PROMPTS.items():
        mt = 64 if name == "sky" else a.ncode
        res[name] = [one(a.url, p, mt) for _ in range(a.runs)]
        for r in res[name]:
            r.pop("pcs", None)
        rs = res[name]
        print(f"H2H {name}: tok/s {[r['tps'] for r in rs]} median {st.median([r['tps'] for r in rs])}; TTFT "
              f"{[r['ttft'] for r in rs]} median {st.median([r['ttft'] for r in rs])} s; tokens {rs[0]['n']}; "
              f"runs identical {len({r['text'] for r in rs}) == 1}", flush=True)
    meds = [st.median([r["tps"] for r in res[n]]) for n in ("code0", "code1", "code2")]
    tts = [st.median([r["ttft"] for r in res[n]]) for n in ("code0", "code1", "code2")]
    print(f"H2H_SUMMARY single: code per-prompt medians {meds} -> median {st.median(meds)} tok/s; TTFT median "
          f"{st.median(tts)} s", flush=True)
    return res


def multi(a):
    names = [("code0", "code1", "code2")[i % 3] for i in range(a.streams)]
    one(a.url, PROMPTS["sky"], 32)
    rounds = []
    for rd in range(a.runs):
        out = [None] * a.streams
        def w(i):
            try:
                out[i] = one(a.url, PROMPTS[names[i]], a.ntok)
            except Exception as e:  # report, do not hide
                print(f"H2H_SUMMARY multi ERROR stream {i}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        ts = [threading.Thread(target=w, args=(i,)) for i in range(a.streams)]
        t0 = time.time()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if any(r is None for r in out):
            print(f"H2H_SUMMARY multi {a.streams}: round {rd} FAILED ({sum(r is None for r in out)} streams errored)", flush=True)
            out = [r for r in out if r is not None]
            if not out:
                continue
        tot = sum(r["n"] or 0 for r in out)
        span = max(r["t_last"] or 0 for r in out) - t0
        # decoding window when all streams are live: from the last first-token to the first finish
        lo = max(r["t_first"] or 0 for r in out); hi = min(r["t_last"] or 1e18 for r in out)
        # STEADY (Inkling ms_run2 / Qwen steady.py definition): tokens emitted while all streams decode / that window;
        # tokens per stream in the window estimated from the streamed characters in it (pieces carry several tokens)
        win = 0.0
        for r in out:
            tc = sum(c for _, c in r["pcs"]) or 1
            win += (r["n"] or 0) * sum(c for t, c in r["pcs"] if lo < t <= hi) / tc
        steady = win / (hi - lo) if hi > lo else None
        for r in out:
            r.pop("pcs", None)
        rounds.append(dict(streams=out, total_tokens=tot, aggregate=round(tot / span, 1), steady=round(steady, 1) if steady else None,
                           per_stream=[r["tps"] for r in out], ttft=[r["ttft"] for r in out], all_live_s=round(hi - lo, 3)))
        print(f"H2H multi round {rd}: {a.streams} streams, {tot} tokens, AGGREGATE {tot / span:.1f} tok/s incl. prompts, STEADY {steady or 0:.1f}, "
              f"per stream {st.mean([r['tps'] for r in out if r['tps']] or [0]):.1f} mean ({sum(1 for r in out if not r['tps'])} streams without a rate, tokens {[r['n'] for r in out]}), TTFT max {max(r['ttft'] or 0 for r in out):.2f} s", flush=True)
    print(f"H2H_SUMMARY multi {a.streams}: AGGREGATE median {st.median(r['aggregate'] for r in rounds)} tok/s, per-stream "
          f"mean {st.median(st.mean([x for x in r['per_stream'] if x] or [0]) for r in rounds):.1f}, STEADY median {st.median(r['steady'] or 0 for r in rounds)}", flush=True)
    return rounds


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["single", "multi"])
ap.add_argument("--url", default="http://127.0.0.1:8087")
ap.add_argument("--out", required=True)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--ncode", type=int, default=640)
ap.add_argument("--streams", type=int, default=8)
ap.add_argument("--ntok", type=int, default=512)
ap.add_argument("--hdr", default="")
a = ap.parse_args()
if a.hdr:
    k, v = open(a.hdr).read().strip().split(":", 1)
    HDR[k.strip()] = v.strip()
r = single(a) if a.mode == "single" else multi(a)
json.dump(r, open(a.out, "w"), indent=1)
