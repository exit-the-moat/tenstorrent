import os
# flash1: 20-needle needle-in-a-haystack test (our own harness; written to be public-repo ready).
#
# Haystack: synthetic English filler from a seeded sentence generator (no third-party text), so the prompt is
# reproducible from (seed, target length) alone. Needles: 20 facts "The access code for <city> is <6 digits>." with
# 20 distinct cities and seeded random codes, inserted at depths (i + 0.5) / 20 of the haystack (2.5 % ... 97.5 %),
# at sentence boundaries. One question per prompt asks for all 20 codes; an answer counts when the code printed next
# to the city is exactly right. Chat format: Qwen3.8 non-thinking template (empty <think></think>).
# Each session gets its own haystack (seed + session) and both run at the same time (prefill one after the other,
# answers decoded interleaved token by token).
import json, os, random, re, time

CITIES = ["Lisbon", "Oslo", "Nairobi", "Lima", "Hanoi", "Tbilisi", "Quito", "Riga", "Dakar", "Perth",
          "Montreal", "Krakow", "Seville", "Osaka", "Bergen", "Cusco", "Tunis", "Graz", "Leeds", "Hobart"]
SUBJ = ["The engineer", "A farmer", "The old librarian", "Our neighbour", "The pilot", "A young student", "The baker",
        "The committee", "A traveller", "The museum guide", "The night watchman", "A carpenter", "The orchestra"]
VERB = ["described", "repaired", "painted", "measured", "visited", "recorded", "collected", "studied", "cleaned",
        "explained", "photographed", "counted", "rebuilt", "catalogued"]
OBJ = ["the wooden bridge", "a quiet harbour", "the northern road", "an empty warehouse", "the river bank",
       "a row of lanterns", "the stone tower", "an old map", "the market square", "a broken clock", "the garden wall",
       "a pile of letters", "the mountain path", "a set of keys"]
TAIL = ["before the rain started", "on a cold morning", "while the town was asleep", "with great patience",
        "for the second time that year", "after a long discussion", "without saying a word", "near the end of summer",
        "as the bells were ringing", "under a grey sky", "in the early afternoon", "with a borrowed ladder"]
EXTRA = ["Nobody remembered why.", "It took most of the day.", "The work was slow but careful.",
         "Several people came to watch.", "Later it was written down in a notebook.", "The weather stayed mild.",
         "Afterwards everyone went home.", "It was not the first time."]

TEMPLATE_USER = ("Below is a long document. Somewhere in it are access codes for 20 cities.\n\n<document>\n{doc}\n</document>\n\n"
                 "List the access code for each of these cities, one per line, in the form 'City: code': {cities}.")


def filler_sentence(r):
    s = f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)} {r.choice(TAIL)}."
    if r.random() < 0.35:
        s += " " + r.choice(EXTRA)
    return s


def build(tok, target_tokens, seed):
    """Returns (prompt ids, needles [(city, code, depth)], text)."""
    r = random.Random(seed)
    codes = {c: f"{r.randrange(10 ** 5, 10 ** 6)}" for c in CITIES}
    head = "<|im_start|>user\n"
    tail_q = TEMPLATE_USER.split("{doc}")[1].format(cities=", ".join(CITIES))
    fixed = len(tok.encode(head + TEMPLATE_USER.split("{doc}")[0] + tail_q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids)
    budget = target_tokens - fixed - 20 * 16
    sents = []
    ntok = 0
    while ntok < budget:                                 # ~13 tokens per sentence; count in batches
        batch = [filler_sentence(r) for _ in range(200)]
        ntok += len(tok.encode(" ".join(batch)).ids)
        sents.extend(batch)
    while ntok > budget and sents:
        ntok -= len(tok.encode(sents.pop()).ids)
    needles = []
    order = CITIES[:]
    r.shuffle(order)
    for i, city in enumerate(order):
        depth = (i + 0.5) / 20
        pos = int(depth * len(sents))
        needles.append((city, codes[city], depth, pos))
    for city, code, depth, pos in sorted(needles, key=lambda x: -x[3]):
        sents.insert(pos, f"The access code for {city} is {code}.")
    doc = " ".join(sents)
    text = head + TEMPLATE_USER.format(doc=doc, cities=", ".join(CITIES)) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tok.encode(text).ids
    return ids, [(c, k, d) for c, k, d, _ in needles], text


def score(answer, needles):
    got = {}
    for city, code, depth in needles:
        m = re.search(re.escape(city) + r"\W{0,6}(\d{6})", answer)
        got[city] = dict(code=code, depth=round(depth, 3), answer=m.group(1) if m else None, ok=bool(m and m.group(1) == code))
    return sum(v["ok"] for v in got.values()), got


def run(pipe, sessions, ctx):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.environ.get("FLASH_MODEL", "/models/qwen38-flash-next"), "tokenizer.json"))
    target = int(os.environ.get("NIAH_TOKENS", str(ctx - 512)))
    seed = int(os.environ.get("NIAH_SEED", "1234"))
    ngen = int(os.environ.get("NIAH_GEN", "400"))
    prompts = []
    for s in range(sessions):
        ids, needles, _ = build(tok, target, seed + s)
        prompts.append((ids, needles))
        print(f"[niah] session {s}: prompt {len(ids)} tokens, 20 needles, seed {seed + s}", flush=True)
    res = dict(target_tokens=target, seed=seed, sessions=[])
    lgs, ttft = [], []
    for s in range(sessions):
        pipe.reset(s)
        lg, dt, times = pipe.prefill(s, prompts[s][0])
        lgs.append(lg); ttft.append(dt)
        print(f"[niah] session {s}: prefill {len(prompts[s][0])} tokens in {dt:.1f}s ({len(prompts[s][0]) / dt:.0f} tok/s)", flush=True)
    import numpy as np
    outs = [[int(np.argmax(l))] for l in lgs]
    done = [False] * sessions
    t0 = time.time(); n = 0; steps = []
    while not all(done) and len(outs[0]) < ngen:
        for s in range(sessions):
            if done[s]:
                continue
            ts = time.time()
            lg, ta, tb = pipe.decode(s, outs[s][-1])
            steps.append(time.time() - ts)
            outs[s].append(int(np.argmax(lg))); n += 1
            if outs[s][-1] in (248044, 248046):
                done[s] = True
    dt = time.time() - t0
    for s in range(sessions):
        text = tok.decode(outs[s])
        k, detail = score(text, prompts[s][1])
        res["sessions"].append(dict(session=s, prompt_tokens=len(prompts[s][0]), ttft_s=round(ttft[s], 1),
                                    prefill_tok_s=round(len(prompts[s][0]) / ttft[s], 1), gen_tokens=len(outs[s]),
                                    found=k, of=20, detail=detail, answer=text))
        print(f"[niah] session {s}: {k}/20 needles; answer: {text[:300]!r}", flush=True)
    res["decode_tok_s_aggregate"] = round(n / dt, 3)
    res["decode_tok_s_per_session"] = round(n / dt / sessions, 3)
    res["decode_step_ms_median"] = round(1e3 * float(np.median(steps)), 1) if steps else None
    return res
