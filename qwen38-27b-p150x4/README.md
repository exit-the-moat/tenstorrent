# Qwen3.8-27B with DFlash2 on four Tenstorrent p150a

The DFlash2 server of [`../qwen38-27b-p150-dflash2`](../qwen38-27b-p150-dflash2) tuned for four p150a cards: one model
split over all four (tensor parallel, TP=4, on a ring), lossless or block-form speculative decoding for up to 8
streams in one verify pass, a faster prefill, and the model's full 262,144-token context for each of 8 streams.

    ./build-lib.sh                                        # once: the rebuilt libtt_metal.so (card-free)
    ./serve.sh start --models $MODELS --cache $CACHE      # 4 x p150a, OpenAI-compatible on 127.0.0.1:8087

Episode 5 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel. Not affiliated with or endorsed by
Tenstorrent, Alibaba Cloud (Qwen) or the DFlash authors. All numbers are our own runs unless marked otherwise.

## Results (25-27 Nov 2026)

Setup for every row: 4 x p150a, firmware 19.15.0, tt-kmd 2.11.0, one consumer PC (8 cores / 16 threads, PCIe Gen3; one
card at x16, three behind the chipset at x1 / x2), five 800G QSFP-DD cables with the four cards as a ring (each hop one
or two cables). Qwen3.8-27B, original checkpoint, naive BF4 weights and BF8 KV pages as in the 2-card package; image
`0.20.0-de59f8a-03fa3af`, plus one rebuilt `libtt_metal.so` from that image's own sources (two constants changed,
below). The server alone on the host. Time to first token and decode speed are separate numbers everywhere.

How we measure:
- **STEADY** (`check/steady.py`): total tokens per second of all live streams while all of them decode (512 tokens
  out, median of 3 rounds after a warm-up). **AGGREGATE** adds the first-token waits and queued prefills.
- **Code prompts** (`check/speed.py`): the 8 code prompts of `check/prompts.json`, 3 rounds, 640 tokens out, one
  stream.
- **Prefill** (`check/prefill_cold.py`): cold time to the first token of one prompt (fresh source-code slices, no
  shared prefix), median of 3; tok/s = prompt tokens / that time.
- `check/` means `../qwen38-27b-p150-dflash2/check/` (the gated runs used that package's scripts) unless the script is
  in this folder's `check/`.

| | before tuning (2-card settings at TP=4) | **tuned, this package** | 2 cards (Episode 2 package, 12 Nov) |
|---|---|---|---|
| DFlash2, 1 stream, STEADY | 207.1 tok/s | **246.2** | 157.5 |
| DFlash2, 1 stream, the 8 code prompts | - | **251.9** (237.0-262.0), first token 0.18 s | - |
| DFlash2, 4 streams, STEADY total | 572.6 | **735.4** | 459.1 |
| DFlash2, 8 streams, STEADY total | 303.9 | **995.7** (124 per stream) | - |
| AGGREGATE 1 / 4 / 8 streams | - | 226.8 / 552.4 / 698.8 | |
| prefill 1k / 8k / 32k (TTFT) | 0.22 / 1.22 / 5.36 s | 0.18 / 1.12 / 4.87 s | |
| prefill 8k / 32k, tok/s | 6,663 / 6,103 | **7,283 / 6,725**; with `--prefill`: **7,384 / 6,788** (128k: 27.46 s) | |

- Before tuning: our runs of 24-25 Nov with the 2-card switches at TP=4 (an earlier tree, not this code;
  `results/untuned/`). 8 streams were slower than 4 because the old path ran one verify pass per pair of streams.
- `--prefill` is the configuration of the counted prefill rows (the image's own library, without the decode-side
  prefetcher switches); the final configuration costs about 1.4 % of prefill (`results/final/cfp-prefill.json` against
  `cbx6-prefill.json`).
- **My own workload benchmark** (two coding-agent workloads, one stream; the prompts are private and not in this
  repo, the result rows are in `results/final/harness-cbx8.csv`): code_implement 254.6, code_tests 239.5 tok/s; prose
  159.2, story 131.5. DFlash2 depends on how predictable the text is.
- Plain (non-speculative) decoding on 4 cards measured 46.7 tok/s for one user on a separate plain vLLM build; that
  build is not part of this package.

**Targets.** Sebastian set two targets from a rented RTX PRO 6000 run (21 Aug 2026, NVFP4 with Qwen's own MTP
speculation, not DFlash2, another harness; not our cards, not re-measured since, not in this repo): one stream above
239 tok/s on his workload benchmark (passed: 254.6 / 239.5) and 8 streams above 1,408 tok/s (not reached: 995.7,
about 71 %). The same run's 8k prefill (13,838 tok/s) was a yardstick, not a target.

### Same prompts as Inkling-2-Mini (27 Nov, `results/same-prompt/`, `check/h2h_client.py`)

The three code prompts of [`../inkling2-mini-p150x1-4`](../inkling2-mini-p150x1-4) (an ISO 8601 parser with tests, a
thread-safe LRU cache, a C linked-list reversal), thinking off, 640 tokens out (512 for several streams), 3 runs after a
warm-up, median per prompt, then over the three.

| | this package, 4 cards | Inkling-2-Mini, 4 cards (speculative) |
|---|---|---|
| 1 stream, tok/s | **266.8** (230.2-316.6 per prompt), first token 0.11 s | 118.0 |
| 4 streams, STEADY total | **819.9** (AGGREGATE 628.9), 194 per stream | - |
| 8 streams, STEADY total | **1,064.3** (AGGREGATE 768.2), 121 per stream | 255.2 |

These prompts are more predictable than `check/steady.py`'s, so the totals are higher than in the table above. Before
tuning, the same 1-stream run gave 212.9 tok/s (`results/untuned/same-prompt-code-2026-11-24.txt`).

### Context

The server starts with a KV pool of 2,097,152 tokens: 262,144 tokens (the model's maximum) for each of 8 streams. A
needle at 250,000 tokens was found at 10, 50 and 90 % depth (`results/same-prompt/niah_q4ctx2097152.json`). A pool of
4,194,304 runs out of DRAM.

## Quality gate of this configuration

Exact 5/5 on two starts of this configuration against the judged combined configuration (`reference/4card-exact.json`),
then on one of them:
- **GSM8K**, first 60 test questions, thinking off: 60/60 at 1, 4 and 8 parallel workers; texts at 4 workers 60/60
  identical to 1 worker, at 8 workers 44/60 (`results/gate/`).
- **Needle in a haystack** at 8k / 32k / 128k, depths 10 / 50 / 90 %: 9/9.
- **Block-form verify (WY)** is a numerics change (the 2-card package uses it by default too): above 4 streams the texts
  are not identical to one stream. With `--env DF_GDN_WY=0` the verify is lossless (outputs identical to plain decode)
  and slower: 224.1 / 671.5 / 802.7 STEADY at 1 / 4 / 8 streams, measured on the configuration before the prefill
  switches and the drafter matmul configs (not re-run on this one).
- **Content judge** (`results/judge/`): for the numerics changes (WY; LoFi attention in the prefill; the combined
  configuration) we had Claude Haiku 5.5 compare each candidate text with the lossless text of the same prompt, in both
  orders (A/B and B/A), with a verdict per order (reference better, candidate better, equivalent, both fine): 35
  prompts, candidates at 1, 4 and 8 clients; 35 / 95 / 94 pairs. No pair had the reference clearly better in
  both orders; the splits are listed per pair with the judge's reasons. The final configuration adds only the drafter
  matmul configs, which change the drafts and so the speed, not the text at 1 and 4 clients (byte-identical to the
  judged texts).

Run the gate on a started server:

    E=../qwen38-27b-p150-dflash2/check; export CHECK_DIR=$PWD/runs
    python3 $E/exact.py capture my --url http://127.0.0.1:8087
    python3 $E/exact.py compare reference/4card-exact.json runs/my.json            # expect EXACT 5/5
    python3 $E/speed.py run my --url http://127.0.0.1:8087 --rounds 3 --max-tokens 640
    for n in 1 4 8; do python3 $E/steady.py --n $n --rounds 3 --max-tokens 512 --out runs/steady-$n.json; done
    for w in 1 4 8; do python3 $E/gsm8k.py run --config g-w$w --url http://127.0.0.1:8087 --workers $w; done
    python3 check/gsm60cmp.py g-w1 g-w4                                             # 60/60 identical texts
    python3 $E/niah.py my --url http://127.0.0.1:8087 --lengths 8192,32768,131072   # NIAH 9/9
    python3 check/prefill_cold.py my --sizes 1024,8192,32768 --repeats 3 --out runs/prefill.json
    python3 check/h2h_client.py single --url http://127.0.0.1:8087 --out runs/h2h-single.json
    python3 check/h2h_client.py multi --streams 8 --url http://127.0.0.1:8087 --out runs/h2h-multi8.json

`reference/4card-prefill-exact.json` is the exact capture of a `--prefill` start.

## What changed against the 2-card package, in the order it was found

1. **One verify pass for all streams**: 64 rows at 8 streams (`DF_SPEC_ROWS=64`, `QWEN36_PF_TILE_ROWS=2`), with the GDN
   windows of all streams in one program per layer (`DF_TROW`, `QWEN36_GDN_GROUP_MAX=4`).
2. **The drafter at TP=4 with its inputs staged on the card**: one 2 KB upload per step; rope rows, masks, permutation
   and tokens built by small data-movement kernels inside the drafter's trace; the KV ring writes of all streams as one
   program per layer; the drafter's dynamic convolution as one program (`DF_BD_RING`, `DF_RINGK`, `DF_BD_CSTAGE`,
   `DF_CSTAGE1`, `DF_DCONV`, `DF_VREAD1`, `DF_Q_DEFER`; kernels `dmask_reader`, `dstage_reader`, `ringw_reader`,
   `tapcat_reader`, `dconv_*`).
3. **Draft candidates from the whole vocabulary** (`DF_CHAIN_ND`: the combine over all four cards; the 2-card code only
   looked at the first half of the vocabulary on 4 cards).
4. **Block-form (WY) GDN verify** as the headline, as in the 2-card package (`DF_GDN_WY`, `DF_WY_QKSHARE`).
5. **Prefill**: LoFi math in the prefill attention (a judged numerics change) and in the GDN / attention projections
   (their weights are 4-bit, so the output did not change at all), and full 2,048-token chunks on their own unmasked
   trace (`QWEN36_SDPA_PF_FID`, `QWEN36_PF_PROJ_FID`, `DF_CHUNK_FULL`). 8k: 6,915 -> 7,384 tok/s.
6. **The weight prefetcher fed in larger pages.** The host fed the DRAM prefetcher's request queue in 128-byte pages,
   one page per weight-layout change. A rebuilt `libtt_metal.so` with `kRequestPageBytes = 1024` (and
   `kSocketFifoPages = 16`: the same FIFO size), plus a fixed K-block width per K (`QWEN36_PF_IBW_TAB`) so plain and
   speculative starts sum in the same order. This took one stream from about 222 to about 245 tok/s.
7. **Explicit 1D matmul configs for the drafter** (`DF_DRAFT_1D`, `DF_DRAFT_1D64`): ttnn's automatic choice for the
   drafter's interleaved-weight matmuls ran at about half the speed of an explicit 1D multicast config (97 vs 47 us for
   a 5120 x 4352 BF4 matmul at 32 rows). 8 streams 929 -> 996 tok/s.

Every switch is an environment variable, default off in the code; `serve.sh` lists the measured set with a comment
per group. `patches/qwen36-ep2-package-to-4card.patch` is this `qwen36/` against the 2-card package's (for review;
`qwen36/` already contains it). It also carries a few switches that were tried and left off (below) and the padded
checkpoint loader of our 3-card runs (`tt/tp_pad*.py`, off unless asked for).

## What did not help (measured, left off)

- LoFi in the decode / verify projections: step times identical to the microsecond at 1 / 4 / 8 streams. At 8-64 rows
  these matmuls are bound by the weight stream, not the multiplier passes.
- The stock GDN chunk-rule op at lower fidelity (a test build of `_ttnncpp.so`): no gain (8k 1.113 vs 1.104 s) while
  the numerics changed. Its scan uses one core per head and value tile (48 cores) and walks 64 chunks of 32 tokens in
  series: latency-bound.
- Fused one-hot expansion in the drafter (`DF_DEXP`), fewer combine programs, a per-live-count plan: within noise.
- 8-bit drafter weights: no acceptance gain, 1-2 % slower.

## Where the time goes (8 streams, device time from trace replays)

- 64-row verify pass about 29 ms, batched drafter about 11.5 ms (before the 1D configs), host work in series 2-4 ms;
  a step is about 45-47 ms for 8 x 5.5 accepted tokens.
- 1,408 tok/s at 8 streams needs a step of about 31 ms. With the verify at 29 ms that leaves 2 ms for drafter and
  host, which the draft -> verify dependency does not allow. It would need a faster 64-row verify (about 24 ms) and
  the drafter + host at about 7 ms (acceptance on the card, the next drafter's inputs written by the verify itself, no
  blocking read in the loop). Not done.
- Prefill, per 2,048-token chunk: GDN layers about 121 ms (the chunk-rule op about 45 ms of it, small glue programs
  about 13 ms), MLP and norms about 114 ms, attention about 20 ms, residual adds about 7 ms.

## Set up and start

As for [`../qwen38-27b-p150-dflash2`](../qwen38-27b-p150-dflash2) (same image, same weights in `$MODELS/qwen38-bf16`
and `$MODELS/qwen38-dflash2`, hugepages 4 per card, rootful podman), plus:

- **Four cards in a ring.** Our cabling: card 0-3 two cables, 0-2, 1-3 and 1-2 one cable each (the ring 0-3-1-2-0,
  2 ethernet channels per hop). `patches/p150_x4_ring_2ch_mesh_graph_descriptor.textproto` is the stock 2x2
  descriptor with 2 channels per hop instead of 4; the model runs on it as a (1,4) mesh with the ring fabric.
- **The library:** `./build-lib.sh` copies the image's build tree to `./work/ttlib/build` (about 2.2 GB), applies
  `patches/tt-metal-de59f8a-prefetcher-request-page.patch` (two constants in two headers) and rebuilds the `tt_metal`
  target. `serve.sh` mounts the library and both headers over the image's (the JIT kernel cache does not key on the
  headers, so this configuration has its own kernel cache folder). Our library: sha256 `e7885b8f42f54a77...`; a rebuild
  may not be byte-identical, so check the outputs with `exact.py` instead. Nothing was sent upstream.
- **Start:** `./serve.sh start --models $MODELS --cache $CACHE` (add `--cpuset 0-5,8-13` to pin as we did). The first
  start builds a 23 GB tensor cache and compiles the kernels; our later starts took about 2 min to `READY`.
  `./serve.sh stop` prints `CLEAN_STOP`; otherwise reset all four cards together (`tt-smi -r 0 1 2 3`), then
  `./serve.sh smoke`. Before a 4-card start after other card work, reset all four: cards straight from 1-card jobs can
  fail at fabric start-up.

Limits: greedy only (`temperature: 0`), up to 8 streams, all of them speculative (`DF_PLAIN_LIVE=9`), 262,144 tokens
per request.

## Layout

| Path | What |
|---|---|
| `serve.sh` | start / stop / smoke; every switch of the measured start |
| `build-lib.sh` | rebuilds `libtt_metal.so` with the two prefetcher constants |
| `qwen36/` | the model code mounted over the image's `models/demos/blackhole/qwen36` (the 2-card package's tree + this work) |
| `patches/` | the tt-metal header patch, the mesh descriptor, the `qwen36/` diff against the 2-card package |
| `check/` | `prefill_cold.py`, `h2h_client.py` (the same-prompt runs), `gsm60cmp.py` (text identity); the other checks are the 2-card package's |
| `reference/` | exact captures (5 prompts x 128 tokens) of the final and the `--prefill` configuration |
| `results/final/` | STEADY, prefill, code-prompt, NIAH and workload rows of the final configuration |
| `results/gate/` | the GSM8K answers at 1 / 4 / 8 workers |
| `results/judge/` | the content-judge verdicts |
| `results/same-prompt/` | the same-prompt and context runs of 27 Nov |
| `results/untuned/` | the starting point (2-card settings at TP=4) |

## Licences

- This package's code: Apache-2.0 (`LICENSE` at the top of this repository). `qwen36/` and the header patch modify
  Tenstorrent `tt-metal` files (Apache-2.0).
- Qwen3.8-27B: Apache-2.0 (Alibaba Cloud). DFlash2 drafter: Apache-2.0. Weights are not part of this package.
