# Inkling-2-Mini on 1, 2 and 4 Tenstorrent p150a

A port of [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines Lab, released
20 Nov 2026, Apache-2.0) to Tenstorrent Blackhole p150a cards: the whole model on the cards, written against `ttnn`
plus our own Tensix kernels. One card, or one model spread over 2 or 4 cards by expert parallelism (EP: the experts
are split over the cards, no model copies). Plain greedy decoding, lossless speculative decoding with the model's own
drafter (DSpark), batched speculative decoding for up to 8 streams, chunked prefill and contexts up to the model's
1,048,576 tokens.

Episode 5 of the [Exit the Moat](https://www.youtube.com/@ExitTheMoat) channel. Not affiliated with or endorsed by
Tenstorrent or Thinking Machines Lab.

This folder holds the code and the numbers. It is not a server: every number below comes from a script run (one
process per measurement). There are no converted weights here; the first run builds its weight caches from the
original checkpoint.

## The model, and what runs on the cards

- 26.4 B parameters, mixture of experts with 3.4 B active per token: 24 layers, of which layers 6-17 run three times
  (a looped transformer: 48 layer visits per token), 128 experts with 8 active, 20 local attention layers (window
  1,024) and 4 global ones, 8 KV heads, context 1,048,576.
- The checkpoint ships the experts of layers 0-19 in NVFP4 and of layers 20-23 in MXFP8. We run the NVFP4 experts
  from the checkpoint's own 4-bit codes and scales with our own block-scale kernels, **bsfp4** (E2M1 codes plus one
  E4M3 scale per 16 weights, 4.5 bits per weight; about 25 % faster per MoE visit than BF8 and closer to the original
  values, 0.17 % against 0.8 % error in our kernel test). No re-quantisation to INT4. The other weights run in BF8
  (8-bit block floats), the K/V cache in BF8 by default (`INK_KV_BF8=0` = bf16).
- On the cards: embedding, all 48 visits (attention, router, experts, the loop controller), the LM head, greedy
  sampling, the drafter and the verify pass. The host feeds tokens and reads results.

## Results

Hardware for every row: 4 x p150a, firmware 19.15.0, tt-kmd 2.11.0, one consumer PC (8 cores / 16 threads, PCIe Gen3;
one card at x16, three behind the chipset at x1 / x2), the four cards cabled as a ring with five 800G QSFP-DD cables.
2 cards = the pair with two cables between them. Software: tt-metal 70222e90 + the Episode 0 patch (see "Set up"), run
in the image `vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af`. One job at a time on the host.
Time to first token (TTFT) and decode speed are always separate numbers.

### Same prompts as Qwen 3.8 27B (27 Nov 2026, `results/same-prompt/`)

Three code prompts (an ISO 8601 parser with pytest tests, a thread-safe LRU cache, a C linked-list reversal; 37-39
prompt tokens, reasoning effort "none"), 640 tokens out, greedy, 3 runs per prompt after a warm-up, median per prompt,
then the median over the three. Inkling still thinks 173-209 tokens before it answers; the rate counts the answer
part after the thinking. Qwen 3.8 27B on the same prompts: `../qwen38-27b-p150x4/README.md`.

| tok/s | 1 card | 2 cards (EP=2) | 4 cards (EP=4) |
|---|---|---|---|
| plain decode (`ink_plain.py`) | **71.0** | **80.8** | **75.7** |
| speculative decode, DSpark, lossless (`spec_run.py lossless`) | **90.7** | **98.8** | **118.0** |
| time to first token (`ink_ttft.py`) | 0.40 s | 0.49 s | 0.58 s |
| 8 streams at once, total while all decode (`ms_run2.py steady 8`) | **187.2** | **214.0** | **255.2** |
| 8 streams, total including the prompts | 170.9 | 192.3 | 222.1 |
| 8 streams, per stream | 23.5 | 26.6 | 32.6 |

- Speculative decoding is lossless here: every run gave exactly the tokens of plain decoding (9/9 runs per setup;
  24/24 streams in the 8-stream runs).
- Plain decoding on 4 cards is slower than on 2 on these 640-token answers: on 4 cards the step time grows with the
  position (10.2 ms per token early, 11.6-13.6 ms here), on 2 cards it stays at 12.3 ms. Not fixed.
- Plain decoding on 1 card: 2 of 9 runs diverged late (at token 512 and 551) from the other runs. The speed is not
  affected; not investigated.
- On the short "sky" prompt (64 tokens out) plain decoding gives 74.2 / 83.3 / 98.3 tok/s on 1 / 2 / 4 cards.

### Prefill and the gates (25 Nov 2026, `results/final-gates/`)

`pf_base.py`: one prompt of random ids from an empty cache, chunks of 2,048 tokens, traced, median of 3.

| | 1 card | 2 cards | 4 cards |
|---|---|---|---|
| prefill 8k, tok/s | **1,773** | **2,401** | **2,626** |
| TTFT 1k / 8k / 32k | 0.60 / 4.62 / 21.20 s | 0.66 / 3.41 / 16.34 s | 0.71 / 3.12 / 17.02 s |
| TTFT 128k (the needle prompt, 131,283 tokens) | 135.1 s | 96.8 s | 195.6 s (first run 211.7 s) |
| plain decode, 1k / 8k context (`dec_rate.py`, cache 10,240) | 56.9 / 53.0 | 66.6 / 61.7 | 75.7 / 70.2 |

Gates of this code (all passed):

| gate | 1 card | 2 cards | 4 cards |
|---|---|---|---|
| sky prompt, top-1 of the last 16 positions against the CPU reference (`pf_gate.py`) | 16/16 | 16/16 | 16/16 by the margin rule (raw 15/16) |
| GSM8K, first 60 test questions (`gsm_card.py`; pass mark 57) | 58 | 59 | 58 |
| 20 needles in one prompt, 32k and 128k (`pf_niah.py`) | 20/20, 20/20 | 20/20, 20/20 | 20/20, 20/20 |
| speculative output identical to plain (`spec_run.py lossless`) | 4/4 | 4/4 | 4/4 |

- Margin rule: a top-1 mismatch passes when the CPU reference's own top-2 margin at that position is under 1 logit.
- `pf_gate.py` also prints a per-visit envelope on a 1,024-token GSM8K prompt and its full top-1 count there ("BAD" in
  the logs). Both are reported, not gated: the BF8 K/V cache misses that envelope's bf16 limit by up to 0.004.
- The 1-card and 2-card 128k times ran side by side on the host, so they are not quiet-host numbers. 4 cards are
  slower than 2 at long context; that stayed open.

### Context (28 Nov 2026, `results/context/`)

The largest cache (`INK_L`) that starts **and** prefills a prompt of full length (`INK_L` - 2,048 tokens), with 20
needles ("the access code of vault X") in that one prompt. Before 28 Nov every setup stopped at 163,840 tokens: the
decode bias builder of the 4 global layers sized its per-core buffers by the cache length. It now builds in blocks,
computes the global index rows on the card and writes the far slots as zero tiles (bitwise the same tokens as before).

| | 1 card | 2 cards | 4 cards |
|---|---|---|---|
| holds, full-length prompt | **262,144** | **786,432** | **1,048,576** (the model's maximum) |
| needles found | 20/20 at 260,307 tokens | 8/20 at 784,595 | **20/20 at 1,046,739** |
| prefill of that prompt | 399.5 s | 1,583.4 s | 11,108.9 s (3 h 05 min, including the first token) |
| decode at that length | 31.4 tok/s | 19.75 tok/s | 16.47 tok/s |
| decode at a 1k prompt with that cache | 57.7 tok/s | 64.6 tok/s | 76.4 tok/s |

- 2 and 4 cards use `INK_PFT_KBFRESH=1` (fresh K/V prefill buffers per chunk; bitwise at 260,096 tokens on 1 card).
- **Open: the needle drops.** On 2 cards the answer ended after 8 vaults (all 8 codes right); on 1 card at 293,075
  tokens (with KBFRESH) after 10. 4 cards found all 20 at 1M, so the model can do it. Whether the drops come from the
  port (the numerics differ with the card count) or from the greedy answer ending early is not settled.
- The 4-card 1M run is a capacity proof, not a usable time to first token (94 tok/s prefill at that length).
- A long-running process that first served short prompts ran out of DRAM on a 260k prompt that a fresh process
  prefills: the prefill keeps buffers per geometry. Every row above is a fresh process.

### The numbers in the video

The episode shows these Inkling rows: 8k prefill 1,773 / 2,401 / 2,626 tok/s, 128k TTFT 135.1 / 96.8 / 195.6 s,
GSM8K 58 / 59 / 58 and the context table, all from this code (above). Three rows come from the development trees of
23-24 Nov, before the BF8 K/V cache became the default; their runs are not in this folder:

| tok/s | 1 card | 2 cards | 4 cards | this code, same kind of run |
|---|---|---|---|---|
| best plain decode, sky prompt, pipelined (23 Nov) | 75.8 | 84.4 | 99.2 | 74.2 / 83.3 / 98.3 |
| speculative decode, the three code prompts (24 Nov) | 84.8 | 97.2 | 118.8 | 90.7 / 98.8 / 118.0 |
| 8 streams, total while all decode (24 Nov, bf16 K/V cache) | 186.7 | 224.8 | 279.1 | 187.2 / 214.0 / 255.2 |

## Set up

1. **Cards and host** as above. 2 cards need a direct link between them (we used two cables), 4 cards the ring. 1 GB
   hugepages, 4 per card (as in `../qwen38-27b-p150-dflash2/README.md`). Power each card from its own native 12V-2x6
   cable.
2. **tt-metal.** The port runs on the tt-metal build of Episode 0: tt-metal `70222e90` with
   `../fish-drama3-p150/patches/tt-metal-70222e90.patch`, built inside the same image. Follow "Setup" in
   `../fish-drama3-p150/README.md` up to the build (`setup/build.sh`, about 20 min); the Drama 3 weights are not
   needed. Then `export TT_METAL_DIR=<that tt-metal folder>`.
3. **Weights:** `hf download thinkingmachines/Inkling-2-Mini --local-dir $MODEL_DIR` (one 19.5 GB safetensors file
   plus the 0.6 GB DSpark drafter `mtp.safetensors`, which the speculative runs read).
4. **Work folder:** `export OUT_DIR=<fast disk>`; the first run of each setup writes its weight caches there (tens of
   GB) and the kernel cache. Then write the small input files (prompt token ids):

       ./run.sh python /inputs/make_inputs.py          # INPUTS_OK

`run.sh` mounts this folder's `port/` as `/w`, `inputs/` as `/inputs`, `$OUT_DIR` as `/out` and the checkpoint as
`/models/inkling-2-mini`, and exports the setup's variables (`--setup one|ep2|ep4`, `--cards`). A job holds its
cards; run one at a time, and reset the cards (`tt-smi -r`) after a crash. Before a 4-card run, reset all four:
cards that come straight from 1-card work can fail at fabric start-up.

## Run

The commands behind the tables, for the 4-card setup (for 1 card: `--setup one` and `SETUP=one D=4` instead of
`SETUP=ep D=5`, and no `MS_EP`; for 2 cards: `--setup ep2`, `MS_EP=2`):

    # same prompts: plain reference, plain decode, speculative decode (3x), first token
    ./run.sh --setup ep4 env INK_L=4096 SETUP=ep D=5 CASESET=c640 SRUN_REF=/out/h2h/sref_ep4_c640.json python spec_run.py plain
    ./run.sh --setup ep4 env INK_L=4096 INK_CIN=1 INK_PIPE=1 H2H_SREF=/out/h2h/sref_ep4_c640.json python ink_plain.py ep4
    ./run.sh --setup ep4 env INK_L=4096 SETUP=ep D=5 CASESET=c640 SRUN_REF=/out/h2h/sref_ep4_c640.json python spec_run.py lossless
    ./run.sh --setup ep4 env INK_L=4096 PB_TRACED=1 INK_DEVARGMAX=0 python ink_ttft.py ep4
    # 8 streams (plain reference at 512 tokens first)
    ./run.sh --setup ep4 env INK_L=4096 SETUP=ep D=5 SG_NCODE=512 SRUN_REF=/out/h2h/sref_ep4_512.json python spec_run.py plain
    ./run.sh --setup ep4 env INK_L=4096 MS_EP=4 MS_S=8 D=3 MS_REF=/out/h2h/sref_ep4_512.json python ms_run2.py steady 8
    # prefill and decode
    ./run.sh --setup ep4 env PB_TRACED=1 INK_PF_RECAP=0 INK_L=10240 PB_N=8192 PB_REP=3 python pf_base.py
    ./run.sh --setup ep4 env INK_L=10240 DR_N=1024,8192 DR_G=128 python dec_rate.py
    # gates
    ./run.sh --setup ep4 env PB_TRACED=1 INK_PF=1 python gsm_card.py /out/gsm60_ids.json 1024 my_ep4
    ./run.sh --setup ep4 env PB_TRACED=1 INK_L=133120 NI_N=131072 NI_ALIGN=0 NI_GEN=1600 python pf_niah.py
    ./run.sh --setup ep4 env INK_L=4096 SETUP=ep D=5 SRUN_REF=/out/spec_plain_ep4.json python spec_run.py plain
    ./run.sh --setup ep4 env INK_L=4096 SETUP=ep D=5 SRUN_REF=/out/spec_plain_ep4.json python spec_run.py lossless
    # context: 20 needles at 1,046,739 tokens (about 3 h on 4 cards)
    ./run.sh --setup ep4 env INK_PFT_KBFRESH=1 PB_TRACED=1 INK_L=1048576 NI_N=1046528 NI_ALIGN=0 NI_GEN=1600 python pf_niah.py
    ./run.sh --setup ep4 env INK_PFT_KBFRESH=1 INK_L=1048576 CB_N=1024 CB_WARM= python ctx_bench.py my_ep4

Each script prints result lines (`H2HI_SUMMARY`, `SPEC_LOSSLESS`, `MS_STEADY_SUMMARY`, `PB_RESULT`, `DR`, `NIAH_RESULT`,
GSM8K counts) and most write JSON into `/out`.

**CPU reference** (no cards; the experts stay memory-mapped and are dequantised per call): `inkling_ref.py` (transformers' `inkling2_loop` classes,
pinned commit 046bdb8 of 21 Nov 2026, with its own memory-mapped expert loader) writes the bf16 goldens:
`python inkling_ref.py --model $MODEL_DIR --prompts inputs/prompts_short.json --out <OUT_DIR>/golden/bf16` (and
`prompts_long.json`). The sky gate of `pf_gate.py` compares against a quantized fp32 reference (`PG_REF`,
`/out/golden/qfp32`): `qref_export.py` exports the BF8 weights the cards compute with, and `cpu_state_ref.py` with
`QREF` set uses them in the fp32 CPU model. We did not re-run this reference chain from this folder.

## Layout

| Path | What |
|---|---|
| `run.sh` | the container launcher with the three setups |
| `port/ink_tt.py`, `ink_ep.py`, `ink_tp.py` | the model on 1 card, on the EP mesh, the mesh helpers |
| `port/ink_prefill.py`, `ink_pftrace.py`, `ink_pfrows.py`, `ink_pf*.py`, `ink_kvpf.py`, `ink_fpa.py` | chunked prefill (traced, row split on the mesh, flash-style local attention) |
| `port/ink_verify*.py`, `ink_dspark_*.py` | the verify pass and the DSpark drafter on the cards (1 card, mesh, multi-stream) |
| `port/ink_dspark.py` | the DSpark drafter on the host (loads `mtp.safetensors`; the cards' drafter takes its weights from it) |
| `port/ink_bsfp4.py`, `ink_bsdec.py` | the bsfp4 expert kernels' host side |
| `port/ink_*.py` (other) | one fused op each (attention, bias builder, norms, router, expert matmuls, controller, exchanges) |
| `port/kernels/` | the Tensix kernels (reader / writer / compute C++), JIT-compiled through `ttnn.generic_op` |
| `port/spec_run.py`, `ms_run2.py`, `ink_plain.py`, `ink_ttft.py`, `dec_rate.py`, `pf_base.py`, `pft_ab.py`, `ctx_bench.py` | the measurements |
| `port/pf_gate.py`, `pf_niah.py`, `gsm_*.py`, `sky_flip.py`, `long_ctx.py`, `lc_ref.py`, `test_gidx.py`, `cpu_envelope.py` | the gates and checks |
| `port/inkling_ref.py`, `cpu_state_ref.py`, `qref_export.py` | the CPU reference |
| `port/mgd_1x4_ring.textproto` | the 4-card mesh descriptor (1x4 ring, 2 channels per hop) |
| `inputs/` | prompt token ids and the two gate prompts; `make_inputs.py` writes them to `/out` |
| `results/same-prompt/` | per-setup JSON of the same-prompt runs and the key log lines |
| `results/final-gates/` | the result lines of the gate, prefill and decode runs of 25 Nov (`final-tree` = this code before the context fix, `previous-tree` = its parent for the bitwise checks) |
| `results/context/` | the result lines of the context runs of 28 Nov |

The code is our development tree (branch head of 28 Nov) with the development probes, one-off benchmarks and server
scripts removed; comments keep the step names of the development log (`S119`, `PF3`, ...). Switches are environment
variables, read at import (`INK_*`, `DST_*`, `PB_*`, ...); the defaults are the measured configuration. The gates and
the same-prompt runs of 25-27 Nov ran on the tree before the context fix; the fix changed no decode token (unit tests
bitwise, token hashes identical at 1k and 8k prompts, GSM8K-10 10/10).

## Licences

- This folder's code: Apache-2.0 (`LICENSE` at the top of this repository). Some kernels started from tt-metal
  examples and from our Drama 3 port (`../fish-drama3-p150`), both Apache-2.0. `port/ink_dspark.py` follows vLLM's
  DSpark drafter and SGLang's `inkling2_mtp.py` (both Apache-2.0); `port/inkling_ref.py` and `port/ink_w.py` follow
  the arithmetic of transformers' Inkling 2 classes (Apache-2.0).
- Inkling-2-Mini: Apache-2.0 (Thinking Machines Lab; see the model card and its acceptable use policy). Weights are not
  part of this repository.
- `inputs/gsm60_ids.json`: token ids of the first 60 [GSM8K](https://github.com/openai/grade-school-math) test
  questions (MIT).
