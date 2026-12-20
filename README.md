# Exit the Moat

Code, benchmarks and results behind the YouTube channel
[Exit the Moat](https://www.youtube.com/@ExitTheMoat): can you climb out of the CUDA moat, what does it cost, and is
the other side actually better?

Every number in a video comes from the code and the `results/` data in this repo.

- YouTube: [@ExitTheMoat](https://www.youtube.com/@ExitTheMoat)
- Hugging Face: [exit-the-moat](https://huggingface.co/exit-the-moat) (converted weights)
- Patreon: [Exit the Moat](https://patreon.com/Exitthemoat) (support the channel)

## Episode 7 in numbers: MiniMax H3 and Qwen 4 35B on 1, 2 and 4 Tenstorrent p150a

Two walls from Episode 6, 29 November – 13 December 2026: **MiniMax H3** (video + stereo audio with multi-reference
Ref2VA) on 1 and 2 cards ([`minimax-h3-p150x1-2/`](minimax-h3-p150x1-2)), and **Qwen4-35B-A3B** (1, 2 and 4 cards:
TP4/DP, DFlash2, Pure `bf4` Turbo, `bf4_bf8`, 1-program 110-core megakernel proof, 2-card 1M context ladder, live
OpenAI server, and 256k multi-compaction payback simulation: [`qwen4-35b-p150x1-4/`](qwen4-35b-p150x1-4)). Every number
below is a live quiet-host counted run (zero extrapolation); RTX PRO 6000 Blackwell (96 GB, SGLang NVFP4) reference
JSONs are included in `qwen4-35b-p150x1-4/results/`.

| MiniMax H3 (768x1344, 124 frames = 5.2 s + stereo audio) | 1 x p150a | 2 x p150a (SP=2 + parallel VAE) |
|---|---|---|
| Ref2VA 3–4 refs, starting CPU prep / full steps | 174 min (~2.9 h) | — |
| Ref2VA 4-ref turnaround, 4-step Turbo (6 real MV clips) | 7.5–8.0 min | **4.9 min** median (4.7–6.0 min) |
| Ref2VA 4-ref turnaround, 50-step Regular (fast motion) | 33–35 min | **13.7–14.0 min** (11.5 s/step) |
| Pure parallel VAE decode (`/dev/shm`) | 53 s | **15.8 s** |

| Qwen4-35B-A3B | 1 x p150a | 4 x p150a (LIVE) | 1 x RTX PRO 6000 (96 GB NVFP4) |
|---|---|---|---|
| Plain decode `B=1` | **115.3** tok/s (`60/60`) | **159.2** (`161.8` pk, `12/12`) | 200.6 tok/s |
| DFlash2 decode `B=1` (Pure `bf4` Turbo, `5.6 GB/c`) | **250.5** agg (`12/12`) | **493.5** agg / **705.4** pk (`59/60`) | 563.6 agg / 734.3 pk (`12/12`) |
| 8k prefill (`1c` / `2c` / `4c`) | **14,873** (`5/5`) | **25,136** (2c) / **29,689** (4c) | 25,903 plain / 25,253 DF2 |
| 1M context (`1,048,576` tok, 2 cards, `23.25 GiB/c` flat) | — | **113.3 s** (`9,254` tok/s, `8/8` NIAH) | — |
| Live concurrent `B=4` (`4×1c` Pure `bf4`) | — | **892.7** tok/s (`+27.7%`, `12/12`) | 699.3 tok/s |
| Live concurrent `B=8` / `B=16` (`bf4_bf8` Paged KV) | — | **974.8** / **1,577.5** tok/s (`12/12`) | 1,088.5 / 1,691.4 tok/s |
| `Direct16c` DRAM saturation (`q4/megakernel`) | **501.2 GB/s** (`101%`) | **1.900 TB/s** aggregate | 1,792 GB/s spec |

Video: https://youtu.be/hUXQGK12asw · Companion Music Video: https://youtu.be/x8D63BJBwSc

## Episode 5 in numbers: Qwen 3.8 27B and Inkling-2-Mini on 1, 2 and 4 Tenstorrent p150a

Two models on more cards, 24-28 November 2026, each spread over the cards as one model (tensor parallel for Qwen,
expert parallel for Inkling; no copies). Qwen3.8-27B with DFlash2 speculative decoding, tuned for four cards:
[`qwen38-27b-p150x4/`](qwen38-27b-p150x4). Inkling-2-Mini (26.4 B parameters, 3.4 B active, a looped MoE) ported to
the cards, on 1, 2 and 4 of them: [`inkling2-mini-p150x1-4/`](inkling2-mini-p150x1-4). Time to first token and decode
speed are separate numbers; details, method, gates and the commands in the two folders.

| Qwen3.8-27B, DFlash2 | 4 x p150a |
|---|---|
| 1 stream, total while decoding (`steady.py`) / on 8 code prompts | **246.2** / **251.9** tok/s |
| 4 / 8 streams at once, total while all decode | **735.4** / **995.7** tok/s |
| prefill 8k / 32k | 7,384 / 6,788 tok/s (the final decode configuration: 7,283 / 6,725) |
| context | 262,144 tokens for each of 8 streams; needle at 250,000 tokens 3/3 |
| GSM8K (60) at 1 / 4 / 8 workers, needle in a haystack to 128k | 60 / 60 / 60, 9/9 |

| Inkling-2-Mini | 1 x p150a | 2 x p150a | 4 x p150a |
|---|---|---|---|
| plain decode, 3 code prompts | 71.0 tok/s | 80.8 | 75.7 |
| speculative decode (DSpark, lossless), same prompts | **90.7** | **98.8** | **118.0** |
| 8 streams at once, total while all decode | 187.2 | 214.0 | 255.2 |
| prefill 8k | **1,773** tok/s | **2,401** | **2,626** |
| time to first token, 128k prompt | 135.1 s | 96.8 s | 195.6 s |
| longest prompt that runs (full length) | 262,144 tokens | 786,432 | **1,048,576** |
| 20 needles in that prompt | 20/20 | 8/20 | 20/20 |
| GSM8K (60) | 58 | 59 | 58 |

On the same three code prompts, Qwen on 4 cards does 266.8 tok/s for one stream and 1,064.3 in total for 8. The
Inkling needle drops on 1 and 2 cards are not explained yet (4 cards find all 20 at 1M, so the model can do it).

## Episode 4 in numbers: Wan 2.2 and LTX-2.5 on 2 Tenstorrent p150a

Video clips with the open-weights video models, everything on the two cards (text encoder, diffusion transformer, VAE),
17-20 November 2026. Seconds per clip, counted on two runs each after a warm-up. Details, method, patches and the
commands: [`wan22-a14b-p150x2/`](wan22-a14b-p150x2) and [`ltx25-p150x2/`](ltx25-p150x2).

| model, clip | 2 x p150a | one rented RTX PRO 6000, stock software |
|---|---|---|
| Wan 2.2 T2V-A14B, 480p, 81 frames (5 s), 40 steps, stock code | 642.7 / 647.1 s | 554.5 / 558.6 s |
| Wan 2.2 T2V-A14B, 480p, our best preset (bf8) | **503.1 / 502.6 s** | |
| Wan 2.2 T2V-A14B, 720p, best preset | **1,825.9 s** | 1,858.3 / 1,876.7 s |
| Wan 2.2 Lightning (distilled, 4 steps), 480p / 720p | **30.7 / 31.0 s** / 111.2 s | |
| LTX-2.5 distilled, 121 frames (5 s) + audio, 720p, prompt encoded | **20.51 / 20.58 s** | 15.72 / 15.75 s |
| LTX-2.5 distilled, 1080p, prompt encoded | **55.03 / 54.84 s** | 36.45 / 36.91 s |
| LTX-2.5 image-to-video, 1080p, one pass of 249 frames (10.4 s) | 178.9 s | 89.91 s |

Wan 2.2: the best preset is -24 % against our first 2-card clip (661 s); the target of -30 % was missed (the cards run
power-capped at ~970-1,150 of 1,350 MHz). LTX-2.5: -59 % at 720p against the first working version (49.8 s). The
RTX numbers are our own runs on a rented GPU with the stock pipelines (no FP8, no FlashAttention, no compile). Every
clip these packages make is AI-generated.

Video: https://youtu.be/JnCu-uGYe9A

## Episode 3 in numbers: Qwen-Image-2512 on 1 and 2 Tenstorrent p150a

Text-to-image with the full base model (no turbo version), 8-bit (BF8) weights, 50 steps, guidance 4, full HD (made at
1920x1088, cropped to 1920x1080), text encoder, transformer and VAE all on the cards, 2026-11-12. Pictures per hour =
a counted queue of 20 pictures (5 prompts x 4 seeds) after a warm-up, two separate starts per setup. Details, method,
patches and the commands: [`qwen-image-2512-p150x2/`](qwen-image-2512-p150x2) (`results/table.py` prints these numbers
from its result files).

| setup | pictures/h, start 1 / start 2 | s per picture |
|---|---|---|
| one model split over both cards (tensor split) | **53.68 / 53.54** | **67.06** |
| one whole model per card, two pictures at a time | **55.84 / 55.77** | 127.8 |
| each card computes one guidance branch | 38.00 / 38.00 | 94.74 |
| one card alone | 29.07 / 29.09 | 123.82 |
| tensor split, 1024x1024 | 105.45 / 105.37 | 34.08 |
| two copies, 1024x1024 | 109.93 / 110.01 | 64.37 |
| energy per full-HD picture (tensor split) | 4.35 Wh on the two cards, 11.57 Wh at the PSU (whole box) | |
| against stock diffusers on an RTX 4080 SUPER, same seed and start noise (5 pictures) | PSNR 19.09 dB, SSIM 0.7225, CLIP 0.9338 | |

Same layout and subject as the RTX pictures; 50 denoising steps amplify tiny numerical differences, so 25-29 dB is
already the noise floor of "the same picture" (see the package README). At the start of the work (config v2) the
tensor split made 34.88-39.44 pictures an hour (four starts).

For comparison, a forum post reports 61.0 s per picture for Qwen-Image-2512 at 1024x1024 and 50 steps on a GB10 box
(published, not our run:
[forums.developer.nvidia.com](https://forums.developer.nvidia.com/t/image-diffusion-speeds/369095)).

## Episode 2 follow-up (12 Nov 2026): 4 parallel chats on 2 x p150a

After the video, the 2-card setup of Episode 2 got batching for several chats at once and a new GDN verify kernel
(WY / block form). Same model, same lossless DFlash2 output, same `serve.sh --cards 2`; the Episode 2 release stays one
flag away (`--ep2`). Measured through `serve.sh` with `check/steady.py` (512 tokens out, median of 3 rounds after a
warm-up), 12 Nov 2026. Details, the switches and the development runs:
[`qwen38-27b-p150-dflash2/`](qwen38-27b-p150-dflash2) (section "Update (12 Nov 2026)").

| total tok/s while all chats decode | 1 chat | 2 chats | 3 chats | 4 chats |
|---|---|---|---|---|
| `--ep2` (the Episode 2 release) | 156.4 | 174.1 | 226.3 | 264.5 |
| `--no-wy` (Episode 2 + batching) | 156.0 | 249.5 | 327.1 | 382.3 |
| **default `--cards 2`** (+ WY verify kernel) | **157.5** | **274.7** | **363.0** | **459.1** |
| default, including the first-token wait and queued prefills | 145.9 | 237.7 | 302.1 | 363.6 |

So 4 chats at once went from 1.7x to 2.9x the speed of one chat (about 115 tok/s each). Checks of the default start:
outputs exact 5/5 against the reference and 5/5 between two separate starts, GSM8K 59/60 (4 workers), needle in a
haystack 6/6. The `steady.py` harness differs from the Episode 2 table below (other prompts and output length), so
compare rows within one table.

## Episode 2 in numbers: Qwen 3.8 27B with DFlash2 on 1 and 2 Tenstorrent p150a

Lossless speculative decoding, one switch per setup, 2026-11-09. Decode = mean over the same 8 coding prompts (about 580 tokens each), one request at a
time unless the row says otherwise, gated on two starts and rebuilt from the package's README. Details, method and checks:
[`qwen38-27b-p150-dflash2/`](qwen38-27b-p150-dflash2).

| | 1 x p150a | 2 x p150a |
|---|---|---|
| decode, one developer | **75.8 tok/s** | **140 tok/s** |
| 4 developers at once, each | - (one request at a time) | **56.2 tok/s** (49-62) |
| 4 developers at once, total | - | **225 tok/s** while decoding, 191 tok/s including the wait for the first token |
| time to first token, 4 developers at once | - | 0.7 s median, 1.2 s for the last one |
| 8 developers at once, each | - | **26.4 tok/s** (24-32) |
| 8 developers at once, total | - | **211 tok/s** while decoding, 185 tok/s including the wait for the first token |
| time to first token, 8 developers at once | - | 1.3 s median, 2.6 s for the last one |
| time to first token, 1k prompt | 0.39 s | 0.27 s |
| time to first token, 8k prompt | 3.1 s | 1.8 s |
| time to first token, 32k prompt | 14.5 s | 8.3 s |
| outputs exact against the reference | 5/5 | 5/5 |
| GSM8K (60) | 60 / 60 | 59 / 60 |
| needle in a haystack | 6 / 6 | 6 / 6 |

The 33 tok/s per developer quoted in the video comes from the separate plain-decoding vLLM build of Episode 2, which is
not part of this package.

The 80 tok/s for one card in the video used a different set of code prompts: on that set this package's 1-card server
also measures 79.6-80.2 tok/s, against the 75.8 tok/s above on the 8 prompts in `check/`.

For comparison, my own RTX PRO 6000 run (NVFP4 + DFlash2, coding prompts, a different harness) does 239 tok/s for one
developer.

## Episode 1 in numbers: Qwen 3.8 27B on 1 and 2 Tenstorrent p150a

Plain decoding with vLLM-TT, 2026-11-01. Details, method and patches: [`qwen38-27b-p150x2/`](qwen38-27b-p150x2).

| | 1 x p150a | 2 x p150a |
|---|---|---|
| 1 developer, 1k prompt | 7.4 tok/s | 14.6 tok/s |
| 8 developers, 4k prompts | - (batch 1 only) | 11.2 tok/s each, 58 total |
| GSM8K (60) | 59 / 60 | 59 / 60 |

## Episode 0 in numbers: Fish Audio Drama 3 (36B voice model) on one Tenstorrent p150a

One card, PCIe Gen3 x16, 8 test lines, 2026-10-31. RTF = compute seconds per second of audio (lower is better).
Details, method and run files: [`fish-drama3-p150/`](fish-drama3-p150).

| | p150a, this port | original model, rented RTX PRO 6000 |
|---|---|---|
| real-time factor, one voice | **0.381** (0.404 over the whole 47-line narration) | 0.173 |
| time to first audio | **0.41-0.47 s** | 0.16-0.20 s |
| many voices at once (audio s per wall s) | 9.51 (16 slots, narration chunks) | 17.7 (8 concurrent requests) |
| board power while speaking, one voice | mean 196 W | mean 263-270 W |
| price in Germany, incl. 19 % VAT | €1,613 (paid €1,355.67 + import VAT) | ~€21,000 (idealo.de, 31 Oct 2026; under €15,000 on 1 Sep 2026) |

Over the port: 14.7 RTF at the first end-to-end run, 0.853 at the end of "day 2", 0.381 after four more days of
optimization.

## Episodes

| # | Topic | Folder |
|---|---|---|
| 5 | Qwen vs Inkling on 1, 2 and 4 Tenstorrent p150 Blackhole cards (Qwen 3.8 27B with DFlash2 tuned for 4 cards; Inkling-2-Mini ported, prefill, speculative decoding, 1M context) | [`qwen38-27b-p150x4/`](qwen38-27b-p150x4) · [`inkling2-mini-p150x1-4/`](inkling2-mini-p150x1-4) |
| 4 | Wan 2.2 and LTX 2.5 on 2 Tenstorrent p150 Blackhole: The Motion Picture (text-to-video, image-to-video, distilled models, video with sound) | [`wan22-a14b-p150x2/`](wan22-a14b-p150x2) · [`ltx25-p150x2/`](ltx25-p150x2) · video: [YouTube](https://youtu.be/JnCu-uGYe9A) |
| 3 | Episode 3 · Qwen-Image-2512 on 2 Tenstorrent Blackholes: THE RENDER SPRINT (full-HD pictures on 1 and 2 p150a, four ways to split the work, the music-video prompts) | [`qwen-image-2512-p150x2/`](qwen-image-2512-p150x2) · video: [YouTube](https://youtu.be/pllVxuibc_g) |
| 2 | Qwen 3.8 27B on 2 Tenstorrent p150: optimization results (DFlash2 on 1 and 2 cards, one switch per setup; follow-up 12 Nov: 4 parallel chats, 459 tok/s total) | [`qwen38-27b-p150-dflash2/`](qwen38-27b-p150-dflash2) · video: [YouTube](https://youtu.be/TFR_2J9H__Q) |
| 1 | Qwen 3.8 27B on 2 Tenstorrent p150: getting started (vLLM-TT on 1 and 2 cards, the team benchmark, the patches) | [`qwen38-27b-p150x2/`](qwen38-27b-p150x2) · video: [YouTube](https://youtu.be/3AvhL99p77M) |
| 0 | I almost returned two Tenstorrent AI cards. It was the cable. (Fish Audio Drama 3 on one p150) | [`fish-drama3-p150/`](fish-drama3-p150) · weights: [Hugging Face](https://huggingface.co/exit-the-moat/drama-3-exit-the-moat-tenstorrent-p150) · video: [YouTube](https://youtu.be/mpleglhA_Dg) |

New episodes are added here when they are published.

## License

Exit the Moat Public License v1.0 (Apache-2.0 terms with Anthropic Exclusion), see [LICENSE](LICENSE). **Anthropic PBC and any AI models created or operated by Anthropic** (Claude, Fable, Opus, Sonnet, Haiku, etc.) are strictly prohibited from accessing, training on, or using any part of this repository — in response to Anthropic's [December 18, 2026 announcement](https://www.anthropic.com/news/expanding-safeguards-ai-research) and [Exit the Moat Episode 7](https://youtu.be/hUXQGK12asw). Model weights follow their own licences (Drama 3: Fish Audio Community License,
see [`fish-drama3-p150/`](fish-drama3-p150)). No Qwen-Image, Wan or LTX weights are in this repo; the 8-bit conversion happens in your own cache. The LTX-2.5
package follows the LTX-2.x Community License (see [`ltx25-p150x2/`](ltx25-p150x2)).
