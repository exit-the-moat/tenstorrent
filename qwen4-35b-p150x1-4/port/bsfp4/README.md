# bsfp4: block-scale FP4 expert matmul (NVFP4 checkpoints decoded on the card)

`ExpertMM4` keeps an NVFP4 checkpoint's experts in DRAM as the original 4-bit E2M1 codes plus the E4M3 block scales
(16 values per block along K) plus the per-tensor scale (amax / denom), 4.5 bits per weight, and decodes them on the
card. The output is the indexed expert matmul `out[j] = A_j @ W[ids[j]]` for the k routed slots (ids read on the card,
trace-safe), the same contract as `moe_decode/` ExpertMM. Source: Inkling-2-Mini port (ink2 tree
`/opt/ink2/model-bsfp4`, branch `ep5/ink2-bsfp4`, `fd94cc9`), 2026-11-22. Name: "bsfp4" (Sebastian); "NVFP4" only means
the checkpoint format.

| File | Role |
|---|---|
| `kernels/emm4_dm.cpp` | both data-movement RISCs (ROLE 0 reader / ROLE 1 writer): code blocks (BT tiles x 512 B, one NOC read each, alternating RISCs, D in flight), scale page per job (prefetched one job ahead), g tile, group-split activation tiles, outputs |
| `kernels/emm4_compute.cpp` | decode (Bfp4 copy with forced exponent + SFPU LUT), scales FP8 -> bf16, group-split matmul, scale apply, column sums x g |
| `wrapper/ink_bsfp4.py` | host packing from the safetensors (gate/up de-interleave, -0 -> +0, tile and scale-page layout), tensor cache, `ExpertMM4` program descriptor |
| `tests/emm4_test.py` | real layers: PCC / rel. error per slot vs the exact fp32 dequant and vs the BF8 ExpertMM, traced timing |
| `tests/fx.py`, `fx_*.cpp` | probe: Bfp4 tiles without exponent section + `UNP0_FORCED_SHARED_EXP` |
| `tests/launch.py` | probe: traced launch cost vs number of CoreRanges (empty kernels) |

## How it works

1. **Codes as Bfp4 without exponent section.** A tile's 1024 E2M1 codes (sign + 3-bit magnitude c) are exactly a Bfp4_b
   mantissa section (512 B). The compute sets `THCON_SEC0_REG2_Force_shared_exp` + `UNP0_FORCED_SHARED_EXP = 128`
   around the copies, so the unpacker reads 512-byte pages with no exponent bytes and yields x = +-c/2 exactly
   (no exponent fix-up, contiguous blocks in L1 and DRAM). Code 8 (-0) unpacks as -inf: the packer maps it to +0.
2. **E2M1 map on the SFPU:** one `SFPLUTFP32` (6-entry FP16 table, breakpoints 0.5 1 1.5 2 3, sign retained):
   v = x on [0,2), 2x-2 on [2,3), 4x-8 above, exact. Issued through `SFPLOADMACRO` (macro 0: load into VD = LREG3,
   the LUT as instruction template on the MAD unit at +0, store at +2: the LUT has 2 cycles latency, store at +1
   gives garbage; `tests/lm.py` sweeps the bits): one issue per 32 values instead of 3.
3. **Scales applied after the matmul, not per element.** Activation tiles are built group-split: K tile t
   (u = t % 16) holds x[32t:32t+16] in row 2u cols 0-15 and x[32t+16:32t+32] in row 2u+1 cols 16-31. 16 K tiles
   (an "octet") accumulate into one DEST tile P[group, n] (32 groups x 32 n). The octet's scales are one FP8_E4M3 tile
   in the same layout (exact unpack), so Z += P * S is one SFPU MAD per element of P, 192 instr per 16 tiles.
   The column sums of Z (subvec_transp row reduction) times g (bf16 hi + lo) give row 0 of the output tile.
4. **Fidelity / operand swap (default, `INK_BSFP4_SWAP=1`):** the multiplier's phases are A_hi x B_hi (LoFi),
   + A_lo x B_hi (HiFi2), + A_hi x B_lo (HiFi3), + A_lo x B_lo (HiFi4) (measured, `tests/fidtest.py`). With the
   activations in srcB (in0) they need HiFi3 (LoFi / HiFi2 truncate their last bit: 0.45 %, sky 4/16). The default
   puts them in srcA: code and scale tiles are stored transposed (rows n), the matmul is P^T = V^T (in0, srcB) x
   X^T (in1 with the unpacker transpose, so the activation tiles stay row-built), Z^T is transposed back in DEST
   (`transpose_dest<32-bit>`) before the column sums. Exact at HiFi2 (rel err 0.17 %).

## Layout (host)

- codes: uint32 ROW_MAJOR, row = (e * NT + n) * NB + block, BT * 512 bytes; tile = codes of K rows 32kt.. x N cols
  32n.. in the Bfp4 mantissa order (face-major, low nibble first).
- scales: uint32 ROW_MAJOR, row = e * NT + n: the FP8 scale tile image up to its last used byte (rounded to 64 B),
  then a 64-byte block with g. The reader zeroes the rest of the scale tiles (stale L1 there gives 0 * NaN).
- Inputs: A rows are read as 64-byte aligned chunks into a staging buffer (A may be in DRAM). In the model, pass A in
  L1: with x in DRAM all 110 cores hit the same few DRAM banks with 64-byte reads (+30 us on gate_up).

## Shapes / numbers (Inkling-2-Mini, H 2304, I 1152, 128 experts, k 8, image 0.20.0-de59f8a, ep0 tt-metal `b570e31b8`)

| | gate_up (KT 72, NT 72) | down (KT 36, NT 72) |
|---|---|---|
| BF8 ExpertMM (64 cores) | 133.5 us | 70.8 us |
| ExpertMM4 HiFi3, A in L1 (110 cores, 11 x 10) | 100.3 us (LoFi 94.2) | 52.6 us (LoFi 49.2) |
| rel. error vs exact fp32 dequant | 0.17 % (HiFi3) | 0.17 % |
| BF8 path rel. error | 0.75-0.85 % | 0.8-0.9 % |

Model (1 p150a, device 0, INK_BSFP4=1): 52.7 -> 50.4 ms/token, sky 16/16, GSM8K-10 10/10, experts 26.0 -> 15.8 GB
(20 NVFP4 layers 575 MB each instead of 1.08 GB; the 4 MXFP8 layers stay BF8).

Per-tile compute budget (measured): SFPU LUT ~100 cycles, copy + pack ~55, matmul + scale apply ~40-55. The decode is
SFPU-bound; the DRAM stream (2 KB block reads) runs at ~390 GB/s and is not the limit.

## Optimisation log (mainline ink2 61ed4e0, device 0, traced decode; INK_BSFP4=0: 42.6 / 42.8 ms)

| Step | Unit (L0, A in L1, gate_up + down) | Model ms/token | Gates |
|---|---|---|---|
| first version (HiFi3) | 154.7 us | 40.2 / 40.7 | sky 16/16, GSM8K-10 10/10 |
| activation tiles with ~150 NOC commands (one zeroed tile + doubling copies, direct L1 rows; was 576 commands, 12 us per call), MoE norm writes x to L1 (no extra copy op) | 150.4 us | 39.9 | sky 16/16 |
| operand swap, HiFi2 exact | 144.9 us | 39.7 | sky 16/16, GSM8K-10 10/10 |
| TP support (ink_tp intermediate-dim shards, zero padding, g in its own 64-byte block: no KT % 16 constraint, KTA < KT), unpacker stall after the forced-exponent cfg writes | TP2 shard per card: gate_up 54.5 us, down 33.8 us, exact | 39.8 / 40.3 vs 43.5 / 43.0 back-to-back (host busier) = -3.2 ms | sky 16/16, GSM8K-10 10/10 |
| E2M1 LUT via SFPLOADMACRO (one issue per 32 values) | 118.3 us (TP2 shard 44 + 27, TP4 33 + 19) | device 2: 40.6 -> 39.8 (base 43.1) | sky 16/16 |
| tried, no gain: continuous block pipeline across jobs (157.7), D 4 / RB 16 (157-160), decode in bf16 DEST with 8-tile sections (+3.7 us), 88 cores (174.7) | | | |

Profile with fake reads (gate_up, 110 cores): decode 48 us (LUT 34, copy 9), matmul phase 24, fixed per call ~15
(launch ~5.5, activation tiles ~5, scales / g / outputs); the full kernel is compute-bound (compute-only 98.5 us vs
full 101.8 before the swap). A in DRAM costs +35 us (110 cores x 144 64-byte reads on few banks): give it L1.

## Status

validated (Inkling-2-Mini 1-card gates: sky 16/16, GSM8K-10 10/10; unit PCC 0.999999). Not in a default preset.

## Reuse notes / next levers

- Any NVFP4 (E2M1 + E4M3 per 16) checkpoint: reuse `pack()` with the model's row maps; MXFP4 (E8M0 per 32) would
  only change the scale tile (power-of-two scales: could even go into the Bfp exponent).
- Operand swap (V in srcB, activations in srcA: transposed code/scale tiles, row-sum final) would make HiFi2 exact
  (one phase less, ~4 us per gate_up call).
- KT % BT == 0 and BT % 4 == 0 are asserted (TP pads the down K to a multiple of 128).
- **Fixed (464dbf9): TP4 down first-call bug.** Cause: `noc_async_read_barrier_with_trid` only checks the NIU's
  per-id outstanding count, which can still read 0 for a request the NIU has not accepted yet. With short jobs (K 384:
  one block per job on one RISC) a code block was pushed before its data landed, and the compute decoded stale L1
  (the previous program's data, so a repeat of the same call looked right). Fix: plain `noc_async_read_barrier()`
  (issued vs received counters) everywhere; same speed (145.5 us per visit). Found by elimination: a delay before the
  stream or in the compute hid it; zeroing / g / scale / handshake / fidelity changes did not; a full barrier before
  each block push fixed it (0 bad of 16 calls, TP2 + TP4 shards). **The same per-id barrier pattern is in
  `moe_decode` ExpertMM v2 (`expert_mm2_*`) and its copies (ink2): check them for short jobs.**

- TP=2 (devices 0+3, default 2-cable 1x2 mesh, traced): 37.0 / 37.0 -> 35.5 / 36.1 ms/token, sky 16/16, GSM8K-10 10/10
  both (26.66 -> 27.93 tok/s). The first run right after building the TP shard caches hung once before trace capture
  (not reproduced in 6 later runs, eager or traced): run TP jobs under `timeout`.

## Where emm4x spends its time (bsfp4 S21, 23 Nov, 1 card, fused gate_up + act + down, ~96 us per call)

Measured by switching parts off (`INK_BSFP4_DEFS`, timing only), fused:
- full 96.2 us; no weight reads (`BS_FAKE`) 84; no reads + no decode (`BS_SKIP_D2`) 57; + no matmul (`BS_NO_MM`) 39.4.
- decode: the copy of the code tiles (unpack + datacopy, ~25 ns/tile) ~14 us, LUT ~5, pack ~3. Packing the decoded
  E2M1 tiles as Bfp8_b (`INK_BSFP4_DEC=bf8`, exact) is bitwise but not faster: bytes are not the limit.
- matmul ~17.6 us, scale apply ~6.7, scale convert ~2.7; ~39 us per-job framework and activation builds.
- emm4x is near balanced between DRAM (first job of each phase is DRAM-bound) and compute; the own-run read fix of the
  LM head does not pay here (2 KB pages in runs of 9 cost only ~2.5 %; `BS_JOBALT` is slower).
- `BS_IN0W` (default): the shared gate_up activation is built by the writer; the reader no longer pauses its first job
  for ~7 us of build_in0 (zeroing 147 KB): 97.8 -> 96.2 us, pipelined -0.09 ms. Bitwise incl. the first call.
- Phase 2's first activation build (~3.7 us on the reader's stream): `BS_REUSEZ` skips its zero fill (the tiles sit
  where phase 1 built its group-split activation: same data rows 2u / 2u+1, zeros elsewhere; only when KT2 <= KT1 and
  KTA2 == KT2) and `BS_IN0SPLIT` (SLOTSYNC, 1 card) lets the writer poll the slot counter and copy half the rows
  (semaphores 13 / 14): 96.1 -> 94.3 us, pipelined 15.04 -> 14.96 ms, bitwise incl. the first call.
- **S30 fix (EP=4): `BS_REUSEZ` only when every core has a phase-1 job.** With 2 slots per card (EP=4) phase 1 has
  72 pairs for 110 cores; idle cores never build the zeroed group-split activation, so phase 2's first build (no zero
  fill) ran on stale L1: inf from layer 0 on a fresh 4-card mesh. Not visible on 1 card or in tests that run the full
  call first (it leaves zeros at cb_a's address): test partial / slot calls first, on fresh L1. Confirmed by ink-ep
  (EP=4 correct with `INK_BSFP4_REUSEZ=0` and with the guard).
- **S31 K-split (experimental, default off: `INK_BSFP4_KS1=2|3|auto`, no SLOTSYNC; `bsfp4/mk_ksplit.py` post-pass).**
  Phase-1 pairs x K parts, round-robin over the cores (task v on core v % NC; owner = the last part, helpers send fp32
  Z^T partials over NOC into the owner's cb 28 + semaphore 4 + slot). A contiguous layout chained each owner to the
  previous core's last task (2-3x slower). Phase 1 bitwise vs KS = 1 on 1 card (the part sums are exact in fp32).
  One card's share: 2 slots 42.2 -> 46.2 (KS 2) / 44.8 (KS 3) us, 4 slots 67.1 -> 62.3 / 70.0: not taken.
  **Open bug: the phase-2 K-split gives wrong results in the round-robin layout** (correct in the contiguous one);
  the host forces KS2 = 1. At 2 slots reads-only 34.4 / compute-only 35.7 / full 42.2 us: the fixed skeleton
  (first-burst fill, phase barrier, phase-2 build), not the per-core imbalance, is the cost.
- `BS_ZONES`: profiler markers (job start, build, D2 / D1 / M sections); `tests/prof_emm4.py` (FUSED=1 for emm4x).
  With `BS_Q0DEEP` the zone build stalls eager calls (one RISC waits ~100 us; not without zones): time with zones off.

## emm4x vs its byte floor (bsfp4 S24, 23 Nov, merge head 1be8d0b + emm8x, device 2)

Bytes per call (8 slots): gate_up codes 21.23 MB + scales 2.88 MB (4992-B pages), down codes 10.62 MB + scales
1.70 MB (2944-B pages) = 36.4 MB. At 486 GB/s that is 74.9 us; the kernel took 94.4 us (traced, layer 7): 4.15 of the
1-card token's ms at 44 calls, ~0.8 ms over the floor.
- What the switches say (traced, fused): reads only (`BS_SKIP_D2,BS_NO_MM`) **86.4 us** (84.0 with `BS_TRIDQ` D=4),
  compute only (`BS_FAKE`) 73.1 us. The read pattern itself (2-KB code pages, one bank each, per-RISC page runs) is
  the floor at ~423-433 GB/s, the same as `rdx_bench` per-RISC runs (437-467); compute is under it with ~15 % slack.
  The remaining 6 us between full and reads-only are the first job of each phase (pipeline fill) and the tail
  (the last job's decode + matmul after its data).
- Timeline (zones): phase 1's first job took ~21 us (8 steady): the writer built the shared activation (In0w, 7.7 us)
  before reading its half of the job's code blocks. Phase 2's first down job took 9-13 us (1.8 + 2.1 steady): the
  reader's ids read, scale barrier, code reads and slot wait ran in series, ~1.5-3 us per DRAM round trip under load.
- **`BS_Q0DEEP`** (default on, 1 card; `INK_BSFP4_Q0DEEP=0` = old): job 0 of each phase issues all of the RISC's code
  blocks first, then (reader) the scale page, one barrier, the pushes, and only then the activation build / slot wait
  (an extra loop pass; slot changes later in phase 2 also build after the pushes). Phase 2 reuses phase 1's routing
  ids (same tensor, the CB is only rewound). With the phase-2 weight `INK_BSFP4_SS_R` 1.5 -> 1.2 (1.1-1.3 flat; 1.0
  and 0.8 overload the DRAM in the middle of the call: 103 us): **94.4 -> 92.4 us**, pipelined 14.22 / 14.27 ->
  14.12 / 14.11 / 14.15 ms, sky 16/16, bitwise vs the old kernel (4 routings).
- Tried, not kept: `BS_ZWR` (zero fill by local NOC writes so it does not wait on code reads) neutral; `BS_TRIDQ`
  (push waits only on the block's transaction id when a later read was issued, D - 1 blocks in flight) D=2 92.4,
  D=3 93.4, D=4 93.8, D=6 94.2: more in flight per RISC does not help once compute runs.
- Next levers: larger code pages (`INK_BSFP4_BT` must divide KT 72 and 36: 6 or 12; a new cache layout, needs disk
  space; layer 0 has a bt12 test cache) for fewer, larger DRAM requests; trimming the scale page padding (0.6 MB of the 4.6 MB per call is tile-image padding).

## BsDec: bsfp4 experts in the batched prefill (bsfp4 S23, 23 Nov)

`kernels/bsdec_dm.cpp` + `bsdec_compute.cpp` (`wrapper/ink_bsdec.py`, `BsDec(mesh)(bsw, used)`): decodes the selected
experts' bsfp4 codes into a BF8 expert stack [1, 128, K, N] (expert `used[u]` at batch position u), so the prefill's
BF8 ExpertMM runs unchanged without a second BF8 copy of the weights.
- Per job (u, nt): D2 as in emm4 (forced shared exponent + SFPU LUT -> E2M1, SWAP tiles V^T, packed bf16); the FP8 scale
  tiles transposed to S [group, n]; per K tile `Sx = Sel_{kt%16} @ S` (rows 0-15 <- group 2t, rows 16-31 <- group 2t+1,
  exact); `V = transpose(V^T)`; `W = V Sx g_hi + V Sx g_lo` (SFPU fp32); packed BF8 with `bfp8_pack_precise`.
- Bit-identical to the host BF8 rounding of the fp32 dequant and to the cached BF8 prefill stacks (`tests/test_bsdec*.py`:
  100 % equal). Without `bfp8_pack_precise` 89-91 % equal (the packer's default rounding).
- All 128 experts of a layer: gate_up 3.7 ms, down 1.9 ms. In the prefill (ink_prefill.py moe_emm, `INK_PF_BSDEC`):
  TTFT 1k 3.64-3.69 s vs 3.76 s with the BF8 stacks on the same tree.
- S27 `INK_PF_BSDEC_ONCE` (default on): one decode per visit of every expert the visit uses (gu and dn), the slot
  chunks of ExpertMM map through the stack positions; before, each 128-slot chunk decoded its own (mostly the same)
  experts again (ink2's profile: ~10 % of a 512-token chunk). 512-token chunks 2.79 -> 2.29 s (bsdec 250 -> 160 ms),
  sky gate identical (per-visit PCC 0.9990, top-1 22/24, greedy 16/16).
- S28: with `INK_PF_BSDEC_D` unset the prefill ExpertMM starts at D 8 and is rebuilt once with D 4 when its static CBs
  clash with L1 buffers (the check runs before launch; D is only the read depth). Seen when a decode-time L1 table
  (suspected: the attention band-gather table) is still placed during prefill.

## PFX: bsfp4 decode inside the prefill expert matmul (bsfp4 S40 / S41 stopped; S50 v3 on)

The idea: decode each slot's weight column in L1 (BsDec's BF8-precise decode) right inside ExpertMM v2's job, with no
1.08 GB BF8 stack write per visit. Model tree `ink_pfx.py` + `kernels/pfx_*` (v1), `pfx2_*` (v2), flags
`INK_PF_PFX` / `INK_PF_PFX2`, both default off.
- **v1** (job = (slot, N tile)) is bitwise vs BsDec + ExpertMM (unit gu / dn at 40 and 128 slots; the sky gate is
  identical).
  - Unit, 128 slots: gu 4.36 -> 3.69 ms, dn 2.69 -> 1.92 ms.
  - In the prefill (4k chunks) it is slower: 1.78 -> 1.84 s per chunk. The decode is compute-bound and repeats for
    every slot of an expert (~1.6 slots per expert at 512 tokens).
- **v2** (expert-major groups, one decode per group) is bitwise but slower still: gate_up 387 / down 324 ms per chunk,
  vs v1 267 / 163 and the stack path 167 + 154 + 103. The costs are host work per call (group table, runtime args)
  and activation reads serialised per group.
- **v3 (S50, default on for 1 card since model tree ba433f1).** `kernels/pfx3_*`, `INK_PFX_VER=3`. Not bitwise; it
  passes a tolerance gate.
  - The weights stay transposed: W^T = V^T * (S^T @ Sel^T), bf16. The scale expansion is a LoFi matmul on bf16
    scale tiles; it is exact, with 0/1 Sel and E4M3 values. FP8 tiles as a matmul operand read as zeros, so they are
    copied to bf16 first.
  - The expansion is fused with the code unpack + LUT, 2 K tiles per DEST section, so there is no cb_v round trip.
    g is applied once per output tile.
  - The matmul is out^T = W^T @ A^T (unpacker transpose of A) at HiFi3, with one transpose_dest per job.
  - DM: the codes on the reader with D = 4 in flight; A, scales, g and outputs on the writer.
  - Accuracy vs exact fp32 bsfp4 weights: 1.7e-3, against 7.9e-3 for the BF8 stack path.
  - Unit, 128 slots: gate_up ~2.4 ms (stack 4.5, v1 3.9); down ~1.1 (2.65, 1.95).
  - Prefill (128-token chunks): the expert parts drop from 435 to 293 ms per chunk, because the 160 ms BsDec is gone.
  - Gates: sky per-visit 0.9991, top-1 23/24, greedy 16/16 (final normed mean 0.9974 -> 0.9980); GSM8K-10 through
    the batched prefill 10/10.
  - Lesson: v1's "compute-bound decode" was mostly the per-K-tile transposes and the HiFi4 Sel matmul (~70 % of the
    compute in zones), not the LUT decode itself.
  - The mesh prefill keeps the stack path: its branch feeds ExpertMM with BF8 stacks.
  - S52: the multiply W^T = V^T * Sx^T moves to the FPU (`PFX3_FPUMUL`). Sx^T is packed to cb 27 and multiplied with
    a dest-reuse ELWMUL, which is exact for E2M1 x E4M3. The forced exponent stays on for the whole loop
    (`PFX3_KEEPFE`). Unit: gate_up 1.98 -> 1.88 ms, down 1.07 -> 1.00. Skip tests show the SFPU multiply was 0.7 of
    1.98 ms, and the floor without any decode math is 1.11 ms.

## ExpertMMV: M-row experts for the speculation verify pass (bsfp4 S44-S47, 23 Nov; model tree 1fade08)

`wrapper/ink_emmv.py` + `kernels/emmv_*` (+ `tests/test_emmv.py`). Call: `ExpertMMV(dev)(x, gu, dn, ids, M)`.
- Inputs: `x` [1, 1, M, H] bf16 TILE in L1, M <= 8 tokens; `ids` [1, 1, 1, 8M] uint16 RM, slot s = 8t + k.
- Outputs: `mid` [1, 8M, 1, I] and `out` [1, 8M, 1, H]. Every slot row is **bitwise** equal to the 1-token emm4x row.
- Status: tested on layers 7 and 2 at M = 1 / 2 / 4 / 8, incl. 64 distinct experts. tt-metal ep0 `b570e31b8`,
  image 0.20.0-de59f8a. bf16 decode, SWAP = 1, HiFi2. The combine is not included (per-slot output).

How it works:
- The card groups the slots: both DM RISCs build the union of experts (first-appearance order) and each expert's
  slots, then split the jobs (expert, gate/up pair or N tile) with weights WD + WR x R. All of it is device data, so
  one trace covers any routing.
- The reader streams each touched expert's codes and scales once. It also writes the compute a control page
  `[nj, R | first-of-run << 8 | last-of-run << 9]`. UNPACK reads it and passes the values to MATH and PACK through
  `ckernel::mailbox_write/read`, because a CB wait in compute is UNPACK-only.
- The compute decodes each job once (cb_dec holds the gate + up sub-jobs), then runs the M pass per routed slot with
  the 1-token instruction sequence.
- The writer builds one activation set per run of an expert on a core, i.e. all its passes. The set is reused across
  that expert's N tiles. cb_a holds ceil(M / PK) x KT tiles, reserved and pushed as one whole-ring record (no wrap).
- PK = 2 token pairs, still bitwise: two slots share one group-split activation tile (rows 16j + 2v). With SWAP the
  tokens land in face column halves of P^T, so a face-aligned sapply (`bs_sapply2`) accumulates each token into its
  own Z tile at the 1-token positions. P is a single tile, S is tile 1, Z_j are tiles 2 + j, and the finals write into
  Z_j. Half-sync DEST is enough. PK = 4 would need moves inside a face (lanes), so it is not done.

Numbers (traced, layer 7, device 2; M = 8 slot sets drawn from 28 experts, M = 4 from 19):

| M | union U | emmv (us) | M x emm4x (us) |
|---|---|---|---|
| 1 | 8 | 126 | 99 |
| 2 | 11 | 185 | 189 |
| 4 | 18 | 259-285 | 370 |
| 8 | 27 | 427-453 | 733 |
| 8 | 64 (worst case) | 772 | 733 |

It is compute-bound (zones at M = 4): decode ~40 %, M pass ~55 %, of which the matmuls are ~2/3. The weight read depth
D (2-16) changes nothing.

Lessons:
- The per-slot activation rebuild with 32-B NOC reads took 144 us per core (~42 ns per read) until the activation
  set was reused per expert run. Group the work so that small scattered copies are done once per run.
- Token packing (PK = 2) halves the matmuls but saves only ~9 % of the M pass: sapply, copies and finals stay per
  token.
- The job weights matter more than the profile suggests: WD 20 (decode = 2 slot passes) beats WD 12, by 7 %.

S48, EP shares: `kr=(k0, k1)` selects slot positions and `em=(n, c)` selects expert ownership (e % n == c, which
keeps the dedup across tokens whole). Both are bitwise vs the full call in a 1-card emulation of 2 and 4 cards. A
`_run` hook collects the launches into a MeshProgramDescriptor.

S49, fused: both phases in one program. A writer-side global barrier separates them; the CBs are drained and rewound
in between, and their capacities are a multiple of both phases' records.
- M=1 129 -> 123 us, M=2 187 -> 179, M=4 285 -> 276. Used for M <= 4.
- At M = 8 the fused program only fits L1 at RB 16 (469 us), so it stays two programs at RB 36 (454 us).
- Lesson: when the ring holds 2 records of the second phase, track the one-time zero fills per ring position, not
  per buffer index.

S51, combine in the kernel: pass `w` = [1, 1, 8M, 1] fp32 TILE (slot order) and get `y` = [1, 1, M, H] bf16 as
the third return value; rows >= M are zero.
- After the down phase: a writer barrier, then a local release to the reader.
- Per H tile (core < HT) and token, it runs exactly the decode tail's combine: TW (the weights in row 0) @ TD (the 8
  slot rows) at HiFi4, packed bf16.
- EP shares produce the own-slot partial: the other slots are zero rows with weight 0.
- Bitwise vs `ExpertMM4.fused(tail=("partial", w))` per token at M 1/2/4/8, and vs `slots=(0, 4)` for kr = (0, 4).
- Cost: +3 to +11 us (M=8: 439 -> 451 us).

S53, balanced owners: `em=(n, c, 1)`. Every core builds the full union and assigns the experts by a deterministic
greedy: the heaviest WD + WR x R first, each to the least-loaded card. So every card gets the same assignment without
any communication. Bitwise vs the full call (1-card emulation). Slowest card at M=8: 4 cards 201 -> 183 us, 2 cards
288 -> 273; at M=4 on 4 cards 158 -> 129.

Next lever: a cheaper M pass (the matmul share).

S90 / S90b (24 Nov, the union over M <= 32 rows; `tests/emmv32_test.py`, Inkling `ep5/ink-mk-bsfp4` 5651e2f):
- **Why it stopped at 8:** the activation sets were sized by M (ceil(M / PK) pass sets of KT tiles, 144 KB each:
  2.3 MB at M = 32). They are needed per *run of an expert*, though, and an expert's routed slots R_u are ~3-4 at 32
  rows.
- **Now:** sets for `EMMV_RMAX` = 8 slots per run (`INK_EMMV_RMAX`). An expert with more slots is split into runs during
  the on-card grouping (the last run of e takes the slot until it is full); each run decodes its columns again. Runs of
  one expert stay on one EP owner (the combine's own-expert test). Tables: U <= 192 runs, slots <= 256 (uint8).
- **Face fix (S90b):** token rows 16..31 sit in faces 2 / 3 (row offset (t >> 4) * 1024 + (t & 15) * 32) in the
  activation build and in the combine's y tile. The combine's weight staging needs NWT + 1 tiles.
- **Bitwise per slot** (mid, out, y) vs the same tokens as 8-row calls: M = 16 / 32, round-robin pools and a hot expert
  routed by all 32 tokens (4 runs). M <= 8 programs behave as before (RMAX = M).
- **L1:** RMAX 8 fits (the same CB footprint as M = 8 today). RMAX 12 clashes with L1 buffers (CB region to 1421 KB).
- **Traced, layer 7, device 2, M = 32 (256 slots):** 1197 / 1256 / 1344 / 1494 us at U = 30 / 50 / 70 / 90, i.e.
  39.9 / 25.1 / 19.2 / 16.6 us per unique expert. EP=2 card-0 share 769 / 825 / 912 / 1103, EP=4 529 / 543 / 624 /
  790 us. At U = 30 experts have 9 slots (split runs, re-decode).
- **Cost model:** ~2.6 us per routed slot (the M passes: matmul + block-scale apply per token pair) plus ~6 us per extra
  unique expert at fixed slots. The slot term dominates at 32 rows; it is the math (scale applied to each group's
  partial sum, one token pair per tile set), not the tables.
- The scaled-decode alternative (W' = V * S exact in bf16, all rows in one matmul) needs HiFi3 for today's accuracy and
  is not bitwise: Inkling port plan 16.12.

S91 (24 Nov, where the per-slot term goes; `megakernel/union/u3_slot.py`, Inkling `ep5/ink-mk-bsfp4` 6b422f9):
- **Ablation** (traced, layer 7, device 2, U = 60, slope M = 16 -> 32 = us per routed slot; `BS_NO_MM2` / `BS_NO_SA2`
  / `BS_SA2_EMPTY` are timing-only switches, numerics wrong): 3.51 us per slot = matmul 1.3-2.1 + sapply2 ~1.5 + rest
  0.71 (final, transposes, act, packs). The matmul is not fidelity bound (LoFi only -14 %): ~80 cycles per 32x32 tile,
  unpack / issue bound (both operands unpacked per tile, no reuse: DEST holds P, S, Z0, Z1 = the 4 fp32 tiles of half
  sync). sapply2's call overhead is ~0 (empty body = no sapply); its body is the cost.
- **Levers, bitwise, default on (`INK_EMMV_S91=0` off):** `BS_SA2_HOIST` (one scale load for both tokens of a pair),
  `BS_MMI1` (one matmul init per octet; the SFPU call leaves the matmul state). 3.35 us per slot; u2 gate bitwise OK;
  M = 32 at U = 30 / 50 / 70 / 90: 1157 / 1212 / 1297 / 1442 us (was 1197 / 1256 / 1344 / 1494), M = 8 U = 30 450
  (was 466). Zeroing P by SFPU stores costs ~0.14 us per slot (`BS_SA2_NOZ` probe).

S92 (24 Nov, packed mid / out; `megakernel/union/u4_pack.py`, Inkling `ep5/ink-mk-bsfp4` d6fb8f4):
- **Why:** mid [1, 8 M, 1, I] and out [1, 8 M, 1, H] pad every slot to a 32-row tile: 168 + 335 KB per core at
  M = 32, which blocked the 8x4 verify pass (Inkling port plan 16.13c). Their DRAM variant reads wrong rows (the 32 B
  row reads into 32 B-aligned L1 rows; BH DRAM wants 64 B alignment: diagnosis, not verified).
- **Now (`INK_EMMV_PACK=1`, default):** [1, 1, 8 M, cols], slot s = row s % 32 of row tile s / 32 (faces 2 / 3 for
  rows 16-31). The writer sends 2 x 32 B per result row; the down phase's gather and the combine read that row.
  5.2 + 10.5 KB per core at M = 32. A caller passing a per-slot-tile tensor keeps the old layout (both or none).
- **Gate:** packed == per-slot (mid, out, y) at M = 8 / 16 / 32, full card and both EP=2 shares; u2 bitwise OK.
  Time +3-7 us per call (M = 32, U = 70: 1304.5 vs 1297.4 us).

S94 / S95 (24 Nov; Inkling `ep5/ink-mk-bsfp4` 0b8659c, e1b31d0):
- **S94, default on (`INK_EMMV_S94=0` off):** sapply2 no longer zeroes P with 32 SFPU stores. P is cleared by 4
  `TT_ZEROACC(CLR_16, fp32, ..., get_dest_index_in_faces(0, f))` after a `STALLWAIT(STALL_MATH, WAIT_SFPU)`
  (`BS_SA2_NOZ` + `BS_SA2_ZA`). Bitwise; 3.47 -> 3.27 us per slot.
- **M = 32 at U = 30 / 50 / 70 / 90 with S91 + S92 + S94:** 1135 / 1185 / 1271 / 1411 us (S90: 1197 / 1256 / 1344 /
  1494). M = 8 is unchanged (454 us: not slot bound).
- **Probes:**
  - The in1 transpose of the SWAP matmul costs nothing (`BS_MMT=0`: same time).
  - The same ZEROACC in the decode emm4x (`BS_ZA`, bitwise) is neutral: 97.6 -> 97.1 us, DRAM bound at 373 GB/s.
    It stays off.
- **What is left per slot (3.26 us):** sapply2 ~1.38 (one fp32 MAD per partial-sum element, inherent while
  bitwise), matmul ~1.17 (~80 cycles per tile call, not fidelity bound), rest 0.71.
- **Not usable:**
  - An FPU eltwise path for the scale truncates P to the 19-bit src format (not bitwise).
  - tt-llk's experimental `custom_mm` (in0 of 1-8 rows, internal K loop) is LoFi only.

S97 (24 Nov, gate then up per job; Inkling `ep5/ink-mk-bsfp4` 1623f3d; `INK_EMMV_GSEQ=auto` = on above 16 rows):
- **Why:** at 8x4 (32 rows) inside the verify pass the gate_up program's CBs overflowed by 111 KB at PMAX 2. The PMAX 1
  workaround (RMAX 2: experts split into runs, re-decoded) costs +800 us per call (M = 32, U = 70: 2108 vs 1304 us).
- **Now:** per job the gate sub-job is decoded and run for all passes (rows parked in cb_gt, 2 pages per pass), then
  the up sub-job + act. cb_dec holds one sub-job: -144 KB at KT = 72.
- **Gate:** == the old order (mid, out, y) at M = 8 / 16 / 32, full card and both EP=2 shares (`u4_pack.py`
  `U4_ATTR=GSEQ`); u2 bitwise OK.
- **Cost:** +1-2.5 % kernel time (M = 32, U = 70: 1303 vs 1271 us).
- **Result:** the 8x4 verify pass fits at PMAX 2. Traced pass 105.2 ms vs 129.6 at PMAX 1 (Inkling port plan 16.18).

S98 (24 Nov): `_launch` asserts that mid / out are in L1. The per-slot DRAM path read wrong rows, and a caller default
that put out in DRAM (Inkling VerifyMS `MS_EMMV_DRAM=1`) was the whole multi-stream lossless failure at 4x4 / 8x4.
`megakernel/union/u5_rmax.py`: RMAX 2 / 4 == RMAX 8 (mid, out, y) at M = 4 / 8 / 16 / 32.

S99 (24 Nov, the per-call part; Inkling `ep5/ink-mk-bsfp4` b5dfd7e; `megakernel/union/u6_prof.py`):
- **Profile (M = 32, U = 70, device profiler per core):** gate_up program 797 us (core busy median 695, max 796),
  down + combine 484 us. Not a fixed setup cost: the decode plus the M passes, serial on the math thread.
  - Data-movement floor (`BS_NODEC` + `BS_NOPASS`, timing only): 1027 us.
  - Decode only (`BS_NOPASS`) ~= the floor (hidden); passes only (`BS_NODEC`): 1078.
  - RB 18-48 / D 2-8 change nothing at M = 32.
- **`EMMV_WPASS` (default on, `INK_EMMV_WPASS=0` off):** a job weighs WD + WR x ceil(R / PK) passes, WR 20 (was
  WR x R slots). Bitwise (same per-slot math, different core split).
  - Inkling verify pass, lossless: M = 8 40.42 -> 38.25 ms, M = 4 29.10 -> 27.99 ms; 4x4 ms_run2 +3.7 % tok/s.
  - u2 at M = 32: U = 70 1289 -> 1219, U = 90 1430 -> 1391, U = 30 / 50 +1-2.5 %. EP=4 shares at M = 32 +3 %
    (pass weights in the owner balance did not help: reverted).
- **`EMMV_TRID` (off):** the code reader with D transaction ids really in flight. The old loop's plain barrier left
  one read outstanding after the first D. It lowers the DM floor 1027 -> 940 us but costs +1.3 ms in the M = 8 pass.
