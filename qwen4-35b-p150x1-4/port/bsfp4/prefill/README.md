# PfgMM: grouped prefill expert matmul for bsfp4 MoE layers (bsfp4 PF1-PF4, 24 Nov 2026)

Inkling-2-Mini prefill (all 128 experts active per chunk). tt-metal 0.20.0-de59f8a; Inkling `ep5/ink-pf-bsfp4` 25eb75f.

- **Layout:** slots (32 token rows of one expert, sorted by expert) form groups of <= CMAX slots. A job = (group,
  column job). The bsfp4 column(s) are decoded once per job (pfx3's scaled bf16 decode) and multiplied with every slot
  of the group at HiFi3.
- **gate_up** (`act=True`): gate + up columns in one job; CSwiGLU's op sequence on the bf16-rounded rows; optional
  routing weight per row (`wt`, exact fp32).
- **down:** optional scatter of the fp32 rows to their k-major rows (`rowmap`, `ob`). `combine_k` sums the 8 k blocks
  (slice + add).
- **Job table:** one row per core [nj, meta x nj], uploaded by the host (`_call`) or built on the card. `ink_croute.py`
  / `croute_writer.cpp` with `CR_PFG` also write the row map and weights per slot row.
- **Gates** (`pfg_test.py`, `pfg_gate.py`):
  - PCC 1.000000 per phase vs PfxMM v3 + CSwiGLU;
  - 0.999996 for the fused combine;
  - full prefill logits PCC 0.9996 vs today's path, same top-1.
- **Device ms per visit:** 3.81 at 512 tokens (today 9.7), 8.98 at 2048 (today 32.5).
- **Full 1-card prefill, 1024 tokens, chunk 512:** 439 -> 505 tok/s.
- **L1:** gate_up at CMAX 4 clashes next to the decode model's resident L1; CMAX 2 fits.

## KVW: trace-safe prefill K/V cache write (bsfp4 TR3, 24 Nov 2026)
- `kvw_dm.cpp` + `ink_kvw.py`: new [1,NKV,M,128] bf16 TILE -> cache at p0.. (local ring incl. chunks > WIN and partial tiles, global), p0 / n read from a 64 B chunk-params tensor (layout in ink_kvw.py docstring), so the program is the same for every position.
- tt-metal 0.20.0-de59f8a; Inkling-2-Mini prefill (ep5/ink-pf-bsfp4tr e3a778f). Bit-exact vs the concat+copy write on 10 cases; 0.17 ms vs 0.88 ms at 9216 rows.

## Prefill kernels, 24 Nov 2026 evening (ep5/ink-pf-bsfp4tr 1e5ab19, tt-metal 0.20.0-de59f8a, 1 card)
- ARES-PF (`ink_arespf.py`, `arspf_*`, `arwpf_*`): attention-residual read for M rows: scores + softmax per row tile, then out_k = sum_s (D_hi + D_lo) @ R_s (diagonal weight tiles as hi/lo tf32 pairs: fp32-exact weights through the FPU). Matches the eager chain to 1e-5; unit 3-12x faster than the traced eager chain.
- KSUM (`ink_ksum.py`, `ksum_*`): k-sum of a k-major fp32 buffer, SFPU adds in a fixed order: bitwise equal to slice+add.
- CTLT (`ink_ctltail.py`, `ctltail_*`): x - tanh(F) x + tanh(G) mm on the SFPU in fp32, bitwise equal to ttnn tanh/addcmul.
- PfgMM PFG_SELF (`pfg_dm.cpp`): each core builds its own job row from the expert counts (start-weight partition); CRoute (`croute_writer.cpp`, CR_NOTAB) no longer builds tables. Bit-identical.
- `ink_pftrace.py`: the traced-prefill executor (PrefillT) and its memory rules (docstring); `PFT_SPLIT` per-section timing.
- Useful sfpi note: `sfpi::reinterpret` is deleted in this toolchain, use `sfpi::as<vUInt>(x)`.
- CRoute CR_COMPACT (packed id / weight rows for core 0) and PfgMM HiFi2 default + PFG_NODEC / PFG_NOMM / PFG_PAIR probes (ea5c9bf..a574ed1).
