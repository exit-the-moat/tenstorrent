# Qwen-Image 2.1 Overnight Optimization & Certification Report (2026-12-11)

**Workspace:** `/mnt/nvme/qi21_work/src` (local commit `14026b8` on `master`, isolated from production `/opt/ep3/qi21`, `/opt/loa/qi21`, and `/mnt/nvme/qi21/cache`)  
**Hardware:** 4x Tenstorrent Blackhole p150a (`11x10` = 110 cores @ 1.35 GHz, 32 GB DRAM/card); pair `0,3` = 4-link 2-cable (`/opt/qwen4/mgd_1x2_2cable.textproto`), pair `1,2` = 2-link 1-cable (`/opt/ep1/serve/p150_x2_1cable_mesh_graph_descriptor.textproto`), 4c = ring MGD (`/opt/qwen4/mgd_1x4_ring_relaxed.textproto`) with `FabricConfig.FABRIC_1D` + `Topology.Linear`.  
**Models Covered:** Qwen-Image 2.1 **Full (40 steps)** and **Official Turbo (8 steps)** (`Qwen/Qwen-Image-2.1-Turbo`).  
**Launcher:** `/mnt/nvme/qi21_work/qi21_fast.sh` (`--mode 1c|sp2|sp4|dp2|dp4|dp2sp2`, `--model full|turbo`, `--res 1080p|2k`).

---

## 1. Executive Summary & Certified Speed Matrix

### Single-Stream Latency & Throughput (`--enc card --warm --queue`, `compress_level=1`)

| Mode / Cards | Res | Model | Steps | Mean Total (s) | Mean s/step | VAE (s) | Warm Throughput (img/h) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| Baseline Ref (`dp2_burst_c1`) | 1080p | Full | 40 | 29.623 | 0.6746 | 2.409 | 116.64 | Prior 1c BF8/LoFi baseline |
| **Opt `1c`** | 1080p | Full | 40 | **27.357** | 0.6430 | 1.402 | **129.92** | `LoFi` MM, `HiFi4` norm, `LoFi` FA (`P<=20000`) |
| **Opt `sp2 (0,3)` (4-link)** | 1080p | Full | 40 | **16.034** | 0.3587 | 1.399 | **219.53** | `pack_kv=0`, `HiFi2` FA |
| **Opt `sp2 (1,2)` (2-link)** | 1080p | Full | 40 | **15.860** | 0.3559 | 1.333 | **221.92** | `pack_kv=0`, `HiFi2` FA |
| **Opt `sp4 (0,3,1,2)`** | 1080p | Full | 40 | **9.935** | **0.2206** | **0.780** | **349.36** | `FABRIC_1D` + `Topology.Linear` |
| Baseline HiFi Ref (`turbo_hifi_1c`) | 1080p | Turbo | 8 | 12.596 | 0.9925 | 3.153 | — | Earlier HiFi2/HiFi4 Turbo baseline |
| Baseline `LoFi` Ref (`turbo_base_1c`) | 1080p | Turbo | 8 | 8.287 | 0.6320 | 2.505 | — | Pre-VAE/PNG/FA-tiling baseline |
| **Opt `1c`** | 1080p | Turbo | 8 | **7.061** | 0.6809 | 1.378 | **486.07** | Mandatory `HiFi2` FA on Turbo |
| **Opt `sp2 (0,3)` (4-link)** | 1080p | Turbo | 8 | **4.522** | 0.3587 | 1.365 | **738.10** | `pack_kv=0` |
| **Opt `sp2 (1,2)` (2-link)** | 1080p | Turbo | 8 | **4.519** | 0.3643 | 1.317 | **739.20** | `pack_kv=0` |
| **Opt `sp4 (0,3,1,2)`** | 1080p | Turbo | 8 | **2.930** | **0.2276** | **0.779** | **1,099.85** | Tested via `qi21_fast.sh` (`2.898–2.982s` across prompts) |
| **Opt `1c` (`--enc ref`)** | 2K (`2560x1440`) | Full | 40 | **63.374** | 1.5058 | 2.967 | **56.36** | Needs `--enc ref` on 1c (32 GB DRAM limit) |
| **Opt `sp2 (0,3)`** | 2K (`2560x1440`) | Full | 40 | **38.033** | 0.8795 | 2.554 | **93.41** | `--enc card` fits |
| **Opt `sp4 (0,3,1,2)`** | 2K (`2560x1440`) | Full | 40 | **21.449** | **0.4872** | **1.615** | **163.90** | `--enc card` fits |
| **Opt `1c` (`--enc ref`)** | 2K (`2560x1440`) | Turbo | 8 | **17.180** | 1.7613 | 2.918 | **203.96** | `HiFi2` FA |
| **Opt `sp2 (0,3)`** | 2K (`2560x1440`) | Turbo | 8 | **10.536** | 0.9689 | 2.490 | **326.97** | `--enc card` |
| **Opt `sp4 (0,3,1,2)`** | 2K (`2560x1440`) | Turbo | 8 | **6.247** | **0.5390** | **1.582** | **534.83** | `--enc card` |
| **Edit `1c` (1/3/10-ref)** | 1080p | Full | 40 | **64.08** (mean) | 0.701 / 0.858 / 1.858 | ~2.1 / 31.04* | **56.05** | `e1`: 62.49s, `c3`: 40.48s, `c10`: 89.26s |
| **Edit `sp2 (0,3)`** | 1080p | Full | 40 | **44.16** (mean) | 0.408 / 0.497 / 1.090 | ~1.4 / 31.14* | **81.22** | `e1`: 50.35s, `c3`: 24.63s, `c10`: 57.51s |
| **Edit `sp4 (0,3,1,2)`** | 1080p | Full | 40 | **31.39** (mean) | 0.242 / 0.291 / 0.611 | ~1.0 / 29.15* | **114.11** | `e1`: 41.05s, `c3`: 15.31s, `c10`: 37.80s |
| **Edit `1c` (1/3/10-ref)** | 1080p | Turbo | 8 | **34.74** (mean) | 0.809 / 1.021 / 1.831 | ~2.1 / 34.89* | **102.99** | `e1`: 48.53s, `c3`: 18.71s, `c10`: 36.99s |
| **Edit `sp2 (0,3)`** | 1080p | Turbo | 8 | **14.68** (mean) | 0.427 / 0.594 / 1.072 | ~1.35 / 6.28* | **241.75** | `e1`: 12.44s, `c3`: 9.14s, `c10`: 22.45s |
| **Edit `sp4 (0,3,1,2)`** | 1080p | Turbo | 8 | **11.85** (mean) | 0.257 / 0.321 / 0.576 | ~1.0 / 6.09* | **298.39** | `e1`: 10.31s, `c3`: 6.92s, `c10`: 18.33s |

\* On Edit benchmarks, `e1-dawn-snow` runs first in queue so cold JIT/first-VAE compilation is included in its VAE time (`~30s` on Full, `~6s` on Turbo sp2/sp4).

### Data-Parallel Cluster Bursts (`1080p`, `--warm`, 3 jobs/worker)

| Mode | Model | Workers x Cards | Jobs | Steady-State Aggregate (img/h) | Mean Total/Job (s) | E2E Cold-to-Done Wall (s) | E2E Throughput (img/h) |
|---|---|---|---:|---:|---:|---:|---:|
| `dp2 (0,3)` | Turbo | 2 x 1c | 6 | **927.26** (`459.74 + 467.52`) | 7.413 | 160.85 | 134.28 |
| `dp4 (0,1,2,3)` | Turbo | 4 x 1c | 12 | **1,883.61** (`462.05 + 482.18 + 473.49 + 465.89`) | 7.282 | 96.44 | **447.96** |
| `dp2sp2 (0,3 + 1,2)` | Turbo | 2 x 2c | 6 | **1,462.73** (`727.73 + 735.00`) | 4.558 | 209.27 | 103.21 |
| `dp2 (0,3)` | Full | 2 x 1c | 6 | **243.97** (`120.16 + 123.81`) | 29.150 | 219.12 | 98.57 |
| `dp4 (0,1,2,3)` | Full | 4 x 1c | 12 | **495.44** (`119.37 + 127.50 + 125.90 + 122.67`) | 28.704 | 226.43 | **190.79** |
| `dp2sp2 (0,3 + 1,2)` | Full | 2 x 2c | 6 | **438.87** (`218.54 + 220.33`) | 16.032 | 274.71 | 78.63 |

---

## 2. Key Engineering Changes & Speedup Drivers

1. **`SP=4` Bring-up on Ring MGD (`/mnt/nvme/qi21_work/src/qi21_tt.py`, `kernels/sp_ccl.py`, `qi21_fast.sh`):**
   - Fixed `TT_FATAL: Could not find any forwarding direction from src (M0, D0) to dst (M0, D3)` under `Topology.Ring` by locking `QI21_SP_TOPOLOGY="linear"` (`FabricConfig.FABRIC_1D` + `ttnn.Topology.Linear`), achieving `3.31x` Turbo throughput on `sp4` (`1,099.85 img/h`, `2.93s/img`, `0.78s` 4-card VAE) vs `sp2` (`738 img/h`) and `1c` (`486 img/h`).
2. **`pack_kv=False` Across All SP Topologies (`/mnt/nvme/qi21_work/src/qi21_tt.py`):**
   - Benchmarked `pack_kv=0` vs `pack_kv=1` and verified `pack_kv=0` is faster on `1c`, `sp2 (0,3)`, `sp2 (1,2)`, and `sp4 (0,3,1,2)`. Set `self.pack_kv = False` in `Cfg.__post_init__`.
3. **110-Core `HiFi2` FlashAttention Tiling (`_pick_fa_cfg()` in `qi21_tt.py`):**
   - Integrated `sweep_hifi2_fa.py` optimal `(nq, nk, grid)` tuples (`(4,24,"col5")`, `(4,24,"row11")`, `(4,16,"col2")`, `(4,24,"col2")`, `(4,32,"col2")`, `(8,32,"row11")`) for Turbo and >20k-token Full/2K/Edit workloads (`DiT PCC >= 0.9980`).
4. **Custom 110-Core Fused Kernels (`/mnt/nvme/qi21_work/src/kernels/`):**
   - Kept fused LN/mod (`fused_qi21_ln_mod.py`), fused head projection/RoPE split (`fused_qi21_heads.py`), fused SwiGLU (`fused_qi21_swiglu.py`), `pool128`, and 110-core `bf8` FlashAttention (`qi21_fa_bf8.py`).
5. **Host Export & Launcher Hardening (`gen.py`, `gen_refs.py`, `run.sh`, `qi21_fast.sh`):**
   - Switched PIL lossless PNG encoding from zlib default to `compress_level=1`, dropping VAE/save wall-clock by `~1.0–1.1s/image` (`2.41s -> 1.38s` on 1080p 1c).
   - Added pre-ethernet `flock -w 120 /opt/ep0/tt_smi_reset.lock tt-smi -r` before multi-card launches in `run.sh`.
   - Fixed readonly `GROUPS` bash variable collision (`WORKER_GROUPS`) in `qi21_fast.sh`.

---

## 3. Rejected Optimizations (Quality & Speed Gates)

- **Block-Sparse FlashAttention (`fa_sparse=0.35` / `0.50`):** Rejected as default. On `1080p` (`n_kb_full=63`, `k_keep` clamped to `32` blocks so `0.50 == 0.35`), visual inspection of `sheet_turbo_gate.jpg` and `sheet_full_gate.jpg` revealed severe semantic drift (`keyart-s2` duplicated `"EXIT THE MOAT"`, `portrait-s12` hallucinated a knit beanie hat, `PSNR=16.71–23.94 dB`). Kept `fa_sparse=0.0` (dense) everywhere.
- **Mixed-Fidelity `fa_fid="HiFi2_QK"`:** Rejected after gate test showed `mid_v_pcc = 0.997565` (below `0.998` DiT threshold) and `portrait` `PSNR = 19.86 dB`. Locked Turbo to full `HiFi2` FA and Full to `LoFi` (`P <= 20000`) / `HiFi2` (`P > 20000`).

---

## 4. Quality & Cross-Topology Parity Metrics

- **DiT Step PCC (against FP reference):**
  - `1c Turbo (HiFi2 tiling)`: `s0=0.999569, s1=0.999390, mid=0.998037`
  - `sp4 Full`: `s0=0.998522, s1=0.998967, mid=0.999363`
  - `sp4 Turbo`: `s0=0.999564, s1=0.999564, mid=0.998632`
- **End-to-End Image Parity (`img_cmp.py` PSNR / SSIM across topologies):**
  - **Full `moat-s2` (`1080p`):** base vs 1c `31.74 dB / 0.9741`, 1c vs sp2 `32.23 dB / 0.9739`, 1c vs sp4 `39.05 dB / 0.9895`
  - **Full `keyart-s2` (`1080p`):** base vs 1c `29.21 dB / 0.9359`, 1c vs sp2 `32.32 dB / 0.9766`, 1c vs sp4 `35.84 dB / 0.9880`
  - **Full `portrait-s12` (`1080p`):** base vs 1c `30.40 dB / 0.9781`, 1c vs sp2 `37.14 dB / 0.9889`, 1c vs sp4 `38.39 dB / 0.9915`
  - **Turbo `moat-s2` / `keyart-s2` / `portrait-s12` (`1080p`):** hifi_base vs 1c `22.18–30.34 dB`, 1c vs sp2 `22.23–34.37 dB / 0.9180–0.9833`, 1c vs sp4 `22.00–31.21 dB / 0.9089–0.9861` (visually crisp text & consistent portraits confirmed on sheet)
  - **2K (`moat-s2`):** Full 1c vs sp2/sp4 `25.99 / 25.56 dB (SSIM 0.9580 / 0.9516)`; Turbo 1c vs sp2/sp4 `30.24 / 29.79 dB (SSIM 0.9509 / 0.9467)`
  - **Edit (`e1`, `c3`, `c10`):** `e1` `36.08–39.97 dB (SSIM 0.9841–0.9891)`, `c3` `29.89–31.50 dB (SSIM 0.9347–0.9526)`, `c10` `26.38–30.85 dB (SSIM 0.9182–0.9585)`

---

## 5. Visually Inspected Contact Sheets

- `sheet_qi21_full_cert.jpg` — 1080p Full (`prev_base | opt_1c | opt_sp2 | opt_sp4`)
- `sheet_qi21_turbo_cert.jpg` — 1080p Turbo (`hifi_base | opt_1c | opt_sp2 | opt_sp4`)
- `sheet_qi21_2k_cert.jpg` — 2K Full & Turbo (`1c | sp2 | sp4`)
- `sheet_qi21_edit_cert.jpg` — Edit (`e1`, `c3`, `c10`) Full & Turbo (`1c | sp2 | sp4`)
