# flash1 kernels (Qwen3.8-Flash-Next on 2 x p150a)

## gdnq_* : fused one-token GDN decode step (lever 5, `FLASH_GDNQ=1`, wrapper `../fl_gdnq.py`)

- **Source:** copied from `/opt/ep2/src/models/demos/blackhole/qwen36/kernels/gdnq_*` (branch `ep2/qwen38`, `556d3b1`,
  the v1 kernel = library `tt-kernels/gdn_decode/qwen38/gdnq_*` v1 without the later ablation defines), derived from the
  Episode 0 Drama 3 `gdn_decode3`.
- **flash1 change:** `gdnq_compute.cpp` `#ifdef GDNQ_SIGMOID_GATE` -> the output gate is `sigmoid(z)` instead of
  `silu(z)`. **Pitfall:** Flash-Next's config has `output_gate_type: "sigmoid"` (reference `Qwen4ExpTextRMSNormGated`,
  activation = `output_gate_type or hidden_act`); Qwen 3.8 27B uses silu. With silu the state and conv match the op
  chain exactly but the output does not (PCC ~0.7 before o_proj, decode garbage, KL ~11). The wrapper sets the define
  from `flash_cfg.GATE_TYPE`; `flash_card.py` patches the op chain's `rms_norm_gated_ttnn` the same way.
- **Contract (per card):** 8 key / 24 value heads x 128, conv 4; input row `[q | k | v | z | a | b | pad]`
  (5120 + 3072 + 64 columns, from three in-projections + one concat; a/b projection padded to 64 columns, exact for
  bf8); `ZT0 = 160`, `ACOL = 8192`, `BCOL = 8216`, `CMODE = 2` (our one-tensor conv history `[1, 3, 5120]` bf16 TILE),
  recurrent state `[1, 24, 128, 128]` bf16 (`STF32 = 0`; fp32 works too). B = 1 per call: the verify rows are
  consecutive tokens of one sequence, so the kernel runs once per row and the state after each row is copied to the
  rollback snapshots. Output `[1, 1, 3072]` bf16 in L1, then o_proj.
- **tt-metal:** the ep0 build `/opt/ep0/tt-metal` (`b570e31b8`, base `70222e90`) inside image `0.20.0-de59f8a-03fa3af`;
  compiles unchanged.
- **Validation:** `t_gdnq.py` (s97: state PCC 0.99996, conv exact, R = 3 in one call bit-identical to 3 x R = 1;
  traced GDN mixer 0.53 -> 0.26 ms for 1 row, 1.10 -> 0.41 ms for 3 rows); `t_gdnq2.py` (s101, sigmoid gate, real
  prefilled state, 16 decode steps vs the op chain: logits PCC 0.998-0.9998, KL <= 0.004, top-1 same every step;
  per layer 0.99997). Not bit-identical to the op chain (fp32 conv sums and gates, no +-1e4 clip). Gates: see the
  commit that turns it on.
