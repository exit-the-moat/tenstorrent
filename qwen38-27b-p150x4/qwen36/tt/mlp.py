# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SwiGLU MLP: down(silu(gate(x)) * up(x)).

9B (single device): dense matmuls, full weights.
27B TP (1,4 mesh): w1/w3 column-parallel, w2 row-parallel; tt_all_reduce
reduce-scatters on meshes with a dim-1 shape (e.g. P150x4), fracturing hidden.
"""
import os
from dataclasses import dataclass

import ttnn
import os as _os_ep1  # ep1 patch
_W8 = ttnn.bfloat4_b if _os_ep1.environ.get("QWEN36_NAIVE_BF4") == "1" else ttnn.bfloat8_b  # ep1 naive BF4



@dataclass(frozen=True)
class MLPWeights:
    w1: ttnn.Tensor  # gate_proj [in, out], bfloat4_b
    w2: ttnn.Tensor  # down_proj [in, out], bfloat8_b
    w3: ttnn.Tensor  # up_proj [in, out], bfloat4_b
    w_gate_up: ttnn.Tensor = None  # TP prefill: tile-pair-interleaved packed [gate|up] for fused-swiglu AGMM


def _build_gate_up(gate_w, up_w, mesh, tp, cache_path):
    """Packed [gate|up] weight for all_gather_swiglu_prefill: prepare_for_fused_swiglu tile-pair
    interleave, then column-parallel shard on the 2N dim so each device holds its interleaved slice.

    ep2 r64w QWEN36_PF_RING_ONLY=1: each half is zero-padded to the ring's npad (N rounded up to whole ring
    tiles, the same padding the prefetcher's copy carries), so the packed SwiGLU output is npad wide and the
    ring w2 reads it through its zero K rows (SiLU(0)*0 = 0 exactly, the zero rows add nothing in fp32 acc)."""
    import math

    import torch

    from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

    gk = gate_w.to(torch.bfloat16).T.contiguous()  # [K=dim, N=hidden]
    uk = up_w.to(torch.bfloat16).T.contiguous()
    if os.environ.get("QWEN36_PF_RING_ONLY") == "1" and os.environ.get("QWEN36_PF") == "1":
        ring = 8 * int(os.environ.get("QWEN36_PF_RPB", "5"))
        # r64a patch 17: pad PER DEVICE (each device's w2 ring shard has its zero K rows at the end of ITS block);
        # a global pad of the full width shifts device 1's columns against its w2 rows (same total width).
        nd = gk.shape[1] // tp
        npad_d = math.ceil(nd / 32 / ring) * ring * 32
        if npad_d != nd:
            _K = gk.shape[0]
            gk = torch.nn.functional.pad(gk.reshape(_K, tp, nd), (0, npad_d - nd)).reshape(_K, tp * npad_d)
            uk = torch.nn.functional.pad(uk.reshape(_K, tp, nd), (0, npad_d - nd)).reshape(_K, tp * npad_d)
            cache_path = (cache_path + ".ring2") if cache_path else cache_path  # not the unpadded / old ring cache
    packed = torch.cat([gk, uk], dim=-1)  # [dim, 2*hidden], gate first
    il = prepare_for_fused_swiglu(packed, ndev=tp, gate_is_first=True)  # [dim, 2*hidden]
    return ttnn.as_tensor(
        il,
        dtype=ttnn.bfloat4_b,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def load_mlp_weights(mesh_device, state_dict, tensor_cache_path=None, args=None) -> MLPWeights:
    """Per-layer MLP state: gate_proj, down_proj, up_proj weights."""
    tp = getattr(args, "num_devices", 1) if args is not None else 1

    if tp > 1 or os.environ.get("QWEN36_TP1") == "1":  # df1c QWEN36_TP1
        # TP: w1/w3 column-parallel (shard out dim), w2 row-parallel (shard in dim).
        # DRAM-sharded memcfgs from args.
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        # w1/w3 DRAM-WIDTH_SHARDED for decode (M=1 tile, ~+10% tok/s); w2 interleaved.
        # Cache uses `.dramshard` suffix — layout incompatible with interleaved cache
        # (as_tensor ignores requested memcfg on reload). Fallback if memcfgs absent.
        # 1D-decode (default) uses interleaved weights (its mcast decode matmul needs them).
        dram_sharded = (
            args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not getattr(args, "mlp_1d_decode", False)
        )

        def cache(name, tag=""):
            return str(tensor_cache_path / f"mlp.{name}.weight{tag}.tp") if tensor_cache_path else None

        # Prefill-only packed [gate|up] AGMM weight (decode keeps w1/w3; extra DRAM ~w1+w3/layer).
        wgu = (
            _build_gate_up(
                state_dict["gate_proj.weight"],
                state_dict["up_proj.weight"],
                mesh_device,
                tp,
                cache("gate_up", ".swiglu"),
            )
            if tpc.mlp_gateup_agmm_enabled(tp)
            else None
        )

        if dram_sharded:
            return MLPWeights(
                w1=tpc.shard_w(
                    state_dict["gate_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w1_weight_memcfg,
                    cache_path=cache("gate_proj", ".dramshard"),
                    dtype=ttnn.bfloat4_b,
                ),
                w3=tpc.shard_w(
                    state_dict["up_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w3_weight_memcfg,
                    cache_path=cache("up_proj", ".dramshard"),
                    dtype=ttnn.bfloat4_b,
                ),
                w2=tpc.shard_w(
                    state_dict["down_proj.weight"],
                    mesh_device,
                    dim=0,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    cache_path=cache("down_proj"),
                    dtype=_W8,
                ),
                w_gate_up=wgu,
            )

        # Default: INTERLEAVED DRAM shards; ttnn.linear works for decode and prefill.
        return MLPWeights(
            w1=tpc.shard_w(
                state_dict["gate_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("gate_proj"),
                dtype=ttnn.bfloat4_b,
            ),
            w3=tpc.shard_w(
                state_dict["up_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("up_proj"),
                dtype=ttnn.bfloat4_b,
            ),
            w2=tpc.shard_w(
                state_dict["down_proj.weight"],
                mesh_device,
                dim=0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("down_proj"),
                dtype=_W8,
            ),
            w_gate_up=wgu,
        )

    def load(name, dtype):
        t = state_dict[f"{name}.weight"].T.contiguous()  # [in, out] for ttnn.linear
        return ttnn.as_tensor(
            t,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=(tensor_cache_path / f"mlp.{name}.weight") if tensor_cache_path else None,
        )

    # gate/up: bfloat4_b (bandwidth); down: bfloat8_b (accuracy).
    return MLPWeights(
        w1=load("gate_proj", ttnn.bfloat4_b),
        w2=load("down_proj", _W8),
        w3=load("up_proj", ttnn.bfloat4_b),
    )


class Qwen36MLP:
    """SwiGLU feed-forward network for Qwen3.5."""

    def __init__(self, mesh_device, state_dict, tensor_cache_path=None, args=None, tt_ccl=None):
        self.device = mesh_device
        self.args = args
        self.tt_ccl = tt_ccl
        self.num_devices = getattr(args, "num_devices", 1) if args is not None else 1
        self.tp = self.num_devices > 1 or os.environ.get("QWEN36_TP1") == "1"  # df1c QWEN36_TP1
        # 1D-decode (default): small-grid 1D matmuls beat the ~80-core DRAM-sharded grid on the
        # bandwidth-bound skinny decode MLP matmuls (see test_mlp_matmul_sweep). Forces interleaved weights.
        self._mlp_1d_decode = args is not None and getattr(args, "mlp_1d_decode", False)
        # Match load_mlp_weights dram_sharded condition for layout consistency.
        self._dram_sharded = (
            self.tp
            and args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not self._mlp_1d_decode
        )
        # Prefill fused-swiglu AGMM (ff_norm skips its AG; layer.py sets _fuse_ff_agmm to match).
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        self._fuse_gateup_agmm = tpc.mlp_gateup_agmm_enabled(self.num_devices)
        self.weights = load_mlp_weights(mesh_device, state_dict, tensor_cache_path, args=args)
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        # fuse_swiglu AGMM: fp32 acc (subblock_w=4) to match GDN/attn in-proj.
        self.compute_kernel_config_agmm = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
        )

    def forward(self, x):
        if self.tp:
            # ep5 tp4 QWEN36_ROWSPLIT (default 2048): a longer prefill segment (the 4096 pair bucket) runs the MLP per
            # row block with the 2048-row programs (they fit L1; row blocks are exact)
            _rs = int(os.environ.get("QWEN36_ROWSPLIT", "2048"))
            from models.demos.blackhole.qwen36.tt import tp_common as _tpc

            if _rs and int(x.shape[-2]) > _rs and _tpc.prefill_rows(x.shape[-2], "mlp.rowsplit"):
                sh = list(x.shape)
                outs = []
                for r0 in range(0, sh[-2], _rs):
                    xs = ttnn.slice(x, [0] * (len(sh) - 2) + [r0, 0], sh[:-2] + [min(sh[-2], r0 + _rs), sh[-1]],
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    outs.append(self._forward_tp(xs))
                out = ttnn.concat(outs, dim=len(sh) - 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for o in outs:
                    ttnn.deallocate(o)
                return out
            return self._forward_tp(x)
        w = self.weights
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config
        mc = ttnn.L1_MEMORY_CONFIG if T <= 512 else ttnn.DRAM_MEMORY_CONFIG
        w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
        w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
        hidden = ttnn.mul(w1_out, w3_out, memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        down_pc = None
        if (
            T > 1
            and getattr(self.args, "prefill_progcfg", None) is not None
            and os.environ.get("QWEN9B_MLP_DOWN_AUTO") != "1"
        ):
            down_pc = self.args.prefill_progcfg(T, hidden.shape[-1], w.w2.shape[-1])
        output = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc, program_config=down_pc)
        ttnn.deallocate(hidden)
        return output

    def _forward_tp(self, x):
        """TP forward: replicated input; reduce-scatter output fractured on hidden dim."""
        from models.demos.blackhole.qwen36.tt import tp_common as tpc
        from models.tt_transformers.tt.ccl import tt_all_reduce

        w = self.weights
        args = self.args
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config

        mc = ttnn.DRAM_MEMORY_CONFIG
        _silu_fused = False
        _unpad = None
        # Prefill: x is K-sharded (ff_norm skipped AG); fused AG + [gate|up] + SwiGLU
        _fused_gu = self._fuse_gateup_agmm and tpc.prefill_rows(x.shape[-2], "mlp.gateup.agmm") and w.w_gate_up is not None
        if os.environ.get("R64Y_DBG") == "1" and tpc.prefill_rows(x.shape[-2], "r64z.dbg2"):
            print(f"R64Z_GU M={x.shape[-2]} fused_gu={_fused_gu} x={tuple(x.shape)}"
                  f" wgu={None if w.w_gate_up is None else tuple(w.w_gate_up.shape)} w1={tuple(w.w1.shape)}", flush=True)
        if _fused_gu:
            hidden = tpc.all_gather_swiglu_prefill(
                x, w.w_gate_up, self.tt_ccl, self.compute_kernel_config_agmm, args.ccl_topology()
            )
            _silu_fused = True
        elif getattr(self, "_dram_sharded", False) and tpc.decode_rows(x.shape[-2], "mlp.gateup.dramsharded"):
            # DRAM-WIDTH_SHARDED w1/w3 decode (M=1 tile). Prefill uses fused AGMM above.
            x_sh = ttnn.to_memory_config(x, args.act_shard_hidden)
            w1_out = ttnn.linear(
                x_sh,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_sh,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_sh)
            # Keep gate/up in L1 for mul → w2 (avoid L1→DRAM→L1).
            w1_out = ttnn.to_memory_config(w1_out, ttnn.L1_MEMORY_CONFIG)
            w3_out = ttnn.to_memory_config(w3_out, ttnn.L1_MEMORY_CONFIG)
        elif self._mlp_1d_decode and tpc.decode_rows(x.shape[-2], "mlp.gateup.1d"):
            # 1D mcast decode matmuls on a small explicit grid, silu fused in the w1 progcfg.
            # mcast_in0 needs interleaved in0, but ff-norm hands us a width-shard -> interleave first.
            x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            w1_out = ttnn.linear(
                x_il,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.decode_1d_progcfg("w1", x.shape[-2]),
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_il,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.decode_1d_progcfg("w3", x.shape[-2]),
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_il)
            _silu_fused = True
            # ep2 QWEN36_PF_MLP_WIDE=1: the prefetched gate / up outputs stay N-padded (zero columns; SiLU(0) * 0 = 0)
            # and w2 reads them with zero K rows. In a frame that does not prefetch (the skipped eager frame), pad
            # them the same way so the mul is compiled with the shape the decode trace sees, then slice back for the
            # plain w2.
            if os.environ.get("QWEN36_PF_MLP_WIDE") == "1":
                from models.demos.blackhole.qwen36.tt import weight_prefetch as _wp

                _wn = _wp.wide_n(self.device, w.w1)
                if _wn is not None and w1_out.shape[-1] != _wn:
                    _unpad = w1_out.shape[-1]
                    _pd = [(0, 0)] * (len(w1_out.shape) - 1) + [(0, _wn - _unpad)]
                    w1_p = ttnn.pad(w1_out, padding=_pd, value=0.0)
                    w3_p = ttnn.pad(w3_out, padding=_pd, value=0.0)
                    ttnn.deallocate(w1_out)
                    ttnn.deallocate(w3_out)
                    w1_out, w3_out = w1_p, w3_p
        elif tpc.prefill_rows(x.shape[-2], "mlp.gateup.onecopy") and os.environ.get("QWEN36_MLP_ONECOPY") == "1" and self.tp:
            # t2 one copy: prefill gate/up from the decode copies w1/w3 (x already gathered by ff_norm) with the same
            # minimal_matmul kernel the packed AGMM uses (SiLU fused into gate), then gate*up below.
            from models.demos.blackhole.qwen36.tt import tp_common as tpc

            _g = [int(t) for t in os.environ.get("QWEN36_ONECOPY_GRID", "11,10").split(",")]
            _cfg = ttnn.MinimalMatmulConfig(
                M_block_size=int(os.environ.get("QWEN36_ONECOPY_MB", "8")),
                K_block_size=tpc.agmm_k_block_size(x.shape[-1]),
                N_block_size=int(os.environ.get("QWEN36_ONECOPY_NB", "8")),
                subblock_h=1,
                subblock_w=4,
                compute_with_storage_grid_size=ttnn.CoreCoord(_g[0], _g[1]),
            )
            x4 = ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))
            w1_out = ttnn.experimental.minimal_matmul(
                x4, w.w1, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU), config=_cfg,
                compute_kernel_config=self.compute_kernel_config_agmm, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
            )
            w3_out = ttnn.experimental.minimal_matmul(
                x4, w.w3, config=_cfg, compute_kernel_config=self.compute_kernel_config_agmm,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16,
            )
            _silu_fused = True
        elif tpc.prefill_rows(x.shape[-2], "mlp.gateup.plain"):
            # Prefill (M>1 tile, compute-bound): FPU-tuned 2D config (grid width -> 1x4 subblock,
            # in0_block_w=4) beats ttnn-auto's 1x1 stall ~2.7x (test_mlp_matmul_sweep_prefill). SILU fused.
            seq = x.shape[-2]
            # max_cols = device worker-grid width (11 on BH): wide grid (gate/up -> 9x10) vs old 8-wide.
            _gw = getattr(args, "decode_grid_w", 8)
            # TP-selected prefill tuning; absent (single-device 9B) => frozen TP=4 behavior.
            pc_gate = tpc.ring_prefill_mlp_progcfg(
                w.w1, seq, args.dim, w.w1.shape[-1], fused_activation=ttnn.UnaryOpType.SILU, max_cols=_gw,
                tuning=getattr(args, "prefill_tuning", None),
            )
            pc_up = tpc.ring_prefill_mlp_progcfg(
                w.w3, seq, args.dim, w.w3.shape[-1], max_cols=_gw, tuning=getattr(args, "prefill_tuning", None)
            )
            if os.environ.get("R64Y_DBG") == "1" and not getattr(self, "_r64z_dbg", False):
                self._r64z_dbg = True
                print(f"R64Z_MLP x={tuple(x.shape)} w1={tuple(w.w1.shape)} w3={tuple(w.w3.shape)}"
                      f" w2={tuple(w.w2.shape)} ring1={bool(tpc._is_ring_weight(w.w1))} ring2={bool(tpc._is_ring_weight(w.w2))}"
                      f" pc_gate={[pc_gate.compute_with_storage_grid_size.x, pc_gate.compute_with_storage_grid_size.y, pc_gate.per_core_N, pc_gate.in0_block_w]}"
                      f" pc_up={[pc_up.compute_with_storage_grid_size.x, pc_up.compute_with_storage_grid_size.y, pc_up.per_core_N, pc_up.in0_block_w]}", flush=True)
            # L1 output (gate/up outputs; down output via mc_out below): +FPU, avoids the DRAM round-trip
            # (test_mlp_matmul_sweep_prefill *_outL1). The [seq,N] tensors fit L1 at the prefill chunk.
            # t2 QWEN36_MLP_ONECOPY=1 (TP, no packed copy): the [seq, N/tp] outputs go to DRAM (L1 clashes with the
            # matmul circular buffers at seq 2048).
            _gu_mc = ttnn.DRAM_MEMORY_CONFIG if os.environ.get("QWEN36_MLP_ONECOPY") == "1" else ttnn.L1_MEMORY_CONFIG
            w1_out = ttnn.linear(x, w.w1, compute_kernel_config=ckc, program_config=pc_gate, memory_config=_gu_mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, program_config=pc_up, memory_config=_gu_mc)
            _silu_fused = True
        else:
            # Interleaved weights: auto matmul program for decode and prefill.
            w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
            _silu_fused = True

        # gated activation (down-proj INPUT): L1 in decode, DRAM in prefill. The L1 win is OUTPUT-only;
        # keeping both down input (hidden) and output (partial) in L1 at seq 2048 overflows L1.
        _prefill_tuned = tpc.prefill_rows(x.shape[-2], "mlp.prefill_tuned") and _silu_fused
        # gate * up (skipped when _fused_gu already produced `hidden` with SwiGLU in-kernel).
        if not _fused_gu:
            mc_out = ttnn.L1_MEMORY_CONFIG if tpc.decode_rows(x.shape[-2], "mlp.hidden.mc") else mc
            # Standalone silu only on DRAM-sharded decode path (SILU not fused there).
            if _silu_fused:
                hidden = ttnn.mul(w1_out, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
            else:
                w1_act = ttnn.silu(w1_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
                hidden = ttnn.mul(w1_act, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_act)
            ttnn.deallocate(w3_out)
        if _unpad is not None:  # ep2 QWEN36_PF_MLP_WIDE, frame without the prefetcher: the plain w2 reads N columns
            hs = list(hidden.shape)
            h_un = ttnn.slice(hidden, [0] * len(hs), hs[:-1] + [_unpad], memory_config=hidden.memory_config())
            ttnn.deallocate(hidden)
            hidden = h_un
        # Prefill w2: 2D progcfg on (8,10); decode (M<=32) keeps ttnn-auto.
        w2_pc = None
        if self._mlp_1d_decode and tpc.decode_rows(hidden.shape[-2], "mlp.w2.1d"):
            # 1D mcast decode down-proj on a small explicit grid (~16 cores).
            w2_pc = args.decode_1d_progcfg("w2", hidden.shape[-2])
        elif tpc.prefill_rows(hidden.shape[-2], "mlp.w2.prefill"):
            # Prefill down-proj: subblock-tuned 2D config with the wide grid (max_cols=device width),
            # off the generic 8-wide prefill_progcfg. Output L1 via mc_w2_out below.
            w2_pc = tpc.ring_prefill_mlp_progcfg(
                w.w2,
                hidden.shape[-2],
                hidden.shape[-1],
                w.w2.shape[-1],
                max_cols=getattr(args, "decode_grid_w", 8),
                tuning=getattr(args, "prefill_tuning", None),
            )
        if os.environ.get("R64Y_DBG") == "1" and tpc.prefill_rows(x.shape[-2], "r64z.dbg"):
            print(f"R64Z_W2 M={x.shape[-2]} hidden={tuple(hidden.shape)} w2={tuple(w.w2.shape)}"
                  f" ring2={bool(tpc._is_ring_weight(w.w2))}"
                  f" w2pc={None if w2_pc is None else [w2_pc.compute_with_storage_grid_size.x, w2_pc.compute_with_storage_grid_size.y, w2_pc.per_core_N, w2_pc.in0_block_w, w2_pc.per_core_M]}")
        # down-proj OUTPUT in L1 for the tuned prefill path (DRAM input `hidden` + L1 output = the
        # validated sweep outL1 config; tt_all_reduce already consumes an L1 partial).
        mc_w2_out = ttnn.L1_MEMORY_CONFIG if (tpc.decode_rows(x.shape[-2], "mlp.w2.out_mc") or _prefill_tuned) else mc
        _w2m = os.environ.get("QWEN36_PF_W2_MINIMAL")  # pf6: "gx,gy,mb,kb,nb,sw" minimal_matmul for the prefill down-proj
        if _w2m and _prefill_tuned and hidden.shape[-2] >= 512:
            _g = [int(t) for t in _w2m.split(",")]
            partial = ttnn.experimental.minimal_matmul(
                hidden, w.w2, compute_kernel_config=ckc, memory_config=mc_w2_out,
                config=ttnn.MinimalMatmulConfig(M_block_size=_g[2], K_block_size=_g[3], N_block_size=_g[4], subblock_h=1,
                                                subblock_w=_g[5], compute_with_storage_grid_size=(_g[0], _g[1])))
        else:
            partial = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc_w2_out, program_config=w2_pc)
        if tpc.decode_rows(x.shape[-2], "mlp.ar_ring"):
            partial = tpc.ar_ring(partial)  # ep2 QWEN36_AR_RING (no-op otherwise)
        ttnn.deallocate(hidden)

        if tpc.ar_active():  # ep2 QWEN36_CCL_AR (decode only)
            return tpc.decode_all_reduce(partial, self.tt_ccl, "mlp")
        # tt_all_reduce on (1,4) mesh reduce-scatters to hidden dim (dim=3).
        partial = tpc.trim_dim(partial, args.dim)  # ep5 tp3: ring-only N padding
        if tpc.pf_rs4_enabled():  # pf4: 4-link prefill reduce-scatter (bit-identical)
            return tpc.prefill_reduce_scatter(partial, self.device, self.tt_ccl, args.ccl_topology())
        out = tt_all_reduce(
            partial,
            self.device,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return out
