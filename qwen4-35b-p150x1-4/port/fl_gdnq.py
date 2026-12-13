# flash1 lever 5: fused GDN decode step (FLASH_GDNQ=1). The ~45 ops between the GDN in-projections and the out
# projection (conv shift register, q/k/v split, l2 norms, repeat_interleave, gates, delta-rule recurrence, gated RMS
# norm) as ONE program per decode row: the Episode 2 kernel kernels/gdnq_*.cpp (copied from
# /opt/ep2/src/models/demos/blackhole/qwen36/kernels, derived from the Episode 0 Drama 3 gdn_decode3 kernel), wrapper
# adapted from ep2's _FusedGDNBase. Flash-Next per card = Qwen 3.8 27B per card: 8 key / 24 value heads of 128, conv 4.
# Layout: the row [q | k | v | z | a | b(+pad)] (three in-projections, one concat; a/b padded to 64 columns so the row
# is whole tiles), CMODE 2 (our one-tensor conv history [1, 3, 5120]), bf16 (or fp32) recurrent state, B = 1 per call:
# verify rows are consecutive tokens of one sequence, so the kernel runs once per row and the state after each row is
# copied to the rollback snapshots as before. Not bit-identical to the op chain (fp32 conv sums and gates, no +-1e4
# clip): plain decode and verify both use it when the flag is on.
import os
import struct

import torch
import ttnn

import mmcfg

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
BF16_TILE, FP32_TILE = 2048, 4096
CBS = {
    0: (2, 0, 0), 1: (6, 0, 0), 2: (4, 0, 0), 3: (8, 0, 0), 4: (2, 0, 0), 5: (2, 0, 0), 6: (1, 0, 0), 7: (1, 0, 0),
    8: (16, 1, 1), 9: (4, 0, 0), 10: (1, 0, 0), 11: (12, 0, 0), 12: (3, 0, 0), 13: (16, 1, 0), 14: (4, 1, 1),
    15: (1, 0, 0), 16: (4, 0, 0), 17: (16, 1, 0), 18: (1, 1, 0), 19: (12, 0, 0), 20: (1, 1, 0), 21: (4, 1, 0),
    22: (4, 1, 0), 23: (4, 1, 0), 24: (4, 1, 0), 25: (4, 1, 1), 26: (4, 1, 0), 28: (4, 1, 0), 29: (1, 1, 0),
    30: (1, 1, 1), 31: (1, 1, 1),
}
ENABLED = os.environ.get("FLASH_GDNQ", "1") == "1"
# PB6g lever (Q4_GDNFAST=1, default off): the library gdnq4 v4 kernels (CS = 2 cores per value head, CMODE 1 = four
# [1, 1, D] conv tensors per session, g.fast_st), converted from the fused history by flash_tp.fused_to_fast.
FAST = os.environ.get("Q4_GDNFAST", "1") == "1"
FAST_KDIR = os.environ.get("Q4_GDNFAST_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_fast", "kernels"))
FAST_CS = 2
# Phase-2 GDN decode levers (all default OFF):
#   Q4_GDNQ_OPT=1   : gdnq5 optimized kernel (compact conv_pk + wpk5_rm, NOC unpack, VectorMode::R/None SFPU,
#                     pipelined state read/write, no pad slice on R=1; HiFi4 default, Q4_GDNQ_HIFI2=1 optional)
#   Q4_GDN_OUT_L1=1 : direct gdnq5 -> opds.amc L1 width-sharded handoff (eliminates to_memory_config(o, amc))
OPT = os.environ.get("Q4_GDNQ_OPT", "0") == "1"
OPT_HIFI2 = os.environ.get("Q4_GDNQ_HIFI2", "0") == "1"
OUT_L1 = os.environ.get("Q4_GDN_OUT_L1", "0") == "1"
_OPT_SAID = [False]
_OUTL1_SAID = [False]


def _bf16_bits(val):
    return int(torch.tensor([float(val)], dtype=torch.bfloat16).view(torch.uint16).item())


def _pack_faces01(rows16x32):
    """Pack [16, 32] bf16 -> TT tiled Faces 0 & 1 (512 bf16 = 1024 B)."""
    return torch.cat([rows16x32[:, :16].reshape(-1), rows16x32[:, 16:32].reshape(-1)], dim=0)


def fused_to_conv_pk(fused, conv_pk, Nk, Nv, CS=FAST_CS):
    """Convert [1, 3, D] tiled DRAM fused_conv_state -> [Nv*CS, 3*512] bf16 ROW_MAJOR conv_pk (per device)."""
    NC = 4 // CS
    RF = Nv // Nk
    KT0, VT0 = 4 * Nk, 8 * Nk
    f_dts = ttnn.get_device_tensors(fused)
    outs = []
    for dt in f_dts:
        f_h = ttnn.to_torch(dt).to(torch.bfloat16).reshape(3, -1, 32)
        out = torch.zeros(Nv * CS, 3 * 512, dtype=torch.bfloat16)
        for i in range(Nv * CS):
            hv, ci = i // CS, i % CS
            hk, c0 = hv // RF, ci * NC
            for m in range(3):
                tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                tile16[0:4] = f_h[m, 4 * hk:4 * hk + 4]
                tile16[4:8] = f_h[m, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                tile16[8 + c0:8 + c0 + NC] = f_h[m, VT0 + 4 * hv + c0:VT0 + 4 * hv + c0 + NC]
                out[i, m * 512:(m + 1) * 512] = _pack_faces01(tile16)
        outs.append(out)
    dev = conv_pk.device()
    if len(outs) > 1:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
    else:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    ttnn.copy_host_to_device_tensor(src, conv_pk)


def conv_pk_to_fused(conv_pk, fused, Nk, Nv, CS=FAST_CS):
    """Inverse of fused_to_conv_pk: [Nv*CS, 3*512] bf16 ROW_MAJOR conv_pk -> [1, 3, D] tiled DRAM fused_conv_state."""
    NC = 4 // CS
    RF = Nv // Nk
    KT0, VT0 = 4 * Nk, 8 * Nk
    D = (8 * Nk + 4 * Nv) * 32
    cp_dts = ttnn.get_device_tensors(conv_pk)
    outs = []
    for dt in cp_dts:
        cp_h = ttnn.to_torch(dt).to(torch.bfloat16)
        out = torch.zeros(3, D // 32, 32, dtype=torch.bfloat16)
        for i in range(Nv * CS):
            hv, ci = i // CS, i % CS
            hk, c0 = hv // RF, ci * NC
            for m in range(3):
                blk = cp_h[i, m * 512:(m + 1) * 512]
                tile16 = torch.cat([blk[:256].reshape(16, 16), blk[256:].reshape(16, 16)], dim=1)
                if hv % RF == 0 and ci == 0:
                    out[m, 4 * hk:4 * hk + 4] = tile16[0:4]
                    out[m, KT0 + 4 * hk:KT0 + 4 * hk + 4] = tile16[4:8]
                out[m, VT0 + 4 * hv + c0:VT0 + 4 * hv + c0 + NC] = tile16[8 + c0:8 + c0 + NC]
        outs.append(out.reshape(1, 3, D))
    dev = fused.device()
    if len(outs) > 1:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
    else:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(dev))
    ttnn.copy_host_to_device_tensor(src, fused)


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _per_device(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


class GDNQ:
    """Fused GDN decode body for one layer's per-card shard g (flash_tp.build_gdn_tp). Build before any trace capture."""

    def __init__(self, g, mc):
        self.g, self.mesh = g, mc.mesh
        Nk, Nv = g.num_heads, g.num_v_heads
        assert g.head_k_dim == 128 and g.head_v_dim == 128 and g.conv_kernel_size == 4 and Nv % Nk == 0
        self.Nk, self.Nv = Nk, Nv
        import flash_cfg
        self.sigmoid_gate = flash_cfg.GATE_TYPE == "sigmoid"
        w = g.weights
        qkv = g.cfg.q_dim + g.cfg.k_dim + g.cfg.v_dim
        assert qkv == 2 * Nk * 128 + Nv * 128 and qkv % 32 == 0
        self.qkv_dim, self.zw = qkv, Nv * 128
        self.W = qkv + self.zw + 64
        # a/b projection padded to 64 output columns (bf8 blocks of the real columns unchanged: exact)
        ab = _per_device(w.ab_proj_weight)                                   # [H, 2 Nv] per card
        ab64 = [torch.cat([t.reshape(t.shape[-2], -1), torch.zeros(t.shape[-2], 64 - t.shape[-1])], 1) for t in ab]
        self.ab64 = mc.shard(ab64, dtype=w.ab_proj_weight.dtype)
        st_f32 = 0
        self._rec_dtype = None
        self.layout = (qkv // 32, qkv + self.zw, qkv + self.zw + Nv, 1 if FAST else 2, st_f32)
        taps = [_per_device(t) for t in w.fused_conv_weight_taps]
        self._build(taps, _per_device(w.dt_bias), _per_device(w.A_neg), _per_device(w.o_norm_weight)[0], qkv, g.norm_eps)

    def _build(self, taps, dtb, aneg, onw, qkv_dim, norm_eps):
        mesh, Nk, Nv = self.mesh, self.Nk, self.Nv
        nd = mesh.get_num_devices()

        def up(per_dev):
            full = torch.cat([p.unsqueeze(0) for p in per_dev], dim=0).to(torch.bfloat16)
            return ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if nd > 1 else None)

        wpk, dtbf, anegf = [], [], []
        for d in range(nd):
            tp = [taps[j][d].flatten()[:qkv_dim].reshape(-1, 32) for j in range(4)]
            w = torch.zeros(Nv * 4 * 32, 32)
            for hv in range(Nv):
                hk = hv // (Nv // Nk)
                ch = [4 * hk + t for t in range(4)] + [4 * Nk + 4 * hk + t for t in range(4)]
                ch += [8 * Nk + 4 * hv + t for t in range(4)]
                for j in range(4):
                    w[(hv * 4 + j) * 32: (hv * 4 + j) * 32 + 12] = tp[j][ch]
            wpk.append(w)
            dtbf.append(dtb[d].flatten()[:Nv].repeat_interleave(32 * 32).reshape(Nv * 32, 32))
            anegf.append(aneg[d].flatten()[:Nv].repeat_interleave(32 * 32).reshape(Nv * 32, 32))
        self.wpk, self.dtbf, self.anegf = up(wpk), up(dtbf), up(anegf)
        self.wpk3 = None
        if FAST:  # PB6j: v3 packed taps (both sequences of a row pair), the library gdnq4 reader reads these
            wpk3 = []
            for w in wpk:
                w3 = torch.zeros_like(w)
                for hv in range(Nv):
                    for j in range(4):
                        for t in range(12):
                            for sq in range(2):
                                w3[(hv * 4 + j) * 32 + 16 * (t // 8) + 2 * (t % 8) + sq] = w[(hv * 4 + j) * 32 + t]
                wpk3.append(w3)
            self.wpk3 = up(wpk3)
        self.wpk5_rm = None
        self._dtb_aneg_packed = None
        if OPT:  # gdnq5: compact Faces 0 & 1 tap weights [Nv, 4*512] RM + RTA-packed dtb/aneg (per device)
            w5s = []
            self._dtb_aneg_packed = []
            for d in range(nd):
                w0 = wpk[d]
                w5 = torch.zeros(Nv, 4 * 512, dtype=torch.bfloat16)
                for hv in range(Nv):
                    for j in range(4):
                        base = (hv * 4 + j) * 32
                        tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                        tile16[:12] = w0[base:base + 12].to(torch.bfloat16)
                        w5[hv, j * 512:(j + 1) * 512] = _pack_faces01(tile16)
                w5s.append(w5)
                dtb_d = dtb[d].flatten()[:Nv]
                aneg_d = aneg[d].flatten()[:Nv]
                self._dtb_aneg_packed.append([_bf16_bits(dtb_d[hv]) | (_bf16_bits(aneg_d[hv]) << 16) for hv in range(Nv)])
            if nd > 1:
                self.wpk5_rm = ttnn.from_torch(torch.cat(w5s, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                               device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            else:
                self.wpk5_rm = ttnn.from_torch(w5s[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                               device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = torch.zeros(32, 128)
        o[0] = onw.flatten()[:128]
        self.onw = up([o] * nd)
        sel = torch.zeros(12 * 32, 32)
        sel[torch.arange(12) * 32, torch.arange(12)] = 1.0
        self.sel = up([sel] * nd)
        self.ct = [_bits(128 ** -0.5), _bits(1e-6), _bits(1.0), _bits(1.0 / 128), _bits(norm_eps), _bits(20.0)]
        self.grid = mesh.compute_with_storage_grid_size()

    def _program(self, qkvzab, out):
        Nv = self.Nv
        ZT0, ACOL, BCOL, CMODE, _ = self.layout
        g = self.g
        f, rec = g.fused_conv_state, g.recurrent_state
        assert list(f.shape)[:2] == [1, 3] and f.layout == ttnn.TILE_LAYOUT and f.dtype == ttnn.bfloat16, f.shape
        STF32 = int(rec.dtype == ttnn.float32)
        B, npairs = 1, 1
        n = Nv
        assert n <= self.grid.x * self.grid.y
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        ins = [qkvzab, f, f, f, f, self.wpk, self.sel, rec, self.dtbf, self.anegf, self.onw]
        rct = [0, self.Nk, Nv, ZT0, ACOL, BCOL, CMODE, STF32]
        for t in ins:
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = [Nv, STF32]
        for t in (rec, out):
            wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rf = Nv // self.Nk
        for i, c in enumerate(cores):
            p, hv = i // Nv, i % Nv
            ow = noc[p * Nv + (hv - hv % rf)]
            rrt[c.x][c.y] = [hv, p, B] + [t.buffer_address() for t in ins] + [ow.x, ow.y]
            wrt[c.x][c.y] = [hv, p, B, int(p == npairs - 1), rec.buffer_address(), out.buffer_address()]
            crt[c.x][c.y] = [2 if 2 * p + 1 < B else 1]

        def kd(src, ct, rt, cfg):
            return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)

        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        state_cbs = (8, 13, 17)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for i, (nt, f32, u) in CBS.items():
            if i in state_cbs:
                f32 = STF32
                u = u and STF32
            if u:
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=ps)]))
        cc.unpack_to_dest_mode = utd
        kernels = [kd("gdnq_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor()),
                   kd("gdnq_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
                   kd("gdnq_compute.cpp", self.ct, crt, cc)]
        if self.sigmoid_gate:                     # Flash-Next: output_gate_type sigmoid (flash_card patches the op chain too)
            kernels[2].defines = list(kernels[2].defines) + [("GDNQ_SIGMOID_GATE", "1")]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), ins + [out]

    def __call__(self, qkvzab, out_amc=None, out_sharded_noc=None, shard_div=4):
        """qkvzab [1, 1, W] bf16 TILE -> gated [1, 1, Nv*128] (L1 or out_amc); conv and recurrent state updated in place."""
        assert qkvzab.dtype == ttnn.bfloat16 and qkvzab.layout == ttnn.TILE_LAYOUT, (qkvzab.dtype, qkvzab.layout)
        use_opt = OPT and self.wpk5_rm is not None and getattr(self.g, "conv_pk", None) is not None and self.layout[4] == 0
        if use_opt:
            if not _OPT_SAID[0]:
                _OPT_SAID[0] = True
                fid_s = "HiFi2" if OPT_HIFI2 else "HiFi4"
                print(f"[LEVER GDNQ_OPT active] gdnq5 compact conv_pk + NOC unpack + r2 SFPU ({fid_s})", flush=True)
            mc_out = out_amc if out_amc is not None else ttnn.L1_MEMORY_CONFIG
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, mc_out)
            prog, io = self._program_opt(qkvzab, out, out_sharded_noc=out_sharded_noc, shard_div=shard_div)
            return ttnn.generic_op(io, prog)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.L1_MEMORY_CONFIG)
        prog, io = (self._program_fast if FAST else self._program)(qkvzab, out)
        return ttnn.generic_op(io, prog)

    def _program_opt(self, qkvzab, out, out_sharded_noc=None, shard_div=4):
        """Q4_GDNQ_OPT=1: gdnq5 optimized single-token GDN kernel (B=1, CS=2, NC=2, STF32=0), with optional direct
        L1 WIDTH_SHARDED output handoff into opds.amc (Q4_GDN_OUT_L1=1)."""
        Nv, CS = self.Nv, FAST_CS
        ZT0, ACOL, BCOL, CMODE, STF32 = self.layout
        assert CMODE == 1 and STF32 == 0, (CMODE, STF32)
        g = self.g
        conv_pk, rec = g.conv_pk, g.recurrent_state
        n = Nv * CS
        assert n <= self.grid.x * self.grid.y, (n, self.grid)
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        out_sharded = 1 if out_sharded_noc is not None else 0
        ins = [qkvzab, conv_pk, self.wpk5_rm, self.onw, rec]
        rct = [self.Nk, Nv, ZT0, CS]
        for t in (qkvzab, conv_pk, self.wpk5_rm, self.onw):
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = [Nv, CS, 1, ACOL, BCOL, out_sharded]
        for t in (rec, out, qkvzab):
            wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        fid = ttnn.MathFidelity.HiFi2 if OPT_HIFI2 else ttnn.MathFidelity.HiFi4
        CBS5 = {
            0: (1, 0, 0), 1: (3, 0, 0), 2: (4, 0, 0), 3: (2, 0, 0), 4: (1, 0, 0), 5: (1, 0, 0),
            6: (1, 0, 0), 7: (1, 0, 0), 9: (2, 0, 0), 10: (1, 0, 0), 12: (1, 0, 0), 13: (8, 0, 0),
            14: (2, 1, 0), 15: (1, 0, 0), 16: (2, 0, 0), 17: (8, 0, 0), 18: (1, 1, 0), 19: (10, 0, 0),
            20: (2, 1, 0), 21: (4, 1, 0), 22: (4, 1, 0), 23: (4, 1, 0), 25: (2, 1, 0), 26: (2, 1, 0),
            28: (4, 1, 0), 30: (1, 1, 0), 31: (1, 1, 1), 32: (1, 0, 0), 33: (1, 0, 0),
        }
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for idx, (nt, f32, u) in CBS5.items():
            if u:
                utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)]))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
        cc.unpack_to_dest_mode = utd

        def mk_prog(d):
            dts_qkv = ttnn.get_device_tensors(qkvzab)
            dts_cpk = ttnn.get_device_tensors(conv_pk)
            dts_wpk = ttnn.get_device_tensors(self.wpk5_rm)
            dts_onw = ttnn.get_device_tensors(self.onw)
            dts_rec = ttnn.get_device_tensors(rec)
            dts_out = ttnn.get_device_tensors(out)
            r_addrs = [dts_qkv[d].buffer_address(), dts_cpk[d].buffer_address(), dts_wpk[d].buffer_address(), dts_onw[d].buffer_address()]
            qkv_a, rec_a, out_a = dts_qkv[d].buffer_address(), dts_rec[d].buffer_address(), dts_out[d].buffer_address()
            rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for i, c in enumerate(cores):
                hv, ci = (i // CS) % Nv, i % CS
                peers = []
                for cj in range(CS):
                    if cj != ci:
                        pc = noc[hv * CS + cj]
                        peers += [pc.x, pc.y]
                rrt[c.x][c.y] = [i, hv, ci] + r_addrs
                wa = [hv, ci, rec_a, out_a, qkv_a, self._dtb_aneg_packed[d][hv]] + peers
                if out_sharded:
                    sc = i // shard_div
                    sx, sy = out_sharded_noc[sc]
                    wa += [sx, sy, (i % shard_div) * 2]
                wrt[c.x][c.y] = wa
                crt[c.x][c.y] = [ci * (4 // CS)]
            kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
                kernel_source=f"{FAST_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
            kernels = [kd("gdnq5_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor()),
                       kd("gdnq5_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
                       kd("gdnq5_compute.cpp", self.ct + [CS], crt, cc)]
            if self.sigmoid_gate:
                kernels[2].defines = list(kernels[2].defines) + [("GDNQ_SIGMOID_GATE", "1")]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                    ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0)]
            return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

        nd = self.mesh.get_num_devices()
        if nd > 1:
            mpd = ttnn.MeshProgramDescriptor()
            for d in range(nd):
                mc_d = ttnn.MeshCoordinate(0, d)
                mpd[ttnn.MeshCoordinateRange(mc_d, mc_d)] = mk_prog(d)
            return mpd, ins + [out]
        return mk_prog(0), ins + [out]

    def _program_fast(self, qkvzab, out):
        """PB6g (Q4_GDNFAST=1): the library gdnq4 v4 kernels, CS = 2 cores per value head, CMODE 1 (four conv tensors
        g.fast_st). B = 1, one row pair; the same ins / state / output contract as _program."""
        Nv, CS = self.Nv, FAST_CS
        ZT0, ACOL, BCOL, CMODE, STF32 = self.layout
        assert CMODE == 1, CMODE
        g = self.g
        st, rec = g.fast_st, g.recurrent_state
        assert (rec.dtype == ttnn.float32) == bool(STF32), (rec.dtype, STF32)
        n = Nv * CS
        assert n <= self.grid.x * self.grid.y, (n, self.grid)
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        ins = [qkvzab, st[0], st[1], st[2], st[3], self.wpk3, self.sel, rec, self.dtbf, self.anegf, self.onw]
        rct = [0, self.Nk, Nv, ZT0, ACOL, BCOL, CMODE, STF32, CS]
        for t in ins:
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = [Nv, STF32, CS, 1, ACOL, BCOL]
        for t in (rec, out, qkvzab, self.dtbf, self.anegf):
            wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rf = Nv // self.Nk
        wx = [qkvzab.buffer_address(), self.dtbf.buffer_address(), self.anegf.buffer_address()]
        for i, c in enumerate(cores):
            hv, ci = (i // CS) % Nv, i % CS
            ow = noc[(hv - hv % rf) * CS]
            peers = []
            for cj in range(CS):
                if cj != ci:
                    pc = noc[hv * CS + cj]
                    peers += [pc.x, pc.y]
            fw = []
            if hv % rf == 0 and ci == 0:  # the key-head owner forwards the q / k conv rows to these cores
                for hj in range(hv, hv + rf):
                    for cj in range(CS):
                        if (hj, cj) != (hv, ci):
                            fc = noc[hj * CS + cj]
                            fw += [fc.x, fc.y]
            rrt[c.x][c.y] = [hv, 0, 1, ci] + [t.buffer_address() for t in ins] + [ow.x, ow.y] + fw
            wrt[c.x][c.y] = [hv, 0, 1, ci, 1, rec.buffer_address(), out.buffer_address()] + wx + peers
            crt[c.x][c.y] = [1, ci * (4 // CS)]

        def kd(src, ct, rt, cfg):
            return ttnn.KernelDescriptor(kernel_source=f"{FAST_KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)

        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        state_cbs = (8, 13, 17)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        CBM = dict(CBS)  # PB6j: CB sizes / flags of the library CS path (fused_decode_lib._program)
        CBM.update({11: (24, 0, 0), 28: (8, 1, 0), 30: (2, 1, 1), 31: (2, 1, 1), 32: (1, 0, 0), 33: (1, 0, 0)})
        for i, (nt, f32, u) in CBM.items():
            if i in state_cbs:
                f32 = STF32
                u = u and STF32
            if u:
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=ps)]))
        cc.unpack_to_dest_mode = utd
        kernels = [kd("gdnq4_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor()),
                   kd("gdnq4_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
                   kd("gdnq4_compute.cpp", self.ct + [CS], crt, cc)]
        if self.sigmoid_gate:
            kernels[2].defines = list(kernels[2].defines) + [("GDNQ_SIGMOID_GATE", "1")]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0)]  # PB6j: CS handshake
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), ins + [out]


def gdn_rows_q(g, q, x, snaps):
    """x [1, R, H] (consecutive rows of one session) -> [1, R, H]; state after row R-1 in place, after row r < R-1
    copied into snaps[r] (rec, conv). Same contract as fl_gdn2.gdn_rows."""
    w = g.weights
    mc = ttnn.L1_MEMORY_CONFIG
    ckc = g.compute_kernel_config_decode
    R = x.shape[1]
    assert not (FAST and R > 1), "Q4_GDNFAST: verify rows (R > 1) are not wired"
    use_opt = OPT and R == 1 and not snaps and q.wpk5_rm is not None and getattr(g, "conv_pk", None) is not None and q.layout[4] == 0
    if getattr(q, "ipds", None) is not None:                    # one DRAM-sharded matmul (fl_inproj, FLASH_INPROJ_DS)
        row = q.ipds(x)                                                                    # [1, R, npad]
        if row.shape[-1] != q.W and not use_opt:                                           # G4b: drop the pad columns (gdnq5 reads prefix pages directly!)
            row = ttnn.slice(row, [0, 0, 0], [1, R, q.W], memory_config=mc)
    else:
        qkv2 = mmcfg._Proxy.linear(x, w.qkv_proj_weight, memory_config=mc, compute_kernel_config=ckc)
        z2 = mmcfg._Proxy.linear(x, w.g_proj_weight, memory_config=mc, compute_kernel_config=ckc)
        ab2 = mmcfg._Proxy.linear(x, q.ab64, memory_config=mc, compute_kernel_config=ckc)
        row = ttnn.concat([qkv2, z2, ab2], dim=-1, memory_config=mc)                       # [1, R, W]
    opds = getattr(q, "opds", None)
    if use_opt and OUT_L1 and opds is not None and getattr(opds, "gdn_shard_div", 0) > 0:
        if not _OUTL1_SAID[0]:
            _OUTL1_SAID[0] = True
            print(f"[LEVER GDN_OUT_L1 active] direct gdnq5 -> opds.amc L1 handoff (nc={opds.nc})", flush=True)
        o_sh = q(row, out_amc=opds.amc, out_sharded_noc=opds.amc_noc, shard_div=opds.gdn_shard_div)
        return opds.call_sharded(o_sh)
    outs = []
    for r in range(R):
        xr = row if R == 1 else ttnn.slice(row, [0, r, 0], [1, r + 1, q.W], memory_config=mc)
        outs.append(q(xr))
        if r < R - 1:
            ttnn.copy(g.recurrent_state, snaps[r][0])
            ttnn.copy(g.fused_conv_state, snaps[r][1])
    o = outs[0] if R == 1 else ttnn.concat(outs, dim=1, memory_config=mc)
    if opds is not None:                                       # G4b lever 1: DRAM-sharded o_proj (fl_dram, G4B_OPDS)
        return opds(o)
    return mmcfg._Proxy.linear(o, w.o_proj_weight, memory_config=mc, compute_kernel_config=ckc)
