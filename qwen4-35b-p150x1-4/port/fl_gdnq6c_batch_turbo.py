# SPDX-License-Identifier: Apache-2.0
"""Q4_GDN6C_TURBO=1 (default OFF): High-batch (B=1..64, R=8) 110-core CS=1 (NC=4) multi-item GDN verify
with 1-shot Rank-K Fused Lazy-Commit and ping-pong conv_hist / compact delta_cache (ZERO commit_batch DRAM copy!).

Key properties:
  - Processes ALL B independent R=8 verify streams (M = B*8, up to B=64 / M=512) in ONE SINGLE 110-core generic_op!
  - Uses CS=1 (NC=4): eliminates 2x redundant Q/K Conv+SiLU + Gates + L2-norm + qk8 + RMSNorm work AND all peer NOC / SEMO syncs!
  - Eliminates 8x 1-MB/stream/L state snapshots (7.68 GB @ B=32 -> 0.50 GB ping-pong delta_cache = 15x less DRAM)
    AND eliminates the entire commit_batch kernel (12.14 ms @ B=32 -> 0.00 ms!):
      * Commit of heterogeneous keeps[0..B-1] (0..8) is a 320-B meta_dev update + ping-pong toggle!
      * Next step's Phase C0 executes S_0 = D_tot * S_prev + K_scaled @ U_mat in ONE 4x4 tile matmul (~2.5 us/item),
        writing committed S_0 -> base_rec ONCE on NOC1 (100% overlapped with Phase C1 tk=0..7)!
      * Supports continuous batching seamlessly: newly inserted stream b simply sets prev_keep[b] = 0!
      * Supports ND=1 (Nv=32), ND=2 (Nv=16), and ND=4 (Nv=8) seamlessly!
"""
import os
import torch
import ttnn
import fl_gdnq5c

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
BF16_TILE = 2048
FP32_TILE = 4096
ENABLED = os.environ.get("Q4_GDN6C_TURBO", "0") == "1"


def cs2_conv_pk_to_cs1_hist(conv_pk_cs2_list, conv_hist0, Nv, R=8):
    """Initialize CS=1 conv_hist0 [B*Nv, 11*512] bf16 RM (slots 0..2) from list of B CS=2 conv_pk [Nv*2, 3*512] tensors (ND=1/2/4)."""
    B = len(conv_pk_cs2_list)
    nd = len(ttnn.get_device_tensors(conv_pk_cs2_list[0]))
    outs = []
    for d in range(nd):
        out = torch.zeros(B * Nv, (3 + R) * 512, dtype=torch.bfloat16)
        for b, cp in enumerate(conv_pk_cs2_list):
            c = ttnn.to_torch(ttnn.get_device_tensors(cp)[d]).to(torch.bfloat16).reshape(Nv, 2, 3, 2, 16, 16)
            merged = c[:, 0].clone()
            merged[:, :, :, 10:12, :] = c[:, 1, :, :, 10:12, :]
            out[b * Nv:(b + 1) * Nv, :3 * 512] = merged.reshape(Nv, 3 * 512)
        outs.append(out)
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(conv_hist0.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(conv_hist0.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, conv_hist0)


def fused_list_to_cs1_hist(fused_h_per_dev_list, conv_hist0, Nk, Nv, R=8):
    """Pack per-slot host fused conv states [B][nd] of [3, D] bf16 -> CS=1 conv_hist0 [B*Nv, 11*512] (ND=1/2/4)."""
    B = len(fused_h_per_dev_list)
    nd = len(fused_h_per_dev_list[0])
    RF = Nv // Nk
    KT0, VT0 = 4 * Nk, 8 * Nk
    outs = []
    for d in range(nd):
        out = torch.zeros(B * Nv, (3 + R) * 512, dtype=torch.bfloat16)
        for b in range(B):
            f_h = fused_h_per_dev_list[b][d].to(torch.bfloat16).reshape(3, -1, 32)
            for hv in range(Nv):
                hk = hv // RF
                for m in range(3):
                    tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                    tile16[0:4] = f_h[m, 4 * hk:4 * hk + 4]
                    tile16[4:8] = f_h[m, KT0 + 4 * hk:KT0 + 4 * hk + 4]
                    tile16[8:12] = f_h[m, VT0 + 4 * hv:VT0 + 4 * hv + 4]
                    out[b * Nv + hv, m * 512:(m + 1) * 512] = fl_gdnq5c._pack_faces01(tile16)
        outs.append(out)
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(conv_hist0.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(conv_hist0.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, conv_hist0)


def host_recs_to_base_rec(rec_h_per_dev_list, base_rec, Nv):
    """Pack per-slot host rec states [B][nd] of [1, Nv, 128, 128] bf16 -> base_rec [B, Nv, 128, 128] (ND=1/2/4)."""
    B = len(rec_h_per_dev_list)
    nd = len(rec_h_per_dev_list[0])
    outs = [torch.cat([rec_h_per_dev_list[b][d].to(torch.bfloat16).reshape(1, Nv, 128, 128) for b in range(B)], dim=0)
            for d in range(nd)]
    if nd == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(base_rec.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(base_rec.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, base_rec)


class GDNBatchTurboState:
    """Compact persistent per-layer state for B streams (1x base_rec + ping-pong conv_hist + ping-pong delta_cache)."""

    def __init__(self, dev, B, Nv, R=8):
        assert 1 <= B <= 64 and R in (1, 2, 4, 8)
        self.dev, self.B, self.Nv, self.R = dev, B, Nv, R
        RM, TILE, DRAM = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
        self.base_rec = ttnn.allocate_tensor_on_device(ttnn.Shape([B, Nv, 128, 128]), ttnn.bfloat16, TILE, dev, DRAM)
        self.conv_hist0 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, (3 + R) * 512]), ttnn.bfloat16, RM, dev, DRAM)
        self.conv_hist1 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, (3 + R) * 512]), ttnn.bfloat16, RM, dev, DRAM)
        # Compact delta_cache: 8256 B/item = 2064 fp32 = 4128 bf16 (64-B aligned!)
        self.delta_cache0 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, 4128]), ttnn.bfloat16, RM, dev, DRAM)
        self.delta_cache1 = ttnn.allocate_tensor_on_device(ttnn.Shape([B * Nv, 4128]), ttnn.bfloat16, RM, dev, DRAM)

    def load_base_recs(self, rec_list):
        """Pack list of B [1, Nv, 128, 128] tensors -> unified self.base_rec [B, Nv, 128, 128] (ND=1/2/4)."""
        nd = len(ttnn.get_device_tensors(rec_list[0]))
        per_b = [[ttnn.to_torch(ttnn.get_device_tensors(r)[d]).to(torch.bfloat16).reshape(1, self.Nv, 128, 128)
                  for d in range(nd)] for r in rec_list]
        host_recs_to_base_rec(per_b, self.base_rec, self.Nv)


class GDNBatchMeta:
    """Tiny 320-B host/device metadata tensor shared across ALL 30 GDN layers (ZERO-copy trace-safe commit!)."""

    def __init__(self, dev, B):
        assert 1 <= B <= 64
        self.dev, self.B = dev, B
        self.pp = 0
        self.buf_h = torch.zeros(1, 80, dtype=torch.int32)
        self.buf_d = ttnn.from_torch(
            self.buf_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
        )

    def reset(self):
        self.pp = 0
        self.buf_h.zero_()
        self._upload()

    def set_keeps_and_flip(self, keeps, flip=True):
        """Commit heterogeneous keeps[0..B-1] (0..8) in <2 us total for ALL 30 GDN layers (0 bytes DRAM copied!)."""
        assert len(keeps) == self.B
        if flip:
            self.pp ^= 1
        for b, k in enumerate(keeps):
            assert 0 <= int(k) <= 8, k
            self.buf_h[0, b] = int(k)
        self.buf_h[0, 64] = self.pp
        self._upload()

    def _upload(self):
        src = ttnn.from_torch(
            self.buf_h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.dev),
        )
        ttnn.copy_host_to_device_tensor(src, self.buf_d)


class GDNChain6BatchTurbo(fl_gdnq5c.GDNChain5):
    """1-program 110-core CS=1 multi-item GDN verify with 1-shot Rank-K Fused Lazy-Commit."""

    def __init__(self, q, hifi2=True):
        super().__init__(q, hifi2=hifi2)
        # Pack per-head dtb_aneg[0..Nv-1] into a tiny 1-page uint32 RM DRAM tenso
        self.da_dev = self.dtb_aneg_dev

    def forward_turbo(self, qkvzab, state: GDNBatchTurboState, meta: GDNBatchMeta, out_mc=None):
        """Run ALL B streams in ONE 110-core generic_op (commits prev_keep in Phase C0 + verifies R=8 rows!)."""
        q = self.q
        B, Nv, Nk, T = state.B, self.Nv, self.Nk, state.R
        M = B * T
        b_per_tile = 32 // T
        assert T in (1, 2, 4, 8) and (M % 32 == 0 or B < b_per_tile)
        ZT0, ACOL, BCOL, _, STF32 = q.layout
        assert STF32 == 0
        x_ncols = int(qkvzab.shape[-1]) // 32

        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, M, Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc
        )

        w_tot = B * Nv
        max_cores = self.grid.x * self.grid.y
        n_cores = min(max_cores, w_tot)
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n_cores)]
        crs = ttnn.num_cores_to_corerangeset(n_cores, self.grid, True)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        zero_inact = 1 if B < b_per_tile else 0

        rct = [Nk, Nv, ZT0, T, x_ncols, B, n_cores, zero_inact] + acc(
            qkvzab, state.conv_hist0, state.conv_hist1, self.wpk5_rm, q.onw, out,
            state.delta_cache0, state.delta_cache1, meta.buf_d,
        )
        wct = [Nv, ACOL, BCOL, T, x_ncols, B, n_cores] + acc(
            state.base_rec, qkvzab, self.da_dev, state.delta_cache0, state.delta_cache1, meta.buf_d,
        )

        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa = qkvzab.buffer_address()
        ch0a, ch1a = state.conv_hist0.buffer_address(), state.conv_hist1.buffer_address()
        wpa, onwa, oa = self.wpk5_rm.buffer_address(), q.onw.buffer_address(), out.buffer_address()
        dc0a, dc1a = state.delta_cache0.buffer_address(), state.delta_cache1.buffer_address()
        mta, reca, daa = meta.buf_d.buffer_address(), state.base_rec.buffer_address(), self.da_dev.buffer_address()

        for cid, c in enumerate(cores):
            n_items = ((w_tot - 1 - cid) // n_cores) + 1
            rrt[c.x][c.y] = [cid, xa, ch0a, ch1a, wpa, onwa, oa, dc0a, dc1a, mta]
            wrt[c.x][c.y] = [cid, reca, xa, daa, dc0a, dc1a, mta]
            crt[c.x][c.y] = [n_items]

        def kd(src, ct, rt, cfg, defs=None):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                config=cfg, defines=defs or [],
            )

        fid = ttnn.MathFidelity.HiFi2 if self.hifi2 else ttnn.MathFidelity.HiFi4
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

        # Exact 32-CB L1 layout (~838 KB total < 1.5 MB Blackhole L1!)
        CBS_BT = {
            0: (1, 0, 0),    # cb_ones (amortized)
            1: (3 + T, 0, 0),# cb_q
            2: (4, 0, 0),    # cb_w
            3: (4, 0, 0),    # cb_z (NC=4)
            4: (1, 0, 0),    # cb_a
            5: (1, 0, 0),    # cb_b
            6: (1, 0, 0),    # cb_dtb
            7: (1, 0, 0),    # cb_aneg
            8: (128, 0, 0),  # cb_sn (8x16 bf16 = 256 KB; S_0 ALWAYS at slot 0!)
            9: (4, 0, 0),    # cb_onw (NC=4, amortized)
            10: (4, 1, 0),   # cb_scr (16 KB Writer staging)
            11: (2, 0, 0),   # cb_r2
            12: (16, 0, 0),  # cb_smm (4x4 bf16 base_rec)
            13: (T, 0, 0),   # cb_ypk
            14: (12, 0, 0),  # cb_y (8 + NC = 12)
            15: (4, 1, 0),   # cb_qn8
            16: (4, 0, 0),   # cb_out (NC=4)
            17: (2, 0, 0),   # cb_state (signal)
            18: (4, 1, 0),   # cb_kn8
            19: (8, 1, 0),   # cb_kqn (2x4)
            20: (8, 0, 0),   # cb_vrow (2x4)
            21: (8, 1, 0),   # cb_kc (2x4)
            22: (6, 1, 0),   # cb_dq (2x3)
            23: (3, 1, 0),   # cb_gates8
            24: (8, 1, 0),   # cb_ot (2x4)
            25: (4, 1, 0),   # cb_kqs (NC=4)
            26: (32, 1, 0),  # cb_u (8x4 fp32 = 128 KB; u[0..7] stays intact until tk=7!)
            27: (2, 1, 0),   # cb_scal (ALWAYS 2!)
            28: (4, 1, 0),   # cb_o (local L1, ZERO peer NOC!)
            29: (4, 1, 0),   # cb_tmp
            30: (10, 1, 0),  # cb_c0 (K_in[0..3], U_in[4..7], D_tot[8], g[9])
            31: (2, 1, 1),   # cb_beta (UnpackToDestFp32)
        }
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for idx, (nt, f32, u_) in CBS_BT.items():
            if u_:
                utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(
                total_size=ps * nt, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
            ))
        cc.unpack_to_dest_mode = utd

        cdefs = [("GDNQ_SIGMOID_GATE", "1")] if q.sigmoid_gate else []
        kernels = [
            kd("gdnq6c_bt_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor()),
            kd("gdnq6c_bt_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
            kd("gdnq6c_bt_compute.cpp", q.ct + [T], crt, cc, defs=cdefs),
        ]
        io = [
            qkvzab, state.conv_hist0, state.conv_hist1, self.wpk5_rm, q.onw,
            state.base_rec, self.da_dev, state.delta_cache0, state.delta_cache1, meta.buf_d, out,
        ]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
