"""Proven-CB chained T-row GDN verify wrapper (gdnq5c, opt-in via Q4_GDN5C=1, default OFF).
Direct T=8 state-in-L1 chained extension of gdnq5 (exact same CB layout CBS5 + cb_sn=8, double-buffered cb_o/cb_state).
"""
import os
import torch
import ttnn

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
BF16_TILE = 2048
FP32_TILE = 4096
ENABLED = os.environ.get("Q4_GDN5C", "0") == "1"


def _bf16_bits(val):
    return int(torch.tensor([float(val)], dtype=torch.bfloat16).view(torch.uint16).item())


def _pack_faces01(rows16x32):
    return torch.cat([rows16x32[:, :16].reshape(-1), rows16x32[:, 16:32].reshape(-1)], dim=0)


def fused_to_conv_pk(fused, conv_pk, Nk, Nv, CS=2):
    """[1, 3, D] tiled DRAM fused_conv_state -> [Nv*CS, 3*512] bf16 RM conv_pk (ND=1 or ND=2)."""
    NC = 4 // CS
    RF = Nv // Nk
    KT0, VT0 = 4 * Nk, 8 * Nk
    dts = ttnn.get_device_tensors(fused)
    outs = []
    for dt in dts:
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
    if len(outs) == 1:
        src = ttnn.from_torch(outs[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(conv_pk.device()))
    else:
        src = ttnn.from_torch(torch.cat(outs, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              mesh_mapper=ttnn.ShardTensorToMesh(conv_pk.device(), dim=0))
    ttnn.copy_host_to_device_tensor(src, conv_pk)


class GDNChain5:
    """gdnq5c: 64-core (Nv=32, CS=2) chained T-row GDN verify with per-row rollback snapshots bufs[0..T-1]."""

    def __init__(self, q, hifi2=False, cs=2):
        self.q = q
        self.mesh, self.Nk, self.Nv = q.mesh, q.Nk, q.Nv
        self.grid = q.grid
        self.hifi2 = hifi2
        self.CS = cs
        self._pc = {}

        wdts = ttnn.get_device_tensors(q.wpk)
        self.nd = len(wdts)
        w5s = []
        for dt in wdts:
            w0 = ttnn.to_torch(dt).to(torch.bfloat16).reshape(self.Nv * 4 * 32, 32)
            w5 = torch.zeros(self.Nv, 4 * 512, dtype=torch.bfloat16)
            for hv in range(self.Nv):
                for j in range(4):
                    base = (hv * 4 + j) * 32
                    tile16 = torch.zeros(16, 32, dtype=torch.bfloat16)
                    tile16[:12] = w0[base:base + 12]
                    w5[hv, j * 512:(j + 1) * 512] = _pack_faces01(tile16)
            w5s.append(w5)
        if self.nd == 1:
            self.wpk5_rm = ttnn.from_torch(w5s[0], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                           device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            self.wpk5_rm = ttnn.from_torch(torch.cat(w5s, dim=0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                           device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                           mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ddts = ttnn.get_device_tensors(q.dtbf)
        adts = ttnn.get_device_tensors(q.anegf)
        da_rows = []
        for ddt, adt in zip(ddts, adts):
            dtb0 = ttnn.to_torch(ddt).float().reshape(self.Nv, -1)[:, 0]
            aneg0 = ttnn.to_torch(adt).float().reshape(self.Nv, -1)[:, 0]
            da_rows.append([_bf16_bits(dtb0[hv]) | (_bf16_bits(aneg0[hv]) << 16) for hv in range(self.Nv)])
        self._dtb_aneg = da_rows[0]
        # Per-device [1, Nv] uint32 RM tensor (NV*4 B) for ND>1 (and optional ND=1)
        da_t = torch.tensor(da_rows, dtype=torch.int64).to(torch.uint32)
        if self.nd == 1:
            self.dtb_aneg_dev = ttnn.from_torch(da_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            self.dtb_aneg_dev = ttnn.from_torch(da_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))

    def _program(self, qkvzab, conv_pk, base, bufs, out, conv_hist=None):
        q, Nv, Nk = self.q, self.Nv, self.Nk
        ZT0, ACOL, BCOL, _, STF32 = q.layout
        assert STF32 == 0, "gdnq5c requires bf16 recurrent state (STF32=0)"
        CS = 2
        T = len(bufs)
        assert 1 <= T <= 15, T
        n = Nv * CS
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)

        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rct = [Nk, Nv, ZT0, CS, T] + acc(qkvzab, conv_pk, self.wpk5_rm, q.onw)
        if conv_hist is not None:
            rct += acc(conv_hist)
        wct = [Nv, CS, 1, ACOL, BCOL, T] + acc(base, out, qkvzab)

        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        b_addrs = [b.buffer_address() for b in bufs]
        ch_addr = conv_hist.buffer_address() if conv_hist is not None else 0
        for i, c in enumerate(cores):
            hv, ci = i // CS, i % CS
            peer = noc[hv * CS + (1 - ci)]
            ra = [i, hv, ci, qkvzab.buffer_address(), conv_pk.buffer_address(),
                  self.wpk5_rm.buffer_address(), q.onw.buffer_address()]
            if conv_hist is not None:
                ra.append(ch_addr)
            rrt[c.x][c.y] = ra
            wrt[c.x][c.y] = ([hv, ci, base.buffer_address(), out.buffer_address(),
                              qkvzab.buffer_address(), self._dtb_aneg[hv], peer.x, peer.y] + b_addrs)
            crt[c.x][c.y] = [ci * (4 // CS)]

        def kd(src, ct, rt, cfg, defs=None):
            return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}",
                                         source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                                         config=cfg, defines=defs or [])

        fid = ttnn.MathFidelity.HiFi2 if self.hifi2 else ttnn.MathFidelity.HiFi4
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

        # All CBs strictly in 0..31!
        CBS5C = {
            0: (1, 0, 0), 1: (3 + T, 0, 0), 2: (4, 0, 0), 3: (2, 0, 0), 4: (2, 0, 0), 5: (2, 0, 0),
            6: (1, 0, 0), 7: (1, 0, 0), 8: (16, 0, 0), 9: (2, 0, 0), 10: (1, 0, 0), 11: (2, 1, 0),
            12: (1, 0, 0), 13: (8, 0, 0), 14: (2, 1, 0), 15: (1, 0, 0), 16: (2, 0, 0),
            17: (16, 0, 0), 18: (1, 1, 0), 19: (10, 0, 0), 20: (2, 1, 0), 21: (4, 1, 0),
            22: (4, 1, 0), 23: (4, 1, 0), 24: (4, 1, 0), 25: (2, 1, 0), 26: (2, 1, 0),
            28: (4, 1, 0), 30: (1, 1, 0), 31: (1, 1, 1),
        }
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for idx, (nt, f32, u) in CBS5C.items():
            if u:
                utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)]))
        cc.unpack_to_dest_mode = utd

        rdefs = [("GDN5C_CHIST", "1")] if conv_hist is not None else []
        cdefs = [("GDNQ_SIGMOID_GATE", "1")] if q.sigmoid_gate else []
        kernels = [
            kd("gdnq5c_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor(), defs=rdefs),
            kd("gdnq5c_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
            kd("gdnq5c_compute.cpp", q.ct + [CS, T], crt, cc, defs=cdefs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0)]
        io = [qkvzab, conv_pk, self.wpk5_rm, q.onw, base] + list(bufs) + ([conv_hist] if conv_hist is not None else []) + [out]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), io

    def __call__(self, qkvzab, conv_pk, base, bufs, out=None, conv_hist=None, out_mc=None):
        T = len(bufs)
        if out is None:
            mc_out = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, self.Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, mc_out)
        key = tuple(t.buffer_address() for t in [qkvzab, conv_pk, base, out] + list(bufs) + ([conv_hist] if conv_hist is not None else []))
        ckey = (T, conv_hist is not None, qkvzab.memory_config().is_sharded(), out.memory_config().is_sharded())
        hit = self._pc.get(ckey)
        if hit is None or hit[0] != key:
            prog, io_ = self._program(qkvzab, conv_pk, base, bufs, out, conv_hist=conv_hist)
            io_[0] = None; io_[-1] = None
            hit = (key, prog, io_)
            self._pc[ckey] = hit
        io = list(hit[2])
        io[0] = qkvzab; io[1] = conv_pk; io[4] = base
        io[5:5 + T] = list(bufs)
        if conv_hist is not None:
            io[5 + T] = conv_hist
        io[-1] = out
        ttnn.generic_op(io, hit[1])
        return out

    def commit(self, conv_hist, conv_pk, bufs, rec, keep):
        """Commit `keep` accepted rows (1..T): copy conv_hist[keep..keep+2] -> conv_pk AND bufs[keep-1] -> rec (~5 us)."""
        T = len(bufs)
        assert 1 <= keep <= T, (keep, T)
        CS = self.CS
        Nv = self.Nv
        n = Nv * CS
        buf_src = bufs[keep - 1]
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        ct = [Nv, CS, T] + acc(conv_hist, conv_pk, buf_src, rec)
        rr = ttnn.RuntimeArgs()
        cha, cpa, bsa, rca = (
            conv_hist.buffer_address(), conv_pk.buffer_address(), buf_src.buffer_address(), rec.buffer_address()
        )
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i, i // CS, i % CS, cha, cpa, bsa, rca, keep]
        cbs = [
            ttnn.CBDescriptor(total_size=3072, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=3072)]),
            ttnn.CBDescriptor(total_size=4 * (4 // CS) * BF16_TILE, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=BF16_TILE)]),
        ]
        pd = ttnn.ProgramDescriptor(
            kernels=[ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/gdnq5c_commit_dm.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rr,
                config=ttnn.ReaderConfigDescriptor())],
            semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([conv_hist, conv_pk, buf_src, rec], pd)
