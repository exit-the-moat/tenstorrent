"""Batched-prepass decoupled-NOC chained T-row GDN verify wrapper (gdnq6c, opt-in via Q4_GDN6C=1, default OFF).
Drop-in subclass of fl_gdnq5c.GDNChain5:
  - Batched 8-row Conv/Gates/L2-norm/qk + fused kS|qS (reads S once per token!)
  - Stateful local-L1 NOC scatter (32-B / 64-B) + 8-slot cb_sn (zero duplicate cb_state pack)
  - Decoupled NOC0 (o[0..7], SEMO, cb_out->L1) vs NOC1 (S[0..7] DRAM snapshots) -> 99% snapshot hide!
  - Measured 10x-trace: 67.6 -> 54.5 us/L (sharded u) / 47.2 us/L (L1 interleaved u), out_pcc=0.999988, min_snap=0.999997.
"""
import os
import ttnn
import fl_gdnq5c

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
BF16_TILE = 2048
FP32_TILE = 4096
ENABLED = os.environ.get("Q4_GDN6C", "0") == "1"


class GDNChain6(fl_gdnq5c.GDNChain5):
    """gdnq6c: 64-core (Nv=32 CS=2 OR Nv=16 CS=4) batched-prepass chained T-row GDN verify with rollback snapshots."""

    def __init__(self, q, hifi2=False, cs=None):
        if cs is None:
            cs = 4 if (q.Nv <= 16 and os.environ.get("Q4_GDN6C_CS4", "0") == "1") else 2
        super().__init__(q, hifi2=hifi2, cs=cs)

    def _program(self, qkvzab, conv_pk, base, bufs, out, conv_hist=None):
        q = self.q
        T = len(bufs)
        CS = self.CS
        NC = 4 // CS
        Nv, Nk = self.Nv, self.Nk
        assert 1 <= T <= 8, f"gdnq6c requires 1 <= T <= 8, got {T}"
        ZT0, ACOL, BCOL, _, STF32 = q.layout
        assert STF32 == 0, "gdnq6c requires bf16 recurrent state (STF32=0)"

        n = Nv * CS
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731

        rct = [Nk, Nv, ZT0, CS, T, 0] + acc(qkvzab, conv_pk, self.wpk5_rm, q.onw, out)
        if conv_hist is not None:
            rct += acc(conv_hist)
        use_da_t = (self.nd > 1) or (os.environ.get("Q4_GDN6C_DA", "0") == "1")
        wct = [Nv, CS, ACOL, BCOL, T] + acc(base, qkvzab) + (acc(self.dtb_aneg_dev) if use_da_t else [])

        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, cpa, wpa, onwa, reca, oa = (
            qkvzab.buffer_address(), conv_pk.buffer_address(), self.wpk5_rm.buffer_address(),
            q.onw.buffer_address(), base.buffer_address(), out.buffer_address(),
        )
        cha = conv_hist.buffer_address() if conv_hist is not None else 0
        baddrs = [b.buffer_address() for b in bufs]

        for i, c in enumerate(cores):
            hv, ci = i // CS, i % CS
            ra = [i, hv, ci, xa, cpa, wpa, onwa, oa]
            for d in range(1, CS):
                p_ = noc[hv * CS + ((ci + d) % CS)]
                ra += [p_.x, p_.y]
            if conv_hist is not None:
                ra.append(cha)
            rrt[c.x][c.y] = ra
            da_val = self.dtb_aneg_dev.buffer_address() if use_da_t else self._dtb_aneg[hv]
            wrt[c.x][c.y] = [hv, ci, reca, xa, da_val] + baddrs
            crt[c.x][c.y] = [ci * (4 // CS)]

        def kd(src, ct, rt, cfg, defs=None):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                config=cfg, defines=defs or [],
            )

        _g6_fid = os.environ.get("Q4_GDN6C_FID", "").lower()
        if _g6_fid == "lofi":
            fid = ttnn.MathFidelity.LoFi
        elif _g6_fid == "hifi2":
            fid = ttnn.MathFidelity.HiFi2
        elif _g6_fid == "hifi4":
            fid = ttnn.MathFidelity.HiFi4
        else:
            fid = ttnn.MathFidelity.HiFi2 if self.hifi2 else ttnn.MathFidelity.HiFi4
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

        CBS6C = {
            0: (1, 0, 0), 1: (3 + T, 0, 0), 2: (4, 0, 0), 3: (NC, 0, 0),
            4: (1, 0, 0), 5: (1, 0, 0), 6: (1, 0, 0), 7: (1, 0, 0),
            8: (4 * NC * T, 0, 0), 9: (NC, 0, 0), 10: (1, 0, 0), 11: (1, 0, 0),
            12: (4 * NC, 0, 0), 13: (T, 0, 0), 14: (8 + NC, 0, 0), 15: (4, 1, 0),
            16: (NC, 0, 0), 17: (2 * T, 0, 0), 18: (4, 1, 0), 19: (8, 1, 0),
            20: (4, 0, 0), 21: (8, 1, 0), 22: (6, 1, 0), 23: (3, 1, 0),
            24: (NC * T, 1, 0), 25: (NC, 1, 0), 26: (NC, 1, 0), 27: (2, 1, 0),
            28: (4, 1, 0), 29: (4, 1, 0), 31: (2, 1, 1),
        }
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbs = []
        for idx, (nt, f32, u_) in CBS6C.items():
            if u_:
                utd[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(
                total_size=ps * nt, core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ps)],
            ))
        cc.unpack_to_dest_mode = utd

        rdefs = [("GDN5C_CHIST", "1")] if conv_hist is not None else []
        cdefs = [("GDNQ_SIGMOID_GATE", "1")] if q.sigmoid_gate else []
        wdefs = [("GDN6C_DA_TENSOR", "1")] if use_da_t else []
        kernels = [
            kd("gdnq6c_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor(), defs=rdefs),
            kd("gdnq6c_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor(), defs=wdefs),
            kd("gdnq6c_compute.cpp", q.ct + [CS, T], crt, cc, defs=cdefs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        io = [qkvzab, conv_pk, self.wpk5_rm, q.onw, base] + list(bufs) + ([conv_hist] if conv_hist is not None else []) + ([self.dtb_aneg_dev] if use_da_t else []) + [out]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), io
