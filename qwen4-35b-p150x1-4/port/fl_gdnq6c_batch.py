# SPDX-License-Identifier: Apache-2.0
"""Q4_GDN6C_BATCH=1 (default OFF): Batched B-stream x R=8 GDN verify wrapper (GDNChain6Batch).

Processes B independent streams (e.g. B=4, R=8 -> M=32 rows = 1 exact Tensix tile!) directly from a single
[1, M, D_qkvzab] tensor into a single [1, M, D_v] output tensor (compatible with opds_dl.amc width-sharded L1!),
reusing unmodified gdnq6c_compute.cpp and sharing ONE JIT binary across all B streams via runtime `row0 = b * 8`.
Each stream b maintains its own independent (base_rec[b], conv_pk[b], conv_hist[b], snap_bufs[b][0..R-1])
and commits/rolls back independently with its own keep[b] in 1..R!
"""
import os
import fl_gdnq5c

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(_HERE, "kernels")
BF16_TILE = 2048
FP32_TILE = 4096
ENABLED = os.environ.get("Q4_GDN6C_BATCH", "0") == "1"


class GDNChain6Batch(fl_gdnq5c.GDNChain5):
    """Row-offset generalized GDNChain6 supporting B=1..4 independent streams inside a 32-row tile."""

    def _program_row(self, qkvzab, conv_pk, base, bufs, out, row0=0, zero_inactive=0, conv_hist=None):
        import ttnn
        q = self.q
        T = len(bufs)
        CS = 2
        Nv, Nk = self.Nv, self.Nk
        assert 1 <= T <= 8, f"gdnq6c_row requires 1 <= T <= 8, got {T}"
        assert row0 in (0, 8, 16, 24) and row0 + T <= 32, f"row0={row0}, T={T}"
        ZT0, ACOL, BCOL, _, STF32 = q.layout
        assert STF32 == 0, "gdnq6c_row requires bf16 recurrent state (STF32=0)"

        n = Nv * CS
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

        rct = [Nk, Nv, ZT0, CS, T, 0, int(zero_inactive)] + acc(qkvzab, conv_pk, self.wpk5_rm, q.onw, out)
        if conv_hist is not None:
            rct += acc(conv_hist)
        wct = [Nv, CS, ACOL, BCOL, T] + acc(base, qkvzab)

        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        xa, cpa, wpa, onwa, reca, oa = (
            qkvzab.buffer_address(), conv_pk.buffer_address(), self.wpk5_rm.buffer_address(),
            q.onw.buffer_address(), base.buffer_address(), out.buffer_address(),
        )
        cha = conv_hist.buffer_address() if conv_hist is not None else 0
        baddrs = [b.buffer_address() for b in bufs]

        for i, c in enumerate(cores):
            hv, ci = i // CS, i % CS
            p_ = noc[hv * CS + (1 - ci)]
            ra = [i, hv, ci, xa, cpa, wpa, onwa, oa, p_.x, p_.y, row0]
            if conv_hist is not None:
                ra.append(cha)
            rrt[c.x][c.y] = ra
            wrt[c.x][c.y] = [hv, ci, reca, xa, self._dtb_aneg[hv], row0] + baddrs
            crt[c.x][c.y] = [ci * (4 // CS)]

        def kd(src, ct, rt, cfg, defs=None):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                config=cfg, defines=defs or [],
            )

        fid = ttnn.MathFidelity.HiFi2 if self.hifi2 else ttnn.MathFidelity.HiFi4
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)

        CBS6C = {
            0: (1, 0, 0), 1: (3 + T, 0, 0), 2: (4, 0, 0), 3: (2, 0, 0),
            4: (1, 0, 0), 5: (1, 0, 0), 6: (1, 0, 0), 7: (1, 0, 0),
            8: (8 * T, 0, 0), 9: (2, 0, 0), 10: (1, 0, 0), 11: (1, 0, 0),
            12: (8, 0, 0), 13: (T, 0, 0), 14: (10, 0, 0), 15: (4, 1, 0),
            16: (2, 0, 0), 17: (2 * T, 0, 0), 18: (4, 1, 0), 19: (8, 1, 0),
            20: (4, 0, 0), 21: (8, 1, 0), 22: (6, 1, 0), 23: (3, 1, 0),
            24: (2 * T, 1, 0), 25: (2, 1, 0), 26: (2, 1, 0), 27: (2, 1, 0),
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
        kernels = [
            kd("gdnq6c_row_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor(), defs=rdefs),
            kd("gdnq6c_row_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
            kd("gdnq6c_compute.cpp", q.ct + [CS, T], crt, cc, defs=cdefs),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
        io = [qkvzab, conv_pk, self.wpk5_rm, q.onw, base] + list(bufs) + ([conv_hist] if conv_hist is not None else []) + [out]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), io

    def forward_batch(self, qkvzab, conv_pks, base_recs, bufs_list, conv_hists=None, out_mc=None):
        """Run B independent R-token GDN streams from unified qkvzab [1, B*R, D] -> unified out [1, B*R, Nv*128]."""
        import ttnn
        B = len(base_recs)
        R = len(bufs_list[0])
        M = B * R
        assert 1 <= B <= 4 and R == 8 and M <= 32
        assert len(conv_pks) == B and len(bufs_list) == B
        mc = out_mc if out_mc is not None else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, M, self.Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mc
        )
        zero_inact = 0 if M == 32 else 1
        for b in range(B):
            ch = conv_hists[b] if conv_hists is not None else None
            pd, io = self._program_row(
                qkvzab, conv_pks[b], base_recs[b], bufs_list[b], out,
                row0=b * R, zero_inactive=(zero_inact if b == 0 else 0), conv_hist=ch,
            )
            ttnn.generic_op(io, pd)
        return out

    def commit_batch(self, base_recs, bufs_list, conv_pks, conv_hists, keeps):
        """Independently commit keep[b] (1 <= keep[b] <= R) verified tokens for each stream b in 0..B-1."""
        for b, keep in enumerate(keeps):
            if keep <= 0:
                continue
            self.commit(conv_hists[b], conv_pks[b], bufs_list[b], base_recs[b], keep)
