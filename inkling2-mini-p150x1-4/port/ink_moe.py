"""ink2: indexed expert matmul for Inkling-2-Mini (copied from tt-kernels moe_decode / Ep0 drama3 ExpertMM v2,
`models/demos/blackhole/drama3/tt/moe_fused_decode.py` at b570e31b8; kernels copied unchanged into model/kernels).

out[j] = A_j @ W[ids[j]] for the k routed slots, ids read on the card (uint16 ROW_MAJOR [1,1,1,k]): trace-safe.
Changes vs the source: KDIR = this tree, KB chosen to divide KT (72 / 36 tiles here), fidelity from INK_EMM_FID.
"""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
TILE_BYTES = {"BFLOAT16": 2048, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}


class ExpertMM:
    def __init__(self, mesh, n_cores=64, kb=12, D=8):
        self.mesh, self.kb, self.D = mesh, kb, D
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n_cores)]
        self.crs = (rect_crs(self.cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores]))
        self.fid = getattr(ttnn.MathFidelity, os.environ.get("INK_EMM_FID", "HiFi2"))

    def __call__(self, a, w, ids, nslot, shared_a, out=None, nslot_ct=None):
        """nslot_ct: compile-time slot count (ids holds that many entries; jobs cover only nslot): one kernel binary for
        every nslot <= nslot_ct (prefill)."""
        NS = nslot_ct or nslot
        KT, NT = w.shape[-2] // 32, w.shape[-1] // 32
        # KB must be even: each weight block is split into even K tiles (reader) and odd K tiles (writer)
        assert KT % 2 == 0, f"ExpertMM needs an even number of K tiles, got {KT} (pad the expert dim)"
        KB = self.kb if KT % self.kb == 0 and self.kb % 2 == 0 else next(b for b in (12, 8, 6, 4, 2) if KT % b == 0)
        D, C = self.D, 2 * self.D
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, NT * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        jobs, ncore = nslot * NT, len(self.cores)
        per, extra = divmod(jobs, ncore)
        acc = lambda *ts: [x for t in ts for x in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0 = 0
        for i, c in enumerate(self.cores):
            nj = per + (1 if i < extra else 0)
            rr[c.x][c.y] = [a.buffer_address(), w.buffer_address(), ids.buffer_address(), j0, nj]
            rw[c.x][c.y] = [w.buffer_address(), ids.buffer_address(), out.buffer_address(), j0, nj]
            rc[c.x][c.y] = [nj, j0]
            j0 += nj
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        kernels = [
            kd("expert_mm2_reader.cpp", [KT, NT, KB, int(shared_a), NS, D, C] + acc(a, w, ids), rr, ttnn.ReaderConfigDescriptor()),
            kd("expert_mm2_writer.cpp", [KT, NT, KB, NS, D, C] + acc(w, ids, out), rw, ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/expert_mm2_compute.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[KT, KB, int(shared_a), NT], runtime_args=rc,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True, math_approx_mode=False)),
        ]
        wt = str(w.dtype).split(".")[-1]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [
            cb(0, KT if shared_a else int(os.environ.get("INK_EMM_ABUF", "2" if nslot_ct else "3")) * KT, ttnn.bfloat16, 2048),   # prefill: double-buffered A (fits next to the decode prefetcher GCB)
            cb(1, C * KB // 2, w.dtype, TILE_BYTES[wt]),
            cb(4, C * KB // 2, w.dtype, TILE_BYTES[wt]),
            cb(5, 1, ttnn.bfloat16, max(64, (2 * NS + 63) // 64 * 64)),
            cb(2, 1, ttnn.bfloat16, max(64, (2 * NS + 63) // 64 * 64)),
            cb(16, max(2, (NS * NT) // ncore + 2), ttnn.bfloat16, 2048),
            cb(3, max(1, KT // 16), ttnn.bfloat16, 2048),
        ]
        ttnn.generic_op([a, w, ids, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out
