"""ink2-small: BF8 expert matmul for the MXFP8 layers on N-major expert weights (kernels/emm8n_*): each job (slot, nt)
streams its KT weight tiles as two consecutive page runs (one per RISC), all cores. Same call shape as ink_moe.ExpertMM:
out[j] = A_j @ W[ids[j]] (A shared or per slot), bf16 out [1, nslot, 1, N]."""
import os
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def nmajor_experts(w):
    """torch [.., E, K, N] -> [1, E, NT * K, 32]: per expert, tile (kt, nt) at page nt * KT + kt (tile contents unchanged)."""
    E, K, N = w.shape[-3], w.shape[-2], w.shape[-1]
    return w.reshape(E, K // 32, 32, N // 32, 32).permute(0, 3, 1, 2, 4).reshape(1, E, N // 32 * K, 32).contiguous()


class ExpertMM8N:
    def __init__(self, mesh, bk=None):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        self.bk = bk

    def __call__(self, a, w, ids, nslot, shared_a, K, N, out=None, jlo=0, jhi=None, run=None):
        """jlo / jhi: only jobs (slot * NT + n) jlo..jhi-1 (EP per card, ink2); run(io, desc) instead of the launch."""
        KT, NT = K // 32, N // 32
        assert KT % 2 == 0
        HALF = KT // 2
        BK = self.bk or int(os.environ.get("INK_EMM8N_BK", "0")) or next(b for b in (18, 12, 9, 6, 4, 3, 2, 1) if HALF % b == 0)
        TB = 1088 if w.dtype == ttnn.bfloat8_b else 2048
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nslot, 1, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.L1_MEMORY_CONFIG)
        nc = len(self.cores)
        jhi = nslot * NT if jhi is None else jhi
        per, ex = divmod(jhi - jlo, nc)
        acc = lambda *ts: [v for t in ts for v in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        j0, mx = jlo, 0
        for i, c in enumerate(self.cores):
            nj = per + (1 if i < ex else 0)
            args = [a.buffer_address(), w.buffer_address(), ids.buffer_address(), out.buffer_address(), j0, nj]
            rr[c.x][c.y] = args
            rw[c.x][c.y] = args
            rc[c.x][c.y] = [nj, j0]
            j0 += nj
            mx = max(mx, nj)
        ct = [KT, NT, BK, TB, int(shared_a), nslot] + acc(a, w, ids, out)
        own = os.environ.get("INK_EMM8N_OWN", "1") == "1"   # bsfp4: one contiguous page run per RISC (LMH_OWN)
        dfs = ([("EMM8N_OWN", "1")] + ([("EMM8N_AF", os.environ["INK_EMM8N_AF"])] if os.environ.get("INK_EMM8N_AF") else [])) if own else []
        kd = lambda src, cta, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs,
            compile_time_args=cta, runtime_args=rt, config=cfg, defines=dfs)
        fid = getattr(ttnn.MathFidelity, os.environ.get("INK_EMM_FID", "HiFi2"))
        kernels = [kd("emm8n_dm.cpp", [0] + ct, rr, ttnn.ReaderConfigDescriptor()),
                   kd("emm8n_dm.cpp", [1] + ct, rw, ttnn.WriterConfigDescriptor()),
                   kd("emm8n_compute.cpp", [KT, BK, int(shared_a), NT], rc,
                      ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False))]
        cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=self.crs,  # noqa: E731
                                                       format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        cbs = [cb(0, KT if shared_a else 2 * KT, ttnn.bfloat16, 2048), cb(1, 4 * BK, w.dtype, TB), cb(2, 4 * BK, w.dtype, TB),
               cb(3, 1, ttnn.uint16, 64), cb(4, 1, ttnn.uint16, 64), cb(16, max(1, mx), ttnn.bfloat16, 2048)] + ([cb(5, 2 * KT, ttnn.bfloat16, 2048)] if own and not shared_a else [])
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        if run is not None:
            run([a, w, ids, out], pd)
            return out
        ttnn.generic_op([a, w, ids, out], pd)
        return out
