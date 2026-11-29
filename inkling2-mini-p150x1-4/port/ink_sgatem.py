"""bsfp4 S61: SGateM, the attention output gate + head flatten (ink_sgate) for the M tokens of a verify pass:
o = ink2's AttD-M output [1, 1, NKV * 32, 128] (group g = row-tile g, row m * NG + j) and g = the M-row gate logits
[1, 1, M, NH * 128] -> bf16(o_flat * sigmoid(g)) [1, 1, M, NH * 128]. kernels/sgatem_reader.cpp gathers the rows;
ink2's sgate_compute.cpp / sgate_writer.cpp are unchanged, so every row is bitwise the one-token sgate."""
import os
import ttnn
from ink_crs import rect_crs

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class SGateM:
    def __init__(self, mesh, max_cores=96):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, o, g, M, NKV, NG, g_page0=0, out=None, cores=None):
        k, c, ios, out = self.build(o, g, M, NKV, NG, g_page0, out, cores)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=c))
        return out

    def build(self, o, g, M, NKV, NG, g_page0=0, out=None, cores=None, row0=None):
        HD = o.shape[-1]
        HT, NH = HD // 32, NKV * NG
        jobs = NH * HT
        nc = min(self.max_cores, jobs, len(cores) if cores else jobs)
        while jobs % nc:
            nc -= 1
        per = jobs // nc
        cores = cores[:nc] if cores else [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        crs = rect_crs(cores)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, NH * HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.L1_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc, rw2 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, o.buffer_address(), g.buffer_address(), g_page0, row0 or 0]
            rw[c.x][c.y] = [i * per, per, out.buffer_address(), 0, 0]
            rw2[c.x][c.y] = [i * per, per, out.buffer_address(), row0 or 0]
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2, ttnn.bfloat16, 2048), cb(1, 2, ttnn.bfloat16, 2048), cb(2, 1, ttnn.bfloat16, 2048), cb(16, 2, ttnn.bfloat16, 2048)]
        kernels = [
            kd("sgatem_reader.cpp", [HT, M, NG] + acc(o, g), rr, ttnn.ReaderConfigDescriptor()),
            (kd("sgatem_writer.cpp", [2048, M] + acc(out), rw2, ttnn.WriterConfigDescriptor()) if row0 is not None else
             kd("sgate_writer.cpp", [2048] + acc(out), rw, ttnn.WriterConfigDescriptor())),
            kd("sgate_compute.cpp", [], rc, cc),
        ]
        return kernels, cbs, [o, g, out], out


def _sgm_build_multi(self, os_, g, M, NKV, NG, g_page0, out, row0s, pool):
    """ink2 S108: the gates of S streams as ONE kernel set (one binary per kernel kind over all their cores, per-core
    runtime args: stream s's o, its rows row0s[s]) instead of S parts with their own kernel descriptors: the same programs
    per core (bitwise), less launch / config work."""
    HD = os_[0].shape[-1]
    HT, NH = HD // 32, NKV * NG
    jobs = NH * HT
    S = len(os_)
    w = len(pool) // S
    nc = min(self.max_cores, jobs, w, int(os.environ.get("MS_SGM_C", "99")))
    while jobs % nc:
        nc -= 1
    per = jobs // nc
    allc = []
    rr, rw2, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for s in range(S):
        cores = pool[s * w:s * w + nc]
        allc += cores
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per, os_[s].buffer_address(), g.buffer_address(), g_page0, row0s[s]]
            rw2[c.x][c.y] = [i * per, per, out.buffer_address(), row0s[s]]
            rc[c.x][c.y] = [per]
    crs = rect_crs(allc)
    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
        kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
        compile_time_args=ct, runtime_args=rt, config=cfg)
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
    cbs = [cb(0, 2, ttnn.bfloat16, 2048), cb(1, 2, ttnn.bfloat16, 2048), cb(2, 1, ttnn.bfloat16, 2048), cb(16, 2, ttnn.bfloat16, 2048)]
    kernels = [kd("sgatem_reader.cpp", [HT, M, NG] + acc(os_[0], g), rr, ttnn.ReaderConfigDescriptor()),
               kd("sgatem_writer.cpp", [2048, M] + acc(out), rw2, ttnn.WriterConfigDescriptor()),
               kd("sgate_compute.cpp", [], rc, cc)]
    return kernels, cbs, list(os_) + [g, out], out


SGateM.build_multi = _sgm_build_multi
