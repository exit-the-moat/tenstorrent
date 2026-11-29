"""ink2-small: MoE tail in one program (kernels/tail_reader.cpp, tail_compute.cpp + conv4_writer.cpp):
  x = bf16(sum_k w_k d_k)  (Comb8P),  c = conv4(x; h1..h3, T0..T3) with the history shift,  out = bf16(resid + bf16(c)).
Replaces combine + conv4 + typecast + add + typecast (ink_tt.layer end). d [1,K,1,H] bf16, w [1,1,K,1] fp32,
hist / taps / resid [1,1,1,H] fp32 -> out [1,1,1,H] bf16."""
import os
import ttnn
from ink_crs import rect_crs

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class MoETail:
    def __init__(self, mesh, max_cores=None):
        self.mesh, self.max_cores = mesh, max_cores or int(os.environ.get("TAIL_CORES", "72"))
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, dd, w, hist, taps, resid):
        k, c, ios, out = self.build(dd, w, hist, taps, resid)
        ttnn.generic_op(ios, ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=c))
        return out

    def build(self, dd, w, hist, taps, resid, cores=None, signal=None, out=None):
        """launch() part (ink2): cores = core pool (default: the first ones), signal = (semaphore id, [CoreCoord]) bumped
        on each of those cores after the writes (conv4r_writer = conv4_writer + the signal). self.ncores after the call."""
        K, H = dd.shape[1], dd.shape[-1]
        HT = H // 32
        nc = min(self.max_cores, HT, len(cores) if cores is not None else HT)
        while HT % nc:
            nc -= 1
        per = HT // nc
        cores = cores[:nc] if cores is not None else [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        self.ncores = nc
        crs = rect_crs(cores)
        sig = []
        if signal is not None:
            nn = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(nn)] + [v for n_ in nn for v in (n_.x, n_.y)]
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        h1, h2, h3 = hist
        ins = [dd, w, h1, h2, h3] + list(taps) + [resid]
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in ins]
            rw[c.x][c.y] = [i * per, per] + [t.buffer_address() for t in (out, h1, h2, h3)] + sig
            rc[c.x][c.y] = [per]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        for i in range(4, 12):
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = utd
        F32, B16 = ttnn.float32, ttnn.bfloat16
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, per, B16, 2048), cb(1, 1, F32, 4096), cb(2, 1, F32, 4096), cb(3, 1, B16, per * K * 128)]
        cbs += [cb(i, per, F32, 4096) for i in range(4, 12)]
        cbs += [cb(12, 1, B16, 2048), cb(13, 1, B16, 2048), cb(16, per, B16, 2048), cb(17, per, F32, 4096),
                cb(18, 1, F32, 256 * per)]
        kernels = [
            kd(os.environ.get("INK_TAIL_READER", "tail_reader.cpp"), [K, HT] + acc(*ins), rr, ttnn.ReaderConfigDescriptor()),
            kd("conv4r_writer.cpp" if signal is not None else "conv4_writer.cpp", [2048] + acc(out, h1, h2, h3), rw, ttnn.WriterConfigDescriptor()),
            kd(os.environ.get("INK_TAIL_COMPUTE", "tail_compute.cpp"), [], rc, cc),
        ]
        return kernels, cbs, ins + [out], out
