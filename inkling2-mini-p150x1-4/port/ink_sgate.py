"""ink2: attention output gate + head flatten in one program (kernels/sgate_*.cpp): o [1,1,NH,128] bf16 (sdpa_decode
output, rows = heads) and g [1,1,1,NH*128] bf16 (gate logits) -> bf16(o_flat * sigmoid(g)) [1,1,1,NH*128].
Replaces reshape + typecast x2 + sigmoid + mul + typecast (same fp32 math, RNE rounding)."""
import os
import ttnn
import os as _os
from ink_crs import rect_crs
RECT = _os.environ.get("INK_RECT", "1") == "1"

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class SGate:
    def __init__(self, mesh, max_cores=None):
        self.mesh, self.max_cores = mesh, max_cores or int(os.environ.get("SGATE_CORES", "96"))   # ink2-small: 1 tile per core
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, o, g, g_page0=0, out_mc=None):
        from ink_hnorm import launch
        k, c, ios, sems, out = self.build(o, g, g_page0, out_mc)
        launch([(k, c, ios, sems)])
        return out

    def build(self, o, g, g_page0=0, out_mc=None, cores=None, wait=None, signal=None):
        """launch() part (kernels, cbs, ios, semaphores, out). cores: core pool; wait = (semaphore id, count): the readers
        wait for count producer bumps before reading o; signal = (semaphore id, [CoreCoord]): every core bumps it on each
        consumer core after its output tiles are written (a consumer waits for the number of sgate cores, self.ncores)."""
        NH, HD = o.shape[-2], o.shape[-1]
        HT = HD // 32
        jobs = NH * HT
        pool = cores
        nc = min(self.max_cores, jobs, len(pool) if pool else jobs)
        while jobs % nc:
            nc -= 1
        per = jobs // nc
        self.ncores = nc
        cores = pool[:nc] if pool else [ttnn.CoreCoord(i % self.g.x, i // self.g.x) for i in range(nc)]
        rectp = os.environ.get("SGATE_POOL", "")   # bsfp4 S33: "rect" = one rectangle (ink2's range census: 2 ranges here)
        if rectp == "rect99" and not pool and jobs > self.g.x:   # full-width rectangle, 1 tile per core, the last cores idle
            w_ = self.g.x
            h_ = -(-jobs // w_)
            per = 1
            nc = w_ * h_
            self.ncores = nc
            cores = [ttnn.CoreCoord(i % w_, i // w_) for i in range(nc)]
        elif rectp and not pool:
            best = None
            for w_ in range(1, self.g.x + 1):
                for h_ in range(1, self.g.y + 1):
                    a_ = w_ * h_
                    if a_ <= jobs and jobs % a_ == 0 and (best is None or a_ > best[0]):
                        best = (a_, w_, h_)
            nc, w_, h_ = best
            per = jobs // nc
            self.ncores = nc
            cores = [ttnn.CoreCoord(i % w_, i // w_) for i in range(nc)]
        sig = [0, 0]
        if signal is not None:
            nc_ = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(nc_)] + [v for n_ in nc_ for v in (n_.x, n_.y)]
        crs = (rect_crs(cores) if RECT else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, NH * HD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             out_mc or ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            n_ = per if i * per < jobs else 0   # rect99: idle cores past the last job
            rr[c.x][c.y] = [i * per, n_, o.buffer_address(), g.buffer_address(), g_page0] + (list(wait) if wait else [0, 0])
            rw[c.x][c.y] = [i * per, n_, out.buffer_address()] + sig
            rc[c.x][c.y] = [n_]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg,
            defines=[("SG_EARLY", "1")] if (wait and os.environ.get("SGATE_EARLY", "1") == "1" and per <= 2) else [])
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        cb = lambda i, n, f, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page)])
        cbs = [cb(0, 2, ttnn.bfloat16, 2048), cb(1, 2, ttnn.bfloat16, 2048), cb(2, 1, ttnn.bfloat16, 128), cb(16, 2, ttnn.bfloat16, 2048)]
        kernels = [
            kd("sgate_reader.cpp", [HT] + acc(o, g), rr, ttnn.ReaderConfigDescriptor()),
            kd("sgate_writer.cpp", [2048] + acc(out), rw, ttnn.WriterConfigDescriptor()),
            kd("sgate_compute.cpp", [], rc, cc),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=crs, initial_value=0)] if wait else []
        return kernels, cbs, [o, g, out], sems, out
