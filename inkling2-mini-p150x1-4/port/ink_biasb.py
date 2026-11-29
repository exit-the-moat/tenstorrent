"""ink2: attention bias builder for one token (kernels/biasb_*): bias [1,1,NH,slots] bf16 (the sdpa_decode mask, sqrt(d)
folded in) = r_ext @ PT[idx]^T with r_ext = [r (16 rel dims) | sink | 1] per head and the per-layer table
PT [TBL, 32] = [sqrt(d) P | sqrt(d) * [t == 1026] | -1e30 * [t masked] | 0]. Replaces r @ P, the sink slice / typecast /
transpose / mul / add / add chain, the per-step one-hot map and the gather matmul."""
import math, os, struct
import torch
import ttnn
from ink_crs import rect_crs

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
# ink2 (28 Nov): long caches build the bias in blocks of BB_BLK slot tiles per core (G / table / index CBs sized by the
# block, not by the cache), so L1 no longer grows with INK_L. Only where a core holds more than BB_MAXPER tiles (80 = the
# gated 163,840-slot global cache on 64 cores): shorter caches keep the one-shot plan unchanged. Bitwise: every output
# tile is the same single matmul of the same inputs.
BB_BLK = int(os.environ.get("INK_BB_BLK", "32"))
BB_MAXPER = int(os.environ.get("INK_BB_MAXPER", "80"))


def make_table(P, hd, tbl=1056, sink=1026, masked=(1025,), mask_from=1027, neg=-1e30):
    """P [16, >=1024] torch -> PT [tbl, 32] (bf16 values, ROW_MAJOR rows of 64 B)."""
    pt = torch.zeros(tbl, 32)
    pt[:P.shape[1], :16] = P.float().t() * math.sqrt(hd)
    pt[sink, 16] = math.sqrt(hd)
    for m in masked:
        pt[m, 17] = neg
    pt[mask_from:, 17] = neg
    return pt


class BiasB:
    def __init__(self, mesh, max_cores=64):
        self.mesh, self.max_cores = mesh, max_cores
        self.g = mesh.compute_with_storage_grid_size()

    def __call__(self, r, y, pt, idxr, nslots, nh, s0, rnorm=None, pos=None, nrt=None, gidx=0):
        from ink_hnorm import launch
        k, c, ios, out = self.build(r, y, pt, idxr, nslots, nh, s0, rnorm, pos=pos, nrt=nrt, gidx=gidx)
        launch([(k, c, ios)])
        return out

    def sem_desc(self, sem_id):
        """S35: the wait semaphore on the cores of the last build (the consumer part declares it)."""
        return ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=self._last_crs, initial_value=0)

    def build(self, r, y, pt, idxr, nslots, nh, s0, rnorm=None, row0=0, max_cores=None, cores=None, pos=None, nrt=None,
              wait=None, signal=None, gidx=0):
        """pos / nrt (S8d): only the filled slot tiles 0 .. min(pos // 32, nrt - 1) + the sink tile are built (the other
        tiles of the output stay unwritten: only for AttD with the chunk skip)."""
        """rnorm = (rscale [1,1,NH,16] fp32, threshold, first page of the r part in y): r is read raw from y and
        L2-clipped in the kernel (S7r); r may then be None."""
        nt = nslots // 32
        assert not gidx or pos is not None, "gidx: the index comes from pos"
        pool = cores   # megakernel phases: an explicit core pool (e.g. the columns next to a projection stream)
        nc = min(max_cores or self.max_cores, nt, len(pool) if pool else nt)
        while nt % nc:
            nc -= 1
        per = nt // nc
        cores = pool[:nc] if pool else [ttnn.CoreCoord(i % self.g.x, row0 + i // self.g.x) for i in range(nc)]
        rn = rnorm is not None
        if rn:
            r = y
            if not hasattr(self, '_ones'):
                self._ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh)
        sc = rnorm[0] if rn else pt
        one = self._ones if rn else r
        crs = rect_crs(cores)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nh, nslots]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        sig = []
        if signal is not None:   # S35: (semaphore id, [logical consumer cores]) after the bias tiles
            ncs = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(ncs)] + [v for n_ in ncs for v in (n_.x, n_.y)]
        assert wait is None or rnorm is not None, "biasb wait: RN path only"
        self._last_crs = crs
        self._last_ncores = len(cores)   # S36
        for i, c in enumerate(cores):
            rr[c.x][c.y] = [r.buffer_address(), y.buffer_address(), pt.buffer_address(), idxr.buffer_address(), i, nc, nslots,
                            sc.buffer_address(), one.buffer_address(), pos.buffer_address() if pos is not None else 0,
                            4 * pos.shape[-1] if pos is not None else 0, nrt or nt] + (list(wait) if wait else [])
            rw[c.x][c.y] = [out.buffer_address()] + sig
            rc[c.x][c.y] = [0]
        kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
            compile_time_args=ct, runtime_args=rt, config=cfg,
            defines=([("BB_WAIT", "1")] if wait is not None else []) + ([("BB_SIG", "1")] if signal is not None else [])
            + ([("BB_GIDX", "1")] if gidx else []))
        cb = lambda i, size, page, fmt=ttnn.bfloat16: ttnn.CBDescriptor(total_size=size, core_ranges=crs, format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
        F = ttnn.float32
        blk = BB_BLK if (BB_BLK > 0 and per > BB_MAXPER) else 0   # ink2: blocked plan
        gt, st_ = (2 * blk, blk) if blk else (per, per)   # G double-buffered by block; staging / index / out one block
        cbs = [cb(0, 2048, 2048), cb(1, 2048 * gt, 2048), cb(2, st_ * 32 * 64, st_ * 32 * 64), cb(3, max(64, st_ * 128), max(64, st_ * 128)),
               cb(4, 128 + 32 * 64, 128 + 32 * 64), cb(16, 2048 * st_, 2048)]
        if rn:
            cbs += [cb(5, 4096, 4096, F), cb(6, 2048, 2048), cb(7, 2048, 2048), cb(8, 4096, 4096, F), cb(9, 4096, 4096, F),
                    cb(10, 4096, 4096, F), cb(11, 2048, 2048), cb(12, 2048, 2048)]
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        if rn:
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (5, 8, 10):
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
        thr_bits = struct.unpack("<I", struct.pack("<f", float(rnorm[1])))[0] if rn else 0
        kernels = [kd("biasb_reader.cpp", [nh, pt.shape[0], s0, int(rn), rnorm[2] if rn else 0, blk, int(gidx)] + acc(r, y, pt, idxr, pos if pos is not None else idxr), rr,
                      ttnn.ReaderConfigDescriptor()),
                   kd("biasb_writer.cpp", [nt] + acc(out), rw, ttnn.WriterConfigDescriptor()),
                   kd("biasb_compute.cpp", [int(rn), thr_bits, blk], rc, cc)]
        ios = [r, y, pt, idxr, out] + ([sc, one] if rn else []) + ([pos] if pos is not None else [])
        if gidx:   # ink2: the writer's zero tile (far tiles)
            cbs.append(cb(26, 2048, 2048))
        for i_, sz in ((23, 64), (24, 64), (25, 64)):   # S8d: position page, meta for compute / writer
            cbs.append(ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i_, data_format=ttnn.uint32, page_size=sz)]))
        return kernels, cbs, ios, out
