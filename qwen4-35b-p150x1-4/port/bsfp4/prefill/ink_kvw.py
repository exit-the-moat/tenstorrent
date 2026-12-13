"""bsfp4 TR3: chunk-params device tensor + the trace-safe prefill K/V cache write (kernels/kvw_dm.cpp).

ChunkParams: one uint32 [1,1,1,16] row-major DRAM tensor (64 B, one page) per Prefill, written by the host before each
chunk (never during a capture). Words (agreed layout, ink2's kernels read the same tensor):
  0 p0, 1 n (valid rows), 2 M, 3 p0 % WIN (ring offset), 4 (p0 // 32) % (WIN // 32) (ring slot tile), 5 A (key span),
  6 St (key bucket), 7 Bs (band start), 8 bucket id, 9 kvpf_ok, 10-15 reserved (0). Agreed with ink2 24 Nov.
KVW.write(cache, new, loc): the n valid rows of new [1,NKV,M,128] into cache at p0.. (ring slots for local visits); same
values as Prefill.kv_write (the concat + copy of the whole cache), one program whose args do not depend on p0 / n."""
import os
import torch
import ttnn
import ink_w as W

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class ChunkParams:
    def __init__(self, dev):
        self.dev = dev
        self.t = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.vals = None

    def set(self, p0, n, M, A=0, St=0, Bs=0, bucket=0, kvpf_ok=0):
        v = [p0, n, M, p0 % W.WIN, (p0 // 32) % (W.WIN // 32), A, St, Bs, bucket, kvpf_ok] + [0] * 6
        if v == self.vals:
            return
        self.vals = v
        h = ttnn.from_torch(torch.tensor(v, dtype=torch.int32).reshape(1, 1, 1, 16), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(h, self.t)


class KVW:
    def __init__(self, dev, cp, ncores=int(os.environ.get("INK_KVW_CORES", "64"))):
        self.dev, self.cp = dev, cp
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:ncores]

    def write(self, cache, new, loc):
        from ink_crs import rect_crs
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        NKV = int(new.padded_shape[1])
        MT = int(new.padded_shape[2]) // 32
        CS = int(cache.padded_shape[2]) // 32
        tasks = [(h << 8) | t for t in range(MT) for h in range(NKV)]
        nc = min(len(self.cores), len(tasks))
        cores = self.cores[:nc]
        crs = rect_crs(cores)
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            mt = tasks[i::nc]
            rt[c.x][c.y] = [new.buffer_address(), cache.buffer_address(), self.cp.t.buffer_address(), len(mt)] + mt
        kd = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/kvw_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                   core_ranges=crs, compile_time_args=[CS, MT, 1 if loc else 0, W.WIN // 32]
                                   + acc(new, cache, self.cp.t), runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        cbs = [ttnn.CBDescriptor(total_size=s, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=s)]) for i, s in ((0, 2048), (1, 64))]
        ttnn.generic_op([new, cache, self.cp.t], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))
