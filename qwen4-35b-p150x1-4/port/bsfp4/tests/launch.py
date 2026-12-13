"""bsfp4 side check: traced launch cost of a generic_op program vs core count (empty kernels)."""
import time, torch, ttnn
KD = "/w/model-bsfp4/bsfp4/k"
open(f"{KD}/empty_dm.cpp", "w").write('#include "api/dataflow/dataflow_api.h"\nvoid kernel_main() {}\n')
open(f"{KD}/empty_cmp.cpp", "w").write('#include "api/compute/common.h"\nvoid kernel_main() {}\n')
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=16 * 1024 * 1024)
G = dev.compute_with_storage_grid_size()
t0 = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
t1 = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def run(nc, nk, nargs, ncb, rect):
    if rect:
        rows = (nc + G.x - 1) // G.x
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(G.x - 1, rows - 1))]) if nc % G.x == 0 else None
        cores = [ttnn.CoreCoord(i % G.x, i // G.x) for i in range(nc)]
        if crs is None:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    else:
        cores = [ttnn.CoreCoord(i % G.x, i // G.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    ks = []
    for kk in range(nk):
        ra = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            ra[c.x][c.y] = [i] * nargs
        cfg = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor(), ttnn.ComputeConfigDescriptor()][kk]
        ks.append(ttnn.KernelDescriptor(kernel_source=f"{KD}/{'empty_cmp.cpp' if kk == 2 else 'empty_dm.cpp'}",
                                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                        compile_time_args=[], runtime_args=ra, config=cfg))
    cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)]) for i in range(ncb)]
    pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
    ttnn.generic_op([t0, t1], pd); ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(10):
        ttnn.generic_op([t0, t1], pd)
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(10):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t) / 100
    ttnn.release_trace(dev, tid)
    return dt


for nc in (1, 8, 32, 64, 110):
    for nk, nargs, ncb, rect in ((3, 5, 7, False), (3, 5, 7, True), (1, 0, 0, False), (3, 0, 7, False)):
        dt = run(nc, nk, nargs, ncb, rect)
        print(f"LAUNCH cores {nc:3d} kernels {nk} rtargs {nargs} cbs {ncb} {'rect ' if rect else 'cells'} {dt*1e6:7.2f} us", flush=True)
ttnn.close_device(dev)
print("LAUNCH_DONE")
