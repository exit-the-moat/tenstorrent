# HC post on the device (row-parallel, PFL_HC_KERNEL): mixed and injb from g (sigmoid gates), hn (normed streams,
# flat [1,1,M,4H]) and l (inject logits [1,1,M,32]); one core per 32-row tile row. Kernels: kernels/hcpostP_*.cpp
# (reader / writer, row base offsets) and kernels/hcpost_compute.cpp (flash2 library, unchanged).
import os, struct
import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hcpost", "kernels")
HC = 4
_SEL = {}


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _cbd(crs, items):
    cbs, utd = [], [ttnn.UnpackToDestMode.Default] * 64
    for i, (nt, f32, u) in items.items():
        if u:
            utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ps = 4096 if f32 else 2048
        cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=ps)]))
    return cbs, utd


def _sel(dev):
    k = id(dev)
    if k not in _SEL:
        sel = torch.zeros(1, 1, HC * 32, 32)
        for j in range(HC):
            sel[0, 0, j * 32 + j, :] = 1.0
        _SEL[k] = ttnn.from_torch(sel.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return _SEL[k]


def post(g, hn, l, combine):
    """g, hn: [1, 1, M, HC*H] bf16 TILE; l: [1, 1, M, 32] (combine). -> mixed [1, 1, M, H], injb [1, HC, M, H] | None."""
    dev = g.device()
    M, H = g.shape[-2], g.shape[-1] // HC
    NT, MT = H // 32, M // 32
    grid = dev.compute_with_storage_grid_size()
    mixed = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    injb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                          ttnn.DRAM_MEMORY_CONFIG) if combine else None
    sel = _sel(dev) if combine else g
    lt = l if combine else g
    comb = int(bool(combine))
    n = MT
    assert n <= grid.x * grid.y, (n, grid)
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]
    crs = ttnn.num_cores_to_corerangeset(n, grid, True)
    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for r, c in enumerate(cores):
        rr[c.x][c.y] = [g.buffer_address(), hn.buffer_address(), lt.buffer_address(), sel.buffer_address(), 0, r * HC * NT, r]
        rw[c.x][c.y] = [mixed.buffer_address(), injb.buffer_address() if combine else mixed.buffer_address(), 0, r * NT, r * NT]
        rc[c.x][c.y] = []
    cbs, utd = _cbd(crs, {0: (4, 0, 0), 1: (4, 0, 0), 2: (1, 0, 0), 3: (4, 0, 0), 16: (2, 0, 0), 17: (4, 0, 0),
                          24: (4, 0, 0), 25: (2, 0, 0)})
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    cc.unpack_to_dest_mode = utd
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    it = injb if combine else mixed
    kernels = [kd("hcpostP_reader.cpp", [NT, NT, comb] + acc(g, hn, lt, sel), rr, ttnn.ReaderConfigDescriptor()),
               kd("hcpostP_writer.cpp", [NT, NT, comb, MT * NT] + acc(mixed, it), rw, ttnn.WriterConfigDescriptor()),
               kd("hcpost_compute.cpp", [NT, comb, _bits(0.25), _bits(2.0)], rc, cc)]
    io = [g, hn, lt, sel, mixed] + ([injb] if combine else [])
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return mixed, injb