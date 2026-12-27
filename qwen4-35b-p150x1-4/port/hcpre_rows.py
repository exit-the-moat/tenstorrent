# HC pre on the device (row-parallel, PFL_HC_PRE): hcat = flat [1, 1, M, 4H] of hn_j = rms_norm(h_j) * (1 + w_j) for the
# 4 streams (the chain's hfull sliced and concatenated). One core per 32-row tile row; kernels/hcpreP_*.cpp.
import os
import struct
import torch
import ttnn

from flash_card import EPS

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hcpost", "kernels")
HC = 4
_NW = {}
_ONES = {}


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


def _nw32(gr, dev):
    """(1 + w) per stream, expanded to 32 rows: [1, HC, 32, H] bf16 TILE (cached per gate)."""
    k = id(gr)
    if k not in _NW:
        nw = ttnn.to_torch(ttnn.get_device_tensors(gr.nw)[0]).float().reshape(HC, -1)
        H = nw.shape[-1]
        t = nw.view(1, HC, 1, H).expand(1, HC, 32, H).contiguous().to(torch.bfloat16)
        _NW[k] = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return _NW[k]


def _ones(dev):
    k = id(dev)
    if k not in _ONES:
        _ONES[k] = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return _ONES[k]


def pre(h, gr):
    """h [1, HC, M, H] bf16 TILE -> hcat [1, 1, M, HC*H] bf16 TILE (DRAM)."""
    dev = h.device()
    M, H = h.shape[-2], h.shape[-1]
    NT, MT = H // 32, M // 32
    grid = dev.compute_with_storage_grid_size()
    assert MT <= grid.x * grid.y, (MT, grid)
    hcat = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, HC * H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    nw32, ones = _nw32(gr, dev), _ones(dev)
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(MT)]
    crs = ttnn.num_cores_to_corerangeset(MT, grid, True)
    acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
    rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for r, c in enumerate(cores):
        rr[c.x][c.y] = [h.buffer_address(), nw32.buffer_address(), ones.buffer_address(), r * NT]
        rw[c.x][c.y] = [hcat.buffer_address(), r]
        rc[c.x][c.y] = []
    cbs, utd = _cbd(crs, {0: (2, 0, 0), 1: (2, 0, 0), 2: (1, 0, 0), 16: (2, 0, 0), 24: (NT, 1, 0), 25: (2, 0, 0),
                          26: (1, 1, 1), 27: (1, 1, 1)})
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
    cc.unpack_to_dest_mode = utd
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                                         core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    kernels = [kd("hcpreP_reader.cpp", [NT, MT * NT] + acc(h, nw32, ones), rr, ttnn.ReaderConfigDescriptor()),
               kd("hcpreP_writer.cpp", [NT] + acc(hcat), rw, ttnn.WriterConfigDescriptor()),
               kd("hcpreP_compute.cpp", [NT, _bits(1.0 / H), _bits(EPS)], rc, cc)]
    ttnn.generic_op([h, nw32, ones, hcat], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return hcat