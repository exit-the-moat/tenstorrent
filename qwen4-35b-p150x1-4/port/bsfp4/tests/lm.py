import numpy as np, torch, ttnn
KD = "/w/model-bsfp4/bsfp4/k"
dev = ttnn.open_device(device_id=0)
c = ttnn.CoreCoord(0, 0); crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
rng = np.random.default_rng(1)
codes = rng.integers(0, 16, size=1024).astype(np.uint8); codes[codes == 8] = 0
mb = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
t = ttnn.from_torch(torch.from_numpy(mb.view(np.int32).reshape(1, 1, 1, 128).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
r = np.arange(32)[:, None]; nn = np.arange(32)[None, :]
cidx = ((r // 16) * 2 + nn // 16) * 256 + (r % 16) * 16 + nn % 16
exp = E2[codes[cidx]]
V = [("sfpi", 0, 0, 0, 0, 3)]
for madb in (0x40 | 4, 0x00 | 4, 0x40 | (1 << 3) | 4):
    for stb in (0x40 | (1 << 3) | 3, 0x40 | (2 << 3) | 3, 0x00 | (1 << 3) | 3):
        for misc in (0x110, 0x0):
            V.append((f"mad{madb:#x} st{stb:#x} misc{misc:#x}", 1, madb, stb, misc, 3))
for name, mode, madb, stb, misc, vd in V:
    o = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rr[0][0] = [t.buffer_address()]; rw[0][0] = [o.buffer_address()]; rc[0][0] = []
    acc = lambda x: list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    kd = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(kernel_source=f"{KD}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
    ks = [kd("fx_reader.cpp", [1, 512] + acc(t), rr, ttnn.ReaderConfigDescriptor()),
          kd("probe_writer.cpp", [1] + acc(o), rw, ttnn.WriterConfigDescriptor()),
          kd("lm_compute.cpp", [mode, madb, stb, misc, vd], rc, ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True))]
    cbs = [ttnn.CBDescriptor(total_size=1024, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=512)]),
           ttnn.CBDescriptor(total_size=2048, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)])]
    try:
        ttnn.generic_op([t, o], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        out = ttnn.to_torch(o).float().numpy().reshape(32, 32)
        print(f"LM {name:34s} match {np.mean(out == exp)*100:6.2f}%  sample {out[0,:6]} exp {exp[0,:6]}", flush=True)
    except Exception as e:
        print(f"LM {name} FAILED {str(e)[:120]}", flush=True)
ttnn.close_device(dev)
