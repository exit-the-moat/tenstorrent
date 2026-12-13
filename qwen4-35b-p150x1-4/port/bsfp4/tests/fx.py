import numpy as np, torch, ttnn
KD = "/w/model-bsfp4/bsfp4/k"
dev = ttnn.open_device(device_id=0)
c = ttnn.CoreCoord(0, 0); crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
N = 4
rng = np.random.default_rng(1)
codes = rng.integers(0, 16, size=(N, 1024)).astype(np.uint8); codes[codes == 8] = 0
mb = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
E2 = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 0, -.5, -1, -1.5, -2, -2.5, -3, -3.5])
for force, pg in ((1, 512), (0, 576)):
    data = mb if pg == 512 else np.concatenate([np.full((N, 64), 128, np.uint8), mb], 1)
    t = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(data).view(np.int32).reshape(1, 1, N, pg // 4)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rr[0][0] = [t.buffer_address()]; rw[0][0] = [o.buffer_address()]; rc[0][0] = []
    acc = lambda x: list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    kd = lambda src, ct, r, cfg: ttnn.KernelDescriptor(kernel_source=f"{KD}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs, compile_time_args=ct, runtime_args=r, config=cfg)
    ks = [kd("fx_reader.cpp", [N, pg] + acc(t), rr, ttnn.ReaderConfigDescriptor()),
          kd("probe_writer.cpp", [N] + acc(o), rw, ttnn.WriterConfigDescriptor()),
          kd("fx_compute.cpp", [N, force], rc, ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True))]
    cbs = [ttnn.CBDescriptor(total_size=pg * 2, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=pg)]),
           ttnn.CBDescriptor(total_size=2048 * N, core_ranges=crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)])]
    ttnn.generic_op([t, o], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    out = ttnn.to_torch(o).float().numpy().reshape(32, N, 32).transpose(1, 0, 2)
    r = np.arange(32)[:, None]; nn = np.arange(32)[None, :]
    cidx = ((r // 16) * 2 + nn // 16) * 256 + (r % 16) * 16 + nn % 16
    exp = np.stack([E2[codes[i][cidx]] for i in range(N)])
    print(f"FX force {force} page {pg}: match {np.mean(out == exp)*100:.2f}%  sample got {out[0,0,:6]} exp {exp[0,0,:6]}", flush=True)
ttnn.close_device(dev)
