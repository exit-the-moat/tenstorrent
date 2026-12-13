import torch, ttnn
dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
E2 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
x = torch.randn(32, 1024).bfloat16().float()
V = E2[torch.randint(0, 16, (1024, 32))]
ref = x.double() @ V.double()
up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for fid in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
    cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True, packer_l1_acc=False)
    y1 = ttnn.to_torch(ttnn.matmul(up(x), up(V), compute_kernel_config=cfg, dtype=ttnn.float32)).double()
    y2 = ttnn.to_torch(ttnn.matmul(up(V.t().contiguous()), up(x.t().contiguous()), compute_kernel_config=cfg, dtype=ttnn.float32)).double().t()
    e = lambda y: ((y - ref).norm() / ref.norm()).item()
    print(f"FID {fid}: x in in0 (srcB) err {e(y1):.2e} | x in in1 (srcA) err {e(y2):.2e}", flush=True)
ttnn.close_device(dev)
