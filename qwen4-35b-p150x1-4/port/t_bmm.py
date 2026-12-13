"""Probe: 3D/4D batched matmul, f32 softmax, transpose(0,1) for a manual fp32 attention."""
import torch
import ttnn


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4,
                                               fp32_dest_acc_en=True, packer_l1_acc=False)
        torch.manual_seed(5)
        for shape in ("3d", "4d"):
            a = torch.randn(2, 64, 128)
            b = torch.randn(2, 128, 72)
            ref = torch.bmm(a, b)
            try:
                if shape == "3d":
                    ta = ttnn.from_torch(a, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                    tb = ttnn.from_torch(b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                    out = ttnn.matmul(ta, tb, compute_kernel_config=ckc, dtype=ttnn.float32)
                else:
                    ta = ttnn.from_torch(a.view(1, 2, 64, 128), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                    tb = ttnn.from_torch(b.view(1, 2, 128, 72), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                    out = ttnn.matmul(ta, tb, compute_kernel_config=ckc, dtype=ttnn.float32)
                o = ttnn.to_torch(out).float().reshape(2, 64, 72)
                d = (o - ref).abs()
                print("OK bmm", shape, "maxabs %.6f rel %.2e" % (d.max().item(), (d.norm() / ref.norm()).item()), flush=True)
            except Exception as e:
                print("FAIL bmm", shape, type(e).__name__, str(e)[:200], flush=True)
        # softmax f32
        s = torch.randn(2, 64, 72).float()
        refs = torch.softmax(s, dim=-1)
        try:
            ts = ttnn.from_torch(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            o = ttnn.to_torch(ttnn.softmax(ts, dim=-1)).float()
            print("OK softmax f32 maxabs %.6f" % (o - refs).abs().max().item(), flush=True)
        except Exception as e:
            print("FAIL softmax", str(e)[:200], flush=True)
        # transpose(0,1) on [16,8,128]
        x = torch.randn(16, 8, 128)
        tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        try:
            o = ttnn.to_torch(ttnn.transpose(tx, 0, 1)).float()
            print("OK transpose01 maxabs %.6f" % (o - x.transpose(0, 1)).abs().max().item(), flush=True)
        except Exception as e:
            print("FAIL transpose01", str(e)[:200], flush=True)
        # silu f32
        x = torch.randn(8, 64)
        tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        try:
            o = ttnn.to_torch(ttnn.silu(tx)).float()
            print("OK silu f32 maxabs %.6f" % (o - torch.nn.functional.silu(x)).abs().max().item(), flush=True)
        except Exception as e:
            print("FAIL silu", str(e)[:200], flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
