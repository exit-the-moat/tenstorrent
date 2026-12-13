import itertools, json, sys, time, torch, ttnn
dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=32768)
import os
NV, NJ, H, D = int(os.environ.get("SW_NV", 37296)), int(os.environ.get("SW_NJ", 606)), 56, 128
FLOP = 4 * (NV + NJ) ** 2 * H * D
torch.manual_seed(0)
def mk(n, dt):
    return ttnn.from_torch(torch.randn(1, H, n, D), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
grid = dev.compute_with_storage_grid_size()
res = []
try:
    base = {}
    for dt in (ttnn.bfloat8_b,):
        t = [mk(NV, dt) for _ in range(3)] + [mk(NJ, dt) for _ in range(3)]
        for fid, (qc, kc), approx in itertools.product(
                ("lofi",), [(256, 512), (256, 256), (512, 256), (128, 512), (256, 1024), (512, 512), (384, 512), (256, 768)], (False,)):
            if dt == ttnn.bfloat8_b and fid == "hifi2" and approx:
                continue
            try:
                cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=approx)
                ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity={"hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}[fid], math_approx_mode=False, fp32_dest_acc_en=False)
                o = ttnn.transformer.joint_scaled_dot_product_attention(*t, joint_strategy="rear", program_config=cfg, compute_kernel_config=ck)
                ttnn.synchronize_device(dev)
                tt = time.time()
                for _ in range(2):
                    for x in o: ttnn.deallocate(x)
                    o = ttnn.transformer.joint_scaled_dot_product_attention(*t, joint_strategy="rear", program_config=cfg, compute_kernel_config=ck)
                ttnn.synchronize_device(dev)
                s = (time.time() - tt) / 2
                ov = ttnn.to_torch(o[0])[:, :, :512].float()
                key = ("bf16" if dt == ttnn.bfloat16 else "bf8")
                if not base: base["o"] = ov
                b = base["o"].flatten(); c = ov.flatten()
                p = float(torch.corrcoef(torch.stack([b, c]))[0, 1])
                for x in o: ttnn.deallocate(x)
                r = dict(dt=key, fid=fid, q=qc, k=kc, approx=approx, s=round(s, 4), tflops=round(FLOP / s / 1e12, 1), pcc_vs_first=round(p, 6))
            except Exception as e:
                r = dict(dt=str(dt), fid=fid, q=qc, k=kc, approx=approx, err=repr(e)[:160])
            print("SWEEP", json.dumps(r), flush=True)
        for x in t: ttnn.deallocate(x)
finally:
    ttnn.close_mesh_device(dev)
print("SWEEP_DONE")
