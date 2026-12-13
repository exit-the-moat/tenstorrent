"""Merge a MiniMax H3 PEFT LoRA into the FULL bf16 transformer weights (fp32 math on the host), shard by shard.
W' = W + scale * (B @ A), scale = lora_scale * alpha / rank (Minimax-H3-Turbo loader: alpha 8, rank 128 -> 0.0625).
Output: a complete diffusers transformer folder (same shard layout, bf16, config + index copied).
Usage: h3_lora_merge.py <src_subdir> <lora.safetensors> <dst_dir> [--alpha 8] [--lora-scale 1.0]"""
import argparse, json, os, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("lora"); ap.add_argument("dst")
ap.add_argument("--alpha", type=float, default=8.0); ap.add_argument("--lora-scale", type=float, default=1.0)
a = ap.parse_args()
torch.set_num_threads(8)
src = os.path.join("/opt/llm/hf/minimax-h3", a.src)
os.makedirs(a.dst, exist_ok=True)
idx = json.load(open(os.path.join(src, "diffusion_pytorch_model.safetensors.index.json")))
L = safe_open(a.lora, "pt")
lk = list(L.keys())
mods = {k[: -len(".lora_A.default.weight")] for k in lk if k.endswith(".lora_A.default.weight")}
rank = L.get_slice(next(k for k in lk if k.endswith("lora_A.default.weight"))).get_shape()[0]
scale = a.lora_scale * a.alpha / rank
print(f"modules={len(mods)} rank={rank} scale={scale}", flush=True)
used = set()
t0 = time.time()
for shard in sorted(set(idx["weight_map"].values())):
    out = {}
    with safe_open(os.path.join(src, shard), "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            m = k[: -len(".weight")] if k.endswith(".weight") else None
            if m in mods:
                A = L.get_tensor(m + ".lora_A.default.weight").float()
                B = L.get_tensor(m + ".lora_B.default.weight").float()
                t = (t.float() + scale * (B @ A)).to(t.dtype)
                used.add(m)
            out[k] = t.contiguous()
    tmp = os.path.join(a.dst, shard + ".tmp")
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(a.dst, shard))
    print(f"{shard} done ({len(used)} modules merged so far) {time.time()-t0:.0f}s", flush=True)
    del out
missing = mods - used
print("MERGE_CHECK missing", len(missing), sorted(missing)[:5], flush=True)
for fn in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
    shutil.copy(os.path.join(src, fn), os.path.join(a.dst, fn))
json.dump({"source": src, "lora": a.lora, "alpha": a.alpha, "rank": rank, "lora_scale": a.lora_scale, "scale": scale,
           "merged_modules": len(used), "dtype": "bf16 (original precision), delta computed in fp32"},
          open(os.path.join(a.dst, "MERGE_INFO.json"), "w"), indent=1)
print("MERGE_DONE" if not missing else "MERGE_FAILED", flush=True)
