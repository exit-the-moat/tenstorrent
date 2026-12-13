"""CPU reference dump for one step: per-block in/out hidden states at chosen blocks + the step's velocities.
Usage: python h3_refdump.py bundle.pt out.pt --step 0 --dump 0,1,25,49 [--dtype fp32]"""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_ref import RefH3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle"); ap.add_argument("out")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--dump", default="0,1,25,49")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--latents", default=None, help="state to evaluate at (latents.pt from a run); default = bundle start")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "8")))
    b = torch.load(a.bundle)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    ref = RefH3(dtype=dt, dit="transformer_ref" if b.get("workflow") == "ref2va" else "transformer")
    lat, aud = b["latents"], b["audio_latents"]
    if a.latents:
        L = torch.load(a.latents); lat, aud = L["latents"], L["audio_latents"]
    dump = set(int(x) for x in a.dump.split(",") if x != "")
    t0 = time.time()
    (v, au), d = ref.forward(b, lat, aud, a.step, dump=dump)
    out = {"step": a.step, "v": v.float(), "a": au.float(), "latents": lat, "audio_latents": aud, "dtype": a.dtype}
    out.update({k: t.to(torch.float32) for k, t in d.items()})
    torch.save(out, a.out)
    print(f"REFDUMP_DONE step {a.step} {time.time()-t0:.1f}s blocks {ref.timing}", flush=True)


if __name__ == "__main__":
    main()
