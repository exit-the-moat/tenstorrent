"""ink2 S117: export the port's BF8 weights (the exact values the cards compute with) from the tensor cache, as bf16 in
checkpoint orientation, for the quantized CPU reference (cpu_state_ref.py --qref). Host only (no device).
BF8 (bfloat8_b) values have <= 7 significant bits: exact in bf16 (asserted). bsfp4 layers (NVFP4 experts) are not
exported: the cards decode the checkpoint's own codes and scales, which the CPU reference dequantises the same way.
Out: /out/qref/attn_l<l>.pt (checkpoint key -> [out, in]), exp_l<l>.pt (gu [E, 2I, H] de-interleaved, dn [E, H, I]) for
the non-NVFP4 layers, head.pt (unembed [VOCAB, H])."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ttnn
import ink_w as W
from ink_bsfp4 import is_nvfp4

C = os.environ.get("INK_CACHE", "/out/cache")
OUT = os.environ.get("QREF", "/out/qref")
os.makedirs(OUT, exist_ok=True)


def load(name):
    t = ttnn.load_tensor(f"{C}/{name}.bf8_dtype_BFLOAT8_B_layout_TILE.tensorbin")
    x = ttnn.to_torch(t).float()
    b = x.bfloat16()
    assert torch.equal(b.float(), x), name + ": not exact in bf16"
    return b


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


ATT = {"wq": "wq_du", "wk": "wk_dv", "wv": "wv_dv", "wr": "wr_du", "wg": "gate_attn", "ws": "attn_sink_proj", "wo": "wo_ud"}
only = os.environ.get("ONLY")
for l in range(W.NL):
    if only and str(l) not in only.split(","):
        continue
    t0 = time.time()
    a = f"layers.{l}.attn."
    d, errs = {}, []
    for short, ck in ATT.items():
        ref = W.get(a + ck + ".weight").float()
        x = load(f"l{l}.{short}")[..., :ref.shape[1], :ref.shape[0]].reshape(ref.shape[1], ref.shape[0]).t().contiguous()
        d[f"model.llm.{a}{ck}.weight"] = x
        errs.append(f"{short} {rel(x, ref):.4f}")
    if l not in W.LOCAL:
        for c in ("k", "v"):
            ref = W.get(a + f"{c}_sconv.weight_proj").float()
            x = load(f"l{l}.{c}wproj")[..., :ref.shape[1], :ref.shape[0]].reshape(ref.shape[1], ref.shape[0]).t().contiguous()
            d[f"model.llm.{a}{c}_sconv.weight_proj"] = x
            errs.append(f"{c}wproj {rel(x, ref):.4f}")
    torch.save(d, f"{OUT}/attn_l{l}.pt")
    if not is_nvfp4(l):
        gu = load(f"l{l}.gu_all")[0].transpose(1, 2).contiguous()
        dn = load(f"l{l}.dn_all")[0].transpose(1, 2).contiguous()
        rg, rd = W.experts(l, [0, 77])
        errs.append(f"experts gu {rel(gu[[0, 77]], rg):.4f} dn {rel(dn[[0, 77]], rd):.4f}")
        torch.save({"gu": gu, "dn": dn}, f"{OUT}/exp_l{l}.pt")
    print(f"QREF l{l} ({time.time() - t0:.0f} s): rel. err vs checkpoint " + ", ".join(errs), flush=True)
if not only or "head" in only.split(","):
    ref = W.get("unembed.weight")[:W.VOCAB].float()
    x = load("lm_head")[..., :W.H, :W.VOCAB].reshape(W.H, W.VOCAB).t().contiguous()
    torch.save({"model.llm.unembed.weight": x}, f"{OUT}/head.pt")
    print(f"QREF head: rel. err vs checkpoint {rel(x, ref):.4f}", flush=True)
print("QREF_DONE", flush=True)
