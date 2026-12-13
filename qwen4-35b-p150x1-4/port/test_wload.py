import sys, torch
sys.path.insert(0, "/opt/qwen4/model")
from wload import dequant_fp8, load_bf16, scale_name
torch.manual_seed(0)
O, I = 300, 260                                    # partial edge blocks on both axes
w = (torch.randn(O, I) * 50).clamp(-400, 400).to(torch.float8_e4m3fn)
s = torch.rand(3, 3) * 0.1 + 0.01
ref = torch.zeros(O, I)
for o in range(O):
    for i in range(I):
        ref[o, i] = w[o, i].float() * s[o // 128, i // 128]
got = dequant_fp8(w, s)
assert got.dtype == torch.bfloat16 and got.shape == (O, I)
assert torch.allclose(got.float(), ref.to(torch.bfloat16).float(), rtol=0, atol=0), "dequant mismatch"
assert scale_name("model.x.experts.3.gate_proj.weight") == "model.x.experts.3.gate_proj.weight_scale_inv"
d = {"a.weight": w, "a.weight_scale_inv": s, "norm.weight": torch.ones(5, dtype=torch.bfloat16)}
assert load_bf16(d.__getitem__, "a.weight").dtype == torch.bfloat16
assert load_bf16(d.__getitem__, "norm.weight") is d["norm.weight"]
try:
    dequant_fp8(w, torch.ones(2, 3)); raise SystemExit("no shape check")
except AssertionError:
    pass
print("WLOAD_TEST_OK")
