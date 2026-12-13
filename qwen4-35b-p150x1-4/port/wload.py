"""Weight loading for the flash1 family, with FP8 checkpoints (Qwen4-35B-A3B-FP8, P1).

The FP8 repo stores a linear weight as F8_E4M3 `<X>.weight` [O, I] plus an F32 inverse scale per 128 x 128 block
`<X>.weight_scale_inv` [ceil(O/128), ceil(I/128)]:  W[o, i] = w[o, i] * scale_inv[o // 128, i // 128].
Tensors without an FP8 dtype (BF16 norms, router, hyper connections, ...) are returned unchanged.
Checkpoints that fuse the experts (Flash-Next: `mlp.experts.gate_up_proj`, `mlp.experts.down_proj`, BF16) use the same
ExpertSource.block() call as the per-expert FP8 layout (`mlp.experts.<e>.gate_proj/up_proj/down_proj.weight`).
"""
import os
import torch

BLOCK = 128
FP8_DTYPES = tuple(getattr(torch, n) for n in ("float8_e4m3fn",) if hasattr(torch, n))


def scale_name(name):
    """`X.weight` -> `X.weight_scale_inv` (the FP8 repo's naming)."""
    if name.endswith(".weight"):
        return name[: -len(".weight")] + ".weight_scale_inv"
    return name + "_scale_inv"


def dequant_fp8(w, scale_inv, block=BLOCK, out_dtype=torch.bfloat16):
    """FP8 [O, I] * per-block F32 inverse scale -> `out_dtype` [O, I]. Edge blocks may be partial."""
    assert w.dim() == 2, w.shape
    O, I = w.shape
    bo, bi = (block, block) if isinstance(block, int) else block
    s = scale_inv.float()
    want = ((O + bo - 1) // bo, (I + bi - 1) // bi)
    assert tuple(s.shape) == want, f"scale {tuple(s.shape)} != {want} for weight {tuple(w.shape)}"
    s = s.repeat_interleave(bo, 0)[:O].repeat_interleave(bi, 1)[:, :I]
    return (w.float() * s).to(out_dtype)


def load_bf16(get, name):
    """get(key) -> tensor. FP8 weights come back dequantised to BF16; anything else unchanged."""
    w = get(name)
    if w.dtype in FP8_DTYPES:
        return dequant_fp8(w, get(scale_name(name)))
    return w


class ExpertSource:
    """Routed-expert blocks for convert.py: block(L, e0, n) -> (gu [n, 2I, H], dn [n, H, I]) float32 numpy.
    gu rows are [gate | up] (the layout convert.py packs as gate_up^T). Flash-Next fused BF16 tensors and the Qwen4
    per-expert FP8 tensors give the same layout, so the packed bytes are identical for the same weights."""

    def __init__(self, md, wm):
        self.md, self.wm, self.h = md, wm, {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.h.clear()

    def _handle(self, name):
        f = self.wm[name]
        if f not in self.h:
            from safetensors import safe_open
            self.h[f] = safe_open(os.path.join(self.md, f), framework="pt")
        return self.h[f]

    def _one(self, name):
        return load_bf16(lambda k: self._handle(k).get_tensor(k), name)

    def block(self, L, e0, n):
        pre = "mtp.layers.0.mlp.experts." if L == "mtp" else f"model.language_model.layers.{L}.mlp.experts."
        if pre + "gate_up_proj" in self.wm:                  # fused (Flash-Next)
            gu = self._handle(pre + "gate_up_proj").get_slice(pre + "gate_up_proj")[e0:e0 + n].float().numpy()
            dn = self._handle(pre + "down_proj").get_slice(pre + "down_proj")[e0:e0 + n].float().numpy()
            return gu, dn
        gu, dn = [], []                                      # per expert (Qwen4-FP8)
        for e in range(e0, e0 + n):
            g = self._one(f"{pre}{e}.gate_proj.weight")
            u = self._one(f"{pre}{e}.up_proj.weight")
            gu.append(torch.cat([g, u], 0))
            dn.append(self._one(f"{pre}{e}.down_proj.weight"))
        return torch.stack(gu).float().numpy(), torch.stack(dn).float().numpy()
