"""ink2: sky (24 tokens) all-position logits with ConvPF on / off vs the bf16 golden: per position the top-1 match and
the golden's top-2 margin, plus the device margin (prints only)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
import torch, ttnn
import ink_w as W
from ink_open import dev_kw
from ink_tt import InklingTT
import ink_prefill
from ink_prefill import Prefill
dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=400 << 20, **dev_kw())
m = InklingTT(dev); m.capture(); pf = Prefill(m)
g = torch.load('/out/golden/bf16/sky.pt'); ids = g['ids'].tolist(); gl = g['logits'].float()
q = torch.load('/out/golden/qfp32/sky.pt'); ql = q['logits'].float()
n = len(ids)
for cpf in (0, 1, 0, 1):
    ink_prefill.CPF = bool(cpf)
    m.reset()
    lg = pf(ids, all_logits=True)[:, :W.VOCAB].float()
    t = lg.argmax(-1); gt = gl.argmax(-1); qt = ql.argmax(-1)
    bad = [i for i in range(n - 16, n) if t[i] != gt[i]]
    msg = []
    for i in bad:
        gs = gl[i].topk(2); ds = lg[i].topk(2); qs = ql[i].topk(2)
        msg.append(f'pos {i}: dev {int(t[i])} ({float(ds.values[0]-ds.values[1]):.3f}) golden {int(gt[i])} (margin {float(gs.values[0]-gs.values[1]):.3f}) qfp32 {int(qt[i])} (margin {float(qs.values[0]-qs.values[1]):.3f})')
    print(f'SKY cpf {cpf}: last-16 top-1 {16 - len(bad)}/16; vs qfp32 {int((t[n-16:] == qt[n-16:]).sum())}/16; ' + '; '.join(msg), flush=True)
ttnn.close_device(dev)
print('SKY_DONE', flush=True)
