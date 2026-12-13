import sys, time, numpy as np, torch
sys.path.insert(0,"/w/model")
import flash_card as fc
p = fc.HostPLE(1)
print("threads", torch.get_num_threads())
hy = torch.randn(10240)
for t, tok in enumerate([100, 2000, 300, 44, 5555, 77, 888, 9999, 1234, 4321]*3):
    ts = time.time(); p(tok, hy); dt = time.time() - ts
    if t % 10 == 9: print(f"ple {dt*1e3:.1f} ms; cum rows/mv {p.tt*1e3/ (t+1)}", flush=True)
