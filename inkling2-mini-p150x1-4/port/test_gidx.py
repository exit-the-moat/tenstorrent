"""ink2: BiasB GIDX (global decode index from pos on the card) vs the uploaded decode _idx rows, bitwise (one-shot and
blocked plans). usage: python test_gidx.py"""
import os, sys
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_biasb
from ink_biasb import BiasB, make_table
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
up = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev)  # noqa: E731
NH, HD, DREL, REXT = 24, 128, 16, 1024
S0 = 2 * NH * HD + NH * DREL
bb = BiasB(dev)
torch.manual_seed(0)
P = torch.randn(DREL, 1024) * 0.3
PT = up(make_table(P, HD), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
bad = 0
for L in (4096, 163840, 262144, 1048576):
    r = (torch.randn(1, 1, NH, DREL) * 0.2).bfloat16()
    y = torch.zeros(1, 1, 1, S0 + 32); y[..., S0:S0 + NH] = torch.randn(NH) * 2
    R, Y = up(r.float()), up(y.bfloat16().float())
    for p in [q for q in (0, 31, 1000, 1023, 1024, 5000, L // 2 + 7, L - 33) if q <= L - 33]:
        j = torch.arange(L); dist = p - j
        idx = torch.full((L,), 1025, dtype=torch.int32)
        ok = (dist >= 0) & (j < L - 1)
        near = ok & (dist < REXT)
        idx[near] = dist[near].int(); idx[ok & ~near] = 1024; idx[L - 1] = 1026
        IDXR = up(idx.reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        Z = up(torch.zeros(1, L, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        pos = ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, device=dev)
        nf = p // 32 + 1
        cols = torch.cat([torch.arange(nf * 32), torch.arange(L - 32, L)])
        for mp in ((10 ** 9, 0) if L <= 262144 else (0,)):
            ink_biasb.BB_MAXPER = mp
            a = ttnn.to_torch(bb(R, Y, PT, IDXR, L, NH, S0, pos=pos)).float()[0, 0, :NH, cols]
            b = ttnn.to_torch(bb(R, Y, PT, Z, L, NH, S0, pos=pos, gidx=REXT)).float()[0, 0, :NH, cols]
            same = bool(torch.equal(a, b))
            bad += int(not same)
            print(f"GIDX L {L} pos {p} maxper {mp}: bitwise {same}", flush=True)
ttnn.close_device(dev)
print("GIDX_DONE bad", bad)
