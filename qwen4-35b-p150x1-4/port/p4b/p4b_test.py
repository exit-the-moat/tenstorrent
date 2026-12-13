# P4b: bsfp4 ExpertMM4 (Inkling's expert kernel) on Qwen4 shapes, synthetic E2M1 + E4M3 weights, one card.
# gate/up: K=H 2048, N=2I 1024 (tile-interleaved gate/up: tile 2m gate, 2m+1 up), act = silu(g)*u (BS_SILU)
# down: K=I 512, N=H 2048. Slot range jlo/jhi (in jobs; NT jobs per slot) = EP share of this card.
import os, sys, time, json
import numpy as np, torch, ttnn
sys.path.insert(0, "/w/model/p4b"); sys.path.insert(0, "/w/model/bsfp4/wrapper"); sys.path.insert(0, "/w/model/p2")
os.environ.setdefault("INK_BSFP4_DEFS", "BS_SILU=1")
os.environ.setdefault("INK_BSFP4_ROWACT", "0")
os.environ.setdefault("INK_BSFP4_KDIR", "/w/model/bsfp4/kernels")
import ink_bsfp4 as B
from p2_mesh import MC
H, I, K, E = 2048, 512, 8, 16
TAG = os.environ.get("TAG", "p4b")
BT = B.BT
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
mc = MC(trace_mb=64); m = mc.mesh
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

def _face(t):
    s = t.shape[:-2]
    return t.reshape(*s, 2, 16, 2, 16).swapaxes(-3, -2).reshape(*s, 1024)

def synth(seed, rows_n, KK):
    """random E2M1 nibbles nib[E, N, K] (-0 -> +0), E4M3 block scales sv[E, N, K/16], g[E]; returns the device BsW and
    the exact fp32 dequant Wd[E, K, N] (our packed N order)."""
    gg = torch.Generator().manual_seed(seed)
    nib = torch.randint(0, 16, (E, rows_n, KK), generator=gg)
    nib[nib == 8] = 0
    sv = (torch.rand(E, rows_n, KK // 16, generator=gg) * 0.9 + 0.1).to(torch.float8_e4m3fn)
    g = torch.rand(E, generator=gg) * 0.5 + 0.75
    mag = nib & 7; sgn = torch.where((nib & 8) > 0, -1.0, 1.0)
    Wd = sgn * LUT[mag] * sv.float().repeat_interleave(16, dim=2) * g.view(E, 1, 1)
    KT, NT = KK // 32, rows_n // 32
    # host pack, as ink_bsfp4.pack (SWAP layout), from the arrays above
    n8 = nib.numpy().astype(np.uint8)
    t = n8.reshape(E, NT, 32, KT, 32).transpose(0, 1, 3, 2, 4)
    fo = _face(np.ascontiguousarray(t))
    codes = (fo[..., 0::2] | (fo[..., 1::2] << 4)).astype(np.uint8)
    NSO = (KT + 15) // 16
    ext, goff, spg = B.s_layout(KT)
    scb = sv.view(torch.uint8).numpy()
    simg = np.zeros((E, NT, NSO * 32, 32), np.uint8)
    simg[:, :, :2 * KT] = scb.reshape(E, NT, 32, 2 * KT).transpose(0, 1, 3, 2)
    simg = simg.reshape(E, NT, NSO, 32, 32)
    simg = np.ascontiguousarray(simg.swapaxes(-1, -2))
    simg = _face(simg).reshape(E, NT, NSO * 1024)
    scales = np.zeros((E, NT, spg), np.uint8)
    scales[..., :ext] = simg[..., :ext]
    ghi = g.bfloat16(); glo = (g - ghi.float()).bfloat16()
    gw = (ghi.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) | ((glo.view(torch.int16).numpy().astype(np.uint32) & 0xFFFF) << 16)
    scales[..., goff:goff + 128] = np.repeat(gw.reshape(E, 1, 1), 32, axis=2).view(np.uint8).reshape(E, 1, 128)
    NB = KT // BT
    ctt = torch.from_numpy(np.ascontiguousarray(codes).view(np.int32).reshape(1, 1, E * NT * NB, BT * 128))
    stt = torch.from_numpy(np.ascontiguousarray(scales).view(np.int32).reshape(1, 1, E * NT, spg // 4))
    ct = ttnn.as_tensor(ctt, dtype=ttnn.uint32, layout=RM, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    st = ttnn.as_tensor(stt, dtype=ttnn.uint32, layout=RM, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    bytes_per_expert = (codes.nbytes + scales.nbytes) / E
    return B.BsW(ct, st, KK, rows_n, spg, goff), Wd.transpose(1, 2).contiguous(), bytes_per_expert

def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])

def ttime(fn, n=50):
    fn(); ttnn.synchronize_device(m)
    tid = ttnn.begin_trace_capture(m, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(m, tid, cq_id=0)
    ts = []
    for _ in range(9):
        t0 = time.time(); ttnn.execute_trace(m, tid, cq_id=0, blocking=False); ttnn.synchronize_device(m); ts.append(time.time() - t0)
    ttnn.release_trace(m, tid)
    return float(np.median(ts)) / n * 1e6

res = dict(TAG=TAG, rows=[])
try:
    emm = B.ExpertMM4(m)
    NTg, NTd = 2 * I // 32, H // 32          # gate/up N tiles 32, down N tiles 64
    gu, Wgu, bpe_gu = synth(11, 2 * I, H)
    dn, Wdn, bpe_dn = synth(12, H, I)
    res["bytes_per_expert_gu"] = bpe_gu; res["bytes_per_expert_dn"] = bpe_dn
    res["NT_gu"] = gu.NT; res["NT_dn"] = dn.NT
    torch.manual_seed(5)
    ids_t = torch.randperm(E)[:K].to(torch.int32)
    res["ids"] = ids_t.tolist()
    idt = ttnn.from_torch(ids_t.view(1, 1, 1, K), dtype=ttnn.uint16, layout=RM, device=m)
    x_t = torch.randn(1, 1, 1, H).bfloat16()
    a_t = (torch.randn(1, K, 1, I) * 0.5).bfloat16()
    xt = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=TILE, device=m, memory_config=ttnn.L1_MEMORY_CONFIG)
    at = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=TILE, device=m, memory_config=ttnn.L1_MEMORY_CONFIG)
    # references (fp32, dequantised device weights)
    ids_l = ids_t.tolist()
    y_raw_ref = torch.stack([x_t.float().reshape(H) @ Wgu[e] for e in ids_l])           # [K, 1024] tile-interleaved
    # act pairs gate = N cols 0..I-1, up = I..2I-1 (pack's de-interleaved layout; verified in p4b_dbg: PCC 1.0)
    gate_ref, up_ref = y_raw_ref[:, :I], y_raw_ref[:, I:]
    act_ref = (gate_ref * torch.sigmoid(gate_ref)) * up_ref                               # [K, I]
    o_ref = torch.stack([a_t.float()[0, s, 0] @ Wdn[e] for s, e in enumerate(ids_l)])     # [K, 2048]
    # 1) correctness, full 8 slots
    yg = ttnn.to_torch(ttnn.get_device_tensors(emm(xt, gu, idt, K, True, act=True))[0]).float().reshape(K, -1)
    od = ttnn.to_torch(ttnn.get_device_tensors(emm(at, dn, idt, K, False))[0]).float().reshape(K, -1)
    res["pcc_gu_silu_8"] = min(pcc(yg[s], act_ref[s]) for s in range(K))
    res["pcc_dn_8"] = min(pcc(od[s], o_ref[s]) for s in range(K))
    print("PCC gu(silu)", res["pcc_gu_silu_8"], "dn", res["pcc_dn_8"], flush=True)
    # 2) timing for slot ranges (EP1 / EP2 / EP4 per-card shares)
    for ns in (8, 4, 2):
        jhi = ns * NTg
        fg = lambda: emm(xt, gu, idt, K, True, act=True, jlo=0, jhi=ns * NTg)
        fd = lambda: emm(at, dn, idt, K, False, jlo=0, jhi=ns * NTd)
        tg = ttime(fg); td = ttime(fd)
        bytes_ = bpe_gu * ns + bpe_dn * ns
        row = dict(slots=ns, gu_us=round(tg, 1), dn_us=round(td, 1), tot_us=round(tg + td, 1), bytes=int(bytes_),
                   us_per_MB=round((tg + td) / (bytes_ / 1e6), 4), ceiling_us=round(bytes_ / 496e9 * 1e6, 2))
        yr_ = ttnn.to_torch(ttnn.get_device_tensors(fg())[0]).float().reshape(K, -1)
        odr_ = ttnn.to_torch(ttnn.get_device_tensors(fd())[0]).float().reshape(K, -1)
        row["pcc_gu_silu_min"] = round(min(pcc(yr_[s], act_ref[s]) for s in range(ns)), 6)
        row["pcc_dn_min"] = round(min(pcc(odr_[s], o_ref[s]) for s in range(ns)), 6)
        res["rows"].append(row); print(row, flush=True)
    # 3) PCC of a range (slots 2-3 as EP share) for the record
except Exception as ex:
    import traceback; res["error"] = traceback.format_exc()[-2000:]
    print(res["error"], flush=True)
print("JSON", json.dumps(res), flush=True)
print("P4B_DONE", flush=True)
