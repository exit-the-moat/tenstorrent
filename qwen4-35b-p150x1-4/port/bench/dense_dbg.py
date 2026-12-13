"""stk: why does the dense SDPA decode disagree with the torch reference? Variants at one position, PCC vs torch."""
import sys, traceback
import torch
import ttnn

HD, NH, NKV = 256, 24, 2
G = NH // NKV
S, P = 4096, 116
SCALE = HD ** -0.5


def say(*a):
    print("[dbg]", *a, flush=True)


def pcc(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def ref_out(q_t, K, V, p, mapping):
    rt = torch.zeros(NH, HD)
    for h in range(NH):
        g = mapping(h)
        sc = (q_t[0, h, 0].float() @ K[0, g, : p + 1].float().T) * SCALE
        rt[h] = torch.softmax(sc, -1) @ V[0, g, : p + 1].float()
    return rt


def main():
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=256 << 20)
    torch.manual_seed(0)
    K = torch.randn(1, NKV, S, HD) * 0.5
    V = torch.randn(1, NKV, S, HD) * 0.5
    q_t = torch.randn(1, NH, 1, HD) * 0.5
    k_d = ttnn.from_torch(K.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    v_d = ttnn.from_torch(V.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cur = ttnn.from_torch(torch.tensor([P], dtype=torch.int32), dtype=ttnn.int32, device=dev)
    q_dev = ttnn.permute(ttnn.from_torch(q_t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=dev), (0, 2, 1, 3))        # [1,1,24,256]
    cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                 q_chunk_size=0, k_chunk_size=128)
    grp = lambda h: h // G            # contiguous groups (our layout)
    inter = lambda h: h % NKV         # interleaved heads

    # A: padded 32 heads, full cache, our current call
    try:
        qp = ttnn.pad(q_dev, padding=[(0, 0), (0, 0), (0, 32 - NH), (0, 0)], value=0.0)
        o = ttnn.transformer.scaled_dot_product_attention_decode(qp, k_d, v_d, cur_pos_tensor=cur, scale=SCALE,
                                                                 program_config=cfg)
        out = ttnn.to_torch(ttnn.slice(o, [0, 0, 0, 0], [1, 1, NH, HD])).float().reshape(NH, HD)
        say(f"A padded32 full-cache: PCC vs contiguous-group ref {pcc(out, ref_out(q_t, K, V, P, grp)):.4f}  "
            f"vs interleaved ref {pcc(out, ref_out(q_t, K, V, P, inter)):.4f}")
    except Exception as e:
        say("A FAILED", repr(e)); traceback.print_exc()

    # B: unpadded 24 heads
    try:
        o = ttnn.transformer.scaled_dot_product_attention_decode(q_dev, k_d, v_d, cur_pos_tensor=cur, scale=SCALE,
                                                                 program_config=cfg)
        out = ttnn.to_torch(o).float().reshape(NH, HD)
        say(f"B unpadded24: PCC vs contiguous ref {pcc(out, ref_out(q_t, K, V, P, grp)):.4f}")
    except Exception as e:
        say("B FAILED", repr(e))

    # C: one call per KV head (NKV=1 caches), 12 heads padded to 32
    try:
        outs = []
        for g in range(NKV):
            kg = ttnn.slice(k_d, [0, g, 0, 0], [1, g + 1, S, HD])
            vg = ttnn.slice(v_d, [0, g, 0, 0], [1, g + 1, S, HD])
            qg = ttnn.slice(q_dev, [0, 0, g * G, 0], [1, 1, (g + 1) * G, HD])
            qg = ttnn.pad(qg, padding=[(0, 0), (0, 0), (0, 32 - G), (0, 0)], value=0.0)
            o = ttnn.transformer.scaled_dot_product_attention_decode(qg, kg, vg, cur_pos_tensor=cur, scale=SCALE,
                                                                     program_config=cfg)
            outs.append(ttnn.slice(o, [0, 0, 0, 0], [1, 1, G, HD]))
        out = ttnn.to_torch(ttnn.concat(outs, dim=2)).float().reshape(NH, HD)
        say(f"C per-kv-head calls: PCC vs contiguous ref {pcc(out, ref_out(q_t, K, V, P, grp)):.4f}")
    except Exception as e:
        say("C FAILED", repr(e))

    # D: default program config (None) padded 32
    try:
        qp = ttnn.pad(q_dev, padding=[(0, 0), (0, 0), (0, 32 - NH), (0, 0)], value=0.0)
        o = ttnn.transformer.scaled_dot_product_attention_decode(qp, k_d, v_d, cur_pos_tensor=cur, scale=SCALE)
        out = ttnn.to_torch(ttnn.slice(o, [0, 0, 0, 0], [1, 1, NH, HD])).float().reshape(NH, HD)
        say(f"D default cfg padded32: PCC vs contiguous ref {pcc(out, ref_out(q_t, K, V, P, grp)):.4f}")
    except Exception as e:
        say("D FAILED", repr(e))

    ttnn.close_mesh_device(dev)
    say("DBG_DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        say("DBG_FAIL")
        sys.exit(1)
