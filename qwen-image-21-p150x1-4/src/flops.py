#!/usr/bin/env python3
"""img21: analytic FLOPs of one Qwen-Image 2.1 denoising step and the efficiency definition.

Useful FLOPs per step (image pass, prefix K/V cached, no CFG):
  matmuls  = 2 * N * (img_in 64*D + 32 * (qkv 3*D*D + to_out D*D + gate/proj 2*D*F + out F*D) + proj_out D*64)
  attention= 32 * 2 * (2 * N * (N + P) * D)        (QK^T and PV, all 32 heads x 128 = D)
Peak (Blackhole Tensix FPU): one 32x32-tile matmul pass does 8x16x16 = 2048 MAC = 4096 FLOP per core per cycle at
LoFi; HiFi2 takes 2 passes, HiFi3 3, HiFi4 4. p150a spec: 120 Tensix cores at 1.35 GHz -> 663.6 TFLOPS (LoFi/8-bit),
331.8 (HiFi2), 165.9 (HiFi4). The software computes on 110 of the 120 cores (one column = fast dispatch):
608.3 / 304.1 / 152.1.
Efficiency = (sum over op classes of FLOPs / peak at that op's fidelity) / measured step time."""
import json, sys

D, F, NB, HD, H = 4096, 12288, 32, 128, 32
PASSES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def flops(N, P):
    mm = 2 * N * (64 * D + NB * (3 * D * D + D * D + 2 * D * F + F * D) + D * 64)
    att = NB * 2 * (2 * N * (N + P) * D)
    return mm, att


def peak(fid, cores=120, ghz=1.35):
    return cores * ghz * 1e9 * 4096 / PASSES[fid]


def efficiency(step_s, N, P, mm_fid, sdpa_fid, cores=120, ghz=1.35):
    mm, att = flops(N, P)
    ideal = mm / peak(mm_fid, cores, ghz) + att / peak(sdpa_fid, cores, ghz)
    return ideal / step_s, ideal, mm, att


if __name__ == "__main__":
    step = float(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 8160; P = int(sys.argv[3]) if len(sys.argv) > 3 else 135
    mmf = sys.argv[4] if len(sys.argv) > 4 else "HiFi2"; sf = sys.argv[5] if len(sys.argv) > 5 else "HiFi2"
    out = {}
    for cores, ghz, tag in ((120, 1.35, "spec_120c_1.35GHz"), (110, 1.35, "usable_110c_1.35GHz")):
        e, ideal, mm, att = efficiency(step, N, P, mmf, sf, cores, ghz)
        out[tag] = dict(eff=round(e, 4), ideal_s=round(ideal, 4))
    mm, att = flops(N, P)
    out.update(step_s=step, N=N, P=P, mm_fid=mmf, sdpa_fid=sf, mm_tflop=round(mm / 1e12, 2), att_tflop=round(att / 1e12, 2),
               achieved_tflops=round((mm + att) / step / 1e12, 1))
    print(json.dumps(out))
