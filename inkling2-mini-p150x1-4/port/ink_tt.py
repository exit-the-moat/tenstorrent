"""ink2: Inkling-2-Mini on one Tenstorrent p150a, M1 (op chains, eager decode, one token per step).

Follows transformers' inkling2_loop (commit 046bdb8) line by line; see research/inkling2-port-plan-2026-11-22.md.
All math on the card; the host does the embedding lookup (input stream) and, in M1 only, the top-8 expert choice from
the router logits the card computed (read back per visit), and reads the final logits.

Env: INK_DT_ATT (bf16|bf8, attention/controller linears), INK_DT_EXP (bf8|bf4 experts), INK_L (KV slots incl. sink).
"""
import math, os, time
from pathlib import Path
import torch
import ttnn

import ink_w as W
from ink_moe import ExpertMM
from ink_bsfp4 import ExpertMM4, BsW, load as bs_load, is_nvfp4
from ink_conv4 import Conv4
from ink_hnorm import HNorm
from ink_cswiglu import CSwiGLU, CSwiGLUPacked
from ink_route8 import Route8
from ink_comb8 import Comb8, Comb8P
from ink_stackr import StackR
from ink_ares2 import ARes2
from ink_attd import AttD
from ink_ares4 import ARes4
from ink_ares3 import ARes3
ARES3_ALL = os.environ.get("INK_ARES3_ALL", "0") == "1"   # ares3 also for reads without a folded norm (slower: no rms reuse)
ARES3 = os.environ.get("INK_ARES3", "0") == "1"  # S7l: residual reads take the raw sources (rms in the kernel) and fold the next weighted norm
from ink_biasb import BiasB, make_table
from ink_kvnc import KVNC
COSCHED2 = os.environ.get("INK_COSCHED2", "1") == "1"  # S7q: message read + q-side read co-scheduled (loop visits)
BIASRN = os.environ.get("INK_BIASRN", "")  # S8f: default = on with the AttD chunk skip (then cheaper than a separate program); S7r: r head norm inside the bias builder (co-scheduled with the q norms + kvnc)
COSCHED = os.environ.get("INK_COSCHED", "1") == "1"  # S7p: q/r norms + fused k/v step co-scheduled in one program
KVNC_ON = os.environ.get("INK_KVNC", "1") == "1"  # S7n: local k/v conv + norm + cache write fused (kvnc)
KVW = os.environ.get("INK_KVW", "1") == "1"  # S7k: k/v norm kernel writes the cache rows itself (no shard, no paged_update_cache)
EP_TAILP = os.environ.get("INK_EP_TAILP", "0") == "1"  # ink2: EP experts + own-slot combine as one program (BS_TAILP)
FUSE_XC3 = os.environ.get("INK_FUSE_XC3", "0") == "1"  # ink2: mesh: exchange -> conv -> ARes4 as one program per card (needs INK_XAG_Y0=8)
FUSE_XC = os.environ.get("INK_FUSE_XC", "")
FUSE_XC_ON = lambda m: getattr(m, "n", 1) > 1 and (FUSE_XC == "1" or (FUSE_XC == "" and getattr(m, "n", 1) == 2))  # noqa: E731  # "" = on at 2 cards (checked), "1" force, "0" off  # ink2: MoE expert-sum exchange (AGX) + Conv4N tail in one program per card
EP_EMM8X = os.environ.get("INK_EP_EMM8X", "0") == "1"  # ink2: emm8x with the per-card slot split on EP (needs INK_EP_EMM8N=1)
FUSE_GCS = os.environ.get("INK_FUSE_GCS", "1") == "1"  # ink2: global visits: [qr norms || k/v dsk2] [bias || conv4d k || v]
FUSE_TA2 = os.environ.get("INK_FUSE_TA2", "1") == "1"  # ink2: + the message passes (tail -> the S9c read pair)
FUSE_TA = os.environ.get("INK_FUSE_TA", "1") == "1"  # ink2: MoE tail -> next ARes4 read of h as one program
FUSE_CRR = os.environ.get("INK_FUSE_CRR", "0") == "1"
MK_CRR = os.environ.get("INK_MK_CRR", "0") == "1"  # bsfp4: CRR as one mkgen persistent program (needs INK_FUSE_CRR=1)  # ink2: + the router (rtx) in the same program
FUSE_CRA = os.environ.get("INK_FUSE_CRA", "1") == "1"  # ink2: conv4r -> ARes4 (mlp input) as one program
RESF = os.environ.get("INK_RESF", "1") == "1"  # S7j: residual updates folded into the attn / mlp sconv programs (conv4r)
CONV4D = os.environ.get("INK_CONV4D", "1") == "1"  # S7i: global dynamic-tap sconv kernel (conv4d)
BIASB = os.environ.get("INK_BIASB", "1") == "1"  # S7g: attention bias (rel table gather + sink + masks) as one program (biasb)
ARES2 = os.environ.get("INK_ARES2", "1") == "1"  # S7f: attention-residual read as one 8-core program (scores, exchange, softmax, weighted sum)
from ink_sgate import SGate
from ink_cmerge import CMerge

CACHE = Path(os.environ.get("INK_CACHE", "/out/cache"))
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
DT_ATT = DT[os.environ.get("INK_DT_ATT", "bf8")]
DT_EXP = DT[os.environ.get("INK_DT_EXP", "bf8")]
DT_HEAD = DT[os.environ.get("INK_DT_HEAD", "bf8")]
L = int(os.environ.get("INK_L", "4096"))          # KV slots per visit; slot L-1 = sink slot
RMSC = os.environ.get("INK_RMSC", "1") == "1"   # S-a: reuse rms(src) / the source matrix of attention-residual reads within a step
MSGB = os.environ.get("INK_MSGB", "0") == "1"   # S-b: all 48 messages (+ rms) of a pass in one read; bit-identical, but no faster (131.0 -> 131.3 ms): off
CONV2 = os.environ.get("INK_CONV2", "0") == "1" # S-c: conv state as one [3, C] tensor, concat + mul + row-sum; no faster (130.8 vs 130.4 ms): off
MESHF = os.environ.get("INK_MESHF", "1") == "1"  # ink2: allow the replicated-op fusions (ARES2, CTLF) on the TP / EP mesh too
GIDX = os.environ.get("INK_BB_GIDX", "1") == "1"   # ink2 (28 Nov): BiasB computes the global decode index on the card from pos (no per-step O(INK_L) host index + upload; 1 MB per token at 262k)
IDXSKIP = os.environ.get("INK_IDXSKIP", "1") == "1"   # ink2 S149: skip the unused per-step idx_t upload with BiasB (ink2: default on; =0 uploads it)
CIN = os.environ.get("INK_CIN", "0") == "1"  # ink2: compact per-step inputs (row-major emb / idx rows, ~25 KB instead of ~800 KB of padded tiles per card; tilized inside the trace): the x1/x2 cards pay ~1 ms per token for the padded uploads
PIPE = os.environ.get("INK_PIPE", "0") == "1"  # ink2: greedy feedback on the card (ink_greedy.DevGreedy; needs CIN): no host argmax read, step_dev() pipelines
DEVARGMAX = os.environ.get("INK_DEVARGMAX", "1") == "1"  # S2: traced greedy step reads only max + argmax per card
PERMMM = os.environ.get("INK_PERMMM", "1") == "1"  # S-d: bias rows via table @ one-hot [TBL, slots] (built on card once per step) instead of transpose/to_layout/embedding per visit
PVCFG = os.environ.get("INK_PVCFG", "1") == "1"  # S-e: p @ V on NKV cores (one kv head each) instead of the auto config's single core
DSMM = os.environ.get("INK_DSMM", "1") == "1"    # S-f: wq/wk/wv/wg/wo DRAM width-sharded, activation L1 width-sharded (DRAM-sharded decode matmul)
ADDN = os.environ.get("INK_ADDN", "1") == "1"    # S-g: weighted RMSNorms -> bf16 via the tt-kernels `addn` program (8 cores x 9 tiles; bf16 in, fp32 sums)
ADDNU = os.environ.get("INK_ADDNU", "1") == "1"  # S-h: unweighted rms of attention-residual sources / controller inputs via `addn` too (bf16 out)
FSM = os.environ.get("INK_FSM", "1") == "1"      # S-i: attention softmax as one ttnn.softmax program (p is rounded to bf16 right after)
FSM2 = os.environ.get("INK_FSM2", "1") == "1"    # S-l: attention-residual softmax over the <= 5 sources as one ttnn.softmax program
CONV4 = os.environ.get("INK_CONV4", "1") == "1"  # S6a: static conv step as one fused program (kernels/conv4_*)
HNORM = os.environ.get("INK_HNORM", "1") == "1"  # S6b: q/r and k/v per-head norms as one program each (kernels/hnorm_*)
CSWI = os.environ.get("INK_CSWI", "1") == "1"  # S7a: capped SwiGLU over the routed slots as one program (kernels/cswiglu_*)
ROUTE8 = os.environ.get("INK_ROUTE8", "1") == "1"  # S7b: sigmoid + bias + top-8 + weights as one program (kernels/route8_*)
COMB8 = os.environ.get("INK_COMB8", "1") == "1"  # S7c: weighted combine of the 8 expert outputs as one program (kernels/comb8_*)
SGATE = os.environ.get("INK_SGATE", "1") == "1"  # S6c: attention output gate + head flatten as one program (kernels/sgate_*)
MKPAIR = os.environ.get("INK_MKPAIR", "0") == "1"   # ink2: wkv with q-norm+kvnc+biasb, wo during AttD+sgate, one program each (needs the ink2 parts)
MKSEL = os.environ.get("INK_MKPAIR_SEL", "kv,wo").split(",")
WOPF = os.environ.get("INK_WOPF", "1") == "1"   # ink2: wo streamed by the DRAM-core tensor prefetcher into a global CB (ink_wopf.py, 1 card)
EMM8X = os.environ.get("INK_EMM8X", "1") == "1"   # ink2: MXFP8-layer experts gate_up + capped SwiGLU + down as one program (ink_emm8x.py; bitwise)
KVG2PF = os.environ.get("INK_KVG2PF", "0") == "1"   # ink2: global visits k | kw | v | vw as one prefetched M=2 matmul
KV2PF = os.environ.get("INK_KV2PF", "1") == "1"   # ink2: loop-visit k | v as ONE prefetched M=2 matmul ([wk | wv], rows 0 / 1 = xk / xv; kvnc xrow)
KVPF = os.environ.get("INK_KVPF", "1") == "1"   # ink2: the local merged k|v weight wkv through the prefetcher too (via lin)
QPF = os.environ.get("INK_QPF", "1") == "1"     # ink2: the merged q-side weight wqm through the same prefetcher (instead of dsk2)
KVPAIR = os.environ.get("INK_KVPAIR", "1") == "1"   # ink2: loop-visit k | v (separate xk / xv) as one dsk2 pair program (1 card)
WQM_DSK = os.environ.get("INK_WQM_DSK", "1") == "1"   # ink2: wqm through the dsk2 K-slab kernel (HiFi2, 1 card; default on, =0 for the 1D matmul)
DSATT = [k for k in os.environ.get("INK_DSATT", "").split(",") if k]   # ink2: DRAM-sharded attention linears on 8 compute cores (e.g. wo)
DSFID = os.environ.get("INK_DSFID", "lofi")   # their math fidelity: lofi | hifi2
MM1D = os.environ.get("INK_MM1D", "1") == "1"  # S6m: explicit 1D-multicast program configs for every one-row matmul (auto configs ran single-core K loops)
FID2 = os.environ.get("INK_FID2", "1") == "1"  # S6i: HiFi2 (fp32 acc) for the bf8 weight matmuls (projections, wo, LM head)
ARBF = os.environ.get("INK_ARBF", "1") == "1"  # S6j: attention-residual scores matmul on the bf16 rms rows (query rounded to bf16), weighted sum stays fp32
HCAT = os.environ.get("INK_HCAT", "1") == "1"  # S5b: controller rms(x) | rms(m) written by addn straight into one [1, 2H] row (no concat / typecast)
KVD = os.environ.get("INK_KVD", "1") == "1"  # S6h: conv4 writes bf16 k/v rows, hnorm reads them flat and writes straight into the cache-update shard
NF32 = os.environ.get("INK_NF32", "1") == "1"  # S6g: addn norms take fp32 rows directly (no typecast; rms from fp32 instead of the bf16-rounded row)
WOSH = os.environ.get("INK_WOSH", "0") == "1"  # S6f: sgate writes straight into the DRAM-sharded wo activation layout, wo output stays L1-sharded
PERM4 = os.environ.get("INK_PERM4", "1") == "1"  # S6e: one-hot slot map in bfp4 (exact 0/1), sqrt(d) folded into P and the sink row (merged path)
QMERGE = os.environ.get("INK_QMERGE", "1") == "1"  # S6d: one matmul for q|r|gate|sink (+ one for k|v when the inputs are shared), consumers read slices by page offset (1 card)
CMERGE = os.environ.get("INK_CMERGE", "0") == "1"  # S5a: controller forget/gain as one matmul + merge kernel (kernels/cmerge_*); no gain: off
CONV3 = os.environ.get("INK_CONV3", "1") == "1"  # S-j: static conv = mul + 3 addcmul with taps pre-scaled by 1/sqrt(5) (+1 on the current tap)
L2R = os.environ.get("INK_L2R", "1") == "1"      # S-k: l2clip factor min(1, thr * rsqrt(|x|^2)) (7 ops instead of 9; eps 1e-6 dropped)
ALG = os.environ.get("INK_ALG", "1") == "1"      # S-m: controller merge x + (-1) f x + g m as 2 addcmul; MoE caps 4 x 25 folded into the routing weights
ATTD = os.environ.get("INK_ATTD", "")   # S8a: custom decode attention (kernels/attd_*) instead of sdpa_decode; default on for 1 card, off on a mesh (until the TP/EP check)
# ink2 S125: BF8 K / V caches (opt-in, Sebastian 24 Nov). Stage A: the fused decode cache writers (KVW, KVNC) and AttD
# assume bf16 tiles, so they step aside (paged_update_cache + sdpa_decode, both dtype-generic); prefill handles it itself.
KVBF8 = os.environ.get("INK_KV_BF8", "1") == "1"   # Sebastian 25 Nov: BF8 K / V caches default (bf16: INK_KV_BF8=0)
KV_DT = ttnn.bfloat8_b if KVBF8 else ttnn.bfloat16
if KVBF8 and os.environ.get("INK_KVNC8", "1") != "1":   # S129: INK_KVNC8=1 keeps the fused writers (BF8 rows)
    KVW = KVNC_ON = False
if KVBF8:
    ATTD = ATTD or ("1" if os.environ.get("INK_ATTD8", "1") == "1" else "0")   # S128: AttD reads BF8 K / V (opt-in)
ARES4 = os.environ.get("INK_ARES4", "")   # S9a (default: on for 1 card, off on a mesh until checked): attention-residual read with the source rms inside (raw bf16 sources)
ATTD_SKIP = os.environ.get("INK_ATTD_SKIP", "1") == "1"   # S8b: AttD reads only the filled KV tiles (pos_t)
SDPA = os.environ.get("INK_SDPA", "1") == "1"    # S4a: stock sdpa_decode, rel bias + sink + masks as attn_mask (needs PERMMM)
TAUDEV = os.environ.get("INK_TAU_DEV", "1" if int(os.environ.get("INK_L", "4096")) > 8192 else "0") == "1"  # long-context log scaling of global q / r as a per-step device input (traced decode past pos 8191)
RING = os.environ.get("INK_RING", "1") == "1"   # sliding visits: ring of 1024 slots (slot = pos mod 1024) + sink slot
LL = 1056 if RING else L                        # local cache slots: 0..1023 ring, 1024 sink, rest masked
EMM8N = os.environ.get("INK_EMM8N", "1" if os.environ.get("INK_BSFP4", "1") == "1" else "0") == "1"  # (off with INK_BSFP4=0: all experts BF8, the twins would only duplicate l20-23 and overflow DRAM) ink2-small S14: BF8 (MXFP8-layer) experts on N-major weights (ink_emm8n)
LMHF = os.environ.get("INK_LMHF", "1") == "1"  # ink2-small S11: LM head as one generic program on the N-major head (ink_lmh)
MOE3 = os.environ.get("INK_MOE3", "0") == "1"  # ink2-small: + the MoE tail as a third phase of the same program
MOEF = os.environ.get("INK_MOEF", "1") == "1"  # ink2-small: gate_up + act + down as one program (ExpertMM4.fused)
RTXF = os.environ.get("INK_RTXF", "1") == "1"  # ink2-small: router matmul + route8 as one program (ink_rtx)
TAILF = os.environ.get("INK_TAILF", "1") == "1"  # ink2-small: combine + MLP conv + residual add as one program (ink_tail)
ACTF = os.environ.get("INK_ACTF", "1") == "1"  # ink2-small: SwiGLU inside the gate_up ExpertMM4 (BS_ACT)
CTL_DT = {"f32": ttnn.float32, "bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[os.environ.get("INK_CTL_DT", "bf16")]  # loop-controller forget/gain weights: the checkpoint is bf16, so bf16 is lossless (bitwise, test_ctlrows; bsfp4 S18); bf8 = precision lever
CTL3 = os.environ.get("INK_CTL3", "1") == "1"  # ink2-small S8: the q / k / v controllers of a visit as one program (3 core groups)
CTLF = os.environ.get("INK_CTLF", "1") == "1"  # ink2-small: controller step as one fused program (ink_ctl, kernels/ctl_*)
# ink2 S18: kernel build opt level for the generic_op kernels (smaller binaries = shorter binary loads between programs).
# INK_KOPT = "<level>" (all kernels) or "<level>:<substr>,<substr>" (kernel file names containing one of them), level in
# O0 O1 O2 O3 Os Oz Ofast. Default: tt-metal's (compute O3, data movement O2).
_KOPT = os.environ.get("INK_KOPT", "")
if _KOPT and not getattr(ttnn, "_ink_kopt", False):
    _lvl, _, _sel = _KOPT.partition(":")
    _lvl_e = getattr(ttnn._experimental.fabric_mux.KernelBuildOptLevel, _lvl)
    _sel_l = [x for x in _sel.split(",") if x]
    _KD0 = ttnn.KernelDescriptor

    def _kd_opt(*a, **k):
        src = str(k.get("kernel_source", a[0] if a else ""))
        if "opt_level" not in k and (not _sel_l or any(x in os.path.basename(src) for x in _sel_l)):
            k["opt_level"] = _lvl_e
            k["defines"] = list(k.get("defines", [])) + [("INK_KOPT", _lvl)]   # the JIT binary hash ignores opt_level
        return _KD0(*a, **k)
    _kd_opt.SourceType = _KD0.SourceType
    ttnn.KernelDescriptor = _kd_opt
    ttnn._ink_kopt = True
BSFP4 = os.environ.get("INK_BSFP4", "1") == "1"  # bsfp4: NVFP4 layers keep 4-bit codes + E4M3 scales, decoded on the card (ExpertMM4)
DEVROUTE = os.environ.get("INK_DEVROUTE", "1") == "1"   # M1c: top-8 + experts indexed on the card (trace-safe)
TILE = ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
F32, BF16 = ttnn.float32, ttnn.bfloat16
NEG = -1.0e30
TBL = 1056                                         # bias table rows: 0..1023 distances, 1024 zero, 1025 mask, 1026 sink


def dtname(d):
    return {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bf8", ttnn.bfloat4_b: "bf4", ttnn.float32: "f32"}[d]


class Dev:
    def __init__(self, dev):
        self.dev = dev
        self.hifi = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                     packer_l1_acc=False)
        self.hifi2 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True,
                                                      packer_l1_acc=True)

    def up(self, t, dtype=BF16, name=None, layout=TILE):
        """upload a torch tensor (as 4D), optionally through the weight cache."""
        t = t.contiguous()
        while t.dim() < 4:
            t = t.unsqueeze(0)
        if name is None:
            return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.dev, memory_config=DRAM)
        fn = CACHE / f"{name}.{dtname(dtype)}"
        return ttnn.as_tensor(t, dtype=dtype, layout=layout, device=self.dev, memory_config=DRAM, cache_file_name=str(fn))

    def cached(self, name, dtype, make):
        fn = CACHE / f"{name}.{dtname(dtype)}"
        cf = Path(f"{fn}_dtype_{dtype.name}_layout_TILE.tensorbin")
        if cf.exists():
            return ttnn.as_tensor(torch.zeros(1), dtype=dtype, layout=TILE, device=self.dev, memory_config=DRAM,
                                  cache_file_name=str(fn))
        return self.up(make(), dtype, name)

    def small(self, name, t, dtype=F32):
        """small derived weight, built on the host at load time (no cache file); TP: sharded by name rules."""
        return self.up(t, dtype)

    def _pc1d(self, a, b, transpose_b):
        """1D multicast config for an M <= 32 row: per-core N 1 (2 when N >= 64 tiles), in0 block = the largest divisor
        of K tiles <= 72 (<= 8 for big weights). Measured (mmbench2): router 29 -> 8 us, controller down 57 -> 12,
        bias gathers 31/40 -> 6/16, wo 60 -> 22, k|v 44 -> 16, merged q-side 58 -> 46."""
        if not MM1D or a.shape[-2] > 32 or len(a.shape) != 4 or len(b.shape) != 4 or b.shape[0] * b.shape[1] != 1 \
                or a.shape[0] * a.shape[1] != 1:
            return None
        K = a.shape[-1]
        N = b.shape[-2] if transpose_b else b.shape[-1]
        kt, nt = (K + 31) // 32, (N + 31) // 32
        if nt > 220:
            return None
        key = (kt, nt, transpose_b)
        if key in self._pcs:
            return self._pcs[key]
        cap = 8 if kt * nt >= 4500 else 72
        bw = max(x for x in range(1, min(cap, kt) + 1) if kt % x == 0)
        pcn = 2 if nt >= 64 else 1
        used = (nt + pcn - 1) // pcn
        g = self.dev.compute_with_storage_grid_size()
        gy = (used + g.x - 1) // g.x
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(g.x, gy), in0_block_w=bw, out_subblock_h=1, out_subblock_w=1,
            per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None, mcast_in0=True)
        self._pcs[key] = pc
        return pc

    def mm(self, a, b, dtype=BF16, transpose_b=False, cfg=None):
        if not hasattr(self, "_pcs"):
            self._pcs, self._pcbad = {}, set()
        cfg = cfg or self.hifi
        pc = self._pc1d(a, b, transpose_b)
        if pc is not None:
            key = (a.shape[-1], b.shape[-1], b.shape[-2], transpose_b, a.dtype, b.dtype)
            if key not in self._pcbad:
                try:
                    return ttnn.matmul(a, b, compute_kernel_config=cfg, dtype=dtype, program_config=pc, transpose_b=transpose_b)
                except Exception as e:  # noqa: BLE001 (warm-up runs eagerly first, so a refusal is cached before any trace)
                    print(f"MM1D fallback {key}: {str(e)[:120]}", flush=True)
                    self._pcbad.add(key)
        return ttnn.matmul(a, b, compute_kernel_config=cfg, dtype=dtype, transpose_b=transpose_b)

    def mmw(self, a, b, dtype=BF16):
        """matmul against a bf8 weight (HiFi2 with FID2)."""
        return self.mm(a, b, dtype=dtype, cfg=self.hifi2 if FID2 else self.hifi)

    def f32(self, x):
        return x if x.dtype == F32 else ttnn.typecast(x, F32)

    def bf(self, x):
        return x if x.dtype == BF16 else ttnn.typecast(x, BF16)

    # ---- exact-ish elementwise helpers (fp32) ----
    def rms(self, x, w=None, eps=W.EPS):
        """RMSNorm over the last dim in fp32 (manual: the stock op is ~1e-3 off); optional weight row."""
        x = self.f32(x)
        ms = ttnn.mean(ttnn.multiply(x, x), dim=-1, keepdim=True)
        y = ttnn.multiply(x, ttnn.rsqrt(ttnn.add(ms, eps)))
        if w is not None:
            y = ttnn.multiply(y, w)
        return y

    def softmax(self, x):
        x = self.f32(x)
        m = ttnn.max(x, dim=-1, keepdim=True)
        e = ttnn.exp(ttnn.subtract(x, m))
        return ttnn.multiply(e, ttnn.reciprocal(ttnn.sum(e, dim=-1, keepdim=True)))

    def l2clip(self, x, thr, scale=None):
        """x [..., d] fp32: (x*scale) * min(1, thr/(|x*scale|+1e-6))."""
        x = self.f32(x)
        if scale is not None:
            x = ttnn.multiply(x, scale)
        if L2R:
            fac = ttnn.minimum(ttnn.multiply(ttnn.rsqrt(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)), thr), 1.0)
            return ttnn.multiply(x, fac)
        n = ttnn.sqrt(ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True))
        fac = ttnn.minimum(ttnn.multiply(ttnn.reciprocal(ttnn.add(n, 1e-6)), thr), 1.0)
        return ttnn.multiply(x, fac)


class Conv:
    """causal 4-tap depthwise conv state for one (visit, conv); out = (sum_k w_k x_{t-3+k} + x)/sqrt(5) (static)."""

    def __init__(self, d, C):
        self.d, self.C = d, C
        if CONV2:
            self.h3 = d.up(torch.zeros(1, 1, 3, C), F32)                     # rows x_{t-1}, x_{t-2}, x_{t-3} (persistent)
            self.hist = []
        else:
            self.hist = [d.up(torch.zeros(1, 1, 1, C), F32) for _ in range(3)]  # x_{t-1}, x_{t-2}, x_{t-3} (persistent)

    def push(self, x):
        ttnn.copy(self.hist[1], self.hist[2])
        ttnn.copy(self.hist[0], self.hist[1])
        ttnn.copy(x, self.hist[0])

    def zero(self, z):
        if CONV2:
            ttnn.copy(z, self.h3)
        for h in self.hist:
            ttnn.copy(z, h)


class _EMM8Adapter:
    """ExpertMM call shape on top of ExpertMM8N: the stacked weight maps to its N-major twin (same BF8 tiles); anything
    else (prefill's nslot_ct, unknown weights) goes to the original ExpertMM."""

    def __init__(self, dev, emm):
        from ink_emm8n import ExpertMM8N
        self.e8, self.emm, self.map = ExpertMM8N(dev), emm, {}

    def add(self, w, wn):
        self.map[id(w)] = (w, wn)

    def __call__(self, a, w, ids, nslot, shared_a, out=None, nslot_ct=None):
        e = self.map.get(id(w))
        if e is None or nslot_ct is not None:
            return self.emm(a, w, ids, nslot, shared_a, out=out, nslot_ct=nslot_ct)
        return self.e8(a, e[1], ids, nslot, shared_a, w.shape[-2], w.shape[-1], out=out)


class InklingTT:
    def __init__(self, device, log=print):
        if not hasattr(self, "d"):
            self.d = Dev(device)
        d = self.d
        self.log = log
        # per-card shapes (TP subclasses override before calling this __init__)
        self.nh = getattr(self, "nh", W.NH); self.nkv = getattr(self, "nkv", W.NKV)
        self.kvc = self.nkv * W.HD; self.il = getattr(self, "il", W.I)
        self.red_dt = getattr(self, "red_dt", BF16)
        self._rc, self._sc, self._keep = {}, {}, []
        self._perm = {}
        self._xs = {}
        t0 = time.time()
        self.vis = W.visits()
        self._load_small()
        log(f"small weights {time.time()-t0:.1f}s")
        self._load_experts()
        log(f"experts {time.time()-t0:.1f}s")
        self._load_head()
        log(f"head {time.time()-t0:.1f}s")
        if DSMM and not MM1D:
            self._dram_shard()
        if DSATT:
            self._dram_shard8(DSATT)
        if WQM_DSK and self._att_local():   # ink2: dsk2 K-slab projection for the merged q-side weight
            from ink_dsk import DSK2, ds_weight
            n_ok = 0
            for Ld in self.L:
                if "wqm" in Ld:
                    Ld["wqm_dsk"] = ds_weight(self.d.dev, Ld["wqm"])
                    if not hasattr(self, "_dskq"):
                        self._dskq = DSK2(self.d.dev, Ld["wqm"].shape[-2], Ld["wqm_dsk"].shape[-1])
                    n_ok += 1
            self.log(f"ink2 WQM_DSK: {n_ok} wqm weights as dsk2 (DRAM width-sharded, K-slab per core)")
        if (WOPF or QPF) and (self._att_local() or os.environ.get("INK_PF_MESH", "0") == "1"):   # INK_PF_MESH: TP shards too (pads > 15 % skipped)
            from ink_wopf import AttnPF
            wts = {}
            if os.environ.get("INK_PF_LEAD", "0") == "1":
                wts[(-1, "lead")] = ttnn.from_torch(torch.zeros(1, 1, 32, W.H), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                                                    device=self.d.dev)
            for l, Ld in enumerate(self.L):
                if QPF and "wqm" in Ld:
                    wts[(l, "wqm")] = Ld["wqm"]
                if WOPF and "wo" in Ld:
                    wts[(l, "wo")] = Ld.get("wo_i", Ld["wo"])
                if KVPF and "wkv" in Ld:
                    wts[(l, "wkv")] = Ld.get("wkv_i", Ld["wkv"])
                if KVG2PF and "wk" in Ld and "kwproj" in Ld and "vwproj" in Ld:
                    from ink_dsk import h2t, rep_kw
                    parts = [h2t(Ld[k_]).float() for k_ in ("wk", "kwproj", "wv", "vwproj")]
                    wts[(l, "kvg2")] = ttnn.from_torch(torch.cat(parts, -1).reshape(1, 1, parts[0].shape[-2], -1), dtype=ttnn.bfloat8_b,
                                                       layout=ttnn.TILE_LAYOUT, device=self.d.dev, **rep_kw(self.d.dev))
                if KV2PF and "wk" in Ld and "wv" in Ld and Ld["wk"].shape[-1] == Ld["wv"].shape[-1]:
                    from ink_dsk import h2t, rep_kw
                    a_, b_ = h2t(Ld["wk"]).float(), h2t(Ld["wv"]).float()
                    wts[(l, "kv2")] = ttnn.from_torch(torch.cat([a_, b_], -1).reshape(1, 1, a_.shape[-2], -1), dtype=ttnn.bfloat8_b,
                                                      layout=ttnn.TILE_LAYOUT, device=self.d.dev, **rep_kw(self.d.dev))
            # the consumption order is recorded from one eager step in capture() (which visits take wkv depends on the
            # runtime path: loop visits with controllers use separate k / v rows)
            self._pf = AttnPF(self.d.dev, wts, None, self.d.hifi2 if FID2 else self.d.hifi)
            self.log(f"ink2 PF: {len(wts)} weights registered (wqm {QPF}, wo {WOPF}, wkv {KVPF}); order recorded at capture")
        if KVPAIR and self._att_local():   # ink2: wk / wv as dsk2 parts of one program (rows 0-3 | 4-7)
            from ink_dsk import DSK2, ds_weight
            n_ok = 0
            for Ld in self.L:
                if "wk" in Ld and "wv" in Ld and Ld["wk"].shape[-1] == Ld["wv"].shape[-1]:
                    Ld["wk_dsk"], Ld["wv_dsk"] = ds_weight(self.d.dev, Ld["wk"]), ds_weight(self.d.dev, Ld["wv"])
                    if not hasattr(self, "_dskk"):
                        Kk, Nk = Ld["wk"].shape[-2], Ld["wk_dsk"].shape[-1]
                        self._dskk, self._dskv = DSK2(self.d.dev, Kk, Nk, C=4, r0=0), DSK2(self.d.dev, Kk, Nk, C=4, r0=4)
                    n_ok += 1
            self.log(f"ink2 KVPAIR: {n_ok} wk / wv pairs as dsk2 (one program per loop visit)")
            g_ok = 0
            for Ld in self.L:   # global visits: [wk | kwproj] and [wv | vwproj] as the two parts (dynamic-tap projections inside)
                if "wk" in Ld and "kwproj" in Ld and "vwproj" in Ld:
                    from ink_dsk import h2t, rep_kw
                    cat = lambda a, b: ttnn.from_torch(torch.cat([h2t(a).float(), h2t(b).float()], -1).reshape(1, 1, a.shape[-2], -1),  # noqa: E731
                                                       dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=self.d.dev, **rep_kw(self.d.dev))
                    Ld["wkg_dsk"] = ds_weight(self.d.dev, cat(Ld["wk"], Ld["kwproj"]))
                    Ld["wvg_dsk"] = ds_weight(self.d.dev, cat(Ld["wv"], Ld["vwproj"]))
                    if not hasattr(self, "_dskgk"):
                        Kk, Ng = Ld["wk"].shape[-2], Ld["wkg_dsk"].shape[-1]
                        self._dskgk, self._dskgv = DSK2(self.d.dev, Kk, Ng, C=4, r0=0), DSK2(self.d.dev, Kk, Ng, C=4, r0=4)
                    g_ok += 1
            self.log(f"ink2 KVPAIR: {g_ok} global [wk|kwproj] / [wv|vwproj] pairs as dsk2")
        if MKPAIR and getattr(self, "n", 1) == 1:   # ink2: wkv / wo as dsk2 parts co-scheduled with the ink2 programs
            from ink_dsk import DSK2, ds_weight
            for Ld in self.L:
                for key in ("wkv", "wo"):
                    if key in Ld and Ld.get(key + "_pc") is None:
                        Ld[key + "_dsk"] = ds_weight(self.d.dev, Ld[key])
                        attr = "_dsk_" + key
                        if not hasattr(self, attr):
                            setattr(self, attr, DSK2(self.d.dev, Ld[key].shape[-2], Ld[key + "_dsk"].shape[-1]))
            self.log("ink2 MKPAIR: wkv / wo dsk2 copies ready")
        self._consts()
        self.reset()

    # ------------------------------------------------------------------ TP hooks (identity on 1 card)
    def reduce(self, x):
        """sum of the per-card partials of a row-parallel output (1 card: nothing to do)."""
        return x

    def reduce_att(self, x):
        """all-reduce after the attention output projection (ink_ep: identity when attention is replicated)."""
        return self.reduce(x)

    def host(self, t):
        """device tensor -> torch (TP: vocab-sharded logits are concatenated, replicated tensors read from card 0)."""
        return ttnn.to_torch(t)

    def host_parts(self, t):
        """per-card torch tensors of a device tensor."""
        return [ttnn.to_torch(t)]

    def dev_argmax(self, lg):
        """on-card max and argmax of each card's logits (softcap is monotonic, so greedy is unchanged)."""
        mx = ttnn.max(lg, dim=-1, keepdim=True)
        ix = ttnn.argmax(ttnn.to_layout(lg, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
        return mx, ix

    def read_argmax(self):
        """greedy token from the per-card (max, argmax); returns a logits-like vector with only that entry set."""
        mx, ix = self.trace_am
        width = self.trace_out.shape[-1]
        vals = [float(v.float().reshape(-1)[0]) for v in self.host_parts(mx)]
        idxs = [int(i.reshape(-1)[0]) + c * width for c, i in enumerate(self.host_parts(ix))]
        c = max(range(len(vals)), key=lambda k: (vals[k], -k))
        if idxs[c] >= W.VOCAB:                                   # padded vocab row won: fall back to the full read
            return torch.tanh(self.host(self.trace_out).float().reshape(-1)[:W.VOCAB] / W.SOFTCAP) * W.SOFTCAP
        out = torch.full((W.VOCAB,), -W.SOFTCAP)
        out[idxs[c]] = math.tanh(vals[c] / W.SOFTCAP) * W.SOFTCAP
        return out

    def hostin(self, t, dtype, layout=TILE):
        """torch -> host ttnn tensor for copy_host_to_device_tensor into a (replicated) persistent input."""
        return ttnn.from_torch(t, dtype=dtype, layout=layout)

    # ------------------------------------------------------------------ weights
    def _lin(self, name, w, dtype=None):
        """torch Linear weight [out, in] -> ttnn [in, out]."""
        return self.d.cached(name, dtype or DT_ATT, lambda: w.float().t().contiguous())

    def _row(self, name, t, dtype=F32):
        return self.d.cached(name, dtype, lambda: t.float().reshape(1, -1))

    def _load_small(self):
        d, g = self.d, W.get
        self.embed_norm = self._row("embed_norm", g("embed_norm.weight"))
        self.final_norm = self._row("final_norm", g("norm.weight"))
        self.out_q = self._row("output_query", g("attn_res.output_query"))
        mq = W.message_queries()  # [12, 4, H]
        self.msg_q = [d.cached(f"msgq{j}", F32, lambda j=j: mq[j].float()) for j in range(W.LOOP1 - W.LOOP0)]
        self.msg_q_all = d.up(mq.float().reshape(1, 1, -1, W.H), F32) if MSGB else None   # [1,1,48,H]
        self.L = []
        for l in range(W.NL):
            p = f"layers.{l}."
            a = p + "attn."
            loc = l in W.LOCAL
            Ld = {"local": loc}
            Ld["wq"] = self._lin(f"l{l}.wq", g(a + "wq_du.weight"))
            Ld["wk"] = self._lin(f"l{l}.wk", g(a + "wk_dv.weight"))
            Ld["wv"] = self._lin(f"l{l}.wv", g(a + "wv_dv.weight"))
            Ld["wr"] = self._lin(f"l{l}.wr", g(a + "wr_du.weight"))
            Ld["wg"] = self._lin(f"l{l}.wg", g(a + "gate_attn.weight"))
            Ld["ws"] = self._lin(f"l{l}.ws", g(a + "attn_sink_proj.weight"))
            Ld["wo"] = self._lin(f"l{l}.wo", g(a + "wo_ud.weight"))
            if QMERGE:
                def mkq(a=a):
                    ws = torch.nn.functional.pad(g(a + "attn_sink_proj.weight").float(), (0, 0, 0, 8))  # 24 -> 32 rows
                    return torch.cat([g(a + "wq_du.weight").float(), g(a + "wr_du.weight").float(),
                                      g(a + "gate_attn.weight").float(), ws], dim=0).t().contiguous()   # [2304, 6560]
                Ld["wqm"] = d.cached(f"l{l}.wqm", DT_ATT, mkq)
                if loc:
                    Ld["wkv"] = d.cached(f"l{l}.wkv", DT_ATT, lambda a=a: torch.cat(
                        [g(a + "wk_dv.weight").float(), g(a + "wv_dv.weight").float()], dim=0).t().contiguous())
            Ld["qscale"] = d.cached(f"l{l}.qscale", F32, lambda: g(a + "q_l2_clip.scale").float().reshape(1, 1, W.NH, W.HD))
            Ld["rscale"] = d.cached(f"l{l}.rscale", F32, lambda: g(a + "rel_l2_clip.scale").float().reshape(1, 1, W.NH, W.DREL))
            P = g(a + "rel_logits_proj.proj").float()  # [16, 1024]
            Pe = torch.zeros(W.DREL, TBL); Pe[:, :W.REXT] = P
            Ld["P"] = d.cached(f"l{l}.Pext", BF16, lambda: Pe)
            if BIASB:
                Ld["PT"] = d.up(make_table(P, W.HD, TBL), BF16, layout=ttnn.ROW_MAJOR_LAYOUT)   # [TBL, 32] rows of 64 B
            if PERM4:
                Ld["Ps"] = d.cached(f"l{l}.PextS", BF16, lambda: Pe * W.HD ** 0.5)
            if loc:
                for c in ("k", "v"):
                    wt = g(a + f"{c}_sconv.weight").float()[:, 0, :]  # [1024, 4], tap 3 = current
                    Ld[f"{c}conv"] = self._convW(l, c, wt)
                Ld["norm_in"] = self._row(f"l{l}.attn_norm", g(p + "attn_norm.weight"))
            else:
                for c in ("k", "v"):
                    sw = g(a + f"{c}_sconv.static_w").float()  # [4 lag, 1024], lag 0 = current
                    if CONV2:   # rows lag 0..3 (lag 0 = current, + 1 for the residual x term); dyn taps added per step
                        Ld[f"{c}static"] = d.small(f"l{l}.{c}staticW", (sw + torch.eye(4, 1).reshape(4, 1)).reshape(1, 1, 4, -1))
                    else:
                        Ld[f"{c}static"] = [d.cached(f"l{l}.{c}static{k}", F32, lambda k=k, sw=sw: sw[k].reshape(1, -1)) for k in range(4)]
                    Ld[f"{c}wproj"] = self._lin(f"l{l}.{c}wproj", g(a + f"{c}_sconv.weight_proj"))
                for c in ("q", "k", "v"):
                    Ld[f"norm_{c}"] = self._row(f"l{l}.{c}_input_norm", g(p + f"{c}_input_norm.weight"))
            for c in ("attn", "mlp"):
                wt = g(p + f"{c}_sconv.weight").float()[:, 0, :]  # [2304, 4]
                Ld[f"{c}conv"] = self._convW(l, c, wt)
            Ld["norm_mlp"] = self._row(f"l{l}.mlp_norm", g(p + "mlp_norm.weight"))
            RDT = {"bf16": BF16, "bf8": ttnn.bfloat8_b}[os.environ.get("INK_ROUTER_DT", "bf16")]
            Ld["router"] = self.d.cached(f"l{l}.router", RDT, lambda: g(p + "mlp.gate.weight").float().t().contiguous())
            Ld["rbias"] = g(p + "mlp.gate.bias").float()  # host (M1: selection on host)
            aq = W.attn_query(l)
            Ld["aq"] = None if aq is None else d.cached(f"l{l}.aq", F32, lambda: aq)
            Ld["mq"] = d.cached(f"l{l}.mq", F32, lambda: W.mlp_query(l))
            if W.LOOP0 <= l < W.LOOP1:
                for c, cn in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                    cp = p + f"controllers.{cn}."
                    if CMERGE:
                        Ld[f"ctlfg_{c}"] = d.cached(f"l{l}.ctl{c}.fg", F32, lambda cp=cp: torch.cat(
                            [g(cp + "forget_weight").float().t(), g(cp + "gain_weight").float().t()], dim=1).contiguous())
                    Ld[f"ctl_{c}"] = (self._lin(f"l{l}.ctl{c}.down", g(cp + "down_weight"), BF16),
                                      d.cached(f"l{l}.ctl{c}.forget", CTL_DT, lambda cp=cp: g(cp + "forget_weight").float().t().contiguous()),
                                      d.cached(f"l{l}.ctl{c}.gain", CTL_DT, lambda cp=cp: g(cp + "gain_weight").float().t().contiguous()))
                    if CMERGE:
                        Ld[f"ctl_{c}"] = Ld[f"ctl_{c}"] + (Ld[f"ctlfg_{c}"],)
            self.L.append(Ld)

    def _convW(self, l, c, wt):
        """static 4-tap conv weights; wt [C, 4] with tap 3 = current."""
        if CONV3 and not CONV2:
            r = 1 / math.sqrt(5)
            sc = [wt[:, k] * r for k in range(4)]
            sc[3] = (wt[:, 3] + 1) * r
            return [self.d.small(f"l{l}.{c}convS{k}", sc[k].reshape(1, 1, 1, -1)) for k in range(4)]
        if CONV2:
            r = 1 / math.sqrt(5)
            w4 = torch.stack([(wt[:, 3] + 1) * r, wt[:, 2] * r, wt[:, 1] * r, wt[:, 0] * r]).reshape(1, 1, 4, -1)  # lag 0..3
            return self.d.small(f"l{l}.{c}convW", w4)
        return [self.d.cached(f"l{l}.{c}conv{k}", F32, lambda k=k, wt=wt: wt[:, k].reshape(1, -1)) for k in range(4)]

    def _dram_shard(self):
        """move the per-visit dense attention weights to DRAM width-sharded layout (one shard per DRAM bank)."""
        dev = self.d.dev
        nd = dev.dram_grid_size().x
        dg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nd - 1, 0))})
        grid = dev.compute_with_storage_grid_size()
        self._ds_act = {}
        n_ok = 0
        for Ld in self.L:
            for key in ("wq", "wk", "wv", "wg", "wo") + (("wkv",) if os.environ.get("INK_WKVDS", "1") == "1" else ()):
                if key not in Ld:
                    continue
                w = Ld[key]
                k, n = w.shape[-2], w.shape[-1]
                kt, nt = k // 32, n // 32
                nc = next((c for c in (12, 8) if kt % c == 0 and nt % c == 0), None)
                if nc is None or n % (32 * nd):
                    continue
                wm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                       ttnn.ShardSpec(dg, (k, n // nd), ttnn.ShardOrientation.ROW_MAJOR))
                if (k, nc) not in self._ds_act:
                    crs = ttnn.num_cores_to_corerangeset(nc, grid, row_wise=True)
                    self._ds_act[(k, nc)] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                                        ttnn.ShardSpec(crs, (32, k // nc), ttnn.ShardOrientation.ROW_MAJOR))
                bw = next(b for b in (8, 6, 4, 3, 2, 1) if (kt // nc) % b == 0)
                pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=bw, per_core_M=1, per_core_N=nt // nc,
                                                                                fused_activation=None)
                ws = ttnn.to_memory_config(w, wm)
                ttnn.deallocate(w)
                Ld[key] = ws
                Ld[key + "_pc"] = pc
                Ld[key + "_nc"] = nc
                n_ok += 1
        self.log(f"DRAM-sharded {n_ok} attention linears")

    def _dram_shard8(self, keys):
        """ink2: the listed attention linears (wo) DRAM width-sharded over the 8 DRAM banks, computed on 8 cores
        (mmatt.py sweep, 1 card: wo 22.0 -> 19.6 us at LoFi, bw 6); activation shard config per K in self._ds_act."""
        dev = self.d.dev
        nd = dev.dram_grid_size().x
        dg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nd - 1, 0))})
        grid = dev.compute_with_storage_grid_size()
        if not hasattr(self, "_ds_act"):
            self._ds_act = {}
        self.dscfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi if DSFID == "lofi" else ttnn.MathFidelity.HiFi2,
                                                      math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        n_ok = 0
        for Ld in self.L:
            for key in keys:
                src = Ld.get(key + "_i", Ld.get(key))
                if src is None:
                    continue
                k, n = src.shape[-2], src.shape[-1]
                kt, nt, nc = k // 32, n // 32, nd
                if kt % nc:
                    continue
                if nt % nc:   # pad N with zero tiles (wqm 205 -> 208): exact, the consumers index by page offsets
                    npad = -(-nt // nc) * nc * 32
                    wt = ttnn.to_torch(src).float()
                    src = ttnn.from_torch(torch.nn.functional.pad(wt, (0, npad - n)), dtype=src.dtype, layout=TILE, device=dev,
                                          memory_config=DRAM)
                    n, nt = npad, npad // 32
                wm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                       ttnn.ShardSpec(dg, (k, n // nd), ttnn.ShardOrientation.ROW_MAJOR))
                if (k, nc) not in self._ds_act:
                    crs = ttnn.num_cores_to_corerangeset(nc, grid, row_wise=True)
                    self._ds_act[(k, nc)] = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                                              ttnn.ShardSpec(crs, (32, k // nc), ttnn.ShardOrientation.ROW_MAJOR))
                bw = next(b for b in (9, 6, 4, 3, 2, 1) if (kt // nc) % b == 0)
                Ld[key] = ttnn.to_memory_config(src, wm)
                Ld[key + "_pc"] = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=bw, per_core_M=1,
                                                                                            per_core_N=nt // nc, fused_activation=None)
                Ld[key + "_nc"] = nc
                Ld.pop(key + "_i", None)
                n_ok += 1
        self.log(f"ink2 DSATT {keys}: {n_ok} linears DRAM-sharded on {nd} cores ({DSFID})")

    def lin(self, x, Ld, key, dtype=BF16):
        """x @ W for a [1, K] decode row; DRAM-sharded path when the weight was moved (activation shard cached per step)."""
        if key == "wkv" and hasattr(self, "_pf") and self._pf.has(self._vl, key):   # ink2 KVPF (output padded to 72 tiles)
            r = self._pf.mm(x, self._vl, key, dtype, exact_n=False)
            if r is not None:
                return r
        pc = Ld.get(key + "_pc")
        if pc is None:
            return self.d.mm(x, Ld[key], dtype=dtype)
        ak = (x.shape[-1], Ld[key + "_nc"])
        xs = self._xs.get((id(x), ak))                     # shared by the linears of one attention call only (L1)
        if xs is None:
            xs = ttnn.to_memory_config(x, self._ds_act[ak])
            self._xs[(id(x), ak)] = xs
            self._keep.append(x)
        cfg = self.dscfg if key in DSATT else (self.d.hifi2 if FID2 else self.d.hifi)
        o = ttnn.matmul(xs, Ld[key], compute_kernel_config=cfg, dtype=dtype, program_config=pc,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
        if key in DSATT and os.environ.get("INK_DSOUT", "dram") == "l1":
            return o
        return ttnn.to_memory_config(o, DRAM)

    def _load_experts(self):
        if DEVROUTE:
            return self._load_experts_stacked()
        d = self.d
        self.EXP = []
        for l in range(W.NL):
            gu, dn = [], []
            todo = [e for e in range(W.E) if not Path(f"{CACHE}/l{l}.e{e}.gu.{dtname(DT_EXP)}_dtype_{DT_EXP.name}_layout_TILE.tensorbin").exists()
                    or not Path(f"{CACHE}/l{l}.e{e}.dn.{dtname(DT_EXP)}_dtype_{DT_EXP.name}_layout_TILE.tensorbin").exists()]
            deq = {}
            for s in range(0, len(todo), 16):
                ids = todo[s:s + 16]
                a, b = W.experts(l, ids)
                for j, e in enumerate(ids):
                    deq[e] = (a[j], b[j])
            for e in range(W.E):
                gu.append(d.cached(f"l{l}.e{e}.gu", DT_EXP, lambda e=e: deq[e][0].t().contiguous()))   # [H, 2I]
                dn.append(d.cached(f"l{l}.e{e}.dn", DT_EXP, lambda e=e: deq[e][1].t().contiguous()))   # [I, H]
            self.EXP.append((gu, dn))
            if todo:
                self.log(f"  experts layer {l}: converted {len(todo)}")

    def _load_experts_stacked(self):
        """[1, 128, H, 2I] gate_up and [1, 128, I, H] down per layer, indexed on the card by ExpertMM."""
        d = self.d
        self.EXP = []
        self.emm = ExpertMM(d.dev)
        self.emm4 = ExpertMM4(d.dev) if BSFP4 else None
        for l in range(W.NL):
            if BSFP4 and is_nvfp4(l):
                self.EXP.append((bs_load(d.dev, l, "gu"), bs_load(d.dev, l, "dn")))
                self.L[l]["rbias_d"] = d.up(self.L[l]["rbias"].reshape(1, 1, 1, W.E), F32)
                continue
            box = {}

            def deq(l=l, box=box):
                if not box:
                    gus, dns = [], []
                    for s0 in range(0, W.E, 16):
                        a, b = W.experts(l, list(range(s0, s0 + 16)))
                        gus.append(a.transpose(1, 2).contiguous()); dns.append(b.transpose(1, 2).contiguous())
                    box["gu"] = torch.cat(gus).unsqueeze(0); box["dn"] = torch.cat(dns).unsqueeze(0)
                return box
            gu = d.cached(f"l{l}.gu_all", DT_EXP, lambda: deq()["gu"])
            dn = d.cached(f"l{l}.dn_all", DT_EXP, lambda: deq()["dn"])
            if EMM8N and (getattr(self, "n", 1) == 1 or getattr(self, "ep_slots", False)) and DT_EXP == ttnn.bfloat8_b and not is_nvfp4(l):   # ink2: N-major twins only for the MXFP8 layers (INK_BSFP4=0 built ~16 GB for l0-15)
                from ink_emm8n import nmajor_experts
                if not hasattr(self, "_emm8n"):
                    self._emm8n = _EMM8Adapter(d.dev, self.emm)
                self._emm8n.add(gu, d.cached(f"l{l}.gu_nmaj", DT_EXP, lambda: nmajor_experts(deq()["gu"])))
                self._emm8n.add(dn, d.cached(f"l{l}.dn_nmaj", DT_EXP, lambda: nmajor_experts(deq()["dn"])))
            box.clear()
            self.EXP.append((gu, dn))
            self.L[l]["rbias_d"] = d.up(self.L[l]["rbias"].reshape(1, 1, 1, W.E), F32)

    def _load_head(self):
        def mk():
            w = W.get("unembed.weight")[:W.VOCAB].float()
            pad = torch.zeros(200064 - W.VOCAB, W.H)
            return torch.cat([w, pad]).t().contiguous()
        self.head = self.d.cached("lm_head", DT_HEAD, mk)
        if LMHF and getattr(self, "n", 1) == 1 and DT_HEAD == ttnn.bfloat8_b:
            from ink_lmh import LMHead
            hn = self.d.cached("lm_head_nmajor", DT_HEAD, lambda: LMHead.nmajor(mk()))   # same BF8 tiles, N-major order
            self._lmh = LMHead(self.d.dev, hn, W.H, 200064)
        self.emb_sl = W.f().get_slice("model.llm.embed.weight")

    def _consts(self):
        d = self.d
        self._qb = {}
        self.conv4 = Conv4(d.dev) if CONV4 else None
        self.hn = HNorm(d.dev) if HNORM else None
        self.csw = ((CSwiGLUPacked if os.environ.get("INK_CSWIP", "1") == "1" else CSwiGLU)(d.dev, n_cores=int(os.environ.get("INK_CSW_CORES", "12")), gcap=W.GCAP, ucap=W.UCAP)
                    if CSWI else None)   # S7d: packed slots (8 x fewer SFPU tiles)
        self.ar2 = ARes2(d.dev) if ARES2 and (getattr(self, "n", 1) == 1 or MESHF) else None
        self.ar2b = ARes2(d.dev, row=2) if ARES2 and (getattr(self, "n", 1) == 1 or MESHF) else None   # S7q: co-scheduled second read
        self.ar3 = ARes3(d.dev, eps=W.EPS) if ARES3 and (getattr(self, "n", 1) == 1 or MESHF) else None
        self.kvn = KVNC(d.dev)
        self.stk = StackR(d.dev) if os.environ.get("INK_STACKR", "1") == "1" else None   # S6n: rms rows stacked in one program
        self.cmb = ((Comb8P if os.environ.get("INK_COMB8P", "1") == "1" else Comb8)(d.dev) if COMB8 else None)  # S7e: packed matmul combine
        self.sg = SGate(d.dev) if SGATE else None
        self.ar4 = (ARes4(d.dev, dim=W.H, eps=W.EPS) if (ARES4 == "1" if ARES4 else getattr(self, "n", 1) == 1) else None)
        self.ar4b = ARes4(d.dev, dim=W.H, eps=W.EPS, row=2) if self.ar4 is not None else None   # S9c: co-scheduled second read
        self.attd = (AttD(d.dev, origin=tuple(int(v) for v in os.environ.get("INK_ATTD_ORIGIN", "0,0").split(",")))   # S36 probe: INK_ATTD_ORIGIN=8,0 = off the prefetch receivers
                     if (ATTD == "1" if ATTD else True) else None)   # ink2: default on every card count since S17 (K-block loop; the sdpa_decode fallback was wrong on long caches); INK_ATTD=0 = sdpa
        if self.attd is not None:
            self.attd.prepare(self.nkv, self.nh // self.nkv)   # tables up before any trace capture
        self._biasrn = (BIASRN == "1") if BIASRN else (self.attd is not None and ATTD_SKIP)
        self.cm = CMerge(d.dev) if CMERGE else None
        self.r8 = Route8(d.dev, E=W.E, K=W.K, scale=W.RSCALE * (W.GCAP * W.UCAP if ALG else 1.0)) if ROUTE8 else None
        # dynamic-conv expansion: [32 (h*4+lag)] -> [4*1024 (lag*1024 + h*128 + ch)]
        C = self.kvc
        ex = torch.zeros(32, 4 * C)
        for h in range(self.nkv):
            for lag in range(4):
                ex[h * 4 + lag, lag * C + h * 128: lag * C + (h + 1) * 128] = 1
        self.EX = d.up(ex, BF16)
        # bias-table constants: row 1025 = mask, rows 1026 = sink (via one-hot row), 1027.. = mask
        c = torch.zeros(1, 1, self.nh, TBL); c[..., 1025] = NEG; c[..., 1027:] = NEG
        self.TBLC = d.up(c, F32)
        oh = torch.zeros(1, 1, 1, TBL); oh[..., 1026] = 1.0
        self.SINKROW = d.up(oh, F32)
        self.SINKROW_S = d.up(oh * W.HD ** 0.5, F32)
        self.inv_sqrt5, self.inv3 = 1 / math.sqrt(5), 1 / 3.0
        self.AR = d.up(torch.arange(W.E).float().reshape(1, 1, 1, W.E), F32)
        zr = 3 if CONV2 else 1
        self.z2304 = d.up(torch.zeros(1, 1, zr, W.H), F32)
        self.z1024 = d.up(torch.zeros(1, 1, zr, self.kvc), F32)
        self.zkv = {True: d.up(torch.zeros(1, self.nkv, LL, W.HD), KV_DT), False: d.up(torch.zeros(1, self.nkv, L, W.HD), KV_DT)}
        g = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        self.kv_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                       ttnn.ShardSpec(g, [32, W.HD], ttnn.ShardOrientation.ROW_MAJOR))
        # persistent inputs (written before each step / trace replay)
        self.pos_t = {loc: ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=d.dev) for loc in (True, False)}
        self.emb_t = d.up(torch.zeros(1, 1, 1, W.H), BF16)
        self.tau_t = d.up(torch.ones(1, 1, 1, 1), F32) if TAUDEV else None
        if BIASB:
            self.bb = BiasB(d.dev)
            self.idxr_t = {loc: ttnn.from_torch(torch.zeros(1, LL if loc else L, dtype=torch.int32), dtype=ttnn.uint32,
                                                layout=ttnn.ROW_MAJOR_LAYOUT, device=d.dev) for loc in (True, False)}
        if CIN:
            self.raw_emb = ttnn.from_torch(torch.zeros(1, 1, 1, W.H), dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d.dev,
                                           mesh_mapper=getattr(d, "rep", None))
            self.raw_idx = {loc: ttnn.from_torch(torch.zeros(1, 1, 1, LL if loc else L), dtype=F32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                 device=d.dev, mesh_mapper=getattr(d, "rep", None)) for loc in (True, False)}
        if PERMMM:
            self.idx_t = {loc: d.up(torch.zeros(1, 1, 1, LL if loc else L), F32) for loc in (True, False)}
            self.iotaT = d.up(torch.arange(TBL).float().reshape(1, 1, TBL, 1), F32)
        else:
            self.idx_t = {loc: ttnn.from_torch(torch.zeros(1, LL if loc else L, dtype=torch.int32), dtype=ttnn.uint32, device=d.dev) for loc in (True, False)}
        self.trace = None

    # ------------------------------------------------------------------ state
    def reset(self):
        d = self.d
        self.pos = 0
        if not hasattr(self, "K"):
            ln = lambda l: LL if l in W.LOCAL else L  # noqa: E731
            self.K = [d.up(torch.zeros(1, self.nkv, ln(l), W.HD), KV_DT) for (l, p) in self.vis]   # ink2 S125: KV_DT
            self.V = [d.up(torch.zeros(1, self.nkv, ln(l), W.HD), KV_DT) for (l, p) in self.vis]
            self.conv = [{c: Conv(d, n) for c, n in (("k", self.kvc), ("v", self.kvc), ("attn", W.H), ("mlp", W.H))} for _ in self.vis]
        else:
            for (l, p), kt, vt in zip(self.vis, self.K, self.V):
                ttnn.copy(self.zkv[l in W.LOCAL], kt)
                ttnn.copy(self.zkv[l in W.LOCAL], vt)
            for cv in self.conv:
                for c, st in cv.items():
                    st.zero(self.z1024 if st.C == self.kvc else self.z2304)

    def _idx_raw(self, local):
        saved = self._idx_host
        self._idx_host = lambda idx: self.hostin(idx.float().reshape(1, 1, 1, -1), F32, ttnn.ROW_MAJOR_LAYOUT)
        try:
            return self._idx(local)
        finally:
            del self._idx_host

    def _idx_host(self, idx):
        if PERMMM:
            return self.hostin(idx.float().reshape(1, 1, 1, -1), F32)
        return self.hostin(idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def _idx_build(self, local):
        """ink2 S149: _idx without the host tensor (sets _last_idx only)."""
        saved = self._idx_host
        self._idx_host = lambda idx: None
        try:
            self._idx(local)
        finally:
            del self._idx_host

    def _idx(self, local):
        """gather index over the slots for the current pos: distance / 1024 (no bias) / 1025 (masked) / 1026 sink."""
        p = self.pos
        if local and RING:
            j = torch.arange(LL)
            idx = torch.full((LL,), 1025, dtype=torch.int32)
            r = j[:W.WIN]
            dist = (p - r) % W.WIN                      # the key in ring slot r is at position p - dist
            ok = (p - dist) >= 0
            idx[:W.WIN][ok] = dist[ok].int()
            idx[W.WIN] = 1026
            self._last_idx = idx
            return self._idx_host(idx.reshape(1, LL))
        j = torch.arange(L)
        dist = p - j
        idx = torch.full((L,), 1025, dtype=torch.int32)
        ok = (dist >= 0) & (j < L - 1)
        if local:
            ok = ok & (dist < W.WIN)
            idx[ok] = dist[ok].int()
        else:
            near = ok & (dist < W.REXT)
            idx[near] = dist[near].int()
            idx[ok & ~near] = 1024
        idx[L - 1] = 1026
        self._last_idx = idx
        return self._idx_host(idx.reshape(1, L))

    # ------------------------------------------------------------------ blocks
    def _ta_pool(self):
        if not hasattr(self, "_ta_pool_l"):
            g = self.d.dev.compute_with_storage_grid_size()
            own = {(c.x, c.y) for c in self.ar4.cores}
            if getattr(self, "ar4b", None) is not None:
                own |= {(c.x, c.y) for c in self.ar4b.cores}
            self._ta_pool_l = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x) if (x, y) not in own][:72]
            r_ = os.environ.get("INK_TA_RECT", "")   # ink2: the tail pool as one rectangle "x0,y0,w,h" (ink2's core-range census)
            if r_:
                x0, y0, w_, h_ = (int(v) for v in r_.split(","))
                rc = [ttnn.CoreCoord(x, y) for y in range(y0, y0 + h_) for x in range(x0, x0 + w_)]
                assert not any((c.x, c.y) in own for c in rc)
                self._ta_pool_l = rc
        return self._ta_pool_l

    def _flush_tail(self):
        pt = getattr(self, "_ptail", None)
        if pt is not None:
            self._ptail = None
            k_, c_, i_, _ = self._tail.build(*pt[0], out=pt[1])   # standalone, no signal
            ttnn.generic_op(i_, ttnn.ProgramDescriptor(kernels=k_, semaphores=[], cbs=c_))

    def _ar4_run(self, qb, srcs, **kw):
        """self.ar4(qb, srcs, **kw), fused with a pending MoE tail whose output is the last source (INK_FUSE_TA)."""
        pt = getattr(self, "_ptail", None)
        if pt is not None and len(srcs) >= 2 and srcs[-1] is pt[1] and all(s is not pt[1] for s in srcs[:-1]):
            from ink_hnorm import launch
            self._ptail = None
            k_, c_, i_, _ = self._tail.build(*pt[0], cores=self._ta_pool(), signal=(3, self.ar4.cores), out=pt[1])
            k2, c2, i2, s2, r = self.ar4.build(qb, srcs, wait=(3, self._tail.ncores), **kw)
            launch([(k_, c_, i_, []), (k2, c2, i2, s2)])
            self._ta_n = getattr(self, "_ta_n", 0) + 1
            if self._ta_n == 1:
                print("ink2 FUSE_TA active", flush=True)
            return r
        self._flush_tail()
        return self.ar4(qb, srcs, **kw)

    def _fuse_cra(self, ao, hist, taps, res, q, blocks, norm, out_mc, rtx=None):
        """ink2 INK_FUSE_CRA: hs = conv4r(ao) (+ res) and attn_res(q, blocks + [hs], norm) as ONE program, or None
        when the ARes4 path does not apply (the caller then runs the two programs)."""
        from ink_hnorm import launch
        srcs = list(blocks) + [None]
        pend = getattr(ao, "_xc_pending", False) and FUSE_XC3
        if pend and self.ar3 is None and self.ar4 is not None and 2 <= len(srcs) <= 8 and q.shape[-2] == 1 and \
                all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in blocks):
            qb = self._qb.get(id(q))
            if qb is None:
                qb = self.d.bf(ttnn.multiply(q, W.H ** -0.5))
                self._qb[id(q)] = qb

            def _cons(hs_, ncc):
                s2 = list(blocks) + [hs_]
                return self.ar4.build(qb, s2, norm=norm, out_mc=out_mc if norm is not None else None, wait=(4, ncc))
            hs, a = ao.launch(self.conv4, hist, taps, res, True, F32, consumer=(self.ar4.cores, _cons))
            if not getattr(self, "_xc3_log", False):
                self._xc3_log = True
                print("ink2 FUSE_XC3 active", flush=True)
            return hs, a
        if (not self._att_local() or self.ar3 is not None or self.ar4 is None or not 2 <= len(srcs) <= 8 or q.shape[-2] != 1
                or not all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in blocks)):
            return None
        d = self.d
        qb = self._qb.get(id(q))
        if qb is None:
            qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
            self._qb[id(q)] = qb
        if not hasattr(self, "_cra_pool"):
            g = d.dev.compute_with_storage_grid_size()
            own = {(c.x, c.y) for c in self.ar4.cores}
            if FUSE_CRR:
                from ink_rtx import Route8X
                ox, oy = (int(v) for v in os.environ.get("INK_CRR_ORIGIN", "7,1").split(","))
                self._rtxc = Route8X(d.dev, E=W.E, K=W.K, scale=W.RSCALE * (W.GCAP * W.UCAP if ALG else 1.0), origin=(ox, oy))
                own |= {(c.x, c.y) for c in self._rtxc.cores}
            self._cra_pool = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x) if (x, y) not in own][:72]
            r_ = os.environ.get("INK_CRA_RECT", "")   # ink2: the conv4r pool as one rectangle "x0,y0,w,h"
            if r_:
                x0, y0, w_, h_ = (int(v) for v in r_.split(","))
                rc = [ttnn.CoreCoord(x, y) for y in range(y0, y0 + h_) for x in range(x0, x0 + w_)]
                assert not any((c.x, c.y) in own for c in rc)
                self._cra_pool = rc
        k1, c1, i1, s1, hs = self.conv4.res_build(ao, hist, taps, res=res, rnd=True, out_dtype=F32, cores=self._cra_pool,
                                                  signal=(3, self.ar4.cores))
        srcs[-1] = hs
        if rtx is not None and MK_CRR:   # bsfp4 INK_MK_CRR: the three as phases of ONE persistent program (mkgen)
            from mkgen import Phase, persist
            c00 = ttnn.CoreCoord(0, 0)
            k1, c1, i1, s1, hs = self.conv4.res_build(ao, hist, taps, res=res, rnd=True, out_dtype=F32, signal=(8, [c00]))
            srcs[-1] = hs
            k2, c2, i2, s2, a = self.ar4.build(qb, srcs, norm=norm, out_mc=out_mc if norm is not None else None,
                                               wait=(9, 1), signal=(10, [c00]))
            k3, c3, i3, s3, r = self._rtxc.build(a, rtx[0], rtx[1], wait=(11, 1))
            relays = [(0, (0, 0), 8, self.conv4.res_ncores, 9, [(c.x, c.y) for c in self.ar4.cores]),
                      (1, (0, 0), 10, self.ar4.nc, 11, [(c.x, c.y) for c in self._rtxc.cores])]
            mk = persist([Phase("conv4r", k1, c1, i1, s1), Phase("ares4", k2, c2, i2, s2), Phase("rtx", k3, c3, i3, s3)],
                         relays, os.environ.get("MK_OUT", "/out/mk/gen"), d.dev, verbose=not getattr(self, "_mkcrr_log", False))
            ttnn.generic_op(mk.ios, mk.desc)
            self._pre_rtx = (id(a), r)
            if not getattr(self, "_mkcrr_log", False):
                self._mkcrr_log = True
                print("bsfp4 MK_CRR active", flush=True)
            return hs, a
        if rtx is not None:   # INK_FUSE_CRR: + the router on its own 4 x 4 block, waiting for ARes4's 8 bumps
            k2, c2, i2, s2, a = self.ar4.build(qb, srcs, norm=norm, out_mc=out_mc if norm is not None else None,
                                               wait=(3, self.conv4.res_ncores), signal=(4, self._rtxc.cores))
            k3, c3, i3, s3, r = self._rtxc.build(a, rtx[0], rtx[1], wait=(4, self.ar4.nc))
            launch([(k1, c1, i1, s1), (k2, c2, i2, s2), (k3, c3, i3, s3)])
            self._pre_rtx = (id(a), r)
            if not getattr(self, "_crr_log", False):
                self._crr_log = True
                print("ink2 FUSE_CRR active", flush=True)
            return hs, a
        k2, c2, i2, s2, a = self.ar4.build(qb, srcs, norm=norm, out_mc=out_mc if norm is not None else None,
                                           wait=(3, self.conv4.res_ncores))
        launch([(k1, c1, i1, s1), (k2, c2, i2, s2)])
        return hs, a

    def attn_res(self, q, srcs, split=False, norm=None, out_mc=None):
        """q [1,1,k,H] fp32; srcs list of [1,1,1,H] (bf16/fp32) -> [1,1,k,H] fp32 (softmax over rms(src)).
        norm (k = 1): the weighted RMSNorm weight applied to the result (-> bf16, as wnorm), out_mc its memory config."""
        d = self.d
        if getattr(self, "_ptail", None) is not None and not (self.ar3 is None and self.ar4 is not None and 1 <= len(srcs) <= 8
                                                              and q.shape[-2] <= 4):
            self._flush_tail()
        if (self.ar3 is not None and (norm is not None or ARES3_ALL) and 1 <= len(srcs) <= 8 and q.shape[-2] <= 4
                and (norm is None or q.shape[-2] == 1)
                and all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in srcs)):
            qb = self._qb.get(id(q))
            if qb is None:
                qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
                self._qb[id(q)] = qb
            return self.ar3(qb, srcs, split=split, norm=None if norm is None else (norm, W.EPS), out_mc=out_mc)
        if (self.ar4 is not None and 1 <= len(srcs) <= 8 and q.shape[-2] <= 4
                and all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in srcs)):
            qb = self._qb.get(id(q))
            if qb is None:
                qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
                self._qb[id(q)] = qb
            return self._ar4_run(qb, srcs, split=split, norm=norm, out_mc=out_mc if norm is not None else None)   # S9a / S9b
        if norm is not None:
            if isinstance(norm, (list, tuple)):
                rows = self.attn_res(q, srcs, split=True)
                return [self.wnorm(r, w, out_mc) for r, w in zip(rows, norm)]
            return self.wnorm(self.attn_res(q, srcs), norm, out_mc)
        key = tuple(id(s) for s in srcs)
        if (self.ar4 is not None and 1 <= len(srcs) <= 8 and q.shape[-2] <= 4
                and all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in srcs)):
            qb = self._qb.get(id(q))
            if qb is None:
                qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
                self._qb[id(q)] = qb
            return self._ar4_run(qb, srcs, split=split)
        if self.ar2 is not None and ARBF and 1 <= len(srcs) <= 8 and q.shape[-2] <= 4:
            rows = [self.rms_c(s) for s in srcs]
            if all(r.dtype == BF16 and not r.is_sharded() for r in rows):
                qb = self._qb.get(id(q))
                if qb is None:
                    qb = d.bf(ttnn.multiply(q, W.H ** -0.5))
                    self._qb[id(q)] = qb
                return self.ar2(qb, rows, split=split)
        S = self._sc.get(key) if RMSC else None
        if S is None:
            rows = [self.rms_c(s) for s in srcs]
            if len(rows) == 1:
                Sb = rows[0]
            elif self.stk is not None and all(r.dtype == BF16 and not r.is_sharded() for r in rows):
                Sb = self.stk(rows)
            else:
                Sb = ttnn.concat(rows, dim=2)
            S = (None if (ARBF and Sb.dtype == BF16 and os.environ.get("INK_ARMIX", "1") == "1") else d.f32(Sb), Sb)
            if RMSC:
                self._sc[key] = S
                self._keep.append(srcs)
        S, Sb = S
        if ARBF and Sb.dtype == BF16:
            qb = self._qb.get(id(q))
            if qb is None:
                qb = d.bf(ttnn.multiply(q, W.H ** -0.5))                                # scale folded into the query (S6k)
                self._qb[id(q)] = qb
            sc = d.mm(qb, Sb, dtype=F32, transpose_b=True)
        else:
            sc = ttnn.multiply(ttnn.matmul(q, S, transpose_b=True, compute_kernel_config=d.hifi, dtype=F32), W.H ** -0.5)
        w = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=d.hifi) if FSM2 else d.softmax(sc)
        o = d.mm(w, S if S is not None else Sb, dtype=F32)   # S6l: fp32 x bf16 rows
        if split:
            return [ttnn.slice(o, (0, 0, i, 0), (1, 1, i + 1, W.H)) for i in range(q.shape[-2])]
        return o

    def rms_c(self, x):
        """unweighted rms of a state; cached per tensor object within one step (block states are read many times)."""
        if not RMSC:
            return self.unorm(x)
        r = self._rc.get(id(x))
        if r is None:
            r = self.unorm(x)
            self._rc[id(x)] = r
            self._keep.append(x)
        return r

    def conv_step(self, st, x, taps, dynamic=None):
        """x fp32 [1,1,1,C]. static taps: list of 4 rows (tap 3 = current). dynamic: (static rows by lag, dyn [1,1,1,4C])."""
        d = self.d
        x0 = x
        x = d.f32(x) if not (CONV4 and CONV3 and dynamic is None) else x
        if CONV2:
            seq = ttnn.concat([x, st.h3], dim=2)                                     # [1,1,4,C] lag 0..3
            if dynamic is None:
                out = ttnn.sum(ttnn.multiply(seq, taps), dim=2, keepdim=True)
            else:
                sw, dyn = dynamic
                wl = ttnn.add(sw, ttnn.reshape(dyn, (1, 1, 4, st.C)))
                out = ttnn.multiply(ttnn.sum(ttnn.multiply(seq, wl), dim=2, keepdim=True), self.inv3)
            ttnn.copy(ttnn.slice(seq, (0, 0, 0, 0), (1, 1, 3, st.C)), st.h3)
            return out
        if dynamic is None and CONV3 and CONV4:
            return self.conv4(x0, st.hist, taps)
        if dynamic is None and CONV3:
            acc = ttnn.multiply(x, taps[3])
            for lag in (1, 2, 3):
                acc = ttnn.addcmul(acc, st.hist[lag - 1], taps[3 - lag])
            st.push(x)
            return acc
        if dynamic is None:
            seq = [x] + st.hist  # current, t-1, t-2, t-3
            acc = ttnn.multiply(x, taps[3])
            for lag in (1, 2, 3):
                acc = ttnn.add(acc, ttnn.multiply(seq[lag], taps[3 - lag]))
            out = ttnn.multiply(ttnn.add(acc, x), self.inv_sqrt5)
        else:
            sw, dyn = dynamic
            C = st.C
            seq = [x] + st.hist
            acc = None
            for lag in range(4):
                wl = ttnn.add(sw[lag], ttnn.slice(dyn, (0, 0, 0, lag * C), (1, 1, 1, (lag + 1) * C)))
                t = ttnn.multiply(seq[lag], wl)
                acc = t if acc is None else ttnn.add(acc, t)
            out = ttnn.multiply(ttnn.add(acc, x), self.inv3)
        st.push(x)
        return out

    def attention(self, v, Ld, xq, xk, xv, cv):
        """one attention visit. xq/xk/xv bf16 [1,1,1,H] (already normed). returns bf16 [1,1,1,H] (o_proj output)."""
        d = self.d
        loc = Ld["local"]
        self._xs = {}
        NH, NKV = self.nh, self.nkv
        NG = NH // NKV
        tau = 1.0 if loc else 1.0 + W.LS_ALPHA * math.log(max((self.pos + 1) / W.LS_FLOOR, 1.0))
        assert TAUDEV or tau == 1.0 or self.trace is None, "log scaling (pos >= 8191) in a trace needs INK_TAU_DEV=1"
        # q
        qm = QMERGE and HNORM and SGATE and CONV4 and "wqm" in Ld
        if qm:
            y = self._pf.mm(xq, self._vl, "wqm", BF16, exact_n=False) if hasattr(self, "_pf") and self._pf.has(self._vl, "wqm") else None
            y = (y if y is not None else
                 self._dskq(xq, Ld["wqm_dsk"]) if "wqm_dsk" in Ld else
                 self.lin(xq, Ld, "wqm") if "wqm" in DSATT else d.mmw(xq, Ld["wqm"]))        # [1,1,1,6560]: q | r | gate | sink
            qjobs = [("l2", y, W.QK_CLIP, Ld["qscale"], W.HD, NH, 0),
                     ("l2", y, W.REL_CLIP, Ld["rscale"], W.DREL, NH, (NH * W.HD) // 32)]
            qsplit = (int(os.environ.get("INK_QSPLIT", "8")), 1)                       # S7o: q heads over 8 cores
            if COSCHED and loc and KVNC_ON and KVD and KVW and CONV3 and not CONV2:
                # S7p: the k/v projection first, then the q/r norms and the fused k/v step as ONE program (disjoint cores)
                from ink_hnorm import launch
                if (MKPAIR and "kv" in MKSEL and "wkv_dsk" in Ld and xk is xq and xv is xq and self._biasrn and BIASB and "PT" in Ld):
                    # ink2 MKPAIR: wkv (dsk2, columns 0-7 x rows 0-7) || kvnc (rows 8-9) waiting for its 64 owner bumps,
                    # q-norm (column 8) and biasb (columns 9-10) in ONE program
                    P = self._mkpools()
                    if not getattr(self, "_mklog_kv", False):
                        self._mklog_kv = True
                        self.log("ink2 MKPAIR: wkv pair active")
                    dk, dc, dio, dsm, kv = self._dsk_wkv.build(xq, Ld["wkv_dsk"], signal=(7, P["kvnc"]))
                    jk, jc, jio, jsm = self.kvn.build(self._kv_jobs(v, Ld, xq, xk, xv, cv, kv_pre=kv), pool=P["kvnc"],
                                                      wait=(7, self._dsk_wkv.owners()))
                    kn, kc, kio, (q,) = self.hn.build(qjobs[:1], splits=qsplit[:1], pool=P["qnorm"])
                    s0 = 2 * NH * W.HD + NH * W.DREL
                    bk, bc, bio, bias = self.bb.build(None, y, Ld["PT"], self.idxr_t[loc], LL, NH, s0,
                                                      rnorm=(Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), cores=P["biasb"],
                                                      **self._bskip(loc))
                    launch([(dk, dc, dio, dsm), (jk, jc, jio, jsm), (kn, kc, kio), (bk, bc, bio)])
                    self._qm = y
                    return self._attn_qm(v, Ld, xq, xk, xv, cv, q, None, y, kv_done=True, bias_pre=bias)
                FP = self._free_pools() if (os.environ.get("INK_CS_FREE", "1") == "1" and self._biasrn and BIASB and "PT" in Ld) else None
                if FP:   # ink2: the co-scheduled norm program on the cores outside the prefetch receivers (cols 8-10, row 9)
                    jk, jc, jio = self.kvn.build(self._kv_jobs(v, Ld, xq, xk, xv, cv), pool=FP["kvnc"])
                else:
                    jk, jc, jio = self.kvn.build(self._kv_jobs(v, Ld, xq, xk, xv, cv), row0=3)
                if (os.environ.get("INK_LCHAIN", "0") == "1" and FP and self._biasrn and BIASB and "PT" in Ld
                        and self.attd is not None and self.attd.fits(self.K[v])):
                    # S36: [q-norm || kvnc || biasb] -> AttD as ONE program: the producers bump semaphore 9 on every
                    # AttD core after their outputs land; AttD issues its constants, waits for all of them, then reads
                    SEMW = 9
                    acores = self.attd.plan_cores(self.K[v], loc=True)
                    tsig = os.environ.get("INK_LCHAIN_TSIG", "1") == "1"
                    Ja = len(acores) // self.nkv
                    grp = lambda job, i_: acores[i_ * Ja:(i_ + 1) * Ja]   # noqa: E731  (AttD cores of kv group i: rows g)
                    jk, jc, jio = self.kvn.build(self._kv_jobs(v, Ld, xq, xk, xv, cv), pool=FP["kvnc"],
                                                 signal=(SEMW, grp if tsig else acores))
                    nkv_ = 2 if tsig else self.kvn._last_ncores   # targeted: k and v core of the own head
                    kn, kc, kio, (q,) = self.hn.build(qjobs[:1], splits=qsplit[:1], pool=FP["qnorm"],
                                                      signal=(SEMW, grp if tsig else acores))
                    nq_ = 1 if tsig else self.hn._last_ncores    # targeted: the q-norm core of the own head group
                    s0 = 2 * NH * W.HD + NH * W.DREL
                    bk, bc, bio, bias = self.bb.build(None, y, Ld["PT"], self.idxr_t[loc], LL, NH, s0,
                                                      rnorm=(Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32), cores=FP["biasb"],
                                                      signal=(SEMW, acores), **self._bskip(loc))
                    nb_ = self.bb._last_ncores
                    ak, ac, aio, asm, o = self.attd.build(q, self.K[v], self.V[v], bias, W.HD ** -0.5, loc=True,
                                                          pos=self.pos_t[False] if ATTD_SKIP else None,
                                                          nrt=W.WIN // 32 if RING else None, wait=(SEMW, nq_ + nkv_ + nb_))
                    launch([(kn, kc, kio), (jk, jc, jio), (bk, bc, bio), (ak, ac, aio, asm)])
                    if not getattr(self, "_lchain_log", False):
                        self._lchain_log = True
                        self.log(f"ink2 LCHAIN: local q-norm || kvnc || biasb -> AttD in one program ({nq_}+{nkv_}+{nb_} producers, {len(acores)} AttD cores)")
                    self._qm = y
                    self._o_pre = o
                    return self._attn_qm(v, Ld, xq, xk, xv, cv, q, None, y, kv_done=True, bias_pre=bias)
                if self._biasrn and BIASB and "PT" in Ld:   # S7r: + the bias builder with the r norm inside (rows 5..7)
                    kn, kc, kio, (q,) = self.hn.build(qjobs[:1], splits=qsplit[:1], **({"pool": FP["qnorm"]} if FP else {}))
                    s0 = 2 * NH * W.HD + NH * W.DREL
                    bk, bc, bio, bias = self.bb.build(None, y, Ld["PT"], self.idxr_t[loc], LL, NH, s0,
                                                      rnorm=(Ld["rscale"], W.REL_CLIP, (NH * W.HD) // 32),
                                                      **({"cores": FP["biasb"]} if FP else {"row0": 5, "max_cores": 33}),
                                                      **self._bskip(loc))
                    launch([(kn, kc, kio), (jk, jc, jio), (bk, bc, bio)])
                    self._qm = y
                    return self._attn_qm(v, Ld, xq, xk, xv, cv, q, None, y, kv_done=True, bias_pre=bias)
                kn, kc, kio, (q, r) = self.hn.build(qjobs, splits=qsplit)
                launch([(kn, kc, kio), (jk, jc, jio)])
                self._qm = y
                return self._attn_qm(v, Ld, xq, xk, xv, cv, q, r, y, kv_done=True)
            if FUSE_GCS and not loc and not TAUDEV and tau == 1.0:
                g_ = self._attn_gcs(v, Ld, xq, xk, xv, cv, qjobs, qsplit, y)
                if g_ is not None:
                    return g_
            q, r = self.hn(qjobs, splits=qsplit)
            if not loc and (TAUDEV or tau != 1.0):
                tv = self.tau_t if TAUDEV else tau
                q = d.bf(ttnn.multiply(d.f32(q), tv))
                r = d.bf(ttnn.multiply(d.f32(r), tv))
            self._qm = y
            return self._attn_qm(v, Ld, xq, xk, xv, cv, q, r, y)
        q = ttnn.reshape(self.lin(xq, Ld, "wq"), (1, 1, NH, W.HD))
        r = ttnn.reshape(d.mm(xq, Ld["wr"]), (1, 1, NH, W.DREL))
        if HNORM:
            if q.is_sharded():
                q = ttnn.to_memory_config(q, DRAM)
            q, r = self.hn([("l2", q, W.QK_CLIP, Ld["qscale"], W.HD), ("l2", r, W.REL_CLIP, Ld["rscale"], W.DREL)])
        else:
            q = d.bf(d.l2clip(q, W.QK_CLIP, Ld["qscale"]))
            r = d.bf(d.l2clip(r, W.REL_CLIP, Ld["rscale"]))
        if not loc and tau != 1.0:
            q = d.bf(ttnn.multiply(d.f32(q), tau))
        if not loc and tau != 1.0:
            r = d.bf(ttnn.multiply(d.f32(r), tau))
        b = d.bf(d.mm(r, Ld["P"], dtype=BF16))                                   # [1,1,24,TBL] (bf16 like the ref)
        sink = d.mm(xq, Ld["ws"], dtype=BF16)                                    # [1,1,1,24]
        sinkc = ttnn.transpose(d.f32(sink), -2, -1)                              # [1,1,24,1]
        tbl = ttnn.add(ttnn.add(d.f32(b), ttnn.multiply(sinkc, self.SINKROW)), self.TBLC)  # [1,1,24,TBL]
        # k, v (+ conv)
        k = self.lin(xk, Ld, "wk")
        vv = self.lin(xv, Ld, "wv")
        if loc:
            k = self.conv_step(cv["k"], k, Ld["kconv"])
            vv = self.conv_step(cv["v"], vv, Ld["vconv"])
        else:
            dk = d.mm(d.mm(xk, Ld["kwproj"]), self.EX, dtype=F32)
            dv = d.mm(d.mm(xv, Ld["vwproj"]), self.EX, dtype=F32)
            k = self.conv_step(cv["k"], k, None, (Ld["kstatic"], dk))
            vv = self.conv_step(cv["v"], vv, None, (Ld["vstatic"], dv))
        if HNORM:
            k, vv = self.hn([("l2", ttnn.reshape(d.bf(k), (1, 1, NKV, W.HD)), W.QK_CLIP, None, W.HD),
                             ("rms", ttnn.reshape(d.bf(vv), (1, 1, NKV, W.HD)), W.EPS, None, W.HD)])
        else:
            k = d.bf(d.l2clip(ttnn.reshape(d.bf(k), (1, 1, NKV, W.HD)), W.QK_CLIP))
            vv = d.bf(d.rms(ttnn.reshape(d.bf(vv), (1, 1, NKV, W.HD))))
        ttnn.experimental.paged_update_cache(self.K[v], ttnn.to_memory_config(k, self.kv_mc), update_idxs_tensor=self.pos_t[loc])
        ttnn.experimental.paged_update_cache(self.V[v], ttnn.to_memory_config(vv, self.kv_mc), update_idxs_tensor=self.pos_t[loc])
        if SDPA and PERMMM:
            # sdpa_decode adds the mask before the scale ((qk + mask) * scale): the one-hot carries sqrt(d)
            if ("s", loc) not in self._perm:
                self._perm[("s", loc)] = ttnn.typecast(ttnn.multiply(ttnn.eq(self.idx_t[loc], self.iotaT), W.HD ** 0.5), BF16)
            bias = ttnn.matmul(d.bf(tbl), self._perm[("s", loc)], compute_kernel_config=d.hifi, dtype=BF16)  # [1,1,NH,slots]
            o = ttnn.transformer.scaled_dot_product_attention_decode(q, self.K[v], self.V[v], is_causal=False, attn_mask=bias,
                                                                    scale=W.HD ** -0.5, compute_kernel_config=d.hifi)
            if SGATE:
                g = self.lin(xq, Ld, "wg")
                o = self.sg(o, ttnn.to_memory_config(g, DRAM) if g.is_sharded() else g)
            else:
                o = ttnn.reshape(o, (1, 1, 1, NH * W.HD))
                gate = ttnn.sigmoid(d.f32(self.lin(xq, Ld, "wg")))
                o = d.bf(ttnn.multiply(d.f32(o), gate))
            self._xs = {}
            return d.bf(self.reduce_att(self.lin(o, Ld, "wo", dtype=self.red_dt)))
        # scores [1, 8, 3, L]
        qg = ttnn.reshape(q, (1, NKV, NG, W.HD))
        sc = ttnn.multiply(ttnn.matmul(qg, self.K[v], transpose_b=True, compute_kernel_config=d.hifi, dtype=BF16), W.HD ** -0.5)
        # bias [24, L] via gather of the table (rows = table index, cols = heads)
        if PERMMM:   # exact: bf16 table x one-hot, fp32 accumulation (one nonzero term per output)
            if loc not in self._perm:
                self._perm[loc] = ttnn.typecast(ttnn.eq(self.idx_t[loc], self.iotaT), BF16)   # [1,1,TBL,slots]
            bias = ttnn.matmul(d.bf(tbl), self._perm[loc], compute_kernel_config=d.hifi, dtype=F32)  # [1,1,NH,slots]
            bias = ttnn.reshape(bias, (1, NKV, NG, LL if loc else L))
        else:
            tblT = ttnn.to_layout(ttnn.transpose(ttnn.reshape(d.bf(tbl), (1, NH, TBL)), -2, -1), ttnn.ROW_MAJOR_LAYOUT)  # [1, TBL, 24]
            tblT = ttnn.reshape(tblT, (TBL, NH))
            bias = ttnn.embedding(self.idx_t[loc], tblT, layout=TILE)                    # [1, L, 24]
            bias = ttnn.reshape(ttnn.transpose(bias, -2, -1), (1, NKV, NG, LL if loc else L))
        sc = ttnn.add(d.f32(sc), d.f32(bias))
        if FSM:
            p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=d.hifi)
            p = d.bf(p)
        else:
            p = d.bf(d.softmax(sc))
        if PVCFG:
            kt = (LL if loc else L) // 32
            bw = kt if kt <= 40 else next(b for b in (32, 16, 8, 4, 2, 1) if kt % b == 0)
            pc = ttnn.MatmulMultiCoreReuseProgramConfig(compute_with_storage_grid_size=(NKV, 1), in0_block_w=bw, out_subblock_h=1,
                                                        out_subblock_w=W.HD // 32, per_core_M=1, per_core_N=W.HD // 32)
            # one K block (sliding): same accumulation as the auto config; several K blocks (global): fp32 partials, one rounding
            o = ttnn.matmul(p, self.V[v], compute_kernel_config=d.hifi, dtype=BF16 if bw == kt else F32, program_config=pc)
            o = d.bf(o)
        else:
            o = ttnn.matmul(p, self.V[v], compute_kernel_config=d.hifi, dtype=BF16)    # [1,8,3,128]
        o = ttnn.reshape(o, (1, 1, 1, NH * W.HD))
        gate = ttnn.sigmoid(d.f32(self.lin(xq, Ld, "wg")))
        o = d.bf(ttnn.multiply(d.f32(o), gate))
        self._xs = {}                                      # free the L1 activation shards before o_proj / the next ops
        return d.bf(self.reduce_att(self.lin(o, Ld, "wo", dtype=self.red_dt)))

    def wnorm(self, x, w, mc=None):
        """bf16(RMSNorm(x) * w): the input norms of attention / MLP and the final norm."""
        if not ADDN:
            return self.d.bf(self.d.rms(x, w))
        self._addn_init()
        return self._addn.norm(x if (NF32 and x.dtype == F32 and not x.is_sharded()) else self.d.bf(x), w, W.EPS,
                               **({"out_mc": mc} if mc is not None else {}))

    def _addn_init(self):
        if not hasattr(self, "_addn"):
            from ink_addn import InkNorm
            self._addn = InkNorm(self.d.dev, dim=W.H, n_cores=8)
            self._ones_w = self.d.up(torch.ones(1, 1, 1, W.H), F32)

    def unorm(self, x):
        """unweighted rms of a [1,1,1,H] row (fp32 chain, or `addn` with a ones weight: bf16 out)."""
        if ADDNU and ADDN and x.shape[-2] == 1 and x.shape[-1] == W.H:
            self._addn_init()
            return self._addn.norm(x if (NF32 and x.dtype == F32 and not x.is_sharded()) else self.d.bf(x), self._ones_w, W.EPS)
        return self.d.rms(x)

    def _mkpools(self):
        """ink2 MKPAIR core pools outside dsk2's rectangle (columns 0-7 x rows 0-7): kvnc / sgate = rows 8-9 of
        columns 0-7 (16), q-norm = column 8 rows 0-7, biasb = columns 9-10 rows 0-5 (11); AttD sits on columns 8-10 rows 0-7."""
        if not hasattr(self, "_mkp"):
            C = ttnn.CoreCoord
            low = [C(x, y) for y in (8, 9) for x in range(8)]
            self._mkp = dict(kvnc=low, sgate=low, qnorm=[C(8, y) for y in range(8)],
                             biasb=[C(x, y) for y in range(6) for x in (9, 10)][:11])
        return self._mkp

    def _kv_jobs(self, v, Ld, xq, xk, xv, cv, kv_pre=None):
        NKV = self.nkv
        C = NKV * W.HD
        loc = Ld["local"]
        kr = vr = 0
        if "wkv" in Ld and xk is xq and xv is xq:
            kx = vx = kv_pre if kv_pre is not None else self.lin(xq, Ld, "wkv")
            kp, vp = 0, C // 32
        else:
            kv2 = self._kv_rows(Ld, xk, xv)
            kvp = None if kv2 is not None else self._kv_pair(Ld, xk, xv)
            if kv2 is not None:
                kx = vx = kv2
                kp, vp, kr, vr = 0, Ld["wk"].shape[-1] // 32, 0, 1
            elif kvp is not None:
                kx = vx = kvp
                kp, vp = 0, Ld["wk_dsk"].shape[-1] // 32
            else:
                kx, vx, kp, vp = self.lin(xk, Ld, "wk"), self.lin(xv, Ld, "wv"), 0, 0
        return [dict(x=kx, xp0=kp, xrow=kr, hist=cv["k"].hist, taps=Ld["kconv"], cache=self.K[v], pos=self.pos_t[loc], mode="l2",
                     p=W.QK_CLIP, nh=NKV),
                dict(x=vx, xp0=vp, xrow=vr, hist=cv["v"].hist, taps=Ld["vconv"], cache=self.V[v], pos=self.pos_t[loc], mode="rms",
                     p=W.EPS, nh=NKV)]

    def _attn_gcs(self, v, Ld, xq, xk, xv, cv, qjobs, qsplit, y):
        """ink2 INK_FUSE_GCS (global visits): [q/r norms || k|kw, v|vw dsk2 pair] then [bias || k conv4d || v conv4d],
        two launches instead of five programs; same kernels on other cores (bitwise). None = not applicable."""
        d = self.d
        FP = self._free_pools()
        if (FP is None or not (CONV4D and HNORM and CONV4 and KVPAIR and BIASB and "PT" in Ld and "wkg_dsk" in Ld
                               and hasattr(self, "_dskgk")) or not self._att_local()
                or (hasattr(self, "_pf") and self._pf.has(self._vl, "kvg2"))):
            return None
        from ink_hnorm import launch
        NH = self.nh
        C_ = ttnn.CoreCoord
        kn, kc, kio, (q, r) = self.hn.build(qjobs, splits=qsplit, pool=FP["qnorm"] + FP["kvnc"])
        if r.is_sharded():
            return None   # (not reached on 1 card: the plain path would fall back to the table build)
        Ng, Ck = Ld["wkg_dsk"].shape[-1], Ld["wk"].shape[-1]
        kvg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 2 * Ng]), ttnn.bfloat16, ttnn.TILE_LAYOUT, d.dev, ttnn.DRAM_MEMORY_CONFIG)
        dks, dcs, dios, dsem = [], [], [], {}
        for (dk, x_, w_, off) in [(self._dskgk, xk, Ld["wkg_dsk"], 0), (self._dskgv, xv, Ld["wvg_dsk"], Ng // 32)]:
            k_, c_, io_, sm_, _ = dk.build(x_, w_, out=kvg, out_off=off)
            dks += k_; dcs += c_; dios += io_
            for sd in sm_:
                dsem.setdefault(sd.id, []).append(dk.crs)
        sds = []
        for i, rs in dsem.items():
            u = rs[0]
            for r_ in rs[1:]:
                u = u.merge(r_)
            sds.append(ttnn.SemaphoreDescriptor(id=i, core_ranges=u, initial_value=0))
        launch([(kn, kc, kio), (dks, dcs, dios, sds)])
        s0 = 2 * NH * W.HD + NH * W.DREL
        bk, bc, bio, bias = self.bb.build(r, y, Ld["PT"], self.idxr_t[False], L, NH, s0, cores=FP["biasb"], **self._bskip(False), **self._gidx(False))
        ka = [C_(x, y_) for y_ in range(0, 4) for x in range(8)]
        kb_ = [C_(x, y_) for y_ in range(4, 8) for x in range(8)]
        k1, c1, i1, kb = self.conv4.dyn_build(kvg, cv["k"].hist, Ld["kstatic"], kvg, x_page0=0, d_page0=Ck // 32, cores=ka)
        k2, c2, i2, vb = self.conv4.dyn_build(kvg, cv["v"].hist, Ld["vstatic"], kvg, x_page0=Ng // 32, d_page0=(Ng + Ck) // 32, cores=kb_)
        launch([(bk, bc, bio), (k1, c1, i1), (k2, c2, i2)])
        self._biasp = bias
        self._kv_store(v, False, kb, vb)
        self._qm = y
        if not getattr(self, "_gcs_log", False):
            self._gcs_log = True
            print("ink2 FUSE_GCS active", flush=True)
        gp0 = (NH * W.HD + NH * W.DREL) // 32
        p4 = PERM4 and "Ps" in Ld
        return self._attn_qm_tail(v, Ld, False, q, y, None, gp0, p4)

    def _gidx_on(self):
        return GIDX and BIASB and self.attd is not None and ATTD_SKIP and all("PT" in Ld_ for Ld_ in self.L)

    def _gidx(self, loc):
        """ink2: global visits: BiasB builds the index rows from pos (the decode _idx rule) instead of reading idxr_t."""
        return dict(gidx=W.REXT) if (not loc and self._gidx_on()) else {}

    def _bskip(self, loc):
        """S8d: the bias builder builds only the filled slot tiles when AttD skips the empty ones (same pos / ring rule)."""
        if self.attd is None or not ATTD_SKIP:
            return {}
        return dict(pos=self.pos_t[False], nrt=W.WIN // 32 if (loc and RING) else None)

    def _attn_qm(self, v, Ld, xq, xk, xv, cv, q, r, y, kv_done=False, bias_pre=None):
        """attention with the merged projection row y = [q | r | gate | sink]."""
        d = self.d
        loc = Ld["local"]
        NH, NKV = self.nh, self.nkv
        gp0 = (NH * W.HD + NH * W.DREL) // 32                                        # gate pages
        s0 = 2 * NH * W.HD + NH * W.DREL                                             # sink element offset
        p4 = PERM4 and "Ps" in Ld
        if bias_pre is not None:
            tbl = None
            self._biasp = bias_pre
        elif BIASB and "PT" in Ld and not r.is_sharded():
            tbl = None
            self._biasp = self.bb(r, y, Ld["PT"], self.idxr_t[loc], LL if loc else L, NH, s0, **self._bskip(loc), **self._gidx(loc))
        else:
            b = d.bf(d.mm(r, Ld["Ps"] if p4 else Ld["P"], dtype=BF16))
            sink = ttnn.slice(y, (0, 0, 0, s0), (1, 1, 1, s0 + NH))
            sinkc = ttnn.transpose(d.f32(sink), -2, -1)
            tbl = ttnn.add(ttnn.add(d.f32(b), ttnn.multiply(sinkc, self.SINKROW_S if p4 else self.SINKROW)), self.TBLC)
        if kv_done:
            return self._attn_qm_tail(v, Ld, loc, q, y, tbl, gp0, p4)
        if KVNC_ON and KVD and loc and KVW and CONV3 and not CONV2:   # S7n: conv + head norm + cache write in one program
            C = NKV * W.HD
            kr = vr = 0
            if "wkv" in Ld and xk is xq and xv is xq:
                kx = vx = self.lin(xq, Ld, "wkv")
                kp, vp = 0, C // 32
            else:
                kv2 = self._kv_rows(Ld, xk, xv)
                kvp = None if kv2 is not None else self._kv_pair(Ld, xk, xv)
                if kv2 is not None:
                    kx = vx = kv2
                    kp, vp, kr, vr = 0, Ld["wk"].shape[-1] // 32, 0, 1
                elif kvp is not None:
                    kx = vx = kvp
                    kp, vp = 0, Ld["wk_dsk"].shape[-1] // 32
                else:
                    kx, vx, kp, vp = self.lin(xk, Ld, "wk"), self.lin(xv, Ld, "wv"), 0, 0
            self.kvn([dict(x=kx, xp0=kp, xrow=kr, hist=cv["k"].hist, taps=Ld["kconv"], cache=self.K[v], pos=self.pos_t[loc], mode="l2",
                           p=W.QK_CLIP, nh=NKV),
                      dict(x=vx, xp0=vp, xrow=vr, hist=cv["v"].hist, taps=Ld["vconv"], cache=self.V[v], pos=self.pos_t[loc], mode="rms",
                           p=W.EPS, nh=NKV)])
            return self._attn_qm_tail(v, Ld, loc, q, y, tbl, gp0, p4)
        if KVD and loc:
            if "wkv" in Ld and xk is xq and xv is xq:
                kv = self.lin(xq, Ld, "wkv")                                         # [1,1,1,2048] k | v
                if os.environ.get("INK_CONVPAIR", "1") == "1":   # S6o: k and v conv steps in one program
                    kb, vb = self.conv4.pair(kv, [(cv["k"].hist, Ld["kconv"], 0), (cv["v"].hist, Ld["vconv"], (NKV * W.HD) // 32)])
                else:
                    kb = self.conv4(kv, cv["k"].hist, Ld["kconv"], x_page0=0, out_dtype=BF16)
                    vb = self.conv4(kv, cv["v"].hist, Ld["vconv"], x_page0=(NKV * W.HD) // 32, out_dtype=BF16)
            else:
                kb = self.conv4(self.lin(xk, Ld, "wk"), cv["k"].hist, Ld["kconv"], out_dtype=BF16)
                vb = self.conv4(self.lin(xv, Ld, "wv"), cv["v"].hist, Ld["vconv"], out_dtype=BF16)
            self._kv_store(v, loc, kb, vb)
            return self._attn_qm_tail(v, Ld, loc, q, y, tbl, gp0, p4)
        if CONV4D and not loc and HNORM and CONV4:   # S7i: global k / v sconv with dynamic taps as one program each
            kvg2 = None
            if hasattr(self, "_pf") and self._pf.has(self._vl, "kvg2"):
                x2, rows = (xk, (0, 0)) if (xk is xq and xv is xq) else ((xk, (0, 1)) if xk is xv else (ttnn.concat([xk, xv], dim=2), (0, 1)))
                kvg2 = self._pf.mm(x2, self._vl, "kvg2", BF16, exact_n=False, memory_config=ttnn.L1_MEMORY_CONFIG)
            if kvg2 is not None:   # ink2 KVG2PF: [k | kw | v | vw] rows 0 / 1
                Ck, Cw = Ld["wk"].shape[-1] // 32, Ld["kwproj"].shape[-1] // 32
                kb = self.conv4.dyn(kvg2, cv["k"].hist, Ld["kstatic"], kvg2, x_page0=0, x_row=rows[0], d_page=Ck)
                vb = self.conv4.dyn(kvg2, cv["v"].hist, Ld["vstatic"], kvg2, x_page0=Ck + Cw, x_row=rows[1], d_page=2 * Ck + Cw)
            elif KVPAIR and "wkg_dsk" in Ld and hasattr(self, "_dskgk"):   # ink2: k | kw | v | vw from one dsk2 pair program
                from ink_dsk import dsk_pair
                Ng, Ck = Ld["wkg_dsk"].shape[-1], Ld["wk"].shape[-1]
                kvg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 2 * Ng]), ttnn.bfloat16, ttnn.TILE_LAYOUT, d.dev, ttnn.DRAM_MEMORY_CONFIG)
                dsk_pair(d.dev, [(self._dskgk, xk, Ld["wkg_dsk"], 0), (self._dskgv, xv, Ld["wvg_dsk"], Ng // 32)], kvg)
                kb = self.conv4.dyn(kvg, cv["k"].hist, Ld["kstatic"], kvg, x_page0=0, d_page0=Ck // 32)
                vb = self.conv4.dyn(kvg, cv["v"].hist, Ld["vstatic"], kvg, x_page0=Ng // 32, d_page0=(Ng + Ck) // 32)
            else:
                kb = self.conv4.dyn(self.lin(xk, Ld, "wk"), cv["k"].hist, Ld["kstatic"], d.mm(xk, Ld["kwproj"]))
                vb = self.conv4.dyn(self.lin(xv, Ld, "wv"), cv["v"].hist, Ld["vstatic"], d.mm(xv, Ld["vwproj"]))
            self._kv_store(v, loc, kb, vb)
            return self._attn_qm_tail(v, Ld, loc, q, y, tbl, gp0, p4)
        if loc and "wkv" in Ld and xk is xq and xv is xq:
            kv = d.mm(xq, Ld["wkv"])                                                 # [1,1,1,2048] k | v
            k = self.conv4(kv, cv["k"].hist, Ld["kconv"], x_page0=0)
            vv = self.conv4(kv, cv["v"].hist, Ld["vconv"], x_page0=(NKV * W.HD) // 32)
        else:
            k = self.lin(xk, Ld, "wk")
            vv = self.lin(xv, Ld, "wv")
            if loc:
                k = self.conv_step(cv["k"], k, Ld["kconv"])
                vv = self.conv_step(cv["v"], vv, Ld["vconv"])
            else:
                dk = d.mm(d.mm(xk, Ld["kwproj"]), self.EX, dtype=F32)
                dv = d.mm(d.mm(xv, Ld["vwproj"]), self.EX, dtype=F32)
                k = self.conv_step(cv["k"], k, None, (Ld["kstatic"], dk))
                vv = self.conv_step(cv["v"], vv, None, (Ld["vstatic"], dv))
        k, vv = self.hn([("l2", ttnn.reshape(d.bf(k), (1, 1, NKV, W.HD)), W.QK_CLIP, None, W.HD),
                         ("rms", ttnn.reshape(d.bf(vv), (1, 1, NKV, W.HD)), W.EPS, None, W.HD)])
        ttnn.experimental.paged_update_cache(self.K[v], ttnn.to_memory_config(k, self.kv_mc), update_idxs_tensor=self.pos_t[loc])
        ttnn.experimental.paged_update_cache(self.V[v], ttnn.to_memory_config(vv, self.kv_mc), update_idxs_tensor=self.pos_t[loc])
        return self._attn_qm_tail(v, Ld, loc, q, y, tbl, gp0, p4)

    def _kv_store(self, v, loc, kb, vb):
        """per-head k l2 clip / v rms of the flat bf16 rows and the cache write at pos (S7k: straight from the norm kernel)."""
        NKV = self.nkv
        jobs = [("l2", kb, W.QK_CLIP, None, W.HD, NKV, 0), ("rms", vb, W.EPS, None, W.HD, NKV, 0)]
        if KVW:
            self.hn(jobs, caches=[(self.K[v], self.pos_t[loc]), (self.V[v], self.pos_t[loc])])
            return
        k, vv = self.hn(jobs, out_mc=self.kv_mc)
        ttnn.experimental.paged_update_cache(self.K[v], k, update_idxs_tensor=self.pos_t[loc])
        ttnn.experimental.paged_update_cache(self.V[v], vv, update_idxs_tensor=self.pos_t[loc])

    def _attn_qm_tail(self, v, Ld, loc, q, y, tbl, gp0, p4):
        d = self.d
        NH = self.nh
        pk = ("s4" if p4 else "s", loc)
        if tbl is None:
            pk = None
        if pk is not None and pk not in self._perm:
            self._perm[pk] = (ttnn.typecast(ttnn.eq(self.idx_t[loc], self.iotaT), ttnn.bfloat4_b) if p4 else
                              ttnn.typecast(ttnn.multiply(ttnn.eq(self.idx_t[loc], self.iotaT), W.HD ** 0.5), BF16))
        bias = self._biasp if tbl is None else d.mm(d.bf(tbl), self._perm[pk], dtype=BF16)
        if not hasattr(self, "_sdpa_pc"):   # S7m: global visits (4096+ slots): k_chunk 64, 16 cores per head (sweep: 104.8 -> 79.8 us)
            g = d.dev.compute_with_storage_grid_size()
            self._sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=32, k_chunk_size=64,
                                                   exp_approx_mode=False, max_cores_per_head_batch=16)
        attd = self.attd if self.attd is not None and self.attd.fits(self.K[v]) else None   # ink2: long caches -> SDPA
        if MKPAIR and "wo" in MKSEL and attd is not None and attd.fits(self.K[v], 3) and "wo_dsk" in Ld and SGATE:
            from ink_hnorm import launch
            P = self._mkpools()
            if not getattr(self, "_mklog_wo", False):
                self._mklog_wo = True
                self.log("ink2 MKPAIR: wo pair active")
            if not hasattr(self, "_attd_mk"):
                self._attd_mk = AttD(d.dev, J=3, origin=(8, 0))
                self._attd_mk.prepare(self.nkv, self.nh // self.nkv)
            k1, c1, i1, s1, o = self._attd_mk.build(q, self.K[v], self.V[v], bias, W.HD ** -0.5, loc=bool(loc),
                                                    pos=self.pos_t[False] if ATTD_SKIP else None,
                                                    nrt=W.WIN // 32 if (loc and RING) else None, signal=(5, P["sgate"]))
            k2, c2, i2, s2, og = self.sg.build(o, y, gp0, None, cores=P["sgate"], wait=(5, self.nkv), signal=(7, self._dsk_wo.cores()))
            k3, c3, i3, s3, r = self._dsk_wo.build(og, Ld["wo_dsk"], wait_sem=(7, len(P["sgate"])))
            launch([(k1, c1, i1, s1), (k2, c2, i2, s2), (k3, c3, i3, s3)])
            self._xs = {}
            return d.bf(self.reduce_att(r))
        o_pre = getattr(self, "_o_pre", None)
        if o_pre is not None:   # S36: AttD already ran inside the chained local program
            self._o_pre = None
            o = o_pre
        elif attd is not None:
            # S8b: only the filled slot tiles (absolute pos; ring visits: 1024 slots = 32 tiles before the sink tile)
            o = self.attd(q, self.K[v], self.V[v], bias, W.HD ** -0.5, loc=bool(loc),
                          pos=self.pos_t[False] if ATTD_SKIP else None, nrt=W.WIN // 32 if (loc and RING) else None)
        else:
            o = ttnn.transformer.scaled_dot_product_attention_decode(q, self.K[v], self.V[v], is_causal=False, attn_mask=bias,
                                                                    scale=W.HD ** -0.5, compute_kernel_config=d.hifi,
                                                                    **({} if loc or os.environ.get("INK_SDPAG", "1") != "1"
                                                                       else {"program_config": self._sdpa_pc}))
        if WOSH and Ld.get("wo_pc") is not None and getattr(self, "n", 1) == 1:
            am = self._ds_act[(NH * W.HD, Ld["wo_nc"])]
            o = self.sg(o, y, g_page0=gp0, out_mc=am)
            self._xs = {}
            return ttnn.matmul(o, Ld["wo"], compute_kernel_config=d.hifi, dtype=BF16, program_config=Ld["wo_pc"],
                               memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
        if "wo" in DSATT and Ld.get("wo_pc") is not None:   # ink2: sgate writes the 8-core activation shard directly
            am = self._ds_act[(NH * W.HD, Ld["wo_nc"])]
            o = self.sg(o, y, g_page0=gp0, out_mc=am)
            self._xs = {}
            r = ttnn.matmul(o, Ld["wo"], compute_kernel_config=self.dscfg, dtype=self.red_dt, program_config=Ld["wo_pc"],
                            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
            if os.environ.get("INK_DSOUT", "dram") == "dram":
                r = ttnn.to_memory_config(r, DRAM)
            return d.bf(self.reduce_att(r))
        o = self.sg(o, y, g_page0=gp0)
        self._xs = {}
        if hasattr(self, "_pf") and self._pf.has(self._vl, "wo"):
            r = self._pf.mm(o, self._vl, "wo", self.red_dt)
            if r is not None:
                return d.bf(self.reduce_att(r))
        if MM1D and "wo_i" in Ld:
            return d.bf(self.reduce_att(d.mmw(o, Ld["wo_i"], dtype=self.red_dt)))
        return d.bf(self.reduce_att(self.lin(o, Ld, "wo", dtype=self.red_dt)))

    def ctl_norm3(self, jobs, mc=None, kv_rows=False):
        """[(ctl, x, m, w)] x 3 -> 3 normed rows; one program on 3 core groups with INK_CTL3.
        kv_rows (ink2 2-row k|v, per call): returns (xq, xkv, xkv), xkv = ONE bf16 [1,1,32,H] TILE tensor, row 0 = k, row 1 = v
        (rows 2..31 don't care), bitwise the same rows as the separate outputs."""
        if CTLF and CTL3 and all(not j[1].is_sharded() and not j[2].is_sharded() for j in jobs):
            self.controller(*jobs[0][:3], _init_only=True)
            o = self._ctlf.multi([(c, self.d.f32(x), self.d.f32(m), w) for c, x, m, w in jobs], out_mc=mc or DRAM,
                                 kv_rows=kv_rows)
            return [o[0], o[1], o[1]] if kv_rows else o
        outs = [self.ctl_norm(c, x, m, w, mc) for c, x, m, w in jobs]
        if kv_rows:   # fallback: concat (rows 0 / 1 of a padded [1,1,2,H] tile)
            kv = ttnn.concat([outs[1], outs[2]], dim=2)
            return [outs[0], kv, kv]
        return outs

    def ctl_norm(self, ctl, x, m, w, mc=None):
        """wnorm(controller(ctl, x, m), w): one fused program with INK_CTLF (ink2-small S2)."""
        if CTLF and not x.is_sharded() and not m.is_sharded():
            self.controller(ctl, x, m, _init_only=True)
            return self._ctlf(ctl, self.d.f32(x), self.d.f32(m), norm_w=w, out_mc=mc or DRAM)
        return self.wnorm(self.controller(ctl, x, m), w, mc)

    def controller(self, ctl, x, m, _init_only=False):
        """fp32 merge: (1 - tanh(F h)) x + tanh(G h) m, h = down([rms x, rms m]) (bf16 down)."""
        d = self.d
        if _init_only:
            if not hasattr(self, "_ctlf"):
                from ink_ctl import CtlFused
                self._ctlf = CtlFused(d.dev, W.H, W.EPS, nc=int(os.environ.get("INK_CTLF_NC", "8")))
            return None
        down, Fw, Gw = ctl[:3]
        x, m = d.f32(x), d.f32(m)
        if CTLF and not x.is_sharded() and not m.is_sharded():
            if not hasattr(self, "_ctlf"):
                from ink_ctl import CtlFused
                self._ctlf = CtlFused(d.dev, W.H, W.EPS, nc=int(os.environ.get("INK_CTLF_NC", "8")))
            return self._ctlf(ctl, x, m)
        if HCAT and ADDN and ADDNU and NF32 and not x.is_sharded() and not m.is_sharded():
            self._addn_init()
            hcat = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 2 * W.H]), BF16, TILE, d.dev, DRAM)
            self._addn.norm(x, self._ones_w, W.EPS, out=hcat, out_page0=0)
            self._addn.norm(m, self._ones_w, W.EPS, out=hcat, out_page0=W.H // 32)
        else:
            hcat = d.bf(ttnn.concat([self.rms_c(x), self.rms_c(m)], dim=-1))
        h = d.f32(d.mm(hcat, down, dtype=BF16))
        if CMERGE and ALG and len(ctl) > 3:
            return self.cm(ttnn.matmul(h, ctl[3], compute_kernel_config=d.hifi, dtype=F32), x, m)
        fg = ttnn.tanh(d.mm(h, Fw, dtype=F32))
        mg = ttnn.tanh(d.mm(h, Gw, dtype=F32))
        if ALG:
            return ttnn.addcmul(ttnn.addcmul(x, fg, x, value=-1.0), mg, m)
        return ttnn.add(ttnn.multiply(ttnn.rsub(fg, 1.0), x), ttnn.multiply(mg, m))

    def moe_dev(self, l, x):
        """M1c: router, top-8, weights and experts all on the card (no host sync)."""
        d = self.d
        Ld = self.L[l]
        if ROUTE8 and RTXF and Ld["router"].dtype == BF16 and os.environ.get("INK_ROUTER_FID2") != "1":
            if not hasattr(self, "_rtx"):
                from ink_rtx import Route8X
                self._rtx = Route8X(d.dev, E=W.E, K=W.K, scale=W.RSCALE * (W.GCAP * W.UCAP if ALG else 1.0))
            pre = getattr(self, "_pre_rtx", None)
            if pre is not None and pre[0] == id(x):   # INK_FUSE_CRR: the router ran inside the conv4r / ARes4 program
                self._pre_rtx = None
                ids16, w = pre[1]
                if not getattr(self, "_crr_log2", False):
                    self._crr_log2 = True
                    print("ink2 FUSE_CRR consumed", flush=True)
            else:
                ids16, w = self._rtx(x, Ld["router"], Ld["rbias_d"])
            return self._experts(l, x, ids16, w)
        if ROUTE8:
            lg = (ttnn.matmul(x, Ld["router"], compute_kernel_config=d.hifi2, dtype=F32) if os.environ.get("INK_ROUTER_FID2") == "1"
                  else d.mm(x, Ld["router"], dtype=F32))
            ids16, w = self.r8(lg, Ld["rbias_d"])
            return self._experts(l, x, ids16, w)
        s = ttnn.sigmoid(d.mm(x, Ld["router"], dtype=F32))                          # [1,1,1,128] fp32
        _, ids = ttnn.topk(ttnn.add(s, Ld["rbias_d"]), W.K, dim=-1, largest=True, sorted=True)
        oh = ttnn.eq(ttnn.transpose(ttnn.typecast(ids, F32), -2, -1), self.AR)       # [1,1,8,128]
        w = ttnn.sum(ttnn.multiply(oh, s), dim=-1, keepdim=True)                     # [1,1,8,1] = s[ids]
        w = ttnn.multiply(w, ttnn.multiply(ttnn.reciprocal(ttnn.add(ttnn.sum(w, dim=-2, keepdim=True), 1e-20)),
                                           W.RSCALE * (W.GCAP * W.UCAP if ALG else 1.0)))
        ids16 = ttnn.to_layout(ttnn.typecast(ids, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        return self._experts(l, x, ids16, w)

    def _experts(self, l, x, ids16, w):
        d = self.d
        gu, dn = self.EXP[l]
        emm = self.emm4 if isinstance(gu, BsW) else getattr(self, "_emm8n", None) or self.emm
        if emm is self.emm4 and x.memory_config().buffer_type != ttnn.BufferType.L1:
            x = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)  # ExpertMM4 reads A rows from every core: L1, not one DRAM bank
        if emm is self.emm4 and ACTF and MOEF and CSWI and ALG:
            y = None
            ta = getattr(self, "_tail_args", None)
            if (MOE3 and ta is not None and getattr(self, "_want_tail", False) and COMB8 and self.red_dt == BF16
                    and getattr(self, "n", 1) == 1):
                return ("H", emm.fused(x, gu, dn, ids16, W.K, tail=(w,) + ta))     # experts + tail: new hidden row
            if (EP_TAILP and getattr(self, "n", 1) > 1 and FUSE_XC_ON(self) and hasattr(self, "_xc_pending")
                    and self.red_dt == BF16):   # ink2 BS_TAILP: experts + own-slot combine in one program per card
                return self._xc_pending(emm.fused(x, gu, dn, ids16, W.K, tail=("partial", w)))
            o = emm.fused(x, gu, dn, ids16, W.K)                                    # [1,8,1,H]
        elif emm is self.emm4 and ACTF and CSWI and ALG:
            y = emm(x, gu, ids16, W.K, True, act=True)                              # [1,8,1,I] = capped SwiGLU
        elif (EMM8X and CSWI and ALG and (getattr(self, "n", 1) == 1 or (getattr(self, "ep_slots", False) and EP_EMM8X))
              and emm is getattr(self, "_emm8n", None) and id(gu) in emm.map and id(dn) in emm.map):
            if not hasattr(self, "_emm8x"):
                from ink_emm8x import ExpertMM8X, ExpertMM8XEP
                self._emm8x = (ExpertMM8X if (getattr(self, "n", 1) == 1 and not os.environ.get("INK_EMU_N")) else ExpertMM8XEP)(d.dev, gcap=W.GCAP, ucap=W.UCAP)
            y = None   # gate_up + act + down in one program (bitwise = emm8n + cswip + emm8n)
            o = self._emm8x(x, emm.map[id(gu)][1], emm.map[id(dn)][1], ids16, W.K, gu.shape[-2], gu.shape[-1], dn.shape[-2], dn.shape[-1])
        else:
            y = emm(x, gu, ids16, W.K, True)                                        # [1,8,1,2I]
        if CSWI and ALG:
            if y is None:
                pass                         # experts done in one program above
            elif emm is self.emm4 and ACTF:   # ink2-small: capped SwiGLU fused into the gate_up ExpertMM4 (y never leaves the cores)
                o = emm(y, dn, ids16, W.K, False)
            elif emm is self.emm4:
                a4 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, W.K, 1, self.il]), BF16, TILE, d.dev, ttnn.L1_MEMORY_CONFIG)
                o = emm(self.csw(y, out=a4), dn, ids16, W.K, False)
            else:
                o = emm(self.csw(y), dn, ids16, W.K, False)
            if COMB8:
                if self.red_dt == BF16 and getattr(self, "n", 1) == 1:
                    if getattr(self, "_want_tail", False):
                        return (o, w)                                   # the caller runs the fused tail
                    return self.cmb(o, w, BF16)
                if FUSE_XC_ON(self) and hasattr(self, "_xc_pending"):
                    return self._xc_pending(d.bf(self.cmb(o, w, self.red_dt)))   # INK_FUSE_XC: exchange inside the conv launch
                return d.bf(self.reduce(self.cmb(o, w, self.red_dt)))
            o = ttnn.sum(ttnn.multiply(d.f32(o), ttnn.reshape(w, (1, W.K, 1, 1))), dim=1, keepdim=True)
            return d.bf(self.reduce(o))
        g = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, W.K, 1, self.il)))
        u = d.f32(ttnn.slice(y, (0, 0, 0, self.il), (1, W.K, 1, 2 * self.il)))
        if ALG:   # 4 tanh(g/4) sigmoid(g) 25 tanh(u/25) with the 4 x 25 moved into w
            a = ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(g, 1 / W.GCAP)), ttnn.sigmoid(g)),
                              ttnn.tanh(ttnn.multiply(u, 1 / W.UCAP)))
        else:
            a = ttnn.multiply(ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(g, 1 / W.GCAP)), W.GCAP), ttnn.sigmoid(g)),
                              ttnn.multiply(ttnn.tanh(ttnn.multiply(u, 1 / W.UCAP)), W.UCAP))
        o = emm(d.bf(a), dn, ids16, W.K, False)                                     # [1,8,1,H] bf16
        o = ttnn.sum(ttnn.multiply(d.f32(o), ttnn.reshape(w, (1, W.K, 1, 1))), dim=1, keepdim=True)
        return d.bf(self.reduce(o))

    def moe(self, l, x):
        """x bf16 [1,1,1,H] (normed). Router on card (fp32 out), top-8 on host (M1), experts on card."""
        if DEVROUTE:
            return self.moe_dev(l, x)
        d = self.d
        Ld = self.L[l]
        logits = ttnn.to_torch(d.mm(x, Ld["router"], dtype=F32)).float().reshape(-1)[:W.E]
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + Ld["rbias"], W.K, sorted=False).indices
        wts = scores[idx]
        wts = wts / (wts.sum() + 1e-20) * W.RSCALE
        self.last_route = (idx.tolist(), wts.tolist())
        gu, dn = self.EXP[l]
        acc = None
        for e, w in zip(idx.tolist(), wts.tolist()):
            y = d.mm(x, gu[e])                                                     # [1,1,1,2I] bf16
            g = d.f32(ttnn.slice(y, (0, 0, 0, 0), (1, 1, 1, W.I)))
            u = d.f32(ttnn.slice(y, (0, 0, 0, W.I), (1, 1, 1, 2 * W.I)))
            a = ttnn.multiply(ttnn.multiply(ttnn.multiply(ttnn.tanh(ttnn.multiply(g, 1 / W.GCAP)), W.GCAP), ttnn.sigmoid(g)),
                              ttnn.multiply(ttnn.tanh(ttnn.multiply(u, 1 / W.UCAP)), W.UCAP))
            o = d.mm(d.bf(a), dn[e])                                               # bf16
            o = ttnn.multiply(d.f32(o), float(w))
            acc = o if acc is None else ttnn.add(acc, o)
        return d.bf(acc)

    # ------------------------------------------------------------------ one token
    def _inputs(self, token):
        emb = self.emb_sl[int(token)].reshape(1, 1, 1, W.H)
        if CIN:
            ttnn.copy_host_to_device_tensor(self.hostin(emb, BF16, ttnn.ROW_MAJOR_LAYOUT), self.raw_emb)
        else:
            ttnn.copy_host_to_device_tensor(self.hostin(emb, BF16), self.emb_t)
        self._pos_inputs()

    def _pos_inputs(self):
        """per-step position inputs (CIN: compact row-major idx rows, tilized in the trace)."""
        if TAUDEV:
            tau = 1.0 + W.LS_ALPHA * math.log(max((self.pos + 1) / W.LS_FLOOR, 1.0))
            ttnn.copy_host_to_device_tensor(self.hostin(torch.full((1, 1, 1, 1), tau), F32), self.tau_t)
        for loc in (True, False):
            pp = self.pos % W.WIN if (loc and RING) else self.pos
            ttnn.copy_host_to_device_tensor(self.hostin(torch.tensor([pp], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), self.pos_t[loc])
        # ink2 S149: with the bias builder on every layer nothing in the decode reads idx_t (the gather / perm tables are
        # for the non-BiasB paths); its per-step upload was O(INK_L) (PERMMM: an fp32 tile row, ~20 MB per token at 160k)
        skip_idx = IDXSKIP and BIASB and all("PT" in Ld_ for Ld_ in self.L)
        for loc in (True, False):
            if not loc and skip_idx and self._gidx_on():   # ink2: nothing in the decode reads the global index rows
                continue
            if skip_idx:
                self._idx_build(loc)   # only _last_idx (idxr_t below)
            elif CIN:
                ttnn.copy_host_to_device_tensor(self._idx_raw(loc), self.raw_idx[loc])
            else:
                ttnn.copy_host_to_device_tensor(self._idx(loc), self.idx_t[loc])
            if BIASB:
                ttnn.copy_host_to_device_tensor(self.hostin(self._last_idx.int().reshape(1, -1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
                                                self.idxr_t[loc])

    def step(self, token, record=None):
        """decode one token at self.pos; returns logits (torch fp32 [VOCAB]). record: list to append visit outputs."""
        self._inputs(token)
        if self.trace is not None and record is None:
            if hasattr(self, "_pf"):
                self._pf.queue_host()
            ttnn.execute_trace(self.d.dev, self.trace, cq_id=0, blocking=False)
            if PIPE:
                tok = self.greedy.read(self.pos, self.pos + 1)[0]
                self.pos += 1
                lg = torch.full((W.VOCAB,), -1e4)
                lg[tok] = 0.0
                return lg
            if DEVARGMAX:
                self.pos += 1
                return self.read_argmax()
            logits = self.host(self.trace_out).float().reshape(-1)[:W.VOCAB]
        else:
            logits = self.host(self._forward(record)).float().reshape(-1)[:W.VOCAB]
        logits = torch.tanh(logits / W.SOFTCAP) * W.SOFTCAP
        self.pos += 1
        return logits

    def step_dev(self, token=None):
        """INK_PIPE: enqueue one traced step without reading anything back. token = feed this token (prompt), None =
        the greedy pick of the previous step (already in raw_emb on the card). Tokens: self.greedy.read(p0, p1)."""
        if token is not None:
            emb = self.emb_sl[int(token)].reshape(1, 1, 1, W.H)
            ttnn.copy_host_to_device_tensor(self.hostin(emb, BF16, ttnn.ROW_MAJOR_LAYOUT), self.raw_emb)
        self._pos_inputs()
        if hasattr(self, "_pf"):
            self._pf.queue_host()
        ttnn.execute_trace(self.d.dev, self.trace, cq_id=0, blocking=False)
        self.pos += 1

    def capture(self):
        """M1c: warm up every program once (eager step at pos 0), capture the step as a trace, reset the state."""
        # S10e: two warm-up steps: the first creates the lazily allocated persistent tensors (L1-sharded constants, padded
        # queries, ...); the second runs with the same allocation pattern as the captured step, so programs whose cache key
        # carries buffer addresses are already cached (otherwise "Cannot load new binaries during trace capture")
        if hasattr(self, "_pf") and not self._pf.started:   # ink2: record the prefetch order from one eager step
            self._pf.rec_on = True
            self._inputs(0)
            self._forward(None)
            self._pf.rec_on = False
            self._pf.finalize()
            self.log(f"ink2 PF: {len(self._pf.order)} prefetched matmuls per step, GCB {self._pf.gcb_kb} KB on 72 cores")
        for _ in range(2 if os.environ.get("INK_WARM2", "1") == "1" else 1):
            self._inputs(0)
            w = self._forward(None)
            if PIPE:
                assert CIN, "INK_PIPE needs INK_CIN=1"
                if not hasattr(self, "greedy"):
                    from ink_greedy import DevGreedy
                    self.greedy = DevGreedy(self)
                self.greedy(w)
            elif DEVARGMAX:
                self.dev_argmax(w)
            ttnn.synchronize_device(self.d.dev)
        self.trace = ttnn.begin_trace_capture(self.d.dev, cq_id=0)
        self._capturing = True
        self.trace_out = self._forward(None)
        self._capturing = False
        if PIPE:
            self.trace_am = self.greedy(self.trace_out)
        elif DEVARGMAX:
            self.trace_am = self.dev_argmax(self.trace_out)
        ttnn.end_trace_capture(self.d.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.d.dev)
        self.reset()
        self._cap_entries = self.d.dev.num_program_cache_entries()

    def recapture(self):
        """M3: capture the decode trace again WITHOUT touching the state (programs are cached: no warm-up step, no reset).
        Needed after eager work that created new program-cache entries: their cached device buffers were allocated after
        the old capture and can sit in memory the old trace writes its intermediates into on every replay."""
        if self.trace is not None:
            ttnn.release_trace(self.d.dev, self.trace)
        self.trace_out = self.trace_am = None
        self.trace = ttnn.begin_trace_capture(self.d.dev, cq_id=0)
        try:
            self._capturing = True
            self.trace_out = self._forward(None)
            self._capturing = False
            if DEVARGMAX:
                self.trace_am = self.dev_argmax(self.trace_out)
        finally:   # an exception inside an open capture hangs the device teardown: always close it
            ttnn.end_trace_capture(self.d.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.d.dev)
        self._cap_entries = self.d.dev.num_program_cache_entries()

    def _forward(self, record=None):
        d = self.d
        self._rc, self._sc, self._keep = {}, {}, []                                 # per-step rms / source caches
        self._perm = {}                                                             # per-step one-hot slot maps
        self._xs = {}                                                               # per-step L1 activation shards
        if hasattr(self, "_pf"):
            self._pf.queue(getattr(self, "_capturing", False))
            if self._pf.has(-1, "lead"):
                if not hasattr(self, "_pf_lead_x"):
                    self._pf_lead_x = ttnn.from_torch(torch.zeros(1, 1, 1, 32), dtype=BF16, layout=TILE, device=self.d.dev)
                self._pf.mm(self._pf_lead_x, -1, "lead", BF16)
        if CIN:   # tilize the compact inputs inside the trace
            self.emb_t = ttnn.to_layout(self.raw_emb, TILE)
            if not (IDXSKIP and BIASB and all("PT" in Ld_ for Ld_ in self.L)):   # ink2: unread with BiasB everywhere (an O(INK_L) tilize per step, L1 grows with INK_L)
                self.idx_t = {loc: ttnn.to_layout(self.raw_idx[loc], TILE) for loc in (True, False)}
        h = self.wnorm(self.emb_t, self.embed_norm)                                 # embed_norm -> bf16
        blocks = []                                                                 # block states (TextModel level)
        pre_h = pre_blocks = None
        prev_blocks = prev_h = None
        msgs = None
        self._ta_ok = FUSE_TA and record is None and getattr(self, "n", 1) == 1 and self.ar4 is not None and self.ar3 is None
        for v, (l, p) in enumerate(self.vis):
            Ld = self.L[l]
            self._vl = l
            if p > 0 and not FUSE_TA2:
                self._flush_tail()   # the message reads / co-scheduled reads take h (not fused)
            if l == W.LOOP0:
                if p == 0:
                    pre_h, pre_blocks = h, list(blocks)
                else:
                    prev_blocks = blocks[len(pre_blocks) + 1:]
                    prev_h = h
                    h, blocks = pre_h, list(pre_blocks)
            a_pre = None
            if p > 0 and MSGB:
                if l == W.LOOP0:
                    allm = self.attn_res(self.msg_q_all, prev_blocks + [prev_h])    # [1,1,48,H]: 12 layers x (q,k,v,mlp)
                    allr = d.rms(allm)
                j = 4 * (l - W.LOOP0)
                mlist = [ttnn.slice(allm, (0, 0, j + i, 0), (1, 1, j + i + 1, W.H)) for i in range(4)]
                for i, mt in enumerate(mlist):                                       # their rms, already computed
                    self._rc[id(mt)] = ttnn.slice(allr, (0, 0, j + i, 0), (1, 1, j + i + 1, W.H))
                    self._keep.append(mt)
            elif p > 0:
                src = prev_blocks + [prev_h]
                pre = self._cosched_reads(l, src, blocks, h)                        # S7q: message + q-side read in one program
                if pre is not None:
                    mlist, a_pre = pre
                else:
                    mlist = self.attn_res(self.msg_q[l - W.LOOP0], src, split=True)    # q, k, v, mlp rows [1,1,1,H]
            else:
                mlist = None
            h = self.layer(v, l, h, blocks, mlist, a_pre)
            if l % W.NBLK == 0:
                blocks.append(self._block_in)                                       # state entering a boundary layer
            if record is not None:
                record.append(self.host(h).float().reshape(W.H))
        fin = self.attn_res(self.out_q, blocks + [h], norm=self.final_norm)
        self._flush_tail()
        self._ta_ok = False
        if record is not None:
            record.append(self.host(fin).float().reshape(W.H))
        if hasattr(self, "_lmh"):
            if PIPE and os.environ.get("INK_LMH_AMAX", "1") == "1":   # greedy argmax fused into the head (DevGreedy skips amax)
                self._lmh_page = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                                d.dev, DRAM)
                return self._lmh(d.bf(fin), amax=self._lmh_page, valid=W.VOCAB)
            return self._lmh(d.bf(fin))
        return d.mmw(fin, self.head, dtype=F32)

    def _qbf(self, q):
        qb = self._qb.get(id(q))
        if qb is None:
            qb = self.d.bf(ttnn.multiply(q, W.H ** -0.5))
            self._qb[id(q)] = qb
        return qb

    def _cosched_reads(self, l, src, blocks, h):
        """S7q: the message read (previous pass) and the q-side read of this visit are independent: build both 8-core
        ares2 programs and launch them as one (rows 0 and 2). Returns (mlist, a) or None."""
        Ld = self.L[l]
        if not COSCHED2 or self.ar2 is None or self.ar2b is None or not ARBF or Ld["aq"] is None:
            return None
        qa, qm = Ld["aq"], self.msg_q[l - W.LOOP0]
        sa, sm = blocks + [h], src
        if not (1 <= len(sa) <= 8 and 1 <= len(sm) <= 8 and qa.shape[-2] <= 4 and qm.shape[-2] <= 4):
            return None
        from ink_hnorm import launch
        if self.ar4b is not None and all(s.dtype in (BF16, F32) and not s.is_sharded() and s.shape[-2] == 1 for s in sa + sm):
            # S9c: both reads as ARes4 (raw sources, rms inside) on rows 0 / 2, one program
            pt = getattr(self, "_ptail", None)
            ws = None
            if pt is not None:   # INK_FUSE_TA2: the pending tail's output is the last source of one of the two reads
                o_ = pt[1]
                if sm[-1] is o_ and len(sm) >= 2 and all(s is not o_ for s in sm[:-1] + sa):
                    ws = "m"
                elif sa[-1] is o_ and len(sa) >= 2 and all(s is not o_ for s in sa[:-1] + sm):
                    ws = "a"
                else:
                    self._flush_tail()
            parts = []
            if ws is not None:
                self._ptail = None
                tgt = self.ar4 if ws == "m" else self.ar4b
                k_, c_, i_, _ = self._tail.build(*pt[0], cores=self._ta_pool(), signal=(3, tgt.cores), out=pt[1])
                parts.append((k_, c_, i_, []))
                self._ta_n = getattr(self, "_ta_n", 0) + 1
            wm = dict(wait=(3, self._tail.ncores)) if ws == "m" else {}
            wa = dict(wait=(3, self._tail.ncores)) if ws == "a" else {}
            km, cm, iom, smm, mlist = self.ar4.build(self._qbf(qm), sm, split=True, **wm)
            ka, ca, ioa, sma, a = self.ar4b.build(self._qbf(qa), sa, split=not Ld["local"], **wa)
            launch(parts + [(km, cm, iom, smm), (ka, ca, ioa, sma)])
            return mlist, a
        self._flush_tail()
        ra = [self.rms_c(s) for s in sa]
        rm = [self.rms_c(s) for s in sm]
        if not all(r.dtype == BF16 and not r.is_sharded() for r in ra + rm):
            return None
        km, cm, iom, smm, mlist = self.ar2.build(self._qbf(qm), rm, split=True)
        ka, ca, ioa, sma, a = self.ar2b.build(self._qbf(qa), ra, split=not Ld["local"])
        launch([(km, cm, iom, smm), (ka, ca, ioa, sma)])
        return mlist, a

    def layer(self, v, l, h, blocks, mlist, a_pre=None):
        d = self.d
        Ld = self.L[l]
        cv = self.conv[v]
        boundary = l % W.NBLK == 0
        self._block_in = h
        if getattr(self, "_ptail", None) is not None and (Ld["aq"] is None or a_pre is not None):
            self._flush_tail()
        if Ld["local"]:
            if mlist is None and Ld["aq"] is not None and self.ar3 is not None:   # S7l: read + norm in one program
                xq = xk = xv = self.attn_res(Ld["aq"], blocks + [h], norm=Ld["norm_in"])
            elif mlist is None and Ld["aq"] is not None and self.ar4 is not None:   # S9b: read + norm in one program
                xq = xk = xv = self.attn_res(Ld["aq"], blocks + [h], norm=Ld["norm_in"])
            elif mlist is None:
                a = h if Ld["aq"] is None else self.attn_res(Ld["aq"], blocks + [h])
                xq = xk = xv = self.wnorm(a, Ld["norm_in"])
            else:
                a = a_pre if a_pre is not None else (h if Ld["aq"] is None else self.attn_res(Ld["aq"], blocks + [h]))
                xq, xk, xv = self.ctl_norm3([(Ld["ctl_q"], a, mlist[0], Ld["norm_in"]), (Ld["ctl_k"], a, mlist[1], Ld["norm_in"]),
                                             (Ld["ctl_v"], a, mlist[2], Ld["norm_in"])], **self._kv2_kw(l, Ld))
        else:
            fused3 = mlist is None and Ld["aq"] is not None and a_pre is None and self.ar4 is not None   # S9b
            if fused3:
                aq = ak = av = None
            elif Ld["aq"] is None:
                aq = ak = av = h
            else:
                aq, ak, av = a_pre if a_pre is not None else self.attn_res(Ld["aq"], blocks + [h], split=True)
            if mlist is not None:
                xq, xk, xv = self.ctl_norm3([(Ld["ctl_q"], aq, mlist[0], Ld["norm_q"]), (Ld["ctl_k"], ak, mlist[1], Ld["norm_k"]),
                                             (Ld["ctl_v"], av, mlist[2], Ld["norm_v"])], **self._kv2_kw(l, Ld))
            elif fused3:   # S9b: read + the three norms in one program
                xq, xk, xv = self.attn_res(Ld["aq"], blocks + [h], split=True, norm=[Ld["norm_q"], Ld["norm_k"], Ld["norm_v"]])
            else:
                xq, xk, xv = self.wnorm(aq, Ld["norm_q"]), self.wnorm(ak, Ld["norm_k"]), self.wnorm(av, Ld["norm_v"])
        ao = self.attention(v, Ld, xq, xk, xv, cv)                                  # bf16
        resf = RESF and CONV4 and CONV3 and not CONV2 and h.dtype == BF16 and not h.is_sharded()
        lblocks = blocks + [h] if boundary else blocks
        if resf:   # hs = f32(bf16(conv(ao))) (+ f32(h)) in one program
            fc = None
            if os.environ.get("INK_C4R_FREE", "0") == "1" and self._free_pools():   # ink2: off the prefetch receivers
                FPc = self._free_pools()
                fc = FPc["kvnc"] + FPc["qnorm"] + FPc["biasb"]
            hs = None if (FUSE_CRA and not fc) else self.conv4.res(ao, cv["attn"].hist, Ld["attnconv"], res=None if boundary else h, rnd=True, out_dtype=F32, **({"cores": fc} if fc else {}))
        else:
            ao = d.bf(self.conv_step(cv["attn"], ao, Ld["attnconv"]))
            hs = d.f32(ao)
            if not boundary:
                hs = ttnn.add(d.f32(h), hs)
        bs4 = BSFP4 and isinstance(self.EXP[l][0], BsW)  # bsfp4: MoE input row in L1 (ExpertMM4 reads it from every core)
        mmc = ttnn.L1_MEMORY_CONFIG if bs4 else None
        fz = None
        if resf and FUSE_CRA and hs is None:
            crr = (FUSE_CRR and mlist is None and DEVROUTE and ROUTE8 and RTXF and Ld.get("router") is not None
                   and Ld["router"].dtype == BF16 and os.environ.get("INK_ROUTER_FID2") != "1")
            fz = self._fuse_cra(ao, cv["attn"].hist, Ld["attnconv"], None if boundary else h, Ld["mq"], lblocks,
                                Ld["norm_mlp"] if mlist is None else None, mmc if mlist is None else None,
                                rtx=(Ld["router"], Ld["rbias_d"]) if crr else None)
            if fz is not None:
                hs, a_m = fz
                xm = a_m if mlist is None else self.ctl_norm(Ld["ctl_mlp"], a_m, mlist[3], Ld["norm_mlp"], mmc)
            else:
                hs = self.conv4.res(ao, cv["attn"].hist, Ld["attnconv"], res=None if boundary else h, rnd=True, out_dtype=F32)
        resid = hs
        if fz is None:
            if mlist is None:
                xm = self.attn_res(Ld["mq"], lblocks + [hs], norm=Ld["norm_mlp"], out_mc=mmc)
            else:
                xm = self.ctl_norm(Ld["ctl_mlp"], self.attn_res(Ld["mq"], lblocks + [hs]), mlist[3], Ld["norm_mlp"], mmc)
        self._want_tail = TAILF and CONV3 and CONV4
        self._tail_args = (cv["mlp"].hist, Ld["mlpconv"], d.f32(resid)) if self._want_tail else None
        mo = self.moe(l, xm)
        self._want_tail, self._tail_args = False, None
        if isinstance(mo, tuple) and isinstance(mo[0], str):
            return mo[1]
        if isinstance(mo, tuple):
            if not hasattr(self, "_tail"):
                from ink_tail import MoETail
                self._tail = MoETail(d.dev)
            if getattr(self, "_ta_ok", False):   # INK_FUSE_TA: launched with the next ARes4 read of h
                out_ = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, W.H]), BF16, TILE, d.dev, DRAM)
                self._ptail = ((mo[0], mo[1], cv["mlp"].hist, Ld["mlpconv"], d.f32(resid)), out_)
                return out_
            return self._tail(mo[0], mo[1], cv["mlp"].hist, Ld["mlpconv"], d.f32(resid))
        if resf:   # bf16(resid + f32(bf16(conv(mo)))) in one program
            return self.conv4.res(mo, cv["mlp"].hist, Ld["mlpconv"], res=resid, rnd=True, out_dtype=BF16)
        mo = d.bf(self.conv_step(cv["mlp"], mo, Ld["mlpconv"]))
        return d.bf(ttnn.add(resid, d.f32(mo)))


def _kv_pair(self, Ld, xk, xv):
    """ink2 KVPAIR: k | v rows [1,1,1,2C] from one dsk2 pair program (k pages 0.., v pages C/32..), or None."""
    if not (KVPAIR and "wk_dsk" in Ld and hasattr(self, "_dskk")):
        return None
    from ink_dsk import dsk_pair
    N = Ld["wk_dsk"].shape[-1]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 2 * N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.d.dev, ttnn.DRAM_MEMORY_CONFIG)
    return dsk_pair(self.d.dev, [(self._dskk, xk, Ld["wk_dsk"], 0), (self._dskv, xv, Ld["wv_dsk"], N // 32)], out)


InklingTT._kv_pair = _kv_pair


def _kv_rows(self, Ld, xk, xv):
    """ink2 KV2PF: k | v of a loop visit from ONE prefetched M=2 matmul ([wk | wv] padded to 72 tiles, L1 output):
    row 0 = xk @ [wk | wv] (k = pages 0..), row 1 = xv @ [wk | wv] (v = pages C/32.. of row 1); kvnc reads them with
    xrow 0 / 1. The 2-row input comes from ctl_norm3 (bsfp4, kv_rows) or, until then, a concat of xk / xv."""
    if not (hasattr(self, "_pf") and self._pf.has(self._vl, "kv2")):
        return None
    x2 = xk if xk is xv else ttnn.concat([xk, xv], dim=2)   # ctl_norm3(kv_rows=True) returns the 2-row tile as xk = xv
    return self._pf.mm(x2, self._vl, "kv2", BF16, exact_n=False, memory_config=ttnn.L1_MEMORY_CONFIG)


InklingTT._kv_rows = _kv_rows


def _kv2_kw(self, l, Ld):
    """ink2 KV2PF: ctl_norm3(kv_rows=True, L1) on local visits whose k | v takes the prefetched M=2 matmul: xk = xv = the
    2-row tile (bsfp4 a6d2313). Not during the prefetch-order recording step (the stream is not started yet)."""
    if hasattr(self, "_pf") and self._pf.started and self._pf.has(l, "kv2" if Ld["local"] else "kvg2"):
        return {"mc": ttnn.L1_MEMORY_CONFIG, "kv_rows": True}
    return {}


InklingTT._kv2_kw = _kv2_kw


def _att_local(self):
    """ink2: the attention weights are whole on every card: 1 card, or EP with replicated attention (INK_EP_ATT=rep);
    then the 1-card attention stack (dsk2 / KVPAIR, the prefetcher) applies unchanged per card."""
    return getattr(self, "n", 1) == 1 or getattr(self, "att_rep", False)


InklingTT._att_local = _att_local


def _free_pools(self):
    """ink2 INK_CS_FREE: core pools outside the prefetch receivers (0..7 x 0..8): kvnc = row 9 cols 0-7 + col 8 rows 0-7,
    q norm = col 9 rows 0-7, biasb = col 10 rows 0-9 + cols 8-9 rows 8-9."""
    C = ttnn.CoreCoord
    g = self.d.dev.compute_with_storage_grid_size()
    if g.x < 11 or g.y < 10:
        return None
    return {"kvnc": [C(x, 9) for x in range(8)] + [C(8, y) for y in range(8)],
            "qnorm": [C(9, y) for y in range(8)],
            "biasb": [C(10, y) for y in range(10)] + ([] if os.environ.get("INK_CS_BB10", "0") == "1" else [C(8, 8), C(9, 8), C(8, 9), C(9, 9)])}   # S34: BB10 = one rectangle


InklingTT._free_pools = _free_pools
