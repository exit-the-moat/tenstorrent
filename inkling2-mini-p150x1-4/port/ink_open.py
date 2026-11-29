"""ink2: device-open kwargs shared by every entry point. A smaller user L1 gives the per-core kernel-config ring room for
two large programs, so the next program's binaries load while the previous one runs (1 card pipelined 17.42 -> 17.22 ms;
rta/rta_bench.py). INK_WORKER_L1_KB (1 card, default 1350 with the prefetcher GCB 160 KB: 14.75 ms vs 15.04 at 1440 + 256 (bigger config ring); needs the two warm-up steps in capture(), INK_WARM=2) / INK_WORKER_L1_KB_MESH (mesh, default 0 until the 4-card
window has picked a value); 0 = the tt-metal default."""
import os


def dev_kw(mesh=False):
    kb = int(os.environ.get("INK_WORKER_L1_KB_MESH" if mesh else "INK_WORKER_L1_KB", "0" if mesh else "1250"))   # 1 card: 1250 with GCB 256 (23 Nov)
    return {"worker_l1_size": kb * 1024} if kb else {}


def pf_trace_mb():
    """bsfp4 (lead, 25 Nov): the prefill trace region (MB) from the context length: 1200 up to INK_L 16k (every global
    bucket traced, chunk 512 needs ~1.2 GB), 400 beyond (past INK_PFT_GBMAX buckets the later chunks run eager; the DRAM
    goes to the long-context buffers: 1-card traced 128k OOMs with 1200). INK_TRACE_MB overrides."""
    if os.environ.get("INK_TRACE_MB"):
        return int(os.environ["INK_TRACE_MB"])
    return 1200 if int(os.environ.get("INK_L", "16384")) <= 16384 else 400
