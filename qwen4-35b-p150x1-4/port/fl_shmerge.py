# fl_shmerge.py - D4 (9 Dec 2026): Q4_SHMERGE (default OFF) - the shared-expert chain-30 runs
# CONCURRENTLY with the captured routed ExpertMM4 (region A) inside ONE ProgramDescriptor.
# Port of the b23 spike (runs/d4/shmm_probe23.py + KDIR k20 -> kernels_shmerge/, kernels verbatim):
#   - chain-30: gu mm (20 cores x8-9, kt=64) -> A silu-mul + B sigmoid (10 eltwise cores x10) ->
#     down mm (20 cores, kt=16) -> C o*s; semaphores 0-3, thresholds 20/10/20/1; the k20 per-tile
#     A-phase reader loop (the b22 V_guA deadlock fix). Never replicate the full-grid pattern: one
#     stream_dm kernel on all 110 cores collapses to ~14 GB/s (vs 259-307 on 50-60 cores).
#   - A: the production fused ExpertMM4 (80 cores x0-7, sems 0-14), captured by patching emm._run
#     during BsPool's COMBFUSE call; its own dispatch is SKIPPED and re-issued MERGED with the chain
#     PD (ttnn.merge_program_descriptors; manual concatenation as fallback), so weight-stream work
#     and glue/attention work overlap inside one dispatch.
#   - measured (b23, card 0, quiet host): real-kernel tax r = 1.213 (synthetic band 1.059-1.252,
#     break-even 1.304, dead at 1.5), saving 9.3 us/layer, projection 55.24 tok/s (+2.2%) from 54.04.
# Weight format (b24a, 9 Dec): mmcfg.mm(x, w_bf8) == mmcfg.mm(x, typecast(w_bf8, bf16)) BIT-IDENTICAL
#   on both production shapes and on the full chain -> the chain reads BF16 weights dequantized ONCE
#   at init (ttnn.typecast of the production bf8 shards, +6.4 MB/layer DRAM); the b23-validated bf16
#   kernels stay unchanged. Transitivity: chain == bf16 mm refs [b23 gate] and bf16 mm == bf8 mm
#   [b24a] => chain-on-typecast == production bf8 chain; the model-level gate (b24b: identical token
#   lists, Q4_SHMERGE=0 vs 1) is the arbiter - any diff = a bug in this port, not in the concept.
# Lifecycle (b24b fix): the FIRST eager single-row decode step runs the merged dispatch EAGERLY -
# tt-metal refuses to load new binaries during trace capture (mesh_workload.cpp load_binaries) and the
# program cache is keyed by the FULL merged PD hash (compute_program_descriptor_hash), so the eager
# step must commit the workload before _capture re-runs the same op (the pattern production's fused()
# relies on: eager step 1, then capture hits the op cache). Recorded into the decode trace like every
# other op; the chain sems re-initialize per dispatch - b23's determinism re-runs. Prefill (rows>1),
# long_ctx plans and SHMERGE=0 keep the production serial chain (flash_tp_dec._sm_for). Buffers are
# per layer and built at INIT (no device allocation inside trace capture beyond production fused()).
# Never a Q4_* default flip: a win ships as an opt-in proposal (trio/ATRW precedent).
import os

import torch
import ttnn

H, HS, YW = 2048, 512, 1056                 # Qwen4-35B-A3B: hidden, intermediate, f columns (512+512+32)
NT_G, NT_D, NT_A = YW // 32, H // 32, HS // 32   # 33, 64, 16 tile counts
N_MM, N_E, J_B = 20, 10, 0                  # mm cores x8-9, eltwise cores x10, the B (sigmoid) core
SEM_IDS = (0, 1, 2, 3)                      # per-core semaphore slots; A keeps 0-14 on x0-7 (ids are per-core)
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_shmerge")


def acc(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def split(ntiles, i, ncores):
    return (i * ntiles) // ncores, ((i + 1) * ntiles) // ncores


def mm_xy(i):
    return 8 + i % 2, i // 2                # x8-9, y0-9 -> 20 cores


def elw_xy(j):
    return 10, j                            # x10, y0-9 -> 10 cores


def ccf_mm():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def ccf_elw():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False)


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def cbd(i, n, cset, page=2048, fmt=ttnn.bfloat16):
    return ttnn.CBDescriptor(total_size=page * n, core_ranges=cset,
                             format_descriptors=[
                                 ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])


def kd(src, cta, rr, cfg, cset):
    return ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}",
                                 source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                 core_ranges=cset, compile_time_args=cta,
                                 runtime_args=rr, config=cfg)


class ShmergeLayer:
    """One layer's chain-30 program + persistent buffers. Built at TPDecoder init (static weights and
    buffers only - the per-step dispatch takes the live emm/gu/dn/ids from BsPool.__call__)."""

    def __init__(self, mc, shared, L):
        self.mc, self.L = mc, L
        mesh = mc.mesh
        # bf16 weights, dequantized ONCE (b24a): the chain kernels read these pages, never the bf8 shard.
        self.f = ttnn.typecast(shared.f, ttnn.bfloat16)
        self.d = ttnn.typecast(shared.d, ttnn.bfloat16)
        for nm in ("f", "d"):
            t = getattr(self, nm)
            if t.memory_config().buffer_type != ttnn.BufferType.DRAM:
                setattr(self, nm, ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG))
        sf, sd = tuple(self.f.shape), tuple(self.d.shape)   # ttnn.Shape: iterable, NOT sliceable (pybind)
        assert sf[-2:] == (H, YW) and sd[-2:] == (HS, H), \
            f"L{L}: shared weight shapes drifted: f {sf} d {sd}"
        z = lambda n: mc.rep(torch.zeros(1, 1, 1, n).to(torch.bfloat16))
        self.ybuf = z(YW)                   # gu output (y)
        self.abuf = z(HS)                   # A output (silu(g)*u)
        self.sbuf = z(32)                   # B output (sigmoid of the padded gate column)
        self.obuf = z(H)                    # down output (o)
        self.outbuf = z(H)                  # C output (o*s) = the chain result = what comb() consumes as sh
        # NOC coords of the 30 chain cores (mm first, then elw) - the writer's post targets. The mesh
        # device answers worker_core_from_logical_core (the production fused() does the same, ink_bsfp4.py).
        nocs = []
        for i in range(N_MM):
            x, y = mm_xy(i)
            n = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            nocs += [n.x, n.y]
        for j in range(N_E):
            x, y = elw_xy(j)
            n = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            nocs += [n.x, n.y]
        assert len(nocs) == 60 and len(set(tuple(nocs[2 * j:2 * j + 2]) for j in range(30))) == 30
        self.nocs = nocs
        self._said = False

    def build_chain(self, xs):
        """The chain-30 PD for this layer - verbatim port of shmm_probe23.build_chain('full') with the
        real tensors. xs = the DRAM tensor the chain reads (the MoE input, or its DRAM copy)."""
        rr_r, rr_mm, rr_elw, rr_w = (ttnn.RuntimeArgs() for _ in range(4))
        addrs7 = [xs.buffer_address(), self.f.buffer_address(), self.ybuf.buffer_address(),
                  self.abuf.buffer_address(), self.d.buffer_address(), self.obuf.buffer_address(),
                  self.sbuf.buffer_address()]
        addrs5 = [self.ybuf.buffer_address(), self.abuf.buffer_address(), self.sbuf.buffer_address(),
                  self.obuf.buffer_address(), self.outbuf.buffer_address()]
        for i in range(N_MM):                       # matmul cores x8-9
            x, y = mm_xy(i)
            sgu, egu = split(NT_G, i, N_MM)
            sd, ed = split(NT_D, i, N_MM)
            rr_r[x][y] = [sgu, egu, 0, 0, 0, sd, ed, 0, 0] + addrs7
            rr_mm[x][y] = [egu - sgu, ed - sd]
            rr_w[x][y] = [egu - sgu, sgu, 0, 0, 0, ed - sd, sd, 0, 0] + self.nocs + addrs5
        for j in range(N_E):                        # eltwise cores x10
            x, y = elw_xy(j)
            s_a, e_a = split(NT_A, j, N_E)
            na, atile = e_a - s_a, s_a
            nb = 1 if j == J_B else 0
            s_c, e_c = split(NT_D, j, N_E)
            nc, fc = e_c - s_c, s_c
            rr_r[x][y] = [0, 0, na, atile, nb, 0, 0, nc, fc] + addrs7
            rr_elw[x][y] = [na, nb, nc]
            rr_w[x][y] = [0, 0, na, atile, nb, 0, 0, nc, fc] + self.nocs + addrs5
        cset_mm = crs(8, 0, 9, 9)
        cset_elw = crs(10, 0, 10, 9)
        cset_all = crs(8, 0, 10, 9)
        pd = ttnn.ProgramDescriptor(
            kernels=[
                kd("shmm_chain_reader.cpp",
                   [0, 1, 4, 5, 8, 10, 11] + acc(xs) + acc(self.f) + acc(self.ybuf) + acc(self.abuf)
                   + acc(self.d) + acc(self.obuf) + acc(self.sbuf),
                   rr_r, ttnn.ReaderConfigDescriptor(), cset_all),
                kd("shmm_split_mm_compute.cpp", [2], rr_mm, ccf_mm(), cset_mm),
                kd("shmm_split_elw_compute.cpp", [2], rr_elw, ccf_elw(), cset_elw),
                kd("shmm_split_writer.cpp", [2, 7, 9, 12] + acc(self.ybuf) + acc(self.abuf)
                   + acc(self.sbuf) + acc(self.obuf) + acc(self.outbuf),
                   rr_w, ttnn.WriterConfigDescriptor(), cset_all)],
            semaphores=[ttnn.SemaphoreDescriptor(id=s, core_ranges=cset_all, initial_value=0)
                        for s in SEM_IDS],
            cbs=[cbd(0, 4, cset_all), cbd(1, 4, cset_all), cbd(2, 2, cset_all),
                 cbd(4, 2, cset_all), cbd(5, 2, cset_all), cbd(6, 2, cset_all),
                 cbd(7, 2, cset_all), cbd(8, 1, cset_all), cbd(9, 1, cset_all),
                 cbd(10, 4, cset_all), cbd(11, 1, cset_all), cbd(12, 2, cset_all)])
        io = [xs, self.f, self.ybuf, self.abuf, self.d, self.obuf, self.sbuf, self.outbuf]
        return pd, io

    def dispatch(self, emm, x, gu, dn, ids, nslot):
        """ONE merged dispatch: the captured A program (its own dispatch is SKIPPED here) + the chain-30,
        concurrent on disjoint cores (A x0-7, chain x8-10). Returns d, the routed-output tensor fused()
        allocated - the merged dispatch writes it. The first eager single-row step runs this eagerly (it
        commits the workload: tt-metal cannot load binaries during capture); _capture then records it
        (flash_tp_dec._sm_for decides)."""
        xs = x
        if x.memory_config().buffer_type == ttnn.BufferType.L1:
            # The chain reader is a NOC TensorAccessor: it cannot read L1. One DRAM copy per dispatch
            # (recorded into the trace like every other op; ~2-4 us of the 9.3 us/layer saving). The
            # fused() call below still gets the ORIGINAL x - its a_l1 path matches production exactly.
            xs = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        if not self._said:
            self._said = True
            print(f"[SHMERGE L{self.L}] xm {tuple(x.shape)} {x.dtype} {x.layout} buf={x.memory_config().buffer_type}"
                  f" -> chain reads {'a DRAM copy' if xs is not x else 'xm directly'}"
                  f" | f_tc {tuple(self.f.shape)} {self.f.dtype} buf={self.f.memory_config().buffer_type}"
                  f" | outbuf buf={self.outbuf.memory_config().buffer_type}", flush=True)
        cap = {}
        orig = emm._run
        def skip(io, pd):
            cap["io"] = list(io)
            cap["pd"] = pd            # capture only: A is re-issued by the MERGED program below
        emm._run = skip
        try:
            d = emm.fused(x, gu, dn, ids, nslot)
        finally:
            emm._run = orig
        pdC, ioC = self.build_chain(xs)
        pdA, ioA = cap["pd"], cap["io"]
        try:
            pdM = ttnn.merge_program_descriptors([pdA, pdC])
            nsem = len(pdM.semaphores)
            if nsem != len(pdA.semaphores) + len(SEM_IDS):
                raise RuntimeError(f"merged declares {nsem} sems, expected "
                                   f"{len(pdA.semaphores) + len(SEM_IDS)}")
            how = "merge_program_descriptors"
        except Exception as e:
            if self.L == 0:
                print(f"[SHMERGE] merge failed: {e!r} -> manual PD assembly", flush=True)
            pdM = ttnn.ProgramDescriptor(
                kernels=list(pdA.kernels) + list(pdC.kernels),
                semaphores=list(pdA.semaphores) + list(pdC.semaphores),
                cbs=list(pdA.cbs) + list(pdC.cbs))
            nsem = len(pdM.semaphores)
            how = "manual"
        if self.L == 0:
            print(f"[SHMERGE L0] merged {how}: kernels {len(pdM.kernels)} sems {nsem} cbs {len(pdM.cbs)}"
                  f" io {len(ioA) + len(ioC)} (A io {len(ioA)})", flush=True)
        ttnn.generic_op(ioA + ioC, pdM)
        return d