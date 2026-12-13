# flash2: chained GDN verify (FLASH_GDN_CHAIN=1): the R rows of a verify pass in ONE program, kernels/gdnq4c_*.cpp
# (copied from tt-kernels gdn_decode/qwen38/kernels, the Episode 2 DFlash2 chained verify, + GDNQ_SIGMOID_GATE). v4
# schedule: CS = 4 cores per value head (96 cores), the key-head owner forwards the q / k conv rows L1 -> L1, gates first.
# Per slot t: x / z / gate row t of the [1, R, W] in-projection, conv history rows t .. t+2 of the window
# X = [conv state (3 rows); qkv of the rows] (XCONV), state from `base` (t = 0) or bufs[t-1]; the writer stores the state
# after slot t into bufs[t]. Here bufs = [rollback snapshots r = 0 .. R-2, the live recurrent state], base = the live
# state. Program built like ep2 fused_decode._FusedGDNBase._program (chainall, multi None, defaults of every DF_* env).
import os

import torch
import ttnn

import mmcfg
from fl_gdnq import CBS, BF16_TILE, FP32_TILE, KDIR

ENABLED = os.environ.get("FLASH_GDN_CHAIN", "1") == "1"
CS = int(os.environ.get("FLASH_GDN_CS", "4"))


def wpk3_from(q):
    """v3+ packed taps (rows R(t, s) = 16 (t // 8) + 2 (t % 8) + s) from the v1 taps of GDNQ q (built once per layer)."""
    Nv = q.Nv
    out = []
    for w in [ttnn.to_torch(d).float().reshape(Nv * 4 * 32, 32) for d in ttnn.get_device_tensors(q.wpk)]:
        w3 = torch.zeros(Nv * 4 * 32, 32)
        for hv in range(Nv):
            for j in range(4):
                base = (hv * 4 + j) * 32
                for t in range(12):
                    for sq in range(2):
                        w3[base + 16 * (t // 8) + 2 * (t % 8) + sq] = w[base + t]
        out.append(w3)
    full = torch.cat([p.unsqueeze(0) for p in out], dim=0).to(torch.bfloat16)
    return ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=q.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensorToMesh(q.mesh, dim=0))


class GDNChain:
    """Chained verify program for one layer, from its GDNQ q (taps, selectors, gates, norm weight)."""

    def __init__(self, q):
        self.q = q
        self.mesh, self.Nk, self.Nv = q.mesh, q.Nk, q.Nv
        self.wpk3 = wpk3_from(q)
        self.grid = q.grid
        self._pc = {}

    def _program(self, qkvzab, out, X, base, bufs):
        q, Nv, Nk = self.q, self.Nv, self.Nk
        ZT0, ACOL, BCOL, _, _ = q.layout
        CMODE = 1                                          # XCONV: the reader's CMODE-1 path, conv rows from the window X
        STF32 = int(base.dtype == ttnn.float32)
        T = len(bufs)
        n = Nv * CS
        assert n <= self.grid.x * self.grid.y, (n, self.grid)
        cores = [ttnn.CoreCoord(i % self.grid.x, i // self.grid.x) for i in range(n)]
        noc = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, True)
        ins = [qkvzab, X, X, X, X, self.wpk3, q.sel, base, q.dtbf, q.anegf, q.onw]
        rct = [0, Nk, Nv, ZT0, ACOL, BCOL, CMODE, STF32, CS]
        for t in ins:
            rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wct = [Nv, STF32, CS, 1, ACOL, BCOL]
        for t in (base, out, qkvzab, q.dtbf, q.anegf):
            wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rf = Nv // Nk
        for i, c in enumerate(cores):
            hv, ci = (i // CS) % Nv, i % CS
            ow = noc[(hv - hv % rf) * CS]
            peers = []
            for cj in range(CS):
                if cj != ci:
                    pc = noc[hv * CS + cj]
                    peers += [pc.x, pc.y]
            r_ = [hv, 0, 1, ci] + [t.buffer_address() for t in ins] + [ow.x, ow.y]
            if hv % rf == 0 and ci == 0:                   # the key-head owner forwards the q / k conv rows to these cores
                for hj in range(hv, hv + rf):
                    for cj in range(CS):
                        if (hj, cj) != (hv, ci):
                            fc = noc[hj * CS + cj]
                            r_ += [fc.x, fc.y]
            rrt[c.x][c.y] = r_ + [b.buffer_address() for b in bufs[:-1]]
            wrt[c.x][c.y] = ([hv, 0, 1, ci, 1, base.buffer_address(), out.buffer_address(),
                              qkvzab.buffer_address(), q.dtbf.buffer_address(), q.anegf.buffer_address()] + peers
                             + [b.buffer_address() for b in bufs])
            crt[c.x][c.y] = [1, ci * (4 // CS)]

        def kd(src, ct, rt, cfg):
            k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs, compile_time_args=ct, runtime_args=rt, config=cfg)
            k.defines = list(k.defines) + [("GDNQ_CHAIN", str(T)), ("GDNQ_XCONV", "1")]
            if "compute" in src and q.sigmoid_gate:
                k.defines = list(k.defines) + [("GDNQ_SIGMOID_GATE", "1")]
            return k

        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        state_cbs = (8, 13, 17)
        utd = [ttnn.UnpackToDestMode.Default] * 64
        cbmap = dict(CBS)
        cbmap[28] = (8, 1, 0); cbmap[32] = (1, 0, 0); cbmap[33] = (1, 0, 0)      # v2: o double-buffered, handshakes
        cbmap[11] = (24, 0, 0)                                                     # v3: selectors of both sequences
        cbmap[30] = (2, 1, 1); cbmap[31] = (2, 1, 1)                               # v4: decay / beta (gates first)
        cbs = []
        for i, (nt, f32, u) in cbmap.items():
            if i in state_cbs:
                f32 = STF32
                u = u and STF32
            if u:
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ps = FP32_TILE if f32 else BF16_TILE
            fmt = ttnn.float32 if f32 else ttnn.bfloat16
            cbs.append(ttnn.CBDescriptor(total_size=ps * nt, core_ranges=crs,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=ps)]))
        cc.unpack_to_dest_mode = utd
        kernels = [kd("gdnq4c_reader.cpp", rct, rrt, ttnn.ReaderConfigDescriptor()),
                   kd("gdnq4c_writer.cpp", wct, wrt, ttnn.WriterConfigDescriptor()),
                   kd("gdnq4c_compute.cpp", q.ct + [CS], crt, cc)]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
                ttnn.SemaphoreDescriptor(id=3, core_ranges=crs, initial_value=0)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), ins + list(bufs) + [out]

    def __call__(self, qkvzab, X, base, bufs):
        """qkvzab [1, T, W] bf16 TILE, X [1, 3+T, qkv] bf16 TILE, base = state before slot 0, bufs = T state outputs
        -> gated [1, T, Nv*128] (L1)."""
        T = len(bufs)
        assert qkvzab.dtype == ttnn.bfloat16 and qkvzab.layout == ttnn.TILE_LAYOUT and qkvzab.shape[-2] == T
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, self.Nv * 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                             ttnn.L1_MEMORY_CONFIG)
        key = tuple(t.buffer_address() for t in [qkvzab, out, X, base] + list(bufs))
        hit = self._pc.get(T)
        if hit is None or hit[0] != key:
            prog, io_ = self._program(qkvzab, out, X, base, bufs)
            # keep only the persistent tensors in the cache: holding the per-call L1 tensors (row, window, out) kept
            # them allocated and their L1 clashed with the prefill programs' circular buffers (s152)
            io_[0] = None; io_[1:5] = [None] * 4; io_[-1] = None
            hit = (key, prog, io_)
            self._pc[T] = hit
        io = list(hit[2])
        io[0], io[1:5], io[7] = qkvzab, [X] * 4, base
        io[-1 - T:-1] = list(bufs)
        io[-1] = out
        return ttnn.generic_op(io, hit[1])


def gdn_rows_chain(g, q, ch, x, snaps, Xp):
    """Chained verify of x [1, R, H] (consecutive rows of one session): -> [1, R, H]. Live recurrent state = state after
    row R-1 (written by the program), snaps[r][0] = state after row r < R-1, Xp = persistent window [1, 3+R, qkv]
    (the restore reads the conv state after row keep-1 from rows keep .. keep+2), live conv state = rows R .. R+2."""
    w = g.weights
    mc = ttnn.L1_MEMORY_CONFIG
    ckc = g.compute_kernel_config_decode
    R = x.shape[1]
    if getattr(q, "ipds", None) is not None:                    # one DRAM-sharded matmul (fl_inproj, FLASH_INPROJ_DS)
        row = q.ipds(x)                                                                    # [1, R, npad]
        qkv2 = ttnn.slice(row, [0, 0, 0], [1, R, q.ipds.nq], memory_config=mc)
    else:
        qkv2 = mmcfg._Proxy.linear(x, w.qkv_proj_weight, memory_config=mc, compute_kernel_config=ckc)
        z2 = mmcfg._Proxy.linear(x, w.g_proj_weight, memory_config=mc, compute_kernel_config=ckc)
        ab2 = mmcfg._Proxy.linear(x, q.ab64, memory_config=mc, compute_kernel_config=ckc)
        row = ttnn.concat([qkv2, z2, ab2], dim=-1, memory_config=mc)                       # [1, R, W]
    conv = g.fused_conv_state                                                              # [1, 3, qkv]
    X = ttnn.concat([conv, qkv2], dim=1, memory_config=mc)                                 # [1, 3+R, qkv]
    rec = g.recurrent_state
    o = ch(row, X, rec, [s[0] for s in snaps] + [rec])
    ttnn.copy(X, Xp)
    ttnn.copy(ttnn.slice(X, [0, R, 0], [1, R + 3, X.shape[-1]], memory_config=mc), conv)
    return mmcfg._Proxy.linear(o, w.o_proj_weight, memory_config=mc, compute_kernel_config=ckc)
