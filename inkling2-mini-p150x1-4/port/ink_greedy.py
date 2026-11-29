"""ink2: greedy decoding fed back on the card (INK_PIPE=1, needs INK_CIN=1).

After the LM head (vocab-sharded over the N cards) the trace runs
  1. amax: multi-core argmax over the card's logits row (kernels/amax_reader.cpp; padded vocab columns skipped),
     one 64-byte page [key, global column] per card (per-card VALID / COL0 via ttnn.MeshProgramDescriptor);
  2. all_gather of those pages (N > 1);
  3. pickemb: picks the winner, copies its embedding row (table on the card, ROW_MAJOR bf16 [V, H]) into the
     row-major input row the next step tilizes (InklingTT.raw_emb), and writes [token, key, pos] into the token
     history (ROW_MAJOR uint32 [1,1,T,16]) at row pos.
So a greedy step needs no host data but its position inputs, and the host can enqueue step t+1 before reading t.
Replaces dev_argmax (ttnn.max + to_layout + argmax of the logits row: 0.72 ms at TP=2) and the host's argmax read."""
import os
import torch
import ttnn

import ink_w as W

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))
T_HIST = int(os.environ.get("INK_HIST", "16384"))


class DevGreedy:
    def __init__(self, m, ncores=None):
        self.m = m
        mesh = m.d.dev
        self.mesh = mesh
        self.n = mesh.get_num_devices()
        self.width = m.head.shape[-1]                       # logits columns per card
        g = mesh.compute_with_storage_grid_size()
        nt = self.width // 32
        nc = ncores or min(int(os.environ.get("INK_AMAX_CORES", "100")), g.x * g.y, nt)
        self.per, self.extra = divmod(nt, nc)
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
        rows = -(-nc // g.x)
        if nc % g.x == 0:
            self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, rows - 1))])
        else:
            rr = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, rows - 2))] if rows > 1 else []
            rr.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows - 1), ttnn.CoreCoord(nc - 1 - (rows - 1) * g.x, rows - 1)))
            self.crs = ttnn.CoreRangeSet(rr)
        cn = mesh.worker_core_from_logical_core(self.cores[0])
        self.cnoc = (cn.x, cn.y)
        self.core0 = ttnn.CoreCoord(0, 0)
        rep = getattr(m.d, "rep", None)
        emb = W.f().get_tensor("model.llm.embed.weight").to(torch.bfloat16)          # [V, H]
        self.V = emb.shape[0]
        self.table = ttnn.from_torch(emb.reshape(1, 1, self.V, W.H), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        del emb
        self.hist = ttnn.from_torch(torch.zeros(1, 1, T_HIST, 16, dtype=torch.int32), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=rep)

    def _ranges(self):
        return [ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, c), ttnn.MeshCoordinate(0, c)) for c in range(self.n)]

    def amax(self, lg):
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        nc = len(self.cores)
        cb = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=self.crs,  # noqa: E731
                                               format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)])
        mx = self.per + (1 if self.extra else 0)
        mpd = ttnn.MeshProgramDescriptor()
        for c, r in enumerate(self._ranges()):
            valid = max(0, min(self.width, W.VOCAB - c * self.width))
            rt = ttnn.RuntimeArgs()
            t0 = 0
            for i, core in enumerate(self.cores):
                k = self.per + (1 if i < self.extra else 0)
                rt[core.x][core.y] = [lg.buffer_address(), out.buffer_address(), t0, k, i, self.cnoc[0], self.cnoc[1]]
                t0 += k
            kern = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/amax_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=self.crs, compile_time_args=[nc, valid, c * self.width] + acc(lg, out),
                                         runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
            mpd[r] = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)],
                                            cbs=[cb(0, max(1, mx) * 128), cb(1, 16 * nc)])
        ttnn.generic_op([lg, out], mpd)
        return out

    def pick(self, g, emb_rm, pos):
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core0, self.core0)])
        rt = ttnn.RuntimeArgs()
        rt[0][0] = [g.buffer_address(), self.table.buffer_address(), emb_rm.buffer_address(), pos.buffer_address(), self.hist.buffer_address()]
        rowb = W.H * 2
        kern = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/pickemb_reader.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                     core_ranges=crs, compile_time_args=[self.n, rowb, T_HIST] + acc(g, self.table, emb_rm, pos, self.hist),
                                     runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        cb = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=crs,  # noqa: E731
                                               format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)])
        ttnn.generic_op([g, self.table, emb_rm, pos, self.hist],
                        ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[cb(0, 64 * self.n), cb(1, rowb), cb(2, 128)]))

    def __call__(self, lg):
        a = getattr(self.m, "_lmh_page", None)   # the LM head already wrote the [key, col] page (ink_lmh, 1 card)
        self.m._lmh_page = None
        if a is None:
            a = self.amax(lg)
        g = ttnn.all_gather(a, 3, topology=ttnn.Topology.Linear) if self.n > 1 else a
        self.pick(g, self.m.raw_emb, self.m.pos_t[False])
        return a

    def read(self, p0, p1):
        """tokens of positions p0..p1-1 (the token predicted after each position), from card 0's history."""
        h = ttnn.to_torch(ttnn.get_device_tensors(self.hist)[0]).reshape(T_HIST, 16)
        return h[p0:p1, 0].tolist()
