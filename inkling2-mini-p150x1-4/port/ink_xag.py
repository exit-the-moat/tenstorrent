"""ink2: N-card (1 x N line) all-gather (xagn_dm.cpp; was the 2-card xag2) of a decode row as one program with an in-kernel fabric exchange (kernels/xag_dm.cpp).
x [1,1,1,H] bf16 TILE on each card -> out [1,2,1,H] bf16 TILE (slot c = card c's row; only row 0 of each tile written).
Replaces ttnn.all_gather (8.8 us) in the agcf TP reduce (INK_XAG=1). Persistent state: a global semaphore that counts
arrivals, a 2-slot receive buffer (slot = epoch parity) and an on-card epoch counter, so the trace can replay it."""
import os
import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


class AGX:
    def __init__(self, mesh, H=2304, M=1):
        self.mesh = mesh
        self.N = N = mesh.get_num_devices()
        self.HT = H // 32
        self.M = M   # ink2: rows per exchange (speculation verify); slot per tile = 2 x roundup(32 M, 64) bytes
        self.SLOT = 2048 if M > 16 else 2 * ((32 * M + 63) // 64 * 64)   # above 16 rows: the whole tile (faces 2 / 3 too)
        self.PB = 3072 if M > 1 else self.HT * 128 // 3
        self.NP = self.HT * self.SLOT // self.PB
        assert self.HT * self.SLOT % self.PB == 0
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.rb = ttnn.from_torch(torch.zeros(1, 1, 2 * N * self.NP, self.PB // 4, dtype=torch.int32), dtype=ttnn.uint32,
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self.ep = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                  device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self.core = self.cores()[0]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        self.sem = ttnn.create_global_semaphore(mesh, self.crs, 0)   # lives on core (0, 0) = core 0 of the program
        self.sem_addr = ttnn.get_global_semaphore_address(self.sem)
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(N)]
        self.fids = [mesh.get_fabric_node_id(c) for c in self.coords]

    def __call__(self, x, extra=None, signal=None, out=None, noscat=False):
        """extra = (kernels, cbs, ios, sems): a co-scheduled part (same on every card, disjoint cores) merged into every
        card's program; signal = (semaphore id, [CoreCoord]): every AGX core bumps those cores after its writes."""
        H = self.HT * 32
        NC = int(os.environ.get("INK_XAG_CORES", "12"))
        assert self.HT % NC == 0
        gx = self.mesh.compute_with_storage_grid_size().x
        cores = self.cores()
        from ink_crs import rect_crs
        crs = rect_crs(cores)
        nocs = [self.mesh.worker_core_from_logical_core(c) for c in cores]
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.N, self.M, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                 ttnn.DRAM_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        cbd = lambda i, size: ttnn.CBDescriptor(total_size=size, core_ranges=crs,  # noqa: E731
                                                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)])
        sig = [0, 0]
        if signal is not None:
            sn = [self.mesh.worker_core_from_logical_core(c_) for c_ in signal[1]]
            sig = [signal[0], len(sn)] + [v for n_ in sn for v in (n_.x, n_.y)]
        mpd = ttnn.MeshProgramDescriptor()
        eio = []
        for c in range(self.N):
            ek, ec, eio_c, es = (extra(c) if callable(extra) else extra) if extra is not None else ([], [], [], [])
            for t in eio_c:
                if all(t is not u for u in eio):
                    eio.append(t)
            rt = ttnn.RuntimeArgs()
            flat = [v for n in nocs for v in (n.x, n.y)]
            for i, core in enumerate(cores):
                rt[core.x][core.y] = [x.buffer_address(), out.buffer_address(), self.rb.buffer_address(), self.ep.buffer_address(),
                                      self.sem_addr, c, i, nocs[0].x, nocs[0].y] + flat + (sig if (i == 0 or not noscat) else [0, 0])
            k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/xagn_dm.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                      core_ranges=crs, compile_time_args=[self.HT, self.NP, self.PB, NC, self.N] + acc(x, out, self.rb, self.ep),
                                      runtime_args=rt, config=ttnn.WriterConfigDescriptor(), defines=([("XAG_NOSCAT", "1")] if noscat else []) + ([("XAG_M", str(self.M))] if self.M > 1 else []))
            prog = ttnn.ProgramDescriptor(kernels=[k] + list(ek), semaphores=[ttnn.SemaphoreDescriptor(id=j, core_ranges=crs, initial_value=0) for j in range(2)] + list(es),
                                          cbs=[cbd(0, self.HT * self.SLOT), cbd(1, 256), cbd(2, 64)] + list(ec))
            ref = prog.kernels[0].runtime_args[cores[0].x][cores[0].y]
            for nb in (c + 1, c - 1):            # forward (higher coordinate), then backward connection
                if 0 <= nb < self.N:
                    ref.append(1)
                    ref.extend(ttnn.setup_fabric_connection(self.fids[c], self.fids[nb], 0, prog, cores[0]))
                else:
                    ref.append(0)
            mpd[ttnn.MeshCoordinateRange(self.coords[c], self.coords[c])] = prog
        ios = [x, out, self.rb, self.ep]
        for t in eio:
            if all(t is not u for u in ios):
                ios.append(t)
        ttnn.generic_op(ios, mpd)
        return out

    def cores(self):
        NC = int(os.environ.get("INK_XAG_CORES", "12"))
        gx = self.mesh.compute_with_storage_grid_size().x
        y0 = int(os.environ.get("INK_XAG_Y0", "0"))   # ink2: first row (8 for FUSE_XC3: off ARes4's row 0)
        return [ttnn.CoreCoord(i % gx, y0 + i // gx) for i in range(NC)]
