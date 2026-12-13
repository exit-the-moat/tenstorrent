# SPDX-License-Identifier: Apache-2.0
# fl_ccl4.py: Custom 1-program 4-card 2-link direct-EDM bidirectional multicast AllGather (Q4_TP4_FAST_CCL=1, default OFF).
import os
import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_SRC = os.path.join(_KDIR, "ring_ag4_dm.cpp")
_ROW0_SRC = os.path.join(_KDIR, "ring_ag4_row0_dm.cpp")
_SMALL_SRC = os.path.join(_KDIR, "ring_ag4_small_dm.cpp")


class RingAG4:
    """Fast 1-program 4-card 2-link direct-EDM bidirectional mcast AllGather for [1, 1, M<=32, W] -> [1, 4, M<=32, W].

    Uses 4 worker cores ((0,0)..(3,0)):
      - Cores 0,1: Fwd links 0,1 (mcast start=1, range=3-r to r+1..3)
      - Cores 2,3: Bwd links 0,1 (mcast start=1, range=r   to 0..r-1)
      - 2 persistent zero-initialized L1 ping-pong output slots + 2 global semaphores (zero pre-barrier)
      - Partial-tile transfer (1024 B/tile = Face 0 + Face 1) when M <= 16, full 2048 B/tile when M > 16.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.cores = [ttnn.CoreCoord(i, 0) for i in range(4)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[-1])])
        self.fids = [mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, r)) for r in range(4)]
        self.defines = ttnn.get_fabric_kernel_defines("Linear")
        grid = mesh.compute_with_storage_grid_size()
        self._all_cores_crs = all_cores = ttnn.num_cores_to_corerangeset(grid.x * grid.y, grid, row_wise=True)
        self.gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self.gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self.gsems]
        self.sem_nocs = [mesh.worker_core_from_logical_core(c) for c in self.cores]
        self._slots = {}  # (M, W, dtype_id) -> [out0, out1]
        self._seq = 0
        self._row0_stages = None
        self._fuse_slots = {}
        self._fuse_seq = 0
        self._fuse_cores = [ttnn.CoreCoord(9, i) for i in range(4)]
        self._fuse_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._fuse_cores[0], self._fuse_cores[-1])])
        self._fuse_sem_nocs = [mesh.worker_core_from_logical_core(c) for c in self._fuse_cores]
        self._fuse_gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self._fuse_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._fuse_gsems]
        self._fuse_row0_stages = None
        self._small_seq = 0
        self._small_gsems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(2)]
        self._small_gsem_addrs = [ttnn.get_global_semaphore_address(g) for g in self._small_gsems]
        self._small_cores = [ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0)]
        self._small_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._small_cores[0], self._small_cores[1])])
        self._small_cbs = [
            ttnn.CBDescriptor(
                total_size=2048, core_ranges=self._small_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2048)],
            ),
            ttnn.CBDescriptor(
                total_size=2 * 128, core_ranges=self._small_crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
            ),
        ]
        self._cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 4096,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)],
            ),
            ttnn.CBDescriptor(
                total_size=3 * 128,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
            ),
            ttnn.CBDescriptor(
                total_size=4 * 2048,
                core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)],
            ),
        ]
        self._fuse_cbs = [
            ttnn.CBDescriptor(total_size=2 * 4096, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=4096)]),
            ttnn.CBDescriptor(total_size=3 * 128, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=self._fuse_crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)]),
        ]

    def _get_outs(self, M: int, W: int, dtype):
        m8_half = (M <= 8) and (os.environ.get("Q4_AG4_M8_HALF", "0") == "1")
        half = M <= 16
        key = (M, W, str(dtype))
        pair = self._slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, W, dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            pair = [
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
            ]
            self._slots[key] = pair
        return pair, (512 if m8_half else (1024 if half else 2048))

    def next_fuse_slot(self) -> int:
        slot = self._fuse_seq & 1
        self._fuse_seq += 1
        return slot

    def _get_fuse_outs(self, M: int, W: int, dtype):
        m8_half = (M <= 8) and (os.environ.get("Q4_AG4_M8_HALF", "0") == "1")
        half = M <= 16
        key = (M, W, str(dtype))
        pair = self._fuse_slots.get(key)
        if pair is None:
            z = torch.zeros(1, 4, M, W, dtype=torch.bfloat16)
            rep = ttnn.ReplicateTensorToMesh(self.mesh)
            pair = [
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
                ttnn.from_torch(z, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep),
            ]
            self._fuse_slots[key] = pair
        return pair, (512 if m8_half else (1024 if half else 2048))

    def _get_fuse_row0_stages(self):
        if self._fuse_row0_stages is None:
            c2_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self._fuse_cores[0], self._fuse_cores[1])])
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(c2_crs, (128, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._fuse_row0_stages = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
            ]
            self._fuse_row0_gsems = [
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
            ]
            self._fuse_row0_cbs = self._fuse_cbs + [
                ttnn.CBDescriptor(total_size=128, core_ranges=self._fuse_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=128)]),
                ttnn.CBDescriptor(total_size=128, core_ranges=self._fuse_crs,
                                  format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.uint32, page_size=128)]),
            ]
        return self._fuse_row0_stages

    def _get_row0_stages(self):
        if self._row0_stages is None:
            c2_crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.cores[0], self.cores[1])])
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                ttnn.ShardSpec(c2_crs, (128, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._row0_stages = [
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
                ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 256, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mc),
            ]
            self._row0_gsems = [
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
                [ttnn.create_global_semaphore(self.mesh, self._all_cores_crs, 0) for _ in range(2)],
            ]
            self._row0_cbs = self._cbs + [
                ttnn.CBDescriptor(
                    total_size=128,
                    core_ranges=self.crs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.uint32, page_size=128)],
                )
            ]
        return self._row0_stages

    def _call_row0(self, x):
        M, W = int(x.shape[2]), int(x.shape[3])
        assert M == 1 and W == 2048
        nt_rank = W // 32
        tx_half = nt_rank // 2
        loc_q = nt_rank // 4
        outs, _ = self._get_outs(M, W, x.dtype)
        stages = self._get_row0_stages()
        slot = self._seq & 1
        self._seq += 1
        out = outs[slot]
        st = stages[slot]
        gs_c0 = ttnn.get_global_semaphore_address(self._row0_gsems[slot][0])
        gs_c1 = ttnn.get_global_semaphore_address(self._row0_gsems[slot][1])

        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        st_dts = ttnn.get_device_tensors(st)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            st_addr = st_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            for i, c in enumerate(self.cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr0[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range]
                tgt = self.sem_nocs[i % 2]
                mc_ = self.sem_nocs[i]
                rr1[c.x][c.y] = [i, tx_t0, tx_half, loc_t0, loc_q, tx_range, tgt.x, tgt.y, mc_.x, mc_.y]
            k0 = ttnn.KernelDescriptor(
                kernel_source=_ROW0_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[0, nt_rank] + acc,
                runtime_args=rr0, common_runtime_args=[in_addr, out_addr, gs_c0, gs_c1, st_addr, r],
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_ROW0_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs, compile_time_args=[1, nt_rank] + acc,
                runtime_args=rr1, common_runtime_args=[in_addr, out_addr, gs_c0, gs_c1, st_addr, r],
                defines=self.defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._row0_cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], i % 2, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        ttnn.generic_op([x, out, st], mesh_pd)
        return out

    def __call__(self, x):
        M, W = int(x.shape[2]), int(x.shape[3])
        if M == 1 and W == 2048 and os.environ.get("Q4_TP4_AG4_ROW0", "0") == "1" and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT:
            return self._call_row0(x)
        assert W % 32 == 0 and (W // 32) % 4 == 0, f"RingAG4 requires W multiple of 128, got {x.shape}"
        assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT, (x.dtype, x.layout)
        nt_rank = W // 32
        tx_half = nt_rank // 2
        loc_q = nt_rank // 4

        outs, chunk_b = self._get_outs(M, W, x.dtype)
        slot = self._seq & 1
        self._seq += 1
        out = outs[slot]
        gsem_addr = self.gsem_addrs[slot]
        k_pkt = 2 if chunk_b == 512 else (4 if chunk_b == 1024 else 2)
        assert tx_half % k_pkt == 0, (tx_half, k_pkt)

        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()

        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = []
            for i, c in enumerate(self.cores):
                is_fwd = i < 2
                tx_range = (3 - r) if is_fwd else r
                exp_sem = r if is_fwd else (3 - r)
                tx_ranges.append(tx_range)
                tx_t0 = 0 if (i % 2 == 0) else tx_half
                loc_t0 = i * loc_q
                rr0[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range]
                nc = self.sem_nocs[i]
                rr1[c.x][c.y] = [tx_t0, tx_half, loc_t0, loc_q, tx_range, exp_sem, nc.x, nc.y]

            k0 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[0, chunk_b, k_pkt, nt_rank] + acc,
                runtime_args=rr0,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=[1, chunk_b, k_pkt, nt_rank] + acc,
                runtime_args=rr1,
                common_runtime_args=[in_addr, out_addr, gsem_addr, r],
                defines=self.defines,
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._cbs)
            for i, c in enumerate(self.cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i < 2 else (r - 1)
                    link_idx = i % 2
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], link_idx, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog

        ttnn.generic_op([x, out], mesh_pd)
        return out

    @staticmethod
    def alloc_small_out_l1(mesh, M: int, W: int, dtype=ttnn.uint32):
        c0_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
            ttnn.ShardSpec(c0_crs, (4 * M, W), ttnn.ShardOrientation.ROW_MAJOR),
        )
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 4, M, W]), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)

    def ag_small_rm(self, x, out):
        M, W = int(x.shape[2]), int(x.shape[3])
        row_b = W * 4  # uint32 / 4B per element
        assert M * row_b <= 2048, f"ag_small_rm requires payload <= 2048B, got {M}x{row_b}={M*row_b}"
        slot = self._small_seq & 1
        self._small_seq += 1
        gsem_addr = self._small_gsem_addrs[slot]
        in_dts = ttnn.get_device_tensors(x)
        out_dts = ttnn.get_device_tensors(out)
        acc = ttnn.TensorAccessorArgs(x).get_compile_time_args()
        c0 = self.sem_nocs[0]
        mesh_pd = ttnn.MeshProgramDescriptor()
        for r in range(4):
            in_addr = in_dts[r].buffer_address()
            out_addr = out_dts[r].buffer_address()
            rr0, rr1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            tx_ranges = [3 - r, r]
            for i, c in enumerate(self._small_cores):
                is_fwd = 1 if i == 0 else 0
                rr0[c.x][c.y] = [tx_ranges[i], is_fwd]
                rr1[c.x][c.y] = [tx_ranges[i], is_fwd]
            cr = [in_addr, out_addr, gsem_addr, r, c0.x, c0.y]
            k0 = ttnn.KernelDescriptor(
                kernel_source=_SMALL_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._small_crs, compile_time_args=[0, M, row_b] + acc,
                runtime_args=rr0, common_runtime_args=cr, config=ttnn.ReaderConfigDescriptor(),
            )
            k1 = ttnn.KernelDescriptor(
                kernel_source=_SMALL_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self._small_crs, compile_time_args=[1, M, row_b] + acc,
                runtime_args=rr1, common_runtime_args=cr, defines=self.defines, config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k0, k1], semaphores=[], cbs=self._small_cbs)
            for i, c in enumerate(self._small_cores):
                if tx_ranges[i] > 0:
                    dst_r = (r + 1) if i == 0 else (r - 1)
                    fa = ttnn.setup_fabric_connection(self.fids[r], self.fids[dst_r], 0, prog, c)
                    prog.kernels[1].runtime_args[c.x][c.y].extend(fa)
            mc_r = ttnn.MeshCoordinate(0, r)
            mesh_pd[ttnn.MeshCoordinateRange(mc_r, mc_r)] = prog
        ttnn.generic_op([x, out], mesh_pd)
        return out
