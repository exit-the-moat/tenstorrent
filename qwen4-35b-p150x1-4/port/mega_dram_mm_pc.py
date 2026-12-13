"""1-Program Producer-Consumer DRAM-Streaming MatMul (8 dedicated 1-hop DRAM pushers + 16 compute workers).

Eliminates DRAM row-buffer misses via N-major [NT_PER_BANK, KT] weight packing (34.8 KB contiguous bursts)
and decouples DRAM streaming (8 optimal 1-hop pusher cores, NO TRISC) from matmul compute (16 worker cores).
"""
import os
import torch
import ttnn

KDIR_MEGA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_mega")


def pack_w_nmajor_dram_mesh(w_list, mesh, dc: int = 8, dtype=ttnn.bfloat8_b):
    """Pack list of per-device [K, N] weights into N-major [NT_PER_BANK, KT] WIDTH_SHARDED DRAM on MeshDevice."""
    packed = []
    K, N = w_list[0].shape
    kt, nt = K // 32, N // 32
    assert nt % dc == 0, f"nt={nt} must be divisible by dc={dc}"
    nt_bank = nt // dc
    for w_2d in w_list:
        w_tiles = w_2d.reshape(kt, 32, dc, nt_bank, 32)
        packed.append(w_tiles.permute(3, 1, 2, 0, 4).contiguous().reshape(1, 1, nt_bank * 32, dc * K))
    dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dc - 1, 0))})
    wmc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dgrid, (nt_bank * 32, K), ttnn.ShardOrientation.ROW_MAJOR),
    )
    nd = mesh.get_num_devices() if hasattr(mesh, "get_num_devices") else 1
    if nd == 1:
        return ttnn.from_torch(packed[0], dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=wmc)
    full = torch.cat(packed, dim=0)
    return ttnn.from_torch(
        full, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=wmc,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def pack_w_nmajor_dram(w_2d: torch.Tensor, dev, dc: int = 8, dtype=ttnn.bfloat8_b):
    """Pack [K, N] weight into N-major [NT_PER_BANK, KT] per DRAM bank (WIDTH_SHARDED across 8 DRAM banks)."""
    return pack_w_nmajor_dram_mesh([w_2d], dev, dc=dc, dtype=dtype)


class ProducerConsumerDramMM:
    """1-Program Producer-Consumer MatMul: 8 optimal 1-hop DRAM pushers + 16 compute workers."""

    def __init__(self, dev, K: int, N: int, lofi: bool = False):
        self.dev = dev
        self.K = K
        self.N = N
        self.kt = K // 32
        self.nt_bank = (N // 32) // 8
        self.lofi = lofi

        # 8 optimal 1-hop DRAM-adjacent pusher cores
        self.pushers = list(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
        pusher_set = {(c.x, c.y) for c in self.pushers}

        # Pick 16 disjoint compute worker cores (2 per bank) from the 11x10 grid
        g = dev.compute_with_storage_grid_size()
        all_c = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x) if (x, y) not in pusher_set]
        self.workers = all_c[:16]  # bank b gets workers[2*b], workers[2*b+1]

        self.pusher_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.pushers])
        self.worker_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.workers])
        self.all_crs = self.pusher_crs.merge(self.worker_crs)

        # Dedicated L1-backed sharded buffer for worker cb_in1 (64 pages = 2 * 32 * 1088 B = 69,632 B/core)
        # so the pusher knows the exact L1 address of worker cb_in1!
        cb1_words = (64 * 1088) // 4
        sh_spec = ttnn.ShardSpec(self.worker_crs, (1, cb1_words), ttnn.ShardOrientation.ROW_MAJOR)
        sh_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, sh_spec)
        self.worker_cb1_buf = ttnn.allocate_tensor_on_device(
            ttnn.Shape([16, cb1_words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, sh_mc
        )

    def __call__(self, x_l1, w_nm_dram, out_l1):
        cb1_base = self.worker_cb1_buf.buffer_address()
        w_addr = w_nm_dram.buffer_address()
        x_addr = x_l1.buffer_address()
        o_addr = out_l1.buffer_address()

        p_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        wc_rt = ttnn.RuntimeArgs()
        for b, pc in enumerate(self.pushers):
            w0, w1 = self.workers[2 * b], self.workers[2 * b + 1]
            pw0 = self.dev.worker_core_from_logical_core(w0)
            pw1 = self.dev.worker_core_from_logical_core(w1)
            pp = self.dev.worker_core_from_logical_core(pc)
            p_rt[pc.x][pc.y] = [w_addr, b, pw0.x, pw0.y, pw1.x, pw1.y, cb1_base]
            w_rt[w0.x][w0.y] = [x_addr, o_addr, b, 0, pp.x, pp.y]
            w_rt[w1.x][w1.y] = [x_addr, o_addr, b, 1, pp.x, pp.y]
            wc_rt[w0.x][w0.y] = [0]
            wc_rt[w1.x][w1.y] = [1]

        mf = ttnn.MathFidelity.LoFi if self.lofi else ttnn.MathFidelity.HiFi2
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=mf, fp32_dest_acc_en=True, math_approx_mode=False)

        kernels = [
            # 8 DRAM pushers (NCRISC + BRISC only, NO TRISC!)
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR_MEGA, "pc_dram_pusher_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.pusher_crs,
                compile_time_args=[0, self.kt, self.nt_bank],
                runtime_args=p_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR_MEGA, "pc_dram_pusher_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.pusher_crs,
                compile_time_args=[1, self.kt, self.nt_bank],
                runtime_args=p_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            # 16 Compute workers (NCRISC + BRISC + TRISC)
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR_MEGA, "pc_mm_worker_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.worker_crs,
                compile_time_args=[0, self.kt, self.nt_bank],
                runtime_args=w_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR_MEGA, "pc_mm_worker_dm.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.worker_crs,
                compile_time_args=[1, self.kt, self.nt_bank],
                runtime_args=w_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR_MEGA, "pc_mm_worker_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.worker_crs,
                compile_time_args=[self.kt, self.nt_bank],
                runtime_args=wc_rt,
                config=ccfg,
            ),
        ]

        # CBs: pusher CB 0 (128p = 4-slot bfp8); worker CB 0 (kt bf16), CB 1 (backed by worker_cb1_buf, 64p bfp8), CB 16 (4p bf16)
        cb_p0 = ttnn.CBDescriptor(
            total_size=128 * 1088, core_ranges=self.pusher_crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat8_b, page_size=1088)],
        )
        cb_w0 = ttnn.CBDescriptor(
            total_size=self.kt * 2048, core_ranges=self.worker_crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        cb_w1 = ttnn.cb_descriptor_from_sharded_tensor(1, self.worker_cb1_buf)
        cb_w1.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat8_b, page_size=1088)]
        cb_w16 = ttnn.CBDescriptor(
            total_size=4 * 2048, core_ranges=self.worker_crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)],
        )
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all_crs, initial_value=0) for i in range(3)]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[cb_p0, cb_w0, cb_w1, cb_w16])
        ttnn.generic_op([x_l1, w_nm_dram, out_l1, self.worker_cb1_buf], prog)
        return out_l1


class DirectNMajorDramMM:
    """Dual-NOC Overlapped N-major DRAM-Streaming MatMul (16c across 8 distinct rows, bfp8 or bfp4).

    Supports both zero-copy HEIGHT_SHARDED in0 (`use_mcast_in0=False`) and drop-in L1 interleaved in0
    via 2-level 4-way fanout tree on NOC_1 (`use_mcast_in0=True`, works on M=1 Plain and M=8 DFlash2!).
    """

    def __init__(self, dev, K: int, N: int, cores_per_bank: int = 2, dtype=ttnn.bfloat8_b, lofi: bool = False, num_layers: int = 1, use_mcast_in0: bool = False):
        self.dev = dev
        self.K, self.N, self.lofi = K, N, lofi
        self.dtype = dtype
        self.num_layers = int(num_layers)
        self.use_mcast_in0 = bool(use_mcast_in0)
        self.w_tile_bytes = 576 if dtype == ttnn.bfloat4_b else 1088
        self.kt = K // 32
        self.nt_bank = (N // 32) // 8
        self.cpb = cores_per_bank
        g = dev.compute_with_storage_grid_size()
        opt = list(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
        used = {(c.x, c.y) for c in opt}
        self.groups = []
        self.flat_cores = []
        for b, c0 in enumerate(opt):
            grp = [c0]
            for step in range(1, g.x):
                if len(grp) >= cores_per_bank:
                    break
                for dx in (step, -step):
                    nx = c0.x + dx
                    if 0 <= nx < g.x and (nx, c0.y) not in used:
                        c = ttnn.CoreCoord(nx, c0.y)
                        used.add((c.x, c.y))
                        grp.append(c)
                        if len(grp) >= cores_per_bank:
                            break
            self.groups.append((b, grp))
            self.flat_cores.extend(grp)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.flat_cores])
        self.phys_cores = [dev.worker_core_from_logical_core(c) for c in self.flat_cores]

    def __call__(self, x_l1, w_nm_dram, out_l1=None):
        if out_l1 is None:
            out_shape = list(x_l1.shape)
            out_shape[-1] = self.N
            out_l1 = ttnn.allocate_tensor_on_device(
                ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.L1_MEMORY_CONFIG
            )
        nd = self.dev.get_num_devices() if hasattr(self.dev, "get_num_devices") else 1
        mf = ttnn.MathFidelity.LoFi if self.lofi else ttnn.MathFidelity.HiFi2
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=mf, fp32_dest_acc_en=True, math_approx_mode=False)
        um = 1 if self.use_mcast_in0 else 0
        q, r = self.nt_bank // self.cpb, self.nt_bank % self.cpb
        cid_map = {(c.x, c.y): i for i, c in enumerate(self.flat_cores)}
        if self.use_mcast_in0:
            cb0 = ttnn.CBDescriptor(
                total_size=self.kt * 2048, core_ranges=self.crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
            )
        else:
            cb0 = ttnn.cb_descriptor_from_sharded_tensor(0, x_l1)
        cbs = [
            cb0,
            ttnn.CBDescriptor(total_size=128 * self.w_tile_bytes, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=self.dtype, page_size=self.w_tile_bytes)]),
            ttnn.CBDescriptor(total_size=4 * 2048, core_ranges=self.crs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)]),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.crs, initial_value=0)] if self.use_mcast_in0 else []
        io = [x_l1, w_nm_dram, out_l1]

        def _mk_prog(x_a, w_a, o_a):
            dm_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for b, grp in self.groups:
                for idx, c in enumerate(grp):
                    ns = idx * q + min(idx, r)
                    ne = ns + q + (1 if idx < r else 0)
                    args = [x_a, w_a, o_a, b, ns, ne]
                    if self.use_mcast_in0:
                        cid = cid_map[(c.x, c.y)]
                        args += [cid, 0]
                        if cid == 0:
                            for d in (4, 8, 12, 1, 2, 3):
                                pc = self.phys_cores[d]
                                args += [pc.x, pc.y]
                        elif (cid & 3) == 0:
                            for d in (cid + 1, cid + 2, cid + 3):
                                pc = self.phys_cores[d]
                                args += [pc.x, pc.y]
                    dm_rt[c.x][c.y] = args
                    cp_rt[c.x][c.y] = [ne - ns]
            kernels = [
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "direct_nmajor_dm.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[0, self.kt, self.nt_bank, self.w_tile_bytes, self.num_layers, um], runtime_args=dm_rt, config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "direct_nmajor_dm.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[1, self.kt, self.nt_bank, self.w_tile_bytes, self.num_layers, um], runtime_args=dm_rt, config=ttnn.WriterConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR_MEGA, "direct_nmajor_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.crs, compile_time_args=[self.kt, self.num_layers], runtime_args=cp_rt, config=ccfg),
            ]
            return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

        if nd == 1:
            ttnn.generic_op(io, _mk_prog(x_l1.buffer_address(), w_nm_dram.buffer_address(), out_l1.buffer_address()))
        else:
            x_dts = ttnn.get_device_tensors(x_l1)
            w_dts = ttnn.get_device_tensors(w_nm_dram)
            o_dts = ttnn.get_device_tensors(out_l1)
            mpd = ttnn.MeshProgramDescriptor()
            mshape = self.dev.shape
            for d in range(nd):
                r_i, c_i = d // mshape[1], d % mshape[1]
                coord = ttnn.MeshCoordinate(r_i, c_i)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = _mk_prog(
                    x_dts[d].buffer_address(), w_dts[d].buffer_address(), o_dts[d].buffer_address(),
                )
            ttnn.generic_op(io, mpd)
        return out_l1
