# G4b: DRAM-sharded one-row linears (decode, batch 1..32 rows) with the weight width-sharded over the 8 DRAM banks.
# The weight is re-laid from its interleaved copy (device op; the interleaved copy stays for prefill); the activation is
# width-sharded over NCORE cores in L1; MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig (same pattern as
# fl_inproj.InProjDS). Users: lever 1 = GDN out projection (o_proj, G4B_OPDS=1, build_opds before capture);
# lever 3 = HC mm1 (fl_hc, G4B_HCDS=1, ncore 8: N = 256 is 8 tiles, so 8 cores is the N-split limit), silu fused.
import math
import os

import ttnn

DC = 8  # DRAM banks
NCORE = int(os.environ.get("G4B_DS_CORES", "16"))


class DramLin:
    def __init__(self, w, K, N, ckc, ncore=None, act=None):
        nc = NCORE if ncore is None else ncore
        assert N % (32 * DC) == 0 and K % (32 * nc) == 0, (K, N, nc)
        _ckc = (ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True)
                if os.environ.get("Q4_DENSE_LOFI", "0") == "1" else ckc)
        self.K, self.N, self.ckc, self.nc = K, N, _ckc, nc
        dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DC - 1, 0))})
        wmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                ttnn.ShardSpec(dgrid, (K, N // DC), ttnn.ShardOrientation.ROW_MAJOR))
        self.w = ttnn.to_memory_config(w, wmc)
        cx = min(8, nc)
        while nc % cx:
            cx -= 1
        cy = nc // cx
        cg = ttnn.CoreGrid(x=cx, y=cy)
        self.amc = ttnn.create_sharded_memory_config(shape=(32, K // nc), core_grid=cg,
                                                     strategy=ttnn.ShardStrategy.WIDTH,
                                                     orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                     use_height_and_width_as_shard_shape=True)
        kpc = (K // 32) // nc
        ibw = max(d for d in range(1, 9) if kpc % d == 0)
        pcn = N // 32 // nc
        assert pcn * 32 * nc == N, (pcn, N, nc)
        fa = None if act is None else ttnn.UnaryWithParam(act)
        self.pcfg = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=ibw, per_core_M=1,
                                                                              per_core_N=pcn, fused_activation=fa)
        self.direct_mm = None
        if (os.environ.get("Q4_MEGA_DIRECT_MM", "0") == "1"
                and act is None and w.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b)
                and K % 1024 == 0 and N % 256 == 0 and N >= int(os.environ.get("Q4_MEGA_DIRECT_MM_MIN_N", "4096"))):
            import mega_dram_mm_pc as _mdm
            dev = w.device()
            _dt = w.dtype
            dts = ttnn.get_device_tensors(w)
            w_list = [ttnn.to_torch(dt).reshape(K, N) for dt in dts]
            w_nm = _mdm.pack_w_nmajor_dram_mesh(w_list, dev, dc=DC, dtype=_dt)
            ttnn.deallocate(self.w)
            self.w = w_nm
            self.direct_mm = _mdm.DirectNMajorDramMM(dev, K=K, N=N, cores_per_bank=2, dtype=_dt, lofi=(os.environ.get("Q4_DENSE_LOFI", "0") == "1"), use_mcast_in0=True)
        if os.environ.get("Q4_GDN_OUT_L1", "0") == "1" or os.environ.get("Q4_DF2_SHARD_HANDOFF", "0") == "1":
            # Clean row-major core range set matching matmul_device_operation's computed omc (zero mismatch warnings)
            dev = w.device()
            crs_o = ttnn.num_cores_to_corerangeset(nc, dev.compute_with_storage_grid_size(), True)
            self.omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                         ttnn.ShardSpec(crs_o, (32, 32 * pcn), ttnn.ShardOrientation.ROW_MAJOR))
            amc_cores = [ttnn.CoreCoord(i % cx, i // cx) for i in range(nc)]
            self.amc_noc = [(dev.worker_core_from_logical_core(c).x, dev.worker_core_from_logical_core(c).y) for c in amc_cores]
            _gdn_n = K // 64
            self.gdn_shard_div = _gdn_n // nc if (_gdn_n > 0 and _gdn_n % nc == 0) else 0
        else:
            self.omc = ttnn.create_sharded_memory_config(shape=(32, 32 * pcn), core_grid=cg,
                                                         strategy=ttnn.ShardStrategy.WIDTH,
                                                         orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                         use_height_and_width_as_shard_shape=True)

    def __call__(self, x):
        """x [1, R, K] -> [1, R, N] (L1 interleaved)."""
        if self.direct_mm is not None and int(x.shape[-2]) <= 32:
            xi = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG) if (x.memory_config().is_sharded() or x.memory_config().buffer_type != ttnn.BufferType.L1) else x
            return self.direct_mm(xi, self.w)
        xs = ttnn.to_memory_config(x, self.amc)
        y = ttnn.linear(xs, self.w, program_config=self.pcfg, memory_config=self.omc, compute_kernel_config=self.ckc)
        return ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)

    def call_sharded(self, xs):
        """xs [1, R, K] already in self.amc (direct gdnq5 L1 handoff) -> [1, R, N] (L1 interleaved)."""
        if self.direct_mm is not None and int(xs.shape[-2]) <= 32:
            xi = ttnn.to_memory_config(xs, ttnn.L1_MEMORY_CONFIG) if xs.memory_config().is_sharded() else xs
            return self.direct_mm(xi, self.w)
        y = ttnn.linear(xs, self.w, program_config=self.pcfg, memory_config=self.omc, compute_kernel_config=self.ckc)
        return ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)


def build_opds(model):
    """Before any trace capture: one DramLin per GDN layer for the out projection (stored as gq.opds)."""
    opds_nc = int(os.environ.get("Q4_OPDS_CORES", "8")) if (os.environ.get("Q4_GDN_OUT_L1", "0") == "1" or os.environ.get("Q4_DF2_SHARD_HANDOFF", "0") == "1") else None
    for lay in model.layers:
        if lay["type"] == "linear_attention" and "gq" in lay and getattr(lay["gq"], "opds", None) is None:
            g = lay["mix"]
            K_o, N_o = int(g.weights.o_proj_weight.shape[-2]), int(g.weights.o_proj_weight.shape[-1])
            dl = DramLin(g.weights.o_proj_weight, K_o, N_o, g.compute_kernel_config_decode, ncore=opds_nc)
            import fl_gqb   # Q4_GQB lever (pb37): bsfp4 dense out-proj, default off
            lay["gq"].opds = (fl_gqb.make_out(model.mc.mesh, g.weights.o_proj_weight, dl) if model.mc.mesh.get_num_devices() == 1 else None) or dl


# Q4_WODRAM (default off): the attention o projection on the same DRAM-sharded linears as the GDN out projection.
_WOCKC = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True)


def build_wodram(model):
    """Before any trace capture: one DramLin per full-attention layer for wo (decode rows; prefill keeps the interleaved copy)."""
    n = 0
    for lay in model.layers:
        if lay.get("type") == "full_attention" and "mix" in lay and getattr(lay["mix"], "wod", None) is None:
            K_w, N_w = int(lay["mix"].wo.shape[-2]), int(lay["mix"].wo.shape[-1])
            lay["mix"].wod = DramLin(lay["mix"].wo, K_w, N_w, _WOCKC)
            n += 1
    print(f"[LEVER WODRAM active] attention wo on DramLin, {n} layers", flush=True)
    return n
