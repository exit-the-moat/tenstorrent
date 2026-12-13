# flash2 step 3: GDN in-projection as ONE DRAM-sharded matmul (FLASH_INPROJ_DS=1): the per-card weights
# [q|k|v (5120) | z (3072) | a,b padded (64)] concatenated to [2560, 8256], padded to 8448 columns and width-sharded over
# the 8 DRAM banks; the activation width-sharded over 16 cores in L1; the output resharded to an interleaved L1 row
# (s157: 0.138 -> 0.058 ms at R = 3 and R = 1; not bit-identical, max abs 0.008-0.016 vs the 3 matmuls).
# The separate qkv / z weights are freed (FLASH_INPROJ_FREE, default on: DRAM stays flat); the prefill's chunk path
# gets them back per call from the concatenated weight (materialize / release around mix.forward).
import math
import os

import torch
import ttnn

H = 2560
DC = 8          # DRAM banks
NCORE = int(os.environ.get("FLASH_INPROJ_CORES", "16"))
ENABLED = os.environ.get("FLASH_INPROJ_DS", "1") == "1"


def _per_dev(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


class InProjDS:
    def __init__(self, g, q, mesh):
        self.g, self.q, self.mesh = g, q, mesh
        w = g.weights
        self.H = int(w.qkv_proj_weight.shape[-2])        # G4b: hidden size from the weights (2048 on Qwen4)
        self.dt = w.qkv_proj_weight.dtype
        self.qshape, self.zshape = list(w.qkv_proj_weight.shape), list(w.g_proj_weight.shape)
        parts = [_per_dev(w.qkv_proj_weight), _per_dev(w.g_proj_weight), _per_dev(q.ab64)]
        self.nq, self.nz = parts[0][0].reshape(self.H, -1).shape[1], parts[1][0].reshape(self.H, -1).shape[1]
        cat = [torch.cat([p[d].reshape(self.H, -1) for p in parts], 1) for d in range(len(parts[0]))]
        self.N = cat[0].shape[1]
        self.npad = math.ceil(self.N / (32 * DC)) * 32 * DC
        cat = [torch.nn.functional.pad(c, (0, self.npad - self.N)) for c in cat]
        if os.environ.get("FLASH_INPROJ_FREE", "1") == "1":
            ttnn.deallocate(w.qkv_proj_weight); ttnn.deallocate(w.g_proj_weight)
            w.qkv_proj_weight = None; w.g_proj_weight = None
            self.freed = True
        else:
            self.freed = False
        dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DC - 1, 0))})
        wmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                                ttnn.ShardSpec(dgrid, (self.H, self.npad // DC), ttnn.ShardOrientation.ROW_MAJOR))
        self.direct_mm = None
        if (os.environ.get("Q4_MEGA_DIRECT_MM", "0") == "1"
                and self.dt in (ttnn.bfloat8_b, ttnn.bfloat4_b) and self.H % 1024 == 0 and self.npad % 256 == 0 and self.npad >= int(os.environ.get("Q4_MEGA_DIRECT_MM_MIN_N", "4096"))):
            import mega_dram_mm_pc as _mdm
            self.w = _mdm.pack_w_nmajor_dram_mesh(cat, mesh, dc=DC, dtype=self.dt)
            self.direct_mm = _mdm.DirectNMajorDramMM(mesh, K=self.H, N=self.npad, cores_per_bank=2, dtype=self.dt, lofi=(os.environ.get("Q4_DENSE_LOFI", "0") == "1"), use_mcast_in0=True)
        else:
            full = torch.cat([c.unsqueeze(0) for c in cat], 0)
            self.w = ttnn.from_torch(full, dtype=self.dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=wmc,
                                     mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        import fl_gqb   # Q4_GQB lever (pb37): bsfp4 dense in-proj, default off
        self.lev = fl_gqb.make_in(mesh, cat[0], self._bf8_call) if len(cat) == 1 else None
        kt = self.H // 32
        cx = min(8, NCORE)
        while NCORE % cx:
            cx -= 1
        self.amc = ttnn.create_sharded_memory_config(shape=(32, self.H // NCORE), core_grid=ttnn.CoreGrid(x=cx, y=NCORE // cx),
                                                     strategy=ttnn.ShardStrategy.WIDTH, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                     use_height_and_width_as_shard_shape=True)
        kpc = kt // NCORE
        ibw = max(d for d in range(1, 9) if kpc % d == 0)
        pcn = math.ceil(self.npad / 32 / NCORE)
        self.pcfg = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=ibw, per_core_M=1, per_core_N=pcn,
                                                                              fused_activation=None)
        if os.environ.get("Q4_GDN_OUT_L1", "0") == "1" or os.environ.get("Q4_DF2_FAST", "0") == "1":
            crs_o = ttnn.num_cores_to_corerangeset(NCORE, mesh.compute_with_storage_grid_size(), True)
            self.omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                         ttnn.ShardSpec(crs_o, (32, 32 * pcn), ttnn.ShardOrientation.ROW_MAJOR))
        else:
            self.omc = ttnn.create_sharded_memory_config(shape=(32, 32 * pcn), core_grid=ttnn.CoreGrid(x=cx, y=NCORE // cx),
                                                         strategy=ttnn.ShardStrategy.WIDTH, orientation=ttnn.ShardOrientation.ROW_MAJOR,
                                                         use_height_and_width_as_shard_shape=True)
        self.ckc = (ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=True)
                    if os.environ.get("Q4_DENSE_LOFI", "0") == "1" else g.compute_kernel_config_decode)
        self._mat = None

    def __call__(self, x):
        if self.lev is not None and x.shape[-2] == 1:
            return self.lev(x)
        return self._bf8_call(x)

    def _bf8_call(self, x):
        """x [1, R, self.H] -> row [1, R, npad] (L1 interleaved; columns q|k|v|z|a,b,pad as the 3-matmul concat)."""
        if self.direct_mm is not None and int(x.shape[-2]) <= 32:
            xi = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG) if (x.memory_config().is_sharded() or x.memory_config().buffer_type != ttnn.BufferType.L1) else x
            return self.direct_mm(xi, self.w)
        xs = ttnn.to_memory_config(x, self.amc)
        y = ttnn.linear(xs, self.w, program_config=self.pcfg, memory_config=self.omc, compute_kernel_config=self.ckc)
        return ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)

    def call_sharded(self, xs, out_sharded=False):
        """xs already in self.amc -> row in self.omc (if out_sharded) or L1 interleaved."""
        if self.direct_mm is not None and int(xs.shape[-2]) <= 32:
            xi = ttnn.to_memory_config(xs, ttnn.L1_MEMORY_CONFIG) if xs.memory_config().is_sharded() else xs
            y = self.direct_mm(xi, self.w)
            return ttnn.to_memory_config(y, self.omc) if out_sharded else y
        y = ttnn.linear(xs, self.w, program_config=self.pcfg, memory_config=self.omc, compute_kernel_config=self.ckc)
        return y if out_sharded else ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG)

    def materialize(self):
        """Prefill: the separate qkv / z weights (interleaved DRAM) from the concatenated one, set on the weights."""
        if not self.freed:
            return
        il = ttnn.to_memory_config(self.w, ttnn.DRAM_MEMORY_CONFIG)
        w = self.g.weights
        lead = [0] * (len(il.shape) - 2)
        ends = list(il.shape)[:-2]
        w.qkv_proj_weight = ttnn.reshape(ttnn.slice(il, lead + [0, 0], ends + [self.H, self.nq]), self.qshape)
        w.g_proj_weight = ttnn.reshape(ttnn.slice(il, lead + [0, self.nq], ends + [self.H, self.nq + self.nz]), self.zshape)
        ttnn.deallocate(il)

    def release(self):
        if not self.freed:
            return
        w = self.g.weights
        for k in ("qkv_proj_weight", "g_proj_weight"):
            t = getattr(w, k)
            if t is not None:
                ttnn.deallocate(t)
                setattr(w, k, None)


def build_all(model):
    """Before any trace capture: one InProjDS per GDN layer (stored as q.ipds)."""
    for lay in model.layers:
        if lay["type"] == "linear_attention" and "gq" in lay and getattr(lay["gq"], "ipds", None) is None:
            lay["gq"].ipds = InProjDS(lay["mix"], lay["gq"], model.mc.mesh)
