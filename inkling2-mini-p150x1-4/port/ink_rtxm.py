"""bsfp4 S65: Route8XM, the router logits + top-8 (ink_rtx.Route8X) for the M tokens of a verify pass: token t runs the
one-token Route8X program (its ET x KQ cores at its own origin; the K-split and fp32 partial order unchanged) with
kernels/rtx_writer_m.cpp (generated from ink2's rtx_writer.cpp: x row t, ids / w at slots 8 t ..). Output in the
ExpertMMV layout: ids [1,1,1,8M] uint16 RM, w [1,1,8M,1] fp32 TILE (both L1). x [1,1,M,H] bf16 must be in L1.
Rows bitwise vs the one-token Route8X per token."""
import ttnn
from ink_rtx import Route8X


class Route8XM:
    def __init__(self, mesh, E=128, K=8, scale=8.0, **kw):
        self.mesh, self.E, self.K, self.scale, self.kw = mesh, E, K, scale, kw
        g = mesh.compute_with_storage_grid_size()
        ET, KQ = E // 32, Route8X(mesh, E, K, scale, **kw).kq
        self.origins = [(ox, oy) for oy in range(0, g.y - KQ + 1, KQ) for ox in range(0, g.x - ET + 1, ET)]
        self.r8 = [Route8X(mesh, E, K, scale, origin=o, **kw) for o in self.origins]

    def __call__(self, x, router, bias, M, ids=None, w=None):
        assert x.memory_config().buffer_type == ttnn.BufferType.L1, "x in L1 (32-byte row reads)"
        L1 = ttnn.L1_MEMORY_CONFIG
        ids = ids or ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.K * M]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, L1)
        w = w or ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.K * M, 1]), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, L1)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        n = len(self.r8)
        for t0 in range(0, M, n):
            kernels, cbs, ios, sems = [], [], [], []
            for t in range(t0, min(M, t0 + n)):
                r8 = self.r8[t - t0]
                k, c, io, sm, (i1, w1) = r8.build(x, router, bias)
                kw_ = k[1]
                kw_.kernel_source = kw_.kernel_source.replace("rtx_writer.cpp", "rtx_writer_m.cpp")
                kw_.defines = list(kw_.defines) + [("RTXM_T", str(t))]
                ct = list(kw_.compile_time_args)
                kw_.compile_time_args = ct[:7] + acc(x, ids, w)   # [KT, ET, CH, E, K, scale, KQ] + accessors
                rw = ttnn.RuntimeArgs()
                for cc in r8.cores:
                    a_ = list(kw_.runtime_args[cc.x][cc.y])
                    a_[1], a_[2] = ids.buffer_address(), w.buffer_address()
                    rw[cc.x][cc.y] = a_
                kw_.runtime_args = rw
                kernels += k
                cbs += c
                sems += sm
                ios += [v for v in io if v is not i1 and v is not w1]
            uniq = []
            for v in ios + [ids, w]:
                if all(v is not u for u in uniq):
                    uniq.append(v)
            ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return ids, w
