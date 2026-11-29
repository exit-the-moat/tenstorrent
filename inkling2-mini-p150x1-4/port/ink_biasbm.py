"""bsfp4 S62: BiasBM, the attention bias builder (ink_biasb, RN path: r L2-clipped in the kernel) for the M tokens of a
verify pass, as M one-token builds in ONE launch (token t on its own cores): kernels/biasbm_reader.cpp (generated from
ink2's biasb_reader.cpp by bsfp4/mk_biasbm.py: token row t of y [1,1,M,*] and of idx [M, slots]), ink2's
biasb_compute.cpp unchanged, kernels/biasbm_writer.cpp scattering the rows into ink2's AttD-M bias layout
[1, 1, NKV * 32, slots] (row-tile h / NG, row t * NG + h % NG). The per-token idx rows carry the causal mask inside the
block (host-built like the decode's _idx, keys past the query masked). Every row bitwise vs the one-token BiasB."""
import ttnn
from ink_biasb import BiasB


class BiasBM:
    def __init__(self, mesh):
        self.mesh = mesh
        self.bb = BiasB(mesh)
        g = mesh.compute_with_storage_grid_size()
        self.pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        self._pt2 = {}

    def pt2(self, pt):
        """S63: the table as [1, 1, TBL / 32, 32 * 32] bf16 RM (2 KB pages of 32 rows) for the local window gather."""
        e = self._pt2.get(id(pt))
        if e is None:
            import torch
            t = ttnn.to_torch(pt).reshape(-1, 32)
            assert t.shape[0] % 32 == 0
            e = (ttnn.from_torch(t.reshape(1, 1, t.shape[0] // 32, 1024).contiguous(), dtype=ttnn.bfloat16,
                                 layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh), pt)
            self._pt2[id(pt)] = e
        return e[0]

    def build(self, y, pt, idx, nslots, NKV, NG, s0, rnorm, M, out=None, cores_per_token=None, pos=None, nrt=None, row0=0):
        """pos / nrt (S63, the decode's AttD chunk skip): pos = the LAST token's position (p + M - 1, device int tensor):
        only the slot tiles 0 .. min(pos // 32, nrt - 1) + the sink tile are built for every token (the tokens' own
        causal masks are in their idx rows); the other tiles stay unwritten, as in the decode (only for AttD-M with the
        same skip). Masked slots all gather the same table row, a DRAM hotspot: the skip avoids most of them."""
        NH = NKV * NG
        nt = nslots // 32
        cpt = cores_per_token or min(nt, len(self.pool) // M, 32)
        while nt % cpt:
            cpt -= 1
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, NKV * 32, nslots]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                                 self.mesh, ttnn.L1_MEMORY_CONFIG)
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        parts = []
        p2 = self.pt2(pt)
        crs_all = None
        for t in range(M):
            k, c, ios, o1 = self.bb.build(None, y, pt, idx, nslots, NH, s0, rnorm=rnorm, cores=self.pool[t * cpt:(t + 1) * cpt],
                                          pos=pos, nrt=nrt)
            k[0].kernel_source = k[0].kernel_source.replace("biasb_reader.cpp", "biasbm_reader.cpp")
            k[0].defines = list(k[0].defines) + [("BBM_T", str(t))] + ([("BBM_YT", str(row0 + t))] if row0 else [])
            k[0].compile_time_args = list(k[0].compile_time_args) + acc(p2)
            rr = ttnn.RuntimeArgs()
            for cc in self.pool[t * cpt:(t + 1) * cpt]:
                a_ = list(k[0].runtime_args[cc.x][cc.y])
                rr[cc.x][cc.y] = (a_ + [0, 0])[:14] + [p2.buffer_address()]
            k[0].runtime_args = rr
            k[1].kernel_source = k[1].kernel_source.replace("biasb_writer.cpp", "biasbm_writer.cpp")
            k[1].compile_time_args = [nt, NH, NG, t] + acc(out)
            rw = ttnn.RuntimeArgs()
            for cc in self.pool[t * cpt:(t + 1) * cpt]:
                rw[cc.x][cc.y] = [out.buffer_address()]
            k[1].runtime_args = rw
            from ink_crs import rect_crs
            c = list(c) + [ttnn.CBDescriptor(total_size=12 * 2048, core_ranges=rect_crs(self.pool[t * cpt:(t + 1) * cpt]), format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=26, data_format=ttnn.bfloat16, page_size=2048)])]
            parts.append((k, c, [x for x in ios if x is not o1] + [out, p2]))
        return parts, out

    def __call__(self, *a, **kw):
        from ink_hnorm import launch
        parts, out = self.build(*a, **kw)
        launch(parts)
        return out
