"""bsfp4 S92: KVNCMF, the FUSED local k / v step of a verify pass for S streams x R tokens (R <= 13, S x R <= 32): per job
(k: L2 clip, v: RMS) the 4-tap conv from the stream's row buffer E_s (Conv4M's deferred commit: history = old E rows
c..c+2, c = cidx_s), the bf16 rounding, the head norm, the cache rows at pos_s + r and the new E_s rows, in ONE program
(kernels/kvncmf_*). Replaces Conv4M + KVNCMP (two programs, 2M cores per job at M rows). The compute is the decode kvnc's
packed sequence (KVNC_PACK) per packed tile of 4 tokens of one (stream, head); every cache row and E row is meant to be
bitwise the Conv4M + KVNCMP result (= the decode). Each core owns whole (stream, head) pairs, so the in-place E is
race-free. (Not ink2's older M-row KVNCM in ink_kvncm.py.)

jobs: dicts with x ([1,1,rows,*] bf16, stream-major rows xrow + s*R + r), xp0 (first page), xrow, taps (T0..T3),
mode ("l2" | "rms"), p, nh, win, streams = [(E_s, cidx_s, cache_s, pos_s)], ncores (optional).
build() -> [(kernels, cbs, ios)] parts for ink_hnorm.launch (co-scheduling with the q norm / bias)."""
import os
import struct

import torch
import ttnn

KDIR = os.environ.get("INK_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels"))


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class KVNCMF:
    def __init__(self, mesh, hd=128):
        self.mesh, self.hd = mesh, hd
        self.ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)

    def tpack(self, taps, nh):
        """[1,1,nh*4*32,32] fp32: tile h*4 + i, row 4c + k (k = 0..3) = tap i of channel tile h*4 + c (static: built once)."""
        if not hasattr(self, "_tp"):
            self._tp = {}
        key = tuple(id(t) for t in taps) + (nh,)
        e = self._tp.get(key)
        if e is None:
            def pack(rows):
                out = torch.zeros(nh * 4, 32, 32)
                for h in range(nh):
                    for i in range(4):
                        for c in range(4):
                            out[h * 4 + i, 4 * c:4 * c + 4] = rows[i][(h * 4 + c) * 32:(h * 4 + c) * 32 + 32]
                return out.reshape(1, 1, nh * 4 * 32, 32)
            ndev = len(ttnn.get_device_tensors(taps[0])) if taps[0].storage_type() == ttnn.StorageType.DEVICE else 1
            if ndev > 1:   # ink2 S106: on the mesh the taps are per card (attention by heads): one packed table per card
                per = [pack([ttnn.to_torch(ttnn.get_device_tensors(t)[d]).float().reshape(-1)[:nh * self.hd] for t in taps])
                       for d in range(ndev)]
                e = (ttnn.from_torch(torch.cat(per, 0), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                     mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)), taps)
            else:
                rows = [ttnn.to_torch(t).float().reshape(-1)[:nh * self.hd] for t in taps]
                e = (ttnn.from_torch(pack(rows), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh), taps)
            self._tp[key] = e
        return e[0]

    def build(self, jobs, R, pool):
        assert 1 <= R and R + 3 <= 16
        from ink_crs import rect_crs
        F32, B16 = ttnn.float32, ttnn.bfloat16
        acc = lambda *ts: [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]  # noqa: E731
        NQ = (R + 3) // 4
        parts, pi = [], 0
        self.ncores = 0
        # S104: pairs per core from the whole pool (all jobs' (stream, head) pairs must fit; per-card heads x streams on the
        # mesh), at most INK_KVF_CPJ cores per job and 8 pairs per core
        tot = sum(len(j["streams"]) * j["nh"] for j in jobs)
        pmin = max(1, -(-tot // len(pool)))
        assert pmin <= 8, f"kvncmf: {tot} (stream, head) pairs do not fit {len(pool)} cores x 8"
        for j in jobs:
            S, nh = len(j["streams"]), j["nh"]
            assert S <= 8 and S * R <= 32
            # S93: rows at or past 32 (the v rows at xrow = M = 32 of 8x4) start in that row tile; a job's rows in one tile
            xrow, xp0 = j.get("xrow", 0), j["xp0"]
            if xrow >= 32:
                xp0 += (xrow // 32) * (int(j["x"].padded_shape[-1]) // 32)
                xrow %= 32
            assert xrow + S * R <= 32, "kvncmf: a job's rows must lie in one row tile"
            pairs = [(s, h) for s in range(S) for h in range(nh)]
            nc = min(j.get("ncores") or min(len(pairs), int(__import__("os").environ.get("INK_KVF_CPJ", "32"))), len(pairs))
            per = max(-(-len(pairs) // nc), pmin)
            assert per <= 8
            nc = -(-len(pairs) // per)
            cores = pool[pi:pi + nc]
            assert len(cores) == nc, "kvncmf core pool too small"
            pi += nc
            self.ncores += nc
            crs = rect_crs(cores)
            E0, ci0, ca0, po0 = j["streams"][0]
            t0, t1, t2, t3 = j["taps"]
            tpk = self.tpack(j["taps"], nh)
            rr, rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            srd = [a for (E, ci, _, _) in j["streams"] for a in (E.buffer_address(), ci.buffer_address())]
            swr = [a for (E, _, ca, po) in j["streams"] for a in (ca.buffer_address(), po.buffer_address(), E.buffer_address())]
            for i, c in enumerate(cores):
                mine = pairs[i * per:(i + 1) * per]
                enc = [(s << 8) | h for (s, h) in mine] + [0] * (8 - len(mine))
                rr[c.x][c.y] = [j["x"].buffer_address(), xp0, xrow, self.ones.buffer_address()] + \
                    [tpk.buffer_address(), 0, 0, 0] + [len(mine)] + enc + srd + [0] * (16 - len(srd))
                rw[c.x][c.y] = [len(mine)] + enc + swr + [0] * (24 - len(swr))
                rc[c.x][c.y] = [len(mine) * NQ]
            mode = 0 if j["mode"] == "l2" else 1
            ct = [1, mode, _bits(j["p"]), 0] if mode == 0 else [1, mode, _bits(1.0 / self.hd), _bits(j["p"])]
            c8 = ca0.dtype == ttnn.bfloat8_b   # ink2 S130: BF8 cache rows
            kd = lambda src, c_, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=f"{KDIR}/{src}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                compile_time_args=c_, runtime_args=rt, config=cfg, defines=[("HN_BF8", "1")] if c8 else [])
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
            utd = [ttnn.UnpackToDestMode.Default] * 64
            for i in (1, 2, 3, 4, 5, 6, 7, 12, 14):   # as the decode kvnc
                utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = utd
            kernels = [
                kd("kvncmf_reader.cpp", [R] + acc(j["x"], E0, ci0, tpk, self.ones), rr, ttnn.ReaderConfigDescriptor()),
                kd("kvncmf_writer.cpp", [R, ca0.shape[-2] // 32, j.get("win", 0)] + acc(ca0, po0, E0), rw, ttnn.WriterConfigDescriptor()),
                kd("kvncmf_compute.cpp", ct, rc, cc),
            ]
            cb = lambda i, n, fmt, page: ttnn.CBDescriptor(total_size=page * n, core_ranges=crs,  # noqa: E731
                                                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)])
            cbs = [cb(0, 1, B16, 2048)] + [cb(i, 1, F32, 4096) for i in range(1, 8)] + [
                cb(8, 1, B16, 2048), cb(10, 1, B16, 2048), cb(11, 1, F32, 4096), cb(12, 1, F32, 4096), cb(13, 1, F32, 4096),
                cb(14, 1, F32, 4096), (cb(16, 1, ttnn.bfloat8_b, 1088) if c8 else cb(16, 1, B16, 2048)), cb(19, 4, F32, 4096),
                cb(20, 4, B16, 2048), cb(21, 1, ttnn.uint32, 64), cb(22, 1, ttnn.uint32, 64)] + ([cb(23, 1, ttnn.uint32, 64)] if c8 else [])
            ios = [j["x"], self.ones, tpk] + [t for st in j["streams"] for t in st]
            parts.append((kernels, cbs, ios))
        return parts
