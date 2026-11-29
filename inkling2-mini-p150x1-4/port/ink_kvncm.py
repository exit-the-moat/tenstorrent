"""bsfp4 S57: KVNCM, the fused local k / v step of the decode (ink_kvnc: short conv, bf16 rounding, per-head norm, cache
row write) for the M tokens of a verify pass, as Conv4M (static taps, deferred commit, bf16 out) + HNormM (rows =
(token, head), written straight into the cache at slot pos + t, (pos + t) % win on a ring). kvnc_compute's chain is
conv4_compute's chain + a bf16 pack + hnorm_compute's chain (no scale / mask), so every cache row is bitwise vs M
one-token KVNC steps. jobs: dicts as KVNC's (x = the M-row projection [1,1,M,*] bf16, xp0, taps, cache, pos, mode, p,
nh) + E (Conv4M row buffer) and win (0 = no wrap)."""
import ttnn
from ink_conv4m import Conv4M
from ink_hnormm import HNormM


class KVNCM:
    def __init__(self, mesh, hd=128):
        self.mesh, self.hd = mesh, hd
        self.cm, self.hm = Conv4M(mesh), HNormM(mesh)

    def __call__(self, jobs, cidx, M):
        """S57: two programs for all jobs (the convs, then the norms + cache writes), each job on its own cores."""
        from ink_hnorm import launch
        g = self.mesh.compute_with_storage_grid_size()
        pool = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(g.x * g.y)]
        parts, rs, pi = [], [], 0
        for j in jobs:
            k, c, ios, r = self.cm.build(j["x"], j["E"], cidx, j["taps"], M, out_dtype=ttnn.bfloat16, x_page0=j["xp0"],
                                         cores=pool[pi:pi + 24], x_row0=j.get("xrow", 0))
            pi += self.cm.ncores
            parts.append((k, c, ios))
            rs.append(r)
        launch(parts)
        parts, pi = [], 0
        split = 8
        for j, r in zip(jobs, rs):
            rows = HNormM.rows_by_token(M, j["nh"])
            k, c, uniq, _ = self.hm.build(j["mode"], r, j["p"], None, self.hd, rows, cores=pool[pi:pi + len(rows) * split],
                                          split=split, cache=(j["cache"], j["pos"], j.get("win", 0)))
            pi += len(rows) * split
            parts.append((k, c, uniq))
        launch(parts)
