"""ink2: describe a set of cores as few rectangular CoreRanges (generic_op launch cost scales with the number of
ranges: 64 single-core ranges 27 us vs one rectangle 5.5 us; bsfp4 launch.py)."""
import ttnn


def rect_crs(cores):
    rows = {}
    for c in cores:
        rows.setdefault(c.y, set()).add(c.x)
    runs = []  # (x0, x1, y)
    for y in sorted(rows):
        xs = sorted(rows[y])
        s = p = xs[0]
        for x in xs[1:]:
            if x != p + 1:
                runs.append((s, p, y)); s = x
            p = x
        runs.append((s, p, y))
    rects = []  # [x0, x1, y0, y1]
    for x0, x1, y in runs:
        for r in rects:
            if r[0] == x0 and r[1] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects])
