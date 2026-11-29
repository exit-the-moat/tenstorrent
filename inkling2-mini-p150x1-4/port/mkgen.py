"""mkgen: build ONE persistent program from several ops' existing programs (bsfp4, 24 Nov 2026).

Each op keeps its kernels and math unchanged. Its build() result (kernels, cbs, ios, sems) becomes a *phase*. The phases
may share cores (that is the point: a visit's small ops run back to back on the same cores, inside one launch).

What the generator does:
- per RISC role (reader = NCRISC, writer = BRISC, compute = TRISCs) it groups the cores by the sequence of op kernels they
  run, and writes one kernel source per group: every op kernel goes into its own namespace (`mkpN`), `kernel_main`
  becomes `mkpN::run()`, and the generated `kernel_main` calls the phases in order.
- compile-time args: concatenated per group; each phase reads `get_compile_time_arg_val(CT0 + i)` (CT0 per namespace).
- runtime args: concatenated per core, each phase's block padded to a fixed length per group (RT0 per namespace, so
  every core of a group has the same layout). A sync block (relays, below) follows the phase blocks.
- CB ids: every phase gets its own compacted id range (order preserved, so `for (c = cb_x; c <= cb_t3; c++)` loops
  stay valid). The CB descriptors are re-indexed in place; the sources are rewritten through `MKCB(old)` (declared
  `cb_*` / `CB_*` constants, `CircularBuffer(<int>)`, per-kernel fixups). A checker refuses any CB-API call that still
  has a raw integer CB argument. `unpack_to_dest_mode` is composed over the new ids.
- semaphore ids: literal `get_semaphore(<int>)` of a phase goes through `MKSEM(old)` (per-phase map); the descriptors
  are rebuilt as one per id (union of cores). Ids used by the hooks (wait / signal args) are chosen by the caller.
- phase order: the ops' own hooks (`wait=(sem, count)`, `signal=(sem, cores)`). To keep the signal lists short (a
  signal list costs 2 runtime args per consumer core and one NOC atomic each), `chain_sync()` gives each transition a
  relay: every producer core bumps one coordinator semaphore (signal=(S_AGG, [coord])); the coordinator's writer waits
  for all producers and multicasts S_GO = 1 to the consumer rectangles; the consumers wait for (S_GO, 1).
- checks: one compute config for all phases (except unpack_to_dest_mode), <= 64 CB ids, <= 16 semaphore ids, runtime
  args <= 341 per core and kernel, L1 CB bytes per core reported (and refused above `l1_budget`).

Usage (see `p1_probe.py`):
    ph = [Phase("hnorm", *hn.build(..., signal=...)), Phase("sgate", *sg.build(..., wait=..., signal=...)), ...]
    prog = persist(ph, relays, kdir_out)       # -> (ProgramDescriptor, io tensors)
    ttnn.generic_op(prog.ios, prog.desc)
"""
import hashlib
import os
import re

import ttnn

NUM_CB = 64
NUM_SEM = 16
MAX_RT = 341

# per-kernel source fixups (file basename -> [(old, new)]): literal CB ids the generic rewrite cannot see
FIXUPS = {
    # b[] is filled by CB id and read with literal indices b[1]..b[7]: index by the id relative to cb_x (old id 0)
    "conv4r_reader.cpp": [("b[c] = CircularBuffer(c).get_write_ptr();", "b[c - cb_x] = CircularBuffer(c).get_write_ptr();")],
    "ares4_compute.cpp": [("NORM ? 24 : cb_c", "NORM ? MKCB(24) : cb_c"),     # CB ids inside ternaries
                          ("SPLITK ? 26 : CC", "SPLITK ? MKCB(26) : CC")],
}

# CB-taking compute / dataflow APIs and the argument positions that are CB ids (None = all)
CB_API = {"cb_wait_front": (0,), "cb_pop_front": (0,), "cb_reserve_back": (0,), "cb_push_back": (0,),
          "copy_tile": (0,), "copy_tile_to_dst_init_short": (0,), "copy_tile_init": (0,), "pack_tile": (1,),
          "matmul_tiles": (0, 1), "matmul_init": (0, 1), "mm_init": (0, 1, 2), "mm_init_short": (0, 1),
          "compute_kernel_hw_startup": None, "binary_op_init_common": None, "pack_reconfig_data_format": None,
          "reconfig_data_format": None, "reconfig_data_format_srca": None, "reconfig_data_format_srcb": None,
          "unpack_reconfig_data_format": None, "add_tiles": (0, 1), "mul_tiles": (0, 1), "sub_tiles": (0, 1),
          "add_tiles_init": (0, 1), "mul_tiles_init": (0, 1), "sub_tiles_init": (0, 1), "get_local_cb_interface": (0,),
          "get_tile_size": (0,), "transpose_wh_tile": (0,), "tilize_init": (0,), "untilize_init": (0,),
          "mul_reuse_dest_init": (0,), "mul_reuse_dest_tiles": (0,), "binary_dest_reuse_tiles_init": (0,),
          "binary_dest_reuse_tiles": (0,),
          "pack_to": (0,), "zero_cb": (0,)}   # local helpers: ARes4 pack_to(cb, dst), conv4r zero_cb(cb, bytes)
# calls with integer arguments that are known not to take CB ids (SFPU / dst-register ops and plain helpers)
NONCB_RE = re.compile(r"(_tile|_tile_init|tile_regs_\w+|copy_dest_values\w*|sfpu_\w+|_unary_tile\w*)$")
# names that look like CB APIs: an unknown one with an integer argument is refused (it may be a CB id)
CBISH_RE = re.compile(r"(init|reconfig|pack|cb|Circular|reuse)", re.I)


class Phase:
    """one op's program: kernels, CBs, io tensors, semaphores (as a build() returns them)."""

    def __init__(self, name, kernels, cbs, ios, sems=None):
        self.name, self.kernels, self.cbs, self.ios, self.sems = name, list(kernels), list(cbs), list(ios), list(sems or [])


def _cores(crs):
    out = []
    for r in crs.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                out.append((x, y))
    return out


def _rt(kd, x, y):
    try:
        return list(kd.runtime_args[x][y])
    except (IndexError, KeyError):
        return []


def _role(cfg):
    n = type(cfg).__name__
    if n.startswith("Reader"):
        return "r"
    if n.startswith("Writer"):
        return "w"
    if n.startswith("Compute"):
        return "c"
    raise ValueError(f"mkgen: unsupported kernel config {n} (only Reader/Writer/ComputeConfigDescriptor)")


def _crs(cores):
    """cores [(x, y)] -> CoreRangeSet of row runs merged into rectangles (as ink_crs.rect_crs)."""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, set()).add(x)
    runs = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        s = p = xs[0]
        for x in xs[1:]:
            if x != p + 1:
                runs.append((s, p, y)); s = x
            p = x
        runs.append((s, p, y))
    rects = []
    for x0, x1, y in runs:
        for r in rects:
            if r[0] == x0 and r[1] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects]), rects


def _split_args(s):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch in "([{<":
            d += 1
        elif ch in ")]}>":
            d -= 1
        if ch == "," and d == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _calls(src):
    """yield (name, args_start, args_end, [(arg_start, arg_end)]) for every call of a CB_API name."""
    for m in re.finditer(r"\b(\w+)\s*(?:<[^;()]*>)?\s*\(", src):
        if m.group(1) not in CB_API:
            continue
        i, d, spans, a0 = m.end(), 1, [], m.end()
        while i < len(src) and d:
            ch = src[i]
            if ch in "([{":
                d += 1
            elif ch in ")]}":
                d -= 1
            if (ch == "," and d == 1) or d == 0:
                spans.append((a0, i)); a0 = i + 1
            i += 1
        yield m.group(1), spans


def map_cb_literals(src):
    """integer literals at the CB positions of CB_API calls -> MKCB(n)."""
    reps = []
    for name, spans in _calls(src):
        pos = CB_API[name]
        for k, (a, b) in enumerate(spans):
            if (pos is None or k in pos) and re.fullmatch(r"\s*\d+u?\s*", src[a:b]):
                reps.append((a, b, "MKCB(" + src[a:b].strip().rstrip("u") + ")"))
    for a, b, r in sorted(reps, reverse=True):
        src = src[:a] + r + src[b:]
    return src


def check_cb_literals(src, fname):
    """raise if a CB-taking API call still has a raw integer CB argument."""
    bad = []
    for m in re.finditer(r"\b(\w+)\s*(?:<[^;()]*>)?\s*\(", src):
        name = m.group(1)
        known = name in CB_API
        if name in ("MKCB", "MKSEM") or (not known and not (CBISH_RE.search(name) and not NONCB_RE.search(name))):
            continue
        i, d = m.end(), 1
        while i < len(src) and d:
            d += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        args = _split_args(src[m.end():i - 1])
        pos = CB_API[name] if known else None
        for k, a in enumerate(args):
            if (pos is None or k in pos) and re.fullmatch(r"\d+u?", a):
                line = src.count("\n", 0, m.start()) + 1
                bad.append(f"{fname}:{line}: {name}(... {a} ...)" + ("" if known else "  [unknown CB-like API: add it "
                                                                         "to CB_API or NONCB_RE]"))
    for m in re.finditer(r"CircularBuffer\(\s*(\d+)\s*\)", src):
        bad.append(f"{fname}: CircularBuffer({m.group(1)})")
    for m in re.finditer(r"\bCircularBuffer\s+([^;()]*\w\s*[({][^;]*);", src):
        for d in re.finditer(r"\b(\w+)\s*[({]\s*(\d+)\s*[)}]", m.group(1)):
            if d.group(1) not in ("MKCB", "MKSEM"):
                bad.append(f"{fname}: CircularBuffer {d.group(1)}({d.group(2)})")
    if bad:
        raise ValueError("mkgen: raw CB ids left (add a FIXUPS entry):\n  " + "\n  ".join(bad))


def hoist_ckernel(src):
    """move top-level `namespace ckernel...{}` blocks (custom SFPU functions, called through ckernel::sfpu::FN by
    the LLK macros) out of the phase namespace: -> (src without them, global code with the same #if context)."""
    lines = src.split("\n")
    out, hoist, stack, i = [], [], [], 0
    while i < len(lines):
        ln = lines[i]
        t = ln.strip()
        if t.startswith("#if"):
            stack.append([t, False])
        elif t.startswith("#else") and stack:
            stack[-1][1] = True
        elif t.startswith("#endif") and stack:
            stack.pop()
        if t.startswith("namespace ckernel"):
            d, j, blk = 0, i, []
            while True:
                blk.append(lines[j])
                d += lines[j].count("{") - lines[j].count("}")
                if d == 0 and "{" in "".join(blk):
                    break
                j += 1
            ctx = []
            for c, el in stack:
                if not el:
                    ctx.append(c)
                elif c.startswith("#ifdef"):
                    ctx.append("#ifndef" + c[6:])
                elif c.startswith("#ifndef"):
                    ctx.append("#ifdef" + c[7:])
                else:
                    ctx.append("#if !(" + c[3:].strip() + ")")
            hoist.append("\n".join(ctx + blk + ["#endif"] * len(ctx)))
            i = j + 1
            continue
        out.append(ln)
        i += 1
    return "\n".join(out), ("\n".join(hoist) + "\n") if hoist else ""


_PH_CACHE = {}


def phaseify_src(path, ns, ct0, rt0, cbmap, semmap, defines):
    """-> (includes [str], code str) of one op kernel as namespace `ns` (memoised: a model builds the same phases at
    every visit of every step)."""
    key = (path, os.path.getmtime(path), ns, ct0, rt0, tuple(sorted(cbmap.items())), tuple(sorted(semmap.items())),
           tuple(defines), os.environ.get("MK_ZONES", ""))
    r = _PH_CACHE.get(key)
    if r is None:
        r = _PH_CACHE[key] = _phaseify_src(path, ns, ct0, rt0, cbmap, semmap, defines)
    return r[0][:], r[1]


def _phaseify_src(path, ns, ct0, rt0, cbmap, semmap, defines):
    src = open(path).read()
    for a, b in FIXUPS.get(os.path.basename(path), []):
        if a not in src:
            raise ValueError(f"mkgen: fixup {a!r} not found in {path}")
        src = src.replace(a, b)
    kdir = os.path.dirname(os.path.abspath(path))
    incs = []

    def inc(m):
        name = m.group(2)
        if m.group(1) == '"' and os.path.exists(os.path.join(kdir, name)):
            name_abs = os.path.join(kdir, name)
            incs.append(f'#include "{name_abs}"')
        else:
            incs.append(m.group(0).strip())
        return ""
    src = re.sub(r'^\s*#\s*include\s+([<"])([^>"]+)[>"].*$', inc, src, flags=re.M)
    assert src.count("void kernel_main()") == 1, f"{path}: kernel_main count"
    src = src.replace("void kernel_main()", "inline void run()", 1)
    src, hoisted = hoist_ckernel(src)

    def cta(m):   # absolute offsets (next_compile_time_args_offset) already include CT0
        i, d = m.end(), 1
        while d:
            d += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        return m.group(0) if "next_compile_time_args_offset" in src[m.end():i - 1] else m.group(0) + "CT0 + "
    src = re.sub(r"get_compile_time_arg_val\(", cta, src)
    src = re.sub(r"get_arg_val<(\w+)>\(", r"get_arg_val<\1>(RT0 + ", src)
    src = re.sub(r"get_arg_addr\(", "get_arg_addr(RT0 + ", src)
    assert "get_common_arg" not in src, f"{path}: common runtime args are not supported"

    def ta(m):
        e = m.group(1)
        return m.group(0) if "next_compile_time_args_offset" in e else f"TensorAccessorArgs<CT0 + ({e})>()"
    src = re.sub(r"TensorAccessorArgs<([^<>]+)>\(\)", ta, src)
    # CB ids: declared constants cb_* / CB_* = <int>, then CircularBuffer(<int>)
    src = re.sub(r"\b((?:cb|CB)_\w+)\s*=\s*(\d+)\b", lambda m: f"{m.group(1)} = MKCB({m.group(2)})", src)
    src = re.sub(r"CircularBuffer\(\s*(\d+)\s*\)", lambda m: f"CircularBuffer(MKCB({m.group(1)}))", src)
    # declarations: CircularBuffer a(cb_x), b(25), c{7};
    src = re.sub(r"\bCircularBuffer\s+([^;()]*\w\s*[({][^;]*);",
                 lambda m: "CircularBuffer " + re.sub(r"\b(\w+)\s*([({])\s*(\d+)\s*([)}])", r"\1\2MKCB(\3)\4", m.group(1)) + ";", src)
    src = re.sub(r"get_semaphore\(\s*(\d+)\s*\)", lambda m: f"get_semaphore(MKSEM({m.group(1)}))", src)
    for nm in sorted(set(re.findall(r"get_semaphore\(\s*([A-Za-z_]\w*)\s*\)", src))):   # constexpr NAME = <int>
        src, n_ = re.subn(r"\b(constexpr\s+uint32_t\s+" + nm + r")\s*=\s*(\d+)\s*;", r"\1 = MKSEM(\2);", src)
        assert n_ <= 1, f"{path}: semaphore constant {nm} defined {n_} times"
    src = map_cb_literals(src)
    check_cb_literals(src, os.path.basename(path))
    macros = sorted(set(re.findall(r"^\s*#\s*define\s+(\w+)", src, flags=re.M)))
    cbm = ", ".join(str(cbmap.get(i, 63)) for i in range(NUM_CB))
    smm = ", ".join(str(semmap.get(i, 15)) for i in range(NUM_SEM))
    head = "".join(f"#define {k} {v}\n" for k, v in defines)
    tail = "".join(f"#undef {k}\n" for k, _ in defines) + "".join(f"#undef {m}\n" for m in macros)
    code = (f"// ---- phase {ns}: {os.path.basename(path)}\n{head}{hoisted}namespace {ns} {{\n"
            f"constexpr uint32_t CT0 = {ct0}, RT0 = {rt0};\n"
            f"constexpr uint32_t MKCB_MAP[{NUM_CB}] = {{{cbm}}};\n"
            f"constexpr uint32_t MKCB(uint32_t x) {{ return MKCB_MAP[x]; }}\n"
            f"constexpr uint32_t MKSEM_MAP[{NUM_SEM}] = {{{smm}}};\n"
            f"constexpr uint32_t MKSEM(uint32_t x) {{ return MKSEM_MAP[x]; }}\n"
            f"{src}\n}}  // namespace {ns}\n{tail}")
    return incs, code


RELAY_SRC = r"""
// mkgen relay (writer RISC of a transition's coordinator): wait for every producer core's bump of S_AGG, then make
// S_GO EXACTLY 1 on every consumer core (some ops wait with noc_semaphore_wait == count, e.g. ARes4's writer): the
// coordinator sets its own copy locally, the other cores get one increment each (MK_RELAY_UNI, single cores) or a
// multicast set of the value 1 (args: flag, s_agg, count, s_go, nrect, then per rect x0 y0 x1 y1 ndest loopback in
// NOC0 coordinates). Cores that are not the coordinator have flag 0.
template <uint32_t A>
inline void mk_relay() {
    if (get_arg_val<uint32_t>(A) == 0) return;
    volatile tt_l1_ptr uint32_t* agg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(A + 1)));
    noc_semaphore_wait_min(agg, get_arg_val<uint32_t>(A + 2));
    const uint32_t go = get_semaphore(get_arg_val<uint32_t>(A + 3));
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go) = 1;   // own copy (and the multicast source value)
    const uint32_t sx = my_x[noc_index], sy = my_y[noc_index];
    const uint32_t nr = get_arg_val<uint32_t>(A + 4);
    for (uint32_t r = 0; r < nr; r++) {
        const uint32_t b = A + 5 + 6 * r;
        uint32_t x0 = get_arg_val<uint32_t>(b), y0 = get_arg_val<uint32_t>(b + 1);
        uint32_t x1 = get_arg_val<uint32_t>(b + 2), y1 = get_arg_val<uint32_t>(b + 3);
        const uint32_t nd = get_arg_val<uint32_t>(b + 4), lb = get_arg_val<uint32_t>(b + 5);
#ifdef MK_RELAY_UNI   // unicast relay: one increment per consumer core other than this one (0 -> 1)
        for (uint32_t y = y0; y <= y1; y++)
            for (uint32_t x = x0; x <= x1; x++)
                if (x != sx || y != sy) noc_semaphore_inc(get_noc_addr(x, y, go), 1);
        (void)nd; (void)lb;
        continue;
#endif
        if (nd == 1 && x0 == x1 && y0 == y1) {   // single core: plain increment (0 -> 1), or nothing if it is this core
            if (x0 != sx || y0 != sy) noc_semaphore_inc(get_noc_addr(x0, y0, go), 1);
            continue;
        }
        if (noc_index == 1) { uint32_t t = x0; x0 = x1; x1 = t; t = y0; y0 = y1; y1 = t; }
        const uint64_t dst = get_noc_multicast_addr(x0, y0, x1, y1, go);
        if (lb) {
            noc_semaphore_set_multicast_loopback_src(go, dst, nd);
        } else {
            noc_semaphore_set_multicast(go, dst, nd);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
"""
RELAY_NR = 8
RELAY_LEN = 5 + 6 * RELAY_NR   # up to RELAY_NR consumer rectangles


def _noc_rects(mesh, cores):
    """logical cores -> rectangles [x0, x1, y0, y1] that are also contiguous in NOC coordinates (a multicast rectangle
    must not span the non-Tensix columns: on Blackhole logical x 6 -> 7 is NOC x 7 -> 10)."""
    _, rects = _crs(cores)
    nx = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)).x  # noqa: E731
    ny = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)).y  # noqa: E731
    out = []
    for x0, x1, y0, y1 in rects:
        xs = [x0]
        for x in range(x0 + 1, x1 + 1):
            if nx(x, y0) != nx(x - 1, y0) + 1:
                xs.append(x)
        xs.append(x1 + 1)
        ys = [y0]
        for y in range(y0 + 1, y1 + 1):
            if ny(x0, y) != ny(x0, y - 1) + 1:
                ys.append(y)
        ys.append(y1 + 1)
        for i in range(len(xs) - 1):
            for k in range(len(ys) - 1):
                out.append([xs[i], xs[i + 1] - 1, ys[k], ys[k + 1] - 1])
    return out


class Persist:
    def __init__(self, desc, ios, info):
        self.desc, self.ios, self.info = desc, ios, info

    def launch(self):
        """ttnn.generic_op with the kernel-config ring check made explicit: a merged program carries every phase's
        binaries; tt-metal refuses it when one core's config (binaries + runtime args + CB / semaphore config) exceeds
        the ring, and launches serialize when the ring cannot hold two programs (P1: +16 us per 5-op chain at the default
        worker_l1, gone at 1250 KB)."""
        try:
            ttnn.generic_op(self.ios, self.desc)
        except RuntimeError as e:
            m = re.search(r"Program size \((\d+)\) too large for kernel config buffer \((\d+)\)", str(e))
            if not m:
                raise
            raise RuntimeError(f"mkgen: merged program needs {m.group(1)} B of kernel config per core, the ring holds "
                               f"{m.group(2)} B: open the device with a smaller worker_l1_size (the ring grows by the "
                               f"difference; keep it >= 2x the program for pipelined launches) or split the phases") from e


def persist(phases, relays, out_dir, mesh, l1_budget=1_300_000, verbose=True, relay_mode=None):
    relay_mode = relay_mode or os.environ.get("MK_RELAY", "mc")   # "mc" multicast set, "uni" one increment per core
    """phases: [Phase] in execution order; relays: [(phase index p, coord (x, y), s_agg, n_producers, s_go,
    consumer cores [(x, y)])]: the relay after phase p on the coordinator's writer. -> Persist."""
    os.makedirs(out_dir, exist_ok=True)
    P = len(phases)
    # ---- CB id maps (compacted, order preserved) and L1 per core
    cbmaps, nxt = [], 0
    l1 = {}
    for p, ph in enumerate(phases):
        used = sorted({f.buffer_index for cb in ph.cbs for f in cb.format_descriptors})
        if os.environ.get("MK_CBID", "0") == "1":   # debug: identity CB map (only valid without id clashes)
            m = {o: o for o in used}
            nxt = max(nxt, max(used) + 1)
        else:
            m = {o: nxt + i for i, o in enumerate(used)}
            nxt += len(used)
        cbmaps.append(m)
        for cb in ph.cbs:
            for xy in _cores(cb.core_ranges):
                l1[xy] = l1.get(xy, 0) + cb.total_size
    if nxt > NUM_CB:
        raise ValueError(f"mkgen: {nxt} CB ids > {NUM_CB}")
    l1max = max(l1.values()) if l1 else 0
    if l1max > l1_budget:
        raise ValueError(f"mkgen: L1 CB bytes {l1max} > budget {l1_budget} on {max(l1, key=l1.get)}")
    # ---- semaphore maps: hook ids (declared by the ops with ids >= 3 by convention: wait sems) keep their id when the
    # caller reserved them; literal internal ids (0..2 ARes4, 0 rtx) get fresh ids per phase
    reserved = set()
    for r in relays:
        reserved |= {r[2], r[4]}
    sem_cores = {}   # new id -> set of cores
    semmaps, free = [], [i for i in range(NUM_SEM) if i not in reserved]
    for p, ph in enumerate(phases):
        m = {}
        for sd in ph.sems:
            if sd.id in reserved:
                sem_cores.setdefault(sd.id, set()).update(_cores(sd.core_ranges))
                continue
            if sd.id not in m:
                if not free:
                    raise ValueError("mkgen: out of semaphore ids")
                m[sd.id] = free.pop(0)
            sem_cores.setdefault(m[sd.id], set()).update(_cores(sd.core_ranges))
        semmaps.append(m)
    for r in relays:   # S_AGG on the coordinator, S_GO on the consumers and the coordinator
        sem_cores.setdefault(r[2], set()).add(tuple(r[1]))
        sem_cores.setdefault(r[4], set()).update([tuple(r[1])] + [tuple(c) for c in r[5]])
    # ---- re-index the CBs in place, compose unpack_to_dest_mode
    cbs = []
    for p, ph in enumerate(phases):
        for cb in ph.cbs:
            for f in cb.format_descriptors:
                f.buffer_index = cbmaps[p][f.buffer_index]
            cbs.append(cb)
    # ---- per role: core -> per phase kernel index
    roles = {"r": {}, "w": {}, "c": {}}
    cc0, utd = None, [ttnn.UnpackToDestMode.Default] * NUM_CB
    for p, ph in enumerate(phases):
        for ki, kd in enumerate(ph.kernels):
            ro = _role(kd.config)
            if ro == "c":
                c = kd.config
                key = (str(c.math_fidelity), c.fp32_dest_acc_en, c.math_approx_mode, c.dst_full_sync_en, c.bfp8_pack_precise)
                if cc0 is None:
                    cc0 = (key, c)
                elif key != cc0[0]:
                    raise ValueError(f"mkgen: phase {ph.name} compute config {key} != {cc0[0]}")
                u = list(c.unpack_to_dest_mode)
                for o, n in cbmaps[p].items():
                    if o < len(u):
                        utd[n] = u[o]
            for xy in _cores(kd.core_ranges):
                d = roles[ro].setdefault(xy, [None] * P)
                assert d[p] is None, f"mkgen: two {ro} kernels of phase {ph.name} on {xy}"
                d[p] = ki
    relay_at = {}   # (phase, coord) -> relay index
    for i, r in enumerate(relays):
        relay_at[(r[0], tuple(r[1]))] = i
    kernels, info = [], []
    for ro, cmap in roles.items():
        groups = {}
        for xy, sig in cmap.items():
            groups.setdefault(tuple(sig), []).append(xy)
        for sig, cores in groups.items():
            used = [p for p in range(P) if sig[p] is not None]
            # fixed block lengths per phase over the group's cores
            ct, ct0s, rt0s, blk = [], {}, {}, {}
            for p in used:
                kd = phases[p].kernels[sig[p]]
                ct0s[p] = len(ct)
                ct += list(kd.compile_time_args)
                blk[p] = max(len(_rt(kd, x, y)) for x, y in cores)
            off = 0
            for p in used:
                rt0s[p] = off
                off += blk[p]
            sync0 = off
            nrelay = len([p for p in used if any(r[0] == p for r in relays)]) if ro == "w" else 0
            relay_slots = {}
            if ro == "w":
                for p in used:
                    if any(r[0] == p for r in relays):
                        relay_slots[p] = len(relay_slots)
            rtlen = sync0 + RELAY_LEN * len(relay_slots)
            if rtlen > MAX_RT:
                raise ValueError(f"mkgen: {rtlen} runtime args > {MAX_RT} ({ro}, phases {used})")
            # source
            incs, codes = [], []
            for p in used:
                kd = phases[p].kernels[sig[p]]
                dfs = [(k, v) for k, v in kd.defines]
                i_, c_ = phaseify_src(kd.kernel_source, f"mkp{p}", ct0s[p], rt0s[p], cbmaps[p], semmaps[p], dfs)
                incs += [x for x in i_ if x not in incs]
                codes.append(c_)
            zones = os.environ.get("MK_ZONES", "0") == "1"   # device-profiler zone per phase (and relay) per RISC
            zs = os.environ.get("MK_ZSALT", "")   # the profiler hashes zone locations to 16 bits: a salt resolves collisions
            main = ["void kernel_main() {"]
            for p in used:
                main.append(f'    {{ DeviceZoneScopedN("MKP{p}{zs}"); mkp{p}::run(); }}' if zones else f"    mkp{p}::run();")
                if p in relay_slots:
                    r_ = f"mk_relay<{sync0 + RELAY_LEN * relay_slots[p]}>();"
                    main.append(f'    {{ DeviceZoneScopedN("MKR{p}{zs}"); {r_} }}' if zones else f"    {r_}")
            main.append("}")
            if zones:
                incs = incs + ['#include "tools/profiler/kernel_profiler.hpp"']
            body = "// SPDX-License-Identifier: Apache-2.0\n// generated by megakernel/mkgen.py: " + \
                " -> ".join(phases[p].name for p in used) + f" ({ro})\n#include <cstdint>\n" + "\n".join(incs) + "\n" + \
                (("#define MK_RELAY_UNI 1\n" if relay_mode == "uni" else "") + RELAY_SRC if relay_slots else "") + \
                "\n".join(codes) + "\n" + "\n".join(main) + "\n"
            h = hashlib.sha1(body.encode()).hexdigest()[:12]
            path = os.path.join(out_dir, f"mk_{ro}_{h}.cpp")
            if not os.path.exists(path):
                with open(path, "w") as f:
                    f.write(body)
            # runtime args
            rta = ttnn.RuntimeArgs()
            for x, y in cores:
                a = []
                for p in used:
                    b = _rt(phases[p].kernels[sig[p]], x, y)
                    a += b + [0] * (blk[p] - len(b))
                for p, s in sorted(relay_slots.items(), key=lambda t: t[1]):
                    ri = relay_at.get((p, (x, y)))
                    if ri is None:
                        a += [0] * RELAY_LEN
                        continue
                    _, coord, s_agg, npro, s_go, cons = relays[ri]
                    rects = _noc_rects(mesh, [tuple(c) for c in cons])
                    assert len(rects) <= RELAY_NR, f"mkgen: relay: {len(rects)} consumer rectangles > {RELAY_NR}"
                    rb = [1, s_agg, npro, s_go, len(rects)]
                    for x0, x1, y0, y1 in rects:
                        n0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
                        n1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
                        nd = (x1 - x0 + 1) * (y1 - y0 + 1)
                        lb = int(x0 <= coord[0] <= x1 and y0 <= coord[1] <= y1)
                        rb += [n0.x, n0.y, n1.x, n1.y, nd, lb]
                    a += rb + [0] * (RELAY_LEN - len(rb))
                rta[x][y] = a
            crs, _ = _crs(cores)
            cfg = phases[used[0]].kernels[sig[used[0]]].config
            if ro == "c":
                cfg = ttnn.ComputeConfigDescriptor(math_fidelity=cc0[1].math_fidelity, fp32_dest_acc_en=cc0[1].fp32_dest_acc_en,
                                                   math_approx_mode=cc0[1].math_approx_mode)
                cfg.unpack_to_dest_mode = utd
            kernels.append(ttnn.KernelDescriptor(kernel_source=path, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                                 core_ranges=crs, compile_time_args=ct, runtime_args=rta, config=cfg))
            info.append((ro, [phases[p].name for p in used], len(cores), rtlen, os.path.basename(path)))
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_crs(sorted(cs))[0], initial_value=0) for i, cs in sorted(sem_cores.items())]
    uniq = []
    for ph in phases:
        for t in ph.ios:
            if all(t is not u for u in uniq):
                uniq.append(t)
    if verbose:
        print(f"MKGEN {P} phases, {nxt} CB ids, {len(sems)} semaphores, L1 CB max {l1max} B, {len(kernels)} kernels", flush=True)
        for i_ in info:
            print("MKGEN   ", i_, flush=True)
    return Persist(ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs), uniq,
                   dict(cb_ids=nxt, l1max=l1max, kernels=info, semmaps=semmaps, cbmaps=cbmaps))
