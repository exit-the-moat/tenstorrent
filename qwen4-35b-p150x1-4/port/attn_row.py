"""attn lane: device-position row writes for the decode state (kernels/attnrow/*).

KVRow: the new decode KV row of every KV head -> the ROW_MAJOR [V | K] cache at row p from the metadata row. Reads the
       k and v TILE rows directly, so the device needs no concat / to_layout before the write.
TRow:  one TILE row (raw-key ring / compressed-key cache) at row p from the metadata row.
Both are one-core, one-program generic ops and trace-safe: the row index never reaches the host (the kernel reads it
from the device metadata row), and the dst is a persistent buffer. The srcs are per-step intermediates, so the runtime
args (their addresses) are rebuilt per call; inside a trace the captured addresses are the ones the producing ops of
the same trace write to, so a replay reads the fresh row.
The meta tensor is the QSAStep.scal row (uint32 [1,1,1,32] ROW_MAJOR): word 3 = p, 4 = p % CR, 5 = p // CR.
"""
import os
import ttnn

KDIR = os.environ.get("ATTN_KDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "attnrow"))
_CR = None


def _crs():
    global _CR
    if _CR is None:
        _CR = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    return _CR


def _acc(*ts):
    return [a for t in ts for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _cbs(crs, specs):
    return [ttnn.CBDescriptor(total_size=n * page, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16,
                                                                          page_size=page)])
            for i, n, page in specs]


def _issue(kdir, kernel, crs, cbs, ct, args):
    # args is in the kernel's get_arg_val order; the accessor compile-time args must be listed in the same order.
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [t.buffer_address() for t in args]
    kd = ttnn.KernelDescriptor(kernel_source=f"{kdir}/{kernel}", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                               core_ranges=crs, compile_time_args=ct, runtime_args=rt,
                               config=ttnn.ReaderConfigDescriptor())
    ttnn.generic_op(list(args), ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs))


class KVRow:
    """k, v [1, NKV, 1, HD] TILE -> cache [slots, 1, T, 2*HD] ROW_MAJOR at row meta[MW]."""

    KERNEL = "kvrow_dm.cpp"

    def __init__(self, dev, kv, nkv=2, T=4096, slot=0, mw=3, nt=8):
        self.dst, self.crs = kv, _crs()
        self.ct = [nkv, T, slot, mw, nt]
        self.cbs = _cbs(self.crs, [(0, nkv, 2048), (1, 1, 128)])

    def __call__(self, k, v, meta):
        _issue(KDIR, self.KERNEL, self.crs, self.cbs, self.ct + _acc(k, v, self.dst, meta), [k, v, self.dst, meta])


class TRow:
    """src [1,1,1,WT*32] TILE (row 0) -> dst [1,1,rows,WT*32] TILE at row meta[MW]."""

    KERNEL = "trow_dm.cpp"

    def __init__(self, dev, dst, wt=4, mw=4):
        self.dst, self.crs = dst, _crs()
        self.ct = [wt, mw]
        self.cbs = _cbs(self.crs, [(0, wt, 128), (1, 1, 128)])

    def __call__(self, src, meta):
        _issue(KDIR, self.KERNEL, self.crs, self.cbs, self.ct + _acc(src, self.dst, meta), [src, self.dst, meta])
