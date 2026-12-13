"""Q4_RT8 (PB4b lever 2): one-core router top-k for one decode row.

Adapted from tt-kernels moe_decode/drama3/wrapper/moe_fused_decode.py (RouterTopK) with:
- default (softmax=False, sh9=False): kernels_rt8/router_topk.cpp -> raw top-k scores [1,1,1,k] bf16 TILE + ids uint16 RM
- Q4_RT8SM=1 (softmax=True, sh9=False): kernels_rt8/router_topk_sm.cpp + router_softmax_compute.cpp -> softmax weights [1,1,1,k] + ids
- Q4_SH9=1 (softmax=True, sh9=True): input [1,1,1,E+32] with col E = shared_expert_gate logit g -> weights [1,1,1,k+1]
  (cols 0..k-1 = softmax over top-k of cols 0..E-1, col k = sigmoid(g)) + ids [1,1,1,k+1] (ids[k] = E = 256).
"""
import os

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels_rt8")


class RouterTopK8:
    def __init__(self, mesh, E=256, k=8, core=(0, 0), softmax=False, sh9=False):
        assert E % 32 == 0 and k + int(sh9) <= 16
        assert not sh9 or softmax, "sh9 requires softmax=True"
        self.mesh, self.E, self.k = mesh, E, k
        self.softmax = bool(softmax)
        self.sh9 = bool(sh9)
        c = ttnn.CoreCoord(*core)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
        self.core = c
        if self.softmax:
            self.ones = ttnn.from_torch(
                torch.ones(32, 32, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )

    def __call__(self, scores):
        k_out = self.k + int(self.sh9)
        # PB4c fix: outputs allocated ONCE and reused so trace memory reuse never aliases them.
        if getattr(self, "_out", None) is None:
            mem = ttnn.DRAM_MEMORY_CONFIG if os.environ.get("RT8_MEM", "dram") == "dram" else ttnn.L1_MEMORY_CONFIG
            val = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, k_out]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, mem)
            idx = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, k_out]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, mem)
            self._out = (val, idx)
        val, idx = self._out
        nt = self.E // 32
        cb_fn = lambda i, n, fmt, page: ttnn.CBDescriptor(  # noqa: E731
            total_size=page * n,
            core_ranges=self.crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt, page_size=page)],
        )
        if not self.softmax:
            ct = [self.E, self.k]
            for t in (scores, val, idx):
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            rt = ttnn.RuntimeArgs()
            rt[self.core.x][self.core.y] = [scores.buffer_address(), val.buffer_address(), idx.buffer_address()]
            kern = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/router_topk.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.ReaderConfigDescriptor(),
            )
            cbs = [cb_fn(0, nt + 1, ttnn.bfloat16, 2048), cb_fn(1, 1, ttnn.bfloat16, 64)]
            ttnn.generic_op([scores, val, idx], ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs))
            return val, idx

        ct = [self.E, self.k, int(self.sh9)]
        for t in (scores, val, idx, self.ones):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        rt[self.core.x][self.core.y] = [scores.buffer_address(), val.buffer_address(), idx.buffer_address(), self.ones.buffer_address()]
        r_kern = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/router_topk_sm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        c_kern = ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/router_softmax_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs,
            compile_time_args=[int(self.sh9)],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )
        cbs = [
            cb_fn(0, 2, ttnn.bfloat16, 2048),
            cb_fn(1, 1, ttnn.bfloat16, 64),
            cb_fn(2, 1, ttnn.bfloat16, 2048),
            cb_fn(3, 1, ttnn.bfloat16, 2048),
            cb_fn(4, 1, ttnn.bfloat16, 2048),
            cb_fn(5, 1, ttnn.bfloat16, 2048),
            cb_fn(6, 1, ttnn.bfloat16, 2048),
            cb_fn(16, 1, ttnn.bfloat16, 2048),
        ]
        if self.sh9:
            cbs += [cb_fn(7, 1, ttnn.bfloat16, 2048), cb_fn(8, 1, ttnn.bfloat16, 2048)]
        ttnn.generic_op([scores, self.ones, val, idx], ttnn.ProgramDescriptor(kernels=[r_kern, c_kern], semaphores=[], cbs=cbs))
        return val, idx
