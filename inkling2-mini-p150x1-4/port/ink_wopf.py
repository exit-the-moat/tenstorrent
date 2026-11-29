"""ink2 INK_WOPF / INK_QPF: static attention projections streamed by the DRAM-core tensor prefetcher (recipe
the Drama 3 port's weight prefetcher, fish-drama3-p150 port10) into a global CB on the matmul cores' L1, so the
weight stream runs ahead during the programs before them.
Ring 72 = 8 DRAM banks x 9 receiver rows (cores (0..7, 0..8)): wo N = 2304 = 72 tiles (per_core_N 1, no padding);
wqm N = 6560 = 205 tiles -> 216 (per_core_N 3, zero tiles; the output keeps the padded width like dsk2's).
Second copy of every prefetched weight (ND-sharded [K, N/72] round robin over the banks: the same BF8 tiles).
One request per step = the weights of every visit in visit order (loop layers repeat); every _forward queues it
(captured into the trace with capture=True) and consumes it in order; any other order raises before it is queued.
Standalone wo (wopf_test.py): 17.9 us alone, 12.2 us exposed between 20 us busy programs, vs dsk2 23.1 / 22.3.
Env: INK_PF_GCB_KB (global CB per receiver core, default 160 with worker_l1 1350 KB; see the sweep in f102167)."""
import atexit
import math
import os

import torch
import ttnn
from ink_dsk import h2t, rep_kw

T, TILE_B = 32, 1088


class AttnPF:
    def __init__(self, dev, weights, order, ckc, rows=9):
        """weights: {(layer, key): device BF8 weight [.., K, N]}; order: [(layer, key), ...] = the consumption order of
        one step, or None: record it from one eager step (mm() returns None while recording: the caller takes its
        normal path), then finalize() builds the global CB and starts the prefetcher."""
        assert ttnn.experimental.is_tensor_prefetcher_supported(dev)
        self.dev, self.ckc = dev, ckc
        if os.environ.get("INK_PF_FID"):   # study only: e.g. LoFi (a precision change; HiFi2 = the default ckc)
            self.ckc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=getattr(ttnn.MathFidelity, os.environ["INK_PF_FID"]),
                                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        nb = dev.dram_grid_size().x
        ring = nb * rows
        self.gcb_kb = int(os.environ.get("INK_PF_GCB_KB", "256"))   # ink2 23 Nov: 256 (was 160): in0_block_w 2x, 13.69 -> 13.19 ms, GSM8K-60 58/60
        dram = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))})
        self.pw, self.cfg, self.n, cfgs = {}, {}, {}, {}
        self.cpar, self.cfgm = {}, {}
        for k, src in weights.items():
            K, N = int(src.shape[-2]), int(src.shape[-1])
            npad = math.ceil(N / T / ring) * ring * T
            if npad > N * float(os.environ.get("INK_PF_MAXPAD", "1.15")):   # e.g. TP shards: wkv 32 tiles -> 72: not worth it
                continue
            spec = ttnn.NdShardSpec(ttnn.Shape([K, npad // ring]), dram, ttnn.ShardOrientation.ROW_MAJOR,
                                    ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D)
            mcfg = ttnn.MemoryConfig(ttnn.BufferType.DRAM, spec)
            nd = dev.get_num_devices() if hasattr(dev, "get_num_devices") else 1
            parts = [ttnn.to_torch(t).float().reshape(K, N) for t in ttnn.get_device_tensors(src)] if nd > 1 else [h2t(src).float().reshape(K, N)]
            parts = [torch.nn.functional.pad(x, (0, npad - N)) if npad != N else x for x in parts]
            if nd > 1 and not all(torch.equal(parts[0], x) for x in parts[1:]):   # TP shards: one copy per card
                self.pw[k] = ttnn.from_torch(torch.stack([x.reshape(1, K, npad) for x in parts]), dtype=src.dtype, layout=ttnn.TILE_LAYOUT,
                                             device=dev, memory_config=mcfg, mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0))
            else:
                self.pw[k] = ttnn.from_torch(parts[0].reshape(1, 1, K, npad), dtype=src.dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                                             memory_config=mcfg, **rep_kw(dev))
            kt, pcn = K // T, npad // T // ring
            page = pcn * TILE_B
            ibw = max(b for b in range(1, kt + 1) if kt % b == 0 and 2 * b * page <= self.gcb_kb * 1024 and b * page <= 128 * 1024)
            key = (K, npad)
            self.cpar[k] = (nb, rows, ibw, pcn)   # bsfp4 S96: for the M-row variants (mm with x of > 32 rows)
            if key not in cfgs:
                cfgs[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=(nb, rows), in0_block_w=ibw, out_subblock_h=1,
                    out_subblock_w=max(s for s in (4, 3, 2, 1) if pcn % s == 0), out_block_h=1, out_block_w=pcn,
                    per_core_M=1, per_core_N=pcn, fuse_batch=True, fused_activation=None,
                    mcast_in0=True, gather_in0=False, hop_cores=ttnn.CoreRangeSet([]), num_global_cb_receivers=rows,
                    untilize_out=False, stream_in1=False)
            self.cfg[k], self.n[k] = cfgs[key], N
        self.rows, self.nb = rows, nb
        self.started, self.pos, self.recording, self.rec = False, None, order is None, []
        if order is not None:
            self._start(order)

    def finalize(self):
        assert self.recording and self.rec, "AttnPF.finalize: nothing recorded"
        self.recording = False
        self._start(self.rec)

    def _start(self, order):
        dev, rows, nb = self.dev, self.rows, self.nb
        self.order = [k for k in order if k in self.pw]
        b2r = [(b, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, s), ttnn.CoreCoord(b, s)) for s in range(rows)]))
               for b in range(nb)]
        self.gcb = ttnn.experimental.create_global_circular_buffer_for_matmul_1d(
            dev, [self.cfg[k] for k in self.order], [self.pw[k] for k in self.order], b2r, self.gcb_kb * 1024)
        self.req = [(self.pw[k], ttnn.experimental.tensor_prefetcher_block_count_for_matmul_1d(self.cfg[k], self.pw[k], self.gcb))
                    for k in self.order]
        ttnn.experimental.start_tensor_prefetcher(dev)
        self.started, self.pos = True, None
        atexit.register(self.stop)
        for name in ("close_device", "close_mesh_device"):
            close = getattr(ttnn, name)

            def closing(d, *a, _close=close, **kw):
                self.stop()
                return _close(d, *a, **kw)
            setattr(ttnn, name, closing)

    def queue_host(self):
        """INK_PF_AHEAD: one step's request from the host before its execute_trace (pipelined: steps ahead of the device),
        instead of the request captured in the trace (re-sent at each execute_trace)."""
        if self.started and os.environ.get("INK_PF_AHEAD", "0") == "1":
            m = int(os.environ.get("INK_PF_STEPS", "1"))   # steps per request (one request start per m steps)
            self._hq = getattr(self, "_hq", 0)
            if self._hq % m == 0:
                ttnn.experimental.queue_tensor_prefetcher_request(self.dev, self.req * m, global_cb=self.gcb, capture_into_trace=False)
            self._hq += 1

    def _cfg(self, k, mt):
        """bsfp4 S96: x of mt row tiles (e.g. the 8x4 kv2 pair: 2 M = 64 rows) takes the same weight stream with
        per_core_M = out_block_h = mt (each output row tile accumulates K in the same in0 blocks as the 1-tile config)."""
        if mt <= 1:
            return self.cfg[k]
        ck = (k, mt)
        if ck not in self.cfgm:
            nb, rows, ibw, pcn = self.cpar[k]
            self.cfgm[ck] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=(nb, rows), in0_block_w=ibw, out_subblock_h=1,
                out_subblock_w=max(s for s in (4, 3, 2, 1) if pcn % s == 0), out_block_h=mt, out_block_w=pcn,
                per_core_M=mt, per_core_N=pcn, fuse_batch=True, fused_activation=None,
                mcast_in0=True, gather_in0=False, hop_cores=ttnn.CoreRangeSet([]), num_global_cb_receivers=rows,
                untilize_out=False, stream_in1=False)
        return self.cfgm[ck]

    def has(self, l, key):
        return (l, key) in self.pw

    def queue(self, capture):
        if not self.started:
            return
        if capture and os.environ.get("INK_PF_AHEAD", "0") == "1":   # the host queues every replay's request itself (queue_host)
            assert self.pos in (None, len(self.order)), f"AttnPF: previous step consumed {self.pos} of {len(self.order)}"
            self.pos = 0
            return
        assert self.pos in (None, len(self.order)), f"AttnPF: previous step consumed {self.pos} of {len(self.order)}"
        ttnn.experimental.queue_tensor_prefetcher_request(self.dev, self.req, global_cb=self.gcb, capture_into_trace=capture)
        self.pos = 0

    def mm(self, x, l, key, dtype, exact_n=True, memory_config=None):
        k = (l, key)
        if not self.started:   # recording (rec_on: the record step) or not finalized yet: the caller's normal path
            if getattr(self, "rec_on", False):
                self.rec.append(k)
            return None
        assert self.pos is not None and self.order[self.pos] == k, (self.pos, k, self.order[self.pos] if self.pos is not None else None)
        self.pos += 1
        mc = {} if memory_config is None else {"memory_config": memory_config}
        o = ttnn.linear(x, self.pw[k], program_config=self._cfg(k, int(x.padded_shape[-2]) // T), global_cb=self.gcb,
                        compute_kernel_config=self.ckc, dtype=dtype, **mc)
        if exact_n and o.shape[-1] != self.n[k]:
            o = ttnn.slice(o, (0, 0, 0, 0), (1, 1, 1, self.n[k]))
        return o

    def stop(self):
        if self.started:
            self.started = False
            ttnn.experimental.stop_tensor_prefetcher(self.dev)
            ttnn.synchronize_device(self.dev)
