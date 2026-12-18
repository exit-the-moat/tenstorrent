# SPDX-License-Identifier: Apache-2.0
"""Minimal trace-safe 1x2 SP=2 persistent ping-pong all_gather_async manager for Blackhole p150a."""
from __future__ import annotations

import os
import torch
import ttnn


class Sp2CCL:
    def __init__(self, mesh_device, num_links: int | None = None, topology=ttnn.Topology.Linear):
        self.dev = mesh_device
        self.num_links = num_links if num_links is not None else int(os.environ.get("QI21_SP_LINKS", "2"))
        self.topology = topology
        self.mesh_axis = 1  # 1x2 mesh
        gs = mesh_device.compute_with_storage_grid_size()
        self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gs.x - 1, gs.y - 1))})
        # 2 sets x 2 semaphores for ping-pong (even count of all_gathers per step -> exact trace cycle!)
        self._sems = [ttnn.create_global_semaphore(mesh_device, self.cores, 0) for _ in range(4)]
        self._sem_idx = 0
        self._bufs = {}
        self._buf_idx = {}
        # Mandatory barrier so both devices finish zeroing global semaphores before any cross-device atomic-inc!
        ttnn.synchronize_device(mesh_device)

    def _next_sems(self):
        idx = self._sem_idx
        self._sem_idx = (idx + 1) % 2
        return self._sems[2 * idx : 2 * idx + 2]

    def _next_buf(self, shape, dim, dtype):
        key = (tuple(shape), dim, dtype)
        if key not in self._bufs:
            ttnn.synchronize_device(self.dev)
            out_shape = list(shape)
            out_shape[dim] *= self.dev.shape[self.mesh_axis]
            bufs = [
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(out_shape), dtype, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
                )
                for _ in range(2)
            ]
            ttnn.synchronize_device(self.dev)
            self._bufs[key] = bufs
            self._buf_idx[key] = 0
        idx = self._buf_idx[key]
        self._buf_idx[key] = (idx + 1) % 2
        return self._bufs[key][idx]

    def all_gather_persistent(self, tensor: ttnn.Tensor, dim: int = 2) -> ttnn.Tensor:
        pbuf = self._next_buf(tensor.shape, dim, tensor.get_dtype())
        sems = self._next_sems()
        return ttnn.experimental.all_gather_async(
            tensor,
            persistent_output_buffer=pbuf,
            barrier_semaphore=None,
            dim=dim,
            multi_device_global_semaphore=sems,
            num_links=self.num_links,
            topology=self.topology,
            cluster_axis=self.mesh_axis,
        )
