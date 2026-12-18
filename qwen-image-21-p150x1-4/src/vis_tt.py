# SPDX-License-Identifier: Apache-2.0
# loa-qi21: the Qwen3-VL vision tower (27 ViT blocks, width 1152, 16 heads x 72, 2D rotate-half RoPE, GELU-tanh MLP 4304,
# deepstack mergers after blocks 8/16/24 + the final 2x2 patch merger) on the p150a with ttnn, one image per call.
# The host runs only the patch embedding + the learned position embedding + the RoPE table, taken from the official
# transformers module itself (forward hook on block 0, then stop), so position interpolation follows the installed
# transformers exactly. Head dim 72 is padded to 96 inside the weights (zero columns / rows: exact); the 4304 MLP width
# is padded to 4320 (GELU(0) = 0: exact). RoPE = x * cos + (x @ R) * sin with R the 72-dim rotate-half matrix.
import math
import torch
import ttnn

HD, HDP = 72, 96


class _Stop(Exception):
    pass


class VisTT:
    def __init__(self, dev, vis, log=print):
        """vis: transformers Qwen3VLVisionModel (fp32, CPU, weights loaded)."""
        self.dev, self.vis = dev, vis
        c = vis.config
        self.H, self.D, self.F = c.num_heads, c.hidden_size, c.intermediate_size
        self.Fp = -(-self.F // 32) * 32
        self.cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                         fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_sdpa = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=False)
        g = dev.compute_with_storage_grid_size()
        self.pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(g.x, g.y), q_chunk_size=128, k_chunk_size=256, exp_approx_mode=False)
        up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        H, D = self.H, self.D
        self.blocks = []
        for b in vis.blocks:
            W = b.attn.qkv.weight.detach().float(); B = b.attn.qkv.bias.detach().float()        # [3D, D]
            W = W.reshape(3, H, HD, D); B = B.reshape(3, H, HD)
            Wp = torch.zeros(3, H, HDP, D); Wp[:, :, :HD] = W; Bp = torch.zeros(3, H, HDP); Bp[:, :, :HD] = B
            P = b.attn.proj.weight.detach().float().reshape(D, H, HD)                            # [D, H*HD]
            Pp = torch.zeros(D, H, HDP); Pp[:, :, :HD] = P
            f1 = b.mlp.linear_fc1.weight.detach().float(); f1b = b.mlp.linear_fc1.bias.detach().float()
            f1p = torch.zeros(self.Fp, D); f1p[:self.F] = f1; f1bp = torch.zeros(self.Fp); f1bp[:self.F] = f1b
            f2 = b.mlp.linear_fc2.weight.detach().float(); f2p = torch.zeros(D, self.Fp); f2p[:, :self.F] = f2
            self.blocks.append(dict(
                n1w=up(b.norm1.weight.detach().reshape(1, D)), n1b=up(b.norm1.bias.detach().reshape(1, D)),
                n2w=up(b.norm2.weight.detach().reshape(1, D)), n2b=up(b.norm2.bias.detach().reshape(1, D)),
                qkv=up(Wp.reshape(3 * H * HDP, D).T), qkvb=up(Bp.reshape(1, -1)),
                proj=up(Pp.reshape(D, H * HDP).T), projb=up(b.attn.proj.bias.detach().reshape(1, D)),
                fc1=up(f1p.T), fc1b=up(f1bp.reshape(1, -1)), fc2=up(f2p.T), fc2b=up(b.mlp.linear_fc2.bias.detach().reshape(1, D))))
        self.mergers = [self._merger(m) for m in vis.deepstack_merger_list]
        self.merger = self._merger(vis.merger)
        self.ds_idx = list(vis.deepstack_visual_indexes)
        R = torch.zeros(HDP, HDP)
        h = HD // 2
        for i in range(h):
            R[i + h, i] = -1.0      # rotate_half: out[:h] = -x[h:], out[h:] = x[:h]  (x @ R)
            R[i, i + h] = 1.0
        self.R = up(R)
        log(f"VisTT ready ({len(self.blocks)} blocks)")

    def _merger(self, m):
        up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        n = m.norm.weight.shape[0]
        return dict(post=m.use_postshuffle_norm, nw=up(m.norm.weight.detach().reshape(1, n)), nb=up(m.norm.bias.detach().reshape(1, n)),
                    fc1=up(m.linear_fc1.weight.detach().T), fc1b=up(m.linear_fc1.bias.detach().reshape(1, -1)),
                    fc2=up(m.linear_fc2.weight.detach().T), fc2b=up(m.linear_fc2.bias.detach().reshape(1, -1)), hs=m.hidden_size)

    def host_inputs(self, pixel_values, grid_thw):
        """Run the official module up to block 0: (patch embed + pos embed) [n, D] and RoPE (cos, sin) [n, 72]."""
        cap = {}
        def hook(mod, args, kwargs):
            cap["x"] = args[0] if args else kwargs["hidden_states"]
            cap["pe"] = kwargs.get("position_embeddings")
            raise _Stop()
        h = self.vis.blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.no_grad():
                self.vis(pixel_values.float(), grid_thw=grid_thw)
        except _Stop:
            pass
        finally:
            h.remove()
        return cap["x"].float(), cap["pe"]

    def merge(self, m, x, n):
        """x: [1, 1, n, D] -> [1, 1, n/4, out]."""
        if not m["post"]:
            x = ttnn.layer_norm(x, epsilon=1e-6, weight=m["nw"], bias=m["nb"], compute_kernel_config=self.cc)
        y = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (1, 1, n // 4, m["hs"]))
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
        if m["post"]:
            y = ttnn.layer_norm(y, epsilon=1e-6, weight=m["nw"], bias=m["nb"], compute_kernel_config=self.cc)
        y = ttnn.linear(y, m["fc1"], bias=m["fc1b"], compute_kernel_config=self.cc)
        y = ttnn.gelu(y, fast_and_approximate_mode=False)
        return ttnn.linear(y, m["fc2"], bias=m["fc2b"], compute_kernel_config=self.cc)

    def __call__(self, pixel_values, grid_thw):
        """One image. Returns merged [n/4, 4096] and deepstack [3 x [n/4, 4096]] (fp32 torch)."""
        x0, (cos, sin) = self.host_inputs(pixel_values, grid_thw)
        n, D, H = x0.shape[0], self.D, self.H
        dev = self.dev
        up = lambda t: ttnn.from_torch(t.contiguous().to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        # pad the patch sequence to a multiple of 256 (SDPA chunking, tile alignment); pad keys masked (bf4 0 / -inf), pad rows
        # dropped at the end (the 2x2 merge groups 4 consecutive patches, 256 keeps the real groups intact)
        n0 = n; n = -(-n0 // 256) * 256
        cp = torch.ones(n, HDP); sp = torch.zeros(n, HDP); cp[:n0, :HD] = cos.float(); sp[:n0, :HD] = sin.float()
        cos_d, sin_d = up(cp.reshape(1, 1, n, HDP).expand(1, H, n, HDP)), up(sp.reshape(1, 1, n, HDP).expand(1, H, n, HDP))
        xp = torch.zeros(n, D); xp[:n0] = x0
        x = up(xp.reshape(1, 1, n, D))
        mask = None
        if n != n0:
            mk = torch.zeros(1, 1, n, n); mk[..., n0:] = float("-inf")
            mask = ttnn.from_torch(mk.to(torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
        deep = []
        for li, b in enumerate(self.blocks):
            h = ttnn.layer_norm(x, epsilon=1e-6, weight=b["n1w"], bias=b["n1b"], compute_kernel_config=self.cc)
            qkv = ttnn.linear(h, b["qkv"], bias=b["qkvb"], compute_kernel_config=self.cc); ttnn.deallocate(h)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=H, num_kv_heads=H, transpose_k_heads=False)
            ttnn.deallocate(qkv)
            def rope(t):
                r = ttnn.matmul(t, self.R, compute_kernel_config=self.cc)
                o = ttnn.add(ttnn.multiply(t, cos_d), ttnn.multiply(r, sin_d)); ttnn.deallocate(r); ttnn.deallocate(t)
                return o
            q, k = rope(q), rope(k)
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=1.0 / math.sqrt(HD), program_config=self.pc,
                                                              compute_kernel_config=self.cc_sdpa)
            for t_ in (q, k, v): ttnn.deallocate(t_)
            o2 = ttnn.transformer.concatenate_heads(o); ttnn.deallocate(o)
            a = ttnn.linear(o2, b["proj"], bias=b["projb"], compute_kernel_config=self.cc); ttnn.deallocate(o2)
            x2 = ttnn.add(x, a); ttnn.deallocate(a); ttnn.deallocate(x); x = x2
            h = ttnn.layer_norm(x, epsilon=1e-6, weight=b["n2w"], bias=b["n2b"], compute_kernel_config=self.cc)
            f = ttnn.linear(h, b["fc1"], bias=b["fc1b"], compute_kernel_config=self.cc); ttnn.deallocate(h)
            f2 = self._gelu_tanh(f); ttnn.deallocate(f)
            m = ttnn.linear(f2, b["fc2"], bias=b["fc2b"], compute_kernel_config=self.cc); ttnn.deallocate(f2)
            x2 = ttnn.add(x, m); ttnn.deallocate(m); ttnn.deallocate(x); x = x2
            if li in self.ds_idx:
                deep.append(self.merge(self.mergers[self.ds_idx.index(li)], x, n))
        out = self.merge(self.merger, x, n)
        rd = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(n // 4, -1)[:n0 // 4]
        res = rd(out), [rd(d) for d in deep]
        if mask is not None: ttnn.deallocate(mask)
        for t_ in (x, out, cos_d, sin_d, *deep): ttnn.deallocate(t_)
        return res

    @staticmethod
    def _gelu_tanh(x):
        """GELU(approximate='tanh') = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
        x3 = ttnn.multiply(ttnn.multiply(x, x), x)
        inner = ttnn.multiply(ttnn.add(x, ttnn.multiply(x3, 0.044715)), math.sqrt(2 / math.pi))
        return ttnn.multiply(ttnn.multiply(x, 0.5), ttnn.add(ttnn.tanh(inner), 1.0))
