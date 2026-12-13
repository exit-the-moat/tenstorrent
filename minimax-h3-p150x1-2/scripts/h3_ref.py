"""Block-streamed CPU reference of the MiniMax H3 transformer (diffusers 0.43 modules, weights per block).

- `RefH3(dtype)`: small modules resident, blocks loaded from the safetensors one at a time.
- `forward(bundle, latents, audio_latents, step, dump=...)`: same math as MiniMaxH3Transformer3DModel.forward.
  `dump` = set of block ids whose input/output hidden states are kept (for per-block PCC against the card).
- `adaln_tables(timesteps)`: the per-block AdaLN projections for a list of timestep values (the 13B AdaLN weights
  are streamed; the card never holds them).
"""
import os
import sys
import time

import torch
from accelerate import init_empty_weights

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import H3_DIR, StWeights, load_module  # noqa: E402

from diffusers.models.transformers.transformer_minimax_h3 import (  # noqa: E402
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3Transformer3DModel,
)

FP32_MODULES = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")


class RefH3:
    def __init__(self, dtype=torch.float32, blocks=None, dit="transformer"):
        self.dtype = dtype
        cfg = MiniMaxH3Transformer3DModel.load_config(os.path.join(H3_DIR, dit))
        with init_empty_weights(include_buffers=False):
            self.m = MiniMaxH3Transformer3DModel.from_config(cfg)
        self.m.eval()
        self.W = StWeights(dit)
        m = self.m
        for name in ("proj_in", "audio_proj_in", "context_embedder", "time_embedder", "token_refiner", "norm_out",
                     "proj_out", "audio_proj_out"):
            dt = torch.float32 if (name in FP32_MODULES or dtype == torch.float32) else dtype
            load_module(getattr(m, name), self.W.prefix(name + ".", dt))
        self.nblocks = len(m.transformer_blocks) if blocks is None else blocks
        self.timing = {}

    def block(self, i):
        b = self.m.transformer_blocks[i]
        load_module(b, self.W.prefix(f"transformer_blocks.{i}.", self.dtype))
        return b

    def free_block(self, i):
        self.m.transformer_blocks[i].to("meta")

    @torch.no_grad()
    def text_embeds(self, encoder_hidden_states):
        m = self.m
        x = m.context_embedder(encoder_hidden_states.to(next(m.context_embedder.parameters()).dtype))
        return m.token_refiner(x)

    @torch.no_grad()
    def temb(self, timestep):
        m = self.m
        t = m.time_proj(timestep)
        return m.time_embedder(t.to(torch.float32))

    @torch.no_grad()
    def forward(self, b, latents, audio_latents, step, dump=(), text_embeds=None, block_range=None, h_in=None):
        m = self.m
        timestep, timestep_indices = b["plan"][step]
        pos = b["position_ids"]
        rotary_emb = m.rope(pos)
        S = pos.shape[0]
        t0 = time.time()
        if h_in is None:
            video_embeds = m.proj_in(latents[None].to(torch.float32))
            audio_embeds = m.audio_proj_in(audio_latents[None].to(torch.float32))
            if text_embeds is None:
                text_embeds = self.text_embeds(b["prompt_embeds"])
            h = text_embeds.new_zeros((1, S, text_embeds.shape[-1]))
            h = h.index_copy(1, b["text_indices"], text_embeds)
            h = h.index_copy(1, b["video_indices"], video_embeds.to(text_embeds.dtype))
            h = h.index_copy(1, b["audio_indices"], audio_embeds.to(text_embeds.dtype))
        else:
            h = h_in
        temb = self.temb(timestep)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + b["token_tags"]
        dumps = {}
        lo, hi = block_range if block_range is not None else (0, self.nblocks)
        for i in range(lo, hi):
            blk = self.block(i)
            if i in dump:
                dumps[f"in{i}"] = h.clone()
            h = blk(h, temb.to(torch.float32), adaln_indices, rotary_emb)
            if i in dump:
                dumps[f"out{i}"] = h.clone()
            self.free_block(i)
        self.timing["blocks_s"] = time.time() - t0
        if block_range is not None and hi < self.nblocks:
            return h, dumps
        hs = m.norm_out(h, temb, timestep_indices).to(torch.float32)
        v = m.proj_out(hs).index_select(1, b["video_indices"])
        a = m.audio_proj_out(hs).index_select(1, b["audio_indices"])
        return (v[0], a[0]), dumps

    @torch.no_grad()
    def adaln_tables(self, timesteps, out_dtype=torch.bfloat16, blocks=None):
        """timesteps: 1-D float tensor of distinct values -> list over blocks of [len(t)*3, 6, hidden]."""
        temb = self.temb(timesteps.to(torch.float32))
        out = []
        for i in range(self.nblocks if blocks is None else blocks):
            ap = self.m.transformer_blocks[i].adaln_proj
            load_module(ap, self.W.prefix(f"transformer_blocks.{i}.adaln_proj.", torch.bfloat16))
            # same rounding as the reference: silu in fp32, cast to bf16, bf16 linear
            y = ap.linear(torch.nn.functional.silu(temb).to(torch.bfloat16))
            out.append(y.view(-1, 6, ap.hidden_size).to(out_dtype))
            ap.to("meta")
        return out

    @torch.no_grad()
    def norm_out_mod(self, timesteps):
        temb = self.temb(timesteps.to(torch.float32))
        lin = self.m.norm_out.linear
        shift, scale = lin(torch.nn.functional.silu(temb).to(next(lin.parameters()).dtype)).chunk(2, dim=-1)
        return shift, scale


def scheduler_step(x, v, sigma, sigma_next):
    """MiniMax H3 Euler (eta=0) 'blend' update in fp32: x0 = x + sigma*v; x_next = r*x + (1-r)*x0."""
    x = x.float()
    v = v.float()
    x0 = x + sigma * v
    r = sigma_next / sigma
    return r * x + (1.0 - r) * x0
