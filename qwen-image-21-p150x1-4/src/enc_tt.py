# SPDX-License-Identifier: Apache-2.0
# img21: the Qwen-Image 2.1 prompt encoder on the card: Qwen3-VL-8B's text decoder (36 layers) through tt_dit's
# Qwen3VlTextEncoder, tapping the output of the last decoder layer BEFORE the final RMSNorm (what diffusers'
# QwenImage21Pipeline feeds the transformer), then dropping the system-prompt tokens. Text-only prompts: the three
# mRoPE axes carry the same position, so plain 1D positions are exact.
import json, os, time
import torch, ttnn
from safetensors.torch import load_file
from transformers import AutoTokenizer
from models.tt_dit.encoders.qwen3vl.model_qwen3vl import Qwen3VlTextEncoder, create_rope_tensors

SYS = "Comprehend and analyze the provided prompt."
T2I = f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"


class EncTT:
    def __init__(self, dev, mdir, log=print):
        t0 = time.time()
        self.dev = dev
        cfg = json.load(open(f"{mdir}/text_encoder/config.json"))["text_config"]
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(f"{mdir}/processor")
        self.drop = len(self.tok(f"<|im_start|>system\n{SYS}<|im_end|>\n").input_ids)
        self.enc = Qwen3VlTextEncoder(vocab_size=cfg["vocab_size"], hidden_size=cfg["hidden_size"], intermediate_size=cfg["intermediate_size"],
                                      hidden_act="silu", num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
                                      num_key_value_heads=cfg["num_key_value_heads"], rms_norm_eps=cfg["rms_norm_eps"], rope_theta=cfg["rope_theta"],
                                      mrope_section=cfg["rope_scaling"]["mrope_section"], activation_layers=[cfg["num_hidden_layers"] - 1],
                                      device=dev, parallel_config=None, ccl_manager=None)
        # loa-qi21: weights cached as tt_dit tensorbins on the NVMe (load / unload between job phases)
        self.wdir = os.environ.get("QI21_ENC_CACHE", "/mnt/nvme/qi21/edit/enc_bf16")
        if os.path.exists(self.wdir + "/DONE"):
            self.enc.load(self.wdir)
        else:
            sd = {}
            d = f"{mdir}/text_encoder"
            for f in sorted(os.listdir(d)):
                if f.endswith(".safetensors"):
                    for k, v in load_file(os.path.join(d, f)).items():
                        if k.startswith("model.language_model."):
                            sd[k[len("model.language_model."):]] = v
            self.enc.load_torch_state_dict(sd)
            del sd
            self.enc.save(self.wdir); open(self.wdir + "/DONE", "w").write("ok")
        self.loaded = True
        log(f"EncTT ready {time.time()-t0:.1f}s (drop {self.drop})")

    def __call__(self, prompt):
        ids = torch.tensor([self.tok(T2I.format(prompt or " ")).input_ids])
        L = ids.shape[1]
        cos, sin = create_rope_tensors(1, L, None, self.cfg["head_dim"], self.cfg["rope_theta"], self.cfg["rope_scaling"]["mrope_section"])
        f = lambda x: ttnn.from_torch(x.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        tid = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        out = self.enc.forward(tid, attention_mask=None, pos_embeds=(f(cos), f(sin)))[0]
        h = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape(1, L, -1)
        ttnn.deallocate(out)
        return h[:, self.drop:].to(torch.bfloat16)

    def unload(self):
        if self.loaded:
            self.enc.deallocate_weights(); self.loaded = False

    def reload(self):
        if not self.loaded:
            t0 = time.time(); self.enc.load(self.wdir); self.loaded = True
            return time.time() - t0
        return 0.0
