# ref venv (transformers 5.24): the Qwen3-VL vision tower alone in fp32 on the gate cases' resized images, to tell the
# reference's bf16 noise from port error. -> /mnt/nvme/qi21/edit/ref/<case>_vis32.pt
import os, sys, torch
from safetensors.torch import load_file
from transformers import AutoProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from PIL import Image
torch.set_num_threads(6)
M = "/opt/llm/hf/qwen-image-2.1"
cfg = Qwen3VLConfig.from_pretrained(f"{M}/text_encoder")
m = Qwen3VLVisionModel._from_config(cfg.vision_config, dtype=torch.float32).eval()
sd = {}
for f in sorted(os.listdir(f"{M}/text_encoder")):
    if f.endswith(".safetensors"):
        sd.update({k[13:]: v.float() for k, v in load_file(f"{M}/text_encoder/{f}").items() if k.startswith("model.visual.")})
print(m.load_state_dict(sd, strict=False))
proc = AutoProcessor.from_pretrained(f"{M}/processor")
for case in sys.argv[1:]:
    d = torch.load(f"/mnt/nvme/qi21/edit/ref/{case}.pt", weights_only=False)
    out = []
    for a in d["input_images"]:
        im = Image.fromarray(a)
        if im.mode == "RGBA":
            w = Image.new("RGB", im.size, (255, 255, 255)); w.paste(im, mask=im.getchannel("A")); im = w
        pv = proc.image_processor(images=[im], return_tensors="pt")
        with torch.no_grad():
            o = m(pv["pixel_values"].float(), grid_thw=pv["image_grid_thw"])
        out.append(dict(merged=o.pooler_output.float(), deep=[f.float() for f in o.deepstack_features]))
    torch.save(out, f"/mnt/nvme/qi21/edit/ref/{case}_vis32.pt"); print(case, "ok", flush=True)
