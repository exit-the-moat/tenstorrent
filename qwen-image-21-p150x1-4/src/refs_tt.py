# SPDX-License-Identifier: Apache-2.0
# loa-qi21: REFERENCE-IMAGE conditioning for the Qwen-Image 2.1 card port (A Ledger of Ash film, 29 Nov 2026).
# Follows diffusers' QwenImage21Pipeline (image=[...]) and transformer_qwenimage21.py:
#   * every condition image is resized once (calculate_dimensions(R*R, aspect), multiples of 32) and feeds
#     (a) the Qwen3-VL vision tower (alpha over white) -> merged tokens (one per 32x32 px) spliced into the prompt at the
#         <|image_pad|> slots + 3 deepstack features added to the hidden states after decoder layers 0, 1, 2;
#     (b) the VAE encoder (RGBA, argmax, (z - mean) / std) -> h/16 x w/16 latent tokens, which REPLACE the 4 latent
#         tokens of each vision slot in the DiT sequence (the encoder's hidden states at image slots are not used).
#   * the DiT prefix = text + condition images, modulated at t = 0, block-causal attention (text causal, each image
#     block bidirectional and sees everything before it); its K/V are cached; the target image attends to all of it.
#   * RoPE: text advances one position per token; an image block sits on frame = current position, h/w centred on 0,
#     then the position advances by max(h, w).
# Host side (CPU, fp32): image prep, vision tower, VAE encoder, all cached per (file sha256, size) on the NVMe.
import hashlib, itertools, json, math, os, time
import numpy as np, torch
from PIL import Image

MDIR = "/models/qwen-image-2.1"
CACHE = os.environ.get("QI21_REFCACHE", "/mnt/nvme/qi21/edit/refcache")
SYS = "Comprehend and analyze the provided prompt."
IMG_TOKEN = "<|image_pad|>"


def calc_dims(R, w, h):
    """diffusers calculate_dimensions(R*R, w/h): width, height at multiples of 32."""
    ratio = w / h
    width = math.sqrt(R * R * ratio); height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


class RefPrep:
    """Condition images -> (vision merged [n,4096], deepstack 3x[n,4096], grid (t,h,w), VAE latents [hw,64] normalised, size)."""

    def __init__(self, log=print, vae_mode="cpu", dev=None):
        from transformers import AutoProcessor
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from diffusers.image_processor import VaeImageProcessor
        from safetensors import safe_open
        t0 = time.time()
        self.log = log
        torch.set_num_threads(int(os.environ.get("QI21_PREP_THREADS", "6")))   # the host is shared with the other cards' jobs
        os.makedirs(CACHE, exist_ok=True)
        self.proc = AutoProcessor.from_pretrained(f"{MDIR}/processor")
        self.ip = VaeImageProcessor(vae_scale_factor=16, vae_latent_channels=64)
        self._vis = None; self._vae = None; self.vae_mode = vae_mode; self.dev = dev
        cfg = Qwen3VLConfig.from_pretrained(f"{MDIR}/text_encoder")
        self.vcfg = cfg.vision_config
        self._mk_vis = lambda: Qwen3VLVisionModel._from_config(self.vcfg, torch_dtype=torch.float32)
        self.vae_cfg = json.load(open(f"{MDIR}/vae/config.json"))
        self.mean = torch.tensor(self.vae_cfg["latents_mean"]).view(1, 64, 1, 1)
        self.std = torch.tensor(self.vae_cfg["latents_std"]).view(1, 64, 1, 1)
        log(f"RefPrep ready {time.time()-t0:.1f}s")

    # ---------------------------------------------------------------- lazy models (CPU fp32)
    def vis(self):
        if self._vis is None:
            from safetensors.torch import load_file
            t0 = time.time()
            m = self._mk_vis().eval()
            sd = {}
            d = f"{MDIR}/text_encoder"
            for f in sorted(os.listdir(d)):
                if f.endswith(".safetensors"):
                    for k, v in load_file(os.path.join(d, f)).items():
                        if k.startswith("model.visual."):
                            sd[k[len("model.visual."):]] = v.float()
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected and not [k for k in missing if "inv_freq" not in k], (missing, unexpected)
            self._vis = m
            self.log(f"vision tower loaded {time.time()-t0:.1f}s")
        return self._vis

    def vae(self):
        if self._vae is None:
            from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
            t0 = time.time()
            self._vae = AutoencoderKLQwenImage21.from_pretrained(MDIR, subfolder="vae", torch_dtype=torch.float32).eval()
            self.log(f"VAE (encoder) loaded {time.time()-t0:.1f}s")
        return self._vae

    # ---------------------------------------------------------------- one image
    def prep(self, path, R, need_vis=True):
        """Cache entry per (file sha256, size). Parts are filled independently: the VAE latents ("lat", CPU or card) and
        the vision tokens ("merged"/"deep", card VisTT or CPU). need_vis=False (queue prep without the card) fills only the
        VAE part; the card run adds the vision part (~1 s/ref) to the same entry."""
        raw = open(path, "rb").read()
        img = Image.open(path)
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        iw, ih = calc_dims(R, *img.size)
        key = hashlib.sha256(raw).hexdigest()[:24] + f"_{iw}x{ih}"
        cp = f"{CACHE}/{key}.pt"
        d = None
        if os.path.exists(cp):
            try:
                d = torch.load(cp)
            except Exception:
                d = None
        d = d or dict(path=path, sha=key, size=(iw, ih))
        changed = False; msg = []
        if need_vis and "merged" not in d:
            t0 = time.time()
            rs = self.ip.resize(img, width=iw, height=ih)          # diffusers image_processor.resize (lanczos), alpha over white
            white = Image.new("RGB", rs.size, (255, 255, 255)); white.paste(rs, mask=rs.getchannel("A"))
            pv = self.proc.image_processor(images=[white], return_tensors="pt")
            thw = pv["image_grid_thw"]
            assert int(thw.prod()) == (ih // 16) * (iw // 16), (thw, iw, ih)
            if getattr(self, "vis_tt", None) is not None:      # card (vis_tt.VisTT)
                merged, deep = self.vis_tt(pv["pixel_values"], thw); vdev = "card"
            else:
                with torch.no_grad():
                    o = self.vis()(pv["pixel_values"].float(), grid_thw=thw)
                merged = (o.pooler_output if not isinstance(o.pooler_output, (list, tuple)) else torch.cat(list(o.pooler_output))).float()
                deep = [x.float() for x in o.deepstack_features]; vdev = "cpu"
            d.update(grid=thw[0].tolist(), merged=merged.to(torch.bfloat16), deep=[t.to(torch.bfloat16) for t in deep], vis_s=round(time.time() - t0, 2), vis_dev=vdev)
            changed = True; msg.append(f"vision {d['vis_s']:.1f}s ({vdev})")
        if "lat" not in d:
            t1 = time.time()
            x = self.ip.preprocess(img, width=iw, height=ih).unsqueeze(2).float()
            with torch.no_grad():
                if getattr(self, "vae_enc_tt", None) is not None:
                    z = self.vae_enc_tt(x[:, :, 0]); edev = "card"
                else:
                    z = self.vae().encode(x).latent_dist.mode()[:, :, 0]; edev = "cpu"
            z = (z.float() - self.mean) / self.std
            d.update(lat=z.reshape(1, 64, -1).transpose(1, 2).contiguous()[0].to(torch.bfloat16), vae_s=round(time.time() - t1, 2), vae_dev=edev)
            changed = True; msg.append(f"vae {d['vae_s']:.1f}s ({edev})")
        if changed:
            torch.save(d, cp + f".tmp{os.getpid()}"); os.replace(cp + f".tmp{os.getpid()}", cp)
            self.log(f"ref {os.path.basename(path)} {iw}x{ih}: {', '.join(msg)} (cache {key})")
        return d


# -------------------------------------------------------------------- prompt with images (token ids, mRoPE positions)
def build_ids(tok, prompt, refs):
    """The ti2i template with one vision block per image, <|image_pad|> expanded to the image's slot count.
    Returns ids [L], image-pad mask [L] (bool), 3D positions [3, L] (Qwen3-VL get_rope_index)."""
    prompt = prompt or " "
    blocks = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    for i in range(2, len(refs) + 1):
        blocks += f" <image{i}><|vision_start|><|image_pad|><|vision_end|>"
    text = (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{blocks}{prompt}<|im_end|>\n<|im_start|>assistant\n")
    parts = text.split(IMG_TOKEN)
    assert len(parts) == len(refs) + 1
    exp = parts[0]
    for r, p in zip(refs, parts[1:]):
        exp += IMG_TOKEN * (int(np.prod(r["grid"])) // 4) + p
    ids = torch.tensor(tok(exp).input_ids)
    img_id = tok.convert_tokens_to_ids(IMG_TOKEN)
    ipm = ids == img_id
    # positions (transformers Qwen3VLModel.get_rope_index, image = grid (1, h/2, w/2) after the 2x2 merge)
    pos = []; cur = 0; gi = iter(refs)
    for is_img, grp in itertools.groupby(ipm.tolist()):
        n = len(list(grp))
        if not is_img:
            pos.append(torch.arange(n).view(1, -1).expand(3, -1) + cur); cur += n
        else:
            g = next(gi)["grid"]; gh, gw = g[1] // 2, g[2] // 2
            assert gh * gw == n, (gh, gw, n)
            t_ = torch.zeros(gh * gw, dtype=torch.long) + cur
            h_ = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1) + cur
            w_ = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1) + cur
            pos.append(torch.stack([t_, h_, w_])); cur += max(gh, gw)
    return ids, ipm, torch.cat(pos, 1)


def mrope_cos_sin(pos3, head_dim=128, theta=5000000.0, section=(24, 20, 20)):
    """Qwen3VLTextRotaryEmbedding with interleaved mRoPE: [1, 1, L, head_dim] cos / sin (bf16 like the model's x.dtype)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
    freqs = pos3[:, :, None].float() * inv[None, None, :]          # [3, L, 64]
    f = freqs[0].clone()
    for dim, off in ((1, 1), (2, 2)):
        idx = slice(off, section[dim] * 3, 3)
        f[..., idx] = freqs[dim][..., idx]
    emb = torch.cat([f, f], -1)
    return emb.cos().to(torch.bfloat16)[None, None], emb.sin().to(torch.bfloat16)[None, None]


def encode_refs(enc, prompt, refs):
    """Qwen3-VL text decoder on the card with the vision tokens spliced in and deepstack added after layers 0..2.
    enc: enc_tt.EncTT. Returns emb [1, L', 4096] bf16 (system tokens dropped, image slots included) and ipm [1, L']."""
    import ttnn
    dev = enc.dev
    ids, ipm, pos = build_ids(enc.tok, prompt, refs)
    L = ids.shape[0]
    tid = ttnn.from_torch(ids[None].to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    e = enc.enc.embed_tokens.forward(tid)
    x = ttnn.to_torch(ttnn.get_device_tensors(e)[0]).reshape(L, -1)[:, :4096].to(torch.bfloat16)
    ttnn.deallocate(e); ttnn.deallocate(tid)
    if len(refs):
        x[ipm] = torch.cat([r["merged"] for r in refs]).to(torch.bfloat16)
    up = lambda t: ttnn.from_torch(t.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    cos, sin = mrope_cos_sin(pos)
    pe = (up(cos), up(sin))
    h = up(x[None])
    deep = []
    if len(refs):
        for l in range(len(refs[0]["deep"])):
            dd = torch.zeros(L, 4096, dtype=torch.bfloat16); dd[ipm] = torch.cat([r["deep"][l] for r in refs]).to(torch.bfloat16)
            deep.append(up(dd[None]))
    last = len(enc.enc.layers) - 1
    for li, layer in enumerate(enc.enc.layers):
        h2 = layer.forward(h, attention_bias=None, pos_embeds=pe)
        ttnn.deallocate(h); h = h2
        if li < len(deep):
            h2 = ttnn.add(h, deep[li]); ttnn.deallocate(h); ttnn.deallocate(deep[li]); h = h2
    out = ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(1, L, -1)[:, :, :4096]
    for t in (h, *pe):
        ttnn.deallocate(t)
    return out[:, enc.drop:].to(torch.bfloat16), ipm[None, enc.drop:]


# -------------------------------------------------------------------- DiT joint prefix layout (host)
def joint_layout(ipm_vl, ref_shapes, target_hw):
    """ipm_vl: [L'] bool over the encoder sequence (after the system drop); ref_shapes: [(h, w)] latent sizes.
    Returns dict: text_idx (encoder rows that are text, in order), seq (list of ('t', k) / ('i', j) runs in the joint
    order), S (prefix length), pos3 [S, 3] RoPE positions, limit [S] (exclusive key end of each prefix query), frame
    (the target's frame position), img_rows (joint rows of each condition block)."""
    ipm = ipm_vl.tolist()
    S = 0; pos = []; limit = []; cur = 0; runs = []; bi = 0; img_rows = []; text_idx = []
    i = 0
    while i < len(ipm):
        if not ipm[i]:
            j = i
            while j < len(ipm) and not ipm[j]:
                j += 1
            n = j - i
            runs.append(("t", i, j)); text_idx.extend(range(i, j))
            pos.extend([[cur + k] * 3 for k in range(n)]); limit.extend(range(S + 1, S + n + 1))
            cur += n; S += n; i = j
        else:
            j = i
            while j < len(ipm) and ipm[j]:
                j += 1
            # consecutive slots could hold two images back to back: split by the slot counts of the shapes
            nslots = j - i
            while nslots > 0:
                h, w = ref_shapes[bi]; n = h * w
                assert n % 4 == 0 and n // 4 <= nslots, (h, w, nslots)
                runs.append(("i", bi, S, S + n)); img_rows.append((S, S + n))
                hh = torch.arange(-(h - h // 2), h // 2); ww = torch.arange(-(w - w // 2), w // 2)
                p = torch.stack([torch.full((h, w), cur), hh[:, None].expand(h, w), ww[None, :].expand(h, w)], -1).reshape(-1, 3)
                pos.extend(p.tolist()); limit.extend([S + n] * n)
                cur += max(h, w); S += n; nslots -= n // 4; bi += 1
            i = j
    assert bi == len(ref_shapes), (bi, len(ref_shapes))
    return dict(runs=runs, S=S, pos3=torch.tensor(pos, dtype=torch.long), limit=torch.tensor(limit, dtype=torch.long), frame=cur,
                text_idx=torch.tensor(text_idx, dtype=torch.long), img_rows=img_rows)


class HostProj:
    """txt_in (zero-centred RMSNorm, Linear, GELU tanh, Linear) and img_in (Linear 64 -> 4096) on the host in fp32."""

    def __init__(self):
        from safetensors import safe_open
        d = f"{MDIR}/transformer"; want = {"txt_in.text_norm.weight", "txt_in.in_layer.weight", "txt_in.out_layer.weight", "img_in.weight"}
        self.w = {}
        for f in sorted(os.listdir(d)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(d, f), "pt") as sf:
                    for k in sf.keys():
                        if k in want:
                            self.w[k] = sf.get_tensor(k).float()
        assert len(self.w) == 4, self.w.keys()

    def txt(self, e):
        e = e.float()
        e = e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + 1e-6) * (self.w["txt_in.text_norm.weight"] + 1)
        e = torch.nn.functional.gelu(e @ self.w["txt_in.in_layer.weight"].T, approximate="tanh")
        return e @ self.w["txt_in.out_layer.weight"].T

    def img(self, z):
        return z.float() @ self.w["img_in.weight"].T

    def joint(self, emb, ipm, refs):
        """emb [1, L', 4096], ipm [1, L'] -> dict(xj [S, 4096] fp32, pos3, limit, frame, S, lay)."""
        shapes = [(r["size"][1] // 16, r["size"][0] // 16) for r in refs]
        lay = joint_layout(ipm[0], shapes, None)
        xj = torch.empty(lay["S"], 4096)
        t = self.txt(emb[0][~ipm[0]])
        row = 0; ti = 0
        for run in lay["runs"]:
            if run[0] == "t":
                n = run[2] - run[1]; xj[row:row + n] = t[ti:ti + n]; ti += n; row += n
            else:
                bi, a, b = run[1], run[2], run[3]
                assert a == row
                xj[a:b] = self.img(refs[bi]["lat"]); row = b
        assert row == lay["S"] and ti == t.shape[0]
        return dict(xj=xj, pos3=lay["pos3"], limit=lay["limit"], frame=lay["frame"], S=lay["S"], lay=lay)
