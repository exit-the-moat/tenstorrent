"""Build a MiniMax H3 request bundle on the host: the official diffusers modular pipeline (0.43) runs the text
encoding (layer-streamed Qwen3-VL), the packed layout, the noise draw and the timestep plan; a stub transformer
records every denoiser call and stops the pipeline before the first real forward would be needed.

The bundle holds everything the denoiser loop needs (card or CPU reference), so the card process never loads
the text encoder or the pipeline.

Usage: python h3_prep.py --prompt-file p.txt --out bundle.pt [--height 768 --width 1344 --frames 124 --steps 50
       --seed 0 --image first.png]
"""
import argparse
import os
import sys
import time

import torch
from accelerate import init_empty_weights

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h3_common import H3_DIR  # noqa: E402
from h3_te_stream import attach_card_te, attach_card_vae_encoder, attach_card_vision, build_streamed_te  # noqa: E402


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image", default=None, help="first frame (fl2va)")
    ap.add_argument("--te-dtype", default="fp32")
    ap.add_argument("--refs", default=None, help="ref2va: comma-separated reference images, in label order")
    ap.add_argument("--ref-short-edge", type=int, default=None, help="override reference_image_short_edge (default 2048)")
    ap.add_argument("--video-shift", type=float, default=None)
    ap.add_argument("--audio-shift", type=float, default=None)
    ap.add_argument("--venc-card", action="store_true", help="reference VAE encode on the card (device 2)")
    ap.add_argument("--vit-card", action="store_true", help="run the 27 vision blocks on the card (device 2)")
    ap.add_argument("--te-card", action="store_true", help="run the 50 conditioner layers on the card (device 2)")
    ap.add_argument("--embeds", default=None, help="reuse prompt embeds from an earlier bundle (same prompt)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("H3_THREADS", "8")))

    from diffusers import ModularPipeline
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    prompt = open(args.prompt_file).read().strip()
    t0 = time.time()
    pipe = ModularPipeline.from_pretrained(H3_DIR, **({"workflow": "ref2va"} if args.refs else {}))
    names = ["tokenizer", "processor", "scheduler", "audio_scheduler"]
    if args.image or args.refs:
        names.append("vae")
    if args.refs:
        names.append("audio_vae")
    if args.ref_short_edge:
        pipe.register_to_config(reference_image_short_edge=args.ref_short_edge)
    pipe.load_components(names=names, dtype=torch.float32)

    te_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.te_dtype]
    te = build_streamed_te(dtype=te_dtype, with_visual=bool(args.image or args.refs))
    if args.venc_card and getattr(pipe, "vae", None) is not None:
        attach_card_vae_encoder(pipe.vae, tag="venc_" + os.path.splitext(os.path.basename(args.out))[0])
    if args.vit_card:
        attach_card_vision(te, tag="vit_" + os.path.splitext(os.path.basename(args.out))[0])
    if args.te_card:
        attach_card_te(te, tag="te_" + os.path.splitext(os.path.basename(args.out))[0])
    if args.embeds:
        cached = torch.load(args.embeds)["prompt_embeds"]

        def fake_model(**kw):
            class O:
                pass
            o = O()
            o.hidden_states = [None] * 50 + [cached]
            return o
        te.model.forward = fake_model

    cfg = MiniMaxH3Transformer3DModel.load_config(os.path.join(H3_DIR, "transformer"))
    with init_empty_weights():
        stub = MiniMaxH3Transformer3DModel.from_config(cfg)
    calls = []
    nsteps_eval = None

    def fwd(hidden_states, audio_hidden_states, encoder_hidden_states, timestep, timestep_indices, token_tags,
            position_ids, video_indices, audio_indices, text_indices, attention_kwargs=None, return_dict=True):
        rec = dict(timestep=timestep.clone(), timestep_indices=timestep_indices.clone())
        if not calls:
            rec.update(hidden_states=hidden_states.clone(), audio_hidden_states=audio_hidden_states.clone(),
                       encoder_hidden_states=encoder_hidden_states.clone(), token_tags=token_tags.clone(),
                       position_ids=position_ids.clone(), video_indices=video_indices.clone(),
                       audio_indices=audio_indices.clone(), text_indices=text_indices.clone())
        calls.append(rec)
        if len(calls) >= nsteps_eval:
            raise _Stop()
        return (torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states))

    stub.forward = fwd
    pipe.update_components(text_encoder=te, **({"transformer_ref": stub} if args.refs else {"transformer": stub}))
    type(pipe)._execution_device = property(lambda self: torch.device("cpu"))
    nsteps_eval = args.steps - 1
    kw = dict(prompt=prompt, num_frames=args.frames, num_inference_steps=args.steps,
              generator=torch.Generator("cpu").manual_seed(args.seed))
    if args.height:
        kw["height"] = args.height
        kw["width"] = args.width
    if args.image:
        from PIL import Image
        kw["image"] = Image.open(args.image).convert("RGB")
    if args.refs:
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
        kw["references"] = [MiniMaxH3ImageReference.from_file(p) for p in args.refs.split(",")]
    if args.video_shift:
        pipe.scheduler.set_shift(args.video_shift)
    if args.audio_shift:
        pipe.audio_scheduler.set_shift(args.audio_shift)
    t1 = time.time()
    try:
        pipe(**kw)
    except _Stop:
        pass
    t2 = time.time()
    # schedules (video shift 12, audio shift 3) for the loop
    vs = pipe.scheduler
    au = pipe.audio_scheduler
    vs.set_timesteps(args.steps)
    au.set_timesteps(args.steps)
    c0 = calls[0]
    n_video_rows = c0["hidden_states"].shape[1]
    bundle = dict(
        video_shift=float(pipe.scheduler.shift), audio_shift=float(pipe.audio_scheduler.shift),
        prompt=prompt, seed=args.seed, refs=args.refs, workflow="ref2va" if args.refs else ("fl2va" if args.image else "t2va"), steps=args.steps, frames=args.frames, image=args.image,
        prompt_embeds=c0["encoder_hidden_states"], latents=c0["hidden_states"][0], audio_latents=c0["audio_hidden_states"][0],
        token_tags=c0["token_tags"], position_ids=c0["position_ids"], video_indices=c0["video_indices"],
        audio_indices=c0["audio_indices"], text_indices=c0["text_indices"],
        plan=[(c["timestep"], c["timestep_indices"]) for c in calls],
        video_sigmas=vs.sigmas.clone(), audio_sigmas=au.sigmas.clone(),
        video_timesteps=vs.timesteps.clone(), audio_timesteps=au.timesteps.clone(),
        te_dtype=args.te_dtype, te_stats=dict(te._h3_stats), venc_stats=dict(getattr(getattr(pipe, "vae", None), "_h3_venc_stats", {}) or {}), t_setup=t1 - t0, t_pipe=t2 - t1,
    )
    # layout facts for unpatchify / decode
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        align_num_frames, resolve_canvas_size, video_latent_num_frames)
    if args.height:
        H, Wd = args.height, args.width
    elif args.image or args.refs:
        from PIL import Image
        im = Image.open(args.image or args.refs.split(",")[0])
        H, Wd = resolve_canvas_size(im.width, im.height, 32, 768, 768 * 1344)
    else:
        H, Wd = resolve_canvas_size(16, 9, 32, 768, 768 * 1344)
    nf = align_num_frames(args.frames, 17, 5)
    nlf = video_latent_num_frames(nf, 17, 5)
    n_target = nlf * (H // 32) * (Wd // 32)
    bundle.update(height=H, width=Wd, num_frames=nf, num_latent_frames=nlf, latent_height=H // 16, latent_width=Wd // 16,
                  num_condition_video_rows=n_video_rows - n_target, num_condition_audio_rows=0,
                  num_audio_latents=bundle["audio_latents"].shape[0] // 2)
    torch.save(bundle, args.out)
    print(f"PREP_DONE rows video={n_video_rows} audio={bundle['audio_latents'].shape} text={bundle['prompt_embeds'].shape} "
          f"seq={bundle['position_ids'].shape[0]} calls={len(calls)} setup {t1 - t0:.1f}s pipe {t2 - t1:.1f}s "
          f"te {te._h3_stats}", flush=True)


if __name__ == "__main__":
    main()
