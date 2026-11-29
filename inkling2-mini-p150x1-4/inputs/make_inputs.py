#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the small input files the Inkling scripts read from /out (run inside the container: ./run.sh python
/inputs/make_inputs.py). Prompt token ids only; nothing here comes from the weights.

  /out/spec/code{0,1,2}_640.pt   {"ids", "n_prompt"}: the three code prompts of the head-to-head (chat template,
                                 reasoning effort "none"); spec_run.py CASESET=c640, ink_plain.py, ink_ttft.py
  /out/golden/bf16/sky.pt        {"ids"} of the sky prompt, only if no full CPU golden exists there yet
  /out/golden/bf16/sky.json, long_window.json   the CPU reference records of the two gate prompts (ids, greedy text)
  /out/gsm60_ids.json            the first 60 GSM8K test questions as token ids (pft_ab.py, spec_run.py gsm, ms_run2.py)

The gates that compare against CPU logits (pf_gate.py, sky_flip.py, cpu_envelope.py) need the full goldens: run
inkling_ref.py with inputs/prompts_short.json and inputs/prompts_long.json (--out /out/golden/bf16), which overwrites
the sky.pt written here.
"""
import json, os, shutil
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs("/out/spec", exist_ok=True)
os.makedirs("/out/golden/bf16", exist_ok=True)
for name, d in json.load(open(os.path.join(HERE, "spec_prompts.json"))).items():
    torch.save({"ids": torch.tensor(d["ids"]), "n_prompt": d["n_prompt"]}, f"/out/spec/{name}.pt")
for f in ("sky.json", "long_window.json"):
    if not os.path.exists(f"/out/golden/bf16/{f}"):
        shutil.copy(os.path.join(HERE, f), f"/out/golden/bf16/{f}")
if not os.path.exists("/out/golden/bf16/sky.pt"):
    torch.save({"ids": torch.tensor(json.load(open(os.path.join(HERE, "sky.json")))["ids"])}, "/out/golden/bf16/sky.pt")
shutil.copy(os.path.join(HERE, "gsm60_ids.json"), "/out/gsm60_ids.json")
print("INPUTS_OK")
