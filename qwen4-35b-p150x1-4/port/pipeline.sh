#!/bin/bash
# flash1: model-agnostic bring-up pipeline for a qwen4_exp-family checkpoint on 2 x p150a (playbook steps 2.2 #2-#7).
# usage: MODEL=/opt/llm/hf/<dir> MODEL_NAME=<name> /opt/flash1/pipeline.sh <step>
#   check    config summary from config.json (flash_cfg), supported-feature check, disk estimate for the BF4 experts
#   convert  routed + MTP experts -> BF4 tiles (gu4, dn4) in 4 processes, then verify from disk
#   corpus   chat-formatted routing corpus with the model's own tokenizer / template
#   ref      CPU BF16 reference (golden logits + expert-hit counts for placement), vLLM nightly image, CPU only
#   refs     gate references on the cards: 8k C=1024 last logits (KL check), needle-only prefill logits (NIAH check)
#   probe    DRAM over the gate order at the default reserve (t_mem)
#   prompts  GSM8K 60 + MTP acceptance prompts with the model tokenizer / chat template (per-model FLASH_PROMPTS)
#   mtp      MTP draft acceptance: card capture -> CPU BF16 acceptance (t_mtpacc_cpu) + on-card acceptance (t_mtpcard)
#   gate     full dev gate with speculative decode (golden, KL, GSM8K 10, NIAH 32k 20/20)
# Per-model files live in /mnt/nvme/flash1/models/$MODEL_NAME (= /out/models/$MODEL_NAME in the containers); Flash-Next
# keeps its historical paths (/out/conv, /out/ref_c1, ...) when MODEL_NAME is unset.
set -e
cd /opt/flash1
MODEL=${MODEL:-/opt/llm/hf/qwen38-flash-next}
MODEL_NAME=${MODEL_NAME:-qwen38-flash-next}
if [ "$MODEL_NAME" = qwen38-flash-next ]; then OUTM=/out; HOSTM=/mnt/nvme/flash1; PROMPTS=/w; else OUTM=/out/models/$MODEL_NAME; HOSTM=/mnt/nvme/flash1/models/$MODEL_NAME; PROMPTS=/w/models/$MODEL_NAME; mkdir -p /opt/qwen4/models/$MODEL_NAME; fi
mkdir -p $HOSTM
ENVS="FLASH_PROMPTS=$PROMPTS FLASH_CONV=$OUTM/conv FLASH_TTCACHE_TP=$OUTM/ttcache_tp FLASH_COUNTS=$OUTM/ref_c1/counts.npy FLASH_REF=$OUTM"
export MODEL MODEL_NAME
step=$1
log=$HOSTM/pipeline_$step.log
case $step in
check)
  FLASH_MODEL=$MODEL python3 -c "
import sys; sys.path.insert(0, '/opt/qwen4/model')
import flash_cfg as C
print(C.summary())
assert C.MODEL_TYPE in C.MODEL_TYPES_OK, 'not a qwen4_exp-family model: see the playbook (case A / B)'
assert C.GATE_TYPE == 'sigmoid', 'GDN output gate is not sigmoid (flash_card patches the gate to sigmoid)'
per = (C.H * 2 * C.I + C.I * C.H) * 0.5 * 1.125     # BF4 + exponents, bytes per expert (approx.)
print(f'BF4 experts on disk: {per * C.E * (C.NL + C.MTP_LAYERS) / 1e9:.0f} GB (estimate)')
" | tee $log ;;
convert)
  dmesg --level=err | grep -c "I/O error" | sed "s/^/I\/O errors before: /" | tee $log
  NL=$(FLASH_MODEL=$MODEL python3 -c "import sys; sys.path.insert(0,'/opt/qwen4/model'); import flash_cfg as C; print(C.NL + C.MTP_LAYERS - 1)")
  q=$(( (NL + 1 + 3) / 4 ))
  for i in 0 1 2 3; do
    a=$(( i * q )); b=$(( (i + 1) * q - 1 )); [ $b -gt $NL ] && b=$NL
    [ $a -le $NL ] && podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -v $MODEL:/models/$MODEL_NAME:ro -e FLASH_MODEL=/models/$MODEL_NAME \
      --entrypoint python3 docker.io/vllm/vllm-openai:nightly -u /w/convert.py $OUTM/conv gu4,dn4 $a-$b >> $log.$i 2>&1 &
  done
  wait
  echo '{"4/4": {"gate_up": "gu4", "down": "dn4"}}' > $HOSTM/conv/FORMATS.json
  /opt/ep0/verify_new.sh $HOSTM/conv "L*.bin" | tee -a $log
  dmesg --level=err | grep -c "I/O error" | sed "s/^/I\/O errors after: /" | tee -a $log ;;
corpus)
  podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -v $MODEL:/models/$MODEL_NAME:ro -e FLASH_MODEL=/models/$MODEL_NAME \
    --entrypoint python3 docker.io/vllm/vllm-openai:nightly -u /w/make_corpus.py $OUTM/corpus.json 2048 | tee $log ;;
ref)
  E=$(FLASH_MODEL=$MODEL python3 -c "import sys; sys.path.insert(0,'/opt/qwen4/model'); import flash_cfg as C; print(C.E)")
  podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -v $MODEL:/models/$MODEL_NAME:ro \
    --entrypoint python3 docker.io/vllm/vllm-openai:nightly -u /w/cpu_ref.py --model /models/$MODEL_NAME \
    --corpus $OUTM/corpus.json --out $OUTM/ref_c1 --threads 8 > $log 2>&1
  podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out --entrypoint python3 docker.io/vllm/vllm-openai:nightly -c "
import torch, numpy as np
R = torch.load('$OUTM/ref_c1/routing.pt'); L = R[0]['ids'].shape[1]
c = np.zeros((L, $E), np.int64)
for r in R:
    ids = r['ids'].long().numpy()
    for l in range(L):
        c[l] += np.bincount(ids[:, l].reshape(-1), minlength=c.shape[1])
np.save('$OUTM/ref_c1/counts.npy', c); print('counts', c.shape)" >> $log 2>&1 ;;
refs)
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 SPEC=0 C=1024 PARTS=kl TAG=ref1024 timeout 3600 python -u /w/gate_prefill.py
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 SPEC=0 C=8192 PARTS=niah TAG=nref timeout 3600 python -u /w/gate_prefill.py ;;
probe)
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 TAG=probe timeout 2400 python -u /w/t_mem.py ;;
prompts)
  for s_ in mkgsm.py mkmtp.py; do
    podman run --rm -v /opt/flash1:/w -v $MODEL:/models/$MODEL_NAME:ro -e FLASH_MODEL=/models/$MODEL_NAME -e FLASH_PROMPTS=$PROMPTS       --entrypoint python3 docker.io/vllm/vllm-openai:nightly -u /w/$s_ | tee -a $log
  done ;;
mtp)
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 NGEN=256 timeout 5400 python -u /w/t_mtpcap.py
  podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -e FLASH_REF=$OUTM -e FLASH_PROMPTS=$PROMPTS --entrypoint python3     docker.io/vllm/vllm-openai:nightly /w/mkcapseq.py >> $log 2>&1
  podman run --rm -v /opt/flash1:/w -v /mnt/nvme/flash1:/out -v $MODEL:/models/$MODEL_NAME:ro --entrypoint python3     docker.io/vllm/vllm-openai:nightly -u /w/t_mtpacc_cpu.py --model /models/$MODEL_NAME --seqs $PROMPTS/mtp_seqs_cap.json     --out $OUTM/mtpacc_cap --threads 8 >> $log 2>&1
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 NGEN=128 TAG=pipe timeout 5400 python -u /w/t_mtpcard.py
  grep -E "\[mtp\] (pos_t|ctrl)|\[mtpcard\] by kind" $log ;;
gate)
  NAME=flash1-pipe ./job.sh 0,1 $log env $ENVS MOE2=1 SPEC=1 C=8192 TAG=gate_$MODEL_NAME timeout 4800 python -u /w/gate_prefill.py ;;
*)
  sed -n 2,14p $0; exit 1 ;;
esac
echo "PIPELINE_${step}_DONE" | tee -a $log
