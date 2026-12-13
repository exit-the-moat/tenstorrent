#!/bin/bash
# emm2 gate launcher with a pinned model tree: /w/model = /opt/qwen4/emm2w (commit 5fc1bb1 worktree),
# so df2's uncommitted edits in /opt/qwen4/model do not leak into the gate. Same everything else as run_emm2_v8.sh.
IMG=ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af
NAME=${NAME:-emm2-v8}
mkdir -p /mnt/nvme/qwen4-cache/ttjit /mnt/nvme/qwen4-cache/ttlogs
exec podman run --rm --name $NAME --ulimit memlock=-1:-1 --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /opt/ep0/tt-metal:/opt/ep0/tt-metal:ro \
  -v /opt/qwen4:/w -v /opt/qwen4/emm2w:/w/model:ro -v /mnt/nvme/qwen4-cache:/out \
  -v /opt/llm/hf/qwen4-35b-a3b-fp8:/models/qwen4:ro \
  -v /opt/llm/hf/qwen4-35b-a3b-dflash2:/models/df2:ro \
  -e "PROMPT=${PROMPT:-0}" -e "PLEN=${PLEN:-64}" -e "N=${N:-12}" -e "K=${K:-3}" \
  -e "TAG=${TAG:-emm2}" -e "Q4_HCK2=${Q4_HCK2:-1}" -e "FLASH_MMCFG_ROWS=${FLASH_MMCFG_ROWS:-32}" -e "FLASH_ND=${FLASH_ND:-1}" -e "FLASH_DEDUP_ROWS=${FLASH_DEDUP_ROWS:-1,2,3,4}" -e "CTX=${CTX:-4096}" -e "NSTEPS=${NSTEPS:-6}" -e "VERIFY_ROWS=${VERIFY_ROWS:-8}" -e "KVF=${KVF:-bf16}" -e "FLASH_TAPS=${FLASH_TAPS:-19,23,27,31,35}" -e "FLASH_GDN_CHAIN=${FLASH_GDN_CHAIN:-0}" -e "FLASH_OVERLAP=${FLASH_OVERLAP:-1}" -e "FLASH_EXPERTS=${FLASH_EXPERTS:-bsfp4}" -e "Q4_COMBMM=${Q4_COMBMM:-1}" -e "Q4_COMBFUSE=${Q4_COMBFUSE:-1}" -e "Q4_EXF=${Q4_EXF:-1}" -e "FLASH_HOSTSET=${FLASH_HOSTSET:-0}" -e "FLASH_DEDUP_MOE=${FLASH_DEDUP_MOE:-0}" -e "DF2_PROF=${DF2_PROF:-0}" -e "DF2_SYNC=${DF2_SYNC:-1}" -e "DF2_TOPK16=${DF2_TOPK16:-0}" -e "DF2_DBG=${DF2_DBG:-0}" -e "FLASH_HC_FUSED=${FLASH_HC_FUSED:-1}" -e "DF2_GDN_MOD=${DF2_GDN_MOD:-1}" -e "VERIFY_TRACE=${VERIFY_TRACE:-0}" -e "DF2_SEGPROF=${DF2_SEGPROF:-0}" -e "DF2_SPLIT=${DF2_SPLIT:-0}" -e "FLASH_QSA_BATCH=${FLASH_QSA_BATCH:-1}" -e "DF2_EXPB=${DF2_EXPB:-1}" -e "DF2_EMROW=${DF2_EMROW:-0}" -e "PONLY=${PONLY:-0}" -e "RD=${RD:-8}" -e "NREP=${NREP:-40}" -e "EMM_MODE=${EMM_MODE:-all}" -e "PDEC=${PDEC:-4}" \
  -w /w --user root --entrypoint bash "$IMG" -c \
  "unset LD_LIBRARY_PATH; export FLASH_MODEL=/models/qwen4 TT_METAL_HOME=/opt/ep0/tt-metal TT_METAL_CACHE=/out/ttjit TT_METAL_LOGS_PATH=/out/ttlogs TT_METAL_INSPECTOR=0 PYTHONPATH=/opt/ep0/tt-metal:/opt/ep0/tt-metal/ttnn:/w/model:/w PYTHONDONTWRITEBYTECODE=1 ARCH_NAME=blackhole TT_VISIBLE_DEVICES=${CARDS:-2} INK_BSFP4_KDIR=${INKK:-/w/model/bsfp4/kernels} OMP_NUM_THREADS=${OMP:-8} OMP_WAIT_POLICY=${OMPWAIT:-PASSIVE}; source /home/container_app_user/tt-metal/python_env/bin/activate; $*"
