#!/bin/bash
w() { while [ -d /opt/ep0/card1.lock ]; do sleep 10; done; }
cd /opt/qwen4
for cfg in "8192 0 f8b" "8192 1 f8d" "16384 0 f16b" "16384 1 f16d"; do
  set -- $cfg
  w; RUNENV="Q4_DPOS_LIM=20000 NIAH_CTX=$1 PFL_DENSE_ATT=$2 TAG=$3 FLASH_EXPERTS=flash1 C=2048 PF_B=1" /opt/qwen4/stk/bench/stk_run.sh $3 3600 /w/stkd/bench/niah_gate.py >/dev/null 2>&1
done
w; RUNENV="PFL_DENSE_ATT=0 FLASH_EXPERTS=flash1 C=2048 PF_B=1 MAX_NEW=448 NPROMPTS=10 TAG=fgsm_base" /opt/qwen4/stk/bench/stk_run.sh fgsmb 3600 /w/stkd/bench/gsm_s.py >/dev/null 2>&1
w; RUNENV="PFL_DENSE_ATT=1 FLASH_EXPERTS=flash1 C=2048 PF_B=1 MAX_NEW=448 NPROMPTS=10 TAG=fgsm_dense" /opt/qwen4/stk/bench/stk_run.sh fgsmd 3600 /w/stkd/bench/gsm_s.py >/dev/null 2>&1
echo FINAL_DONE > /opt/qwen4/stkd/bench/final.done
