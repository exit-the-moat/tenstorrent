#!/bin/bash
w() { while [ -d /opt/ep0/card1.lock ]; do sleep 10; done; }
cd /opt/qwen4
w; RUNENV="FLASH_EXPERTS=flash1 PF_B=1 C=2048 N=8192 PF_MODE=chunk PF_REPS=1 TAG=id_live" /opt/qwen4/stk/bench/stk_run.sh idlive 3600 /w/stkd/bench/pa_gate_live.py >/dev/null 2>&1
w; RUNENV="FLASH_EXPERTS=flash1 PF_B=1 C=2048 N=8192 PF_MODE=chunk PF_REPS=1 TAG=id_stkd" /opt/qwen4/stk/bench/stk_run.sh idstkd 3600 /w/stkd/bench/pa_gate_d.py >/dev/null 2>&1
echo IDENT_DONE > /opt/qwen4/stkd/bench/ident.done
