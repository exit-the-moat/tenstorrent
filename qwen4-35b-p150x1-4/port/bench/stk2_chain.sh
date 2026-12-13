#!/bin/bash
run() {
  while [ -d /opt/ep0/card1.lock ]; do sleep 5; done
  /opt/qwen4/stk/bench/stk_run.sh "$1" 3000 "$2" >/dev/null 2>&1
}
cd /opt/qwen4
RUNENV="STK_TREE=/w/stk2 STK_CFG=base STK_STEPS=64 STK_SUF=_off" run e1off /w/stk2/bench/stk_gate.py
RUNENV="STK_TREE=/w/stk2 STK_CFG=base STK_STEPS=64 STK_SUF=_e1b Q4_E1B=1" run e1on /w/stk2/bench/stk_gate.py
echo E1_CHAIN_DONE > /opt/qwen4/stk2/bench/e1.done
