#!/bin/bash
# merge gate, card 1: live reference (1570566 tree) vs merged tree, flags off; merged dense_rope vs the q4/stk stream.
run() {
  while [ -d /opt/ep0/card1.lock ]; do sleep 5; done
  /opt/qwen4/stk/bench/stk_run.sh "$1" 3000 "$2" >/dev/null 2>&1
}
cd /opt/qwen4
RUNENV="STK_TREE=/w/model STK_CFG=base STK_STEPS=64 STK_SUF=_live" run mlive /w/stkm/bench/stk_gate.py
RUNENV="STK_TREE=/w/stkm STK_CFG=base STK_STEPS=64 STK_SUF=_merged" run mbase /w/stkm/bench/stk_gate.py
RUNENV="STK_TREE=/w/stkm STK_CFG=dense_rope STK_STEPS=64 STK_SUF=_merged Q4_DENSE_SDPA=1 Q4_STK_ROPEHF=1 Q4_ATT_OUT=1" run mdrpe /w/stkm/bench/stk_gate.py
echo MERGE_CHAIN_DONE > /opt/qwen4/stkm/bench/merge.done
