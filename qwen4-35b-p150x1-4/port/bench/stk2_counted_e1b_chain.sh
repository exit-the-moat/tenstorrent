#!/bin/bash
# counted E1B A/B on card 0, dense_rope flags ON in both arms; A = Q4_E1B=0, B = Q4_E1B=1; order A,B,B,A.
# Each run: REQUIRE_QUIET=1 (host quiet.flag must be owner=stk), card0.lock, the counted driver from this tree.
run() {
  while [ -d /opt/ep0/card0.lock ]; do sleep 5; done
  REQUIRE_QUIET=1 CARD=0 /opt/qwen4/stk/bench/stk_run.sh "$1" 1500 /w/stk2/bench/stk_counted.py >/dev/null 2>&1
}
cd /opt/qwen4
RUNENV="STK_TREE=/w/stk2 STK_CFG=dense_rope STK_TAG=E1B0_A1 Q4_E1B=0" run ceA1
RUNENV="STK_TREE=/w/stk2 STK_CFG=dense_rope STK_TAG=E1B1_B1 Q4_E1B=1" run ceB1
RUNENV="STK_TREE=/w/stk2 STK_CFG=dense_rope STK_TAG=E1B1_B2 Q4_E1B=1" run ceB2
RUNENV="STK_TREE=/w/stk2 STK_CFG=dense_rope STK_TAG=E1B0_A2 Q4_E1B=0" run ceA2
echo E1B_COUNTED_DONE > /opt/qwen4/stk2/bench/e1b_counted.done
