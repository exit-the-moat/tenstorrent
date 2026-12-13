#!/bin/bash
# counted 8k prefill A/B on card 0, one build. Launch only when quiet.flag is owner=stk (launcher refuses otherwise).
cd /opt/qwen4
REQUIRE_QUIET=1 CARD=0 RUNENV="FLASH_EXPERTS=flash1 C=2048 AB_ORDER=A,B,B,A" /opt/qwen4/stk/bench/stk_run.sh counted_pf_ab 3600 /w/stkd/bench/counted_pf_ab.py
