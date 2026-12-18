#!/bin/bash
# run several bench configs sequentially in one lock each; args: tag "cfgA" "cfgB" ...
T=$1; shift; i=0
for c in "$@"; do i=$((i+1)); /opt/ep3/qi21/job.sh ${T}_$i 1500 python -u model/tbench.py moat 10 $c; grep -E "RESULT|Traceback|JOB_FAILED|TT_THROW" /opt/ep3/qi21/logs/${T}_$i.log | tail -3 | sed "s/^/[$c] /"; done
echo SWEEP_DONE
