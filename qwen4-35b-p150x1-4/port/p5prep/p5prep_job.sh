#!/bin/bash
# P5-prep job: locks cards (owner q4-p5prep), runs the given command in the TT image, releases all on exit.
# usage: p5prep_job.sh <cards e.g. 0,1,2,3> <tag> <cmd...>   (the descriptor goes INSIDE cmd: env TT_MESH_GRAPH_DESC_PATH=...)
CARDS=$1; TAG=$2; shift 2
LOG=/mnt/nvme/qwen4-cache/p5prep/$TAG.log
mkdir -p /mnt/nvme/qwen4-cache/p5prep
if [ -e /opt/ep0/card.wanted ] || [ -d /opt/ep0/card.lock ]; then echo "blocked (card.wanted or all-cards lock), not starting $TAG" | tee -a $LOG; exit 3; fi
HELD=""
release() { for c in $HELD; do rm -rf /opt/ep0/card${c}.lock; done; }
trap release EXIT
for c in ${CARDS//,/ }; do
  N=0
  until mkdir /opt/ep0/card${c}.lock 2>/dev/null; do
    N=$((N+1)); [ $N -gt 4 ] && { echo "lock timeout card $c" | tee -a $LOG; exit 4; }
    sleep 30
  done
  HELD="$HELD $c"; echo "q4-p5prep $(date) $TAG" > /opt/ep0/card${c}.lock/owner
done
echo "START $(date) cards=$CARDS" > $LOG
CARDS=$CARDS NAME=q4-p5-$TAG /opt/qwen4/run.sh "$@" >> $LOG 2>&1
RC=$?; echo "EXIT $RC $(date)" >> $LOG
exit $RC
