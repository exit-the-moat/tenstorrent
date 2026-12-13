#!/bin/bash
# usage: p4_multi_job.sh <cards e.g. 0,3> <mgd file in /w> <tag> <cmd...>  locks every card, releases all (trap)
CARDS=$1; MGD=$2; TAG=$3; shift 3
LOG=/mnt/nvme/qwen4-cache/p4/$TAG.log
mkdir -p /mnt/nvme/qwen4-cache/p4
if [ -e /opt/ep0/card.wanted ]; then echo "card.wanted present, not starting $TAG" | tee -a $LOG; exit 3; fi
HELD=""
release() { for c in $HELD; do rm -rf /opt/ep0/card${c}.lock; done; }
trap release EXIT
for c in ${CARDS//,/ }; do
  N=0
  until mkdir /opt/ep0/card${c}.lock 2>/dev/null; do
    N=$((N+1)); [ $N -gt 40 ] && { echo "lock timeout card $c" | tee -a $LOG; exit 4; }
    sleep 30
  done
  HELD="$HELD $c"; echo "q4-p4b $(date) $TAG" > /opt/ep0/card${c}.lock/owner
done
echo "START $(date)" > $LOG
TT_MESH_GRAPH_DESC_PATH=$MGD CARDS=$CARDS NAME=q4-p4-$TAG /opt/qwen4/run.sh "$@" >> $LOG 2>&1
RC=$?; echo "EXIT $RC $(date)" >> $LOG
exit $RC
