#!/bin/bash
# usage: p4_card_job.sh <card N> <tag> <cmd...>  one job under /opt/ep0/card<N>.lock (always released by trap)
CARD=$1; TAG=$2; shift 2
L=/opt/ep0/card${CARD}.lock
LOG=/mnt/nvme/qwen4-cache/p4/$TAG.log
mkdir -p /mnt/nvme/qwen4-cache/p4
if [ -e /opt/ep0/card.wanted ]; then echo "card.wanted present, not starting $TAG" | tee -a $LOG; exit 3; fi
N=0
until mkdir $L 2>/dev/null; do
  N=$((N+1)); [ $N -gt 40 ] && { echo "lock timeout $L" | tee -a $LOG; exit 4; }
  sleep 30
done
echo "q4-p4b $(date)" > $L/owner
trap 'rm -rf '"$L"'' EXIT
echo "START $(date)" > $LOG
CARDS=$CARD NAME=q4-p4-$TAG /opt/qwen4/run.sh "$@" >> $LOG 2>&1
RC=$?; echo "EXIT $RC $(date)" >> $LOG
exit $RC
