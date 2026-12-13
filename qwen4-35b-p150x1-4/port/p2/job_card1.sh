#!/bin/bash
# usage: job_card1.sh <tag> <cmd...>   runs one card-1 job under the card1 lock; lock is always released (trap)
TAG=$1; shift
LOG=/mnt/nvme/qwen4-cache/p2/$TAG.log
mkdir -p /mnt/nvme/qwen4-cache/p2
while ! mkdir /opt/ep0/card1.lock 2>/dev/null; do
  echo "waiting for card1.lock $(date)" >> /mnt/nvme/qwen4-cache/p2/lockwait.log
  [ -e /opt/ep0/card.wanted ] && echo "card.wanted present $(date)" >> /mnt/nvme/qwen4-cache/p2/lockwait.log
  sleep 30
done
echo "q4-p2prep2 $$ $(date) $TAG" > /opt/ep0/card1.lock/owner
trap 'rm -rf /opt/ep0/card1.lock' EXIT
echo "START $(date)" > $LOG
CARDS=1 NAME=q4-$TAG /opt/qwen4/run.sh "$@" >> $LOG 2>&1
RC=$?
echo "EXIT $RC $(date)" >> $LOG
exit $RC
