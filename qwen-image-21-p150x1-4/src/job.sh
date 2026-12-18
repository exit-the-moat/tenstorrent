#!/bin/bash
# loa-qi21 card-1 job: wait for / take card1.lock, events.log, dmesg I/O check before/after, run in the container with a
# timeout, kill the container on exit, upperdir size check, release. Log /mnt/nvme/qi21/edit/logs/<tag>.log (JOB_DONE / JOB_FAILED).
# Usage: job.sh <tag> <timeout_s> <cmd...>    (QI21_NOWAIT=1: fail instead of waiting for the lock)
TAG=$1; TO=$2; shift 2
L=/mnt/nvme/qi21/edit/logs/$TAG.log; mkdir -p /mnt/nvme/qi21/edit/logs
EV=/opt/ep0/port10/events.log
while true; do
  if [ -d /opt/ep0/card.lock ] || [ -f /opt/ep0/card.wanted ]; then :;
  elif mkdir /opt/ep0/card1.lock 2>/dev/null; then break; fi
  [ "$QI21_NOWAIT" = 1 ] && { echo "JOB_FAILED card1 busy: $(cat /opt/ep0/card1.lock/owner 2>/dev/null)" > $L; exit 1; }
  sleep 20
done
echo "img21 (qwen-image-2.1 edit/compose, device 1) $(date '+%F %T') $TAG" > /opt/ep0/card1.lock/owner
echo "$(date '+%F %T') img21: lock 1 taken ($TAG)" >> $EV
E0=$(dmesg --level=err | grep -c "I/O error")
NAME=qi21e-$TAG
{ echo "IOERR_BEFORE $E0"; date '+%F %T'; } > $L
/opt/ep3/qi21/edit/clk2.sh /mnt/nvme/qi21/edit/logs/$TAG.clk & CLK=$!
timeout -k 30 $TO /opt/ep3/qi21/edit/run.sh -n $NAME -c -- "$@" >> $L 2>&1 &
TP=$!
UP=0
for i in $(seq 1 100000); do
  kill -0 $TP 2>/dev/null || break
  sleep 15
  D=$(podman inspect $NAME --format '{{.GraphDriver.Data.UpperDir}}' 2>/dev/null)
  [ -n "$D" ] && { u=$(du -sm "$D" 2>/dev/null | cut -f1); [ -n "$u" ] && [ "$u" -gt "$UP" ] && UP=$u; }
done
wait $TP; rc=$?
kill $CLK 2>/dev/null; /opt/ep3/qi21/edit/clksum2.sh /mnt/nvme/qi21/edit/logs/$TAG.clk >> $L
podman kill $NAME >/dev/null 2>&1; podman rm -f $NAME >/dev/null 2>&1
rm -rf /opt/ep0/card1.lock
E1=$(dmesg --level=err | grep -c "I/O error")
echo "$(date '+%F %T') img21: lock 1 released ($TAG rc=$rc)" >> $EV
echo "IOERR_AFTER $E1 UPPERDIR_MAX_MB $UP" >> $L
if [ $rc -eq 0 ]; then echo JOB_DONE >> $L; else echo "JOB_FAILED rc=$rc" >> $L; fi
