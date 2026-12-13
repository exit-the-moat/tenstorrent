#!/bin/bash
# stk launcher: one card (card 1 = TT_VISIBLE_DEVICES 1), card lock, quiet-flag check, timeout, container stop.
# usage: stk_run.sh <name> <timeout_s> <script under /w/stk> ; log to /opt/qwen4/stk/bench/<name>.log
NAME=stk-$1; TMO=$2; SCRIPT=$3
LOG=/opt/qwen4/stk/bench/$1.log
if [ -e /opt/ep0/quiet.flag ]; then echo "QUIET_HOLD (quiet.flag present, not launched)" > "$LOG"; exit 3; fi
if ! mkdir /opt/ep0/card1.lock 2>/dev/null; then echo "LOCKED (card1.lock held, not launched)" > "$LOG"; exit 4; fi
echo stk > /opt/ep0/card1.lock/owner
echo "START $(date +%T) $NAME" > "$LOG"
cd /opt/qwen4
NAME=$NAME CARDS=1 timeout "$TMO" /opt/qwen4/run.sh env FLASH_ND=1 FLASH_MESH=1,1 FLASH_HOSTSET=0 FLASH_GDN_CHAIN=0 $RUNENV python3 "$SCRIPT" >> "$LOG" 2>&1
rc=$?
podman stop -t 60 "$NAME" >/dev/null 2>&1
rm -rf /opt/ep0/card1.lock
echo "EXIT $rc $(date +%T)" >> "$LOG"
