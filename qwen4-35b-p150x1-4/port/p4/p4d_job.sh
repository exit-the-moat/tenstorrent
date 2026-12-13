#!/bin/bash
# P4d job: ND=2 (chips 0,3), TP2 attention/GDN + slot-EP bsfp4 experts; pass ENV=VAL (FLASH_EPMODE=slot ...). Locks card0 AND card3, releases both on exit.
# usage: p4_nd2_job.sh <kind check|gsm> <name> [ENV=VAL ...]
K=$1; N=$2; shift 2; mkdir -p /mnt/nvme/qwen4-cache/p4d
D=/opt/qwen4/runs/p4d; mkdir -p $D; LOG=$D/$N.log
echo "START $(date)" > $LOG
if [ -e /opt/ep0/card.wanted ] || [ -d /opt/ep0/card.lock ]; then echo "CARD_WANTED_OR_ALL_LOCK $(date)" >> $LOG; exit 3; fi
HELD=""
release() { for c in $HELD; do rm -rf /opt/ep0/card${c}.lock; done; podman rm -f qwen4-p4d-$N >/dev/null 2>&1; echo "LOCKS_RELEASED $(date)" >> $LOG; }
trap release EXIT
for c in 0 3; do
  W=0
  until mkdir /opt/ep0/card${c}.lock 2>/dev/null; do
    W=$((W+1)); [ $W -gt 60 ] && { echo "LOCK_TIMEOUT card $c $(date)" >> $LOG; exit 4; }
    sleep 30
  done
  HELD="$HELD $c"; echo "q4-p4d $(date) $N" > /opt/ep0/card${c}.lock/owner
done
if [ "$K" = check ]; then T=3000; SCRIPT=/w/p2g/p2g_check.py; EXTRA=""; else T=5400; SCRIPT=/w/p2g/tp_gsm.py; EXTRA="NPROMPTS=10 MAX_NEW=1024 MAX_CTX=4096 OUT=/out/p4d/gsm10_$N.json"; fi
CARDS=0,3 NAME=qwen4-p4d-$N timeout $T /opt/qwen4/run.sh env FLASH_ND=2 FLASH_MESH=1,2 FLASH_MGD=/w/model/p4/mgd_1x2_2cable.textproto FLASH_CONV=/out/conv FLASH_TTCACHE_TP=/out/ttcache_tp_nd2 FLASH_OVERLAP=0 P2E_NAME=$N $EXTRA "$@" python -u $SCRIPT >> $LOG 2>&1
RC=$?
if [ "$K" = gsm ] && [ -f /mnt/nvme/qwen4-cache/p4d/gsm10_$N.json ]; then python3 /opt/flash1/gsm_score.py /mnt/nvme/qwen4-cache/p4d/gsm10_$N.json /opt/qwen4/prompts_gsm60_q4.json /mnt/nvme/qwen4-cache/p4d/gsm10_${N}_rows.json >> $LOG 2>&1; fi
echo "RC=$RC $(date)" >> $LOG
echo "P4_JOB_END" >> $LOG
