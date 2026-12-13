#!/bin/bash
# emm2 card-2 job wrapper: optional bounded wait for the lock, lock (owner emm2), timeout, then a graceful
# container stop and a chip-idle check before the lock is released. No SIGKILL of a live container: the run is
# under `timeout --signal=TERM` (no -k) and every stop is `podman stop -t 60`. The lock is kept if the chip does
# not come back to idle (main recovers a wedged card with a soft reboot).
# Env: JOB (script in /w), LOG, TIMEOUT, LOCKWAIT (s), NAME, CARDS.
set -u
NAME=${NAME:-emm2-v8}
LOCK=/opt/ep0/card2.lock
LOG=${LOG:-/mnt/nvme/qwen4-cache/emm2_job.log}
JOB=${JOB:-/w/model/df2_tp8.py}
TIMEOUT=${TIMEOUT:-2400}
LOCKWAIT=${LOCKWAIT:-0}
LAUNCH=${LAUNCH:-/opt/qwen4/model/run_emm2_v8.sh}
mkdir -p "$(dirname "$LOG")"

if [ "$LOCKWAIT" -gt 0 ]; then
  for _ in $(seq 1 $((LOCKWAIT / 15))); do
    [ -e "$LOCK" ] || break
    sleep 15
  done
fi
if [ -e /opt/ep0/card.wanted ] || [ -e /opt/ep0/card.lock ]; then echo "CARD_WANTED_ABORT"; exit 9; fi
if ! mkdir "$LOCK" 2>/dev/null; then echo "LOCK_BUSY owner=$(cat "$LOCK/owner" 2>/dev/null)"; exit 8; fi
echo emm2 > "$LOCK/owner"

container_running() { podman ps --format '{{.Names}}' | grep -qx "$NAME"; }

wait_container_gone() {
  for _ in $(seq 1 60); do
    container_running || return 0
    sleep 2
  done
  return 1
}

chip_idle() {   # card 2 at its idle clock (800 MHz); a wedged chip stays at ~1350
  tt-smi -s > /tmp/emm2_tsmi.json 2>/dev/null || return 1
  python3 -c 'import json,sys
try:
    d=json.load(open("/tmp/emm2_tsmi.json"))
    a=int(d["device_info"][2].get("telemetry",{}).get("aiclk",-1))
except Exception:
    sys.exit(1)
sys.exit(0 if a==800 else 1)'
}

FINAL=0
finalize() {
  [ "$FINAL" = 1 ] && return
  FINAL=1
  if container_running; then
    echo "STOP_LEFTOVER_CONTAINER"
    podman stop -t 60 "$NAME" >/dev/null 2>&1
  fi
  wait_container_gone || { echo "LOCK_HELD_CONTAINER_ALIVE"; return; }
  for _ in $(seq 1 30); do
    if chip_idle; then
      rm -rf "$LOCK"
      echo "LOCK_RELEASED_IDLE"
      return
    fi
    sleep 2
  done
  echo "LOCK_HELD_NOT_IDLE"
}
trap finalize EXIT INT TERM

timeout --signal=TERM "$TIMEOUT" bash "$LAUNCH" python3 -u "$JOB" > "$LOG" 2>&1 &
TPID=$!
# watchdog: 120 s after the nominal timeout, ask the container to stop gracefully (podman stop -t 60)
( sleep $((TIMEOUT + 120)); podman stop -t 60 "$NAME" >/dev/null 2>&1 ) &
WPID=$!
wait "$TPID"; RC=$?
kill "$WPID" 2>/dev/null; wait "$WPID" 2>/dev/null
if [ "$RC" -eq 124 ] || [ "$RC" -eq 143 ]; then echo "TIMEOUT_GRACEFUL_STOP"; fi
if container_running; then podman stop -t 60 "$NAME" >/dev/null 2>&1; fi
echo "JOB_RC=$RC"
if [ "$RC" -eq 0 ]; then echo "EMM2_JOB_RC0"; else echo "EMM2_JOB_FAILED"; fi
