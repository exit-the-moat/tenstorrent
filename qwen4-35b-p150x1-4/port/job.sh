#!/bin/bash
# flash1 card job: job.sh <cards e.g. "0" or "0,1"> <log> <command...>
# Takes the card locks (owner flash1), honours card.wanted / card.lock, runs /opt/flash1/run.sh, releases.
CARDS=$1; LOG=$2; shift 2
[ -e /opt/ep0/card.wanted ] && { echo "card.wanted present, not starting" | tee -a $LOG; exit 3; }
[ -e /opt/ep0/card.lock ] && { echo "card.lock (all cards) held: $(cat /opt/ep0/card.lock/owner 2>/dev/null)" | tee -a $LOG; exit 3; }
got=()
for c in ${CARDS//,/ }; do
  if mkdir /opt/ep0/card$c.lock 2>/dev/null; then echo flash1 > /opt/ep0/card$c.lock/owner; got+=($c)
  else echo "card$c locked by $(cat /opt/ep0/card$c.lock/owner 2>/dev/null)" | tee -a $LOG; for g in "${got[@]}"; do rm -rf /opt/ep0/card$g.lock; done; exit 3; fi
done
NAME=${NAME:-flash1-job} CARDS=$CARDS /opt/flash1/run.sh "$@" >> $LOG 2>&1
rc=$?
podman rm -f ${NAME:-flash1-job} >/dev/null 2>&1
for g in "${got[@]}"; do rm -rf /opt/ep0/card$g.lock; done
echo "JOB_EXIT $rc" >> $LOG
exit $rc
