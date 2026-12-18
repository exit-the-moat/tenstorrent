#!/bin/bash
cd /opt/ep3/qi21/edit
python3 -c "
import json;J=json.load(open('/mnt/nvme/qi21/edit/edit_jobs.json'));json.dump({'jobs':[j for j in J['jobs'] if j['name'].startswith('e1')]},open('/mnt/nvme/qi21/edit/edit_e1.json','w'))"
run() { t=$1; shift; QI21_NOWAIT=1 ./job.sh $t 1800 "$@" > /dev/null; echo "[$t] $(grep -E 'done /mnt|TT_FATAL|JOB_FAILED' /mnt/nvme/qi21/edit/logs/$t.log | cut -c10-200)"; }
A="python -u gen_refs.py"
J="/mnt/nvme/qi21/edit/edit_e1.json --steps 40 --width 1920 --height 1088 --ref-resolution 1024"
run isoA $A isoA $J sdpa_k=1024
run isoB $A isoB $J kvbuf=1
run isoC $A isoC $J pfx_nomask=1
run isoD env QI21_PREFIX_FID=HiFi2 $A isoD $J
for t in isoA isoB isoC isoD; do
  mkdir -p /tmp/cmpx/$t; cp /mnt/nvme/qi21/edit/out/$t/e1-dawn-snow-s21.png /tmp/cmpx/$t/ 2>/dev/null
  echo "$t $(cd /opt/ep3/qi21 && CMP_PAT='e1-*.png' venv/bin/python model/cmp.py /mnt/nvme/qi21/edit/out/ed1 /mnt/nvme/qi21/edit/out/$t /tmp/cmpx/$t.json | grep -o 'mean_psnr.*')"
done
echo ISO_DONE
