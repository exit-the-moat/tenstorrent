#!/bin/bash
# img21: first jobs on card 1 after the team lead's reset (sequential, each with lock/clock/events via job.sh)
cd /opt/ep3/qi21/edit
r() { t=$1; shift; QI21_NOWAIT=1 ./job.sh $t 2400 "$@" > /dev/null; echo "== $t $(grep -E 'JOB_|CLOCK' /mnt/nvme/qi21/edit/logs/$t.log | tr '\n' ' ' | cut -c1-260)"; }
r smk2 python -u smk.py; grep SMOKE /mnt/nvme/qi21/edit/logs/smk2.log || { echo SMOKE_FAILED; exit 1; }
I=/mnt/nvme/qi21/edit/inputs
r venc1 python -u vae_enc_pcc.py 1024 $I/mv-dawn-climb.png $I/Ladderclimber.png $I/Testbench.png; grep -E "pcc|TT_" /mnt/nvme/qi21/edit/logs/venc1.log | cut -c1-200
r pfx2 env QI21_PREFIX_FID=HiFi2 python -u pfx_bench.py c10-gathering "QI21_PCHUNK=1024+QI21_PFX8=1,QI21_PSDPA=256x1024+QI21_PFX8=1,QI21_PSDPA=256x512"; grep -E "^\[|TT_FATAL" /mnt/nvme/qi21/edit/logs/pfx2.log | cut -c1-200
echo AFTER_DONE
