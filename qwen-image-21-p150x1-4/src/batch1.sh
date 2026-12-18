#!/bin/bash
cd /opt/ep3/qi21
for c in "SDIV=1" "SDIV=2" "SDIV=2 VFID=HiFi2" "SDIV=3"; do
  ./job.sh vae3 1800 env $c python -u model/vae_pcc.py out/fast1/moat-s2.latents.pt > /dev/null
  echo "[$c] $(grep -E "^rep [12]|Out of Memory|TT_FATAL|TT_THROW|Error" logs/vae3.log | tr "\n" " " | cut -c1-220)"
done
./job.sh mm4 3600 python -u model/mmbench2.py LoFi nofp32 > /dev/null
grep -E "default|BEST|CLOCK" logs/mm4.log | cut -c1-200
echo BATCH_DONE
