#!/bin/bash
cd /opt/ep3/qi21
for c in "SDIV=2" "SDIV=2 QI21_VAE_DB=1" "SDIV=2 QI21_VAE_ABH_BIG=64" "SDIV=2 QI21_VAE_ABH_BIG=128 QI21_VAE_ABH=64" "SDIV=4 QI21_VAE_ABH_BIG=64 QI21_VAE_DB=1"; do
  ./job.sh vae5 1800 env $c python -u model/vae_pcc.py out/fast1/moat-s2.latents.pt > /dev/null
  echo "[$c] $(grep -E "^rep 2|timing|Out of Memory|TT_FATAL|TT_THROW" logs/vae5.log | tr "\n" " " | sed -E "s/.*(up3_res[^,]*).*(up4_res[^,]*).*/& /" | cut -c1-330)"
done
echo BATCH2_DONE
