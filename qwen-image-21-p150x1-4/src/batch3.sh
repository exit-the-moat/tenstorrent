#!/bin/bash
cd /opt/ep3/qi21
for c in "SDIV=2 QI21_VAE_DB=1 QI21_VAE_ABH_BIG=64" "SDIV=2 QI21_VAE_DB=1 QI21_VAE_ABH_BIG=128 QI21_VAE_ABH=64" "SDIV=1 QI21_VAE_DB=1 QI21_VAE_ABH_BIG=128 QI21_VAE_ABH=64"; do
  ./job.sh vae6 1800 env $c python -u model/vae_pcc.py out/fast1/moat-s2.latents.pt > /dev/null
  echo "[$c] $(grep -E "^rep 2|Out of Memory|TT_FATAL|TT_THROW" logs/vae6.log | tr "\n" " " | cut -c1-200) | $(grep -o "up4_res': [0-9.]*" logs/vae6.log)"
done
echo BATCH3_DONE
