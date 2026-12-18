#!/bin/bash
# img21: passive 2 s log of card 1 (PCI 0000:04:00.0, sysfs tenstorrent!1): aiclk MHz, chip power W (the TDP field),
# current A, ASIC C, fan rpm, mainboard SYSTIN / CPUTIN C (nct6798). No tt-smi (host load).
OUT=$1; D=/sys/class/tenstorrent/tenstorrent\!1; H=$D/device/hwmon/$(ls $D/device/hwmon/ | head -1)
echo "epoch,aiclk,W,A,asic_C,fan_rpm,systin_C,cputin_C" > $OUT
while true; do
  s=$(sensors 2>/dev/null | awk '/^SYSTIN:/{gsub(/[+°C]/,"",$2); a=$2} /^CPUTIN:/{gsub(/[+°C]/,"",$2); b=$2} END {print a","b}')
  echo "$(date +%s.%N | cut -c1-14),$(cat $D/tt_aiclk),$(awk '{printf "%.1f",$1/1e6}' $H/power1_input),$(awk '{printf "%.1f",$1/1e3}' $H/curr1_input),$(awk '{printf "%.1f",$1/1e3}' $H/temp1_input),$(cat $H/fan1_input 2>/dev/null),$s" >> $OUT
  /usr/bin/sleep 2
done
