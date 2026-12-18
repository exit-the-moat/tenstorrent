#!/bin/bash
# img21: passive 1 Hz log of card 1 (sysfs only, no tt-smi): epoch, aiclk MHz, power W, temp C
OUT=$1; D=/sys/class/tenstorrent/tenstorrent\!1; H=$D/device/hwmon/$(ls $D/device/hwmon/ | head -1)
echo "epoch,aiclk,W,C" > $OUT
while true; do echo "$(date +%s.%N | cut -c1-14),$(cat $D/tt_aiclk),$(awk '{printf "%.1f",$1/1e6}' $H/power1_input),$(awk '{printf "%.1f",$1/1e3}' $H/temp1_input)" >> $OUT; /usr/bin/sleep 1; done
