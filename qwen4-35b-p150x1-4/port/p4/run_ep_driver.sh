#!/bin/bash
# P4 driver: one card job per step (each takes and releases its card lock), sequential, logs under /mnt/nvme/qwen4-cache/p4
J=/root/p4_card_job.sh
P="python3 /w/model/p4/p4_ep_card.py"
run() { tag=$1; card=$2; jlo=$3; jhi=$4; route=$5; $J $card $tag env JLO=$jlo JHI=$jhi TAG=$tag CARD=$card ROUTE=$route $P; echo "$tag c$card rc=$?" >> /mnt/nvme/qwen4-cache/p4/driver.log; }
run ep1d 0 0 256 distinct
run ep2a 0 0 4 distinct
run ep2b 3 4 8 distinct
run ep4a 0 0 2 distinct
run ep4b 1 2 4 distinct
run ep4c 2 4 6 distinct
run ep4d 3 6 8 distinct
run ep1w 0 0 256 dup
echo DRIVER_DONE >> /mnt/nvme/qwen4-cache/p4/driver.log
