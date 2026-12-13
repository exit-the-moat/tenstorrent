#!/bin/bash
# P4 all_reduce driver: [1,2048]-class combine vector, 2-card pair (0,3) and 4-card ring (0,1,2,3)
J=/root/p4_multi_job.sh
run() { cards=$1; mgd=$2; tag=$3; shift 3; $J $cards $mgd $tag env "$@" python3 /w/model/p4/p4_ar.py; echo "$tag rc=$?" >> /mnt/nvme/qwen4-cache/p4/ar_driver.log; }
run 0,3 /w/mgd_1x2_2cable.textproto ar2a N=2 LINKS=1 TOPO=LIN
run 0,3 /w/mgd_1x2_2cable.textproto ar2b N=2 LINKS=2 TOPO=LIN
run 0,1,2,3 /w/mgd_1x4_ring.textproto ar4a N=4 LINKS=1 TOPO=RING
run 0,1,2,3 /w/mgd_1x4_ring.textproto ar4b N=4 LINKS=2 TOPO=RING
echo AR_DONE >> /mnt/nvme/qwen4-cache/p4/ar_driver.log
