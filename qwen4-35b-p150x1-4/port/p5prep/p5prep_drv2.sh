#!/bin/bash
# P5-prep: in-process port check (FLASH_MGD set in env, no TT_MESH_GRAPH_DESC_PATH in the container command), then a 4-card repeat.
J=/opt/qwen4/model/p5prep/p5prep_job.sh
R=/mnt/nvme/qwen4-cache/p5prep/driver.log
timeout 1000 $J 0,1,2,3 port4 timeout 900 env FLASH_MGD=/w/model/p5prep/mgd_1x4_ring_ink.textproto N=4 LINKS=1 TOPO=LIN python3 /w/model/p5prep/p5prep_ar.py; echo "port4 rc=$? $(date +%T)" >> $R
echo DRV2_DONE >> $R
