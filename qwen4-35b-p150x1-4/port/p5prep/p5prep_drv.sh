#!/bin/bash
# P5-prep driver: sequential jobs, each one locks its cards and releases them (trap in p5prep_job.sh).
J=/opt/qwen4/model/p5prep/p5prep_job.sh
M4=/w/model/p5prep/mgd_1x4_ring_ink.textproto
M2=/w/model/p4/mgd_1x2_2cable.textproto
R=/mnt/nvme/qwen4-cache/p5prep/driver.log
run() { cards=$1; tag=$2; shift 2; timeout 1000 $J $cards $tag timeout 900 env "$@" python3 /w/model/p5prep/p5prep_ar.py; echo "$tag rc=$? $(date +%T)" >> $R; }
run 0,1,2,3 r4lin1 TT_MESH_GRAPH_DESC_PATH=$M4 N=4 LINKS=1 TOPO=LIN
run 0,1,2,3 r4lin2 TT_MESH_GRAPH_DESC_PATH=$M4 N=4 LINKS=2 TOPO=LIN
run 0,1,2,3 r4ring2 TT_MESH_GRAPH_DESC_PATH=$M4 N=4 LINKS=2 TOPO=RING
run 0,3 r2pair TT_MESH_GRAPH_DESC_PATH=$M2 N=2 LINKS=1 TOPO=LIN
run 0,1,2,3 r4lin1b TT_MESH_GRAPH_DESC_PATH=$M4 N=4 LINKS=1 TOPO=LIN
echo DRV_DONE >> $R
