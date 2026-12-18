#!/bin/bash
set -euo pipefail
echo "=== 1. pcc_dit turbo=1 (LoFi FA) ==="
python3 -u pcc_dit.py moat turbo=1
echo "=== 2. pcc_dit turbo=1 fa_fid=HiFi2 ==="
python3 -u pcc_dit.py moat turbo=1 fa_fid=HiFi2
echo "=== 3. pcc_refs m1,m3 turbo=1 ==="
python3 -u pcc_refs.py m1,m3 --card turbo=1
echo "=== 4. bench_all turbo_1c_v2 ==="
python3 -u bench_all.py turbo_1c_v2 10 turbo=1
echo "=== 5. real 40-step T2I moat ==="
python3 -u gen.py turbo1c_t2i moat --seeds 0 --enc card turbo=1
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/lofi1/moat-s2_1920x1080.png /mnt/nvme/qi21_work/out/cmp_turbo1c_vs_lofi1_moat.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/qH1/moat-s2_1920x1080.png
echo "=== PHASE 2 GATE SUITE DONE ==="
