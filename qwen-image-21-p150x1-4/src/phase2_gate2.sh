#!/bin/bash
set -euo pipefail
echo "=== 3. pcc_refs m1,m3 turbo=1 ==="
python3 -u pcc_refs.py m1,m3 --card turbo=1
echo "=== 4. bench_all turbo_1c_v2 ==="
python3 -u bench_all.py turbo_1c_v2 10 turbo=1
echo "=== 5. real 40-step T2I moat ==="
python3 -u gen.py turbo1c_t2i moat --seeds 0 --enc card turbo=1
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/lofi1/moat-s2_1920x1080.png /mnt/nvme/qi21_work/out/cmp_turbo1c_vs_lofi1_moat.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/qH1/moat-s2_1920x1080.png
echo "=== 6. real 40-step edit/compose e1 + c3 ==="
python3 -u gen_refs.py turbo1c_e13 /mnt/nvme/qi21/edit/edit_jobs.json --steps 40 --width 1920 --height 1088 --ref-resolution 1024 turbo=1
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_e13/e1-dawn-snow-s21.png /mnt/nvme/qi21/edit/out/edf2/e1-dawn-snow-s21.png /mnt/nvme/qi21_work/out/cmp_turbo1c_vs_edf2_e1.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_e13/c3-style-workshop-s23.png /mnt/nvme/qi21/edit/out/edf2/c3-style-workshop-s23.png /mnt/nvme/qi21_work/out/cmp_turbo1c_vs_edf2_c3.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/turbo1c_e13/c10-gathering-s30.png /mnt/nvme/qi21/edit/out/edf2/c10-gathering-s30.png /mnt/nvme/qi21_work/out/cmp_turbo1c_vs_edf2_c10.jpg
echo "=== PHASE 2 COMPLETE ==="
