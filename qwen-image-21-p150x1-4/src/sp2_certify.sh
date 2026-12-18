#!/bin/bash
set -euo pipefail
echo "=== 1. SP=2 T2I moat (seeds 0,1 -> warm SP=2 + 2-card tiled VAE!) ==="
python3 -u gen.py sp2_t2i moat --seeds 0,1 --enc card turbo=1
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_t2i/moat-s2_1920x1080.png /mnt/nvme/qi21_work/out/turbo1c_t2i/moat-s2_1920x1080.png /mnt/nvme/qi21_work/out/cmp_sp2_vs_1c_moat.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/lofi1/moat-s2_1920x1080.png /mnt/nvme/qi21_work/out/cmp_sp2_vs_lofi1_moat.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_t2i/moat-s2_1920x1080.png /opt/ep3/qi21/out/qH1/moat-s2_1920x1080.png

echo "=== 2. SP=2 Edit/Compose e1, c3, c10 (1920x1088, 40 steps, LoFi FA) ==="
QI21_PREFIX_FID=HiFi2 python3 -u gen_refs.py sp2_edit /mnt/nvme/qi21/edit/edit_jobs.json --steps 40 --width 1920 --height 1088 --ref-resolution 1024 turbo=1
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/e1-dawn-snow-s21.png /mnt/nvme/qi21/edit/out/edf2/e1-dawn-snow-s21.png /mnt/nvme/qi21_work/out/cmp_sp2_vs_edf2_e1.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/e1-dawn-snow-s21.png /mnt/nvme/qi21_work/out/turbo1c_e13/e1-dawn-snow-s21.png
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/c3-style-workshop-s23.png /mnt/nvme/qi21/edit/out/edf2/c3-style-workshop-s23.png /mnt/nvme/qi21_work/out/cmp_sp2_vs_edf2_c3.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/c3-style-workshop-s23.png /mnt/nvme/qi21_work/out/turbo1c_e13/c3-style-workshop-s23.png
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/c10-gathering-s30.png /mnt/nvme/qi21/edit/out/edf2/c10-gathering-s30.png /mnt/nvme/qi21_work/out/cmp_sp2_vs_edf2_c10.jpg
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_edit/c10-gathering-s30.png /mnt/nvme/qi21_work/out/turbo1c_e13/c10-gathering-s30.png

echo "=== 3. SP=2 10-ref c10 with HiFi2 FA quality comparison ==="
QI21_PREFIX_FID=HiFi2 python3 -u gen_refs.py sp2_c10_hifi2 /mnt/nvme/qi21_work/edit_c10.json --steps 40 --width 1920 --height 1088 --ref-resolution 1024 turbo=1 fa_fid=HiFi2
python3 -u img_cmp.py /mnt/nvme/qi21_work/out/sp2_c10_hifi2/c10-gathering-s30.png /mnt/nvme/qi21/edit/out/edf2/c10-gathering-s30.png /mnt/nvme/qi21_work/out/cmp_sp2_hifi2_vs_edf2_c10.jpg
echo "=== SP=2 LIVE CERTIFICATION COMPLETE ==="
