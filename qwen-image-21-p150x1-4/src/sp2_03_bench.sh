#!/bin/bash
set -euo pipefail
echo "=== 1. SP=2 4-link (Cards 0+3) bench_all auto (LoFi <=20k, HiFi2 >20k!) ==="
python3 -u bench_all.py turbo_sp2_4link_auto 10 turbo=1
echo "=== 2. SP=2 4-link (Cards 0+3) 10-ref explicit LoFi (apples-to-apples vs 2-link!) ==="
QI21_BENCH_CASES=ref10 QI21_FA_FID=LoFi python3 -u bench_all.py turbo_sp2_4link_ref10_lofi 10 turbo=1
echo "=== 3. SP=2 4-link (Cards 0+3) pcc_dit moat turbo=1 ==="
python3 -u pcc_dit.py moat turbo=1
echo "=== 4-LINK SP=2 VERIFICATION DONE ==="
