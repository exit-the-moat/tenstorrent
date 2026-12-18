#!/bin/bash
set -euo pipefail
echo "=== 1. SP=2 pcc_dit moat turbo=1 (Cards 1+2) ==="
python3 -u pcc_dit.py moat turbo=1
echo "=== 2. SP=2 bench_all turbo_sp2_col5 (auto=col5 at Nq=4096) ==="
python3 -u bench_all.py turbo_sp2_auto 10 turbo=1
echo "=== 3. SP=2 bench_all turbo_sp2_row11 (row11 comparison) ==="
QI21_BENCH_CASES=t2i,ref3 python3 -u bench_all.py turbo_sp2_row11 10 turbo=1 fa_mcast=row11
echo "=== SP=2 SMOKE & BENCH DONE ==="
