#!/bin/bash
awk -F, 'NR>1 && $3>60 {n++; c+=$2; w+=$3; a+=$4; t+=$5; if($5>tm)tm=$5; f+=$6; s+=$7; if($7>sm)sm=$7} END {if (n) printf "CLOCK busy_s=%d mean_aiclk=%.0f mean_W=%.1f mean_A=%.0f asic_C mean %.1f max %.1f%s fan %.0f SYSTIN mean %.1f max %.1f\n", n*2, c/n, w/n, a/n, t/n, tm, (tm>80?" (>80 FLAG)":""), f/n, s/n, sm}' "$1"
