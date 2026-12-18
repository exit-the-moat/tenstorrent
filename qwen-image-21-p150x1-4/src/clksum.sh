#!/bin/bash
awk -F, 'NR>1 && $3>60 {n++; c+=$2; w+=$3} END {if (n) printf "CLOCK busy_s=%d mean_aiclk=%.0f mean_W=%.1f\n", n, c/n, w/n}' "$1"
