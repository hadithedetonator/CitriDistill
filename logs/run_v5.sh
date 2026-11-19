#!/bin/bash
# Experiment 3 (v5, weighted teacher fusion): primary then secondary in one process. Safe to start again after a stop:
# finished runs are read from runs_<source>.json and skipped; the log is appended.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-19_ro2_v5_weighted_fusion.log
echo "=== START $(date '+%F %T') ===" >> "$L"
python -u notebooks/ro2_run_v5.py 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
