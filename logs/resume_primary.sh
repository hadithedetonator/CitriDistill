#!/bin/bash
# Resumes the primary RO2 run (v3 settings) after the logout stop; appends to the same log.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-17_ro2_primary_v3.log
echo "=== RESUMED $(date '+%F %T') after logout stop (runs_primary.json had 2 runs) ===" >> "$L"
python -u notebooks/ro2_run.py --sources primary 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
