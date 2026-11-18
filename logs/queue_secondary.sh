#!/bin/bash
# Waits for the primary RO2 run to finish, then starts the secondary run (v3 settings) only if primary exited 0.
cd "/home/i257817/Documents/Thesis Implementation"
P=logs/2026-11-17_ro2_primary_v3.log
until grep -qE "^EXIT " "$P"; do sleep 60; done
if ! grep -q "^EXIT 0" "$P"; then echo "primary did not exit 0; secondary NOT started" > logs/ro2_secondary_v3.log; exit 1; fi
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/$(date +%F)_ro2_secondary_v3.log
python -u notebooks/ro2_run.py --sources secondary 2>&1 | tee "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
