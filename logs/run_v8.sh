#!/bin/bash
# Experiment 6 (v8, repeated 5-fold CV confirmation): one process per fold (keeps memory flat).
# Finished runs are read from runs_primary.json and skipped; a final call writes the analysis tables. Log is appended.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-23_ro2_v8_cv_confirm.log
echo "=== START $(date '+%F %T') ===" >> "$L"
for r in 101 202 303; do for f in 0 1 2 3 4; do
  python -u notebooks/ro2_run_v8.py --folds "r${r}_f${f}" 2>&1 | tee -a "$L"
  rc=${PIPESTATUS[0]}; echo "fold r${r}_f${f} process exit $rc" >> "$L"
  [ "$rc" -ne 0 ] && { echo "EXIT $rc" >> "$L"; exit "$rc"; }
done; done
python -u notebooks/ro2_run_v8.py 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
