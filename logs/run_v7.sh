#!/bin/bash
# Experiment 5 (v7, loss ablation on the 10 Experiment 4 field splits): one process per split (keeps memory flat).
# Finished runs are read from runs_primary.json and skipped; a final call writes the analysis tables. Log is appended.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-20_ro2_v7_loss_ablation.log
echo "=== START $(date '+%F %T') ===" >> "$L"
for k in 1 2 3 4 5 6 7 8 9 10; do
  python -u notebooks/ro2_run_v7.py --splits "$k" 2>&1 | tee -a "$L"
  rc=${PIPESTATUS[0]}; echo "split $k process exit $rc" >> "$L"
  [ "$rc" -ne 0 ] && { echo "EXIT $rc" >> "$L"; exit "$rc"; }
done
python -u notebooks/ro2_run_v7.py 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
