#!/bin/bash
# Experiment 4 resume after the out-of-memory stop (20 Nov 2026 ~01:07): one process per split so TensorFlow memory is
# released between splits. Finished runs are read from runs_primary.json and skipped. A final call with all splits
# done only re-reads the saved runs and writes the analysis tables. Log is appended.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-19_ro2_v6_repeated_splits.log
echo "=== RESUMED $(date '+%F %T') after out-of-memory stop at split 9 (splits 1-8 saved); one process per split ===" >> "$L"
for k in 1 2 3 4 5 6 7 8 9 10; do
  python -u notebooks/ro2_run_v6.py --splits "$k" 2>&1 | tee -a "$L"
  rc=${PIPESTATUS[0]}; echo "split $k process exit $rc" >> "$L"
  [ "$rc" -ne 0 ] && { echo "EXIT $rc" >> "$L"; exit "$rc"; }
done
python -u notebooks/ro2_run_v6.py 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
