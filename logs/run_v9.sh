#!/bin/bash
# Experiment 7 (v9, RO3 field versus public): one process per unit (keeps memory flat).
# Finished runs are read from runs.json and skipped; a final call writes the analysis tables. Log is appended.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
L=logs/2026-11-24_ro3_v9_domain.log
echo "=== START $(date '+%F %T') ===" >> "$L"
for u in public_only field_f0 field_f1 field_f2 field_f3 field_f4 mixed_f0 mixed_f1 mixed_f2 mixed_f3 mixed_f4; do
  python -u notebooks/ro3_run_v9.py --units "$u" 2>&1 | tee -a "$L"
  rc=${PIPESTATUS[0]}; echo "unit $u process exit $rc" >> "$L"
  [ "$rc" -ne 0 ] && { echo "EXIT $rc" >> "$L"; exit "$rc"; }
done
python -u notebooks/ro3_run_v9.py 2>&1 | tee -a "$L"
echo "EXIT ${PIPESTATUS[0]}" >> "$L"
