#!/usr/bin/env bash
# Thesis 2 week 1 (v11): one fold per process (keeps GPU memory flat); finished runs are skipped on restart.
cd "$(dirname "$0")/.." || exit 1
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
LOG=logs/2026-11-25_ro2_v11_thesis2.log
for rep in 101 202 303; do for f in 0 1 2 3 4; do
  echo "##### fold r${rep}_f${f} start $(date '+%Y-%m-%d %I:%M %p')" >> "$LOG"
  ~/citri_env/bin/python notebooks/ro2_run_v11.py --folds "r${rep}_f${f}" 2>&1 | grep -vE "^WARNING|oneDNN|cuda_|absl|E0000|I0000|computation_placer|UserWarning|warnings.warn" >> "$LOG"
  echo "##### fold r${rep}_f${f} exit ${PIPESTATUS[0]} $(date '+%Y-%m-%d %I:%M %p')" >> "$LOG"
done; done
echo "##### ALL FOLDS DONE $(date '+%Y-%m-%d %I:%M %p')" >> "$LOG"
