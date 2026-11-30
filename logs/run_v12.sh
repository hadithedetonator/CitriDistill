#!/usr/bin/env bash
# Experiment 12 (RO3, v12). Waits until the v11 run has finished, then runs; finished runs are skipped on restart.
cd "$(dirname "$0")/.." || exit 1
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2
while ! grep -q "ALL FOLDS DONE" logs/2026-11-25_ro2_v11_thesis2.log 2>/dev/null; do sleep 300; done
LOG=logs/2026-11-25_ro3_v12_domain_aug.log
echo "##### v12 start $(date '+%Y-%m-%d %I:%M %p')" >> "$LOG"
~/citri_env/bin/python notebooks/ro3_run_v12.py 2>&1 | grep --line-buffered -vE "^WARNING|oneDNN|cuda_|absl|E0000|I0000|computation_placer|UserWarning|warnings.warn" >> "$LOG"
echo "##### v12 exit ${PIPESTATUS[0]} $(date '+%Y-%m-%d %I:%M %p')" >> "$LOG"
