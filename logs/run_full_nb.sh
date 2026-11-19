#!/bin/bash
# 1) Executes the consolidated RO1+RO2 notebook (RO1 trains here; finished RO1 runs are cached and skipped on restart).
# 2) Then starts Experiment 2 (logs/run_v4.sh), whatever the notebook's exit code.
cd "/home/i257817/Documents/Thesis Implementation"
source ~/citri_env/bin/activate
export CITRI_ROOT="$PWD/CitriDistill" TF_FORCE_GPU_ALLOW_GROWTH=true TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=module://matplotlib_inline.backend_inline
L=logs/2026-11-18_full_notebook_ro1_ro2.log
echo "=== START $(date '+%F %T') ===" >> "$L"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/citridistill_ro1_ro2.ipynb >> "$L" 2>&1
echo "EXIT $? $(date '+%F %T')" >> "$L"
bash logs/run_v4.sh
