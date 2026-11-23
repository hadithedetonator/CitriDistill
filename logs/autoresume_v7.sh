#!/bin/bash
# Started by the user crontab at boot (@reboot). Resumes Experiment 5 after the lab machine was switched off,
# unless it has already finished (EXIT 0 in the log) or is already running. Remove the crontab line when Exp 5 is done.
sleep 120                                    # let the GPU driver come up
cd "/home/i257817/Documents/Thesis Implementation"
L=logs/2026-11-20_ro2_v7_loss_ablation.log
grep -q "^EXIT 0" "$L" && exit 0
pgrep -f "notebooks/ro2_run_v7.py" >/dev/null && exit 0
echo "=== AUTO-RESUME at boot $(date '+%F %T') ===" >> "$L"
exec bash logs/run_v7.sh
