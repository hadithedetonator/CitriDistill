#!/bin/bash
# Stops Experiment 5 cleanly before the lab machine is switched off (20 Nov 2026, off at 5:00 PM PKT):
# from 4:45 PM it waits until the run in progress has finished and been saved, then stops the job and backs up the run file.
cd "/home/i257817/Documents/Thesis Implementation"
L=logs/2026-11-20_ro2_v7_loss_ablation.log
R=CitriDistill/results/ro2_kd/v7_loss_ablation/runs_primary.json
while [ "$(date +%H%M)" -lt 1645 ]; do sleep 30; done
n0=$(grep -c "\] seed=" "$L")
while [ "$(grep -c "\] seed=" "$L")" -eq "$n0" ] && [ "$(date +%H%M)" -lt 1657 ]; do sleep 5; done
pkill -f "logs/run_v7.sh"; pkill -f "notebooks/ro2_run_v7.py"
sleep 3
cp "$R" "$R.bak_$(date +%Y%m%d_%H%M)"
echo "=== STOPPED $(date '+%F %T') before machine shutdown; $(grep -c "\] seed=" "$L") runs saved; restart with: bash logs/run_v7.sh ===" >> "$L"
