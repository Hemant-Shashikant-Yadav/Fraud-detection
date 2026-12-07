#!/usr/bin/env bash
# Wait for the PaySim drift evaluation (Windows PID given as $1) to exit, then run the follow-ups.
cd "$(dirname "$0")/../.."
PID=$1
while powershell -NoProfile -Command "if (Get-Process -Id $PID -ErrorAction SilentlyContinue) {exit 0} else {exit 1}"; do sleep 120; done
echo "[$(date +%H:%M)] PaySim run ended"
if [ ! -f reports/paper_runs/paysim_fast/drift_evaluation_results.csv ]; then
  echo "PaySim results missing; see reports/paper_runs/paysim_fast/run.log"; tail -20 reports/paper_runs/paysim_fast/run.log; exit 1
fi
bash paper/experiments/run_followups.sh
echo "[$(date +%H:%M)] follow-ups finished"
