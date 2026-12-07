#!/usr/bin/env bash
# Follow-up experiments for the paper, run one after another (memory: ~15 GB machine).
# Run from the repository root after the PaySim drift evaluation has finished:
#   bash paper/experiments/run_followups.sh
set -u
export MG_ECFM_DEVICE=cpu PYTHONIOENCODING=utf-8
R=reports/paper_runs
mkdir -p $R/ieee_cis_fast $R/paysim_fast_ablation

echo "[1] analysis of the PaySim run";        python paper/experiments/analyze_run.py $R/paysim_fast > $R/paysim_fast/analysis.log 2>&1
echo "[2] IEEE-CIS drift evaluation";          python experiments/run_drift_eval.py --source ieee_cis --output $R/ieee_cis_fast/drift_evaluation_results.csv > $R/ieee_cis_fast/run.log 2>&1
echo "[3] analysis of the IEEE-CIS run";      python paper/experiments/analyze_run.py $R/ieee_cis_fast > $R/ieee_cis_fast/analysis.log 2>&1
echo "[4] router sensitivity";                 python paper/experiments/router_sensitivity.py > paper/experiments/router_sensitivity.log 2>&1
echo "[5] recovery diagnosis";                 python paper/experiments/recovery_diagnosis.py $R/paysim_fast > $R/paysim_fast/recovery.log 2>&1
echo "[6] latency profile";                    python paper/experiments/latency_profile.py > paper/experiments/latency_profile.log 2>&1
echo "[7] PaySim ablation (same code state)";  python experiments/run_ablation_study.py --source paysim --sample-rows 2000000 --output $R/paysim_fast_ablation/ablation_study_results.csv > $R/paysim_fast_ablation/run.log 2>&1
echo "[done]"
