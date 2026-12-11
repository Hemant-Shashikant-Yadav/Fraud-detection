#!/usr/bin/env bash
# MG-ECFM with the Proposition-1 step-size rule ("horizon", configs/hyperparams.json:
# conformal_crc.budgeted_bayes.gamma_budget_rule), on both datasets; resumable, one command.
#
#   cd "<repository root>"
#   bash paper/experiments/run_router_v4.sh
#
# The baselines do not use MG-ECFM's router, so they are not re-run: PaySim baselines come
# from reports/paper_runs/v3_full_gpu, IEEE-CIS baselines from reports/paper_runs/v2
# (paths in paper/experiments/runs.py). Everything new goes to $OUT (default
# reports/paper_runs/v4_router). Finished steps are skipped on a re-run (.done markers);
# a failed step is logged and the script goes on. Progress: $OUT/progress.log
#
# Order (about 4-5 h on a laptop CPU, PaySim dominating):
#   1  IEEE-CIS MG-ECFM, seeds 42, 1-4                     (~1 min each)
#   2  IEEE-CIS budget sweep rho = 1 %, 5 %                (~1 min each)
#   3  PaySim MG-ECFM seed 42                              (~20 min)
#   4  merge both datasets + analyze_run + recovery diagnosis
#   5  PaySim MG-ECFM seeds 1-4                            (~20 min each)
#   6  PaySim budget sweep rho = 1 %, 5 %                  (~20 min each)
#   7  PaySim ablation                                     (~45 min)
#   8  summaries: router replay, seeds, baseline seeds, reviewer checks,
#      budget sweep, step-size check                       (~1 h)
#
# Optional environment variables: OUT=..., SKIP="step names", MG_SEEDS="1 2 3 4"
set -u -o pipefail
cd "$(dirname "$0")/../.."
export MG_ECFM_DEVICE=${MG_ECFM_DEVICE:-cpu} PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PAPER_RUNS=v4

OUT=${OUT:-reports/paper_runs/v4_router}
SKIP=" ${SKIP:-} "
MG_SEEDS=${MG_SEEDS:-"1 2 3 4"}
V2=reports/paper_runs/v2
V3=reports/paper_runs/v3_full_gpu
mkdir -p "$OUT"
LOG="$OUT/progress.log"
FAILED=()

note() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
skipped() { case "$SKIP" in *" $1 "*) return 0 ;; esac; return 1; }

# step NAME DIR CMD...  : run CMD once; log to DIR/run.log; mark DIR/.done on success
step() {
  local name=$1 dir=$2; shift 2
  if skipped "$name"; then note "SKIP  $name (in SKIP)"; return 0; fi
  if [ -f "$dir/.done" ]; then note "DONE  $name (already finished, skipped)"; return 0; fi
  mkdir -p "$dir"
  note "START $name -> $dir"
  local t0=$SECONDS
  if "$@" > "$dir/run.log" 2>&1; then
    date '+%Y-%m-%d %H:%M:%S' > "$dir/.done"
    note "OK    $name in $(( (SECONDS - t0) / 60 )) min"
    grep -E '^\[fit\]|^ *mg_ecfm +[0-9.]' "$dir/run.log" | sed 's/^/        /' | tee -a "$LOG" || true
  else
    FAILED+=("$name")
    note "FAIL  $name after $(( (SECONDS - t0) / 60 )) min (see $dir/run.log); continuing"
    tail -5 "$dir/run.log" | sed 's/^/        /' | tee -a "$LOG"
  fi
}

mg() {  # mg NAME DATASET SEED [extra args]
  local d=$OUT/$2_parts/$1 ds=$2 seed=$3; shift 3
  step "$ds:$(basename "$d")" "$d" python experiments/run_drift_eval.py --source "$ds" --models mg_ecfm \
    --seed "$seed" --output "$d/drift_evaluation_results.csv" "$@"
}

sweep() {  # sweep DATASET RHO
  local d=$OUT/budget_sweep/$1_rho$2
  step "$1:sweep$2" "$d" python experiments/run_drift_eval.py --source "$1" --models mg_ecfm --seed 42 \
    --intervention-budget "$2" --output "$d/drift_evaluation_results.csv"
}

merge() {  # merge DATASET BASELINE_ROOT
  local ds=$1 base=$2
  [ -f "$OUT/${ds}_parts/mg_ecfm/.done" ] || { note "WAIT  merge $ds needs MG-ECFM seed 42"; return 0; }
  rm -f "$OUT/${ds}_full/.done" "$OUT/${ds}_full/analysis/.done"
  step "$ds:merge" "$OUT/${ds}_full" python paper/experiments/merge_runs.py "$OUT/${ds}_full" \
    "$OUT/${ds}_parts/mg_ecfm" "$base/bp1" "$base/bp2" "$base/bp3" "$base/bp4"
  step "$ds:analysis" "$OUT/${ds}_full/analysis" python paper/experiments/analyze_run.py "$OUT/${ds}_full"
}

note "===== run_router_v4.sh started (OUT=$OUT) ====="
python -c "import json; c=json.load(open('configs/hyperparams.json'))['conformal_crc']['budgeted_bayes']; \
assert c.get('gamma_budget_rule') == 'horizon', 'configs/hyperparams.json: gamma_budget_rule is not horizon'" \
  || { note "STOP  config does not select the horizon rule"; exit 1; }

note "--- 1-2  IEEE-CIS"
mg mg_ecfm ieee_cis 42
if ! skipped ie_seeds; then for s in $MG_SEEDS; do mg "mg_ecfm_seed$s" ieee_cis "$s"; done; fi
for r in 0.01 0.05; do sweep ieee_cis "$r"; done

note "--- 3  PaySim seed 42"
mg mg_ecfm paysim 42

note "--- 4  merge + analysis"
merge ieee_cis "$V2/ieee_cis_parts"
merge paysim "$V3/paysim_parts"
if [ -f "$OUT/paysim_full/.done" ]; then
  rm -f "$OUT/paysim_full/recovery/.done"
  step "paysim:recovery" "$OUT/paysim_full/recovery" python paper/experiments/recovery_diagnosis.py "$OUT/paysim_full"
fi

note "--- 5-7  PaySim seeds, budget sweep, ablation"
if ! skipped ps_seeds; then for s in $MG_SEEDS; do mg "mg_ecfm_seed$s" paysim "$s"; done; fi
for r in 0.01 0.05; do sweep paysim "$r"; done
step ablation "$OUT/paysim_ablation" python experiments/run_ablation_study.py --source paysim \
  --output "$OUT/paysim_ablation/ablation_study_results.csv"

note "--- 8  summaries"
S=$OUT/summaries
mkdir -p "$S"
for job in router_replay seed_summary "baseline_seed_summary paysim" "baseline_seed_summary ieee_cis" \
           reviewer_checks budget_sweep_summary step_size_check; do
  set -- $job
  rm -f "$S/${1}${2:+_$2}/.done"     # summaries are cheap and always redone
  step "summary:${1}${2:+_$2}" "$S/${1}${2:+_$2}" python "paper/experiments/$1.py" ${2:-}
done

if [ ${#FAILED[@]} -eq 0 ]; then
  note "===== finished; no failures in this pass ====="
else
  note "===== finished with failures: ${FAILED[*]} (run the script again to retry them) ====="
fi
